"""CLIP эмбеддинги используя HuggingFace transformers"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Union, Optional
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps

from services import gpu_throttle
from services.search_scoring import mistral_confidence, siglip_confidence

# Разрешить загрузку усечённых изображений (truncated HEIC/JPG/PNG)
# PIL заполняет недостающие байты нулями — визуально разница незаметна
ImageFile.LOAD_TRUNCATED_IMAGES = True

logger = logging.getLogger(__name__)


def get_video_extension(file_path: str) -> Optional[str]:
    """Проверить тип файла по magic bytes и вернуть правильное расширение для видео"""
    try:
        with open(file_path, 'rb') as f:
            header = f.read(12)
        # QuickTime/MOV/MP4: начинается с ftyp
        if len(header) >= 8 and header[4:8] == b'ftyp':
            ftyp = header[8:12].lower()
            # QuickTime
            if ftyp in (b'qt  ', b'mqt '):
                return '.mov'
            # MP4 варианты
            if ftyp in (b'mp4 ', b'mp41', b'mp42', b'isom', b'avc1', b'm4v '):
                return '.mp4'
            # MOV
            if ftyp == b'mov ':
                return '.mov'
        return None
    except Exception:
        return None


def is_video_file(file_path: str) -> bool:
    """Проверить, является ли файл видео"""
    return get_video_extension(file_path) is not None


def fix_video_extension(file_path: str) -> Optional[str]:
    """Переименовать видео файл с неправильным расширением. Возвращает новый путь или None"""
    import os

    video_ext = get_video_extension(file_path)
    if video_ext is None:
        return None

    current_ext = os.path.splitext(file_path)[1].lower()

    # Если расширение уже правильное
    if current_ext == video_ext:
        return None

    # Новое имя файла
    base = os.path.splitext(file_path)[0]
    new_path = base + video_ext

    # Если файл с таким именем уже существует, добавляем суффикс
    counter = 1
    while os.path.exists(new_path):
        new_path = f"{base}_{counter}{video_ext}"
        counter += 1

    try:
        os.rename(file_path, new_path)
        logger.info(f"Переименован: {os.path.basename(file_path)} -> {os.path.basename(new_path)}")
        return new_path
    except OSError as e:
        logger.warning(f"Не удалось переименовать {file_path}: {e}")
        return None

# HEIC support
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    logger.info("HEIF/HEIC support enabled")
except ImportError:
    logger.warning("pillow_heif не установлен, HEIC файлы не будут поддерживаться")

# RAW support (NEF, CR2, ARW)
RAW_EXTENSIONS = {".nef", ".cr2", ".arw", ".dng", ".raf", ".orf", ".rw2"}
try:
    import rawpy
    HAS_RAWPY = True
    logger.info("RAW support enabled (NEF/CR2/ARW)")
except ImportError:
    HAS_RAWPY = False
    logger.warning("rawpy не установлен, RAW файлы (NEF/CR2/ARW) не будут поддерживаться")

# Transformers
try:
    from transformers import CLIPProcessor, CLIPModel, AutoModel, AutoImageProcessor, AutoTokenizer, SiglipProcessor, SiglipTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("transformers не установлен. Установите: pip install transformers")


def log_gpu_info():
    """Вывести информацию о GPU"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name} ({gpu_memory:.1f} GB)")
        return True
    else:
        logger.warning("CUDA недоступна, используется CPU")
        return False


def upright_rgb(image: Image.Image) -> Image.Image:
    """RGB with the EXIF rotation applied: convert() alone leaves phone JPEGs on their side."""
    try:
        image = ImageOps.exif_transpose(image)
    except Exception as e:  # broken EXIF must not cost us the photo
        logger.debug(f"EXIF rotation skipped: {e}")
    return image.convert("RGB")


class CLIPEmbedder:
    """Генератор эмбеддингов на основе CLIP (HuggingFace)"""

    MODEL_MAPPING = {
        "ViT-B/32": "openai/clip-vit-base-patch32",
        "ViT-B/16": "openai/clip-vit-base-patch16",
        "ViT-L/14": "openai/clip-vit-large-patch14",
        "SigLIP": "google/siglip-so400m-patch14-384",
        "Mistral": "mistralai/Mistral-Multimodal-Embed-1B",
    }

    # Mistral ships its own model code. It was read at this revision: keep it pinned.
    MISTRAL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
    # The model resizes the longest side to 448 itself. Photos are first brought down to
    # at least twice that: a 45 MP picture as a float tensor takes half a gigabyte.
    MISTRAL_MIN_SIDE = 896
    MISTRAL_MAX_TOKENS = 256

    # Модели, которые используют AutoModel/AutoProcessor вместо CLIPModel/CLIPProcessor
    SIGLIP_MODELS = {"google/siglip-so400m-patch14-384"}

    EMBEDDING_COLUMNS = {
        "ViT-B/32": "clip_embedding_vit_b32",
        "ViT-B/16": "clip_embedding_vit_b16",
        "ViT-L/14": "clip_embedding_vit_l14",
        "SigLIP": "clip_embedding_siglip",
        "Mistral": "clip_embedding_mistral",
    }

    def __init__(self, model_name: str = "SigLIP", device: str = "cuda"):
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers не установлен")

        self.model_name = model_name
        # 8 threads for all decoding: batches queue up, they never take every core of the host
        self._decoders = ThreadPoolExecutor(max_workers=8, thread_name_prefix="decode")
        # Requests come from several threads. The tokenizer cannot be shared by two calls, and
        # one picture at a time bounds the memory. Two locks: a text never waits for a picture.
        self._text_lock = threading.Lock()
        self._image_lock = threading.Lock()
        self._ahead = {}  # files of a batch -> its pictures being decoded, see prefetch()
        self.gpu_memory_gb: float = 0.0  # памяти занято этой моделью на GPU (delta при загрузке)

        # Проверка GPU
        has_gpu = log_gpu_info()
        self.device = device if has_gpu else "cpu"

        # Снимок памяти ДО загрузки модели
        mem_before = torch.cuda.memory_allocated() / 1024**3 if self.device == "cuda" else 0.0

        # HuggingFace model name
        hf_model_name = self.MODEL_MAPPING.get(model_name, model_name)

        logger.info(f"Загрузка модели {hf_model_name}...")

        self._is_siglip = hf_model_name in self.SIGLIP_MODELS
        self._is_mistral = model_name == "Mistral"

        if self._is_mistral:
            self._load_mistral(hf_model_name)
        elif self._is_siglip:
            self.model = AutoModel.from_pretrained(hf_model_name).to(self.device)
            image_processor = AutoImageProcessor.from_pretrained(hf_model_name)
            tokenizer = SiglipTokenizer.from_pretrained(hf_model_name)
            self.processor = SiglipProcessor(image_processor=image_processor, tokenizer=tokenizer)
        else:
            if not hf_model_name.startswith("openai/"):
                hf_model_name = f"openai/{model_name}"
            self.model = CLIPModel.from_pretrained(hf_model_name).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(hf_model_name, use_fast=True)

        self.model.eval()

        # Определяем размерность эмбеддинга
        if hasattr(self.model.config, 'projection_dim'):
            self.embedding_dim = self.model.config.projection_dim
        elif hasattr(self.model.config, 'text_config'):
            self.embedding_dim = self.model.config.text_config.hidden_size
        else:
            self.embedding_dim = 1152

        # GPU memory info (delta = сколько эта модель заняла)
        if self.device == "cuda":
            allocated = torch.cuda.memory_allocated() / 1024**3
            self.gpu_memory_gb = round(allocated - mem_before, 2)
            logger.info(f"Модель загружена, GPU memory: {allocated:.2f} GB (эта модель: {self.gpu_memory_gb:.2f} GB)")

        logger.info(f"CLIP {model_name} готов (device={self.device}, dim={self.embedding_dim})")

    def get_embedding_column(self) -> str:
        """Получить имя колонки в БД для текущей модели"""
        return self.EMBEDDING_COLUMNS.get(self.model_name, "clip_embedding")

    def _load_mistral(self, hf_model_name: str):
        source = dict(revision=self.MISTRAL_REVISION, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(hf_model_name, dtype=torch.bfloat16, **source)
        self.model.temporal_encoder = None  # video only
        # Only the image half goes to the GPU: indexing needs nothing else, and the card is
        # shared. A half that works on the CPU becomes float32 on its first use: without
        # bf16 instructions the CPU is many times slower in bf16. Until then its weights
        # are the mapped file and take no memory of their own.
        if str(self.device).startswith("cuda"):
            self.model.vision_model.to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(hf_model_name, **source)
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name, **source)

    def _image_inputs(self, images: List[Image.Image]):
        """Pixels for the model, still in RAM (photos keep their proportions in Mistral: a list)."""
        if self._is_mistral:
            return {"pixel_values": self.processor(images=images)["pixel_values"]}
        return self.processor(images=images, return_tensors="pt", padding=True)

    def _image_features(self, inputs) -> np.ndarray:
        """Unit vectors of prepared images, one row each."""
        with self._image_lock:
            if self._is_mistral:
                if self.device == "cpu":
                    self.model.vision_model.float()
                outputs = self.model.get_image_features(inputs["pixel_values"])
            else:
                outputs = self.model.get_image_features(**inputs.to(self.device))
            return self._unit_rows(outputs)

    @staticmethod
    def _unit_rows(outputs) -> np.ndarray:
        # transformers 5.0+ возвращает объект, извлекаем тензор
        features = getattr(outputs, "pooler_output", outputs).float()
        # .cpu() waits for the GPU, so a time measured around this is the real busy time
        return (features / features.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_image(self, image: Union[str, Image.Image, np.ndarray]) -> Optional[np.ndarray]:
        """Получить эмбеддинг одного изображения"""
        try:
            loaded = self._load_single_image(image)
            if loaded is None:
                return None
            return self._image_features(self._image_inputs([loaded]))[0]
        except Exception as e:
            logger.error(f"Ошибка эмбеддинга: {e}")
            return None

    def _shrink(self, image: Image.Image) -> Image.Image:
        """Whole-number box reduction for Mistral; the other models get the photo as it is."""
        factor = max(image.size) // self.MISTRAL_MIN_SIDE if self._is_mistral else 1
        return image.reduce(factor) if factor > 1 else image

    def prefetch(self, files: List[str]):
        """Start decoding the next batch while the GPU works on this one. HEIC takes the CPU
        longer than the model takes the GPU, so in turns each waited for the other."""
        if files:
            self._ahead[tuple(files)] = self._start_loading(files)

    def _start_loading(self, batch: list):
        errors = {}
        return [self._decoders.submit(self._load_single_image, img, errors) for img in batch], errors

    def _load_single_image(self, img: Union[str, Image.Image, np.ndarray],
                           errors: Optional[dict] = None) -> Optional[Image.Image]:
        """Загрузить одно изображение (для параллельной загрузки)"""
        try:
            if isinstance(img, str):
                # Пропустить видео файлы (Live Photos и т.п.)
                if is_video_file(img):
                    return None

                # RAW форматы (NEF, CR2, ARW и др.)
                import os
                ext = os.path.splitext(img)[1].lower()
                if ext in RAW_EXTENSIONS:
                    if not HAS_RAWPY:
                        logger.warning(f"rawpy не установлен, пропуск RAW файла: {img}")
                        return None
                    with rawpy.imread(img) as raw:
                        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False, half_size=self._is_mistral)
                    return self._shrink(Image.fromarray(rgb))

                opened = Image.open(img)
                if self._is_mistral:
                    opened.draft("RGB", (self.MISTRAL_MIN_SIDE,) * 2)  # JPEG: decode a smaller picture
                return self._shrink(upright_rgb(opened))
            elif isinstance(img, np.ndarray):
                return self._shrink(Image.fromarray(img.astype('uint8')).convert("RGB"))
            else:
                return self._shrink(upright_rgb(img))
        except Exception as e:
            logger.warning(f"Ошибка загрузки изображения {img}: {e}")
            # Сохраняем ошибку для последующего использования индексером
            if isinstance(img, str) and errors is not None:
                errors[img] = str(e)
            return None

    @torch.no_grad()
    def embed_images_batch(self, images: List[Union[str, Image.Image, np.ndarray]],
                          batch_size: int = 32) -> List[Optional[np.ndarray]]:
        """Получить эмбеддинги для батча изображений (GPU optimized)"""
        # Словарь для сбора ошибок загрузки (file_path → error message)
        self._last_load_errors = {}

        all_embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]

            ahead = self._ahead.pop(tuple(batch), None) if isinstance(batch[0], str) else None
            futures, errors = ahead or self._start_loading(batch)
            loaded_images = [future.result() for future in futures]
            self._last_load_errors.update(errors)

            pil_images = []
            valid_indices = []

            for idx, pil_img in enumerate(loaded_images):
                if pil_img is not None:
                    pil_images.append(pil_img)
                    valid_indices.append(idx)

            batch_results = [None] * len(batch)

            if pil_images:
                on_gpu = str(self.device).startswith("cuda")
                burst = gpu_throttle.burst_size(len(pil_images)) if on_gpu else len(pil_images)
                parts = []
                for b in range(0, len(pil_images), burst):
                    inputs = self._image_inputs(pil_images[b:b + burst])
                    burst_start = time.perf_counter()
                    parts.append(self._image_features(inputs))
                    if on_gpu:
                        gpu_throttle.rest(time.perf_counter() - burst_start)

                embeddings = np.concatenate(parts)

                for result_idx, original_idx in enumerate(valid_indices):
                    batch_results[original_idx] = embeddings[result_idx]

            all_embeddings.extend(batch_results)

        return all_embeddings

    def _text_inputs(self, texts: List[str]):
        # SigLIP was trained on text padded to the full length and reads the last token:
        # with padding=True a short query gets a different, much weaker embedding
        # ("screenshot": precision@50 0.14 instead of 0.96). CLIP reads the EOS token.
        padding = "max_length" if self._is_siglip else True
        return self.processor(text=texts, return_tensors="pt", padding=padding, truncation=True).to(self.device)

    def match_confidence(self, cosine) -> Optional[np.ndarray]:
        """Share of right photos to expect at this score, 0..1, or None for the CLIP models.

        SigLIP is trained with a sigmoid loss, so its scores mean the same for every query;
        Mistral's cosine turned out to as well, when measured. CLIP's scores do not: they
        only rank photos within one query.
        """
        cosine = np.asarray(cosine, dtype=np.float64)
        if self._is_mistral:
            return mistral_confidence(cosine)
        if self._is_siglip:
            scale, bias = float(self.model.logit_scale.exp()), float(self.model.logit_bias)
            return siglip_confidence(1.0 / (1.0 + np.exp(-(scale * cosine + bias))))
        return None

    def _text_features(self, texts: List[str]) -> np.ndarray:
        if self._is_mistral:
            inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=self.MISTRAL_MAX_TOKENS,
                                    return_tensors="pt")
            self.model.text_model.float()  # does nothing the second time
            return self._unit_rows(self.model.get_text_features(inputs["input_ids"], inputs["attention_mask"]))
        return self._unit_rows(self.model.get_text_features(**self._text_inputs(texts)))

    @torch.no_grad()
    def embed_text(self, text: str) -> Optional[np.ndarray]:
        """Получить эмбеддинг текста"""
        try:
            with self._text_lock:
                return self._text_features([text])[0]
        except Exception as e:
            logger.error(f"Ошибка эмбеддинга текста: {e}")
            return None

    @torch.no_grad()
    def embed_texts_batch(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        """Получить эмбеддинги для списка текстов"""
        try:
            with self._text_lock:
                return list(self._text_features(texts))
        except Exception as e:
            logger.error(f"Ошибка батча текстовых эмбеддингов: {e}")
            return [None] * len(texts)

    @staticmethod
    def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Косинусное сходство"""
        return float(np.dot(embedding1, embedding2) /
                    (np.linalg.norm(embedding1) * np.linalg.norm(embedding2) + 1e-8))

    def search_by_text(self, text: str, image_embeddings: np.ndarray) -> np.ndarray:
        """Поиск по тексту"""
        text_embedding = self.embed_text(text)
        if text_embedding is None:
            return np.zeros(len(image_embeddings))
        return image_embeddings @ text_embedding

    def search_by_image(self, query_image: Union[str, Image.Image, np.ndarray],
                        image_embeddings: np.ndarray) -> np.ndarray:
        """Поиск по изображению"""
        query_embedding = self.embed_image(query_image)
        if query_embedding is None:
            return np.zeros(len(image_embeddings))
        return image_embeddings @ query_embedding
