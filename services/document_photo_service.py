"""Document photo preparation: crop to spec, replace background, optional gentle correction.

Pipeline: detect face on the ORIGINAL → segment person → crop to the spec
geometry → resize to the output size → optionally composite on the spec
background.

Background replacement is OPT-IN (`remove_background`). u2net is always run,
because the crown of the head is read off its mask, but it sees the whole photo as
320x320 and shaves the hair. The cut itself therefore comes from the matting
service (BEN2 + ViTMatte, services/matting_service.py), which keeps single hairs;
when that service cannot answer, the u2net mask is used and the report says so.

Two things learned the hard way and encoded here:

* The frame is anchored on the crown and the chin — the two lines the MOS editor
  draws and the two the regulation constrains. The crown comes from the
  segmentation mask (hair included), the chin from the detector's bbox. Anchoring
  on the eye line instead put the whole head ~2 mm above both guides, and using
  the bbox for the crown leaves the hair out and oversizes the head by ~10%.
* Measurements are taken on the original and carried through the transform, so
  the geometry never depends on re-detecting a face in the finished crop.

Correction is deliberately conservative: illumination-field flattening plus a
mild white balance, strength chosen from a measured unevenness ratio. No CLAHE,
no skin smoothing — the specs forbid retouching, and a fixed aggressive setting
produced visibly unnatural over-contrast.
"""

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from loguru import logger
from PIL import Image

from config.document_photo_specs import get_spec

# u2net segmentation model. Not bundled: fetched once into a mounted volume.
U2NET_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
U2NET_PATH = Path("/models/u2net.onnx")

# Expensive, parameter-independent work (detection + segmentation) is cached so
# that a dialogue turn like "усиль контраст" recomputes only the cheap part.
_CACHE_TTL = 1800  # seconds
_CACHE_MAX = 3  # photos; each holds the full-size pixels and mask, about 80 MB

MATTING_URL = os.environ.get("MATTING_URL", "http://matting:8090")
# Cloudflare cuts a request at 100 s, and the assistant's own calls need some of that.
MATTING_TIMEOUT = 75


class DocumentPhotoError(Exception):
    """Something makes this photo unusable (no face, unreadable file, ...)."""


class DocumentPhotoService:
    def __init__(self, face_app=None):
        # Reuses the API's already-loaded InsightFace app when given one: a
        # second buffalo_l would cost another ~300 MB for a once-in-a-while call.
        self._sess = None
        self._face_app = face_app
        self._lock = threading.Lock()
        self._cache: Dict[str, dict] = {}
        self._matting_lock = threading.Lock()

    # ------------------------------------------------------------------ models

    def _ensure_model(self):
        """Download u2net once into the mounted volume."""
        if U2NET_PATH.exists():
            return
        U2NET_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading u2net to {U2NET_PATH} ...")
        import urllib.request

        tmp = U2NET_PATH.with_suffix(".part")
        urllib.request.urlretrieve(U2NET_URL, tmp)
        tmp.rename(U2NET_PATH)
        logger.info("u2net downloaded")

    def _seg_session(self):
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    self._ensure_model()
                    import onnxruntime as ort

                    self._sess = ort.InferenceSession(
                        str(U2NET_PATH), providers=["CPUExecutionProvider"]
                    )
        return self._sess

    def _faces(self):
        """Falls back to its own FaceAnalysis when the API has not passed one."""
        if self._face_app is None:
            with self._lock:
                if self._face_app is None:
                    from insightface.app import FaceAnalysis

                    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
                    app.prepare(ctx_id=-1, det_size=(640, 640))
                    self._face_app = app
        return self._face_app

    # ------------------------------------------------------------------- steps

    @staticmethod
    def _load(file_path: str) -> np.ndarray:
        """RGB array from any supported format."""
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        ext = Path(file_path).suffix.lower()
        if ext in {".nef", ".cr2", ".arw", ".dng", ".raf", ".orf", ".rw2"}:
            import rawpy

            with rawpy.imread(file_path) as raw:
                return raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
        with Image.open(file_path) as im:
            from PIL import ImageOps

            return np.array(ImageOps.exif_transpose(im).convert("RGB"))

    def _segment(self, rgb: np.ndarray) -> np.ndarray:
        """Person mask in 0..1, at the source resolution."""
        sess = self._seg_session()
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = ((x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225]))
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
        out = (out - out.min()) / (out.max() - out.min() + 1e-8)
        mask = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        # Pull near-certain values to exactly 0/1 so the background composites to
        # a pure colour rather than 254-ish, and the edge halo is reduced.
        return np.clip((mask - 0.02) / 0.96, 0, 1)

    @staticmethod
    def _crown_y(mask: np.ndarray, bbox, nose) -> float:
        """Topmost point of the head, hair included.

        Restricted to a band around the face so a raised hand or a hat brim
        elsewhere in the frame cannot pass for the crown, and a row must carry a
        real run of pixels so stray hairs do not either.
        """
        x1, _y1, x2, y2 = bbox
        half = (x2 - x1) * 0.7
        lo, hi = int(max(0, nose[0] - half)), int(min(mask.shape[1], nose[0] + half))
        band = mask[: int(y2), lo:hi] > 0.5
        rows = np.where(band.sum(axis=1) >= 15)[0]
        if len(rows) == 0:
            return float(_y1)  # segmentation gave nothing usable — fall back to the bbox
        return float(rows[0])

    def _analyze(self, file_path: str) -> dict:
        """Detection + segmentation. Cached: independent of user adjustments."""
        key = hashlib.sha1(file_path.encode()).hexdigest()
        hit = self._cache.get(key)
        if hit and time.time() - hit["at"] < _CACHE_TTL:
            return hit

        rgb = self._load(file_path)
        faces = self._faces().get(rgb[:, :, ::-1])  # InsightFace expects BGR
        if not faces:
            raise DocumentPhotoError(
                "На фото не найдено лицо. Для документа нужен портрет анфас."
            )
        face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        kps = face.kps
        eye_l, eye_r, nose = kps[0], kps[1], kps[2]
        eye = (eye_l + eye_r) / 2.0

        mask = self._segment(rgb)
        entry = {
            "at": time.time(),
            "rgb": rgb,
            "mask": mask,
            "crown_y": self._crown_y(mask, (x1, y1, x2, y2), nose),
            "bbox": (x1, y1, x2, y2),
            "eye": eye,
            "nose": nose,
            "face_count": len(faces),
            # Positive = head tilted clockwise in the image
            "tilt_deg": float(np.degrees(np.arctan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))),
            "det_score": float(face.det_score),
        }
        for old in [k for k, v in list(self._cache.items()) if time.time() - v["at"] >= _CACHE_TTL]:
            self._cache.pop(old, None)
        while len(self._cache) >= _CACHE_MAX:
            self._cache.pop(min(self._cache, key=lambda k: self._cache[k]["at"]), None)
        self._cache[key] = entry
        return entry

    # ----------------------------------------------------------------- matting

    def _fine_mask(self, e: dict, spec: dict) -> Optional[np.ndarray]:
        """Hair-accurate mask of the whole photo, or None when the service cannot answer.

        Only the part around the future frame is sent: the models see a fixed number of
        pixels, so a tighter box means finer hair. Outside it the u2net mask stays.
        """
        with self._matting_lock:
            if "fine" not in e:
                x1, y1, x2, y2 = e["bbox"]
                H, W = e["rgb"].shape[:2]
                fh = (y2 - e["crown_y"]) / spec["head_ratio"]
                fw = fh * spec["out_w"] / spec["out_h"]
                # Room for hair above a crown that u2net put too low, and for a head tilt
                spare = 0.06 + 0.5 * abs(np.sin(np.radians(e["tilt_deg"])))
                cx = 0.7 * e["nose"][0] + 0.3 * e["eye"][0]
                top = e["crown_y"] - fh * spec["crown_from_top"]
                box = (int(max(0, cx - fw * (0.5 + spare))), int(max(0, top - fh * spare)),
                       int(min(W, cx + fw * (0.5 + spare))), int(min(H, top + fh * (1 + spare))))
                alpha = self._ask_matting(e["rgb"][box[1]:box[3], box[0]:box[2]])
                if alpha is None:
                    return None  # not cached: the next turn tries again
                e["fine"] = (box, alpha)
            box, alpha = e["fine"]
        mask = e["mask"].copy()
        # The same clamp as in _segment: near-certain values become exactly 0 or 1
        mask[box[1]:box[3], box[0]:box[2]] = np.clip((alpha.astype(np.float32) / 255 - 0.02) / 0.96, 0, 1)
        return mask

    @staticmethod
    def _ask_matting(rgb: np.ndarray) -> Optional[np.ndarray]:
        start = time.time()
        try:
            ok, png = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            request = urllib.request.Request(f"{MATTING_URL}/matte", png.tobytes(),
                                             {"Content-Type": "image/png"})
            with urllib.request.urlopen(request, timeout=MATTING_TIMEOUT) as answer:
                alpha = cv2.imdecode(np.frombuffer(answer.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if alpha is None or alpha.shape != rgb.shape[:2]:
                raise ValueError("unexpected answer")
        except urllib.error.HTTPError as ex:
            try:
                reason = json.loads(ex.read()).get("error")
            except Exception:
                reason = str(ex)
            logger.warning(f"Matting service refused, using u2net: {reason}")
            return None
        except Exception as ex:
            logger.warning(f"Matting service unavailable, using u2net: {ex!r}")
            return None
        logger.info(f"Matting done in {time.time() - start:.1f}s, crop {rgb.shape[1]}x{rgb.shape[0]}")
        return alpha

    @staticmethod
    def _foreground(img: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Colours of the person without the old background mixed into half-transparent hair.

        Blur fusion (Forte, 2021), two passes. `img` 0..255, `alpha` HxWx1 in 0..1.
        """
        f = b = img
        for r in (91, 7):
            def blur(x):
                return cv2.blur(x, (r, r)).reshape(x.shape)
            share = blur(alpha)
            mean_f = blur(f * alpha) / (share + 1e-5)
            b = blur(b * (1 - alpha)) / (1 - share + 1e-5)
            f = np.clip(mean_f + alpha * (img - alpha * mean_f - (1 - alpha) * b), 0, 255)
        return f

    # -------------------------------------------------------------- correction

    @staticmethod
    def _correct(rgb: np.ndarray, bbox, brightness: float, contrast: float,
                 white_balance: float, light: float) -> np.ndarray:
        """Adjustments allowed on a document photo.

        `light` flattens the illumination field: the low-frequency luminance is
        divided out, which evens a side-lit face while leaving facial relief —
        and therefore identity — untouched. Everything here is global tone work;
        nothing alters features.
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        out = rgb.astype(np.float32)

        if white_balance > 0:
            # Estimated from the brightest neutral pixels OUTSIDE the face. Pulling
            # the face itself towards grey is what greys out the skin: skin is not
            # neutral, and forcing it to be removes exactly the warmth that makes a
            # portrait look alive.
            ref = out.copy()
            ref[y1:y2, x1:x2] = 0
            lum = ref.sum(axis=2)
            thr = np.percentile(lum[lum > 0], 99) if (lum > 0).any() else 0
            patch = ref[lum >= thr] if thr > 0 else np.empty((0, 3))
            if len(patch) >= 50:
                means = patch.mean(axis=0)
                gray = means.mean()
                gain = (1 - white_balance) + white_balance * gray / np.maximum(means, 1)
                out = np.clip(out * gain, 0, 255)

        if brightness:
            out = np.clip(out * (1.0 + brightness), 0, 255)

        if light > 0 or contrast:
            lab = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2LAB)
            L = lab[:, :, 0].astype(np.float32)
            if light > 0:
                sigma = max((x2 - x1) / 1.5, 25)
                illum = cv2.GaussianBlur(L, (0, 0), sigma)
                flat = L / np.maximum(illum, 1.0) * illum.mean()
                L = L * (1 - light) + flat * light
            if contrast:
                L = np.clip((L - 128.0) * (1.0 + contrast) + 128.0, 0, 255)
            lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)

        return out

    @staticmethod
    def measure_unevenness(rgb: np.ndarray, bbox) -> float:
        """Spread of the low-frequency luminance across the face, relative to its
        mean. Drives the default `light` and reports what is left after it."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB)
        L = lab[y1:y2, x1:x2, 0].astype(np.float32)
        field = cv2.GaussianBlur(L, (0, 0), max((x2 - x1) / 2.0, 15))
        return float((field.max() - field.min()) / max(field.mean(), 1.0))

    # ------------------------------------------------------------------ render

    def render(self, file_path: str, profile: str, *, brightness: float = 0.0,
               contrast: float = 0.0, white_balance: float = 0.0,
               light: Optional[float] = None, fix_head_tilt: bool = False,
               remove_background: bool = False) -> dict:
        """Produce the finished photo plus a measurement report.

        Order matters for speed: crop and downscale FIRST, correct after. The
        illumination blur uses a sigma proportional to the face, so running it on
        the full-resolution original means a ~1000px-sigma convolution over 12 MP
        — that alone took ~115 s. On the 684x883 crop the whole render is ~1 s,
        and the field being estimated is low-frequency anyway, so nothing is lost.

        `light=None` picks a strength from the measured unevenness, capped — a
        fixed high value flattens natural shading and looks wrong.

        `remove_background` is off by default: the mask is needed for the crown
        either way, but the replacement takes the matting service about 45 s on
        the first turn, so it is done only when asked for.
        """
        spec = get_spec(profile)
        if not spec:
            raise DocumentPhotoError(f"Неизвестный профиль: {profile}")

        e = self._analyze(file_path)
        rgb, mask = e["rgb"], e["mask"]
        x1, y1, x2, y2 = e["bbox"]
        eye, nose, crown = e["eye"], e["nose"], e["crown_y"]
        fine = self._fine_mask(e, spec) if remove_background else None
        if fine is not None:
            mask = fine
            crown = self._crown_y(mask, e["bbox"], nose)
        H, W = rgb.shape[:2]
        bg = np.array(spec["background_rgb"], dtype=np.float32)

        if fix_head_tilt and abs(e["tilt_deg"]) > 0.5:
            m = cv2.getRotationMatrix2D(tuple(eye.astype(float)), e["tilt_deg"], 1.0)
            rgb = cv2.warpAffine(rgb, m, (W, H), flags=cv2.INTER_LINEAR,
                                 borderValue=tuple(int(v) for v in bg))
            mask = cv2.warpAffine(mask, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            # The landmarks must follow the pixels, or the crop is centred on
            # where the face used to be.
            def _tp(pt):
                return m @ np.array([pt[0], pt[1], 1.0])
            nose = _tp(nose)
            corners = np.array([_tp(pt) for pt in
                                ((x1, y1), (x2, y1), (x1, y2), (x2, y2))])
            x1, y1 = corners.min(axis=0)
            x2, y2 = corners.max(axis=0)
            crown = self._crown_y(mask, (x1, y1, x2, y2), nose)

        # Geometry: crown-to-chin sets the scale and the crown sets the vertical
        # position, which is what pins both of the editor's guides at once. The
        # nose (not the bbox centre) sets the horizontal one — on a slightly
        # turned head the bbox centre drifts off the face axis.
        head = y2 - crown
        frame_h = head / spec["head_ratio"]
        frame_w = frame_h * spec["out_w"] / spec["out_h"]
        top = crown - frame_h * spec["crown_from_top"]
        cx = 0.7 * nose[0] + 0.3 * eye[0]
        left = cx - frame_w / 2.0

        fh, fw = int(round(frame_h)), int(round(frame_w))
        crop = np.full((fh, fw, 3), bg, np.float32)
        crop_mask = np.zeros((fh, fw), np.float32)
        L, T = int(round(left)), int(round(top))
        sx1, sy1 = max(0, L), max(0, T)
        sx2, sy2 = min(W, L + fw), min(H, T + fh)
        if sx2 > sx1 and sy2 > sy1:
            crop[sy1 - T:sy2 - T, sx1 - L:sx2 - L] = rgb[sy1:sy2, sx1:sx2]
            crop_mask[sy1 - T:sy2 - T, sx1 - L:sx2 - L] = mask[sy1:sy2, sx1:sx2]
        out_of_frame = L < 0 or T < 0 or L + fw > W or T + fh > H

        ow, oh = spec["out_w"], spec["out_h"]
        small = cv2.resize(crop.astype(np.uint8), (ow, oh), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(crop_mask, (ow, oh), interpolation=cv2.INTER_AREA)
        k = oh / frame_h
        sbox = (max(0, (x1 - left) * k), max(0, (y1 - top) * k),
                min(ow, (x2 - left) * k), min(oh, (y2 - top) * k))

        uneven_before = self.measure_unevenness(small, sbox)
        auto_light = light is None
        if auto_light:
            light = float(np.clip(uneven_before * 1.5, 0.0, 0.6))

        corrected = self._correct(small, sbox, brightness, contrast, white_balance, light) \
            if any((brightness, contrast, white_balance, light)) else small.astype(np.float32)

        if remove_background:
            a = small_mask[..., None]
            if fine is not None:
                corrected = self._foreground(corrected.astype(np.float32), a)
            corrected = corrected * a + bg * (1 - a)
        out = np.clip(corrected, 0, 255).astype(np.uint8)

        ok, buf = cv2.imencode(".jpg", out[:, :, ::-1],
                               [cv2.IMWRITE_JPEG_QUALITY, spec["quality"]])
        if not ok:
            raise DocumentPhotoError("Не удалось закодировать результат")
        jpeg = buf.tobytes()

        head_pct = float(head / frame_h)
        top_margin_mm = float((crown - top) / frame_h * spec["print_mm"][1])
        # float()/bool() are not cosmetic: these derive from numpy scalars, and a
        # np.float32/np.bool_ in the report makes the whole API response
        # unserialisable.
        chin_from_bottom_mm = float((top + frame_h - y2) / frame_h * spec["print_mm"][1])
        eye_from_bottom = float((top + frame_h - eye[1]) / frame_h)
        # Only where background is actually expected: the shoulders legitimately
        # reach the bottom corners, so sampling the full border understates it.
        border = np.vstack([out[:8, :].reshape(-1, 3),
                            out[:int(oh * 0.5), :8].reshape(-1, 3),
                            out[:int(oh * 0.5), -8:].reshape(-1, 3)]).astype(np.float32)
        # Two independent properties, and conflating them mislabels a perfectly
        # even beige wall as "uneven": whiteness is how close the background is to
        # the required colour, spread is how much it varies (shadows, gradient).
        bg_white = float((np.abs(border - np.array(spec["background_rgb"])).sum(1) < 25).mean())
        bg_spread = float(border.std(axis=0).mean())

        return {
            "jpeg": jpeg,
            "spec": profile,
            "params": {
                "brightness": brightness, "contrast": contrast,
                "white_balance": white_balance, "light": light,
                "light_auto": auto_light, "fix_head_tilt": fix_head_tilt,
                "remove_background": remove_background,
            },
            "report": {
                "faces_found": e["face_count"],
                "head_ratio": round(head_pct, 3),
                "head_mm": round(head_pct * spec["print_mm"][1], 1),
                "head_in_spec": bool(spec["head_ratio_min"] <= head_pct <= spec["head_ratio_max"]),
                "top_margin_mm": round(top_margin_mm, 1),
                "chin_from_bottom_mm": round(chin_from_bottom_mm, 1),
                "eye_from_bottom": round(eye_from_bottom, 3),
                "light_unevenness": round(self.measure_unevenness(out, sbox), 3),
                "light_unevenness_before": round(uneven_before, 3),
                "tilt_deg": round(float(e["tilt_deg"]), 1),
                "background_removed": bool(remove_background),
                "hair_kept": bool(fine is not None),
                "background_whiteness": round(bg_white, 3),
                "background_spread": round(bg_spread, 1),
                "background_even": bool(bg_spread < 10),
                "out_of_frame": out_of_frame,
                "bytes": len(jpeg),
                "size_ok": len(jpeg) <= spec["max_bytes"],
                "output": f"{ow}x{oh}",
            },
        }

    @staticmethod
    def warnings_from(report: dict, spec_key: str) -> list:
        """Problems the geometry can see. Expression, glasses and gaze are for
        the vision model — this only reports what is measurable."""
        spec = get_spec(spec_key)
        w = []
        if report["faces_found"] > 1:
            w.append(f"на фото {report['faces_found']} лица — для документа нужен один человек")
        if not report["head_in_spec"]:
            w.append(
                f"голова занимает {report['head_ratio']*100:.0f}% кадра "
                f"(норма {spec['head_ratio_min']*100:.0f}–{spec['head_ratio_max']*100:.0f}%)"
            )
        if report.get("top_margin_mm", 99) < 2.0:
            w.append(f"над головой всего {report['top_margin_mm']} мм — макушка почти у края")
        if report.get("light_unevenness", 0) > 0.28:
            w.append("свет на лице всё ещё заметно неравномерный — можно поднять выравнивание")
        if abs(report["tilt_deg"]) > 3:
            w.append(f"голова наклонена на {report['tilt_deg']:+.1f}° — можно выровнять")
        if report["out_of_frame"]:
            w.append("кадр выходит за границы исходника — поля добиты фоном, проверьте край")
        _swap = "могу заменить фон на белый, если попросишь — волосы сохранятся, займёт около минуты"
        if report.get("background_removed") and not report.get("hair_kept"):
            w.append("точный вырез волос сейчас недоступен, фон заменён упрощённо и волосы могли "
                     "пострадать — лучше повторить замену фона чуть позже")
        elif report.get("background_removed"):
            if report.get("background_whiteness", 1) < 0.6:
                w.append("фон заменён, но у края остаётся ореол — проверьте контур волос")
        elif not report.get("background_even", True):
            w.append(f"фон на фото неоднородный или с тенями — для документа нужен ровный фон; {_swap}")
        elif report.get("background_whiteness", 1) < 0.6:
            w.append(f"фон ровный, но не белый — по требованиям он должен быть белым; {_swap}")
        if not report["size_ok"]:
            w.append("файл больше допустимого размера")
        return w
