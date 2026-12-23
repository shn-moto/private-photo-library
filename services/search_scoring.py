"""Turning raw search scores into something a person can read, and hiding repeats."""

from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

# How often a photo with this SigLIP probability really shows what was asked: 178 photos
# looked at by eye on 2026-12-23, five queries, so read it as +-10 points. The raw
# probability is far too modest to show: at 0.02 half of the photos are right.
_LOG10_P = np.array([-4.0, -3.0, -2.25, -1.75, -1.25, -0.75, -0.25])
_SHARE_RIGHT = np.array([0.02, 0.12, 0.30, 0.50, 0.65, 0.82, 0.97])

# The same for Mistral, straight from the cosine. PRELIMINARY: 12 queries judged by eye on
# 2026-12-23 in a pool of 2.5k photos.
_MISTRAL_COSINE = np.array([0.09, 0.16, 0.187, 0.20, 0.214, 0.24, 0.27])
_MISTRAL_SHARE = np.array([0.02, 0.25, 0.50, 0.68, 0.76, 0.90, 0.97])

# Default floor of a text search: about probability 0.003, where 3 photos of 4 are wrong
DEFAULT_MIN_CONFIDENCE = 0.20

# Same shot again: nearly identical at any time (copies, HEIC + JPEG), or quite similar
# within minutes (bursts). Unrelated photos reach 0.90 in 0.007% of pairs, 0.95 in none
# of 200k; neighbours taken within 3 seconds reach 0.90 in 94%.
# (copy, burst) per model whose vectors are compared.
REPEAT_COSINES = {"SigLIP": (0.97, 0.90), "Mistral": (0.97, 0.90)}
BURST_SECONDS = 300


def mistral_confidence(cosine: np.ndarray) -> np.ndarray:
    """Expected share of right photos for a Mistral text-photo cosine, 0..1."""
    return np.interp(np.asarray(cosine, dtype=np.float64), _MISTRAL_COSINE, _MISTRAL_SHARE)


def siglip_confidence(probability: np.ndarray) -> np.ndarray:
    """Expected share of right photos for a SigLIP probability, 0..1."""
    log_p = np.log10(np.maximum(np.asarray(probability, dtype=np.float64), 1e-12))
    return np.interp(log_p, _LOG10_P, _SHARE_RIGHT)


def group_repeats(image_ids: Sequence[int], vectors: Dict[int, np.ndarray],
                  dates: Dict[int, Optional[datetime]], model: str = "SigLIP") -> Dict[int, int]:
    """{photo: the better ranked photo it repeats}, for a ranked list.

    Everything is compared with the first photo of a group only, so a long series
    cannot drift from one scene to another.
    """
    copy_cosine, burst_cosine = REPEAT_COSINES[model]
    leaders: List[int] = []
    leader_matrix = None
    repeats: Dict[int, int] = {}
    for image_id in image_ids:
        vector = vectors.get(image_id)
        if vector is None:
            continue
        if leaders:
            cosines = leader_matrix[:len(leaders)] @ vector
            for i in np.argsort(-cosines):
                if cosines[i] < burst_cosine:
                    break
                a, b = dates.get(image_id), dates.get(leaders[i])
                near = a is not None and b is not None and abs((a - b).total_seconds()) <= BURST_SECONDS
                if cosines[i] >= copy_cosine or near:
                    repeats[image_id] = leaders[i]
                    break
            if image_id in repeats:
                continue
        else:
            leader_matrix = np.empty((len(image_ids), len(vector)), dtype=np.float32)
        leader_matrix[len(leaders)] = vector
        leaders.append(image_id)
    return repeats
