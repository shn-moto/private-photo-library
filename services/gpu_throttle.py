"""Gentle mode for the GPU while indexing.

Indexing used to keep the card at 100 % for as long as it ran. Here the work is
done in short bursts: after each burst the thread sleeps so that the GPU is busy
about GPU_DUTY_PCT of the time, and waits longer when the card is hot.
"""

import logging
import subprocess
import threading
import time
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)

_TEMP_CHECK_SEC = 5       # nvidia-smi is a new process each time: not on every burst
_COOL_BY = 5              # after GPU_TEMP_LIMIT is hit, wait until it is this much cooler
_MAX_COOL_WAIT_SEC = 30   # per burst: indexing slows down, it never hangs (a stop request waits this long)

_lock = threading.Lock()
_last_check = 0.0


def burst_size(batch_len: int) -> int:
    """How many images go through the model in one burst."""
    if settings.GPU_DUTY_PCT >= 100:
        return max(1, batch_len)
    return max(1, settings.GPU_BURST_SIZE)


def read_temperature() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL)
        return int(out.decode().split()[0])
    except Exception:
        return None


def rest(busy_sec: float) -> None:
    """Call after a burst that kept the GPU busy for busy_sec."""
    duty = max(5, min(100, settings.GPU_DUTY_PCT))
    if duty < 100:
        time.sleep(busy_sec * (100 - duty) / duty)
    _cool_down()


def _cool_down() -> None:
    global _last_check
    limit = settings.GPU_TEMP_LIMIT
    if limit <= 0:
        return
    with _lock:
        if time.monotonic() - _last_check < _TEMP_CHECK_SEC:
            return
        start = time.monotonic()
        first = temp = read_temperature()
        if temp is not None and temp >= limit:
            while (temp is not None and temp > limit - _COOL_BY
                   and time.monotonic() - start < _MAX_COOL_WAIT_SEC):
                time.sleep(2)
                temp = read_temperature()
            logger.info(f"GPU {first}°C >= {limit}°C: paused {time.monotonic() - start:.0f}s, now {temp}°C")
        _last_check = time.monotonic()
