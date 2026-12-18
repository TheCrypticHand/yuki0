"""Shared runtime helpers for the from-scratch and open-weight tracks.

Nothing in this package reads a fixed machine path. Callers pass directories,
and hardware detection inspects the current process at runtime.
"""

from lmkit.hardware import HardwareInfo, detect_hardware, memory_bucket, resolve_precision
from lmkit.schedule import cosine_warmup_lr

__all__ = [
    "HardwareInfo",
    "cosine_warmup_lr",
    "detect_hardware",
    "memory_bucket",
    "resolve_precision",
]
