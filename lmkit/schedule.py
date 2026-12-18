"""Learning-rate schedules with no dependency beyond the standard library."""

from __future__ import annotations

import math


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Cosine decay after a linear warmup.

    ``step`` is the zero-based optimizer step about to run. During warmup the
    rate climbs from ``base_lr / warmup_steps`` to ``base_lr``. After that it
    cosine-decays to ``base_lr * min_lr_ratio`` at the final step.
    """

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be >= 0")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")
    if base_lr < 0:
        raise ValueError("base_lr must be >= 0")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")

    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)

    remain = total_steps - warmup_steps
    if remain <= 1:
        return base_lr * min_lr_ratio
    progress = float(step - warmup_steps) / float(remain - 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
