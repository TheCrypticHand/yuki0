"""Model presets sized for an 8 GB GPU, plus larger-VRAM and CPU alternatives.

Parameter counts (tied embeddings):

- tiny:   15,735,168
- small:  50,868,736
- medium: 125,264,640

Training defaults for the ``8gb`` bucket match an RTX 2080 Super. They are
starting points: if a run runs out of memory, lower ``--seq-len`` first.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from lmkit.hardware import HardwareInfo, memory_bucket


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_seq_len: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0
    pad_id: int | None = 0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.n_layers <= 0 or self.d_model <= 0 or self.d_ff <= 0 or self.max_seq_len <= 0:
            raise ValueError("n_layers, d_model, d_ff, and max_seq_len must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got {head_dim}")
        if self.dropout < 0 or self.dropout >= 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.pad_id is not None and not 0 <= self.pad_id < self.vocab_size:
            raise ValueError("pad_id is outside the vocabulary")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class TrainDefaults:
    batch_size: int
    grad_accum: int
    seq_len: int
    lr: float
    grad_checkpoint: bool
    warmup_ratio: float = 0.03


def estimate_parameters(config: ModelConfig) -> int:
    """Count parameters the same way ``TransformerLM`` allocates them.

    Tied input and output embeddings are counted once. RMSNorm scales are included.
    """

    d_model = config.d_model
    head_dim = config.head_dim
    kv_dim = config.n_kv_heads * head_dim
    q_params = d_model * (config.n_heads * head_dim)
    k_params = d_model * kv_dim
    v_params = d_model * kv_dim
    o_params = (config.n_heads * head_dim) * d_model
    attention = q_params + k_params + v_params + o_params
    feed_forward = 3 * d_model * config.d_ff
    norms = 2 * d_model
    per_layer = attention + feed_forward + norms
    embeddings = config.vocab_size * d_model
    final_norm = d_model
    output = 0 if config.tie_embeddings else config.vocab_size * d_model
    return embeddings + config.n_layers * per_layer + final_norm + output


# Vocabulary sizes are the tokenizer targets. The model is built with the
# tokenizer's actual vocab, which can be smaller if the corpus is tiny.
PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        vocab_size=8192,
        d_model=384,
        n_layers=8,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1024,
        max_seq_len=512,
    ),
    "small": ModelConfig(
        vocab_size=16384,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=4,
        d_ff=1792,
        max_seq_len=512,
    ),
    "medium": ModelConfig(
        vocab_size=32000,
        d_model=768,
        n_layers=16,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        max_seq_len=512,
    ),
}

# (preset, memory bucket) -> defaults. Buckets come from lmkit.hardware.memory_bucket.
_TRAIN_DEFAULTS: dict[tuple[str, str], TrainDefaults] = {
    ("tiny", "8gb"): TrainDefaults(8, 4, 512, 3e-4, False),
    ("small", "8gb"): TrainDefaults(2, 8, 512, 3e-4, True),
    ("medium", "8gb"): TrainDefaults(1, 16, 512, 2e-4, True),
    ("tiny", "12gb"): TrainDefaults(8, 4, 768, 3e-4, False),
    ("small", "12gb"): TrainDefaults(4, 4, 768, 3e-4, True),
    ("medium", "12gb"): TrainDefaults(1, 8, 768, 2e-4, True),
    ("tiny", "16gb"): TrainDefaults(16, 2, 1024, 3e-4, False),
    ("small", "16gb"): TrainDefaults(4, 4, 1024, 3e-4, False),
    ("medium", "16gb"): TrainDefaults(2, 8, 768, 2e-4, True),
    ("tiny", "24gb"): TrainDefaults(32, 1, 1024, 3e-4, False),
    ("small", "24gb"): TrainDefaults(8, 2, 1024, 3e-4, False),
    ("medium", "24gb"): TrainDefaults(4, 4, 1024, 2e-4, True),
    ("tiny", "cpu"): TrainDefaults(4, 1, 128, 3e-4, False),
    ("small", "cpu"): TrainDefaults(2, 2, 128, 3e-4, True),
    ("medium", "cpu"): TrainDefaults(1, 2, 64, 2e-4, True),
}


def preset_names() -> tuple[str, ...]:
    return tuple(PRESETS)


def build_model_config(
    preset: str,
    vocab_size: int,
    max_seq_len: int,
    dropout: float,
    pad_id: int | None,
) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {preset_names()}.")
    return replace(
        PRESETS[preset],
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        dropout=dropout,
        pad_id=pad_id,
    )


def resolve_train_defaults(preset: str, hardware: HardwareInfo) -> TrainDefaults:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {preset_names()}.")
    bucket = memory_bucket(hardware.vram_gb, hardware.device_type, hardware.profile)
    try:
        return _TRAIN_DEFAULTS[(preset, bucket)]
    except KeyError as exc:
        raise KeyError(f"No training defaults for preset {preset!r} and bucket {bucket!r}") from exc
