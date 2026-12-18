"""QLoRA configuration for 8 GB Turing GPUs and larger cards.

The RTX 2080 Super profile forces FP16 (no native BF16), NF4 4-bit loading,
``paged_adamw_8bit``, and gradient checkpointing. Sequence length and LoRA
rank scale down for 7B-class models so the optimizer state fits in 8 GB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lmkit.hardware import PROFILES, PRECISIONS, HardwareInfo, memory_bucket

LLAMA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ATTN_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

_SIZE_KEYS: tuple[tuple[str, str], ...] = (
    ("0.5b", "1.5b"),
    ("1.5b", "1.5b"),
    ("1.8b", "1.5b"),
    ("1b", "1.5b"),
    ("2b", "3b"),
    ("3b", "3b"),
    ("4b", "3b"),
    ("7b", "7b"),
    ("8b", "7b"),
    ("9b", "7b"),
    ("13b", "7b"),
    ("14b", "7b"),
)


@dataclass(frozen=True)
class _SizeDefaults:
    seq_len: int
    grad_accum: int
    lora_r: int
    lora_alpha: int
    lr: float
    attn_only: bool


# (parameter bucket, VRAM bucket) -> defaults. Batch size stays 1; raise it
# yourself only after a short run fits.
_QLORA_DEFAULTS: dict[tuple[str, str], _SizeDefaults] = {
    ("1.5b", "8gb"): _SizeDefaults(1024, 8, 16, 32, 2e-4, False),
    ("3b", "8gb"): _SizeDefaults(512, 16, 16, 32, 2e-4, False),
    ("7b", "8gb"): _SizeDefaults(384, 32, 8, 16, 1.5e-4, True),
    ("1.5b", "12gb"): _SizeDefaults(1536, 4, 16, 32, 2e-4, False),
    ("3b", "12gb"): _SizeDefaults(1024, 8, 16, 32, 2e-4, False),
    ("7b", "12gb"): _SizeDefaults(512, 16, 16, 32, 1.5e-4, False),
    ("1.5b", "16gb"): _SizeDefaults(2048, 4, 16, 32, 2e-4, False),
    ("3b", "16gb"): _SizeDefaults(1536, 4, 16, 32, 2e-4, False),
    ("7b", "16gb"): _SizeDefaults(768, 8, 16, 32, 1.5e-4, False),
    ("1.5b", "24gb"): _SizeDefaults(2048, 2, 16, 32, 2e-4, False),
    ("3b", "24gb"): _SizeDefaults(2048, 4, 16, 32, 2e-4, False),
    ("7b", "24gb"): _SizeDefaults(1024, 4, 16, 32, 1.5e-4, False),
    ("1.5b", "cpu"): _SizeDefaults(256, 4, 8, 16, 2e-4, False),
    ("3b", "cpu"): _SizeDefaults(256, 4, 8, 16, 2e-4, False),
    ("7b", "cpu"): _SizeDefaults(128, 8, 8, 16, 1e-4, True),
}


@dataclass
class QLoRAConfig:
    model_name: str
    data: Path
    output: Path
    profile: str = "auto"
    precision: str = "auto"
    device: str | None = None
    load_in_4bit: bool | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    seq_len: int | None = None
    lr: float | None = None
    epochs: float = 1.0
    max_steps: int = -1
    lora_r: int | None = None
    lora_alpha: int | None = None
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] | None = None
    grad_checkpoint: bool | None = None
    optim: str | None = None
    warmup_ratio: float = 0.03
    save_every: int = 50
    logging_steps: int = 10
    seed: int = 42
    overwrite: bool = False
    trust_remote_code: bool = False
    local_files_only: bool = False
    grad_clip: float = 1.0
    num_workers: int = 0
    cuda_index: int | None = None
    vram_gb: float | None = None
    ram_gb: float | None = None


@dataclass(frozen=True)
class ResolvedQLoRA:
    model_name: str
    size_bucket: str
    memory_bucket: str
    precision: str
    fp16: bool
    bf16: bool
    load_in_4bit: bool
    batch_size: int
    grad_accum: int
    seq_len: int
    lr: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]
    grad_checkpoint: bool
    optim: str
    warmup_ratio: float
    epochs: float
    max_steps: int
    save_every: int
    logging_steps: int
    grad_clip: float
    notes: tuple[str, ...]


def infer_size_bucket(model_name: str) -> str:
    """Map a model id such as ``Qwen/Qwen2.5-3B-Instruct`` onto ``1.5b``, ``3b``, or ``7b``."""

    lowered = model_name.lower().replace("_", "-")
    for key, bucket in sorted(_SIZE_KEYS, key=lambda item: len(item[0]), reverse=True):
        if key in lowered:
            return bucket
    return "3b"


def validate_qlora_config(cfg: QLoRAConfig) -> None:
    if not cfg.model_name.strip():
        raise ValueError("model_name must not be empty")
    if cfg.profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if cfg.profile == "rtx_2080_super" and cfg.precision == "bf16":
        raise ValueError(
            "The RTX 2080 Super is Turing (compute capability 7.5) and has no native BF16. Use fp16."
        )
    data = Path(cfg.data)
    if not data.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {data}")
    if cfg.epochs <= 0:
        raise ValueError("epochs must be positive")
    if cfg.max_steps == 0 or cfg.max_steps < -1:
        raise ValueError("max_steps must be -1 (use epochs) or a positive step cap")
    if cfg.batch_size is not None and cfg.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if cfg.grad_accum is not None and cfg.grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    if cfg.seq_len is not None and cfg.seq_len < 8:
        raise ValueError("seq_len must be >= 8")
    if cfg.lora_r is not None and cfg.lora_r < 1:
        raise ValueError("lora_r must be >= 1")
    if cfg.lora_alpha is not None and cfg.lora_alpha < 1:
        raise ValueError("lora_alpha must be >= 1")
    if not 0.0 <= cfg.lora_dropout < 1.0:
        raise ValueError("lora_dropout must be in [0, 1)")
    if not 0.0 <= cfg.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if cfg.grad_clip < 0:
        raise ValueError("grad_clip must be >= 0")
    if cfg.optim not in {None, "auto", "paged_adamw_8bit", "adamw_torch"}:
        raise ValueError("optim must be auto, paged_adamw_8bit, or adamw_torch")
    if cfg.num_workers < 0:
        raise ValueError("num_workers must be >= 0")
    if cfg.save_every < 1 or cfg.logging_steps < 1:
        raise ValueError("save_every and logging_steps must be >= 1")


def resolve_qlora(cfg: QLoRAConfig, hardware: HardwareInfo) -> ResolvedQLoRA:
    """Fill every training knob from the model name, profile, and detected hardware."""

    validate_qlora_config(cfg)
    notes: list[str] = []
    size_bucket = infer_size_bucket(cfg.model_name)
    mem_bucket = memory_bucket(hardware.vram_gb, hardware.device_type, hardware.profile)
    defaults = _QLORA_DEFAULTS[(size_bucket, mem_bucket)]

    if cfg.load_in_4bit is True and hardware.device_type != "cuda":
        raise ValueError("4-bit NF4 QLoRA requires an NVIDIA GPU with bitsandbytes.")
    if cfg.load_in_4bit is None:
        if hardware.profile == "rtx_2080_super" and hardware.device_type != "cuda":
            raise ValueError(
                "Profile rtx_2080_super uses 4-bit NF4 QLoRA and requires an NVIDIA GPU. "
                "The from-scratch track runs on CPU. Pass --no-4bit only for a full-precision LoRA on a small model."
            )
        load_in_4bit = hardware.device_type == "cuda"
    else:
        load_in_4bit = cfg.load_in_4bit

    if load_in_4bit:
        notes.append("Loading the base model as NF4 (double quant) with FP16 compute on Turing, or BF16 compute on Ampere+.")
    else:
        notes.append("4-bit loading is off. Full-precision LoRA needs much more memory than NF4 QLoRA.")

    optim = cfg.optim
    if optim in {None, "auto"}:
        optim = "paged_adamw_8bit" if load_in_4bit else "adamw_torch"
    if optim == "paged_adamw_8bit" and hardware.device_type != "cuda":
        raise ValueError("paged_adamw_8bit requires CUDA and bitsandbytes. Use --optim adamw_torch.")

    use_fp16 = hardware.precision == "fp16" and hardware.device_type in {"cuda", "mps"}
    use_bf16 = hardware.precision == "bf16" and hardware.device_type == "cuda"
    if hardware.profile == "rtx_2080_super" and hardware.device_type == "cuda":
        notes.append(
            "RTX 2080 Super profile: fp16=True, bf16=False, paged_adamw_8bit, "
            "gradient checkpointing, batch 1."
        )
        if size_bucket == "7b":
            notes.append(
                "7B on 8 GB is tight. Defaults are seq 384, grad accum 32, LoRA rank 8, attention modules only. "
                "Prefer a 1.5B-3B model such as Qwen2.5-3B-Instruct if a step runs out of memory."
            )
        elif size_bucket == "3b":
            notes.append("3B NF4 is the comfortable fit for 8 GB. Default sequence length is 512.")

    targets = cfg.target_modules
    if targets is None:
        targets = ATTN_TARGETS if defaults.attn_only else LLAMA_TARGETS
    if defaults.attn_only and cfg.target_modules is None:
        notes.append("LoRA targets are attention projections only, to keep Adam state inside 8 GB.")

    return ResolvedQLoRA(
        model_name=cfg.model_name,
        size_bucket=size_bucket,
        memory_bucket=mem_bucket,
        precision=hardware.precision,
        fp16=use_fp16,
        bf16=use_bf16,
        load_in_4bit=load_in_4bit,
        batch_size=cfg.batch_size if cfg.batch_size is not None else 1,
        grad_accum=cfg.grad_accum if cfg.grad_accum is not None else defaults.grad_accum,
        seq_len=cfg.seq_len if cfg.seq_len is not None else defaults.seq_len,
        lr=cfg.lr if cfg.lr is not None else defaults.lr,
        lora_r=cfg.lora_r if cfg.lora_r is not None else defaults.lora_r,
        lora_alpha=cfg.lora_alpha if cfg.lora_alpha is not None else defaults.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=tuple(targets),
        grad_checkpoint=True if cfg.grad_checkpoint is None else cfg.grad_checkpoint,
        optim=optim,
        warmup_ratio=cfg.warmup_ratio,
        epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        save_every=cfg.save_every,
        logging_steps=cfg.logging_steps,
        grad_clip=cfg.grad_clip,
        notes=tuple(notes),
    )
