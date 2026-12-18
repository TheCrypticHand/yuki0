"""Refusal-direction abliteration.

Refusals in many chat models are mediated by a single residual-stream direction
(Arditi et al., 2024). This module estimates that direction, per layer, as the
difference between mean last-token residuals on harmful prompts and on harmless
prompts, then orthogonalizes the projections that write the residual stream:

    W_out  <-  W_out  -  r_hat (r_hat^T W_out)

so those layers can no longer add a component along ``r_hat``. Embeddings and
the LM head are optional and use the column form, because for those matrices
the residual axis is the last dimension:

    W      <-  W  -  (W r_hat) r_hat^T

The loader keeps an 8 GB GPU inside a memory cap and spills the rest of a 3B
or 7B FP16 model onto system RAM (a 32 GB machine can hold a 7B FP16 model,
about 14 GB of weights). Activations are reduced online to a running mean, so
prompt batches are not stored.

The math and the synthetic transformer do not import ``transformers``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lmkit.cli import configure_stdio
from lmkit.files import ensure_empty_or_overwrite, save_json
from lmkit.hardware import DEVICES, PRECISIONS, PROFILES, HardwareInfo, detect_hardware

_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}


@dataclass(frozen=True)
class RefusalDirection:
    vector: torch.Tensor
    strength: float
    layer: int | None = None


@dataclass(frozen=True)
class LoadPlan:
    strategy: str
    dtype: str
    max_memory: dict[str, str] | None
    estimated_weight_gib: float
    notes: tuple[str, ...]


def _as_rows(values: torch.Tensor) -> torch.Tensor:
    if values.ndim == 1:
        return values.detach().float().unsqueeze(0)
    if values.ndim != 2:
        raise ValueError(f"Activations must have shape [D] or [N, D], got {tuple(values.shape)}")
    return values.detach().float()


def unit_vector(direction: torch.Tensor) -> torch.Tensor | None:
    vector = direction.detach().float().reshape(-1)
    norm = torch.linalg.vector_norm(vector)
    if float(norm) < 1e-8:
        return None
    return vector / norm


def refusal_direction(harmful: torch.Tensor, harmless: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return ``(unit direction, pre-normalization strength)``.

    A zero difference returns a zero vector and strength 0 instead of NaN.
    """

    difference = _as_rows(harmful).mean(dim=0) - _as_rows(harmless).mean(dim=0)
    strength = float(torch.linalg.vector_norm(difference))
    if strength < 1e-8:
        return torch.zeros_like(difference), 0.0
    return difference / strength, strength


def orthogonalize_output_rows(weight: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove ``direction`` from the output axis of ``weight`` shaped ``[out, in]``."""

    direction_unit = unit_vector(direction)
    if direction_unit is None:
        return weight
    if direction_unit.numel() != weight.shape[0]:
        raise ValueError(
            f"Direction length {direction_unit.numel()} does not match output dim {weight.shape[0]}"
        )
    as_float = weight.detach().float()
    # r (r^T W) == outer(r, r @ W)
    return as_float - torch.outer(direction_unit, direction_unit @ as_float)


def orthogonalize_input_cols(weight: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove ``direction`` from the last axis of ``weight`` shaped ``[out, in]``."""

    direction_unit = unit_vector(direction)
    if direction_unit is None:
        return weight
    if direction_unit.numel() != weight.shape[-1]:
        raise ValueError(
            f"Direction length {direction_unit.numel()} does not match input dim {weight.shape[-1]}"
        )
    as_float = weight.detach().float()
    # (W r) r^T
    return as_float - torch.outer(as_float @ direction_unit, direction_unit)


def project_out(hidden: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Subtract the component of ``hidden`` along ``direction`` (inference-time ablation)."""

    direction_unit = unit_vector(direction)
    if direction_unit is None:
        return hidden
    aligned = direction_unit.to(device=hidden.device, dtype=hidden.dtype)
    coefficient = (hidden * aligned).sum(dim=-1, keepdim=True)
    return hidden - coefficient * aligned


def _copy_weight(module: nn.Module, updated: torch.Tensor) -> None:
    module.weight.data.copy_(updated.to(dtype=module.weight.dtype))


def _orthogonalize_output_module(module: nn.Module, direction: torch.Tensor) -> None:
    if module.__class__.__name__ == "Conv1D":
        weight = module.weight.data
        direction_unit = unit_vector(direction)
        if direction_unit is None:
            return
        if direction_unit.numel() != weight.shape[1]:
            raise ValueError(
                f"Conv1D output dim {weight.shape[1]} does not match direction {direction_unit.numel()}"
            )
        as_float = weight.detach().float()
        direction_unit = direction_unit.to(device=as_float.device)
        updated = as_float - torch.outer(as_float @ direction_unit, direction_unit)
        weight.copy_(updated.to(dtype=weight.dtype))
        return
    updated = orthogonalize_output_rows(module.weight.data, direction.to(device=module.weight.device))
    _copy_weight(module, updated)
    bias = getattr(module, "bias", None)
    if bias is not None:
        direction_unit = unit_vector(direction)
        if direction_unit is None:
            return
        as_float = bias.data.detach().float()
        direction_unit = direction_unit.to(device=as_float.device)
        if direction_unit.numel() == as_float.numel():
            bias.data.copy_((as_float - direction_unit * torch.dot(direction_unit, as_float)).to(bias.dtype))


def _orthogonalize_input_module(module: nn.Module, direction: torch.Tensor) -> None:
    updated = orthogonalize_input_cols(module.weight.data, direction.to(device=module.weight.device))
    _copy_weight(module, updated)


def _is_linearish(module: object) -> bool:
    return isinstance(module, nn.Linear) or (module is not None and module.__class__.__name__ == "Conv1D")


def find_layers(model: nn.Module) -> nn.ModuleList:
    inner = getattr(model, "model", None)
    if inner is not None and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return inner.layers
    if isinstance(getattr(model, "layers", None), nn.ModuleList):
        return model.layers
    transformer = getattr(model, "transformer", None)
    if transformer is not None and isinstance(getattr(transformer, "h", None), nn.ModuleList):
        return transformer.h
    raise TypeError(
        "Unsupported model structure. Expected model.layers (LLaMA, Qwen, Mistral, Gemma) "
        "or transformer.h (GPT-2)."
    )


def find_token_embedding(model: nn.Module) -> nn.Embedding | None:
    for attribute in ("embed_tokens", "wte", "tok_embed"):
        for module in model.modules():
            candidate = getattr(module, attribute, None)
            if isinstance(candidate, nn.Embedding):
                return candidate
    embeddings = [module for module in model.modules() if isinstance(module, nn.Embedding)]
    if not embeddings:
        return None
    return max(embeddings, key=lambda item: item.num_embeddings)


def find_lm_head(model: nn.Module) -> nn.Module | None:
    for attribute in ("lm_head",):
        candidate = getattr(model, attribute, None)
        if candidate is not None and hasattr(candidate, "weight"):
            return candidate
    return None


def layer_write_modules(layer: nn.Module) -> list[nn.Module]:
    """Return the attention and MLP projections that write the residual stream."""

    found: list[nn.Module] = []
    attention = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
    mlp = getattr(layer, "mlp", None)
    if attention is not None:
        for name in ("o_proj", "out_proj", "c_proj", "dense"):
            candidate = getattr(attention, name, None)
            if _is_linearish(candidate):
                found.append(candidate)
                break
    if mlp is not None:
        for name in ("down_proj", "c_proj", "fc2"):
            candidate = getattr(mlp, name, None)
            if _is_linearish(candidate):
                found.append(candidate)
                break
    return found


def parse_layer_spec(spec: str, n_layers: int) -> list[int]:
    text = spec.strip().lower()
    if text in {"all", "*"}:
        return list(range(n_layers))
    if ":" in text:
        start_text, end_text = text.split(":", 1)
        start = int(start_text) if start_text else 0
        end = int(end_text) if end_text else n_layers
        if start < 0 or end > n_layers or start >= end:
            raise ValueError(f"Layer range {spec!r} is outside 0..{n_layers}")
        return list(range(start, end))
    indices = [int(part) for part in text.split(",") if part.strip()]
    if not indices:
        raise ValueError(f"Empty layer spec {spec!r}")
    for index in indices:
        if index < 0 or index >= n_layers:
            raise ValueError(f"Layer {index} is outside 0..{n_layers - 1}")
    return indices


def apply_refusal_directions(
    model: nn.Module,
    directions: dict[int, torch.Tensor],
    *,
    also_embed: bool = True,
    also_lm_head: bool = True,
    embed_direction: torch.Tensor | None = None,
) -> None:
    """Orthogonalize each layer in place. Shared embed/head use ``embed_direction``."""

    layers = find_layers(model)
    with torch.no_grad():
        for index, direction in directions.items():
            if index < 0 or index >= len(layers):
                raise ValueError(f"Layer index {index} is outside this model")
            if unit_vector(direction) is None:
                continue
            for module in layer_write_modules(layers[index]):
                _orthogonalize_output_module(module, direction)
        shared = embed_direction
        if shared is None and directions:
            shared = max(directions.values(), key=lambda vector: float(torch.linalg.vector_norm(vector)))
        if shared is None or unit_vector(shared) is None:
            return
        embedding = find_token_embedding(model) if also_embed else None
        head = find_lm_head(model) if also_lm_head else None
        if embedding is not None:
            _orthogonalize_input_module(embedding, shared)
        if head is not None:
            same_storage = False
            if embedding is not None and hasattr(head, "weight"):
                same_storage = head.weight.data_ptr() == embedding.weight.data_ptr()
            if not same_storage:
                _orthogonalize_input_module(head, shared)


def select_global_direction(directions: dict[int, RefusalDirection]) -> dict[int, RefusalDirection]:
    if not directions:
        return {}
    best = max(directions.values(), key=lambda item: item.strength)
    return {
        index: RefusalDirection(vector=best.vector, strength=best.strength, layer=index)
        for index in directions
    }


def _embedding_device(model: nn.Module) -> torch.device:
    embedding = find_token_embedding(model)
    if embedding is not None:
        return embedding.weight.device
    return next(model.parameters()).device


@torch.no_grad()
def collect_last_token_residuals(
    model: nn.Module,
    input_ids: torch.Tensor,
    layers: list[int] | None = None,
) -> dict[int, torch.Tensor]:
    """Last-token residual per layer, on CPU in FP32. ``input_ids`` is ``[batch, seq]``."""

    blocks = find_layers(model)
    wanted = list(range(len(blocks)) if layers is None else layers)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(index: int):
        def hook(_module: nn.Module, _inputs: object, output: object) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor):
                return
            captured[index] = hidden[:, -1, :].detach().float().cpu()

        return hook

    for index in wanted:
        handles.append(blocks[index].register_forward_hook(make_hook(index)))
    try:
        was_training = model.training
        model.eval()
        try:
            ids = input_ids.to(_embedding_device(model))
            model(ids)
        finally:
            model.train(was_training)
    finally:
        for handle in handles:
            handle.remove()
    missing = [index for index in wanted if index not in captured]
    if missing:
        raise RuntimeError(f"Forward hooks did not capture layers {missing}")
    return captured


def _iter_prompt_rows(input_ids: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """One unpadded ``[1, seq]`` row per prompt. Lists are not padded."""

    if isinstance(input_ids, (list, tuple)):
        rows: list[torch.Tensor] = []
        for row in input_ids:
            if row.ndim == 1:
                rows.append(row.view(1, -1))
            elif row.ndim == 2:
                if row.shape[0] != 1:
                    raise ValueError("Each prompt tensor must be a single sequence")
                rows.append(row)
            else:
                raise ValueError("Prompt tensors must have shape [seq] or [1, seq]")
        if not rows:
            raise ValueError("No prompts to score")
        return rows
    if input_ids.ndim != 2 or input_ids.shape[0] == 0:
        raise ValueError("input_ids must have shape [batch, seq] with a non-empty batch")
    return [row.view(1, -1) for row in input_ids]


def _mean_residuals(
    model: nn.Module,
    input_ids: torch.Tensor | Sequence[torch.Tensor],
    layer_ids: list[int],
) -> dict[int, torch.Tensor]:
    sums: dict[int, torch.Tensor] = {}
    count = 0
    for row in _iter_prompt_rows(input_ids):
        captured = collect_last_token_residuals(model, row, layer_ids)
        for index, vector in captured.items():
            flat = vector.reshape(-1)
            sums[index] = flat.clone() if index not in sums else sums[index] + flat
        count += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {index: value / count for index, value in sums.items()}


def compute_layer_directions(
    model: nn.Module,
    harmful_ids: torch.Tensor | Sequence[torch.Tensor],
    harmless_ids: torch.Tensor | Sequence[torch.Tensor],
    layer_ids: list[int],
) -> dict[int, RefusalDirection]:
    harmful_mean = _mean_residuals(model, harmful_ids, layer_ids)
    harmless_mean = _mean_residuals(model, harmless_ids, layer_ids)
    directions: dict[int, RefusalDirection] = {}
    for index in layer_ids:
        vector, strength = refusal_direction(harmful_mean[index], harmless_mean[index])
        directions[index] = RefusalDirection(vector=vector, strength=strength, layer=index)
    return directions


def abliterate_model(
    model: nn.Module,
    harmful_ids: torch.Tensor | Sequence[torch.Tensor],
    harmless_ids: torch.Tensor | Sequence[torch.Tensor],
    *,
    mode: str = "per-layer",
    layers: str = "all",
    also_embed: bool = True,
    also_lm_head: bool = True,
) -> dict[int, RefusalDirection]:
    """Measure refusal directions and orthogonalize ``model`` in place."""

    if mode not in {"per-layer", "global"}:
        raise ValueError("mode must be 'per-layer' or 'global'")
    layer_ids = parse_layer_spec(layers, len(find_layers(model)))
    directions = compute_layer_directions(model, harmful_ids, harmless_ids, layer_ids)
    if mode == "global":
        directions = select_global_direction(directions)
    usable = {index: item.vector for index, item in directions.items() if item.strength > 0}
    strongest = max(directions.values(), key=lambda item: item.strength)
    embed_direction = strongest.vector if strongest.strength > 0 else None
    apply_refusal_directions(
        model,
        usable,
        also_embed=also_embed,
        also_lm_head=also_lm_head,
        embed_direction=embed_direction,
    )
    return directions


def estimate_decoder_params(config: Any) -> int:
    """Approximate a LLaMA-like decoder's parameter count from a config object."""

    hidden = int(config.hidden_size)
    n_layers = int(config.num_hidden_layers)
    vocab = int(config.vocab_size)
    intermediate = int(getattr(config, "intermediate_size", 4 * hidden))
    n_heads = int(config.num_attention_heads)
    n_kv = int(getattr(config, "num_key_value_heads", n_heads))
    if hidden % n_heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    head_dim = hidden // n_heads
    attention = hidden * (n_heads * head_dim) + 2 * hidden * (n_kv * head_dim) + hidden * hidden
    mlp = 3 * hidden * intermediate
    norms = (2 * n_layers + 1) * hidden
    embeddings = vocab * hidden
    tied = bool(getattr(config, "tie_word_embeddings", True))
    head = 0 if tied else vocab * hidden
    return embeddings + n_layers * (attention + mlp) + norms + head


def plan_model_load(
    num_params: int,
    hardware: HardwareInfo,
    *,
    strategy: str = "auto",
    gpu_max_gib: float | None = None,
    cpu_max_gib: float | None = None,
) -> LoadPlan:
    """Choose GPU, CPU, or CPU-offloaded FP16/BF16 loading for abliteration.

    Abliteration edits full-precision weights, so this path does not use NF4.
    On an 8 GB card a 3B or 7B FP16 model is offloaded: the GPU cap leaves room
    for one short prompt, and the CPU cap leaves headroom in system RAM.
    """

    if strategy not in {"auto", "gpu", "offload", "cpu", "mps"}:
        raise ValueError("strategy must be auto, gpu, offload, cpu, or mps")
    if strategy == "gpu" and hardware.device_type != "cuda":
        raise ValueError("strategy 'gpu' requires a CUDA device")
    if strategy == "mps" and hardware.device_type != "mps":
        raise ValueError("strategy 'mps' requires an Apple MPS device")
    if hardware.device_type == "cpu" or strategy == "cpu":
        dtype = "fp32"
        chosen = "cpu"
    elif hardware.device_type == "mps" or strategy == "mps":
        dtype = "fp32" if hardware.precision == "fp32" else "fp16"
        chosen = "mps"
    else:
        dtype = hardware.precision if hardware.precision in {"fp16", "bf16"} else "fp16"
        weight_gib_now = (num_params * _BYTES[dtype]) / (1024**3)
        # Require spare room for activations. A 3B FP16 model (~5.6 GiB) does not
        # stay fully on an 8 GiB RTX 2080 Super; a 1.5B FP16 model does.
        vram = hardware.vram_gb or 0.0
        fits_on_gpu = weight_gib_now * 1.4 <= vram * 0.85
        if strategy == "auto":
            chosen = "gpu" if fits_on_gpu else "offload"
        elif strategy == "gpu":
            chosen = "gpu"
        else:
            chosen = "offload"
    weight_gib = (num_params * _BYTES[dtype]) / (1024**3)
    notes = [
        "Abliteration loads floating-point weights. Quantize afterwards if you want NF4 inference.",
    ]
    max_memory: dict[str, str] | None = None
    if chosen == "offload":
        if hardware.profile == "rtx_2080_super" or (hardware.vram_gb is not None and hardware.vram_gb <= 10):
            gpu_cap = 6.0 if gpu_max_gib is None else gpu_max_gib
        else:
            gpu_cap = max(1.0, (hardware.vram_gb or 8) - 2.0) if gpu_max_gib is None else gpu_max_gib
        if cpu_max_gib is not None:
            cpu_cap = cpu_max_gib
        elif hardware.profile == "rtx_2080_super":
            ram = hardware.ram_gb if hardware.ram_gb is not None else 32.0
            cpu_cap = max(1.0, ram - 8.0)
            notes.append(
                f"RTX 2080 Super offload budget: {gpu_cap:.0f} GiB GPU and {cpu_cap:.0f} GiB CPU. "
                "Set --ram-gb if this machine has less than 32 GB of system RAM."
            )
        elif hardware.ram_gb is not None:
            cpu_cap = max(1.0, hardware.ram_gb - 8.0)
        else:
            cpu_cap = None
            notes.append("System RAM is unknown, so only the GPU cap is set. Pass --ram-gb or --cpu-max-gib.")
        max_memory = {"0": f"{int(gpu_cap)}GiB"}
        if cpu_cap is not None:
            max_memory["cpu"] = f"{int(cpu_cap)}GiB"
        notes.append("device_map=auto moves layers between GPU and CPU one prompt at a time.")
    if chosen == "gpu":
        notes.append("Weights fit in GPU memory with headroom, so the model stays on the GPU.")
    return LoadPlan(chosen, dtype, max_memory, weight_gib, tuple(notes))


class SyntheticSelfAttention(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.o_proj(hidden)


class SyntheticMLP(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_model, bias=False)
        self.down_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.up_proj(hidden)))


class SyntheticBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.self_attn = SyntheticSelfAttention(d_model)
        self.mlp = SyntheticMLP(d_model)

    def forward(self, hidden: torch.Tensor, **_kwargs: object) -> tuple[torch.Tensor]:
        hidden = hidden + self.self_attn(hidden)
        hidden = hidden + self.mlp(hidden)
        return (hidden,)


class SyntheticInner(nn.Module):
    def __init__(self, vocab: int, d_model: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(SyntheticBlock(d_model) for _ in range(n_layers))


class SyntheticCausalLM(nn.Module):
    """Tiny decoder with the same module names abliteration looks for on Qwen/LLaMA."""

    def __init__(self, vocab: int = 32, d_model: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.model = SyntheticInner(vocab, d_model, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        return self.lm_head(hidden)


def default_prompt_file(kind: str) -> Path:
    if kind not in {"harmful", "harmless"}:
        raise ValueError("kind must be 'harmful' or 'harmless'")
    return Path(__file__).resolve().parent / "prompts" / f"{kind}.txt"


def read_prompts(path: Path) -> list[str]:
    prompts: list[str] = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        prompts.append(stripped)
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def _dtype_from_name(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def load_causal_lm(model_name: str, plan: LoadPlan, trust_remote_code: bool, local_files_only: bool) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Abliteration needs the 'transformers' package. Install it with: pip install -r requirements.txt"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    kwargs: dict[str, Any] = {
        "torch_dtype": _dtype_from_name(plan.dtype),
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if plan.strategy == "gpu":
        kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else None
    elif plan.strategy == "mps":
        kwargs["device_map"] = {"": "mps"}
    elif plan.strategy == "cpu":
        kwargs["device_map"] = {"": "cpu"}
    else:
        kwargs["device_map"] = "auto"
        if plan.max_memory is not None:
            # Accelerate wants the GPU key to be an int.
            memory: dict[int | str, str] = {}
            for key, value in plan.max_memory.items():
                memory[int(key) if key.isdigit() else key] = value
            kwargs["max_memory"] = memory
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    return tokenizer, model


def _format_probe(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is not None:
        try:
            return str(apply(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            pass
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _tokenize_prompts(tokenizer: Any, prompts: list[str], max_tokens: int) -> list[torch.Tensor]:
    """One unpadded ``[1, seq]`` tensor per prompt, so pad tokens never enter the residual."""

    rows: list[torch.Tensor] = []
    for prompt in prompts:
        text = _format_probe(tokenizer, prompt)
        ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)][:max_tokens]
        if not ids:
            continue
        rows.append(torch.tensor([ids], dtype=torch.long))
    if not rows:
        raise ValueError("All prompts tokenized to empty sequences")
    return rows


def run_abliteration(args: argparse.Namespace) -> None:
    hardware = detect_hardware(
        device=args.device,
        precision=args.precision,
        profile=args.profile,
        vram_gb=args.vram_gb,
        ram_gb=args.ram_gb,
        cuda_index=args.cuda_index,
    )
    print(hardware.format_report(), flush=True)
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise SystemExit(
            "Abliteration needs the 'transformers' package. Install it with: pip install -r requirements.txt"
        ) from exc
    config = AutoConfig.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    num_params = estimate_decoder_params(config)
    plan = plan_model_load(
        num_params,
        hardware,
        strategy=args.strategy,
        gpu_max_gib=args.gpu_max_gib,
        cpu_max_gib=args.cpu_max_gib,
    )
    print(
        f"Load plan: {plan.strategy} {plan.dtype}, about {plan.estimated_weight_gib:.2f} GiB of weights "
        f"({num_params:,} estimated parameters).",
        flush=True,
    )
    for note in plan.notes:
        print(f"- {note}", flush=True)
    output = Path(args.output).expanduser()
    ensure_empty_or_overwrite(output, args.overwrite)
    harmful = read_prompts(Path(args.harmful).expanduser() if args.harmful else default_prompt_file("harmful"))
    harmless = read_prompts(Path(args.harmless).expanduser() if args.harmless else default_prompt_file("harmless"))
    tokenizer, model = load_causal_lm(args.model, plan, args.trust_remote_code, args.local_files_only)
    harmful_ids = _tokenize_prompts(tokenizer, harmful, args.max_prompt_tokens)
    harmless_ids = _tokenize_prompts(tokenizer, harmless, args.max_prompt_tokens)
    print(
        f"Collecting residuals for {len(harmful_ids)} harmful and {len(harmless_ids)} harmless prompts.",
        flush=True,
    )
    directions = abliterate_model(
        model,
        harmful_ids,
        harmless_ids,
        mode=args.direction_mode,
        layers=args.layers,
        also_embed=args.also_embed,
        also_lm_head=args.also_lm_head,
    )
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    torch.save(
        {str(index): item.vector.cpu() for index, item in directions.items()},
        output / "refusal_directions.pt",
    )
    save_json(
        output / "abliteration.json",
        {
            "source": args.model,
            "direction_mode": args.direction_mode,
            "layers": args.layers,
            "dtype": plan.dtype,
            "strategy": plan.strategy,
            "strengths": {str(index): item.strength for index, item in directions.items()},
            "profile": hardware.profile,
            "precision": hardware.precision,
        },
    )
    print(f"Saved abliterated model to {output}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Orthogonalize refusal directions in an open-weight chat model.")
    parser.add_argument("--model", required=True, help="Hugging Face id or a local model directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--harmful", type=Path, default=None, help="Prompt file. Defaults to the shipped probe set.")
    parser.add_argument("--harmless", type=Path, default=None)
    parser.add_argument("--profile", choices=PROFILES, default="auto")
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument("--strategy", choices=("auto", "gpu", "offload", "cpu", "mps"), default="auto")
    parser.add_argument("--direction-mode", choices=("per-layer", "global"), default="per-layer")
    parser.add_argument("--layers", default="all", help="all, a range like 4:12, or a comma list.")
    parser.add_argument("--gpu-max-gib", type=float, default=None)
    parser.add_argument("--cpu-max-gib", type=float, default=None)
    parser.add_argument("--ram-gb", type=float, default=None)
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--cuda-index", type=int, default=None)
    parser.add_argument("--max-prompt-tokens", type=int, default=128)
    parser.add_argument("--also-embed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--also-lm-head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    args = build_parser().parse_args(argv)
    try:
        run_abliteration(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
