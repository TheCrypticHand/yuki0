"""Open-weight abliteration, QLoRA, and local chat.

Importing this package does not download weights and does not import
``transformers`` or ``bitsandbytes``. Those are loaded only when a CLI command
actually needs them.
"""

from open_base.abliterate import (
    RefusalDirection,
    apply_refusal_directions,
    orthogonalize_input_cols,
    orthogonalize_output_rows,
    project_out,
    refusal_direction,
)
from open_base.config import QLoRAConfig, ResolvedQLoRA, resolve_qlora, validate_qlora_config
from open_base.dataset import chatml_char_mask, normalize_record, render_chatml

__all__ = [
    "QLoRAConfig",
    "RefusalDirection",
    "ResolvedQLoRA",
    "apply_refusal_directions",
    "chatml_char_mask",
    "normalize_record",
    "orthogonalize_input_cols",
    "orthogonalize_output_rows",
    "project_out",
    "refusal_direction",
    "render_chatml",
    "resolve_qlora",
    "validate_qlora_config",
]
