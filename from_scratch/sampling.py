"""Top-k / top-p sampling used by cached generation."""

from __future__ import annotations

import torch


def sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw one token id per row.

    ``logits`` has shape ``[batch, vocab]``. ``temperature == 0`` is greedy.
    ``top_k <= 0`` disables top-k. ``top_p >= 1`` disables nucleus sampling.
    """

    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [batch, vocab], got {tuple(logits.shape)}")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if temperature == 0:
        return torch.argmax(logits, dim=-1)

    filtered = logits.float() / temperature
    if top_k > 0:
        k = min(top_k, filtered.size(-1))
        values, indices = torch.topk(filtered, k, dim=-1)
        masked = torch.full_like(filtered, float("-inf"))
        masked.scatter_(1, indices, values)
        filtered = masked

    if top_p < 1:
        sorted_logits, sorted_index = torch.sort(filtered, descending=True, dim=-1)
        cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf")).scatter(1, sorted_index, sorted_logits)

    probabilities = torch.softmax(filtered, dim=-1)
    if torch.isnan(probabilities).any():
        return torch.argmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(-1)
