"""Chat dataset formatting for QLoRA.

The default rendering is ChatML, which matches Qwen2.5 and many other
open chat models. Assistant characters are the supervised region, including
the closing ``<|im_end|>``. System and user turns are ignored by the loss.

Records may be ChatML messages, Alpaca instruction/output pairs, or
prompt/response pairs. ``text`` rows are fully supervised raw documents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

RenderFn = Callable[[Sequence[dict[str, str]], bool], str]


def normalize_record(record: object) -> dict[str, object]:
    if isinstance(record, str):
        return {"text": record}
    if not isinstance(record, dict):
        raise ValueError("Each dataset row must be a JSON object or a string")
    if "messages" in record:
        messages = record["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        normalized: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict) or "role" not in message or "content" not in message:
                raise ValueError("Each message needs 'role' and 'content'")
            role = str(message["role"])
            if role not in {"system", "user", "assistant"}:
                raise ValueError(f"Unknown role {role!r}")
            normalized.append({"role": role, "content": str(message["content"])})
        system = record.get("system")
        if isinstance(system, str) and system.strip() and not any(item["role"] == "system" for item in normalized):
            normalized = [{"role": "system", "content": system}] + normalized
        return {"messages": normalized}
    if "instruction" in record:
        user = str(record["instruction"])
        extra = record.get("input")
        if isinstance(extra, str) and extra.strip():
            user = user + "\n" + extra
        answer = record.get("output", record.get("response", record.get("completion")))
        if not isinstance(answer, str):
            raise ValueError("Instruction records need 'output', 'response', or 'completion'")
        messages: list[dict[str, str]] = []
        system = record.get("system")
        if isinstance(system, str) and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": str(answer)})
        return {"messages": messages}
    if "prompt" in record and any(key in record for key in ("response", "completion", "output")):
        answer = record.get("response", record.get("completion", record.get("output")))
        messages = []
        system = record.get("system")
        if isinstance(system, str) and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": str(record["prompt"])})
        messages.append({"role": "assistant", "content": str(answer)})
        return {"messages": messages}
    if isinstance(record.get("text"), str):
        return {"text": str(record["text"])}
    raise ValueError(
        "Unrecognized record. Use messages, instruction/output, prompt/response, or text."
    )


def load_records(path: Path) -> list[dict[str, object]]:
    path = Path(path)
    if path.is_dir():
        files = sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in {".jsonl", ".json"}
        )
        if not files:
            raise FileNotFoundError(f"No .jsonl or .json files under {path}")
        records: list[dict[str, object]] = []
        for file in files:
            records.extend(load_records(file))
        return records
    if not path.is_file():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        records = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
            records.append(normalize_record(payload))
        if not records:
            raise ValueError(f"{path} does not contain any records")
        return records
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            if not payload:
                raise ValueError(f"{path} is an empty list")
            return [normalize_record(item) for item in payload]
        return [normalize_record(payload)]
    raise ValueError(f"Unsupported dataset type {path.suffix!r}. Use .jsonl or .json.")


def render_chatml(messages: Sequence[dict[str, str]], add_generation_prompt: bool = False) -> str:
    parts: list[str] = []
    for message in messages:
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unknown role {role!r}")
        parts.append(f"{IM_START}{role}\n{message['content']}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def chatml_char_mask(messages: Sequence[dict[str, str]]) -> tuple[str, list[int]]:
    """Return ChatML text and a 0/1 mask over characters. 1 marks assistant targets."""

    chunks: list[tuple[str, int]] = []
    for message in messages:
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unknown role {role!r}")
        header = f"{IM_START}{role}\n"
        body = str(message["content"])
        end = f"{IM_END}\n"
        supervised = role == "assistant"
        chunks.append((header, 0))
        chunks.append((body, 1 if supervised else 0))
        chunks.append((end, 1 if supervised else 0))
    text = "".join(chunk for chunk, _flag in chunks)
    mask: list[int] = []
    for chunk, flag in chunks:
        mask.extend([flag] * len(chunk))
    if len(mask) != len(text):
        raise RuntimeError("ChatML mask length does not match the rendered text")
    return text, mask


def mask_from_renderer(
    messages: Sequence[dict[str, str]],
    render: RenderFn,
) -> tuple[str, list[int]] | None:
    """Build a loss mask by diffing a chat template turn by turn.

    Returns ``None`` when the renderer does not produce nested prefixes, in
    which case the caller should fall back to :func:`chatml_char_mask`.
    """

    spans: list[tuple[int, int]] = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = render(messages[:index], True)
        after = render(messages[: index + 1], False)
        if not after.startswith(before):
            return None
        if len(after) <= len(before):
            return None
        spans.append((len(before), len(after)))
    text = render(messages, False)
    mask = [0] * len(text)
    for start, end in spans:
        if start > len(text):
            return None
        for cursor in range(start, min(end, len(text))):
            mask[cursor] = 1
    if not any(mask):
        return None
    return text, mask


def labels_from_offsets(
    token_ids: Sequence[int],
    offsets: Sequence[tuple[int, int]],
    char_mask: Sequence[int],
) -> list[int]:
    """Label a token if any character it covers is supervised."""

    if len(token_ids) != len(offsets):
        raise ValueError("token ids and offsets must have the same length")
    labels: list[int] = []
    limit = len(char_mask)
    for token_id, (start, end) in zip(token_ids, offsets):
        if end <= start or start >= limit:
            labels.append(-100)
            continue
        window = char_mask[max(0, start) : min(limit, end)]
        if any(window):
            labels.append(int(token_id))
        else:
            labels.append(-100)
    return labels


def truncate_labeled(
    token_ids: Sequence[int],
    labels: Sequence[int],
    max_len: int,
) -> tuple[list[int], list[int]] | None:
    if max_len < 2:
        raise ValueError("max_len must be >= 2")
    ids = [int(token) for token in token_ids]
    labs = [int(label) for label in labels]
    if len(ids) != len(labs):
        raise ValueError("ids and labels must have the same length")
    if len(ids) > max_len:
        ids = ids[-max_len:]
        labs = labs[-max_len:]
    if not any(label != -100 for label in labs):
        return None
    return ids, labs


def example_from_text_and_mask(
    text: str,
    char_mask: Sequence[int],
    encode_with_offsets: Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]],
    max_len: int,
) -> dict[str, list[int]] | None:
    if len(char_mask) != len(text):
        raise ValueError("char_mask must match the text length")
    token_ids, offsets = encode_with_offsets(text)
    labels = labels_from_offsets(token_ids, offsets, char_mask)
    trimmed = truncate_labeled(token_ids, labels, max_len)
    if trimmed is None:
        return None
    ids, labs = trimmed
    return {"input_ids": ids, "labels": labs, "attention_mask": [1] * len(ids)}


def prepare_sft_rows(
    records: Sequence[dict[str, object]],
    encode_with_offsets: Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]],
    max_len: int,
    render: RenderFn | None = None,
) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    for record in records:
        if "text" in record and "messages" not in record:
            text = str(record["text"])
            example = example_from_text_and_mask(text, [1] * len(text), encode_with_offsets, max_len)
        else:
            messages = record["messages"]
            assert isinstance(messages, list)
            rendered: tuple[str, list[int]] | None = None
            if render is not None:
                rendered = mask_from_renderer(messages, render)
            if rendered is None:
                rendered = chatml_char_mask(messages)
            example = example_from_text_and_mask(rendered[0], rendered[1], encode_with_offsets, max_len)
        if example is not None:
            rows.append(example)
    if not rows:
        raise ValueError("No trainable rows. Check that assistant replies survive --seq-len.")
    return rows
