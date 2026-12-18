"""Load ``.txt`` and ``.jsonl`` corpora and pack them into training sequences.

Labels use the causal-LM convention: ``labels[t]`` is the id of token ``t`` when
that token is a training target, and ``-100`` when it must be ignored. The
training loop shifts by one. SFT ignores system and user tokens and learns
assistant tokens, including the trailing ``<eos>``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from from_scratch.tokenizer import ByteLevelBPETokenizer

_TEXT_SUFFIXES = {".txt", ".jsonl", ".json"}


def list_corpus_files(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in _TEXT_SUFFIXES:
            raise ValueError(f"Unsupported file type {path.suffix!r}. Use .txt, .jsonl, or .json.")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    files = sorted(
        item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in _TEXT_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No .txt, .jsonl, or .json files under {path}")
    return files


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def documents_from_text(text: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if parts:
        return parts
    stripped = text.strip()
    return [stripped] if stripped else []


def render_chat(system: str | None, messages: list[dict[str, str]], add_assistant_prefix: bool = False) -> str:
    """Render a chat with this repo's special tokens."""

    parts: list[str] = []
    if system:
        parts.append(f"<|system|>{system}<eos>")
    for message in messages:
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unknown role {role!r}. Expected system, user, or assistant.")
        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("message content must be a string")
        parts.append(f"<|{role}|>{content}<eos>")
    if add_assistant_prefix:
        parts.append("<|assistant|>")
    return "".join(parts)


def normalize_record(record: object) -> dict[str, object]:
    """Accept common chat and instruction JSON shapes."""

    if isinstance(record, str):
        return {"text": record}
    if not isinstance(record, dict):
        raise ValueError("Each JSONL row must be an object or a string")
    if "messages" in record:
        messages = record["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        normalized: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict) or "role" not in message or "content" not in message:
                raise ValueError("Each message needs string fields 'role' and 'content'")
            normalized.append({"role": str(message["role"]), "content": str(message["content"])})
        system = record.get("system")
        if isinstance(system, str) and not any(item["role"] == "system" for item in normalized):
            normalized = [{"role": "system", "content": system}] + normalized
        return {"messages": normalized}
    if "instruction" in record:
        user = str(record["instruction"])
        extra = record.get("input")
        if isinstance(extra, str) and extra.strip():
            user = user + "\n" + extra
        answer = record.get("output", record.get("response", record.get("completion")))
        if not isinstance(answer, str):
            raise ValueError("Instruction records need an 'output', 'response', or 'completion' string")
        messages = []
        system = record.get("system")
        if isinstance(system, str) and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": answer})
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
    if "text" in record and isinstance(record["text"], str):
        return {"text": record["text"]}
    raise ValueError(
        "Unrecognized record. Use 'text', 'messages', 'prompt' plus 'response', or 'instruction' plus 'output'."
    )


def iter_records(path: Path) -> list[dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"text": document} for document in documents_from_text(_read_text(path))]
    if suffix == ".jsonl":
        records: list[dict[str, object]] = []
        for line_number, line in enumerate(_read_text(path).splitlines(), start=1):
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
    if suffix == ".json":
        payload = json.loads(_read_text(path))
        if isinstance(payload, list):
            if not payload:
                raise ValueError(f"{path} is an empty list")
            return [normalize_record(item) for item in payload]
        return [normalize_record(payload)]
    raise ValueError(f"Unsupported file type {suffix!r}")


def load_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for file in list_corpus_files(path):
        records.extend(iter_records(file))
    if not records:
        raise ValueError(f"No documents found in {path}")
    return records


def record_to_text(record: dict[str, object]) -> str:
    if "text" in record and isinstance(record["text"], str):
        return record["text"]
    messages = record.get("messages")
    if isinstance(messages, list):
        return render_chat(None, messages, add_assistant_prefix=False)
    raise ValueError("Record has neither text nor messages")


def encode_pretrain(tokenizer: ByteLevelBPETokenizer, records: list[dict[str, object]]) -> list[int]:
    ids: list[int] = []
    for record in records:
        piece = tokenizer.encode(record_to_text(record))
        if not piece:
            continue
        ids.extend(piece)
        ids.append(tokenizer.eos_id)
    if len(ids) < 2:
        raise ValueError("Corpus tokenized to fewer than 2 tokens. Add more text.")
    return ids


def encode_sft_record(
    tokenizer: ByteLevelBPETokenizer,
    record: dict[str, object],
    max_len: int,
) -> tuple[list[int], list[int]] | None:
    """Return unshifted ``(input_ids, labels)`` capped at ``max_len`` tokens.

    Plain ``text`` records are fully supervised. Chat records supervise only
    assistant tokens. Returns ``None`` when truncation leaves nothing to learn.
    """

    if max_len < 2:
        raise ValueError("max_len must be >= 2")
    if "messages" in record:
        messages = record["messages"]
        assert isinstance(messages, list)
        ids: list[int] = []
        labels: list[int] = []
        for message in messages:
            role = str(message["role"])
            content = str(message["content"])
            prefix = tokenizer.encode(f"<|{role}|>")
            body = tokenizer.encode(content)
            span = prefix + body + [tokenizer.eos_id]
            if role == "assistant":
                span_labels = [-100] * len(prefix) + body + [tokenizer.eos_id]
            else:
                span_labels = [-100] * len(span)
            ids.extend(span)
            labels.extend(span_labels)
    else:
        ids = tokenizer.encode(str(record["text"])) + [tokenizer.eos_id]
        labels = list(ids)
    if len(ids) > max_len:
        ids = ids[-max_len:]
        labels = labels[-max_len:]
    if not any(label != -100 for label in labels):
        return None
    return ids, labels


class CausalDataset(Dataset[dict[str, torch.Tensor]]):
    """Each item is an unshifted token row: ``input_ids``, ``labels``, ``attention_mask``."""

    def __init__(self, rows: list[dict[str, list[int]]]) -> None:
        if not rows:
            raise ValueError("Cannot build a dataset with no rows")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
        }


def build_pretrain_rows(token_ids: list[int], seq_len: int) -> list[dict[str, list[int]]]:
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")
    usable = (len(token_ids) - 1) // seq_len
    if usable < 1:
        raise ValueError(
            f"Need at least {seq_len + 1} tokens to form one sequence of length {seq_len}, "
            f"but the corpus has {len(token_ids)}. Add text or lower --seq-len."
        )
    rows: list[dict[str, list[int]]] = []
    for block in range(usable):
        start = block * seq_len
        chunk = token_ids[start : start + seq_len + 1]
        rows.append(
            {
                "input_ids": chunk,
                "labels": list(chunk),
                "attention_mask": [1] * len(chunk),
            }
        )
    return rows


def build_sft_rows(
    tokenizer: ByteLevelBPETokenizer,
    records: list[dict[str, object]],
    seq_len: int,
) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    skipped = 0
    for record in records:
        encoded = encode_sft_record(tokenizer, record, max_len=seq_len + 1)
        if encoded is None:
            skipped += 1
            continue
        ids, labels = encoded
        rows.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    if not rows:
        raise ValueError(
            f"No supervised SFT rows were produced ({skipped} skipped). "
            "Chat records need an assistant message, and --seq-len must leave some of it visible."
        )
    return rows


def collate_batch(features: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(int(feature["input_ids"].shape[0]) for feature in features)
    input_ids: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    attention: list[torch.Tensor] = []
    for feature in features:
        length = int(feature["input_ids"].shape[0])
        pad = width - length
        if pad == 0:
            input_ids.append(feature["input_ids"])
            labels.append(feature["labels"])
            attention.append(feature["attention_mask"])
            continue
        input_ids.append(torch.cat((feature["input_ids"], torch.full((pad,), pad_id, dtype=torch.long))))
        labels.append(torch.cat((feature["labels"], torch.full((pad,), -100, dtype=torch.long))))
        attention.append(torch.cat((feature["attention_mask"], torch.zeros(pad, dtype=torch.long))))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention),
    }
