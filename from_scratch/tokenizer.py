"""Byte-level BPE tokenizer.

The base vocabulary is 256 UTF-8 bytes plus a fixed set of special tokens, so
every Unicode string round-trips. Merges are trained with the usual frequency
algorithm and stored as JSON. No native extension is required, which keeps
Windows, Linux, macOS, and notebook installs on the same code path.

Pretokenization keeps whitespace attached to the following chunk
(``\\s+`` or ``\\S+``). Merges never cross a special token.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

DEFAULT_SPECIALS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
)

_WORD_RE = re.compile(r"\s+|[^\s]+")


def _word_pairs(symbols: list[int]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for left, right in zip(symbols, symbols[1:]):
        pair = (left, right)
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def _merge_symbols(symbols: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    merged: list[int] = []
    index = 0
    left, right = pair
    while index < len(symbols):
        if index < len(symbols) - 1 and symbols[index] == left and symbols[index + 1] == right:
            merged.append(new_id)
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return merged


def _apply_merges(
    symbols: list[int],
    ranks: dict[tuple[int, int], int],
    pair_to_id: dict[tuple[int, int], int],
) -> list[int]:
    while len(symbols) >= 2:
        best_rank: int | None = None
        best_index: int | None = None
        for index in range(len(symbols) - 1):
            rank = ranks.get((symbols[index], symbols[index + 1]))
            if rank is None:
                continue
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_index = index
        if best_index is None:
            break
        pair = (symbols[best_index], symbols[best_index + 1])
        symbols = symbols[:best_index] + [pair_to_id[pair]] + symbols[best_index + 2 :]
    return symbols


class _Word:
    __slots__ = ("freq", "symbols")

    def __init__(self, symbols: list[int], freq: int) -> None:
        self.symbols = symbols
        self.freq = freq


class ByteLevelBPETokenizer:
    """Trainable byte-level BPE with explicit special tokens."""

    def __init__(
        self,
        special_tokens: tuple[str, ...] = DEFAULT_SPECIALS,
        merges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special tokens must be unique")
        if any(token == "" for token in special_tokens):
            raise ValueError("special tokens must be non-empty")
        self.special_tokens = tuple(special_tokens)
        self.special_to_id = {token: index for index, token in enumerate(self.special_tokens)}
        self.byte_offset = len(self.special_tokens)
        self.merges = tuple(merges)
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._pair_to_id = {
            pair: self.byte_offset + 256 + rank for rank, pair in enumerate(self.merges)
        }
        self._pieces = self._build_pieces()
        self._specials_by_length = tuple(sorted(self.special_tokens, key=len, reverse=True))
        self._cache: dict[str, tuple[int, ...]] = {}

    @staticmethod
    def minimum_vocab_size(special_tokens: tuple[str, ...] = DEFAULT_SPECIALS) -> int:
        return len(special_tokens) + 256

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self._required_special("<pad>")

    @property
    def bos_id(self) -> int:
        return self._required_special("<bos>")

    @property
    def eos_id(self) -> int:
        return self._required_special("<eos>")

    @property
    def unk_id(self) -> int:
        return self._required_special("<unk>")

    def _required_special(self, token: str) -> int:
        try:
            return self.special_to_id[token]
        except KeyError as exc:
            raise ValueError(f"Tokenizer is missing special token {token}") from exc

    def _build_pieces(self) -> dict[int, bytes]:
        pieces: dict[int, bytes] = {self.byte_offset + byte: bytes([byte]) for byte in range(256)}
        for rank, (left, right) in enumerate(self.merges):
            new_id = self.byte_offset + 256 + rank
            try:
                pieces[new_id] = pieces[left] + pieces[right]
            except KeyError as exc:
                raise ValueError(f"Merge {(left, right)} refers to an unknown token id") from exc
        return pieces

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        min_frequency: int = 2,
        show_progress: bool = False,
    ) -> ByteLevelBPETokenizer:
        """Learn merges from ``texts`` and return ``self``."""

        minimum = self.minimum_vocab_size(self.special_tokens)
        if vocab_size < minimum:
            raise ValueError(f"vocab_size must be >= {minimum} to cover bytes and special tokens")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")

        frequencies: dict[tuple[int, ...], int] = {}
        saw_text = False
        for text in texts:
            saw_text = True
            for kind, piece in _split_specials(text, self._specials_by_length):
                if kind != "text" or piece == "":
                    continue
                for word in _WORD_RE.findall(piece):
                    symbols = tuple(self.byte_offset + byte for byte in word.encode("utf-8"))
                    frequencies[symbols] = frequencies.get(symbols, 0) + 1
        if not saw_text:
            raise ValueError("Cannot train a tokenizer on an empty corpus")

        words = [_Word(list(symbols), freq) for symbols, freq in frequencies.items()]
        index: dict[tuple[int, int], dict[int, int]] = {}
        counts: dict[tuple[int, int], int] = {}

        def add_occ(pair: tuple[int, int], word_index: int, occ_delta: int) -> None:
            if occ_delta == 0:
                return
            bucket = index.get(pair)
            if bucket is None:
                bucket = {}
                index[pair] = bucket
            new_occ = bucket.get(word_index, 0) + occ_delta
            weighted = occ_delta * words[word_index].freq
            if new_occ == 0:
                bucket.pop(word_index, None)
                if not bucket:
                    index.pop(pair, None)
            else:
                bucket[word_index] = new_occ
            new_count = counts.get(pair, 0) + weighted
            if new_count == 0:
                counts.pop(pair, None)
            elif new_count < 0:
                raise RuntimeError(f"BPE pair count became negative for {pair}")
            else:
                counts[pair] = new_count

        def add_word(word_index: int, sign: int) -> None:
            for pair, occ in _word_pairs(words[word_index].symbols).items():
                add_occ(pair, word_index, sign * occ)

        for word_index in range(len(words)):
            add_word(word_index, 1)

        merges: list[tuple[int, int]] = []
        next_id = minimum
        while next_id < vocab_size and counts:
            pair = min(counts, key=lambda item: (-counts[item], item))
            count = counts[pair]
            if count < min_frequency:
                break
            affected = list(index.get(pair, {}).keys())
            for word_index in affected:
                add_word(word_index, -1)
                words[word_index].symbols = _merge_symbols(words[word_index].symbols, pair, next_id)
                add_word(word_index, 1)
            merges.append(pair)
            next_id += 1
            if show_progress and len(merges) % 200 == 0:
                print(f"tokenizer merges {len(merges)} / {vocab_size - minimum}", flush=True)

        self.merges = tuple(merges)
        self._ranks = {item: rank for rank, item in enumerate(self.merges)}
        self._pair_to_id = {item: minimum + rank for rank, item in enumerate(self.merges)}
        self._pieces = self._build_pieces()
        self._cache = {}
        if show_progress:
            print(f"tokenizer vocab {self.vocab_size} ({len(self.merges)} merges)", flush=True)
        return self

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for kind, piece in _split_specials(text, self._specials_by_length):
            if piece == "":
                continue
            if kind == "special":
                ids.append(self.special_to_id[piece])
                continue
            for word in _WORD_RE.findall(piece):
                cached = self._cache.get(word)
                if cached is None:
                    symbols = [self.byte_offset + byte for byte in word.encode("utf-8")]
                    cached = tuple(_apply_merges(symbols, self._ranks, self._pair_to_id))
                    self._cache[word] = cached
                ids.extend(cached)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        id_to_special = {index: token for token, index in self.special_to_id.items()}
        parts: list[str] = []
        buffer = bytearray()

        def flush() -> None:
            if buffer:
                parts.append(buffer.decode("utf-8", errors="strict"))
                buffer.clear()

        for token_id in ids:
            token_id = int(token_id)
            special = id_to_special.get(token_id)
            if special is not None:
                flush()
                if not skip_special_tokens:
                    parts.append(special)
                continue
            try:
                buffer.extend(self._pieces[token_id])
            except KeyError as exc:
                raise ValueError(f"Token id {token_id} is not in the vocabulary") from exc
        flush()
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "special_tokens": list(self.special_tokens),
            "merges": [[left, right] for left, right in self.merges],
        }
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteLevelBPETokenizer:
        destination = Path(path)
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported tokenizer file version in {destination}")
        specials = tuple(payload["special_tokens"])
        merges = tuple((int(left), int(right)) for left, right in payload["merges"])
        return cls(special_tokens=specials, merges=merges)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state


def _split_specials(text: str, specials_by_length: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    if text == "":
        return
    if not specials_by_length:
        yield ("text", text)
        return
    index = 0
    length = len(text)
    while index < length:
        match = None
        for special in specials_by_length:
            if text.startswith(special, index):
                match = special
                break
        if match is not None:
            yield ("special", match)
            index += len(match)
            continue
        next_at = length
        for special in specials_by_length:
            found = text.find(special, index + 1)
            if found != -1 and found < next_at:
                next_at = found
        yield ("text", text[index:next_at])
        index = next_at
