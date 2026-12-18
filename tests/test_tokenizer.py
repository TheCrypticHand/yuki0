from __future__ import annotations

import torch

from from_scratch.data import encode_sft_record, load_records
from from_scratch.tokenizer import ByteLevelBPETokenizer


def test_round_trip_unicode_and_specials(tmp_path) -> None:
    corpus = [
        "hello hello hello there there\n",
        "the cat sat on the mat. the cat sat on the mat.\n",
        "héllo 🌍 and 日本語 stay intact",
        "<|user|>hello<|assistant|>there<eos>",
    ]
    tokenizer = ByteLevelBPETokenizer()
    target = tokenizer.minimum_vocab_size() + 32
    tokenizer.train(corpus, vocab_size=target, min_frequency=2, show_progress=False)
    assert tokenizer.vocab_size <= target
    assert tokenizer.vocab_size > tokenizer.minimum_vocab_size()

    samples = corpus + ["brand new sentence about rivers", "line one\nline two\r\nline three"]
    for text in samples:
        assert tokenizer.decode(tokenizer.encode(text)) == text

    user_ids = tokenizer.encode("<|user|>")
    assert user_ids == [tokenizer.special_to_id["<|user|>"]]
    encoded = tokenizer.encode("<|assistant|>hello")
    assert encoded[0] == tokenizer.special_to_id["<|assistant|>"]

    repeated = "the cat sat on the mat. " * 20
    assert len(tokenizer.encode(repeated)) < len(repeated.encode("utf-8"))

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = ByteLevelBPETokenizer.load(path)
    assert loaded.encode(samples[-1]) == tokenizer.encode(samples[-1])
    assert loaded.decode(loaded.encode(samples[2])) == samples[2]


def test_training_is_deterministic() -> None:
    texts = ["ab ab ab cd cd cd abcd abcd"] * 5
    first = ByteLevelBPETokenizer().train(texts, vocab_size=280, min_frequency=2)
    second = ByteLevelBPETokenizer().train(texts, vocab_size=280, min_frequency=2)
    assert first.merges == second.merges
    assert first.encode("ab cd abcd") == second.encode("ab cd abcd")


def test_vocab_size_floor() -> None:
    tokenizer = ByteLevelBPETokenizer()
    try:
        tokenizer.train(["abc"], vocab_size=tokenizer.minimum_vocab_size() - 1)
    except ValueError as exc:
        assert "vocab_size" in str(exc)
    else:
        raise AssertionError("expected a vocab_size error")


def test_sft_labels_cover_assistant_text_only() -> None:
    tokenizer = ByteLevelBPETokenizer().train(["hello there friend"], vocab_size=263, min_frequency=2)
    record = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "there"},
        ]
    }
    encoded = encode_sft_record(tokenizer, record, max_len=64)
    assert encoded is not None
    _ids, labels = encoded
    supervised = tokenizer.decode([label for label in labels if label != -100], skip_special_tokens=True)
    assert "there" in supervised
    assert "hello" not in supervised


def test_load_txt_and_jsonl(tmp_path) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("alpha paragraph\n\nbeta paragraph\n", encoding="utf-8")
    records = load_records(text)
    assert [record["text"] for record in records] == ["alpha paragraph", "beta paragraph"]

    rows = tmp_path / "chat.jsonl"
    rows.write_text(
        '{"text": "plain"}\n\n{"instruction": "Add", "input": "1 and 1", "output": "2"}\n',
        encoding="utf-8",
    )
    loaded = load_records(rows)
    assert loaded[0] == {"text": "plain"}
    assert loaded[1]["messages"][-1] == {"role": "assistant", "content": "2"}
    assert "1 and 1" in loaded[1]["messages"][-2]["content"]


def test_sample_token_greedy_and_topk() -> None:
    from from_scratch.sampling import sample_token

    logits = torch.tensor([[0.1, 2.0, 0.3, -1.0]])
    assert int(sample_token(logits, temperature=0.0, top_k=0, top_p=1.0).item()) == 1
    generator = torch.Generator().manual_seed(0)
    drawn = sample_token(logits, temperature=1.0, top_k=1, top_p=1.0, generator=generator)
    assert int(drawn.item()) == 1
