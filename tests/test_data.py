import pytest

from ml.data import IGNORE_INDEX, pad_batch, split_indices, to_messages, tokenize_example


class FakeTokenizer:
    """Character-level stand-in for a HF tokenizer with a chat template."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_to_messages_merges_input():
    msgs, resp = to_messages({"instruction": "Sum", "input": "1 2", "output": " 3 "})
    assert msgs == [{"role": "user", "content": "Sum\n\n1 2"}]
    assert resp == "3"


def test_loss_only_on_response():
    ex = {"instruction": "hi", "input": "", "output": "yo"}
    out = tokenize_example(FakeTokenizer(), ex, max_len=1000)
    pairs = zip(out["input_ids"], out["labels"], strict=True)
    supervised = "".join(chr(t) for t, lab in pairs if lab != IGNORE_INDEX)
    assert supervised == "yo</assistant>"


def test_truncation_keeps_lengths_equal():
    ex = {"instruction": "x" * 50, "input": "", "output": "y" * 50}
    out = tokenize_example(FakeTokenizer(), ex, max_len=20)
    assert len(out["input_ids"]) == len(out["labels"]) == 20
    assert all(lab == IGNORE_INDEX for lab in out["labels"])


def test_pad_batch():
    batch = [{"input_ids": [1, 2], "labels": [-100, 2]}, {"input_ids": [3], "labels": [3]}]
    b = pad_batch(batch, pad_id=0)
    assert b["input_ids"] == [[1, 2], [3, 0]]
    assert b["labels"][1] == [3, IGNORE_INDEX]
    assert b["attention_mask"] == [[1, 1], [1, 0]]


def test_split_is_disjoint_and_deterministic():
    tr, ev = split_indices(100, 50, 10, seed=1)
    assert not set(tr) & set(ev)
    assert (tr, ev) == split_indices(100, 50, 10, seed=1)
    with pytest.raises(ValueError):
        split_indices(10, 8, 5, seed=1)
