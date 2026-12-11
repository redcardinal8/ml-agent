"""Dataset formatting and tokenization. No torch imports at module level so tests stay light."""

from __future__ import annotations

IGNORE_INDEX = -100


def to_messages(example: dict) -> tuple[list[dict], str]:
    """Alpaca-style row -> (chat messages for the prompt, target response)."""
    user = example["instruction"].strip()
    if example.get("input", "").strip():
        user = f"{user}\n\n{example['input'].strip()}"
    return [{"role": "user", "content": user}], example["output"].strip()


def tokenize_example(tokenizer, example: dict, max_len: int) -> dict:
    """Tokenize so the loss is computed only on the assistant's response tokens."""
    messages, response = to_messages(example)
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": response}], tokenize=False
    )
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template: prompt is not a prefix of the full conversation")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_len]
    labels = [IGNORE_INDEX] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def pad_batch(batch: list[dict], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a list of tokenized examples. Returns plain lists (caller converts to tensors)."""
    width = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for x in batch:
        pad = width - len(x["input_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * pad)
        out["labels"].append(x["labels"] + [IGNORE_INDEX] * pad)
        out["attention_mask"].append([1] * len(x["input_ids"]) + [0] * pad)
    return out


def split_indices(n_total: int, n_train: int, n_eval: int, seed: int) -> tuple[list, list]:
    """Deterministic, disjoint train/eval index split."""
    import random

    if n_train + n_eval > n_total:
        raise ValueError(f"n_train + n_eval ({n_train + n_eval}) > dataset size ({n_total})")
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return idx[n_eval : n_eval + n_train], idx[:n_eval]
