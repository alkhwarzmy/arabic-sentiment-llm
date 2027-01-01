"""Answer-only supervision and validation-only promotion policy."""

from .evaluation import LABELS
from .inference import MAX_LENGTH, MAX_NEW, prompt_ids


def encode(tokenizer, text, label):
    if label not in LABELS or tokenizer.eos_token_id is None:
        raise ValueError("Expected a binary label and EOS")
    answer = tokenizer.encode(label, add_special_tokens=False)
    if not answer or len(answer) + 1 > MAX_NEW:
        raise ValueError("Answer and EOS must fit the shared generation budget")
    prompt = prompt_ids(tokenizer, text)
    target = answer + [tokenizer.eos_token_id]
    if not prompt or len(prompt) + len(target) > MAX_LENGTH:
        raise ValueError("Invalid prompt length")
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def collate(samples, pad):
    # Left padding aligns answer suffixes even when label token counts differ.
    width = max(len(s["input_ids"]) for s in samples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for sample in samples:
        n = len(sample["input_ids"])
        batch["input_ids"].append([pad] * (width - n) + sample["input_ids"])
        batch["attention_mask"].append([0] * (width - n) + [1] * n)
        batch["labels"].append([-100] * (width - n) + sample["labels"])
    return batch


def select(base, candidates):
    """Keep base unless both accuracy and macro F1 improve without more invalids."""
    eligible = [r for r, m in candidates.items()
                if m["macro_f1"] > base["macro_f1"] and m["accuracy"] > base["accuracy"]
                and m["invalid_rate"] <= base["invalid_rate"]]
    return max(eligible, key=lambda r: (candidates[r]["macro_f1"],
                                        candidates[r]["accuracy"], -r), default=None)
