"""Shared Qwen chat formatting and greedy inference."""

from .evaluation import LABELS

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_LENGTH = 256
MAX_NEW = 4
SYSTEM = (
    "أنت مصنف مشاعر للنصوص العربية. حدد المشاعر العامة للنص. "
    "أخرج تصنيفًا واحدًا فقط: pos أو neg. لا تضف تفسيرًا أو أي كلمات أخرى."
)


def examples_from_train(train):
    """First frozen training example per class, without inspecting validation."""
    examples = {}
    for text, label in train:
        examples.setdefault(label, text)
    if not set(LABELS) <= examples.keys():
        raise ValueError("Both training classes required")
    return [(examples[label], label) for label in LABELS]


def prompt_ids(tokenizer, text, examples=()):
    def user(value):
        return {"role": "user", "content": f"النص:\n{value}\n\nالتصنيف:"}

    messages = [{"role": "system", "content": SYSTEM}]
    for value, label in examples:
        messages.extend([user(value), {"role": "assistant", "content": label}])

    # Shorten only the target tweet. Keep the complete assistant prefix.
    while text:
        ids = tokenizer.apply_chat_template(
            messages + [user(text)], tokenize=True, add_generation_prompt=True
        )
        excess = len(ids) + MAX_NEW - MAX_LENGTH
        if excess <= 0:
            return ids
        text = text[:-max(1, min(excess, len(text) // 2))]
    raise ValueError("No room for tweet and answer within context budget")


def generate(model, tokenizer, texts, examples=(), batch_size=4):
    import torch
    from transformers import GenerationConfig

    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=MAX_NEW,
                              eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            ids = [prompt_ids(tokenizer, x, examples) for x in texts[start:start + batch_size]]
            batch = tokenizer.pad({"input_ids": ids}, padding=True, padding_side="left",
                                  return_attention_mask=True, return_tensors="pt")
            batch = batch.to(model.get_input_embeddings().weight.device)
            result = model.generate(**batch, generation_config=config)
            answer = result[:, batch["input_ids"].shape[1]:]
            outputs.extend(tokenizer.batch_decode(answer, skip_special_tokens=True))
    return outputs


def verify_snapshot(directory):
    """Accept only the five files used by our pinned local Qwen export."""
    from hashlib import sha256

    hashes = {
        "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
        "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    }
    if {p.name for p in directory.iterdir()} != hashes.keys():
        raise ValueError("Unexpected local model files")
    for name, expected in hashes.items():
        checksum = sha256()
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"Snapshot checksum mismatch for {name}")
