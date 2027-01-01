"""Run one paired NF4 experiment. No test scoring or automatic Full run."""

import argparse
import gc
import json
import math
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from peft import (LoraConfig, PeftModel, get_peft_model,
                  prepare_model_for_kbit_training)
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup, set_seed)

from . import corpus, inference, sft
from .baselines import validation_data
from .evaluation import LABELS, evaluate_predictions
from .prepare import prepare, read_rows

RANKS = (8, 16)
BATCH, ACCUM = 2, 8
LR = 1e-4
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
FROZEN = {
    "smoke": ("ec042dfe36f1c272d85591f359be47dde2534ed785a71db055ef0e3b63bc005c",
              "357ef21bb4e68d3ec32eeb2004d2aa795eacb4fa8c60f453c0195542a38bb6a6"),
    "full": ("bdb72ddee78fb974862e69277ec40939ea6edc12f4c4320fb5e998e9e25aad4c",
             "6a868bbc6679b438914c68008542a6d49398271991e7ae9b36ee5566aff023a4"),
}


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def dataset(mode, output):
    root = Path("data") / corpus.REVISION
    _, manifest = prepare(read_rows(root / "train.jsonl"), read_rows(root / "test.jsonl"),
                          revision=corpus.REVISION, mode=mode)
    if tuple(manifest["splits"][k]["sha256"] for k in ("train", "validation")) != FROZEN[mode]:
        raise ValueError("Frozen IDs changed, check Python/Unicode and data versions")
    write(output / "splits.json", manifest)
    return validation_data(manifest, read_rows(root / "train.jsonl"))


def load_base(dtype):
    gc.collect()
    torch.cuda.empty_cache()
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(
        inference.MODEL, revision=inference.REVISION, use_safetensors=True,
        device_map={"": 0}, dtype=dtype, quantization_config=config)


def attach(model, rank):
    config = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank,
                        lora_dropout=0.05, target_modules=TARGETS, bias="none")
    return get_peft_model(model, config)


def loss_sum(model, samples, pad, device):
    batch = {k: torch.tensor(v, device=device) for k, v in sft.collate(samples, pad).items()}
    # Causal shift: the last prompt logit predicts the first answer token.
    target = batch.pop("labels")[:, -inference.MAX_NEW:]
    logits = model(**batch, use_cache=False, logits_to_keep=inference.MAX_NEW + 1).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].float().flatten(0, 1), target.flatten(), reduction="sum")


def tokens(samples):
    return sum(y != -100 for s in samples for y in s["labels"])


def train_epoch(model, train, val, pad, device, dtype, checkpoint=None):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    width = BATCH * ACCUM
    steps = math.ceil(len(train) / width)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * 0.05), steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=dtype == torch.float16)
    history = []
    elapsed = 0.
    start = perf_counter()
    if checkpoint and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(state["adapter"][name])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, elapsed = state["history"], state["elapsed"]
        print("Resuming after step", len(history), flush=True)
    # Frozen training order is already shuffled with seed 42.
    for i in range(len(history) * width, len(train), width):
        chunk = train[i:i + width]
        denominator = tokens(chunk)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for j in range(0, len(chunk), BATCH):
            with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
                loss = loss_sum(model, chunk[j:j + BATCH], pad, device) / denominator
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        history.append(total)
        if checkpoint and (len(history) % 100 == 0 or len(history) == steps):
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(adapter={k: v.detach() for k, v in model.named_parameters()
                                     if v.requires_grad}, optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                            history=history, elapsed=elapsed + perf_counter() - start,
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None), tmp)
            tmp.replace(checkpoint)
        if len(history) % 25 == 0 or steps <= 10:
            print(f"step {len(history)}/{steps} loss={total:.4f}", flush=True)
    model.eval()
    with torch.no_grad(), torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
        val_loss = sum(loss_sum(model, val[i:i + BATCH], pad, device).item()
                       for i in range(0, len(val), BATCH)) / tokens(val)
    return {"seconds": elapsed + perf_counter() - start, "train_loss_steps": history, "validation_loss": val_loss}


def evaluate(model, tokenizer, rows, path):
    texts, gold = zip(*rows)
    inference.generate(model, tokenizer, texts[:4])
    start = perf_counter()
    raw = inference.generate(model, tokenizer, texts)
    metrics = evaluate_predictions(gold, raw)
    metrics.update(exact_format=sum(x in LABELS for x in raw) / len(raw),
                   inference_seconds=perf_counter() - start)
    write(path, raw)
    print(path.name, metrics["accuracy"], metrics["macro_f1"], flush=True)
    return metrics


def experiment(rank, tokenizer, train, val, rows, dtype, output):
    set_seed(42)
    model = load_base(dtype)
    base_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = attach(model, rank)
    count, total = model.get_nb_trainable_parameters()
    print(f"Training rank {rank}, {count:,} trainable parameters", flush=True)
    stats = train_epoch(model, train, val, tokenizer.pad_token_id, "cuda", dtype,
                        output / f"resume-{rank}.pt" if len(train) > 128 else None)
    stats.update(trainable=count, total=total,
                 base_vram_bytes=base_bytes, peak_vram_bytes=torch.cuda.max_memory_allocated())
    directory = output / f"rank{rank}"
    model.save_pretrained(directory, save_embedding_layers=False)
    stats["adapter_bytes"] = (directory / "adapter_model.safetensors").stat().st_size
    del model
    # Evaluate the persisted adapter on a fresh base with identical inference dtype.
    restored = PeftModel.from_pretrained(load_base(dtype), directory)
    stats["metrics"] = evaluate(restored, tokenizer, rows, directory / "validation.json")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approved-full-after", type=Path, metavar="SMOKE_REPORT")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    mode = "smoke"
    if args.approved_full_after:
        prior = json.loads(args.approved_full_after.read_text())
        if not (prior["mode"] == "smoke" and prior["complete"]
                and prior["revision"] == inference.REVISION
                and prior["fingerprints"] == list(FROZEN["smoke"])
                and prior["selected_rank"] in RANKS):
            raise ValueError("Full requires a successful, improved Smoke run")
        mode = "full"
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU in Colab")
    output = args.output
    output.mkdir(parents=True, exist_ok=args.resume)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    info = dict(mode=mode, complete=False, seed=42, model=inference.MODEL,
                code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                quantization="NF4 double", alpha_over_rank=2, dropout=0.05,
                max_length=inference.MAX_LENGTH, max_new_tokens=inference.MAX_NEW,
                revision=inference.REVISION, fingerprints=FROZEN[mode], argv=sys.argv,
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, dtype=str(dtype),
                python=platform.python_version(), lr=LR, batch=BATCH, accumulation=ACCUM,
                epochs=1, targets=TARGETS, ranks={}, versions={p: version(p) for p in
                ("torch", "peft", "accelerate", "bitsandbytes", "transformers", "pyarrow")})
    report = output / "report.json"
    if args.resume and report.exists():
        previous = json.loads(report.read_text())
        for key in ("code", "mode", "revision", "versions", "dtype", "gpu"):
            if previous[key] != info[key]:
                raise ValueError(f"Cannot resume with changed {key}")
        info = previous
        if info["complete"]:
            return
    elif any(output.iterdir()):
        raise ValueError("Missing original report in non-empty run directory")
    write(report, info)
    set_seed(42)
    training, rows = dataset(mode, output)
    tokenizer = AutoTokenizer.from_pretrained(inference.MODEL, revision=inference.REVISION)
    tokenizer.save_pretrained(output / "tokenizer")
    train = [sft.encode(tokenizer, *r) for r in training]
    val = [sft.encode(tokenizer, *r) for r in rows]
    if "base" not in info:
        base = load_base(dtype)
        info["model_bytes"] = base.get_memory_footprint()
        info["base"] = evaluate(base, tokenizer, rows, output / "base.json")
        del base
        write(report, info)
    for rank in RANKS:
        if str(rank) in info["ranks"]:
            continue
        info["ranks"][str(rank)] = experiment(rank, tokenizer, train, val, rows, dtype, output)
        write(report, info)
    info["selected_rank"] = sft.select(info["base"], {
        int(r): stats["metrics"] for r, stats in info["ranks"].items()})
    info["complete"] = True
    write(report, info)
    print("Selected rank:", info["selected_rank"] or "keep base")


if __name__ == "__main__":
    main()
