"""Frozen Full comparison. Never choose a rank from test metrics."""

import argparse
import gc
import json
import re
from pathlib import Path

from . import corpus, inference, sft
from .evaluation import parse_prediction
from .prepare import digest, prepare, read_rows

TEST_SHA = "dbd565404c63372755ae45f6c2d6aee381ca5130fa8adba40ef2dd0173840eee"


def candidate(report):
    if report["mode"] != "full" or not report["complete"]:
        raise ValueError("Finish both Full validation trials first")
    scores = {r: report["ranks"][str(r)]["metrics"] for r in (8, 16)}
    promoted = sft.select(report["base"], scores)
    if promoted != report["selected_rank"]:
        raise ValueError("Rank selection mismatch")
    # Still report a paired comparison if neither adapter qualified.
    return promoted or max(scores, key=lambda r: (scores[r]["macro_f1"],
                                                   scores[r]["accuracy"], -r))


def examples(rows, outputs, per_class=5):
    if any(len(preds) != len(rows) for preds in outputs.values()):
        raise ValueError("Unaligned predictions")
    result = []
    for label in ("neg", "pos"):
        indices = [i for i, (_, gold) in enumerate(rows) if gold == label]
        indices.sort(key=lambda i: digest("42:" + rows[i][0]))
        for i in indices[:per_class]:
            text = re.sub(r"https?://\S+|@\w+|\d{5,}", "…", rows[i][0])
            result.append({"النص": text, "الصحيح": label,
                           **{k: parse_prediction(v[i]) for k, v in outputs.items()}})
    return result


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .qlora import FROZEN, evaluate, load_base, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    report = json.loads((root / "report.json").read_text())
    rank = candidate(report)
    if report["revision"] != inference.REVISION or report["fingerprints"] != list(FROZEN["full"]):
        raise ValueError("Unexpected model or split revision")
    frozen = root / "selection.json"
    choice = dict(rank=rank, promoted=report["selected_rank"] is not None,
                  test_sha256=TEST_SHA, code=report["code"])
    if frozen.exists() and json.loads(frozen.read_text()) != choice:
        raise ValueError("Selection already frozen")
    write(frozen, choice)
    data = Path("data") / corpus.REVISION
    parts, manifest = prepare(read_rows(data / "train.jsonl"), read_rows(data / "test.jsonl"),
                              revision=corpus.REVISION, mode="full")
    if manifest["splits"]["test"]["sha256"] != TEST_SHA:
        raise ValueError("Test fingerprint mismatch")
    dtype = getattr(torch, report["dtype"].split(".")[-1])
    tokenizer = AutoTokenizer.from_pretrained(inference.MODEL, revision=inference.REVISION)
    metrics, raw = {}, {}
    for name in ("Original", "NF4", f"Rank {rank}"):
        scores = root / f"{name}-scores.json"
        predictions = root / f"{name}-test.json"
        if not scores.exists():
            gc.collect()
            torch.cuda.empty_cache()
            if name == "Original":
                model = AutoModelForCausalLM.from_pretrained(
                    inference.MODEL, revision=inference.REVISION, use_safetensors=True,
                    dtype=dtype, device_map={"": 0})
            else:
                model = load_base(dtype)
                if name != "NF4":
                    model = PeftModel.from_pretrained(model, root / f"rank{rank}")
            write(scores, evaluate(model, tokenizer, parts["test"], predictions))
            del model
        metrics[name] = json.loads(scores.read_text())
        raw[name] = json.loads(predictions.read_text())
    write(root / "sample-private.json", examples(parts["test"], raw))
    write(root / "test-metrics.json", metrics)


if __name__ == "__main__":
    main()
