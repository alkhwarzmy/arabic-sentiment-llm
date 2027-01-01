"""Evaluate frozen validation IDs only. Never score the held-out test set."""

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, time_ns

from . import corpus, inference
from .data import canonical_text
from .evaluation import LABELS, evaluate_predictions
from .prepare import DATASET, digest, read_rows


def validation_data(manifest, rows):
    if (manifest["dataset"], manifest["revision"], manifest["seed"], manifest["protocol"]) != (
            DATASET, corpus.REVISION, 42, 1):
        raise ValueError("Unexpected data protocol")
    splits = manifest["splits"]
    ids = [i for name in ("train", "validation", "test") for i in splits[name]["ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Overlapping or duplicate IDs")
    wanted = set(splits["train"]["ids"] + splits["validation"]["ids"])
    lookup = {}
    for row in rows:
        try:
            text = canonical_text(row["tweet"])
        except ValueError:
            continue
        key = digest(text)
        label = row["label"]
        if key in wanted and isinstance(label, str) and label.strip().lower() in LABELS:
            label = label.strip().lower()
            if lookup.setdefault(key, (text, label))[1] != label:
                raise ValueError("Conflicting label for frozen sample")

    def restore(name):
        spec = splits[name]
        samples = [lookup[key] for key in spec["ids"]]
        checksum = digest("".join(i + lookup[i][1] for i in spec["ids"]))
        if checksum != spec["sha256"] or len(samples) != spec["count"]:
            raise ValueError("Frozen split checksum mismatch")
        return samples

    return restore("train"), restore("validation")


def majority(train, texts):
    counts = Counter(label for _, label in train)
    return [max(LABELS, key=counts.get)] * len(texts)


def linear(train, texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    classifier = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
                               LogisticRegression(random_state=42, max_iter=1000))
    x, y = zip(*train)
    return classifier.fit(x, y).predict(texts).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if args.few_shot and not args.qwen:
        parser.error("--few-shot requires --qwen")
    manifest = json.loads(Path("artifacts/smoke.json").read_text())
    if manifest["mode"] != "smoke":
        raise ValueError("Expected smoke manifest")
    train, validation = validation_data(
        manifest, read_rows(Path("data") / corpus.REVISION / "train.jsonl"))
    texts, gold = zip(*validation)
    report = {"validation": manifest["splits"]["validation"]["sha256"],
              "train": manifest["splits"]["train"]["sha256"], "seed": 42,
              "sklearn": version("scikit-learn"), "results": {}}

    def score(name, predict):
        start = perf_counter()
        outputs = predict()
        seconds = perf_counter() - start
        metrics = evaluate_predictions(gold, outputs)
        metrics["exact_format"] = sum(x in LABELS for x in outputs) / len(outputs)
        report["results"][name] = dict(metrics=metrics, raw=outputs, seconds=seconds)
        print(name, metrics, round(seconds, 3), flush=True)

    score("majority", lambda: majority(train, texts))
    score("tfidf", lambda: linear(train, texts))
    if args.qwen:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        if args.model_dir:
            inference.verify_snapshot(args.model_dir)
        source = args.model_dir or inference.MODEL
        options = {} if args.model_dir else {"revision": inference.REVISION}
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        model = AutoModelForCausalLM.from_pretrained(
            source, dtype=dtype, use_safetensors=True, **options).to(device)
        report.update(model=inference.MODEL, revision=inference.REVISION,
                      max_length=inference.MAX_LENGTH, max_new_tokens=inference.MAX_NEW,
                      do_sample=False, batch_size=4, prompt_hash=digest(inference.SYSTEM),
                      torch=torch.__version__, transformers=version("transformers"),
                      device=device, dtype=str(dtype))
        score("zero", lambda: inference.generate(model, tokenizer, texts))
        if args.few_shot:
            examples = inference.examples_from_train(train)
            score("few", lambda: inference.generate(model, tokenizer, texts, examples))

    target = Path("results_private")
    target.mkdir(mode=0o700, exist_ok=True)
    with (target / f"validation-{time_ns()}.json").open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
