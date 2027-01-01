"""Freeze stratified sentiment splits from private train/test JSONL exports."""

import argparse
import hashlib
import json
import platform
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .data import assert_disjoint_splits, canonical_text
from .evaluation import LABELS

DATASET = "asas-ai/Arabic_Sentiment_Twitter_Corpus"
SMOKE_LIMITS = {"train": 128, "validation": 32, "test": 32}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def group_key(text):
    """Conservative orthographic match, preserving word order and negation."""
    return "".join(c for c in text.casefold()
                   if c != "ـ" and unicodedata.category(c) not in {"Mn", "Cf"}).strip()


def clean(rows, source, audit):
    groups = defaultdict(list)
    for row in rows:
        audit[f"{source}.input"] += 1
        if not isinstance(row, dict) or not {"tweet", "label"} <= row.keys():
            raise ValueError(f"Expected tweet and label columns in {source}")
        label = row["label"]
        if not isinstance(label, str) or label.strip().lower() not in LABELS:
            audit[f"{source}.invalid_label"] += 1
            continue
        try:
            text = canonical_text(row["tweet"])
        except ValueError:
            audit[f"{source}.invalid_text"] += 1
            continue
        key = " ".join(group_key(text).split())
        if not key:
            audit[f"{source}.invalid_text"] += 1
            continue
        groups[key].append((text, label.strip().lower()))
    return groups


def resolve(groups, source, audit):
    samples = []
    for items in groups.values():
        distinct = len({text for text, _ in items})
        audit[f"{source}.exact_repeats"] += len(items) - distinct
        audit[f"{source}.near_variants"] += distinct - 1
        if len({label for _, label in items}) > 1:
            audit[f"{source}.conflict_groups"] += 1
            audit[f"{source}.dropped_conflict"] += len(items)
        else:
            samples.append(min(items))
            audit[f"{source}.dropped_duplicate"] += len(items) - 1
    return samples


def take(rows, size, salt, *, reserve=0):
    """Return a proportional binary sample and remainder, reserving both labels."""
    buckets = {label: sorted((r for r in rows if r[1] == label),
                             key=lambda r: digest(salt + r[0])) for label in LABELS}
    a, b = buckets.values()
    if min(len(a), len(b)) <= reserve or size < 2:
        raise ValueError("Insufficient examples of both labels")
    count = round(size * len(a) / len(rows))
    count = max(1, size - len(b) + reserve, min(count, len(a) - reserve, size - 1))
    return a[:count] + b[:size-count], a[count:] + b[size-count:]


def prepare(train, test, *, revision, mode="smoke", seed=42):
    if mode not in {"smoke", "full"} or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected smoke/full and immutable dataset commit SHA")
    audit = Counter()
    training = clean(train, "train", audit)
    held = clean(test, "test", audit)
    # Reserve even ambiguous test groups before resolving within-source conflicts.
    for key in training.keys() & held.keys():
        items = training.pop(key)
        audit["cross.dropped_train"] += len(items)
        audit["cross.conflict_groups"] += int(len({y for _, y in items + held[key]}) > 1)
        exact = {x for x, _ in held[key]}
        audit["cross.exact_rows"] += sum(x in exact for x, _ in items)
        audit["cross.near_rows"] += sum(x not in exact for x, _ in items)

    pool = resolve(training, "train", audit)
    validation, remaining = take(pool, max(2, round(len(pool) * .1)), f"{seed}:val:", reserve=1)
    partitions = {"train": remaining, "validation": validation,
                  "test": resolve(held, "test", audit)}
    metadata = {}
    for name, rows in partitions.items():
        limit = SMOKE_LIMITS[name] if mode == "smoke" else len(rows)
        selected, _ = take(rows, min(limit, len(rows)), f"{seed}:{name}:")
        # Avoid a label-sorted iteration order.
        selected.sort(key=lambda r: digest(f"{seed}:order:{r[0]}"))
        partitions[name] = selected
        ids = [digest(x) for x, _ in selected]
        checksum = digest("".join(i + y for i, (_, y) in zip(ids, selected)))
        metadata[name] = dict(ids=ids, count=len(ids), sha256=checksum,
                              labels=dict(Counter(y for _, y in selected)))
    assert_disjoint_splits({k: [group_key(x) for x, _ in v] for k, v in partitions.items()})
    return partitions, dict(dataset=DATASET, revision=revision, seed=seed, mode=mode,
                            protocol=1, python=platform.python_version(),
                            unicode=unicodedata.unidata_version, cpu=platform.machine(),
                            audit=dict(audit), splits=metadata)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()
    _, manifest = prepare(read_rows(args.directory / "train.jsonl"),
                          read_rows(args.directory / "test.jsonl"),
                          revision=args.revision, mode=args.mode)
    output = Path("artifacts") / f"{args.mode}.json"
    output.parent.mkdir(mode=0o700, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
