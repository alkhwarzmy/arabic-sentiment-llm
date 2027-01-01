"""Strict binary-label evaluation, including invalid generations."""

from collections import Counter
from collections.abc import Sequence

LABELS = ("neg", "pos")
INVALID = "__invalid__"


def parse_prediction(answer: str) -> str:
    """Accept a single label (case and surrounding whitespace ignored)."""
    if not isinstance(answer, str):
        return INVALID
    label = answer.strip().lower()
    return label if label in LABELS else INVALID


def evaluate_predictions(gold: Sequence[str], raw_outputs: Sequence[str]) -> dict:
    """Compute metrics against all rows, with invalid generations as errors.

    Matrix rows are true neg/pos; columns are predicted neg/pos/invalid.
    The invalid column is not a ground-truth class.
    """
    if len(gold) != len(raw_outputs) or not gold:
        raise ValueError("Gold and predictions must have equal, nonzero lengths.")
    if any(label not in LABELS for label in gold):
        raise ValueError("Gold labels must be 'neg' or 'pos'.")
    predictions = [parse_prediction(answer) for answer in raw_outputs]
    counts = Counter(zip(gold, predictions))
    columns = (*LABELS, INVALID)
    confusion = [[counts[true, pred] for pred in columns] for true in LABELS]
    per_class = {}
    for label in LABELS:
        tp = counts[label, label]
        predicted = sum(counts[true, label] for true in LABELS)
        support = sum(counts[label, pred] for pred in columns)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision, "recall": recall, "f1": f1, "support": support
        }
    n = len(gold)
    return {
        "n": n,
        "accuracy": sum(counts[label, label] for label in LABELS) / n,
        "macro_precision": sum(v["precision"] for v in per_class.values()) / len(LABELS),
        "macro_recall": sum(v["recall"] for v in per_class.values()) / len(LABELS),
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(LABELS),
        "weighted_f1": sum(v["f1"] * v["support"] for v in per_class.values()) / n,
        "invalid_rate": predictions.count(INVALID) / n,
        "format_compliance": 1 - predictions.count(INVALID) / n,
        "per_class": per_class,
        "confusion": {"rows": list(LABELS), "columns": list(columns), "matrix": confusion},
    }
