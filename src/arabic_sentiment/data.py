"""Conservative normalized exact-duplicate detection for split integrity."""

import unicodedata
from collections.abc import Iterable, Mapping
from itertools import combinations


def canonical_text(text: str) -> str:
    """Normalize Unicode representation and whitespace; preserve words/diacritics."""
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")
    result = " ".join(unicodedata.normalize("NFKC", text).split())
    if not result:
        raise ValueError("Empty text is not a valid sample.")
    return result


def overlap_counts(splits: Mapping[str, Iterable[str]]) -> dict[tuple[str, str], int]:
    """Count distinct normalized texts shared by any pair of splits.

    Exact-overlap check only, not semantic or near-duplicate detection.
    """
    distinct = {name: {canonical_text(text) for text in texts} for name, texts in splits.items()}
    return {(a, b): len(distinct[a] & distinct[b]) for a, b in combinations(distinct, 2)}


def assert_disjoint_splits(splits: Mapping[str, Iterable[str]]) -> None:
    """Fail closed with aggregate counts, avoiding disclosure of raw text."""
    collisions = {f"{a}/{b}": count for (a, b), count in overlap_counts(splits).items() if count}
    if collisions:
        raise ValueError(f"Cross-split normalized exact overlap: {collisions}")
