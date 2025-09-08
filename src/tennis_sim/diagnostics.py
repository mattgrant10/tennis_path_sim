"""Diagnostic helpers."""

from typing import Dict, Iterable, Tuple


def split_by_deuce_density(records: Iterable[tuple[dict, float]], threshold: float):
    """Split probability dicts by a deuce density threshold."""

    low, high = [], []
    for probs, d in records:
        (low if d < threshold else high).append(probs)
    return low, high


def aggregate_probs(dicts: list[dict]) -> dict:
    """Average probabilities across dicts."""

    agg: Dict[Tuple[int, int], float] = {}
    if not dicts:
        return agg
    for d in dicts:
        for k, v in d.items():
            agg[k] = agg.get(k, 0.0) + v
    for k in agg:
        agg[k] /= len(dicts)
    return agg

