"""Metrics for comparing distributions."""

from typing import Dict, Tuple

import numpy as np


def kl_divergence(p: Dict[Tuple[int, int], float], q: Dict[Tuple[int, int], float]) -> float:
    """Compute KL divergence D(P || Q)."""

    eps = 1e-12
    keys = set(p.keys()).union(q.keys())
    s = 0.0
    for k in keys:
        pi = max(p.get(k, 0.0), eps)
        qi = max(q.get(k, 0.0), eps)
        s += pi * np.log(pi / qi)
    return float(s)


def chisq(p_counts: Dict[Tuple[int, int], int], q_probs: Dict[Tuple[int, int], float]) -> tuple[float, int]:
    """Chi-squared goodness-of-fit test."""

    keys = set(p_counts.keys()).union(q_probs.keys())
    chi = 0.0
    n = sum(p_counts.values())
    for k in keys:
        obs = p_counts.get(k, 0)
        exp = n * q_probs.get(k, 0.0)
        if exp > 0:
            chi += (obs - exp) ** 2 / exp
    dof = len(keys) - 1
    return float(chi), dof

