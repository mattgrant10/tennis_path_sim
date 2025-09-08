"""Prior distributions for score outcomes."""

import math
from typing import Dict, Tuple


def binom_6_4(p: float) -> float:
    """Probability of a 6-4 set under a binomial game model."""

    return math.comb(9, 4) * (p**6) * ((1 - p) ** 4)


def make_uniform_prior(outcomes: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
    """Create a uniform prior over given outcomes."""

    k = len(outcomes)
    return {o: 1.0 / k for o in outcomes}


def dirichlet_posterior_mean(counts: Dict[Tuple[int, int], int], alpha: float) -> Dict[Tuple[int, int], float]:
    """Posterior mean of symmetric Dirichlet given counts."""

    k = len(counts)
    a0 = sum(alpha for _ in range(k))
    total = sum(counts.values())
    return {o: (counts[o] + alpha) / (total + a0) for o in counts}

