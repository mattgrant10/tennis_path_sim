"""High-level simulation functions."""

import os
from typing import Dict, Tuple

import numpy as np
from numba import njit

from .markov import simulate_game
from .tiebreak import simulate_tiebreak

SET_OUTCOMES = [
    (6, 0),
    (6, 1),
    (6, 2),
    (6, 3),
    (6, 4),
    (7, 5),
    (7, 6),
    (0, 6),
    (1, 6),
    (2, 6),
    (3, 6),
    (4, 6),
    (5, 7),
    (6, 7),
]


def _next_server(current_server_A: bool) -> bool:
    return not current_server_A


@njit
def simulate_set_once(
    p_s: float,
    p_r: float,
    first_server_A: bool,
    include_tb: bool,
    rng_state: np.ndarray,
) -> tuple[int, int, int]:
    ga = gb = 0
    deuce_games = 0
    server_A = first_server_A
    while True:
        if server_A:
            p = p_s
        else:
            p = 1.0 - p_r
        a_pts, b_pts, d = simulate_game(p, rng_state)
        deuce_games += 1 if d > 0 else 0
        if a_pts > b_pts:
            ga += 1
        else:
            gb += 1
        if (ga >= 6 or gb >= 6) and abs(ga - gb) >= 2:
            break
        if include_tb and ga == 6 and gb == 6:
            a_tb, b_tb = simulate_tiebreak(p_s, p_r, first_server_A=server_A, rng_state=rng_state)
            if a_tb > b_tb:
                ga = 7
                gb = 6
            else:
                ga = 6
                gb = 7
            break
        server_A = _next_server(server_A)
    return ga, gb, deuce_games


def simulate_set_distribution(
    N: int,
    p_s: float,
    p_r: float,
    first_server: str,
    include_tb: bool,
    seed: int,
) -> tuple[Dict[Tuple[int, int], float], float]:
    rng = np.random.default_rng(seed)
    rs = np.array([rng.random()], dtype=np.float64)
    first_A = first_server.upper() == "A"
    counts: Dict[Tuple[int, int], int] = {o: 0 for o in SET_OUTCOMES}
    deuce_counter = 0
    total_games = 0

    for _ in range(N):
        ga, gb, deuce_games = simulate_set_once(p_s, p_r, first_A, include_tb, rs)
        outcome = (ga, gb)
        if outcome in counts:
            counts[outcome] += 1
        else:
            counts[outcome] = counts.get(outcome, 0) + 1
        deuce_counter += deuce_games
        total_games += ga + gb

    total = sum(counts.values())
    probs = {k: v / total for k, v in counts.items()}
    deuce_density = deuce_counter / max(total_games, 1)
    return probs, deuce_density

