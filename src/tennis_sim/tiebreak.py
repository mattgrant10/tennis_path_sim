"""Tie-break simulation utilities."""

import numpy as np
from numba import njit


@njit
def simulate_tiebreak(p_server: float, p_return: float, first_server_A: bool, rng_state: np.ndarray) -> tuple[int, int]:
    """Simulate a 7-point tie-break (win by 2)."""

    a = b = 0
    pts = 0
    while True:
        if pts == 0:
            server_is_A = first_server_A
        else:
            block = ((pts - 1) // 2) % 2
            server_is_A = (block == 0) if first_server_A else (block != 0)

        if server_is_A:
            win_prob = p_server
        else:
            win_prob = 1.0 - p_server if p_return <= 0 else 1.0 - p_return

        if rng_state[0] < win_prob:
            a += 1
        else:
            b += 1
        rng_state[0] = (rng_state[0] * 2862933555777941757 % 2**63) / 2**63
        pts += 1
        if (a >= 7 or b >= 7) and abs(a - b) >= 2:
            break
    return a, b

