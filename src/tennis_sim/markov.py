"""Markov kernel for point-to-game simulation."""

import numpy as np
from numba import njit


@njit
def simulate_game(server_point_p: float, rng_state: np.ndarray) -> tuple[int, int, int]:
    """Simulate a single tennis game using a simple Markov process.

    Parameters
    ----------
    server_point_p : float
        Probability that the server wins a point.
    rng_state : np.ndarray
        Single-element array representing RNG state used by Numba.

    Returns
    -------
    tuple[int, int, int]
        Tuple containing the points won by player A (server),
        points won by player B, and the number of times the game
        reached deuce.
    """

    a = b = 0
    deuce_count = 0
    while True:
        if rng_state[0] < server_point_p:
            a += 1
        else:
            b += 1
        # update RNG state
        rng_state[0] = (rng_state[0] * 6364136223846793005 % 2**63) / 2**63

        # normal termination
        if (a >= 4 or b >= 4) and abs(a - b) >= 2:
            break
        # track deuces
        if a >= 3 and b >= 3 and a == b:
            deuce_count += 1
    return a, b, deuce_count

