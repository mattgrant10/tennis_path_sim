from tennis_sim.markov import simulate_game
import numpy as np


def test_game_returns_tuple():
    rs = np.array([0.123456789])
    a, b, d = simulate_game(0.6, rs)
    assert isinstance(a, int) and isinstance(b, int)

