from tennis_sim.simulate import simulate_set_once
import numpy as np


def test_set_terminates():
    rs = np.array([0.987654321])
    ga, gb, d = simulate_set_once(0.65, 0.35, True, True, rs)
    assert ga >= 6 or gb >= 6

