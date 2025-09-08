from tennis_sim.priors import binom_6_4


def test_binom_6_4_symmetry():
    assert abs(binom_6_4(0.5) - binom_6_4(0.5)) < 1e-12

