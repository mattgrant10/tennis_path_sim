"""Scoring primitives. Import optional inference modules separately."""
from .markov import GameModel
from .set_filter import SetModel, blowout_mass_scalar, blowout_mass_from_h
from .signal import SignalGenerator, Hysteresis, Decision
from .sizing import KellySizer, kelly_shrunk, stake_from_draws

__version__ = "1.1.0"
