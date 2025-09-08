"""Random number generator utilities."""

from typing import Optional
import numpy as np


def make_rng(seed: Optional[int]) -> np.random.Generator:
    """Create a NumPy default random generator.

    Parameters
    ----------
    seed: Optional[int]
        Random seed.

    Returns
    -------
    np.random.Generator
        RNG instance.
    """

    return np.random.default_rng(seed if seed is not None else None)


def mps_available() -> bool:
    """Return True if torch MPS backend is available."""

    try:
        import torch

        return torch.backends.mps.is_available()
    except Exception:  # pragma: no cover - torch optional
        return False

