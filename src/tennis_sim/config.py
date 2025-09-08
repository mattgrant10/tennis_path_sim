"""Configuration models for the tennis simulation."""

from typing import Literal
from pydantic import BaseModel


class BackendCfg(BaseModel):
    """Backend configuration."""

    use_mps: bool = True
    chunk_size: int = 10_000


class SimCfg(BaseModel):
    """Simulation parameters."""

    level: Literal["point", "game", "set", "match"] = "set"
    N: int = 100_000
    best_of: int = 3
    include_tiebreak: bool = True
    report_deuce_density: bool = True


class ParamsCfg(BaseModel):
    """Model parameters."""

    p_s: float = 0.65
    p_r: float = 0.35
    first_server: Literal["A", "B"] = "A"
    rotate_serve: bool = True


class PriorsCfg(BaseModel):
    """Prior hyper-parameters."""

    dirichlet_alpha: float = 1.0


class OutputsCfg(BaseModel):
    """Output configuration."""

    outdir: str = "output"
    save_figs: bool = True
    save_tables: bool = True
    show_plots: bool = False


class Cfg(BaseModel):
    """Top-level configuration object."""

    seed: int = 42
    backend: BackendCfg = BackendCfg()
    simulation: SimCfg = SimCfg()
    params: ParamsCfg = ParamsCfg()
    priors: PriorsCfg = PriorsCfg()
    outputs: OutputsCfg = OutputsCfg()

