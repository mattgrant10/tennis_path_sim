"""Generate detailed simulation report with logging, tables and plots."""

from __future__ import annotations

import logging
import os
from typing import Dict, Tuple

import pandas as pd
import yaml
from tabulate import tabulate

from .config import Cfg
from .metrics import chisq, kl_divergence
from .plotting import bar_outcomes, line_outcomes, cumulative_line
from .priors import binom_6_4, make_uniform_prior
from .simulate import simulate_set_distribution


def _log_df(df: pd.DataFrame, name: str) -> None:
    """Log a DataFrame using tabulate."""

    logging.info("%s:\n%s", name, tabulate(df, headers="keys", tablefmt="psql", showindex=False))


def generate_report(config_path: str = "configs/default.yaml", use_mps: bool | None = None) -> Dict[str, pd.DataFrame]:
    """Run simulation and generate tables and plots.

    Parameters
    ----------
    config_path: str
        Path to YAML config.
    use_mps: bool | None
        Overrides config backend.use_mps when not ``None``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary of generated DataFrames.
    """

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Loading config from %s", config_path)

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = Cfg(**raw)
    if use_mps is not None:
        cfg.backend.use_mps = bool(use_mps)

    logging.info("Running simulation for N=%d", cfg.simulation.N)
    probs, deuce_d = simulate_set_distribution(
        N=cfg.simulation.N,
        p_s=cfg.params.p_s,
        p_r=cfg.params.p_r,
        first_server=cfg.params.first_server,
        include_tb=cfg.simulation.include_tiebreak,
        seed=cfg.seed,
    )

    # Outcome probabilities
    df_probs = pd.DataFrame(
        [{"score": f"{a}-{b}", "p": p} for (a, b), p in probs.items()]
    ).sort_values("p", ascending=False)
    _log_df(df_probs, "Outcome probabilities")

    # Raw counts
    counts = {k: int(round(v * cfg.simulation.N)) for k, v in probs.items()}
    df_counts = pd.DataFrame(
        [{"score": f"{a}-{b}", "count": c} for (a, b), c in counts.items()]
    ).sort_values("count", ascending=False)
    _log_df(df_counts, "Outcome counts")

    # Cumulative distribution
    df_cum = df_probs.copy().reset_index(drop=True)
    df_cum["cum_p"] = df_cum["p"].cumsum()
    _log_df(df_cum, "Cumulative distribution")

    # Summary metrics
    uni = make_uniform_prior({k: 0 for k in probs})
    kl_uni = kl_divergence(probs, uni)
    chi_uni, dof = chisq(counts, uni)
    summary = {
        "deuce_density": deuce_d,
        "kl_uniform": kl_uni,
        "chi_sq": chi_uni,
        "chi_df": dof,
        "p64_binom": binom_6_4(0.5),
        "empirical_p64": probs.get((6, 4), 0.0),
    }
    df_summary = pd.DataFrame([{"metric": k, "value": v} for k, v in summary.items()])
    _log_df(df_summary, "Summary metrics")

    frames = {
        "probs": df_probs,
        "counts": df_counts,
        "cumulative": df_cum,
        "summary": df_summary,
    }

    outdir = cfg.outputs.outdir
    os.makedirs(outdir, exist_ok=True)
    if cfg.outputs.save_tables:
        for name, df in frames.items():
            path = os.path.join(outdir, f"{name}.csv")
            df.to_csv(path, index=False)
            logging.info("Saved table %s to %s", name, path)

    if cfg.outputs.save_figs:
        hist_path = bar_outcomes(probs, outdir, "Set outcome distribution")
        line_path = line_outcomes(df_probs.sort_values("score"), outdir, "Outcome probabilities (sorted by score)")
        cdf_path = cumulative_line(df_cum.sort_values("score"), outdir, "Cumulative distribution of outcomes")
        logging.info("Saved figures: %s, %s, %s", hist_path, line_path, cdf_path)

    if cfg.outputs.show_plots:
        import matplotlib.pyplot as plt

        plt.show()

    return frames

