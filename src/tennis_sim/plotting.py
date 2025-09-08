"""Plotting utilities."""

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd


def bar_outcomes(probs: Dict[Tuple[int, int], float], outdir: str, title: str) -> str:
    """Bar chart of outcome probabilities."""

    os.makedirs(outdir, exist_ok=True)
    df = pd.DataFrame([{"score": f"{a}-{b}", "p": p} for (a, b), p in probs.items()])
    df = df.sort_values("score")
    plt.figure()
    plt.bar(df["score"], df["p"])
    plt.title(title)
    plt.xlabel("Terminal set score")
    plt.ylabel("Probability")
    path = os.path.join(outdir, "hist_outcomes.png")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def line_outcomes(df: pd.DataFrame, outdir: str, title: str) -> str:
    """Line chart of outcome probabilities.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame with columns ``score`` and ``p``.
    """

    os.makedirs(outdir, exist_ok=True)
    plt.figure()
    plt.plot(df["score"], df["p"], marker="o")
    plt.title(title)
    plt.xlabel("Terminal set score")
    plt.ylabel("Probability")
    path = os.path.join(outdir, "line_outcomes.png")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def cumulative_line(df: pd.DataFrame, outdir: str, title: str) -> str:
    """Plot cumulative distribution as a line chart."""

    os.makedirs(outdir, exist_ok=True)
    plt.figure()
    plt.plot(df["score"], df["cum_p"], marker="o")
    plt.title(title)
    plt.xlabel("Terminal set score")
    plt.ylabel("Cumulative probability")
    path = os.path.join(outdir, "cdf_outcomes.png")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path

