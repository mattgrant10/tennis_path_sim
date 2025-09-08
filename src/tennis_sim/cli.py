"""Command-line interface for tennis simulations."""

import json
import os
import yaml

import typer
from rich import print

from .config import Cfg
from .simulate import simulate_set_distribution
from .priors import binom_6_4, make_uniform_prior
from .metrics import chisq, kl_divergence
from .plotting import bar_outcomes
from .report import generate_report

app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: str = typer.Option("configs/default.yaml", help="Path to YAML config."),
    use_mps: bool | None = typer.Option(None, help="Force enable/disable MPS (overrides config)"),
):
    """Run a single simulation and print diagnostics."""

    with open(config, "r") as f:
        raw = yaml.safe_load(f)
    cfg = Cfg(**raw)
    if use_mps is not None:
        cfg.backend.use_mps = bool(use_mps)

    print(f"[bold]Simulation N:[/bold] {cfg.simulation.N}")
    probs, deuce_d = simulate_set_distribution(
        N=cfg.simulation.N,
        p_s=cfg.params.p_s,
        p_r=cfg.params.p_r,
        first_server=cfg.params.first_server,
        include_tb=cfg.simulation.include_tiebreak,
        seed=cfg.seed,
    )

    counts = {k: int(round(v * cfg.simulation.N)) for k, v in probs.items()}

    uni = make_uniform_prior({k: 0 for k in probs})
    kl_uni = kl_divergence(probs, uni)
    chi_uni, dof = chisq(counts, uni)

    p_game = 0.5
    p64_binom = binom_6_4(p_game)
    print(
        f"P_prior_binom(6-4) @ p_game=0.5: {p64_binom:.4f}; Empirical P(6-4): {probs.get((6,4),0.0):.4f}"
    )

    outdir = cfg.outputs.outdir
    os.makedirs(outdir, exist_ok=True)
    hist_path = bar_outcomes(probs, outdir, "Set outcome distribution")
    with open(os.path.join(outdir, "probs.json"), "w") as f:
        json.dump({f"{a}-{b}": p for (a, b), p in probs.items()}, f, indent=2)

    print(f"Deuce density (per game): {deuce_d:.4f}")
    print(f"KL(emp || uniform): {kl_uni:.6f}")
    print(f"Chi^2(emp vs uniform): {chi_uni:.2f} (dof={dof})")
    print(f"[green]Saved histogram:[/green] {hist_path}")
    print(f"[green]Saved table:[/green] {os.path.join(outdir, 'probs.json')}")


@app.command()
def report(
    config: str = typer.Option("configs/default.yaml", help="Path to YAML config."),
    use_mps: bool | None = typer.Option(None, help="Force enable/disable MPS (overrides config)"),
):
    """Generate a detailed report with tables and plots."""

    generate_report(config_path=config, use_mps=use_mps)


if __name__ == "__main__":
    app()

