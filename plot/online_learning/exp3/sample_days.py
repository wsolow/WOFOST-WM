"""Experiment 3, figure c: where in the season each strategy spends its samples.

    python3 -m plot.online_learning.exp3.sample_days               # budget 3
    python3 -m plot.online_learning.exp3.sample_days --budget 10
    python3 -m plot.online_learning.exp3.sample_days --suite addl --budget 3

Columns: delay/domain. Top row: share of seasons in which the policy applied nitrogen on
each day (context for when NAVAIL changes), from the random-sampling runs. Then one row
per strategy: share of that strategy's samples falling in each 10-day bin, pooled over
both policies and all 10 seasons. Read from each run's dataset.npz (obs_mask,
actions_applied), so it covers every season the optimizer was fitted on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot.online_learning.common import (
    COMBOS,
    STRATEGIES,
    TEXT,
    TEXT_SECONDARY,
    arm_name,
    load_arm,
    save,
    style_axis,
    suite,
)

DAYS = 250
BIN = 10


def _datasets(lag, domain, key, budget, exps):
    out = []
    for run in load_arm(list(exps), lag, domain, arm_name(*key, budget)):
        path = run["path"] / "dataset.npz"
        if path.exists():
            out.append(np.load(path, allow_pickle=False))
    return out


def figure(budget: int, combos, strategies, exps=("exp3", "exp2")) -> plt.Figure:
    rows = 1 + len(strategies)
    fig, axes = plt.subplots(
        rows,
        len(combos),
        figsize=(4.6 * len(combos), 1.25 * rows + 0.8),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    edges = np.arange(0, DAYS + BIN, BIN)
    centers = edges[:-1] + BIN / 2
    for c, (lag, domain) in enumerate(combos):
        ax = axes[0, c]
        ctx = _datasets(lag, domain, ("none", "random"), budget, exps)
        if ctx:
            n_applied = np.concatenate([d["actions_applied"][:, :, 0] > 0 for d in ctx], axis=1).mean(axis=1)
            ax.bar(np.arange(len(n_applied)), n_applied, width=1.0, color="#5e5e5e", linewidth=0)
        ax.set_title(COMBOS[(lag, domain)], fontsize=11, color=TEXT)
        style_axis(ax)
        if c == 0:
            ax.set_ylabel("N applied\n(share)", fontsize=9, color=TEXT)
        for r, key in enumerate(strategies, start=1):
            ax = axes[r, c]
            label, color, _, _ = STRATEGIES[key]
            data = _datasets(lag, domain, key, budget, exps)
            if data:
                days = np.concatenate([np.nonzero(d["obs_mask"])[0] for d in data])
                share = np.histogram(days, bins=edges)[0] / max(len(days), 1)
                ax.bar(centers, share, width=BIN - 2, color=color, linewidth=0, zorder=3)  # 2-day gap between bins
                ax.text(
                    0.99,
                    0.92,
                    f"{len(days)} samples",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    color=TEXT_SECONDARY,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "not run",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=TEXT_SECONDARY,
                )
            style_axis(ax, xlabel="Day of season" if r == rows - 1 else None)
            if c == 0:
                ax.set_ylabel(
                    label.replace(", ", ",\n")
                    .replace(" uncertainty", "\nuncertainty")
                    .replace(" information", "\ninformation")
                    .replace(" disagreement", "\ndisagreement")
                    .replace(" interval", "\ninterval"),
                    fontsize=8.5,
                    color=TEXT,
                )
    for r in range(1, rows):  # common y-scale per row so strategies compare across domains
        top = max(ax.get_ylim()[1] for ax in axes[r])
        for ax in axes[r]:
            ax.set_ylim(0, top)
    axes[-1, 0].set_xlim(0, DAYS)
    fig.suptitle(f"Where samples land ({budget} sample{'s' if budget > 1 else ''}/season)", fontsize=12, color=TEXT)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budget", type=int, default=3)
    p.add_argument("--suite", default="orig", choices=["orig", "addl"], help="Runs to plot (common.suite)")
    p.add_argument("--out", default=None, help="Output path (default: <suite figures>/exp3c_sample_days_b<budget>.png)")
    args = p.parse_args()
    s = suite(args.suite)
    fig = figure(args.budget, s["combos"], s["strategies"], s["exps"])
    if args.out:
        save(fig, Path(args.out).name, Path(args.out).parent)
    else:
        save(fig, f"exp3c_sample_days_b{args.budget}.png", s["figures"] / ("exp3" if args.suite == "addl" else ""))


if __name__ == "__main__":
    main()
