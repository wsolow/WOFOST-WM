"""Experiment 3, figure b: summary metric vs samples per season, one line per sampling strategy.

    python3 -m plot.online_learning.exp3.budget
    python3 -m plot.online_learning.exp3.budget --suite addl     # nitro_mod4/5/6

Top row: mean eval profit over years 1-10 (higher is better; rewards learning fast).
Middle row: profit after year 10. Bottom row: NAVAIL forecast RMSE after year 10.
Columns: delay/domain. Markers are the mean of the two policies; bands span them.
The non-causal planned oracle is dashed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot.online_learning.common import (
    COMBOS,
    ORACLE,
    REF,
    STRATEGIES,
    TEXT,
    arm_name,
    legend_below,
    load_arm,
    oracle_profit,
    save,
    style_axis,
    suite,
    summarize,
)

METRICS = ["profit_mean", "profit_final", "rmse_final"]


def figure(combos, budgets, strategies, metrics=METRICS, exps=("exp3", "exp2"), floor_exps=("exp2",)) -> plt.Figure:
    fig, axes = plt.subplots(
        len(metrics), len(combos), figsize=(4.4 * len(combos), 2.7 * len(metrics)), sharex=True, squeeze=False
    )
    for c, (lag, domain) in enumerate(combos):
        floor = load_arm(list(floor_exps), lag, domain, arm_name("none", "random", 0))
        for r, metric in enumerate(metrics):
            ax = axes[r, c]
            if floor:
                ax.axhline(summarize(floor, metric)[0], color=REF, linestyle=(0, (5, 3)), linewidth=1.4, zorder=3)
            if metric.startswith("profit") and (o := oracle_profit(lag, domain)) is not None:
                ax.axhline(o, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
            for key in strategies:
                _, color, ls, marker = STRATEGIES[key]
                pts = [(b, *summarize(load_arm(list(exps), lag, domain, arm_name(*key, b)), metric)) for b in budgets]
                pts = [p for p in pts if p[1] == p[1]]
                if not pts:
                    continue
                xs, m, lo, hi = zip(*pts)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(xs, m, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.8, zorder=4)
            ax.set_xticks(budgets)
            style_axis(ax, metric, "Samples per season" if r == len(metrics) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(COMBOS[(lag, domain)], fontsize=11, color=TEXT)
    handles = [
        Line2D([], [], color=STRATEGIES[k][1], ls=STRATEGIES[k][2], marker=STRATEGIES[k][3], lw=2) for k in strategies
    ]
    labels = [STRATEGIES[k][0] for k in strategies]
    handles += [Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.4), Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4)]
    labels += ["No samples (stale STFM)", "True FParams (profit)"]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    legend_below(fig, handles, labels, ncol=4)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default="orig", choices=["orig", "addl"], help="Runs to plot (common.suite)")
    p.add_argument("--out", default=None, help="Output path (default: <suite figures>/exp3b_budget.png)")
    args = p.parse_args()
    s = suite(args.suite)
    fig = figure(s["combos"], s["budgets"], s["strategies"], exps=s["exps"], floor_exps=s["floor_exps"])
    if args.out:
        save(fig, Path(args.out).name, Path(args.out).parent)
    else:
        save(fig, "exp3b_budget.png", s["figures"] / ("exp3" if args.suite == "addl" else ""))


if __name__ == "__main__":
    main()
