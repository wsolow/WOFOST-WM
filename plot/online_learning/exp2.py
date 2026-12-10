"""Experiment 2: how much data does online STFM refitting need? (Adam, fixed vs random sampling)

    python3 -m plot.online_learning.exp2            # writes figures/exp2_*.png

Figures
    exp2_curves_profit.png / exp2_curves_rmse.png
        Eval metric after every year of data. Rows: delay/domain; columns: fixed interval,
        random. One line per per-season sample budget (light to dark = more samples), with the
        no-sample floor (budget 0, dashed gray), every-day sampling (dotted black) and, for
        profit, the policy with the true FParams (dotted red).
    exp2_budget.png
        Summary vs per-season budget, fixed vs random. Top: mean eval profit over years 1-10;
        bottom: NAVAIL forecast RMSE after year 10. Bands span the two policies.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot.online_learning.common import (
    COMBOS,
    ORACLE,
    REF,
    STRATEGIES,
    TEXT,
    arm_name,
    curve,
    legend_below,
    load_arm,
    oracle_profit,
    save,
    style_axis,
    summarize,
)

EXPS = ["exp2"]
BUDGETS = [2, 5, 10, 20]
ALL_DAYS = 250
BUDGET_COLORS = dict(zip(BUDGETS, ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]))  # one-hue ramp
ALLOCATORS = [("fixed", "Fixed interval"), ("random", "Random")]


def _draw(ax, runs, metric, color, ls="-", marker="o", lw=2.0, z=4):
    c = curve(runs, metric)
    if c is None:
        return False
    xs, mean, lo, hi = c
    if len(runs) > 1:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=z - 2)
    ax.plot(xs, mean, color=color, linestyle=ls, marker=marker, markersize=3.5, linewidth=lw, zorder=z)
    return True


def curves_figure(metric: str, combos) -> plt.Figure:
    fig, axes = plt.subplots(len(combos), 2, figsize=(9.6, 2.6 * len(combos)), sharex=True, squeeze=False)
    for r, (lag, domain) in enumerate(combos):
        floor = load_arm(EXPS, lag, domain, arm_name("none", "random", 0))
        dense = load_arm(EXPS, lag, domain, arm_name("none", "all", ALL_DAYS))
        oracle = oracle_profit(lag, domain) if metric == "profit" else None
        for c, (allocator, title) in enumerate(ALLOCATORS):
            ax = axes[r, c]
            _draw(ax, floor, metric, REF, ls=(0, (5, 3)), marker="", lw=1.6, z=3)
            _draw(ax, dense, metric, "#1f1f1f", ls=(0, (1, 1.5)), marker="", lw=1.8, z=3)
            if oracle is not None:
                ax.axhline(oracle, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.6, zorder=3)
            for b in BUDGETS:
                _draw(ax, load_arm(EXPS, lag, domain, arm_name("none", allocator, b)), metric, BUDGET_COLORS[b])
            style_axis(ax, metric, "Years of data collected" if r == len(combos) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(title, fontsize=11, color=TEXT)
            if c == 1:
                ax.text(
                    1.02,
                    0.5,
                    COMBOS[(lag, domain)],
                    transform=ax.transAxes,
                    rotation=-90,
                    va="center",
                    fontsize=10,
                    color=TEXT,
                )
        lims = [axes[r, c].get_ylim() for c in range(2)]
        for c in range(2):
            axes[r, c].set_ylim(min(lo for lo, _ in lims), max(hi for _, hi in lims))
    handles = [Line2D([], [], color=BUDGET_COLORS[b], marker="o", markersize=3.5, lw=2) for b in BUDGETS]
    labels = [f"{b} samples/season" for b in BUDGETS]
    handles += [
        Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.6),
        Line2D([], [], color="#1f1f1f", ls=(0, (1, 1.5)), lw=1.8),
    ]
    labels += ["No samples (stale STFM)", "Every day (250)"]
    if metric == "profit":
        handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.6))
        labels.append("True FParams")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    legend_below(fig, handles, labels, ncol=4)
    return fig


def budget_figure(combos) -> plt.Figure:
    metrics = ["profit_mean", "rmse_final"]
    fig, axes = plt.subplots(2, len(combos), figsize=(3.2 * len(combos), 5.6), sharex=True, squeeze=False)
    for c, (lag, domain) in enumerate(combos):
        floor = load_arm(EXPS, lag, domain, arm_name("none", "random", 0))
        dense = load_arm(EXPS, lag, domain, arm_name("none", "all", ALL_DAYS))
        for r, metric in enumerate(metrics):
            ax = axes[r, c]
            for runs, color, ls in ((floor, REF, (0, (5, 3))), (dense, "#1f1f1f", (0, (1, 1.5)))):
                m, _, _ = summarize(runs, metric)
                if runs:
                    ax.axhline(m, color=color, linestyle=ls, linewidth=1.6, zorder=3)
            if metric == "profit_mean" and (o := oracle_profit(lag, domain)) is not None:
                ax.axhline(o, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.6, zorder=3)
            for allocator, _ in ALLOCATORS:
                label, color, ls, marker = STRATEGIES[("none", allocator)]
                pts = [
                    (b, *summarize(load_arm(EXPS, lag, domain, arm_name("none", allocator, b)), metric))
                    for b in BUDGETS
                ]
                pts = [p for p in pts if p[1] == p[1]]  # drop NaN (arm not run yet)
                if not pts:
                    continue
                xs, m, lo, hi = zip(*pts)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=2)
                ax.plot(xs, m, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=2, zorder=4)
            ax.set_xscale("log")
            ax.set_xticks(BUDGETS)
            ax.set_xticklabels([str(b) for b in BUDGETS])
            ax.minorticks_off()
            style_axis(ax, metric, "Samples per season" if r == 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(COMBOS[(lag, domain)], fontsize=11, color=TEXT)
    handles = [
        Line2D([], [], color=STRATEGIES[("none", a)][1], marker=STRATEGIES[("none", a)][3], lw=2) for a, _ in ALLOCATORS
    ]
    labels = [STRATEGIES[("none", a)][0] for a, _ in ALLOCATORS]
    handles += [
        Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.6),
        Line2D([], [], color="#1f1f1f", ls=(0, (1, 1.5)), lw=1.8),
        Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.6),
    ]
    labels += ["No samples (stale STFM)", "Every day (250)", "True FParams (profit)"]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    legend_below(fig, handles, labels, ncol=5)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=None, help="Figure directory (default: plot/online_learning/figures)")
    args = p.parse_args()
    from pathlib import Path

    out = Path(args.out_dir) if args.out_dir else None
    combos = list(COMBOS)
    save(curves_figure("profit", combos), "exp2_curves_profit.png", out)
    save(curves_figure("forecast_rmse_NAVAIL", combos), "exp2_curves_rmse.png", out)
    save(budget_figure(combos), "exp2_budget.png", out)


if __name__ == "__main__":
    main()
