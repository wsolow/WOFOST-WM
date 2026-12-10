"""Experiment 3, figure a: learning curves of each sampling strategy, one panel per budget.

    python3 -m plot.online_learning.exp3.curves                         # profit
    python3 -m plot.online_learning.exp3.curves --metric forecast_rmse_NAVAIL
    python3 -m plot.online_learning.exp3.curves --suite addl      # nitro_mod4/5/6 -> plot/figures/addl_nitro_mods/exp3/

Rows: delay/domain; columns: samples per season. One line per strategy (mean of the two
policies, band = their range). Random and fixed-interval runs at budgets 2, 5 and 10 come from
experiment 2. Profit panels also show the stale STFM (budget 0, dashed gray) and the policy
with the true FParams (dotted red).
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
    curve,
    legend_below,
    load_arm,
    oracle_profit,
    save,
    style_axis,
    suite,
)


def figure(metric: str, combos, budgets, strategies, exps=("exp3", "exp2"), floor_exps=("exp2",)) -> plt.Figure:
    fig, axes = plt.subplots(
        len(combos),
        len(budgets),
        figsize=(2.55 * len(budgets), 2.7 * len(combos)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for r, (lag, domain) in enumerate(combos):
        floor = curve(load_arm(list(floor_exps), lag, domain, arm_name("none", "random", 0)), metric)
        oracle = oracle_profit(lag, domain) if metric == "profit" else None
        for c, b in enumerate(budgets):
            ax = axes[r, c]
            if floor is not None:
                ax.plot(floor[0], floor[1], color=REF, linestyle=(0, (5, 3)), linewidth=1.4, zorder=3)
            if oracle is not None:
                ax.axhline(oracle, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
            for key in strategies:
                _, color, ls, _ = STRATEGIES[key]
                cv = curve(load_arm(list(exps), lag, domain, arm_name(*key, b)), metric)
                if cv is None:
                    continue
                xs, mean, lo, hi = cv
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(xs, mean, color=color, linestyle=ls, linewidth=1.8, zorder=4)
            style_axis(ax, metric, "Years of data" if r == len(combos) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(f"{b} sample{'s' if b > 1 else ''}/season", fontsize=10.5, color=TEXT)
        axes[r, -1].text(
            1.04,
            0.5,
            COMBOS[(lag, domain)],
            transform=axes[r, -1].transAxes,
            rotation=-90,
            va="center",
            fontsize=10,
            color=TEXT,
        )
    handles = [Line2D([], [], color=STRATEGIES[k][1], ls=STRATEGIES[k][2], lw=2) for k in strategies]
    labels = [STRATEGIES[k][0] for k in strategies]
    handles.append(Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.4))
    labels.append("No samples (stale STFM)")
    if metric == "profit":
        handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4))
        labels.append("True FParams")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    legend_below(fig, handles, labels, ncol=4)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metric", default="profit")
    p.add_argument("--suite", default="orig", choices=["orig", "addl"], help="Runs to plot (common.suite)")
    p.add_argument("--out", default=None, help="Output path (default: <suite figures>/exp3a_curves_<metric>.png)")
    args = p.parse_args()
    s = suite(args.suite)
    name = {"profit": "profit", "forecast_rmse_NAVAIL": "rmse"}.get(args.metric, args.metric)
    fig = figure(args.metric, s["combos"], s["budgets"], s["strategies"], s["exps"], s["floor_exps"])
    if args.out:
        save(fig, Path(args.out).name, Path(args.out).parent)
    else:
        save(fig, f"exp3a_curves_{name}.png", s["figures"] / ("exp3" if args.suite == "addl" else ""))


if __name__ == "__main__":
    main()
