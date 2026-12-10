"""Experiment 4: robustness of online refitting to Gaussian noise on the sampled NAVAIL values.

    python3 -m plot.online_learning.exp4.noise

Figures (settings: E4_NOISE, E4_BUDGET, E4_ARMS in _exp_config/stfm/runs/make_commands.py)
    exp4a_noise.png
        Summary vs noise std (kg/ha; NAVAIL spans 0-20). Rows: mean profit over years 1-10,
        profit after year 10, NAVAIL forecast RMSE after year 10 (against the noise-free truth).
        Columns: delay/domain. The noise-free point is the experiment 3 run at the same budget.
    exp4b_curves.png
        Profit after every year of data. Rows: delay/domain; columns: noise level.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot.online_learning.common import (
    ACTIVE_COMBOS,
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
    run_settings,
    save,
    style_axis,
    summarize,
)

METRICS = ["profit_mean", "profit_final", "rmse_final"]


def _runs(lag, domain, key, budget, noise):
    if noise == 0:
        return load_arm(["exp3", "exp2"], lag, domain, arm_name(*key, budget))
    return load_arm(["exp4"], lag, domain, arm_name(*key, budget, noise))


def noise_figure(combos, arms, budget, levels) -> plt.Figure:
    fig, axes = plt.subplots(
        len(METRICS), len(combos), figsize=(4.4 * len(combos), 2.7 * len(METRICS)), sharex=True, squeeze=False
    )
    for c, (lag, domain) in enumerate(combos):
        floor = load_arm(["exp2"], lag, domain, arm_name("none", "random", 0))
        for r, metric in enumerate(METRICS):
            ax = axes[r, c]
            if floor:
                ax.axhline(summarize(floor, metric)[0], color=REF, linestyle=(0, (5, 3)), linewidth=1.4, zorder=3)
            if metric.startswith("profit") and (o := oracle_profit(lag, domain)) is not None:
                ax.axhline(o, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
            for key in arms:
                _, color, ls, marker = STRATEGIES[key]
                pts = [(n, *summarize(_runs(lag, domain, key, budget, n), metric)) for n in levels]
                pts = [p for p in pts if p[1] == p[1]]
                if not pts:
                    continue
                xs, m, lo, hi = zip(*pts)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(xs, m, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.8, zorder=4)
            ax.set_xticks(levels)
            ax.set_xticklabels([f"{n:g}" for n in levels])
            style_axis(ax, metric, "Noise std on NAVAIL (kg/ha)" if r == len(METRICS) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(f"{COMBOS[(lag, domain)]}, {budget} samples/season", fontsize=11, color=TEXT)
    handles = [Line2D([], [], color=STRATEGIES[k][1], ls=STRATEGIES[k][2], marker=STRATEGIES[k][3], lw=2) for k in arms]
    labels = [STRATEGIES[k][0] for k in arms]
    handles += [Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.4), Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4)]
    labels += ["No samples (stale STFM)", "True FParams (profit)"]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    legend_below(fig, handles, labels, ncol=3)
    return fig


def curves_figure(combos, arms, budget, levels, metric="profit") -> plt.Figure:
    fig, axes = plt.subplots(
        len(combos),
        len(levels),
        figsize=(2.7 * len(levels), 2.7 * len(combos)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for r, (lag, domain) in enumerate(combos):
        oracle = oracle_profit(lag, domain) if metric == "profit" else None
        for c, n in enumerate(levels):
            ax = axes[r, c]
            if oracle is not None:
                ax.axhline(oracle, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
            for key in arms:
                _, color, ls, _ = STRATEGIES[key]
                cv = curve(_runs(lag, domain, key, budget, n), metric)
                if cv is None:
                    continue
                xs, mean, lo, hi = cv
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(xs, mean, color=color, linestyle=ls, linewidth=1.8, zorder=4)
            style_axis(ax, metric, "Years of data" if r == len(combos) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(f"noise std {n:g}", fontsize=10.5, color=TEXT)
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
    handles = [Line2D([], [], color=STRATEGIES[k][1], ls=STRATEGIES[k][2], lw=2) for k in arms]
    labels = [STRATEGIES[k][0] for k in arms]
    if metric == "profit":
        handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4))
        labels.append("True FParams")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    legend_below(fig, handles, labels)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=None, help="Figure directory (default: plot/online_learning/figures)")
    args = p.parse_args()
    s = run_settings()
    arms = [tuple(a) for a in s.E4_ARMS]
    levels = [0.0] + list(s.E4_NOISE)
    out = Path(args.out_dir) if args.out_dir else None
    save(noise_figure(ACTIVE_COMBOS, arms, s.E4_BUDGET, levels), "exp4a_noise.png", out)
    save(curves_figure(ACTIVE_COMBOS, arms, s.E4_BUDGET, levels), "exp4b_curves.png", out)


if __name__ == "__main__":
    main()
