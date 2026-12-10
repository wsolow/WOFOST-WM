"""Claude experiments: E3 figures with the Claude sampler arms added, and Claude vs the
numerical optimizers.

    python3 -m plot.online_learning.claude.plots              # every figure
    python3 -m plot.online_learning.claude.plots --partial    # include unfinished runs

E3 figures reuse ``plot.online_learning.exp3`` (curves, budget, sample_days) with two more
strategies, read from ``_stfm_runs/online_learning/exp3_claude``:
    Claude, window  the agent picks sample days every 14 days (none_claude_window_b<B>)
    Claude, rule    the agent writes a sampling rule once per season (none_claude_rule_b<B>)

The optimizer figure reads ``_stfm_runs/<optimizer>/random/reduced_vars/<lag>/<domain>/<policy>``
(adam_random.yaml / claude_random.yaml: 20 seasons, random sampling, budget 10) and plots
profit, NAVAIL RMSE and parameter error vs years of data, mean of the two policies with
their range as a band.

Figures go to plot/online_learning/claude/figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot.online_learning import common
from plot.online_learning.common import (
    COMBOS,
    ORACLE,
    TEXT,
    curve,
    legend_below,
    load_run,
    oracle_profit,
    save,
    style_axis,
)
from plot.online_learning.exp3 import budget as e3_budget
from plot.online_learning.exp3 import curves as e3_curves
from plot.online_learning.exp3 import sample_days as e3_days

OUT = Path(__file__).resolve().parent / "figures"
CLAUDE = {
    ("none", "claude_window"): ("Claude, window (14 d)", "#e11d48", "-", "*"),
    ("none", "claude_rule"): ("Claude, rule per season", "#0f766e", "-", "X"),
}
OPTIMIZERS = {
    "adam": ("Adam", "#257de0"),
    "cmaes": ("CMA-ES", "#00b894"),
    "bayesopt": ("BayesOpt", "#6a4ce2"),
    "claude": ("Claude (weight-space programming)", "#e11d48"),
}
OPT_METRICS = ["profit", "forecast_rmse_NAVAIL", "param_error"]


def _use_claude_arms(partial: bool) -> list:
    common.STRATEGIES.update(CLAUDE)  # in-process only: adds legend entries for the new arms
    exps = ["exp3_claude", "exp3", "exp2"]
    for mod in (e3_budget, e3_curves, e3_days):
        mod.EXPS = exps
    if partial:
        original = common.load_arm

        def load_any(exps, lag, domain, arm, finished_only=True):
            return original(exps, lag, domain, arm, finished_only=False)

        for mod in (e3_budget, e3_curves, e3_days):
            mod.load_arm = load_any
    return list(common.STRATEGIES)


def optimizer_runs(name: str, lag: str, domain: str, partial: bool) -> list[dict]:
    d = common.ROOT / "_stfm_runs" / name / "random" / "reduced_vars" / lag / domain
    if not d.is_dir():
        return []
    runs = [load_run(p) for p in sorted(d.iterdir()) if (p / "metrics.jsonl").exists()]
    return [r for r in runs if r["finished"] or partial]


def optimizer_figure(partial: bool) -> plt.Figure:
    combos = list(COMBOS)
    fig, axes = plt.subplots(
        len(OPT_METRICS), len(combos), figsize=(4.2 * len(combos), 2.7 * len(OPT_METRICS)), sharex=True, squeeze=False
    )
    counts = {}
    for c, (lag, domain) in enumerate(combos):
        for name, (label, color) in OPTIMIZERS.items():
            runs = optimizer_runs(name, lag, domain, partial)
            counts.setdefault(name, 0)
            counts[name] += len(runs)
            for r, metric in enumerate(OPT_METRICS):
                cv = curve(runs, metric)
                if cv is None:
                    continue
                xs, mean, lo, hi = cv
                ax = axes[r, c]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(
                    xs,
                    mean,
                    color=color,
                    linewidth=2.2 if name == "claude" else 1.6,
                    marker="o",
                    markersize=3,
                    zorder=5 if name == "claude" else 4,
                )
        if (o := oracle_profit(lag, domain)) is not None:
            axes[0, c].axhline(o, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
        for r, metric in enumerate(OPT_METRICS):
            style_axis(axes[r, c], metric, "Years of data" if r == len(OPT_METRICS) - 1 else None, ylabel=c == 0)
        axes[0, c].set_title(COMBOS[(lag, domain)], fontsize=11, color=TEXT)
    names = [n for n in OPTIMIZERS if counts.get(n)]
    handles = [Line2D([], [], color=OPTIMIZERS[n][1], lw=2) for n in names]
    labels = [f"{OPTIMIZERS[n][0]} (n={counts[n]})" for n in names]
    handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4))
    labels.append("True FParams (profit)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    legend_below(fig, handles, labels, ncol=len(labels))
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partial", action="store_true", help="Include runs that have not finished")
    p.add_argument("--sample_budgets", type=int, nargs="+", default=[3, 10])
    args = p.parse_args()

    save(optimizer_figure(args.partial), "optimizers_claude_vs_adam.png", OUT)
    strategies = _use_claude_arms(args.partial)
    for metric in ("profit", "forecast_rmse_NAVAIL"):
        fig = e3_curves.figure(metric, common.ACTIVE_COMBOS, e3_curves.BUDGETS, strategies)
        save(fig, f"exp3_claude_curves_{'profit' if metric == 'profit' else 'rmse'}.png", OUT)
    save(e3_budget.figure(common.ACTIVE_COMBOS, e3_budget.BUDGETS, strategies), "exp3_claude_budget.png", OUT)
    for b in args.sample_budgets:
        save(e3_days.figure(b, common.ACTIVE_COMBOS, strategies), f"exp3_claude_sample_days_b{b}.png", OUT)


if __name__ == "__main__":
    main()
