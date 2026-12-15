"""Online STFM learning, budget experiment (E2): summary vs samples per season, fixed vs random.

    python3 -m plot.online_budget_summary
    python3 -m plot.online_budget_summary --domains nitro_mod nitro_mod2 --exps exp2

Columns: delay/domain. Top: mean eval profit over years 1-10; bottom: NAVAIL forecast RMSE
after year 10. Bands span the two policies. Reference lines: no samples (dashed gray),
every day (dotted black), true FParams (dotted red, profit).

Output: plot/figures/online_learning/budget/summary.png
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "_stfm_runs" / "online_learning"
FIGURES = ROOT / "plot" / "figures" / "online_learning"
# Searched in order; the first experiment holding an arm wins (E3 reuses E2's random/fixed arms).
EXPS = ["exp2", "exp3", "exp4", "screen"]
CLAUDE_EXPS = ["exp3_claude"]
LAGS = ["idaho_lag0", "idaho_lag7"]
ARM_RE = re.compile(
    r"^(?P<score>.+?)_(?P<alloc>random|fixed|all|budget_paced|planned|claude_window|claude_rule)"
    r"_b(?P<budget>\d+)(?:_noise(?P<noise>[0-9.]+))?$"
)
FLOOR = ("none", "random", 0)
DENSE = ("none", "all", 250)
# (score, allocator) -> (label, color, linestyle). The non-causal oracle is dashed.
STRATEGIES = {
    ("none", "random"): ("Random", "#257de0", "-"),
    ("prediction_uncertainty", "budget_paced"): ("Prediction uncertainty", "#f47230", "-"),
    ("none", "fixed"): ("Fixed interval", "#00b894", "-"),
    ("prediction_uncertainty", "planned"): ("Pred. uncertainty, planned (oracle)", "#f2a600", "--"),
    ("decision_disagreement_js", "budget_paced"): ("Decision disagreement (JS)", "#ee7fac", "-"),
    ("decision_disagreement_argmax", "budget_paced"): ("Decision disagreement (argmax)", "#9c4f72", "-"),
    ("decision_disagreement", "budget_paced"): ("Decision disagreement (argmax)", "#9c4f72", "-"),  # old argmax name
    ("parameter_information", "budget_paced"): ("Parameter information", "#6a4ce2", "-"),
    ("none", "claude_window"): ("Claude, window (14 d)", "#e11d48", "-"),
    ("none", "claude_rule"): ("Claude, rule per season", "#0f766e", "-"),
}
METRIC_LABELS = {"profit": "Seasonal Profit", "forecast_rmse_NAVAIL": "NAVAIL forecast RMSE"}
TEXT, GRID, REF, ORACLE = "#1f1f1f", "#e5e5e5", "#8c8c8c", "#a83a05"


def domain_label(domain: str) -> str:
    return f"Domain {domain.removeprefix('nitro_mod') or '1'}"


def lag_label(lag: str) -> str:
    return f"Delay {lag.removeprefix('idaho_lag')}"


def all_domains(exps) -> list[str]:
    found = {d.name for exp in exps for lag in LAGS for d in (RUNS / exp / lag).glob("*") if d.is_dir()}
    return sorted(found, key=lambda d: int(d.removeprefix("nitro_mod") or 1))


def find_arms(lag: str, domain: str, exps) -> dict:
    """{(score, allocator, budget, noise): arm dir}; noise 0 = no noise."""
    arms = {}
    for exp in exps:
        d = RUNS / exp / lag / domain
        for arm in sorted(d.iterdir()) if d.is_dir() else []:
            m = ARM_RE.match(arm.name)
            if m:
                key = (m["score"], m["alloc"], int(m["budget"]), float(m["noise"] or 0))
                arms.setdefault(key, arm)
    return arms


def load_runs(arm: Path | None, partial: bool = False) -> list[dict]:
    """Eval curves {metric: {years of data: value}} of every (finished) run of an arm."""
    runs = []
    for path in sorted(arm.iterdir()) if arm else []:
        if not (path / "metrics.jsonl").exists() or not ((path / "final_theta.npy").exists() or partial):
            continue
        years, years_at, curves = 0, {0: 0}, {}
        for line in open(path / "metrics.jsonl"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec["kind"] == "episode":
                years += len(rec["years"])
                years_at[rec["episode"]] = years
            elif rec["kind"] == "eval" and rec["episode"] in years_at:
                for k, v in rec.items():
                    if isinstance(v, (int, float)) and k != "episode":
                        curves.setdefault(k, {})[years_at[rec["episode"]]] = float(v)
        runs.append(curves)
    return runs


def curve(runs: list[dict], metric: str):
    """(years, mean, lo, hi) across runs at the years every run has reached, or None."""
    common = set.intersection(*(set(r.get(metric, {})) for r in runs)) if runs else set()
    if not common:
        return None
    xs = np.array(sorted(common))
    vals = np.array([[r[metric][x] for x in xs] for r in runs])
    return xs, vals.mean(0), vals.min(0), vals.max(0)


def oracle_profit(lag: str, domain: str) -> float | None:
    """Profit of the STFM policy with the true FParams (eval_new_domain, /stfm group, 'both')."""
    base = ROOT / "_hpc_experiments" / "reduced_vars" / lag / "default"
    for name in (f"{domain}_domain_eval.json", f"{domain}_domain_eval_domain_eval.json"):
        if (base / name).is_file():
            for group, rec in json.loads((base / name).read_text()).items():
                if Path(group).name == "stfm":
                    return float(rec["both"]["profit"])
    return None


def style_axis(ax, metric, xlabel=None, ylabel=True) -> None:
    ax.tick_params(colors="#5e5e5e", labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel and "Years" in xlabel:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=TEXT)
    if ylabel:
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=10, color=TEXT)
    if metric == "profit":
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))


SUMMARY_LABELS = {
    "profit_mean": "Mean profit, years 1-10",
    "profit_final": "Profit after year 10",
    "rmse_final": "NAVAIL RMSE after year 10",
}
METRIC_LABELS.update(SUMMARY_LABELS)


def summary(run: dict, name: str) -> float:
    profit, rmse = run.get("profit", {}), run.get("forecast_rmse_NAVAIL", {})
    if name == "profit_mean":
        vals = [v for x, v in profit.items() if x >= 1]
        return float(np.mean(vals)) if vals else np.nan
    if name == "profit_final":
        return profit[max(profit)] if profit else np.nan
    return rmse[max(rmse)] if rmse else np.nan


def summarize(runs: list[dict], name: str):
    """(mean, lo, hi) of a summary metric across runs; NaNs when there are none."""
    vals = np.array([summary(r, name) for r in runs], dtype=float)
    if len(vals) == 0 or np.all(np.isnan(vals)):
        return np.nan, np.nan, np.nan
    return float(np.nanmean(vals)), float(np.nanmin(vals)), float(np.nanmax(vals))


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


def legend_below(fig, handles, labels, ncol) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=2.6,
    )


ALLOCATORS = {"fixed": ("Fixed interval", "#00b894", "D"), "random": ("Random", "#257de0", "o")}
ROWS = ["profit_mean", "rmse_final"]


def figure(combos, exps, partial: bool) -> plt.Figure:
    arms = {c: find_arms(*c, exps) for c in combos}
    budgets = sorted({k[2] for a in arms.values() for k in a if k[1] in ALLOCATORS and 0 < k[2] < 250 and k[3] == 0})
    fig, axes = plt.subplots(2, len(combos), figsize=(3.2 * len(combos), 5.6), sharex=True, squeeze=False)
    for c, (lag, domain) in enumerate(combos):
        a = arms[(lag, domain)]
        floor, dense = load_runs(a.get((*FLOOR, 0.0)), partial), load_runs(a.get((*DENSE, 0.0)), partial)
        for r, metric in enumerate(ROWS):
            ax = axes[r, c]
            for runs, color, ls in ((floor, REF, (0, (5, 3))), (dense, "#1f1f1f", (0, (1, 1.5)))):
                if runs:
                    ax.axhline(summarize(runs, metric)[0], color=color, linestyle=ls, linewidth=1.6, zorder=3)
            if metric == "profit_mean" and (o := oracle_profit(lag, domain)) is not None:
                ax.axhline(o, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.6, zorder=3)
            for allocator, (label, color, marker) in ALLOCATORS.items():
                pts = [(b, *summarize(load_runs(a.get(("none", allocator, b, 0.0)), partial), metric)) for b in budgets]
                pts = [p for p in pts if p[1] == p[1]]
                if not pts:
                    continue
                xs, m, lo, hi = zip(*pts)
                ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=2)
                ax.plot(xs, m, color=color, linestyle="-", marker=marker, markersize=5, linewidth=2, zorder=4)
            ax.set_xscale("log")
            ax.set_xticks(budgets)
            ax.set_xticklabels([str(b) for b in budgets])
            ax.minorticks_off()
            style_axis(ax, metric, "Samples per season" if r == 1 else None, ylabel=c == 0)
            if metric == "profit_mean":
                ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
            if r == 0:
                ax.set_title(f"{lag_label(lag)}, {domain_label(domain)}", fontsize=11, color=TEXT)
    handles = [Line2D([], [], color=color, marker=marker, lw=2) for _, color, marker in ALLOCATORS.values()]
    labels = [label for label, _, _ in ALLOCATORS.values()]
    handles += [
        Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.6),
        Line2D([], [], color="#1f1f1f", ls=(0, (1, 1.5)), lw=1.8),
        Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.6),
    ]
    labels += ["No samples (stale STFM)", "Every day (250)", "True FParams (profit)"]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=2.6,
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domains", nargs="+", default=["nitro_mod", "nitro_mod2"])
    p.add_argument("--exps", nargs="+", default=["exp2"], help="Experiment folders to read (first match wins)")
    p.add_argument("--partial", action="store_true", help="Include runs that have not finished")
    args = p.parse_args()
    combos = [(lag, d) for lag in LAGS for d in args.domains]
    save(figure(combos, args.exps, args.partial), FIGURES / "budget" / "summary.png")


if __name__ == "__main__":
    main()
