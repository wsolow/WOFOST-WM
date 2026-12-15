"""Online STFM learning: learning curves per sampling strategy, one panel per sample budget.

    python3 -m plot.online_sampling_curves --domain nitro_mod1            # profit
    python3 -m plot.online_sampling_curves --domain nitro_mod1 --metric forecast_rmse_NAVAIL
    python3 -m plot.online_sampling_curves --domain all                   # every domain with runs
    python3 -m plot.online_sampling_curves --domain nitro_mod --include_claude

Rows: execution delay (lag0, lag7). Columns: samples per season. One line per sampling
strategy (mean of the two trained policies, band = their range), with the stale STFM
(no samples, dashed gray) and, for profit, the policy with the true FParams (dotted red).
Arms are discovered from the run folders of every online-learning experiment, so a domain
shows whatever has been run for it (noise-free arms only).

Output: plot/figures/online_learning/<domain>/sampling_curves_<profit|rmse>.png
(with --include_claude: plot/figures/online_learning/claude/<domain>_sampling_curves_*.png)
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
EXPS = ["exp3", "exp4"]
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


def figure(domain: str, metric: str, exps, partial: bool) -> plt.Figure | None:
    arms = {lag: find_arms(lag, domain, exps) for lag in LAGS}
    keys = {k for a in arms.values() for k in a if k[3] == 0 and k[:3] not in (FLOOR, DENSE)}
    budgets = sorted({k[2] for k in keys})
    strategies = [s for s in STRATEGIES if any(k[:2] == s for k in keys)]
    if not budgets:
        return None
    fig, axes = plt.subplots(
        len(LAGS),
        len(budgets),
        figsize=(2.55 * len(budgets) + 0.6, 2.7 * len(LAGS)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for r, lag in enumerate(LAGS):
        floor = curve(load_runs(arms[lag].get((*FLOOR, 0.0)), partial), metric)
        oracle = oracle_profit(lag, domain) if metric == "profit" else None
        for c, b in enumerate(budgets):
            ax = axes[r, c]
            if floor is not None:
                ax.plot(floor[0], floor[1], color=REF, linestyle=(0, (5, 3)), linewidth=1.4, zorder=3)
            if oracle is not None:
                ax.axhline(oracle, color=ORACLE, linestyle=(0, (1, 2)), linewidth=1.4, zorder=3)
            for s in strategies:
                cv = curve(load_runs(arms[lag].get((*s, b, 0.0)), partial), metric)
                if cv is None:
                    continue
                xs, mean, lo, hi = cv
                _, color, ls = STRATEGIES[s]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                ax.plot(xs, mean, color=color, linestyle=ls, linewidth=1.8, zorder=4)
            style_axis(ax, metric, "Years of data" if r == len(LAGS) - 1 else None, ylabel=c == 0)
            if r == 0:
                ax.set_title(f"{b} sample{'s' if b > 1 else ''}/season", fontsize=10.5, color=TEXT)
        axes[r, -1].text(
            1.04,
            0.5,
            lag_label(lag),
            transform=axes[r, -1].transAxes,
            rotation=-90,
            va="center",
            fontsize=10,
            color=TEXT,
        )
    handles = [Line2D([], [], color=STRATEGIES[s][1], ls=STRATEGIES[s][2], lw=2) for s in strategies]
    labels = [STRATEGIES[s][0] for s in strategies]
    handles.append(Line2D([], [], color=REF, ls=(0, (5, 3)), lw=1.4))
    labels.append("No samples (stale STFM)")
    if metric == "profit":
        handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4))
        labels.append("True FParams")
    fig.suptitle(f"{domain_label(domain)} ({domain}): learning curves by sampling strategy", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, len(labels)),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=2.6,
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="all", help="Crop domain folder name (nitro_mod1, ...) or 'all'")
    p.add_argument("--metric", default="profit", choices=list(METRIC_LABELS))
    p.add_argument("--include_claude", action="store_true", help="Add the Claude sampler arms (exp3_claude)")
    p.add_argument("--partial", action="store_true", help="Include runs that have not finished")
    args = p.parse_args()
    exps = CLAUDE_EXPS + EXPS if args.include_claude else EXPS
    domains = all_domains(CLAUDE_EXPS if args.include_claude else exps) if args.domain == "all" else [args.domain]
    tag = "profit" if args.metric == "profit" else "rmse"
    for domain in domains:
        fig = figure(domain, args.metric, exps, args.partial)
        if fig is None:
            print(f"No noise-free sampling runs for {domain}")
            continue
        out = (
            FIGURES / "claude" / f"{domain}_sampling_curves_{tag}.png"
            if args.include_claude
            else FIGURES / domain / f"sampling_curves_{tag}.png"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
