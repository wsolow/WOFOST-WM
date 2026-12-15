"""Online STFM learning: where in the season each sampling strategy spends its samples.

    python3 -m plot.online_sampling_days --domain nitro_mod1 --budget 3
    python3 -m plot.online_sampling_days --domain all                  # budgets 1, 3, 5, 10 where run
    python3 -m plot.online_sampling_days --domain nitro_mod --budget 3 --include_claude

Columns: execution delay. Top row: share of seasons in which the policy applied nitrogen on
each day (from the random-sampling runs). Then one row per strategy: share of its samples in
each 10-day bin, pooled over both policies and all seasons (read from each run's
dataset.npz: obs_mask, actions_applied).

Output: plot/figures/online_learning/<domain>/sampling_days_b<budget>.png
(with --include_claude: plot/figures/online_learning/claude/<domain>_sampling_days_b<budget>.png)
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


DAYS, BIN = 250, 10
DEFAULT_BUDGETS = [1, 3, 5, 10]


def datasets(arm: Path | None, partial: bool) -> list:
    out = []
    for path in sorted(arm.iterdir()) if arm else []:
        if (path / "dataset.npz").exists() and ((path / "final_theta.npy").exists() or partial):
            out.append(np.load(path / "dataset.npz", allow_pickle=False))
    return out


def figure(domain: str, budget: int, exps, partial: bool) -> plt.Figure | None:
    arms = {lag: find_arms(lag, domain, exps) for lag in LAGS}
    strategies = [s for s in STRATEGIES if any((*s, budget, 0.0) in a for a in arms.values())]
    if not strategies:
        return None
    rows = 1 + len(strategies)
    fig, axes = plt.subplots(
        rows, len(LAGS), figsize=(4.6 * len(LAGS), 1.25 * rows + 0.8), sharex=True, squeeze=False, layout="constrained"
    )
    edges = np.arange(0, DAYS + BIN, BIN)
    centers = edges[:-1] + BIN / 2
    for c, lag in enumerate(LAGS):
        ax = axes[0, c]
        ctx = datasets(arms[lag].get(("none", "random", budget, 0.0)), partial)
        if ctx:
            n_applied = np.concatenate([d["actions_applied"][:, :, 0] > 0 for d in ctx], axis=1).mean(axis=1)
            ax.bar(np.arange(len(n_applied)), n_applied, width=1.0, color="#5e5e5e", linewidth=0)
        ax.set_title(lag_label(lag), fontsize=11, color=TEXT)
        style_axis(ax, None, ylabel=False)
        if c == 0:
            ax.set_ylabel("N applied\n(share)", fontsize=9, color=TEXT)
        for r, s in enumerate(strategies, start=1):
            ax = axes[r, c]
            label, color, _ = STRATEGIES[s]
            data = datasets(arms[lag].get((*s, budget, 0.0)), partial)
            if data:
                days = np.concatenate([np.nonzero(d["obs_mask"])[0] for d in data])
                ax.bar(
                    centers,
                    np.histogram(days, bins=edges)[0] / max(len(days), 1),
                    width=BIN - 2,
                    color=color,
                    linewidth=0,
                    zorder=3,
                )
                ax.text(
                    0.99,
                    0.92,
                    f"{len(days)} samples",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    color="#5e5e5e",
                )
            else:
                ax.text(
                    0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#5e5e5e"
                )
            style_axis(ax, None, "Day of season" if r == rows - 1 else None, ylabel=False)
            if c == 0:
                ax.set_ylabel(label.replace(", ", ",\n").replace(" ", "\n", 1), fontsize=8.5, color=TEXT)
    for r in range(1, rows):  # common y-scale per row
        top = max(ax.get_ylim()[1] for ax in axes[r])
        for ax in axes[r]:
            ax.set_ylim(0, top)
    axes[-1, 0].set_xlim(0, DAYS)
    fig.suptitle(
        f"{domain_label(domain)} ({domain}): where samples land ({budget} sample{'s' if budget > 1 else ''}" "/season)",
        fontsize=12,
        color=TEXT,
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", default="all", help="Crop domain folder name (nitro_mod1, ...) or 'all'")
    p.add_argument("--budget", type=int, nargs="+", default=DEFAULT_BUDGETS)
    p.add_argument("--include_claude", action="store_true", help="Add the Claude sampler arms (exp3_claude)")
    p.add_argument("--partial", action="store_true", help="Include runs that have not finished")
    args = p.parse_args()
    exps = CLAUDE_EXPS + EXPS if args.include_claude else EXPS
    domains = all_domains(CLAUDE_EXPS if args.include_claude else exps) if args.domain == "all" else [args.domain]
    for domain in domains:
        for b in args.budget:
            fig = figure(domain, b, exps, args.partial)
            if fig is not None:
                save(
                    fig,
                    (
                        FIGURES / "claude" / f"{domain}_sampling_days_b{b}.png"
                        if args.include_claude
                        else FIGURES / domain / f"sampling_days_b{b}.png"
                    ),
                )


if __name__ == "__main__":
    main()
