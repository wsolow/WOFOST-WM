"""Claude as the STFM optimizer (weight-space programming) vs the numerical optimizers.

    python3 -m plot.online_claude_vs_optimizers
    python3 -m plot.online_claude_vs_optimizers --partial      # include unfinished runs

Reads ``_stfm_runs/<optimizer>/random/reduced_vars/<lag>/<domain>/<policy>/metrics.jsonl``
(adam_random.yaml / claude_random.yaml etc.: 20 seasons, random sampling, budget 10).
Columns: delay/domain. Rows: eval profit, NAVAIL forecast RMSE, parameter error vs years of
data; mean of the two policies with their range as a band. Dotted red: true FParams (profit).

The Claude sampler arms (exp3_claude) are plotted by the sampling scripts with
``--include_claude`` (online_sampling_curves.py, online_sampling_summary.py,
online_sampling_days.py).

Output: plot/figures/online_learning/claude/claude_vs_optimizers.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "plot" / "figures" / "online_learning" / "claude" / "claude_vs_optimizers.png"
COMBOS = [(lag, d) for lag in ("idaho_lag0", "idaho_lag7") for d in ("nitro_mod", "nitro_mod2")]
OPTIMIZERS = {
    "adam": ("Adam", "#257de0"),
    "cmaes": ("CMA-ES", "#00b894"),
    "bayesopt": ("BayesOpt", "#6a4ce2"),
    "claude": ("Claude (weight-space programming)", "#e11d48"),
}
METRICS = {
    "profit": "Seasonal Profit",
    "forecast_rmse_NAVAIL": "NAVAIL forecast RMSE",
    "param_error": "Parameter error",
}
TEXT, GRID, ORACLE = "#1f1f1f", "#e5e5e5", "#a83a05"


def combo_label(lag: str, domain: str) -> str:
    return f"Delay {lag.removeprefix('idaho_lag')}, Domain {domain.removeprefix('nitro_mod') or '1'}"


def load_run(path: Path) -> dict:
    """{metric: {years of data: value}} from one run's eval records."""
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
    return curves


def optimizer_runs(name: str, lag: str, domain: str, partial: bool) -> list[dict]:
    d = ROOT / "_stfm_runs" / name / "random" / "reduced_vars" / lag / domain
    paths = sorted(d.iterdir()) if d.is_dir() else []
    return [
        load_run(p) for p in paths if (p / "metrics.jsonl").exists() and ((p / "final_theta.npy").exists() or partial)
    ]


def curve(runs: list[dict], metric: str):
    common = set.intersection(*(set(r.get(metric, {})) for r in runs)) if runs else set()
    if not common:
        return None
    xs = np.array(sorted(common))
    vals = np.array([[r[metric][x] for x in xs] for r in runs])
    return xs, vals.mean(0), vals.min(0), vals.max(0)


def oracle_profit(lag: str, domain: str) -> float | None:
    base = ROOT / "_hpc_experiments" / "reduced_vars" / lag / "default"
    for name in (f"{domain}_domain_eval.json", f"{domain}_domain_eval_domain_eval.json"):
        if (base / name).is_file():
            for group, rec in json.loads((base / name).read_text()).items():
                if Path(group).name == "stfm":
                    return float(rec["both"]["profit"])
    return None


def figure(partial: bool) -> plt.Figure:
    fig, axes = plt.subplots(
        len(METRICS), len(COMBOS), figsize=(4.2 * len(COMBOS), 2.7 * len(METRICS)), sharex=True, squeeze=False
    )
    counts = dict.fromkeys(OPTIMIZERS, 0)
    for c, (lag, domain) in enumerate(COMBOS):
        for name, (_, color) in OPTIMIZERS.items():
            runs = optimizer_runs(name, lag, domain, partial)
            counts[name] += len(runs)
            for r, metric in enumerate(METRICS):
                cv = curve(runs, metric)
                if cv is None:
                    continue
                xs, mean, lo, hi = cv
                axes[r, c].fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)
                axes[r, c].plot(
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
        for r, (metric, label) in enumerate(METRICS.items()):
            ax = axes[r, c]
            ax.tick_params(colors="#5e5e5e", labelsize=9)
            ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            if c == 0:
                ax.set_ylabel(label, fontsize=10, color=TEXT)
            if r == len(METRICS) - 1:
                ax.set_xlabel("Years of data", fontsize=10, color=TEXT)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            if metric == "profit":
                ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        axes[0, c].set_title(combo_label(lag, domain), fontsize=11, color=TEXT)
    names = [n for n in OPTIMIZERS if counts[n]]
    handles = [Line2D([], [], color=OPTIMIZERS[n][1], lw=2) for n in names]
    labels = [f"{OPTIMIZERS[n][0]} (n={counts[n]})" for n in names]
    handles.append(Line2D([], [], color=ORACLE, ls=(0, (1, 2)), lw=1.4))
    labels.append("True FParams (profit)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=2.6,
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partial", action="store_true", help="Include runs that have not finished")
    args = p.parse_args()
    fig = figure(args.partial)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
