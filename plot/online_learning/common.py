"""Shared loading, summaries and styling for the online-learning figures (E2-E4).

Runs live in ``_stfm_runs/online_learning/<exp>/<lag>/<domain>/<arm>/<policy run>/`` (see
``_exp_config/stfm/runs/make_commands.py``). An arm is looked up in every experiment
directory given, so E3 can reuse the random/fixed arms that E2 already ran.

Summary metrics of one run:
    profit_mean   mean eval profit over years 1-10 (rewards learning fast)
    profit_final  eval profit after the last year
    rmse_final    season-long NAVAIL forecast RMSE (normalized by its state range) after the last year
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "_stfm_runs" / "online_learning"
FIGURES = Path(__file__).resolve().parent / "figures"

COMBOS = {
    ("idaho_lag0", "nitro_mod"): "Delay 0, Domain 1",
    ("idaho_lag0", "nitro_mod2"): "Delay 0, Domain 2",
    ("idaho_lag7", "nitro_mod"): "Delay 7, Domain 1",
    ("idaho_lag7", "nitro_mod2"): "Delay 7, Domain 2",
    ("idaho_lag0", "nitro_mod4"): "Delay 0, Domain 4",
    ("idaho_lag0", "nitro_mod5"): "Delay 0, Domain 5",
    ("idaho_lag0", "nitro_mod6"): "Delay 0, Domain 6",
    ("idaho_lag7", "nitro_mod4"): "Delay 7, Domain 4",
    ("idaho_lag7", "nitro_mod5"): "Delay 7, Domain 5",
    ("idaho_lag7", "nitro_mod6"): "Delay 7, Domain 6",
}
ACTIVE_COMBOS = [("idaho_lag0", "nitro_mod"), ("idaho_lag7", "nitro_mod")]
E2_COMBOS = [(lag, domain) for lag in ("idaho_lag0", "idaho_lag7") for domain in ("nitro_mod", "nitro_mod2")]

# eval_new_domain summaries: the /stfm group's "both" evaluation is the policy with the true FParams
_DOMAIN_EVAL = {
    ("idaho_lag0", "nitro_mod"): "idaho_lag0/default/nitro_mod_domain_eval_domain_eval.json",
    ("idaho_lag0", "nitro_mod2"): "idaho_lag0/default/nitro_mod2_domain_eval.json",
    ("idaho_lag7", "nitro_mod"): "idaho_lag7/default/nitro_mod_domain_eval.json",
    ("idaho_lag7", "nitro_mod2"): "idaho_lag7/default/nitro_mod2_domain_eval.json",
    **{
        (lag, f"nitro_mod{n}"): f"{lag}/default/nitro_mod{n}_domain_eval.json"
        for lag in ("idaho_lag0", "idaho_lag7")
        for n in (4, 5, 6)
    },
}

METRIC_LABELS = {
    "profit": "Seasonal Profit",
    "forecast_rmse_NAVAIL": "NAVAIL forecast RMSE",
    "param_error": "Parameter error",
    "profit_mean": "Mean profit, years 1-10",
    "profit_final": "Profit after year 10",
    "rmse_final": "NAVAIL RMSE after year 10",
}

# Sampling strategies (score, allocator) -> (label, color, linestyle, marker). Hues are the reference
# categorical palette in its fixed slot order; the non-causal oracle is dashed.
STRATEGIES = {
    ("none", "random"): ("Random", "#257de0", "-", "o"),
    ("prediction_uncertainty", "budget_paced"): ("Prediction uncertainty", "#f47230", "-", "s"),
    ("none", "fixed"): ("Fixed interval", "#00b894", "-", "D"),
    ("prediction_uncertainty", "planned"): ("Pred. uncertainty, planned (oracle)", "#f2a600", "--", "v"),
    ("decision_disagreement", "budget_paced"): ("Decision disagreement", "#ee7fac", "-", "^"),
    ("parameter_information", "budget_paced"): ("Parameter information", "#6a4ce2", "-", "P"),
}

# One-hue ramp (light to dark = more samples per season), assigned to budgets in increasing order.
BUDGET_RAMP = ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]


def budget_colors(budgets) -> dict:
    return dict(zip(sorted(budgets), BUDGET_RAMP))


TEXT = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"
GRID = "#e5e5e5"
REF = "#8c8c8c"  # stale-STFM / reference lines
ORACLE = "#a83a05"


def arm_name(score: str, allocator: str, budget: int, noise: float | None = None) -> str:
    name = f"{score}_{allocator}_b{budget}"
    return name if noise is None else f"{name}_noise{noise:g}"


def load_run(path: Path) -> dict:
    """One run's eval curves {metric: {years: value}} plus sampled days per episode."""
    evals, years_at, sample_days = {}, {0: 0}, []
    years = 0
    with open(path / "metrics.jsonl") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # run still writing
                continue
            if rec["kind"] == "episode":
                years += len(rec["years"])
                years_at[rec["episode"]] = years
                sample_days.append(rec.get("sample_days", []))
            elif rec["kind"] == "eval":
                evals[rec["episode"]] = rec
    curves = {}
    for ep, rec in evals.items():
        if ep not in years_at:
            continue
        for k, v in rec.items():
            if isinstance(v, (int, float)) and k not in ("episode",):
                curves.setdefault(k, {})[years_at[ep]] = float(v)
    return {"path": path, "curves": curves, "sample_days": sample_days, "finished": (path / "final_theta.npy").exists()}


def load_arm(exps: list[str], lag: str, domain: str, arm: str, finished_only: bool = True) -> list[dict]:
    """All runs of an arm, searched in each experiment directory (first one holding the arm wins)."""
    for exp in exps:
        d = RUNS / exp / lag / domain / arm
        if d.is_dir():
            runs = [load_run(p) for p in sorted(d.iterdir()) if (p / "metrics.jsonl").exists()]
            return [r for r in runs if r["finished"] or not finished_only]
    return []


def curve(runs: list[dict], metric: str):
    """(years, mean, lo, hi) across runs, at years every run has reached."""
    if not runs:
        return None
    common = set.intersection(*(set(r["curves"].get(metric, {})) for r in runs))
    if not common:
        return None
    xs = np.array(sorted(common))
    vals = np.array([[r["curves"][metric][x] for x in xs] for r in runs])
    return xs, vals.mean(0), vals.min(0), vals.max(0)


def draw_curve(ax, runs, metric, color, ls="-", marker="o", lw=2.0, z=4):
    """Mean line (band = min/max across runs when there are several). False if nothing to draw."""
    c = curve(runs, metric)
    if c is None:
        return False
    xs, mean, lo, hi = c
    if len(runs) > 1:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=z - 2)
    ax.plot(xs, mean, color=color, linestyle=ls, marker=marker, markersize=3.5, linewidth=lw, zorder=z)
    return True


def summary(run: dict, name: str) -> float:
    profit = run["curves"].get("profit", {})
    rmse = run["curves"].get("forecast_rmse_NAVAIL", {})
    if name == "profit_mean":
        vals = [v for x, v in profit.items() if x >= 1]
        return float(np.mean(vals)) if vals else np.nan
    if name == "profit_final":
        return profit[max(profit)] if profit else np.nan
    if name == "rmse_final":
        return rmse[max(rmse)] if rmse else np.nan
    raise KeyError(name)


def summarize(runs: list[dict], name: str):
    """(mean, lo, hi) of a summary metric across runs; NaNs when there are none."""
    vals = np.array([summary(r, name) for r in runs], dtype=float)
    if len(vals) == 0 or np.all(np.isnan(vals)):
        return np.nan, np.nan, np.nan
    return float(np.nanmean(vals)), float(np.nanmin(vals)), float(np.nanmax(vals))


def oracle_profit(lag: str, domain: str) -> float | None:
    """Profit of the STFM policy with the true FParams, from the eval_new_domain summary."""
    path = ROOT / "_hpc_experiments" / "reduced_vars" / _DOMAIN_EVAL[(lag, domain)]
    if not path.is_file():
        return None
    for group, rec in json.loads(path.read_text()).items():
        if os.path.basename(os.path.normpath(group)) == "stfm":
            return float(rec["both"]["profit"])
    return None


def style_axis(ax, metric: str | None = None, xlabel: str | None = None, ylabel: bool = True) -> None:
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=TEXT)
    if metric and ylabel:
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=10, color=TEXT)
    if metric in ("profit", "profit_mean", "profit_final"):
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))


def legend_below(fig, handles, labels, ncol=None) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol or len(labels),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=2.6,
    )


def save(fig, name: str, out_dir: Path | None = None) -> Path:
    out = (out_dir or FIGURES) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")
    return out


def run_settings():
    """The experiment settings module (_exp_config/stfm/runs/make_commands.py), so plots match the runs."""
    import importlib.util

    path = ROOT / "_exp_config" / "stfm" / "runs" / "make_commands.py"
    spec = importlib.util.spec_from_file_location("stfm_make_commands", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIGURES_ADDL = ROOT / "plot" / "figures" / "addl_nitro_mods"


def suite(name: str) -> dict:
    """Run and figure settings of an experiment suite, so one plotting module serves both.

    orig: E3/E4 on nitro_mod (E2 holds the floor and the shared random/fixed arms).
    addl: exp3_addl/exp4_addl on the multi-parameter shifts nitro_mod4/5/6.
    Keys: exps (searched in order for noise-free arms), floor_exps (budget-0 and every-day arms),
    noise_exps, combos, budgets, strategies, noise (nonzero levels), e4_budget, figures (dir).
    """
    s = run_settings()
    if name == "orig":
        return {
            "exps": ["exp3", "exp2"],
            "floor_exps": ["exp2"],
            "noise_exps": ["exp4"],
            "combos": ACTIVE_COMBOS,
            "budgets": [1, 2, 3, 5, 7, 10],
            "strategies": list(STRATEGIES),
            "e4_strategies": [tuple(a) for a in s.E4_ARMS],
            "noise": list(s.E4_NOISE),
            "e4_budgets": [s.E4_BUDGET],
            "figures": FIGURES,
        }
    if name == "addl":
        return {
            "exps": ["exp3_addl"],
            "floor_exps": ["exp3_addl"],
            "noise_exps": ["exp4_addl"],
            "combos": [tuple(c) for c in s.ADDL_COMBOS],
            "budgets": list(s.ADDL_BUDGETS),
            "strategies": [tuple(a) for a in s.ADDL_ARMS],
            "e4_strategies": [tuple(a) for a in s.ADDL_ARMS],
            "noise": list(s.ADDL_NOISE),
            "e4_budgets": list(s.ADDL_BUDGETS),
            "figures": FIGURES_ADDL,
        }
    raise ValueError(f"unknown suite {name!r}")
