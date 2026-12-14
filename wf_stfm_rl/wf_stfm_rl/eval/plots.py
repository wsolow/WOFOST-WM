"""Figures for ``rl.hybrid.eval_sample`` (matplotlib, PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order: color follows the estimator, never its rank
ESTIMATOR_COLORS = {"refit": "#257de0", "refit_light": "#f47230", "posterior_mean": "#00b894", "oracle": "#f2a600"}
TEXT, GRID = "#333333", "#e5e5e5"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def pareto(summary: dict, out: Path, group: str = "all", title_suffix: str = "") -> None:
    """Online profit and final regret against samples per field-season, one point per (policy, estimator)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    keys = list(summary)
    for ax, metric, ylabel in (
        (axes[0], "online_profit_per_season", "Online profit per season ($/ha)"),
        (axes[1], "final_regret", "Regret after the last season ($/ha)"),
    ):
        for est, color in ESTIMATOR_COLORS.items():
            pts = sorted(
                [
                    (summary[k][group]["samples_per_season"], summary[k][group][metric], summary[k]["policy"])
                    for k in keys
                    if summary[k]["estimator"] == est
                ]
            )
            if not pts:
                continue
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "o",
                ms=8,
                color=color,
                mec="white",
                mew=2,
                label=est.replace("_", " "),
            )
            if est == "refit":
                for x, y, name in pts:
                    ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT)
        ax.set_xlabel("Samples per field per season", color=TEXT)
        ax.set_ylabel(ylabel, color=TEXT)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Budget policies on {group} fields{title_suffix}", color=TEXT, fontsize=11)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def estimator_curves(summary: dict, policies: list[str], out: Path, group: str = "all") -> None:
    """Regret and parameter error by season per estimator, one column per policy."""
    fig, axes = plt.subplots(
        2, len(policies), figsize=(3.2 * len(policies), 5.5), squeeze=False, constrained_layout=True, sharey="row"
    )
    for j, pol in enumerate(policies):
        for i, (metric, ylabel) in enumerate(
            (("regret_by_season", "Regret ($/ha)"), ("param_error_by_season", "Parameter RMSE (unit)"))
        ):
            ax = axes[i, j]
            for est, color in ESTIMATOR_COLORS.items():
                key = f"{pol}|{est}"
                if key not in summary:
                    continue
                y = summary[key][group][metric]
                ax.plot(
                    range(1, len(y) + 1),
                    y,
                    "-o",
                    lw=2,
                    ms=6,
                    color=color,
                    mec="white",
                    mew=1.5,
                    label=est.replace("_", " "),
                )
            if i == 0:
                ax.set_title(pol, color=TEXT, fontsize=10)
            if j == 0:
                ax.set_ylabel(ylabel, color=TEXT)
            if i == 1:
                ax.set_xlabel("After season", color=TEXT)
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"theta_hat estimators, {group} fields", color=TEXT, fontsize=11)
    fig.savefig(out, dpi=150)
    plt.close(fig)


POLICY_COLORS = {"baseline": "#257de0", "learned": "#f47230", "greedy": "#00b894"}  # fixed categorical order


def net_value(summary: dict, out: Path, group: str, costs, title_suffix: str = "") -> None:
    """Net value per season (online profit - cost x samples) against samples, one panel per cost.

    Cost-independent baselines appear in every panel; cost-aware runs (``<policy>@<cost>``) in
    their own cost's panel only. ``refit`` estimator runs only."""
    costs = list(costs)
    fig, axes = plt.subplots(1, len(costs), figsize=(4 * len(costs), 3.8), constrained_layout=True, squeeze=False)
    for ax, c in zip(axes[0], costs):
        for kind, color in POLICY_COLORS.items():
            pts = []
            for s in summary.values():
                if s["estimator"] != "refit":
                    continue
                name = s["policy"]
                base, _, at = name.partition("@")
                if at and float(at) != c:
                    continue
                k = "learned" if base.startswith("learned") else "greedy" if base.startswith("greedy") else "baseline"
                if k != kind:
                    continue
                g = s[group]
                pts.append((g["samples_per_season"], g["net_per_season"][f"{c:g}"], base.split(":")[-1][:18]))
            if not pts:
                continue
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=8, color=color, mec="white", mew=2, label=kind)
            for x, y, name in pts:
                ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT)
        ax.set_title(f"cost {c:g} $/sample", color=TEXT, fontsize=10)
        ax.set_xlabel("Samples per field per season", color=TEXT)
        _style(ax)
    axes[0, 0].set_ylabel("Net value per season ($/ha)", color=TEXT)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Net value on {group} fields{title_suffix}", color=TEXT, fontsize=11)
    fig.savefig(out, dpi=150)
    plt.close(fig)
