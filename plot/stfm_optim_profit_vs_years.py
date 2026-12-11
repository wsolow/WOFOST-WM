"""Plot average eval profit vs. years of data collected for STFM optimization runs.

Each directory passed is searched recursively for ``metrics.jsonl`` files (one per
run, written by ``rl.stfm.run_stfm_optim``). The eval profit of every run found under
a directory is averaged, and one line is drawn per directory.

Years of data at an eval point = cumulative number of seasons collected in the
``episode`` records up to and including that eval's episode (episode 0 eval = 0 years).

The shaded band spans the min and max across a directory's runs (``--band std`` for
+/- 1 std). Lines labelled CMA-ES, BayesOpt or Adam keep a fixed color in every figure.

Example:
    python3 -m plot.stfm_optim_profit_vs_years \
        --dirs _stfm_runs/cmaes/random/reduced_vars/idaho_lag0/nitro_mod \
               _stfm_runs/bayesopt/random/reduced_vars/idaho_lag0/nitro_mod \
               _stfm_runs/adam/random/reduced_vars/idaho_lag0/nitro_mod \
        --labels CMA-ES BayesOpt Adam \
        --domain_eval _hpc_experiments/reduced_vars/idaho_lag0/default/nitro_mod_domain_eval_domain_eval.json \
        --sp_eval _hpc_experiments/all_vars/idaho_lag0/default/base/sp_nitro_mod_domain_eval.json \
        --title "Execution Delay 0, Domain 1" --out plot/figures/stfm_optim/profit_lag0_nitro_mod.png

Baselines are dashed horizontal lines spanning the whole x-range, read from
``rl.eval.eval_new_domain`` JSON summaries for the new domain (its ``mparams``
evaluation):

    --domain_eval  RL run groups ending in /base, /forecast, /stfm: Base, Forecast, and
                   STFM (Oracle Params) (the /stfm group's ``both`` evaluation)
    --sp_eval      a ``--no-rl`` evaluation: Standard Practice

A missing file or group leaves that baseline out. Baselines from the files are drawn
for ``--metric profit`` only. Other baselines can be given by hand
(--baseline NAME --value NUMBER, paired in order); both flags accept several values
and may be repeated, e.g. ``--baseline a --value 1 --baseline b --value 2``.
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np


def load_run(path, metric="profit"):
    """Return {years_of_data: eval metric} for a single metrics.jsonl file."""
    years_by_episode = {0: 0}
    evals = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # partially written last line of a live run
                continue
            if rec.get("kind") == "episode":
                years_by_episode[rec["episode"]] = len(rec.get("years", [None]))
            elif rec.get("kind") == "eval" and metric in rec:
                evals[rec["episode"]] = rec[metric]

    out = {}
    for ep, val in evals.items():
        n_years = sum(v for e, v in years_by_episode.items() if e <= ep)
        out[n_years] = val
    return out


TEXT = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"
# One color per optimizer, fixed by label so a figure missing a directory keeps the others' colors.
OPTIM_COLORS = {"CMA-ES": "#00b894", "BayesOpt": "#6a4ce2", "Adam": "#f47230"}
EXTRA_COLORS = ("#257de0", "#f2a600", "#ee7fac", "#008a17", "#ec4647")
# (label, color, linestyle) per baseline, colored as in plot/updating_stfm_params.py; Base is one
# step darker there so it reads as a line.
BASELINE_STYLE = {
    "Standard Practice": ("Standard Practice", "#8c8c8c", (0, (5, 3))),
    "Base": ("Base", "#519ced", (0, (5, 3))),
    "Forecast": ("Forecast", "#1b64be", (0, (5, 3))),
    "STFM Oracle": ("STFM (Oracle Params)", "#a83a05", (0, (1, 2))),
}


def load_baselines(domain_eval=None, sp_eval=None):
    """{baseline key: new-domain profit} from eval_new_domain JSON summaries; missing ones are left out."""

    def read(path):
        if path is None:
            return {}
        if not os.path.isfile(path):
            print(f"[warn] no eval summary at {path}; leaving its baselines out")
            return {}
        with open(path) as f:
            return json.load(f)

    out = {}
    for group, rec in read(domain_eval).items():
        variant = os.path.basename(os.path.normpath(group))
        if variant == "base":
            out["Base"] = rec["mparams"]["profit"]
        elif variant == "forecast":
            out["Forecast"] = rec["mparams"]["profit"]
        elif variant == "stfm":
            out["STFM Oracle"] = rec["both"]["profit"]
    sp = read(sp_eval)
    if sp:
        out["Standard Practice"] = float(np.mean([rec["mparams"]["profit"] for rec in sp.values()]))
    for key in BASELINE_STYLE:
        print(f"baseline {key}: {out[key]:.2f}" if key in out else f"baseline {key}: (none)")
    return out


def find_runs(directory):
    runs = []
    for root, _, files in os.walk(directory):
        if "metrics.jsonl" in files:
            runs.append(os.path.join(root, "metrics.jsonl"))
    return sorted(runs)


def aggregate(directory, metric="profit", min_runs=1):
    """Average a metric across all runs under directory.

    Returns (years, mean, std, lo, hi, counts, n_runs), where lo/hi are the min/max across
    runs. A years value is kept only if at least ``min_runs`` runs have reached it (runs
    still in progress are shorter).
    """
    runs = find_runs(directory)
    by_years = defaultdict(list)
    for r in runs:
        for y, v in load_run(r, metric).items():
            by_years[y].append(v)
    ys = sorted(y for y, vals in by_years.items() if len(vals) >= min_runs)
    mean = np.array([np.mean(by_years[y]) for y in ys])
    std = np.array([np.std(by_years[y]) for y in ys])
    lo = np.array([np.min(by_years[y]) for y in ys])
    hi = np.array([np.max(by_years[y]) for y in ys])
    counts = np.array([len(by_years[y]) for y in ys])
    return np.array(ys), mean, std, lo, hi, counts, len(runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", help="One or more parent directories; one line is plotted per directory.")
    p.add_argument(
        "--out", "-o", default="plot/figures/stfm_optim/profit_vs_years.png", help="Output filename for the figure."
    )
    p.add_argument("--labels", nargs="+", default=None, help="Legend labels, one per directory (default: dir path).")
    p.add_argument("--metric", default="profit", help="Eval metric to plot (default: profit).")
    p.add_argument(
        "--min_runs", type=int, default=1, help="Only plot points that at least this many runs have reached."
    )
    p.add_argument("--no_band", action="store_true", help="Do not shade a band across runs.")
    p.add_argument(
        "--band", choices=("minmax", "std"), default="minmax", help="Band across runs: min-max or +/- 1 std."
    )
    p.add_argument("--domain_eval", default=None, help="eval_new_domain JSON with base/forecast/stfm run groups.")
    p.add_argument("--sp_eval", default=None, help="eval_new_domain --no-rl JSON (Standard Practice).")
    p.add_argument(
        "--baseline",
        nargs="+",
        action="extend",
        default=[],
        help="Name(s) of horizontal baseline line(s); paired in order with --value.",
    )
    p.add_argument(
        "--value",
        nargs="+",
        action="extend",
        type=float,
        default=[],
        help="Y value(s) of the baseline(s), one per --baseline.",
    )
    p.add_argument("--title", default=None)
    args = p.parse_args()

    if len(args.baseline) != len(args.value):
        p.error(f"got {len(args.baseline)} --baseline names but {len(args.value)} --value entries")

    if args.labels is not None and len(args.labels) != len(args.dirs):
        p.error(f"--labels has {len(args.labels)} entries but {len(args.dirs)} dirs were given")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    extra = iter(EXTRA_COLORS)
    xmax = 0
    for i, d in enumerate(args.dirs):
        # matplotlib hides legend labels starting with "_" (e.g. _stfm_runs/...)
        label = args.labels[i] if args.labels else os.path.normpath(d).lstrip("_")
        ys, mean, std, lo, hi, counts, n_runs = aggregate(d, args.metric, args.min_runs)
        if n_runs == 0 or len(ys) == 0:
            print(f"[warn] no usable runs under {d}")
            continue
        print(f"{label}: {n_runs} runs, years {ys.min()}-{ys.max()}, runs per point {counts.min()}-{counts.max()}")
        color = OPTIM_COLORS.get(label) or next(extra)
        if not args.no_band and n_runs > 1:
            band = (lo, hi) if args.band == "minmax" else (mean - std, mean + std)
            ax.fill_between(ys, *band, color=color, alpha=0.15, linewidth=0, zorder=2)
        ax.plot(ys, mean, color=color, marker="o", markersize=4, linewidth=2, label=f"{label} (n={n_runs})", zorder=4)
        xmax = max(xmax, ys.max())

    # Baselines: horizontal lines across the full axis width.
    baselines = load_baselines(args.domain_eval, args.sp_eval) if args.metric == "profit" else {}
    for key, (name, color, style) in BASELINE_STYLE.items():
        if key in baselines:
            ax.axhline(baselines[key], color=color, linestyle=style, linewidth=1.8, label=name, zorder=3)
    for name, value in zip(args.baseline, args.value):
        ax.axhline(value, color=next(extra), linestyle=(0, (5, 2, 1, 2)), linewidth=1.8, label=name, zorder=3)
        print(f"baseline {name}: {value:g}")

    ax.set_xlim(0, xmax if xmax else 1)
    if args.metric == "profit":
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.04)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Years of data collected", fontsize=11, color=TEXT)
    ylabel = "Seasonal Profit" if args.metric == "profit" else f"Average eval {args.metric}"
    ax.set_ylabel(ylabel, fontsize=11, color=TEXT)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    if args.title:
        ax.set_title(args.title, fontsize=12, color=TEXT, pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9.5, handlelength=2.6)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
