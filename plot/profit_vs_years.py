"""Plot average eval profit vs. years of data collected for STFM optimization runs.

Each directory passed is searched recursively for ``metrics.jsonl`` files (one per
run, written by ``rl.stfm.run_stfm_optim``). The eval profit of every run found under
a directory is averaged, and one line is drawn per directory.

Years of data at an eval point = cumulative number of seasons collected in the
``episode`` records up to and including that eval's episode (episode 0 eval = 0 years).

Example:
    python3 -m plot.profit_vs_years \
        _stfm_runs/bayesopt/random/reduced_vars/idaho_lag0/nitro_mod \
        _stfm_runs/adam/random/reduced_vars/idaho_lag0/nitro_mod \
        _stfm_runs/cmaes/random/reduced_vars/idaho_lag0/nitro_mod \
        --labels bayesopt adam cmaes --out profit_vs_years.png \
        --baseline "Default policy" "Oracle STFM" --value 5744.2 5651.7

Baselines (--baseline NAME --value NUMBER, paired in order) are drawn as dashed
horizontal lines spanning the whole x-range. Both flags accept several values and
may also be repeated, e.g. ``--baseline a --value 1 --baseline b --value 2``.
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


def find_runs(directory):
    runs = []
    for root, _, files in os.walk(directory):
        if "metrics.jsonl" in files:
            runs.append(os.path.join(root, "metrics.jsonl"))
    return sorted(runs)


def aggregate(directory, metric="profit", min_runs=1):
    """Average a metric across all runs under directory.

    Returns (years, mean, std, counts, n_runs). A years value is kept only if at
    least ``min_runs`` runs have reached it (runs still in progress are shorter).
    """
    runs = find_runs(directory)
    by_years = defaultdict(list)
    for r in runs:
        for y, v in load_run(r, metric).items():
            by_years[y].append(v)
    ys = sorted(y for y, vals in by_years.items() if len(vals) >= min_runs)
    mean = np.array([np.mean(by_years[y]) for y in ys])
    std = np.array([np.std(by_years[y]) for y in ys])
    counts = np.array([len(by_years[y]) for y in ys])
    return np.array(ys), mean, std, counts, len(runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", help="One or more parent directories; one line is plotted per directory.")
    p.add_argument("--out", "-o", default="profit_vs_years.png", help="Output filename for the figure.")
    p.add_argument("--labels", nargs="+", default=None, help="Legend labels, one per directory (default: dir path).")
    p.add_argument("--metric", default="profit", help="Eval metric to plot (default: profit).")
    p.add_argument(
        "--min_runs", type=int, default=1, help="Only plot points that at least this many runs have reached."
    )
    p.add_argument("--no_band", action="store_true", help="Do not shade +/- 1 std across runs.")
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

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, d in enumerate(args.dirs):
        # matplotlib hides legend labels starting with "_" (e.g. _stfm_runs/...)
        label = args.labels[i] if args.labels else os.path.normpath(d).lstrip("_")
        ys, mean, std, counts, n_runs = aggregate(d, args.metric, args.min_runs)
        if n_runs == 0 or len(ys) == 0:
            print(f"[warn] no usable runs under {d}")
            continue
        print(f"{label}: {n_runs} runs, years {ys.min()}-{ys.max()}, runs per point {counts.min()}-{counts.max()}")
        (line,) = ax.plot(ys, mean, marker="o", markersize=3, linewidth=2, label=f"STFM w/ {label}")
        if not args.no_band and n_runs > 1:
            ax.fill_between(ys, mean - std, mean + std, color=line.get_color(), alpha=0.15, linewidth=0)

    # Baselines: dashed horizontal lines across the full axis width, colored after the run lines.
    n_lines = len(ax.get_lines())
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, (name, value) in enumerate(zip(args.baseline, args.value)):
        ax.axhline(value, linestyle="--", linewidth=1.5, color=cycle[(n_lines + j) % len(cycle)], label=f"{name}")
        print(f"baseline {name}: {value:g}")

    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Years of data collected")
    ax.set_ylabel(f"Average eval {args.metric}")
    if args.title:
        ax.set_title(args.title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
