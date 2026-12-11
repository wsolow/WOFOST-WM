"""Plot STFM fit_loss and param_error vs. years of data collected.

Each directory passed is searched recursively for ``metrics.jsonl`` files (one per
run, written by ``rl.stfm.run_stfm_optim``). ``fit_loss`` and ``param_error`` are read
from the ``episode`` records (logged after each refit); the initial ``param_error``
at 0 years comes from the episode-0 ``eval`` record. Values are averaged across the
runs under a directory, with one line per directory and one panel per metric.

Years of data at an episode = cumulative number of seasons collected up to and
including that episode.

Example:
    python3 -m plot.stfm_optim_fit_vs_years \
        --dirs _stfm_runs/bayesopt/random/reduced_vars/idaho_lag0/nitro_mod \
               _stfm_runs/adam/random/reduced_vars/idaho_lag0/nitro_mod \
               _stfm_runs/cmaes/random/reduced_vars/idaho_lag0/nitro_mod \
        --labels bayesopt adam cmaes --out plot/figures/stfm_optim/fit_lag0_nitro_mod.png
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


def find_runs(directory):
    """Every metrics.jsonl under directory, sorted."""
    runs = []
    for root, _, files in os.walk(directory):
        if "metrics.jsonl" in files:
            runs.append(os.path.join(root, "metrics.jsonl"))
    return sorted(runs)


METRICS = ("fit_loss", "param_error")
TITLES = {"fit_loss": "Fit loss", "param_error": "Parameter error"}


def load_run(path):
    """Return {metric: {years_of_data: value}} for a single metrics.jsonl file."""
    out = {m: {} for m in METRICS}
    years = 0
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
                years += len(rec.get("years", [None]))
                for m in METRICS:
                    if rec.get(m) is not None:
                        out[m][years] = rec[m]
            elif rec.get("kind") == "eval" and rec.get("episode") == 0 and rec.get("param_error") is not None:
                out["param_error"][0] = rec["param_error"]
    return out


def aggregate(directory, min_runs=1):
    """Return {metric: (years, mean, std, counts)} and n_runs for all runs under directory."""
    runs = find_runs(directory)
    by_years = {m: defaultdict(list) for m in METRICS}
    for r in runs:
        for m, vals in load_run(r).items():
            for y, v in vals.items():
                if np.isfinite(v):
                    by_years[m][y].append(v)
    result = {}
    for m in METRICS:
        ys = sorted(y for y, vals in by_years[m].items() if len(vals) >= min_runs)
        result[m] = (
            np.array(ys),
            np.array([np.mean(by_years[m][y]) for y in ys]),
            np.array([np.std(by_years[m][y]) for y in ys]),
            np.array([len(by_years[m][y]) for y in ys]),
        )
    return result, len(runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--dirs", nargs="+", required=True, help="One or more parent directories; one line is plotted per directory."
    )
    p.add_argument(
        "--out", "-o", default="plot/figures/stfm_optim/fit_vs_years.png", help="Output filename for the figure."
    )
    p.add_argument("--labels", nargs="+", default=None, help="Legend labels, one per directory (default: dir path).")
    p.add_argument(
        "--min_runs", type=int, default=1, help="Only plot points that at least this many runs have reached."
    )
    p.add_argument("--no_band", action="store_true", help="Do not shade +/- 1 std across runs.")
    p.add_argument("--linear_loss", action="store_true", help="Linear y-axis for fit_loss (default: log).")
    p.add_argument("--log_param", action="store_true", help="Log y-axis for param_error (default: linear).")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    if args.labels is not None and len(args.labels) != len(args.dirs):
        p.error(f"--labels has {len(args.labels)} entries but {len(args.dirs)} dirs were given")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, d in enumerate(args.dirs):
        # matplotlib hides legend labels starting with "_" (e.g. _stfm_runs/...)
        label = args.labels[i] if args.labels else os.path.normpath(d).lstrip("_")
        result, n_runs = aggregate(d, args.min_runs)
        if n_runs == 0:
            print(f"[warn] no runs under {d}")
            continue
        color = cycle[i % len(cycle)]
        for ax, m in zip(axes, METRICS):
            ys, mean, std, counts = result[m]
            if len(ys) == 0:
                print(f"[warn] {label}: no {m} values")
                continue
            print(
                f"{label} {m}: {n_runs} runs, years {ys.min()}-{ys.max()}, " f"first {mean[0]:.4g}, last {mean[-1]:.4g}"
            )
            ax.plot(ys, mean, marker="o", markersize=3, linewidth=2, color=color, label=f"{label} (n={n_runs})")
            if not args.no_band and n_runs > 1:
                lo = mean - std
                if ax is axes[0] and not args.linear_loss:
                    lo = np.maximum(lo, mean * 1e-3)  # keep the band positive on a log axis
                ax.fill_between(ys, lo, mean + std, color=color, alpha=0.15, linewidth=0)

    if not args.linear_loss:
        axes[0].set_yscale("log")
    if args.log_param:
        axes[1].set_yscale("log")
    for ax, m in zip(axes, METRICS):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Years of data collected")
        ax.set_ylabel(m)
        ax.set_title(TITLES[m])
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=-0.5)
    handles, labels = axes[1].get_legend_handles_labels()
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    fig.legend(
        handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(labels), 3) or 1
    )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
