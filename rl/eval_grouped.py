"""Evaluate every dated training run under one or more roots and average siblings.

A run folder is named ``YYYYMMDD_HHMMSS``. Passing ``_experiments/weekly/idaho_lag0``
finds those folders under ``base``, ``forecast``, ``stfm``, and the other condition
directories. Runs that share a parent (for example every seed in ``base/water``)
are evaluated separately, then averaged.

Remaining CLI arguments are Wofost ``Config`` overrides, including crop parameters
under ``MParams`` (for example ``--MParams.TSUM1 800``).
"""

import argparse

import numpy as np
import tyro
from omegaconf import OmegaConf
from wf_gym.util import Config

from rl.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints


def main():
    parser = argparse.ArgumentParser(description="Evaluate dated runs under a directory and average siblings.")
    parser.add_argument(
        "--roots",
        type=str,
        nargs="+",
        required=True,
        help="Directories to search for YYYYMMDD_HHMMSS training runs",
    )
    add_common_eval_args(parser)
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    groups = discover_run_groups(args.roots)
    if not groups:
        parser.error(f"No YYYYMMDD_HHMMSS run folders found under {args.roots}")

    print(f"[INFO][EVAL] Found {sum(len(runs) for runs in groups.values())} runs in {len(groups)} groups")
    group_means = {}
    for parent, runs in groups.items():
        print(f"\n[INFO][EVAL] Group {parent} ({len(runs)} runs)")
        checkpoints = resolve_checkpoints(runs, [None] * len(runs)) if args.rl else [None] * len(runs)
        results = evaluate_many(runs, checkpoints, args, override_cfg)
        arr = np.asarray(results, dtype=float)
        mean = np.nanmean(arr, axis=0)
        n_ok = int(np.isfinite(arr[:, 0]).sum())
        group_means[parent] = mean
        print(
            f"[INFO][EVAL] {parent}: mean [max_yield, reward] = [{mean[0]:.2f}, {mean[1]:.2f}] (n={n_ok}/{len(runs)})"
        )

    print("\n=== Group means: [max_yield, reward] ===")
    for parent, mean in group_means.items():
        print(f"{parent}: [{mean[0]:.2f}, {mean[1]:.2f}]")

    return group_means


if __name__ == "__main__":
    main()
