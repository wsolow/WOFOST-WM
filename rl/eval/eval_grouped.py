"""Evaluate every dated training run under one or more roots and average siblings.

A run folder is named ``YYYYMMDD_HHMMSS``. Passing ``_experiments/weekly/idaho_lag0``
finds those folders under ``base``, ``forecast``, ``stfm``, and the other condition
directories. Runs that share a parent (for example every seed in ``base/water``)
are evaluated separately, then averaged.

Remaining CLI arguments are Wofost ``Config`` overrides, including crop parameters
under ``MParams`` (for example ``--MParams.TSUM1 800``).
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import tyro
from omegaconf import OmegaConf
from wf_gym.util import Config

from rl.eval.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints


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
    parser.add_argument("--out", type=str, default=None, help="Optional CSV path for group and per-run results")
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    groups = discover_run_groups(args.roots)
    if not groups:
        parser.error(f"No YYYYMMDD_HHMMSS run folders found under {args.roots}")

    print(f"[INFO][EVAL] Found {sum(len(runs) for runs in groups.values())} runs in {len(groups)} groups")
    summary = {}
    for parent, runs in groups.items():
        print(f"\n[INFO][EVAL] Group {parent} ({len(runs)} runs)")
        checkpoints = resolve_checkpoints(runs, [None] * len(runs)) if args.rl else [None] * len(runs)
        results = evaluate_many(runs, checkpoints, args, override_cfg)
        arr = np.asarray(results, dtype=float)
        mean = np.nanmean(arr, axis=0)
        n_ok = int(np.isfinite(arr[:, 0]).sum())
        summary[parent] = {
            "max_yield": _json_float(mean[0]),
            "profit": _json_float(mean[1]),
            "nitrogen": _json_float(mean[2]),
            "water": _json_float(mean[3]),
            "n": n_ok,
            "runs": [
                {
                    "log_dir": run,
                    "checkpoint": checkpoint,
                    "max_yield": _json_float(result[0]),
                    "profit": _json_float(result[1]),
                    "nitrogen": _json_float(result[2]),
                    "water": _json_float(result[3]),
                }
                for run, checkpoint, result in zip(runs, checkpoints, results)
            ],
        }
        print(
            f"[INFO][EVAL] {parent}: mean [max_yield, profit, nitrogen, water] = "
            f"[{mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f}, {mean[3]:.2f}] (n={n_ok}/{len(runs)})"
        )

    print("\n=== Group means: [max_yield, profit, nitrogen, water] ===")
    for parent, group in summary.items():
        print(
            f"{parent}: [{_fmt(group['max_yield'])}, {_fmt(group['profit'])}, "
            f"{_fmt(group['nitrogen'])}, {_fmt(group['water'])}]"
        )

    if args.out:
        _write_results_csv(args.out, summary)
        print(f"[INFO][EVAL] Wrote {args.out}")

    return summary


def _fmt(value):
    if value is None:
        return ""
    return f"{value:.2f}"


def _json_float(value):
    number = float(value)
    if math.isnan(number):
        return None
    return number


_VARIANT_ORDER = ("base", "forecast", "stfm", "stfm_avg", "stfm_forecast")
_STFM_ORDER = ("nitro", "pheno", "water")


def _sort_key(name: str, preferred: tuple[str, ...]):
    try:
        return (0, preferred.index(name))
    except ValueError:
        return (1, name)


def _write_results_csv(path: str, summary: dict) -> None:
    """Write a wide mean table, then one row per run, with numbers to 2 decimals."""
    parsed = []
    for parent, group in summary.items():
        parts = Path(parent).parts
        stfm = parts[-1] if parts else ""
        variant = parts[-2] if len(parts) > 1 else ""
        experiment = str(Path(*parts[:-2])) if len(parts) > 2 else ""
        parsed.append((experiment, variant, stfm, parent, group))

    experiments = sorted({item[0] for item in parsed})
    variants = sorted({item[1] for item in parsed}, key=lambda name: _sort_key(name, _VARIANT_ORDER))
    stfms = sorted({item[2] for item in parsed}, key=lambda name: _sort_key(name, _STFM_ORDER))
    lookup = {(experiment, variant, stfm): group for experiment, variant, stfm, _, group in parsed}

    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["experiment", "variant"]
        for stfm in stfms:
            header.extend(
                [
                    f"{stfm}_max_yield",
                    f"{stfm}_profit",
                    f"{stfm}_nitrogen",
                    f"{stfm}_water",
                ]
            )
        writer.writerow(header)
        for experiment in experiments:
            for variant in variants:
                if not any((experiment, variant, stfm) in lookup for stfm in stfms):
                    continue
                row = [experiment, variant]
                for stfm in stfms:
                    group = lookup.get((experiment, variant, stfm))
                    if group is None:
                        row.extend(["", "", "", ""])
                    else:
                        row.extend(
                            [
                                _fmt(group["max_yield"]),
                                _fmt(group["profit"]),
                                _fmt(group["nitrogen"]),
                                _fmt(group["water"]),
                            ]
                        )
                writer.writerow(row)

        writer.writerow([])
        writer.writerow(
            [
                "experiment",
                "variant",
                "stfm",
                "log_dir",
                "checkpoint",
                "max_yield",
                "profit",
                "nitrogen",
                "water",
            ]
        )
        for experiment, variant, stfm, _, group in sorted(
            parsed, key=lambda item: (_sort_key(item[1], _VARIANT_ORDER), _sort_key(item[2], _STFM_ORDER), item[0])
        ):
            for run in group["runs"]:
                writer.writerow(
                    [
                        experiment,
                        variant,
                        stfm,
                        run["log_dir"],
                        run["checkpoint"] or "",
                        _fmt(run["max_yield"]),
                        _fmt(run["profit"]),
                        _fmt(run["nitrogen"]),
                        _fmt(run["water"]),
                    ]
                )


if __name__ == "__main__":
    main()
