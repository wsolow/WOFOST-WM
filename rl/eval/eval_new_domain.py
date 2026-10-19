"""Evaluate trained agents on their original domain and on a new crop parameterization.

    python -m rl.eval.eval_new_domain --exp_dir _experiments/new_experiment --crop_dir _config/_crop_config

For each dated run, the checkpoint with the highest TensorBoard ``Train/mean_reward``
is evaluated three times:

* base: the configuration saved with the training run
* new MParams: ``wheat.yaml`` replaces the WOFOST parameters, forecast parameters stay as trained
* new MParams + FParams: ``wheat.yaml`` plus the STFM file
  (``wheat_nitrogen.yaml``, ``wheat_phenology.yaml``, or ``wheat_waterbalance.yaml``)

Means across seeds in the same folder are written to ``domain_eval.csv`` in ``--exp_dir``.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rl.eval.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints

STFM = {
    "nitro": "wheat_nitrogen.yaml",
    "pheno": "wheat_phenology.yaml",
    "water": "wheat_waterbalance.yaml",
}
EVALUATIONS = ("base", "mparams", "both")
_VARIANT_ORDER = ("base", "forecast", "stfm", "stfm_avg", "stfm_forecast")
_STFM_ORDER = ("nitro", "pheno", "water")


def _section(path: Path, section: str):
    document = OmegaConf.load(path)
    if section not in document:
        raise ValueError(f"{path} has no {section} section")
    return OmegaConf.create({section: document[section]})


def domain_overrides(crop_dir: Path, stfm: str, evaluation: str):
    """Build the override config for one of the three evaluations."""
    if evaluation == "base":
        return OmegaConf.create({})
    if stfm not in STFM:
        raise ValueError(f"No param file for stfm {stfm!r}")
    mparams = _section(crop_dir / "wheat.yaml", "MParams")
    if evaluation == "mparams":
        return mparams
    if evaluation == "both":
        fparams = _section(crop_dir / STFM[stfm], "FParams")
        return OmegaConf.merge(mparams, fparams)
    raise ValueError(f"Unknown evaluation {evaluation!r}")


def _mean(results: list[list[float]]) -> tuple[float, float, int]:
    arr = np.asarray(results, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    mean = np.nanmean(arr, axis=0)
    n_ok = int(np.isfinite(arr[:, 0]).sum())
    return float(mean[0]), float(mean[1]), n_ok


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{float(value):.2f}"


def _sort_key(name: str, preferred: tuple[str, ...]):
    try:
        return (0, preferred.index(name))
    except ValueError:
        return (1, name)


# Extra spaces before each yield/reward column so a block selection of that pair
# starts in whitespace and does not include the previous column.
_VALUE_PAD = 8


def _is_value_column(header: str) -> bool:
    return header == "reward" or header.endswith("max_yield") or header.endswith("_reward")


def _write_table(writer, rows: list[list[str]]) -> None:
    """Left-align text columns and right-align yield/reward columns to a shared width."""
    if not rows:
        return
    value_columns = {index for index, header in enumerate(rows[0]) if _is_value_column(header)}
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    for index in value_columns:
        widths[index] += _VALUE_PAD
    for row in rows:
        writer.writerow(
            [
                f"{cell:>{widths[index]}}" if index in value_columns else f"{cell:<{widths[index]}}"
                for index, cell in enumerate(row)
            ]
        )


def _split_group(parent: str) -> tuple[str, str, str]:
    parts = Path(parent).parts
    stfm = parts[-1] if parts else ""
    variant = parts[-2] if len(parts) > 1 else ""
    experiment = str(Path(*parts[:-2])) if len(parts) > 2 else ""
    return experiment, variant, stfm


def evaluate_domains(groups: dict[str, list[str]], crop_dir: Path, args) -> dict:
    summary = {}
    for parent, runs in groups.items():
        _, _, stfm = _split_group(parent)
        print(f"\n[INFO][EVAL] Group {parent} ({len(runs)} runs)")
        checkpoints = resolve_checkpoints(runs, [None] * len(runs)) if args.rl else [None] * len(runs)
        by_eval = {}
        for evaluation in EVALUATIONS:
            print(f"[INFO][EVAL] {parent}: {evaluation}")
            try:
                override = domain_overrides(crop_dir, stfm, evaluation)
            except ValueError as exc:
                print(f"[ERROR][EVAL] {parent} {evaluation}: {exc}")
                by_eval[evaluation] = [[float("nan"), float("nan")] for _ in runs]
                continue
            by_eval[evaluation] = evaluate_many(runs, checkpoints, args, override)

        record = {"runs": []}
        for evaluation in EVALUATIONS:
            max_yield, reward, n_ok = _mean(by_eval[evaluation])
            record[evaluation] = {"max_yield": max_yield, "reward": reward, "n": n_ok}
            print(f"  {evaluation:8} [{_fmt(max_yield)}, {_fmt(reward)}] (n={n_ok}/{len(runs)})")
        for index, run in enumerate(runs):
            record["runs"].append(
                {
                    "log_dir": run,
                    "checkpoint": checkpoints[index],
                    **{evaluation: by_eval[evaluation][index] for evaluation in EVALUATIONS},
                }
            )
        summary[parent] = record
    return summary


def write_domain_csv(path: Path, summary: dict) -> None:
    """Wide mean table, then one row per run and evaluation. Numbers use 2 decimals."""
    parsed = []
    for parent, group in summary.items():
        experiment, variant, stfm = _split_group(parent)
        parsed.append((experiment, variant, stfm, group))

    means = [
        [
            "experiment",
            "variant",
            "stfm",
            "base_max_yield",
            "base_reward",
            "mparams_max_yield",
            "mparams_reward",
            "mparams_fparams_max_yield",
            "mparams_fparams_reward",
        ]
    ]
    runs = [["experiment", "variant", "stfm", "log_dir", "checkpoint", "evaluation", "max_yield", "reward"]]
    for experiment, variant, stfm, group in sorted(
        parsed, key=lambda item: (_sort_key(item[1], _VARIANT_ORDER), _sort_key(item[2], _STFM_ORDER), item[0])
    ):
        means.append(
            [
                experiment,
                variant,
                stfm,
                _fmt(group["base"]["max_yield"]),
                _fmt(group["base"]["reward"]),
                _fmt(group["mparams"]["max_yield"]),
                _fmt(group["mparams"]["reward"]),
                _fmt(group["both"]["max_yield"]),
                _fmt(group["both"]["reward"]),
            ]
        )
        for run in group["runs"]:
            for evaluation in EVALUATIONS:
                max_yield, reward = run[evaluation]
                runs.append(
                    [
                        experiment,
                        variant,
                        stfm,
                        run["log_dir"],
                        run["checkpoint"] or "",
                        evaluation,
                        _fmt(max_yield),
                        _fmt(reward),
                    ]
                )

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        _write_table(writer, means)
        writer.writerow([])
        _write_table(writer, runs)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate agents on the training domain and a new crop parameterization."
    )
    parser.add_argument("--exp_dir", type=str, required=True, help="Directory of training runs to evaluate")
    parser.add_argument(
        "--crop_dir",
        type=str,
        required=True,
        help="Directory with target wheat.yaml and the nitrogen, phenology, and water-balance forecast files",
    )
    parser.add_argument("--fname", type=str, help="Name of file prefix")
    add_common_eval_args(parser)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    crop_dir = Path(args.crop_dir)
    if not exp_dir.is_dir():
        parser.error(f"Not a directory: {exp_dir}")
    if not crop_dir.is_dir():
        parser.error(f"Not a directory: {crop_dir}")
    missing = [name for name in ("wheat.yaml", *STFM.values()) if not (crop_dir / name).is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {crop_dir}")

    groups = discover_run_groups([str(exp_dir)])
    if not groups:
        parser.error(f"No YYYYMMDD_HHMMSS run folders found under {exp_dir}")

    print(f"[INFO][EVAL] Found {sum(len(runs) for runs in groups.values())} runs in {len(groups)} groups")
    summary = evaluate_domains(groups, crop_dir, args)

    print("\n=== Domain evaluation: [max_yield, reward] ===")
    for parent, group in summary.items():
        print(
            f"{parent}: base [{_fmt(group['base']['max_yield'])}, {_fmt(group['base']['reward'])}]  "
            f"mparams [{_fmt(group['mparams']['max_yield'])}, {_fmt(group['mparams']['reward'])}]  "
            f"mparams+fparams [{_fmt(group['both']['max_yield'])}, {_fmt(group['both']['reward'])}]"
        )

    destination = exp_dir / f"{args.fname}_domain_eval.csv"
    write_domain_csv(destination, summary)
    print(f"[INFO][EVAL] Wrote {destination}")
    return summary


if __name__ == "__main__":
    main()
