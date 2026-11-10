"""Evaluate trained agents on their original domain and on a new crop parameterization.

    python -m rl.eval.eval_new_domain --exp_dir _experiments/new_experiment --crop_dir _config/_crop_config

For each dated run, the checkpoint with the highest TensorBoard ``Train/mean_reward``
is evaluated three times:

* base: the configuration saved with the training run
* new MParams: ``wheat.yaml`` replaces the WOFOST parameters, forecast parameters stay as trained
* new MParams + FParams: ``wheat.yaml`` plus the STFM file
  (``wheat_nitrogen.yaml``, ``wheat_phenology.yaml``, or ``wheat_waterbalance.yaml``)

``--latitude`` / ``--longitude`` override ``WConfig`` (weather location) for all three
evaluations; an omitted value keeps the trained run's setting.

Means across seeds in the same folder are written to ``domain_eval.csv`` in ``--exp_dir``.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rl.eval.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints

STFM = {
    "nitro": "wheat_nitrogen.yaml",
    "pheno": "wheat_phenology.yaml",
    "water": "wheat_waterbalance.yaml",
}
# FConfig/FParams key of the single forecasting model in the reference configs.
FORECAST_NAME = "forecasting"
EVALUATIONS = ("base", "mparams", "both")
_VARIANT_ORDER = ("base", "forecast", "stfm", "stfm_avg", "stfm_forecast")
_STFM_ORDER = ("nitro", "pheno", "water")


def _section(path: Path, section: str):
    document = OmegaConf.load(path)
    if section not in document:
        raise ValueError(f"{path} has no {section} section")
    return OmegaConf.create({section: document[section]})


def domain_overrides(crop_dir: Path, stfm: str, evaluation: str, latitude=None, longitude=None):
    """Build the override config for one of the three evaluations.

    When latitude/longitude are given, WConfig is overridden for every evaluation;
    a None value keeps the trained run's value (merge_env_configs drops None).
    """
    weather = OmegaConf.create({"WConfig": {"latitude": latitude, "longitude": longitude}})
    if evaluation == "base":
        return weather
    if stfm not in STFM:
        raise ValueError(f"No param file for stfm {stfm!r}")
    mparams = _section(crop_dir / "wheat.yaml", "MParams")
    if evaluation == "mparams":
        return OmegaConf.merge(mparams, weather)
    if evaluation == "both":
        fparams = OmegaConf.create({"FParams": {FORECAST_NAME: _section(crop_dir / STFM[stfm], "FParams").FParams}})
        return OmegaConf.merge(mparams, fparams, weather)
    raise ValueError(f"Unknown evaluation {evaluation!r}")


def _mean(results: list[list[float]]) -> tuple[float, float, float, float, int]:
    arr = np.asarray(results, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    mean = np.nanmean(arr, axis=0)
    n_ok = int(np.isfinite(arr[:, 0]).sum())
    return float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3]), n_ok


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{float(value):.2f}"


_METRICS = ("max_yield", "reward", "n_applied", "w_applied")


def _copy_row(group: dict) -> str:
    """One CSV line: 4 values per evaluation, with an empty column between the blocks (14 columns)."""
    blocks = [",".join(_fmt(group[evaluation][metric]) for metric in _METRICS) for evaluation in EVALUATIONS]
    return ",,".join(blocks)


def _sort_key(name: str, preferred: tuple[str, ...]):
    try:
        return (0, preferred.index(name))
    except ValueError:
        return (1, name)


# Extra spaces before each yield/reward column so a block selection of that pair
# starts in whitespace and does not include the previous column.
_VALUE_PAD = 8


def _is_value_column(header: str) -> bool:
    return (
        header == "reward"
        or header.endswith("max_yield")
        or header.endswith("_reward")
        or header.endswith("_n_applied")
        or header.endswith("_w_applied")
    )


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
                override = domain_overrides(crop_dir, stfm, evaluation, args.latitude, args.longitude)
            except ValueError as exc:
                print(f"[ERROR][EVAL] {parent} {evaluation}: {exc}")
                by_eval[evaluation] = [[float("nan")] * 4 for _ in runs]
                continue
            by_eval[evaluation] = evaluate_many(runs, checkpoints, args, override)

        record = {"runs": []}
        for evaluation in EVALUATIONS:
            max_yield, reward, n_applied, w_applied, n_ok = _mean(by_eval[evaluation])
            record[evaluation] = {
                "max_yield": max_yield,
                "reward": reward,
                "n_applied": n_applied,
                "w_applied": w_applied,
                "n": n_ok,
            }
        for index, run in enumerate(runs):
            record["runs"].append(
                {
                    "log_dir": run,
                    "checkpoint": checkpoints[index],
                    **{
                        evaluation: {
                            "max_yield": float(by_eval[evaluation][index][0]),
                            "reward": float(by_eval[evaluation][index][1]),
                            "n_applied": float(by_eval[evaluation][index][2]),
                            "w_applied": float(by_eval[evaluation][index][3]),
                        }
                        for evaluation in EVALUATIONS
                    },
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
            "base_n_applied",
            "base_w_applied",
            "mparams_max_yield",
            "mparams_reward",
            "mparams_n_applied",
            "mparams_w_applied",
            "mparams_fparams_max_yield",
            "mparams_fparams_reward",
            "mparams_fparams_n_applied",
            "mparams_fparams_w_applied",
        ]
    ]
    runs = [
        [
            "experiment",
            "variant",
            "stfm",
            "log_dir",
            "checkpoint",
            "evaluation",
            "max_yield",
            "reward",
            "n_applied",
            "w_applied",
        ]
    ]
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
                _fmt(group["base"]["n_applied"]),
                _fmt(group["base"]["w_applied"]),
                _fmt(group["mparams"]["max_yield"]),
                _fmt(group["mparams"]["reward"]),
                _fmt(group["mparams"]["n_applied"]),
                _fmt(group["mparams"]["w_applied"]),
                _fmt(group["both"]["max_yield"]),
                _fmt(group["both"]["reward"]),
                _fmt(group["both"]["n_applied"]),
                _fmt(group["both"]["w_applied"]),
            ]
        )
        for run in group["runs"]:
            for evaluation in EVALUATIONS:
                result = run[evaluation]
                runs.append(
                    [
                        experiment,
                        variant,
                        stfm,
                        run["log_dir"],
                        run["checkpoint"] or "",
                        evaluation,
                        _fmt(result["max_yield"]),
                        _fmt(result["reward"]),
                        _fmt(result["n_applied"]),
                        _fmt(result["w_applied"]),
                    ]
                )

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        _write_table(writer, means)
        writer.writerow([])
        _write_table(writer, runs)


def _json_value(value):
    value = float(value)
    return None if math.isnan(value) else value


def _json_summary(summary: dict) -> dict:
    """Convert NumPy/NaN values in the evaluation summary to JSON-safe values."""
    result = {}
    for parent, group in summary.items():
        result[parent] = {
            evaluation: {key: (_json_value(value) if key != "n" else int(value)) for key, value in values.items()}
            for evaluation, values in group.items()
            if evaluation != "runs"
        }
        result[parent]["runs"] = [
            {
                "log_dir": run["log_dir"],
                "checkpoint": run["checkpoint"],
                **{
                    evaluation: {key: _json_value(value) for key, value in run[evaluation].items()}
                    for evaluation in EVALUATIONS
                },
            }
            for run in group["runs"]
        ]
    return result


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
    parser.add_argument(
        "--latitude",
        type=float,
        default=None,
        help="Override WConfig.latitude for every evaluation (default: keep trained value)",
    )
    parser.add_argument(
        "--longitude",
        type=float,
        default=None,
        help="Override WConfig.longitude for every evaluation (default: keep trained value)",
    )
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
    if args.latitude is not None or args.longitude is not None:
        print(
            f"[INFO][EVAL] Overriding WConfig: latitude={args.latitude}, longitude={args.longitude} "
            "(None = trained value)"
        )

    groups = discover_run_groups([str(exp_dir)])
    if not groups:
        parser.error(f"No YYYYMMDD_HHMMSS run folders found under {exp_dir}")

    print(f"[INFO][EVAL] Found {sum(len(runs) for runs in groups.values())} runs in {len(groups)} groups")
    summary = evaluate_domains(groups, crop_dir, args)

    print(
        "\n=== Domain evaluation: base | mparams | mparams+fparams, each [max_yield, reward, n_applied, w_applied] ==="
    )
    print("Row order:")
    for index, (parent, group) in enumerate(summary.items(), start=1):
        counts = "/".join(str(group[evaluation]["n"]) for evaluation in EVALUATIONS)
        print(f"  {index}. {parent} (n ok base/mparams/both = {counts} of {len(group['runs'])})")
    print()
    for group in summary.values():
        print(_copy_row(group))

    destination = exp_dir / f"{args.fname}_domain_eval.csv"
    write_domain_csv(destination, summary)
    print(f"[INFO][EVAL] Wrote {destination}")
    json_destination = destination.with_suffix(".json")
    json_destination.write_text(json.dumps(_json_summary(summary), indent=2))
    print(f"[INFO][EVAL] Wrote {json_destination}")
    return summary


if __name__ == "__main__":
    main()
