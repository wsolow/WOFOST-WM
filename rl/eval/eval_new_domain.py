"""Evaluate trained agents on their original domain and on a new crop parameterization.

    python -m rl.eval.eval_new_domain --exp_dir _experiments/new_experiment --crop_dir _config/_crop_config

For each dated run, the checkpoint with the highest TensorBoard ``Train/mean_reward``
is evaluated three times:

* base: the configuration saved with the training run
* new MParams: ``<crop>.yaml`` replaces the WOFOST parameters, forecast parameters stay as trained
* new MParams + FParams: ``<crop>.yaml`` plus the STFM file
  (``<crop>_nitrogen.yaml``, ``<crop>_phenology.yaml``, or ``<crop>_waterbalance.yaml``)

The crop name comes from ``--crop`` or, by default, the single ``<crop>.yaml`` in
``--crop_dir`` (e.g. ``barley.yaml``). With ``--rl``, runs without a ``model_*.pt``
checkpoint are left out with a warning.

The STFM type of each run is read from its saved ``configs/env_config.yaml``
(forecasting model class, see ``STFM_NAMES``), so both folder layouts work:
``<experiment>/<variant>/<stfm>/<run>`` and ``<experiment>/<variant>/<run>``.
Runs without a forecasting model (e.g. ``base``/``forecast`` variants) are not
re-evaluated for MParams + FParams: the FParams have no effect there, so the
MParams results are copied into that column.

A warning is printed when ``--crop_dir`` holds the same parameters the runs were
trained with (the "new" domain would then be the training domain).

``--latitude`` / ``--longitude`` override ``WConfig`` (weather location) for all three
evaluations; an omitted value keeps the trained run's setting.

Means across seeds in the same folder are written to ``domain_eval.csv`` (or
``<fname>_domain_eval.csv``) in ``--exp_dir``.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rl.eval.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints

# STFM name -> suffix of its parameter file: ``<crop>_<suffix>.yaml`` next to ``<crop>.yaml``.
STFM_SUFFIX = {"nitro": "nitrogen", "pheno": "phenology", "water": "waterbalance"}
DEFAULT_CROP = "wheat"
STFM = {stfm: f"{DEFAULT_CROP}_{suffix}.yaml" for stfm, suffix in STFM_SUFFIX.items()}


def crop_file(crop: str, stfm: str | None = None) -> str:
    """``<crop>.yaml`` (MParams) or, for an STFM name, ``<crop>_<suffix>.yaml`` (FParams)."""
    if stfm is None:
        return f"{crop}.yaml"
    if stfm not in STFM_SUFFIX:
        raise ValueError(f"No param file for stfm {stfm!r}")
    return f"{crop}_{STFM_SUFFIX[stfm]}.yaml"


def infer_crop(crop_dir: Path) -> str:
    """Crop name from the single ``<crop>.yaml`` in crop_dir (one without an underscore)."""
    names = sorted(p.stem for p in crop_dir.glob("*.yaml") if "_" not in p.stem)
    if len(names) != 1:
        raise ValueError(f"Cannot infer the crop in {crop_dir} from {names}; pass --crop")
    return names[0]


# Forecasting model class -> STFM name used for crop config files and bounds
STFM_NAMES = {
    "Forecast_NPK_Soil_TensorBatch": "nitro",
    "Forecast_WaterbalanceFD_TensorBatch": "water",
    "Forecast_Phenology_TensorBatch": "pheno",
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


def domain_overrides(
    crop_dir: Path,
    stfm: str | None,
    evaluation: str,
    latitude=None,
    longitude=None,
    forecast_name=FORECAST_NAME,
    crop=DEFAULT_CROP,
):
    """Build the override config for one of the three evaluations.

    When latitude/longitude are given, WConfig is overridden for every evaluation;
    a None value keeps the trained run's value (merge_env_configs drops None).
    """
    weather = OmegaConf.create({"WConfig": {"latitude": latitude, "longitude": longitude}})
    if evaluation == "base":
        return weather
    mparams = _section(crop_dir / crop_file(crop), "MParams")
    if evaluation == "mparams":
        return OmegaConf.merge(mparams, weather)
    if evaluation == "both":
        fparams = OmegaConf.create(
            {"FParams": {forecast_name: _section(crop_dir / crop_file(crop, stfm), "FParams").FParams}}
        )
        return OmegaConf.merge(mparams, fparams, weather)
    raise ValueError(f"Unknown evaluation {evaluation!r}")


def _mean(results: list[list[float]]) -> tuple[float, float, float, float, int]:
    arr = np.asarray(results, dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    mean = np.nanmean(arr, axis=0)
    n_ok = int(np.isfinite(arr[:, 0]).sum())
    return float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3]), n_ok


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return f"{float(value):.2f}"


_METRICS = ("max_yield", "profit", "n_applied", "w_applied")


def _copy_row(group: dict) -> str:
    """One CSV line: 4 values per evaluation, with an empty column between the blocks (14 columns)."""
    blocks = [",".join(_fmt(group[evaluation][metric]) for metric in _METRICS) for evaluation in EVALUATIONS]
    return ",,".join(blocks)


def _sort_key(name: str, preferred: tuple[str, ...]):
    try:
        return (0, preferred.index(name))
    except ValueError:
        return (1, name)


# Extra spaces before each yield/profit column so a block selection of that pair
# starts in whitespace and does not include the previous column.
_VALUE_PAD = 8


def _is_value_column(header: str) -> bool:
    return (
        header == "profit"
        or header.endswith("max_yield")
        or header.endswith("_profit")
        or header.endswith("_n_applied")
        or header.endswith("_w_applied")
    )


def _write_table(writer, rows: list[list[str]]) -> None:
    """Left-align text columns and right-align yield/profit columns to a shared width."""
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


def _split_group(parent: str) -> tuple[str, str, str | None]:
    """Split a group folder into (experiment, variant, stfm-from-folder).

    Old layout ``<experiment>/<variant>/<stfm>``: the last folder is an STFM name.
    New layout ``<experiment>/<variant>``: stfm is None and comes from the run configs.
    """
    parts = Path(parent).parts
    if parts and parts[-1] in STFM:
        variant = parts[-2] if len(parts) > 1 else ""
        experiment = str(Path(*parts[:-2])) if len(parts) > 2 else ""
        return experiment, variant, parts[-1]
    variant = parts[-1] if parts else ""
    experiment = str(Path(*parts[:-1])) if len(parts) > 1 else ""
    return experiment, variant, None


def _run_config(run: str):
    path = Path(run) / "configs" / "env_config.yaml"
    return OmegaConf.load(path) if path.is_file() else None


def _forecaster(env_cfg) -> tuple[str | None, str | None]:
    """(FConfig key, model class) of the run's forecasting model, or (None, None) if it has none."""
    fconfig = env_cfg.get("FConfig") or {}
    if not fconfig:
        return None, None
    if FORECAST_NAME in fconfig:
        name = FORECAST_NAME
    elif len(fconfig) == 1:
        name = next(iter(fconfig))
    else:
        raise ValueError(f"Several forecasting models {list(fconfig)}; expected {FORECAST_NAME!r}")
    return name, fconfig[name].get("model")


def infer_run(run: str, folder_stfm: str | None) -> dict:
    """STFM info for one run, from its saved env config (folder name as fallback).

    Returns {"stfm", "forecast_name", "has_forecaster", "env_cfg"}. ``has_forecaster``
    is False when FConfig is empty; then "both" equals "mparams" and is copied.
    """
    env_cfg = _run_config(run)
    if env_cfg is None:
        print(f"[WARN][EVAL] {run}: no configs/env_config.yaml, using folder stfm {folder_stfm!r}")
        return {"stfm": folder_stfm, "forecast_name": FORECAST_NAME, "has_forecaster": True, "env_cfg": None}
    name, model = _forecaster(env_cfg)
    if name is None:
        return {"stfm": folder_stfm, "forecast_name": None, "has_forecaster": False, "env_cfg": env_cfg}
    stfm = STFM_NAMES.get(model)
    if stfm is None:
        print(f"[WARN][EVAL] {run}: unknown forecasting model {model!r}, using folder stfm {folder_stfm!r}")
        stfm = folder_stfm
    elif folder_stfm is not None and folder_stfm != stfm:
        print(
            f"[WARN][EVAL] {run}: folder says stfm {folder_stfm!r} but config model {model} is {stfm!r}; using config"
        )
    return {"stfm": stfm, "forecast_name": name, "has_forecaster": True, "env_cfg": env_cfg}


def drop_runs_without_checkpoints(groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Leave out runs with no ``model_*.pt`` (failed or unfinished training); drop groups left empty."""
    kept = {}
    for parent, runs in groups.items():
        with_ckpt = [run for run in runs if any(Path(run).glob("model_*.pt"))]
        for run in sorted(set(runs) - set(with_ckpt)):
            print(f"[WARN][EVAL] {run}: no model_*.pt checkpoint, leaving it out")
        if with_ckpt:
            kept[parent] = with_ckpt
        else:
            print(f"[WARN][EVAL] {parent}: no run has a checkpoint, leaving the group out")
    return kept


def infer_groups(groups: dict[str, list[str]]) -> dict[str, list[dict]]:
    return {parent: [infer_run(run, _split_group(parent)[2]) for run in runs] for parent, runs in groups.items()}


def _stfm_label(infos: list[dict]) -> str:
    names = sorted({info["stfm"] for info in infos if info["stfm"]}, key=lambda name: _sort_key(name, _STFM_ORDER))
    return "+".join(names) if names else "none"


def _same_section(trained_fpath, target: Path, section: str) -> bool | None:
    """True if the trained config file and target file have identical ``section``; None if not comparable."""
    if not trained_fpath or not Path(trained_fpath).is_file() or not target.is_file():
        return None
    trained, new = OmegaConf.load(trained_fpath), OmegaConf.load(target)
    if section not in trained or section not in new:
        return None
    return OmegaConf.to_container(trained[section]) == OmegaConf.to_container(new[section])


def check_domain_change(inferred: dict[str, list[dict]], crop_dir: Path, crop: str = DEFAULT_CROP) -> None:
    """Warn when crop_dir holds the same MParams/FParams the runs were trained with."""
    checks = {}  # (trained file, target file, section) -> groups
    for parent, infos in inferred.items():
        for info in infos:
            env_cfg = info["env_cfg"]
            if env_cfg is None:
                continue
            mfpath = (env_cfg.get("MConfig") or {}).get("config_fpath")
            checks.setdefault((mfpath, crop_dir / crop_file(crop), "MParams"), set()).add(parent)
            if info["has_forecaster"] and info["stfm"] in STFM_SUFFIX:
                ffpath = env_cfg.FConfig[info["forecast_name"]].get("config_fpath")
                checks.setdefault((ffpath, crop_dir / crop_file(crop, info["stfm"]), "FParams"), set()).add(parent)
    for (trained, target, section), parents in checks.items():
        same = _same_section(trained, target, section)
        if same is None:
            print(f"[WARN][EVAL] Could not compare trained {section} ({trained}) with {target}")
        elif same:
            print(
                f"[WARN][EVAL] {target} has the same {section} as training file {trained}: "
                f"the new-domain evaluation is the training domain for {len(parents)} group(s): "
                + ", ".join(sorted(parents))
            )


def evaluate_domains(groups: dict[str, list[str]], crop_dir: Path, args, inferred: dict[str, list[dict]]) -> dict:
    summary = {}
    for parent, runs in groups.items():
        infos = inferred[parent]
        print(f"\n[INFO][EVAL] Group {parent} ({len(runs)} runs, stfm {_stfm_label(infos)})")
        checkpoints = resolve_checkpoints(runs, [None] * len(runs)) if args.rl else [None] * len(runs)
        by_eval = {}
        for evaluation in ("base", "mparams"):
            print(f"[INFO][EVAL] {parent}: {evaluation}")
            override = domain_overrides(crop_dir, None, evaluation, args.latitude, args.longitude, crop=args.crop)
            by_eval[evaluation] = evaluate_many(runs, checkpoints, args, override)

        # "both": runs without a forecaster copy mparams; the rest are evaluated per (stfm, FConfig key).
        print(f"[INFO][EVAL] {parent}: both")
        both = [None] * len(runs)
        subsets = {}
        for index, info in enumerate(infos):
            if info["has_forecaster"]:
                subsets.setdefault((info["stfm"], info["forecast_name"]), []).append(index)
            else:
                both[index] = list(by_eval["mparams"][index])
        if any(not info["has_forecaster"] for info in infos):
            print(f"[INFO][EVAL] {parent}: no forecasting model, copying mparams results to both")
        for (stfm, forecast_name), indices in subsets.items():
            try:
                override = domain_overrides(
                    crop_dir, stfm, "both", args.latitude, args.longitude, forecast_name, crop=args.crop
                )
            except ValueError as exc:
                print(f"[ERROR][EVAL] {parent} both: {exc}")
                results = [[float("nan")] * 4 for _ in indices]
            else:
                results = evaluate_many([runs[i] for i in indices], [checkpoints[i] for i in indices], args, override)
            for index, result in zip(indices, results):
                both[index] = result
        by_eval["both"] = both

        record = {"stfm": _stfm_label(infos), "runs": []}
        for evaluation in EVALUATIONS:
            max_yield, profit, n_applied, w_applied, n_ok = _mean(by_eval[evaluation])
            record[evaluation] = {
                "max_yield": max_yield,
                "profit": profit,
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
                            "profit": float(by_eval[evaluation][index][1]),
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
        experiment, variant, _ = _split_group(parent)
        parsed.append((experiment, variant, group["stfm"], group))

    means = [
        [
            "experiment",
            "variant",
            "stfm",
            "base_max_yield",
            "base_profit",
            "base_n_applied",
            "base_w_applied",
            "mparams_max_yield",
            "mparams_profit",
            "mparams_n_applied",
            "mparams_w_applied",
            "mparams_fparams_max_yield",
            "mparams_fparams_profit",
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
            "profit",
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
                _fmt(group["base"]["profit"]),
                _fmt(group["base"]["n_applied"]),
                _fmt(group["base"]["w_applied"]),
                _fmt(group["mparams"]["max_yield"]),
                _fmt(group["mparams"]["profit"]),
                _fmt(group["mparams"]["n_applied"]),
                _fmt(group["mparams"]["w_applied"]),
                _fmt(group["both"]["max_yield"]),
                _fmt(group["both"]["profit"]),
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
                        _fmt(result["profit"]),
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
            if evaluation in EVALUATIONS
        }
        result[parent]["stfm"] = group["stfm"]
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
        help="Directory with target <crop>.yaml and the nitrogen, phenology, and water-balance forecast files",
    )
    parser.add_argument(
        "--crop",
        type=str,
        default=None,
        help="Crop name of the files in --crop_dir (default: inferred from the single <crop>.yaml there)",
    )
    parser.add_argument("--fname", type=str, default=None, help="Output file prefix (default: none)")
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
    if args.latitude is not None or args.longitude is not None:
        print(
            f"[INFO][EVAL] Overriding WConfig: latitude={args.latitude}, longitude={args.longitude} "
            "(None = trained value)"
        )

    if args.crop is None:
        try:
            args.crop = infer_crop(crop_dir)
        except ValueError as exc:
            parser.error(str(exc))
    print(f"[INFO][EVAL] Crop files: {crop_file(args.crop)} in {crop_dir}")

    groups = discover_run_groups([str(exp_dir)])
    if args.rl:
        groups = drop_runs_without_checkpoints(groups)
    if not groups:
        parser.error(f"No YYYYMMDD_HHMMSS run folders found under {exp_dir}")

    print(f"[INFO][EVAL] Found {sum(len(runs) for runs in groups.values())} runs in {len(groups)} groups")
    inferred = infer_groups(groups)
    needed = {crop_file(args.crop)} | {
        crop_file(args.crop, info["stfm"])
        for infos in inferred.values()
        for info in infos
        if info["has_forecaster"] and info["stfm"] in STFM_SUFFIX
    }
    missing = sorted(name for name in needed if not (crop_dir / name).is_file())
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {crop_dir}")
    check_domain_change(inferred, crop_dir, args.crop)
    summary = evaluate_domains(groups, crop_dir, args, inferred)

    print(
        "\n=== Domain evaluation: base | mparams | mparams+fparams, each [max_yield, profit, n_applied, w_applied] ==="
    )
    print("Row order:")
    for index, (parent, group) in enumerate(summary.items(), start=1):
        counts = "/".join(str(group[evaluation]["n"]) for evaluation in EVALUATIONS)
        print(f"  {index}. {parent} [stfm {group['stfm']}] (n ok base/mparams/both = {counts} of {len(group['runs'])})")
    print()
    for group in summary.values():
        print(_copy_row(group))

    destination = exp_dir / (f"{args.fname}_domain_eval.csv" if args.fname else "domain_eval.csv")
    write_domain_csv(destination, summary)
    print(f"[INFO][EVAL] Wrote {destination}")
    json_destination = destination.with_suffix(".json")
    json_destination.write_text(json.dumps(_json_summary(summary), indent=2))
    print(f"[INFO][EVAL] Wrote {json_destination}")
    return summary


if __name__ == "__main__":
    main()
