"""One-at-a-time sensitivity search for scalar WOFOST crop parameters.

The experiment is evaluated with the same policy and weather year for every
parameter value.  The normal trajectory is the supplied crop ``wheat.yaml``;
each trial changes one scalar float in ``MParams`` and leaves list-valued and
integer parameters untouched.

Example:
    python3 scripts/wofost_parameter_sensitivity.py \
      --exp_dir _experiments/daily/default/idaho_lag0/base/nitro \
      --crop_dir _config/_crop_config/nitro_mod \
      --output _experiments/daily/default/idaho_lag0/base/nitro/parameter_sensitivity.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

# Allow invocation as ``python3 scripts/wofost_parameter_sensitivity.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wf_gym.util import load_env

from rl.eval.eval_util import best_checkpoint
from rl.util import load_policy, load_runner, run_episode_with_years

# Parameters selected before running the search.  They have a direct pathway
# to at least one requested output; table-valued parameters are intentionally
# absent because this search only changes scalar floats.
LIKELY_PARAMETERS = {
    # N availability, total N, and N stress
    "RNABSORPTION",
    "NAVAILI",
    "NMAX",
    "NSOILBASE",
    "NSOILBASE_FR",
    "NLAI_NPK",
    "NSLA_NPK",
    "NPART",
    "NLUE_NPK",
    "NPK_TRANSLRT_FR",
    "RDRLV_NPK",
    "RNUPTAKEMAX",
    "NMAXRT_FR",
    "NMAXST_FR",
    "NMAXSO",
    "NCRIT_FR",
    "NRESIDLV",
    "NRESIDST",
    "NRESIDRT",
    "NFIX_FR",
    # Water balance, soil storage, and irrigation demand
    "SMFCF",
    "SM0",
    "SMW",
    "CRAIRC",
    "SOPE",
    "KSUB",
    "RDMSOL",
    "IFUNRN",
    "SSMAX",
    "SSI",
    "WAV",
    "NOTINF",
    "SMLIM",
    "CFET",
    "DEPNR",
    # Assimilation, respiration, biomass, and leaf/root dynamics
    "CO2",
    "REFCO2L",
    "Q10",
    "RML",
    "RMO",
    "RMR",
    "RMS",
    "CVL",
    "CVO",
    "CVR",
    "CVS",
    "TDWI",
    "SPAN",
    "TBASE",
    "RGRLAI",
    "RDI",
    "RRI",
    "RDMCR",
    "PERDL",
    # Development and phenology
    "TBASEM",
    "TEFFMX",
    "TSUMEM",
    "DLO",
    "DLC",
    "TSUM1",
    "TSUM2",
    "TSUM3",
    "DVSI",
    "DVSM",
    "DVSEND",
    "VERNBASE",
    "VERNSAT",
    "VERNDVS",
    "DVS_NPK_STOP",
    "DVS_NPK_TRANSL",
}

OUTPUTS = ("WSO", "NAVAIL", "TOTN", "SM", "TOTIRRIG", "DVS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", required=True, help="A run directory or its parent")
    parser.add_argument("--crop_dir", required=True, help="Directory containing wheat.yaml")
    parser.add_argument("--output", help="CSV destination (default: <exp_dir>/parameter_sensitivity.csv)")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ys", type=int, default=2011)
    parser.add_argument("--ye", type=int, default=2011)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--values", nargs="+", type=float, default=(0.5, 0.75, 1.25, 1.5))
    parser.add_argument(
        "--parameters",
        nargs="+",
        help="Optional subset of the prefiltered parameters; default is all eligible candidates",
    )
    parser.add_argument("--no-rl", action="store_true", help="Use the reactive nitrogen policy")
    return parser.parse_args()


def find_run(exp_dir: Path) -> Path:
    if (exp_dir / "configs" / "env_config.yaml").is_file():
        return exp_dir
    runs = sorted(p for p in exp_dir.glob("????????_??????") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"No saved run with configs found under {exp_dir}")
    return runs[-1]


def scalar_float_params(crop_dir: Path) -> dict[str, float]:
    params = OmegaConf.to_container(OmegaConf.load(crop_dir / "wheat.yaml").MParams, resolve=True)
    return {
        name: float(value)
        for name, value in params.items()
        if name in LIKELY_PARAMETERS and isinstance(value, float) and math.isfinite(value)
    }


def trial_values(value: float, multipliers: list[float]) -> list[float]:
    # A zero has no same-sign multiplicative perturbation.  It is therefore
    # reported as skipped instead of silently violating the requested rule.
    if value == 0.0:
        return []
    return [value * multiplier for multiplier in multipliers if multiplier > 0 and multiplier != 1.0]


def valid_trial(name: str, value: float, normal: dict[str, float]) -> bool:
    """Keep the basic ordering constraints of the soil water parameters."""
    water = {**normal, name: value}
    if name == "SMW":
        return value < water["SMFCF"]
    if name == "SMFCF":
        return water["SMW"] < value < water["SM0"]
    if name == "SM0":
        return value > water["SMFCF"]
    return True


def run_trajectory(
    run_dir: Path,
    override: dict[str, dict[str, float]],
    args: argparse.Namespace,
    checkpoint: str | None,
) -> np.ndarray:
    merged_override = {**override, "EnvConfig": {"device": args.device}}
    env, env_cfg = load_env(str(run_dir), args.num_envs, OmegaConf.create(merged_override))
    try:
        if args.no_rl:
            from wf_gym.policies.policy import create_policy

            policy = create_policy("reactive_nitrogen", env, env_cfg)
            policy.reset()
        else:
            if checkpoint is None:
                raise RuntimeError("RL mode requires a checkpoint")
            runner = load_runner(env, str(run_dir / "configs" / "rl_config.yaml"), device=args.device)
            policy = load_policy(runner, str(run_dir / checkpoint), device=args.device)
        _, _, _, observations = run_episode_with_years(env, policy, (args.ys, args.ye), max_steps=args.max_steps)
        # observations: [time, environment, crop outputs + weather outputs]
        return observations[:, :, : len(OUTPUTS)].mean(axis=1)
    finally:
        if hasattr(env, "close"):
            env.close()


def score(normal: np.ndarray, trial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(normal), len(trial))
    normal, trial = normal[:length], trial[:length]
    absolute = np.max(np.abs(trial - normal), axis=0)
    scale = np.maximum(np.max(np.abs(normal), axis=0), 1e-8)
    relative = absolute / scale
    return absolute, relative


def main() -> None:
    args = parse_args()
    run_dir = find_run(Path(args.exp_dir))
    crop_dir = Path(args.crop_dir)
    normal = scalar_float_params(crop_dir)
    if args.parameters:
        unknown = sorted(set(args.parameters) - set(normal))
        if unknown:
            raise ValueError(f"Parameters are not eligible scalar floats in wheat.yaml: {', '.join(unknown)}")
        normal = {name: normal[name] for name in args.parameters}
    if not normal:
        raise RuntimeError("No eligible scalar float parameters found in wheat.yaml")

    checkpoint = None
    if not args.no_rl:
        checkpoint = best_checkpoint(str(run_dir))[0]
        print(f"[INFO] run={run_dir} checkpoint={checkpoint}")

    base_override = {"MParams": normal}
    print(f"[INFO] evaluating normal trajectory for {args.ys}")
    normal_trajectory = run_trajectory(run_dir, base_override, args, checkpoint)
    rows: list[dict[str, object]] = []
    for name, value in normal.items():
        values = trial_values(value, args.values)
        if not values:
            print(f"[INFO] skipped {name}={value}: no nonzero same-sign perturbation")
            continue
        for changed_value in values:
            if not valid_trial(name, changed_value, normal):
                print(f"[INFO] skipped {name}={changed_value:g}: invalid soil-water ordering")
                continue
            override = {"MParams": {**normal, name: changed_value}}
            trial = run_trajectory(run_dir, override, args, checkpoint)
            absolute, relative = score(normal_trajectory, trial)
            for index, output in enumerate(OUTPUTS):
                rows.append(
                    {
                        "parameter": name,
                        "normal_value": value,
                        "trial_value": changed_value,
                        "multiplier": changed_value / value,
                        "output": output,
                        "max_abs_deviation": absolute[index],
                        "max_relative_deviation": relative[index],
                    }
                )
            best = int(np.argmax(relative))
            print(f"[RESULT] {name}={changed_value:g}: {OUTPUTS[best]} relative deviation={relative[best]:.4g}")

    destination = Path(args.output) if args.output else run_dir / "parameter_sensitivity.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                list(rows[0])
                if rows
                else [
                    "parameter",
                    "normal_value",
                    "trial_value",
                    "multiplier",
                    "output",
                    "max_abs_deviation",
                    "max_relative_deviation",
                ]
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(rows, key=lambda row: float(row["max_relative_deviation"]), reverse=True)
    report = destination.with_suffix(".json")
    report.write_text(
        json.dumps(
            {"normal_parameters": normal, "top_results": ranked[:20]},
            indent=2,
            default=lambda value: value.item() if isinstance(value, np.generic) else str(value),
        )
    )
    print(f"[INFO] wrote {destination}")
    print(f"[INFO] wrote {report}")
    print("[INFO] top sensitivities:")
    for row in ranked[:10]:
        print(
            f"  {row['parameter']}={float(row['trial_value']):g} -> {row['output']}: "
            f"abs={float(row['max_abs_deviation']):.6g}, "
            f"relative={float(row['max_relative_deviation']):.6g}"
        )


if __name__ == "__main__":
    main()
