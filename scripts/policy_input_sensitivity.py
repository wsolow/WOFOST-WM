"""Measure policy-output sensitivity to one input variable at a time.

The crop model is used only for one baseline rollout. Counterfactual trials
replay the loaded policy on modified observations and never advance WOFOST.

Example:
    python3 scripts/policy_input_sensitivity.py \
      --log_dir _experiments/daily_old_params/default/idaho_lag0/base/nitro/20261103_162732 \
      --year 2011 --checkpoint model_980.pt --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

# Support direct invocation from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.eval.eval_util import best_checkpoint  # noqa: E402
from rl.util import load_policy, load_runner  # noqa: E402
from wf_gym.policies.policy import create_policy  # noqa: E402
from wf_gym.util import load_env  # noqa: E402

ACTION_NAMES = ("N applied", "P applied", "K applied", "water applied")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_dir", required=True, help="Saved training run directory")
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--checkpoint", help="Checkpoint filename relative to --log_dir")
    parser.add_argument("--output", help="CSV output path")
    parser.add_argument("--json-output", help="JSON output path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sp", default="reactive_nitrogen")
    parser.add_argument("--mode", choices=("relative", "absolute"), default="relative")
    parser.add_argument(
        "--values",
        nargs="+",
        type=float,
        help="Relative multipliers or absolute scale fractions",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        help="Subset of policy input names; default is every crop/weather input",
    )
    parser.add_argument(
        "--absolute-scales",
        nargs="*",
        default=[],
        metavar="NAME=VALUE",
        help="Per-variable scales for absolute mode",
    )
    return parser.parse_args()


def _parse_scales(values: list[str]) -> dict[str, float]:
    scales = {}
    for item in values:
        try:
            name, value = item.split("=", 1)
            scales[name] = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid absolute scale {item!r}; expected NAME=VALUE") from exc
    return scales


def _load_policy_and_env(log_dir: Path, args: argparse.Namespace):
    override = OmegaConf.create({"EnvConfig": {"device": args.device}})
    env, env_cfg = load_env(str(log_dir), 1, override)
    checkpoint = None
    if args.rl:
        checkpoint = args.checkpoint or best_checkpoint(str(log_dir))[0]
        runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
        policy = load_policy(runner, str(log_dir / checkpoint), device=args.device)
    else:
        policy = create_policy(args.sp, env, env_cfg)
    return env, env_cfg, policy, checkpoint


def _action_values(env, action: torch.Tensor) -> tuple[list[float], list[float]]:
    raw = action.detach().cpu().reshape(-1).tolist()
    applied = env.unwrapped.true_action(action).detach().cpu().reshape(-1).tolist()
    return [float(value) for value in raw], [float(value) for value in applied]


def collect_baseline(env, policy, variable_names: list[str], year: int, max_steps: int):
    """Run the only crop-interacting episode and capture policy inputs/actions."""
    policy.reset() if hasattr(policy, "reset") else None
    env.reset((year, year))
    obs = env.get_observations()
    norm_ranges = env.unwrapped._obs_norm_ranges.detach().cpu().numpy()
    raw_inputs, normalized_inputs, raw_actions, applied_actions = [], [], [], []

    for _ in range(max_steps):
        policy_obs = obs["policy"]
        raw_obs = env.unwrapped._unnormalize_obs(policy_obs)
        raw_inputs.append(raw_obs.detach().cpu().numpy()[0])
        normalized_inputs.append(policy_obs.detach().cpu().numpy()[0])

        action = policy(obs)
        raw_action, applied_action = _action_values(env, action)
        raw_actions.append(raw_action)
        applied_actions.append(applied_action)

        obs, _, done, _ = env.step(action, auto_reset=False)
        if bool(done.any().item() if torch.is_tensor(done) else np.any(done)):
            break

    raw_inputs = np.asarray(raw_inputs, dtype=float)
    if raw_inputs.shape[1] != len(variable_names):
        raise RuntimeError(
            f"Captured {raw_inputs.shape[1]} inputs but configuration names {len(variable_names)} variables"
        )
    return {
        "inputs": raw_inputs,
        "normalized_inputs": np.asarray(normalized_inputs, dtype=float),
        "raw_actions": raw_actions,
        "applied_actions": np.asarray(applied_actions, dtype=float),
        "norm_ranges": norm_ranges,
    }


def _trial_values(mode: str, values: list[float] | None) -> list[float]:
    if values is not None:
        return values
    return [0.5, 0.75, 1.25, 1.5] if mode == "relative" else [-1.0, -0.5, 0.5, 1.0]


def _modified_inputs(
    baseline: np.ndarray,
    index: int,
    value: float,
    mode: str,
    scale: float,
) -> np.ndarray:
    modified = baseline.copy()
    if mode == "relative":
        modified[:, index] *= value
    else:
        modified[:, index] += value * scale
    return modified


@torch.no_grad()
def replay_policy(
    policy,
    decode_action,
    baseline_inputs: np.ndarray,
    variable_index: int,
    value: float,
    mode: str,
    scale: float,
    norm_ranges: np.ndarray,
    device: str,
) -> tuple[list[list[float]], np.ndarray]:
    """Replay policy outputs on modified inputs without using an environment."""
    if hasattr(policy, "reset"):
        policy.reset()
    modified = _modified_inputs(baseline_inputs, variable_index, value, mode, scale)
    normalized = (modified - norm_ranges[:, 0]) / (norm_ranges[:, 1] - norm_ranges[:, 0] + 1e-12)
    raw_actions, applied_actions = [], []
    for observation in normalized:
        policy_obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        action = policy(TensorDict({"policy": policy_obs}, batch_size=[1]))
        raw_action = action.detach().cpu().reshape(-1).tolist()
        raw_actions.append([float(item) for item in raw_action])
        applied = decode_action(action)
        applied_actions.append(applied.detach().cpu().reshape(-1).tolist())
    return raw_actions, np.asarray(applied_actions, dtype=float)


def _safe_relative(change: float, baseline: float) -> float | None:
    if abs(baseline) < 1e-12:
        return None
    return change / abs(baseline)


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    if not log_dir.is_dir():
        raise SystemExit(f"Not a directory: {log_dir}")
    scales = _parse_scales(args.absolute_scales)
    env, env_cfg, policy, checkpoint = _load_policy_and_env(log_dir, args)
    decode_action = env.unwrapped.true_action
    try:
        variable_names = list(env_cfg.WConfig.crop_output) + list(env_cfg.WConfig.weather_output)
        if args.variables:
            unknown = sorted(set(args.variables) - set(variable_names))
            if unknown:
                raise SystemExit(f"Unknown policy input variable(s): {', '.join(unknown)}")
            selected = args.variables
        else:
            selected = variable_names
        baseline = collect_baseline(env, policy, variable_names, args.year, args.max_steps)
        # Preserve the normalization ranges and use a second policy replay for
        # every trial. No environment is used after this point.
        norm_ranges = baseline["norm_ranges"]
        baseline_inputs = baseline["inputs"]
        baseline_applied = baseline["applied_actions"]
    finally:
        if hasattr(env, "close"):
            env.close()

    # The loaded policy object is independent of the environment after the
    # baseline; its recurrent state is reset before every counterfactual.
    rows, rankings = [], []
    values = _trial_values(args.mode, args.values)
    for variable in selected:
        index = variable_names.index(variable)
        if args.mode == "absolute":
            scale = scales.get(variable)
            if scale is None:
                series = baseline_inputs[:, index]
                scale = max(float(np.std(series)), float(np.ptp(series)) * 0.1, 1e-6)
        else:
            scale = 1.0
        for value in values:
            raw_actions, applied = replay_policy(
                policy,
                decode_action,
                baseline_inputs,
                index,
                value,
                args.mode,
                scale,
                norm_ranges,
                args.device,
            )
            if applied.shape != baseline_applied.shape:
                raise RuntimeError(f"Action shape changed for {variable}={value}: {applied.shape}")
            changes = applied - baseline_applied
            absolute = np.abs(changes)
            changed_days = np.any(absolute > 1e-8, axis=1)
            rankings.append(
                {
                    "variable": variable,
                    "value": value,
                    "scale": scale,
                    "max_abs_action_change": float(absolute.max()),
                    "mean_abs_action_change": float(absolute.mean()),
                    "fraction_days_changed": float(changed_days.mean()),
                    "max_by_action": absolute.max(axis=0).tolist(),
                    "season_mean_abs_change_by_action": absolute.mean(axis=0).tolist(),
                    "season_mean_baseline_by_action": baseline_applied.mean(axis=0).tolist(),
                    "season_mean_counterfactual_by_action": applied.mean(axis=0).tolist(),
                    "max_change_day": int(absolute.max(axis=1).argmax() + 1),
                }
            )
            for day in range(len(applied)):
                for action_index, action_name in enumerate(ACTION_NAMES):
                    baseline_action = float(baseline_applied[day, action_index])
                    trial_action = float(applied[day, action_index])
                    delta = trial_action - baseline_action
                    rows.append(
                        {
                            "variable": variable,
                            "mode": args.mode,
                            "value": value,
                            "scale": scale,
                            "day": day + 1,
                            "baseline_input": baseline_inputs[day, index],
                            "perturbed_input": _modified_inputs(
                                baseline_inputs[day : day + 1], index, value, args.mode, scale
                            )[0, index],
                            "action": action_name,
                            "baseline_action": baseline_action,
                            "counterfactual_action": trial_action,
                            "absolute_action_change": abs(delta),
                            "relative_action_change": _safe_relative(delta, baseline_action),
                            "baseline_raw_policy_output": json.dumps(baseline["raw_actions"][day]),
                            "counterfactual_raw_policy_output": json.dumps(raw_actions[day]),
                        }
                    )

    rankings.sort(key=lambda item: item["max_abs_action_change"], reverse=True)
    output = Path(args.output) if args.output else log_dir / "policy_sensitivity.csv"
    json_output = Path(args.json_output) if args.json_output else output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        fieldnames = [
            "variable",
            "mode",
            "value",
            "scale",
            "max_abs_action_change",
            "mean_abs_action_change",
            "fraction_days_changed",
            "max_change_day",
            "season_mean_baseline_N",
            "season_mean_baseline_P",
            "season_mean_baseline_K",
            "season_mean_baseline_water",
            "season_mean_counterfactual_N",
            "season_mean_counterfactual_P",
            "season_mean_counterfactual_K",
            "season_mean_counterfactual_water",
            "season_mean_abs_change_N",
            "season_mean_abs_change_P",
            "season_mean_abs_change_K",
            "season_mean_abs_change_water",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in rankings:
            writer.writerow(
                {
                    "variable": item["variable"],
                    "mode": args.mode,
                    "value": item["value"],
                    "scale": item["scale"],
                    "max_abs_action_change": item["max_abs_action_change"],
                    "mean_abs_action_change": item["mean_abs_action_change"],
                    "fraction_days_changed": item["fraction_days_changed"],
                    "max_change_day": item["max_change_day"],
                    **{
                        f"season_mean_baseline_{name}": item["season_mean_baseline_by_action"][index]
                        for index, name in enumerate(("N", "P", "K", "water"))
                    },
                    **{
                        f"season_mean_counterfactual_{name}": item["season_mean_counterfactual_by_action"][index]
                        for index, name in enumerate(("N", "P", "K", "water"))
                    },
                    **{
                        f"season_mean_abs_change_{name}": item["season_mean_abs_change_by_action"][index]
                        for index, name in enumerate(("N", "P", "K", "water"))
                    },
                }
            )
    report = {
        "log_dir": str(log_dir),
        "checkpoint": checkpoint,
        "year": args.year,
        "mode": args.mode,
        "variables": variable_names,
        "baseline_input_shape": list(baseline_inputs.shape),
        "rankings": rankings,
    }
    json_output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"[INFO] Wrote {output}")
    print(f"[INFO] Wrote {json_output}")
    print("\n=== Season-mean policy sensitivity ===")
    print("input/value                         mean N change  mean P change  mean K change  mean water change")
    for item in rankings[:10]:
        print(
            f"{item['variable']}={item['value']:g}"
            f"{item['season_mean_abs_change_by_action'][0]:16.4f}"
            f"{item['season_mean_abs_change_by_action'][1]:15.4f}"
            f"{item['season_mean_abs_change_by_action'][2]:15.4f}"
            f"{item['season_mean_abs_change_by_action'][3]:18.4f}"
        )


if __name__ == "__main__":
    main()
