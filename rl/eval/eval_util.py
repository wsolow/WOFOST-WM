import argparse
import os
import re

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env

from rl.util import load_policy, load_runner, run_episode_with_years

_CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")
RUN_DIR_RE = re.compile(r"^\d{8}_\d{6}$")


def add_common_eval_args(parser):
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=15)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sp", type=str, default="development_stage", help="Standard-practice policy name")
    parser.add_argument("--ys", type=int, default=2011, help="Starting year for evaluation")
    parser.add_argument("--ye", type=int, default=2025, help="Ending year for evaluation")


def best_checkpoint(log_dir: str, delete_others: bool = False) -> tuple[str, int, float]:
    """Pick the saved checkpoint whose logged Train/mean_reward is highest.

    Reward comes only from the TensorBoard event file. Checkpoint filenames are
    matched to those scalar steps (``model_{iteration}.pt``). Ties keep the
    latest iteration.

    When ``delete_others`` is true, every other ``model_*.pt`` in ``log_dir`` is
    removed. The best checkpoint keeps its original filename.
    """
    ea = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if "Train/mean_reward" not in ea.Tags().get("scalars", []):
        raise RuntimeError(f"No Train/mean_reward logged under {log_dir}")

    reward_by_step = {int(event.step): float(event.value) for event in ea.Scalars("Train/mean_reward")}
    if not reward_by_step:
        raise RuntimeError(f"Train/mean_reward is empty under {log_dir}")

    checkpoints = []
    candidates = []
    for name in os.listdir(log_dir):
        match = _CHECKPOINT_RE.fullmatch(name)
        if match is None:
            continue
        checkpoints.append(name)
        step = int(match.group(1))
        if step in reward_by_step:
            candidates.append((reward_by_step[step], step, name))

    if not candidates:
        raise RuntimeError(f"No model_*.pt checkpoint matches a Train/mean_reward step under {log_dir}")

    reward, step, name = max(candidates, key=lambda item: (item[0], item[1]))
    if delete_others:
        for other in checkpoints:
            if other == name:
                continue
            os.remove(os.path.join(log_dir, other))
    return name, step, reward


def evaluate_log_dir(log_dir, checkpoint, args, override_cfg):
    """Runs the same evaluation as the single-dir script (minus plotting).

    Returns [max_yield, profit, nitrogen, water], where profit is the season total of
    ``BaseEnv._get_profit`` and nitrogen and water are the average total amounts applied
    per episode across parallel environments.
    """
    env, env_cfg = load_env(log_dir, args.num_envs, override_cfg)

    if args.rl:
        runner = load_runner(env, f"{log_dir}/configs/rl_config.yaml", device=args.device)
        policy = load_policy(runner, f"{log_dir}/{checkpoint}", device=args.device)
    else:
        policy = create_policy(getattr(args, "sp", "set_nitrogen"), env, env_cfg)
        policy.reset()

    all_profits, all_actions, all_observations = [], [], []
    for _ in range(args.num_episodes):
        if hasattr(policy, "reset"):
            policy.reset()
        profits, _, actions, observations = run_episode_with_years(env, policy, (args.ys, args.ye))
        all_profits.append(profits)
        all_actions.append(actions)
        all_observations.append(observations)

    # Per episode: observations are (steps, envs, features) and profits (steps, envs).
    # Compute each episode's metric, then average over episodes (same as before for 1 episode).
    max_yield = np.mean([obs[:, :, 0].max(axis=0).mean() for obs in all_observations])
    profit = np.mean([prof.sum(axis=0).mean() for prof in all_profits])
    # Actions are shaped (steps, parallel environments, channels), with
    # channels ordered as nitrogen, phosphorus, potassium, and water.
    episode_action_totals = np.asarray([actions.mean(axis=1).sum(axis=0) for actions in all_actions])
    nitrogen = episode_action_totals[:, 0].mean()
    water = episode_action_totals[:, 3].mean()

    # Free the env between runs (helps with GPU memory when looping many dirs)
    if hasattr(env, "close"):
        env.close()

    return [float(max_yield), float(profit), float(nitrogen), float(water)]


def resolve_checkpoints(log_dirs, checkpoints):
    """Use an explicit checkpoint when given; otherwise the highest Train/mean_reward."""
    resolved = []
    for log_dir, ckpt in zip(log_dirs, checkpoints):
        if ckpt is not None:
            resolved.append(ckpt)
            continue
        name, step, reward = best_checkpoint(log_dir)
        print(f"[INFO][EVAL] {log_dir}: best checkpoint {name} (step {step}, Train/mean_reward={reward:.4f})")
        resolved.append(name)
    return resolved


def evaluate_many(log_dirs, checkpoints, args, override_cfg):
    results = []
    for log_dir, ckpt in zip(log_dirs, checkpoints):
        print(f"[INFO][EVAL] Evaluating {log_dir} ({ckpt})")
        try:
            results.append(evaluate_log_dir(log_dir, ckpt, args, override_cfg))
        except Exception as e:  # keep going if one run fails
            print(f"[ERROR][EVAL] {log_dir} failed: {e}")
            results.append([float("nan")] * 4)
    return results


def discover_run_groups(roots: list[str]) -> dict[str, list[str]]:
    """Group dated run folders (``YYYYMMDD_HHMMSS``) by their parent directory."""
    groups: dict[str, list[str]] = {}
    for root in roots:
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Not a directory: {root}")
        if RUN_DIR_RE.fullmatch(os.path.basename(os.path.normpath(root))):
            parent = os.path.dirname(os.path.normpath(root)) or "."
            groups.setdefault(parent, []).append(os.path.normpath(root))
            continue
        for dirpath, dirnames, _ in os.walk(root):
            run_names = sorted(name for name in dirnames if RUN_DIR_RE.fullmatch(name))
            if not run_names:
                continue
            dirnames[:] = [name for name in dirnames if name not in run_names]
            parent = os.path.normpath(dirpath)
            groups.setdefault(parent, []).extend(os.path.join(parent, name) for name in run_names)

    return {parent: sorted(set(runs)) for parent, runs in sorted(groups.items())}
