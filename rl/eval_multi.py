import argparse

import numpy as np
import tyro
from omegaconf import OmegaConf
from wf_gym.policies.n_policy import NetherlandsReactiveNitrogen
from wf_gym.util import Config, load_env

from rl.util import load_policy, load_runner, run_episode_with_years


def evaluate_log_dir(log_dir, checkpoint, args, override_cfg):
    """Runs the same evaluation as the single-dir script (minus plotting).

    Returns [max_yield, reward].
    """
    env, env_cfg = load_env(log_dir, args.num_envs, override_cfg)

    if args.rl:
        runner = load_runner(env, f"{log_dir}/configs/rl_config.yaml", device=args.device)
        policy = load_policy(runner, f"{log_dir}/{checkpoint}", device=args.device)
    else:
        policy = NetherlandsReactiveNitrogen(env, env_cfg)
        policy.reset()

    all_rewards, all_observations = [], []
    for _ in range(args.num_episodes):
        if hasattr(policy, "reset"):
            policy.reset()
        rewards, _, _, observations = run_episode_with_years(env, policy, (args.ys, args.ye))
        all_rewards.append(rewards)
        all_observations.append(observations)

    max_yield = np.asarray(all_observations).squeeze().max(axis=0)[:, 0].mean()
    reward = np.asarray(all_rewards).squeeze().sum(axis=0).mean()

    # Free the env between runs (helps with GPU memory when looping many dirs)
    if hasattr(env, "close"):
        env.close()

    return [float(max_yield), float(reward)]


def evaluate_many(log_dirs, checkpoints, args, override_cfg):
    results = []
    for log_dir, ckpt in zip(log_dirs, checkpoints):
        print(f"[INFO][EVAL] Evaluating {log_dir} ({ckpt})")
        try:
            results.append(evaluate_log_dir(log_dir, ckpt, args, override_cfg))
        except Exception as e:  # keep going if one run fails
            print(f"[ERROR][EVAL] {log_dir} failed: {e}")
            results.append([float("nan"), float("nan")])
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate several trained RSL-RL agents and collect [max yield, reward]."
    )
    parser.add_argument("--log_dirs", type=str, nargs="+", required=True, help="One or more log directories")
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        required=True,
        help="One checkpoint name (used for all dirs) or one per log dir",
    )
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=15)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rl", type=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ys", type=int, default=2011, help="Starting year for evaluation")
    parser.add_argument("--ye", type=int, default=2025, help="Ending year for evaluation")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save results as JSON")
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    if len(args.checkpoint) == 1:
        checkpoints = args.checkpoint * len(args.log_dirs)
    elif len(args.checkpoint) == len(args.log_dirs):
        checkpoints = args.checkpoint
    else:
        parser.error("--checkpoint must be a single value or match the number of --log_dirs")

    results = evaluate_many(args.log_dirs, checkpoints, args, override_cfg)

    print("\n=== Results: [max_yield, reward] ===")
    for d, r in zip(args.log_dirs, results):
        print(f"{d}: [{r[0]:.2f}, {r[1]:.2f}]")
    print(results)

    # if args.out:
    #     with open(args.out, "w") as f:
    #         json.dump({d: r for d, r in zip(args.log_dirs, results)}, f, indent=2)

    return results


if __name__ == "__main__":
    main()
