"""
Evaluate a single trained RSL-RL agent and plot profits with Plotly.

Usage:
    python evaluate.py --checkpoint /path/to/model_1000.pt --num_episodes 5

Assumes the same env/config setup as your training script
(wf_gym.create_wf_env + rl/rsl_config.yaml -> OnPolicyRunner).
"""

import argparse

import numpy as np
import tyro
from omegaconf import OmegaConf
from wf_gym.policies.policy import create_policy
from wf_gym.util import Config, load_env

from rl.eval.eval_util import add_common_eval_args
from rl.util import load_policy, load_runner, run_episode_with_years
from rl.visualize import plot_actions, plot_observations, plot_profits, plot_tensorboard_logs


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
    parser.add_argument("--log_dir", type=str, required=True, help="Path to the log directory")
    parser.add_argument("--checkpoint", type=str, required=False, help="Path to the trained model checkpoint")
    add_common_eval_args(parser)
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    env, env_cfg = load_env(args.log_dir, args.num_envs, override_cfg)

    if args.rl:
        runner = load_runner(env, f"{args.log_dir}/configs/rl_config.yaml", device=args.device)
        policy = load_policy(runner, f"{args.log_dir}/{args.checkpoint}", device=args.device)
    else:
        policy = create_policy(getattr(args, "sp", "reactive_nitrogen"), env, env_cfg)
        policy.reset()

    all_episode_profits = []
    all_episode_actions = []
    all_episode_observations = []
    for ep in range(args.num_episodes):
        if hasattr(policy, "reset"):
            policy.reset()
        profits, length, actions, observations = run_episode_with_years(env, policy, (args.ys, args.ye))
        print(f"Episode {ep}: total profit={float(profits.sum(axis=0).mean()):.2f}")
        all_episode_profits.append(profits)
        all_episode_actions.append(actions)
        all_episode_observations.append(observations)

    plot_profits(all_episode_profits)
    plot_actions(all_episode_actions)
    plot_tensorboard_logs(args.log_dir)
    plot_observations(
        all_episode_observations, list(env_cfg.WConfig.crop_output) + list(env_cfg.WConfig.weather_output)
    )
    max_yield = np.asarray(all_episode_observations).squeeze().max(axis=0)[:, 0].mean()
    profit = np.asarray(all_episode_profits).squeeze().sum(axis=0).mean()

    print(f"Max yield obtained: {max_yield:.2f}. Cumulative profit: {profit:.2f}")


if __name__ == "__main__":
    main()
