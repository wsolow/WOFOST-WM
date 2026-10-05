"""
Evaluate a single trained RSL-RL agent and plot rewards with Plotly.

Usage:
    python evaluate.py --checkpoint /path/to/model_1000.pt --num_episodes 5

Assumes the same env/config setup as your training script
(wf_gym.create_wf_env + rl/rsl_config.yaml -> OnPolicyRunner).
"""

import argparse

import numpy as np
import tyro
from omegaconf import OmegaConf
from wf_gym.policies.n_policy import NetherlandsReactiveNitrogen
from wf_gym.util import Config, load_env

from rl.util import load_policy, load_runner, run_episode_with_years
from rl.visualize import plot_actions, plot_observations, plot_rewards, plot_tensorboard_logs


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
    parser.add_argument("--log_dir", type=str, required=True, help="Path to the log directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=15)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rl", type=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ys", type=int, default=2011, help="Starting year for evaluation")
    parser.add_argument("--ye", type=int, default=2025, help="Ending year for evaluation")
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    env, env_cfg = load_env(args.log_dir, args.num_envs, override_cfg)

    if args.rl:
        print("[INFO][EVAL] Loading RL policy...")
        runner = load_runner(env, f"{args.log_dir}/configs/rl_config.yaml", device=args.device)
        policy = load_policy(runner, f"{args.log_dir}/{args.checkpoint}", device=args.device)
    else:
        print("[INFO][EVAL] Loading Standard Practice policy...")
        policy = NetherlandsReactiveNitrogen(env, env_cfg)
        policy.reset()

    all_episode_rewards = []
    all_episode_actions = []
    all_episode_observations = []
    for ep in range(args.num_episodes):
        if hasattr(policy, "reset"):
            policy.reset()
        rewards, length, actions, observations = run_episode_with_years(env, policy, (args.ys, args.ye))
        print(f"Episode {ep}: total reward={float(rewards.sum(axis=0).mean()):.2f}")
        all_episode_rewards.append(rewards)
        all_episode_actions.append(actions)
        all_episode_observations.append(observations)

    plot_rewards(all_episode_rewards)
    plot_actions(all_episode_actions)
    plot_tensorboard_logs(args.log_dir)
    plot_observations(
        all_episode_observations, list(env_cfg.WConfig.crop_output) + list(env_cfg.WConfig.weather_output)
    )
    max_yield = np.asarray(all_episode_observations).squeeze().max(axis=0)[:, 0].mean()
    reward = np.asarray(all_episode_rewards).squeeze().sum(axis=0).mean()

    print(f"Max yield obtained: {max_yield:.2f}. Cumulative reward: {reward:.2f}")


if __name__ == "__main__":
    main()
