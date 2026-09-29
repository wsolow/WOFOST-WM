"""
Evaluate a single trained RSL-RL agent and plot rewards with Plotly.

Usage:
    python evaluate.py --checkpoint /path/to/model_1000.pt --num_episodes 5

Assumes the same env/config setup as your training script
(wf_gym.create_wf_env + rl/rsl_config.yaml -> OnPolicyRunner).
"""

import argparse

from omegaconf import OmegaConf
from wf_gym.policies.n_policy import NetherlandsReactiveNitrogen

from rl.util import load_policy, load_runner, run_episode
from rl.visualize import plot_actions, plot_observations, plot_rewards, plot_tensorboard_logs
from wf_gym import create_wf_env


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
    parser.add_argument("--env_config", type=str, default="env_config.yaml", help="Path to the env OmegaConf config")
    parser.add_argument("--rl_config", type=str, default="rl_config.yaml", help="Path to the rsl_rl train_cfg yaml.")
    parser.add_argument("--log_dir", type=str, required=True, help="Path to the log directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the trained model checkpoint")
    parser.add_argument("--num_episodes", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=250)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--rl", type=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    env_config = OmegaConf.load(f"{args.log_dir}/configs/{args.env_config}")
    env_config.EnvConfig.num_envs = args.num_envs
    env = create_wf_env("wf-v0", env_config, args.log_dir, wrap="rsl_rl")

    if args.rl:
        print("[INFO][EVAL] Loading RL policy...")
        runner = load_runner(env, f"{args.log_dir}/configs/{args.rl_config}", device=args.device)
        policy = load_policy(runner, f"{args.log_dir}/{args.checkpoint}", device=args.device)
    else:
        print("[INFO][EVAL] Loading Standard Practice policy...")
        policy = NetherlandsReactiveNitrogen(env, env_config)
        policy.reset()

    all_episode_rewards = []
    all_episode_actions = []
    all_episode_observations = []
    for ep in range(args.num_episodes):
        if hasattr(policy, "reset"):
            policy.reset()
        rewards, length, actions, observations = run_episode(env, policy, args.device, max_steps=args.max_steps)
        print(f"Episode {ep}: length={length}, total reward={float(rewards.sum(axis=0).mean()):.2f}")
        all_episode_rewards.append(rewards)
        all_episode_actions.append(actions)
        all_episode_observations.append(observations)

    plot_rewards(all_episode_rewards)
    plot_actions(all_episode_actions)
    plot_tensorboard_logs(args.log_dir)
    plot_observations(
        all_episode_observations, list(env_config.WConfig.crop_output) + list(env_config.WConfig.weather_output)
    )


if __name__ == "__main__":
    main()
