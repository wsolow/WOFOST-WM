import os
from collections.abc import Callable

import numpy as np
import torch
import yaml
from rsl_rl.env.vec_env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner


def load_rl_config(rsl_config_path: str) -> dict:
    """Load an RSL-RL yaml config (expects a top-level ``train_cfg`` key)."""
    with open(rsl_config_path) as file:
        return yaml.safe_load(file)


def build_runner_from_cfg(env, rl_config: dict, log_dir: str, device: str) -> OnPolicyRunner:
    """Construct a runner from an in-memory RSL-RL config dict."""
    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    with open(f"{log_dir}/configs/rl_config.yaml", "w") as f:
        yaml.safe_dump(rl_config, f)
    return OnPolicyRunner(env, rl_config["train_cfg"], log_dir=log_dir, device=device)


def build_runner(env, rsl_config_path: str, log_dir: str, device: str) -> OnPolicyRunner:
    """Construct a runner using the same rsl_rl train config used for training."""
    return build_runner_from_cfg(env, load_rl_config(rsl_config_path), log_dir=log_dir, device=device)


def load_runner(env, rsl_config_path: str, device: str) -> OnPolicyRunner:
    """Construct a runner using the same rsl_rl train config used for training."""
    rl_config = load_rl_config(rsl_config_path)
    return OnPolicyRunner(env, rl_config["train_cfg"], log_dir=None, device=device)


def load_policy(runner: OnPolicyRunner, checkpoint: str, device: str) -> Callable:
    """Load a checkpoint into the runner and return an inference-only policy callable."""
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=device)
    return policy


@torch.no_grad()
def run_episode_with_years(env: VecEnv, policy, year_range: tuple[int], max_steps: int | None = 1000):
    """
    Roll out one episode with a deterministic (inference) policy.

    Returns:
        profits: np.ndarray of shape (T, N) - per-step profit (``BaseEnv._get_profit``,
                 reported in ``info["profit"]``; the training reward is not used here)
        episode_length: int - number of steps taken, including the final (done) step
        actions: np.ndarray of shape (T, N, 4) - chosen actions in true units
        observations: np.ndarray of shape (T, N, F) - unnormalized observations
    """
    env.reset(year_range)
    # Recurrent policies keep a hidden state between calls; start every episode from a
    # fresh state, as training does on episode end (policy is the bound act_inference).
    policy_module = getattr(policy, "__self__", None)
    if policy_module is not None and hasattr(policy_module, "reset"):
        policy_module.reset()
    obs = env.get_observations()
    profits = []
    actions = []
    observations = []

    for _ in range(max_steps):
        action = policy(obs)
        obs, _, dones, info = env.step(action, auto_reset=False)
        # Keep the final step: it carries the last day's yield gain
        profits.append(info["profit"].cpu().numpy())
        actions.append(env.unwrapped.true_action(action).cpu().numpy())
        observations.append(env.unwrapped._unnormalize_obs(obs["policy"]).cpu().numpy())

        if torch.is_tensor(dones):
            done_any = bool(dones.any().item())
        else:
            done_any = bool(np.any(dones))
        if done_any:
            break
    return np.stack(profits), len(profits), np.stack(actions), np.stack(observations)


@torch.no_grad()
def run_episode(env: VecEnv, policy, device: str, max_steps: int | None = 1000):
    """
    Roll out one episode with a deterministic (inference) policy.

    Returns:
        profits: np.ndarray of shape (T, N) - per-step profit (``BaseEnv._get_profit``,
                 reported in ``info["profit"]``; the training reward is not used here)
        episode_length: int - number of steps taken, including the final (done) step
        actions: np.ndarray of shape (T, N, 4) - chosen actions in true units
        observations: np.ndarray of shape (T, N, F) - unnormalized observations
    """
    obs = env.get_observations()
    profits = []
    actions = []
    observations = []

    for _ in range(max_steps):
        action = policy(obs)
        # No auto-reset, so the final step's observation is the end-of-season state
        obs, _, dones, info = env.step(action, auto_reset=False)
        # Keep the final step: it carries the last day's yield gain
        profits.append(info["profit"].cpu().numpy())
        actions.append(env.unwrapped.true_action(action).cpu().numpy())
        observations.append(env.unwrapped._unnormalize_obs(obs["policy"]).cpu().numpy())

        if torch.is_tensor(dones):
            done_any = bool(dones.any().item())
        else:
            done_any = bool(np.any(dones))
        if done_any:
            break
    return np.stack(profits), len(profits), np.stack(actions), np.stack(observations)
