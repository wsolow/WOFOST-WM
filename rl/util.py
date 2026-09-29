import argparse
import dataclasses
import os
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Union, get_args, get_origin

import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from rsl_rl.env.vec_env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner

from wf_gym import create_wf_env


def build_env(env_config: str, args: argparse.Namespace, log_dir: str):
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.load(env_config))
    return create_wf_env("wf-v0", cfg, log_dir, wrap="rsl_rl")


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
def run_episode(env: VecEnv, policy, device: str, max_steps: int = 1000):
    """
    Roll out one episode with a deterministic (inference) policy.

    Returns:
        rewards: np.ndarray of shape (T,) - per-step reward (mean across parallel
                 envs if num_envs > 1, so this works whether env has 1 or many envs)
        episode_length: int - number of steps actually taken before all envs reset/done
    """
    obs = env.get_observations()
    rewards = []
    actions = []
    observations = []

    for _ in range(max_steps):
        action = policy(obs)
        obs, rew, dones, _ = env.step(action)

        if torch.is_tensor(dones):
            done_any = bool(dones.any().item())
        else:
            done_any = bool(np.any(dones))
        if done_any:
            break
        rewards.append(rew.cpu().numpy())
        actions.append(env.unwrapped.true_action(action).cpu().numpy())
        observations.append(env.unwrapped._unnormalize_obs(obs["policy"]).cpu().numpy())
    return np.stack(rewards), len(rewards), np.stack(actions), np.stack(observations)


@dataclass
class MCfg:
    log_dir: str | None = None
    config_fpath: str = "_config/_crop_config/wheat.yaml"
    model: str = "WOFOST_TensorBatch"
    model_parameters: str = "Winter_Wheat_101"


@dataclass
class FCfg:
    log_dir: str | None = None
    config_fpath: str = "_config/_crop_config/wheat_waterbalance.yaml"
    model: str = "Forecast_WaterbalanceFD_TensorBatch"
    model_parameters: str = "Winter_Wheat_101"
    input_vars: list[str] = field(default_factory=lambda: ["TRA", "EVWMX", "EVSMX", "RD"])
    output_vars: list[str] = field(default_factory=lambda: ["SM"])


@dataclass
class WCfg:
    latitude: float = 52.0  # 43.5
    longitude: float = 5.0  # -113.5
    weather_input: list[str] = field(
        default_factory=lambda: ["TEMP", "TMIN", "RAIN", "IRRAD", "DAYL", "LAT", "ET0", "E0", "ES0"]
    )
    crop_output: list[str] = field(default_factory=lambda: ["WSO", "NAVAIL", "TOTN", "SM", "TOTIRRIG", "DVS"])
    weather_output: list[str] = field(default_factory=lambda: ["TEMP", "RAIN", "IRRAD"])
    start_day: int = 1
    start_month: int = 1
    year_range: list[int] = field(default_factory=lambda: [1984, 2010])


@dataclass
class EnvCfg:
    num_envs: int = 1024
    seed: int = 0
    device: str = "cuda"
    num_days: int = 250
    action_space: str = "discrete"
    npkw_actions: list[int] = field(default_factory=lambda: [5, 0, 0, 5])
    fert_amount: float = 20  # kg/ha
    irrig_amount: float = 1  # cm/ha
    action_interval: int = 1
    lag_time: int = 0
    normalize_obs: bool = True
    past_weather: str = "avg"  # all, avg, None
    future_weather: str = "None"  # all, avg, None
    future_weather_len: int = 7
    future_weather_noise: float = 0.0
    use_forecast_model: bool = True
    forecast_model_len: int = 7
    reward_model: str = "diffcost"


@dataclass
class Config:
    MConfig: MCfg = field(default_factory=MCfg)
    FConfig: FCfg = field(default_factory=FCfg)
    WConfig: WCfg = field(default_factory=WCfg)
    EnvConfig: EnvCfg = field(default_factory=EnvCfg)


# ---------- 1) add argparse arguments ----------
def _unwrap_optional(t):
    if get_origin(t) in (Union, types.UnionType):
        non_none = [a for a in get_args(t) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return t


def add_env_config_args(parser: argparse.ArgumentParser, cls=Config, prefix: str = "") -> None:
    """One --Section.field flag per field. Unpassed flags are left out of the namespace."""
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        t = _unwrap_optional(hints[f.name])
        name = f"{prefix}{f.name}"

        if dataclasses.is_dataclass(t):
            add_env_config_args(parser, t, prefix=f"{name}.")
            continue

        common = dict(dest=name, default=argparse.SUPPRESS)
        if t is bool:
            parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, **common)
        elif get_origin(t) in (list, tuple):
            elem = get_args(t)[0] if get_args(t) else str
            parser.add_argument(f"--{name}", nargs="*", type=elem, **common)
        else:
            parser.add_argument(f"--{name}", type=t, **common)


def update_config_from_args(cfg: DictConfig, args: argparse.Namespace) -> DictConfig:
    for key, value in vars(args).items():
        if key == "config":
            continue
        OmegaConf.update(cfg, key, value)
    return cfg
