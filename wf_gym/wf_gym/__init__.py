from typing import Any

import gymnasium as gym

from wf_gym.envs.wf_env import WofostEnv


# Default Annual Environments
def create_wf_env(task_name: str, cfg: dict[str, Any]) -> gym.Env:
    """Create a WofostEnv environment for the given task name and configuration."""
    if task_name == "wf-v0":
        return WofostEnv(cfg=cfg)

    raise ValueError(f"Invalid task name: {task_name}")
