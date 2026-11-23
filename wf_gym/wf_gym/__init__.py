from typing import Any, Literal

from wf_gym.envs.sample_wf_env import SampleWofostEnv
from wf_gym.envs.wf_env import WofostEnv
from wf_gym.rl import WfRslRlEnv


# Default Annual Environments
def create_wf_env(task_name: str, cfg: dict[str, Any], wrap: Literal["rsl_rl"] | None = None):
    """Create a WofostEnv environment for the given task name and configuration."""
    if task_name == "wf-v0":
        env = WofostEnv(cfg=cfg)
    elif task_name == "sample-wf-v0":
        env = SampleWofostEnv(cfg=cfg)
    else:
        raise ValueError(f"Invalid task name: {task_name}")

    if wrap == "rsl_rl":
        env = WfRslRlEnv(env)

    return env
