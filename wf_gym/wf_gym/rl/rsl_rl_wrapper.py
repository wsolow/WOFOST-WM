from typing import override

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from wf_gym.envs import WofostEnv


class WfRslRlEnv(VecEnv):
    def __init__(self, env: WofostEnv):
        self._env = env
        self._cfg = None

    @property
    def cfg(self) -> dict:
        return self._cfg

    @property
    def num_actions(self) -> int:
        """Return the number of actions."""
        if isinstance(self._env.single_action_space, gym.spaces.Box):
            return self._env.single_action_space.shape
        elif isinstance(self._env.single_action_space, gym.spaces.MultiDiscrete):
            return self._env.single_action_space.nvec.tolist()
        elif isinstance(self._env.single_action_space, gym.spaces.Discrete):
            return [self._env.single_action_space.n.item()]

    @property
    def num_envs(self) -> int:
        return self._env.num_envs

    @property
    def max_episode_length(self) -> torch.Tensor:
        return self._env.max_ep_len

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._env.curr_ep_step

    @property
    def device(self) -> torch.device | str:
        return self._env.device

    @property
    def unwrapped(self) -> WofostEnv:
        return self._env

    def get_observations(self) -> TensorDict:
        """Get observations from the environment."""
        obs = self._env._get_obs()
        return TensorDict({"policy": obs})

    @override
    def step(
        self, actions: torch.Tensor, auto_reset: bool = True
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Apply actions to the environment and take a step."""
        obs, rewards, term, trunc, info = self._env.step(actions, auto_reset=auto_reset)

        return TensorDict({"policy": obs}), rewards, term | trunc, info

    def reset(self, year_range: tuple[int] | None = None, years=None) -> None:
        self._env.reset(year_range, years=years)
