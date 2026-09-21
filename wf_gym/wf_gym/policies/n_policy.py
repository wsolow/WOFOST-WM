import numpy as np
import torch
from omegaconf import DictConfig

from wf_gym.envs.wf_env import WofostEnv


class NetherlandsNitrogen:
    def __init__(self, env: WofostEnv, cfg: DictConfig):
        self.cfg = cfg
        self.device = cfg.EnvConfig.device
        self.num_envs = cfg.EnvConfig.num_envs
        self.start_day = cfg.WConfig.start_day
        self.start_month = cfg.WConfig.start_month
        self.year_range = cfg.WConfig.year_range
        self.action_interval = cfg.EnvConfig.action_interval
        self.action_space = cfg.EnvConfig.action_space
        self._fert_doys = np.asarray([63, 91, 126])

    def reset(self):
        self.curr_doy = np.zeros(self.num_envs)

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:

        mask = np.isin(self.curr_doy, self._fert_doys)
        self.curr_doy = self.curr_doy + 1 * self.action_interval

        if self.action_space == "discrete":
            actions = torch.zeros((self.num_envs,), device=self.device)
            actions[mask] = 2
        elif self.action_space == "multidiscrete":
            # actions = torch.zeros((self.num_envs, len(self.cfg.EnvConfig.npkw_actions)),device=self.device)
            raise NotImplementedError
        return actions


class NetherlandsReactiveNitrogen:
    def __init__(self, env: WofostEnv, cfg: DictConfig):
        self.cfg = cfg
        self.env = env
        self.device = cfg.EnvConfig.device
        self.num_envs = cfg.EnvConfig.num_envs
        self.action_space = cfg.EnvConfig.action_space
        self.navail_idx = cfg.WConfig.crop_output.index("NAVAIL")

    def reset(self):
        pass

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:

        obs = self.env.unwrapped._unnormalize_obs(obs["policy"])
        mask = obs[:, self.navail_idx] < 0

        if self.action_space == "discrete":
            actions = torch.zeros((self.num_envs,), device=self.device)
            actions[mask] = 3
        elif self.action_space == "multidiscrete":
            # actions = torch.zeros((self.num_envs, len(self.cfg.EnvConfig.npkw_actions)),device=self.device)
            raise NotImplementedError
        return actions
