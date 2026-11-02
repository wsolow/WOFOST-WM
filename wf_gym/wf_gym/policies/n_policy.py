import numpy as np
import torch
from omegaconf import DictConfig

from wf_gym.envs.wf_env import WofostEnv
from wf_gym.policies.policy import Policy


class SetNitrogen(Policy):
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


class ReactiveNitrogen(Policy):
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


class DevelopmentStageNitrogen(Policy):
    """Apply 80 kg/ha of nitrogen at emergence and stem elongation."""

    def __init__(self, env: WofostEnv, cfg: DictConfig):
        self.cfg = cfg
        self.env = env
        self.device = cfg.EnvConfig.device
        self.num_envs = cfg.EnvConfig.num_envs
        self.action_space = cfg.EnvConfig.action_space
        self.action_interval = cfg.EnvConfig.action_interval
        self.fert_amount = cfg.EnvConfig.fert_amount
        self.dvs_idx = cfg.WConfig.crop_output.index("DVS")
        self.application_amount = torch.tensor(80.0, device=self.device)
        self._emergence_dvs = 0.01
        self._stem_elongation_dvs = 0.3
        self.reset()

    def reset(self):
        self._emergence_applied = torch.zeros(self.num_envs, device=self.device).to(torch.bool)
        self._stem_elongation_applied = torch.zeros(self.num_envs, device=self.device).to(torch.bool)
        self.curr_doy = torch.zeros(self.num_envs, device=self.device)

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if self.action_space != "discrete":
            raise NotImplementedError("DevelopmentStageNitrogen currently requires a discrete action space")
        self.curr_doy = self.curr_doy + 1 * self.action_interval
        unnormalized_obs = self.env.unwrapped._unnormalize_obs(obs["policy"])
        dvs = unnormalized_obs[:, self.dvs_idx]
        actions = torch.zeros((self.num_envs,), device=self.device)
        emergence_mask = (~self._emergence_applied) & (dvs >= self._emergence_dvs)
        stem_elongation_mask = (
            self._emergence_applied & (~self._stem_elongation_applied) & (dvs >= self._stem_elongation_dvs)
        )
        application_mask = emergence_mask | stem_elongation_mask
        fertilizer_action = torch.round(self.application_amount / self.fert_amount)
        actions[application_mask] = fertilizer_action
        self._emergence_applied[emergence_mask] = True
        self._stem_elongation_applied[stem_elongation_mask] = True
        actions[:] = torch.where(((self.curr_doy % 7) == 0) & (actions == 0), 6, actions)
        return actions
