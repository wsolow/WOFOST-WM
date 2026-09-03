import os

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig
from wf_engine.inputs.nasapower import TensorNASAPowerWeatherDataProvider
from wf_engine.models.states_rates import VariableKiosk
from wf_engine.util import get_models, param_loader


class WofostEnv(gym.Env):
    def __init__(self, cfg: DictConfig) -> None:
        """Initialize the WofostEnv"""

        self.cfg = cfg
        self.num_envs = cfg.EnvConfig.num_envs
        self.device = cfg.EnvConfig.device
        self.model_constr = get_models(f"{os.getcwd()}/wf_engine/wf_engine/models")[cfg.MConfig.model]

        self.params = param_loader(cfg.MConfig)  # TODO: here is where we can batch the params and domain randomize
        self.kiosk = VariableKiosk()
        self.model = self.model_constr(
            None,
            self.kiosk,
            self.params,
            self.device,
            num_models=self.num_envs,
        )

        self.inputdataprovider = TensorNASAPowerWeatherDataProvider(
            self.cfg.WConfig.latitude, self.cfg.WConfig.longitude, device=self.device
        )

        self.weather_input = cfg.WConfig.weather_input
        self.output_vars = cfg.WConfig.output_vars
        self.fert_amount = cfg.EnvConfig.fert_amount
        self.irrig_amount = cfg.EnvConfig.irrig_amount
        self.action_interval = cfg.EnvConfig.action_interval

        self.single_observation_space = gym.spaces.Box(
            low=-float("inf"), high=float("inf"), shape=(len(self.weather_input + self.output_vars),)
        )
        self.single_action_space = gym.spaces.MultiDiscrete(cfg.EnvConfig.npkw_actions)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

        self.max_ep_len = cfg.EnvConfig.num_days
        self.curr_ep_step = torch.zeros(self.num_envs, device=self.device)

    def reset(self, start_dates: np.ndarray) -> tuple[torch.Tensor, dict]:
        """Reset the environment."""
        self.start_dates = start_dates
        self.model.reset()
        return self._get_obs(self), {}

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step through the environment

        Args:
            action: Shape of (num_envs, num_actions)

        """
        self.model.apply_action(
            action[:, 0] * self.fert_amount,
            action[:, 1] * self.fert_amount,
            action[:, 1] * self.fert_amount,
            action[:, 3] * self.irrig_amount,
        )

        self._run_model(self.action_interval)

        term, trunc = self._get_dones()

        self.curr_ep_step += self.action_interval

        return self._get_obs(), self._get_reward, term, trunc, {}

    def _run_model(self, num_days: int) -> None:

        # TODO build weather data provider
        self.inputdataprovider()
        # self.model.calc_rates(day, drv)
        # self.model.integrate(day, 1.0)

    def _get_obs(self) -> torch.Tensor:
        return self.model.get_output(self.weather_input + self.output_vars)

    def _get_reward(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        return False, self.curr_ep_step >= self.max_ep_len
