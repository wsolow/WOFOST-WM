import os
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from omegaconf import DictConfig
from tensordict import TensorDict
from wf_engine.inputs.nasapower import TensorNASAPowerWeatherDataProvider
from wf_engine.models.states_rates import VariableKiosk
from wf_engine.util import get_models, param_loader


class WofostEnv:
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
            self.num_envs, self.cfg.WConfig.latitude, self.cfg.WConfig.longitude, device=self.device
        )

        self.weather_input = cfg.WConfig.weather_input
        self.weather_output = cfg.WConfig.weather_output
        self.crop_output = cfg.WConfig.crop_output
        self.fert_amount = cfg.EnvConfig.fert_amount
        self.irrig_amount = cfg.EnvConfig.irrig_amount
        self.action_interval = cfg.EnvConfig.action_interval
        self.start_day = cfg.WConfig.start_day
        self.start_month = cfg.WConfig.start_month
        self.year_range = cfg.WConfig.year_range
        self.lag_time = cfg.EnvConfig.lag_time

        self.single_observation_space = gym.spaces.Box(
            low=-float("inf"), high=float("inf"), shape=(len(self.crop_output + self.weather_output),)
        )

        # Configure the action space for RL learning
        if self.cfg.EnvConfig.action_space == "continuous":
            assert isinstance(self.cfg.EnvConfig.npkw_actions, int)
            self.single_action_space = gym.spaces.Box(shape=(len(cfg.EnvConfig.npkw_actions),))
        elif self.cfg.EnvConfig.action_space == "discrete":
            self.single_action_space = gym.spaces.Discrete(np.sum(cfg.EnvConfig.npkw_actions))
        elif self.cfg.EnvConfig.action_space == "multidiscrete":
            self.single_action_space = gym.spaces.MultiDiscrete(cfg.EnvConfig.npkw_actions)

        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self._nvec = torch.as_tensor(cfg.EnvConfig.npkw_actions, device=self.device)

        self.max_ep_len = cfg.EnvConfig.num_days
        self.curr_ep_step = torch.zeros(self.num_envs, device=self.device)
        self.curr_doy = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.np_curr_doy = np.zeros(self.num_envs, dtype=np.int32)

        # Add the actions to the queue
        self.action_queue = deque()
        for _ in range(self.lag_time):
            self.action_queue.append(torch.zeros(size=self.action_space.shape, device=self.device))

        # Initialize the environment
        self._reset_idx(torch.ones((self.num_envs,), device=self.device, dtype=torch.bool))

        # Normalization
        with open(f"{Path(__file__).parent.parent}/config/state_ranges.yaml") as f:
            self._state_ranges = TensorDict(yaml.safe_load(f), device=self.device)

        self._obs_norm_ranges = torch.stack(
            [self._state_ranges[k] for k in self.cfg.WConfig.crop_output + self.cfg.WConfig.weather_output]
        )

    def reset(self, start_dates: np.ndarray) -> tuple[torch.Tensor, dict]:
        """Reset the environment."""
        assert len(start_dates) == self.num_envs, f"Number of dates must be equal to {self.num_envs}"
        self.start_dates = start_dates
        self.model.reset()
        self.inputdataprovider.reset(start_dates)
        self._drv = self.inputdataprovider(self.curr_doy)
        return self._get_obs(), {}

    def _reset_idx(self, inds: torch.Tensor) -> None:
        self.model.reset(inds)
        self.start_dates = self._build_dates(
            self.num_envs, self.start_month, self.start_day, self.year_range[0], self.year_range[1]
        )
        self.curr_doy[inds] = 0.0
        self.curr_ep_step[inds] = 0.0
        self.np_curr_doy[inds.cpu().numpy()] = 0.0

        self.inputdataprovider.reset(self.start_dates, inds)
        self._drv = self.inputdataprovider(self.curr_doy)

        # Reset the indices in the action queue
        for i in range(self.lag_time):
            self.action_queue[i][inds] = 0.0

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step through the environment

        Args:
            action: Shape of (num_envs, num_actions)

        """
        # Push and pop action from queue
        self.action_queue.append(action)
        action = self.action_queue.popleft()

        if isinstance(self.single_action_space, gym.spaces.Discrete):
            action = self._decode_discrete_action(action, self._nvec)
        elif isinstance(self.single_action_space, gym.spaces.Box):
            action = torch.sigmoid(action)

        self.model.apply_action(
            action[:, 0] * self.fert_amount,
            action[:, 1] * self.fert_amount,
            action[:, 2] * self.fert_amount,
            action[:, 3] * self.irrig_amount,
        )

        self._run_model(self.action_interval)

        self.curr_ep_step += self.action_interval

        term, trunc = self._get_dones()

        reset_inds = term | trunc
        if reset_inds.any():
            self._reset_idx(reset_inds)

        self.obs_buf = self._get_obs()
        self.reward_buf = self._get_reward()

        return self.obs_buf, self.reward_buf, term, trunc, {}

    def _run_model(self, num_days: int) -> None:

        for i in range(num_days):
            self._drv = self.inputdataprovider(self.curr_doy)
            dates = self.start_dates + self.np_curr_doy

            self.model.calc_rates(dates, self._drv)
            self.model.integrate(dates, 1.0)
            self.curr_doy = self.curr_doy + 1
            self.np_curr_doy = self.np_curr_doy + 1

    def _get_obs(self) -> torch.Tensor:
        crop_output = self.model.get_output(va=self.crop_output)
        weather_output = torch.stack([getattr(self._drv, k) for k in self.weather_output], dim=-1)
        obs = torch.cat((crop_output, weather_output), dim=1).to(torch.float32)
        if self.cfg.EnvConfig.normalize_obs:
            return self._normalize_obs(obs)
        return obs

    def _get_reward(self) -> torch.Tensor:
        return self.model.get_output(va=["WSO"]).squeeze() / 1000

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        return False, self.curr_ep_step >= self.max_ep_len

    def _normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Normalize the observation
        """

        obs = (obs - self._obs_norm_ranges[:, 0]) / (self._obs_norm_ranges[:, 1] - self._obs_norm_ranges[:, 0] + 1e-12)

        return obs

    def _unnormalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Normalize the observation
        """
        obs = obs * (self._obs_norm_ranges[:, 1] - self._obs_norm_ranges[:, 0] + 1e-12) + self._obs_norm_ranges[:, 0]

        return obs

    def _build_dates(self, num_envs: int, month: int, day: int, start_year, end_year) -> np.ndarray:
        """
        Build N datetime64[D] dates with the same month/day, with years chosen
        randomly (with replacement) from the given range.

        Args:
            month (int): Month (1-12)
            day (int): Day of month
            start_year (int): First year (inclusive)
            end_year (int): Last year (inclusive)
            n (int): Number of dates to return
            seed (int, optional): Seed for reproducibility

        Returns:
            np.ndarray: Array of length n, dtype datetime64[D] (NaT for invalid dates)
        """
        step = 1 if end_year >= start_year else -1
        years = np.arange(start_year, end_year + step, step)

        chosen_years = np.random.choice(years, size=num_envs, replace=True)

        date_strs = [f"{y:04d}-{month:02d}-{day:02d}" for y in chosen_years]
        dates = np.array(date_strs, dtype="datetime64[D]")
        return dates

    def _decode_discrete_action(self, action_idx, nvec) -> torch.Tensor:
        """
        action_idx: action tensor of shape (num_envs,)
        nvec: LongTensor of shape (num_slots,)
        returns: multidiscrete action of shape (num_envs, nvec)
        """
        cumsum = torch.cumsum(nvec, dim=0)
        offsets = cumsum - nvec

        slot = torch.searchsorted(cumsum, action_idx, right=True)
        value = action_idx - offsets[slot]
        actions = torch.zeros(self.num_envs, nvec.shape[0], dtype=action_idx.dtype, device=action_idx.device)

        if slot.ndim == 1:
            slot = slot.unsqueeze(1)
        if value.ndim == 1:
            value = value.unsqueeze(1)

        return actions.scatter_(1, slot, value)

    def true_action(self, action) -> torch.Tensor:
        if isinstance(self.single_action_space, gym.spaces.Discrete):
            action = self._decode_discrete_action(action, self._nvec)
        elif isinstance(self.single_action_space, gym.spaces.Box):
            action = torch.sigmoid(action)

        return torch.stack(
            [
                action[:, 0] * self.fert_amount,
                action[:, 1] * self.fert_amount,
                action[:, 2] * self.fert_amount,
                action[:, 3] * self.irrig_amount,
            ],
            dim=-1,
        )
