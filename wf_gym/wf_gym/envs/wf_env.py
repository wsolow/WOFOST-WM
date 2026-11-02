import hashlib
import json
import os
import tempfile
from collections import deque
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from wf_engine.inputs.nasapower import TensorNASAPowerWeatherDataProvider
from wf_engine.models.states_rates import VariableKiosk
from wf_engine.util import get_models

_BASELINE_CACHE_VERSION = 1
_BASELINE_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "baseline_yield"


def _canonicalize(value):
    if torch.is_tensor(value):
        return {
            "type": "torch.Tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
    if isinstance(value, np.ndarray):
        return {
            "type": "numpy.ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.tolist(),
        }
    if isinstance(value, dict):
        return {str(key): _canonicalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if all(hasattr(value, name) for name in ("x_list", "y_list", "slopes")):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "x_list": _canonicalize(value.x_list),
            "y_list": _canonicalize(value.y_list),
            "slopes": _canonicalize(value.slopes),
        }
    if hasattr(value, "__dict__"):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "attributes": _canonicalize(vars(value)),
        }
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}", "value": repr(value)}


def _model_cache_metadata(model):
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameters": {
            str(key): _canonicalize(value)
            for key, value in sorted(model.get_params().items(), key=lambda item: str(item[0]))
        },
        "submodels": [_model_cache_metadata(submodel) for submodel in model.get_sub_models()],
    }


def _metadata_hash(metadata: dict) -> str:
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class WofostEnv:
    def __init__(self, cfg: DictConfig) -> None:
        """Initialize the WofostEnv"""

        self.cfg = cfg
        self.num_envs = cfg.EnvConfig.num_envs
        self.device = cfg.EnvConfig.device
        torch.manual_seed(cfg.EnvConfig.seed)
        np.random.seed(cfg.EnvConfig.seed)

        # Set up model
        self._setup_model()
        self._setup_forecast_model()

        # Set up weather
        self.inputdataprovider = TensorNASAPowerWeatherDataProvider(
            self.num_envs, self.cfg.WConfig.latitude, self.cfg.WConfig.longitude, device=self.device
        )

        # Set up cfg
        self.max_ep_len = cfg.EnvConfig.num_days
        self.weather_input = cfg.WConfig.weather_input
        self.weather_output = cfg.WConfig.weather_output
        self.crop_output = cfg.WConfig.crop_output
        self.fert_amount = cfg.EnvConfig.fert_amount
        self.irrig_amount = cfg.EnvConfig.irrig_amount
        self.action_interval = cfg.EnvConfig.action_interval
        self.start_day = cfg.WConfig.start_day
        self.start_month = cfg.WConfig.start_month
        self.year_range = cfg.WConfig.year_range
        self.latitude = cfg.WConfig.latitude
        self.longitude = cfg.WConfig.longitude
        self.lag_time = cfg.EnvConfig.lag_time
        self.past_weather = cfg.EnvConfig.past_weather
        self.weather_forecast = cfg.EnvConfig.future_weather
        self.weather_forecast_len = cfg.EnvConfig.future_weather_len
        self.weather_forecast_noise = cfg.EnvConfig.future_weather_noise
        self.forecast_model_obs = cfg.EnvConfig.forecast_model_obs
        self.forecast_model_len = cfg.EnvConfig.forecast_model_len
        self.forecast_model_output = cfg.FConfig.output_vars
        self.forecast_input_vars = cfg.FConfig.input_vars
        self.reward_model = cfg.EnvConfig.reward_model
        self.rollout = cfg.EnvConfig.rollout
        self.rollout_type = cfg.EnvConfig.rollout_type
        self.rollout_k = cfg.EnvConfig.rollout_k
        self.rollout_scale = cfg.EnvConfig.rollout_scale

        self._get_baseline_yield()

        self.curr_ep_step = torch.zeros(self.num_envs, device=self.device)
        self.curr_doy = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.np_curr_doy = np.zeros(self.num_envs, dtype=np.int32)
        self._curr_yield = torch.zeros(size=(self.num_envs,), device=self.device)
        self._weather_out = None
        self._rollout_advantage = torch.zeros(self.num_envs, device=self.device)

        self._configure_spaces()

        # Add the actions to the queue
        self.action_queue = deque()
        for _ in range(self.lag_time):
            self.action_queue.append(torch.zeros(size=self.action_space.shape, device=self.device))

        # Initialize the environment
        self._resets = torch.zeros((self.num_envs,), device=self.device)
        self._reset_idx(torch.ones((self.num_envs,), device=self.device, dtype=torch.bool))

        # Normalization
        self._setup_normalization()

    def reset(self, year_range: tuple[int]) -> tuple[torch.Tensor, dict]:
        """Reset the environment."""
        self.start_dates = self._build_dates_deterministic(year_range[0], year_range[1])
        assert len(self.start_dates) == self.num_envs, f"Number of dates must be equal to {self.num_envs}"
        self.curr_doy = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.curr_ep_step = torch.zeros(self.num_envs, device=self.device)
        self.np_curr_doy = np.zeros(self.num_envs, dtype=np.int32)
        self._curr_yield = torch.zeros(self.num_envs, device=self.device)
        self._rollout_advantage = torch.zeros(self.num_envs, device=self.device)
        self.model.reset()
        self.forecast_model.reset()
        self.inputdataprovider.reset(self.start_dates, torch.arange(self.num_envs, device=self.device))
        self._drv = self.inputdataprovider(self.curr_doy)
        for i in range(self.lag_time):
            self.action_queue[i] = torch.zeros(self.num_envs, device=self.device)
        return self._get_obs(), {}

    def _reset_idx(self, inds: torch.Tensor) -> None:
        self.model.reset(inds)
        self.forecast_model.reset(inds)

        self.start_dates = self._build_dates(
            self.num_envs, self.start_month, self.start_day, self.year_range[0], self.year_range[1]
        )
        self.curr_doy[inds] = 0.0
        self.curr_ep_step[inds] = 0.0
        self.np_curr_doy[inds.cpu().numpy()] = 0.0
        self._curr_yield[inds] = 0.0

        self.inputdataprovider.reset(self.start_dates, inds)
        self._drv = self.inputdataprovider(self.curr_doy)

        # Reset the indices in the action queue
        for i in range(self.lag_time):
            self.action_queue[i][inds] = 0.0

        self._resets[inds] = self._resets[inds] + 1

    def step(
        self, action: torch.Tensor, auto_reset: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step through the environment

        Args:
            action: Shape of (num_envs, num_actions)
            auto_reset: If the environment should automatically call the reset function

        """
        # Push and pop action from queue
        self.action_queue.append(action)
        action = self.action_queue.popleft()
        if isinstance(self.single_action_space, gym.spaces.Discrete):
            action = self._decode_discrete_action(action, self._nvec)
        elif isinstance(self.single_action_space, gym.spaces.Box):
            action = torch.sigmoid(action)
        print(self.rollout)
        if self.rollout:
            print("rolling out...")
            self._rollout_advantage = self._rollout_model(action)
            print(self._rollout_advantage)
        # Save current yield
        self._curr_yield = self.model.get_output(va=["WSO"]).squeeze(-1)

        # Apply action and run model
        self._apply_action(action)
        self._run_model(self.action_interval)

        self.curr_ep_step += self.action_interval

        term, trunc = self._get_dones()

        reset_inds = term | trunc
        if reset_inds.any() and auto_reset:
            self._reset_idx(reset_inds)

        self.obs_buf = self._get_obs()
        self.reward_buf = self._get_reward(action)

        return self.obs_buf, self.reward_buf, term, trunc, {}

    def _apply_action(self, action: torch.Tensor, include_forecast: bool = True) -> None:
        amounts = (
            action[:, 0] * self.fert_amount,
            action[:, 1] * self.fert_amount,
            action[:, 2] * self.fert_amount,
            action[:, 3] * self.irrig_amount,
        )
        self.model.apply_action(*amounts)
        if include_forecast and self.forecast_model is not None:
            self.forecast_model.apply_action(*amounts)

    def _run_model(self, num_days: int, run_forecast: bool = True) -> None:
        self._weather_out = torch.empty(num_days, self.num_envs, len(self.weather_output), device=self.device)

        for i in range(num_days):
            # Get the daily weather
            self._drv = self.inputdataprovider(self.curr_doy)
            self._weather_out[i] = torch.stack([getattr(self._drv, k) for k in self.weather_output], dim=-1)
            dates = self.start_dates + self.np_curr_doy
            # Run the model and the forecasting model on the true data
            self.model.calc_rates(dates, self._drv)
            self.model.integrate(dates, 1.0)
            if run_forecast and self.forecast_model_obs:
                forecast_vars = self.model.get_output(self.forecast_input_vars)

                forecast_input = TensorDict(
                    {self.forecast_input_vars[i]: forecast_vars[:, i] for i in range(len(self.forecast_input_vars))}
                )
                self.forecast_model.calc_rates(dates, self._drv, forecast_input)
                self.forecast_model.integrate(dates, forecast_input, 1.0)

            self.curr_doy = self.curr_doy + 1
            self.np_curr_doy = self.np_curr_doy + 1

    @staticmethod
    def _clone_state(value):
        if torch.is_tensor(value):
            return value.detach().clone()
        if isinstance(value, dict):
            return {key: WofostEnv._clone_state(item) for key, item in value.items()}
        if isinstance(value, list):
            return [WofostEnv._clone_state(item) for item in value]
        if isinstance(value, tuple):
            return tuple(WofostEnv._clone_state(item) for item in value)
        if isinstance(value, np.ndarray):
            return value.copy()
        return deepcopy(value)

    def _snapshot_model(self, model):
        return {
            "state_rates": self._clone_state(model.get_state_rates()),
            "submodels": [self._snapshot_model(submodel) for submodel in model.get_sub_models()],
        }

    def _restore_model(self, model, snapshot) -> None:
        model.set_state_rates(self._clone_state(snapshot["state_rates"]))
        for submodel, sub_snapshot in zip(model.get_sub_models(), snapshot["submodels"]):
            self._restore_model(submodel, sub_snapshot)

    def _snapshot_state(self) -> dict:
        return {
            "model": self._snapshot_model(self.model),
            "forecast_model": self._snapshot_model(self.forecast_model) if self.forecast_model is not None else None,
            "curr_ep_step": self.curr_ep_step.detach().clone(),
            "curr_doy": self.curr_doy.detach().clone(),
            "np_curr_doy": self.np_curr_doy.copy(),
            "curr_yield": self._curr_yield.detach().clone(),
            "weather_out": self._clone_state(self._weather_out),
            "drv": self._clone_state(self._drv),
        }

    def _restore_state(self, snapshot: dict) -> None:
        self._restore_model(self.model, snapshot["model"])
        if self.forecast_model is not None and snapshot["forecast_model"] is not None:
            self._restore_model(self.forecast_model, snapshot["forecast_model"])
        self.curr_ep_step = snapshot["curr_ep_step"].clone()
        self.curr_doy = snapshot["curr_doy"].clone()
        self.np_curr_doy = snapshot["np_curr_doy"].copy()
        self._curr_yield = snapshot["curr_yield"].clone()
        self._weather_out = self._clone_state(snapshot["weather_out"])
        self._drv = self._clone_state(snapshot["drv"])

    def _sample_random_action(self) -> torch.Tensor:
        if isinstance(self.single_action_space, gym.spaces.Discrete):
            action = torch.randint(
                int(self._nvec.sum().item()),
                (self.num_envs,),
                device=self.device,
                dtype=torch.long,
            )
            return self._decode_discrete_action(action, self._nvec)
        if isinstance(self.single_action_space, gym.spaces.MultiDiscrete):
            return torch.stack(
                [torch.randint(int(n), (self.num_envs,), device=self.device, dtype=torch.long) for n in self._nvec],
                dim=1,
            )
        if isinstance(self.single_action_space, gym.spaces.Box):
            return torch.rand((self.num_envs, self._nvec.numel()), device=self.device)
        raise NotImplementedError(f"Unsupported action space: {self.single_action_space}")

    def _simulate_to_end(self, action: torch.Tensor) -> torch.Tensor:
        self._apply_action(action, include_forecast=False)
        self._run_model(self.action_interval, run_forecast=False)
        self.curr_ep_step += self.action_interval
        remaining_days = max(int(self.max_ep_len - self.curr_ep_step.max().item()), 0)
        if remaining_days:
            self._run_model(remaining_days, run_forecast=False)
        return self.model.get_output(va=["WSO"]).squeeze(-1).detach().clone()

    def _rollout_model(self, current_action: torch.Tensor) -> torch.Tensor:
        if self.rollout_type != "random":
            raise NotImplementedError(f"Unsupported rollout type: {self.rollout_type}")

        snapshot = self._snapshot_state()
        try:
            current_yield = self._simulate_to_end(current_action)
            random_yields = []
            for _ in range(self.rollout_k):
                self._restore_state(snapshot)
                random_yields.append(self._simulate_to_end(self._sample_random_action()))
            best_random_yield = torch.stack(random_yields).max(dim=0).values
            return (best_random_yield - current_yield).clamp(min=0.0)
        finally:
            self._restore_state(snapshot)

    def _get_obs(self) -> torch.Tensor:
        """Get the observations including the crop state, past weather, future weather,
        and forecasting model output."""

        # Get the crop output
        crop_output = self.model.get_output(va=self.crop_output)

        # Get the previous weather
        if self._weather_out is None:
            weather_output = torch.stack([getattr(self._drv, k) for k in self.weather_output], dim=-1)
        else:
            if self.past_weather is None or self.past_weather == "None":
                weather_output = self._weather_out[-1]
            elif self.past_weather == "avg":
                weather_output = self._weather_out.mean(dim=0)
            elif self.past_weather == "all":
                weather_output = self._weather_out.reshape(self.num_envs, -1)

        # Get the future weather
        future_weather_out = None
        if not self.weather_forecast in [None, "None"]:
            future_weather_out = torch.empty(
                self.weather_forecast_len, self.num_envs, len(self.weather_output), device=self.device
            )
            future_doy = self.curr_doy + 1

            for i in range(self.weather_forecast_len):
                drv = self.inputdataprovider(future_doy)
                future_weather_out[i] = torch.stack([getattr(drv, k) for k in self.weather_output], dim=-1)
                future_doy = future_doy + 1
            future_weather_out = future_weather_out + (
                self.weather_forecast_noise
                * torch.normal(
                    mean=torch.zeros_like(future_weather_out),
                    std=torch.arange(0, 1, 1 / self.weather_forecast_len, device=self.device).view(-1, 1, 1)
                    * torch.abs(future_weather_out),
                )
            )

        # Get the forecasting model forecast
        forecast_out = None
        forecast_vars = self.model.get_output(va=self.forecast_input_vars)
        forecast_input = TensorDict(
            {self.forecast_input_vars[i]: forecast_vars[:, i] for i in range(len(self.forecast_input_vars))}
        )
        if not self.forecast_model_obs in [None, "None"]:
            curr_state = self.forecast_model.get_state_rates()
            future_doy = self.curr_doy + 1
            np_curr_doy = self.np_curr_doy + 1
            forecast_out = torch.empty(
                size=(self.forecast_model_len, self.num_envs, len(self.forecast_model_output)), device=self.device
            )
            for i in range(self.forecast_model_len):
                drv = self.inputdataprovider(future_doy)
                dates = self.start_dates + self.np_curr_doy

                self.forecast_model.calc_rates(dates, drv, forecast_input)
                self.forecast_model.integrate(dates, forecast_input, 1.0)
                future_doy = future_doy + 1
                np_curr_doy = np_curr_doy + 1

                forecast_out[i] = self.forecast_model.get_output(self.forecast_model_output)
            self.forecast_model.set_state_rates(curr_state)

        obs = torch.cat((crop_output, weather_output), dim=1).to(torch.float32)
        if future_weather_out is not None:
            if self.weather_forecast == "avg":
                future_weather_out = future_weather_out.mean(dim=0)
            elif self.weather_forecast == "all":
                future_weather_out = future_weather_out.reshape(self.num_envs, -1)
            obs = torch.cat((obs, future_weather_out), dim=1).to(torch.float32)
        if forecast_out is not None:
            if self.forecast_model_obs == "avg":
                forecast_out = forecast_out.mean(dim=0)
            elif self.forecast_model_obs == "all":
                forecast_out = forecast_out.reshape(self.num_envs, -1)
            obs = torch.cat((obs, forecast_out), dim=1).to(torch.float32)

        if self.cfg.EnvConfig.normalize_obs:
            return self._normalize_obs(obs)

        return obs

    def _get_reward(self, action: torch.Tensor) -> torch.Tensor:

        if self.reward_model == "unlimited":
            return (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield).clamp(min=0.0) / 1000
        if self.reward_model == "diff":
            return (
                (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield).clamp(min=0.0) - self._drv.WSODIFF
            ) / 1000
        if self.reward_model in ("diffcost", "diffcost_rollout"):
            max_val = 4
            cirricula = torch.floor_divide(self._resets, 5).clamp(max=max_val)
            alpha = 100  # * (cirricula / max_val)
            beta = 5  # * (cirricula / max_val)
            reward = (
                (
                    (1 * (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield)).clamp(min=0.0)
                    - self._drv.WSODIFF
                )
                - alpha * action[:, 0:3].sum(dim=1)
                - beta * action[:, -1:].sum(dim=1)
            ) / 100
            if self.reward_model == "diffcost_rollout":
                reward = reward + self.rollout_scale * self._rollout_advantage / 100
            return reward
        return torch.zeros((self.num_envs,), device=self.device)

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

    def _build_dates_deterministic(self, start_year: int, end_year: int) -> np.ndarray:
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

        chosen_years = np.arange(start_year, end_year + 1)

        date_strs = [f"{y:04d}-{self.start_month:02d}-{self.start_day:02d}" for y in chosen_years]
        dates = np.array(date_strs, dtype="datetime64[D]")
        return dates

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

    def _configure_spaces(self) -> None:
        """Configure the shapes of the gym spaces for the environment."""
        crop_len = len(self.crop_output)
        daily_weather_len = (
            len(self.weather_output) * self.action_interval if self.past_weather == "all" else len(self.weather_output)
        )
        forecast_weather_len = (
            len(self.weather_output) * self.weather_forecast_len
            if self.weather_forecast == "all"
            else (len(self.weather_output) if self.weather_forecast == "avg" else 0)
        )

        forecast_model_obs_len = (
            len(self.forecast_model_output) * self.forecast_model_len
            if self.forecast_model_obs == "all"
            else (len(self.forecast_model_output) if self.forecast_model_obs == "avg" else 0)
        )
        self.single_observation_space = gym.spaces.Box(
            low=-float("inf"),
            high=float("inf"),
            shape=((crop_len + daily_weather_len + forecast_weather_len + forecast_model_obs_len),),
        )

        # Configure the action space for RL learning
        if self.cfg.EnvConfig.action_space == "continuous":
            assert isinstance(self.cfg.EnvConfig.npkw_actions, int)
            self.single_action_space = gym.spaces.Box(shape=(len(self.cfg.EnvConfig.npkw_actions),))
        elif self.cfg.EnvConfig.action_space == "discrete":
            self.single_action_space = gym.spaces.Discrete(np.sum(self.cfg.EnvConfig.npkw_actions))
        elif self.cfg.EnvConfig.action_space == "multidiscrete":
            self.single_action_space = gym.spaces.MultiDiscrete(self.cfg.EnvConfig.npkw_actions)

        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self._nvec = torch.as_tensor(self.cfg.EnvConfig.npkw_actions, device=self.device)

    def _setup_normalization(self) -> None:
        with open(f"{Path(__file__).parent.parent}/config/state_ranges.yaml") as f:
            self._state_ranges = TensorDict(yaml.safe_load(f), device=self.device)

        self._obs_norm_ranges = torch.stack(
            [
                self._state_ranges[k]
                for k in self.cfg.WConfig.crop_output
                + (
                    list(self.cfg.WConfig.weather_output) * self.action_interval
                    if self.past_weather == "all"
                    else self.cfg.WConfig.weather_output
                )
                + (
                    list(self.cfg.WConfig.weather_output) * self.weather_forecast_len
                    if self.weather_forecast == "all"
                    else (self.cfg.WConfig.weather_output if self.weather_forecast == "avg" else [])
                )
                + (
                    list(self.cfg.FConfig.output_vars) * self.forecast_model_len
                    if self.forecast_model_obs == "all"
                    else (self.cfg.FConfig.output_vars if self.forecast_model_obs == "avg" else [])
                )
            ]
        )

    def _setup_model(self, fname: str = "model") -> None:
        """Set up the main model to run"""

        model_constr = get_models(f"{os.getcwd()}/wf_engine/wf_engine/models")[self.cfg.MConfig.model]
        self.kiosk = VariableKiosk()
        self.params = OmegaConf.to_container(self.cfg.MParams, resolve=True)
        self.model = model_constr(
            None,
            self.kiosk,
            self.params,
            self.device,
            num_models=self.num_envs,
        )

    def _setup_forecast_model(self, fname: str = "forecast_model") -> None:
        """Setup the forecast model to run"""

        model_constr = get_models(f"{os.getcwd()}/wf_engine/wf_engine/models")[self.cfg.FConfig.model]
        self.forecast_params = OmegaConf.to_container(self.cfg.FParams, resolve=True)
        self.forecast_model = model_constr(
            self.kiosk,
            self.forecast_params,
            self.device,
            num_models=self.num_envs,
        )

    def _baseline_metadata(self) -> dict:
        return {
            "cache_version": _BASELINE_CACHE_VERSION,
            "weather_provider": f"{type(self.inputdataprovider).__module__}.{type(self.inputdataprovider).__qualname__}",
            "latitude": self.latitude,
            "longitude": self.longitude,
            "start_day": self.start_day,
            "start_month": self.start_month,
            "year_range": list(self.year_range),
            "max_ep_len": self.max_ep_len,
            "model": _model_cache_metadata(self.model),
        }

    def _baseline_cache_location(self) -> Path:
        return _BASELINE_CACHE_DIR / f"lat_{self.latitude:.6f}_lon_{self.longitude:.6f}"

    def _assign_baseline(self, wso: torch.Tensor, wso_diff: torch.Tensor) -> None:
        expected_shape = tuple(self.inputdataprovider.store.batch_size)
        if tuple(wso.shape) != expected_shape or tuple(wso_diff.shape) != expected_shape:
            raise ValueError(
                f"Baseline tensor shape mismatch: expected {expected_shape}, "
                f"got WSO={tuple(wso.shape)}, WSODIFF={tuple(wso_diff.shape)}"
            )
        self.inputdataprovider.store["WSO"] = wso.to(self.device)
        self.inputdataprovider.store["WSODIFF"] = wso_diff.to(self.device)

    def _load_baseline_cache(self, metadata: dict) -> tuple[torch.Tensor, torch.Tensor] | None:
        cache_dir = self._baseline_cache_location()
        if not cache_dir.is_dir():
            return None
        expected_hash = _metadata_hash(metadata)
        candidates = sorted(cache_dir.glob("*.pt"), key=lambda path: path.name != f"{expected_hash}.pt")
        for path in candidates:
            try:
                try:
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                except TypeError:
                    payload = torch.load(path, map_location="cpu")
                if payload.get("metadata") != metadata:
                    continue
                wso = payload["WSO"]
                wso_diff = payload["WSODIFF"]
                self._assign_baseline(wso, wso_diff)
                return wso, wso_diff
            except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError):
                continue
        return None

    def _save_baseline_cache(self, metadata: dict, wso: torch.Tensor, wso_diff: torch.Tensor) -> None:
        cache_dir = self._baseline_cache_location()
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{_metadata_hash(metadata)}.pt"
        payload = {
            "metadata": metadata,
            "WSO": wso.detach().cpu(),
            "WSODIFF": wso_diff.detach().cpu(),
        }
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".baseline-", suffix=".tmp", delete=False) as handle:
                temporary_path = Path(handle.name)
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _get_baseline_yield(self) -> None:
        """Load or compute the baseline yield (WSO) for the reward function."""

        step = 1 if self.year_range[1] >= self.year_range[0] else -1
        years = np.arange(self.year_range[0], self.year_range[1] + step, step)
        chosen_years = np.tile(years, int(np.ceil(self.num_envs / len(years))))[: self.num_envs]

        date_strs = [f"{y:04d}-{self.start_month:02d}-{self.start_day:02d}" for y in chosen_years]
        start_dates = np.array(date_strs, dtype="datetime64[D]")

        curr_doy = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        np_curr_doy = np.zeros(self.num_envs, dtype=np.int32)

        # Reset Model
        inds = torch.ones(size=(self.num_envs,), device=self.device, dtype=torch.bool)
        self.model.reset(inds)
        self.inputdataprovider.reset(start_dates, inds)
        metadata = self._baseline_metadata()
        if self._load_baseline_cache(metadata) is not None:
            self.model.reset(inds)
            return

        wso = torch.zeros(size=self.inputdataprovider.store.batch_size, device=self.device)

        # Generate all necessary WSO data and save to inputdataprovider
        for i in range(self.max_ep_len):
            # Get the daily weather
            drv = self.inputdataprovider(curr_doy)
            dates = start_dates + np_curr_doy
            # Run the model and the forecasting model on the true data
            self.model.calc_rates(dates, drv)
            self.model.integrate(dates, 1.0)
            wso_inds = (self.inputdataprovider._start_inds + curr_doy)[: len(years)]
            wso[wso_inds] = self.model.get_output(va=["WSO"])[: len(years)].squeeze()

            curr_doy = curr_doy + 1
            np_curr_doy = np_curr_doy + 1
        wso_diff = torch.diff(wso, prepend=torch.tensor([0], device=self.device), dim=0).clamp(min=0.0)
        self._assign_baseline(wso, wso_diff)
        self._save_baseline_cache(metadata, wso, wso_diff)

        self.model.reset(inds)
