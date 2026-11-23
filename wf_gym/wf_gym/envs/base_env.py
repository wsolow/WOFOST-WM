import os
from abc import abstractmethod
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

from wf_gym.envs.util import (
    _BASELINE_CACHE_VERSION,
    _assign_baseline,
    _load_baseline_cache,
    _model_cache_metadata,
    _save_baseline_cache,
)


class BaseEnv:
    def __init__(self, cfg: DictConfig) -> None:
        """Initialize the WofostEnv"""

        self.cfg = cfg
        self.num_envs = cfg.EnvConfig.num_envs
        self.device = cfg.EnvConfig.device
        torch.manual_seed(cfg.EnvConfig.seed)
        np.random.seed(cfg.EnvConfig.seed)

        # Set up model
        self._setup_model()
        self._setup_forecast_models()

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
        # Optional per-day hook ``fn(day_in_step, dates, drv)`` called after the true model and
        # the forecasting models integrate on the real trajectory (not during rollouts).
        self.day_callback = None
        # (N, P, K, W) amounts applied at the start of the current step
        self._last_executed_amounts = None

        self._configure_spaces()
        if not hasattr(self, "ctrl_action_space"):
            self.ctrl_action_space = self.single_action_space

        # Add the actions to the queue
        self.action_queue = deque()
        for _ in range(self.lag_time):
            self.action_queue.append(self._zero_action())

        # Initialize the environment
        self.start_dates = None
        self._resets = torch.zeros((self.num_envs,), device=self.device)
        self._reset_idx(torch.ones((self.num_envs,), device=self.device, dtype=torch.bool))

        # Normalization
        self._setup_normalization()

    @abstractmethod
    def _get_obs(self) -> torch.Tensor:
        """Get the observations including the crop state, past weather, future weather,
        and forecasting model output."""
        raise NotImplementedError("The _get_obs method must be implemented in subclasses.")

    @abstractmethod
    def _get_reward(self, action: torch.Tensor) -> torch.Tensor:
        """Yield term from the current model state; cost term from ``action``, the
        action chosen this step (not the delayed one being executed)."""
        raise NotImplementedError("The _get_reward method must be implemented in subclasses.")

    @abstractmethod
    def _configure_spaces(self) -> None:
        """Configure the action and observation spaces for the environment."""
        raise NotImplementedError("The _configure_spaces method must be implemented in subclasses.")

    def _split_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Split a raw policy action into (control action, auxiliary action).

        The control action (N, P, K, W) is the part that is queued for ``lag_time``
        and applied to the crop model. The auxiliary action (e.g. a measurement
        decision) is consumed immediately through ``_post_step``.
        """
        return action, None

    def _post_step(self, aux_action: torch.Tensor | None) -> None:
        """Called after the model has been run, before the reward and any auto-reset."""
        return

    def _on_reset(self, inds: torch.Tensor) -> None:
        """Called after the envs in ``inds`` have been reset (model and weather)."""
        return

    def _step_info(self) -> dict:
        """Extra info returned by ``step``."""
        return {}

    def _extra_norm_ranges(self) -> torch.Tensor:
        """(M, 2) normalization ranges for observation entries appended after the
        forecast block (e.g. measurement flags)."""
        return torch.empty((0, 2), device=self.device)

    def reset(self, year_range: tuple[int] | None = None, years=None) -> tuple[torch.Tensor, dict]:
        """Reset the environment.

        Either ``year_range`` (inclusive, one env per year) or an explicit sequence of
        ``years`` (one per env, need not be contiguous) selects the season start dates.
        """
        if years is not None:
            self.start_dates = self._build_dates_from_years(years)
        else:
            self.start_dates = self._build_dates_deterministic(year_range[0], year_range[1])
        assert len(self.start_dates) == self.num_envs, f"Number of dates must be equal to {self.num_envs}"
        self.curr_doy = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.curr_ep_step = torch.zeros(self.num_envs, device=self.device)
        self.np_curr_doy = np.zeros(self.num_envs, dtype=np.int32)
        self._curr_yield = torch.zeros(self.num_envs, device=self.device)
        self._rollout_advantage = torch.zeros(self.num_envs, device=self.device)
        self.model.reset()
        for forecast_model in self.forecast_models.values():
            forecast_model.reset()
        self.inputdataprovider.reset(self.start_dates, torch.arange(self.num_envs, device=self.device))
        self._drv = self.inputdataprovider(self.curr_doy)
        self._fill_weather_out(torch.ones(self.num_envs, device=self.device, dtype=torch.bool))
        for i in range(self.lag_time):
            self.action_queue[i] = self._zero_action()
        self._on_reset(torch.ones((self.num_envs,), device=self.device, dtype=torch.bool))
        return self._get_obs(), {}

    def _fill_weather_out(self, inds: torch.Tensor) -> None:
        """Fill the past-weather buffer of the envs in ``inds`` (bool mask) with their
        start-day weather, so a new season's first observation never sees the previous
        season. Uses ``self._drv``, read right after the weather provider was reset.
        The buffer keeps its usual (action_interval, num_envs, vars) shape, which every
        ``past_weather`` mode expects.
        """
        start = torch.stack([getattr(self._drv, k) for k in self.weather_output], dim=-1)  # (E, V)
        if self._weather_out is None:
            self._weather_out = start.unsqueeze(0).repeat(self.action_interval, 1, 1)
            return
        # Out-of-place so buffers held elsewhere (e.g. snapshots) are never mutated
        mask = inds.to(torch.bool).view(1, -1, 1)
        self._weather_out = torch.where(mask, start.unsqueeze(0).to(self._weather_out.dtype), self._weather_out)

    def _zero_action(self) -> torch.Tensor:
        """A batched no-op control action in the raw (pre-decode) action format."""
        dtype = torch.float32 if isinstance(self.ctrl_action_space, gym.spaces.Box) else torch.long
        shape = gym.vector.utils.batch_space(self.ctrl_action_space, self.num_envs).shape
        return torch.zeros(size=shape, device=self.device, dtype=dtype)

    def _decode_action(self, action: torch.Tensor) -> torch.Tensor:
        """Map a raw control action to per-slot (N, P, K, W) levels."""
        if isinstance(self.ctrl_action_space, gym.spaces.Discrete):
            return self._decode_discrete_action(action, self._nvec)
        if isinstance(self.ctrl_action_space, gym.spaces.Box):
            return torch.sigmoid(action)
        return action

    def _reset_idx(self, inds: torch.Tensor) -> None:
        self.model.reset(inds)
        for forecast_model in self.forecast_models.values():
            forecast_model.reset(inds)

        # Only redraw start dates for the envs being reset
        np_inds = inds.cpu().numpy()
        new_dates = self._build_dates(
            int(np_inds.sum()), self.start_month, self.start_day, self.year_range[0], self.year_range[1]
        )
        if self.start_dates is None:
            self.start_dates = new_dates
        else:
            self.start_dates = self.start_dates.copy()
            self.start_dates[np_inds] = new_dates
        self.curr_doy[inds] = 0.0
        self.curr_ep_step[inds] = 0.0
        self.np_curr_doy[inds.cpu().numpy()] = 0.0
        self._curr_yield[inds] = 0.0

        self.inputdataprovider.reset(self.start_dates, inds)
        self._drv = self.inputdataprovider(self.curr_doy)
        self._fill_weather_out(inds)

        # Clear pending actions for the reset envs. Out-of-place so tensors held
        # elsewhere (e.g. the PPO transition buffer) are never mutated.
        for i in range(self.lag_time):
            q = self.action_queue[i]
            mask = inds.view(-1, *([1] * (q.ndim - 1)))
            self.action_queue[i] = q.masked_fill(mask, 0)

        self._resets[inds] = self._resets[inds] + 1

        self._on_reset(inds)

    def step(
        self, action: torch.Tensor, auto_reset: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step through the environment

        Args:
            action: Shape of (num_envs, num_actions)
            auto_reset: If the environment should automatically call the reset function

        """
        # Only the control part of the action is lagged
        ctrl_action, aux_action = self._split_action(action)

        # The action chosen now is charged now
        chosen = self._decode_action(ctrl_action)
        self.action_queue.append(ctrl_action.clone())
        executed = self._decode_action(self.action_queue.popleft())
        self._last_executed_amounts = torch.stack(self._action_amounts(executed), dim=-1)
        if self.rollout:
            self._rollout_advantage = self._rollout_model(executed)
        # Save current yield
        self._curr_yield = self.model.get_output(va=["WSO"]).squeeze(-1)

        # Apply action and run model
        self._apply_action(executed)
        self._run_model(self.action_interval)

        self.curr_ep_step += self.action_interval

        term, trunc = self._get_dones()

        # Auxiliary actions see the post-step, pre-reset state
        self._post_step(aux_action)

        # Reward before any reset so the final step sees the end-of-season state
        self.reward_buf = self._get_reward(chosen)

        reset_inds = term | trunc
        if reset_inds.any() and auto_reset:
            self._reset_idx(reset_inds)

        self.obs_buf = self._get_obs()

        return self.obs_buf, self.reward_buf, term, trunc, self._step_info()

    def _action_amounts(self, action: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Decoded (N, P, K, W) levels -> applied amounts."""
        return (
            action[:, 0] * self.fert_amount,
            action[:, 1] * self.fert_amount,
            action[:, 2] * self.fert_amount,
            action[:, 3] * self.irrig_amount,
        )

    def _apply_action(self, action: torch.Tensor, include_forecast: bool = True) -> None:
        amounts = self._action_amounts(action)
        self.model.apply_action(*amounts)
        if include_forecast:
            for forecast_model in self.forecast_models.values():
                forecast_model.apply_action(*amounts)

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
            if run_forecast:
                for name, forecast_model in self.forecast_models.items():
                    forecast_input = self._forecast_input(self.forecast_cfgs[name])
                    forecast_model.calc_rates(dates, self._drv, forecast_input)
                    forecast_model.integrate(dates, forecast_input, 1.0)
                # After the true and forecasting models have both integrated this day
                if self.day_callback is not None:
                    self.day_callback(i, dates, self._drv)

            self.curr_doy = self.curr_doy + 1
            self.np_curr_doy = self.np_curr_doy + 1

    @staticmethod
    def _clone_state(value):
        if torch.is_tensor(value):
            return value.detach().clone()
        if isinstance(value, dict):
            return {key: BaseEnv._clone_state(item) for key, item in value.items()}
        if isinstance(value, list):
            return [BaseEnv._clone_state(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BaseEnv._clone_state(item) for item in value)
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
            "forecast_models": {name: self._snapshot_model(m) for name, m in self.forecast_models.items()},
            "curr_ep_step": self.curr_ep_step.detach().clone(),
            "curr_doy": self.curr_doy.detach().clone(),
            "np_curr_doy": self.np_curr_doy.copy(),
            "curr_yield": self._curr_yield.detach().clone(),
            "weather_out": self._clone_state(self._weather_out),
            "drv": self._clone_state(self._drv),
        }

    def _restore_state(self, snapshot: dict) -> None:
        self._restore_model(self.model, snapshot["model"])
        for name, forecast_model in self.forecast_models.items():
            self._restore_model(forecast_model, snapshot["forecast_models"][name])
        self.curr_ep_step = snapshot["curr_ep_step"].clone()
        self.curr_doy = snapshot["curr_doy"].clone()
        self.np_curr_doy = snapshot["np_curr_doy"].copy()
        self._curr_yield = snapshot["curr_yield"].clone()
        self._weather_out = self._clone_state(snapshot["weather_out"])
        self._drv = self._clone_state(snapshot["drv"])

    def _sample_random_action(self) -> torch.Tensor:
        """Random decoded control action (N, P, K, W) levels."""
        if isinstance(self.ctrl_action_space, gym.spaces.Discrete):
            action = torch.randint(
                int(self._nvec.sum().item()),
                (self.num_envs,),
                device=self.device,
                dtype=torch.long,
            )
            return self._decode_discrete_action(action, self._nvec)
        if isinstance(self.ctrl_action_space, gym.spaces.MultiDiscrete):
            return torch.stack(
                [torch.randint(int(n), (self.num_envs,), device=self.device, dtype=torch.long) for n in self._nvec],
                dim=1,
            )
        if isinstance(self.ctrl_action_space, gym.spaces.Box):
            return torch.rand((self.num_envs, self._nvec.numel()), device=self.device)
        raise NotImplementedError(f"Unsupported action space: {self.ctrl_action_space}")

    def _simulate_to_end(self, action: torch.Tensor) -> torch.Tensor:
        self._apply_action(action, include_forecast=False)
        self._run_model(self.action_interval, run_forecast=False)
        self.curr_ep_step += self.action_interval
        remaining_days = max(int(self.max_ep_len - self.curr_ep_step.max().item()), 0)
        if remaining_days:
            self._run_model(remaining_days, run_forecast=False)
        return self.model.get_output(va=["WSO"]).squeeze(-1).detach().clone()

    def _rollout_model(self, current_action: torch.Tensor) -> torch.Tensor:
        print(f"Rolling out model: {self.curr_ep_step[0].item()}")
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

    def _forecast_input(self, fcfg: DictConfig) -> TensorDict:
        """Build the true-model inputs a forecasting model consumes."""
        forecast_vars = self.model.get_output(fcfg.input_vars)
        return TensorDict({k: forecast_vars[:, i] for i, k in enumerate(fcfg.input_vars)})

    def _rollout_forecast(self, forecast_model, fcfg: DictConfig) -> torch.Tensor:
        """Roll a forecasting model forward ``fcfg.len`` days and restore its state.

        Returns a tensor of shape (fcfg.len, num_envs, len(fcfg.output_vars)).
        """
        forecast_input = self._forecast_input(fcfg)
        curr_state = forecast_model.get_state_rates()
        future_doy = self.curr_doy + 1
        np_curr_doy = self.np_curr_doy + 1
        forecast_out = torch.empty(size=(fcfg.len, self.num_envs, len(fcfg.output_vars)), device=self.device)

        no_action = torch.zeros(self.num_envs, device=self.device)
        for i in range(fcfg.len):
            if i < len(self.action_queue):
                forecast_model.apply_action(*self._action_amounts(self._decode_action(self.action_queue[i])))
            else:
                forecast_model.apply_action(no_action, no_action, no_action, no_action)
            drv = self.inputdataprovider(future_doy)
            dates = self.start_dates + np_curr_doy

            forecast_model.calc_rates(dates, drv, forecast_input)
            forecast_model.integrate(dates, forecast_input, 1.0)
            future_doy = future_doy + 1
            np_curr_doy = np_curr_doy + 1

            forecast_out[i] = forecast_model.get_output(fcfg.output_vars)
        forecast_model.set_state_rates(curr_state)
        return forecast_out

    def _forecast_obs_keys(self) -> list[str]:
        """Forecasting model output variable names in observation order."""
        keys = []
        for fcfg in self.forecast_cfgs.values():
            keys += list(fcfg.output_vars) * fcfg.len if fcfg.obs == "all" else list(fcfg.output_vars)
        return keys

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
                # (days, envs, vars) -> (envs, days * vars); permute keeps each env's own values
                weather_output = self._weather_out.permute(1, 0, 2).reshape(self.num_envs, -1)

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

        # Get the forecasting model forecasts, one block per model in FConfig order
        forecast_outs = []
        for name, forecast_model in self.forecast_models.items():
            fcfg = self.forecast_cfgs[name]
            forecast_out = self._rollout_forecast(forecast_model, fcfg)
            if fcfg.obs == "avg":
                forecast_out = forecast_out.mean(dim=0)
            elif fcfg.obs == "all":
                forecast_out = forecast_out.permute(1, 0, 2).reshape(self.num_envs, -1)
            forecast_outs.append(forecast_out)

        obs = torch.cat((crop_output, weather_output), dim=1).to(torch.float32)
        if future_weather_out is not None:
            if self.weather_forecast == "avg":
                future_weather_out = future_weather_out.mean(dim=0)
            elif self.weather_forecast == "all":
                future_weather_out = future_weather_out.permute(1, 0, 2).reshape(self.num_envs, -1)
            obs = torch.cat((obs, future_weather_out), dim=1).to(torch.float32)
        if forecast_outs:
            obs = torch.cat((obs, *forecast_outs), dim=1).to(torch.float32)

        if self.cfg.EnvConfig.normalize_obs:
            return self._normalize_obs(obs)

        return obs

    def _get_reward(self, action: torch.Tensor) -> torch.Tensor:
        """Yield term from the current model state; cost term from ``action``, the
        action chosen this step (not the delayed one being executed)."""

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

    def _build_dates_from_years(self, years) -> np.ndarray:
        """One datetime64[D] start date per year, at the configured start month/day."""
        date_strs = [f"{int(y):04d}-{self.start_month:02d}-{self.start_day:02d}" for y in years]
        return np.array(date_strs, dtype="datetime64[D]")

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
        action, _ = self._split_action(action)
        if isinstance(self.ctrl_action_space, gym.spaces.Discrete):
            action = self._decode_discrete_action(action, self._nvec)
        elif isinstance(self.ctrl_action_space, gym.spaces.Box):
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
        forecast_model_obs_len = len(self._forecast_obs_keys())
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
                + self._forecast_obs_keys()
            ]
        )
        self._obs_norm_ranges = torch.cat(
            (self._obs_norm_ranges, self._extra_norm_ranges().to(self._obs_norm_ranges)), dim=0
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

    def _setup_forecast_models(self) -> None:
        """Set up one forecasting model per FConfig entry (zero or more)."""

        models = get_models(f"{os.getcwd()}/wf_engine/wf_engine/models")
        self.forecast_cfgs = dict(self.cfg.FConfig)
        self.forecast_models = {}
        for name, fcfg in self.forecast_cfgs.items():
            if fcfg.obs not in ("all", "avg"):
                raise ValueError(f"FConfig.{name}.obs must be 'all' or 'avg', got {fcfg.obs!r}")
            if fcfg.len is None or fcfg.len < 1:
                raise ValueError(f"FConfig.{name}.len must be a positive int, got {fcfg.len!r}")
            if name not in self.cfg.FParams:
                raise ValueError(f"FConfig.{name} has no matching FParams.{name}")
            params = OmegaConf.to_container(self.cfg.FParams[name], resolve=True)
            self.forecast_models[name] = models[fcfg.model](
                self.kiosk,
                params,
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
        if (
            _load_baseline_cache(metadata, self.inputdataprovider, self.latitude, self.longitude, self.device)
            is not None
        ):
            print("[INFO][WofostEnv] baseline yield found, loading...")
            self.model.reset(inds)
            return

        print("[INFO][WofostEnv] No baseline yield found, computing...")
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
        _assign_baseline(wso, wso_diff, self.inputdataprovider, self.device)
        _save_baseline_cache(metadata, wso, wso_diff, self.latitude, self.longitude)

        self.model.reset(inds)
