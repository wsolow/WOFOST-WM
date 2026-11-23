import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from wf_gym.envs.base_env import BaseEnv

# Measurement levels in the measure part of the action
NO_MEASURE = 0
EXACT_MEASURE = 1
NOISY_MEASURE = 2


class SampleWofostEnv(BaseEnv):
    """Measure-or-not WOFOST environment (after CropGym "To Measure or Not").

    The crop variables in ``MeasureConfig.measure_vars`` are hidden unless the agent
    pays to measure them. Measuring takes effect immediately: a measurement chosen at
    step t reveals the post-step state in the observation returned by step t. Only
    the fertilization/irrigation part of the action goes through the ``lag_time``
    queue.

    Action layouts:
        joint:     [ctrl..., m_1, ..., m_K]  (MultiDiscrete). ctrl is one index for
                   ``action_space: discrete`` or the four NPKW levels for
                   ``multidiscrete``. Each m_k is in {0: none, 1: exact, 2: noisy}.
        exclusive: Discrete(sum(npkw) + K * (levels - 1)). Indices below sum(npkw)
                   are fert/irrig actions; above that, one index per (var, level).
    With ``measure_all`` the K measure slots collapse into one that applies to all vars.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Initialize the SampleWofostEnv"""

        self._setup_measure(cfg)

        super().__init__(cfg)

    def _setup_measure(self, cfg: DictConfig) -> None:
        mcfg = cfg.MeasureConfig
        self.mcfg = mcfg
        num_envs = cfg.EnvConfig.num_envs
        device = cfg.EnvConfig.device

        crop_output = list(cfg.WConfig.crop_output)
        self.measure_vars = list(mcfg.measure_vars)
        if not self.measure_vars:
            raise ValueError("MeasureConfig.measure_vars must name at least one variable")
        missing = [v for v in self.measure_vars if v not in crop_output]
        if missing:
            raise ValueError(f"MeasureConfig.measure_vars {missing} are not in WConfig.crop_output")
        if len(set(self.measure_vars)) != len(self.measure_vars):
            raise ValueError("MeasureConfig.measure_vars contains duplicates")
        if mcfg.action_mode not in ("joint", "exclusive"):
            raise ValueError(f"MeasureConfig.action_mode must be 'joint' or 'exclusive', got {mcfg.action_mode!r}")
        if mcfg.fill not in ("placeholder", "last"):
            raise ValueError(f"MeasureConfig.fill must be 'placeholder' or 'last', got {mcfg.fill!r}")
        if cfg.EnvConfig.action_space == "continuous":
            raise ValueError("SampleWofostEnv does not support a continuous action space")
        if mcfg.action_mode == "exclusive" and cfg.EnvConfig.action_space != "discrete":
            raise ValueError("MeasureConfig.action_mode 'exclusive' requires EnvConfig.action_space 'discrete'")

        def per_var(table, name: str, required: bool) -> torch.Tensor:
            table = OmegaConf.to_container(table, resolve=True) if table is not None else {}
            absent = [v for v in self.measure_vars if v not in table]
            if required and absent:
                raise ValueError(f"MeasureConfig.{name} is missing entries for {absent}")
            return torch.tensor([float(table.get(v, 0.0)) for v in self.measure_vars], device=device)

        self._measure_idx = torch.tensor([crop_output.index(v) for v in self.measure_vars], device=device)
        self._num_meas = len(self.measure_vars)
        self._meas_levels = 3 if mcfg.noisy else 2
        self._meas_slots = 1 if mcfg.measure_all else self._num_meas
        self._meas_costs = per_var(mcfg.costs, "costs", required=True)
        self._meas_noisy_costs = per_var(mcfg.noisy_costs, "noisy_costs", required=mcfg.noisy)
        self._meas_noise_std = per_var(mcfg.noise_std, "noise_std", required=mcfg.noisy)
        self._max_meas_age = float(np.ceil(cfg.EnvConfig.num_days / cfg.EnvConfig.action_interval))

        # Raw measured values, measured-this-step flag, has-ever-been-measured flag,
        self._meas_vals = torch.zeros((num_envs, self._num_meas), device=device)
        self._meas_flag = torch.zeros((num_envs, self._num_meas), device=device, dtype=torch.bool)
        self._meas_ever = torch.zeros((num_envs, self._num_meas), device=device, dtype=torch.bool)
        self._meas_age = torch.zeros((num_envs, self._num_meas), device=device)
        self._last_meas = torch.zeros((num_envs, self._num_meas), device=device, dtype=torch.long)
        self._meas_cost = torch.zeros((num_envs,), device=device)

    def _split_action(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a raw action into (ctrl action, per-var measure levels (N, K))."""
        action = action.to(self.device)
        n_ctrl_dims = 1 if isinstance(self.ctrl_action_space, gym.spaces.Discrete) else len(self._nvec)
        zero_meas = torch.zeros((self.num_envs, self._num_meas), device=self.device, dtype=torch.long)

        if self.mcfg.action_mode == "exclusive":
            flat = action.reshape(self.num_envs).long()
            n_ctrl = int(self._nvec.sum().item())
            is_meas = flat >= n_ctrl
            ctrl = torch.where(is_meas, torch.zeros_like(flat), flat).reshape(action.shape).to(action.dtype)
            j = (flat - n_ctrl).clamp(min=0)
            slot = j // (self._meas_levels - 1)
            level = j % (self._meas_levels - 1) + 1
            slot_meas = torch.zeros((self.num_envs, self._meas_slots), device=self.device, dtype=torch.long)
            slot_meas[is_meas, slot[is_meas]] = level[is_meas]
            return ctrl, self._expand_meas(slot_meas)

        if action.ndim == 1 or action.shape[-1] == n_ctrl_dims:
            return action, zero_meas
        ctrl = action[:, :n_ctrl_dims]
        slot_meas = action[:, n_ctrl_dims:].long()
        return ctrl, self._expand_meas(slot_meas)

    def _expand_meas(self, slot_meas: torch.Tensor) -> torch.Tensor:
        """Map measure slots (N, slots) to per-var levels (N, K)."""
        if self.mcfg.measure_all:
            return slot_meas[:, :1].expand(-1, self._num_meas).clone()
        return slot_meas

    def _post_step(self, meas: torch.Tensor | None) -> None:
        """Record measurements of the post-step state and their cost."""
        if meas is None:
            meas = torch.zeros((self.num_envs, self._num_meas), device=self.device, dtype=torch.long)
        self._last_meas = meas
        self._meas_cost = self._measure_cost(meas)
        self._update_measurements(meas)

    def _on_reset(self, inds: torch.Tensor) -> None:
        """Reset the measurement buffers of the envs in ``inds``."""
        inds = inds.to(torch.bool)
        self._meas_age[inds] = 0.0
        self._last_meas[inds] = NO_MEASURE
        if self.mcfg.reveal_on_reset:
            true_vals = self.model.get_output(va=self.measure_vars)
            self._meas_vals[inds] = true_vals[inds]
            self._meas_flag[inds] = True
            self._meas_ever[inds] = True
        else:
            self._meas_vals[inds] = 0.0
            self._meas_flag[inds] = False
            self._meas_ever[inds] = False

    def _step_info(self) -> dict:
        log = {"Measure/cost": self._meas_cost.mean()}
        for k, v in enumerate(self.measure_vars):
            log[f"Measure/rate_{v}"] = (self._last_meas[:, k] > 0).float().mean()
        return {"measure": self._last_meas, "measure_cost": self._meas_cost, "log": log}

    def _extra_norm_ranges(self) -> torch.Tensor:
        ranges = []
        if self.mcfg.obs_mask:
            ranges += [[0.0, 1.0]] * self._num_meas
        if self.mcfg.obs_age:
            ranges += [[0.0, self._max_meas_age]] * self._num_meas
        return torch.tensor(ranges, device=self.device).reshape(-1, 2)

    def _measure_cost(self, meas: torch.Tensor) -> torch.Tensor:
        """Per-env measurement cost in pre-scaling reward units."""
        cost = (meas == EXACT_MEASURE).float() * self._meas_costs + (meas == NOISY_MEASURE).float() * (
            self._meas_noisy_costs
        )
        return self.mcfg.cost_multiplier * cost.sum(dim=1)

    def _update_measurements(self, meas: torch.Tensor) -> None:
        true_vals = self.model.get_output(va=self.measure_vars)
        noisy = meas == NOISY_MEASURE
        noise = torch.randn_like(true_vals) * self._meas_noise_std
        new_vals = torch.where(noisy, true_vals + noise, true_vals)
        measured = meas > NO_MEASURE

        self._meas_vals = torch.where(measured, new_vals, self._meas_vals)
        self._meas_flag = measured
        self._meas_ever = self._meas_ever | measured
        self._meas_age = torch.where(measured, torch.zeros_like(self._meas_age), self._meas_age + 1)

    def _visible(self) -> torch.Tensor:
        """(N, K) mask of measure vars that show a value (others show mask_value)."""
        return self._meas_flag if self.mcfg.fill == "placeholder" else self._meas_ever

    def _get_obs(self) -> torch.Tensor:
        """Get the observations including the (partially observed) crop state, past
        weather, future weather, forecasting model output and measurement features."""

        # Get the crop output, with the measure vars replaced by their measured values
        crop_output = self.model.get_output(va=self.crop_output).clone()
        crop_output[:, self._measure_idx] = self._meas_vals.to(crop_output.dtype)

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

        # Get the forecasting model forecasts, one block per model in FConfig order.
        # Forecast models see the true state, so they may reveal measure vars.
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

        # Measurement features
        extras = []
        if self.mcfg.obs_mask:
            extras.append(self._meas_flag.to(torch.float32))
        if self.mcfg.obs_age:
            extras.append(self._meas_age.to(torch.float32))
        if extras:
            obs = torch.cat((obs, *extras), dim=1)

        if self.cfg.EnvConfig.normalize_obs:
            obs = self._normalize_obs(obs)

        # Mask unobserved vars after normalization so mask_value is in the policy's input space
        meas_cols = obs[:, self._measure_idx]
        obs[:, self._measure_idx] = torch.where(
            self._visible(), meas_cols, torch.full_like(meas_cols, self.mcfg.mask_value)
        )

        return obs

    def _get_reward(self, action: torch.Tensor) -> torch.Tensor:
        """Yield term from the current model state; cost term from ``action``, the
        control action chosen this step (not the delayed one being executed), minus
        the cost of this step's measurements."""

        if self.reward_model == "unlimited":
            reward = (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield).clamp(min=0.0) / 100.0
        elif self.reward_model == "diff":
            reward = (
                (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield).clamp(min=0.0) - self._drv.WSODIFF
            ) / 100.0
        elif self.reward_model in ("diffcost", "diffcost_rollout"):
            alpha = 100
            beta = 5
            reward = (
                (
                    (1 * (self.model.get_output(va=["WSO"]).squeeze() - self._curr_yield)).clamp(min=0.0)
                    - self._drv.WSODIFF
                )
                - alpha * action[:, 0:3].sum(dim=1)
                - beta * action[:, -1:].sum(dim=1)
            ) / 100.0
            if self.reward_model == "diffcost_rollout":
                reward = (reward + self.rollout_scale * self._rollout_advantage) / 100.0
        else:
            reward = torch.zeros((self.num_envs,), device=self.device)

        return reward - self._meas_cost / 100.0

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
        measure_obs_len = self._num_meas * (int(self.mcfg.obs_mask) + int(self.mcfg.obs_age))
        self.single_observation_space = gym.spaces.Box(
            low=-float("inf"),
            high=float("inf"),
            shape=((crop_len + daily_weather_len + forecast_weather_len + forecast_model_obs_len + measure_obs_len),),
        )

        npkw = list(self.cfg.EnvConfig.npkw_actions)
        n_ctrl = int(np.sum(npkw))
        if self.cfg.EnvConfig.action_space == "discrete":
            self.ctrl_action_space = gym.spaces.Discrete(n_ctrl)
            ctrl_nvec = [n_ctrl]
        elif self.cfg.EnvConfig.action_space == "multidiscrete":
            self.ctrl_action_space = gym.spaces.MultiDiscrete(npkw)
            ctrl_nvec = npkw
        else:
            raise ValueError(f"Unsupported action space: {self.cfg.EnvConfig.action_space}")

        if self.mcfg.action_mode == "joint":
            self.single_action_space = gym.spaces.MultiDiscrete(ctrl_nvec + [self._meas_levels] * self._meas_slots)
        else:
            self.single_action_space = gym.spaces.Discrete(n_ctrl + self._meas_slots * (self._meas_levels - 1))

        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self._nvec = torch.as_tensor(npkw, device=self.device)
