import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig

from wf_gym.envs.base_env import BaseEnv


class WofostEnv(BaseEnv):
    def __init__(self, cfg: DictConfig) -> None:
        """Initialize the WofostEnv"""

        super().__init__(cfg)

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
