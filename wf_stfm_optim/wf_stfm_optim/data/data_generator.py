"""Daily recording of policy rollouts"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch


class DataRecorder:
    """Class to hook into day_callback that records true-model variables, drivers and executed actions.

    With ``forecast_name`` it also records what that STFM was fed (``stfm_inputs``, from the env's
    input provider) and, for a parametric input model, its features (``stfm_features``).
    """

    def __init__(
        self, base_env, crop_vars: Sequence[str], weather_vars: Sequence[str], forecast_name: str | None = None
    ):
        self.base = base_env
        self.crop_vars = list(crop_vars)
        self.weather_vars = list(weather_vars)
        self.forecast_name = forecast_name
        self.provider = base_env.stfm_input_providers[forecast_name] if forecast_name is not None else None
        if self.provider is not None:
            self.input_vars = list(base_env.forecast_cfgs[forecast_name].input_vars)
        base_env.model.get_output(va=self.crop_vars)  # fail fast on unknown names
        missing = [k for k in self.weather_vars if not hasattr(base_env._drv, k)]
        if missing:
            raise ValueError(f"Weather drivers not available: {missing}")
        self.reset()

    def reset(self) -> None:
        self.days = {"crop": [], "weather": [], "actions_applied": [], "dates": [], "step_start": []}
        if self.provider is not None:
            self.days["stfm_inputs"] = []
            if self.provider.parametric:
                self.days["stfm_features"] = []
        self.init_crop = self.base.model.get_output(va=self.crop_vars).cpu().numpy()
        self.last_crop = None

    def __call__(self, day_in_step: int, dates, drv) -> None:
        self.last_crop = self.base.model.get_output(va=self.crop_vars)
        self.days["crop"].append(self.last_crop.cpu().numpy())
        self.days["weather"].append(torch.stack([getattr(drv, k) for k in self.weather_vars], dim=-1).cpu().numpy())
        applied = self.base._last_executed_amounts
        self.days["actions_applied"].append(
            applied.cpu().numpy() if day_in_step == 0 else np.zeros(applied.shape, dtype=np.float32)
        )
        self.days["step_start"].append(day_in_step == 0)
        if self.provider is not None:
            kin = self.base.stfm_inputs[self.forecast_name]
            self.days["stfm_inputs"].append(torch.stack([kin[k] for k in self.input_vars], dim=-1).cpu().numpy())
            if self.provider.parametric:
                self.days["stfm_features"].append(self.provider.last_features.cpu().numpy())
        self.days["dates"].append(np.datetime_as_string(np.asarray(dates, dtype="datetime64[D]")))

    def arrays(self) -> dict:
        out = {k: np.stack(v) for k, v in self.days.items()}
        out["init_crop"] = self.init_crop
        return out


def reset_policy(policy) -> None:
    """Same policy reset as ``rl.util.run_episode_with_years``."""
    policy_module = getattr(policy, "__self__", None)
    if policy_module is not None and hasattr(policy_module, "reset"):
        policy_module.reset()
    if hasattr(policy, "reset"):
        policy.reset()


@torch.no_grad()
def rollout(
    env,
    policy,
    years: Sequence[int],
    day_hook: Callable | None = None,
    max_steps: int = 1000,
    on_reset: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one season per env (``years[i]`` for env i) until done, keeping the final step.

    ``on_reset()`` runs after the env and policy reset, before the first step.
    Returns per-step profits (S, E) from ``info["profit"]`` and chosen action amounts (S, E, 4).
    """
    base = env.unwrapped
    env.reset(years=list(years))
    reset_policy(policy)
    if on_reset is not None:
        on_reset()
    obs = env.get_observations()
    profits, actions_chosen = [], []
    base.day_callback = day_hook
    try:
        for _ in range(max_steps):
            action = policy(obs)
            obs, _, dones, info = env.step(action, auto_reset=False)
            profits.append(info["profit"].cpu().numpy())
            actions_chosen.append(base.true_action(action).cpu().numpy())
            if bool(torch.as_tensor(dones).any()):
                break
    finally:
        base.day_callback = None
    return np.stack(profits), np.stack(actions_chosen)


def collect_episode(env, policy, years: Sequence[int], crop_vars, weather_vars, max_steps: int = 1000) -> dict:
    """Record one season per env; returns the ``gen_data`` array dict."""
    recorder = DataRecorder(env.unwrapped, crop_vars, weather_vars)
    profits, actions_chosen = rollout(env, policy, years, recorder, max_steps, on_reset=recorder.reset)
    out = recorder.arrays()
    out["profits"] = profits
    out["actions_chosen"] = actions_chosen
    return out
