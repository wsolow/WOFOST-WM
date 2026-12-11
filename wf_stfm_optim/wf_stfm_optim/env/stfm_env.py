"""Thin wrapper around a wf_gym rsl_rl env for STFM learning.

The policy acts as usual; this wrapper reads everything else from the true model and
the env internals through ``BaseEnv.day_callback``, so the policy's observation space
is untouched.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from wf_stfm_optim.data import DataRecorder, StfmDataset, Trajectories, rollout
from wf_stfm_optim.data.data_correction import NoCorrection, StateCorrector
from wf_stfm_optim.data.dataset_noise import NoNoise, ObservationNoise
from wf_stfm_optim.env.params import ParamSpace
from wf_stfm_optim.env.stfm_simulator import StfmSimulator
from wf_stfm_optim.optim.loss import output_scale
from wf_stfm_optim.samplers.base import DayContext, Sampler, SeasonContext


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


class StfmEnv:
    def __init__(
        self,
        env,
        space: ParamSpace,
        simulator: StfmSimulator,
        crop_vars: Sequence[str],
        weather_vars: Sequence[str],
        forecast_name: str = "forecasting",
        max_steps: int = 1000,
    ):
        self.env = env
        self.space = space
        self.sim = simulator
        self.forecast_name = forecast_name
        self.max_steps = max_steps
        base = self.base
        if forecast_name not in base.forecast_models:
            raise KeyError(f"Env has no forecasting model {forecast_name!r} (has {list(base.forecast_models)})")
        self.fcfg = base.forecast_cfgs[forecast_name]
        self.input_vars = list(self.fcfg.input_vars)
        self.output_vars = list(self.fcfg.output_vars)
        self.crop_vars = list(dict.fromkeys(list(crop_vars) + self.input_vars + self.output_vars))
        self.weather_vars = list(weather_vars)
        self._out_idx = [self.crop_vars.index(v) for v in self.output_vars]
        # What the env feeds its STFM (wf_gym.envs.stfm_inputs); true model inputs unless configured
        self.input_provider = base.stfm_input_providers[forecast_name]
        if self.input_provider.parametric and simulator.input_model is None:
            raise ValueError("The env's input provider is parametric: build the StfmSimulator with input_model")

    @property
    def base(self):
        return self.env.unwrapped

    @property
    def num_envs(self) -> int:
        return self.base.num_envs

    @property
    def forecast_model(self):
        return self.base.forecast_models[self.forecast_name]

    def set_stfm_params(self, theta: np.ndarray) -> None:
        """Write one unit vector into the policy's STFM (all envs); takes effect from the next reset."""
        self.space.apply(self.forecast_model, np.asarray(theta)[None], repeat=self.num_envs, inputs=self.input_provider)
        self.forecast_model.reset()

    def _season(self, policy, particles) -> SeasonContext:
        return SeasonContext(
            base_env=self.base,
            policy=policy,
            num_envs=self.num_envs,
            num_days=int(self.base.max_ep_len),
            simulator=self.sim,
            output_vars=self.output_vars,
            input_vars=self.input_vars,
            forecast_name=self.forecast_name,
            particles=particles,
        )

    def _day(self, day: int, day_in_step: int, dates, drv) -> DayContext:
        base = self.base
        return DayContext(
            day=day,
            day_in_step=day_in_step,
            dates=np.asarray(dates),
            drv=drv,
            inputs=self._fed_inputs(),
            applied=base._last_executed_amounts if day_in_step == 0 else None,
            base_env=base,
            features=self.input_provider.last_features if self.input_provider.parametric else None,
            prev_features=self.input_provider.last_prev_features if self.input_provider.parametric else None,
        )

    def _fed_inputs(self) -> torch.Tensor:
        """(E, Vin): what the env fed its STFM on the day just simulated."""
        kin = self.base.stfm_inputs[self.forecast_name]
        return torch.stack([kin[k] for k in self.input_vars], dim=-1)

    def _planning_pass(self, policy, years, sampler: Sampler, season: SeasonContext) -> torch.Tensor:
        """Run the season once, recording scores only. Returns (D, E)."""
        scores, day = [], [0]

        def hook(i, dates, drv):
            scores.append(sampler.score_only(self._day(day[0], i, dates, drv)))
            day[0] += 1

        rollout(self.env, policy, years, hook, self.max_steps, on_reset=lambda: sampler.reset(season))
        return torch.stack(scores)

    def run_episode(
        self,
        policy,
        years: Sequence[int],
        sampler: Sampler | None = None,
        particles=None,
        noise: ObservationNoise | None = None,
        corrector: StateCorrector | None = None,
    ) -> Trajectories:
        """One season per env (``years[i]`` for env i); returns the recorded trajectories with samples.

        With a planned allocator the season is run twice from the same RNG state: a
        planning pass that only records scores, then the real pass.
        """
        years = [int(y) for y in years]
        if len(years) != self.num_envs:
            raise ValueError(f"Need {self.num_envs} years, got {years}")
        noise = noise or NoNoise()
        corrector = corrector or NoCorrection()
        season = self._season(policy, particles) if sampler is not None else None

        plan = None
        if sampler is not None and sampler.needs_plan:
            rng = _rng_state()
            plan = self._planning_pass(policy, years, sampler, season)
            _set_rng_state(rng)

        recorder = DataRecorder(self.base, self.crop_vars, self.weather_vars, self.forecast_name)
        masks, values, day = [], [], [0]
        V = len(self.output_vars)

        def hook(i, dates, drv):
            recorder(i, dates, drv)
            if sampler is None:
                masks.append(np.zeros(self.num_envs, dtype=bool))
                values.append(np.zeros((self.num_envs, V), dtype=np.float32))
            else:
                ctx = self._day(day[0], i, dates, drv)
                mask = sampler.decide(ctx)
                observed = noise(recorder.last_crop[:, self._out_idx], self.output_vars)
                if mask.any():
                    corrector.apply(self.forecast_model, mask, observed, self.output_vars)
                    sampler.observe(ctx, mask, observed)
                masks.append(mask.cpu().numpy())
                values.append(torch.where(mask[:, None], observed, torch.zeros_like(observed)).cpu().numpy())
            day[0] += 1

        def on_reset():
            recorder.reset()
            if sampler is not None:
                sampler.reset(season)
                if plan is not None:
                    sampler.plan(plan)

        profits, actions_chosen = rollout(self.env, policy, years, hook, self.max_steps, on_reset=on_reset)
        arrays = recorder.arrays() | {
            "obs_mask": np.stack(masks),
            "obs_values": np.stack(values),
            "profits": profits,
            "actions_chosen": actions_chosen,
        }
        meta = {"planned_oracle": plan is not None}
        return Trajectories.from_arrays(arrays, self.crop_vars, self.weather_vars, years, self.output_vars, meta)

    @torch.no_grad()
    def evaluate(self, policy, years: Sequence[int], n_episodes: int, theta: np.ndarray) -> dict:
        """Policy performance with STFM params ``theta`` plus STFM accuracy on the same seasons.

        ``forecast_rmse_*`` is the error of a season-long replay of the STFM (driven by the
        inputs the env fed it, true by default) against the true outputs, normalized by state range.
        """
        self.set_stfm_params(theta)
        scale = output_scale(self.output_vars, self.sim.device)
        out = {"profit": [], "yield": [], "n_applied": [], "w_applied": []}
        rmse = {v: [] for v in self.output_vars}
        for _ in range(n_episodes):
            traj = self.run_episode(policy, years)
            out["profit"].append(float(traj.profits.sum(axis=0).mean()))
            if "WSO" in traj.crop_vars:
                out["yield"].append(float(traj.crop_values(["WSO"])[..., 0].max(axis=0).mean()))
            out["n_applied"].append(float(traj.actions_applied[..., 0].sum(axis=0).mean()))
            out["w_applied"].append(float(traj.actions_applied[..., 3].sum(axis=0).mean()))
            ds = StfmDataset(self.input_vars, self.output_vars)
            ds.add(traj)
            data = ds.stacked(self.sim.device)
            preds = self.sim.replay(data, np.asarray(theta)[None])[0]  # (D, N, V)
            err = ((preds - data["truth"]) / scale) ** 2
            for i, v in enumerate(self.output_vars):
                rmse[v].append(float(err[..., i].mean().sqrt()))
        metrics = {k: float(np.mean(v)) for k, v in out.items() if v}
        metrics |= {f"forecast_rmse_{v}": float(np.mean(r)) for v, r in rmse.items()}
        metrics["profit_std"] = float(np.std(out["profit"]))
        return metrics
