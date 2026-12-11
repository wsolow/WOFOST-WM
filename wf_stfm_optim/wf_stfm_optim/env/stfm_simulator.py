"""Batched STFM replay.

The STFM inside ``BaseEnv._run_model`` is driven each day by: the weather drivers, the
true model's ``input_vars`` read after it integrates that day, and the executed action
on step-start days. Replaying exactly those inputs reproduces the env's STFM, so
fitting never needs the full environment.

Copies are laid out candidate-major: copy ``p * N + n`` runs candidate ``p`` on season ``n``.

"Inputs" are what the env's input provider fed the STFM (``wf_gym.envs.stfm_inputs``; the true
model's values by default), as recorded in ``Trajectories.stfm_inputs``. A parametric input model
(option D, ``input_model``) is recomputed for every candidate from the recorded features with the
candidate's input-model parameters, through the provider's own ``apply``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from wf_engine.util import get_models
from wf_gym.envs.base_env import BaseEnv

import wf_engine
from wf_stfm_optim.env.params import ParamSpace

_MODELS = None


def model_registry() -> dict:
    global _MODELS
    if _MODELS is None:
        _MODELS = get_models(str(Path(wf_engine.__file__).parent / "models"))
    return _MODELS


class StfmSimulator:
    def __init__(
        self, model_name: str, input_vars, output_vars, base_params: dict, space: ParamSpace, device, input_model=None
    ):
        """``input_model``: the env's input provider when it is parametric (its ``apply`` is used), else None."""
        if input_model is not None and not input_model.parametric:
            input_model = None
        if (input_model is None) != (not space.input_names):
            raise ValueError("A parametric input model and ParamSpace.input_names must be given together")
        self.input_model = input_model
        self.model_cls = model_registry()[model_name]
        self.model_name = model_name
        self.input_vars = list(input_vars)
        self.output_vars = list(output_vars)
        self.base_params = dict(base_params)
        self.space = space
        self.device = device

    def build(self, U, repeat: int):
        """A fresh STFM with ``len(U) * repeat`` copies holding the candidates in ``U``.

        A torch ``U`` keeps the graph from ``U`` to every parameter.
        """
        U = (U.unsqueeze(0) if U.ndim == 1 else U) if torch.is_tensor(U) else np.atleast_2d(U)
        model = self.model_cls(None, self.base_params, self.device, num_models=U.shape[0] * repeat)
        self.space.apply(model, U, repeat=repeat, skip_inputs=True)  # input-model params: see _replay
        model.reset()
        return model

    def replay(self, data: dict, U, grad: bool = False) -> torch.Tensor:
        """Run P candidates over every season in ``data`` (``StfmDataset.stacked``).

        Returns predicted outputs (P, D, N, Vout). With ``grad=True`` and a torch ``U``
        the result is differentiable w.r.t. ``U`` (backprop through the whole season).
        """
        if grad:
            if not torch.is_tensor(U):
                raise TypeError("replay(grad=True) needs a torch tensor U")
            with torch.enable_grad():
                return self._replay(data, U)
        with torch.no_grad():
            return self._replay(data, U)

    def _replay(self, data: dict, U) -> torch.Tensor:
        U = (U.unsqueeze(0) if U.ndim == 1 else U) if torch.is_tensor(U) else np.atleast_2d(U)
        P = U.shape[0]
        D, N, _ = data["inputs"].shape
        model = self.build(U, N)
        tile = lambda x: x.repeat(P, *([1] * (x.ndim - 1)))  # (N, ...) -> (P*N, ...)
        dates = np.tile(data["dates"], (1, P))  # (D, P*N)
        if self.input_model is not None:
            if "features" not in data:
                raise ValueError("The input model needs recorded features (Trajectories.stfm_features)")
            cand = self.space.input_values(U, N, self.device)  # name -> (P*N,), p-major like the copies
            prev = torch.zeros_like(tile(data["features"][0]))
        preds = []
        for t in range(D):
            if data["step_start"][t]:
                a = tile(data["actions"][t])
                model.apply_action(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
            drv = SimpleNamespace(**{k: tile(data["weather"][t, :, i]) for i, k in enumerate(data["weather_vars"])})
            if self.input_model is None:
                kin = TensorDict({k: tile(data["inputs"][t, :, i]) for i, k in enumerate(self.input_vars)})
            else:
                feat = tile(data["features"][t])
                fed = self.input_model.apply(tile(data["inputs"][t]), feat, prev, cand)
                kin = TensorDict({k: fed[:, i] for i, k in enumerate(self.input_vars)})
                prev = feat
            model.calc_rates(dates[t], drv, kin)
            model.integrate(dates[t], kin, 1.0)
            preds.append(model.get_output(self.output_vars))
        return torch.stack(preds).reshape(D, P, N, -1).permute(1, 0, 2, 3)


def true_inputs(base_env, input_vars) -> torch.Tensor:
    """The true model's STFM inputs right now, (E, Vin)."""
    if not input_vars:
        return torch.empty((base_env.num_envs, 0), device=base_env.device)
    return base_env.model.get_output(va=list(input_vars))


class ParticleStfm:
    """P candidate STFMs stepped alongside a live env (E envs) through one season.

    Fed the same inputs as the env's STFM in ``BaseEnv._run_model``. Copy ``p * E + e``
    is particle ``p`` in env ``e``.
    """

    def __init__(self, simulator: StfmSimulator, thetas: np.ndarray, weights: np.ndarray, num_envs: int):
        self.sim = simulator
        self.thetas = np.atleast_2d(thetas)
        self.weights = torch.as_tensor(weights, dtype=torch.float32, device=simulator.device)
        self.P = self.thetas.shape[0]
        self.E = num_envs
        self.model = simulator.build(self.thetas, num_envs)
        # Each particle's input-model parameters (option D), copy p * E + e
        self.input_params = simulator.space.input_values(self.thetas, num_envs, simulator.device)

    def _input_model_params(self) -> dict:
        params = getattr(self, "input_params", None)  # subclasses that skip __init__ have none
        if self.sim.input_model is not None and not params:
            raise NotImplementedError(f"{type(self).__name__} does not support a parametric input model")
        return params

    def reset(self) -> None:
        self.model.reset()

    def _tile(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat(self.P, *([1] * (x.ndim - 1)))

    def _drv(self, drv, keys=None) -> SimpleNamespace:
        keys = keys or [k for k, v in vars(drv).items() if torch.is_tensor(v) and v.shape[:1] == (self.E,)]
        return SimpleNamespace(**{k: self._tile(getattr(drv, k)) for k in keys})

    def _kin(self, inputs: torch.Tensor) -> TensorDict:
        return TensorDict({k: self._tile(inputs[:, i]) for i, k in enumerate(self.sim.input_vars)})

    @torch.no_grad()
    def step(
        self,
        dates,
        drv,
        inputs: torch.Tensor,
        applied: torch.Tensor | None,
        features: torch.Tensor | None = None,
        prev_features: torch.Tensor | None = None,
    ) -> None:
        """Advance one day. ``inputs`` (E, Vin): what the env's STFM was fed; ``applied`` (E, 4) on step-start
        days. With a parametric input model, ``features`` / ``prev_features`` (E, F) give each particle
        its own inputs from its own input-model parameters."""
        if applied is not None:
            a = self._tile(applied)
            self.model.apply_action(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
        dates = np.tile(np.asarray(dates), self.P)
        if self.sim.input_model is None:
            kin = self._kin(inputs)
        else:
            if features is None or prev_features is None:
                raise ValueError("A parametric input model needs the day's features in ParticleStfm.step")
            fed = self.sim.input_model.apply(
                self._tile(inputs), self._tile(features), self._tile(prev_features), self._input_model_params()
            )
            kin = TensorDict({k: fed[:, i] for i, k in enumerate(self.sim.input_vars)})
        self.model.calc_rates(dates, self._drv(drv), kin)
        self.model.integrate(dates, kin, 1.0)

    def predict(self) -> torch.Tensor:
        """Current outputs, (P, E, Vout)."""
        return self.model.get_output(self.sim.output_vars).reshape(self.P, self.E, -1)

    @torch.no_grad()
    def rollout_forecast(self, base_env, length: int, forecast_name: str = "forecasting") -> torch.Tensor:
        """The env's ``_rollout_forecast`` for every particle, from the current state.

        Mirrors ``BaseEnv._rollout_forecast`` (start day, queued actions, drivers) so the
        result can replace the forecast block of the policy observation. Particle states
        are restored afterwards. Returns (P, length, E, Vout). Inputs come from the env's input provider
        for ``forecast_name``, as in ``BaseEnv._rollout_forecast`` (true inputs: today's, frozen).
        """
        state = BaseEnv._clone_state(self.model.get_state_rates())  # extra states, states, rates
        provider = base_env.stfm_input_providers[forecast_name]
        fcfg = base_env.forecast_cfgs[forecast_name]
        params = self._input_model_params() if self.sim.input_model is not None else None
        rstate = provider.rollout_start(base_env, fcfg, base_env.np_curr_doy)  # inside the day callback
        # During the day callback curr_doy has not been incremented yet; BaseEnv's rollout
        # runs after it, from curr_doy + 1, so start one day later here.
        future_doy = base_env.curr_doy + 2
        np_doy = base_env.np_curr_doy + 2
        out = torch.empty((length, self.P * self.E, len(self.sim.output_vars)), device=self.sim.device)
        zero = torch.zeros(self.P * self.E, device=self.sim.device)
        try:
            for i in range(length):
                if i < len(base_env.action_queue):
                    a = self._tile(
                        torch.stack(base_env._action_amounts(base_env._decode_action(base_env.action_queue[i])), -1)
                    )
                    self.model.apply_action(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
                else:
                    self.model.apply_action(zero, zero, zero, zero)
                raw_drv = base_env.inputdataprovider(future_doy)
                drv = self._drv(raw_drv)
                dates = np.tile(base_env.start_dates + np_doy, self.P)
                base = self._tile(provider.base_rollout(base_env, fcfg, rstate, i))
                feats = provider.rollout_features(base_env, rstate, i, raw_drv)
                if feats is not None:
                    base = provider.apply(base, self._tile(feats[0]), self._tile(feats[1]), params)
                kin = TensorDict({k: base[:, j] for j, k in enumerate(self.sim.input_vars)})
                self.model.calc_rates(dates, drv, kin)
                self.model.integrate(dates, kin, 1.0)
                out[i] = self.model.get_output(self.sim.output_vars)
                future_doy = future_doy + 1
                np_doy = np_doy + 1
        finally:
            self.model.set_state_rates(state)
        return out.reshape(length, self.P, self.E, -1).permute(1, 0, 2, 3)

    def reweight(self, mask: torch.Tensor, values: torch.Tensor, obs_std) -> None:
        """Hook for within-season updates (reweight particles by the likelihood of a sample).

        Not used yet: updates only happen between episodes.
        """
        raise NotImplementedError("Within-season particle updates are not implemented")
