"""What a forecasting model (STFM) is fed each day: the input-provider interface.

``BaseEnv`` steps every STFM with a ``TensorDict`` of its ``FConfig.<name>.input_vars``
(``DTSR``, ``RNUPTAKE``, ...). A provider builds that TensorDict, both for the simulated
day (``daily``) and for each day of the observation's ``FConfig.<name>.len``-day rollout
(``rollout_start`` / ``rollout_step``). ``TrueInputs``, the default, reads the true crop
model exactly as ``BaseEnv`` always has.

A provider's output is split in two so that ``wf_stfm_optim`` can replay a season exactly:

* ``base`` inputs (E, Vin): fixed given the season (true values, seeded noise, a climatology).
  ``wf_stfm_optim`` records the inputs the STFM actually received and replays those.
* an optional parametric part, ``apply(base, features, prev_features, params)``: a pure
  function of recorded ``features`` (E, F) and fittable ``params`` (name -> (E,)). Only the
  uptake model (option D) has one. Its replay recomputes ``apply`` for every candidate.

Day indices: ``day`` is the 0-based day of the season the env is simulating
(``BaseEnv.np_curr_doy`` inside ``_run_model``). A rollout started after day ``last_day``
simulates days ``last_day + 2 + k`` (``BaseEnv._rollout_forecast`` starts at ``curr_doy + 1``
after ``curr_doy`` has moved past the last simulated day); ``last_day = -1`` right after a reset.

Providers never draw from the global RNG: the policy's action sampling and the planned
allocator's replay depend on that stream.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from tensordict import TensorDict


def season_years(start_dates) -> np.ndarray:
    """Calendar year of each env's season start date, (E,) int."""
    return np.asarray(start_dates, dtype="datetime64[D]").astype("datetime64[Y]").astype(int) + 1970


def to_tensordict(inputs: torch.Tensor, input_vars: Sequence[str]) -> TensorDict:
    return TensorDict({k: inputs[:, i] for i, k in enumerate(input_vars)})


def from_tensordict(kin: TensorDict, input_vars: Sequence[str]) -> torch.Tensor:
    return torch.stack([kin[k] for k in input_vars], dim=-1)


class InputProvider:
    """Default behaviour = true inputs. Subclasses override ``base_daily`` / ``base_rollout``
    and, for a parametric input model, ``feature_names``, ``param_defaults`` and ``apply``."""

    name = "true"
    feature_names: tuple[str, ...] = ()
    param_defaults: dict[str, float] = {}
    last_features: torch.Tensor | None = None  # (E, F) features of the last simulated day (parametric providers)
    last_prev_features: torch.Tensor | None = None  # (E, F) the features of the day before

    def __init__(self, cfg: dict, input_vars: Sequence[str], num_envs: int, device):
        self.cfg = dict(cfg or {})
        self.input_vars = list(input_vars)
        self.num_envs = num_envs
        self.device = device
        self.params = {
            k: torch.full((num_envs,), float(self.cfg.get(k, v)), device=device) for k, v in self.param_defaults.items()
        }

    # ----------------------------------------------------------------- properties
    @property
    def parametric(self) -> bool:
        return bool(self.param_defaults)

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    def set_param(self, name: str, value: torch.Tensor) -> None:
        """Set one fittable parameter, (E,) (``ParamSpace.apply(..., inputs=provider)``)."""
        if name not in self.params:
            raise KeyError(f"Input provider {self.name!r} has no parameter {name!r} (has {list(self.params)})")
        self.params[name] = value.to(device=self.device, dtype=torch.float32)

    # ----------------------------------------------------------------- lifecycle
    def reset(self, env, inds: torch.Tensor) -> None:
        """Envs ``inds`` (E,) bool start a new season; ``env.start_dates`` is already set."""
        return

    # ----------------------------------------------------------------- one simulated day
    def true_inputs(self, env) -> torch.Tensor:
        return env.model.get_output(va=self.input_vars)

    def base_daily(self, env, fcfg, day: np.ndarray) -> torch.Tensor:
        """(E, Vin) inputs before the parametric part, for day ``day`` (E,)."""
        return self.true_inputs(env)

    def daily_features(self, env, day: np.ndarray) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(features, prev_features), each (E, F), for day ``day``; None when F == 0."""
        return None

    def daily(self, env, fcfg) -> TensorDict:
        day = env.np_curr_doy
        base = self.base_daily(env, fcfg, day)
        feats = self.daily_features(env, day)
        if feats is None:
            return to_tensordict(base, self.input_vars)
        self.last_features = feats[0]
        self.last_prev_features = feats[1]
        return to_tensordict(self.apply(base, feats[0], feats[1], self.params), self.input_vars)

    # ----------------------------------------------------------------- the rollout
    def rollout_start(self, env, fcfg, last_day: np.ndarray) -> dict:
        """State for one rollout started after day ``last_day`` (E,)."""
        return {"last_day": np.asarray(last_day)}

    def base_rollout(self, env, fcfg, state: dict, k: int) -> torch.Tensor:
        """(E, Vin) base inputs for rollout day ``k``. Default: today's base inputs, frozen."""
        if "frozen" not in state:
            state["frozen"] = self.base_daily(env, fcfg, np.maximum(state["last_day"], 0))
        return state["frozen"]

    def rollout_features(self, env, state: dict, k: int, drv) -> tuple[torch.Tensor, torch.Tensor] | None:
        return None

    def rollout_step(self, env, fcfg, state: dict, k: int, drv, params: dict | None = None) -> torch.Tensor:
        """(C, Vin) inputs for rollout day ``k``; ``params`` (name -> (C,)) defaults to the provider's own."""
        base = self.base_rollout(env, fcfg, state, k)
        feats = self.rollout_features(env, state, k, drv)
        if feats is None:
            return base
        return self.apply(base, feats[0], feats[1], self.params if params is None else params)

    def rollout_tensordict(self, env, fcfg, state: dict, k: int, drv) -> TensorDict:
        """``rollout_step`` with the provider's own params, as the TensorDict the STFM consumes."""
        return to_tensordict(self.rollout_step(env, fcfg, state, k, drv), self.input_vars)

    # ----------------------------------------------------------------- parametric part
    def apply(self, base: torch.Tensor, features: torch.Tensor, prev: torch.Tensor, params: dict) -> torch.Tensor:
        """Pure function: (C, Vin) base inputs -> (C, Vin) STFM inputs. Must be differentiable in ``params``."""
        return base


class TrueInputs(InputProvider):
    """The true model's inputs, read after it integrates the day (the env's behaviour before providers).

    ``daily`` and ``rollout_*`` are written out so they run the very same tensor operations as
    the code they replaced (one ``get_output`` per day; one per rollout, reused for every day).
    """

    name = "true"

    def daily(self, env, fcfg) -> TensorDict:
        forecast_vars = env.model.get_output(fcfg.input_vars)
        return TensorDict({k: forecast_vars[:, i] for i, k in enumerate(fcfg.input_vars)})

    def rollout_start(self, env, fcfg, last_day) -> dict:
        return {"last_day": np.asarray(last_day), "kin": self.daily(env, fcfg)}

    def rollout_tensordict(self, env, fcfg, state, k, drv) -> TensorDict:
        return state["kin"]

    def base_rollout(self, env, fcfg, state, k):
        return from_tensordict(state["kin"], self.input_vars)
