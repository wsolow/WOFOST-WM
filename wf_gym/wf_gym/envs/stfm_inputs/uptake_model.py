"""Option D: N uptake modelled from what the farmer observes, with fittable parameters.

The STFM's ``RNUPTAKE`` is replaced by a demand curve in growing degree days (from the
weather the agent sees); every other input stays true. Cumulative uptake follows a logistic
curve, and the daily uptake is its increment, so it is non-negative and sums to ``UPT_NTOT``:

    G[t]  = sum_{s<=t} max(TEMP[s] - tbase, 0)                 (feature GDD_CUM, from the season start)
    F(G)  = UPT_NTOT * sigmoid((G - UPT_G50) / UPT_W)
    RNUPTAKE[t] = F(G[t]) - F(G[t-1]),   G[-1] = 0

``UPT_NTOT`` (season total), ``UPT_G50`` (GDD at half the uptake) and ``UPT_W`` (spread, GDD)
are fitted together with the STFM's FParams (``wf_stfm_optim``: ``ParamSpace`` input names).
They are weakly identified from NAVAIL samples, which is the point of this option.

Exact replay: GDD_CUM does not depend on the parameters (``tbase`` is fixed), so the env records
it per day (``BaseEnv.stfm_features``) and ``wf_stfm_optim`` replays ``apply`` for each candidate
from the recorded values. ``apply`` is the only place the curve is evaluated (env, replay,
particles and rollouts), so all of them agree bit for bit.

Rollout day k accumulates GDD over the rollout's own (true future) weather, starting from today's
GDD_CUM; the other inputs stay frozen at today's true values, as with true inputs.

Config (``FConfig.<name>.inputs``)::

    name: uptake_model
    params_path: _stfm_runs/_inputs/idaho_lag0/20261126_172824/uptake_model.yaml   # fitted defaults
    UPT_NTOT: 6.5   # any of the params given here override params_path
    tbase: 0.0
"""

from __future__ import annotations

import numpy as np
import torch
import yaml

from wf_gym.envs.stfm_inputs.base import InputProvider


class UptakeModelInputs(InputProvider):
    name = "uptake_model"
    feature_names = ("GDD_CUM",)
    # Placeholders of the right size (default domain, Idaho wheat); fitted values come from params_path.
    param_defaults = {"UPT_NTOT": 6.5, "UPT_G50": 1000.0, "UPT_W": 60.0}
    var = "RNUPTAKE"

    def __init__(self, cfg, input_vars, num_envs, device):
        cfg = dict(cfg or {})
        if cfg.get("params_path"):
            with open(cfg["params_path"]) as f:
                fitted = yaml.safe_load(f) or {}
            unknown = [k for k in fitted if k not in self.param_defaults and k != "tbase"]
            if unknown:
                raise KeyError(f"{cfg['params_path']}: unknown uptake parameters {unknown}")
            cfg = {**fitted, **{k: v for k, v in cfg.items() if v is not None}}
        super().__init__(cfg, input_vars, num_envs, device)
        if self.var not in self.input_vars:
            raise KeyError(f"uptake_model replaces {self.var}, which is not an STFM input ({self.input_vars})")
        self.col = self.input_vars.index(self.var)
        self.tbase = float(self.cfg.get("tbase", 0.0))
        self.cum = None  # (E, L + 1): cum[:, t + 1] = GDD_CUM after day t, cum[:, 0] = 0

    # ----------------------------------------------------------------- the curve (pure)
    def apply(self, base, features, prev, params):
        ntot, g50, w = params["UPT_NTOT"], params["UPT_G50"], params["UPT_W"]
        F = lambda G: ntot * torch.sigmoid((G - g50) / w)
        uptake = F(features[:, 0]) - F(prev[:, 0])
        cols = [uptake if i == self.col else base[:, i] for i in range(base.shape[1])]
        return torch.stack(cols, dim=1)

    def gdd(self, drv) -> torch.Tensor:
        """Daily GDD, float32 (the weather is float64): the env, the recorded feature and the replay share it."""
        return torch.clamp(drv.TEMP - self.tbase, min=0.0).to(torch.float32)

    # ----------------------------------------------------------------- env side
    def reset(self, env, inds) -> None:
        if self.cum is None:
            self.cum = torch.zeros(self.num_envs, int(env.max_ep_len) + 1, device=self.device)
        inds = torch.as_tensor(inds, device=self.device).to(torch.bool)
        self.cum = torch.where(inds[:, None], torch.zeros_like(self.cum), self.cum)

    def _idx(self, col) -> torch.Tensor:
        """Column(s) of ``cum``, (E,) long; raises outside [0, L]."""
        col = np.asarray(col)
        if (col < 0).any() or (col >= self.cum.shape[1]).any():
            raise IndexError(f"GDD_CUM column {col} outside [0, {self.cum.shape[1] - 1}]")
        return torch.as_tensor(col, device=self.device, dtype=torch.long)

    def daily_features(self, env, day):
        """Writes GDD_CUM for ``day`` (idempotent: re-running a day rewrites the same value)."""
        t = self._idx(np.asarray(day) + 1) - 1
        rows = torch.arange(self.num_envs, device=self.device)
        prev = self.cum[rows, t]
        feat = prev + self.gdd(env._drv)
        self.cum = self.cum.index_put((rows, t + 1), feat)  # out of place: snapshots stay untouched
        return feat[:, None], prev[:, None]

    def rollout_start(self, env, fcfg, last_day):
        state = super().rollout_start(env, fcfg, last_day)
        rows = torch.arange(self.num_envs, device=self.device)
        state["run"] = self.cum[rows, self._idx(np.asarray(last_day) + 1)]  # GDD_CUM after last_day (0 at -1)
        return state

    def rollout_features(self, env, state, k, drv):
        prev = state["run"]
        feat = prev + self.gdd(drv)
        state["run"] = feat
        return feat[:, None], prev[:, None]
