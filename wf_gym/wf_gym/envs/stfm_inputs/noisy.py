"""Option A: true inputs with seeded, correlated multiplicative noise.

    x_fed[t] = x_true[t] * exp(b + e[t])     per variable in ``vars``
    b ~ N(0, bias_std)                        one bias per season
    e[t] = rho e[t-1] + sqrt(1 - rho^2) std z[t],  e[0] ~ N(0, std)   (stationary AR(1))

Multiplicative noise keeps the inputs non-negative and leaves zero days at zero (no runoff
on dry days). White daily noise would mostly cancel in the STFM's cumulative N balance, so
the season bias and the correlation carry the signal.

The noise depends only on (seed, season year, variable), never on the env slot or the global
RNG, so the same year gets the same noise in every run and in partial resets. It is drawn on
the CPU, so it is also identical across devices. Replay uses the recorded inputs, so nothing
has to regenerate it.

Config (``FConfig.<name>.inputs``)::

    name: noisy
    vars: [RNUPTAKE, DTSR]   # default: every input var
    bias_std: 0.2
    std: 0.1
    rho: 0.9
    seed: 0
"""

from __future__ import annotations

import math

import numpy as np
import torch

from wf_gym.envs.stfm_inputs.base import InputProvider, season_years


def season_multipliers(seed: int, year: int, num_vars: int, length: int, bias_std: float, std: float, rho: float):
    """(length, num_vars) float32 multipliers exp(b + e[t]) for one season (CPU, own generator)."""
    gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(year))
    b = torch.randn(num_vars, generator=gen, dtype=torch.float64) * bias_std
    z = torch.randn(length, num_vars, generator=gen, dtype=torch.float64)
    e = torch.empty_like(z)
    e[0] = std * z[0]
    innov = math.sqrt(max(1.0 - rho * rho, 0.0)) * std
    for t in range(1, length):
        e[t] = rho * e[t - 1] + innov * z[t]
    return torch.exp(b + e).to(torch.float32)


class NoisyInputs(InputProvider):
    name = "noisy"

    def __init__(self, cfg, input_vars, num_envs, device):
        super().__init__(cfg, input_vars, num_envs, device)
        vars_ = self.cfg.get("vars") or list(self.input_vars)
        unknown = [v for v in vars_ if v not in self.input_vars]
        if unknown:
            raise KeyError(f"inputs.vars {unknown} are not STFM input_vars {self.input_vars}")
        self.cols = [self.input_vars.index(v) for v in vars_]
        self.bias_std = float(self.cfg.get("bias_std", 0.2))
        self.std = float(self.cfg.get("std", 0.1))
        self.rho = float(self.cfg.get("rho", 0.9))
        self.seed = int(self.cfg.get("seed", 0))
        self.length = None
        self.mult = None  # (E, L, Vin) on device; 1 for variables without noise
        self._cache = {}  # year -> (L, len(cols)) multipliers

    def _year_mult(self, year: int) -> torch.Tensor:
        if year not in self._cache:
            self._cache[year] = season_multipliers(
                self.seed, year, len(self.cols), self.length, self.bias_std, self.std, self.rho
            )
        return self._cache[year]

    def reset(self, env, inds) -> None:
        if self.mult is None:
            # every simulated and rollout day of a season, with margin
            self.length = int(env.max_ep_len) + 2 * int(max(f.len for f in env.forecast_cfgs.values())) + 4
            self.mult = torch.ones(self.num_envs, self.length, len(self.input_vars), device=self.device)
        years = season_years(env.start_dates)
        for e in np.flatnonzero(inds.cpu().numpy() if torch.is_tensor(inds) else np.asarray(inds)):
            m = torch.ones(self.length, len(self.input_vars))
            m[:, self.cols] = self._year_mult(int(years[e]))
            self.mult[e] = m.to(self.device)

    def _mult_at(self, day: np.ndarray) -> torch.Tensor:
        idx = torch.as_tensor(np.clip(np.asarray(day), 0, self.length - 1), device=self.device, dtype=torch.long)
        return self.mult[torch.arange(self.num_envs, device=self.device), idx]  # (E, Vin)

    def base_daily(self, env, fcfg, day):
        return self.true_inputs(env) * self._mult_at(day)
