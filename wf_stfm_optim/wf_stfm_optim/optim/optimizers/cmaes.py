"""CMA-ES in the unit cube, whole population scored in one batched replay.

The distribution (mean, step size, covariance, evolution paths) carries over between
refits; the step size is floored at ``sigma_min_refit`` at the start of each refit so
the search can move when new data arrives. Out-of-bounds samples are clipped and the
clipped points are used in the update.
"""

from __future__ import annotations

import numpy as np
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer


class CMAES(StfmOptimizer):
    def __init__(self, dim: int, cfg):
        super().__init__(dim, cfg)
        d = dim
        self.lam = cfg.popsize or int(4 + 3 * np.log(d))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w**2)
        self.cc = (4 + self.mueff / d) / (d + 4 + 2 * self.mueff / d)
        self.cs = (self.mueff + 2) / (d + self.mueff + 5)
        self.c1 = 2 / ((d + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((d + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (d + 1)) - 1) + self.cs
        self.chiN = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d**2))
        self.mean = None
        self.sigma = cfg.sigma0
        self.C = np.eye(d)
        self.B = np.eye(d)
        self.D = np.ones(d)
        self.pc = np.zeros(d)
        self.ps = np.zeros(d)
        self.gen = 0

    def initialize(self, theta0):
        super().initialize(theta0)
        self.mean = self.theta.copy()

    def _sample(self, n: int) -> np.ndarray:
        z = self.rng.standard_normal((n, self.dim))
        return self.mean + self.sigma * (z * self.D) @ self.B.T

    def _fit(self, objective: Objective, init: np.ndarray):
        if self.mean is None:
            self.mean = init.copy()
        self.sigma = max(self.sigma, self.cfg.sigma_min_refit)
        # The incumbent is re-scored because the data changed since it was found
        best_u = np.clip(init, 0, 1)
        best_f = float(objective(best_u[None])[0])
        d = self.dim
        for _ in range(self.cfg.iters):
            X = np.clip(self._sample(self.lam), 0.0, 1.0)
            f = objective(X)
            f = np.where(np.isfinite(f), f, np.inf)
            order = np.argsort(f)
            if f[order[0]] < best_f:
                best_f, best_u = float(f[order[0]]), X[order[0]].copy()
            sel = X[order[: self.mu]]
            old = self.mean
            self.mean = self.w @ sel
            y_w = (self.mean - old) / self.sigma
            C_invsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
            self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * C_invsqrt @ y_w
            self.gen += 1
            hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chiN < 1.4 + 2 / (
                d + 1
            )
            self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * y_w
            Y = (sel - old) / self.sigma
            self.C = (
                (1 - self.c1 - self.cmu) * self.C
                + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                + self.cmu * (Y.T * self.w) @ Y
            )
            self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))
            self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))
            self.C = (self.C + self.C.T) / 2
            D2, self.B = np.linalg.eigh(self.C)
            self.D = np.sqrt(np.maximum(D2, 1e-20))
        return best_u, best_f

    def particles(self, n: int):
        if self.mean is None:
            self.mean = self.theta.copy()
        U = np.clip(self._sample(n), 0.0, 1.0)
        return U, np.full(n, 1.0 / n)
