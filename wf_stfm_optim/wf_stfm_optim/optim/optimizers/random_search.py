"""Random search baseline: uniform candidates in the unit cube plus the incumbent."""

from __future__ import annotations

import numpy as np
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer, TopKParticles


class RandomSearch(TopKParticles, StfmOptimizer):
    def __init__(self, dim: int, cfg):
        super().__init__(dim, cfg)
        self._evaluated = []
        self.popsize = cfg.popsize or int(4 + 3 * np.log(dim))

    def _fit(self, objective: Objective, init: np.ndarray):
        warm = [init] + (list(self._top(self.cfg.top_k_warm)[0]) if self._evaluated else [])
        self._evaluated = []
        U = np.array(warm)
        self._record(U, objective(U))
        for _ in range(self.cfg.iters):
            U = self.rng.random((self.popsize, self.dim))
            self._record(U, objective(U))
        U, L = self._top(1)
        return U[0], float(L[0])
