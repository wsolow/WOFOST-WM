"""Bayesian optimization with optuna's GP sampler.

Each refit starts a fresh study (old losses are stale once the data changes) and
enqueues the incumbent and the ``top_k_warm`` best points of the previous refit, which
are re-scored on the new data. GP-based BO degrades beyond ~20 dimensions; restrict
``params.names`` for large STFMs.
"""

from __future__ import annotations

import warnings

import numpy as np
import optuna
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer, TopKParticles


class BayesOpt(TopKParticles, StfmOptimizer):
    def __init__(self, dim: int, cfg):
        super().__init__(dim, cfg)
        self._evaluated = []
        self._dists = {f"u{i}": FloatDistribution(0.0, 1.0) for i in range(dim)}
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    def _fit(self, objective: Objective, init: np.ndarray):
        warm = [init]
        if self._evaluated:
            warm += list(self._top(self.cfg.top_k_warm)[0])
        sampler = optuna.samplers.GPSampler(
            seed=int(self.rng.integers(2**31)), n_startup_trials=self.cfg.n_startup, deterministic_objective=True
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        for u in warm:
            study.enqueue_trial({f"u{i}": float(np.clip(v, 0, 1)) for i, v in enumerate(u)})
        self._evaluated = []
        n_trials = len(warm) + self.cfg.iters * self.cfg.q
        while len(study.trials) < n_trials:
            q = min(self.cfg.q, n_trials - len(study.trials))
            trials = [study.ask(self._dists) for _ in range(q)]
            U = np.array([[t.params[f"u{i}"] for i in range(self.dim)] for t in trials])
            losses = objective(U)
            self._record(U, losses)
            for t, loss in zip(trials, losses):
                if np.isfinite(loss):
                    study.tell(t, float(loss))
                else:
                    study.tell(t, state=TrialState.FAIL)
        U, L = self._top(1)
        return U[0], float(L[0])
