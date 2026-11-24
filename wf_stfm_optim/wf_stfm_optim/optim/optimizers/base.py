"""Optimizer interface: fit STFM parameters to a dataset, warm-started from the last fit."""

from __future__ import annotations

import numpy as np
import torch
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.env.stfm_simulator import StfmSimulator
from wf_stfm_optim.optim.loss import masked_mse, output_scale


class Objective:
    """Masked loss of unit-space candidates on the current dataset, in batched replays."""

    def __init__(self, sim: StfmSimulator, dataset: StfmDataset, max_models: int = 4096):
        self.sim = sim
        self.data = dataset.stacked(sim.device)
        self.scale = output_scale(sim.output_vars, sim.device)
        self.N = self.data["inputs"].shape[1]
        self.chunk = max(1, max_models // self.N)
        self.n_evals = 0

    def __call__(self, U: np.ndarray) -> np.ndarray:
        U = np.clip(np.atleast_2d(U), 0.0, 1.0)
        losses = []
        for i in range(0, len(U), self.chunk):
            preds = self.sim.replay(self.data, U[i : i + self.chunk])
            losses.append(masked_mse(preds, self.data["targets"], self.data["mask"], self.scale))
        self.n_evals += len(U)
        return torch.cat(losses).cpu().numpy().astype(np.float64)

    def loss_tensor(self, U: torch.Tensor) -> torch.Tensor:
        """Differentiable per-candidate losses (P,) for a torch U (P, d) in the unit cube.

        One batched replay (P * N copies); the caller chunks P to respect ``max_models``.
        """
        preds = self.sim.replay(self.data, U, grad=True)
        self.n_evals += U.shape[0]
        return masked_mse(preds, self.data["targets"], self.data["mask"], self.scale)

    def value_and_grad(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Losses (P,) and gradients dL/dU (P, d), each candidate's gradient independent."""
        U = torch.tensor(np.clip(np.atleast_2d(U), 0.0, 1.0), dtype=torch.float64, device=self.sim.device)
        losses, grads = [], []
        for i in range(0, len(U), self.chunk):
            u = U[i : i + self.chunk].clone().requires_grad_(True)
            loss = self.loss_tensor(u)
            loss.sum().backward()
            losses.append(loss.detach())
            grads.append(u.grad)
        return torch.cat(losses).cpu().numpy(), torch.cat(grads).cpu().numpy()


class StfmOptimizer:
    """Subclasses implement ``_fit`` and ``particles``.

    All vectors live in the unit cube of the ``ParamSpace``.
    """

    def __init__(self, dim: int, cfg):
        self.dim = dim
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.theta = None
        self.last_info: dict = {}

    def initialize(self, theta0: np.ndarray) -> None:
        """Set the starting point before any data (e.g. the trained, stale FParams)."""
        self.theta = np.clip(np.asarray(theta0, dtype=np.float64), 0.0, 1.0)

    def fit(self, sim: StfmSimulator, dataset: StfmDataset, init: np.ndarray | None = None) -> np.ndarray:
        """Refit on all of ``dataset`` and return the best unit vector found."""
        if init is not None:
            self.theta = np.clip(np.asarray(init, dtype=np.float64), 0.0, 1.0)
        if self.theta is None:
            raise RuntimeError("Call initialize() or pass init before fit()")
        if dataset.num_observed == 0:
            self.last_info = {"loss": float("nan"), "n_evals": 0, "skipped": True}
            return self.theta
        objective = Objective(sim, dataset, self.cfg.max_models)
        self.theta, loss = self._fit(objective, self.theta)
        self.last_info = {"loss": float(loss), "n_evals": objective.n_evals}
        return self.theta

    def _fit(self, objective: Objective, init: np.ndarray) -> tuple[np.ndarray, float]:
        raise NotImplementedError

    def particles(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """n candidates representing current uncertainty: (thetas (n, d), weights (n,) summing to 1)."""
        raise NotImplementedError


class TopKParticles:
    """Particles from the best evaluated candidates, weighted by softmax(-(loss - min) / T)."""

    def _record(self, U: np.ndarray, losses: np.ndarray) -> None:
        self._evaluated.append((np.atleast_2d(U), np.asarray(losses)))

    def _top(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        U = np.concatenate([u for u, _ in self._evaluated])
        L = np.concatenate([loss for _, loss in self._evaluated])
        order = np.argsort(np.where(np.isfinite(L), L, np.inf))[:n]
        return U[order], L[order]

    def particles(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_evaluated", None):
            # No fit yet: spread around the starting point
            U = np.clip(self.theta + 0.1 * self.rng.standard_normal((n, self.dim)), 0.0, 1.0)
            U[0] = self.theta
            return U, np.full(n, 1.0 / n)
        U, L = self._top(n)
        finite = np.isfinite(L)
        U, L = U[finite], L[finite]
        if len(U) == 0:
            return np.atleast_2d(self.theta), np.ones(1)
        T = self.cfg.temperature or (float(np.std(L)) or 1.0)
        w = np.exp(-(L - L.min()) / T)
        return U, w / w.sum()
