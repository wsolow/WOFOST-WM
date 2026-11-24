"""Gradient-based fitting: Adam on the masked loss, backpropagating through the STFM replay.

Each candidate lives in the unit cube through ``u = sigmoid(z)``, so steps are smooth
and never leave the bounds. ``n_starts`` starting points run batched in one replay (the
loss is summed over starts, so each start's gradient is its own): the warm-start point
plus perturbations around it. ``z`` carries over between refits; Adam's moment
estimates are reset on each refit (``reset_moments``) because the data changed.

Per-start gradients are clipped to ``grad_clip`` (L2 norm in z space). Non-finite gradient
entries are zeroed; a start whose loss is not finite skips that step.
"""

from __future__ import annotations

import numpy as np
import torch
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer, TopKParticles

_EPS = 1e-4


def _logit(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, _EPS, 1 - _EPS)
    return np.log(u) - np.log1p(-u)


class Adam(TopKParticles, StfmOptimizer):
    def __init__(self, dim: int, cfg):
        super().__init__(dim, cfg)
        self._evaluated = []
        self.z = None  # (n_starts, d) carried across refits
        self._opt_state = None

    def _starts(self, init: np.ndarray) -> np.ndarray:
        n = max(1, int(self.cfg.n_starts))
        if self.z is None:
            U = np.clip(init + 0.1 * self.rng.standard_normal((n, self.dim)), 0.0, 1.0)
        else:
            U = 1.0 / (1.0 + np.exp(-self.z))
        U[0] = init  # the incumbent always restarts from itself
        return U

    def _fit(self, objective: Objective, init: np.ndarray):
        device = objective.sim.device
        z = torch.tensor(_logit(self._starts(init)), dtype=torch.float64, device=device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=self.cfg.lr)
        if not self.cfg.reset_moments and self._opt_state is not None:
            opt.load_state_dict(self._opt_state)
        self._evaluated = []
        best_u = np.clip(init, 0.0, 1.0)
        best_f = float(objective(best_u[None])[0])
        for _ in range(self.cfg.iters):
            opt.zero_grad()
            losses = []
            for i in range(0, z.shape[0], objective.chunk):
                loss = objective.loss_tensor(torch.sigmoid(z[i : i + objective.chunk]))
                finite = torch.isfinite(loss)
                torch.where(finite, loss, torch.zeros_like(loss)).sum().backward()
                losses.append(loss.detach())
            L = torch.cat(losses)
            U = torch.sigmoid(z).detach()
            self._record(U.cpu().numpy(), L.cpu().numpy())
            j = int(torch.argmin(torch.where(torch.isfinite(L), L, torch.full_like(L, float("inf")))))
            if float(L[j]) < best_f:
                best_f, best_u = float(L[j]), U[j].cpu().numpy()
            with torch.no_grad():
                g = z.grad
                # Non-finite entries (e.g. exact ties in min/clamp compounding over the season)
                # are zeroed so the other coordinates still move; a non-finite loss skips the start.
                g.copy_(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
                g[~torch.isfinite(L)] = 0.0
                norm = g.norm(dim=1, keepdim=True)
                g.mul_(torch.clamp(self.cfg.grad_clip / (norm + 1e-12), max=1.0))
            opt.step()
        U = torch.sigmoid(z).detach().cpu().numpy()
        L = objective(U)
        self._record(U, L)
        j = int(np.argmin(np.where(np.isfinite(L), L, np.inf)))
        if L[j] < best_f:
            best_f, best_u = float(L[j]), U[j]
        self.z = z.detach().cpu().numpy()
        self._opt_state = opt.state_dict()
        return best_u, best_f
