"""End-of-season refit of many independent fields in one batched replay.

Every field has its own dataset (its own seasons and samples) and its own STFM
parameters. ``BatchedAdam`` runs ``wf_stfm_optim``'s Adam refit (same starts, sigmoid
parametrization, gradient cleanup and clipping, best-candidate tracking) for all fields
at once: one STFM with ``fields x starts x seasons`` copies, where copy ``(f, s, n)``
runs field ``f``'s start ``s`` on field ``f``'s season ``n``. Adam's update is
elementwise and each start's loss depends only on its own copies, so the result equals
one ``wf_stfm_optim`` Adam per field (up to float summation order).

Fields refit in lockstep, so every field with data holds the same number of seasons.
Fields without samples keep their parameters, as ``StfmOptimizer.fit`` does.

Differences from ``wf_stfm_optim``'s Adam: only ``reset_moments=True`` is supported, and
the particles' fallback (no fit yet) draws from a separate generator, so asking for
particles never changes the next refit's starts.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.env.stfm_simulator import StfmSimulator
from wf_stfm_optim.optim.loss import output_scale

_EPS = 1e-4


def _logit(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, _EPS, 1 - _EPS)
    return np.log(u) - np.log1p(-u)


def stack_fields(datasets: list[StfmDataset], device) -> dict:
    """Seasons of several fields concatenated field-major along N: season ``f * k + n``."""
    ks = {ds.num_seasons for ds in datasets}
    if len(ks) != 1:
        raise ValueError(f"Fields hold different numbers of seasons {sorted(ks)}; refits must run in lockstep")
    parts = [ds.stacked(device) for ds in datasets]
    ref = parts[0]
    cat = lambda key: torch.cat([p[key] for p in parts], dim=1)
    return {
        "inputs": cat("inputs"),
        "weather": cat("weather"),
        "weather_vars": ref["weather_vars"],
        "actions": cat("actions"),
        "step_start": ref["step_start"],
        "dates": np.concatenate([p["dates"] for p in parts], axis=1),
        "targets": cat("targets"),
        "truth": cat("truth"),
        "mask": cat("mask"),
        "F": len(datasets),
        "k": ks.pop(),
    }


def replay_fields(sim: StfmSimulator, data: dict, U, S: int) -> torch.Tensor:
    """Field-matched replay. ``U`` (F * S, d): rows ``f * S + s``. Returns (F, S, D, k, V).

    A torch ``U`` keeps the graph from ``U`` to the predictions.
    """
    if getattr(sim, "input_model", None) is not None:
        raise NotImplementedError("replay_fields does not evaluate a parametric STFM input model (option D)")
    F, k = data["F"], data["k"]
    D = data["inputs"].shape[0]
    if torch.is_tensor(U):
        U_copies = U.repeat_interleave(k, dim=0)
    else:
        U_copies = np.repeat(np.atleast_2d(U), k, axis=0)
    model = sim.build(U_copies, 1)
    C = F * S * k
    copy = np.arange(C)
    season = (copy // (S * k)) * k + copy % k  # field f's season n
    idx = torch.as_tensor(season, device=data["inputs"].device)
    dates = data["dates"][:, season]  # (D, C)
    preds = []
    for t in range(D):
        if data["step_start"][t]:
            a = data["actions"][t][idx]
            model.apply_action(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
        drv = SimpleNamespace(**{key: data["weather"][t, idx, i] for i, key in enumerate(data["weather_vars"])})
        kin = TensorDict({key: data["inputs"][t, idx, i] for i, key in enumerate(sim.input_vars)})
        model.calc_rates(dates[t], drv, kin)
        model.integrate(dates[t], kin, 1.0)
        preds.append(model.get_output(sim.output_vars))
    return torch.stack(preds).reshape(D, F, S, k, -1).permute(1, 2, 0, 3, 4)


def field_losses(preds: torch.Tensor, data: dict, scale: torch.Tensor) -> torch.Tensor:
    """``masked_mse`` per field and start: preds (F, S, D, k, V) -> (F, S).

    ``data["mask"]`` is bool, or non-negative weights (bootstrap multiplicities): each
    sample's squared error counts ``weight`` times, and the count is the weight sum.
    """
    F, k = data["F"], data["k"]
    D = preds.shape[2]
    targets = data["targets"].reshape(D, F, k, -1).permute(1, 0, 2, 3)  # (F, D, k, V)
    w = data["mask"].reshape(D, F, k).permute(1, 0, 2).to(preds.dtype)  # (F, D, k)
    err = ((preds - targets[:, None]) / scale) ** 2
    wb = w[:, None, :, :, None]
    err = torch.where(wb > 0, err * wb, torch.zeros_like(err))  # never multiply a diverged error by 0
    count = w.sum(dim=(1, 2))  # (F,)
    loss = err.sum(dim=(2, 3, 4)) / (count[:, None] * preds.shape[-1])
    loss = torch.where(count[:, None] > 0, loss, torch.zeros_like(loss))
    return torch.where(torch.isfinite(loss), loss, torch.full_like(loss, float("inf")))


def adam_fit(
    sim: StfmSimulator,
    data: dict,
    starts: np.ndarray,
    init: np.ndarray,
    S: int,
    iters: int,
    lr: float,
    grad_clip: float,
    scale: torch.Tensor,
):
    """``wf_stfm_optim``'s Adam loop for F fields at once.

    starts (F * S, d) rows ``f * S + s``; init (F, d) incumbents (scored first, kept if
    nothing beats them). Returns best_u (F, d), best_f (F,), final z (F, S, d) and the
    evaluated candidates per field: list of (U (S, d), L (S,)) per iteration.
    """
    device = sim.device
    F = data["F"]
    loss_of = lambda U, n: field_losses(replay_fields(sim, data, U, n), data, scale)
    z = torch.tensor(_logit(starts), dtype=torch.float64, device=device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    evaluated = [[] for _ in range(F)]
    best_u = np.clip(np.asarray(init, dtype=np.float64), 0.0, 1.0).copy()
    with torch.no_grad():
        best_f = loss_of(best_u, 1)[:, 0].cpu().numpy().astype(np.float64)

    def track(U: np.ndarray, L: np.ndarray) -> None:
        U = U.reshape(F, S, -1)
        for f in range(F):
            evaluated[f].append((U[f].copy(), L[f].copy()))
            Lf = np.where(np.isfinite(L[f]), L[f], np.inf)
            j = int(np.argmin(Lf))
            if Lf[j] < best_f[f]:
                best_f[f], best_u[f] = float(Lf[j]), U[f, j]

    for _ in range(iters):
        opt.zero_grad()
        with torch.enable_grad():
            L = loss_of(torch.sigmoid(z), S)  # (F, S)
            torch.where(torch.isfinite(L), L, torch.zeros_like(L)).sum().backward()
        L = L.detach()
        track(torch.sigmoid(z).detach().cpu().numpy(), L.cpu().numpy())
        with torch.no_grad():
            g = z.grad
            g.copy_(torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
            g[~torch.isfinite(L).reshape(-1)] = 0.0
            norm = g.norm(dim=1, keepdim=True)
            g.mul_(torch.clamp(grad_clip / (norm + 1e-12), max=1.0))
        opt.step()
    U = torch.sigmoid(z).detach().cpu().numpy()
    with torch.no_grad():
        L = loss_of(U, S).cpu().numpy()
    track(U, L)
    return best_u, best_f, z.detach().cpu().numpy().reshape(F, S, -1), evaluated


class BatchedAdam:
    """``wf_stfm_optim`` Adam refit for ``num_fields`` independent fields at once."""

    def __init__(self, sim: StfmSimulator, optim_cfg, num_fields: int):
        if optim_cfg.name != "adam":
            raise ValueError(f"BatchedAdam implements optim.name=adam, got {optim_cfg.name!r}")
        if not optim_cfg.reset_moments:
            raise NotImplementedError("BatchedAdam supports reset_moments=True only")
        self.sim = sim
        self.cfg = optim_cfg
        self.E = num_fields
        self.S = max(1, int(optim_cfg.n_starts))
        self.dim = sim.space.dim
        self.scale = output_scale(sim.output_vars, sim.device)

    def reset(self, theta0: np.ndarray, seeds) -> None:
        """New fields: parameters ``theta0`` ((d,) or (E, d)) and one refit seed per field."""
        theta0 = np.asarray(theta0, dtype=np.float64)
        self.theta = np.clip(np.broadcast_to(theta0, (self.E, self.dim)).copy(), 0.0, 1.0)
        seeds = [int(s) for s in seeds]
        if len(seeds) != self.E:
            raise ValueError(f"Need {self.E} seeds, got {len(seeds)}")
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.particle_rngs = [np.random.default_rng([s, 1]) for s in seeds]
        self.z: list[np.ndarray | None] = [None] * self.E
        self.evaluated: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(self.E)]
        self.last_loss = np.full(self.E, np.nan)

    _STATE = ("theta", "rngs", "particle_rngs", "z", "evaluated", "last_loss")

    def state(self) -> dict:
        """Copy of everything ``fit`` and ``particles`` change (for env snapshots)."""
        import copy

        return copy.deepcopy({k: getattr(self, k) for k in self._STATE})

    def load_state(self, state: dict) -> None:
        import copy

        for k, v in copy.deepcopy(state).items():
            setattr(self, k, v)

    def _starts(self, f: int, init: np.ndarray) -> np.ndarray:
        if self.z[f] is None:
            U = np.clip(init + 0.1 * self.rngs[f].standard_normal((self.S, self.dim)), 0.0, 1.0)
        else:
            U = 1.0 / (1.0 + np.exp(-self.z[f]))
        U[0] = init
        return U

    def fit(self, datasets: list[StfmDataset]) -> np.ndarray:
        """Refit every field with samples on all of its data. Returns theta (E, d)."""
        if len(datasets) != self.E:
            raise ValueError(f"Need {self.E} datasets, got {len(datasets)}")
        active = [f for f in range(self.E) if datasets[f].num_observed > 0]
        if not active:
            return self.theta.copy()
        k = datasets[active[0]].num_seasons
        per_chunk = max(1, int(self.cfg.max_models) // (self.S * k))
        for i in range(0, len(active), per_chunk):
            fields = active[i : i + per_chunk]
            self._fit_chunk(fields, [datasets[f] for f in fields])
        return self.theta.copy()

    def _fit_chunk(self, fields: list[int], datasets: list[StfmDataset]) -> None:
        # rsl_rl collects rollouts under torch.inference_mode(): build the data and run Adam outside it
        with torch.inference_mode(False), torch.enable_grad():
            self._fit_chunk_grad(fields, datasets)

    def _fit_chunk_grad(self, fields: list[int], datasets: list[StfmDataset]) -> None:
        data = stack_fields(datasets, self.sim.device)
        init = self.theta[fields]  # (F, d)
        starts = np.concatenate([self._starts(f, init[j]) for j, f in enumerate(fields)])  # (F*S, d)
        best_u, best_f, zs, evaluated = adam_fit(
            self.sim, data, starts, init, self.S, self.cfg.iters, self.cfg.lr, self.cfg.grad_clip, self.scale
        )
        for j, f in enumerate(fields):
            self.z[f] = zs[j]
            self.theta[f] = best_u[j]
            self.last_loss[f] = best_f[j]
            self.evaluated[f] = evaluated[j]

    def particles(self, n: int, temperature: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Top-n evaluated candidates per field, weights softmax(-(L - min) / T).

        Returns thetas (P, E, d) and weights (P, E), P = n. Fields never refit get the
        current parameters plus small perturbations (equal weights); fields with fewer
        than n finite candidates repeat their best ones.
        """
        thetas = np.empty((n, self.E, self.dim))
        weights = np.empty((n, self.E))
        for f in range(self.E):
            if not self.evaluated[f]:
                U = np.clip(self.theta[f] + 0.1 * self.particle_rngs[f].standard_normal((n, self.dim)), 0.0, 1.0)
                U[0] = self.theta[f]
                thetas[:, f], weights[:, f] = U, 1.0 / n
                continue
            U = np.concatenate([u for u, _ in self.evaluated[f]])
            L = np.concatenate([loss for _, loss in self.evaluated[f]])
            finite = np.isfinite(L)
            U, L = U[finite], L[finite]
            order = np.argsort(L)[:n]
            order = np.resize(order, n)  # repeat the best if fewer than n
            U, L = U[order], L[order]
            T = temperature or (float(np.std(L)) or 1.0)
            w = np.exp(-(L - L.min()) / T)
            thetas[:, f], weights[:, f] = U, w / w.sum()
        return thetas, weights
