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
    early_stop_tol: float | None = None,
    early_stop_patience: int = 5,
):
    """``wf_stfm_optim``'s Adam loop for F fields at once.

    starts (F * S, d) rows ``f * S + s``; init (F, d) incumbents (scored first, kept if
    nothing beats them). Returns best_u (F, d), best_f (F,), final z (F, S, d), the
    evaluated candidates per field (list of (U (S, d), L (S,)) per iteration), the final
    iterates' losses (F, S) and the number of iterations run.

    ``early_stop_tol``: stop once no field's best loss improved by more than this relative
    amount over the last ``early_stop_patience`` iterations (None: run all ``iters``).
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

    stop = EarlyStop(early_stop_tol, early_stop_patience)
    n_iter = 0
    for _ in range(iters):
        if stop(best_f):
            break
        n_iter += 1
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
    return best_u, best_f, z.detach().cpu().numpy().reshape(F, S, -1), evaluated, L.reshape(F, S), n_iter


class EarlyStop:
    """Called with the best losses (F,) before each iteration; True once every field has stalled:
    relative improvement <= ``tol`` over the last ``patience`` iterations. ``tol`` None: never."""

    def __init__(self, tol: float | None, patience: int):
        self.tol, self.patience = tol, max(1, int(patience))
        self.history: list[np.ndarray] = []

    def __call__(self, best_f: np.ndarray) -> bool:
        if self.tol is None:
            return False
        self.history.append(np.asarray(best_f, dtype=np.float64).copy())
        if len(self.history) <= self.patience:
            return False
        old, new = self.history[-self.patience - 1], self.history[-1]
        with np.errstate(invalid="ignore"):
            gain = (old - new) / np.maximum(np.abs(old), 1e-12)
        gain = np.nan_to_num(gain, nan=0.0, posinf=np.inf)  # both inf: no progress
        gain = np.where(~np.isfinite(old) & np.isfinite(new), np.inf, gain)  # became finite: progress
        return bool((gain <= self.tol).all())


def build_refit(sim: StfmSimulator, optim_cfg, num_fields: int):
    """The batched refit named by ``optim.name``: adam (``BatchedAdam``) | lm (``BatchedLM``)."""
    name = str(optim_cfg.name)
    if name == "adam":
        return BatchedAdam(sim, optim_cfg, num_fields)
    if name == "lm":
        return BatchedLM(sim, optim_cfg, num_fields)
    raise ValueError(f"wf_stfm_rl refits with optim.name adam or lm, got {name!r}")


class BatchedAdam:
    """``wf_stfm_optim`` Adam refit for ``num_fields`` independent fields at once."""

    NAME = "adam"

    def __init__(self, sim: StfmSimulator, optim_cfg, num_fields: int):
        if optim_cfg.name != self.NAME:
            raise ValueError(f"{type(self).__name__} implements optim.name={self.NAME}, got {optim_cfg.name!r}")
        if self.NAME == "adam" and not optim_cfg.reset_moments:
            raise NotImplementedError("BatchedAdam supports reset_moments=True only")
        self.sim = sim
        self.cfg = optim_cfg
        self.E = num_fields
        self.S = max(1, int(optim_cfg.n_starts))
        self.S_warm = max(1, int(optim_cfg.get("warm_starts") or self.S))
        self.iters = int(optim_cfg.iters)
        self.iters_warm = int(optim_cfg.get("warm_iters") if optim_cfg.get("warm_iters") is not None else self.iters)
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
        self.z_loss: list[np.ndarray | None] = [None] * self.E  # final loss of each start's iterate
        self.evaluated: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(self.E)]
        self.last_loss = np.full(self.E, np.nan)
        self.last_iters = np.zeros(self.E, dtype=np.int64)  # iterations run in the field's last refit

    _STATE = ("theta", "rngs", "particle_rngs", "z", "z_loss", "evaluated", "last_loss", "last_iters")

    def state(self) -> dict:
        """Copy of everything ``fit`` and ``particles`` change (for env snapshots)."""
        import copy

        return copy.deepcopy({k: getattr(self, k) for k in self._STATE})

    def load_state(self, state: dict) -> None:
        import copy

        for k, v in copy.deepcopy(state).items():
            setattr(self, k, v)

    def _starts(self, f: int, init: np.ndarray, S: int) -> np.ndarray:
        """S starts of field f: start 0 is the incumbent ``init``. Cold (first refit): the others
        are random around it. Warm: the previous refit's final iterates; with fewer warm starts
        than before, the best S - 1 of them (by final loss)."""
        if self.z[f] is None:
            U = np.clip(init + 0.1 * self.rngs[f].standard_normal((S, self.dim)), 0.0, 1.0)
        else:
            U = 1.0 / (1.0 + np.exp(-self.z[f]))
            if S != len(U):
                loss = self.z_loss[f] if self.z_loss[f] is not None else np.zeros(len(U))
                order = np.argsort(np.where(np.isfinite(loss), loss, np.inf), kind="stable")
                U = np.concatenate([init[None], U[order[: S - 1]]])
                if len(U) < S:  # fewer previous iterates than starts: repeat the best
                    U = np.concatenate([U, np.resize(U[1:] if len(U) > 1 else U, (S - len(U), self.dim))])
        U = U.copy()
        U[0] = init
        return U

    def fit(self, datasets: list[StfmDataset]) -> np.ndarray:
        """Refit every field with samples on all of its data. Returns theta (E, d).

        Fields refit for the first time (cold) and those refit before (warm) run as separate
        batched chunks, each with its own starts and iterations (``RlOptimCfg``)."""
        if len(datasets) != self.E:
            raise ValueError(f"Need {self.E} datasets, got {len(datasets)}")
        active = [f for f in range(self.E) if datasets[f].num_observed > 0]
        if not active:
            return self.theta.copy()
        k = datasets[active[0]].num_seasons
        cold = [f for f in active if self.z[f] is None]
        warm = [f for f in active if self.z[f] is not None]
        for group, S, iters in ((cold, self.S, self.iters), (warm, self.S_warm, self.iters_warm)):
            per_chunk = max(1, int(self.cfg.max_models) // (self._copies_per_start() * S * k))
            for i in range(0, len(group), per_chunk):
                fields = group[i : i + per_chunk]
                self._fit_chunk(fields, [datasets[f] for f in fields], S, iters)
        return self.theta.copy()

    def _copies_per_start(self) -> int:
        """STFM copies per start and season in one replay (chunking by ``max_models``)."""
        return 1

    def _fit_chunk(self, fields: list[int], datasets: list[StfmDataset], S: int, iters: int) -> None:
        # rsl_rl collects rollouts under torch.inference_mode(): build the data and run Adam outside it
        with torch.inference_mode(False), torch.enable_grad():
            self._fit_chunk_grad(fields, datasets, S, iters)

    def _fit_chunk_grad(self, fields: list[int], datasets: list[StfmDataset], S: int, iters: int) -> None:
        data = stack_fields(datasets, self.sim.device)
        init = self.theta[fields]  # (F, d)
        starts = np.concatenate([self._starts(f, init[j], S) for j, f in enumerate(fields)])  # (F*S, d)
        best_u, best_f, zs, evaluated, final_loss, n_iter = adam_fit(
            self.sim,
            data,
            starts,
            init,
            S,
            iters,
            self.cfg.lr,
            self.cfg.grad_clip,
            self.scale,
            self.cfg.get("early_stop_tol"),
            int(self.cfg.get("early_stop_patience", 5)),
        )
        self._store(fields, best_u, best_f, zs, evaluated, final_loss, n_iter)

    def _store(self, fields, best_u, best_f, zs, evaluated, final_loss, n_iter) -> None:
        for j, f in enumerate(fields):
            self.z[f] = zs[j]
            self.z_loss[f] = np.asarray(final_loss[j], dtype=np.float64)
            self.theta[f] = best_u[j]
            self.last_loss[f] = best_f[j]
            self.evaluated[f] = evaluated[j]
            self.last_iters[f] = n_iter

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


# ---- Levenberg-Marquardt ---------------------------------------------------------------------------
_ZMAX = float(_logit(np.array([1 - _EPS]))[0])  # logit range of the clipped unit box


def masked_residuals(preds: torch.Tensor, data: dict, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted normalized residuals per field and copy: preds (F, S, D, k, V) -> r (F, S, D*k*V)
    (0 off the samples) and the count (F,) of ``field_losses``: loss = |r|^2 / (count * V)."""
    F, k = data["F"], data["k"]
    S, D, V = preds.shape[1], preds.shape[2], preds.shape[-1]
    targets = data["targets"].reshape(D, F, k, -1).permute(1, 0, 2, 3)[:, None]  # (F, 1, D, k, V)
    w = data["mask"].reshape(D, F, k).permute(1, 0, 2).to(preds.dtype)[:, None, :, :, None]  # (F, 1, D, k, 1)
    r = torch.where(w > 0, (preds - targets) / scale * w.sqrt(), torch.zeros_like(preds))
    count = w.sum(dim=(1, 2, 3, 4))  # (F,)
    return r.reshape(F, S, D * k * V), count


def lm_fit(
    sim: StfmSimulator,
    data: dict,
    starts: np.ndarray,
    init: np.ndarray,
    S: int,
    iters: int,
    scale: torch.Tensor,
    lambda0: float = 1e-2,
    up: float = 10.0,
    down: float = 0.3,
    fd_step: float = 1e-3,
    eps: float = 1e-9,
    max_step: float = 2.0,
    early_stop_tol: float | None = None,
    early_stop_patience: int = 5,
):
    """Levenberg-Marquardt for F fields x S starts at once, in logit space (u = sigmoid(z)).

    Same contract as ``adam_fit`` (starts (F * S, d) rows ``f * S + s``, incumbents ``init``
    (F, d) kept unless beaten; returns best_u, best_f, final z (F, S, d), evaluated candidates,
    final losses (F, S), iterations). One batched, gradient-free replay per iteration: every
    start's trial point plus its d forward-difference neighbours (step ``fd_step`` in z). An
    improving trial is accepted (its Jacobian comes with it, lambda x ``down``); a worse one is
    dropped (lambda x ``up``). Steps solve (J^T J + lambda diag(J^T J) + eps I) delta = -J^T r,
    each coordinate capped at ``max_step``.
    """
    F = data["F"]
    d = starts.shape[1]
    dev = sim.device
    evaluated = [[] for _ in range(F)]
    best_u = np.clip(np.asarray(init, dtype=np.float64), 0.0, 1.0).copy()
    with torch.no_grad():
        best_f = field_losses(replay_fields(sim, data, best_u, 1), data, scale)[:, 0].cpu().numpy().astype(np.float64)

    def track(U: np.ndarray, L: np.ndarray) -> None:
        U = U.reshape(F, S, -1)
        for f in range(F):
            evaluated[f].append((U[f].copy(), L[f].copy()))
            Lf = np.where(np.isfinite(L[f]), L[f], np.inf)
            j = int(np.argmin(Lf))
            if Lf[j] < best_f[f]:
                best_f[f], best_u[f] = float(Lf[j]), U[f, j]

    def probe(z: torch.Tensor):
        """Loss (F, S), residuals (F, S, N) and Jacobian (F, S, N, d) at z (F, S, d)."""
        eye = torch.eye(d, dtype=z.dtype, device=z.device) * fd_step
        zz = torch.cat([z[:, :, None], z[:, :, None] + eye], dim=2)  # (F, S, d+1, d)
        U = torch.sigmoid(zz).reshape(F * S * (d + 1), d).cpu().numpy()
        with torch.no_grad():
            preds = replay_fields(sim, data, U, S * (d + 1)).to(torch.float64)  # (F, S(d+1), D, k, V)
        r, count = masked_residuals(preds, data, scale.to(torch.float64))
        r = r.reshape(F, S, d + 1, -1)
        r0 = r[:, :, 0]
        J = ((r[:, :, 1:] - r0[:, :, None]) / fd_step).permute(0, 1, 3, 2)  # (F, S, N, d)
        V = preds.shape[-1]
        L = (r0**2).sum(-1) / (count[:, None] * V)
        L = torch.where(count[:, None] > 0, L, torch.zeros_like(L))
        ok = torch.isfinite(L) & torch.isfinite(J).all(dim=(2, 3))
        L = torch.where(ok, L, torch.full_like(L, float("inf")))
        return L, torch.nan_to_num(r0), torch.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)

    z = torch.as_tensor(_logit(starts), dtype=torch.float64, device=dev).reshape(F, S, d)
    L, r, J = probe(z)
    track(torch.sigmoid(z).cpu().numpy(), L.cpu().numpy())
    lam = torch.full((F, S), float(lambda0), dtype=torch.float64, device=dev)
    stop = EarlyStop(early_stop_tol, early_stop_patience)
    eye = torch.eye(d, dtype=torch.float64, device=dev)
    n_iter = 0
    for _ in range(iters):
        if stop(best_f):
            break
        n_iter += 1
        A = J.transpose(-1, -2) @ J  # (F, S, d, d)
        g = (J.transpose(-1, -2) @ r[..., None])[..., 0]  # (F, S, d)
        diag = torch.diagonal(A, dim1=-2, dim2=-1)
        M = A + lam[..., None, None] * torch.diag_embed(diag) + eps * eye
        delta = torch.linalg.solve(M, -g[..., None])[..., 0]
        delta = torch.nan_to_num(delta).clamp(-max_step, max_step)
        z_try = (z + delta).clamp(-_ZMAX, _ZMAX)
        L_try, r_try, J_try = probe(z_try)
        track(torch.sigmoid(z_try).cpu().numpy(), L_try.cpu().numpy())
        better = L_try < L  # inf never wins
        b = better[..., None]
        z = torch.where(b, z_try, z)
        r = torch.where(b, r_try, r)
        J = torch.where(b[..., None], J_try, J)
        L = torch.where(better, L_try, L)
        lam = torch.where(better, lam * down, lam * up).clamp(1e-12, 1e12)
    return best_u, best_f, z.cpu().numpy(), evaluated, L.cpu().numpy(), n_iter


class BatchedLM(BatchedAdam):
    """Levenberg-Marquardt refit (``optim.name: lm``) with ``BatchedAdam``'s interface, starts,
    warm-start schedule, early stopping and candidate tracking (``lm_fit``)."""

    NAME = "lm"

    def _copies_per_start(self) -> int:
        return self.dim + 1  # trial point + forward-difference neighbours

    def _fit_chunk(self, fields: list[int], datasets: list[StfmDataset], S: int, iters: int) -> None:
        cfg = self.cfg
        data = stack_fields(datasets, self.sim.device)
        init = self.theta[fields]
        starts = np.concatenate([self._starts(f, init[j], S) for j, f in enumerate(fields)])
        out = lm_fit(
            self.sim,
            data,
            starts,
            init,
            S,
            iters,
            self.scale,
            float(cfg.get("lm_lambda0", 1e-2)),
            float(cfg.get("lm_up", 10.0)),
            float(cfg.get("lm_down", 0.3)),
            float(cfg.get("lm_fd_step", 1e-3)),
            float(cfg.get("lm_eps", 1e-9)),
            float(cfg.get("lm_max_step", 2.0)),
            cfg.get("early_stop_tol"),
            int(cfg.get("early_stop_patience", 5)),
        )
        self._store(fields, *out)
