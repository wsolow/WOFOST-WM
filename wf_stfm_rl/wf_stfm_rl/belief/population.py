"""Populations: weighted parameter sets per field, standing in for the posterior after a refit.

All vectors live in the unit fit space. A ``Population`` holds thetas (P, E, d) and
weights (P, E). Builders, chosen by ``belief.method``:

* ``topk``: the refit's best evaluated candidates, weights softmax(-(L - min) / T)
  (``BatchedAdam.particles``). Its spread follows the optimizer, not the data.
* ``likelihood``: self-normalized importance sampling. Candidates come from a fixed
  proposal q: a truncated normal around theta_hat (``local_frac``, ``local_std``) mixed
  with a broad one around the trained params (``proposal_std``). Each gets
  ``log w = -SSE / (2 obs_std^2) + log prior - log q``, where SSE is the sum of squared
  range-normalized errors over the field's samples (the masked loss times the sample
  count). The prior is a normal around the trained params (``prior_std``), truncated to
  the unit box; it only enters the weights, so any (prior_std, obs_std) reweights the
  same candidates.
  More samples sharpen the likelihood, so the population tightens as data accumulate.
  ``obs_std`` acts as the temperature and is tuned for coverage. P particles are drawn
  by systematic resampling.
  With ``incremental`` (``IncrementalLikelihoodBuilder``), each field's candidates are kept
  across seasons and only replayed on the new season, plus a fresh adaptive round.
* ``bootstrap``: P refits per field (Adam from theta_hat, ``bootstrap_iters`` steps) on
  the field's sample days resampled with replacement, run as one batched refit over
  E x P virtual fields. Equal weights.

Fields without samples get P draws from the prior (likelihood, bootstrap) or the refit's
fallback (topk).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.special import ndtr
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.optim.loss import output_scale

from wf_stfm_rl.env.batched_refit import BatchedAdam, adam_fit, field_losses, replay_fields, stack_fields

METHODS = ("topk", "likelihood", "bootstrap")


@dataclass
class Population:
    thetas: np.ndarray  # (P, E, d)
    weights: np.ndarray  # (P, E), sum to 1 over P
    point: np.ndarray | None = None  # (E, d) posterior mean before resampling (likelihood); None = mean()

    def posterior_mean(self) -> np.ndarray:
        return self.mean() if self.point is None else self.point

    def mean(self) -> np.ndarray:
        return (self.weights[..., None] * self.thetas).sum(0)

    def std(self) -> np.ndarray:
        return np.sqrt((self.weights[..., None] * (self.thetas - self.mean()) ** 2).sum(0))

    def spread(self) -> np.ndarray:
        """(E,) mean coordinate std."""
        return self.std().mean(-1)

    def quantiles(self, q) -> np.ndarray:
        return weighted_quantiles(self.thetas, self.weights, q)

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray]:
        return self.thetas, self.weights


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, q) -> np.ndarray:
    """values (P, E, d), weights (P, E) -> (len(q), E, d): left-continuous weighted quantiles."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    order = np.argsort(values, axis=0, kind="stable")
    v = np.take_along_axis(values, order, axis=0)
    w = np.take_along_axis(np.broadcast_to(weights[..., None], values.shape), order, axis=0)
    cw = np.cumsum(w, axis=0) / np.maximum(w.sum(0, keepdims=True), 1e-300)
    out = np.empty((len(q),) + values.shape[1:])
    for i, qi in enumerate(q):
        idx = (cw < qi - 1e-12).sum(axis=0)  # first index with cumulative weight >= q
        idx = np.minimum(idx, values.shape[0] - 1)
        out[i] = np.take_along_axis(v, idx[None], axis=0)[0]
    return out


def systematic_resample(weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """weights (C,) -> n indices."""
    c = np.cumsum(weights)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n)


# ---- truncated normals in the unit box ------------------------------------------------------
def sample_truncnorm(mean: np.ndarray, std, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws from N(mean, diag(std^2)) truncated to [0, 1]^d (per-coordinate rejection).

    ``mean`` is (d,) or (n, d) (one center per draw); ``std`` a scalar or (d,).
    """
    mean = np.asarray(mean, dtype=np.float64)
    shape = mean.shape if mean.ndim == 2 else (n,) + mean.shape
    mean = np.broadcast_to(mean, shape)
    std = np.broadcast_to(np.asarray(std, dtype=np.float64), shape)
    X = mean + std * rng.standard_normal(shape)
    bad = (X < 0) | (X > 1)
    for _ in range(1000):
        if not bad.any():
            break
        X[bad] = (mean + std * rng.standard_normal(shape))[bad]
        bad = (X < 0) | (X > 1)
    return np.clip(X, 0.0, 1.0)


def log_truncnorm(X, mean, std) -> np.ndarray:
    """log density of N(mean, diag(std^2)) truncated to the unit box, summed over the last axis.

    Broadcasts X, mean and std (scalar or per coordinate)."""
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    mean = torch.as_tensor(np.asarray(mean), dtype=torch.float64)
    std = torch.as_tensor(np.asarray(std, dtype=np.float64), dtype=torch.float64)
    z = (X - mean) / std
    logz = torch.log(ndtr((1 - mean) / std) - ndtr(-mean / std)).clamp_min(-700)
    logp = -0.5 * z**2 - torch.log(std * np.sqrt(2 * np.pi)) - logz
    return logp.sum(-1).numpy()


def log_kernel_mixture(X: np.ndarray, centers: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """log of the equal-weight mixture of truncated normals at ``centers`` (M, d), std ``bw`` (d,): X (N, d) -> (N,)."""
    lp = log_truncnorm(X[:, None, :], centers[None], bw)  # (N, M)
    return torch.logsumexp(torch.as_tensor(lp), dim=1).numpy() - np.log(len(centers))


# ---- builders -----------------------------------------------------------------------------------
class PopulationBuilder:
    def build(self, refit: BatchedAdam, datasets: list[StfmDataset], theta_hat: np.ndarray, rng) -> Population:
        raise NotImplementedError


class TopKBuilder(PopulationBuilder):
    def __init__(self, cfg):
        self.n, self.T = int(cfg.num_particles), cfg.temperature

    def build(self, refit, datasets, theta_hat, rng):
        return Population(*refit.particles(self.n, self.T))


@dataclass
class Candidates:
    U: np.ndarray  # (C, E, d)
    sse: np.ndarray  # (C, E) sum of squared normalized errors over the field's samples
    log_q: np.ndarray  # (C, E) proposal log density


class LikelihoodBuilder(PopulationBuilder):
    def __init__(self, cfg, sim, theta0: np.ndarray, max_models: int = 4096):
        self.cfg, self.sim = cfg, sim
        self.theta0 = np.clip(np.asarray(theta0, dtype=np.float64), 0.0, 1.0)
        self.n = int(cfg.num_particles)
        self.C = int(cfg.num_candidates)
        self.max_models = int(max_models)
        self.scale = output_scale(sim.output_vars, sim.device)

    def _sse(self, datasets: list[StfmDataset], U: np.ndarray) -> np.ndarray:
        """Sum of squared normalized errors over each field's samples: U (C, E, d) -> (C, E)."""
        C, E = U.shape[:2]
        sse = np.zeros((C, E))
        active = [e for e in range(E) if datasets[e].num_observed > 0]
        if not active:
            return sse
        k = datasets[active[0]].num_seasons
        per_chunk = max(1, self.max_models // (C * k))
        V = len(self.sim.output_vars)
        for i in range(0, len(active), per_chunk):
            fields = active[i : i + per_chunk]
            data = stack_fields([datasets[f] for f in fields], self.sim.device)
            Uc = np.concatenate([U[:, f] for f in fields])  # (F * C, d), rows f * C + c
            with torch.no_grad():
                L = field_losses(replay_fields(self.sim, data, Uc, C), data, self.scale).cpu().numpy()  # (F, C)
            counts = data["mask"].reshape(data["mask"].shape[0], len(fields), k).sum(dim=(0, 2)).cpu().numpy()
            for j, f in enumerate(fields):
                sse[:, f] = L[j] * counts[j] * V
        return sse

    def candidates(self, datasets: list[StfmDataset], theta_hat: np.ndarray, rng) -> Candidates:
        """Pooled candidates of all rounds, with the pooled proposal density (balance heuristic).

        Round 0: truncated normal around theta_hat (``local_frac``) + broad around theta0.
        Round r >= 1 (tempered, obs std ``adapt_sigmas[r-1]``): resample ``adapt_centers``
        centers from the pooled weights so far; draw from truncated normals at the centers
        (std = ``adapt_bandwidth`` x weighted std) + ``defensive_frac`` from the broad
        proposal. Fields without samples stop after round 0 (their posterior is the prior).
        """
        cfg, E, C = self.cfg, len(datasets), self.C
        d = self.theta0.shape[0]
        active = np.array([ds.num_observed > 0 for ds in datasets])
        a = int(round(cfg.local_frac * C)) / C
        n_local = int(round(a * C))
        U0 = np.empty((C, E, d))
        for e in range(E):
            U0[:n_local, e] = sample_truncnorm(theta_hat[e], cfg.local_std, n_local, rng)
            U0[n_local:, e] = sample_truncnorm(self.theta0, cfg.proposal_std, C - n_local, rng)

        def logq0(X, e):
            parts = []
            if a > 0:
                parts.append(np.log(a) + log_truncnorm(X, theta_hat[e], cfg.local_std))
            if a < 1:
                parts.append(np.log(1 - a) + log_truncnorm(X, self.theta0, cfg.proposal_std))
            return np.logaddexp.reduce(np.stack(parts), axis=0)

        rounds = [(U0, [lambda X, e=e: logq0(X, e) for e in range(E)])]
        U, sse = U0, self._sse(datasets, U0)
        log_q = np.stack([logq0(U0[:, e], e) for e in range(E)], axis=1)
        sigmas = list(cfg.adapt_sigmas) if active.any() else []
        for sigma in sigmas:
            w = self.weights(Candidates(U, sse, log_q), sigma)
            n_def = int(round(cfg.defensive_frac * C))
            Ur = np.empty((C, E, d))
            comps = []
            for e in range(E):
                idx = systematic_resample(w[:, e], int(cfg.adapt_centers), rng)
                centers = U[idx, e]
                mean = (w[:, e, None] * U[:, e]).sum(0)
                bw = np.maximum(cfg.adapt_bandwidth * np.sqrt((w[:, e, None] * (U[:, e] - mean) ** 2).sum(0)), 0.005)
                pick = centers[rng.integers(0, len(centers), C - n_def)]
                Ur[: C - n_def, e] = sample_truncnorm(pick, bw, C - n_def, rng)
                Ur[C - n_def :, e] = sample_truncnorm(self.theta0, cfg.proposal_std, n_def, rng)
                f = cfg.defensive_frac

                def logqr(X, centers=centers, bw=bw, f=f):
                    parts = [np.log(1 - f) + log_kernel_mixture(X, centers, bw)] if f < 1 else []
                    if f > 0:
                        parts.append(np.log(f) + log_truncnorm(X, self.theta0, cfg.proposal_std))
                    return np.logaddexp.reduce(np.stack(parts), axis=0)

                comps.append(logqr)
            rounds.append((Ur, comps))
            U = np.concatenate([U, Ur])
            sse = np.concatenate([sse, self._sse(datasets, Ur)])
            # pooled density of every candidate under every round so far (equal round sizes)
            log_q = np.stack(
                [
                    np.logaddexp.reduce(np.stack([qs[e](U[:, e]) for _, qs in rounds]), axis=0) - np.log(len(rounds))
                    for e in range(E)
                ],
                axis=1,
            )
        if sigmas and not active.all():
            # fields without samples: keep round-0 candidates only (give later rounds' copies zero weight)
            n0 = U0.shape[0]
            for e in np.flatnonzero(~active):
                U[n0:, e] = U0[np.arange(U.shape[0] - n0) % n0, e]
                log_q[:, e] = np.concatenate([logq0(U0[:, e], e)] + [np.full(U.shape[0] - n0, np.inf)])
        return Candidates(U, sse, log_q)

    def weights(self, c: Candidates, obs_std: float, prior_std: float | None = None) -> np.ndarray:
        log_prior = log_truncnorm(c.U, self.theta0, prior_std or self.cfg.prior_std)
        logw = -c.sse / (2 * obs_std**2) + log_prior - c.log_q
        logw = np.where(np.isfinite(logw), logw, -np.inf)
        logw = logw - logw.max(axis=0, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=0, keepdims=True)

    @staticmethod
    def ess(w: np.ndarray) -> np.ndarray:
        return 1.0 / (w**2).sum(axis=0)

    def build(self, refit, datasets, theta_hat, rng):
        c = self.candidates(datasets, theta_hat, rng)
        w = self.weights(c, self.cfg.obs_std)
        self.last_ess = self.ess(w)
        E = w.shape[1]
        thetas = np.stack([c.U[systematic_resample(w[:, e], self.n, rng), e] for e in range(E)], axis=1)
        point = (w[..., None] * c.U).sum(0)  # all weighted candidates: no resampling noise
        return Population(thetas, np.full((self.n, E), 1.0 / self.n), point)


@dataclass
class _Round:
    """One proposal round of a field's pool: candidates, their summed SSE over the field's data
    so far, and the proposal they were drawn from (data, not closures: pools are deep-copied
    with env snapshots).

    ``comp``: ("local", center (d,), a): a TN(center, local_std) + (1 - a) TN(theta0, proposal_std)
    (round 0), or ("adapt", centers (M, d), bw (d,), f): (1 - f) kernel mixture + f TN(theta0, proposal_std).
    """

    U: np.ndarray  # (C, d)
    sse: np.ndarray  # (C,)
    comp: tuple


@dataclass
class _Pool:
    rounds: list  # [_Round], oldest first
    seen: list  # the field's Trajectories the SSE covers, in order (identity-checked)
    had_data: bool  # SSE covers at least one sample (else: a prior-only pool)


class IncrementalLikelihoodBuilder(LikelihoodBuilder):
    """``likelihood`` with a candidate pool carried across seasons (``belief.incremental``).

    The SSE of a candidate is a sum over seasons, so after a season each field's pooled
    candidates are replayed on the new season only and its SSE added (exact). Then
    ``incremental_rounds`` fresh adaptive rounds of ``round_candidates`` candidates (std
    ``adapt_sigmas[-1]``, drawn around the current weighted pool) are replayed on all of the
    field's data, and only the newest ``pool_rounds`` rounds are kept. The importance weights
    use the balance heuristic over the kept rounds (each an independent draw from a known
    proposal; mixture weights by round size), so they stay valid as rounds come and go.

    A field gets the full build of ``LikelihoodBuilder`` (round 0 + every tempered adaptive
    round) when it has no pool, when its data are not the pool's data plus new seasons (a new
    meta-episode, ``season.data_window`` dropping a season, a restored snapshot), or at its first
    samples (the prior-only pool would be a poor proposal for the first posterior).
    """

    def __init__(self, cfg, sim, theta0: np.ndarray, max_models: int = 4096):
        super().__init__(cfg, sim, theta0, max_models)
        self.C_round = int(cfg.get("round_candidates") or self.C)
        self.n_rounds = int(cfg.get("incremental_rounds", 1))
        self.keep = max(1, int(cfg.get("pool_rounds", 4)))
        self.pools: list[_Pool | None] = []
        self.last_mode: list[str] = []  # per field: fresh | update (diagnostics, tests)

    # ---- state (env snapshots) --------------------------------------------------------------
    def reset(self) -> None:
        self.pools = []

    def state(self) -> dict:
        return {"pools": self.pools}

    def load_state(self, state: dict) -> None:
        self.pools = state["pools"]

    # ---- proposal densities -----------------------------------------------------------------
    def _log_comp(self, comp: tuple, X: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        broad = lambda: log_truncnorm(X, self.theta0, cfg.proposal_std)
        if comp[0] == "local":
            _, center, a = comp
            parts = []
            if a > 0:
                parts.append(np.log(a) + log_truncnorm(X, center, cfg.local_std))
            if a < 1:
                parts.append(np.log(1 - a) + broad())
            return np.logaddexp.reduce(np.stack(parts), axis=0)
        _, centers, bw, f = comp
        parts = [np.log(1 - f) + log_kernel_mixture(X, centers, bw)] if f < 1 else []
        if f > 0:
            parts.append(np.log(f) + broad())
        return np.logaddexp.reduce(np.stack(parts), axis=0)

    def _pool_arrays(self, pool: _Pool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """U (N, d), sse (N,), pooled log q (N,): size-weighted mixture of the kept rounds."""
        U = np.concatenate([r.U for r in pool.rounds])
        sse = np.concatenate([r.sse for r in pool.rounds])
        sizes = np.array([len(r.U) for r in pool.rounds], dtype=np.float64)
        logs = np.stack([np.log(n / sizes.sum()) + self._log_comp(r.comp, U) for n, r in zip(sizes, pool.rounds)])
        return U, sse, np.logaddexp.reduce(logs, axis=0)

    def _pool_weights(self, pool: _Pool, sigma: float) -> tuple[np.ndarray, np.ndarray]:
        U, sse, log_q = self._pool_arrays(pool)
        w = self.weights(Candidates(U[:, None], sse[:, None], log_q[:, None]), sigma)[:, 0]
        return U, w

    # ---- rounds -----------------------------------------------------------------------------
    def _round0(self, e: int, theta_hat: np.ndarray, rng) -> tuple[np.ndarray, tuple]:
        cfg, C = self.cfg, self.C
        a = int(round(cfg.local_frac * C)) / C
        n_local = int(round(a * C))
        U = np.empty((C, self.theta0.shape[0]))
        U[:n_local] = sample_truncnorm(theta_hat[e], cfg.local_std, n_local, rng)
        U[n_local:] = sample_truncnorm(self.theta0, cfg.proposal_std, C - n_local, rng)
        return U, ("local", np.asarray(theta_hat[e], dtype=np.float64).copy(), a)

    def _adapt_round(self, pool: _Pool, sigma: float, C: int, rng) -> tuple[np.ndarray, tuple]:
        cfg = self.cfg
        U, w = self._pool_weights(pool, sigma)
        idx = systematic_resample(w, int(cfg.adapt_centers), rng)
        centers = U[idx]
        mean = (w[:, None] * U).sum(0)
        bw = np.maximum(cfg.adapt_bandwidth * np.sqrt((w[:, None] * (U - mean) ** 2).sum(0)), 0.005)
        n_def = int(round(cfg.defensive_frac * C))
        pick = centers[rng.integers(0, len(centers), C - n_def)]
        Ur = np.empty((C, U.shape[1]))
        Ur[: C - n_def] = sample_truncnorm(pick, bw, C - n_def, rng)
        Ur[C - n_def :] = sample_truncnorm(self.theta0, cfg.proposal_std, n_def, rng)
        return Ur, ("adapt", centers, bw, float(cfg.defensive_frac))

    def _sse_groups(self, datasets: list[StfmDataset], U: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """SSE of candidates U[e] (C_e, d) on datasets[e], batched over fields with the same
        candidate count and season count. Fields without samples get 0."""
        out = {e: np.zeros(len(u)) for e, u in U.items()}
        groups: dict[tuple, list[int]] = {}
        for e, u in U.items():
            if datasets[e].num_observed > 0:
                groups.setdefault((len(u), datasets[e].num_seasons), []).append(e)
        for (C, _), fields in groups.items():
            stacked = np.stack([U[e] for e in fields], axis=1)  # (C, F, d)
            sse = self._sse([datasets[e] for e in fields], stacked)  # (C, F)
            for j, e in enumerate(fields):
                out[e] = sse[:, j]
        return out

    # ---- candidates ---------------------------------------------------------------------------
    def candidates(self, datasets: list[StfmDataset], theta_hat: np.ndarray, rng) -> Candidates:
        """Update every field's pool with its data and return the pooled candidates.

        Fields' pools can differ in size: the returned arrays are padded to the largest pool
        with zero-weight copies (log q = +inf), which ``weights`` maps to weight 0."""
        E = len(datasets)
        if len(self.pools) != E:
            self.pools = [None] * E
        has = np.array([ds.num_observed > 0 for ds in datasets])
        fresh, update = [], []
        for e, ds in enumerate(datasets):
            pool = self.pools[e]
            prefix = (
                pool is not None
                and len(pool.seen) <= len(ds.trajs)
                and all(a is b for a, b in zip(pool.seen, ds.trajs))
                and (pool.had_data or not has[e])
            )
            (update if prefix else fresh).append(e)
        self.last_mode = ["update" if e in update else "fresh" for e in range(E)]

        # fresh fields: round 0, then the tempered adaptive rounds if they have samples
        if fresh:
            r0 = {e: self._round0(e, theta_hat, rng) for e in fresh}
            sse = self._sse_groups(datasets, {e: r0[e][0] for e in fresh})
            for e in fresh:
                self.pools[e] = _Pool([_Round(r0[e][0], sse[e], r0[e][1])], list(datasets[e].trajs), bool(has[e]))
            for sigma in list(self.cfg.adapt_sigmas):
                active = [e for e in fresh if has[e]]
                if not active:
                    break
                rounds = {e: self._adapt_round(self.pools[e], sigma, self.C, rng) for e in active}
                sse = self._sse_groups(datasets, {e: rounds[e][0] for e in active})
                for e in active:
                    self.pools[e].rounds.append(_Round(rounds[e][0], sse[e], rounds[e][1]))

        # updated fields: old candidates on the new seasons only, then fresh adaptive rounds
        if update:
            new_data, cand = {}, {}
            for e in update:
                pool = self.pools[e]
                tail = datasets[e].trajs[len(pool.seen) :]
                if not tail:
                    continue
                ds = StfmDataset(self.sim.input_vars, self.sim.output_vars)
                for t in tail:
                    ds.add(t)
                new_data[e] = ds
                cand[e] = np.concatenate([r.U for r in pool.rounds])
            if new_data:
                padded = [new_data.get(e, datasets[e]) for e in range(E)]
                sse = self._sse_groups(padded, cand)
                for e in cand:
                    pool = self.pools[e]
                    i = 0
                    for r in pool.rounds:
                        r.sse = r.sse + sse[e][i : i + len(r.U)]
                        i += len(r.U)
                    pool.seen = list(datasets[e].trajs)
                    pool.had_data = bool(has[e])
            active = [e for e in cand if new_data[e].num_observed > 0]  # no new samples: posterior unchanged
            sigma = float(list(self.cfg.adapt_sigmas)[-1]) if len(self.cfg.adapt_sigmas) else float(self.cfg.obs_std)
            for _ in range(self.n_rounds if active else 0):
                rounds = {e: self._adapt_round(self.pools[e], sigma, self.C_round, rng) for e in active}
                sse = self._sse_groups(datasets, {e: rounds[e][0] for e in active})
                for e in active:
                    self.pools[e].rounds.append(_Round(rounds[e][0], sse[e], rounds[e][1]))
            for e in active:
                self.pools[e].rounds = self.pools[e].rounds[-self.keep :]

        arrays = [self._pool_arrays(self.pools[e]) for e in range(E)]
        N = max(len(a[0]) for a in arrays)
        d = self.theta0.shape[0]
        U = np.empty((N, E, d))
        sse = np.zeros((N, E))
        log_q = np.full((N, E), np.inf)
        for e, (u, s, q) in enumerate(arrays):
            n = len(u)
            U[:n, e], sse[:n, e], log_q[:n, e] = u, s, q
            if n < N:
                U[n:, e] = u[np.arange(N - n) % n]
        return Candidates(U, sse, log_q)


class BootstrapBuilder(PopulationBuilder):
    def __init__(self, cfg, optim_cfg, sim, theta0: np.ndarray):
        self.cfg, self.optim_cfg, self.sim = cfg, optim_cfg, sim
        self.theta0 = np.clip(np.asarray(theta0, dtype=np.float64), 0.0, 1.0)
        self.B = int(cfg.num_particles)
        self.scale = output_scale(sim.output_vars, sim.device)

    def _virtual_data(self, data: dict, F: int, k: int, rng) -> dict:
        """B copies of every field's seasons, field-major (f, b), with resampled day weights."""
        B = self.B
        D = data["mask"].shape[0]
        season = np.array([f * k + n for f in range(F) for _ in range(B) for n in range(k)])
        idx = torch.as_tensor(season, device=data["inputs"].device)
        mask = data["mask"].reshape(D, F, k).cpu().numpy()
        weights = np.zeros((D, F, B, k), dtype=np.float32)
        for f in range(F):
            days = np.argwhere(mask[:, f])  # (n_obs, 2): (day, season)
            for b in range(B):
                counts = rng.multinomial(len(days), np.full(len(days), 1.0 / len(days)))
                weights[days[:, 0], f, b, days[:, 1]] = counts
        return {
            "inputs": data["inputs"][:, idx],
            "weather": data["weather"][:, idx],
            "weather_vars": data["weather_vars"],
            "actions": data["actions"][:, idx],
            "step_start": data["step_start"],
            "dates": data["dates"][:, season],
            "targets": data["targets"][:, idx],
            "truth": data["truth"][:, idx],
            "mask": torch.as_tensor(weights.reshape(D, F * B * k), device=data["inputs"].device),
            "F": F * B,
            "k": k,
        }

    def build(self, refit, datasets, theta_hat, rng):
        with torch.inference_mode(False), torch.enable_grad():  # Adam under rsl_rl's inference_mode
            return self._build(refit, datasets, theta_hat, rng)

    def _build(self, refit, datasets, theta_hat, rng):
        E, B = len(datasets), self.B
        thetas = np.empty((B, E, self.theta0.shape[0]))
        active = [e for e in range(E) if datasets[e].num_observed > 0]
        for e in range(E):
            if e not in active:
                thetas[:, e] = sample_truncnorm(self.theta0, self.cfg.prior_std, B, rng)
        if active:
            k = datasets[active[0]].num_seasons
            per_chunk = max(1, int(self.optim_cfg.max_models) // (B * k))
            for i in range(0, len(active), per_chunk):
                fields = active[i : i + per_chunk]
                data = self._virtual_data(
                    stack_fields([datasets[f] for f in fields], self.sim.device), len(fields), k, rng
                )
                init = np.repeat(np.asarray(theta_hat)[fields], B, axis=0)  # (F * B, d)
                best_u, *_ = adam_fit(
                    self.sim,
                    data,
                    init.copy(),
                    init,
                    1,
                    int(self.cfg.bootstrap_iters),
                    self.optim_cfg.lr,
                    self.optim_cfg.grad_clip,
                    self.scale,
                )
                best_u = best_u.reshape(len(fields), B, -1)
                for j, f in enumerate(fields):
                    thetas[:, f] = best_u[j]
        return Population(thetas, np.full((B, E), 1.0 / B))


def build_population_builder(cfg, optim_cfg, sim, theta0) -> PopulationBuilder:
    if cfg.method == "topk":
        return TopKBuilder(cfg)
    if cfg.method == "likelihood":
        cls = IncrementalLikelihoodBuilder if cfg.get("incremental", False) else LikelihoodBuilder
        return cls(cfg, sim, theta0, cfg.get("max_models") or optim_cfg.max_models)
    if cfg.method == "bootstrap":
        return BootstrapBuilder(cfg, optim_cfg, sim, theta0)
    raise ValueError(f"Unknown belief.method {cfg.method!r}; choose from {METHODS}")
