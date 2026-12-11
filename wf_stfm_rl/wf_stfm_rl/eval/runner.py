"""Run a budget policy for one meta-episode of fixed fields and summarize it per field.

Common random numbers: ``run_policy(..., episode=r)`` replays the same online years,
control seeds, potential years and refit seeds for every policy and estimator, so
differences between runs come from the sampling decisions and theta_hat only.

The eval budget caps each field's total samples over the K seasons: a season's budget is
clipped to the largest budget choice that fits in what is left.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from omegaconf import OmegaConf

from wf_stfm_rl.env.batched_refit import BatchedAdam

# name -> (belief.estimate, optim overrides)
ESTIMATORS = {
    "refit": ("refit", {}),  # the configured Adam (default.yaml: 50 iters x 16 starts)
    "refit_light": ("refit", {"iters": 10, "n_starts": 4}),  # the pre-M3 default
    "posterior_mean": ("posterior_mean", {}),
    "oracle": ("oracle", {}),
}


def configure_estimator(env, name: str, base_optim) -> None:
    """Point ``env`` at estimator ``name`` (takes effect at the next ``set_fixed``)."""
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown estimator {name!r}; choose from {list(ESTIMATORS)}")
    estimate, overrides = ESTIMATORS[name]
    env.estimate = estimate
    env.refit = BatchedAdam(env.stack.sim, OmegaConf.merge(base_optim, overrides), env.E)


@dataclass
class EpisodeResult:
    policy: str
    estimator: str
    episode: int
    labels: list
    samples: list  # (K, E) taken per season
    online_profit: list  # (K, E)
    phi: list  # (K, E) after each season's refit (-(V* - V(theta_hat)) on the potential years)
    phi0: list  # (E,) before any sample
    param_error: list  # (K, E) of theta_hat
    refit_param_error: list  # (K, E) of Adam's refit
    forecast_rmse: list | None  # (K, E)
    v_true: list | None  # (E,)
    seconds: float
    phase_seconds: dict  # reset + per-phase totals over the seasons
    lookahead_max_diff: float | None = None  # greedy: |look-ahead Phi - realized Phi| (0 = exact replay)

    def to_dict(self) -> dict:
        return asdict(self)


def _clip(n: np.ndarray, left: np.ndarray, choices: np.ndarray) -> np.ndarray:
    """Largest choice <= min(n, left) per field (choices include 0)."""
    cap = np.minimum(n, left)
    ok = choices[None, :] <= cap[:, None]
    return np.where(ok, choices[None, :], -1).max(axis=1)


def run_policy(
    env, policy, fields, episode: int, costs=None, budget: int | None = None, estimator: str = ""
) -> EpisodeResult:
    import time

    import torch

    t0 = time.time()
    env.set_fixed(fields, costs, episode=episode)
    phases = {"reset": time.time() - t0}
    phi0 = env.pot["phi"].copy()
    left = np.full(env.E, np.iinfo(np.int64).max if budget is None else int(budget))
    rec = {k: [] for k in ("samples", "online_profit", "phi", "param_error", "refit_param_error", "forecast_rmse")}
    v_true = None
    lookahead = None
    for _ in range(env.K):
        env.eval_budget_left = left.copy()
        n = _clip(np.asarray(policy(env), dtype=np.int64), left, env.choices)
        actions = torch.as_tensor(np.searchsorted(env.choices, n))[:, None]
        _, _, _, extras = env.step(actions)
        s = extras["season"]
        taken = np.asarray(s["samples"])
        for name, sec in s["seconds"].items():
            phases[name] = phases.get(name, 0.0) + sec
        left = left - taken
        rec["samples"].append(s["samples"])
        rec["online_profit"].append(s["online_profit"])
        rec["phi"].append(s["phi_after"])
        rec["param_error"].append(s["param_error_after"])
        rec["refit_param_error"].append(s["refit_param_error_after"])
        rec["forecast_rmse"].append(s.get("forecast_rmse_after"))
        v_true = s.get("v_true_after", v_true)
        if getattr(policy, "expected_phi", None) is not None:
            d = float(np.abs(np.asarray(s["phi_after"]) - policy.expected_phi).max())
            lookahead = d if lookahead is None else max(lookahead, d)
    env.eval_budget_left = None
    if any(x is None for x in rec["forecast_rmse"]):
        rec["forecast_rmse"] = None
    return EpisodeResult(
        policy=policy.name,
        estimator=estimator,
        episode=int(episode),
        labels=list(fields.labels),
        phi0=phi0.tolist(),
        v_true=v_true,
        seconds=time.time() - t0,
        phase_seconds=phases,
        lookahead_max_diff=lookahead,
        **rec,
    )


def run_day_policy(
    day_env, season_policy, day_policy, fields, episode: int, costs=None, estimator: str = ""
) -> EpisodeResult:
    """Deployment with a learned within-season allocator: ``season_policy`` picks each season's
    budget from the season env, ``day_policy`` (``LearnedPolicy`` of a day-level run, or any
    callable env -> (E,) {0, 1}) decides each day."""
    import time

    import torch

    t0 = time.time()
    day_env.budget_fn = lambda env: np.asarray(season_policy(env.outer), dtype=np.int64)
    day_env.set_fixed(fields, costs, episode=episode)
    outer = day_env.outer
    phi0 = outer.pot["phi"].copy()
    rec = {k: [] for k in ("samples", "online_profit", "phi", "param_error", "refit_param_error", "forecast_rmse")}
    v_true, phases = None, {"reset": time.time() - t0}
    for _ in range(outer.K):
        while True:
            act = day_policy.indices(day_env) if hasattr(day_policy, "indices") else np.asarray(day_policy(day_env))
            _, _, dones, extras = day_env.step(torch.as_tensor(act)[:, None])
            if bool(dones[0]):
                break
        s = extras["season"]
        for name, sec in s["seconds"].items():
            phases[name] = phases.get(name, 0.0) + sec
        rec["samples"].append(s["samples"])
        rec["online_profit"].append(s["online_profit"])
        rec["phi"].append(s["phi_after"])
        rec["param_error"].append(s["param_error_after"])
        rec["refit_param_error"].append(s["refit_param_error_after"])
        rec["forecast_rmse"].append(s.get("forecast_rmse_after"))
        v_true = s.get("v_true_after", v_true)
    if any(x is None for x in rec["forecast_rmse"]):
        rec["forecast_rmse"] = None
    name = f"{season_policy.name}+{getattr(day_policy, 'name', 'day')}"
    return EpisodeResult(
        policy=name,
        estimator=estimator,
        episode=int(episode),
        labels=list(fields.labels),
        phi0=phi0.tolist(),
        v_true=v_true,
        seconds=time.time() - t0,
        phase_seconds=phases,
        **rec,
    )


def summarize(results: list[dict], field_idx=None, costs=(0.0, 50.0, 200.0)) -> dict:
    """Mean over episodes and fields (``field_idx``: a subset of field columns)."""

    def arr(key):
        a = np.asarray([r[key] for r in results], dtype=np.float64)  # (R, K, E) or (R, E)
        return a if field_idx is None else a[..., field_idx]

    samples, profit, phi = arr("samples"), arr("online_profit"), arr("phi")
    total_samples = samples.sum(1)  # (R, E)
    total_profit = profit.sum(1)
    out = {
        "samples_per_season": float(samples.mean()),
        "total_samples": float(total_samples.mean()),
        "online_profit_per_season": float(profit.mean()),
        "final_regret": float(-phi[:, -1].mean()),
        "regret_by_season": (-phi.mean(axis=(0, 2))).tolist(),
        "param_error_by_season": arr("param_error").mean(axis=(0, 2)).tolist(),
        "refit_param_error_by_season": arr("refit_param_error").mean(axis=(0, 2)).tolist(),
        "online_profit_by_season": profit.mean(axis=(0, 2)).tolist(),
        "net_per_season": {
            f"{c:g}": float((total_profit - c * total_samples).mean() / samples.shape[1]) for c in costs
        },
        "episodes": len(results),
    }
    if results[0].get("forecast_rmse") is not None:
        out["forecast_rmse_by_season"] = arr("forecast_rmse").mean(axis=(0, 2)).tolist()
    return out
