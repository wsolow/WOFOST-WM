"""Policy performance and STFM accuracy for one parameter set, per evaluation year.

Mirrors ``StfmEnv.evaluate`` (same rollouts and the same replayed ``forecast_rmse_<var>``, so the means
match the optimization runs' eval records) and adds per-year values, the signed forecast bias, and a
reseed before every set so every set sees the same policy noise.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
import torch

from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.env import StfmEnv
from wf_stfm_optim.optim.loss import output_scale


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


@torch.no_grad()
def evaluate_params(
    evaluator: StfmEnv, policy, theta: np.ndarray, years: Sequence[int], n_episodes: int, seed: int | None = 0
) -> dict:
    """Run the policy with STFM params ``theta`` on ``years`` (one env per year), ``n_episodes`` times.

    Returns the ``StfmEnv.evaluate`` metrics (``profit``, ``profit_std``, ``yield``, ``n_applied``, ``w_applied``,
    ``forecast_rmse_<var>``) plus ``forecast_bias_<var>`` (mean signed error, range-normalized) and per-year
    lists ``profit_per_year``, ``forecast_rmse_<var>_per_year``, ``forecast_bias_<var>_per_year`` (mean over
    episodes, in ``years`` order).
    """
    if seed is not None:
        seed_all(int(seed))
    theta = np.asarray(theta, dtype=np.float64)
    evaluator.set_stfm_params(theta)
    out_vars = evaluator.output_vars
    scale = output_scale(out_vars, evaluator.sim.device)
    profit, yld, n_app, w_app = [], [], [], []
    rmse_year, bias_year, rmse, bias = [], [], [], []  # (episodes, N, V) / (episodes, V)
    for _ in range(n_episodes):
        traj = evaluator.run_episode(policy, years)
        profit.append(traj.profits.sum(axis=0))  # (N,)
        if "WSO" in traj.crop_vars:
            yld.append(float(traj.crop_values(["WSO"])[..., 0].max(axis=0).mean()))
        n_app.append(float(traj.actions_applied[..., 0].sum(axis=0).mean()))
        w_app.append(float(traj.actions_applied[..., 3].sum(axis=0).mean()))
        ds = StfmDataset(evaluator.input_vars, out_vars)
        ds.add(traj)
        data = ds.stacked(evaluator.sim.device)
        diff = (evaluator.sim.replay(data, theta[None])[0] - data["truth"]) / scale  # (D, N, V)
        rmse.append((diff**2).mean(dim=(0, 1)).sqrt().cpu().numpy())
        bias.append(diff.mean(dim=(0, 1)).cpu().numpy())
        rmse_year.append((diff**2).mean(dim=0).sqrt().cpu().numpy())
        bias_year.append(diff.mean(dim=0).cpu().numpy())
    profit = np.array(profit)  # (episodes, N)
    season_profit = profit.mean(axis=1)  # what StfmEnv.evaluate averages
    metrics = {
        "profit": float(season_profit.mean()),
        "profit_std": float(season_profit.std()),
        "n_applied": float(np.mean(n_app)),
        "w_applied": float(np.mean(w_app)),
    }
    if yld:
        metrics["yield"] = float(np.mean(yld))
    rmse, bias = np.mean(rmse, axis=0), np.mean(bias, axis=0)
    rmse_year, bias_year = np.mean(rmse_year, axis=0), np.mean(bias_year, axis=0)
    for i, v in enumerate(out_vars):
        metrics[f"forecast_rmse_{v}"] = float(rmse[i])
        metrics[f"forecast_bias_{v}"] = float(bias[i])
    metrics["years"] = [int(y) for y in years]
    metrics["profit_per_year"] = profit.mean(axis=0).tolist()
    for i, v in enumerate(out_vars):
        metrics[f"forecast_rmse_{v}_per_year"] = rmse_year[:, i].tolist()
        metrics[f"forecast_bias_{v}_per_year"] = bias_year[:, i].tolist()
    return metrics
