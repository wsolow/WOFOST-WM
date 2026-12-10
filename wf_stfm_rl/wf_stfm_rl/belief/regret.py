"""Profit evaluation under (field, STFM parameters) pairs, the reward potentials, and R-hat.

* ``FieldEvaluator`` runs a batched env with a field (true soil parameters) and STFM
  parameters per env, on per-env years and action seeds (``SeededControlPolicy``), so
  every comparison uses common random numbers.
* Potentials Phi (training only: they use the true field theta*):
    - ``regret``:        Phi = -(V(theta* | theta*) - V(theta* | theta_hat)), V = mean profit
                         over the field's potential years;
    - ``param_error``:   Phi = -proxy_scale * RMSE(theta_hat - theta*) in the unit fit space;
    - ``forecast_rmse``: Phi = -proxy_scale * normalized RMSE of a season-long replay of the
                         STFM with theta_hat against the truth of the potential seasons.
* ``shaped_reward``: r_k = (-c n_k + gamma Phi_{k+1} - Phi_k) / scale.
* R-hat (deployable, no theta*): R_e = mean_i [V(theta_i | theta_i) - V(theta_i | theta_hat_e)]
  over population members theta_i of field e, each simulated as the true field.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from wf_stfm_optim.data import StfmDataset, Trajectories
from wf_stfm_optim.data.data_generator import DataRecorder, rollout
from wf_stfm_optim.env.params import ParamSpace
from wf_stfm_optim.optim.loss import output_scale

from wf_stfm_rl.control import SeededControlPolicy
from wf_stfm_rl.data import select_seasons
from wf_stfm_rl.env.batched_refit import replay_fields, stack_fields
from wf_stfm_rl.fields import FieldBatch, apply_fields

POTENTIALS = ("regret", "param_error", "forecast_rmse")


def shaped_reward(n, cost, phi_before, phi_after, gamma: float, scale: float = 1.0) -> np.ndarray:
    """Potential-based shaping: r = (-c n + gamma Phi' - Phi) / scale, elementwise."""
    return (-np.asarray(cost) * np.asarray(n) + gamma * np.asarray(phi_after) - np.asarray(phi_before)) / scale


def fields_from_fit(
    space: ParamSpace, U: np.ndarray, base_field: dict, labels: Sequence[str] | None = None
) -> FieldBatch:
    """Fields whose fitted soil parameters come from fit-space vectors ``U`` (n, d).

    The STFM and the true soil model share parameter names, so a candidate STFM is also
    a candidate field; parameters outside the fit space keep ``base_field``'s values.
    """
    U = np.atleast_2d(U)
    n = U.shape[0]
    decoded = space.decode(U)
    values = {}
    for k, v in base_field.items():
        if k in decoded:
            values[k] = decoded[k]
        else:
            values[k] = np.tile(np.asarray(v, dtype=np.float64), (n, 1)) if np.ndim(v) else np.full(n, float(v))
    return FieldBatch(values, list(labels) if labels is not None else [f"member_{i}" for i in range(n)])


def param_rmse(theta_hat: np.ndarray, theta_true: np.ndarray) -> np.ndarray:
    """(E,) RMSE in the unit fit space."""
    return np.sqrt(np.mean((np.asarray(theta_hat) - np.asarray(theta_true)) ** 2, axis=-1))


class FieldEvaluator:
    """Season profits of a frozen control policy, one (field, STFM params, year, seed) per env."""

    def __init__(self, stfm_env, policy, crop_vars=None, weather_vars=None):
        self.stfm_env = stfm_env  # wf_stfm_optim StfmEnv over the batched env
        self.policy = policy  # bound rsl_rl act_inference of the control policy
        self.crop_vars = list(crop_vars or stfm_env.crop_vars)
        self.weather_vars = list(weather_vars or stfm_env.weather_vars)

    @property
    def num_envs(self) -> int:
        return self.stfm_env.num_envs

    def set_stfm(self, U: np.ndarray) -> None:
        """Per-env STFM parameters (E, d); take effect at the next reset."""
        fmodel = self.stfm_env.forecast_model
        self.stfm_env.space.apply(fmodel, np.atleast_2d(U), repeat=1)
        fmodel.reset()

    @torch.no_grad()
    def profits(
        self, fields: FieldBatch, U: np.ndarray, years: Sequence[int], seeds: Sequence[int], record: bool = False
    ) -> tuple[np.ndarray, Trajectories | None]:
        """(E,) season profit; with ``record`` also the season's trajectories (all days unmasked)."""
        env = self.stfm_env.env
        base = self.stfm_env.base
        apply_fields(base, fields)
        self.set_stfm(U)
        policy = SeededControlPolicy(self.policy, seeds)
        years = [int(y) for y in years]
        if not record:
            profits, _ = rollout(env, policy, years, None, self.stfm_env.max_steps)
            return profits.sum(axis=0), None
        rec = DataRecorder(base, self.crop_vars, self.weather_vars)
        profits, actions = rollout(env, policy, years, rec, self.stfm_env.max_steps, on_reset=rec.reset)
        arrays = rec.arrays() | {"profits": profits, "actions_chosen": actions}
        traj = Trajectories.from_arrays(
            arrays, self.crop_vars, self.weather_vars, years, self.stfm_env.output_vars
        )  # obs_mask defaults to all days, values = truth
        return profits.sum(axis=0), traj


class PotentialEvaluator:
    """Phi for E fields over their potential seasons (``phi_years`` per field, fixed per meta-episode)."""

    def __init__(self, evaluator: FieldEvaluator, space: ParamSpace, sim, kind: str, proxy_scale: float):
        if kind not in POTENTIALS:
            raise ValueError(f"Unknown potential {kind!r}; choose from {POTENTIALS}")
        self.ev = evaluator
        self.space = space
        self.sim = sim
        self.kind = kind
        self.proxy_scale = float(proxy_scale)
        self.scale = output_scale(sim.output_vars, sim.device)

    def reset(self, fields: FieldBatch, theta_true: np.ndarray, years: np.ndarray, seeds: np.ndarray) -> None:
        """New fields. ``years``/``seeds`` (E, M). Runs the oracle seasons (STFM = theta*)
        when the potential needs them (regret: V*, forecast_rmse: the truth to replay)."""
        self.fields, self.theta_true = fields, np.asarray(theta_true)
        self.years, self.seeds = np.asarray(years), np.asarray(seeds)
        self.v_true = None
        self.truth_data = None
        if self.kind == "param_error":
            return
        v, trajs = [], []
        for j in range(self.years.shape[1]):
            p, traj = self.ev.profits(fields, self.theta_true, self.years[:, j], self.seeds[:, j], record=True)
            v.append(p)
            trajs.append(traj)
        self.v_true = np.mean(v, axis=0)
        # Field-major datasets of the M potential seasons, for forecast replays
        datasets = []
        for e in range(len(fields)):
            ds = StfmDataset(self.sim.input_vars, self.sim.output_vars)
            for traj in trajs:
                ds.add(select_seasons(traj, e))
            datasets.append(ds)
        self.truth_data = stack_fields(datasets, self.sim.device)

    def value(self, theta_hat: np.ndarray) -> dict:
        """Phi (E,) and the diagnostics available for theta_hat (E, d)."""
        theta_hat = np.asarray(theta_hat)
        out = {"param_error": param_rmse(theta_hat, self.theta_true)}
        if self.truth_data is not None:
            with torch.no_grad():
                preds = replay_fields(self.sim, self.truth_data, theta_hat, 1)[:, 0]  # (E, D, M, V)
                truth = self.truth_data["truth"]
                D, E, M = preds.shape[1], preds.shape[0], self.truth_data["k"]
                truth = truth.reshape(D, E, M, -1).permute(1, 0, 2, 3)
                err = (((preds - truth) / self.scale) ** 2).mean(dim=(1, 2, 3)).sqrt()
            out["forecast_rmse"] = err.cpu().numpy().astype(np.float64)
        if self.kind == "regret":
            v_hat = np.mean(
                [
                    self.ev.profits(self.fields, theta_hat, self.years[:, j], self.seeds[:, j])[0]
                    for j in range(self.years.shape[1])
                ],
                axis=0,
            )
            out["v_hat"], out["v_true"] = v_hat, self.v_true
            out["phi"] = -(self.v_true - v_hat)
        else:
            out["phi"] = -self.proxy_scale * out[self.kind]
        return out


class RhatEvaluator:
    """Deployable expected regret per field over its population members (no theta*).

    Runs on its own batched env with ``E * members`` envs: env ``e * members + i`` holds
    member i of field e as the true field.
    """

    def __init__(self, evaluator: FieldEvaluator, space: ParamSpace, base_field: dict, num_fields: int, members: int):
        if evaluator.num_envs != num_fields * members:
            raise ValueError(f"R-hat env needs {num_fields * members} envs, has {evaluator.num_envs}")
        self.ev, self.space, self.base_field = evaluator, space, base_field
        self.E, self.R = num_fields, members

    def members(self, thetas: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Top-``members`` particles by weight per field: (E, R, d) from (P, E, d), (P, E)."""
        if weights.shape[0] < self.R:
            raise ValueError(f"{weights.shape[0]} particles < {self.R} R-hat members")
        order = np.argsort(-weights, axis=0, kind="stable")[: self.R]  # (R, E)
        return np.stack([thetas[order[:, e], e] for e in range(self.E)])

    def value(self, members: np.ndarray, theta_hat: np.ndarray, years: np.ndarray, seeds: np.ndarray) -> np.ndarray:
        """members (E, R, d), theta_hat (E, d), years/seeds (E, Y) -> (E,) R-hat."""
        E, R = self.E, self.R
        U_member = members.reshape(E * R, -1)
        fields = fields_from_fit(self.space, U_member, self.base_field)
        U_hat = np.repeat(np.asarray(theta_hat), R, axis=0)
        gaps = []
        for j in range(years.shape[1]):
            y = np.repeat(years[:, j], R)
            s = np.asarray(seeds[:, j])[:, None] * 100 + np.arange(R)[None]
            v_self, _ = self.ev.profits(fields, U_member, y, s.reshape(-1))
            v_hat, _ = self.ev.profits(fields, U_hat, y, s.reshape(-1))
            gaps.append((v_self - v_hat).reshape(E, R).mean(axis=1))
        return np.mean(gaps, axis=0)
