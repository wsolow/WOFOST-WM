"""Season-level vectorized env for the budget policy (rsl_rl ``VecEnv``).

One env per field. A meta-episode is ``season.K`` seasons of ``season.num_fields`` fields
in lockstep. Each step:

1. action a_e -> budget n_e = ``season.budget_choices[a_e]``;
2. one season per field (its own online year), the frozen control policy sampled with
   per-field seeds, the policy's STFM holding the field's current estimate theta_hat_e;
   a ``BudgetSampler`` (``sampler`` config: score + allocator) spends n_e samples;
3. the oracle runs the same season (same year and control seeds, STFM = theta*): the online
   regret rho_e is its profit minus the season's;
4. every field is refit on all of its data (``build_refit``: ``optim.name`` adam or lm) and its population rebuilt
   (``belief``); theta_hat' is ``belief.estimate``: Adam's refit (default), the posterior
   mean, or theta* (oracle);
5. reward r_e = (-c_e n_e - w_on rho_e + H (gamma Phi(theta_hat') - Phi(theta_hat))) / scale
   (``reward.objective``; ``terminal`` is w_on 0, H 1).

theta* is the field's fit-space encoding. A misspecified field (``FieldPrior.misspecified``:
it differs from the base outside the fit space, e.g. the held-out nitro_mod1/2/3) has no
exact encoding: its theta* is a reference fit on every day of ``field.reference_years``
seasons (cached per field), the best the fit space achieves on it. The oracle estimator,
V*, the online regret and the parameter error all use that reference.

Observation groups (``TensorDict``): ``policy`` holds deployable features only;
``privileged`` adds what only a simulator knows (theta*, Phi, parameter error) for an
asymmetric critic. After the K-th season ``dones`` is 1 and the env starts a new
meta-episode (new fields, costs, years and seeds) before returning the observation, as
rsl_rl expects. ``extras["log"]`` carries scalars for TensorBoard and ``extras["season"]``
the per-field record of the season (for evaluation).

Everything random in a meta-episode comes from ``default_rng([season.seed, episode])``
(``[season.seed, season.stream, episode]`` with a stream: parallel workers), so two envs
built with the same config replay the same meta-episodes exactly.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.data.data_correction import build_corrector
from wf_stfm_optim.data.dataset_noise import build_noise

from wf_stfm_rl.belief.population import build_population_builder
from wf_stfm_rl.belief.regret import (
    FieldEvaluator,
    PotentialEvaluator,
    RhatEvaluator,
    forecast_rmse,
    objective_reward,
    objective_weights,
    param_rmse,
)
from wf_stfm_rl.control import SeededControlPolicy
from wf_stfm_rl.data import select_seasons
from wf_stfm_rl.env.batched_refit import build_refit, stack_fields
from wf_stfm_rl.fields import FieldBatch, apply_fields
from wf_stfm_rl.samplers import build_budget_sampler


class SeasonVecEnv(VecEnv):
    def __init__(self, stack, cfg, gamma: float, rhat_stfm_env=None, fields: FieldBatch | None = None, costs=None):
        """``stack``: ``rl.hybrid.common.Stack`` whose env has ``season.num_fields`` envs.
        ``rhat_stfm_env``: a ``StfmEnv`` with ``num_fields * features.rhat_members`` envs
        (required when ``features.rhat``). ``gamma`` must be the PPO discount. ``fields`` /
        ``costs``: evaluate these instead of prior draws (see ``set_fixed``)."""
        self.stack, self.cfg = stack, cfg
        self.E = int(cfg.season.num_fields)
        if stack.stfm_env.num_envs != self.E:
            raise ValueError(f"The env has {stack.stfm_env.num_envs} envs, season.num_fields = {self.E}")
        self.K = int(cfg.season.K)
        self.choices = np.asarray(cfg.season.budget_choices, dtype=np.int64)
        self.gamma = float(gamma)
        self.reward_cfg = cfg.reward
        self.w_online, self.w_terminal = objective_weights(cfg.reward)
        self.feature_horizon = int(cfg.season.get("feature_horizon") or self.K)
        self._reference_cache: dict[bytes, np.ndarray] = {}
        self.space, self.prior = stack.space, stack.prior
        self.d = self.space.dim

        # rsl_rl VecEnv attributes
        self.num_envs = self.E
        self.num_actions = [len(self.choices)]
        self.max_episode_length = self.K
        self.device = torch.device(stack.env.unwrapped.device)
        self.episode_length_buf = torch.zeros(self.E, dtype=torch.long, device=self.device)

        lo, hi = cfg.season.train_years or stack.env.unwrapped.year_range
        self.year_pool = np.arange(int(lo), int(hi) + 1)
        M = int(cfg.reward.phi_years) if cfg.reward.potential != "param_error" else 0
        if self.K + M > len(self.year_pool):
            raise ValueError(f"{self.K} online + {M} potential years exceed the {len(self.year_pool)} training years")
        self.M = M

        self.refit = build_refit(stack.sim, cfg.optim, self.E)
        self.sampler = build_budget_sampler(cfg.sampler)
        self.noise = build_noise(cfg.noise)
        self.corrector = build_corrector(cfg.loop.correct_state)
        self.evaluator = FieldEvaluator(stack.stfm_env, stack.policy)
        self.potential = PotentialEvaluator(
            self.evaluator, self.space, stack.sim, cfg.reward.potential, cfg.reward.proxy_scale
        )
        self.rhat = None
        if cfg.features.rhat:
            if rhat_stfm_env is None:
                raise ValueError("features.rhat needs rhat_stfm_env")
            self.rhat = RhatEvaluator(
                FieldEvaluator(rhat_stfm_env, stack.policy),
                self.space,
                stack.prior.base,
                self.E,
                int(cfg.features.rhat_members),
            )
        self.theta0 = np.clip(self.space.encode(stack.base_params), 0.0, 1.0)
        self.estimate = str(cfg.belief.estimate)
        if self.estimate not in ("posterior_mean", "refit", "oracle"):
            raise ValueError(f"Unknown belief.estimate {self.estimate!r}")
        self.belief = build_population_builder(cfg.belief, cfg.optim, stack.sim, self.theta0)
        self.episode = -1
        self.auto_reset = True  # False: stay at the end of the meta-episode (look-ahead baselines)
        self.fixed = None  # (fields, costs) for evaluation; None = sample from the prior
        if fields is not None:
            self._check_fixed(fields)
            self.fixed = (fields, None if costs is None else np.asarray(costs, float))
        self._reset_episode()

    # ---- meta-episode setup -------------------------------------------------------------
    def set_fixed(self, fields: FieldBatch | None, costs=None, episode: int | None = None) -> None:
        """Evaluate fixed fields (and costs) instead of prior draws; starts a new meta-episode.

        ``episode``: start meta-episode ``episode`` (its years, control seeds and refit seeds
        come from ``default_rng([season.seed, episode])``): two runs with the same episode
        share all randomness (common random numbers for policy comparisons)."""
        if fields is not None:
            self._check_fixed(fields)
        self.fixed = None if fields is None else (fields, None if costs is None else np.asarray(costs, float))
        if episode is not None:
            self.episode = int(episode) - 1
        self._reset_episode()

    def _check_fixed(self, fields: FieldBatch) -> None:
        if len(fields) != self.E:
            raise ValueError(f"Need {self.E} fields, got {len(fields)}")

    def _sample_fields(self, rng) -> FieldBatch:
        n_ood = int(round(self.cfg.season.ood_frac * self.E))
        parts = [self.prior.sample(self.E - n_ood, rng, prefix=f"ep{self.episode}")]
        if n_ood:
            parts.append(
                self.prior.sample(n_ood, rng, ood=True, expand=self.cfg.field.ood_expand, prefix=f"ep{self.episode}")
            )
        return FieldBatch.concat(parts)

    def rng_key(self, *parts) -> list[int]:
        """Generator key of meta-episode ``episode``: [seed, episode, *parts], or with
        ``season.stream`` s, [seed, s, episode, *parts] (parallel workers)."""
        stream = self.cfg.season.get("stream")
        head = [int(self.cfg.season.seed)] + ([] if stream is None else [int(stream)])
        return head + [self.episode] + [int(p) for p in parts]

    def _reset_episode(self) -> None:
        self.episode += 1
        rng = np.random.default_rng(self.rng_key())
        if self.fixed is None:
            self.fields = self._sample_fields(rng)
            lo, hi = self.reward_cfg.cost
            self.costs = rng.uniform(lo, hi, self.E)
        else:
            self.fields = self.fixed[0]
            self.costs = self.fixed[1] if self.fixed[1] is not None else rng.uniform(*self.reward_cfg.cost, self.E)
        self._set_truth()
        # Per field: K online years then M potential years, without replacement
        order = str(self.cfg.season.get("year_order", "random"))
        if order == "random":
            years = np.stack([rng.permutation(self.year_pool)[: self.K + self.M] for _ in range(self.E)])
        elif order == "chronological":  # online seasons consecutive; potential years from the rest
            n_pool = len(self.year_pool)
            starts = rng.integers(0, n_pool - self.K + 1, size=self.E)
            years = []
            for s0 in starts:
                online = self.year_pool[s0 : s0 + self.K]
                rest = np.setdiff1d(self.year_pool, online)
                years.append(np.concatenate([online, rng.permutation(rest)[: self.M]]))
            years = np.stack(years)
        else:
            raise ValueError(f"Unknown season.year_order {order!r}")
        self.online_years, phi_years = years[:, : self.K], years[:, self.K :]
        self.control_seeds = rng.integers(0, 2**31 - 1, size=(self.E, self.K))
        phi_seeds = rng.integers(0, 2**31 - 1, size=(self.E, max(self.M, 1)))[:, : self.M]
        self.rhat_years = rng.choice(self.year_pool, size=(self.E, self.K, int(self.cfg.features.rhat_years)))
        self.rhat_seeds = rng.integers(0, 2**31 - 1, size=(self.E, self.K, int(self.cfg.features.rhat_years)))
        refit_seeds = rng.integers(0, 2**31 - 1, size=self.E)
        self.drift_rng = np.random.default_rng(self.rng_key(13))
        self.phi_years, self.phi_seeds = phi_years, phi_seeds

        self.k = 0
        self.episode_length_buf.zero_()
        self.datasets = [StfmDataset(self.stack.sim.input_vars, self.stack.sim.output_vars) for _ in range(self.E)]
        if hasattr(self.belief, "reset"):
            self.belief.reset()
        self.refit.reset(self.theta0, refit_seeds)
        self.total_samples = np.zeros(self.E)
        self.last_samples = np.zeros(self.E)
        self.last_loss = np.zeros(self.E)
        self.theta_hat = self._update_belief(0)
        self.potential.reset(self.fields, self.theta_true, phi_years, phi_seeds)
        self.pot = self.potential.value(self.theta_hat)
        self._update_rhat()

    # ---- theta* (and the reference fit of misspecified fields) ------------------------------
    def _encode_fields(self) -> np.ndarray:
        U = np.stack([self.space.encode(d) for d in self.fields.as_dicts()])
        self.true_outside = ((U < -1e-9) | (U > 1 + 1e-9)).any(axis=1)
        return np.clip(U, 0.0, 1.0)

    def _field_key(self, e: int) -> bytes:
        return b"".join(np.ascontiguousarray(v[e]).tobytes() for _, v in sorted(self.fields.values.items()))

    def _set_truth(self) -> None:
        self.theta_proj = self._encode_fields()
        self.misspec = self.prior.misspecified(self.fields)
        self.theta_true = self.theta_proj.copy()
        if not self.misspec.any():
            return
        keys = [self._field_key(e) for e in range(self.E)]
        if any(self.misspec[e] and keys[e] not in self._reference_cache for e in range(self.E)):
            ref = self._reference_fit()
            for e in np.flatnonzero(self.misspec):
                self._reference_cache[keys[e]] = ref[e]
        for e in np.flatnonzero(self.misspec):
            self.theta_true[e] = self._reference_cache[keys[e]]

    def _reference_fit(self) -> np.ndarray:
        """(E, d) Adam fit (optim config, from the projection) on every day of the reference
        seasons, with the projection as the control policy's STFM. Seeds do not depend on the
        meta-episode, so a field's reference is the same in every run."""
        t0 = time.time()
        n = self.cfg.field.get("reference_years")
        years = self.year_pool if n is None else self.year_pool[: int(n)]
        rng = np.random.default_rng([int(self.cfg.season.seed), 2**20])
        seeds = rng.integers(0, 2**31 - 1, size=(len(years), self.E))
        datasets = [StfmDataset(self.stack.sim.input_vars, self.stack.sim.output_vars) for _ in range(self.E)]
        for j, y in enumerate(years):
            _, traj = self.evaluator.profits(
                self.fields, self.theta_proj, np.full(self.E, int(y)), seeds[j], record=True
            )
            for e in range(self.E):
                datasets[e].add(select_seasons(traj, e))
        ref = build_refit(self.stack.sim, self.cfg.optim, self.E)
        ref.reset(self.theta_proj, rng.integers(0, 2**31 - 1, size=self.E))
        theta = ref.fit(datasets)
        print(
            f"[INFO][ENV] reference fit of {int(self.misspec.sum())} misspecified field(s) on {len(years)} seasons "
            f"({time.time() - t0:.0f}s): |reference - projection| = "
            f"{np.round(param_rmse(theta, self.theta_proj)[self.misspec], 3).tolist()}",
            flush=True,
        )
        return theta

    def _update_belief(self, k: int) -> np.ndarray:
        """Population (timing score, R-hat, spread feature) after the refit; returns theta_hat."""
        rng = np.random.default_rng(self.rng_key(k, 7))
        self.population = self.belief.build(self.refit, self._fit_data(), self.refit.theta, rng)
        self.particles = self.population.as_tuple()  # (P, E, d), (P, E)
        self.spread = self.population.spread()  # (E,)
        if self.estimate == "oracle":
            return self.theta_true.copy()
        if self.estimate == "refit":
            return self.refit.theta.copy()
        has_data = np.array([ds.num_observed > 0 for ds in self._fit_data()])
        return np.where(has_data[:, None], np.clip(self.population.posterior_mean(), 0.0, 1.0), self.theta0)

    def _update_rhat(self) -> None:
        self.rhat_value = np.zeros(self.E)
        if self.rhat is not None and self.k < self.K:
            th, w = self.particles
            rng = np.random.default_rng(self.rng_key(self.k, 11))
            members = self.rhat.members(th, w, rng)
            self.rhat_value = self.rhat.value(
                members, self.theta_hat, self.rhat_years[:, self.k], self.rhat_seeds[:, self.k]
            )

    # ---- snapshots (look-ahead baselines) ---------------------------------------------------
    _STATE = (
        "episode",
        "k",
        "datasets",
        "theta_hat",
        "pot",
        "population",
        "particles",
        "spread",
        "rhat_value",
        "total_samples",
        "last_samples",
        "last_loss",
        "belief_state",
    )

    @property
    def belief_state(self):
        """The population builder's carried state (incremental likelihood pools), or None.
        Snapshotted in the same deepcopy as ``datasets``, so the pools still recognise them."""
        return self.belief.state() if hasattr(self.belief, "state") else None

    @belief_state.setter
    def belief_state(self, state) -> None:
        if state is not None:
            self.belief.load_state(state)

    def snapshot(self) -> dict:
        """Everything ``step`` changes (fields, years and seeds of the meta-episode stay)."""
        snap = copy.deepcopy({name: getattr(self, name) for name in self._STATE})
        snap["episode_length_buf"] = self.episode_length_buf.clone()
        snap["refit"] = self.refit.state()
        return snap

    def restore(self, snap: dict) -> None:
        snap = copy.deepcopy({k: v for k, v in snap.items() if k not in ("refit", "episode_length_buf")}) | {
            "refit": snap["refit"],
            "episode_length_buf": snap["episode_length_buf"],
        }
        for name in self._STATE:
            setattr(self, name, snap[name])
        self.episode_length_buf.copy_(snap["episode_length_buf"])
        self.refit.load_state(snap["refit"])

    def _drift(self) -> None:
        """Fields move between seasons; Phi is re-based on the new truth (not a telescoping shaping)."""
        self.fields = self.prior.drift(self.fields, float(self.cfg.season.drift_std), self.drift_rng)
        # Misspecified fields keep their reference's offset from the projection (no refit per season)
        offset = np.where(self.misspec[:, None], self.theta_true - self.theta_proj, 0.0)
        self.theta_proj = self._encode_fields()
        self.theta_true = np.clip(self.theta_proj + offset, 0.0, 1.0)
        self.potential.reset(self.fields, self.theta_true, self.phi_years, self.phi_seeds)
        self.pot = self.potential.value(self.theta_hat)

    # ---- observations -----------------------------------------------------------------------
    def _policy_features(self) -> np.ndarray:
        scale = float(self.reward_cfg.scale)
        n_max = float(self.choices.max()) or 1.0
        c_hi = float(max(self.reward_cfg.cost[1], 1e-9))
        H = self.feature_horizon  # horizon-free beyond H: deployment (K > H) stays in the trained range
        cols = [
            self.spread,
            np.log1p(self.last_loss * 1e3),
            self.total_samples / (max(self.k, 1) * n_max),  # mean samples per season so far
            self.last_samples / n_max,
            np.full(self.E, min(self.k, H) / H),
            np.full(self.E, min(self.K - self.k, H) / H),
            self.costs / c_hi,
        ]
        if self.rhat is not None:
            cols.insert(0, self.rhat_value / scale)
        return np.stack(cols, axis=1)

    def _privileged_features(self) -> np.ndarray:
        scale = float(self.reward_cfg.scale)
        return np.concatenate(
            [
                self.prior.unit_coords(self.fields),
                self.theta_true,
                self.theta_hat,
                self.pot["param_error"][:, None],
                (self.pot["phi"] / scale)[:, None],
            ],
            axis=1,
        )

    def get_observations(self) -> TensorDict:
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)
        return TensorDict(
            {"policy": T(self._policy_features()), "privileged": T(self._privileged_features())},
            batch_size=[self.E],
        )

    # ---- step ---------------------------------------------------------------------------------
    def budgets(self, actions) -> np.ndarray:
        a = torch.as_tensor(actions).reshape(self.E, -1)[:, 0].cpu().numpy().astype(np.int64)
        return self.choices[a]

    def begin_season(self) -> tuple[SeededControlPolicy, np.ndarray]:
        """Put the fields and theta_hat in the env; the season's control policy and years."""
        apply_fields(self.stack.stfm_env.base, self.fields)
        self.evaluator.set_stfm(self.theta_hat)
        return SeededControlPolicy(self.stack.policy, self.control_seeds[:, self.k]), self.online_years[:, self.k]

    def _fit_data(self) -> list[StfmDataset]:
        W = self.cfg.season.get("data_window")
        if W is None or self.k + 1 <= int(W):
            return self.datasets
        out = []
        for ds in self.datasets:
            w = StfmDataset(self.stack.sim.input_vars, self.stack.sim.output_vars)
            for traj in ds.trajs[-int(W) :]:
                w.add(traj)
            out.append(w)
        return out

    @torch.no_grad()
    def step(self, actions):
        n = self.budgets(actions)
        t0 = time.time()
        policy, years = self.begin_season()
        sampler = None
        if n.any():
            self.sampler.set_budgets(n)
            sampler = self.sampler
        particles = self.particles if sampler is not None and sampler.needs_particles else None
        traj = self.stack.stfm_env.run_episode(policy, years, sampler, particles, self.noise, self.corrector)
        return self.finish_season(traj, n, time.time() - t0)

    @torch.no_grad()
    def finish_season(self, traj, n: np.ndarray, season_seconds: float = 0.0):
        """Add the season's samples, refit, rebuild the belief, reward; returns the VecEnv step tuple."""
        k = self.k
        spread_before = self.spread.copy()
        t0 = time.time() - season_seconds
        season_data = []
        for e in range(self.E):
            ds = StfmDataset(self.stack.sim.input_vars, self.stack.sim.output_vars)
            ds.add(select_seasons(traj, e))
            season_data.append(ds)
            self.datasets[e].add(select_seasons(traj, e))
        taken = traj.obs_mask.sum(axis=0)
        profit = traj.profits.sum(axis=0)
        # Forecast error of the STFM the policy used this season, on every day of it
        rmse_online = forecast_rmse(
            self.stack.sim, self.potential.scale, stack_fields(season_data, self.stack.sim.device), self.theta_hat
        )
        # The oracle's season: same field, year and control seeds, STFM = theta*
        t_or = time.time()
        oracle_profit, _ = self.evaluator.profits(
            self.fields, self.theta_true, self.online_years[:, k], self.control_seeds[:, k]
        )
        online_regret = oracle_profit - profit
        t1 = time.time()
        self.refit.fit(self._fit_data())
        theta_new = self._update_belief(k + 1)
        t2 = time.time()
        pot_new = self.potential.value(theta_new)
        t3 = time.time()
        reward = objective_reward(
            taken,
            self.costs,
            online_regret,
            self.pot["phi"],
            pot_new["phi"],
            self.gamma,
            float(self.reward_cfg.scale),
            self.w_online,
            self.w_terminal,
        )

        season = {
            "k": k,
            "labels": list(self.fields.labels),
            "budget": n.tolist(),
            "samples": taken.tolist(),
            "online_profit": profit.tolist(),
            "oracle_online_profit": oracle_profit.tolist(),
            "online_regret": online_regret.tolist(),
            "forecast_rmse_online": rmse_online.tolist(),
            "misspecified": self.misspec.tolist(),
            "online_year": self.online_years[:, k].tolist(),
            "cost": self.costs.tolist(),
            "phi_before": self.pot["phi"].tolist(),
            "phi_after": pot_new["phi"].tolist(),
            "param_error_before": self.pot["param_error"].tolist(),
            "param_error_after": pot_new["param_error"].tolist(),
            "refit_param_error_after": param_rmse(self.refit.theta, self.theta_true).tolist(),
            "spread_after": self.spread.tolist(),
            "rhat": self.rhat_value.tolist(),
            "spread": spread_before.tolist(),
            "reward": reward.tolist(),
        }
        for key in ("forecast_rmse", "v_hat", "v_true"):
            if key in pot_new:
                season[f"{key}_after"] = np.asarray(pot_new[key]).tolist()

        self.theta_hat, self.pot = theta_new, pot_new
        self.total_samples += taken
        self.last_samples = taken.astype(float)
        self.last_loss = np.nan_to_num(self.refit.last_loss, nan=0.0)
        self.k += 1
        self.episode_length_buf += 1
        done = self.k >= self.K
        if not done and float(self.cfg.season.get("drift_std", 0.0)) > 0:
            self._drift()
        if not done:
            self._update_rhat()
        t4 = time.time()
        season["seconds"] = {
            "season": t_or - t0,
            "oracle": t1 - t_or,
            "refit_belief": t2 - t1,
            "potential": t3 - t2,
            "rhat": t4 - t3,
        }
        log = {
            "/season/budget": float(n.mean()),
            "/season/samples": float(taken.mean()),
            "/season/param_error": float(pot_new["param_error"].mean()),
            "/season/phi": float(pot_new["phi"].mean()),
            "/season/reward": float(reward.mean()),
            "/season/online_profit": float(np.mean(season["online_profit"])),
            "/season/online_regret": float(online_regret.mean()),
            "/season/forecast_rmse_online": float(rmse_online.mean()),
            "/season/rhat": float(self.rhat_value.mean()),
        } | {f"/time/{name}": float(sec) for name, sec in season["seconds"].items()}
        extras = {"log": log, "season": season}
        if done:
            extras["episode_end"] = {"theta_hat": self.theta_hat.copy(), "theta_true": self.theta_true.copy()}
            if self.auto_reset:
                self._reset_episode()
        dones = torch.full((self.E,), float(done), device=self.device)
        rewards = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        return self.get_observations(), rewards, dones, extras
