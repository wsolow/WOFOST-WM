"""Season-level vectorized env for the budget policy (rsl_rl ``VecEnv``).

One env per field. A meta-episode is ``season.K`` seasons of ``season.num_fields`` fields
in lockstep. Each step:

1. action a_e -> budget n_e = ``season.budget_choices[a_e]``;
2. one season per field (its own online year), the frozen control policy sampled with
   per-field seeds, the policy's STFM holding the field's current estimate theta_hat_e;
   a ``BudgetSampler`` (``sampler`` config: score + allocator) spends n_e samples;
3. every field is refit on all of its data (``BatchedAdam``) and its population rebuilt
   (``belief``); theta_hat' is ``belief.estimate``: the posterior mean (default), Adam's
   refit, or theta* (oracle);
4. reward r_e = (-c_e n_e + gamma Phi(theta_hat') - Phi(theta_hat)) / scale.

Observation groups (``TensorDict``): ``policy`` holds deployable features only;
``privileged`` adds what only a simulator knows (theta*, Phi, parameter error) for an
asymmetric critic. After the K-th season ``dones`` is 1 and the env starts a new
meta-episode (new fields, costs, years and seeds) before returning the observation, as
rsl_rl expects. ``extras["log"]`` carries scalars for TensorBoard and ``extras["season"]``
the per-field record of the season (for evaluation).

Everything random in a meta-episode comes from ``default_rng([season.seed, episode])``,
so two envs built with the same config replay the same meta-episodes exactly.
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
    param_rmse,
    shaped_reward,
)
from wf_stfm_rl.control import SeededControlPolicy
from wf_stfm_rl.data import select_seasons
from wf_stfm_rl.env.batched_refit import BatchedAdam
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

        self.refit = BatchedAdam(stack.sim, cfg.optim, self.E)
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

    def _reset_episode(self) -> None:
        self.episode += 1
        rng = np.random.default_rng([int(self.cfg.season.seed), self.episode])
        if self.fixed is None:
            self.fields = self._sample_fields(rng)
            lo, hi = self.reward_cfg.cost
            self.costs = rng.uniform(lo, hi, self.E)
        else:
            self.fields = self.fixed[0]
            self.costs = self.fixed[1] if self.fixed[1] is not None else rng.uniform(*self.reward_cfg.cost, self.E)
        U_true = np.stack([self.space.encode(d) for d in self.fields.as_dicts()])
        self.true_outside = ((U_true < -1e-9) | (U_true > 1 + 1e-9)).any(axis=1)
        self.theta_true = np.clip(U_true, 0.0, 1.0)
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
        self.drift_rng = np.random.default_rng([int(self.cfg.season.seed), self.episode, 13])
        self.phi_years, self.phi_seeds = phi_years, phi_seeds

        self.k = 0
        self.episode_length_buf.zero_()
        self.datasets = [StfmDataset(self.stack.sim.input_vars, self.stack.sim.output_vars) for _ in range(self.E)]
        self.refit.reset(self.theta0, refit_seeds)
        self.total_samples = np.zeros(self.E)
        self.last_samples = np.zeros(self.E)
        self.last_loss = np.zeros(self.E)
        self.theta_hat = self._update_belief(0)
        self.potential.reset(self.fields, self.theta_true, phi_years, phi_seeds)
        self.pot = self.potential.value(self.theta_hat)
        self._update_rhat()

    def _update_belief(self, k: int) -> np.ndarray:
        """Population (timing score, R-hat, spread feature) after the refit; returns theta_hat."""
        rng = np.random.default_rng([int(self.cfg.season.seed), self.episode, k, 7])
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
            members = self.rhat.members(th, w)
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
    )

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
        U_true = np.stack([self.space.encode(d) for d in self.fields.as_dicts()])
        self.true_outside = ((U_true < -1e-9) | (U_true > 1 + 1e-9)).any(axis=1)
        self.theta_true = np.clip(U_true, 0.0, 1.0)
        self.potential.reset(self.fields, self.theta_true, self.phi_years, self.phi_seeds)
        self.pot = self.potential.value(self.theta_hat)

    # ---- observations -----------------------------------------------------------------------
    def _policy_features(self) -> np.ndarray:
        scale = float(self.reward_cfg.scale)
        n_max = float(self.choices.max()) or 1.0
        c_hi = float(max(self.reward_cfg.cost[1], 1e-9))
        cols = [
            self.spread,
            np.log1p(self.last_loss * 1e3),
            self.total_samples / (self.K * n_max),
            self.last_samples / n_max,
            np.full(self.E, self.k / self.K),
            np.full(self.E, (self.K - self.k) / self.K),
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
        for e in range(self.E):
            self.datasets[e].add(select_seasons(traj, e))
        taken = traj.obs_mask.sum(axis=0)
        t1 = time.time()
        t0 = t1 - season_seconds
        self.refit.fit(self._fit_data())
        theta_new = self._update_belief(k + 1)
        t2 = time.time()
        pot_new = self.potential.value(theta_new)
        t3 = time.time()
        reward = shaped_reward(taken, self.costs, self.pot["phi"], pot_new["phi"], self.gamma, self.reward_cfg.scale)

        season = {
            "k": k,
            "labels": list(self.fields.labels),
            "budget": n.tolist(),
            "samples": taken.tolist(),
            "online_profit": traj.profits.sum(axis=0).tolist(),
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
        season["seconds"] = {"season": t1 - t0, "refit_belief": t2 - t1, "potential": t3 - t2, "rhat": t4 - t3}
        log = {
            "/season/budget": float(n.mean()),
            "/season/samples": float(taken.mean()),
            "/season/param_error": float(pot_new["param_error"].mean()),
            "/season/phi": float(pot_new["phi"].mean()),
            "/season/reward": float(reward.mean()),
            "/season/online_profit": float(np.mean(season["online_profit"])),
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
