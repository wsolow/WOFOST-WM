"""Day-level vectorized env (phase 2): a learned within-season allocator decides each day
whether to sample, under a season budget.

Control inversion: ``StfmEnv.run_episode`` owns the season loop and asks a ``Sampler``
inside a day callback. ``season_days`` runs the same loop as a generator that yields
after every simulated day and receives the day's sample mask. Deferring the decision to
after the env step is exact because state correction is off: the decision never feeds
back into the simulation (and ``Score.observe`` is a no-op). ``rl.hybrid.check_day_env``
checks that driving this env with the budget-paced allocator reproduces ``SeasonVecEnv``
bit for bit.

``DayVecEnv`` wraps a ``SeasonVecEnv`` (fields, data, refit, belief, potential): each day
is a step with actions [sample?]; a season is an episode for the day policy. Rewards:
-c / scale per sample taken (on the day), and at the season's end the season env's
shaped reward without its cost term, (gamma Phi' - Phi) / scale. The season budget n
comes from ``budget_fn(env) -> (E,)`` (default: a random non-zero budget choice per
field and season; a trained season-level policy in deployment).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from wf_stfm_optim.data import DataRecorder, Trajectories
from wf_stfm_optim.data.data_correction import NoCorrection
from wf_stfm_optim.data.data_generator import reset_policy
from wf_stfm_optim.data.dataset_noise import NoNoise

from wf_stfm_rl.env.season_env import SeasonVecEnv
from wf_stfm_rl.samplers import build_score


def season_days(stfm_env, policy, years: Sequence[int], score, particles=None, noise=None):
    """Generator form of ``StfmEnv.run_episode`` (without a planning pass).

    Yields one dict per simulated day: ``{"day", "score" (E,) tensor, "num_days"}``;
    ``send`` the day's (E,) bool mask back. Returns (``StopIteration.value``) the season's
    ``Trajectories`` with the sampled days, as ``run_episode`` would.
    """
    noise = noise or NoNoise()
    years = [int(y) for y in years]
    env, base = stfm_env.env, stfm_env.base
    season = stfm_env._season(policy, particles)
    recorder = DataRecorder(base, stfm_env.crop_vars, stfm_env.weather_vars)
    V = len(stfm_env.output_vars)
    pending = []  # days simulated in the current env step: (day, score, observed)
    day = [0]

    def hook(i, dates, drv):
        recorder(i, dates, drv)
        ctx = stfm_env._day(day[0], i, dates, drv)
        s = score(ctx)
        observed = noise(recorder.last_crop[:, stfm_env._out_idx], stfm_env.output_vars)
        pending.append((day[0], s, observed))
        day[0] += 1

    env.reset(years=years)
    reset_policy(policy)
    recorder.reset()
    score.reset(season)
    obs = env.get_observations()
    profits, actions_chosen, masks, values = [], [], [], []
    base.day_callback = hook
    try:
        for _ in range(stfm_env.max_steps):
            action = policy(obs)
            obs, _, dones, info = env.step(action, auto_reset=False)
            profits.append(info["profit"].cpu().numpy())
            actions_chosen.append(base.true_action(action).cpu().numpy())
            days, pending[:] = list(pending), []
            base.day_callback = None  # the caller may run other code between days
            for d, s, observed in days:
                mask = yield {"day": d, "score": s, "num_days": season.num_days}
                mask = torch.as_tensor(mask, dtype=torch.bool, device=observed.device)
                masks.append(mask.cpu().numpy())
                values.append(torch.where(mask[:, None], observed, torch.zeros_like(observed)).cpu().numpy())
            base.day_callback = hook
            if bool(torch.as_tensor(dones).any()):
                break
    finally:
        base.day_callback = None
    arrays = recorder.arrays() | {
        "obs_mask": np.stack(masks) if masks else np.zeros((0, stfm_env.num_envs), bool),
        "obs_values": np.stack(values) if values else np.zeros((0, stfm_env.num_envs, V), np.float32),
        "profits": np.stack(profits),
        "actions_chosen": np.stack(actions_chosen),
    }
    return Trajectories.from_arrays(arrays, stfm_env.crop_vars, stfm_env.weather_vars, years, stfm_env.output_vars,
                                    {"planned_oracle": False})


class DayVecEnv(VecEnv):
    def __init__(self, stack, cfg, gamma: float, budget_fn: Callable | None = None, fields=None, costs=None):
        cfg = OmegaConf.merge(cfg, {"features": {"rhat": False}})  # R-hat is a season-level feature
        self.outer = SeasonVecEnv(stack, cfg, gamma, fields=fields, costs=costs)
        if not isinstance(self.outer.corrector, NoCorrection):
            raise ValueError("DayVecEnv needs loop.correct_state=false (decisions are applied after the day)")
        self.cfg = cfg
        self.E = self.outer.E
        self.num_envs = self.E
        self.num_actions = [2]
        self.device = self.outer.device
        self.score = build_score(cfg.sampler)
        self.D = int(stack.stfm_env.base.max_ep_len)
        self.max_episode_length = self.D
        self.episode_length_buf = torch.zeros(self.E, dtype=torch.long, device=self.device)
        self.n_max = float(max(self.outer.choices.max(), 1))
        self.budget_fn = budget_fn or self._random_budgets
        self.last_season_log = {}
        self._start_season()

    # ---- seasons -----------------------------------------------------------------------------
    def _random_budgets(self, env) -> np.ndarray:
        rng = np.random.default_rng([int(self.cfg.season.seed), self.outer.episode, self.outer.k, 21])
        nonzero = self.outer.choices[self.outer.choices > 0]
        return rng.choice(nonzero, size=self.E)

    def _start_season(self) -> None:
        self.n = np.asarray(self.budget_fn(self), dtype=np.int64)
        self.budget_left = self.n.copy()
        policy, years = self.outer.begin_season()
        particles = self.outer.particles if self.score.needs_particles else None
        self.gen = season_days(self.outer.stack.stfm_env, policy, years, self.score, particles, self.outer.noise)
        self.today = next(self.gen)
        self.history: list[np.ndarray] = []
        self.last_sample_day = np.full(self.E, -self.D)
        self.episode_length_buf.zero_()

    def set_fixed(self, fields, costs=None, episode: int | None = None) -> None:
        """Restart on fixed fields (see ``SeasonVecEnv.set_fixed``) at the first season."""
        self.gen.close()
        self.outer.set_fixed(fields, costs, episode)
        self._start_season()

    # ---- observations ------------------------------------------------------------------------
    def _day_features(self) -> np.ndarray:
        s = self.today["score"].detach().cpu().numpy().astype(np.float64)
        day = self.today["day"]
        days_left = max(self.today["num_days"] - day, 1)
        if self.history:
            hist = np.stack(self.history)
            rank = (hist <= s[None]).mean(axis=0)
        else:
            rank = np.zeros(self.E)
        return np.stack(
            [
                s,
                rank,
                self.budget_left / self.n_max,
                np.minimum(self.budget_left / days_left, 1.0),
                self.n / self.n_max,
                np.full(self.E, day / self.D),
                np.minimum((day - self.last_sample_day) / self.D, 1.0),
            ],
            axis=1,
        )

    def get_observations(self) -> TensorDict:
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)
        outer = self.outer
        return TensorDict(
            {
                "policy": T(np.concatenate([self._day_features(), outer._policy_features()], axis=1)),
                "privileged": T(outer._privileged_features()),
            },
            batch_size=[self.E],
        )

    # ---- step --------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, actions):
        want = torch.as_tensor(actions).reshape(self.E, -1)[:, 0].cpu().numpy().astype(bool)
        mask = want & (self.budget_left > 0)
        self.budget_left = self.budget_left - mask
        self.last_sample_day = np.where(mask, self.today["day"], self.last_sample_day)
        self.history.append(self.today["score"].detach().cpu().numpy().astype(np.float64))
        scale = float(self.outer.reward_cfg.scale)
        reward = -self.outer.costs * mask / scale
        # rsl_rl logs the keys of a rollout's first step only: every step carries the last season's values
        extras = {"log": self.last_season_log | {"/day/sample_rate": float(mask.mean())}}
        done = False
        try:
            self.today = self.gen.send(mask)
            self.episode_length_buf += 1
        except StopIteration as stop:
            traj = stop.value
            _, r_season, _, season_extras = self.outer.finish_season(traj, self.n)
            taken = np.asarray(season_extras["season"]["samples"], dtype=np.float64)
            reward = reward + r_season.cpu().numpy() + self.outer.costs * taken / scale  # cost charged per day
            self.last_season_log = dict(season_extras["log"])
            extras = season_extras | {"log": self.last_season_log | {"/day/sample_rate": float(mask.mean())}}
            done = True
            self._start_season()
        dones = torch.full((self.E,), float(done), device=self.device)
        return self.get_observations(), torch.as_tensor(reward, dtype=torch.float32, device=self.device), dones, extras
