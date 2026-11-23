"""Daily sample scores, each (E,).

a. ``PredictionUncertainty``  spread of the particles' predicted outputs today
b. ``ParameterInformation``   expected drop in parameter variance from sampling today
c. ``DecisionDisagreement``   how much the frozen policy's action depends on which particle's forecast it sees
d. ``EventTrigger``           heuristic: days after an N/W application or heavy rain

Scores a-c step a ``ParticleStfm`` (particles fixed for the season) through the day
before scoring. Outputs are normalized by their state range.
"""

from __future__ import annotations

import torch

from wf_stfm_optim.env.stfm_simulator import ParticleStfm
from wf_stfm_optim.optim.loss import output_scale
from wf_stfm_optim.samplers.base import DayContext, Score, SeasonContext
from wf_stfm_optim.samplers.policy_probe import PolicyProbe


class ConstantScore(Score):
    """Score 1 every day (for random / fixed / all allocators)."""

    def __call__(self, day):
        return torch.ones(self.season.num_envs, device=self.season.base_env.device)


class ParticleScore(Score):
    needs_particles = True

    def reset(self, season: SeasonContext) -> None:
        super().reset(season)
        if season.particles is None:
            raise ValueError(f"{type(self).__name__} needs particles from the optimizer")
        thetas, weights = season.particles
        self.particles = ParticleStfm(season.simulator, thetas, weights, season.num_envs)
        self.particles.reset()
        self.thetas = torch.as_tensor(thetas, dtype=torch.float32, device=season.base_env.device)
        self.w = self.particles.weights / self.particles.weights.sum()
        self.scale = output_scale(season.output_vars, season.base_env.device)

    def __call__(self, day: DayContext) -> torch.Tensor:
        self.particles.step(day.dates, day.drv, day.inputs, day.applied)
        return self.compute(day)

    def compute(self, day: DayContext) -> torch.Tensor:
        raise NotImplementedError

    def normalized_predictions(self) -> torch.Tensor:
        """(P, E, Vout) / range."""
        return self.particles.predict() / self.scale

    def observe(self, day, mask, values):
        # Within-season updates would go here, e.g. self.particles.reweight(mask, values, std)
        return


class PredictionUncertainty(ParticleScore):
    """a. Weighted variance across particles of today's predicted outputs, summed over outputs."""

    def compute(self, day):
        y = self.normalized_predictions()
        w = self.w.view(-1, 1, 1)
        mean = (w * y).sum(0)
        return (w * (y - mean) ** 2).sum(0).sum(-1)


class ParameterInformation(ParticleScore):
    """b. Expected reduction in total parameter variance (unit-normalized space) from sampling today.

    Linear-Gaussian approximation over the particles: for output v,
    ``||Cov(theta, y_v)||^2 / (Var(y_v) + obs_std^2)``, summed over outputs. Unlike the
    mutual information ``0.5 log(1 + Var(y)/obs_std^2)``, which ranks days exactly like
    score a, this rewards days whose outputs are strongly tied to the parameters.
    """

    def __init__(self, obs_std: float = 0.05):
        self.obs_std = obs_std

    def compute(self, day):
        y = self.normalized_predictions()  # (P, E, V)
        w = self.w
        theta_c = self.thetas - (w[:, None] * self.thetas).sum(0)  # (P, d)
        y_c = y - (w.view(-1, 1, 1) * y).sum(0)  # (P, E, V)
        cov = torch.einsum("p,pd,pev->edv", w, theta_c, y_c)  # (E, d, V)
        var_y = torch.einsum("p,pev->ev", w, y_c**2)  # (E, V)
        return ((cov**2).sum(1) / (var_y + self.obs_std**2)).sum(-1)


class DecisionDisagreement(ParticleScore):
    """c. Weighted entropy (nats) of the policy's greedy action when its forecast block comes
    from each particle instead of the env's STFM.

    Requires ``action_interval == 1`` (the observation is rebuilt inside the day
    callback, where it only matches the step observation when a step is one day).
    """

    def reset(self, season):
        super().reset(season)
        base = season.base_env
        if base.action_interval != 1:
            raise ValueError("DecisionDisagreement needs EnvConfig.action_interval == 1")
        self.probe = PolicyProbe(season.policy)
        self.fcfg = base.forecast_cfgs[season.forecast_name]
        # Locate this STFM's block in the observation (blocks follow FConfig order)
        obs_dim = base.single_observation_space.shape[0]
        extra = base._extra_norm_ranges().shape[0]
        start = obs_dim - extra - len(base._forecast_obs_keys())
        for name, fcfg in base.forecast_cfgs.items():
            length = len(fcfg.output_vars) * (fcfg.len if fcfg.obs == "all" else 1)
            if name == season.forecast_name:
                self.block = slice(start, start + length)
                break
            start += length

    def compute(self, day):
        base, P, E = day.base_env, self.particles.P, self.season.num_envs
        obs = base._get_obs()  # (E, obs_dim), normalized if the env normalizes
        f = self.particles.rollout_forecast(base, int(self.fcfg.len))  # (P, len, E, V)
        if self.fcfg.obs == "avg":
            block = f.mean(dim=1)  # (P, E, V)
        else:
            block = f.permute(0, 2, 1, 3).reshape(P, E, -1)  # env obs order: day-major, vars inner
        if base.cfg.EnvConfig.normalize_obs:
            r = base._obs_norm_ranges[self.block]
            block = (block - r[:, 0]) / (r[:, 1] - r[:, 0] + 1e-12)
        obs_p = obs.unsqueeze(0).repeat(P, 1, 1)
        obs_p[:, :, self.block] = block.to(obs_p.dtype)
        actions = self.probe.greedy(obs_p.reshape(P * E, -1), repeat=P).reshape(P, E, -1)
        return _weighted_entropy(actions, self.w)


def _weighted_entropy(actions: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """actions (P, E, B) ints, w (P,) -> (E,) entropy of the joint action distribution."""
    P, E, B = actions.shape
    code = torch.zeros((P, E), dtype=torch.long, device=actions.device)
    for b in range(B):
        code = code * (int(actions[..., b].max().item()) + 1) + actions[..., b].long()
    out = torch.empty(E, device=actions.device)
    for e in range(E):
        _, inv = torch.unique(code[:, e], return_inverse=True)
        mass = torch.zeros(int(inv.max().item()) + 1, device=actions.device).scatter_add_(0, inv, w)
        mass = mass[mass > 0]
        out[e] = -(mass * mass.log()).sum()
    return out


class EventTrigger(Score):
    """d. Score 1 on days ``lags`` after an N or W application, or when rain > ``rain_threshold``."""

    def __init__(self, lags=(3, 7), rain_threshold: float = 1.0):
        self.lags = list(lags)
        self.rain_threshold = rain_threshold

    def reset(self, season):
        super().reset(season)
        self.days_since = torch.full((season.num_envs,), 10**6, device=season.base_env.device)

    def __call__(self, day):
        if day.applied is not None:
            applied = (day.applied[:, 0] > 0) | (day.applied[:, 3] > 0)
            self.days_since = torch.where(applied, torch.zeros_like(self.days_since), self.days_since + 1)
        else:
            self.days_since = self.days_since + 1
        lag_hit = torch.zeros_like(self.days_since, dtype=torch.bool)
        for lag in self.lags:
            lag_hit |= self.days_since == lag
        rain = getattr(day.drv, "RAIN", None)
        rain_hit = rain > self.rain_threshold if rain is not None else torch.zeros_like(lag_hit)
        return (lag_hit | rain_hit).float()
