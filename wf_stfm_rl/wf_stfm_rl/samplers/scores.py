"""Decision-relevant sample score for stochastic control policies.

``PolicyDivergence``: weighted generalized Jensen-Shannon divergence (nats) between the
control policy's action distributions when its forecast block comes from each particle
instead of the env's STFM, summed over action branches::

    JS_b = H(sum_p w_p pi_p) - sum_p w_p H(pi_p)

It is 0 when every particle leads to the same action distribution (the uncertainty does
not matter to the policy today) and at most ``log(n_b)`` per branch. Unlike
``DecisionDisagreement`` (wf_stfm_optim), which compares argmax actions, it works for the
nitro STFM agents, whose argmax action is almost always a no-op while their sampled
actions are not.

Recurrent actors run their RNN from a copy of the current hidden state, which is never
written back, so scoring does not change the policy's behaviour.
"""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict
from wf_stfm_optim.env.stfm_simulator import ParticleStfm
from wf_stfm_optim.samplers.base import Score, SeasonContext


def _actor_module(policy):
    module = getattr(policy, "module", None) or getattr(policy, "__self__", None)
    if module is None or not hasattr(module, "actor"):
        raise TypeError("PolicyDivergence needs an rsl_rl actor-critic policy (act_inference or SeededControlPolicy)")
    if getattr(module, "action_type", None) == "continuous":
        raise NotImplementedError("PolicyDivergence needs a discrete action space")
    return module


@torch.no_grad()
def action_probs(module, obs: torch.Tensor, repeat: int) -> list[torch.Tensor]:
    """Per-branch probabilities, each (repeat * E, n_b), for hypothetical observations
    (row ``p * E + e`` belongs to env e). The actor's hidden state is not modified."""
    m = module
    x = m.actor_obs_normalizer(m.get_actor_obs(TensorDict({"policy": obs}, batch_size=[obs.shape[0]])))
    memory = getattr(m, "memory_a", None)
    if memory is not None:
        h = memory.hidden_states
        if h is not None:
            h = tuple(s.repeat(1, repeat, 1) for s in h) if isinstance(h, tuple) else h.repeat(1, repeat, 1)
        x, _ = memory.rnn(x.unsqueeze(0), h)
        x = x.squeeze(0)
    logits = m.actor(x)
    return [torch.softmax(b, dim=-1) for b in torch.split(logits, m.num_actions_list, dim=-1)]


def js_divergence(probs: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """probs (P, E, n), w (P,) or (P, E) summing to 1 over P -> (E,) weighted generalized JS divergence."""
    ent = lambda p: -(p * p.clamp_min(1e-12).log()).sum(-1)
    w = w.view(-1, 1) if w.ndim == 1 else w  # (P, 1 | E)
    mix = (w[..., None] * probs).sum(0)
    return (ent(mix) - (w * ent(probs)).sum(0)).clamp_min(0.0)


class PolicyDivergence(Score):
    """Divergence of the policy's action distributions across particle forecasts, (E,).

    Particles come from ``SeasonContext.particles``: either one set for every env,
    (thetas (P, d), weights (P,)), or one set per env (each field has its own population),
    (thetas (P, E, d), weights (P, E)). Needs ``EnvConfig.action_interval == 1`` (the
    observation is rebuilt inside the day callback).
    """

    needs_particles = True

    def reset(self, season: SeasonContext) -> None:
        super().reset(season)
        if season.particles is None:
            raise ValueError("PolicyDivergence needs particles")
        base = season.base_env
        if base.action_interval != 1:
            raise ValueError("PolicyDivergence needs EnvConfig.action_interval == 1")
        thetas, weights = season.particles
        E = season.num_envs
        if np.ndim(thetas) == 3:
            self.particles = PerEnvParticleStfm(season.simulator, thetas, weights, E)
            w = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=base.device)
        else:
            self.particles = ParticleStfm(season.simulator, thetas, weights, E)
            w = self.particles.weights.view(-1, 1).expand(-1, E)
        self.particles.reset()
        self.w = w / w.sum(0, keepdim=True)  # (P, E)
        self.module = _actor_module(season.policy)
        self.fcfg = base.forecast_cfgs[season.forecast_name]
        # Locate this STFM's block in the observation (blocks follow FConfig order)
        obs_dim = base.single_observation_space.shape[0]
        start = obs_dim - base._extra_norm_ranges().shape[0] - len(base._forecast_obs_keys())
        for name, fcfg in base.forecast_cfgs.items():
            length = len(fcfg.output_vars) * (fcfg.len if fcfg.obs == "all" else 1)
            if name == season.forecast_name:
                self.block = slice(start, start + length)
                break
            start += length

    def __call__(self, day) -> torch.Tensor:
        self.particles.step(day.dates, day.drv, day.inputs, day.applied)
        return self.compute(day)

    def particle_obs(self, day) -> torch.Tensor:
        """(P, E, obs_dim): today's next observation with each particle's forecast block."""
        base, P, E = day.base_env, self.particles.P, self.season.num_envs
        obs = base._get_obs()
        f = self.particles.rollout_forecast(base, int(self.fcfg.len))  # (P, len, E, V)
        block = f.mean(dim=1) if self.fcfg.obs == "avg" else f.permute(0, 2, 1, 3).reshape(P, E, -1)
        if base.cfg.EnvConfig.normalize_obs:
            r = base._obs_norm_ranges[self.block]
            block = (block - r[:, 0]) / (r[:, 1] - r[:, 0] + 1e-12)
        obs_p = obs.unsqueeze(0).repeat(P, 1, 1)
        obs_p[:, :, self.block] = block.to(obs_p.dtype)
        return obs_p

    def compute(self, day):
        P, E = self.particles.P, self.season.num_envs
        obs_p = self.particle_obs(day).reshape(P * E, -1)
        branches = action_probs(self.module, obs_p, repeat=P)
        w = self.w.to(obs_p.device)
        return sum(js_divergence(b.reshape(P, E, -1), w) for b in branches)


class PerEnvParticleStfm(ParticleStfm):
    """``ParticleStfm`` with one particle set per env: copy ``p * E + e`` holds ``thetas[p, e]``."""

    def __init__(self, simulator, thetas: np.ndarray, weights: np.ndarray, num_envs: int):
        thetas = np.asarray(thetas)
        if thetas.ndim != 3 or thetas.shape[1] != num_envs:
            raise ValueError(f"Per-env particles need thetas (P, {num_envs}, d), got {thetas.shape}")
        self.sim = simulator
        self.thetas = thetas
        self.weights = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=simulator.device)
        self.P, self.E = thetas.shape[0], num_envs
        self.model = simulator.build(thetas.reshape(self.P * self.E, -1), 1)
