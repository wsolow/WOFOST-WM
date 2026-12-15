"""Actions of a frozen policy on hypothetical observations, without touching its state.

For rsl_rl actor-critics (``policy`` is the bound ``act_inference``) the actor's logits
are computed directly: ``greedy`` arg-maxes them per branch, ``probs`` returns the
per-branch softmax. Recurrent actors run their RNN from a copy of the current hidden
state, which is never written back. Other callables (standard-practice policies) are
called as is by ``greedy`` and must be stateless for this to be valid; they have no
``probs``.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict


class PolicyProbe:
    def __init__(self, policy):
        self.policy = policy
        self.module = getattr(policy, "__self__", None)
        if self.module is not None and not hasattr(self.module, "actor"):
            self.module = None
        if self.module is not None and getattr(self.module, "action_type", None) == "continuous":
            raise NotImplementedError("Decision disagreement needs a discrete action space")

    @torch.no_grad()
    def greedy(self, obs: torch.Tensor, repeat: int) -> torch.Tensor:
        """obs (repeat * E, obs_dim), row ``p * E + e`` belongs to env e. Returns (repeat * E, branches)."""
        if self.module is None:
            action = self.policy(TensorDict({"policy": obs}, batch_size=[obs.shape[0]]))
            return action.reshape(obs.shape[0], -1)
        logits = actor_logits(self.module, obs, repeat)
        branches = torch.split(logits, self.module.num_actions_list, dim=-1)
        return torch.stack([b.argmax(dim=-1) for b in branches], dim=-1)

    def probs(self, obs: torch.Tensor, repeat: int) -> list[torch.Tensor]:
        """Per-branch action probabilities, each (repeat * E, n_b). Needs an rsl_rl actor-critic."""
        if self.module is None:
            raise TypeError("Action probabilities need an rsl_rl actor-critic policy, not a standard-practice policy")
        return action_probs(self.module, obs, repeat)


@torch.no_grad()
def actor_logits(module, obs: torch.Tensor, repeat: int) -> torch.Tensor:
    """(repeat * E, sum n_b) actor logits for hypothetical observations (row ``p * E + e`` belongs
    to env e). A recurrent actor starts from a copy of its hidden state, which is not modified."""
    m = module
    x = m.actor_obs_normalizer(m.get_actor_obs(TensorDict({"policy": obs}, batch_size=[obs.shape[0]])))
    memory = getattr(m, "memory_a", None)
    if memory is not None:
        h = memory.hidden_states
        if h is not None:
            h = tuple(s.repeat(1, repeat, 1) for s in h) if isinstance(h, tuple) else h.repeat(1, repeat, 1)
        x, _ = memory.rnn(x.unsqueeze(0), h)
        x = x.squeeze(0)
    return m.actor(x)


@torch.no_grad()
def action_probs(module, obs: torch.Tensor, repeat: int) -> list[torch.Tensor]:
    """Per-branch probabilities, each (repeat * E, n_b), for hypothetical observations
    (row ``p * E + e`` belongs to env e). The actor's hidden state is not modified."""
    logits = actor_logits(module, obs, repeat)
    return [torch.softmax(b, dim=-1) for b in torch.split(logits, module.num_actions_list, dim=-1)]


def js_divergence(probs: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """probs (P, E, n), w (P,) or (P, E) summing to 1 over P -> (E,) weighted generalized
    Jensen-Shannon divergence ``H(sum_p w_p pi_p) - sum_p w_p H(pi_p)`` (nats)."""
    ent = lambda p: -(p * p.clamp_min(1e-12).log()).sum(-1)
    w = w.view(-1, 1) if w.ndim == 1 else w  # (P, 1 | E)
    mix = (w[..., None] * probs).sum(0)
    return (ent(mix) - (w * ent(probs)).sum(0)).clamp_min(0.0)
