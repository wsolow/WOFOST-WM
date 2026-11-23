"""Greedy actions of a frozen policy on hypothetical observations, without touching its state.

For rsl_rl actor-critics (``policy`` is the bound ``act_inference``) the actor's logits
are computed directly and arg-maxed per branch, so policy sampling noise does not count
as disagreement. Recurrent actors run their RNN from a copy of the current hidden
state, which is never written back. Other callables (standard-practice policies) are
called as is and must be stateless for this to be valid.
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
        m = self.module
        x = m.actor_obs_normalizer(m.get_actor_obs(TensorDict({"policy": obs}, batch_size=[obs.shape[0]])))
        memory = getattr(m, "memory_a", None)
        if memory is not None:
            h = memory.hidden_states
            if h is not None:
                h = tuple(s.repeat(1, repeat, 1) for s in h) if isinstance(h, tuple) else h.repeat(1, repeat, 1)
            x, _ = memory.rnn(x.unsqueeze(0), h)
            x = x.squeeze(0)
        logits = m.actor(x)
        branches = torch.split(logits, m.num_actions_list, dim=-1)
        return torch.stack([b.argmax(dim=-1) for b in branches], dim=-1)
