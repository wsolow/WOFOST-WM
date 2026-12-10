"""The frozen control policy, sampled with one random stream per env.

``act_inference`` of the trained agents samples every branch from its categorical
distribution (the evals run it that way). Its draws come from the global torch RNG for
the whole batch, so an env's actions depend on the batch size and on every other env.
``SeededControlPolicy`` samples the same distribution with a private generator per env:
env ``e`` seeded ``s`` draws the same actions in any batch, which gives common random
numbers across fields, methods and batch layouts. The global RNG is not touched.

Supports rsl_rl actor-critics with discrete branches, feed-forward or recurrent (the nitro
STFM agents are ``ActorCriticRecurrent``): as in ``act_inference``, each call advances the
actor's hidden state, and ``reset`` clears it. Greedy (argmax) actions are not used: for
these agents they are mostly no-ops, far from how the policy behaves.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tensordict import TensorDict


class SeededControlPolicy:
    def __init__(self, policy, seeds: Sequence[int]):
        module = getattr(policy, "__self__", None)
        if module is None or not hasattr(module, "actor"):
            raise TypeError("SeededControlPolicy needs a bound rsl_rl act_inference")
        if getattr(module, "action_type", None) == "continuous":
            raise NotImplementedError("Continuous actions are not supported")
        self.module = module
        self.reseed(seeds)

    def reseed(self, seeds: Sequence[int]) -> None:
        """One generator per env; call before each season to replay its draws."""
        self.seeds = [int(s) for s in seeds]
        self._gens = None

    def _generators(self, device) -> list[torch.Generator]:
        if self._gens is None or self._gens[0].device != torch.device(device):
            self._gens = [torch.Generator(device=device).manual_seed(s) for s in self.seeds]
        return self._gens

    def _step_probs(self, obs) -> list[torch.Tensor]:
        """Per-branch action probabilities, each (E, n_b). Advances a recurrent actor's state."""
        m = self.module
        td = obs if isinstance(obs, TensorDict) else TensorDict({"policy": obs}, batch_size=[obs.shape[0]])
        x = m.actor_obs_normalizer(m.get_actor_obs(td))
        memory = getattr(m, "memory_a", None)
        if memory is not None:
            x = memory(x).squeeze(0)
        logits = m.actor(x)
        return [torch.softmax(b, dim=-1) for b in torch.split(logits, m.num_actions_list, dim=-1)]

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:
        branches = self._step_probs(obs)
        E = branches[0].shape[0]
        if E != len(self.seeds):
            raise ValueError(f"{len(self.seeds)} seeds for {E} envs")
        gens = self._generators(branches[0].device)
        actions = torch.empty((E, len(branches)), dtype=torch.long, device=branches[0].device)
        for e, g in enumerate(gens):
            for b, p in enumerate(branches):
                actions[e, b] = torch.multinomial(p[e], 1, generator=g)[0]
        return actions

    def reset(self) -> None:
        """Clear a recurrent actor's hidden state (``rollout`` calls this at every reset)."""
        reset = getattr(self.module, "reset", None)
        if callable(reset):
            reset()
