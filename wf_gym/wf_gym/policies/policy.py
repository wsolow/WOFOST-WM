from abc import ABC, abstractmethod
from typing import Any

import torch


class Policy(ABC):
    """Interface for deterministic policies used by the Wofost environment."""

    @abstractmethod
    def reset(self) -> None:
        """Reset policy state before starting an episode."""

    @abstractmethod
    def __call__(self, obs: Any) -> torch.Tensor:
        """Return an action for a batch of observations."""


def create_policy(name: str, env, cfg) -> Policy:
    """Create a named standard-practice policy for an environment."""
    from wf_gym.policies.n_policy import (
        DevelopmentStageNitrogen,
        ReactiveNitrogen,
        SetNitrogen,
    )

    policies = {
        "development_stage": DevelopmentStageNitrogen,
        "set_nitrogen": SetNitrogen,
        "reactive_nitrogen": ReactiveNitrogen,
    }
    try:
        policy_cls = policies[name.lower()]
    except KeyError as exc:
        available = ", ".join(sorted(policies))
        raise ValueError(f"Unknown standard-practice policy {name!r}; choose from: {available}") from exc
    return policy_cls(env, cfg)
