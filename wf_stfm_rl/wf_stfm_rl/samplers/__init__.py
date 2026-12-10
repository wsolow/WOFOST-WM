"""Samplers for wf_stfm_rl: wf_stfm_optim's scores and allocators plus ``policy_divergence``."""

from wf_stfm_optim.samplers import build_allocator
from wf_stfm_optim.samplers import build_score as _optim_score
from wf_stfm_optim.samplers.base import Sampler, Score

from wf_stfm_rl.samplers.budget import BudgetSampler
from wf_stfm_rl.samplers.scores import PerEnvParticleStfm, PolicyDivergence, action_probs, js_divergence

SCORES = {"policy_divergence": PolicyDivergence}


def build_score(cfg) -> Score:
    if cfg.score in SCORES:
        return SCORES[cfg.score]()
    return _optim_score(cfg)


def build_sampler(cfg) -> Sampler:
    """Same as wf_stfm_optim's ``build_sampler`` (score + allocator + budget), with the extra scores."""
    if cfg.allocator == "claude":
        raise ValueError("Use wf_stfm_optim.build_sampler for the claude allocator")
    return Sampler(build_score(cfg), build_allocator(cfg), cfg.budget)


def build_budget_sampler(cfg) -> BudgetSampler:
    """Score + allocator from ``cfg``; the budget is set per env each season."""
    return BudgetSampler(build_score(cfg), build_allocator(cfg))


__all__ = [
    "BudgetSampler",
    "PerEnvParticleStfm",
    "PolicyDivergence",
    "build_allocator",
    "build_budget_sampler",
    "SCORES",
    "action_probs",
    "build_sampler",
    "build_score",
    "js_divergence",
]
