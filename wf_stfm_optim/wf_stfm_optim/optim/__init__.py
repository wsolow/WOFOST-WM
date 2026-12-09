from wf_stfm_optim.optim.optimizers.adam import Adam
from wf_stfm_optim.optim.optimizers.base import Objective, StfmOptimizer
from wf_stfm_optim.optim.optimizers.bayesopt import BayesOpt
from wf_stfm_optim.optim.optimizers.cmaes import CMAES
from wf_stfm_optim.optim.optimizers.random_search import RandomSearch

OPTIMIZERS = {"cmaes": CMAES, "bayesopt": BayesOpt, "random": RandomSearch, "adam": Adam}


def _claude():
    from wf_stfm_optim.optim.optimizers.claude import ClaudeWSP

    return ClaudeWSP


OPTIMIZERS["claude"] = lambda dim, cfg: _claude()(dim, cfg)  # imported on first use


def build_optimizer(dim: int, cfg) -> StfmOptimizer:
    try:
        return OPTIMIZERS[cfg.name](dim, cfg)
    except KeyError as exc:
        raise ValueError(f"Unknown optimizer {cfg.name!r}; choose from {sorted(OPTIMIZERS)}") from exc


__all__ = ["Adam", "CMAES", "OPTIMIZERS", "BayesOpt", "Objective", "RandomSearch", "StfmOptimizer", "build_optimizer"]
