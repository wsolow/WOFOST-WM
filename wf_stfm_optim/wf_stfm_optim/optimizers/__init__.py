from wf_stfm_optim.optimizers.base import Objective, STFMOptimizer
from wf_stfm_optim.optimizers.bayesopt import BayesOpt
from wf_stfm_optim.optimizers.cmaes import CMAES
from wf_stfm_optim.optimizers.random_search import RandomSearch

OPTIMIZERS = {"cmaes": CMAES, "bayesopt": BayesOpt, "random": RandomSearch}


def build_optimizer(dim: int, cfg) -> STFMOptimizer:
    try:
        return OPTIMIZERS[cfg.name](dim, cfg)
    except KeyError as exc:
        raise ValueError(f"Unknown optimizer {cfg.name!r}; choose from {sorted(OPTIMIZERS)}") from exc


__all__ = ["OPTIMIZERS", "BayesOpt", "CMAES", "Objective", "RandomSearch", "STFMOptimizer", "build_optimizer"]
