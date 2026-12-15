from wf_stfm_optim.samplers.allocators import (
    AllAllocator,
    BudgetPacedAllocator,
    FixedAllocator,
    PlannedAllocator,
    RandomAllocator,
    ThresholdAllocator,
)
from wf_stfm_optim.samplers.base import Allocator, DayContext, Sampler, Score, SeasonContext
from wf_stfm_optim.samplers.scores import (
    ConstantScore,
    DecisionDisagreementArgmax,
    DecisionDisagreementJS,
    ParameterInformation,
    PredictionUncertainty,
)


def build_score(cfg) -> Score:
    scores = {
        "none": lambda: ConstantScore(),
        "prediction_uncertainty": lambda: PredictionUncertainty(),
        "parameter_information": lambda: ParameterInformation(obs_std=cfg.obs_std),
        "decision_disagreement_argmax": lambda: DecisionDisagreementArgmax(),
        "decision_disagreement_js": lambda: DecisionDisagreementJS(),
        "decision_disagreement": lambda: DecisionDisagreementArgmax(),  # old name of the argmax score
    }
    if cfg.score not in scores:
        raise ValueError(f"Unknown score {cfg.score!r}; choose from {sorted(scores)}")
    return scores[cfg.score]()


def build_allocator(cfg) -> Allocator:
    allocators = {
        "threshold": lambda: ThresholdAllocator(cfg.tau),
        "budget_paced": lambda: BudgetPacedAllocator(cfg.warmup),
        "planned": lambda: PlannedAllocator(cfg.min_gap),
        "random": lambda: RandomAllocator(cfg.seed),
        "fixed": lambda: FixedAllocator(),
        "all": lambda: AllAllocator(),
    }
    if cfg.allocator not in allocators:
        raise ValueError(f"Unknown allocator {cfg.allocator!r}; choose from {sorted(allocators)}")
    return allocators[cfg.allocator]()


def build_sampler(cfg) -> Sampler:
    """``budget: 0`` gives no samples; ``allocator: all`` with a budget >= season length samples every day.

    ``allocator: claude`` asks a coding agent through the file bridge (``samplers/claude``).
    """
    if cfg.allocator == "claude":
        from wf_stfm_optim.samplers.claude import build_claude_sampler

        return build_claude_sampler(build_score(cfg), cfg)
    return Sampler(build_score(cfg), build_allocator(cfg), cfg.budget)


__all__ = [
    "AllAllocator",
    "Allocator",
    "BudgetPacedAllocator",
    "ConstantScore",
    "DayContext",
    "DecisionDisagreementArgmax",
    "DecisionDisagreementJS",
    "FixedAllocator",
    "ParameterInformation",
    "PlannedAllocator",
    "PredictionUncertainty",
    "RandomAllocator",
    "Sampler",
    "Score",
    "SeasonContext",
    "ThresholdAllocator",
    "build_allocator",
    "build_sampler",
    "build_score",
]
