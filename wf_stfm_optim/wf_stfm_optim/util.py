"""Configuration for the STFM optimization pipeline.

Loaded with OmegaConf from ``_config/_stfm_optim_config/<name>.yaml`` on top of these
defaults; dotlist overrides (``optim.name=bayesopt``) are applied last.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf


@dataclass
class ParamCfg:
    names: list[str] | None = None  # FParams to fit (None = all continuous FParams)
    exclude: list[str] = field(default_factory=list)  # removed from ``names``
    bounds_file: str | None = None  # None = _config/_stfm_optim_config/bounds/<stfm>.yaml if it exists
    rel_bounds: float = 0.5  # default bounds v*(1 -/+ rel) for params not in the bounds file
    zero_bounds: list[float] = field(default_factory=lambda: [0.0, 1.0])  # default for params equal to 0


@dataclass
class OptimCfg:
    name: str = "cmaes"  # cmaes | bayesopt | random | adam
    iters: int = 20  # optimizer iterations per refit
    popsize: int | None = None  # cmaes/random candidates per iteration (None = 4 + 3 ln d)
    sigma0: float = 0.2  # cmaes initial step size, unit space
    sigma_min_refit: float = 0.05  # cmaes step size floor at the start of each refit
    q: int = 1  # bayesopt points asked per iteration
    n_startup: int = 10  # bayesopt random trials before the GP is used
    top_k_warm: int = 5  # bayesopt/random: best previous points re-scored at the next refit
    temperature: float | None = None  # bayesopt/random particle weights softmax(-loss/T); None = loss std
    lr: float = 0.05  # adam step size, in z space (u = sigmoid(z))
    n_starts: int = 4  # adam starting points, batched
    grad_clip: float = 1.0  # adam per-start gradient norm clip
    reset_moments: bool = True  # adam: reset moment estimates at each refit
    max_models: int = 4096  # cap on batched STFM copies per replay (candidates x trajectories)
    seed: int = 0


@dataclass
class SamplerCfg:
    score: str = "none"  # none | prediction_uncertainty | parameter_information | decision_disagreement | event
    allocator: str = "random"  # random | fixed | all | threshold | budget_paced | planned
    budget: int = 10  # samples per season, per env
    tau: float = 0.5  # threshold allocator
    warmup: int = 7  # budget_paced: days of score history before sampling
    min_gap: int = 1  # planned: minimum days between planned samples
    num_particles: int = 16  # particles for scores a-c
    obs_std: float = 0.05  # parameter_information: nominal obs std, normalized units
    seed: int = 0


@dataclass
class NoiseCfg:
    name: str = "none"  # none | gaussian
    std: dict[str, float] = field(default_factory=dict)  # raw units, per output var
    seed: int = 0


@dataclass
class LoopCfg:
    num_episodes: int = 20
    eval_every: int = 5  # K
    num_envs: int = 1  # E (parallel online years per episode)
    eval_years: list[int] = field(default_factory=lambda: [2011, 2025])  # inclusive range
    eval_episodes: int = 3
    correct_state: bool = False  # insert sampled values into the policy's STFM state
    forecast_name: str = "forecasting"
    max_steps: int = 1000
    seed: int = 0


@dataclass
class StfmConfig:
    params: ParamCfg = field(default_factory=ParamCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    noise: NoiseCfg = field(default_factory=NoiseCfg)
    loop: LoopCfg = field(default_factory=LoopCfg)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.structured(StfmConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
