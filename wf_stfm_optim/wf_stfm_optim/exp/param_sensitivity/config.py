"""Configuration of the policy-sensitivity-to-STFM-parameters experiment.

``NoiseExpConfig`` is the STFM optimization config (``wf_stfm_optim.util.StfmConfig``) plus a
``sensitivity`` section, so the setup helpers of ``rl.stfm.run_stfm_optim`` (``build_space``,
``provider_config``) work on it unchanged. Of the base config only ``params``, ``inputs`` and
``loop`` (``eval_years``, ``eval_episodes``, ``forecast_name``, ``max_steps``) are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf

from wf_stfm_optim.util import StfmConfig

METHODS = ("interp", "random", "noise_walk")


@dataclass
class InterpCfg:
    """theta(alpha) = (1 - alpha) theta_default + alpha theta_oracle, alpha on an even grid (endpoints included).
    alpha outside [0, 1] extrapolates; the result is clipped to the unit cube."""

    num: int = 21
    alpha_min: float = 0.0
    alpha_max: float = 1.0


@dataclass
class RandomCfg:
    """Uniform samples of the varied coordinates (the others stay at the oracle), all recorded as ``random``:
    ``num`` over the whole unit cube, then ``local_num`` (``local: true``) over the per-coordinate bounding box of
    the default and oracle, widened by ``local_margin`` on each side and clipped to the unit cube."""

    num: int = 300
    sampler: str = "uniform"  # uniform | sobol (scrambled, scipy.stats.qmc); both the global and local draws
    local_num: int = 300
    local_margin: float = 0.1  # unit space


@dataclass
class NoiseWalkCfg:
    """Random walks theta_{k+1} = clip(theta_k + std * N(0, I) on the varied coordinates), ``chains`` from each
    start in ``starts``; all recorded as ``noise_walk`` (``start`` names the start)."""

    starts: list[str] = field(default_factory=lambda: ["oracle", "default"])
    chains: int = 8  # per start
    steps: int = 40  # parameter sets per chain (the start is not repeated)
    std: float = 0.05  # unit space


@dataclass
class SensitivityCfg:
    methods: list[str] = field(default_factory=lambda: list(METHODS))
    # Coordinates the generators may change (the rest stay at the oracle value):
    #   nitrogen  - coordinates of the N-balance FParams (NITROGEN_PARAMS)
    #   all       - every fitted coordinate
    #   differing - coordinates where the default and oracle values differ
    #   [names]   - FParam names or coordinate labels (e.g. RNPKRUNOFF or RNPKRUNOFF.y2)
    coords: Any = "nitrogen"
    interp: InterpCfg = field(default_factory=InterpCfg)
    random: RandomCfg = field(default_factory=RandomCfg)
    noise_walk: NoiseWalkCfg = field(default_factory=NoiseWalkCfg)
    seed: int = 0  # parameter generation
    eval_seed: int = 0  # torch / numpy seed set before every evaluation (same policy noise for every set)


@dataclass
class NoiseExpConfig(StfmConfig):
    sensitivity: SensitivityCfg = field(default_factory=SensitivityCfg)


def load_noise_config(path: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.structured(NoiseExpConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    unknown = [m for m in cfg.sensitivity.methods if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown sensitivity.methods {unknown}; expected a subset of {list(METHODS)}")
    bad = [s for s in cfg.sensitivity.noise_walk.starts if s not in ("oracle", "default")]
    if bad:
        raise ValueError(f"sensitivity.noise_walk.starts {bad}: expected oracle and/or default")
    if cfg.sensitivity.random.sampler not in ("uniform", "sobol"):
        raise ValueError(f"sensitivity.random.sampler must be uniform or sobol, got {cfg.sensitivity.random.sampler}")
    return cfg
