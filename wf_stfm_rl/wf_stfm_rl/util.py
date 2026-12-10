"""Configuration for STFM sampling-policy training and evaluation.

``StfmRlConfig`` extends ``wf_stfm_optim``'s ``StfmConfig`` (params / optim / sampler /
noise / loop / agent) with the sections this package adds. Loaded with OmegaConf from
``_config/_stfm_rl_config/<name>.yaml`` on top of these defaults; dotlist overrides
(``field.names=[NMAX]``) are applied last. Later milestones add their sections here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf
from wf_stfm_optim.util import StfmConfig

DEFAULT_FIELD_NAMES = ["RNPKRUNOFF", "NMAX", "BG_N_SUPPLY"]
DEFAULT_HELDOUT = [
    "_config/_crop_config/wheat/nitro_mod",
    "_config/_crop_config/wheat/nitro_mod2",
    "_config/_crop_config/wheat/nitro_mod3",
]


@dataclass
class FieldCfg:
    """The distribution of fields (true soil parameters) the sampling policy trains on."""

    names: list[str] = field(
        default_factory=lambda: list(DEFAULT_FIELD_NAMES)
    )  # varied params; others keep base values
    bounds_file: str = "_config/_stfm_rl_config/bounds/nitro_field.yaml"  # prior box per varied param
    heldout_crop_dirs: list[str] = field(default_factory=lambda: list(DEFAULT_HELDOUT))  # named test fields
    crop_file: str = "wheat.yaml"  # file in each crop dir holding the true model's MParams
    ood_expand: float = 0.25  # out-of-distribution fields: box widened by this fraction of its width per side
    seed: int = 0


@dataclass
class StfmRlConfig(StfmConfig):
    field: FieldCfg = field(default_factory=FieldCfg)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.structured(StfmRlConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
