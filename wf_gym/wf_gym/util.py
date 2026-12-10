import os
from typing import Any
from dataclasses import dataclass, field

import yaml
from omegaconf import DictConfig, OmegaConf

from wf_gym import create_wf_env
from wf_gym.envs.wf_env import WofostEnv


def build_env(env_config: str, override_cfg: DictConfig, log_dir: str) -> WofostEnv:
    cfg = OmegaConf.load(env_config)
    model_cfg = OmegaConf.load(f"{os.getcwd()}/{cfg.MConfig.config_fpath}")
    forecast_cfg = load_forecast_params(cfg)

    merged_cfg = OmegaConf.merge(OmegaConf.structured(Config), cfg, model_cfg, forecast_cfg)
    env_cfg = merge_env_configs(merged_cfg, override_cfg)

    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    with open(f"{log_dir}/configs/env_config.yaml", "w") as f:
        cfg_dict = OmegaConf.to_container(env_cfg, resolve=True)
        cfg_dict.pop("MParams", None)
        cfg_dict.pop("FParams", None)
        yaml.safe_dump(cfg_dict, f)
    with open(f"{log_dir}/configs/model.yaml", "w") as f:
        yaml.safe_dump(OmegaConf.to_container(model_cfg, resolve=True), f)
    with open(f"{log_dir}/configs/forecast_model.yaml", "w") as f:
        yaml.safe_dump(OmegaConf.to_container(forecast_cfg, resolve=True), f)
    return create_wf_env(env_cfg.EnvConfig.task, env_cfg, wrap="rsl_rl")


def load_env(log_dir: str, num_envs: int, override_cfg: DictConfig) -> tuple[WofostEnv, DictConfig]:
    cfg = OmegaConf.load(f"{os.getcwd()}/{log_dir}/configs/env_config.yaml")
    cfg.EnvConfig.num_envs = num_envs
    model_cfg = OmegaConf.load(f"{os.getcwd()}/{log_dir}/configs/model.yaml")
    forecast_cfg = OmegaConf.load(f"{os.getcwd()}/{log_dir}/configs/forecast_model.yaml")

    merged_cfg = OmegaConf.merge(OmegaConf.structured(Config), cfg, model_cfg, forecast_cfg)
    env_cfg = merge_env_configs(merged_cfg, override_cfg)

    return create_wf_env(env_cfg.EnvConfig.task, env_cfg, wrap="rsl_rl"), env_cfg


def load_forecast_params(cfg: DictConfig) -> DictConfig:
    """Load the FParams of each forecasting model in FConfig, keyed by model name.

    Each param file keeps a top-level ``FParams`` section; it is nested under the
    model's name so several forecasting models can be configured at once.
    """
    fparams = {}
    for name, fcfg in (cfg.get("FConfig") or {}).items():
        fparams[name] = OmegaConf.load(f"{os.getcwd()}/{fcfg.config_fpath}").FParams
    return OmegaConf.create({"FParams": fparams})


def merge_env_configs(base: DictConfig, overrides: DictConfig):
    base = OmegaConf.create(OmegaConf.to_container(base, resolve=False))
    overrides = OmegaConf.to_container(overrides, resolve=False)

    def remove_none(d):
        if isinstance(d, dict):
            return {k: remove_none(v) for k, v in d.items() if v is not None}
        elif isinstance(d, list):
            return [remove_none(v) for v in d]
        return d

    overrides = remove_none(overrides)
    merged = OmegaConf.merge(base, overrides)
    return merged


@dataclass
class MPCfg:
    # NPK SOIL DYNAMICS
    RNPKRUNOFF: list[float] | None = None
    RNSOILMAX: float | None = None
    RPSOILMAX: float | None = None
    RKSOILMAX: float | None = None
    RNABSORPTION: float | None = None
    RPABSORPTION: float | None = None
    RKABSORPTION: float | None = None
    BG_N_SUPPLY: float | None = None
    BG_P_SUPPLY: float | None = None
    BG_K_SUPPLY: float | None = None
    NAVAILI: float | None = None
    PAVAILI: float | None = None
    KAVAILI: float | None = None
    NMAX: float | None = None
    PMAX: float | None = None
    KMAX: float | None = None
    NSOILBASE: float | None = None
    NSOILBASE_FR: float | None = None
    PSOILBASE: float | None = None
    PSOILBASE_FR: float | None = None
    KSOILBASE: float | None = None
    KSOILBASE_FR: float | None = None

    # WATER BALANCE
    SMFCF: float | None = None
    SM0: float | None = None
    SMW: float | None = None
    CRAIRC: float | None = None
    SOPE: float | None = None
    KSUB: float | None = None
    RDMSOL: float | None = None
    IFUNRN: float | None = None
    SSMAX: float | None = None
    SSI: float | None = None
    WAV: float | None = None
    NOTINF: float | None = None
    SMLIM: float | None = None

    # EVAPOTRANSPIRATION / ATMOSPHERIC CO2
    CO2: float | None = None
    CO2EFFTB: list[float] | None = None
    CO2TRATB: list[float] | None = None
    CO2AMAXTB: list[float] | None = None

    # CO2 ASSIMILATION
    KDIFTB: list[float] | None = None
    EFFTB: list[float] | None = None
    AMAXTB: list[float] | None = None
    REFCO2L: float | None = None
    TMPFTB: list[float] | None = None
    TMNFTB: list[float] | None = None

    # RESPIRATION
    Q10: float | None = None
    RML: float | None = None
    RMO: float | None = None
    RMR: float | None = None
    RMS: float | None = None
    RFSETB: list[float] | None = None

    # CONVERSION EFFICIENCY OF ASSIMILATES
    CVL: float | None = None
    CVO: float | None = None
    CVR: float | None = None
    CVS: float | None = None

    # PARTITIONING
    FRTB: list[float] | None = None
    FLTB: list[float] | None = None
    FSTB: list[float] | None = None
    FOTB: list[float] | None = None

    # EMERGENCE
    TBASEM: float | None = None
    TEFFMX: float | None = None
    TSUMEM: float | None = None
    DTBEM: float | None = None

    # PHENOLOGICAL DEVELOPMENT
    IDSL: int | None = None
    DLO: float | None = None
    DLC: float | None = None
    TSUM1: float | None = None
    TSUM2: float | None = None
    TSUM3: float | None = None
    DTSMTB: list[float] | None = None
    DVSI: float | None = None
    DVSM: float | None = None
    DVSEND: float | None = None

    # VERNALIZATION
    VERNBASE: float | None = None
    VERNSAT: float | None = None
    VERNDVS: float | None = None
    VERNRTB: list[float] | None = None

    # DVS NPK UPTAKE AND TRANSLOCATION
    DVS_NPK_STOP: float | None = None
    DVS_NPK_TRANSL: float | None = None

    # INITIAL DRY MATTER
    TDWI: float | None = None

    # CROP GREEN AREA
    SLATB: list[float] | None = None
    SSATB: list[float] | None = None
    SPA: list[float] | None = None
    SPAN: float | None = None
    TBASE: float | None = None
    RGRLAI: float | None = None

    # ROOTING DEPTH
    RDI: float | None = None
    RRI: float | None = None
    RDMCR: float | None = None

    # DEATH RATES
    PERDL: float | None = None
    RDRROS: list[float] | None = None
    RDRRNPK: list[float] | None = None
    RDRRTB: list[float] | None = None
    RDRSTB: list[float] | None = None
    RDRSOB: list[float] | None = None
    RDRSOF: list[float] | None = None

    # WATER USE
    CFET: float | None = None
    DEPNR: float | None = None
    IAIRDU: int | None = None
    IOX: int | None = None

    # IMPACT OF N/P/K STRESS ON PROCESSES
    NTHRESH: float | None = None
    PTHRESH: float | None = None
    KTHRESH: float | None = None
    NLAI_NPK: float | None = None
    NSLA_NPK: float | None = None
    NPART: float | None = None
    NLUE_NPK: float | None = None
    NPK_TRANSLRT_FR: float | None = None
    RDRLV_NPK: float | None = None

    # MAXIMUM N/P/K UPTAKE RATES
    RNUPTAKEMAX: float | None = None
    RPUPTAKEMAX: float | None = None
    RKUPTAKEMAX: float | None = None

    # MAXIMUM, CRITICAL AND RESIDUAL NITROGEN
    NMAXLV_TB: list[float] | None = None
    NMAXRT_FR: float | None = None
    NMAXST_FR: float | None = None
    NMAXSO: float | None = None
    NCRIT_FR: float | None = None
    NRESIDLV: float | None = None
    NRESIDST: float | None = None
    NRESIDRT: float | None = None
    TCNT: int | None = None
    NFIX_FR: float | None = None

    # MAXIMUM, CRITICAL AND RESIDUAL PHOSPHORUS
    PMAXLV_TB: list[float] | None = None
    PMAXRT_FR: float | None = None
    PMAXST_FR: float | None = None
    PMAXSO: float | None = None
    PCRIT_FR: float | None = None
    PRESIDLV: float | None = None
    PRESIDST: float | None = None
    PRESIDRT: float | None = None
    TCPT: int | None = None

    # MAXIMUM, CRITICAL AND RESIDUAL POTASSIUM
    KMAXLV_TB: list[float] | None = None
    KMAXRT_FR: float | None = None
    KMAXST_FR: float | None = None
    KMAXSO: float | None = None
    KCRIT_FR: float | None = None
    KRESIDLV: float | None = None
    KRESIDST: float | None = None
    KRESIDRT: float | None = None
    TCKT: int | None = None


@dataclass
class MCfg:
    config_fpath: str | None = None
    model: str | None = None


@dataclass
class FCfg:
    config_fpath: str | None = None
    model: str | None = None
    input_vars: list[str] | None = None
    output_vars: list[str] | None = None
    obs: str | None = None  # all, avg
    len: int | None = None  # number of days to forecast
    # What the STFM is fed (wf_gym/envs/stfm_inputs). None = true model inputs, as in every trained run.
    inputs: dict[str, Any] | None = None


@dataclass
class WCfg:
    latitude: float | None = None  # 43.5
    longitude: float | None = None  # -113.5
    weather_input: list[str] | None = None
    crop_output: list[str] | None = None
    weather_output: list[str] | None = None
    start_day: int | None = None
    start_month: int | None = None
    year_range: list[int] | None = None


@dataclass
class EnvCfg:
    task: str = "wf-v0"  # wf-v0, sample-wf-v0
    num_envs: int | None = None
    seed: int | None = None
    device: str | None = None
    num_days: int | None = None
    action_space: str | None = None
    npkw_actions: list[int] | None = None
    fert_amount: float | None = None  # kg/ha
    irrig_amount: float | None = None  # cm/ha
    action_interval: int | None = None
    lag_time: int | None = None
    normalize_obs: bool | None = None
    past_weather: str | None = None  # all, avg, None
    future_weather: str | None = None  # all, avg, None
    future_weather_len: int | None = None
    future_weather_noise: float | None = None
    reward_model: str | None = None  # diffcost, diff
    rollout: bool | None = None
    rollout_type: str | None = None
    rollout_k: int | None = None
    rollout_scale: float | None = None


@dataclass
class MeasCfg:
    """Measure-or-not settings used by SampleWofostEnv (task: sample-wf-v0)."""

    measure_vars: list[str] = field(default_factory=list)  # subset of WConfig.crop_output
    action_mode: str = "joint"  # joint (fert + measure each step) | exclusive (fert OR measure)
    measure_all: bool = False  # a single action reveals all measure_vars
    noisy: bool = False  # adds a cheaper noisy-measure level
    costs: dict[str, float] = field(default_factory=dict)  # exact measurement cost, pre-scaling reward units
    noisy_costs: dict[str, float] = field(default_factory=dict)  # noisy measurement cost
    noise_std: dict[str, float] = field(default_factory=dict)  # std of noisy measurement, raw units
    cost_multiplier: float = 1.0
    fill: str = "placeholder"  # placeholder | last (hold the last measured value)
    mask_value: float = 0.0  # value of unmeasured vars (normalized space if normalize_obs)
    obs_mask: bool = True  # append binary measured-this-step flags
    obs_age: bool = False  # append steps since last measurement
    reveal_on_reset: bool = True  # first obs of an episode is fully observed


@dataclass
class Config:
    MConfig: MCfg = field(default_factory=MCfg)
    FConfig: dict[str, FCfg] = field(default_factory=dict)
    WConfig: WCfg = field(default_factory=WCfg)
    EnvConfig: EnvCfg = field(default_factory=EnvCfg)
    MeasureConfig: MeasCfg = field(default_factory=MeasCfg)
    MParams: MPCfg = field(default_factory=MPCfg)
    FParams: dict[str, MPCfg] = field(default_factory=dict)
