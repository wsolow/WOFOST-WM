"""Configuration for STFM sampling-policy training and evaluation.

``StfmRlConfig`` extends ``wf_stfm_optim``'s ``StfmConfig`` (params / optim / sampler /
noise / loop / agent) with the sections this package adds. Loaded with OmegaConf from
``_config/_stfm_rl_config/<name>.yaml`` on top of these defaults; dotlist overrides
(``field.names=[NMAX]``) are applied last. Later milestones add their sections here.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf
from wf_stfm_optim.util import OptimCfg, ParamCfg, StfmConfig

DEFAULT_FIELD_NAMES = ["RNPKRUNOFF", "NMAX", "BG_N_SUPPLY"]
# Held-out test fields (since 2026-12-11). They also move the runoff rain-axis knots and change
# RNABSORPTION / RNSOILMAX, which the fit space cannot represent: they are misspecified fields,
# scored against a dense-data reference fit (``FieldPrior.misspecified``, ``SeasonVecEnv``).
DEFAULT_HELDOUT = [
    "_config/_crop_config/wheat/nitro_mod1",
    "_config/_crop_config/wheat/nitro_mod2",
    "_config/_crop_config/wheat/nitro_mod3",
]


@dataclass
class RlParamCfg(ParamCfg):
    """wf_stfm_optim's refit-space config plus tables fitted on y only (see ``FitSpace``)."""

    y_only: list[str] = field(default_factory=lambda: ["RNPKRUNOFF"])  # rain axis is never varied by fields


@dataclass
class RlOptimCfg(OptimCfg):
    """wf_stfm_optim's optimizer config plus the batched refit's schedule and Levenberg-Marquardt.

    ``name``: adam (``BatchedAdam``, the default) | lm (``BatchedLM``). A field's first refit is
    cold: ``iters`` x ``n_starts`` (random starts around the incumbent). Later refits are warm:
    ``warm_iters`` x ``warm_starts``, from the incumbent plus the best previous final iterates
    (None: the cold values, i.e. no schedule). Early stopping (``early_stop_tol`` not None) ends a
    batched refit once no field's best loss improved by more than that relative amount over the
    last ``early_stop_patience`` iterations.
    """

    warm_iters: int | None = None
    warm_starts: int | None = None
    early_stop_tol: float | None = None
    early_stop_patience: int = 5
    # lm: damping lambda (Marquardt: lambda x diag(J^T J)), multiplied by lm_up after a rejected
    # step and by lm_down after an accepted one; Jacobian by forward differences of step lm_fd_step
    # in logit space (the STFM runs in float32)
    lm_lambda0: float = 1e-2
    lm_up: float = 10.0
    lm_down: float = 0.3
    lm_fd_step: float = 1e-3
    lm_eps: float = 1e-9  # added to the diagonal: J^T J is near singular on the parameter ridge
    lm_max_step: float = 2.0  # per-coordinate cap on a step, in logit space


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
    # Misspecified fields (FieldPrior.misspecified, e.g. the held-out ones): theta* is replaced by a
    # reference fit (optim config, starting from the projection) on every day of these many seasons
    # (years from the env's pool, None = all of them); oracle, regret and parameter error use it.
    reference_years: int | None = None
    seed: int = 0


@dataclass
class SeasonCfg:
    """Meta-episodes: ``num_fields`` fields in parallel, ``K`` seasons each, one budget action per season."""

    num_fields: int = 32  # E: parallel fields (envs of the batched env)
    K: int = 5  # seasons per field per meta-episode
    budget_choices: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 5, 7, 10, 15, 20])  # action i -> n_k
    train_years: list[int] | None = None  # inclusive [lo, hi] for online and potential seasons; None = env year_range
    ood_frac: float = 0.0  # fraction of training fields drawn out of distribution
    year_order: str = (
        "random"  # random: each field's years drawn without replacement | chronological: consecutive years from a random start (deployment)
    )
    drift_std: float = (
        0.0  # field drift: per season, prior coordinates random-walk with std = drift_std x prior box width
    )
    # refit on the last W calendar seasons only (None: all); with drift, older data are stale. Seasons
    # without samples count toward W (staleness is a matter of time, not of sample count).
    data_window: int | None = None
    # Horizon that scales the season-progress features (None: K). Deployment runs longer than
    # training: pass the training K so the features stay in the range the policy saw.
    feature_horizon: int | None = None
    seed: int = 0
    # Random stream of this env (parallel workers): None keys every generator by [seed, episode, ...]
    # (the single-process layout); an int s keys it by [seed, s, episode, ...], so workers draw
    # different fields, costs, years and seeds.
    stream: int | None = None


@dataclass
class RewardCfg:
    """r_k = (-c n_k - w_on rho_k + H (gamma Phi_{k+1} - Phi_k)) / scale, Phi from the true field
    (training only), rho_k the online regret of season k (``belief.regret.objective_reward``)."""

    # terminal: w_on 0, H 1 (final estimate only) | online: w_on 1, H 0 (net value of the K
    # seasons) | online+terminal: w_on 1, H = tail_seasons (net value + the final estimate's tail)
    objective: str = "online+terminal"
    tail_seasons: float = 5.0
    potential: str = "regret"  # regret (true-regret potential) | param_error | forecast_rmse (cheap proxies)
    phi_years: int = 3  # regret: seasons per evaluation, years drawn per field per meta-episode
    proxy_scale: float = 5000.0  # proxies: Phi = -proxy_scale * error, to put it on the profit scale
    cost: list[float] = field(default_factory=lambda: [0.0, 200.0])  # per-sample cost, uniform per field per episode
    scale: float = 1000.0  # reward divisor (PPO prefers O(1) rewards)


@dataclass
class FeatureCfg:
    """Season-level observations of the budget policy."""

    rhat: bool = False  # deployable expected regret over population members (ablation switch)
    rhat_members: int = 8  # population members simulated as the true field
    rhat_years: int = 1  # seasons per member


@dataclass
class BeliefCfg:
    """The population (posterior stand-in) after each refit."""

    method: str = "likelihood"  # topk | likelihood | bootstrap (rl.hybrid.check_coverage compares them)
    # theta_hat (the STFM the control policy uses, and Phi): refit (Adam's best; default.yaml uses
    # 50 iters x 16 starts) | posterior_mean of the population (fields without samples keep the
    # trained params) | oracle (theta*, evaluation upper bound). M3: refit >> posterior_mean.
    estimate: str = "refit"
    num_particles: int = 16  # P particles handed to the timing score and R-hat
    temperature: float | None = None  # topk: weights softmax(-(L - min) / T); None = loss std
    # likelihood: importance sampling, Gaussian likelihood of the samples with std obs_std
    obs_std: float = 0.5  # tuned by the coverage check (normalized output units)
    num_candidates: int = 512  # candidates per field per season
    # STFM copies per likelihood replay (candidates x seasons x fields); None = optim.max_models.
    # Bigger means fewer sequential replays: the replay is overhead bound, so this is the main cost lever.
    max_models: int | None = None
    local_frac: float = 0.5  # proposal: share of candidates drawn around theta_hat ...
    local_std: float = 0.1  # ... with this std (unit space)
    proposal_std: float = 0.5  # ... the rest around the trained params with this std (fixed: priors reweight cheaply)
    prior_std: float = 0.4  # prior: normal around the trained params, truncated to the unit box (tuned with obs_std)
    adapt_sigmas: list[float] = field(
        default_factory=lambda: [0.2, 0.05, 0.02]
    )  # tempered adaptive rounds (obs std each)
    # incremental: keep each field's candidates across seasons (IncrementalLikelihoodBuilder): replay
    # them on the new season only, add `incremental_rounds` adaptive rounds of `round_candidates`
    # (None: num_candidates) at std adapt_sigmas[-1], keep the newest `pool_rounds` rounds
    incremental: bool = False
    round_candidates: int | None = None
    incremental_rounds: int = 1
    pool_rounds: int = 4
    adapt_centers: int = 64  # adaptive rounds: resampled centers per field
    adapt_bandwidth: float = 0.5  # adaptive rounds: kernel std = bandwidth x weighted std per coordinate
    defensive_frac: float = 0.2  # adaptive rounds: share of candidates from the broad proposal
    # bootstrap: num_particles refits per field on resampled sample days
    bootstrap_iters: int = 5  # Adam iterations per replicate, from theta_hat


@dataclass
class StfmRlConfig(StfmConfig):
    # dataclasses.field: the attribute named ``field`` shadows the bare name in this class body
    params: RlParamCfg = dataclasses.field(default_factory=RlParamCfg)
    optim: RlOptimCfg = dataclasses.field(default_factory=RlOptimCfg)
    field: FieldCfg = dataclasses.field(default_factory=FieldCfg)
    season: SeasonCfg = dataclasses.field(default_factory=SeasonCfg)
    reward: RewardCfg = dataclasses.field(default_factory=RewardCfg)
    features: FeatureCfg = dataclasses.field(default_factory=FeatureCfg)
    belief: BeliefCfg = dataclasses.field(default_factory=BeliefCfg)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.structured(StfmRlConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
