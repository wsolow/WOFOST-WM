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
    name: str = "cmaes"  # cmaes | bayesopt | random | adam | claude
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
    claude_eval_budget: int = 150  # claude: candidate evaluations the agent may request per refit
    claude_accept_worse: bool = True  # claude: keep the agent's submission even if its loss is worse
    claude_gradients: bool = True  # claude: show dL/du per coordinate in the refit brief
    seed: int = 0


@dataclass
class SamplerCfg:
    score: str = (
        "none"  # none | prediction_uncertainty | parameter_information | decision_disagreement_argmax | decision_disagreement_js | event
    )
    allocator: str = "random"  # random | fixed | all | threshold | budget_paced | planned | claude
    budget: int = 10  # samples per season, per env
    tau: float = 0.5  # threshold allocator
    warmup: int = 7  # budget_paced: days of score history before sampling
    min_gap: int = 1  # planned: minimum days between planned samples
    num_particles: int = 16  # particles for scores a-c
    obs_std: float = 0.05  # parameter_information: nominal obs std, normalized units
    claude_mode: str = (
        "window"  # claude allocator: window (choose days every claude_window days) | rule (python rule per episode)
    )
    claude_window: int = 7  # claude window mode: days per decision
    claude_max_rule_errors: int = 20  # claude rule mode: errors in one season before falling back to random
    seed: int = 0


@dataclass
class NoiseCfg:
    name: str = "none"  # none | gaussian
    std: dict[str, float] = field(default_factory=dict)  # raw units, per output var
    seed: int = 0


@dataclass
class AgentCfg:
    """Coding agent (Claude Code) reached through the file bridge, for optim.name=claude / sampler.allocator=claude."""

    backend: str = (
        "interactive"  # interactive (a `claude` session serves the bridge) | headless (`claude -p` per request)
    )
    bridge_dir: str | None = None  # None = <run out>/claude_bridge
    timeout_s: float = 3600.0  # max wait for a refit answer
    sample_timeout_s: float = 900.0  # max wait for a sampling answer
    poll_s: float = 0.2
    fallback: str = "cmaes"  # refit without an answer: cmaes | none (keep the current params)
    claude_cmd: str = "claude"  # headless: executable (may include arguments)
    model: str | None = None  # headless: --model
    headless_resume: bool = True  # headless: one Claude session across requests (--session-id / --resume)
    headless_max_turns: int | None = None  # headless: --max-turns
    allowed_tools: list[str] = field(default_factory=list)  # headless: extra --allowedTools entries
    on_limit: str = "wait"  # headless, usage limit hit: wait (sleep until the reset, retry the request) | fallback
    limit_wait_s: float = 1800.0  # headless: sleep between retries when the reset time can't be parsed
    headless_lean: bool = (
        True  # headless: only the needed built-in tools, no MCP servers, no skills (fewer tokens/call)
    )
    effort: str | None = None  # headless: --effort (low | medium | high | xhigh | max)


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
class InputsCfg:
    """What the env feeds the policy's STFM (``wf_gym.envs.stfm_inputs``). ``name: true`` leaves the env
    config untouched. Fields left at None are not passed on (the provider's defaults apply)."""

    name: str = "true"  # true | noisy (A) | climatology (B) | uptake_model (D)
    vars: list[str] | None = None  # noisy / climatology: which inputs (default: all)
    bias_std: float | None = None  # noisy: per-season log bias std (0.2)
    std: float | None = None  # noisy: AR(1) log noise std (0.1)
    rho: float | None = None  # noisy: AR(1) correlation (0.9)
    seed: int | None = None  # noisy: default loop.seed
    # climatology: table; default _stfm_runs/_inputs/<lag>/<policy>/climatology.npz (rl/stfm/make_input_climatology.py)
    path: str | None = None
    params_path: str | None = None  # uptake_model: fitted defaults; default .../uptake_model.yaml next to the table
    tbase: float | None = None  # uptake_model: GDD base temperature (0)
    bounds_file: str | None = None  # uptake_model: default _config/_stfm_optim_config/bounds/uptake_model.yaml


@dataclass
class StfmConfig:
    params: ParamCfg = field(default_factory=ParamCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    noise: NoiseCfg = field(default_factory=NoiseCfg)
    loop: LoopCfg = field(default_factory=LoopCfg)
    inputs: InputsCfg = field(default_factory=InputsCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.structured(StfmConfig)
    if path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg
