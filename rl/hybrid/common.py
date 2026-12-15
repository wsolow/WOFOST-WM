"""Shared setup for the sampling-policy scripts: env(s), frozen control policy, STFM fit
space and simulator, and the field prior.

Same construction as ``rl.stfm.run_stfm_optim.main``, except that the env keeps the
trained domain's MParams: fields (true soil parameters) are written per env with
``wf_stfm_rl.fields.apply_fields`` instead of coming from one crop dir.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env
from wf_stfm_optim.env import StfmEnv, StfmSimulator
from wf_stfm_optim.env.params import ParamSpace, _declares

from rl.eval.eval_new_domain import STFM_NAMES
from rl.eval.eval_util import best_checkpoint
from rl.util import load_policy, load_runner
from wf_stfm_rl.fields import FieldBatch, FieldPrior, load_named_fields, soil_base
from wf_stfm_rl.fit_space import FitSpace

# Default frozen control policy: lag0 nitro-STFM agent
DEFAULT_LOG_DIR = "_hpc_experiments/reduced_vars/idaho_lag0/default/stfm/20261126_172824"


@dataclass
class Stack:
    env: object  # rsl_rl-wrapped WofostEnv, cfg.loop.num_envs envs
    env_cfg: DictConfig
    policy: object  # frozen control policy (stochastic act_inference, as in the evals)
    stfm: str  # "nitro"
    fcfg: DictConfig  # FConfig of the policy's STFM
    base_params: dict  # trained (stale) FParams
    space: FitSpace  # STFM refit space
    sim: StfmSimulator
    stfm_env: StfmEnv
    crop_vars: list[str]
    weather_vars: list[str]
    soil_keys: list[str]  # FParams keys the true model shares (a field sets these)
    prior: FieldPrior
    heldout: FieldBatch
    checkpoint: str | None


def load_frozen_policy(
    env, env_cfg, log_dir: Path, checkpoint: str | None, device: str, rl: bool = True, sp: str = "reactive_nitrogen"
):
    if not rl:
        return create_policy(sp, env, env_cfg), None
    checkpoint = checkpoint or best_checkpoint(str(log_dir))[0]
    runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=device)
    return load_policy(runner, str(log_dir / checkpoint), device=device), checkpoint


def build_stack(
    log_dir: str,
    cfg: DictConfig,
    num_envs: int,
    device: str = "cuda",
    checkpoint: str | None = None,
    rl: bool = True,
    sp: str = "reactive_nitrogen",
    env_override: DictConfig | None = None,
) -> Stack:
    log_dir = Path(log_dir)
    fname = cfg.loop.forecast_name
    trained_fcfg = OmegaConf.load(log_dir / "configs" / "env_config.yaml").FConfig[fname]
    stfm = STFM_NAMES.get(trained_fcfg.model)
    if stfm != "nitro":
        raise SystemExit(f"wf_stfm_rl supports the nitro STFM only; {log_dir} uses {trained_fcfg.model}")

    override = OmegaConf.create({"EnvConfig": {"device": device}})
    if env_override is not None:
        override = OmegaConf.merge(override, env_override)
    env, env_cfg = load_env(str(log_dir), num_envs, override)
    policy, checkpoint = load_frozen_policy(env, env_cfg, log_dir, checkpoint, device, rl, sp)

    fcfg = env_cfg.FConfig[fname]
    base_params = {
        k: v for k, v in OmegaConf.to_container(env_cfg.FParams[fname], resolve=True).items() if v is not None
    }
    bounds = cfg.params.bounds_file
    if not bounds or not Path(bounds).is_file():
        raise SystemExit(f"params.bounds_file {bounds} does not exist")
    space = FitSpace(
        base_params,
        names=list(cfg.params.names) if cfg.params.names is not None else None,
        exclude=list(cfg.params.exclude),
        bounds=bounds,
        rel=cfg.params.rel_bounds,
        zero_bounds=list(cfg.params.zero_bounds),
        y_only=list(cfg.params.get("y_only") or []),
    )
    sim = StfmSimulator(fcfg.model, fcfg.input_vars, fcfg.output_vars, base_params, space, device)
    crop_vars = list(env_cfg.WConfig.crop_output) + ["WSO"]
    weather_vars = list(env_cfg.WConfig.weather_input)
    stfm_env = StfmEnv(env, space, sim, crop_vars, weather_vars, fname, cfg.loop.max_steps)

    # A field sets the soil parameters the STFM shares with the true model
    soil_keys = [k for k in base_params if _declares(env.unwrapped.model, k)]
    mparams = OmegaConf.to_container(env_cfg.MParams, resolve=True)
    prior = FieldPrior.from_file(cfg.field.bounds_file, soil_base(mparams, soil_keys), list(cfg.field.names))
    heldout = load_named_fields(list(cfg.field.heldout_crop_dirs), soil_keys, cfg.field.crop_file)
    return Stack(
        env,
        env_cfg,
        policy,
        stfm,
        fcfg,
        base_params,
        space,
        sim,
        stfm_env,
        crop_vars,
        weather_vars,
        soil_keys,
        prior,
        heldout,
        checkpoint,
    )


def build_extra_stfm_env(
    stack: Stack, log_dir: str, num_envs: int, device: str = "cuda", max_steps: int = 1000
) -> StfmEnv:
    """Another batched env with the same configs (e.g. the R-hat env), sharing the stack's
    fit space and simulator. The control policy is shared too (it is batch-size agnostic)."""
    env, _ = load_env(str(log_dir), num_envs, OmegaConf.create({"EnvConfig": {"device": device}}))
    return StfmEnv(
        env, stack.space, stack.sim, stack.crop_vars, stack.weather_vars, stack.stfm_env.forecast_name, max_steps
    )


def make_season_env(
    cfg: DictConfig,
    control_log_dir: str = DEFAULT_LOG_DIR,
    device: str = "cpu",
    checkpoint: str | None = None,
    gamma: float = 0.99,
):
    """A ``SeasonVecEnv`` (with its R-hat env when ``features.rhat``) for ``cfg``. Module level, so
    ``ParallelSeasonVecEnv`` can build one per worker (``functools.partial`` of this)."""
    from wf_stfm_rl.env.season_env import SeasonVecEnv

    E = int(cfg.season.num_fields)
    stack = build_stack(control_log_dir, cfg, E, device, checkpoint=checkpoint)
    rhat_env = None
    if cfg.features.rhat:
        rhat_env = build_extra_stfm_env(stack, control_log_dir, E * int(cfg.features.rhat_members), device)
    return SeasonVecEnv(stack, cfg, gamma=gamma, rhat_stfm_env=rhat_env)
