"""Active STFM parameter learning with a frozen policy in a shifted crop domain.

    python -m rl.stfm.run_stfm_optim \
      --log_dir _experiments/.../stfm/nitro/20261122_191216 \
      --crop_dir _config/_crop_config/nitro_mod \
      --history _data/nitro_mod/nitro/<file>.npz \
      --config _config/_stfm_optim_config/default.yaml \
      sampler.score=prediction_uncertainty sampler.allocator=budget_paced

The true WOFOST model runs with ``<crop_dir>/wheat.yaml`` MParams; the policy's STFM
starts from its trained (stale) FParams and is refit after every episode on all data
so far (history + online samples). Every ``loop.eval_every`` episodes the policy is
evaluated on ``loop.eval_years`` with the current STFM params. Trailing ``key=value``
arguments override the STFM config.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.env import StfmEnv, StfmSimulator
from wf_stfm_optim.env.params import ParamSpace
from wf_stfm_optim.stfm_pipeline import StfmLoop

from rl.eval.eval_new_domain import STFM, STFM_NAMES, domain_overrides
from rl.eval.eval_util import best_checkpoint
from rl.util import load_policy, load_runner
from wf_stfm_optim import build_optimizer, build_sampler, load_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log_dir", required=True, help="Trained STFM agent run directory")
    parser.add_argument("--checkpoint", help="Checkpoint in --log_dir (default: highest Train/mean_reward)")
    parser.add_argument(
        "--crop_dir", required=True, help="Crop config of the new domain, e.g. _config/_crop_config/nitro_mod"
    )
    parser.add_argument("--history", nargs="*", default=[], help="Historical .npz files from rl/data/gen_data.py")
    parser.add_argument("--config", default="_config/_stfm_optim_config/default.yaml")
    parser.add_argument("--out", help="Output directory (default: _stfm_runs/<crop_dir>/<stfm>/<timestamp>)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sp", default="reactive_nitrogen", help="Standard-practice policy with --no-rl")
    args, overrides = parser.parse_known_args()
    return args, overrides


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    log_dir, crop_dir = Path(args.log_dir), Path(args.crop_dir)

    trained_fcfg = OmegaConf.load(log_dir / "configs" / "env_config.yaml").FConfig[cfg.loop.forecast_name]
    stfm = STFM_NAMES.get(trained_fcfg.model)
    if stfm is None:
        raise SystemExit(f"Unknown forecasting model {trained_fcfg.model}; expected one of {sorted(STFM_NAMES)}")

    # True model: new MParams. Policy's STFM: trained FParams (refit by the loop).
    override = OmegaConf.merge(
        domain_overrides(crop_dir, stfm, "mparams"), OmegaConf.create({"EnvConfig": {"device": args.device}})
    )
    lo, hi = cfg.loop.eval_years
    env, env_cfg = load_env(str(log_dir), cfg.loop.num_envs, override)
    eval_env, _ = load_env(str(log_dir), hi - lo + 1, override)

    if args.rl:
        checkpoint = args.checkpoint or best_checkpoint(str(log_dir))[0]
        print(f"[INFO][STFM] Using checkpoint {checkpoint}")
        runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
        policy = load_policy(runner, str(log_dir / checkpoint), device=args.device)
    else:
        policy = create_policy(args.sp, env, env_cfg)

    fname = cfg.loop.forecast_name
    fcfg = env_cfg.FConfig[fname]
    # The structured config carries every MPCfg field; keep the ones this STFM sets
    base_params = {
        k: v for k, v in OmegaConf.to_container(env_cfg.FParams[fname], resolve=True).items() if v is not None
    }
    bounds = cfg.params.bounds_file or f"_config/_stfm_optim_config/bounds/{stfm}.yaml"
    if not Path(bounds).is_file():
        if cfg.params.bounds_file:
            raise SystemExit(f"params.bounds_file {bounds} does not exist")
        print(
            f"[WARN][STFM] No bounds file at {bounds}; using +-{cfg.params.rel_bounds:.0%} relative bounds for every FParam"
        )
    space = ParamSpace(
        base_params,
        names=list(cfg.params.names) if cfg.params.names is not None else None,
        exclude=list(cfg.params.exclude),
        bounds=bounds if Path(bounds).is_file() else None,
        rel=cfg.params.rel_bounds,
        zero_bounds=list(cfg.params.zero_bounds),
    )
    print(f"[INFO][STFM] Fitting {space.dim} coordinates of {len(space.names)} {stfm} FParams")
    sim = StfmSimulator(fcfg.model, fcfg.input_vars, fcfg.output_vars, base_params, space, args.device)

    crop_vars = list(env_cfg.WConfig.crop_output) + ["WSO"]
    weather_vars = list(env_cfg.WConfig.weather_input)
    online = StfmEnv(env, space, sim, crop_vars, weather_vars, fname, cfg.loop.max_steps)
    evaluator = StfmEnv(eval_env, space, sim, crop_vars, weather_vars, fname, cfg.loop.max_steps)

    dataset = StfmDataset(fcfg.input_vars, fcfg.output_vars)
    for path in args.history:
        for traj in StfmDataset.from_npz(path, fcfg.input_vars, fcfg.output_vars).trajs:
            dataset.add(traj)
    if args.history:
        print(
            f"[INFO][STFM] History: {dataset.num_seasons} seasons, years {sorted(dataset.years)}, "
            f"{dataset.num_observed} sampled days"
        )

    theta0 = space.encode(base_params)
    true_params = OmegaConf.to_container(OmegaConf.load(crop_dir / STFM[stfm]).FParams, resolve=True)
    theta_true = space.encode(true_params)

    out = Path(args.out or Path("_stfm_runs") / crop_dir.name / stfm / time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(
        OmegaConf.create(
            {
                "log_dir": str(log_dir),
                "crop_dir": str(crop_dir),
                "history": list(args.history),
                "stfm": stfm,
                "rl": args.rl,
                "sp": args.sp,
                "labels": space.labels,
                "theta_true": theta_true.tolist(),
            }
        ),
        out / "run.yaml",
    )
    print(f"[INFO][STFM] Writing to {out}; initial param error {np.sqrt(np.mean((theta0 - theta_true) ** 2)):.4f}")

    loop = StfmLoop(
        online,
        evaluator,
        policy,
        dataset,
        build_optimizer(space.dim, cfg.optim),
        build_sampler(cfg.sampler),
        cfg,
        theta0,
        str(out),
        theta_true,
    )
    loop.run()


if __name__ == "__main__":
    main()
