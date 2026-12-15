"""Policy sensitivity to STFM parameters: evaluate a frozen policy with many STFM parameter sets.

    python -m rl.stfm.run_stfm_noise \
      --log_dir _hpc_experiments/reduced_vars/idaho_lag0/default/stfm/20261126_172824 \
      --crop_dir _config/_crop_config/wheat/nitro_mod1 \
      --config _exp_config/stfm/configs/param_sensitivity.yaml \
      sensitivity.random.num=100

Same setup as ``rl.stfm.run_stfm_optim``: the true WOFOST model runs with ``<crop_dir>/wheat.yaml`` MParams
and the policy's STFM starts from its trained FParams (default); the oracle is ``<crop_dir>``'s FParams.
Every parameter set (default, oracle, then the ``sensitivity.methods`` generators) is evaluated on
``loop.eval_years`` x ``loop.eval_episodes``; profit, forecast RMSE/bias and the parameters are written to
``<out>/results.jsonl`` and, at the end, ``<out>/results.npz``. Rerunning with the same ``--out`` resumes.
Trailing ``key=value`` arguments override the config (``wf_stfm_optim.exp.param_sensitivity.config``).

Default output: _stfm_runs/noise/<lag>/<domain>/<policy run>/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env
from wf_stfm_optim.env import StfmEnv
from wf_stfm_optim.exp.param_sensitivity import load_noise_config, run_sensitivity

from rl.eval.eval_new_domain import STFM, STFM_NAMES, domain_overrides
from rl.eval.eval_util import best_checkpoint
from rl.stfm.run_stfm_optim import build_space, provider_config
from rl.util import load_policy, load_runner


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log_dir", required=True, help="Trained STFM agent run directory")
    parser.add_argument("--checkpoint", help="Checkpoint in --log_dir (default: highest Train/mean_reward)")
    parser.add_argument("--crop_dir", required=True, help="Crop config of the new domain")
    parser.add_argument("--config", default="_exp_config/stfm/configs/param_sensitivity.yaml")
    parser.add_argument("--out", help="Output directory (default: _stfm_runs/noise/<lag>/<domain>/<policy run>)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sp", default="reactive_nitrogen", help="Standard-practice policy with --no-rl")
    return parser.parse_known_args()


def main() -> None:
    args, overrides = parse_args()
    cfg = load_noise_config(args.config, overrides)
    log_dir, crop_dir = Path(args.log_dir), Path(args.crop_dir)

    trained_fcfg = OmegaConf.load(log_dir / "configs" / "env_config.yaml").FConfig[cfg.loop.forecast_name]
    stfm = STFM_NAMES.get(trained_fcfg.model)
    if stfm is None:
        raise SystemExit(f"Unknown forecasting model {trained_fcfg.model}; expected one of {sorted(STFM_NAMES)}")

    # True model: new MParams. Policy's STFM: whatever parameter set is being evaluated.
    override = OmegaConf.merge(
        domain_overrides(crop_dir, stfm, "mparams"), OmegaConf.create({"EnvConfig": {"device": args.device}})
    )
    inputs_cfg = provider_config(cfg, log_dir)
    if inputs_cfg is not None:
        override = OmegaConf.merge(override, {"FConfig": {cfg.loop.forecast_name: {"inputs": inputs_cfg}}})
        print(f"[INFO][SENS] STFM inputs: {inputs_cfg}")
    lo, hi = cfg.loop.eval_years
    eval_env, env_cfg = load_env(str(log_dir), hi - lo + 1, override)

    if args.rl:
        checkpoint = args.checkpoint or best_checkpoint(str(log_dir))[0]
        print(f"[INFO][SENS] Using checkpoint {checkpoint}")
        runner = load_runner(eval_env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
        policy = load_policy(runner, str(log_dir / checkpoint), device=args.device)
    else:
        checkpoint = None
        policy = create_policy(args.sp, eval_env, env_cfg)

    fname = cfg.loop.forecast_name
    space, sim, base_params = build_space(
        cfg, env_cfg, eval_env.unwrapped.stfm_input_providers[fname], stfm, args.device
    )
    crop_vars = list(env_cfg.WConfig.crop_output) + ["WSO"]
    weather_vars = list(env_cfg.WConfig.weather_input)
    evaluator = StfmEnv(eval_env, space, sim, crop_vars, weather_vars, fname, cfg.loop.max_steps)

    theta0 = space.encode(base_params)
    true_params = OmegaConf.to_container(OmegaConf.load(crop_dir / STFM[stfm]).FParams, resolve=True)
    theta_true = space.encode(true_params)
    if space.input_names:
        raise SystemExit("The oracle has no value for input-model parameters: use inputs.name=true|noisy|climatology")

    out = Path(args.out or Path("_stfm_runs/noise") / log_dir.parts[-4] / crop_dir.name / log_dir.name)
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(
        OmegaConf.create(
            {
                "log_dir": str(log_dir),
                "checkpoint": checkpoint,
                "crop_dir": str(crop_dir),
                "stfm": stfm,
                "rl": args.rl,
                "sp": args.sp,
                "labels": space.labels,
                "theta_default": theta0.tolist(),
                "theta_true": theta_true.tolist(),
                "inputs": inputs_cfg or {"name": "true"},
            }
        ),
        out / "run.yaml",
    )
    OmegaConf.save(cfg, out / "noise_config.yaml")
    print(f"[INFO][SENS] Writing to {out}; default-oracle distance {np.sqrt(np.mean((theta0 - theta_true) ** 2)):.4f}")
    run_sensitivity(evaluator, policy, space, theta0, theta_true, cfg, out)


if __name__ == "__main__":
    main()
