"""Train the season-level sampling (budget) policy with PPO (discrete_rsl_rl OnPolicyRunner).

Each of ``season.num_fields`` envs is a field drawn from the field prior; a step is one
season, in which the frozen control policy farms the field with the STFM's current
estimate and the budget sampler spends the chosen n samples; the STFM is then refit.
Reward: (-c n + gamma Phi' - Phi) / scale (``reward`` config), gamma = the PPO gamma.

The run directory holds the rsl_rl checkpoints (model_<it>.pt), configs/rl_config.yaml,
configs/stfm_rl_config.yaml and configs/meta.json (the control-policy run). Evaluate with

  python -m rl.hybrid.eval_sample --policies never fixed5 learned:<run_dir>

Usage:
  PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.train_sample --device cpu [--iterations N] [config overrides]
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import torch
from omegaconf import OmegaConf

from rl.hybrid.common import DEFAULT_LOG_DIR, build_extra_stfm_env, build_stack
from rl.util import build_runner_from_cfg, load_rl_config
from wf_stfm_rl import load_config
from wf_stfm_rl.env.season_env import SeasonVecEnv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml", help="wf_stfm_rl config")
    p.add_argument("--rl_config", default="_config/_rl_config/sample_rsl_config.yaml", help="rsl_rl train_cfg yaml")
    p.add_argument("--control_log_dir", default=DEFAULT_LOG_DIR, help="frozen control policy run (with its STFM)")
    p.add_argument("--checkpoint", default=None, help="control policy checkpoint (default: the run's best)")
    p.add_argument("--log_dir", default="_stfm_rl_runs/train_sample")
    p.add_argument("--run_name", default="")
    p.add_argument("--device", default="cpu", help="device of the season env (STFM, crop model)")
    p.add_argument("--rl_device", default=None, help="device of the PPO networks (default: --device)")
    p.add_argument("--iterations", type=int, default=None, help="default: runner.max_iterations")
    args, overrides = p.parse_known_args()
    return args, overrides


def build_env(cfg, args, gamma: float) -> SeasonVecEnv:
    E = int(cfg.season.num_fields)
    stack = build_stack(args.control_log_dir, cfg, E, args.device, checkpoint=args.checkpoint)
    rhat_env = None
    if cfg.features.rhat:
        rhat_env = build_extra_stfm_env(stack, args.control_log_dir, E * int(cfg.features.rhat_members), args.device)
    return SeasonVecEnv(stack, cfg, gamma=gamma, rhat_stfm_env=rhat_env)


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    rl = load_rl_config(args.rl_config)
    tcfg = rl["train_cfg"]
    if tcfg.get("num_steps_per_env") is None:
        tcfg["num_steps_per_env"] = int(cfg.season.K)
    elif int(tcfg["num_steps_per_env"]) % int(cfg.season.K):
        raise ValueError(f"num_steps_per_env {tcfg['num_steps_per_env']} is not a multiple of season.K {cfg.season.K}")
    gamma = float(tcfg["algorithm"]["gamma"])
    torch.manual_seed(int(tcfg.get("seed", 0)))

    name = f"{datetime.now():%Y%m%d_%H%M%S}" + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.join(args.log_dir, name)
    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    OmegaConf.save(cfg, f"{log_dir}/configs/stfm_rl_config.yaml")
    with open(f"{log_dir}/configs/meta.json", "w") as f:
        json.dump(
            {
                "control_log_dir": args.control_log_dir,
                "checkpoint": args.checkpoint,
                "overrides": overrides,
                "config": args.config,
                "rl_config": args.rl_config,
            },
            f,
            indent=1,
        )

    env = build_env(cfg, args, gamma)
    print(
        f"[INFO][TRAIN] {env.E} fields x K={env.K} seasons per iteration; actions {env.choices.tolist()}; "
        f"policy obs {env.get_observations()['policy'].shape[-1]}, privileged {env.get_observations()['privileged'].shape[-1]}; "
        f"gamma {gamma}; potential {cfg.reward.potential}; rhat {cfg.features.rhat} -> {log_dir}",
        flush=True,
    )
    # saves configs/rl_config.yaml (with the resolved num_steps_per_env) before the runner consumes it
    runner = build_runner_from_cfg(env, rl, log_dir=log_dir, device=args.rl_device or args.device)
    iters = args.iterations or int(tcfg["runner"]["max_iterations"])
    runner.learn(num_learning_iterations=iters)
    runner.save(os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt"))
    print(f"[INFO][TRAIN] done: {log_dir}")


if __name__ == "__main__":
    main()
