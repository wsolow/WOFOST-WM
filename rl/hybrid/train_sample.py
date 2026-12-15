"""Train a sampling policy with PPO (discrete_rsl_rl OnPolicyRunner).

``--level season`` (default): the season-level budget policy. Each of
``season.num_fields`` envs is a field drawn from the field prior; a step is one season,
in which the frozen control policy farms the field with the STFM's current estimate and
the budget sampler spends the chosen n samples; the STFM is then refit. Reward:
(-c n + gamma Phi' - Phi) / scale (``reward`` config), gamma = the PPO gamma.

``--level day``: the within-season allocator (``DayVecEnv``): a step is one day, the
action is sample / don't, under the season budget (random non-zero budget choices, or
``--season_policy``). Reward: -c / scale per sample, (gamma Phi' - Phi) / scale at the
season's end. Use ``_config/_rl_config/sample_day_rsl_config.yaml``.

The run directory holds the rsl_rl checkpoints (model_<it>.pt), configs/rl_config.yaml,
configs/stfm_rl_config.yaml and configs/meta.json (the control-policy run). Evaluate a
season-level run with

  python -m rl.hybrid.eval_sample --policies never fixed5 learned:<run_dir>

Usage:
  PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.train_sample --device cpu [--iterations N] [config overrides]

The season env is CPU and overhead bound (a GPU is slower). Split the fields over CPU worker
processes, one torch thread each:
  OMP_NUM_THREADS=1 PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.train_sample --device cpu --workers 16 \
      season.num_fields=64
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from functools import partial

import torch
from omegaconf import OmegaConf

from rl.hybrid.common import DEFAULT_LOG_DIR, build_extra_stfm_env, build_stack, make_season_env
from rl.util import build_runner_from_cfg, load_rl_config
from wf_stfm_rl import load_config
from wf_stfm_rl.env.day_env import DayVecEnv
from wf_stfm_rl.env.parallel import ParallelSeasonVecEnv
from wf_stfm_rl.env.season_env import SeasonVecEnv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml", help="wf_stfm_rl config")
    p.add_argument(
        "--rl_config",
        default=None,
        help="rsl_rl train_cfg yaml (default: sample_rsl_config.yaml / sample_day_rsl_config.yaml)",
    )
    p.add_argument("--control_log_dir", default=DEFAULT_LOG_DIR, help="frozen control policy run (with its STFM)")
    p.add_argument("--checkpoint", default=None, help="control policy checkpoint (default: the run's best)")
    p.add_argument("--log_dir", default="_stfm_rl_runs/train_sample")
    p.add_argument("--run_name", default="")
    p.add_argument("--device", default="cpu", help="device of the season env (STFM, crop model)")
    p.add_argument("--rl_device", default=None, help="device of the PPO networks (default: --device)")
    p.add_argument("--iterations", type=int, default=None, help="default: runner.max_iterations")
    p.add_argument(
        "--level",
        choices=["season", "day"],
        default="season",
        help="season: budget policy (SeasonVecEnv); day: within-season allocator (DayVecEnv)",
    )
    p.add_argument(
        "--season_policy",
        default=None,
        help="day level: season budgets from this eval policy (e.g. fixed5, learned:<run>); default random",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="season level: split the fields over this many CPU worker processes (ParallelSeasonVecEnv); 1 = in process",
    )
    p.add_argument("--threads_per_worker", type=int, default=1, help="torch threads per worker process")
    p.add_argument("--gpu_mem_fraction", type=float, default=None, help="cap this process's CUDA memory (shared GPUs)")
    args, overrides = p.parse_known_args()
    if args.rl_config is None:
        name = "sample_rsl_config.yaml" if args.level == "season" else "sample_day_rsl_config.yaml"
        args.rl_config = f"_config/_rl_config/{name}"
    return args, overrides


def build_env(cfg, args, gamma: float):
    E = int(cfg.season.num_fields)
    if args.workers > 1:
        if args.level != "season":
            raise SystemExit("--workers > 1 supports --level season only")
        factory = partial(
            make_season_env,
            control_log_dir=args.control_log_dir,
            device=args.device,
            checkpoint=args.checkpoint,
            gamma=gamma,
        )
        return ParallelSeasonVecEnv(factory, cfg, args.workers, args.device, args.threads_per_worker)
    stack = build_stack(args.control_log_dir, cfg, E, args.device, checkpoint=args.checkpoint)
    if args.level == "day":
        budget_fn = None
        if args.season_policy:
            from wf_stfm_rl.eval import build_policy

            season_policy = build_policy(args.season_policy, args.device)
            budget_fn = lambda env: season_policy(env.outer)  # noqa: E731
        return DayVecEnv(stack, cfg, gamma=gamma, budget_fn=budget_fn)
    rhat_env = None
    if cfg.features.rhat:
        rhat_env = build_extra_stfm_env(stack, args.control_log_dir, E * int(cfg.features.rhat_members), args.device)
    return SeasonVecEnv(stack, cfg, gamma=gamma, rhat_stfm_env=rhat_env)


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    rl = load_rl_config(args.rl_config)
    tcfg = rl["train_cfg"]
    gamma = float(tcfg["algorithm"]["gamma"])
    torch.manual_seed(int(tcfg.get("seed", 0)))
    if args.gpu_mem_fraction and str(args.device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)

    name = f"{datetime.now():%Y%m%d_%H%M%S}" + (f"_{args.run_name}" if args.run_name else "")
    log_dir = os.path.join(args.log_dir, name)
    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    OmegaConf.save(cfg, f"{log_dir}/configs/stfm_rl_config.yaml")
    with open(f"{log_dir}/configs/meta.json", "w") as f:
        json.dump(
            {
                "level": args.level,
                "season_policy": args.season_policy,
                "control_log_dir": args.control_log_dir,
                "checkpoint": args.checkpoint,
                "overrides": overrides,
                "config": args.config,
                "rl_config": args.rl_config,
                "device": args.device,
                "workers": args.workers,
                "threads_per_worker": args.threads_per_worker,
            },
            f,
            indent=1,
        )

    env = build_env(cfg, args, gamma)
    if tcfg.get("num_steps_per_env") is None:  # one rollout = one meta-episode (season level) / one season (day level)
        tcfg["num_steps_per_env"] = int(cfg.season.K) if args.level == "season" else int(env.D)
    elif args.level == "season" and int(tcfg["num_steps_per_env"]) % int(cfg.season.K):
        raise ValueError(f"num_steps_per_env {tcfg['num_steps_per_env']} is not a multiple of season.K {cfg.season.K}")
    obs = env.get_observations()
    print(
        f"[INFO][TRAIN] {args.level} level: {env.num_envs} fields, K={cfg.season.K}, "
        f"{tcfg['num_steps_per_env']} steps per rollout, actions {env.num_actions}; "
        f"policy obs {obs['policy'].shape[-1]}, privileged {obs['privileged'].shape[-1]}; "
        f"gamma {gamma}; potential {cfg.reward.potential}; rhat {cfg.features.rhat and args.level == 'season'} -> {log_dir}",
        flush=True,
    )
    # saves configs/rl_config.yaml (with the resolved num_steps_per_env) before the runner consumes it
    runner = build_runner_from_cfg(env, rl, log_dir=log_dir, device=args.rl_device or args.device)
    iters = args.iterations or int(tcfg["runner"]["max_iterations"])
    runner.learn(num_learning_iterations=iters)
    runner.save(os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt"))
    if hasattr(env, "close"):
        env.close()
    print(f"[INFO][TRAIN] done: {log_dir}")


if __name__ == "__main__":
    main()
