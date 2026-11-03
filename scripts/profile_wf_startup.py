"""Profile WOFOST environment startup and short steady-state rollouts.

This intentionally profiles the environment directly so it does not require the
optional RL runner dependencies. The existing training entry point writes
resolved configs and the environment may write a baseline cache, so callers
should pass a temporary log directory when measuring.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import tempfile
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from wf_gym.util import build_env


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(label: str, fn, device: str, timings: dict[str, float]):
    _sync(device)
    start = time.perf_counter()
    result = fn()
    _sync(device)
    timings[label] = time.perf_counter() - start
    return result


def _profile_call(profile_path: Path, fn) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        fn()
    finally:
        profiler.disable()
    profiler.dump_stats(profile_path)
    with profile_path.with_suffix(".txt").open("w") as output:
        pstats.Stats(profiler, stream=output).sort_stats("cumtime").print_stats(80)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--forecast-model-obs", default=None)
    parser.add_argument("--forecast-model-len", type=int, default=None)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--step-profile", action="store_true")
    parser.add_argument("--torch-trace", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    log_dir = Path(args.log_dir or tempfile.mkdtemp(prefix="wf-profile-"))
    output_path = Path(args.output or log_dir / "profile.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path = output_path.with_suffix(".pstats")

    overrides = {"EnvConfig": {"seed": 1}}
    if args.device is not None:
        overrides["EnvConfig"]["device"] = args.device
    if args.num_envs is not None:
        overrides["EnvConfig"]["num_envs"] = args.num_envs
    if args.forecast_model_obs is not None:
        overrides["EnvConfig"]["forecast_model_obs"] = args.forecast_model_obs
    if args.forecast_model_len is not None:
        overrides["EnvConfig"]["forecast_model_len"] = args.forecast_model_len
    override_cfg = OmegaConf.create(overrides)
    timings: dict[str, float] = {}
    env_holder = {}

    def make_env():
        env_holder["env"] = build_env(args.env_config, override_cfg, str(log_dir))

    if args.profile:
        _profile_call(profile_path, lambda: _timed("build_env", make_env, args.device or "cuda", timings))
    else:
        _timed("build_env", make_env, args.device or "cuda", timings)

    env = env_holder["env"]
    device = str(env.unwrapped.device)
    _timed("initial_observation", env.get_observations, device, timings)

    if args.torch_trace:
        trace_dir = output_path.parent / "torch-trace"
        trace_dir.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.startswith("cuda") and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as profiler:
            for _ in range(args.steps):
                env.step(env.unwrapped._sample_random_action())
                profiler.step()
        profiler.export_chrome_trace(str(trace_dir / "trace.json"))
        with (trace_dir / "summary.txt").open("w") as output:
            output.write(profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=80))
    else:
        step_profiler = cProfile.Profile() if args.step_profile else None
        if step_profiler is not None:
            step_profiler.enable()
        for index in range(args.steps):
            action = env.unwrapped._sample_random_action()
            _timed(f"step_{index}", lambda action=action: env.step(action), device, timings)
        if step_profiler is not None:
            step_profiler.disable()
            step_profiler.dump_stats(output_path.with_name("steps.pstats"))
            with output_path.with_name("steps.txt").open("w") as output:
                pstats.Stats(step_profiler, stream=output).sort_stats("cumtime").print_stats(100)

    result = {
        "env_config": args.env_config,
        "log_dir": str(log_dir),
        "device": device,
        "num_envs": int(env.unwrapped.num_envs),
        "steps": args.steps,
        "timings_seconds": timings,
        "profile_path": str(profile_path) if args.profile else None,
    }
    output_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
