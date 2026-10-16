"""Write, and optionally run, one training command per config yaml.

    python3 -m rl.train.launch_experiments _exp_config/daily/idaho_lag0 --runs 3

``wheat.yaml`` is logged under ``base/``. A ``wheat_`` prefix is otherwise
removed, so ``pheno/wheat_stfm_forecast.yaml`` trains with
``--log_dir _experiments/.../stfm_forecast/pheno/``.
"""

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

CONFIG_ROOT_NAME = "_exp_config"
EXPERIMENT_ROOT_NAME = "_experiments"


def variant_dirname(stem: str) -> str:
    """Map a config filename stem onto the experiment folder name."""
    if stem == "wheat":
        return "base"
    prefix = "wheat_"
    if stem.startswith(prefix):
        return stem[len(prefix) :]
    return stem


def experiment_log_dir(config_path: Path) -> Path:
    """Place logs under ``_experiments``, with the variant folder above the stfm folder."""
    parts = list(config_path.parts)
    try:
        index = parts.index(CONFIG_ROOT_NAME)
    except ValueError as exc:
        raise ValueError(f"Expected {CONFIG_ROOT_NAME} in {config_path}") from exc
    parts[index] = EXPERIMENT_ROOT_NAME
    # Drop the yaml name; its parent is the stfm folder (nitro, pheno, water).
    stfm = parts[-2]
    above = parts[:-2]
    return Path(*above) / variant_dirname(config_path.stem) / stfm


def discover_configs(config_dir: Path) -> list[Path]:
    configs = sorted(path for path in config_dir.rglob("*.yaml") if path.is_file())
    if not configs:
        raise FileNotFoundError(f"No yaml configs under {config_dir}")
    return configs


def build_commands(config_dir: Path, runs: int, seed_start: int, rl_config: str, build: bool) -> list[str]:
    """Build training commands, or load the ones already written to experiments.txt."""
    if not build:
        source = config_dir / "experiments.txt"
        if not source.is_file():
            raise FileNotFoundError(f"No experiments.txt under {config_dir}. Pass --build to create it.")
        commands = [line.strip() for line in source.read_text().splitlines() if line.strip()]
        if not commands:
            raise FileNotFoundError(f"{source} is empty. Pass --build to create it.")
        return commands

    commands = []
    for config_path in discover_configs(config_dir):
        log_dir = experiment_log_dir(config_path)
        for offset in range(runs):
            seed = seed_start + offset
            commands.append(
                "python3 -m rl.train.train "
                f"--env_config {shlex.quote(config_path.as_posix())} "
                f"--rl_config {shlex.quote(rl_config)} "
                f"--log_dir {shlex.quote(log_dir.as_posix() + '/')} "
                f"--EnvConfig.seed {seed}"
            )
    return commands


def log_dirs_from_commands(commands: list[str]) -> list[Path]:
    log_dirs = []
    for command in commands:
        parts = shlex.split(command)
        if "--log_dir" not in parts:
            continue
        log_dirs.append(Path(parts[parts.index("--log_dir") + 1]))
    return sorted(set(log_dirs))


def write_experiments(config_dir: Path, commands: list[str]) -> Path:
    destination = config_dir / "experiments.txt"
    destination.write_text("\n".join(commands) + "\n")
    return destination


def run_commands(commands: list[str], max_parallel: int) -> list[tuple[str, int]]:
    """Run commands with at most ``max_parallel`` subprocesses at once."""
    if max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")

    pending = list(commands)
    running: list[tuple[str, subprocess.Popen]] = []
    failed: list[tuple[str, int]] = []

    while pending or running:
        while pending and len(running) < max_parallel:
            command = pending.pop(0)
            print(f"[INFO][LAUNCH] {command}", flush=True)
            running.append((command, subprocess.Popen(shlex.split(command))))

            if pending and len(running) < max_parallel:
                time.sleep(2)

        still_running = []
        for command, process in running:
            code = process.poll()
            if code is None:
                still_running.append((command, process))
                continue
            if code == 0:
                print(f"[INFO][LAUNCH] finished {command}", flush=True)
            else:
                print(f"[ERROR][LAUNCH] exit {code}: {command}", flush=True)
                failed.append((command, code))

        running = still_running
        if running:
            time.sleep(1)

    return failed


def run_eval(log_dirs: list[Path], results_path: Path) -> None:
    command = [
        "python3",
        "-m",
        "rl.eval.eval_grouped",
        "--roots",
        *[path.as_posix() for path in log_dirs],
        "--out",
        results_path.as_posix(),
    ]
    print(f"[INFO][LAUNCH] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Write and optionally launch training commands for a config directory.",
        allow_abbrev=False,
    )
    parser.add_argument("--exp_dir", type=str, help="Directory of experiment yaml configs")
    parser.add_argument("--runs", type=int, default=1, help="Number of training runs per yaml file")
    parser.add_argument(
        "--rl_config",
        type=str,
        default="_config/_rl_config/rsl_config.yaml",
        help="Path to the rsl_rl train_cfg yaml, written into each command",
    )
    parser.add_argument("--seed", type=int, default=0, help="First EnvConfig.seed; later runs increment it")
    parser.add_argument("--build", action=argparse.BooleanOptionalAction, default=False, help="Write experiments.txt")
    parser.add_argument("--run", action=argparse.BooleanOptionalAction, default=False, help="Launch the commands")
    parser.add_argument("--max-parallel", type=int, default=1, help="Maximum training subprocesses at once")
    parser.add_argument(
        "--eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After training, run rl.eval.eval_grouped and write results.csv",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.max_parallel < 1:
        parser.error("--max-parallel must be at least 1")

    config_dir = Path(args.exp_dir)
    if not config_dir.is_dir():
        parser.error(f"Not a directory: {config_dir}")

    try:
        commands = build_commands(config_dir, args.runs, args.seed, args.rl_config, args.build)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    if args.build:
        destination = write_experiments(config_dir, commands)
        print(f"[INFO][LAUNCH] Wrote {len(commands)} commands to {destination}")
    else:
        print(f"[INFO][LAUNCH] Loaded {len(commands)} commands from {config_dir / 'experiments.txt'}")

    if args.run:
        failed = run_commands(commands, args.max_parallel)
        if failed:
            print(f"[ERROR][LAUNCH] {len(failed)} command(s) failed", file=sys.stderr)
            raise SystemExit(1)

    if args.eval:
        log_dirs = log_dirs_from_commands(commands)
        run_eval(log_dirs, config_dir / "results.csv")


if __name__ == "__main__":
    main()
