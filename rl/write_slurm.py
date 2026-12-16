"""Partition experiment commands from a text file into SLURM batch scripts.

    python3 -m rl.write_slurm _exp_config/experiments.txt --max-per-file 4 --save-dir slurm_jobs

Blank lines are skipped. Each script runs its commands one after another on one GPU.
Submit from the save directory so the ``output/`` log paths resolve:

    cd slurm_jobs && sbatch wmwofost_1.sh
"""

import argparse
from pathlib import Path


def read_experiments(source: Path) -> list[str]:
    if not source.is_file():
        raise FileNotFoundError(f"Not a file: {source}")
    commands = [line.strip() for line in source.read_text().splitlines() if line.strip()]
    if not commands:
        raise FileNotFoundError(f"{source} has no experiment commands")
    return commands


def chunk_commands(commands: list[str], max_per_file: int) -> list[list[str]]:
    if max_per_file < 1:
        raise ValueError("--max-per-file must be at least 1")
    return [commands[start : start + max_per_file] for start in range(0, len(commands), max_per_file)]


def slurm_script(name: str, commands: list[str]) -> str:
    header = (
        "#!/bin/bash\n"
        f"#SBATCH -J {name}\n"
        f"#SBATCH -o output/{name}.out\n"
        f"#SBATCH -e output/{name}.err\n"
        "#SBATCH -p eecs,gpu\n"
        "#SBATCH -t 2-12:00:00\n"
        "#SBATCH --gres=gpu:1\n"
    )
    body = "\n".join(commands)
    return f"{header}\n{body}\n"


def write_scripts(chunks: list[list[str]], save_dir: Path, start: int = 53) -> list[Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "output").mkdir(exist_ok=True)

    written = []
    for index, commands in enumerate(chunks, start=start):
        name = f"wmwofost_{index}"
        destination = save_dir / f"{name}.sh"
        destination.write_text(slurm_script(name, commands))
        destination.chmod(0o755)
        written.append(destination)
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Partition experiment commands into SLURM batch scripts.",
        allow_abbrev=False,
    )
    parser.add_argument("--experiments", type=str, help="Text file with one experiment command per line")
    parser.add_argument(
        "--max-per-file",
        type=int,
        required=True,
        help="Maximum number of experiment commands in each .sh file",
    )
    parser.add_argument("--save-dir", type=str, required=True, help="Directory to write the .sh files into")
    parser.add_argument("--start", type=int, default=53, help="Number of the first script (wmwofost_<start>.sh)")
    args = parser.parse_args()

    if args.max_per_file < 1:
        parser.error("--max-per-file must be at least 1")

    try:
        commands = read_experiments(Path(args.experiments))
        chunks = chunk_commands(commands, args.max_per_file)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    written = write_scripts(chunks, Path(args.save_dir), args.start)
    print(f"[INFO][SLURM] Wrote {len(commands)} commands into {len(written)} scripts under {args.save_dir}")
    for path in written:
        print(f"[INFO][SLURM] {path}")


if __name__ == "__main__":
    main()
