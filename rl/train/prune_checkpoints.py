"""Keep only the best checkpoint in every run directory under a root.

Usage: python -m rl.train.prune_checkpoints <root_dir> [--dry_run]
"""

import argparse
import os

from rl.eval.eval_util import _CHECKPOINT_RE, best_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, help="Directory to walk recursively.")
    parser.add_argument("--dry_run", action="store_true", help="Report what would be kept without deleting.")
    args = parser.parse_args()

    for dirpath, _, filenames in os.walk(args.root):
        n_ckpts = sum(_CHECKPOINT_RE.fullmatch(f) is not None for f in filenames)
        if n_ckpts == 0:
            continue
        try:
            name, step, reward = best_checkpoint(dirpath, delete_others=not args.dry_run)
        except RuntimeError as e:
            print(f"[skip] {dirpath}: {e}")
            continue
        verb = "would delete" if args.dry_run else "deleted"
        print(f"{dirpath}: kept {name} (step {step}, reward {reward:.3f}), {verb} {n_ckpts - 1}")


if __name__ == "__main__":
    main()
