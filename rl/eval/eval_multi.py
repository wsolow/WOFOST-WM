import argparse

import tyro
from omegaconf import OmegaConf
from wf_gym.util import Config

from rl.eval.eval_util import add_common_eval_args, evaluate_many, resolve_checkpoints


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate several trained RSL-RL agents and collect [max yield, profit]."
    )
    parser.add_argument("--log_dirs", type=str, nargs="+", required=True, help="One or more log directories")
    parser.add_argument(
        "--checkpoint",
        type=str,
        nargs="+",
        default=None,
        help="Optional checkpoint name (one for all dirs, or one per log dir). "
        "When omitted, each log dir uses the model_*.pt whose Train/mean_reward is highest.",
    )
    add_common_eval_args(parser)
    parser.add_argument("--out", type=str, default=None, help="Optional path to save results as JSON")
    args, remaining = parser.parse_known_args()
    override_cfg = OmegaConf.create(tyro.cli(Config, args=remaining))

    if args.checkpoint is None:
        checkpoints = [None] * len(args.log_dirs)
    elif len(args.checkpoint) == 1:
        checkpoints = args.checkpoint * len(args.log_dirs)
    elif len(args.checkpoint) == len(args.log_dirs):
        checkpoints = args.checkpoint
    else:
        parser.error("--checkpoint must be a single value or match the number of --log_dirs")

    if args.rl:
        checkpoints = resolve_checkpoints(args.log_dirs, checkpoints)
    results = evaluate_many(args.log_dirs, checkpoints, args, override_cfg)

    print("\n=== Results: [max_yield, profit] ===")
    for d, r in zip(args.log_dirs, results):
        print(f"{d}: [{r[0]:.2f}, {r[1]:.2f}]")

    return results


if __name__ == "__main__":
    main()
