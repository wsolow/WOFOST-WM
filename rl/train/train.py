import argparse
from datetime import datetime

import tyro
from omegaconf import OmegaConf
from wf_gym.util import Config, build_env

from rl.eval.eval_util import best_checkpoint
from rl.util import build_runner


def main():
    # Define CLI Args
    parser = argparse.ArgumentParser(description="Evaluate a trained RSL-RL agent.")
    parser.add_argument(
        "--env_config",
        type=str,
        default="_config/_env_config/wofost.yaml",
        help="Path to the env OmegaConf config (same as used for training).",
    )
    parser.add_argument(
        "--rl_config",
        type=str,
        default="_config/_rl_config/rsl_config.yaml",
        help="Path to the rsl_rl train_cfg yaml.",
    )
    parser.add_argument("--num_iterations", type=int, default=1000)
    parser.add_argument("--log_dir", type=str, default="exp")
    parser.add_argument("--device", type=str, default="cuda")
    args, remaining = parser.parse_known_args()
    override_config = OmegaConf.create(tyro.cli(Config, args=remaining))

    # Create environment
    log_dir = f"{args.log_dir}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    env = build_env(args.env_config, override_config, log_dir)
    print("[INFO][RL] Built environment")
    runner = build_runner(env, args.rl_config, log_dir=log_dir, device=args.device)
    print("[INFO][RL] Built runner. Starting training...")
    runner.learn(num_learning_iterations=args.num_iterations)

    # Delete all the other model checkpoints after evaluating
    best_checkpoint(log_dir, delete_others=True)


if __name__ == "__main__":
    main()
