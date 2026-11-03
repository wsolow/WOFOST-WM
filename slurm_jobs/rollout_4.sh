#!/bin/bash
#SBATCH -J rollout_4
#SBATCH -o output/rollout_4.out
#SBATCH -e output/rollout_4.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/11_02/wheat_rollout.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/rollout/ --EnvConfig.seed 0

