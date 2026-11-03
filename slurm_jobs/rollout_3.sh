#!/bin/bash
#SBATCH -J rollout_1
#SBATCH -o output/rollout_1.out
#SBATCH -e output/rollout_1.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/11_02/wheat_rollout.yaml --rl_config _config/_rl_config/rsl_config_daily_recurrent.yaml --log_dir _experiments/rollout/daily_r/ --EnvConfig.seed 0
    