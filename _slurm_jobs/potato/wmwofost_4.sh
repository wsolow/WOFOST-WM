#!/bin/bash
#SBATCH -J wmwofost_4
#SBATCH -o output/wmwofost_4.out
#SBATCH -e output/wmwofost_4.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 2
