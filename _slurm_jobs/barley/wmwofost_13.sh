#!/bin/bash
#SBATCH -J wmwofost_13
#SBATCH -o output/wmwofost_13.out
#SBATCH -e output/wmwofost_13.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/all_vars/nitro_mod/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/all_vars/nitro_mod/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/all_vars/nitro_mod/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 2
