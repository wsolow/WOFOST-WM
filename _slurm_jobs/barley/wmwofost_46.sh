#!/bin/bash
#SBATCH -J wmwofost_46
#SBATCH -o output/wmwofost_46.out
#SBATCH -e output/wmwofost_46.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 2
