#!/bin/bash
#SBATCH -J wmwofost_34
#SBATCH -o output/wmwofost_34.out
#SBATCH -e output/wmwofost_34.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod1/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod1/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag7/potato_forecast.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod1/forecast/ --EnvConfig.seed 2
