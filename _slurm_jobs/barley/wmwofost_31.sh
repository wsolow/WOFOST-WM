#!/bin/bash
#SBATCH -J wmwofost_31
#SBATCH -o output/wmwofost_31.out
#SBATCH -e output/wmwofost_31.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod1/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod1/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod1/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod1/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod1/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod1/forecast/ --EnvConfig.seed 2
