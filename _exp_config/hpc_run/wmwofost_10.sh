#!/bin/bash
#SBATCH -J wmwofost_10
#SBATCH -o output/wmwofost_10.out
#SBATCH -e output/wmwofost_10.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/forecast/ --EnvConfig.seed 2
