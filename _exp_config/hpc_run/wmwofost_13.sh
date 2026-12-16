#!/bin/bash
#SBATCH -J wmwofost_13
#SBATCH -o output/wmwofost_13.out
#SBATCH -e output/wmwofost_13.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod3/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod3/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod3/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod3/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod3/idaho_lag0/barley_forecast.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod3/forecast/ --EnvConfig.seed 2
