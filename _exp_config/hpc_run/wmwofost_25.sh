#!/bin/bash
#SBATCH -J wmwofost_25
#SBATCH -o output/wmwofost_25.out
#SBATCH -e output/wmwofost_25.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_forecast.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_forecast.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_forecast.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/forecast/ --EnvConfig.seed 2
