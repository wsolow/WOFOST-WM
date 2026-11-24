#!/bin/bash
#SBATCH -J wmwofost_10
#SBATCH -o output/wmwofost_10.out
#SBATCH -e output/wmwofost_10.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/forecast/ --EnvConfig.seed 2
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod/idaho_lag0/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag0/nitro_mod/base/ --EnvConfig.seed 2
