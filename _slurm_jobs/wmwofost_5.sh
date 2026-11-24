#!/bin/bash
#SBATCH -J wmwofost_5
#SBATCH -o output/wmwofost_5.out
#SBATCH -e output/wmwofost_5.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag0/wheat_stfm_nitro.yaml --log_dir _experiments/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag0/wheat_stfm_nitro.yaml --log_dir _experiments/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag0/wheat_stfm_nitro.yaml --log_dir _experiments/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 2
python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag7/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag7/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/reduced_vars/default/idaho_lag7/wheat_forecast.yaml --log_dir _experiments/reduced_vars/idaho_lag7/default/forecast/ --EnvConfig.seed 2
