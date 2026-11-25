#!/bin/bash
#SBATCH -J wmwofost_2
#SBATCH -o output/wmwofost_2.out
#SBATCH -e output/wmwofost_2.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/all_vars/default/idaho_lag0/barley.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/default/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/all_vars/default/idaho_lag0/barley.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/default/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/all_vars/default/idaho_lag0/barley.yaml --log_dir _experiments/barley/all_vars/idaho_lag0/default/base/ --EnvConfig.seed 2
