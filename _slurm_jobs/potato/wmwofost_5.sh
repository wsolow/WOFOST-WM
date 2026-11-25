#!/bin/bash
#SBATCH -J wmwofost_5
#SBATCH -o output/wmwofost_5.out
#SBATCH -e output/wmwofost_5.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/default/idaho_lag7/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag7/default/base/ --EnvConfig.seed 2
