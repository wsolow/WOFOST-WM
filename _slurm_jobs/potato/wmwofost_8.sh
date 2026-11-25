#!/bin/bash
#SBATCH -J wmwofost_8
#SBATCH -o output/wmwofost_8.out
#SBATCH -e output/wmwofost_8.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/base/ --EnvConfig.seed 2
