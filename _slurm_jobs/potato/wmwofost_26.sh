#!/bin/bash
#SBATCH -J wmwofost_26
#SBATCH -o output/wmwofost_26.out
#SBATCH -e output/wmwofost_26.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/all_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/all_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/all_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 2
