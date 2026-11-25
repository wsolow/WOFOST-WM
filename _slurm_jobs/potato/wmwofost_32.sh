#!/bin/bash
#SBATCH -J wmwofost_32
#SBATCH -o output/wmwofost_32.out
#SBATCH -e output/wmwofost_32.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/nitro_mod1/idaho_lag0/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/nitro_mod1/base/ --EnvConfig.seed 2
