#!/bin/bash
#SBATCH -J wmwofost_51
#SBATCH -o output/wmwofost_51.out
#SBATCH -e output/wmwofost_51.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/reduced_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 2
