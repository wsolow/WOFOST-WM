#!/bin/bash
#SBATCH -J wmwofost_45
#SBATCH -o output/wmwofost_45.out
#SBATCH -e output/wmwofost_45.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/all_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/all_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/all_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/all_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/all_vars/nitro_mod2/idaho_lag7/wheat.yaml --log_dir _experiments/all_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 2
