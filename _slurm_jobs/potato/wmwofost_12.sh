#!/bin/bash
#SBATCH -J wmwofost_12
#SBATCH -o output/wmwofost_12.out
#SBATCH -e output/wmwofost_12.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag7/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/default/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag7/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/default/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag7/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/default/stfm/ --EnvConfig.seed 2
