#!/bin/bash
#SBATCH -J wmwofost_9
#SBATCH -o output/wmwofost_9.out
#SBATCH -e output/wmwofost_9.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/potato/reduced_vars/default/idaho_lag0/potato_stfm_nitro.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag0/default/stfm/ --EnvConfig.seed 2
