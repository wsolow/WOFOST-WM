#!/bin/bash
#SBATCH -J wmwofost_38
#SBATCH -o output/wmwofost_38.out
#SBATCH -e output/wmwofost_38.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/maize/all_vars/nitro_mod2/idaho_lag0/maize.yaml --log_dir _experiments/maize/all_vars/idaho_lag0/nitro_mod2/base/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/maize/all_vars/nitro_mod2/idaho_lag0/maize.yaml --log_dir _experiments/maize/all_vars/idaho_lag0/nitro_mod2/base/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/maize/all_vars/nitro_mod2/idaho_lag0/maize.yaml --log_dir _experiments/maize/all_vars/idaho_lag0/nitro_mod2/base/ --EnvConfig.seed 2
