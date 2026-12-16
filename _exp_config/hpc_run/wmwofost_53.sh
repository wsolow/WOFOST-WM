#!/bin/bash
#SBATCH -J wmwofost_53
#SBATCH -o output/wmwofost_53.out
#SBATCH -e output/wmwofost_53.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/potato/reduced_vars/nitro_mod3/idaho_lag7/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod3/base/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/potato/reduced_vars/nitro_mod3/idaho_lag7/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod3/base/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/potato/reduced_vars/nitro_mod3/idaho_lag7/potato.yaml --log_dir _experiments/potato/reduced_vars/idaho_lag7/nitro_mod3/base/ --EnvConfig.seed 2
