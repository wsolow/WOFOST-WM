#!/bin/bash
#SBATCH -J wmwofost_11
#SBATCH -o output/wmwofost_11.out
#SBATCH -e output/wmwofost_11.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag7/barley.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag7/nitro_mod2/base/ --EnvConfig.seed 2
