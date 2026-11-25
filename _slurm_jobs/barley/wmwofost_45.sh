#!/bin/bash
#SBATCH -J wmwofost_45
#SBATCH -o output/wmwofost_45.out
#SBATCH -e output/wmwofost_45.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag0/barley_stfm_nitro.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag0/barley_stfm_nitro.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/reduced_vars/nitro_mod2/idaho_lag0/barley_stfm_nitro.yaml --log_dir _experiments/barley/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 2
