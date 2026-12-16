#!/bin/bash
#SBATCH -J wmwofost_27
#SBATCH -o output/wmwofost_27.out
#SBATCH -e output/wmwofost_27.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod2/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod2/stfm/ --EnvConfig.seed 2
