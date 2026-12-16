#!/bin/bash
#SBATCH -J wmwofost_33
#SBATCH -o output/wmwofost_33.out
#SBATCH -e output/wmwofost_33.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod3/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod3/stfm/ --EnvConfig.seed 0
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod3/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod3/stfm/ --EnvConfig.seed 1
python3 -m rl.train.train --num_iterations 3000 --env_config _exp_config/maize/reduced_vars/nitro_mod3/idaho_lag0/maize_stfm_nitro.yaml --log_dir _experiments/maize/reduced_vars/idaho_lag0/nitro_mod3/stfm/ --EnvConfig.seed 2
