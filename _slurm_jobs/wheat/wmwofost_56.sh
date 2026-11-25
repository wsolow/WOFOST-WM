#!/bin/bash
#SBATCH -J wmwofost_56
#SBATCH -o output/wmwofost_56.out
#SBATCH -e output/wmwofost_56.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod/ --EnvConfig.seed 2
