#!/bin/bash
#SBATCH -J wmwofost_54
#SBATCH -o output/wmwofost_54.out
#SBATCH -e output/wmwofost_54.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/barley/measure/nitro_mod1/idaho/barley_measure_lag7.yaml --log_dir _experiments/barley/measure/idaho_lag7/nitro_mod1/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/barley/measure/nitro_mod1/idaho/barley_measure_lag7.yaml --log_dir _experiments/barley/measure/idaho_lag7/nitro_mod1/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/barley/measure/nitro_mod1/idaho/barley_measure_lag7.yaml --log_dir _experiments/barley/measure/idaho_lag7/nitro_mod1/ --EnvConfig.seed 2
