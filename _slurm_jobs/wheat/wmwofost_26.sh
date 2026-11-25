#!/bin/bash
#SBATCH -J wmwofost_26
#SBATCH -o output/wmwofost_26.out
#SBATCH -e output/wmwofost_26.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/measure/default/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/default/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/measure/default/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/default/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/measure/default/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/default/ --EnvConfig.seed 2
