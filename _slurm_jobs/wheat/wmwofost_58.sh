#!/bin/bash
#SBATCH -J wmwofost_58
#SBATCH -o output/wmwofost_58.out
#SBATCH -e output/wmwofost_58.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod2/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod2/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag7.yaml --log_dir _experiments/measure/idaho_lag7/nitro_mod2/ --EnvConfig.seed 2
