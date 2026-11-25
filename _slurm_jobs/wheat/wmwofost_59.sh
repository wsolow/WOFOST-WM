#!/bin/bash
#SBATCH -J wmwofost_59
#SBATCH -o output/wmwofost_59.out
#SBATCH -e output/wmwofost_59.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag0.yaml --log_dir _experiments/measure/idaho_lag0/nitro_mod2/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag0.yaml --log_dir _experiments/measure/idaho_lag0/nitro_mod2/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/measure/nitro_mod2/idaho/wheat_measure_lag0.yaml --log_dir _experiments/measure/idaho_lag0/nitro_mod2/ --EnvConfig.seed 2
