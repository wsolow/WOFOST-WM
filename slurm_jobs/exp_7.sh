#!/bin/bash
#SBATCH -J exp_6
#SBATCH -o output/exp_6.out
#SBATCH -e output/exp_6.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/idaho_lag0/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/idaho_lag0/base/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/idaho_lag0/forecast/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/idaho_lag0/forecast/nitro/ --EnvConfig.seed 1
