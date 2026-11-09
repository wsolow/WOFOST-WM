#!/bin/bash
#SBATCH -J exp_2
#SBATCH -o output/exp_2.out
#SBATCH -e output/exp_2.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/base/nitro/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/base/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/forecast/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 -EnvConfig.-longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/forecast/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
