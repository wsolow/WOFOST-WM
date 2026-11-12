#!/bin/bash
#SBATCH -J exp_5
#SBATCH -o output/exp_5.out
#SBATCH -e output/exp_5.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_1/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_1/idaho_lag0/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_1/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_1/idaho_lag0/forecast/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_2/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_2/idaho_lag0/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_2/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_2/idaho_lag0/forecast/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_3/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_3/idaho_lag0/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced/mod_3/idaho_lag0/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/mod_3/idaho_lag0/forecast/nitro/ --EnvConfig.seed 1
