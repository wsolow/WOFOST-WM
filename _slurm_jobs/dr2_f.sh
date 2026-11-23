#!/bin/bash
#SBATCH -J dr2_f
#SBATCH -o output/dr2_f.out
#SBATCH -e output/dr2_f.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_1/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_1/idaho_lag7/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_1/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_1/idaho_lag7/forecast/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_2/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_2/idaho_lag7/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_2/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_2/idaho_lag7/forecast/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_3/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_3/idaho_lag7/forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_3/idaho_lag7/nitro/wheat_forecast.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_3/idaho_lag7/forecast/nitro/ --EnvConfig.seed 1
