#!/bin/bash
#SBATCH -J exp_1
#SBATCH -o output/exp_1.out
#SBATCH -e output/exp_1.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_1/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_1/idaho_lag0/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_1/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_1/idaho_lag0/base/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_2/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_2/idaho_lag0/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_2/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_2/idaho_lag0/base/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_3/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_3/idaho_lag0/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/mod_3/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/mod_3/idaho_lag0/base/nitro/ --EnvConfig.seed 1
