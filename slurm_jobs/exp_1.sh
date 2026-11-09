#!/bin/bash
#SBATCH -J exp_1
#SBATCH -o output/exp_1.out
#SBATCH -e output/exp_1.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_1/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_1/ne_lag0/base/nitro/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_1/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_1/ne_lag0/base/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_2/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_2/ne_lag0/base/nitro/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_2/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_2/ne_lag0/base/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_3/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/ne_lag0/base/nitro/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/mod_3/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/ne_lag0/base/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
