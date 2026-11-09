#!/bin/bash
#SBATCH -J exp_4
#SBATCH -o output/exp_4.out
#SBATCH -e output/exp_4.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily/mod_2/idaho_lag7/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_2/idaho_lag7/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily/mod_2/idaho_lag7/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_2/idaho_lag7/base/nitro/ --EnvConfig.seed 1

python3 -m rl.train.train --env_config _exp_config/daily/mod_3/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/idaho_lag0/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily/mod_3/idaho_lag0/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/idaho_lag0/base/nitro/ --EnvConfig.seed 1

python3 -m rl.train.train --env_config _exp_config/daily/mod_3/idaho_lag7/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/idaho_lag7/base/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily/mod_3/idaho_lag7/nitro/wheat.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/mod_3/idaho_lag7/base/nitro/ --EnvConfig.seed 1
