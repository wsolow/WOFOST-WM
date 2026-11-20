#!/bin/bash
#SBATCH -J drall
#SBATCH -o output/drall.out
#SBATCH -e output/drall.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1


python3 -m rl.train.train --env_config _exp_config/daily_reduced/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced2/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced2/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced3/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced3/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced3/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced3/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/daily_reduced4/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced4/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/daily_reduced4/default/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily_reduced4/default/idaho_lag7/stfm/nitro/ --EnvConfig.seed 1
