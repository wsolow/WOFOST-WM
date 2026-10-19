#!/bin/bash
#SBATCH -J wmwofost_10
#SBATCH -o output/wmwofost_10.out
#SBATCH -e output/wmwofost_10.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_avg/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_avg/nitro/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_forecast/nitro/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/nitro/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_forecast/nitro/ --EnvConfig.seed 1
