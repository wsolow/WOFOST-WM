#!/bin/bash
#SBATCH -J wmwofost_12
#SBATCH -o output/wmwofost_12.out
#SBATCH -e output/wmwofost_12.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm/water/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_avg/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_avg/water/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_forecast/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/nitro_mod/idaho_lag7/water/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/nitro_mod/idaho_lag7/stfm_forecast/water/ --EnvConfig.seed 1
