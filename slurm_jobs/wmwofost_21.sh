#!/bin/bash
#SBATCH -J wmwofost_21
#SBATCH -o output/wmwofost_21.out
#SBATCH -e output/wmwofost_21.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm/water/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm_avg/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm_avg/water/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm_forecast/water/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/water_mod/idaho_lag0/water/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/water_mod/idaho_lag0/stfm_forecast/water/ --EnvConfig.seed 1
