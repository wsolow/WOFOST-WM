#!/bin/bash
#SBATCH -J wmwofost_5
#SBATCH -o output/wmwofost_5.out
#SBATCH -e output/wmwofost_5.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm/pheno/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm/pheno/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm_avg/pheno/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm_avg.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm_avg/pheno/ --EnvConfig.seed 1
python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm_forecast/pheno/ --EnvConfig.seed 0
python3 -m rl.train.train --env_config _exp_config/weekly/default/idaho_lag7/pheno/wheat_stfm_forecast.yaml --rl_config _config/_rl_config/rsl_config_weekly.yaml --log_dir _experiments/weekly/default/idaho_lag7/stfm_forecast/pheno/ --EnvConfig.seed 1
