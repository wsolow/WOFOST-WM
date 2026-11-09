#!/bin/bash
#SBATCH -J exp_3
#SBATCH -o output/exp_3.out
#SBATCH -e output/exp_3.err
#SBATCH -p eecs,gpu
#SBATCH -t 2-12:00:00
#SBATCH --gres=gpu:1

python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/nitro/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/nitro/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/nitro/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/pheno/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/pheno/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/pheno/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/pheno/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/water/ --EnvConfig.seed 0 --WConfig.latitude 52 --WConfig.longitude 5
python3 -m rl.train.train --env_config _exp_config/daily/default/idaho_lag0/water/wheat_stfm.yaml --rl_config _config/_rl_config/rsl_config_daily.yaml --log_dir _experiments/daily/default/ne_lag0/stfm/water/ --EnvConfig.seed 1 --WConfig.latitude 52 --WConfig.longitude 5
