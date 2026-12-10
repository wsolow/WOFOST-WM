#!/bin/bash
# Figures for exp3_addl / exp4_addl (nitro_mod4/5/6) -> plot/figures/addl_nitro_mods/exp{3,4}/
cd "$(dirname "$0")/../../.."
python3 -m plot.online_learning.exp3.curves --suite addl --metric profit
python3 -m plot.online_learning.exp3.curves --suite addl --metric forecast_rmse_NAVAIL
python3 -m plot.online_learning.exp3.budget --suite addl
for b in 1 3 5; do python3 -m plot.online_learning.exp3.sample_days --suite addl --budget $b; done
python3 -m plot.online_learning.exp4.noise --suite addl
