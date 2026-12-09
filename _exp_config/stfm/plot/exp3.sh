#!/bin/bash
# Experiment 3 figures (active sampling) -> plot/online_learning/figures/exp3*.png
cd "$(dirname "$0")/../../.."
python3 -m plot.online_learning.exp3.curves --metric profit                 # 3a, profit
python3 -m plot.online_learning.exp3.curves --metric forecast_rmse_NAVAIL   # 3a, forecast RMSE
python3 -m plot.online_learning.exp3.budget                                 # 3b
for b in 1 3 10; do python3 -m plot.online_learning.exp3.sample_days --budget $b; done   # 3c
