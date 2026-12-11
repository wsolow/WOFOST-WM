#!/bin/bash
# Regenerate the STFM online-learning figures into plot/figures/online_learning/ (plots whatever runs have finished).
# Runs: _exp_config/stfm/runs/{exp3,exp4,inputs}.txt on nitro_mod1/2/3.
#
#   _exp_config/stfm/plot/plot_all.sh
#
# Layout:
#   plot/figures/online_learning/inputs/curves_{profit,rmse}.png                 inputs.txt (+ exp3 true inputs)
#   plot/figures/online_learning/<domain>/sampling_curves_{profit,rmse}.png      exp3
#   plot/figures/online_learning/<domain>/sampling_days_b{1,3,5}.png             exp3
#   plot/figures/online_learning/<domain>/noise_curves_b{1,2,3,5}.png            exp4 (+ exp3 = noise 0)
#   plot/figures/online_learning/<domain>/noise_grid_{dd,fixed,random}_{profit,rmse}.png
#
# The figures of the earlier domains and experiments are in plot/old_figures/ (script: ../old/plot/plot_all.sh).
set -e
cd "$(dirname "$0")/../../.."

python3 -m plot.online_inputs_curves --metric profit
python3 -m plot.online_inputs_curves --metric forecast_rmse_NAVAIL
python3 -m plot.online_sampling_curves --domain all --metric profit
python3 -m plot.online_sampling_curves --domain all --metric forecast_rmse_NAVAIL
python3 -m plot.online_sampling_days --domain all --budget 1 3 5
python3 -m plot.online_noise_curves --domain all --budget 1 2 3 5
python3 -m plot.online_noise_grid --domain all --strategy dd fixed random
