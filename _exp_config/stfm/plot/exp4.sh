#!/bin/bash
# Experiment 4 figures (observation noise) -> plot/online_learning/figures/exp4*.png
cd "$(dirname "$0")/../../.."
python3 -m plot.online_learning.exp4.noise
