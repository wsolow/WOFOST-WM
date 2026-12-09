#!/bin/bash
# Experiment 2 figures (budget x fixed/random) -> plot/online_learning/figures/exp2_*.png
cd "$(dirname "$0")/../../.."
python3 -m plot.online_learning.exp2
