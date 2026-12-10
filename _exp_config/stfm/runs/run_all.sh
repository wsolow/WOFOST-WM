#!/bin/bash
# Rerun every STFM experiment, from scratch or resuming: finished runs are skipped. Regenerates the command
# files first so they match make_commands.py. Online-learning runs use the CPU (one thread per process).
#
#   NJOBS=12 _exp_config/stfm/runs/run_all.sh                 # online learning: E2+E3+screen, then E4
#   NJOBS=6  _exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/optim.txt   # optimizer comparison (GPU)
#
# exp4.txt runs after exp3.txt: its addl arm order (best arm first) was chosen from the E3 results.
set -eu
cd "$(dirname "$0")/../../.."
R=_exp_config/stfm/runs
python3 $R/make_commands.py
$R/run_commands.sh $R/exp2.txt $R/exp3.txt $R/screen.txt
$R/run_commands.sh $R/exp4.txt
