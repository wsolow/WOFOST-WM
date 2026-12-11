#!/bin/bash
# Run every STFM online-learning experiment, from scratch or resuming: finished runs are skipped. Regenerates the
# command files first so they match make_commands.py. Runs use the CPU (one thread per process).
#
#   NJOBS=18 _exp_config/stfm/runs/run_all.sh
#
# The three files share one pool. inputs.txt needs the per-policy input tables first
# (python3 -m rl.stfm.make_input_climatology; written to _stfm_runs/_inputs/).
set -eu
cd "$(dirname "$0")/../../.."
R=_exp_config/stfm/runs
python3 $R/make_commands.py
$R/run_commands.sh $R/exp3.txt $R/inputs.txt $R/exp4.txt
