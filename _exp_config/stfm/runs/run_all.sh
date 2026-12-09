#!/bin/bash
# Rerun every online-learning experiment (E2, E3, then E4), from scratch or resuming:
# finished runs are skipped. Regenerates the command files first so they match make_commands.py.
#
#   NJOBS=18 _exp_config/stfm/runs/run_all.sh
set -eu
cd "$(dirname "$0")/../../.."
python3 _exp_config/stfm/runs/make_commands.py
_exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/exp2.txt _exp_config/stfm/runs/exp3.txt
_exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/exp4.txt
