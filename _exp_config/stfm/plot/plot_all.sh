#!/bin/bash
# Regenerate every STFM figure into plot/figures/ (plots whatever runs have finished).
#
#   _exp_config/stfm/plot/plot_all.sh            # everything
#   _exp_config/stfm/plot/plot_all.sh online     # one section: optim | bars | online | claude
#
# Layout:
#   plot/figures/stfm_optim/profit_lag<0|7>_<domain>.png     optimizer comparison (optim.txt)
#   plot/figures/bars/                                       bar charts from plot/data/*.txt
#   plot/figures/online_learning/budget/                     E2 (exp2.txt)
#   plot/figures/online_learning/<domain>/                   sampling_* (E3), noise_* (E4), per crop domain
#   plot/figures/online_learning/inputs/                     what the STFM is fed: true vs A/B/D (inputs.txt)
#   plot/figures/online_learning/claude/                     Claude-bridge experiments
set -e
cd "$(dirname "$0")/../../.."
section=${1:-all}

if [[ $section == all || $section == optim ]]; then
    for lag in 0 7; do
        for d in nitro_mod nitro_mod2 nitro_mod4 nitro_mod5 nitro_mod6; do
            L=idaho_lag$lag; H=_hpc_experiments/reduced_vars/$L/default; k=${d#nitro_mod}; k=${k:-1}
            de=$H/${d}_domain_eval.json; [[ -f $de ]] || de=$H/${d}_domain_eval_domain_eval.json
            dirs=(); labels=()
            for o in cmaes:CMA-ES bayesopt:BayesOpt adam:Adam; do
                od=_stfm_runs/${o%%:*}/random/reduced_vars/$L/$d
                if [[ -d $od ]]; then dirs+=("$od"); labels+=("${o##*:}"); fi
            done
            python3 -m plot.stfm_optim_profit_vs_years --dirs "${dirs[@]}" --labels "${labels[@]}" --domain_eval "$de" \
                --sp_eval _hpc_experiments/all_vars/$L/default/base/sp_${d}_domain_eval.json \
                --title "Execution Delay $lag, Domain $k ($d)" --out plot/figures/stfm_optim/profit_lag${lag}_$d.png
        done
    done
fi

if [[ $section == all || $section == bars ]]; then
    python3 -m plot.bars_value_of_stfm
    python3 -m plot.bars_updating_stfm_params
    python3 -m plot.bars_wrong_stfm
fi

if [[ $section == all || $section == online ]]; then
    python3 -m plot.online_budget_curves
    python3 -m plot.online_budget_summary
    python3 -m plot.online_sampling_curves --domain all --metric profit
    python3 -m plot.online_sampling_curves --domain all --metric forecast_rmse_NAVAIL
    python3 -m plot.online_sampling_summary --domain all
    python3 -m plot.online_sampling_days --domain all --budget 1 3 5 10
    python3 -m plot.online_noise_grid --domain all
    python3 -m plot.online_noise_summary --domain all
    python3 -m plot.online_noise_curves --domain all
    python3 -m plot.online_inputs_curves --metric profit
    python3 -m plot.online_inputs_curves --metric forecast_rmse_NAVAIL
fi

if [[ $section == all || $section == claude ]]; then
    python3 -m plot.online_claude_vs_optimizers
    python3 -m plot.online_sampling_curves --domain all --include_claude --metric profit
    python3 -m plot.online_sampling_curves --domain all --include_claude --metric forecast_rmse_NAVAIL
    python3 -m plot.online_sampling_summary --domain all --include_claude
    python3 -m plot.online_sampling_days --domain all --include_claude --budget 3 10
fi
