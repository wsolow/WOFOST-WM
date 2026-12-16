#!/bin/bash
# Parameter-landscape figures (PCA and t-SNE; profit and forecast RMSE) for every finished run in _stfm_runs/noise
# (_exp_config/stfm/runs/noise.txt), one folder per run:
#
#   _exp_config/stfm/plot/plot_noise.sh            # -> plot/decision_boundary/figures/<lag>_<domain>_<policy>/
#   _exp_config/stfm/plot/plot_noise.sh --refs_only  # extra args go to param_landscape (here: *_refs.png;
#                                                    # --surface triangle for the unsmoothed surface)
set -e
cd "$(dirname "$0")/../../.."
OUT=plot/decision_boundary/figures
for npz in _stfm_runs/noise/*/*/*/results.npz; do
    [[ -f "$npz" ]] || continue
    run=$(dirname "$npz")
    IFS=/ read -r _ _ lag domain policy <<<"$run"
    for method in pca tsne; do
        python3 -m plot.decision_boundary.param_landscape --run "$run" --method "$method" \
            --out "$OUT/${lag}_${domain}_${policy}" "$@"
    done
done
