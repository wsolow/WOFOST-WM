#!/bin/bash
# Run every command in one or more files from make_commands.py, NJOBS at a time (default 18),
# from the repo root. The files share one pool.
#
#   NJOBS=18 _exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/exp3.txt _exp_config/stfm/runs/exp4.txt
#
# A run whose --out directory already holds $MARKER (default final_theta.npy; use MARKER=results.npz for
# noise.txt) is skipped, so rerunning a file resumes it. An unfinished run's directory is cleared first: run_stfm_optim appends to
# metrics.jsonl, so a partial file would otherwise mix two attempts. RESUME=1 keeps it instead, for scripts that
# resume themselves (run_stfm_noise skips the parameter sets already in results.jsonl):
#
#   MARKER=results.npz RESUME=1 _exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/noise.txt
# Each run's stdout/stderr goes to <out>/stdout.log.
set -u
# One math thread per process: runs are single-env and many run in parallel on the CPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[[ $# -ge 1 ]] || { echo "usage: [NJOBS=n] run_commands.sh <commands.txt>..." >&2; exit 1; }
NJOBS=${NJOBS:-18}
export MARKER=${MARKER:-final_theta.npy} RESUME=${RESUME:-0}
mapfile -t FILES < <(realpath "$@")
cd "$(dirname "$0")/../../.."

run_one() {
    local cmd="$1"
    local out
    out=$(sed -E 's/.*--out ([^ ]+).*/\1/' <<<"$cmd")
    if [[ -f "$out/$MARKER" ]]; then
        echo "[skip] $out"
        return 0
    fi
    [[ "$RESUME" == 1 ]] || rm -rf "$out"
    mkdir -p "$out"
    echo "[start] $out"
    if eval "$cmd" >"$out/stdout.log" 2>&1; then
        echo "[done]  $out"
    else
        echo "[FAIL]  $out (see $out/stdout.log)"
    fi
}
export -f run_one

cat "${FILES[@]}" | grep -v '^\s*$' | grep -v '^#' | tr '\n' '\0' | xargs -0 -P "$NJOBS" -I{} bash -c 'run_one "$@"' _ {}
