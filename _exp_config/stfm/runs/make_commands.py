"""Write the STFM online-learning run commands, one command per line. Single source of truth for every file here.

    python3 _exp_config/stfm/runs/make_commands.py            # rewrites exp3.txt, exp4.txt, inputs.txt, noise.txt

Domains: nitro_mod1/2/3 in _config/_crop_config/wheat/ (multi-parameter nitro shifts; formerly nitro_mod5/7/9,
the older domains are in wheat/old_mods/). Every command runs ``rl.stfm.run_stfm_optim`` with the base config
``_exp_config/stfm/configs/online_learning.yaml`` plus per-run overrides, on the CPU, for both trained STFM
policies of both execution delays.

    exp3.txt    sampling: no-sample floor, random / fixed / decision disagreement (JS) at budgets 1, 2, 3, 5,
                every-day sampling.            Figures: sampling_curves_*, sampling_days_b1/3/5
    exp4.txt    observation noise: the exp3 arms and budgets x Gaussian NAVAIL noise 0.5, 1, 2, 4 (noise 0 is
                exp3).                         Figures: noise_curves_b1/2/3/5, noise_grid_<dd|fixed|random>_*
    inputs.txt  what the STFM is fed (wf_gym/envs/stfm_inputs): noisy (A), climatology (B), uptake_model (D),
                random sampling at budgets 1 and 3 (true inputs: exp3). Needs the tables from
                rl/stfm/make_input_climatology.py (one per policy, default domain).
                                               Figures: inputs/curves_profit, inputs/curves_rmse
    noise.txt   policy sensitivity to STFM parameters (rl/stfm/run_stfm_noise.py, config
                configs/param_sensitivity.yaml): default, oracle, default->oracle interpolation, random N-parameter
                sets (global and around default/oracle) and noise walks from the oracle and the default, evaluated
                on the eval years. Output _stfm_runs/noise/<lag>/<domain>/<policy run>/results.{jsonl,npz}; run
                with MARKER=results.npz RESUME=1 run_commands.sh noise.txt.
                                               Figures: python3 -m plot.decision_boundary.param_landscape

Execute with ``run_all.sh`` (or ``run_commands.sh <file> <njobs>``; finished runs are skipped).
Plot with ``_exp_config/stfm/plot/plot_all.sh``.

Output: _stfm_runs/online_learning/<exp>/<lag>/<domain>/<arm>/<policy run>/ (inputs: inputs/<provider>/<lag>/...)
Arm names: <score>_<allocator>_b<budget>[_noise<std>].

The seeds of a run (loop, optim, sampler, noise) are the index of its policy (0 or 1), so the two policies of a
combination never share a random-sampling or noise stream.

Runs use the CPU (``--device cpu``; run_commands.sh pins one thread per process): with one online env the work is
many tiny ops, and a single-threaded CPU process is ~2x faster than the GPU while 18+ run side by side.

The previous command files (other domains, budget/optimizer/Claude experiments) are in ../old/.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = "_exp_config/stfm/configs/online_learning.yaml"
OUT = "_stfm_runs/online_learning"
HPC = "_hpc_experiments/reduced_vars"
CROP = "_config/_crop_config/wheat"

# Trained STFM policies per execution delay (the two seeds of experiment 1)
POLICIES = {
    "idaho_lag0": ["20261126_172824", "20261128_044623"],
    "idaho_lag7": ["20261127_052757", "20261129_024025"],
}
DOMAINS = ["nitro_mod1", "nitro_mod2", "nitro_mod3"]
COMBOS = [(lag, d) for d in DOMAINS for lag in POLICIES]
SEASON_DAYS = 250

BUDGETS = [1, 2, 3, 5]
# Best first by mean profit in the old nitro_mod4/5/6 runs, so exp4's runs finish best arm first.
ARMS = [("none", "random"), ("none", "fixed"), ("decision_disagreement_js", "budget_paced")]
NOISE = [0.5, 1.0, 2.0, 4.0]  # Gaussian NAVAIL noise std (kg/ha; NAVAIL range is 0-20)

NOISE_CONFIG = "_exp_config/stfm/configs/param_sensitivity.yaml"
NOISE_OUT = "_stfm_runs/noise"

INPUT_PROVIDERS = ["noisy", "climatology", "uptake_model"]  # provider defaults, seeded by the policy seed
INPUT_BUDGETS = [1, 3]


def arm_name(score: str, allocator: str, budget: int, noise: float | None = None) -> str:
    name = f"{score}_{allocator}_b{budget}"
    return name if noise is None else f"{name}_noise{noise:g}"


def command(
    exp: str,
    lag: str,
    domain: str,
    score: str,
    allocator: str,
    budget: int,
    noise: float | None = None,
    extra: str | None = None,
) -> list[str]:
    lines = []
    for seed, policy in enumerate(POLICIES[lag]):
        out = f"{OUT}/{exp}/{lag}/{domain}/{arm_name(score, allocator, budget, noise)}/{policy}"
        parts = [
            "python3 -m rl.stfm.run_stfm_optim",
            f"--log_dir {HPC}/{lag}/default/stfm/{policy}",
            f"--crop_dir {CROP}/{domain}",
            f"--out {out}",
            f"--config {CONFIG}",
            "--device cpu",
            f"sampler.score={score} sampler.allocator={allocator} sampler.budget={budget}",
            f"loop.seed={seed} optim.seed={seed} sampler.seed={seed} noise.seed={seed}",
        ]
        if noise is not None:
            parts.append(f"noise.name=gaussian noise.std.NAVAIL={noise:g}")
        if extra:
            parts.append(extra)
        lines.append(" ".join(parts))
    return lines


def exp3() -> list[str]:
    lines = []
    for lag, domain in COMBOS:
        lines += command("exp3", lag, domain, "none", "random", 0)  # no samples: stale STFM
        for budget in BUDGETS:
            for score, allocator in ARMS:
                lines += command("exp3", lag, domain, score, allocator, budget)
        lines += command("exp3", lag, domain, "none", "all", SEASON_DAYS)
    return lines


def exp4() -> list[str]:
    lines = []
    for score, allocator in ARMS:  # arm-major: the best arm's runs finish first
        for lag, domain in COMBOS:
            for noise in NOISE:
                for budget in BUDGETS:
                    lines += command("exp4", lag, domain, score, allocator, budget, noise)
    return lines


def inputs() -> list[str]:
    lines = []
    for provider in INPUT_PROVIDERS:
        for lag, domain in COMBOS:
            for budget in INPUT_BUDGETS:
                lines += command(
                    f"inputs/{provider}", lag, domain, "none", "random", budget, extra=f"inputs.name={provider}"
                )
    return lines


def noise() -> list[str]:
    """One parameter-sensitivity run per (domain, lag, policy); the generators share seed 0, so both policies
    of a combination see the same parameter sets."""
    lines = []
    for lag, domain in COMBOS:
        for policy in POLICIES[lag]:
            lines.append(
                " ".join(
                    [
                        "python3 -m rl.stfm.run_stfm_noise",
                        f"--log_dir {HPC}/{lag}/default/stfm/{policy}",
                        f"--crop_dir {CROP}/{domain}",
                        f"--out {NOISE_OUT}/{lag}/{domain}/{policy}",
                        f"--config {NOISE_CONFIG}",
                        "--device cpu",
                    ]
                )
            )
    return lines


def main() -> None:
    for name, build in (("exp3", exp3), ("exp4", exp4), ("inputs", inputs), ("noise", noise)):
        lines = build()
        (HERE / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name}.txt: {len(lines)} runs")


if __name__ == "__main__":
    main()
