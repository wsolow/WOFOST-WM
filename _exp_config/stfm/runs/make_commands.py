"""Write the run commands for the online-learning experiments (E2-E4), one command per line.

    python3 _exp_config/stfm/runs/make_commands.py            # rewrites exp2.txt, exp3.txt, exp4.txt

Every command runs ``rl.stfm.run_stfm_optim`` with the base config
``_exp_config/stfm/configs/online_learning.yaml`` plus per-run overrides. Execute a file with
``_exp_config/stfm/runs/run_commands.sh <file> <njobs>`` (finished runs are skipped).

Output: _stfm_runs/online_learning/<exp>/<lag>/<domain>/<arm>/<policy run>/
Arm names: <score>_<allocator>_b<budget>[_noise<std>].

Runs use the CPU (``--device cpu``; run_commands.sh pins one thread per process): with one
online env the work is many tiny ops, and a single-threaded CPU process is ~2x faster than the
GPU while 18+ run side by side (6 GPU processes only time-slice the card).

The seeds of a run (loop, optim, sampler, noise) are the index of its policy (0 or 1), so the
two policies of a combination never share a random-sampling or noise stream.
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
ALL_COMBOS = [
    ("idaho_lag0", "nitro_mod"),
    ("idaho_lag0", "nitro_mod2"),
    ("idaho_lag7", "nitro_mod"),
    ("idaho_lag7", "nitro_mod2"),
]
# E3/E4: lag7/nitro_mod2 is excluded because refitting lowers profit there (the true FParams are
# worse for that policy than its stale ones), and lag0/nitro_mod2 behaves like lag0/nitro_mod.
ACTIVE_COMBOS = [("idaho_lag0", "nitro_mod"), ("idaho_lag7", "nitro_mod")]
SEASON_DAYS = 250

# E2: sample budget x {fixed, random}, plus the no-data floor and the every-day ceiling
E2_BUDGETS = [2, 5, 10, 20]
# E3: active sampling; none_random / none_fixed at budgets 2, 5, 10 come from E2 (identical configs)
E3_BUDGETS = [1, 2, 3, 5, 7, 10]
E3_ACTIVE = [
    ("prediction_uncertainty", "budget_paced"),
    ("parameter_information", "budget_paced"),
    ("decision_disagreement", "budget_paced"),
    ("prediction_uncertainty", "planned"),  # non-causal oracle
]
# E4: Gaussian NAVAIL noise (kg/ha; NAVAIL range is 0-20). Filled in from E3 results.
E4_NOISE = [0.5, 1.0, 2.0, 4.0]
E4_BUDGET = 3
# Chosen from E3: budget 3 separates strategies while staying in the low-sample regime;
# decision_disagreement is the best causal active score there (both lags).
E4_ARMS = [("none", "random"), ("none", "fixed"), ("decision_disagreement", "budget_paced")]

# Additional multi-parameter nitro shifts (nitro_mod4/5/6, harder for the optimizer than nitro_mod/2).
# exp3_addl: budget x {random, fixed, decision disagreement}, plus the no-sample floor and every-day sampling.
# exp4_addl: the same budgets and arms x E4_NOISE; noise 0 comes from exp3_addl.
ADDL_COMBOS = [(lag, f"nitro_mod{n}") for lag in ("idaho_lag0", "idaho_lag7") for n in (4, 5, 6)]
ADDL_BUDGETS = [1, 2, 3, 5]
# Ordered best first by mean profit over years 1-10 in exp3_addl (averaged over budgets 1-5 and the 6
# settings: random 4546, fixed 4517, decision disagreement 4500; within seed noise), so exp4_addl.txt
# runs the best arm first. DD is best at lag7 and worst at lag0.
ADDL_ARMS = [("none", "random"), ("none", "fixed"), ("decision_disagreement", "budget_paced")]
ADDL_NOISE = E4_NOISE


def arm_name(score: str, allocator: str, budget: int, noise: float | None = None) -> str:
    name = f"{score}_{allocator}_b{budget}"
    return name if noise is None else f"{name}_noise{noise:g}"


def command(
    exp: str, lag: str, domain: str, score: str, allocator: str, budget: int, noise: float | None = None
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
        lines.append(" ".join(parts))
    return lines


def exp2() -> list[str]:
    lines = []
    for lag, domain in ALL_COMBOS:
        lines += command("exp2", lag, domain, "none", "random", 0)  # no samples: stale STFM
        for allocator in ("fixed", "random"):
            for budget in E2_BUDGETS:
                lines += command("exp2", lag, domain, "none", allocator, budget)
        lines += command("exp2", lag, domain, "none", "all", SEASON_DAYS)
    return lines


def exp3() -> list[str]:
    lines = []
    for lag, domain in ACTIVE_COMBOS:
        for budget in E3_BUDGETS:
            for score, allocator in E3_ACTIVE:
                lines += command("exp3", lag, domain, score, allocator, budget)
            if budget not in E2_BUDGETS:
                for allocator in ("random", "fixed"):
                    lines += command("exp3", lag, domain, "none", allocator, budget)
    return lines


def exp4() -> list[str]:
    lines = []
    for lag, domain in ACTIVE_COMBOS:
        for noise in E4_NOISE:
            for score, allocator in E4_ARMS:
                lines += command("exp4", lag, domain, score, allocator, E4_BUDGET, noise)
    return lines


def exp3_addl() -> list[str]:
    lines = []
    for lag, domain in ADDL_COMBOS:
        lines += command("exp3_addl", lag, domain, "none", "random", 0)  # no samples: stale STFM
        for budget in ADDL_BUDGETS:
            for score, allocator in ADDL_ARMS:
                lines += command("exp3_addl", lag, domain, score, allocator, budget)
        lines += command("exp3_addl", lag, domain, "none", "all", SEASON_DAYS)
    return lines


def exp4_addl() -> list[str]:
    lines = []
    for score, allocator in ADDL_ARMS:  # arm-major: the best arm's runs finish first
        for lag, domain in ADDL_COMBOS:
            for noise in ADDL_NOISE:
                for budget in ADDL_BUDGETS:
                    lines += command("exp4_addl", lag, domain, score, allocator, budget, noise)
    return lines


def main() -> None:
    builds = (("exp2", exp2), ("exp3", exp3), ("exp4", exp4), ("exp3_addl", exp3_addl), ("exp4_addl", exp4_addl))
    for name, build in builds:
        lines = build()
        (HERE / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name}.txt: {len(lines)} runs")


if __name__ == "__main__":
    main()
