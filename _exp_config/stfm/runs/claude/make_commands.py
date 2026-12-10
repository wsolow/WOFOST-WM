"""Run commands for the Claude experiments, mirroring existing runs with Claude in place of
the optimizer or the sampler. Every run is unattended (``agent.backend=headless``: the run
calls ``claude -p`` for each decision through the file bridge, no API calls).

    python3 _exp_config/stfm/runs/claude/make_commands.py
    NJOBS=8 _exp_config/stfm/runs/run_commands.sh \
        _exp_config/stfm/runs/claude/claude_optim.txt _exp_config/stfm/runs/claude/exp3_claude.txt

claude_optim.txt  Claude as the optimizer (weight-space programming), mirroring
                  _stfm_runs/adam/random/reduced_vars/<lag>/<domain>/<policy> (adam_random.yaml:
                  20 seasons, random sampling, budget 10, eval every 2) ->
                  _stfm_runs/claude/random/reduced_vars/<lag>/<domain>/<policy>
exp3_claude.txt   Claude as the sampler (Adam optimizer), mirroring E3 (online_learning.yaml,
                  same combos, budgets and seeds) -> _stfm_runs/online_learning/exp3_claude/
                  <lag>/<domain>/<arm>/<policy>, arms none_claude_window_b<B> (Claude picks days
                  every WINDOW days) and none_claude_rule_b<B> (Claude writes a rule per season).

Runs use the GPU: the CPU is shared with the E2-E4 pool, and these runs wait on Claude most
of the time anyway.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e", HERE.parent / "make_commands.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

WINDOW = 14  # days per window decision (the package default is 7; 14 halves the agent calls)
DEVICE = "cuda"
AGENT = "agent.backend=headless"  # agent.headless_lean and agent.on_limit=wait are on by default


def optim_commands() -> list[str]:
    lines = []
    for lag, domain in E.ALL_COMBOS:
        for policy in E.POLICIES[lag]:
            lines.append(
                " ".join(
                    [
                        "python3 -m rl.stfm.run_stfm_optim",
                        f"--log_dir {E.HPC}/{lag}/default/stfm/{policy}",
                        f"--crop_dir {E.CROP}/{domain}",
                        f"--out _stfm_runs/claude/random/reduced_vars/{lag}/{domain}/{policy}",
                        "--config _config/_stfm_optim_config/claude_random.yaml",
                        f"--device {DEVICE}",
                        AGENT,
                        # a fresh session per refit, so context doesn't grow across refits (~3x fewer
                        # tokens); the brief's "Earlier refits" section and the journal carry the history
                        "agent.headless_resume=false",
                    ]
                )
            )
    return lines


def exp3_commands() -> list[str]:
    lines = []
    for mode in ("rule", "window"):
        for lag, domain in E.ACTIVE_COMBOS:
            for budget in E.E3_BUDGETS:
                for seed, policy in enumerate(E.POLICIES[lag]):
                    arm = E.arm_name("none", f"claude_{mode}", budget)
                    parts = [
                        "python3 -m rl.stfm.run_stfm_optim",
                        f"--log_dir {E.HPC}/{lag}/default/stfm/{policy}",
                        f"--crop_dir {E.CROP}/{domain}",
                        f"--out {E.OUT}/exp3_claude/{lag}/{domain}/{arm}/{policy}",
                        f"--config {E.CONFIG}",
                        f"--device {DEVICE}",
                        f"sampler.score=none sampler.allocator=claude sampler.budget={budget}",
                        f"sampler.claude_mode={mode} sampler.claude_window={WINDOW}",
                        f"loop.seed={seed} optim.seed={seed} sampler.seed={seed} noise.seed={seed}",
                        AGENT,
                        # window mode asks many short questions: a fresh session each time
                        f"agent.headless_resume={'true' if mode == 'rule' else 'false'}",
                    ]
                    lines.append(" ".join(parts))
    return lines


def main() -> None:
    for name, lines in (("claude_optim", optim_commands()), ("exp3_claude", exp3_commands())):
        (HERE / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name}.txt: {len(lines)} runs")


if __name__ == "__main__":
    main()
