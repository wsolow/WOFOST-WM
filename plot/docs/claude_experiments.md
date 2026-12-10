# Claude as STFM optimizer and sampler

**Status (2026-12-10): all runs finished, but most Claude calls hit the usage limit and fell back to CMA-ES or random sampling, so the Claude results are not valid yet. See `RESUME_NOTES.md` for details and next steps.**

## What was built

`wf_stfm_optim` can now use Claude Code, with no API calls, in two roles:

- **Optimizer** (`optim.name=claude`, `optim/optimizers/claude/`): weight-space programming. At each refit Claude gets:
  - the model source path;
  - a parameter table with bounds, the stale and current values, and dL/du;
  - residuals by part of the season, and per-season losses;
  - its own earlier refits.

  It scores candidate edits against the run's real objective (`eval`, up to 150 per refit) and submits edits with a rationale. The submission is used even if its loss is worse (`optim.claude_accept_worse=true`).
- **Sampler** (`sampler.allocator=claude`, `samplers/claude/`):
  - `claude_mode=window`: every N days Claude sees the recent days (weather, true STFM inputs, the policy STFM's predictions, earlier samples) and commits to which days of the next window to sample.
  - `claude_mode=rule`: before each season Claude writes a Python `decide(f, state)` rule, backtests it on last season's days, and the rule then runs daily with no agent calls.

The experiment and Claude talk through files in `<run>/claude_bridge/`: `requests/<id>/brief.md`, eval files and `response.json`, plus `journal.md`. Two backends:
- `agent.backend=interactive`: you start a session with `python -m wf_stfm_optim.claude_bridge.launch -- <run_stfm_optim command>`.
- `agent.backend=headless`: unattended; the run calls `claude -p` for each decision.

## What was run

Everything ran headless on the GPU (`--device cuda`). Commands: `_exp_config/stfm/runs/claude/make_commands.py`, which writes `claude_optim.txt` and `exp3_claude.txt`.

1. **Claude vs Adam (optimizer), 8 runs.** Mirrors `_stfm_runs/adam/random/reduced_vars/<lag>/<domain>/<policy>`: same `adam_random.yaml` settings (20 seasons, random sampling, budget 10, eval every 2 seasons), with `optim.name=claude`. Output: `_stfm_runs/claude/random/reduced_vars/...`
2. **E3 with Claude as the sampler (Adam optimizer), 48 runs.** Mirrors `exp3.txt`: same base config, combos (lag0/lag7 × nitro_mod), budgets (1, 2, 3, 5, 7, 10) and seeds. Two new arms per budget. Output: `_stfm_runs/online_learning/exp3_claude/...`
   - `none_claude_window_b<B>`: window mode, 14-day windows.
   - `none_claude_rule_b<B>`: rule mode.

## Plots

`_exp_config/stfm/plot/plot_all.sh claude` writes to `plot/figures/online_learning/claude/`:

| Figure | What it shows |
|---|---|
| `claude_vs_optimizers.png` (`plot/online_claude_vs_optimizers.py`) | profit, NAVAIL RMSE and parameter error vs years: Claude vs Adam (plus CMA-ES and BayesOpt from `_stfm_runs`) |
| `nitro_mod_sampling_curves_profit.png`, `..._rmse.png` | E3 learning curves (`plot/online_sampling_curves.py --include_claude`) with the two Claude arms added |
| `nitro_mod_sampling_summary.png` | E3 summary vs budget (`plot/online_sampling_summary.py --include_claude`) with the Claude arms |
| `nitro_mod_sampling_days_b3.png`, `..._b10.png` | where in the season each strategy samples (`plot/online_sampling_days.py --include_claude`) |

The exp3 scripts aren't modified; `plots.py` adds the Claude strategies in-process.

## Findings and caveats

(pending a rerun; see `RESUME_NOTES.md`)
