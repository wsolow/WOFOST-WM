# wf_stfm_rl

Learned sampling policies for STFM calibration: an RL policy decides how many soil samples
to take each season, and on which days, so that the end-of-season STFM refit recovers the
frozen control policy's profit in a new field. Builds on `wf_stfm_optim` (simulator,
samplers), which it imports and does not modify.

    pip install -e wf_stfm_rl     # or run with PYTHONPATH=.:wf_stfm_rl from the repo root

Config: `_config/_stfm_rl_config/default.yaml` (fields, seasons, reward, belief, refit);
PPO: `_config/_rl_config/sample_rsl_config.yaml` (season level) and
`sample_day_rsl_config.yaml` (day level).

## Pieces

- `fields/`: the field prior (true soil parameters: runoff table, NMAX, BG_N_SUPPLY),
  held-out fields (nitro_mod1, nitro_mod2, nitro_mod3), per-env fields in the true model,
  drift between seasons. The held-out fields are *misspecified*: they move the runoff rain
  knots and change RNABSORPTION / RNSOILMAX, which the fit space cannot represent
  (`FieldPrior.misspecified`). Their theta* is a dense-data reference fit (every day of
  `field.reference_years` seasons), the best the fit space achieves; oracle, regret and
  parameter error are relative to it.
- `fit_space.py`: the refit space (runoff fractions only, 7 coordinates).
- `env/batched_refit.py`: Adam refit of all fields at once (matches `wf_stfm_optim` Adam).
- `belief/`: populations (likelihood weighting: calibrated; top-k; bootstrap), coverage,
  the potential Phi (regret / parameter error / forecast RMSE) and R-hat.
- `env/season_env.py`: `SeasonVecEnv` (rsl_rl VecEnv): one step = one season, action = budget.
  Reward (`reward.objective`, default `online+terminal`): per season, minus the sampling cost
  and the online regret (the oracle's profit on the same season minus the realized one), plus
  `tail_seasons` x the potential-based shaping of the final estimate's regret. Summed over the
  K seasons: the net value of the meta-episode plus the final estimate's value over the tail.
  `terminal` is the original reward (final estimate only).
- A season's budget is a cap: the allocator skips warm-up days and zero-score days, so fewer
  samples can be taken. Costs and eval totals count the samples taken.
- `env/day_env.py`: `DayVecEnv`: one step = one day, action = sample or not; the season loop
  runs as a generator (control inversion), checked bit-identical to `SeasonVecEnv`.
- `eval/`: baselines (never, fixed, once, decay, R-hat threshold, greedy VOI look-ahead),
  learned policies, the evaluation runner (common random numbers) and plots.

## Entry points (`rl/hybrid/`)

| command | what |
|---|---|
| `check_fields` (M0) | per-env fields in the true model match the domain's MParams |
| `check_season_env` (M1) | budgets respected, rewards telescope, reproducible |
| `check_coverage` (M2) | population calibration (chooses `belief.*`) |
| `eval_sample` (M3) | baselines / learned policies / theta_hat estimators on test fields; Pareto plots |
| `train_sample` (M4) | PPO, `--level season` (budget) or `--level day` (allocator) |
| `check_day_env` (M5) | day env parity with the season env |
| `deploy_sample` (M5) | consecutive seasons per held-out field (2011-2025), optional drift and learned allocator |

A learned policy carries its observation config to eval and deployment
(`eval/learned.py: feature_overrides`): features, budget choices, the whole `optim` and
`belief` sections (the refit and population it trained with), and its horizon
(`season.feature_horizon`, which caps the progress features when deployment runs longer).
R-hat (`features.rhat`) is off by default: an ablation.

Tests: `pytest wf_stfm_rl/tests` (fast); `pytest -m slow` for the end-to-end checks.
