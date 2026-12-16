# plot/

Every plotting script sits in this folder and is self-contained (its own loading, styling and saving code; no
imports between scripts). Every figure goes under `plot/figures/`. `_exp_config/stfm/plot/plot_all.sh` regenerates the current set: the
online-learning figures for crop domains nitro_mod1/2/3 (inputs curves, sampling curves and days, noise curves and
grids). The other scripts and their figures (`plot/old_figures/`, made with `_exp_config/stfm/old/plot/plot_all.sh`)
belong to the earlier domains, now in `_config/_crop_config/wheat/old_mods/`; nitro_mod1/2/3 were nitro_mod5/7/9.

| Folder | Holds |
|---|---|
| `data/` | hand-entered profit tables read by the `bars_*` scripts |
| `docs/` | write-ups: `online_learning.md` (E2-E4 and the addl domains), `claude_experiments.md`, `claude_resume_notes.md` |
| `figures/` | all figures (layout below) |

## Scripts

| Script | Figure(s) |
|---|---|
| `stfm_optim_profit_vs_years.py` | optimizer comparison: eval profit vs years of data, with Base/Forecast/SP/true-FParams baselines -> `figures/stfm_optim/` |
| `stfm_optim_fit_vs_years.py` | optimizer comparison: fit loss and parameter error vs years of data |
| `bars_value_of_stfm.py` | value of the STFM (privileged vs realistic info) -> `figures/bars/value_of_stfm.png` |
| `bars_updating_stfm_params.py` | train vs test with wrong / correct STFM params -> `figures/bars/updating_stfm_params.png` |
| `bars_wrong_stfm.py` | policies trained with wrong STFM params -> `figures/bars/wrong_stfm.png` |
| `bars_data_from_eval.py` | writes `data/<crop>/{value_of_stfm,updating_stfm_params}.txt` from `rl.eval.eval_new_domain` JSONs (nitro_mod1/2) |
| `bars_domain_eval.py` | bars from any `rl.eval.eval_new_domain` JSON -> `figures/bars/domain_eval_<lag>_<domain>_<metric>.png` |
| `online_budget_curves.py` | E2: learning curves per budget, fixed vs random -> `figures/online_learning/budget/curves_*.png` |
| `online_budget_summary.py` | E2: mean profit / final RMSE vs budget -> `figures/online_learning/budget/summary.png` |
| `online_sampling_curves.py` | E3: learning curves per sampling strategy, one panel per budget -> `<domain>/sampling_curves_*.png` |
| `online_sampling_summary.py` | E3: summary metrics vs budget per strategy -> `<domain>/sampling_summary.png` |
| `online_sampling_days.py` | E3: where in the season each strategy samples -> `<domain>/sampling_days_b<B>.png` |
| `online_noise_grid.py` | E4: samples x noise across years (one line per budget), per strategy -> `<domain>/noise_grid_<strategy>_*.png` |
| `online_noise_summary.py` | E4: summary metrics vs noise std per strategy -> `<domain>/noise_summary_b<B>.png` |
| `online_noise_curves.py` | E4: learning curves per noise level per strategy -> `<domain>/noise_curves_b<B>.png` |
| `online_inputs_curves.py` | what the STFM is fed (true, A noisy, B climatology, D uptake model): learning curves -> `figures/online_learning/inputs/curves_*.png` |
| `online_claude_vs_optimizers.py` | Claude as optimizer vs Adam/CMA-ES/BayesOpt -> `figures/online_learning/claude/claude_vs_optimizers.png` |

The `online_*` scripts take `--domain <name>|all` and find the available arms (strategy, budget, noise) from the run
folders of the online-learning experiments (`exp3` sampling, `exp4` noise under
`_stfm_runs/online_learning/`; the earlier `exp2`/`screen`/`exp3_claude` runs are in `_stfm_runs/old_online_learning/`), so one script covers every crop domain. The sampling scripts take `--include_claude`
to add the Claude sampler arms (`exp3_claude`); those figures go to `figures/online_learning/claude/`. All of them
take `--partial` to include unfinished runs.

## Figure layout

```
figures/
  stfm_optim/profit_lag<0|7>_<domain>.png        optimizer comparison per delay and domain
  bars/                                           bar charts
  online_learning/
    budget/                                       E2 (nitro_mod, nitro_mod2)
    <domain>/                                     one folder per crop domain (nitro_mod, nitro_mod2, nitro_mod4 ... 9)
      sampling_curves_{profit,rmse}.png           E3
      sampling_summary.png
      sampling_days_b<budget>.png
      noise_grid_{random,fixed,dd}_{profit,rmse}.png   E4 (domains with noise runs)
      noise_summary_b<budget>.png
      noise_curves_b<budget>.png
    inputs/                                       STFM input providers (inputs.txt)
    claude/                                       Claude-bridge experiments
```

## Crop domains

Shifts of the true nitrogen soil model (`_config/_crop_config/wheat/<domain>/`) away from the training domain
(`default`). "Domain k" in titles is `nitro_mod<k>` (`nitro_mod` is Domain 1).

| Domain | Change from default | Online-learning runs |
|---|---|---|
| nitro_mod | heavier runoff (RNPKRUNOFF) | E2, E3 (6 strategies, budgets 1-10), E4 (budget 3) |
| nitro_mod2 | NMAX 8 | E2 |
| nitro_mod3 | BG_N_SUPPLY -0.2 | none |
| nitro_mod4 | NMAX 12, BG_N_SUPPLY -0.05, moderate runoff | E3 (random, fixed, DD; budgets 1-5), E4 |
| nitro_mod5 | NMAX 14, BG_N_SUPPLY -0.05, runoff only above 0.2 cm rain, steep | E3 (random, fixed, DD; budgets 1-5), E4 |
| nitro_mod6 | NMAX 14, BG_N_SUPPLY -0.08, RNABSORPTION 0.35, mild runoff | E3 (random, fixed, DD; budgets 1-5), E4 |
| nitro_mod7 | NMAX 14, BG_N_SUPPLY -0.03, RNABSORPTION 0.3, runoff above 0.3 cm rain, steep | screen (random, budgets 1 and 3) |
| nitro_mod8 | NMAX 12, BG_N_SUPPLY -0.03, RNSOILMAX 5, nitro_mod5 runoff | screen |
| nitro_mod9 | NMAX 12, BG_N_SUPPLY -0.02, RNABSORPTION 0.25, RNSOILMAX 6, runoff above 0.25 cm rain, steep | screen |

nitro_mod5, 7 and 9 learn slowest: their losses are rain-event driven, so one season's correction does not carry over
to other years. nitro_mod9 is the hardest so far (lag0 mean profit over years 1-10 is 75-78% of the true-FParams
profit at 1-3 random samples per season).
