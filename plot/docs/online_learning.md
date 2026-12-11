# Online STFM learning — Experiments 2–4

> **2026-12-11 reorganization.** Crop domains were renamed: nitro_mod1/2/3 are the former nitro_mod5/7/9; every other
> domain is in `_config/_crop_config/wheat/old_mods/`. The current command files (`_exp_config/stfm/runs/`: exp3
> sampling, exp4 noise, inputs; nitro_mod1/2/3 only) write to `_stfm_runs/online_learning/`, and
> `_exp_config/stfm/plot/plot_all.sh` writes `plot/figures/online_learning/`. Runs already made on nitro_mod5/7/9 were
> copied under the new names (their run.yaml still shows the old paths); the configs are byte-identical. Everything
> below this note describes the earlier layout and names: those runs are in `_stfm_runs/old_online_learning/`, the
> figures in `plot/old_figures/`, the command files in `_exp_config/stfm/old/`, and the oracle evals in
> `_hpc_experiments/reduced_vars/<lag>/default/old_mods/`.

This covers the online-learning experiments (`rl.stfm.run_stfm_optim`). A frozen RL policy runs in a shifted crop
domain. After every season the nitro STFM FParams are refit, using Adam, on the days that were sampled that
season. The policy is evaluated once before any data (year 0) and again after every season, up to 10 seasons.

## Where everything is

| What | Path |
|---|---|
| Base config (Adam, 10 seasons, eval every season, no `correct_state`, no warm start) | `_exp_config/stfm/configs/online_learning.yaml` |
| Command generator (single source of truth for budgets, arms, policies and seeds) | `_exp_config/stfm/runs/make_commands.py` |
| Generated commands, one per line | `_exp_config/stfm/runs/exp2.txt` (80), `exp3.txt` (120), `exp4.txt` (48) |
| Parallel runner (skips finished runs, logs to `<out>/stdout.log`) | `_exp_config/stfm/runs/run_commands.sh` |
| Rerun everything | `_exp_config/stfm/runs/run_all.sh` |
| Plot commands | `_exp_config/stfm/plot/plot_all.sh` (sections: optim, bars, online, claude) |
| Plotting code | `plot/online_budget_*.py` (E2), `plot/online_sampling_*.py` (E3), `plot/online_noise_*.py` (E4); see `plot/README.md` |
| Run outputs | `_stfm_runs/online_learning/exp{2,3,4}/<lag>/<domain>/<arm>/<policy>/` |
| Runner logs | `_stfm_runs/online_learning/exp23.log`, `exp4.log` |
| **Figures** | `plot/figures/online_learning/budget/` (E2), `plot/figures/online_learning/<domain>/` (E3, E4) |

Arm folders are named `<score>_<allocator>_b<budget>[_noise<std>]`. Each arm has two runs, one for each trained
policy (lag0: `20261126_172824` and `20261128_044623`; lag7: `20261127_052757` and `20261129_024025`). A run's seeds
(`loop`, `optim`, `sampler` and `noise`) all equal its policy index, 0 or 1. Shaded bands in the figures are the
min and max over the two runs.

To rerun:
```bash
NJOBS=18 _exp_config/stfm/runs/run_all.sh        # regenerate commands, run E2+E3, then E4 (finished runs are skipped)
_exp_config/stfm/plot/plot_all.sh                # regenerate all figures
# a single experiment:
NJOBS=18 _exp_config/stfm/runs/run_commands.sh _exp_config/stfm/runs/exp4.txt
```
To rerun a run that has already finished, delete its output folder (the runner skips any run that has `final_theta.npy`).
Every run uses `--device cpu` with one thread per process. At 18 parallel jobs a run takes about 6 minutes and the
whole of E2+E3 takes about 1.5 h.

## Design

| | Settings | Domains |
|---|---|---|
| **E2** budget | `none` score + `fixed` / `random` allocator at 2, 5, 10, 20 samples/season, plus 0 samples (stale STFM) and every day (250) | all 4 (lag0/lag7 × nitro_mod/nitro_mod2) |
| **E3** active sampling | budgets 1, 2, 3, 5, 7, 10 × {random, fixed, prediction uncertainty, parameter information, decision disagreement (all `budget_paced`), prediction uncertainty + `planned` (non-causal oracle)} | lag0 and lag7 × nitro_mod |
| **E4** noise | Gaussian noise on observed NAVAIL, std 0.5, 1, 2, 4 kg/ha (the true NAVAIL std is about 4.2), budget 3 × {random, fixed, decision disagreement} | lag0 and lag7 × nitro_mod |

E3 reuses E2's random and fixed runs at budgets 2, 5 and 10. E4's zero-noise point comes from E3 (budget 3).

**Why E3 and E4 drop nitro_mod2:** at lag7/nitro_mod2 the true FParams give a lower profit (3915) than the stale
ones (4622). Refitting therefore *hurts* profit there (see E2), which would confound "better sampling" with "worse
profit". lag0/nitro_mod2 behaves almost the same as lag0/nitro_mod in E2, so leaving it out costs little.

## Figures

| File | Shows |
|---|---|
| `budget/curves_profit.png`, `budget/curves_rmse.png` | Learning curves per domain (rows) × allocator (columns), one line per budget, with stale, every-day and true-FParams reference lines |
| `budget/summary.png` | Mean profit (years 1–10) and final NAVAIL RMSE vs budget |
| `<domain>/sampling_curves_profit.png`, `..._rmse.png` | Learning curves per domain × budget, one line per sampling strategy |
| `<domain>/sampling_summary.png` | Mean profit, final profit and final RMSE vs budget, per strategy |
| `<domain>/sampling_days_b<budget>.png` | Where in the season each strategy samples, against when the policy applies N |
| `<domain>/noise_summary_b<budget>.png` | Mean profit, final profit and final RMSE vs noise std |
| `<domain>/noise_curves_b<budget>.png` | Learning curves per noise level |

## Results

### E2: how many samples are needed

Mean profit over years 1–10 (2-seed mean):

| Setting | True FParams | 0 samples | fixed 2 | fixed 5 | fixed 10 | fixed 20 | random 2 | random 5 | random 10 | random 20 | every day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lag0 nitro_mod | 5450 | 2186 | 5206 | 5043 | 5136 | 5022 | 5228 | 5074 | 5084 | 5109 | 5185 |
| lag0 nitro_mod2 | 5407 | 714 | 4883 | 5250 | 5272 | 5281 | 5056 | 5246 | 5204 | 5269 | 5262 |
| lag7 nitro_mod | 5102 | 4321 | 4972 | 5011 | 5014 | 4984 | 4950 | 5068 | 5071 | 5032 | 5049 |
| lag7 nitro_mod2 | 3915 | 4622 | 3950 | 4076 | 4091 | 4112 | 4464 | 4249 | 4138 | 4004 | 4044 |

* **Most of the gain arrives after a single season.** Every budget ≥ 2 jumps from the stale level to near the
  true-FParams level at year 1 (for example lag0/nitro_mod goes 2.2k → 5.0k).
* **About 5 samples/season matches sampling every day.** Above 5 samples, the profit differences are within
  seed noise. The final RMSE keeps dropping slowly as the budget grows, but this barely changes profit.
* Fixed and random allocators perform about the same. With 2 samples, fixed is noticeably worse at lag0/nitro_mod2
  (its two fixed days miss informative periods for the first ~5 years).
* lag7/nitro_mod2: more data drives profit *down* toward the (worse) true-FParams level. This is the anomaly
  described above.

### E3: does active sampling help?

**No. On profit, none of the causal active scores beat random or fixed sampling at any budget, in either
domain.** At low budgets (1–3), prediction uncertainty and parameter information are clearly *worse* than random
at lag7, and at budget 1 they leave RMSE at the stale level (0.33).

`nitro_mod/sampling_days_*.png` explains why:
* **Prediction uncertainty and parameter information spend almost the whole budget on days 7–20, right after the
  warm-up.** The particle ensemble disagrees most on early-season NAVAIL (my guess is the initial soil-N parameters, not yet
  confirmed), but that is also where the observation does least to separate the parameters that matter later.
  Under `budget_paced` these early high scores take the budget before mid-season arrives. At lag7 this is
  extreme (>95% of samples land before day 20).
* **Decision disagreement spreads its samples across the season.** It is the best active score and roughly ties
  random and fixed (lag7 budgets 1–3: 4926 / 4978 / 5007 vs random 5031 / 4950 / 5072).
* **The non-causal `planned` oracle samples where the policy applies N (days 150–200) and gets the best or
  near-best RMSE at budgets 1–2. Its profit is still not better, and at lag7 it is among the worst.** Lower NAVAIL RMSE on
  the sampled seasons does not turn into higher profit. With 2 seeds the profit spread is ±200–400, which is about
  the size of the differences between strategies.

Because decision disagreement was the strongest causal active score, it is the active arm in E4. Budget 3 was used
because it is the smallest budget at which every strategy recovers most of the profit gap, so noise effects are not
swamped by a lack of data.

### E4: robustness to observation noise

Budget 3. Each cell is mean profit over years 1–10 / final NAVAIL RMSE (2-seed mean). The noise-0 column comes from E3.

| Setting | Strategy | std 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| lag0 nitro_mod | random | 5115 / 0.15 | 5064 / 0.10 | 5074 / 0.14 | 4950 / 0.12 | 4954 / 0.19 |
| | fixed | 4944 / 0.13 | 5001 / 0.13 | 5204 / 0.16 | 5041 / 0.17 | 4843 / 0.21 |
| | decision disagreement | 4858 / 0.10 | 4880 / 0.15 | 4728 / 0.12 | 4645 / 0.16 | 4681 / 0.16 |
| lag7 nitro_mod | random | 5072 / 0.11 | 5020 / 0.15 | 4995 / 0.12 | 5146 / 0.14 | 5119 / 0.19 |
| | fixed | 4935 / 0.11 | 4931 / 0.14 | 5040 / 0.14 | 5123 / 0.15 | 5043 / 0.16 |
| | decision disagreement | 5007 / 0.09 | 4976 / 0.11 | 4636 / 0.11 | 4977 / 0.14 | 4771 / 0.17 |

* **Profit holds up well under noise.** Random and fixed sampling lose at most ~160 profit even at std 4 kg/ha, which is
  about the same size as NAVAIL's own season-to-season std. The fitted STFM stays far above the stale floor (lag0:
  2.2k) at every noise level.
* **RMSE degrades smoothly**, from ~0.10–0.15 at no noise to ~0.16–0.21 at std 4, yet still only half the stale
  RMSE (0.33). The refit averages out noise across seasons because the parameters are shared across years.
* **Decision disagreement is the most noise-sensitive strategy on profit.** At both lags it is the worst arm at
  std ≥ 1. `nitro_mod/noise_curves_b3.png` shows two failure modes. At lag0 it learns slowly in season 1 at *every* noise level
  (year-1 profit about 2.6–3.3k vs about 5.1k for random and fixed), probably because all its samples land in the
  first days of season 1 (see exp3c). At lag7 with std 1 it has a one-season collapse (year 1, one seed drops to
  about 1.2k). Noisy observations change which actions the particle ensemble disagrees on, so DD's choice of days
  is itself perturbed by the noise. Random and fixed sampling are not affected that way.
* Since noise up to std 4 barely moves profit, a cheap and noisy NAVAIL sensor looks viable for this loop. The
  policy's decisions appear insensitive to the remaining STFM error.

## Artifacts and caveats to be aware of

* **CPU vs GPU.** E2–E4 ran on CPU (GPU jobs time-slice badly when run in parallel). The earlier optimizer comparison
  (`_stfm_runs/{cmaes,bayesopt,adam}`, figures `plot/figures/stfm_optim/profit_*.png`) ran on GPU. RNG and device
  differences change even the year-0 eval (2215 on CPU vs 2066 on GPU for lag0/nitro_mod), so do not mix the two
  sets of numbers in one figure.
* **Only 2 seeds per arm.** Profit is noisy (the eval uses 3 episodes per point). Many strategy differences in E3 are
  within the min/max band. More seeds or eval episodes are needed before claiming small effects.
* **The random sampler's days are identical across lags and domains** for a given seed (`sampler.seed` = policy
  index), which you can see in `exp3c`. The earlier optimizer-comparison runs used `sampler.seed=0` for *every*
  run, so their random sample days were the same across policies too.
* **`planned` is a non-causal oracle** (it scores the whole season before choosing days). It is shown dashed and
  labelled "(oracle)".
* The `event` score in `wf_stfm_optim` is not implemented, so it was not run.
* "0 samples" means no refit (the stale-STFM floor). "Every day" means all ~250 days of the season are observed.
* **Baseline text files have errors** (`plot/data/updating_stfm_params.txt`, `value_of_stfm.txt`):
  * In the lag7 rows, Base and Forecast are swapped. The eval folders give Base 3185 / Forecast 1750 (nitro_mod) and
    3063 / 1607 (nitro_mod2).
  * The lag7/nitro_mod2 STFM wrong/correct values are swapped (wrong 4598, correct 3915).
  * Several base and forecast seeds failed (best checkpoint at model_20/30 with profit < 500), which drags those means
    down.
* lag7/nitro_mod2 true FParams < stale FParams on profit (see above). Worth looking into separately. One hypothesis
  (untested) is that the policy learned to exploit the stale model's bias.
* `_stfm_runs/online_learning/exp3_claude/` and `_exp_config/stfm/runs/claude/` belong to the separate
  Claude-bridge experiments, not to E2–E4.

## Additional nitro shifts in E3 and E4 (nitro_mod4/5/6)

The same loop and config on three multi-parameter nitro shifts that are harder for the optimizer than
nitro_mod/nitro_mod2 (domains 4-6; see `_config/_crop_config/wheat/nitro_mod{4,5,6}`):
nitro_mod4 = NMAX 12, BG_N_SUPPLY -0.05, moderate runoff; nitro_mod5 = NMAX 14, BG_N_SUPPLY -0.05, runoff only above
0.2 cm rain but steep; nitro_mod6 = NMAX 14, BG_N_SUPPLY -0.08, RNABSORPTION 0.35, mild runoff.

| | Settings | Commands |
|---|---|---|
| **E3 (addl)** | budgets 1, 2, 3, 5 × {random, fixed interval, decision disagreement}, plus 0 samples and every day (250), lag0/lag7 × nitro_mod4/5/6 | second part of `exp3.txt` (168) |
| **E4 (addl)** | the same budgets and strategies × noise std 0.5, 1, 2, 4 (noise 0 = E3) | second part of `exp4.txt` (576) |

Settings live in `make_commands.py` (`ADDL_*`; the candidate screen for nitro_mod7/8/9 is `SCREEN_*`, written to `screen.txt`). `ADDL_ARMS` is ordered best first by exp3_addl mean profit
(years 1-10, averaged over budgets and settings: random 4546, fixed 4517, decision disagreement 4500, within seed
noise), and the addl part of `exp4.txt` is arm-major, so the best arm's noise runs finish first.
Both ran on CPU with `NJOBS=12` (they were first run as exp3_addl/exp4_addl and merged into exp3/ and exp4/; logs appended to `exp23.log` and `exp4.log`).

Plot with `_exp_config/stfm/plot/plot_all.sh online`. Figures go to `plot/figures/online_learning/<domain>/`
(the `sampling_*` figures as for E3, plus):

| File | Shows |
|---|---|
| `noise_grid_<random,fixed,dd>_profit.png`, `..._rmse.png` | Samples × noise across years, laid out like `budget/curves_profit.png`: rows = delay, columns = noise std, one line per budget |
| `noise_summary_b<budget>.png` | Mean profit, final profit and final RMSE vs noise std, per strategy |
| `noise_curves_b<budget>.png` | Learning curves per noise level, one line per strategy |

## What the STFM is fed (inputs.txt)

The policy's STFM is driven by an input provider (`wf_gym/wf_gym/envs/stfm_inputs/`, selected by
`inputs.name`): `true` (default, the original behaviour), `noisy` (A: seeded per-season bias + AR(1)
multiplicative noise), `climatology` (B: default-domain mean inputs by season day) and `uptake_model`
(D: RNUPTAKE from a logistic GDD curve whose 3 parameters are fitted with the FParams). Tables for B/D:
`rl/stfm/make_input_climatology.py` -> `_stfm_runs/_inputs/<lag>/<policy>/`. Runs: random sampling, budgets 1
and 3, nitro_mod5/7/9 (+ nitro_mod8, screened as a third domain), both delays (`inputs.txt`, 96 runs); figure `figures/online_learning/inputs/curves_*.png`.

Results (mean profit over years 1-10 as % of the true-FParams/true-input policy):

| | true | A noisy | B climatology | D uptake model |
|---|---|---|---|---|
| nitro_mod5 lag0, b1 / b3 | 84 / 89 | 77 / 81 | 73 / 75 | 68 / 75 |
| nitro_mod5 lag7, b1 / b3 | 98 / 94 | 98 / 88 | 69 / 70 | 77 / 81 |
| nitro_mod9 lag0, b1 / b3 | 75 / 78 | 75 / 76 | 75 / 77 | 67 / 77 |
| nitro_mod9 lag7, b1 / b3 | 94 / 93 | 89 / 90 | 69 / 72 | 62 / 80 |
| nitro_mod7 lag0, b1 / b3 | 81 / 86 | 78 / 73 | 74 / 75 | 65 / 78 |
| nitro_mod7 lag7, b1 / b3 | 89 / 90 | 87 / 91 | 71 / 76 | 59 / 75 |
| nitro_mod8 lag0, b1 / b3 | 88 / 93 | 86 / 83 | 72 / 76 | 69 / 80 |
| nitro_mod8 lag7, b1 / b3 | 99 / 96 | 97 / 94 | 71 / 74 | 75 / 80 |

nitro_mod7 was chosen as the third figure domain: it repeats the nitro_mod5/9 pattern at both delays.
nitro_mod8 does too at lag0, but at lag7 its stale STFM starts within 10% of the oracle and true inputs reach it after one season (little learning headroom).

* With B and D the stale STFM no longer sees the shifted domain's uptake, so year 0 is far better than with
  true inputs (lag0 nitro_mod5: 3561 / 4161 vs 204), but learning is nearly flat: one season's samples no longer
  pin the N balance, and profit plateaus at 70-80% of the oracle within 10 years at 1-3 samples per season.
* D is the least stable (dips at lag0 nitro_mod9 b1 and lag7 nitro_mod9 b1): its uptake parameters are weakly
  identified by a few NAVAIL samples. A behaves like true inputs, slightly worse.
* Part of the gap is the policy: in the default domain at 0 samples, B costs 18-30% and D 13-19% of profit (A 0-5%),
  because the policies were trained on true-input forecasts. Retraining with a provider (`FConfig.<name>.inputs`)
  would separate the two effects.

Caveat: `BG_N_SUPPLY` bounds in `_config/_stfm_optim_config/bounds/nitro.yaml` were widened from [0, 1] to [-1, 1]
on 2026-12-10 for the drain domains. E2-E4 on nitro_mod/nitro_mod2 used [0, 1] and reproduce exactly with that
file (`git show db5fa90:_config/_stfm_optim_config/bounds/nitro.yaml`); the addl domains and inputs.txt use [-1, 1].
