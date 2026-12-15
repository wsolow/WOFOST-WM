# wf_stfm_rl: Overview

A guide to the research design of `wf_stfm_rl`: what problem it poses, which choices define
the decision process, what training optimizes, what the experiments are meant to show, and
which config knobs change the research question. Engineering detail appears only where a
result depends on it (marked **[critical]**). The last section lists issues and edge cases
found while writing this document.

Written 2026-12-11 from the code at commit `65659a6`.

---

## 1. The research question in one paragraph

A frozen RL control policy (`pi_c`, the lag0 nitrogen agent) fertilizes wheat. Its
observation includes a forecast from a **short-term forecast model (STFM)**: a copy of the
soil-nitrogen model that forecasts `NAVAIL`. The STFM's soil parameters were fit to the
training domain. In a **new field** the true soil parameters differ (runoff, N capacity,
background N supply), so the STFM is stale and the policy's profit collapses (about 900
$/ha per season with stale parameters vs about 4000-5000 with the true ones). Taking **soil
samples** (observing `NAVAIL` on chosen days) and refitting the STFM at the end of the season
restores most of that profit, but each sample costs money. **`wf_stfm_rl` learns a sampling
policy that decides how many samples to take each season (and, in phase 2, on which days),
so that the refit STFM recovers the control policy's profit at the lowest sampling cost.**
The working hypothesis: a learned policy should sample more early, while decision-relevant
uncertainty is high, and less as that uncertainty falls. It should beat fixed schedules on
the cost vs regret trade-off.

---

## 2. The world model

| Object | What it is | Where |
|---|---|---|
| **True model** | Batched WOFOST + `NPK_Soil_TensorBatch`, one env per field. Each env holds its own soil MParams (**the field**). | `wf_gym`, written per env by `fields/apply.py` |
| **STFM** | `Forecast_NPK_Soil_TensorBatch`: same structure as the true soil model. Inputs `DTSR, RNUPTAKE, RPUPTAKE, ...`, output `NAVAIL`. Its FParams share keys with the true MParams. | `wf_stfm_optim` |
| **Control policy `pi_c`** | Frozen lag0 nitro-STFM agent (`ActorCriticRecurrent`), run from `_hpc_experiments/reduced_vars/idaho_lag0/default/stfm/20261126_172824`. Sampled stochastically, as in the evals. | `rl/hybrid/common.py` |
| **Field `theta*`** | A full set of true soil parameters. The STFM and the true model share parameter names, so a field is also the exact refit target, as long as it lies in the fit space (see §9.1). | `fields/prior.py` |
| **Fit space** | The 7 unit-box coordinates the refit moves: 5 runoff fractions (`RNPKRUNOFF` y values; the rain axis is fixed at the trained knots), `NMAX` and `BG_N_SUPPLY`. | `fit_space.py`, `params.*` |
| **`theta_hat`** | The STFM parameters currently given to `pi_c`. Starts at the trained (stale) values `theta0`. | `SeasonVecEnv.theta_hat` |

**Key design choices**

- **Fields come from a uniform box prior over the varied parameters** (`field.names`; default
  `RNPKRUNOFF` y values (monotone, sorted), `NMAX` in [5, 25], `BG_N_SUPPLY` in [-0.3, 0.1],
  where negative means a daily N drain). Every other soil parameter keeps the trained
  domain's value. Any FParam with a spec entry in `bounds/nitro_field.yaml` can be switched
  on (`RNSOILMAX`, `RNABSORPTION`, `NAVAILI`, `NSOILBASE`, `NSOILBASE_FR` are prepared).
- **Out-of-distribution fields**: `season.ood_frac` of the training fields come from the box
  widened by `field.ood_expand` (25% per side), clipped to physical `limits`, keeping only
  draws outside the original box.
- **The prior was kept as is** after a screen of 30 draws: stale parameters average 915
  $/ha, true parameters 4008, so 29 of 30 fields gain more than 500 from recalibration.
  Fields with `BG_N_SUPPLY` at or below about -0.15 stay at 2000-3000 even with true
  parameters.
- **Only the nitro STFM is supported**, with `action_interval = 1` (the day-level timing
  score rebuilds the observation every day).
- **No measurement noise** by default (`noise.name: none`). **No state correction**
  (`loop.correct_state: false`): samples change only the parameters, at the end-of-season
  refit, never the STFM's state during the season.

---

## 3. The decision hierarchy

```
season k  ─► pi_B (learned, season level): budget n_k ∈ budget_choices = {0,1,2,3,5,7,10,15,20}
               │
               ▼  within the season (fixed by default; learned in phase 2)
             timing score (policy_divergence) + allocator (budget_paced) ─► sample on ≤ n_k days
               │
               ▼  end of season
             refit STFM on ALL samples so far ─► belief (population) ─► theta_hat_{k+1}
               │
               ▼
             reward r_k = (-c·samples_k + γ·Φ(theta_hat_{k+1}) − Φ(theta_hat_k)) / scale
```

### 3.1 Season level (phase 1, the main learner): `SeasonVecEnv`

- **One env = one field, one step = one season, one episode ("meta-episode") = K seasons**
  (default K = 5) of the same field.
- **Action**: an index into `season.budget_choices`. The budget is a **cap**: the allocator
  may take fewer samples, and the reward charges the samples actually taken.

### 3.2 Within season: which days (fixed rule in phase 1)

- **Score `policy_divergence`** (the user's choice, 2026-12-10): on each day, every particle
  of the current population (16 parameter sets) produces its own forecast block. The score
  is the weighted generalized Jensen-Shannon divergence between `pi_c`'s action
  distributions under those forecasts, summed over action branches. It is 0 when the
  parameter uncertainty does not change what the policy would do today. It replaced
  `wf_stfm_optim`'s `DecisionDisagreement`, which compares argmax actions: for these agents
  the argmax action is almost always a no-op, so that score carries no signal.
- **Allocator `budget_paced`** (a secretary rule): after a 7-day warmup, sample when today's
  score is in the top `budget_left / days_left` fraction of this season's scores so far,
  and the score is above 0.
- Other scores and allocators from `wf_stfm_optim` plug in through `sampler.score` and
  `sampler.allocator`. Only the allocators that read `budget_left` per env (budget_paced,
  random, threshold, all) support a different budget per field. `fixed` and `planned` need
  equal budgets.

### 3.3 Day level (phase 2): `DayVecEnv`

- One step = one day, action = {sample, don't}, masked by the remaining season budget.
  **One episode = one season.**
- The season budget comes from `budget_fn`: by default a random non-zero choice; with
  `--season_policy`, a trained season policy or a baseline.
- **Observation**: today's score, its rank among this season's scores, budget left (absolute
  and per remaining day), the season budget, the day fraction and days since the last
  sample, plus the season-level features.
- **Reward**: `-c/scale` on each day a sample is taken; at the season's end,
  `(γ·Φ' − Φ)/scale`.
- **[critical] Control inversion**: `season_days` runs `StfmEnv.run_episode` as a
  generator, so the decision is applied *after* the env has simulated the day. This is exact
  only because state correction is off: the decision never feeds back into the simulation.
  `DayVecEnv` therefore refuses `correct_state=true`. `check_day_env` verifies that driving it
  with `budget_paced` reproduces `SeasonVecEnv` bit for bit.

---

## 4. Key decision variables (the research choices)

### 4.1 State space: what the budget policy sees

The **actor** (`policy` group) sees only deployable features:

| feature | meaning |
|---|---|
| `rhat / scale` (optional, `features.rhat`) | **R-hat**: deployable expected regret (§4.4) |
| `spread` | mean per-coordinate std of the belief population |
| `log1p(1e3·last_loss)` | best loss of the latest refit |
| `total_samples / (K·n_max)` | samples so far |
| `last_samples / n_max` | samples last season |
| `k/K`, `(K−k)/K` | season index, seasons left |
| `cost / cost_hi` | this field's per-sample cost (a policy input; the budget is enforced only at eval time) |

The **critic** (`privileged` group, asymmetric actor-critic) also sees `theta*` (as prior unit
coordinates and in fit space), `theta_hat`, the parameter error and `Φ`.

Consequences for research:
- The actor never sees `theta_hat` itself, the weather, or the control policy's behaviour.
  It can only condition on the belief's spread, the fit residual, sample counts, time and
  cost. With the likelihood belief, the parameter spread barely shrinks (parameters lie on a
  ridge, see §4.5), so `spread` may be a weak signal. R-hat is the feature meant to carry
  decision relevance.
- The features are normalized by K. A policy trained with K = 5 and deployed for 15
  seasons sees feature values it never trained on (§9.6).

### 4.2 Action space
A categorical over `season.budget_choices` (9 values, 0-20 samples per season). The day level
has a binary action.

### 4.3 Reward: potential-based shaping on a terminal objective

`r_k = (−c·n_taken,k + γ·Φ_{k+1} − Φ_k) / scale`, where γ is **the PPO discount** (0.99
at season level, 0.999 at day level) and `scale` = 1000.

**What this optimizes**: for fixed fields (no drift), the discounted return telescopes to

```
Σ_k γ^k r_k · scale  =  −Σ_k γ^k c·n_k  +  γ^K Φ_K  −  Φ_0
```

`Φ_0` does not depend on the policy, so **the policy maximizes the quality of the final
estimate (`Φ` after K seasons) minus the discounted sampling cost.** Profit earned *during*
the K online seasons is logged but **not rewarded**. This is a pure-exploration
(best-estimate) objective, not a cumulative-regret one. The evaluation's "net value" metric,
by contrast, is online profit minus cost (§6), so training and evaluation measure different
things. `check_season_env` verifies the telescoping identity.

**The potential `Φ`** (`reward.potential`; it uses `theta*`, so it exists only in training
and evaluation):

| potential | Φ(theta_hat) | notes |
|---|---|---|
| `regret` (default) | −(V(θ*\|θ*) − V(θ*\|θ_hat)), where V = mean season profit of `pi_c` on the true field θ* with an STFM holding the given params, over `phi_years` (3) **held-out potential years** with fixed seeds | The quantity of interest. Expensive (one season-batch per potential year per evaluation). Noisy: it can go positive (θ_hat beats θ*) |
| `param_error` | −`proxy_scale`·RMSE(θ_hat − θ*) in the unit fit space | Cheap proxy. Poor: the lowest parameter error does not mean the lowest regret (§5, M3) |
| `forecast_rmse` | −`proxy_scale`·normalized RMSE of a season-long STFM replay against the truth of the potential seasons | Cheap proxy on forecast quality |

The **cost per sample `c`** is drawn uniformly from `reward.cost` = [0, 200] per field per
meta-episode and given to the policy as an input. One policy thus learns the whole cost
curve; at evaluation time the cost is fixed (default 50).

**Drift**: with `season.drift_std > 0`, θ* random-walks between seasons and Φ is re-based
on the new truth. Each reward then measures the improvement *within* a season under that
season's truth. The loss caused by drift is not charged to the policy, and the sum no longer
telescopes.

### 4.4 R-hat: a deployable regret estimate (an ablation switch)
`R_e = mean_i [V(θ_i|θ_i) − V(θ_i|θ_hat_e)]` over the top `rhat_members` (8) population
members θ_i, each simulated as if it were the true field, for `rhat_years` (1) seasons. This
is "how much profit would I lose if a plausible member were the truth", with no access to θ*.
It is on in `default.yaml`, but it costs E×8 extra env copies and is very noisy (8 members
× 1 year). The `eval_sample` script turns it off unless an `rhat*` policy is requested, and
the M4 training run turned it off.

### 4.5 When and how the STFM is updated

- **Timing: once per season, at its end, on all data collected so far** (a cumulative
  dataset). A sliding window is available with `season.data_window = W`, meant for drift.
  There is no within-season update (state correction is off).
- **Fields refit in lockstep**: every field with data holds the same number of seasons. A
  season with 0 samples still adds an (unmasked-free) season to the dataset.
- **Optimizer** (`optim.name`, built by `build_refit`): `adam` (default) or `lm`
  (Levenberg–Marquardt), both in sigmoid-parametrized unit space. Adam: lr 0.05, gradient
  clip 1. **Warm start across seasons**: start 0 is the current θ_hat (the incumbent, kept
  unless something beats it), and the other starts continue from the previous refit's final
  iterates. Fields without samples keep θ0.
- **Schedule** (2026-12-15, `RlOptimCfg`, **off by default**): a field's first refit is
  *cold* (`iters` × `n_starts`); later refits can be *warm* (`warm_iters` × `warm_starts`: the
  incumbent plus the best previous final iterates), and **early stopping** can end a batched
  refit once no field's best loss improved by more than `early_stop_tol` (relative) over
  `early_stop_patience` iterations. Eval on 16 test fields (1 episode, same seeds;
  `_stfm_rl_runs` not kept, numbers below):

  | refit | fixed5 online regret | fixed5 final | fixed20 online | fixed20 final | refit+belief (5 seasons) |
  |---|---|---|---|---|---|
  | Adam 50×16 every refit (default) | 1466 | 492 | 1308 | 290 | 88 s |
  | Adam + early stop only | 1416 | 694 | 1308 | 290 | 90 s |
  | Adam warm 15×4 + early stop | 1916 | 1174 | 1712 | 272 | 38 s |
  | Adam warm 30×8 | 1431 | 692 | 1475 | 312 | 63 s |
  | LM + warm 15×4 (`refit_lm_warm`) | 1367 | 206 | 1106 | 400 | 44 s |
  | LM 50×16 every refit | 1354 | 208 | 1043 | 240 | 140 s |

  Warm 15×4 degrades θ_hat for Adam; early stopping never fired. LM with warm 15×4 matched or
  beat full Adam on online regret at half the refit time.
- **Levenberg–Marquardt** (`optim.name: lm`, `BatchedLM`): one gradient-free batched replay
  per iteration holds every start's trial point and its d = 7 forward-difference neighbours
  (step `lm_fd_step` in logit space). Improving trials are accepted with their Jacobian
  (λ × `lm_down`), others rejected (λ × `lm_up`); steps solve (JᵀJ + λ diag JᵀJ + ε I) δ = −Jᵀr,
  capped at `lm_max_step` per coordinate. Same starts, schedule, early stopping and candidate
  tracking as Adam. On a synthetic exact-fit problem, 20 LM iterations reach 2e-14 of the
  starting loss, against 1.3e-2 for Adam after 40 (`tests/test_lm.py`).
- **[critical]** `BatchedAdam` refits all fields in one batched replay (fields × starts ×
  seasons STFM copies) and equals one `wf_stfm_optim` Adam per field to within 1e-6
  (tested, schedule off). Without batching, training is infeasible.

### 4.6 Belief: the population that stands in for the posterior (`belief.method`)

The population feeds the timing score (particles), R-hat (members), the `spread` feature,
and optionally θ_hat.

| method | construction | verdict (M2) |
|---|---|---|
| `likelihood` (default) | Self-normalized importance sampling. 512 candidates: half from a truncated normal around θ_hat, half from a broad one around θ0, then 3 tempered adaptive rounds (obs std 0.2 → 0.05 → 0.02) with a defensive mixture. Weight = Gaussian likelihood of the samples (`obs_std` 0.5, normalized units) × truncated-normal prior around θ0 (`prior_std` 0.4) / pooled proposal density. 16 particles by systematic resampling. | **The only calibrated method**: parameter calibration error 0.18 |
| `topk` | Best candidates Adam evaluated, softmax(−ΔL/T) | Overconfident: its spread follows the optimizer, not the data (1.14) |
| `bootstrap` | 16 refits per field on resampled sample days | Overconfident (1.12) |

**Incremental likelihood** (`belief.incremental: true`, the default since 2026-12-15,
`IncrementalLikelihoodBuilder`): each field keeps its candidate pool across seasons. The SSE
is a sum over seasons, so after a season the pooled candidates are replayed on the new season
only (exact), then `incremental_rounds` (1) adaptive round of `round_candidates` (256) at std
`adapt_sigmas[-1]` is replayed on all of the field's data, and only the newest `pool_rounds`
(4) rounds are kept. Weights use the size-weighted balance heuristic over the kept rounds. A
field is rebuilt in full (round 0 + all tempered rounds) at its first samples, in a new
meta-episode, or when its data are not the pool's data plus new seasons (`data_window`, a
restored snapshot without its pool). The pools are part of `SeasonVecEnv.snapshot`.

`check_coverage --incremental` (2026-12-15, same seasons): held-out calibration error 0.197
(full rebuild: 0.204), the same tuned `prior_std` × `obs_std` (0.4 × 0.5), 4.8 s per stage
against 10.5 s. The pool's ESS is lower (mean 45 vs 161 at the last stage).

Fields with no samples get prior draws. `obs_std` and `prior_std` were tuned by
`check_coverage` (tuned on even fields, scored on odd fields).

Finding: parameters sit on a **ridge** (many parameter sets fit equally well), so the
parameter spread barely shrinks. The next-season `NAVAIL` forecast bands still shrink fast:
the 90% band width goes from 1.46× the range before sampling to 0.62× after one season and
0.42× after four, with coverage 0.90-0.96.

### 4.7 θ_hat: which estimate the control policy uses (`belief.estimate`)

| estimate | meaning |
|---|---|
| `refit` (default) | Adam's best fit |
| `posterior_mean` | Weighted mean of all likelihood candidates; fields without samples keep θ0 |
| `oracle` | θ* (an upper bound, evaluation only) |

**M3 result: the posterior mean has the lowest parameter error but the highest regret**,
because the mean of a ridge of equally good fits lies off the ridge. Regret over K = 5
seasons, 16 fields:

| estimate | fixed5 | fixed20 |
|---|---|---|
| `posterior_mean` | 2826 | 1211 |
| `refit` with 10 iterations × 4 starts | 845 | 824 |
| `refit` with 50 iterations × 16 starts | 169 | 27 |

The default is now `refit` at 50 × 16. This is also why `param_error` is a weak potential.

### 4.8 Seasons, years and randomness
- **[critical] Temporal split**: training seasons come from the env's `year_range`
  (1984-2010); evaluation uses `loop.eval_years` (2011-2025), applied through
  `season.train_years`.
- Each meta-episode draws, per field and without replacement, K online years followed by
  M = `phi_years` potential years (`year_order: random`). With `chronological`, the online
  years are consecutive (the deployment setting). R-hat years are drawn with replacement
  and may overlap the online and potential years.
- **[critical] Common random numbers**: everything in meta-episode `ep` comes from
  `default_rng([season.seed, ep])`: fields, costs, years, control-policy seeds and refit
  seeds. `pi_c` is sampled with **one torch generator per env** (`SeededControlPolicy`),
  because `act_inference` draws from the global RNG and couples envs. Every policy and
  estimator compared at evaluation therefore sees identical seasons. Differences come only
  from the sampling decisions and θ_hat. This is also why the greedy look-ahead can replay a
  season exactly.
- `pi_c` is **stochastic**: greedy (argmax) control is almost always a no-op for these agents
  (2015 default: profit 5.81 vs 3416 when sampled).

---

## 5. What training does

`python -m rl.hybrid.train_sample --level season|day [overrides]`

- **Run it on CPU worker processes** (2026-12-15): the season env is a Python loop over ~250
  days with small tensors, so it is overhead bound. One CPU thread is as fast as 24, and the
  GPU was 13× slower than the CPU for refit + belief. `--workers N` splits the fields over N
  processes (`ParallelSeasonVecEnv`, one torch thread each; worker w uses `season.stream = w`,
  so workers draw different fields). Season level only.

  ```
  OMP_NUM_THREADS=1 PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.train_sample --level season \
      --device cpu --workers 16 --iterations 150 season.num_fields=64
  ```
- **PPO** (`discrete_rsl_rl` `OnPolicyRunner`) on `SeasonVecEnv` with E = `season.num_fields`
  parallel fields. A rollout is one meta-episode (`num_steps_per_env` = K); after K seasons
  the env resamples fields, costs, years and seeds (auto-reset).
- Policy: an MLP `ActorCritic` with actor [64, 64] and critic [128, 128], ELU activations,
  observation normalization, entropy 0.01, γ = 0.99, λ = 0.95, 300 iterations. Training
  samples actions; **evaluation uses the argmax** (`learned:<run>`; append `:sample` to draw
  instead).
- Day level: `DayVecEnv` with `sample_day_rsl_config.yaml` (γ = 0.999, λ = 0.98), one rollout
  per season. Because the day episode ends at each season, the day policy values only the
  current season's Φ gain. It does not account for future seasons.
- The run directory stores `configs/stfm_rl_config.yaml`, which eval reads back so the eval
  env produces the same observation layout (`FEATURE_KEYS`: rhat settings, K, budget
  choices, reward scale and cost, belief method and particle count).
- **Status**: the one training run (`_stfm_rl_runs/train_season/20261211_114922_m4`) used a
  cheap configuration (R-hat off, Adam 10 × 4, 256 candidates, `phi_years=1`) and has no
  checkpoints. CPU training takes about 4-5 minutes per iteration even at E = 4, K = 2, so a
  GPU is needed. **No learned policy has been evaluated yet.**

---

## 6. Evaluation protocol and what the experiments aim to show

**Test fields**: the held-out named fields (`field.heldout_crop_dirs`) plus 13 prior draws
with test seed 12345. The fields are fixed; the cost shown to the policy is 50.

**Baselines** (`eval/baselines.py`):

| baseline | behaviour |
|---|---|
| `never` | the stale STFM throughout |
| `fixed<N>` | N samples every season |
| `once<N>` | N samples in season 0, none after |
| `decay<N>` | N, N/2, N/4, ... |
| `rhat<T>x<N>` | N samples when R-hat > T |
| `greedy[<C>]` | **privileged one-step value-of-information look-ahead**: snapshot the env, simulate the season for each candidate budget {0, 2, 5, 10, 20}, refit, take argmax of −c·n + γΦ' − Φ, restore. It uses θ*, so it is an oracle reference, not a deployable method |
| `learned:<run>` | a trained budget policy |
| `oracle` estimator | θ_hat = θ*: the upper bound on profit |

`--budget B` caps each field's total samples over the K seasons.

**Metrics** (`summarize`):

| metric | definition |
|---|---|
| `final_regret` | −Φ_K, the training objective |
| `regret_by_season`, `param_error_by_season`, `forecast_rmse_by_season` | per-season traces of the same quantities |
| `online_profit_per_season` | profit during the K online seasons |
| `net_per_season` | (online profit − c × samples) / K, at c ∈ {0, 50, 200} |

**Plots**: Pareto plots of samples vs regret per field group (all / heldout / prior).

| Entry point | Milestone | What it shows / decides |
|---|---|---|
| `check_fields` | M0 | Writing a field into env i of a batched env reproduces a stand-alone env built from that field's MParams, bit for bit. It also confirms that fields change profit. Everything else depends on this. |
| `check_season_env` | M1 | Budgets are respected, rewards telescope, auto-reset happens after K seasons, and a second env replays the meta-episode bit for bit. |
| `check_coverage` | M2 | Which belief method is calibrated (topk / likelihood / bootstrap; grids over `obs_std` × `prior_std`). Picked `likelihood`, 0.4 × 0.5. |
| `eval_sample` | M3 | Baselines and learned policies on the test fields; `--compare` reruns policies with every θ_hat estimator (this settled `refit`). |
| `train_sample` | M4 | PPO at season or day level. |
| `check_day_env` | M5 | Day env parity with the season env. |
| `deploy_sample` | M5 | **Deployment**: each held-out field farmed in 15 consecutive years (2011-2025, chronological). Reports online profit − cost; Φ = param_error unless `--regret` is given. Optional drift (`--drift`, plus `season.data_window`) and a learned day allocator (`--allocator`). |

**Results so far.** These runs predate the 2026-12-11 domain rename: they used the *old*
`nitro_mod`, `nitro_mod2` and `nitro_mod3`.

`eval_sample/final` (K = 5, 1 episode, final regret in $/ha):

| policy | held-out regret | prior regret | samples per season |
|---|---|---|---|
| never | 4201 | 3297 | 0 |
| fixed1 | −52 | 1069 | 1 |
| fixed2 | −121 | 409 | 2 |
| fixed5 | −183 | 250 | 5 |
| fixed20 | −24 | 39 | 20 |
| once20 | 707 | 611 | 4 |
| greedy (oracle VOI) | −470 | −468 | about 3.5 |

- On the held-out fields, one or two samples per season already reach about zero regret.
- On the prior fields, regret falls as the sampling rate rises.
- greedy reaches negative regret with about 3.5 samples per season: θ_hat beats the "oracle"
  θ* on the potential years (§9.2).

Deployment over 15 years, no drift (online profit per season):

| policy | profit | final parameter error |
|---|---|---|
| never | 758 | — |
| fixed1 | 4819 | 0.05 |
| fixed2 | 5029 | 0.07 |
| fixed5 | 4943 | 0.16 |

The final parameter error *rises* with more samples, which is the ridge again. With drift
0.05, fixed1 and fixed2 reach about 3750-3940 and never reaches 1615.

**What the learned policy is meant to show**:

1. It lies on or below the fixed-schedule Pareto front of samples vs final regret on the
   test fields, across costs (one policy, cost as an input).
2. It sends samples where they matter: more early, fewer once R-hat and spread fall, and
   more for fields that are hard to fit.
3. It comes close to the privileged greedy VOI using only deployable features.
4. Ablations hold up: R-hat on vs off, regret vs proxy potentials, belief method, and the
   learned day allocator vs budget_paced.

---

## 7. Config reference (`_config/_stfm_rl_config/default.yaml` on top of `util.py` dataclasses)

Overrides are passed as dotlists, e.g. `season.K=3 reward.potential=param_error`. Settings
that change the research question are in **bold**.

**`params`: refit space**

| key | default | effect |
|---|---|---|
| **`names`** | RNPKRUNOFF, NMAX, BG_N_SUPPLY | Which STFM parameters are refit. Should match `field.names` for a well-specified model. |
| **`y_only`** | RNPKRUNOFF | Fit only the runoff fractions; the rain-axis knots stay at the trained values (removes 4 unidentifiable coordinates). |
| `bounds_file` | `bounds/nitro.yaml` | Widened from `wf_stfm_optim`: `BG_N_SUPPLY` [-1, 1], `NMAX` [1, 40]. |
| `rel_bounds`, `zero_bounds` | | Bounds for parameters not listed in the bounds file. |

**`optim`: inner refit (Adam only)**

| key | default | effect |
|---|---|---|
| **`iters` × `n_starts`** | 50 × 16 | θ_hat quality. Strongly affects regret (M3). |
| `lr`, `grad_clip`, `reset_moments` | 0.05, 1, true | Only `reset_moments=true` is supported. |
| `max_models` | 65536 | STFM copies per batched replay. Was 4096, which split the likelihood belief into 64-128 sequential replays per season. `belief.max_models` overrides it for the belief. |
| `warm_iters`, `warm_starts` | null | Warm refits (after a field's first). null = cold values (§4.5: 15×4 hurt Adam). |
| `early_stop_tol`, `early_stop_patience` | null, 5 | Early stopping of a batched refit. null tol = off. |
| `lm_*` | | Levenberg–Marquardt (`name: lm`): damping, finite-difference step, step cap. |

**`sampler`: within-season timing**

| key | default | effect |
|---|---|---|
| **`score`** | `policy_divergence` | Any `wf_stfm_optim` score also works, e.g. `none` / random timing. |
| **`allocator`** | `budget_paced` | Needs a per-env budget; see §3.2. |
| `warmup` | 7 days | No samples before this day. |
| `num_particles` | | Particles for the score. |

**`noise`, `loop`**

| key | default | effect |
|---|---|---|
| `noise.name` / `noise.std` | none | Measurement noise on samples (`gaussian` to enable). |
| **`loop.correct_state`** | false | Must stay false for the day env. |
| `loop.eval_years` | [2011, 2025] | Evaluation seasons. |
| `loop.forecast_name` | | Which FConfig block is the STFM. |

**`belief`: posterior stand-in**

| key | default | effect |
|---|---|---|
| **`method`** | likelihood | topk / likelihood / bootstrap. |
| **`estimate`** | refit | refit / posterior_mean / oracle. |
| `num_particles` | 16 | |
| **`obs_std`, `prior_std`** | 0.5, 0.4 | Likelihood temperature and prior width (calibrated in M2). |
| `num_candidates` | 512 | |
| `incremental`, `round_candidates`, `incremental_rounds`, `pool_rounds` | true, 256, 1, 4 | Incremental likelihood (§4.6). |
| `local_frac`, `local_std`, `proposal_std` | | Initial proposal. |
| `adapt_sigmas`, `adapt_centers`, `adapt_bandwidth`, `defensive_frac` | | Adaptive rounds. |
| `temperature` | | topk only. |
| `bootstrap_iters` | | bootstrap only. |

**`field`: the field distribution**

| key | default | effect |
|---|---|---|
| **`names`** | runoff, NMAX, BG_N_SUPPLY | Which true parameters vary. |
| `bounds_file` | `bounds/nitro_field.yaml` | Prior box and physical limits. |
| **`heldout_crop_dirs`** | wheat/nitro_mod1-3 | Named test fields. |
| `ood_expand` | 0.25 | OOD box widening. |
| `seed` | | |

**`season`: meta-episode (dataclass defaults; not set in `default.yaml`)**

| key | default | effect |
|---|---|---|
| `num_fields` | 32 | Parallel fields E. |
| **`K`** | 5 | Seasons per meta-episode: the horizon. |
| **`budget_choices`** | 0, 1, 2, 3, 5, 7, 10, 15, 20 | The action set. |
| `train_years` | null (env `year_range`) | Season pool. |
| **`ood_frac`** | 0 | Share of OOD training fields. |
| `year_order` | random | random / chronological. |
| **`drift_std`** | 0 | Field random walk between seasons. |
| **`data_window`** | null | Refit on the last W seasons only. |
| `seed` | | |

**`reward` (dataclass defaults)**

| key | default | effect |
|---|---|---|
| **`potential`** | regret | regret / param_error / forecast_rmse. |
| `phi_years` | 3 | Potential seasons per field. |
| `proxy_scale` | 5000 | Proxies → profit units. |
| **`cost`** | [0, 200] | Uniform per-sample cost range. |
| `scale` | 1000 | Reward divisor. |

**`features` (dataclass defaults)**

| key | default | effect |
|---|---|---|
| **`rhat`** | true | Include R-hat (also needs an extra E × members env). |
| `rhat_members` | 8 | |
| `rhat_years` | 1 | |

**PPO** (`_config/_rl_config/sample_rsl_config.yaml`, `sample_day_rsl_config.yaml`):
`algorithm.gamma` is both the PPO discount and the shaping γ. `num_steps_per_env: null` means
K (season level) or days per season (day level). `obs_groups` sets up the asymmetric critic.

**Command-line options** that are not in the config:

| script | options |
|---|---|
| `train_sample` | `--level`, `--season_policy`, `--control_log_dir`, `--checkpoint`, `--workers`, `--threads_per_worker` |
| `eval_sample` | `--policies`, `--compare`, `--estimators`, `--prior_fields`, `--episodes`, `--budget`, `--cost`, `--seed` |
| `deploy_sample` | `--policies`, `--allocator`, `--regret`, `--drift`, `--cost` |

---

## 8. Critical engineering decisions (results depend on these)

1. **Per-env fields in one batched true model** (`apply_fields`). Fields take effect at the
   next `env.reset`. Only the true model changes; the STFM keeps its own FParams. Verified
   in M0.
2. **Common random numbers** through `SeededControlPolicy` and seeded meta-episodes (§4.8).
3. **`BatchedAdam`** equals per-field Adam; the refit runs outside rsl_rl's
   `inference_mode`.
4. **Snapshot and restore** of the whole env and refit state, so the greedy look-ahead
   replays a season exactly. The runner checks look-ahead Φ against realized Φ
   (`lookahead_max_diff`).
5. **Generator-based season loop** for the day env. It is exact only while state
   correction is off.
6. **The weather cache holds CUDA tensors**: CPU runs need CUDA visible (`--device cpu`
   works; `CUDA_VISIBLE_DEVICES=""` fails).
7. Cost per season step on CPU at E = 6: online season about 8 s, refit about 2.5 s, regret
   Φ about 8 s, R-hat about 8 s. This is why training uses cheaper settings than evaluation.
   **2026-12-15 audit** (`exp1`, E = 32, K = 5, `--device cuda` on a shared RTX 3080): about
   2,700 s per PPO iteration (learning 0.1 s), of which refit + belief was about 420 s per
   season (78%). Refit + belief alone at E = 32, k = 3: GPU 581 s, CPU 45 s (one thread:
   42 s). With 16 CPU workers: 440 s per iteration (refit + belief 29 s per season); the
   online season, oracle season and potential seasons (about 61 s) now dominate.

---

## 9. Issues, caveats and edge cases found in this review

1. **The held-out fields changed, and the new ones are outside the fit space.** On
   2026-12-11 `nitro_mod1/2/3` became the former `nitro_mod5/7/9`. These fields:
   - move the runoff **rain-axis knots** (e.g. `nitro_mod1` has a knot at 0.2 cm instead
     of 0.01);
   - change `RNABSORPTION` (mod2: 0.3, mod3: 0.25) and `RNSOILMAX` (mod3: 6), which are in
     neither the fit space nor the field prior.

   A scratch check confirmed that `space.encode` keeps only the runoff y values and
   reattaches them to the trained x knots. For these fields `θ*` is therefore a
   *projection*, not the truth, which has three effects:
   - `param_error` compares runoff fractions at different rain levels;
   - the "oracle" estimator and V(θ*|θ*) no longer describe the true model, so regret can
     be negative;
   - `FieldPrior.contains` still reports the fields as inside the box, because it does not
     check the parameters the prior does not vary.

   The stale comment in `nitro_field.yaml` ("nitro_mod2 (NMAX 8), nitro_mod3
   (BG_N_SUPPLY -0.2)") describes the old fields. `util.DEFAULT_HELDOUT` still points at
   `wheat/nitro_mod`, which no longer exists, so 2 fast tests fail
   (`test_heldout_fields_in_box`, `test_heldout_roundtrip`: FileNotFoundError; the other 32
   pass). Every result in `_stfm_rl_runs/` used the old fields.
2. **Regret is relative to `pi_c` with θ*, on 3 potential years with fixed seeds.** Even for
   prior fields, θ_hat can beat θ*: greedy's mean regret is −470. The oracle is not an
   upper bound for a given season draw. The refit can also get worse with more data
   (nitro_mod2 at M2: V(θ_hat) 5487 → 1432 → −258). The regret reward is noisy, and
   training on it may need more `phi_years` or episodes.
3. **Training and evaluation objectives differ.** Training rewards terminal Φ_K minus cost
   (§4.3). Eval and deploy also report online profit − cost, which counts the profit lost
   while learning. A policy that is optimal for the training reward may delay sampling in
   ways the net-value metric penalizes. Profit during the online seasons is never rewarded.
4. **Training and evaluation settings differ.** The only training run used Adam 10 × 4, 256
   candidates, `phi_years=1` and R-hat off. Eval uses 50 × 16 and 512 candidates. The
   learned policy sees `last_loss` and `spread` from a weaker refit than at evaluation, and
   `FEATURE_KEYS` copies neither the optimizer nor `belief.num_candidates` into the eval
   config.
5. **R-hat members are not a representative sample.** With `likelihood`, particles have
   equal weights, so `RhatEvaluator.members` (top-R by weight, stable sort) takes the first
   8 of the 16 systematic-resample indices. Those are sorted by candidate index, and
   candidates are ordered by proposal round (local around θ_hat first). R-hat is therefore
   biased toward candidates near θ_hat and from early rounds, which likely makes it smaller.
6. **Deployment with a learned policy changes K**: `deploy_sample` keeps the run's feature
   config except K, which becomes 15. The features `k/K`, `(K−k)/K` and
   `total_samples/(K·n_max)` then take values the policy never saw in training (K = 5).
7. **Docstring drift**: `season_env.py`'s module docstring still says the posterior mean is
   the default θ_hat (it is `refit`). `eval_sample.py` still names `nitro_mod`.
8. **The budget is a cap.** With `budget_paced`, no samples are taken on days with score 0
   or during warmup, so the samples taken can fall below n_k. Rewards and eval budgets count
   the samples taken.
9. **Seasons with zero samples still enter the dataset.** They contribute no loss, but they
   count toward `data_window`, so a window of W seasons can hold fewer than W sampled
   seasons.

---

## 10. File map

```
wf_stfm_rl/wf_stfm_rl/
  util.py              config dataclasses (StfmRlConfig) + load_config
  fields/prior.py      FieldPrior (box, OOD, drift), FieldBatch, held-out loading
  fields/apply.py      per-env fields in the true model
  fit_space.py         FitSpace (y_only tables)
  control.py           SeededControlPolicy (per-env RNG for pi_c)
  data.py              trajectory slicing / re-masking
  env/batched_refit.py BatchedAdam, BatchedLM, build_refit, replay_fields, field_losses
  env/parallel.py      ParallelSeasonVecEnv (fields split over CPU worker processes)
  env/season_env.py    SeasonVecEnv (phase 1)
  env/day_env.py       DayVecEnv + season_days generator (phase 2)
  belief/population.py topk / likelihood / bootstrap populations
  belief/regret.py     FieldEvaluator, potentials Phi, shaped_reward, R-hat
  belief/calibration.py interval coverage
  samplers/            policy_divergence score, BudgetSampler
  eval/                baselines, runner (run_policy, run_day_policy, summarize), learned, plots
rl/hybrid/             common.py (build_stack) + check_*/train/eval/deploy entry points
_config/_stfm_rl_config/default.yaml, bounds/{nitro,nitro_field}.yaml
_config/_rl_config/sample_rsl_config.yaml, sample_day_rsl_config.yaml
_stfm_rl_runs/         coverage/, eval_sample/{m3,final}/, deploy/{nodrift,drift05}/, train_season/
```
