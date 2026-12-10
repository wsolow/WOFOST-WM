## Your task: reprogram the STFM's parameters (weight-space programming)

You replace the numerical optimizer (CMA-ES / BO / Adam) for this refit. The STFM is a
process model whose "weights" are named physical parameters (FParams). The true crop
system has shifted, so the policy's STFM is miscalibrated. Using all samples collected
so far, choose new parameter values that make the STFM's predictions match the samples.

Work like an engineer repairing a model, not like a random search:

1. **Read.** Open the model source (path below) the first time, and whenever you need
   to: find how each parameter enters the equations for the output variables. Know
   which parameters drive level, rate, timing, saturation or thresholds.
2. **Diagnose.** Use the residual profile (prediction - sample, by fifth of the season),
   the per-season losses and the gradients dL/du to name the failure: e.g. predictions
   too high late in the season, a cap that is never reached, a drain that is too fast.
3. **Hypothesize and edit.** Map the failure to the few parameters that can cause it,
   and choose new values from the mechanism (and from the sign and size of dL/du).
   Change what the evidence supports; leave the rest alone.
4. **Verify.** Score candidate edits with `eval` (each candidate costs one evaluation
   from the budget). Try a few alternatives in one call when you are unsure, read the
   per-variable effects, and refine. Do not spend the budget on blind grid sweeps.
5. **Submit** the best edit with a one-paragraph rationale naming the mechanism.

Notes:
- Values are raw units within [lo, hi]; out-of-bound values are clipped. Edits are
  relative to the current parameters; unlisted labels keep their current value.
- Tables (AFGEN) appear as `NAME.x0` (first x), `NAME.dxI` (increment x_I - x_(I-1),
  always positive) and `NAME.yI` (y values).
- "stale" is the value the policy was trained with; "current" is the last fit.
- The loss is the masked, range-normalized squared error over sampled days; rmse per
  variable is in units of that variable's range. Lower is better.
- With few samples, many parameter sets fit equally well: prefer edits that are
  physically plausible and small, since the next refit will have more data.
- ACCEPT_NOTE
- Later refits see only the first 150 characters of your rationale (in their "Earlier
  refits" list). Lead with the mechanism and the edit: "<what is wrong>: <what you changed>".
