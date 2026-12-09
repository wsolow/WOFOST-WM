# wf_stfm_rl

Learned sampling policies for STFM calibration: an RL policy decides how many soil samples
to take each season (and, later, on which days) so that the end-of-season STFM refit
recovers the frozen control policy's profit in a new field. Builds on `wf_stfm_optim`
(simulator, refit, samplers), which it imports and does not modify.

    pip install -e wf_stfm_rl

Entry points live in the repo's `rl/hybrid/`:

- `python -m rl.hybrid.check_fields` (M0): per-env fields in the true model match `load_env` with the domain's MParams.
- `rl/hybrid/train_sample.py`, `rl/hybrid/eval_sample.py`: sampling-policy training and evaluation (later milestones).

Config: `_config/_stfm_rl_config/default.yaml`.
