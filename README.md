# WOFOST World Model

A repository for RL and planning with partial world models for GPU accelerated WOFOST

## Installation
1. Create a conda environment: ```conda create -n wmwofost python=3.12```
2. Install the wm-wofost package: ```pip install -e .```

# Evaluation
```python -m rl.eval.eval_grouped  --roots _experiments/weekly/nitro_mod/idaho_lag0 ```
```python -m rl.eval.eval_grouped  --roots _experiments/weekly/nitro_mod/idaho_lag0 --no-rl --sp development_stage```

  python3 -m rl.eval.plot_new_domain --log_dir _experiments/daily_old_params/default/idaho_lag0/base/nitro/20261103_162732 --crop_dir _config/_crop_config/mod_1 --year 2011 --checkpoint model_980.pt

  python3 scripts/policy_input_sensitivity.py \
    --log_dir _experiments/daily_old_params/default/idaho_lag0/base/nitro/20261103_162732 \
    --year 2011 \
    --checkpoint model_980.pt \
    --device cuda
