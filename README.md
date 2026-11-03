# WOFOST World Model

A repository for RL and planning with partial world models for GPU accelerated WOFOST

## Installation
1. Create a conda environment: ```conda create -n wmwofost python=3.12```
2. Install the wm-wofost package: ```pip install -e .```

# Evaluation
```python -m rl.eval.eval_grouped  --roots _experiments/weekly/nitro_mod/idaho_lag0 ```
```python -m rl.eval.eval_grouped  --roots _experiments/weekly/nitro_mod/idaho_lag0 --no-rl --sp development_stage```
