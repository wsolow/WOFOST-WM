"""Policy sensitivity to STFM parameters.

Given a trained STFM policy, a shifted crop domain and the policy's STFM (the ``rl.stfm.run_stfm_optim``
setup), evaluate the policy on the eval years with the default (trained) and oracle (new domain) FParams,
and with parameter sets from three generators: the default-oracle line (``interp``), uniform samples
(``random``) and random walks from the oracle (``noise_walk``). Each set's profit, forecast RMSE/bias and
parameters are saved. Entry point: ``rl/stfm/run_stfm_noise.py``; plots: ``plot/decision_boundary/``.
"""

from wf_stfm_optim.exp.param_sensitivity.config import NoiseExpConfig, SensitivityCfg, load_noise_config
from wf_stfm_optim.exp.param_sensitivity.evaluate import evaluate_params
from wf_stfm_optim.exp.param_sensitivity.experiment import run_sensitivity
from wf_stfm_optim.exp.param_sensitivity.generators import NITROGEN_PARAMS, coord_mask, generate

__all__ = [
    "NITROGEN_PARAMS",
    "NoiseExpConfig",
    "SensitivityCfg",
    "coord_mask",
    "evaluate_params",
    "generate",
    "load_noise_config",
    "run_sensitivity",
]
