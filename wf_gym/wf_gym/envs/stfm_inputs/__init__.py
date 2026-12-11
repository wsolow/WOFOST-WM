"""Input providers: what each forecasting model (STFM) is fed. See ``base.py``.

``FConfig.<name>.inputs`` selects one; absent or ``{name: true}`` gives ``TrueInputs``, the
env's behaviour before providers existed (training and true-input evaluation are unchanged).

    true          true model inputs (default)
    noisy         A: true inputs x seeded, correlated multiplicative noise
    climatology   B: multi-year mean inputs by day of season
    uptake_model  D: RNUPTAKE from a fittable GDD demand curve
"""

from __future__ import annotations

from wf_gym.envs.stfm_inputs.base import InputProvider, TrueInputs, from_tensordict, to_tensordict
from wf_gym.envs.stfm_inputs.climatology import ClimatologyInputs
from wf_gym.envs.stfm_inputs.noisy import NoisyInputs
from wf_gym.envs.stfm_inputs.uptake_model import UptakeModelInputs

PROVIDERS = {cls.name: cls for cls in (TrueInputs, NoisyInputs, ClimatologyInputs, UptakeModelInputs)}


def build_input_provider(inputs_cfg, input_vars, num_envs: int, device) -> InputProvider:
    """``inputs_cfg``: the ``FConfig.<name>.inputs`` mapping (or None)."""
    cfg = dict(inputs_cfg or {})
    name = str(cfg.pop("name", "true")).lower()  # yaml / dotlist turn a bare `true` into a bool
    if name not in PROVIDERS:
        raise ValueError(f"Unknown STFM input provider {name!r}; expected one of {sorted(PROVIDERS)}")
    return PROVIDERS[name](cfg, input_vars, num_envs, device)


__all__ = [
    "PROVIDERS",
    "InputProvider",
    "TrueInputs",
    "NoisyInputs",
    "ClimatologyInputs",
    "UptakeModelInputs",
    "build_input_provider",
    "from_tensordict",
    "to_tensordict",
]
