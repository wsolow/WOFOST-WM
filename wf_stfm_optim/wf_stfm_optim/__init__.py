"""STFM parameter optimization with active sampling for WofostGym.

Public names are imported on first access, so light submodules (the agent bridge CLI in
``wf_stfm_optim.claude_bridge``) start without loading torch and wf_gym.
"""

from importlib import import_module

_EXPORTS = {
    "StfmDataset": "wf_stfm_optim.data",
    "Trajectories": "wf_stfm_optim.data",
    "StfmEnv": "wf_stfm_optim.env",
    "ParamSpace": "wf_stfm_optim.env.params",
    "ParticleStfm": "wf_stfm_optim.env.stfm_simulator",
    "StfmSimulator": "wf_stfm_optim.env.stfm_simulator",
    "build_optimizer": "wf_stfm_optim.optim",
    "build_sampler": "wf_stfm_optim.samplers",
    "StfmLoop": "wf_stfm_optim.stfm_pipeline",
    "StfmConfig": "wf_stfm_optim.util",
    "load_config": "wf_stfm_optim.util",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'wf_stfm_optim' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
