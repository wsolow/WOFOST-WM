"""Learned sampling policies for STFM calibration in WofostGym.

Public names are imported on first access, so importing the package stays light.
"""

from importlib import import_module

_EXPORTS = {
    "FieldBatch": "wf_stfm_rl.fields",
    "FieldPrior": "wf_stfm_rl.fields",
    "apply_fields": "wf_stfm_rl.fields",
    "load_named_fields": "wf_stfm_rl.fields",
    "read_fields": "wf_stfm_rl.fields",
    "StfmRlConfig": "wf_stfm_rl.util",
    "load_config": "wf_stfm_rl.util",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'wf_stfm_rl' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
