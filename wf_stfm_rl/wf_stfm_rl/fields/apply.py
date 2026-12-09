"""Write a different field into each env of a batched wf_gym env.

The true model is built with ``num_models == num_envs`` and keeps one value per env for
every parameter. The soil model's ``reset`` derives its initial states (NAVAIL, NSOIL, the
NSOILI reference) from the parameters, so fields written here take effect at the next
``env.reset`` and stay until they are overwritten: the env never rewrites MParams after
it is built. Only the true model is touched; the policy's STFM keeps its own FParams.
"""

from __future__ import annotations

import numpy as np
import torch
from wf_stfm_optim.env.params import _declares, set_param

from wf_stfm_rl.fields.prior import FieldBatch


def _declaring(model, name: str):
    if name in model.params.trait_names():
        return model
    for sub in model.get_sub_models():
        if hasattr(sub, "params") and _declares(sub, name):
            return _declaring(sub, name)
    raise KeyError(f"No (sub)model of {type(model).__name__} declares parameter {name}")


def apply_fields(base_env, fields: FieldBatch) -> None:
    """Env ``i`` gets field ``i``. Takes effect from the next ``env.reset``."""
    if len(fields) != base_env.num_envs:
        raise ValueError(f"Need {base_env.num_envs} fields, got {len(fields)}")
    model = base_env.model
    for name, v in fields.values.items():
        current = getattr(_declaring(model, name).params, name)
        dtype = current.dtype if torch.is_tensor(current) else torch.float32
        set_param(model, name, torch.as_tensor(v, dtype=dtype, device=base_env.device))


def read_fields(base_env, names) -> dict[str, np.ndarray]:
    """The true model's current per-env values: name -> (E,) or (E, 2k) for AFGEN tables."""
    out = {}
    for name in names:
        value = getattr(_declaring(base_env.model, name).params, name)
        if hasattr(value, "x_list"):  # TensorBatchAfgen
            x, y = value.x_list, value.y_list
            out[name] = torch.stack([x, y], dim=-1).reshape(x.shape[0], -1).cpu().numpy()
        else:
            out[name] = torch.as_tensor(value).expand(base_env.num_envs).cpu().numpy()
    return out
