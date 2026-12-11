"""Helpers on ``wf_stfm_optim`` trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from wf_stfm_optim.data import Trajectories

# Arrays laid out (D, N, ...) / (N, ...) / (S, N, ...)
_DAY_MAJOR = ("crop", "weather", "actions_applied", "dates", "obs_mask", "obs_values", "stfm_inputs", "stfm_features")
_SEASON_MAJOR = ("years", "init_crop")
_STEP_MAJOR = ("profits", "rewards", "actions_chosen")


def select_seasons(traj: Trajectories, idx: Sequence[int] | int) -> Trajectories:
    """The seasons ``idx`` of a batch (e.g. env e of a batched run), as a new Trajectories."""
    idx = np.atleast_1d(np.asarray(idx, dtype=int))
    changes = {}
    for name in _DAY_MAJOR + _STEP_MAJOR:
        value = getattr(traj, name)
        if value is not None:
            changes[name] = np.ascontiguousarray(value[:, idx])
    for name in _SEASON_MAJOR:
        value = getattr(traj, name)
        if value is not None:
            changes[name] = np.ascontiguousarray(value[idx])
    return replace(traj, **changes, meta=dict(traj.meta))


def with_mask(traj: Trajectories, mask: np.ndarray) -> Trajectories:
    """Same seasons with a different sample mask (D, N).

    Recorded (possibly noisy) values are kept where they exist; newly unmasked days take
    the noise-free truth. Masked-out days hold 0, as in ``StfmEnv.run_episode``.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != traj.obs_mask.shape:
        raise ValueError(f"Mask shape {mask.shape} != {traj.obs_mask.shape}")
    values = np.where(traj.obs_mask[..., None], traj.obs_values, traj.truth())
    values = np.where(mask[..., None], values, 0.0).astype(np.float32)
    return replace(traj, obs_mask=mask, obs_values=values, meta=dict(traj.meta))
