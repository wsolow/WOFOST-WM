"""Trajectory storage for STFM fitting.

A ``Trajectories`` holds one batch of seasons in the ``rl/data/gen_data.py`` layout
(D days, N parallel seasons) plus which days had their STFM outputs sampled.
``StfmDataset`` concatenates batches along the season axis so one batched replay
covers all data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Trajectories:
    crop: np.ndarray  # (D, N, Vc) true-model variables after each day
    crop_vars: list[str]
    weather: np.ndarray  # (D, N, Vw)
    weather_vars: list[str]
    actions_applied: np.ndarray  # (D, N, 4) executed N, P, K, W amounts (zeros mid-step)
    step_start: np.ndarray  # (D,) days where the env called apply_action
    dates: np.ndarray  # (D, N) ISO date strings
    years: np.ndarray  # (N,)
    obs_mask: np.ndarray  # (D, N) bool, outputs sampled that day
    obs_values: np.ndarray  # (D, N, Vout) sampled (possibly noisy) outputs; only valid where obs_mask
    output_vars: list[str]
    init_crop: np.ndarray | None = None  # (N, Vc)
    profits: np.ndarray | None = None  # (S, N) per-step profit (BaseEnv._get_profit)
    rewards: np.ndarray | None = None  # (S, N) legacy: training reward, only in files saved before profit
    actions_chosen: np.ndarray | None = None  # (S, N, 4)
    # What the STFM was fed (the env's input provider), (D, N, Vin) in input_vars order. None = the true
    # inputs in ``crop`` (files recorded before providers, or by gen_data).
    stfm_inputs: np.ndarray | None = None
    stfm_features: np.ndarray | None = None  # (D, N, F) parametric input-model features (option D)
    meta: dict = field(default_factory=dict)

    @property
    def num_days(self) -> int:
        return self.crop.shape[0]

    @property
    def num_seasons(self) -> int:
        return self.crop.shape[1]

    def crop_values(self, names: list[str]) -> np.ndarray:
        missing = [n for n in names if n not in self.crop_vars]
        if missing:
            raise KeyError(f"Variables {missing} were not recorded (have {self.crop_vars})")
        return self.crop[:, :, [self.crop_vars.index(n) for n in names]]

    def fed_inputs(self, input_vars: list[str]) -> np.ndarray:
        """The inputs the STFM was stepped with, (D, N, Vin): ``stfm_inputs`` if recorded, else the true ones."""
        if self.stfm_inputs is not None:
            return self.stfm_inputs
        return self.crop_values(input_vars)

    def truth(self) -> np.ndarray:
        """True (noise-free) STFM outputs, (D, N, Vout)."""
        return self.crop_values(self.output_vars)

    @classmethod
    def from_arrays(cls, arrays: dict, crop_vars, weather_vars, years, output_vars, meta=None) -> Trajectories:
        """Build from a ``gen_data``-style dict (one episode, no leading episode axis)."""
        crop_vars, output_vars = list(crop_vars), list(output_vars)
        crop = np.asarray(arrays["crop"], dtype=np.float32)
        D, N, _ = crop.shape
        missing = [v for v in output_vars if v not in crop_vars]
        if missing:
            raise KeyError(f"Output variables {missing} not in recorded crop variables {crop_vars}")
        truth = crop[:, :, [crop_vars.index(v) for v in output_vars]]
        mask = arrays.get("obs_mask")
        mask = np.ones((D, N), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if mask.ndim == 3:  # per-variable masks are not supported; a sample measures all outputs
            mask = mask.any(axis=-1)
        values = arrays.get("obs_values")
        values = truth.copy() if values is None else np.asarray(values, dtype=np.float32)
        step_start = np.asarray(arrays["step_start"], dtype=bool)
        if step_start.ndim == 2:
            step_start = step_start[:, 0]
        return cls(
            crop=crop,
            crop_vars=crop_vars,
            weather=np.asarray(arrays["weather"], dtype=np.float32),
            weather_vars=list(weather_vars),
            actions_applied=np.asarray(arrays["actions_applied"], dtype=np.float32),
            step_start=step_start,
            dates=np.asarray(arrays["dates"]),
            years=np.asarray(years),
            obs_mask=mask,
            obs_values=values,
            output_vars=output_vars,
            init_crop=arrays.get("init_crop"),
            profits=arrays.get("profits"),
            rewards=arrays.get("rewards"),
            actions_chosen=arrays.get("actions_chosen"),
            stfm_inputs=(
                None if arrays.get("stfm_inputs") is None else np.asarray(arrays["stfm_inputs"], dtype=np.float32)
            ),
            stfm_features=(
                None if arrays.get("stfm_features") is None else np.asarray(arrays["stfm_features"], dtype=np.float32)
            ),
            meta=dict(meta or {}),
        )


class StfmDataset:
    """All trajectories collected so far, for one STFM (fixed input/output variables)."""

    def __init__(self, input_vars: list[str], output_vars: list[str]):
        self.input_vars = list(input_vars)
        self.output_vars = list(output_vars)
        self.trajs: list[Trajectories] = []
        self._stacked = None

    def __len__(self) -> int:
        return len(self.trajs)

    @property
    def num_seasons(self) -> int:
        return sum(t.num_seasons for t in self.trajs)

    @property
    def num_observed(self) -> int:
        return int(sum(t.obs_mask.sum() for t in self.trajs))

    @property
    def years(self) -> set[int]:
        return {int(y) for t in self.trajs for y in t.years}

    def add(self, traj: Trajectories) -> None:
        if traj.output_vars != self.output_vars:
            raise ValueError(f"Output variables {traj.output_vars} != dataset {self.output_vars}")
        traj.crop_values(self.input_vars)  # all STFM inputs must be recorded
        D, N = traj.num_days, traj.num_seasons
        if traj.stfm_inputs is not None and traj.stfm_inputs.shape != (D, N, len(self.input_vars)):
            raise ValueError(
                f"stfm_inputs {traj.stfm_inputs.shape} != (days, seasons, inputs) {(D, N, len(self.input_vars))}"
            )
        if traj.stfm_features is not None and traj.stfm_features.shape[:2] != (D, N):
            raise ValueError(f"stfm_features {traj.stfm_features.shape} do not match (days, seasons) {(D, N)}")
        if self.trajs:
            ref = self.trajs[0]
            if traj.num_days != ref.num_days or not np.array_equal(traj.step_start, ref.step_start):
                raise ValueError("All trajectories must share the season length and action schedule")
            if traj.weather_vars != ref.weather_vars:
                raise ValueError("All trajectories must record the same weather variables")
        self.trajs.append(traj)
        self._stacked = None

    @classmethod
    def from_npz(cls, paths, input_vars, output_vars) -> StfmDataset:
        ds = cls(input_vars, output_vars)
        for path in [paths] if isinstance(paths, str) else paths:
            for traj in load_npz(path, output_vars):
                ds.add(traj)
        return ds

    def stacked(self, device) -> dict:
        """All seasons concatenated along N as tensors on ``device``."""
        if not self.trajs:
            raise ValueError("Empty dataset")
        if self._stacked is None or self._stacked["device"] != str(device):
            cat = lambda xs: np.concatenate(xs, axis=1)
            T = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
            ref = self.trajs[0]
            self._stacked = {
                "device": str(device),
                "inputs": T(cat([t.fed_inputs(self.input_vars) for t in self.trajs])),
                "weather": T(cat([t.weather for t in self.trajs])),
                "weather_vars": ref.weather_vars,
                "actions": T(cat([t.actions_applied for t in self.trajs])),
                "step_start": ref.step_start,
                "dates": cat([t.dates for t in self.trajs]).astype("datetime64[D]"),
                "targets": T(cat([t.obs_values for t in self.trajs])),
                "truth": T(cat([t.truth() for t in self.trajs])),
                "mask": torch.as_tensor(cat([t.obs_mask for t in self.trajs]), device=device),
            }
            if any(t.stfm_features is not None for t in self.trajs):
                if not all(t.stfm_features is not None for t in self.trajs):
                    raise ValueError("Some trajectories lack the input model's features (stfm_features)")
                self._stacked["features"] = T(cat([t.stfm_features for t in self.trajs]))
        return self._stacked

    def save(self, path: str) -> None:
        """Save all trajectories into one ``.npz`` (seasons concatenated along N).

        Only the STFM input and output variables are kept in ``crop`` (batches may have
        recorded different extra variables).
        """
        ref = self.trajs[0]
        crop_vars = list(dict.fromkeys(self.input_vars + self.output_vars))
        cat = lambda name: np.concatenate([getattr(t, name) for t in self.trajs], axis=1)
        np.savez_compressed(
            path,
            crop=np.concatenate([t.crop_values(crop_vars) for t in self.trajs], axis=1),
            crop_vars=np.array(crop_vars),
            weather=cat("weather"),
            weather_vars=np.array(ref.weather_vars),
            actions_applied=cat("actions_applied"),
            step_start=ref.step_start,
            dates=cat("dates"),
            years=np.concatenate([t.years for t in self.trajs]),
            obs_mask=cat("obs_mask"),
            obs_values=cat("obs_values"),
            output_vars=np.array(self.output_vars),
            meta=np.array(json.dumps({"num_batches": len(self.trajs)})),
            **self._provider_arrays(),
        )

    def _provider_arrays(self) -> dict:
        """``stfm_inputs`` (always: true inputs where none were recorded) and ``stfm_features`` (if all have them)."""
        out = {"stfm_inputs": np.concatenate([t.fed_inputs(self.input_vars) for t in self.trajs], axis=1)}
        if all(t.stfm_features is not None for t in self.trajs):
            out["stfm_features"] = np.concatenate([t.stfm_features for t in self.trajs], axis=1)
        return out


def load_npz(path: str, output_vars) -> list[Trajectories]:
    """Read a ``gen_data`` (or ``StfmDataset.save``) file; one Trajectories per episode."""
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    crop_vars = [str(v) for v in d["crop_vars"]]
    weather_vars = [str(v) for v in d["weather_vars"]]
    keys = [
        k
        for k in (
            "crop",
            "weather",
            "actions_applied",
            "dates",
            "step_start",
            "init_crop",
            "profits",
            "rewards",
            "actions_chosen",
            "obs_mask",
            "obs_values",
            "stfm_inputs",
            "stfm_features",
        )
        if k in d.files
    ]
    arrays = {k: d[k] for k in keys}
    episodic = arrays["crop"].ndim == 4  # gen_data --num_episodes > 1 adds a leading episode axis
    episodes = [{k: v[i] for k, v in arrays.items()} for i in range(arrays["crop"].shape[0])] if episodic else [arrays]
    return [
        Trajectories.from_arrays(ep, crop_vars, weather_vars, d["years"], output_vars, meta=meta | {"source": path})
        for ep in episodes
    ]
