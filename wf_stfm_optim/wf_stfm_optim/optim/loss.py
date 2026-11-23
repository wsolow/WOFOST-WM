"""Masked, range-normalized squared error between STFM predictions and sampled outputs."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

import wf_gym

_RANGES = None


def state_ranges() -> dict:
    global _RANGES
    if _RANGES is None:
        with open(Path(wf_gym.__file__).parent / "config" / "state_ranges.yaml") as f:
            _RANGES = yaml.safe_load(f)
    return _RANGES


def output_scale(output_vars, device) -> torch.Tensor:
    """(Vout,) range of each output variable, used to normalize errors."""
    ranges = state_ranges()
    missing = [v for v in output_vars if v not in ranges]
    if missing:
        raise KeyError(f"No state range for {missing} in wf_gym/config/state_ranges.yaml")
    return torch.tensor([float(ranges[v][1]) - float(ranges[v][0]) for v in output_vars], device=device)


def masked_mse(preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-candidate loss.

    preds (P, D, N, V), targets (D, N, V), mask (D, N) bool, scale (V,). Returns (P,);
    non-finite losses (diverged candidates) become +inf, and an empty mask gives zeros.
    """
    count = mask.sum()
    if count == 0:
        return torch.zeros(preds.shape[0], device=preds.device)
    err = ((preds - targets.unsqueeze(0)) / scale) ** 2  # (P, D, N, V)
    err = torch.where(mask[None, :, :, None], err, torch.zeros_like(err))
    loss = err.sum(dim=(1, 2, 3)) / (count * preds.shape[-1])
    return torch.where(torch.isfinite(loss), loss, torch.full_like(loss, float("inf")))
