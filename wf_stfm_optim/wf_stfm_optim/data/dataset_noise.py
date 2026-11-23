"""Observation noise applied to sampled STFM outputs before they enter the dataset.

Noise uses its own generator so it never shifts the global RNG stream (the policy's
action sampling and the planned allocator's replay rely on that stream).
"""

from __future__ import annotations

import torch


class ObservationNoise:
    def __call__(self, values: torch.Tensor, output_vars: list[str]) -> torch.Tensor:
        """values (E, Vout) true outputs -> observed outputs."""
        raise NotImplementedError


class NoNoise(ObservationNoise):
    def __call__(self, values, output_vars):
        return values


class GaussianNoise(ObservationNoise):
    """Additive N(0, std[var]) noise in raw units."""

    def __init__(self, std: dict[str, float], seed: int = 0):
        self.std = {k: float(v) for k, v in std.items()}
        self.seed = seed
        self._gen = {}

    def __call__(self, values, output_vars):
        gen = self._gen.get(values.device)
        if gen is None:
            gen = self._gen[values.device] = torch.Generator(device=values.device).manual_seed(self.seed)
        missing = [v for v in output_vars if v not in self.std]
        if missing:
            raise KeyError(f"No noise std for {missing}")
        std = torch.tensor([self.std[v] for v in output_vars], device=values.device)
        return values + std * torch.randn(values.shape, generator=gen, device=values.device)


def build_noise(cfg) -> ObservationNoise:
    if cfg.name == "none":
        return NoNoise()
    if cfg.name == "gaussian":
        return GaussianNoise(dict(cfg.std), seed=cfg.seed)
    raise ValueError(f"Unknown noise {cfg.name!r}")
