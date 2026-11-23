"""Allocators: turn daily scores (E,) into sample decisions under a per-env budget.

``Sampler`` masks out envs with no budget left, so allocators only decide where to spend.
Randomness uses a private generator so the global RNG stream (policy sampling, the
planned allocator's replayed pass) is not shifted.
"""

from __future__ import annotations

import math

import torch

from wf_stfm_optim.samplers.base import Allocator


class ThresholdAllocator(Allocator):
    """Sample when score > tau (until the budget runs out)."""

    def __init__(self, tau: float = 0.5):
        self.tau = tau

    def decide(self, day, score, budget_left, days_left):
        return score > self.tau


class BudgetPacedAllocator(Allocator):
    """Sample when today's score is in the top ``budget_left / days_left`` fraction of this
    season's scores so far (a running-quantile secretary rule). No samples during the
    first ``warmup`` days, while the score history is too short to rank against.
    """

    def __init__(self, warmup: int = 7):
        self.warmup = warmup

    def reset(self, season, budget):
        super().reset(season, budget)
        self.history = []

    def decide(self, day, score, budget_left, days_left):
        self.history.append(score)
        if day < self.warmup:
            return torch.zeros_like(score, dtype=torch.bool)
        hist = torch.stack(self.history)  # (t, E)
        frac = (budget_left.float() / days_left).clamp(0.0, 1.0)  # (E,)
        q = torch.stack([torch.quantile(hist[:, e], 1.0 - frac[e]) for e in range(score.shape[0])])
        return (score >= q) & (score > 0)


class PlannedAllocator(Allocator):
    """Pick the ``budget`` highest-scoring days per env (at least ``min_gap`` days apart) from
    a whole-season score trace computed before the real run.

    The trace comes from a planning pass of the same season, which uses the true model's
    future inputs: this allocator is non-causal (oracle) and is logged as such.
    """

    needs_plan = True

    def __init__(self, min_gap: int = 1):
        self.min_gap = min_gap

    def reset(self, season, budget):
        super().reset(season, budget)
        self.planned = None

    def plan(self, scores: torch.Tensor) -> None:
        D, E = scores.shape
        planned = torch.zeros((D, E), dtype=torch.bool, device=scores.device)
        for e in range(E):
            chosen = []
            for d in torch.argsort(scores[:, e], descending=True).tolist():
                if len(chosen) >= self.budget or scores[d, e] <= 0:
                    break
                if all(abs(d - c) >= self.min_gap for c in chosen):
                    chosen.append(d)
            planned[chosen, e] = True
        self.planned = planned

    def decide(self, day, score, budget_left, days_left):
        if self.planned is None:
            raise RuntimeError("PlannedAllocator.plan() was not called before the season")
        if day >= self.planned.shape[0]:
            return torch.zeros_like(score, dtype=torch.bool)
        return self.planned[day]


class RandomAllocator(Allocator):
    """Sample with probability ``budget_left / days_left`` each day (spends the budget uniformly in expectation)."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._gen = None

    def decide(self, day, score, budget_left, days_left):
        if self._gen is None or self._gen.device != score.device:
            self._gen = torch.Generator(device=score.device).manual_seed(self.seed)
        p = (budget_left.float() / days_left).clamp(0.0, 1.0)
        return torch.rand(p.shape, generator=self._gen, device=score.device) < p


class FixedAllocator(Allocator):
    """Sample every ``ceil(D / budget)`` days, starting halfway into the first interval."""

    def reset(self, season, budget):
        super().reset(season, budget)
        self.interval = math.ceil(season.num_days / budget) if budget > 0 else season.num_days + 1

    def decide(self, day, score, budget_left, days_left):
        hit = day % self.interval == self.interval // 2
        return torch.full_like(score, hit, dtype=torch.bool)


class AllAllocator(Allocator):
    """Sample every day the budget allows (``FullSampler`` uses budget = season length)."""

    def decide(self, day, score, budget_left, days_left):
        return torch.ones_like(score, dtype=torch.bool)
