"""Sampler with a per-env budget chosen each season (the budget policy's action n_k)."""

from __future__ import annotations

import numpy as np
import torch
from wf_stfm_optim.samplers.allocators import FixedAllocator, PlannedAllocator
from wf_stfm_optim.samplers.base import Allocator, Sampler, Score, SeasonContext


class BudgetSampler(Sampler):
    """``wf_stfm_optim`` Sampler whose budget is set per env before each season.

    Allocators that only use ``budget_left`` (budget_paced, random, threshold, all) work
    with different budgets per env. ``fixed`` and ``planned`` read one scalar budget, so
    they need equal budgets.
    """

    def __init__(self, score: Score, allocator: Allocator):
        super().__init__(score, allocator, 0)
        self.budgets = None

    def set_budgets(self, budgets) -> None:
        """(E,) non-negative ints, used from the next ``reset`` (season start)."""
        b = np.asarray(budgets, dtype=np.int64)
        if (b < 0).any():
            raise ValueError("Budgets must be non-negative")
        if isinstance(self.allocator, (FixedAllocator, PlannedAllocator)) and len(set(b.tolist())) > 1:
            raise ValueError(f"{type(self.allocator).__name__} needs the same budget for every env")
        self.budgets = b

    def reset(self, season: SeasonContext) -> None:
        if self.budgets is None or len(self.budgets) != season.num_envs:
            raise RuntimeError("Call set_budgets with one budget per env before the season")
        self.season = season
        self.budget = int(self.budgets.max())
        self.budget_left = torch.as_tensor(self.budgets, device=season.base_env.device)
        self.score.reset(season)
        self.allocator.reset(season, self.budget)
