"""Sampler = score + allocator, with a per-season, per-env budget.

Every day of a season (``BaseEnv.day_callback``, after the true model and the env's
STFM have integrated) the sampler sees a causal ``DayContext``: drivers, executed
action, the true model's STFM *inputs*, but not the outputs it may sample. The score
rates how useful a sample would be today, (E,); the allocator turns scores into
decisions under the remaining budget. A sample measures every STFM output variable.

Particles (scores a-c) are fixed for the season; ``observe`` is the hook for
within-season updates and does nothing by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class SeasonContext:
    base_env: object  # wf_gym BaseEnv
    policy: object
    num_envs: int
    num_days: int
    simulator: object  # StfmSimulator
    output_vars: list[str]
    input_vars: list[str]
    forecast_name: str = "forecasting"
    particles: tuple[np.ndarray, np.ndarray] | None = None  # (thetas (P, d), weights (P,))
    extra: dict = field(default_factory=dict)


@dataclass
class DayContext:
    day: int  # day index within the season
    day_in_step: int
    dates: np.ndarray  # (E,) datetime64
    drv: object  # weather drivers for the day, (E,) tensors
    inputs: torch.Tensor  # (E, Vin) what the env fed the STFM that day (true model inputs by default)
    applied: torch.Tensor | None  # (E, 4) executed amounts on step-start days, else None
    base_env: object
    features: torch.Tensor | None = None  # (E, F) parametric input-model features (option D), else None
    prev_features: torch.Tensor | None = None  # (E, F) the features of the day before


class Score:
    """Rates each env's day, (E,). Called once per day, in order, so it may keep state."""

    needs_particles = False

    def reset(self, season: SeasonContext) -> None:
        self.season = season

    def __call__(self, day: DayContext) -> torch.Tensor:
        raise NotImplementedError

    def observe(self, day: DayContext, mask: torch.Tensor, values: torch.Tensor) -> None:
        """Hook: a sample was taken (mask (E,), values (E, Vout)). No-op: no within-season updates."""
        return


class Allocator:
    """Turns scores into sample decisions under the remaining budget."""

    needs_plan = False

    def reset(self, season: SeasonContext, budget: int) -> None:
        self.season = season
        self.budget = budget

    def decide(self, day: int, score: torch.Tensor, budget_left: torch.Tensor, days_left: int) -> torch.Tensor:
        raise NotImplementedError

    def plan(self, scores: torch.Tensor) -> None:
        """Planned allocators: scores (D, E) for the whole season, before the real run."""
        raise NotImplementedError


class Sampler:
    def __init__(self, score: Score, allocator: Allocator, budget: int):
        self.score = score
        self.allocator = allocator
        self.budget = int(budget)

    @property
    def needs_particles(self) -> bool:
        return self.score.needs_particles

    @property
    def needs_plan(self) -> bool:
        return self.allocator.needs_plan

    def reset(self, season: SeasonContext) -> None:
        self.season = season
        self.budget_left = torch.full((season.num_envs,), self.budget, device=season.base_env.device)
        self.score.reset(season)
        self.allocator.reset(season, self.budget)

    def score_only(self, day: DayContext) -> torch.Tensor:
        """Planning pass: advance the score without sampling."""
        return self.score(day)

    def plan(self, scores: torch.Tensor) -> None:
        self.allocator.plan(scores)

    def decide(self, day: DayContext) -> torch.Tensor:
        """(E,) bool: sample today. Spends budget."""
        score = self.score(day)
        days_left = max(self.season.num_days - day.day, 1)
        has_budget = self.budget_left > 0
        mask = self.allocator.decide(day.day, score, self.budget_left, days_left).to(torch.bool) & has_budget
        self.budget_left = self.budget_left - mask.to(self.budget_left.dtype)
        return mask

    def observe(self, day: DayContext, mask: torch.Tensor, values: torch.Tensor) -> None:
        self.score.observe(day, mask, values)
