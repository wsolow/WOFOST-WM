"""Hand-written season-level budget policies (baselines for the learned policy).

A policy maps the env's state before season k to budgets n (E,). Names:

* ``never``: no samples (the stale STFM forever).
* ``fixed<N>``: N samples every season.
* ``once<N>``: N samples in season 0, none after.
* ``decay<N>``: N, N/2, N/4, ... (rounded down to a budget choice).
* ``rhat<T>x<N>``: N samples when R-hat > T (profit units), else 0 (needs ``features.rhat``).
* ``greedy`` / ``greedy<C>``: myopic value of information with a privileged look-ahead.
  Before each season it simulates the season once per candidate budget (from an env
  snapshot: same years, seeds and data), refits, and picks per field
  argmax_n  -c n_taken + gamma Phi(theta_hat'_n) - Phi(theta_hat). Phi uses theta*, so
  this is an oracle baseline (an upper reference for one-step lookahead), not deployable.
  Cost c: the env's per-field cost, or C. Costs (1 + #candidates) seasons per season.

Budgets are clipped to ``season.budget_choices`` and to the eval budget by the runner.
"""

from __future__ import annotations

import re

import numpy as np


class BudgetPolicy:
    name = "base"

    def __call__(self, env) -> np.ndarray:
        raise NotImplementedError


class Never(BudgetPolicy):
    name = "never"

    def __call__(self, env):
        return np.zeros(env.E, dtype=np.int64)


class Fixed(BudgetPolicy):
    def __init__(self, n: int):
        self.n, self.name = int(n), f"fixed{n}"

    def __call__(self, env):
        return np.full(env.E, self.n, dtype=np.int64)


class Once(BudgetPolicy):
    def __init__(self, n: int):
        self.n, self.name = int(n), f"once{n}"

    def __call__(self, env):
        return np.full(env.E, self.n if env.k == 0 else 0, dtype=np.int64)


class Decay(BudgetPolicy):
    def __init__(self, n: int):
        self.n, self.name = int(n), f"decay{n}"

    def __call__(self, env):
        return np.full(env.E, self.n // (2**env.k), dtype=np.int64)


class RhatThreshold(BudgetPolicy):
    def __init__(self, tau: float, n: int):
        self.tau, self.n, self.name = float(tau), int(n), f"rhat{tau:g}x{n}"

    def __call__(self, env):
        if env.rhat is None:
            raise ValueError(f"{self.name} needs features.rhat=true")
        return np.where(env.rhat_value > self.tau, self.n, 0).astype(np.int64)


class GreedyVOI(BudgetPolicy):
    """Privileged one-step look-ahead: per field, the candidate budget maximizing
    -c n + w (gamma Phi' - Phi), w = w_online x (seasons left after this one) + w_terminal: the
    regret improvement counts in every later online season and in the tail."""

    def __init__(self, cost: float | None = None, candidates=(0, 2, 5, 10, 20)):
        self.cost, self.candidates = cost, tuple(int(c) for c in candidates)
        self.name = "greedy" if cost is None else f"greedy{cost:g}"
        self.expected_phi = None  # (E,) look-ahead Phi of the chosen budget (checked by the runner)
        self.last_gains = None  # (n_candidates, E)

    def __call__(self, env):
        import torch

        cands = [c for c in self.candidates if c in set(env.choices.tolist())]
        if not cands:
            raise ValueError(f"No greedy candidates {self.candidates} among budget choices {env.choices.tolist()}")
        cost = env.costs if self.cost is None else np.full(env.E, self.cost)
        # A better estimate pays in every later online season (objective with online regret) plus the tail
        weight = (
            getattr(env, "w_online", 0.0) * (env.K - env.k - 1) + getattr(env, "w_terminal", 1.0)
            if hasattr(env, "K")
            else 1.0
        )
        left = getattr(env, "eval_budget_left", None)
        snap = env.snapshot()
        gains, phis = [], []
        env.auto_reset = False
        try:
            for n in cands:
                actions = torch.full((env.E, 1), int(np.searchsorted(env.choices, n)))
                _, _, _, extras = env.step(actions)
                s = extras["season"]
                phi = np.asarray(s["phi_after"])
                gain = -cost * np.asarray(s["samples"]) + weight * (env.gamma * phi - np.asarray(s["phi_before"]))
                if left is not None:
                    gain = np.where(n <= left, gain, -np.inf)
                gains.append(gain)
                phis.append(phi)
                env.restore(snap)
        finally:
            env.auto_reset = True
        gains, phis = np.stack(gains), np.stack(phis)
        best = gains.argmax(axis=0)  # ties -> the smaller budget (candidates ascending)
        self.last_gains = gains
        self.expected_phi = phis[best, np.arange(env.E)]
        return np.asarray(cands)[best].astype(np.int64)


BASELINES = [
    "never",
    "fixed<N>",
    "once<N>",
    "decay<N>",
    "rhat<T>x<N>",
    "greedy[<C>]",
    "learned:<run_dir>[:<ckpt>][:sample]",
]


def build_policy(name: str, device: str = "cpu") -> BudgetPolicy:
    if name.startswith("learned:"):
        from wf_stfm_rl.eval.learned import LearnedPolicy

        return LearnedPolicy(name, device)
    if name == "never":
        return Never()
    for prefix, cls in (("fixed", Fixed), ("once", Once), ("decay", Decay)):
        m = re.fullmatch(prefix + r"(\d+)", name)
        if m:
            return cls(int(m.group(1)))
    m = re.fullmatch(r"greedy([0-9.]*)", name)
    if m:
        return GreedyVOI(float(m.group(1)) if m.group(1) else None)
    m = re.fullmatch(r"rhat([0-9.eE+-]+)x(\d+)", name)
    if m:
        return RhatThreshold(float(m.group(1)), int(m.group(2)))
    raise ValueError(f"Unknown budget policy {name!r}; choose from {BASELINES}")
