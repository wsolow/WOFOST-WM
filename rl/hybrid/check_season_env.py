"""M1 check: the season-level env with fixed-budget policies.

    python -m rl.hybrid.check_season_env [--device cpu] [--budgets 0 5 10 20 10 5] [key=value ...]

Runs ``season.K`` seasons of SeasonVecEnv on fixed fields (held-out + default + prior
draws), each field with a fixed per-season budget (the fixed-schedule baselines), and
checks:

1. samples taken never exceed the budget; the budget-0 field keeps the trained params;
2. the discounted rewards telescope: sum_k gamma^k r_k * scale =
   -sum_k gamma^k (c n_k + w_on rho_k) + H (gamma^K Phi_K - Phi_0), per field
   (``reward.objective``; rho_k the online regret);
3. after K seasons dones = 1 and the env starts a new meta-episode;
4. a second env built from the same config replays the meta-episode bit for bit
   (common random numbers);
5. with theta_hat = theta* (``belief.estimate=oracle``) the online regret is exactly 0: the
   oracle's season replays the online season (same year, control seeds and STFM).

The held-out fields are misspecified: their theta* is a reference fit (on
``field.reference_years`` seasons here, to keep the check short).

Prints the per-season table (budget, samples, parameter error, Phi, R-hat, reward).
Exits non-zero if a check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rl.hybrid.common import DEFAULT_LOG_DIR, build_extra_stfm_env, build_stack
from wf_stfm_rl import load_config
from wf_stfm_rl.env.season_env import SeasonVecEnv
from wf_stfm_rl.fields import FieldBatch

SHORT = [
    "season.num_fields=6",
    "season.K=3",
    "reward.phi_years=2",
    "features.rhat_members=4",
    "belief.num_particles=8",
    "sampler.num_particles=8",
    "features.rhat=true",
    "field.reference_years=3",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 5, 10, 20, 10, 5])
    p.add_argument("--cost", type=float, default=50.0)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--out", help="Optional JSON report path")
    args, overrides = p.parse_known_args()
    return args, SHORT + overrides


def run_episode(env: SeasonVecEnv, actions: torch.Tensor):
    seasons, rewards, dones = [], [], []
    for _ in range(env.K):
        obs, r, d, extras = env.step(actions)
        seasons.append(extras["season"])
        rewards.append(r.cpu().numpy())
        dones.append(d.cpu().numpy())
    return seasons, np.stack(rewards), np.stack(dones), extras, obs


def main() -> int:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    E = int(cfg.season.num_fields)
    if len(args.budgets) != E:
        raise SystemExit(f"--budgets needs {E} values")
    choices = list(cfg.season.budget_choices)
    missing = [b for b in args.budgets if b not in choices]
    if missing:
        raise SystemExit(f"Budgets {missing} not in season.budget_choices {choices}")
    actions = torch.tensor([[choices.index(b)] for b in args.budgets])

    stack = build_stack(args.log_dir, cfg, E, args.device)
    rhat_env = (
        build_extra_stfm_env(stack, args.log_dir, E * int(cfg.features.rhat_members), args.device)
        if cfg.features.rhat
        else None
    )
    prior = stack.prior
    rng = np.random.default_rng(cfg.field.seed)
    default = FieldBatch({k: np.asarray([v]) for k, v in prior.base.items()}, ["default"])
    n_prior = E - len(stack.heldout) - 1
    fields = FieldBatch.concat(
        [stack.heldout, default] + ([prior.sample(n_prior, rng, prefix="prior")] if n_prior > 0 else [])
    )
    costs = np.full(E, args.cost)

    ok = True
    report = {"labels": fields.labels, "budgets": args.budgets}
    runs = []
    for rep in range(2):
        t0 = time.time()
        env = SeasonVecEnv(stack, cfg, args.gamma, rhat_env, fields=fields, costs=costs)
        phi0 = env.pot["phi"].copy()
        episode = env.episode
        seasons, rewards, dones, extras, obs = run_episode(env, actions)
        runs.append({"seasons": seasons, "rewards": rewards, "theta": extras["episode_end"]["theta_hat"]})
        print(f"[INFO][M1] run {rep}: {env.K} seasons in {time.time() - t0:.0f}s", flush=True)
        if rep == 0:
            print(
                f"\n{'season':>6s} {'field':12s} {'budget':>6s} {'taken':>5s} {'p_err':>7s} {'phi':>9s} {'rhat':>8s} {'profit':>8s} {'reward':>8s}"
            )
            for s in seasons:
                for e in range(E):
                    print(
                        f"{s['k']:6d} {s['labels'][e]:12s} {s['budget'][e]:6d} {s['samples'][e]:5d} "
                        f"{s['param_error_after'][e]:7.4f} {s['phi_after'][e]:9.1f} {s['rhat'][e]:8.1f} "
                        f"{s['online_profit'][e]:8.1f} {s['reward'][e]:8.3f}"
                    )
            for s in seasons:
                print(f"[TIME][M1] season {s['k']}: " + "  ".join(f"{k} {v:.1f}s" for k, v in s["seconds"].items()))
            print()
            # 1. budgets
            taken = np.array([s["samples"] for s in seasons])
            budget = np.array([s["budget"] for s in seasons])
            c1 = bool((taken <= budget).all())
            zero = [e for e in range(E) if args.budgets[e] == 0]
            c1b = all(np.array_equal(runs[0]["theta"][e], env.theta0) for e in zero)
            print(
                f"[{'OK' if c1 and c1b else 'FAIL'}][M1] samples <= budget; budget-0 fields keep the trained params "
                f"(taken/budget {taken.sum()}/{budget.sum()})"
            )
            ok &= c1 and c1b
            # 2. telescoping
            K, scale, g = env.K, float(cfg.reward.scale), args.gamma
            disc = g ** np.arange(K)[:, None]
            lhs = (disc * rewards).sum(0) * scale
            phi_K = np.array(seasons[-1]["phi_after"])
            rho = np.array([s["online_regret"] for s in seasons])
            rhs = -(disc * (costs * taken + env.w_online * rho)).sum(0) + env.w_terminal * (g**K * phi_K - phi0)
            c2 = bool(np.allclose(lhs, rhs, rtol=1e-4, atol=1e-2))
            print(f"[{'OK' if c2 else 'FAIL'}][M1] rewards telescope (max |diff| {np.max(np.abs(lhs - rhs)):.2e})")
            ok &= c2
            # 3. auto-reset
            c3 = bool((dones[-1] == 1).all() and (dones[:-1] == 0).all() and env.k == 0 and env.episode == episode + 1)
            print(f"[{'OK' if c3 else 'FAIL'}][M1] dones at season K and a new meta-episode started")
            ok &= c3
            report["seasons"] = seasons
    # 4. determinism
    same_r = np.array_equal(runs[0]["rewards"], runs[1]["rewards"])
    same_t = np.array_equal(runs[0]["theta"], runs[1]["theta"])
    c4 = bool(same_r and same_t)
    print(
        f"[{'OK' if c4 else 'FAIL'}][M1] second env replays the meta-episode bit for bit (rewards {same_r}, theta {same_t})"
    )
    ok &= c4
    # 5. oracle replay
    from omegaconf import OmegaConf

    env = SeasonVecEnv(
        stack,
        OmegaConf.merge(cfg, {"belief": {"estimate": "oracle"}}),
        args.gamma,
        rhat_env,
        fields=fields,
        costs=costs,
    )
    _, _, _, extras = env.step(actions)
    rho = np.abs(np.asarray(extras["season"]["online_regret"]))
    c5 = bool(rho.max() == 0.0)
    print(f"[{'OK' if c5 else 'FAIL'}][M1] oracle estimate: online regret 0 (max |rho| {rho.max():.3g})")
    ok &= c5
    report["passed"] = bool(ok)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"[{'OK' if ok else 'FAIL'}][M1] {'all checks passed' if ok else 'some checks failed'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
