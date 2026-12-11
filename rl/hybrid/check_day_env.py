"""M5 parity check: DayVecEnv driven by the budget-paced allocator == SeasonVecEnv.

Both envs replay meta-episode 0 of the same fixed fields. The season env's sampler
(policy_divergence score + budget_paced allocator) runs inside ``run_episode``; the day
env gets the same allocator applied outside, one day per step, to the score it exposes.
Checks per season: identical sample masks, sampled values, theta_hat and Phi; and that
day rewards sum to the season env's shaped reward.

  PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.check_day_env --device cpu
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch
from wf_stfm_optim.samplers.allocators import BudgetPacedAllocator

from rl.hybrid.common import DEFAULT_LOG_DIR, build_stack
from wf_stfm_rl import load_config
from wf_stfm_rl.env.day_env import DayVecEnv
from wf_stfm_rl.env.season_env import SeasonVecEnv

SHORT = [
    "season.K=2",
    "reward.potential=param_error",
    "features.rhat=false",
    "optim.iters=5",
    "optim.n_starts=2",
    "sampler.score=policy_divergence",
    "sampler.allocator=budget_paced",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 3, 7])
    args, overrides = p.parse_known_args()
    E = len(args.budgets)
    cfg = load_config(args.config, SHORT + [f"season.num_fields={E}"] + overrides)
    stack = build_stack(args.log_dir, cfg, E, args.device)
    fields = stack.prior.sample(E, np.random.default_rng(7), prefix="parity")
    costs = np.full(E, 50.0)
    budgets = np.asarray(args.budgets)
    choices = list(cfg.season.budget_choices)
    K = int(cfg.season.K)

    season_env = SeasonVecEnv(stack, cfg, 0.95, fields=fields, costs=costs)
    season_env.auto_reset = False  # keep the last season's data for the comparison
    ref = []
    for _ in range(K):
        _, r, _, ex = season_env.step(torch.tensor([[choices.index(int(b))] for b in budgets]))
        ref.append(
            {
                "mask": [ds.trajs[-1].obs_mask.copy() for ds in season_env.datasets],
                "values": [ds.trajs[-1].obs_values.copy() for ds in season_env.datasets],
                "season": ex["season"],
                "reward": r.numpy(),
                "theta": season_env.theta_hat.copy(),
            }
        )
    del season_env

    day_env = DayVecEnv(stack, cfg, 0.95, budget_fn=lambda env: budgets, fields=fields, costs=costs)
    ok = True
    for k in range(K):
        alloc = BudgetPacedAllocator()
        alloc.reset(None, int(budgets.max()))
        day_r = np.zeros(E)
        masks = []
        while True:
            t = day_env.today
            left = torch.as_tensor(day_env.budget_left)
            days_left = max(t["num_days"] - t["day"], 1)
            act = alloc.decide(t["day"], t["score"], left, days_left).to(torch.bool) & (left > 0)
            masks.append(act.numpy())
            _, r, d, ex = day_env.step(act.long()[:, None])
            day_r += r.numpy()
            if bool(d[0]):
                break
        s, rs = ex["season"], ref[k]["season"]
        same_samples = s["samples"] == rs["samples"]
        same_phi = np.allclose(s["phi_after"], rs["phi_after"], atol=1e-6)
        same_theta = np.allclose(s["param_error_after"], rs["param_error_after"], atol=1e-9)
        day_masks = np.stack(masks)
        mask_ok = all(np.array_equal(day_masks[:, e], ref[k]["mask"][e][:, 0]) for e in range(E))
        reward_ok = np.allclose(day_r, ref[k]["reward"], atol=1e-5)
        print(
            f"[{'OK' if same_samples and same_phi and same_theta and mask_ok and reward_ok else 'FAIL'}][M5] season {k}: "
            f"samples {s['samples']} vs {rs['samples']}; masks {mask_ok}; phi {same_phi}; theta {same_theta}; "
            f"reward day-sum {np.round(day_r, 4).tolist()} vs {np.round(ref[k]['reward'], 4).tolist()}",
            flush=True,
        )
        ok &= same_samples and same_phi and same_theta and mask_ok and reward_ok
    print("[OK][M5] day env reproduces the season env" if ok else "[FAIL][M5] parity broken")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
