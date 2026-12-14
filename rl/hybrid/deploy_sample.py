"""Deployment mode: farm fields season after season in calendar order with a sampling policy.

Fields: the held-out nitro_mod1/2/3 (misspecified: scored against their dense-data reference
fit) plus ``--prior_fields`` prior draws with a test seed (exact theta*). Each field is
farmed in consecutive years (default 2011-2025, ``season.year_order =
chronological`` with K = all of them), the STFM refit after every season, exactly as a
deployed system would run. Only deployable information drives the decisions; the true
field is used for reporting (parameter error; with ``--regret``, regret on held-out
years, which needs years outside the online ones: K shrinks by ``reward.phi_years``).

Season policies: any ``rl.hybrid.eval_sample`` policy (never, fixed<N>, once<N>,
decay<N>, learned:<season run>, ...). ``--allocator learned:<day run>``: the within-season
decisions come from a day-level run instead of the configured score + allocator. A learned
policy keeps its training horizon for the progress features (``season.feature_horizon``),
so the 15 deployment seasons read as "the training horizon or more left".
``--drift S``: the field drifts between seasons (``season.drift_std``); combine with
``season.data_window=W`` to refit on recent seasons only.

Outputs in ``--out``: results.jsonl, summary.json, deploy.png (cumulative online profit
minus sampling cost by year, per field).

  PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.deploy_sample --policies never fixed2 fixed5 [overrides]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rl.hybrid.common import DEFAULT_LOG_DIR, build_stack  # noqa: E402
from wf_stfm_rl import load_config  # noqa: E402
from wf_stfm_rl.env.day_env import DayVecEnv  # noqa: E402
from wf_stfm_rl.env.season_env import SeasonVecEnv  # noqa: E402
from wf_stfm_rl.eval import build_policy, run_policy  # noqa: E402
from wf_stfm_rl.eval.learned import LearnedPolicy, feature_overrides  # noqa: E402
from wf_stfm_rl.eval.runner import run_day_policy, summarize  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--policies", nargs="+", default=["never", "fixed2", "fixed5"])
    p.add_argument("--allocator", default=None, help="learned:<day-level run dir>: learned within-season decisions")
    p.add_argument("--regret", action="store_true", help="also report regret (oracle seasons on held-out years)")
    p.add_argument("--drift", type=float, default=0.0, help="season.drift_std")
    p.add_argument("--cost", type=float, default=50.0, help="per-sample cost ($/ha) for net profit and policy inputs")
    p.add_argument("--prior_fields", type=int, default=3, help="prior test fields added to the held-out ones")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default=None)
    args, overrides = p.parse_known_args()
    overrides += [v for v in args.policies if "=" in v]
    args.policies = [v for v in args.policies if "=" not in v]
    return args, overrides


def main() -> None:
    args, overrides = parse_args()
    probe = load_config(args.config, overrides)
    lo, hi = probe.loop.eval_years
    n_years = int(hi) - int(lo) + 1
    potential = "regret" if args.regret else "param_error"
    M = int(probe.reward.phi_years) if args.regret else 0
    base = [
        f"season.train_years=[{lo},{hi}]",
        f"season.seed={args.seed}",
        "season.year_order=chronological",
        f"season.K={n_years - M}",
        f"reward.potential={potential}",
        f"season.drift_std={args.drift}",
        "features.rhat=false",
    ]
    learned = [p.split(":")[1] for p in args.policies if p.startswith("learned:")]
    if args.allocator:
        learned.append(args.allocator.split(":")[1])
    for run in learned:  # observations must match training (K is kept: deployment runs longer than training)
        base += [o for o in feature_overrides(run) if not o.startswith("season.K=")]
    cfg = load_config(args.config, base + overrides)
    out = Path(args.out or f"_stfm_rl_runs/deploy_sample/{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    probe_stack = build_stack(
        args.log_dir, load_config(args.config, overrides + ["season.num_fields=1"]), 1, args.device
    )
    from wf_stfm_rl.fields import FieldBatch

    prior_fields = probe_stack.prior.sample(args.prior_fields, np.random.default_rng([args.seed, 99]), prefix="test")
    fields = FieldBatch.concat([probe_stack.heldout] + ([prior_fields] if args.prior_fields else []))
    del probe_stack
    E = len(fields)
    cfg.season.num_fields = E
    stack = build_stack(args.log_dir, cfg, E, args.device)
    costs = np.full(E, args.cost)
    if args.allocator:
        env = DayVecEnv(stack, cfg, gamma=1.0, fields=fields, costs=costs)
        day_policy = LearnedPolicy(args.allocator, args.device)
    else:
        env = SeasonVecEnv(stack, cfg, gamma=1.0, fields=fields, costs=costs)
    K = int(cfg.season.K)
    print(
        f"[INFO][DEPLOY] {E} fields {list(fields.labels)}, {K} consecutive seasons from {lo}, potential {potential}, "
        f"drift {args.drift}, window {cfg.season.data_window}, allocator {args.allocator or cfg.sampler.allocator}",
        flush=True,
    )
    (out / "config.json").write_text(json.dumps({"args": vars(args), "overrides": base + overrides}, indent=1))

    results = {}
    with open(out / "results.jsonl", "w") as f:
        for pol in args.policies:
            policy = build_policy(pol, args.device)
            if args.allocator:
                r = run_day_policy(env, policy, day_policy, fields, 0, costs, "refit").to_dict()
            else:
                r = run_policy(env, policy, fields, 0, costs, None, "refit").to_dict()
            years = (env.outer if args.allocator else env).online_years[0].tolist()
            r["years"] = years
            results[r["policy"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            s = summarize([r])
            print(
                f"[INFO][DEPLOY] {r['policy']:>12s}: samples/season {s['samples_per_season']:5.1f}  profit/season "
                f"{s['online_profit_per_season']:8.1f}  online regret/season {s['online_regret_per_season']:8.1f}  net@{args.cost:g} {s['net_per_season'].get(f'{args.cost:g}', float('nan')):8.1f}  "
                f"param err (last) {s['param_error_by_season'][-1]:.3f}  ({r['seconds']:.0f}s)",
                flush=True,
            )

    summary = {name: summarize([r], costs=(0.0, args.cost)) for name, r in results.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    ncol = min(E, 3)
    nrow = -(-E // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False, constrained_layout=True)
    for ax in axes.flat[E:]:
        ax.set_visible(False)
    for j in range(E):
        ax = axes.flat[j]
        for i, (name, r) in enumerate(results.items()):
            profit = np.asarray(r["online_profit"])[:, j]
            samples = np.asarray(r["samples"])[:, j]
            ax.plot(
                r["years"],
                np.cumsum(profit - args.cost * samples),
                "-o",
                ms=4,
                lw=2,
                color=COLORS[i % len(COLORS)],
                label=name,
            )
        ax.set_title(fields.labels[j], fontsize=10)
        ax.set_xlabel("Year")
        ax.grid(True, color="#e5e5e5")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for r in range(nrow):
        axes[r, 0].set_ylabel(f"Cumulative profit - {args.cost:g} x samples ($/ha)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Deployment: consecutive seasons per test field", fontsize=11)
    fig.savefig(out / "deploy.png", dpi=150)
    print(f"[INFO][DEPLOY] wrote {out}")


if __name__ == "__main__":
    main()
