"""Evaluate season-level sampling (budget) policies on held-out and prior test fields.

Fields: the held-out named fields (``field.heldout_crop_dirs``: nitro_mod, nitro_mod2,
nitro_mod3) plus ``--prior_fields`` draws from the field prior with a test seed. Seasons
come from ``loop.eval_years`` (2011-2025). Every (policy, estimator) run replays the same
meta-episodes (common random numbers: same online years, control seeds, potential years).

Outputs in ``--out``:
  results.jsonl   one line per (policy, estimator, episode), per field and season
  summary.json    means over episodes and fields, per field group (all / heldout / prior)
  pareto_<group>.png, estimators_<group>.png

Policies: see ``wf_stfm_rl.eval.baselines`` (never, fixed<N>, once<N>, decay<N>,
rhat<T>x<N>, greedy[<C>]). Estimators (theta_hat): refit (default: Adam, optim config),
refit_light (Adam, 10 iterations x 4 starts), posterior_mean, oracle (theta*: upper
bound, run with ``never`` only). ``--compare`` policies are run with every estimator; the
rest with ``refit`` only. ``--budget``: cap on each field's samples over the K seasons.
R-hat is computed only when an ``rhat`` policy is requested.

  PYTHONPATH=.:wf_stfm_rl python -m rl.hybrid.eval_sample --device cpu [config overrides]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from rl.hybrid.common import DEFAULT_LOG_DIR, build_extra_stfm_env, build_stack
from wf_stfm_rl import load_config
from wf_stfm_rl.env.season_env import SeasonVecEnv
from wf_stfm_rl.eval import build_policy, configure_estimator, run_policy
from wf_stfm_rl.eval.learned import feature_overrides
from wf_stfm_rl.eval.plots import estimator_curves, pareto
from wf_stfm_rl.eval.runner import summarize
from wf_stfm_rl.fields import FieldBatch

DEFAULT_POLICIES = ["never", "fixed1", "fixed2", "fixed5", "fixed10", "fixed20", "once10", "once20", "decay20"]
DEFAULT_COMPARE: list[str] = []  # M3 settled the estimator; pass policies to rerun the comparison


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    p.add_argument("--compare", nargs="*", default=DEFAULT_COMPARE, help="policies run with every estimator")
    p.add_argument("--estimators", nargs="+", default=["refit", "refit_light", "posterior_mean", "oracle"])
    p.add_argument("--prior_fields", type=int, default=13)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--budget", type=int, default=None, help="max samples per field over the K seasons")
    p.add_argument(
        "--cost", type=float, default=50.0, help="per-sample cost shown to policies (net value uses several)"
    )
    p.add_argument("--seed", type=int, default=12345, help="eval seed (fields and meta-episodes)")
    p.add_argument("--out", default=None)
    args, overrides = p.parse_known_args()
    # nargs="+" options swallow trailing dotlist overrides ("--policies fixed5 season.K=2")
    for name in ("policies", "compare", "estimators"):
        vals = getattr(args, name)
        overrides += [v for v in vals if "=" in v]
        setattr(args, name, [v for v in vals if "=" not in v])
    return args, overrides


def main() -> None:
    args, overrides = parse_args()
    lo, hi = load_config(args.config, overrides).loop.eval_years
    rhat = any(p.startswith("rhat") for p in args.policies)  # R-hat costs E x members extra fields per season
    base = [f"season.train_years=[{lo},{hi}]", f"season.seed={args.seed}", f"features.rhat={str(rhat).lower()}"]
    learned = [p for p in args.policies if p.startswith("learned:")]
    if learned:  # the observations must match training (features, K, budget choices, scales)
        feats = {tuple(feature_overrides(p.split(":")[1])) for p in learned}
        if len(feats) > 1:
            raise ValueError("Learned policies trained with different feature configs: evaluate them separately")
        base += list(feats.pop())
        print(f"[INFO][EVAL] learned policies: eval config takes {base[3:]}", flush=True)
    cfg = load_config(args.config, base + overrides)
    out = Path(args.out or f"_stfm_rl_runs/eval_sample/{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    # Probe stack for the held-out fields, then the real one with E envs
    probe = build_stack(args.log_dir, load_config(args.config, overrides + ["season.num_fields=1"]), 1, args.device)
    heldout = probe.heldout
    prior_fields = probe.prior.sample(args.prior_fields, np.random.default_rng([args.seed, 99]), prefix="test")
    fields = FieldBatch.concat([heldout, prior_fields])
    E = len(fields)
    groups = {"all": None, "heldout": list(range(len(heldout))), "prior": list(range(len(heldout), E))}
    del probe
    cfg.season.num_fields = E
    stack = build_stack(args.log_dir, cfg, E, args.device)
    rhat_env = (
        build_extra_stfm_env(stack, args.log_dir, E * int(cfg.features.rhat_members), args.device)
        if cfg.features.rhat
        else None
    )
    env = SeasonVecEnv(stack, cfg, gamma=1.0, rhat_stfm_env=rhat_env, fields=fields, costs=np.full(E, args.cost))
    (out / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "overrides": overrides,
                "fields": list(fields.labels),
                "cfg": json.loads(json.dumps(dict(__import__("omegaconf").OmegaConf.to_container(cfg)), default=str)),
            },
            indent=1,
        )
    )

    runs = []
    for pol in args.policies:
        ests = ["refit"] if pol not in args.compare else [e for e in args.estimators if e != "oracle"]
        ests = [e for e in ests if e in args.estimators]
        if pol == "never":
            ests = ["refit"] + (
                ["oracle"] if "oracle" in args.estimators else []
            )  # every estimator agrees without data
        runs += [(pol, e) for e in ests]
    print(
        f"[INFO][EVAL] {E} fields ({len(heldout)} held out), K={env.K}, years {lo}-{hi}, {len(runs)} runs x {args.episodes} episodes -> {out}",
        flush=True,
    )

    results: dict[str, list[dict]] = {}
    with open(out / "results.jsonl", "w") as f:
        for pol, est in runs:
            configure_estimator(env, est, cfg.optim)
            for ep in range(args.episodes):
                t0 = time.time()
                r = run_policy(
                    env, build_policy(pol, args.device), fields, ep, np.full(E, args.cost), args.budget, est
                ).to_dict()
                results.setdefault(f"{pol}|{est}", []).append(r)
                if r["lookahead_max_diff"] is not None:
                    print(
                        f"[INFO][EVAL] {pol}: look-ahead vs realized Phi max |diff| {r['lookahead_max_diff']:.3g}",
                        flush=True,
                    )
                f.write(json.dumps(r) + "\n")
                f.flush()
                s = summarize([r])
                print(
                    f"[INFO][EVAL] {pol:>8s} {est:>14s} ep {ep}: samples/season {s['samples_per_season']:5.1f}  "
                    f"profit/season {s['online_profit_per_season']:8.1f}  final regret {s['final_regret']:8.1f}  "
                    f"param err {s['param_error_by_season'][-1]:.3f}  ({time.time() - t0:.0f}s: "
                    + " ".join(f"{k} {v:.0f}" for k, v in r["phase_seconds"].items())
                    + ")",
                    flush=True,
                )

    summary = {}
    for key, rs in results.items():
        pol, est = key.rsplit("|", 1)
        summary[key] = {"policy": pol, "estimator": est}
        for g, idx in groups.items():
            summary[key][g] = summarize(rs, idx)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(
        f"\n{'policy':>8s} {'estimator':>14s} "
        + "".join(f"{g + ' profit':>15s}{g + ' regret':>15s}" for g in groups)
        + f"{'samples':>9s}"
    )
    for key, s in summary.items():
        print(
            f"{s['policy']:>8s} {s['estimator']:>14s} "
            + "".join(f"{s[g]['online_profit_per_season']:15.1f}{s[g]['final_regret']:15.1f}" for g in groups)
            + f"{s['all']['samples_per_season']:9.1f}"
        )
    compare = [p for p in args.compare if p in args.policies]
    for g in groups:
        pareto(summary, out / f"pareto_{g}.png", g, f" ({args.episodes} episode(s), K={env.K})")
        if compare:
            estimator_curves(summary, compare, out / f"estimators_{g}.png", g)
    print(f"[INFO][EVAL] wrote {out}")


if __name__ == "__main__":
    main()
