"""Screen the field prior: does recalibrating the STFM rescue the control policy?

    python -m rl.hybrid.screen_prior [--num_fields 30] [--years 2011 2014 2017 2020 2023] [--device cpu]

One batched env holds ``--num_fields`` prior draws plus the held-out fields and the
trained default field (``apply_fields``). Every field is run on every year twice, with
the same per-env action seeds (``SeededControlPolicy``):

* stale: the policy's STFM keeps the trained FParams (no recalibration);
* true: the STFM holds the field's own parameters (perfect recalibration, the oracle).

``gain = true - stale`` is the most recalibration can recover for that field. A last
season runs the ``sampler`` config (default: budget-paced ``policy_divergence``) with
particles around the stale parameters, to check that the timing score is informative on
the real agent (not constant, not zero).

Writes ``<out>/screen.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from wf_stfm_optim import build_optimizer
from wf_stfm_optim.data.data_generator import rollout
from wf_stfm_optim.samplers.base import Sampler, Score

from rl.hybrid.common import DEFAULT_LOG_DIR, build_stack
from wf_stfm_rl import load_config
from wf_stfm_rl.control import SeededControlPolicy
from wf_stfm_rl.fields import FieldBatch, apply_fields
from wf_stfm_rl.samplers import build_allocator, build_score


class RecordingScore(Score):
    """Wraps a score and keeps every day's values, (D, E)."""

    def __init__(self, inner: Score):
        self.inner = inner
        self.needs_particles = inner.needs_particles
        self.values = []

    def reset(self, season):
        self.values = []
        self.inner.reset(season)

    def __call__(self, day):
        v = self.inner(day)
        self.values.append(v.detach().cpu().numpy())
        return v

    def observe(self, day, mask, values):
        self.inner.observe(day, mask, values)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--checkpoint")
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num_fields", type=int, default=30)
    p.add_argument("--years", type=int, nargs="+", default=[2011, 2014, 2017, 2020, 2023])
    p.add_argument("--score_year", type=int, default=2015)
    p.add_argument("--budget", type=int, default=5, help="Samples in the score-check season")
    p.add_argument("--out", default="_stfm_rl_runs/screen_prior")
    args, overrides = p.parse_known_args()
    return args, overrides


def run_profit(env, policy, seeds, years, max_steps) -> np.ndarray:
    profits, _ = rollout(env, SeededControlPolicy(policy, seeds), years, None, max_steps)
    return profits.sum(axis=0)  # (E,)


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    rng = np.random.default_rng(cfg.field.seed)
    E = args.num_fields + len(cfg.field.heldout_crop_dirs) + 1
    stack = build_stack(args.log_dir, cfg, E, args.device, args.checkpoint)
    prior, space, base = stack.prior, stack.space, stack.env.unwrapped
    default = FieldBatch({k: np.asarray([v]) for k, v in prior.base.items()}, ["default"])
    fields = FieldBatch.concat([prior.sample(args.num_fields, rng, prefix="prior"), stack.heldout, default])
    apply_fields(base, fields)

    theta0 = space.encode(stack.base_params)
    U_true = np.stack([space.encode(d) for d in fields.as_dicts()])
    outside = [fields.labels[i] for i in np.flatnonzero(((U_true < -1e-9) | (U_true > 1 + 1e-9)).any(axis=1))]
    if outside:
        print(f"[WARN][SCREEN] true params outside the refit bounds for {outside}; clipped")
    U_true = np.clip(U_true, 0.0, 1.0)
    fmodel = base.forecast_models[cfg.loop.forecast_name]
    max_steps = cfg.loop.max_steps

    stale, true = np.zeros((len(args.years), E)), np.zeros((len(args.years), E))
    for j, year in enumerate(args.years):
        seeds = [1000 * year + i for i in range(E)]
        t0 = time.time()
        stack.stfm_env.set_stfm_params(theta0)
        stale[j] = run_profit(stack.env, stack.policy, seeds, [year] * E, max_steps)
        space.apply(fmodel, U_true, repeat=1)
        fmodel.reset()
        true[j] = run_profit(stack.env, stack.policy, seeds, [year] * E, max_steps)
        print(
            f"[INFO][SCREEN] {year}: stale {stale[j].mean():8.1f}  true {true[j].mean():8.1f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )

    s, t = stale.mean(0), true.mean(0)
    ref = t[-1]  # default field with its own (= trained) params
    print(f"\n{'field':12s} {'stale':>9s} {'true':>9s} {'gain':>9s}  " + "  ".join(prior.labels))
    coords = prior.coords_of(fields)
    for i, label in enumerate(fields.labels):
        print(f"{label:12s} {s[i]:9.1f} {t[i]:9.1f} {t[i] - s[i]:9.1f}  " + "  ".join(f"{c:.3g}" for c in coords[i]))
    P = slice(0, args.num_fields)
    gain = t[P] - s[P]
    summary = {
        "default_true_profit": float(ref),
        "prior_stale_mean": float(s[P].mean()),
        "prior_true_mean": float(t[P].mean()),
        "prior_gain_mean": float(gain.mean()),
        "prior_gain_median": float(np.median(gain)),
        "frac_gain_gt_500": float((gain > 500).mean()),
        "frac_true_lt_half_default": float((t[P] < 0.5 * ref).mean()),
        "frac_stale_lt_half_default": float((s[P] < 0.5 * ref).mean()),
    }
    print("\n[SUMMARY] " + "  ".join(f"{k} {v:.3f}" for k, v in summary.items()))

    # Timing-score check: one season, stale params, particles around them
    stack.stfm_env.set_stfm_params(theta0)
    optimizer = build_optimizer(space.dim, cfg.optim)
    optimizer.initialize(theta0)
    particles = optimizer.particles(cfg.sampler.num_particles)
    score = RecordingScore(build_score(cfg.sampler))
    sampler = Sampler(score, build_allocator(cfg.sampler), args.budget)
    policy = SeededControlPolicy(stack.policy, [7 + i for i in range(E)])
    t0 = time.time()
    traj = stack.stfm_env.run_episode(policy, [args.score_year] * E, sampler, particles)
    vals = np.stack(score.values)  # (D, E)
    score_rep = {
        "score": cfg.sampler.score,
        "seconds": time.time() - t0,
        "mean": float(vals.mean()),
        "max": float(vals.max()),
        "frac_days_gt_1e-3": float((vals > 1e-3).mean()),
        "per_field_std_mean": float(vals.std(axis=0).mean()),
        "samples_per_field": traj.obs_mask.sum(axis=0).tolist(),
        "sample_days_first5": [np.flatnonzero(traj.obs_mask[:, e]).tolist() for e in range(min(5, E))],
    }
    print(f"[SCORE] {json.dumps(score_rep)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "log_dir": args.log_dir,
        "checkpoint": stack.checkpoint,
        "years": args.years,
        "labels": fields.labels,
        "coord_labels": prior.labels,
        "coords": coords.tolist(),
        "stale": stale.tolist(),
        "true": true.tolist(),
        "summary": summary,
        "score_check": score_rep,
        "true_outside_bounds": outside,
    }
    (out / "screen.json").write_text(json.dumps(report, indent=2))
    print(f"[INFO][SCREEN] wrote {out / 'screen.json'}")


if __name__ == "__main__":
    main()
