"""M0 check: a different field per env in one batched env reproduces one env per field.

    python -m rl.hybrid.check_fields [--log_dir <lag0 stfm run>] [--device cpu] [--years 1995 2015]

Builds one env with E = (held-out fields + the trained default field + ``--num_prior``
prior draws), writes field i into env i with ``apply_fields``, and runs every env on the
same year. Each field is then run alone in a fresh ``load_env`` whose MParams carry that
field, which is how ``run_stfm_optim`` builds a shifted domain. Both runs sample the
control policy as the evals do, but through ``SeededControlPolicy`` (one generator per
env, same seed for a field in both runs), so the comparison is exact. Greedy actions are
not used: for these agents they are mostly no-ops and every field scores the same. Checks:

1. read-back: the true model holds exactly the field values written;
2. the policy's STFM still holds the trained FParams;
3. every recorded true-model variable and the per-step profit match the reference run;
4. the fields matter: their profits are not all the same.

Run on CPU (``--device cpu``, the default) with CUDA still visible: the weather cache
holds CUDA tensors and cannot be loaded by a CPU-only process.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from wf_gym.util import load_env
from wf_stfm_optim.data import collect_episode

from rl.hybrid.common import DEFAULT_LOG_DIR, build_stack, load_frozen_policy
from wf_stfm_rl import load_config
from wf_stfm_rl.control import SeededControlPolicy
from wf_stfm_rl.fields import FieldBatch, apply_fields, read_fields


def run(env, policy, seeds, years, crop_vars, weather_vars, max_steps):
    return collect_episode(env, SeededControlPolicy(policy, seeds), years, crop_vars, weather_vars, max_steps)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--checkpoint")
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--years", type=int, nargs="+", default=[2015])
    p.add_argument("--num_prior", type=int, default=2, help="Prior draws added to the held-out and default fields")
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--min_profit_spread", type=float, default=50.0, help="Check 4: max - min profit over fields")
    p.add_argument("--out", help="Optional JSON report path")
    args, overrides = p.parse_known_args()
    return args, overrides


def main() -> int:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    rng = np.random.default_rng(cfg.field.seed)

    # Fields: held-out, the trained default, prior draws
    E = len(cfg.field.heldout_crop_dirs) + 1 + args.num_prior
    stack = build_stack(args.log_dir, cfg, E, args.device, args.checkpoint)
    base = stack.env.unwrapped
    prior, keys = stack.prior, stack.soil_keys
    default = FieldBatch({k: np.asarray([v]) for k, v in prior.base.items()}, ["default"])
    fields = FieldBatch.concat([stack.heldout, default, prior.sample(args.num_prior, rng, prefix="prior")])
    print(f"[INFO][M0] {E} fields: {fields.labels}; varied {prior.labels}")
    print(f"[INFO][M0] in prior box: {dict(zip(fields.labels, prior.contains(fields).tolist()))}")
    report = {"fields": fields.labels, "checks": {}}
    ok = True

    # 1. read-back
    apply_fields(base, fields)
    back = read_fields(base, keys)
    readback = {k: float(np.max(np.abs(back[k] - fields.values[k]))) for k in keys}
    bad = {k: v for k, v in readback.items() if v > 1e-6}
    report["checks"]["readback_max_abs"] = readback
    print(
        f"[{'OK' if not bad else 'FAIL'}][M0] read-back max |diff| {max(readback.values()):.2e}"
        + (f" bad {bad}" if bad else "")
    )
    ok &= not bad

    # 2. the policy's STFM is untouched
    fmodel = base.forecast_models[cfg.loop.forecast_name]
    stfm_diff = {}
    for k in keys:
        v = getattr(fmodel.params, k) if k in fmodel.params.trait_names() else None
        if v is None:
            continue
        got = (
            torch.stack([v.x_list, v.y_list], -1).reshape(E, -1)
            if hasattr(v, "x_list")
            else torch.as_tensor(v).expand(E)
        )
        stfm_diff[k] = float(np.max(np.abs(got.cpu().numpy() - np.asarray(stack.base_params[k]))))
    bad = {k: v for k, v in stfm_diff.items() if v > 1e-6}
    report["checks"]["stfm_unchanged_max_abs"] = stfm_diff
    print(
        f"[{'OK' if not bad else 'FAIL'}][M0] policy STFM keeps trained FParams" + (f"; changed {bad}" if bad else "")
    )
    ok &= not bad

    # 3. batched fields vs one env per field
    max_steps = cfg.loop.max_steps
    report["years"] = {}
    for year in args.years:
        seeds = [1000 * year + i for i in range(E)]
        batched = run(stack.env, stack.policy, seeds, [year] * E, stack.crop_vars, stack.weather_vars, max_steps)
        year_rep = {}
        for i, (label, fdict) in enumerate(zip(fields.labels, fields.as_dicts())):
            env1, cfg1 = load_env(
                args.log_dir, 1, OmegaConf.create({"EnvConfig": {"device": args.device}, "MParams": fdict})
            )
            pol1, _ = load_frozen_policy(env1, cfg1, Path(args.log_dir), stack.checkpoint, args.device)
            ref = run(env1, pol1, [seeds[i]], [year], stack.crop_vars, stack.weather_vars, max_steps)
            same_len = ref["crop"].shape[0] == batched["crop"].shape[0]
            crop_diff = float(np.max(np.abs(ref["crop"][:, 0] - batched["crop"][:, i]))) if same_len else float("inf")
            p_ref, p_bat = ref["profits"][:, 0].sum(), batched["profits"][:, i].sum()
            act_same = same_len and bool(np.array_equal(ref["actions_chosen"][:, 0], batched["actions_chosen"][:, i]))
            passed = same_len and crop_diff <= args.atol and abs(p_ref - p_bat) <= args.atol * max(1.0, abs(p_ref))
            passed = bool(passed)
            ok &= passed
            year_rep[label] = {
                "profit_batched": float(p_bat),
                "profit_reference": float(p_ref),
                "crop_max_abs": crop_diff,
                "same_actions": act_same,
                "passed": passed,
            }
            print(
                f"[{'OK' if passed else 'FAIL'}][M0] {year} {label:12s} profit batched {p_bat:9.2f} ref {p_ref:9.2f}  "
                f"max|crop diff| {crop_diff:.2e}  same actions {act_same}",
                flush=True,
            )
            del env1, pol1
        profits = [r["profit_batched"] for r in year_rep.values()]
        spread = max(profits) - min(profits)
        matter = bool(spread >= args.min_profit_spread)
        ok &= matter
        year_rep["_profit_spread"] = float(spread)
        print(f"[{'OK' if matter else 'FAIL'}][M0] {year} profit spread over fields {spread:.2f}", flush=True)
        report["years"][str(year)] = year_rep

    report["passed"] = bool(ok)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"[{'OK' if ok else 'FAIL'}][M0] {'all checks passed' if ok else 'some checks failed'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
