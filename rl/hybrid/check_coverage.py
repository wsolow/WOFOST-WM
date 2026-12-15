"""M2: which population is calibrated? Coverage of topk, likelihood (obs_std grid) and bootstrap.

    python -m rl.hybrid.check_coverage [--device cpu] [--budgets 2 5 10] [key=value ...]

Runs one meta-episode of SeasonVecEnv (prior fields, ``season.K`` seasons, fixed budgets
cycling over ``--budgets``; cheap settings: param_error potential, no R-hat, random
timing). Before the first season and after each one, every method builds a population
from the same refit state, and the central 50% / 90% intervals of each coordinate are
checked against the true field. Likelihood weights are computed once per stage and
re-weighted for every ``--obs_std`` value.

``obs_std`` is tuned on the even fields; every method is then compared on the odd fields
by calibration error |cov50 - 0.5| + |cov90 - 0.9|, averaged over all stages, the prior
included (ties: narrower 90% intervals). ``prior_std`` x ``obs_std`` is tuned for the
likelihood population, ``bootstrap_iters`` for the bootstrap. Writes ``<out>/coverage.json`` and prints the winner.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from rl.hybrid.common import DEFAULT_LOG_DIR, build_stack
from wf_stfm_rl import load_config
from wf_stfm_rl.belief.calibration import calibration_error, interval_coverage
from wf_stfm_rl.belief.population import (
    BootstrapBuilder,
    IncrementalLikelihoodBuilder,
    LikelihoodBuilder,
    systematic_resample,
    weighted_quantiles,
)
from wf_stfm_rl.data import select_seasons
from wf_stfm_rl.env.batched_refit import replay_fields, stack_fields
from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.optim.loss import output_scale
from wf_stfm_rl.env.season_env import SeasonVecEnv

CHEAP = [
    "reward.potential=param_error",
    "features.rhat=false",
    "sampler.score=none",
    "sampler.allocator=random",
    "belief.method=topk",
]
LEVELS = (0.5, 0.9)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    p.add_argument("--config", default="_config/_stfm_rl_config/default.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--budgets", type=int, nargs="+", default=[2, 5, 10])
    p.add_argument("--seasons", type=int, default=5)
    p.add_argument("--obs_std", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    p.add_argument("--prior_std", type=float, nargs="+", default=[0.15, 0.25, 0.4, 0.6, 1.0])
    p.add_argument("--bootstrap_iters", type=int, nargs="+", default=[5, 20])
    p.add_argument(
        "--incremental",
        action="store_true",
        help="score the incremental likelihood (pool carried across seasons) instead of the full rebuild",
    )
    p.add_argument("--out", default="_stfm_rl_runs/coverage")
    args, overrides = p.parse_known_args()
    return args, CHEAP + overrides


def summarize(cov: dict, idx: np.ndarray) -> dict:
    """Mean coverage over fields ``idx`` and the coordinates whose truth is inside the box; mean width."""
    valid = cov["valid"][idx]
    return {
        "cov50": float(cov[0.5]["covered"][idx][valid].mean()),
        "cov90": float(cov[0.9]["covered"][idx][valid].mean()),
        "width90": float(cov[0.9]["width"][idx].mean()),
    }


def predictive(sim, datasets, season: int, pops: dict, scale) -> dict:
    """Out-of-sample forecast calibration on season ``season`` (not used by the populations).

    pops: name -> (thetas (P, E, d), weights (P, E)). Each member replays the season's
    true inputs; daily NAVAIL bands (central 50% / 90%) are checked against the truth.
    Returns name -> {"cov50", "cov90", "width90"} (width in units of the output range).
    """
    E = len(datasets)
    one = []
    for ds in datasets:
        d1 = StfmDataset(sim.input_vars, sim.output_vars)
        d1.add(select_seasons(ds.trajs[season], 0))
        one.append(d1)
    data = stack_fields(one, sim.device)
    D = data["truth"].shape[0]
    truth = data["truth"].reshape(D, E, -1).permute(1, 0, 2).cpu().numpy()  # (E, D, V)
    out = {}
    for name, (th, w) in pops.items():
        P = th.shape[0]
        U = th.transpose(1, 0, 2).reshape(E * P, -1)  # rows e * P + p
        with torch.no_grad():
            preds = replay_fields(sim, data, U, P)[:, :, :, 0].cpu().numpy()  # (E, P, D, V)
        vals = preds.transpose(1, 0, 2, 3).reshape(P, E, -1)  # (P, E, D*V)
        lo50, hi50, lo90, hi90 = weighted_quantiles(vals, w, [0.25, 0.75, 0.05, 0.95])
        t = truth.reshape(E, -1)
        sc = float(scale.mean())
        out[name] = {
            "cov50": float(((t >= lo50 - 1e-9) & (t <= hi50 + 1e-9)).mean()),
            "cov90": float(((t >= lo90 - 1e-9) & (t <= hi90 + 1e-9)).mean()),
            "width90": float(((hi90 - lo90) / sc).mean()),
        }
    return out


def main() -> None:
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides + [f"season.K={args.seasons + 1}"])  # one spare: no auto-reset
    E = int(cfg.season.num_fields)
    stack = build_stack(args.log_dir, cfg, E, args.device)
    env = SeasonVecEnv(stack, cfg, gamma=0.99)
    choices = list(cfg.season.budget_choices)
    budgets = [args.budgets[e % len(args.budgets)] for e in range(E)]
    actions = torch.tensor([[choices.index(b)] for b in budgets])
    lik_cls = IncrementalLikelihoodBuilder if args.incremental else LikelihoodBuilder
    lik = lik_cls(cfg.belief, stack.sim, env.theta0, cfg.belief.get("max_models") or cfg.optim.max_models)
    boots = {
        n: BootstrapBuilder(OmegaConf.merge(cfg.belief, {"bootstrap_iters": n}), cfg.optim, stack.sim, env.theta0)
        for n in args.bootstrap_iters
    }
    theta_true = env.theta_true.copy()
    tune, test = np.arange(0, E, 2), np.arange(1, E, 2)
    labels = stack.space.labels

    scale = output_scale(stack.sim.output_vars, stack.sim.device)
    pred_obs = list(args.obs_std)
    stages = []  # per stage: method -> coverage dict over all fields
    timings = {"topk": [], "likelihood": [], "bootstrap": []}
    for stage in range(args.seasons + 1):
        rng = np.random.default_rng([int(cfg.season.seed), stage, 11])
        res = {}
        t0 = time.time()
        th, w = env.refit.particles(int(cfg.belief.num_particles), cfg.belief.temperature)
        res["topk"] = interval_coverage(th, w, theta_true, LEVELS)
        timings["topk"].append(time.time() - t0)
        t0 = time.time()
        cands = lik.candidates(env.datasets, env.theta_hat, rng)
        pops = {"topk": (th, w)}
        for p in args.prior_std:
            for s in args.obs_std:
                wl = lik.weights(cands, s, prior_std=p)
                key = f"likelihood@prior{p:g},obs{s:g}"
                res[key] = interval_coverage(cands.U, wl, theta_true, LEVELS)
                res[key]["ess"] = lik.ess(wl)
                if p == 0.4 and s in pred_obs:
                    idx = np.stack([systematic_resample(wl[:, e], 64, rng) for e in range(E)], axis=1)  # (64, E)
                    pops[key] = (np.take_along_axis(cands.U, idx[..., None], axis=0), np.full((64, E), 1 / 64))
        timings["likelihood"].append(time.time() - t0)
        t0 = time.time()
        for n, boot in boots.items():
            pop = boot.build(env.refit, env.datasets, env.theta_hat, rng)
            res[f"bootstrap@iters{n}"] = interval_coverage(pop.thetas, pop.weights, theta_true, LEVELS)
            pops[f"bootstrap@iters{n}"] = pop.as_tuple()
        timings["bootstrap"].append(time.time() - t0)
        n_obs = np.array([ds.num_observed for ds in env.datasets]) if stage else np.zeros(E)
        stages.append({"res": res, "n_obs": n_obs, "param_error": env.pot["param_error"].copy()})
        print(
            f"[INFO][COV] stage {stage}: mean samples/field {n_obs.mean():.1f}, param error {env.pot['param_error'].mean():.4f}",
            flush=True,
        )
        if stage < args.seasons:
            env.step(actions)
            stages[-1]["pred"] = predictive(
                stack.sim, env.datasets, stage, pops, scale
            )  # season `stage`: out of sample

    methods = list(stages[0]["res"])
    data_stages = range(0, args.seasons + 1)  # the prior (stage 0) counts too: R-hat uses it in season 0

    def err(method, idx):
        return float(
            np.mean(
                [
                    calibration_error(**{k: summarize(stages[s]["res"][method], idx)[k] for k in ("cov50", "cov90")})
                    for s in data_stages
                ]
            )
        )

    lik_methods = [m for m in methods if m.startswith("likelihood@")]
    boot_methods = [m for m in methods if m.startswith("bootstrap@")]
    best_lik = min(lik_methods, key=lambda m: err(m, tune))
    best_boot = min(boot_methods, key=lambda m: err(m, tune))
    print(f"\n[TUNE] likelihood on even fields (calibration error; rows prior_std, columns obs_std):")
    print(f"{'':>10s}" + "".join(f"{s:>8g}" for s in args.obs_std))
    for p in args.prior_std:
        print(f"{p:>10g}" + "".join(f"{err(f'likelihood@prior{p:g},obs{s:g}', tune):8.3f}" for s in args.obs_std))
    print(
        f"  -> {best_lik};  bootstrap: "
        + "  ".join(f"{m} {err(m, tune):.3f}" for m in boot_methods)
        + f"  -> {best_boot}"
    )

    candidates = ["topk", best_lik, best_boot]
    print(f"\n{'stage':>5s} {'samples':>7s} " + "".join(f"{m:>34s}" for m in candidates))
    print(f"{'':>5s} {'':>7s} " + "".join(f"{'cov50 / cov90 / width90':>34s}" for _ in candidates))
    for s, st in enumerate(stages):
        cells = []
        for m in candidates:
            r = summarize(st["res"][m], test)
            cells.append(f"{r['cov50']:.2f} / {r['cov90']:.2f} / {r['width90']:.3f}")
        print(f"{s:5d} {st['n_obs'][test].mean():7.1f} " + "".join(f"{c:>34s}" for c in cells))
    ess = stages[-1]["res"][best_lik]["ess"]
    print(
        f"\n[INFO] {best_lik} ESS at the last stage: mean {ess.mean():.1f}, min {ess.min():.1f} (of {cfg.belief.num_candidates} candidates)"
    )

    scores = {
        m: (err(m, test), float(np.mean([summarize(stages[s]["res"][m], test)["width90"] for s in data_stages])))
        for m in candidates
    }
    winner = min(candidates, key=lambda m: scores[m])
    print(
        "\n[TEST] calibration error on odd fields (all stages): "
        + "  ".join(f"{m} {scores[m][0]:.3f}" for m in candidates)
    )
    print(f"[TIME] per stage: " + "  ".join(f"{k} {np.mean(v):.1f}s" for k, v in timings.items()))
    final = stages[-1]["res"]
    print(f"\n{'coord':16s} " + "".join(f"{m:>22s}" for m in candidates) + "   (90% coverage, last stage, all fields)")
    for j, label in enumerate(labels):
        valid = final[candidates[0]]["valid"][:, j]
        if not valid.any():
            print(f"{label:16s} " + "".join(f"{'(truth on bound)':>22s}" for _ in candidates))
            continue
        print(f"{label:16s} " + "".join(f"{final[m][0.9]['covered'][valid, j].mean():22.2f}" for m in candidates))
    excluded = 1 - final[candidates[0]]["valid"].mean()
    print(f"[INFO] {excluded:.1%} of (field, coordinate) truths lie on a bound and are not scored")
    pred_names = list(stages[0]["pred"])
    print(
        f"\n[PREDICTIVE] daily NAVAIL bands on the next (unseen) season, all fields: cov50 / cov90 / width90 (x range)"
    )
    print(f"{'stage':>5s} " + "".join(f"{n.replace('likelihood@prior0.4,', 'lik '):>24s}" for n in pred_names))
    for sidx, st in enumerate(stages[:-1]):
        print(
            f"{sidx:5d} "
            + "".join(
                f"{st['pred'][n]['cov50']:.2f}/{st['pred'][n]['cov90']:.2f}/{st['pred'][n]['width90']:.3f}".rjust(24)
                for n in pred_names
            )
        )
    print(f"\n[RESULT] winner: {winner}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "config": OmegaConf.to_container(cfg.belief),
        "budgets": budgets,
        "labels": labels,
        "winner": winner,
        "best_likelihood": best_lik,
        "test_scores": {m: {"calibration_error": v[0], "width90": v[1]} for m, v in scores.items()},
        "best_bootstrap": best_boot,
        "tune_errors": {m: err(m, tune) for m in lik_methods + boot_methods},
        "timings": {k: float(np.mean(v)) for k, v in timings.items()},
        "stages": [
            {
                "n_obs_mean": float(st["n_obs"].mean()),
                "param_error_mean": float(st["param_error"].mean()),
                "test": {m: summarize(st["res"][m], test) for m in methods},
                "predictive": st.get("pred"),
                "per_coord_cov90": {
                    m: [
                        (
                            float(st["res"][m][0.9]["covered"][st["res"][m]["valid"][:, j], j].mean())
                            if st["res"][m]["valid"][:, j].any()
                            else None
                        )
                        for j in range(len(labels))
                    ]
                    for m in candidates
                },
            }
            for st in stages
        ],
    }
    (out / "coverage.json").write_text(json.dumps(report, indent=2))
    print(f"[INFO][COV] wrote {out / 'coverage.json'}")


if __name__ == "__main__":
    main()
