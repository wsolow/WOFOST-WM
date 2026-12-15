"""Evaluate a frozen policy with many STFM parameter sets and record profit, forecast error and the parameters.

Output (``out``):
    results.jsonl  one record per parameter set, appended as it finishes (``id``, ``method`` and its metadata
                   (``alpha`` | ``index``/``local`` | ``start``/``chain``/``step``), ``theta`` (unit space), ``params`` (FParams
                   values), ``param_error`` / ``dist_default`` (RMS unit-space distance to oracle / default),
                   and the ``evaluate_params`` metrics)
    results.npz    every record as arrays, written when all sets are done (marks the run finished)

A rerun with the same config resumes: sets already in ``results.jsonl`` are skipped.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from wf_stfm_optim.env import StfmEnv
from wf_stfm_optim.env.params import ParamSpace
from wf_stfm_optim.exp.param_sensitivity.evaluate import evaluate_params
from wf_stfm_optim.exp.param_sensitivity.generators import coord_mask, generate

RESULTS, ARRAYS = "results.jsonl", "results.npz"


def _rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _load_done(path: Path, thetas: np.ndarray) -> dict[int, dict]:
    """Records already in ``path``, checked against the generated sets (a changed config must not mix runs)."""
    done = {}
    if not path.is_file():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:  # a line cut off by a kill: that set is redone
            continue
        i = rec["id"]
        if i >= len(thetas) or not np.allclose(rec["theta"], thetas[i]):
            raise ValueError(f"{path} set {i} does not match this config's parameter sets; use a fresh --out")
        done[i] = rec
    return done


def run_sensitivity(
    evaluator: StfmEnv, policy, space: ParamSpace, theta0: np.ndarray, theta_true: np.ndarray, cfg, out
) -> list[dict]:
    """Evaluate every parameter set of ``generate(cfg.sensitivity, ...)`` on ``cfg.loop.eval_years``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scfg = cfg.sensitivity
    thetas, meta = generate(scfg, space, theta0, theta_true)
    mask = coord_mask(space, scfg.coords, np.asarray(theta0), np.asarray(theta_true))
    lo, hi = cfg.loop.eval_years
    years = list(range(int(lo), int(hi) + 1))
    counts = {m: sum(r["method"] == m for r in meta) for m in dict.fromkeys(r["method"] for r in meta)}
    print(
        f"[INFO][SENS] {len(thetas)} parameter sets {counts}; varying {int(mask.sum())}/{space.dim} coordinates "
        f"{[lab for lab, m in zip(space.labels, mask) if m]}",
        flush=True,
    )

    path = out / RESULTS
    done = _load_done(path, thetas)
    if done:
        print(f"[INFO][SENS] Resuming: {len(done)} sets already in {path}", flush=True)
    with open(path, "a") as f:
        for i, (theta, m) in enumerate(zip(thetas, meta)):
            if i in done:
                continue
            t0 = time.time()
            metrics = evaluate_params(evaluator, policy, theta, years, int(cfg.loop.eval_episodes), scfg.eval_seed)
            rec = {
                **m,
                "theta": theta.tolist(),
                "params": space.to_dict(theta),
                "param_error": _rms(theta, theta_true),
                "dist_default": _rms(theta, theta0),
                **metrics,
                "seconds": time.time() - t0,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[i] = rec
            rmse = "  ".join(
                f"{k} {v:.4f}" for k, v in metrics.items() if k.startswith("forecast_rmse") and "_per_" not in k
            )
            print(
                f"[SENS][{i + 1:4d}/{len(thetas)}] {m['method']:<10s} profit {metrics['profit']:9.2f} "
                f"(+-{metrics['profit_std']:.2f})  {rmse}  param_err {rec['param_error']:.4f} ({rec['seconds']:.0f}s)",
                flush=True,
            )

    records = [done[i] for i in range(len(thetas))]
    save_arrays(out / ARRAYS, records, space.labels, mask, evaluator.output_vars)
    return records


def save_arrays(path: Path, records: list[dict], labels: list[str], mask: np.ndarray, output_vars) -> None:
    """``results.npz``: the records as arrays (metadata absent for a method is NaN)."""
    col = lambda k: np.array([r.get(k, np.nan) for r in records], dtype=np.float64)  # noqa: E731
    arrays = {
        "id": np.array([r["id"] for r in records]),
        "method": np.array([r["method"] for r in records]),
        "theta": np.array([r["theta"] for r in records]),
        "labels": np.array(labels),
        "varied": np.asarray(mask, dtype=bool),
        "years": np.array(records[0]["years"]),
        "start": np.array([r.get("start", "") for r in records]),  # noise_walk: oracle | default
        "local": np.array([bool(r.get("local", False)) for r in records]),  # random: localized draw
        "profit_per_year": np.array([r["profit_per_year"] for r in records]),
    }
    for k in (
        "alpha",
        "index",
        "chain",
        "step",
        "param_error",
        "dist_default",
        "profit",
        "profit_std",
        "yield",
        "n_applied",
        "w_applied",
    ):
        arrays[k] = col(k)
    for v in output_vars:
        for k in (f"forecast_rmse_{v}", f"forecast_bias_{v}"):
            arrays[k] = col(k)
            arrays[f"{k}_per_year"] = np.array([r[f"{k}_per_year"] for r in records])
    np.savez(path, **arrays)
