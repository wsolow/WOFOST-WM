"""What the agent sees at a refit: parameter table, fit diagnostics, and the eval service.

Losses use the same masked, range-normalized squared error as every other optimizer
(``optim.loss.masked_mse``); the per-variable and per-season breakdowns split that sum.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wf_stfm_optim.optim.loss import masked_mse


def model_source(sim) -> str | None:
    """Path of the STFM's source file (models are loaded by file, so search wf_engine)."""
    try:
        import wf_engine

        hits = list(Path(wf_engine.__file__).parent.rglob(f"{sim.model_cls.__module__}.py"))
        return str(hits[0].resolve()) if hits else None
    except Exception:
        return None


def raw_values(space, u: np.ndarray) -> np.ndarray:
    """Coordinate values in raw units (x0, dx_i, y_i, scalar) for one unit vector."""
    return np.array([c.lo + float(v) * (c.hi - c.lo) for c, v in zip(space.coords, u)])


def edits_to_unit(space, u_base: np.ndarray, edits: dict) -> tuple[np.ndarray, list[str]]:
    """Apply ``{label: raw value}`` to ``u_base``. Out-of-bound values are clipped (with a note)."""
    index = {c.label: j for j, c in enumerate(space.coords)}
    unknown = [k for k in edits if k not in index]
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; searchable labels are {list(index)}")
    u, notes = np.array(u_base, dtype=np.float64), []
    for label, value in edits.items():
        c = space.coords[index[label]]
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{label}={value} is not finite")
        if value < c.lo or value > c.hi:
            notes.append(f"{label}={value:g} clipped to [{c.lo:g}, {c.hi:g}]")
        u[index[label]] = np.clip((value - c.lo) / (c.hi - c.lo), 0.0, 1.0)
    return u, notes


@torch.no_grad()
def detailed(objective, U: np.ndarray) -> dict:
    """Total loss (P,), per-variable MSE (P, V), per-season MSE (P, N), and the predictions
    of the first candidate (D, N, V). Counts toward ``objective.n_evals``."""
    U = np.clip(np.atleast_2d(U), 0.0, 1.0)
    data, scale = objective.data, objective.scale
    mask = data["mask"]
    m = mask[None, :, :, None].float()
    totals, per_var, per_season, first = [], [], [], None
    for i in range(0, len(U), objective.chunk):
        preds = objective.sim.replay(data, U[i : i + objective.chunk])
        if first is None:
            first = preds[0]
        totals.append(masked_mse(preds, data["targets"], mask, scale))
        err = ((preds - data["targets"].unsqueeze(0)) / scale) ** 2 * m  # (P, D, N, V)
        err = torch.nan_to_num(err, nan=float("inf"))
        count = mask.sum().clamp(min=1)
        per_var.append(err.sum(dim=(1, 2)) / count)
        per_season.append(err.sum(dim=(1, 3)) / (mask.sum(0).clamp(min=1) * preds.shape[-1]))
    objective.n_evals += len(U)
    return {
        "loss": torch.cat(totals).cpu().numpy().astype(np.float64),
        "per_var": torch.cat(per_var).cpu().numpy(),
        "per_season": torch.cat(per_season).cpu().numpy(),
        "preds": first,
    }


def residual_profile(preds: torch.Tensor, data: dict, scale: torch.Tensor, bins: int = 5) -> list[dict]:
    """Mean signed normalized residual (prediction - sample) per output and season fifth."""
    mask = data["mask"].cpu().numpy()
    res = ((preds - data["targets"]) / scale).cpu().numpy()  # (D, N, V)
    D = mask.shape[0]
    edges = np.linspace(0, D, bins + 1).astype(int)
    rows = []
    for b in range(bins):
        sl = slice(edges[b], edges[b + 1])
        m = mask[sl]
        n = int(m.sum())
        vals = res[sl][m] if n else np.zeros((0, res.shape[-1]))
        rows.append(
            {
                "days": f"{edges[b]}-{edges[b + 1] - 1}",
                "n": n,
                "mean": vals.mean(0).tolist() if n else [float("nan")] * res.shape[-1],
                "rmse": np.sqrt((vals**2).mean(0)).tolist() if n else [float("nan")] * res.shape[-1],
            }
        )
    return rows


def _fmt(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    return f"{x:.4g}"


def param_table(space, u_stale, u_now, grad=None) -> str:
    raw_s, raw_n = raw_values(space, u_stale), raw_values(space, u_now)
    lines = ["| label | lo | hi | stale | current | u | dL/du | note |", "|---|---|---|---|---|---|---|---|"]
    for j, c in enumerate(space.coords):
        note = "at lo" if u_now[j] <= 1e-3 else ("at hi" if u_now[j] >= 1 - 1e-3 else "")
        g = _fmt(float(grad[j])) if grad is not None else "-"
        lines.append(
            f"| {c.label} | {_fmt(c.lo)} | {_fmt(c.hi)} | {_fmt(raw_s[j])} | {_fmt(raw_n[j])} "
            f"| {u_now[j]:.3f} | {g} | {note} |"
        )
    return "\n".join(lines)


def eval_text(rows: list[dict], output_vars: list[str], loss0: float) -> str:
    head = "| # | loss | vs current | " + " | ".join(f"rmse {v}" for v in output_vars) + " | edits |"
    lines = [head, "|" + "---|" * (4 + len(output_vars))]
    for i, r in enumerate(rows):
        rmse = " | ".join(_fmt(float(np.sqrt(x))) for x in r["per_var"])
        rel = (r["loss"] / loss0 - 1) * 100 if loss0 > 0 and np.isfinite(r["loss"]) else float("nan")
        edits = ", ".join(f"{k}={v:g}" for k, v in r["edits"].items()) + (
            f" ({'; '.join(r['notes'])})" if r["notes"] else ""
        )
        lines.append(f"| {i} | {_fmt(r['loss'])} | {rel:+.1f}% | {rmse} | {edits} |")
    return "\n".join(lines)
