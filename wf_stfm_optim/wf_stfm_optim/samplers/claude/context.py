"""Per-day causal records the agent sees, and the text of sampler briefs."""

from __future__ import annotations

import numpy as np
import torch


def _r(x: float) -> float:
    x = float(x)
    return float(f"{x:.5g}") if np.isfinite(x) else x


def day_records(day, score: torch.Tensor, weather_vars, input_vars, output_vars, stfm_pred, num_days) -> list[dict]:
    """One dict per env for this day (JSON-ready; see ``rules.FEATURE_DOC``)."""
    E = score.shape[0]
    dates = np.asarray(day.dates, dtype="datetime64[D]")
    weather = {k: getattr(day.drv, k).detach().cpu().numpy() for k in weather_vars if hasattr(day.drv, k)}
    inputs = day.inputs.detach().cpu().numpy()
    pred = stfm_pred.detach().cpu().numpy()
    sc = score.detach().float().cpu().numpy()
    applied = day.applied.detach().cpu().numpy() if day.applied is not None else None
    out = []
    for e in range(E):
        d = dates[e] if dates.ndim else dates
        out.append(
            {
                "day": int(day.day),
                "num_days": int(num_days),
                "date": str(d),
                "doy": int((d - d.astype("datetime64[Y]")).astype(int)) + 1,
                "weather": {k: _r(np.ravel(v)[e]) for k, v in weather.items()},
                "inputs": {k: _r(inputs[e, i]) for i, k in enumerate(input_vars)},
                "stfm": {k: _r(pred[e, i]) for i, k in enumerate(output_vars)},
                "score": _r(sc[e]),
                "applied": [_r(a) for a in applied[e]] if applied is not None else None,
            }
        )
    return out


def _table(records: list[dict], show_sampled: bool = True) -> str:
    if not records:
        return "(no days yet)"
    w = list(records[0]["weather"])
    i = list(records[0]["inputs"])
    s = list(records[0]["stfm"])
    head = ["day", "date"] + w + [f"in:{k}" for k in i] + [f"stfm:{k}" for k in s] + ["score", "applied"]
    if show_sampled:
        head.append("sampled (observed)")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in records:
        applied = "" if r["applied"] is None or not any(r["applied"]) else str(r["applied"])
        cells = [str(r["day"]), r["date"]] + [f"{r['weather'][k]:.4g}" for k in w]
        cells += [f"{r['inputs'][k]:.4g}" for k in i] + [f"{r['stfm'][k]:.4g}" for k in s]
        cells += [f"{r['score']:.4g}", applied]
        if show_sampled:
            obs = r.get("observed")
            cells.append(", ".join(f"{k} {v:.4g}" for k, v in obs.items()) if obs else "")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def samples_text(samples: list[dict]) -> str:
    if not samples:
        return "none yet"
    parts = []
    for s in samples:
        diffs = ", ".join(
            f"{k} obs {v:.4g} / stfm {s['predicted'].get(k, float('nan')):.4g}" for k, v in s["observed"].items()
        )
        parts.append(f"day {s['day']}: {diffs}")
    return "; ".join(parts)


def window_brief(prompt, sampler, day, records, samples, budget_left, window, cli, bridge) -> str:
    E = len(records)
    out = [
        f"# Sampling window: season {sampler.episode}, day {day.day} of {sampler.season.num_days}",
        "",
        prompt.replace("WINDOW_LAST", str(window - 1)),
        "## Status",
        f"- window: days {day.day}..{min(day.day + window, sampler.season.num_days) - 1} (offsets 0..{window - 1})",
        f"- budget per season {sampler.budget}; days left including today {sampler.season.num_days - day.day}",
        f"- configured score: {sampler.score_name}",
    ]
    out += sampler.history_lines()
    for e in range(E):
        recent = records[e][-(window + 7) :]
        out += [
            "",
            f"## Env {e} ({records[e][-1]['date'][:4]}): budget left {int(budget_left[e])}",
            f"Samples this season: {samples_text(samples[e])}",
            "",
            f"Last {len(recent)} days (in: true STFM inputs, stfm: policy STFM prediction):",
            "",
            _table(recent),
        ]
    out += [
        "",
        "## Answer",
        f"`{cli} sample --bridge {bridge} --days 0 3 --rationale \"...\"` (same offsets for every env)",
        f"or per env: `{cli} sample --bridge {bridge} --days_json '{{\"0\": [1], \"1\": []}}' --rationale \"...\"`",
        f"An empty `--days` takes no samples this window.",
    ]
    return "\n".join(out) + "\n"


def rule_brief(prompt, feature_doc, sampler, cli, bridge, has_features) -> str:
    out = [
        f"# Sampling rule for season {sampler.episode}",
        "",
        prompt.replace("FEATURE_DOC", feature_doc),
        "## Setup",
        f"- {sampler.season.num_envs} env(s), {sampler.season.num_days} days per season, budget {sampler.budget} per env",
        f"- configured score (f['score']): {sampler.score_name}",
    ]
    out += sampler.history_lines()
    if sampler.rule_source:
        out += ["", "Last season's rule:", "", "```python", sampler.rule_source.rstrip(), "```"]
    if sampler.prev_records:
        e0 = sampler.prev_records[0]
        step = max(1, len(e0) // 25)
        out += ["", f"Last season, env 0, every {step}th day (stfm = prediction with last season's parameters):", ""]
        out.append(_table(e0[::step]))
    b = bridge
    out += ["", "## Answer"]
    if has_features:
        out.append(
            f"- Check: `{cli} backtest --bridge {b} --file {b}/rule_s{sampler.episode}.py` "
            "(replays last season's recorded days, revealing true outputs on the days it samples)"
        )
    out.append(f"- Submit: `{cli} rule --bridge {b} --file {b}/rule_s{sampler.episode}.py --rationale \"...\"`")
    return "\n".join(out) + "\n"
