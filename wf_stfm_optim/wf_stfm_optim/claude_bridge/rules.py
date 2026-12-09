"""Agent-written sampling rules: load, run one day, backtest on a recorded season.

A rule is a Python source file defining::

    def decide(f: dict, state: dict) -> bool

called once per env per day; ``True`` asks for a sample today (the sampler still enforces
the budget). ``state`` is a dict private to that env for the whole season. ``f`` holds
causal features only (see ``FEATURE_DOC``).

The rule runs with a reduced set of builtins and may import only ``math``, ``statistics``
and ``numpy``. This guards against accidents, not against hostile code: the rule is written
by the agent the user launched, in the user's own environment.

Pure Python (numpy optional) so the agent CLI can backtest without loading torch.
"""

from __future__ import annotations

import builtins
import math
import traceback

FEATURE_DOC = """\
f["day"]            day index in the season (0 = first day)
f["num_days"]       season length; f["days_left"] = num_days - day
f["budget"]         samples per season; f["budget_left"]; f["samples_taken"]
f["date"]           ISO date; f["doy"] day of year
f["weather"]        {driver: value} today's weather drivers
f["inputs"]         {var: value} the true model's STFM inputs today (never the outputs)
f["stfm"]           {var: value} the policy's STFM predicted outputs today
f["score"]          today's value of the configured score (sampler.score), 1.0 for "none"
f["applied"]        [N, P, K, W] amounts applied today, or None
f["last_sample"]    None or {"day", "observed": {var: value}, "predicted": {var: value}}
f["samples"]        list of every earlier sample this season, same format as last_sample
"""

_ALLOWED_IMPORTS = {"math", "statistics", "numpy"}
_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs all any bool dict enumerate filter float int isinstance len list map max min "
        "pow range reversed round set sorted str sum tuple zip print ValueError KeyError "
        "TypeError IndexError ZeroDivisionError Exception"
    ).split()
}


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in _ALLOWED_IMPORTS:
        raise ImportError(f"Rules may only import {sorted(_ALLOWED_IMPORTS)}, not {name!r}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def load_rule(source: str):
    """Compile ``source`` and return its ``decide`` function. Raises ValueError on problems."""
    namespace = {"__builtins__": {**_SAFE_BUILTINS, "__import__": _import}, "math": math, "__name__": "rule"}
    try:
        exec(compile(source, "<rule>", "exec"), namespace)
    except Exception as exc:
        raise ValueError(f"Rule does not load: {type(exc).__name__}: {exc}") from exc
    decide = namespace.get("decide")
    if not callable(decide):
        raise ValueError("Rule must define decide(f, state) -> bool")
    return decide


def run_day(decide, f: dict, state: dict) -> tuple[bool, str | None]:
    """(sample?, error message or None). Errors mean no sample that day."""
    try:
        return bool(decide(f, state)), None
    except Exception:
        return False, traceback.format_exc(limit=2).strip().splitlines()[-1]


def season_features(record: dict, budget: int, budget_left: int, samples: list[dict]) -> dict:
    """Add the decision-dependent fields to a recorded day (copies; the record is untouched)."""
    f = {k: v for k, v in record.items() if k != "truth"}
    f["budget"] = int(budget)
    f["budget_left"] = int(budget_left)
    f["samples_taken"] = len(samples)
    f["days_left"] = int(record["num_days"]) - int(record["day"])
    f["samples"] = [dict(s) for s in samples]
    f["last_sample"] = dict(samples[-1]) if samples else None
    return f


def backtest_rule(source: str, data: dict) -> dict:
    """Replay a rule over a recorded season (``features.json``).

    ``data``: {"budget": int, "envs": [[day record, ...] per env]}; records carry the true
    outputs under ``truth`` so a backtest sample can reveal them (as a real sample would).
    """
    decide = load_rule(source)
    budget = int(data["budget"])
    chosen, errors = [], []
    for e, days in enumerate(data["envs"]):
        state, samples, picks = {}, [], []
        for rec in days:
            f = season_features(rec, budget, budget - len(samples), samples)
            hit, err = run_day(decide, f, state)
            if err:
                errors.append(f"env {e} day {rec['day']}: {err}")
            if hit and len(samples) < budget:
                picks.append(int(rec["day"]))
                samples.append({"day": int(rec["day"]), "observed": rec.get("truth", {}), "predicted": rec["stfm"]})
        chosen.append(picks)
    lines = [f"Backtest on {len(chosen)} recorded season(s), budget {budget}:"]
    for e, picks in enumerate(chosen):
        lines.append(f"  env {e}: {len(picks)} samples on days {picks}")
    if errors:
        lines.append(f"{len(errors)} errors (first 5):")
        lines += [f"  {m}" for m in errors[:5]]
    return {"days": chosen, "errors": errors, "text": "\n".join(lines)}
