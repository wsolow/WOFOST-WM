"""Scripted stand-in for the coding agent, for tests and dry runs (no Claude involved).

    python -m wf_stfm_optim.claude_bridge.fake_agent --bridge DIR [--once]

Answers every request through the same CLI functions an agent uses:
refit -> evals a few one-coordinate perturbations and submits the best; sample_window ->
samples offset ``window // 2``; sample_rule -> a budget-pacing rule, backtested first.
``--once`` answers the pending request and exits (stands in for ``claude -p``).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from wf_stfm_optim.claude_bridge import cli
from wf_stfm_optim.claude_bridge.bridge import read_json, write_text
from wf_stfm_optim.claude_bridge.rules import backtest_rule

RULE = '''
def decide(f, state):
    if f["budget_left"] <= 0:
        return False
    gap = max(1, f["days_left"] // max(f["budget_left"], 1))
    last = f["last_sample"]["day"] if f["last_sample"] else -10**6
    return f["day"] - last >= gap
'''


def answer(bridge: Path, rid: str, rng: random.Random, n_cands: int = 4) -> str:
    rdir = bridge / "requests" / rid
    req = read_json(rdir / "request.json")
    kind, payload = req["kind"], req["payload"]
    if kind == "refit":
        cur, bounds = payload["current"], payload["bounds"]
        cands = []
        for _ in range(min(n_cands, max(req["eval_budget"], 0))):
            label = rng.choice(sorted(cur))
            lo, hi = bounds[label]
            cands.append({label: min(hi, max(lo, cur[label] + rng.uniform(-0.1, 0.1) * (hi - lo)))})
        best = {}
        if cands:
            res = cli.call_eval(bridge, cands)
            rows = res.get("results", [])
            ok = [r for r in rows if r["loss"] <= res["current_loss"]]
            if ok:
                best = min(ok, key=lambda r: r["loss"])["edits"]
        cli.respond(bridge, "refit", {"set": best, "rationale": "fake agent: best one-coordinate perturbation"})
    elif kind == "sample_window":
        cli.respond(bridge, "sample_window", {"days": [payload["window"] // 2], "rationale": "fake agent: mid-window"})
    elif kind == "sample_rule":
        if (rdir / "features.json").exists():
            result = backtest_rule(RULE, read_json(rdir / "features.json"))
            assert not result["errors"], result["text"]
        write_text(bridge / f"rule_s{payload['season']}.py", RULE)
        cli.respond(bridge, "sample_rule", {"source": RULE, "rationale": "fake agent: pace the budget"})
    else:
        raise ValueError(f"Unknown request kind {kind}")
    return kind


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bridge", required=True)
    p.add_argument("--once", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=3600.0, help="Give up after this long without a request")
    args, _ = p.parse_known_args(argv)  # ignores claude -p flags when used as agent.claude_cmd
    bridge, rng = Path(args.bridge), random.Random(args.seed)
    while True:
        rid, state = cli.wait(bridge, args.timeout, poll=0.1)
        if state != "pending":
            break
        answer(bridge, rid, rng)
        if args.once:
            break


if __name__ == "__main__":
    main()
