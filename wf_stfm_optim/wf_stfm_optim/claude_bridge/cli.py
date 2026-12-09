"""Agent side of the bridge: the commands a coding agent runs from its terminal.

    python -m wf_stfm_optim.claude_bridge wait     --bridge DIR [--timeout 540]
    python -m wf_stfm_optim.claude_bridge show     --bridge DIR [--id ID]
    python -m wf_stfm_optim.claude_bridge eval     --bridge DIR --set NMAX=22 RNABSORPTION=0.4
    python -m wf_stfm_optim.claude_bridge eval     --bridge DIR --file candidates.json
    python -m wf_stfm_optim.claude_bridge submit   --bridge DIR --set NMAX=22 --rationale "..."
    python -m wf_stfm_optim.claude_bridge sample   --bridge DIR --days 0 3 --rationale "..."
    python -m wf_stfm_optim.claude_bridge backtest --bridge DIR --file rule.py
    python -m wf_stfm_optim.claude_bridge rule     --bridge DIR --file rule.py --rationale "..."
    python -m wf_stfm_optim.claude_bridge status   --bridge DIR
    python -m wf_stfm_optim.claude_bridge journal  --bridge DIR [--tail 80]

Exit codes of ``wait``: 0 request pending (brief printed), 2 no request yet (experiment
still running: call ``wait`` again), 3 experiment ended.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from wf_stfm_optim.claude_bridge.bridge import pid_alive, read_json, write_json
from wf_stfm_optim.claude_bridge.rules import backtest_rule, load_rule

WAIT_EXIT = {"pending": 0, "none": 2, "ended": 3}


class BridgeError(RuntimeError):
    pass


# -- helpers (also used by the scripted fake agent) ----------------------------------------
def status(bridge: Path) -> dict:
    path = Path(bridge) / "status.json"
    if not path.exists():
        return {"state": "missing"}
    st = read_json(path)
    st["alive"] = pid_alive(st.get("pid"))
    return st


def pending(bridge: Path) -> tuple[str | None, str]:
    """(request id or None, state): state is pending | none | ended."""
    st = status(bridge)
    rid = st.get("pending")
    if rid and st.get("alive") and not (Path(bridge) / "requests" / rid / "response.json").exists():
        return rid, "pending"
    if st.get("state") in ("exited", "missing") or not st.get("alive"):
        return None, "ended"
    return None, "none"


def request_dir(bridge: Path, rid: str | None = None) -> Path:
    if rid is None:
        rid, state = pending(bridge)
        if rid is None:
            raise BridgeError(f"No pending request (experiment {state})")
    rdir = Path(bridge) / "requests" / rid
    if not rdir.is_dir():
        raise BridgeError(f"No request {rid} in {bridge}")
    return rdir


def wait(bridge: Path, timeout: float = 540.0, poll: float = 0.5) -> tuple[str | None, str]:
    t0 = time.time()
    while True:
        rid, state = pending(bridge)
        if state != "none" or time.time() - t0 > timeout:
            return rid, state
        time.sleep(poll)


def call_eval(bridge: Path, candidates: list[dict], timeout: float = 900.0, poll: float = 0.2) -> dict:
    rdir = request_dir(bridge)
    k = len(list((rdir / "evals").glob("*.in.json"))) + 1
    name = f"{k:03d}_{int(time.time() * 1000) % 100000:05d}"
    write_json(rdir / "evals" / f"{name}.in.json", {"candidates": candidates})
    out = rdir / "evals" / f"{name}.out.json"
    t0 = time.time()
    while not out.exists():
        if time.time() - t0 > timeout:
            raise BridgeError(f"No eval result after {timeout:.0f}s (is the experiment still waiting?)")
        if (rdir / "response.json").exists():
            raise BridgeError("This request already has a response; evals are closed")
        time.sleep(poll)
    return read_json(out)


def respond(bridge: Path, kind_prefix: str, response: dict) -> Path:
    rdir = request_dir(bridge)
    req = read_json(rdir / "request.json")
    if not req["kind"].startswith(kind_prefix):
        raise BridgeError(f"Pending request {req['id']} is a {req['kind']!r} request, not {kind_prefix!r}")
    response = {"submitted": time.time(), **response}
    write_json(rdir / "response.json", response)
    return rdir


def parse_set(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise BridgeError(f"--set expects LABEL=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _candidates(args) -> list[dict]:
    cands = []
    if args.set:
        cands.append(parse_set(args.set))
    if args.file:
        data = json.loads(Path(args.file).read_text())
        data = data.get("candidates", data) if isinstance(data, dict) else data
        if isinstance(data, dict):
            data = [data]
        cands += [{k: float(v) for k, v in c.items()} for c in data]
    return cands


# -- commands ------------------------------------------------------------------------------
def cmd_wait(args) -> int:
    rid, state = wait(Path(args.bridge), args.timeout)
    if state == "pending":
        _print_request(Path(args.bridge), rid)
    elif state == "none":
        print(f"NO REQUEST YET: experiment still running. Run `wait` again.")
    else:
        st = status(Path(args.bridge))
        print(f"EXPERIMENT ENDED (state {st.get('state')}, alive {st.get('alive')}). Check its log, then stop.")
    return WAIT_EXIT[state]


def _print_request(bridge: Path, rid: str) -> None:
    rdir = request_dir(bridge, rid)
    req = read_json(rdir / "request.json")
    print(f"REQUEST {rid} kind={req['kind']} eval_budget={req['eval_budget']} dir={rdir}\n")
    print((rdir / "brief.md").read_text())


def cmd_show(args) -> int:
    rdir = request_dir(Path(args.bridge), args.id)
    _print_request(Path(args.bridge), rdir.name)
    return 0


def cmd_eval(args) -> int:
    cands = _candidates(args)
    if not cands:
        raise BridgeError("Give --set LABEL=VALUE ... and/or --file candidates.json")
    result = call_eval(Path(args.bridge), cands, args.timeout)
    print(result.get("text") or json.dumps(result, indent=1))
    if "error" in result:
        print(f"ERROR: {result['error']}")
        return 1
    return 0


def cmd_submit(args) -> int:
    edits = parse_set(args.set)
    if args.file:
        data = json.loads(Path(args.file).read_text())
        edits |= {k: float(v) for k, v in data.items()}
    rdir = respond(Path(args.bridge), "refit", {"set": edits, "rationale": args.rationale or ""})
    print(f"Submitted {len(edits)} parameter edits to {rdir.name}")
    return 0


def cmd_sample(args) -> int:
    if args.days_json:
        days = {str(k): [int(d) for d in v] for k, v in json.loads(args.days_json).items()}
    else:
        days = [int(d) for d in args.days or []]
    rdir = respond(Path(args.bridge), "sample_window", {"days": days, "rationale": args.rationale or ""})
    print(f"Submitted sample days {days} to {rdir.name}")
    return 0


def cmd_backtest(args) -> int:
    rdir = request_dir(Path(args.bridge), args.id)
    source = Path(args.file).read_text()
    feats = rdir / "features.json"
    if not feats.exists():
        raise BridgeError(f"{rdir.name} has no features.json to backtest on")
    data = read_json(feats)
    print(backtest_rule(source, data)["text"])
    return 0


def cmd_rule(args) -> int:
    source = Path(args.file).read_text()
    load_rule(source)  # syntax / signature check before submitting
    rdir = request_dir(Path(args.bridge))
    if (rdir / "features.json").exists():
        result = backtest_rule(source, read_json(rdir / "features.json"))
        if result["errors"]:
            print(result["text"])
            raise BridgeError("The rule raised errors on the recorded features; fix it before submitting")
    respond(Path(args.bridge), "sample_rule", {"source": source, "rationale": args.rationale or ""})
    print(f"Submitted rule ({len(source.splitlines())} lines) to {rdir.name}")
    return 0


def cmd_status(args) -> int:
    print(json.dumps(status(Path(args.bridge)), indent=1))
    return 0


def cmd_journal(args) -> int:
    lines = (Path(args.bridge) / "journal.md").read_text().splitlines()
    print("\n".join(lines[-args.tail :] if args.tail else lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wf_stfm_optim.claude_bridge", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        p = sub.add_parser(name, **kw)
        p.add_argument("--bridge", required=True, help="Bridge directory (<run out>/claude_bridge)")
        p.set_defaults(fn=fn)
        return p

    p = add("wait", cmd_wait, help="Block until a request is pending; print its brief")
    p.add_argument("--timeout", type=float, default=540.0)
    p = add("show", cmd_show, help="Print the pending (or given) request")
    p.add_argument("--id")
    p = add("eval", cmd_eval, help="Score candidate parameter edits (refit requests)")
    p.add_argument("--set", nargs="+", metavar="LABEL=VALUE")
    p.add_argument("--file", help="JSON list of {label: raw value} edit dicts")
    p.add_argument("--timeout", type=float, default=900.0)
    p = add("submit", cmd_submit, help="Answer a refit request with parameter edits")
    p.add_argument("--set", nargs="+", metavar="LABEL=VALUE")
    p.add_argument("--file", help="JSON {label: raw value}")
    p.add_argument("--rationale", default="")
    p = add("sample", cmd_sample, help="Answer a sample_window request with day offsets")
    p.add_argument("--days", nargs="*", type=int, help="Offsets in the window (0 = today), every env")
    p.add_argument("--days_json", help='Per env: {"0": [1, 4], "1": []}')
    p.add_argument("--rationale", default="")
    p = add("backtest", cmd_backtest, help="Run a rule file on the previous season's features")
    p.add_argument("--file", required=True)
    p.add_argument("--id")
    p = add("rule", cmd_rule, help="Answer a sample_rule request with a rule file")
    p.add_argument("--file", required=True)
    p.add_argument("--rationale", default="")
    add("status", cmd_status, help="Experiment status")
    p = add("journal", cmd_journal, help="Print the journal")
    p.add_argument("--tail", type=int, default=0)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except BridgeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
