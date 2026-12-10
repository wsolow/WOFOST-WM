"""File-based request/response bridge between an experiment and a coding agent (Claude Code).

No API calls: the experiment writes a request into ``<root>/requests/<id>/`` and blocks
until the agent writes ``response.json`` there. While it waits it serves the agent's
eval calls (``evals/<k>.in.json`` -> ``evals/<k>.out.json``) with a callback, so the
agent scores candidates with the experiment's own objective.

Two backends deliver requests to the agent:

* ``interactive``: an agent session the user started (``claude``) polls the bridge with
  ``python -m wf_stfm_optim.claude_bridge wait``.
* ``headless``: the experiment runs ``claude -p`` once per request (unattended runs).

Layout::

    <root>/status.json            experiment pid, state, pending request
    <root>/journal.md             running log of decisions (survives context compaction)
    <root>/requests/<id>/request.json, brief.md, [response.json], [evals/], [extra files]

Every file is written atomically (temp file + rename), so readers never see partial JSON.
"""

from __future__ import annotations

import atexit
import json
import datetime as dt
import os
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable

PROMPT_DIR = Path(__file__).parent / "prompts"
CLI = "python -m wf_stfm_optim.claude_bridge"


def write_json(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _jsonable(x):
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return str(x)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


class AgentBridge:
    """Experiment side of the bridge. One per bridge directory (see ``get_bridge``)."""

    def __init__(self, root, cfg):
        self.root = Path(root).resolve()
        self.cfg = cfg
        (self.root / "requests").mkdir(parents=True, exist_ok=True)
        self.journal_path = self.root / "journal.md"
        if not self.journal_path.exists():
            write_text(self.journal_path, "# Agent journal\n\nAppended by the experiment after every decision.\n")
        self.n_requests = len(list((self.root / "requests").iterdir()))
        self.session_id = str(uuid.uuid4())  # headless: one Claude session across requests
        self._session_started = False
        self._resumable = False  # a call in this session has answered, so --resume is safe
        self._status("running", None)
        atexit.register(self._exit)

    # -- status / journal ---------------------------------------------------------------
    def _status(self, state: str, pending: str | None) -> None:
        write_json(
            self.root / "status.json",
            {
                "pid": os.getpid(),
                "state": state,
                "pending": pending,
                "backend": self.cfg.backend,
                "updated": time.time(),
                "requests": self.n_requests,
            },
        )

    def _exit(self) -> None:
        try:
            self._status("exited", None)
        except OSError:
            pass

    def journal(self, text: str) -> None:
        with open(self.journal_path, "a") as f:
            f.write("\n" + text.rstrip() + "\n")

    # -- requests -----------------------------------------------------------------------
    def request(
        self,
        kind: str,
        brief: str,
        payload: dict | None = None,
        eval_fn: Callable[[dict], dict] | None = None,
        eval_budget: int = 0,
        timeout_s: float | None = None,
        files: dict[str, object] | None = None,
    ) -> dict | None:
        """Post a request and block until the agent responds. Returns the response dict,
        or ``None`` on timeout / headless failure (callers fall back).

        ``eval_fn(spec) -> dict`` answers eval calls while waiting; each spec's
        ``candidates`` count against ``eval_budget``. ``files`` are extra files written
        into the request directory (dicts/lists as JSON, strings as text).
        """
        self.n_requests += 1
        rid = f"{self.n_requests:04d}_{kind}"
        rdir = self.root / "requests" / rid
        (rdir / "evals").mkdir(parents=True, exist_ok=True)
        timeout_s = float(timeout_s or self.cfg.timeout_s)
        for name, content in (files or {}).items():
            (write_text if isinstance(content, str) else write_json)(rdir / name, content)
        write_text(rdir / "brief.md", brief)
        write_json(
            rdir / "request.json",
            {
                "id": rid,
                "kind": kind,
                "created": time.time(),
                "timeout_s": timeout_s,
                "eval_budget": int(eval_budget) if eval_fn is not None else 0,
                "payload": payload or {},
            },
        )
        self._status("waiting", rid)
        print(f"[AGENT] Request {rid} posted to {rdir}; waiting for the agent ({self.cfg.backend})", flush=True)

        proc, log = None, None
        if self.cfg.backend == "headless":
            proc, log = self._spawn_headless(rid, rdir)
        elif self.cfg.backend != "interactive":
            raise ValueError(f"Unknown agent.backend {self.cfg.backend!r}; choose interactive | headless")

        t0, used, served = time.time(), 0, set()
        response = None
        try:
            while True:
                used = self._serve_evals(rdir, eval_fn, eval_budget, used, served)
                resp_path = rdir / "response.json"
                if resp_path.exists():
                    response = read_json(resp_path)
                    self._resumable = self._session_started
                    break
                if proc is not None and proc.poll() is not None:
                    time.sleep(0.5)  # a response written just before exit
                    if resp_path.exists():
                        continue
                    reset = usage_limit_reset(rdir / "claude_output.txt")
                    if reset is not None and self.cfg.on_limit == "wait":
                        log.close()
                        proc, log = self._wait_for_limit(rid, rdir, reset)
                        t0 = time.time()  # the timeout counts from the retry
                        continue
                    print(
                        f"[AGENT][WARN] claude exited ({proc.returncode}) without responding; see {log.name}",
                        flush=True,
                    )
                    break
                if time.time() - t0 > timeout_s:
                    print(f"[AGENT][WARN] No response to {rid} after {timeout_s:.0f}s; falling back", flush=True)
                    break
                time.sleep(self.cfg.poll_s)
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if log is not None:
                log.close()
            write_json(
                rdir / "outcome.json",
                {"responded": response is not None, "evals_used": used, "seconds": time.time() - t0},
            )
            self._status("running", None)
        self.last_outcome = {"responded": response is not None, "evals_used": used, "seconds": time.time() - t0}
        return response

    def _serve_evals(self, rdir: Path, eval_fn, budget: int, used: int, served: set) -> int:
        for path in sorted((rdir / "evals").glob("*.in.json")):
            if path.name in served:
                continue
            served.add(path.name)
            out = path.with_name(path.name.replace(".in.json", ".out.json"))
            try:
                spec = read_json(path)
            except (OSError, json.JSONDecodeError) as exc:
                write_json(out, {"error": f"Could not read eval request: {exc}"})
                continue
            if eval_fn is None:
                write_json(out, {"error": "This request does not support evals"})
                continue
            n = len(spec.get("candidates", []))
            if used + n > budget:
                write_json(out, {"error": f"Eval budget exceeded: {used} used + {n} asked > {budget}"})
                continue
            try:
                result = eval_fn(spec)
                used += n
                result["evals_used"], result["evals_left"] = used, budget - used
            except Exception as exc:  # report to the agent, keep the experiment alive
                result = {"error": f"{type(exc).__name__}: {exc}"}
            write_json(out, result)
        return used

    # -- headless backend ---------------------------------------------------------------
    def _wait_for_limit(self, rid: str, rdir: Path, reset: float):
        """Usage limit hit: sleep until it resets, then rerun the same request."""
        if not self._resumable:  # the failed call may not have created the session
            self.session_id, self._session_started = str(uuid.uuid4()), False
        wake = reset + 60.0 if reset > time.time() else time.time() + float(self.cfg.limit_wait_s)
        n = len(list(rdir.glob("claude_output.limit*.txt")))
        os.replace(rdir / "claude_output.txt", rdir / f"claude_output.limit{n}.txt")
        stamp = dt.datetime.fromtimestamp(wake).strftime("%Y-%m-%d %H:%M")
        print(f"[AGENT] Usage limit hit on {rid}; sleeping until {stamp}, then retrying", flush=True)
        self._status("rate_limited", rid)
        while time.time() < wake:
            time.sleep(min(60.0, max(0.0, wake - time.time())))
        self._status("waiting", rid)
        return self._spawn_headless(rid, rdir)

    def headless_command(self, rid: str) -> list[str]:
        prompt = (PROMPT_DIR / "headless.md").read_text().format(bridge=self.root, request=rid, cli=CLI)
        cmd = shlex.split(self.cfg.claude_cmd) + ["-p", prompt]
        cmd += ["--allowedTools", *allowed_tools(self.root, extra=list(self.cfg.allowed_tools))]
        if self.cfg.model:
            cmd += ["--model", str(self.cfg.model)]
        if self.cfg.headless_max_turns:
            cmd += ["--max-turns", str(int(self.cfg.headless_max_turns))]
        if self.cfg.headless_lean:
            cmd += ["--tools", "Bash,Read,Grep,Glob,Edit", "--strict-mcp-config", "--disable-slash-commands"]
        if self.cfg.effort:
            cmd += ["--effort", str(self.cfg.effort)]
        if self.cfg.headless_resume:
            cmd += ["--resume", self.session_id] if self._session_started else ["--session-id", self.session_id]
        return cmd

    def _spawn_headless(self, rid: str, rdir: Path):
        cmd = self.headless_command(rid)
        log = open(rdir / "claude_output.txt", "w")
        try:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=os.getcwd()
            )
        except OSError as exc:
            log.write(f"Could not start {cmd[0]}: {exc}\n")
            log.close()
            print(f"[AGENT][WARN] Could not start {cmd[0]!r}: {exc}", flush=True)
            return None, None
        self._session_started = True
        return proc, log


_LIMIT_RE = re.compile(r"hit your .{0,40}limit", re.I)
_RESET_RE = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*([ap]m)(?:\s*\(([^)]+)\))?", re.I)


def usage_limit_reset(output: Path) -> float | None:
    """If claude's output says the usage limit was hit, the epoch time it resets (0.0 if unparsed); else None."""
    try:
        text = Path(output).read_text(errors="replace")[-4000:]
    except OSError:
        return None
    if not _LIMIT_RE.search(text):
        return None
    m = _RESET_RE.search(text)
    if not m:
        return 0.0
    hour, minute, ampm, tz = int(m.group(1)) % 12, int(m.group(2) or 0), m.group(3).lower(), m.group(4)
    hour += 12 if ampm == "pm" else 0
    try:
        from zoneinfo import ZoneInfo

        zone = ZoneInfo(tz) if tz else None
    except Exception:
        zone = None
    now = dt.datetime.now(zone) if zone else dt.datetime.now().astimezone()
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if at <= now:
        at += dt.timedelta(days=1)
    return at.timestamp()


def allowed_tools(bridge_root: Path, extra: list[str] | None = None) -> list[str]:
    """Tools the agent needs: the bridge CLI, reading code, and writing inside the bridge."""
    root = str(Path(bridge_root).resolve())
    return [
        "Bash(python -m wf_stfm_optim.claude_bridge:*)",
        "Read",
        "Grep",
        "Glob",
        f"Edit(/{root}/**)",  # Edit path rules cover every file-editing tool (Write too)
        *(extra or []),
    ]


_BRIDGES: dict[str, AgentBridge] = {}


def get_bridge(root, cfg) -> AgentBridge:
    """The optimizer and sampler of one run share a bridge (one agent, one queue)."""
    key = str(Path(root).resolve())
    if key not in _BRIDGES:
        _BRIDGES[key] = AgentBridge(key, cfg)
    return _BRIDGES[key]


def bridge_root(loop) -> Path:
    """``agent.bridge_dir`` or ``<run out_dir>/claude_bridge``."""
    agent = loop.cfg.agent
    return Path(agent.bridge_dir) if agent.bridge_dir else Path(loop.out_dir) / "claude_bridge"
