"""Start an interactive Claude Code session that runs an STFM experiment through the bridge.

    python -m wf_stfm_optim.claude_bridge.launch -- \\
        python -m rl.stfm.run_stfm_optim --log_dir ... --crop_dir ... \\
        --config _config/_stfm_optim_config/claude_wsp.yaml

Everything after ``--`` is the experiment command. ``--out`` is added when missing (so
the bridge directory is known before the run starts), and ``agent.backend=interactive``
is appended. The session starts with a prompt that tells Claude to launch the command
in the background and serve the bridge until the run ends. Tool permissions are limited
to the bridge CLI, reading code, writing inside the bridge, and the experiment command.

For unattended runs (no terminal), run the experiment directly with
``agent.backend=headless``: it calls ``claude -p`` once per request.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
import time
from pathlib import Path

from wf_stfm_optim.claude_bridge.bridge import CLI, PROMPT_DIR, allowed_tools


def build(experiment: list[str], out: str | None = None, bridge_dir: str | None = None):
    """(command list for the experiment, bridge dir, prompt, allowed tools)."""
    cmd = list(experiment)
    if not cmd:
        raise SystemExit("Give the experiment command after --")
    if "--out" in cmd:
        out = cmd[cmd.index("--out") + 1]
    else:
        out = out or str(Path("_stfm_runs") / "claude" / time.strftime("%Y%m%d_%H%M%S"))
        cmd += ["--out", out]
    if bridge_dir:
        cmd.append(f"agent.bridge_dir={bridge_dir}")
    bridge = Path(bridge_dir or Path(out) / "claude_bridge").resolve()
    cmd = [c for c in cmd if not c.startswith("agent.backend=")] + ["agent.backend=interactive"]
    command = shlex.join(cmd) + f" > {shlex.quote(str(Path(out) / 'experiment.log'))} 2>&1"
    prompt = (PROMPT_DIR / "session.md").read_text().format(bridge=bridge, command=command, cli=CLI)
    tools = allowed_tools(bridge, extra=[f"Bash({shlex.join(cmd[:3])}:*)"])
    return cmd, out, bridge, prompt, tools


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit(__doc__)
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="Run output directory if the command has no --out")
    parser.add_argument("--bridge_dir", help="Bridge directory (default <out>/claude_bridge)")
    parser.add_argument("--claude", default="claude", help="Claude Code executable")
    parser.add_argument("--model", help="Model for the session")
    parser.add_argument("--dry_run", action="store_true", help="Print the claude command and exit")
    args = parser.parse_args(argv[:split])
    cmd, out, bridge, prompt, tools = build(argv[split + 1 :], args.out, args.bridge_dir)
    Path(out).mkdir(parents=True, exist_ok=True)

    # The prompt goes first: --allowedTools takes every following argument up to the next flag
    claude = shlex.split(args.claude) + [prompt, "--allowedTools", *tools]
    if args.model:
        claude += ["--model", args.model]
    print(f"[INFO][AGENT] Run directory {out}; bridge {bridge}")
    if args.dry_run:
        print(shlex.join(claude))
        return
    exe = shutil.which(claude[0])
    if exe is None:
        raise SystemExit(f"{claude[0]!r} not found; install Claude Code or pass --claude")
    os.execv(exe, claude)


if __name__ == "__main__":
    main()
