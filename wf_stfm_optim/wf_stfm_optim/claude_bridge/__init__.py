"""Bridge between STFM experiments and a coding agent (Claude Code) through files, no API calls.

Kept free of torch / wf_gym imports so the agent's CLI calls start fast.
"""

from wf_stfm_optim.claude_bridge.bridge import AgentBridge, allowed_tools, bridge_root, get_bridge

__all__ = ["AgentBridge", "allowed_tools", "bridge_root", "get_bridge"]
