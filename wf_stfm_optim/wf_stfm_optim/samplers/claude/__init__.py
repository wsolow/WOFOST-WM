from wf_stfm_optim.samplers.claude.sampler import ClaudeAllocator, ClaudeSampler


def build_claude_sampler(score, cfg) -> ClaudeSampler:
    return ClaudeSampler(score, cfg)


__all__ = ["ClaudeAllocator", "ClaudeSampler", "build_claude_sampler"]
