"""A trained budget policy (``rl.hybrid.train_sample`` run directory) as an eval policy."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from wf_stfm_rl.eval.baselines import BudgetPolicy

# Config entries the policy's observations depend on: the eval env must use the trained values.
# Whole sections (optim, belief) rebuild the refit and population the policy saw (last_loss, spread).
FEATURE_KEYS = (
    "features.rhat",
    "features.rhat_members",
    "features.rhat_years",
    "season.K",
    "season.budget_choices",
    "reward.scale",
    "reward.cost",
    "optim",
    "belief",
)


def latest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(re.search(r"model_(\d+)", p.name).group(1)))
    if not ckpts:
        raise FileNotFoundError(f"No model_*.pt in {run_dir}")
    return ckpts[-1]


def train_config(run_dir: str | Path):
    return OmegaConf.load(Path(run_dir) / "configs" / "stfm_rl_config.yaml")


def feature_overrides(run_dir: str | Path) -> list[str]:
    """Dotlist overrides that make an eval config produce the observations the policy was trained on."""
    cfg = train_config(run_dir)
    out = []

    def emit(key, v):
        if isinstance(v, dict):
            for k2, v2 in v.items():
                emit(f"{key}.{k2}", v2)
        elif isinstance(v, list):
            out.append(f"{key}=[{','.join(str(x) for x in v)}]")
        else:
            out.append(f"{key}={'null' if v is None else v}")

    for key in FEATURE_KEYS:
        v = OmegaConf.select(cfg, key)
        emit(key, OmegaConf.to_container(v) if OmegaConf.is_config(v) else v)
    # Progress features are scaled by the training horizon (deployment may run longer)
    emit("season.feature_horizon", int(OmegaConf.select(cfg, "season.feature_horizon") or cfg.season.K))
    return out


class LearnedPolicy(BudgetPolicy):
    """``learned:<run_dir>[:<checkpoint.pt>][:sample]``: argmax of the actor's logits (``sample``:
    draw from them with a fixed seed)."""

    def __init__(self, spec: str, device: str = "cpu"):
        parts = spec.split(":")[1:]
        self.sample = "sample" in parts
        parts = [p for p in parts if p != "sample"]
        self.run_dir = Path(parts[0])
        self.ckpt = Path(parts[1]) if len(parts) > 1 else latest_checkpoint(self.run_dir)
        if not self.ckpt.is_absolute() and not self.ckpt.exists():
            self.ckpt = self.run_dir / self.ckpt
        self.name = f"learned:{self.run_dir.name}:{self.ckpt.stem}" + (":sample" if self.sample else "")
        self.device = device
        self.module = None
        self.gen = torch.Generator().manual_seed(0)

    def _build(self, env) -> None:
        from rsl_rl.modules import ActorCritic
        from rsl_rl.utils import resolve_obs_groups

        rl = yaml.safe_load(open(self.run_dir / "configs" / "rl_config.yaml"))["train_cfg"]
        pcfg = copy.deepcopy(rl["policy"])
        if pcfg.pop("class_name") != "ActorCritic":
            raise NotImplementedError("Only ActorCritic budget policies are supported")
        obs = env.get_observations()
        groups = resolve_obs_groups(obs, copy.deepcopy(rl["obs_groups"]), ["critic"])
        module = ActorCritic(obs, groups, env.num_actions, **pcfg)
        state = torch.load(self.ckpt, map_location=self.device, weights_only=False)["model_state_dict"]
        module.load_state_dict(state)
        self.module = module.to(self.device).eval()

    @torch.no_grad()
    def logits(self, env) -> torch.Tensor:
        if self.module is None:
            self._build(env)
        m = self.module
        obs = env.get_observations().to(self.device)
        return m.actor(m.actor_obs_normalizer(m.get_actor_obs(obs)))

    def indices(self, env) -> np.ndarray:
        """(E,) action indices (argmax, or sampled)."""
        logits = self.logits(env)
        if self.sample:
            idx = torch.multinomial(torch.softmax(logits, -1).cpu(), 1, generator=self.gen)[:, 0]
        else:
            idx = logits.argmax(-1)
        return idx.cpu().numpy()

    def __call__(self, env):
        """Season level: budgets (E,) from ``env.choices``."""
        return env.choices[self.indices(env)].astype(np.int64)
