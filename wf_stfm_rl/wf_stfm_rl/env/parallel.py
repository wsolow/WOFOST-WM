"""``SeasonVecEnv`` split across worker processes (CPU training).

The season env is overhead bound: every season, refit and potential steps a Python loop over
~250 days with small tensors, so one CPU thread is as fast as many and a GPU is slower than the
CPU. ``ParallelSeasonVecEnv`` therefore splits the E fields over N worker processes, each with
its own stack (env, control policy, STFM) and a ``SeasonVecEnv`` over its share of the fields.

Worker w runs ``season.stream = stream_offset + w``, so the workers draw different fields, costs,
years and seeds; the result equals N separate ``SeasonVecEnv`` built with those streams, field
for field (``tests/test_parallel.py``). Observations, rewards and dones are concatenated in
worker order; ``extras["log"]`` is averaged over workers (weighted by their field counts,
wall-clock ``/time/*`` entries take the slowest worker) and ``extras["season"]`` lists are
concatenated.

``factory(cfg)`` builds one worker's env from a config with ``season.num_fields`` and
``season.stream`` already set. It must be picklable (a module-level function, or a
``functools.partial`` of one): workers start with ``spawn``.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from collections.abc import Callable

import numpy as np
import torch
from omegaconf import OmegaConf
from rsl_rl.env import VecEnv
from tensordict import TensorDict


def _to_numpy(obs: TensorDict) -> dict:
    return {k: v.detach().cpu().numpy() for k, v in obs.items()}


def _worker(conn, factory: Callable, cfg_dict: dict, threads: int) -> None:
    try:
        torch.set_num_threads(int(threads))
        env = factory(OmegaConf.create(cfg_dict))
        conn.send(("ready", {"num_actions": env.num_actions, "max_episode_length": env.max_episode_length}))
        while True:
            cmd, arg = conn.recv()
            if cmd == "obs":
                conn.send(("ok", _to_numpy(env.get_observations())))
            elif cmd == "step":
                obs, rew, done, extras = env.step(torch.as_tensor(arg))
                keep = {k: extras[k] for k in ("log", "season", "episode_end") if k in extras}
                conn.send(("ok", (_to_numpy(obs), rew.cpu().numpy(), done.cpu().numpy(), keep)))
            elif cmd == "close":
                conn.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown command {cmd!r}")
    except Exception:  # noqa: BLE001: the parent re-raises with the worker's traceback
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def split_fields(E: int, n: int) -> list[int]:
    """Fields per worker: ``E`` as even as possible over ``n`` workers."""
    if not 1 <= n <= E:
        raise ValueError(f"Need 1 <= workers <= num_fields, got {n} workers for {E} fields")
    return [len(a) for a in np.array_split(np.arange(E), n)]


def merge_extras(parts: list[dict], sizes: list[int]) -> dict:
    """Worker extras -> one: logs averaged (weighted by fields; ``/time/*`` the max), season lists concatenated."""
    out: dict = {}
    logs = [p["log"] for p in parts if "log" in p]
    if logs:
        w = np.asarray(sizes[: len(logs)], dtype=np.float64)
        out["log"] = {
            k: (
                float(np.max([lg[k] for lg in logs]))
                if k.startswith("/time/")
                else float(np.average([lg[k] for lg in logs], weights=w))
            )
            for k in logs[0]
        }
    seasons = [p["season"] for p in parts if "season" in p]
    if seasons:
        merged = {}
        for k, v in seasons[0].items():
            if isinstance(v, list):
                merged[k] = [x for s in seasons for x in s[k]]
            elif isinstance(v, dict):  # seconds: the slowest worker
                merged[k] = {kk: max(s[k][kk] for s in seasons) for kk in v}
            else:
                merged[k] = v
        out["season"] = merged
    ends = [p["episode_end"] for p in parts if "episode_end" in p]
    if ends:
        out["episode_end"] = {k: np.concatenate([e[k] for e in ends]) for k in ends[0]}
    return out


class ParallelSeasonVecEnv(VecEnv):
    def __init__(
        self,
        factory: Callable,
        cfg,
        num_workers: int,
        device: str = "cpu",
        threads_per_worker: int = 1,
        stream_offset: int = 0,
    ):
        self.cfg = cfg
        self.E = int(cfg.season.num_fields)
        self.sizes = split_fields(self.E, int(num_workers))
        self.num_envs = self.E
        self.device = torch.device(device)
        self.episode_length_buf = torch.zeros(self.E, dtype=torch.long, device=self.device)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        self.closed = False
        base = OmegaConf.to_container(cfg, resolve=True)
        for w, size in enumerate(self.sizes):
            wcfg = OmegaConf.to_container(
                OmegaConf.merge(base, {"season": {"num_fields": size, "stream": int(stream_offset) + w}}), resolve=True
            )
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, factory, wcfg, threads_per_worker), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        metas = [self._recv(c) for c in self.conns]
        self.num_actions = metas[0]["num_actions"]
        self.max_episode_length = metas[0]["max_episode_length"]

    def _recv(self, conn):
        status, payload = conn.recv()
        if status == "error":
            self.close()
            raise RuntimeError(f"Season env worker failed:\n{payload}")
        return payload

    def _obs(self, parts: list[dict]) -> TensorDict:
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        return TensorDict({k: T(np.concatenate([p[k] for p in parts])) for k in parts[0]}, batch_size=[self.E])

    def get_observations(self) -> TensorDict:
        for c in self.conns:
            c.send(("obs", None))
        return self._obs([self._recv(c) for c in self.conns])

    def step(self, actions):
        a = torch.as_tensor(actions).detach().cpu().numpy()
        bounds = np.cumsum([0] + self.sizes)
        for c, lo, hi in zip(self.conns, bounds[:-1], bounds[1:]):
            c.send(("step", a[lo:hi]))
        results = [self._recv(c) for c in self.conns]
        obs = self._obs([r[0] for r in results])
        rewards = torch.as_tensor(np.concatenate([r[1] for r in results]), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(np.concatenate([r[2] for r in results]), dtype=torch.float32, device=self.device)
        self.episode_length_buf = torch.where(
            dones > 0, torch.zeros_like(self.episode_length_buf), self.episode_length_buf + 1
        )
        return obs, rewards, dones, merge_extras([r[3] for r in results], self.sizes)

    def close(self) -> None:
        if getattr(self, "closed", True):
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(("close", None))
                c.recv()
            except (BrokenPipeError, EOFError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
