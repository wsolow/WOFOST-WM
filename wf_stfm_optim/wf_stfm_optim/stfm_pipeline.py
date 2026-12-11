"""Active STFM learning loop: interact, sample, refit, and evaluate every K episodes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from wf_stfm_optim.data import StfmDataset
from wf_stfm_optim.data.data_correction import build_corrector
from wf_stfm_optim.data.dataset_noise import build_noise
from wf_stfm_optim.env import StfmEnv
from wf_stfm_optim.optim.optimizers.base import StfmOptimizer
from wf_stfm_optim.samplers.base import Sampler


class RunLogger:
    """JSONL records plus TensorBoard scalars."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = open(self.out_dir / "metrics.jsonl", "a")
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(self.out_dir))
        except ImportError:
            self.tb = None

    def log(self, kind: str, step: int, record: dict) -> None:
        self.jsonl.write(json.dumps({"kind": kind, "episode": step, **record}) + "\n")
        self.jsonl.flush()
        if self.tb is not None:
            for k, v in record.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    self.tb.add_scalar(f"{kind}/{k}", v, step)

    def close(self) -> None:
        self.jsonl.close()
        if self.tb is not None:
            self.tb.close()


class StfmLoop:
    def __init__(
        self,
        online: StfmEnv,
        evaluator: StfmEnv,
        policy,
        dataset: StfmDataset,
        optimizer: StfmOptimizer,
        sampler: Sampler,
        cfg,
        theta0: np.ndarray,
        out_dir: str,
        theta_true: np.ndarray | None = None,
    ):
        self.online, self.evaluator = online, evaluator
        self.policy = policy
        self.dataset = dataset
        self.optimizer = optimizer
        self.sampler = sampler
        self.cfg = cfg
        self.theta0 = np.asarray(theta0, dtype=np.float64)
        self.theta_true = theta_true
        self.noise = build_noise(cfg.noise)
        self.corrector = build_corrector(cfg.loop.correct_state)
        self.logger = RunLogger(out_dir)
        self.out_dir = Path(out_dir)
        self.space = online.space
        self.sim = online.sim
        # Components that need the run (e.g. the claude optimizer / sampler: bridge dir, dataset)
        for part in (optimizer, sampler):
            attach = getattr(part, "attach", None)
            if callable(attach):
                attach(self)

    def _param_error(self, theta) -> float:
        if self.theta_true is None:
            return float("nan")
        diff = np.asarray(theta) - self.theta_true
        if np.isnan(self.theta_true).any():  # input-model coordinates (option D) have no true value
            return float(np.sqrt(np.nanmean(diff**2)))
        return float(np.sqrt(np.mean(diff**2)))

    def _online_years(self) -> list[int]:
        lo, hi = self.online.base.year_range
        excluded = self.dataset.years
        pool = [y for y in range(int(lo), int(hi) + 1) if y not in excluded]
        if len(pool) < self.online.num_envs:
            raise ValueError(f"Only {len(pool)} online years left in [{lo}, {hi}] after excluding history years")
        return pool

    def _evaluate(self, episode: int, theta) -> None:
        lo, hi = self.cfg.loop.eval_years
        t0 = time.time()
        metrics = self.evaluator.evaluate(self.policy, list(range(lo, hi + 1)), self.cfg.loop.eval_episodes, theta)
        metrics["param_error"] = self._param_error(theta)
        metrics["seconds"] = time.time() - t0
        self.logger.log("eval", episode, metrics)
        print(
            f"[EVAL][{episode:4d}] profit {metrics['profit']:9.2f} (+-{metrics['profit_std']:.2f})  "
            + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items() if k.startswith("forecast_rmse"))
            + f"  param_err {metrics['param_error']:.4f}",
            flush=True,
        )

    def run(self) -> np.ndarray:
        cfg = self.cfg.loop
        rng = np.random.default_rng(cfg.seed)
        OmegaConf.save(self.cfg, self.out_dir / "stfm_config.yaml")

        self.optimizer.initialize(self.theta0)
        theta = self.theta0
        if len(self.dataset):
            t0 = time.time()
            theta = self.optimizer.fit(self.sim, self.dataset, theta)
            info = self.optimizer.last_info | {"seconds": time.time() - t0, "param_error": self._param_error(theta)}
            self.logger.log("history_fit", 0, info)
            print(f"[FIT][   0] history ({self.dataset.num_observed} samples): {info}", flush=True)
        self._evaluate(0, theta)

        pool = self._online_years()
        for ep in range(1, cfg.num_episodes + 1):
            t0 = time.time()
            years = rng.choice(pool, size=self.online.num_envs, replace=False).tolist()
            self.online.set_stfm_params(theta)
            particles = (
                self.optimizer.particles(self.cfg.sampler.num_particles) if self.sampler.needs_particles else None
            )
            traj = self.online.run_episode(self.policy, years, self.sampler, particles, self.noise, self.corrector)
            self.dataset.add(traj)
            t_fit = time.time()
            theta = self.optimizer.fit(self.sim, self.dataset, theta)
            record = {
                "years": years,
                "samples": int(traj.obs_mask.sum()),
                "samples_per_env": traj.obs_mask.sum(axis=0).tolist(),
                "sample_days": [np.flatnonzero(traj.obs_mask[:, e]).tolist() for e in range(traj.num_seasons)],
                "profit": float(traj.profits.sum(axis=0).mean()),
                "total_samples": self.dataset.num_observed,
                "planned_oracle": traj.meta.get("planned_oracle", False),
                "param_error": self._param_error(theta),
                "fit_seconds": time.time() - t_fit,
                "seconds": time.time() - t0,
                **{f"fit_{k}": v for k, v in self.optimizer.last_info.items()},
            }
            self.logger.log("episode", ep, record)
            print(
                f"[EP ][{ep:4d}] years {years} samples {record['samples']} profit {record['profit']:.2f} "
                f"fit_loss {record.get('fit_loss', float('nan')):.5f} param_err {record['param_error']:.4f} "
                f"({record['seconds']:.0f}s)",
                flush=True,
            )
            if ep % cfg.eval_every == 0:
                self._evaluate(ep, theta)

        with open(self.out_dir / "final_params.json", "w") as f:
            json.dump(self.space.to_dict(theta), f, indent=2)
        np.save(self.out_dir / "final_theta.npy", theta)
        self.dataset.save(str(self.out_dir / "dataset.npz"))
        self.logger.close()
        return theta
