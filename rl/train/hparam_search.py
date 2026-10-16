"""
Hyperparameter search for RSL-RL PPO on the same environment used by ``rl.train``.

Uses Optuna (TPE) to optimize the important PPO hyperparameters from
``_config/_rl_config/rsl_config.yaml``. Each trial trains with ``build_env`` /
``build_runner_from_cfg`` and is scored by the mean of the last K
``Train/mean_reward`` TensorBoard values.

Usage:
    python3 -m rl.hparam_search
    python3 -m rl.hparam_search --n_trials 30 --num_iterations 300 --device cuda
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import statistics
from datetime import datetime
from pathlib import Path

import optuna
import torch
import yaml
from optuna.trial import TrialState
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rl.util import build_env, build_runner_from_cfg, load_rl_config

# Network width presets kept as tuples so Optuna can treat them categorically.
_HIDDEN_DIM_CHOICES = {
    "64_64": [64, 64],
    "128_64": [128, 64],
    "128_128": [128, 128],
    "256_128_64": [256, 128, 64],
    "256_256_128": [256, 256, 128],
    "512_256_128": [512, 256, 128],
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for RSL-RL PPO.")
    parser.add_argument(
        "--env_config",
        type=str,
        default="_config/_env_config/wofost.yaml",
        help="Path to the env OmegaConf config (same as used for training).",
    )
    parser.add_argument(
        "--rl_config",
        type=str,
        default="_config/_rl_config/rsl_config.yaml",
        help="Path to the base rsl_rl train_cfg yaml.",
    )
    parser.add_argument("--n_trials", type=int, default=20, help="Number of Optuna trials.")
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=200,
        help="Learning iterations per trial (shorter than full training is typical for search).",
    )
    parser.add_argument(
        "--metric_window",
        type=int,
        default=20,
        help="Average the last N Train/mean_reward points as the trial objective.",
    )
    parser.add_argument("--log_dir", type=str, default="hparam_search", help="Root directory for trial logs.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1, help="Base seed written into each trial config.")
    parser.add_argument(
        "--study_name",
        type=str,
        default="ppo_rsl_hparam",
        help="Optuna study name (also used for the SQLite storage file).",
    )
    parser.add_argument(
        "--storage",
        type=str,
        default=None,
        help="Optuna storage URL. Default: sqlite:///<log_dir>/<study_name>.db",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional wall-clock timeout for the whole study in seconds.",
    )
    return parser.parse_args()


def _suggest_hyperparameters(trial: optuna.Trial) -> dict:
    """Sample the PPO / runner / policy knobs that most affect RSL-RL training."""
    hidden_key = trial.suggest_categorical("hidden_dims", list(_HIDDEN_DIM_CHOICES.keys()))
    hidden_dims = _HIDDEN_DIM_CHOICES[hidden_key]

    return {
        "num_steps_per_env": trial.suggest_categorical("num_steps_per_env", [24, 48, 80, 128]),
        "algorithm": {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "clip_param": trial.suggest_float("clip_param", 0.1, 0.4),
            "entropy_coef": trial.suggest_float("entropy_coef", 1e-5, 1e-1, log=True),
            "gamma": trial.suggest_float("gamma", 0.95, 0.999),
            "lam": trial.suggest_float("lam", 0.8, 0.99),
            "desired_kl": trial.suggest_float("desired_kl", 0.001, 0.05, log=True),
            "max_grad_norm": trial.suggest_float("max_grad_norm", 0.1, 2.0),
            "value_loss_coef": trial.suggest_float("value_loss_coef", 0.25, 2.0),
            "num_learning_epochs": trial.suggest_int("num_learning_epochs", 2, 16),
            "num_mini_batches": trial.suggest_categorical("num_mini_batches", [32, 64, 128, 256]),
            "schedule": trial.suggest_categorical("schedule", ["adaptive", "fixed"]),
            "use_clipped_value_loss": trial.suggest_categorical("use_clipped_value_loss", [True, False]),
        },
        "policy": {
            "actor_hidden_dims": hidden_dims,
            "critic_hidden_dims": list(hidden_dims),
            "activation": trial.suggest_categorical("activation", ["elu", "relu", "tanh"]),
            "init_noise_std": trial.suggest_float("init_noise_std", 0.1, 2.0),
        },
    }


def _apply_overrides(base_cfg: dict, overrides: dict, seed: int, experiment_name: str) -> dict:
    """Deep-copy the base RSL config and apply sampled overrides."""
    cfg = copy.deepcopy(base_cfg)
    train_cfg = cfg["train_cfg"]

    train_cfg["seed"] = seed
    train_cfg["num_steps_per_env"] = overrides["num_steps_per_env"]
    train_cfg["runner"]["experiment_name"] = experiment_name
    train_cfg["runner"]["run_name"] = experiment_name

    train_cfg["algorithm"].update(overrides["algorithm"])
    train_cfg["policy"].update(overrides["policy"])
    return cfg


def _read_mean_reward(log_dir: str, window: int) -> float:
    """Return the mean of the last ``window`` Train/mean_reward TB scalars."""
    ea = EventAccumulator(log_dir)
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if "Train/mean_reward" not in tags:
        raise RuntimeError(f"No Train/mean_reward logged under {log_dir}")

    values = [e.value for e in ea.Scalars("Train/mean_reward")]
    if not values:
        raise RuntimeError(f"Train/mean_reward is empty under {log_dir}")

    recent = values[-window:] if window > 0 else values
    return float(statistics.mean(recent))


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _train_trial(
    *,
    env_config: str,
    rl_config: dict,
    trial_dir: Path,
    num_iterations: int,
    device: str,
    metric_window: int,
) -> float:
    env = None
    runner = None
    try:
        env = build_env(env_config, str(trial_dir))
        runner = build_runner_from_cfg(env, rl_config, log_dir=str(trial_dir), device=device)
        runner.learn(num_learning_iterations=num_iterations)
        return _read_mean_reward(str(trial_dir), metric_window)
    finally:
        del runner
        del env
        _cleanup_cuda()


def _write_results(study: optuna.Study, out_dir: Path) -> None:
    """Persist best params and a CSV of all completed trials."""
    best_path = out_dir / "best_params.yaml"
    with open(best_path, "w") as f:
        yaml.safe_dump(
            {
                "best_value": study.best_value,
                "best_trial": study.best_trial.number,
                "best_params": study.best_params,
            },
            f,
        )

    csv_path = out_dir / "trials.csv"
    rows = []
    for t in study.trials:
        if t.state != TrialState.COMPLETE:
            continue
        row = {"trial": t.number, "value": t.value, **t.params}
        rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Also dump a ready-to-use train_cfg snippet for the best trial.
    best_overrides = {
        "num_steps_per_env": study.best_params["num_steps_per_env"],
        "algorithm": {
            k: study.best_params[k]
            for k in (
                "learning_rate",
                "clip_param",
                "entropy_coef",
                "gamma",
                "lam",
                "desired_kl",
                "max_grad_norm",
                "value_loss_coef",
                "num_learning_epochs",
                "num_mini_batches",
                "schedule",
                "use_clipped_value_loss",
            )
        },
        "policy": {
            "actor_hidden_dims": _HIDDEN_DIM_CHOICES[study.best_params["hidden_dims"]],
            "critic_hidden_dims": list(_HIDDEN_DIM_CHOICES[study.best_params["hidden_dims"]]),
            "activation": study.best_params["activation"],
            "init_noise_std": study.best_params["init_noise_std"],
        },
    }
    with open(out_dir / "best_overrides.json", "w") as f:
        json.dump(best_overrides, f, indent=2)

    print(f"Best value: {study.best_value:.4f} (trial {study.best_trial.number})")
    print(f"Wrote {best_path}, {csv_path}, and best_overrides.json")


def main() -> None:
    args = _parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_dir = Path(args.log_dir) / f"{args.study_name}_{stamp}"
    study_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = load_rl_config(args.rl_config)
    storage = args.storage or f"sqlite:///{study_dir / (args.study_name + '.db')}"

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    def objective(trial: optuna.Trial) -> float:
        overrides = _suggest_hyperparameters(trial)
        trial_name = f"trial_{trial.number:04d}"
        trial_dir = study_dir / trial_name
        trial_dir.mkdir(parents=True, exist_ok=True)

        rl_config = _apply_overrides(
            base_cfg,
            overrides,
            seed=args.seed + trial.number,
            experiment_name=trial_name,
        )
        with open(trial_dir / "sampled_params.yaml", "w") as f:
            yaml.safe_dump({"trial": trial.number, "params": trial.params}, f)

        print(f"\n=== Trial {trial.number}: {trial.params} ===")
        score = _train_trial(
            env_config=args.env_config,
            rl_config=rl_config,
            trial_dir=trial_dir,
            num_iterations=args.num_iterations,
            device=args.device,
            metric_window=args.metric_window,
        )
        print(f"=== Trial {trial.number} score (mean last {args.metric_window} rewards): {score:.4f} ===")
        return score

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, catch=(Exception,))

    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No trials completed successfully; check trial logs for errors.")

    _write_results(study, study_dir)


if __name__ == "__main__":
    main()
