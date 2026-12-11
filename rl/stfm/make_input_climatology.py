"""Tables for the STFM input providers B (climatology) and D (uptake model), from the default domain.

    python3 -m rl.stfm.make_input_climatology \
        --log_dir _hpc_experiments/reduced_vars/idaho_lag0/default/stfm/20261126_172824

Runs the trained policy in its training (default) domain, true inputs, one season per training year
(``WConfig.year_range``, ``--episodes`` times: the policy samples its actions), and records what the
STFM is fed. Writes to ``--out`` (default ``_stfm_runs/_inputs/<lag>/<policy>/``):

    climatology.npz     mean (L, Vin): the mean of each input on each day of the season (option B)
                        std (L, Vin), input_vars, years, episodes
    uptake_model.yaml   UPT_NTOT, UPT_G50, UPT_W: least-squares fit of the logistic cumulative-uptake curve
                        of ``wf_gym.envs.stfm_inputs.uptake_model`` to every recorded season (option D's
                        starting values; tbase as given)
    fit.json            the fit's RMSE (cumulative and daily uptake) and the per-season totals

Only the default domain is used: the tables must not carry information about a shifted domain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from wf_gym.util import load_env
from wf_stfm_optim.data import rollout

from rl.eval.eval_util import best_checkpoint
from rl.util import load_policy, load_runner


def record(env, policy, years, input_vars) -> tuple[np.ndarray, np.ndarray]:
    """One season per env: true STFM inputs (D, E, Vin) and TEMP (D, E)."""
    base = env.unwrapped
    inputs, temp = [], []

    def hook(i, dates, drv):
        inputs.append(base.model.get_output(va=input_vars).cpu().numpy())
        temp.append(drv.TEMP.cpu().numpy())

    rollout(env, policy, years, hook)
    return np.stack(inputs), np.stack(temp)


def fit_uptake(uptake: np.ndarray, temp: np.ndarray, tbase: float, iters: int = 3000) -> tuple[dict, dict]:
    """Fit F(G) = NTOT sigmoid((G - G50) / W) to cumulative uptake, all seasons (columns) at once."""
    G = torch.as_tensor(np.cumsum(np.maximum(temp - tbase, 0.0), axis=0), dtype=torch.float64)
    C = torch.as_tensor(np.cumsum(uptake, axis=0), dtype=torch.float64)
    # Start: mean season total; GDD at half of each season's total; spread from the 10-90% GDD span
    half = [float(G[np.searchsorted(C[:, j].numpy(), C[-1, j].item() / 2), j]) for j in range(C.shape[1])]
    q10 = [float(G[np.searchsorted(C[:, j].numpy(), 0.1 * C[-1, j].item()), j]) for j in range(C.shape[1])]
    q90 = [float(G[np.searchsorted(C[:, j].numpy(), 0.9 * C[-1, j].item()), j]) for j in range(C.shape[1])]
    w0 = max((np.mean(q90) - np.mean(q10)) / (2 * np.log(9.0)), 1.0)
    p = torch.tensor([C[-1].mean().item(), float(np.mean(half)), np.log(w0)], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.05)
    scale = torch.tensor([1.0, 100.0, 1.0], dtype=torch.float64)  # G50 moves in GDD
    for _ in range(iters):
        opt.zero_grad()
        ntot, g50, w = p[0], p[1] * 1.0, torch.exp(p[2])
        loss = ((ntot * torch.sigmoid((G - g50) / w) - C) ** 2).mean()
        loss.backward()
        p.grad *= scale
        opt.step()
    ntot, g50, w = float(p[0]), float(p[1]), float(torch.exp(p[2]))
    Fc = ntot * torch.sigmoid((G - g50) / w)
    daily = torch.diff(Fc, dim=0, prepend=torch.zeros_like(Fc[:1]))
    stats = {
        "rmse_cumulative": float(((Fc - C) ** 2).mean().sqrt()),
        "rmse_daily": float(((daily - torch.as_tensor(uptake)) ** 2).mean().sqrt()),
        "season_totals": C[-1].tolist(),
        "gdd_at_half": half,
    }
    return {"UPT_NTOT": ntot, "UPT_G50": g50, "UPT_W": w}, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log_dir", required=True, help="Trained STFM policy run directory")
    ap.add_argument("--out", help="Output dir (default _stfm_runs/_inputs/<lag>/<policy>)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--tbase", type=float, default=0.0)
    ap.add_argument("--forecast_name", default="forecasting")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    out = Path(args.out or Path("_stfm_runs/_inputs") / log_dir.parts[-4] / log_dir.name)
    cfg = OmegaConf.load(log_dir / "configs" / "env_config.yaml")
    lo, hi = cfg.WConfig.year_range
    years = list(range(int(lo), int(hi) + 1))
    env, env_cfg = load_env(str(log_dir), len(years), OmegaConf.create({"EnvConfig": {"device": args.device}}))
    if env_cfg.FConfig[args.forecast_name].get("inputs"):
        raise SystemExit("The trained env config already sets FConfig inputs; expected true inputs")
    input_vars = list(env_cfg.FConfig[args.forecast_name].input_vars)
    runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
    policy = load_policy(runner, str(log_dir / best_checkpoint(str(log_dir))[0]), device=args.device)

    torch.manual_seed(0)
    runs = [record(env, policy, years, input_vars) for _ in range(args.episodes)]
    inputs = np.concatenate([r[0] for r in runs], axis=1)  # (D, E * episodes, Vin)
    temp = np.concatenate([r[1] for r in runs], axis=1)

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "climatology.npz",
        mean=inputs.mean(axis=1).astype(np.float32),
        std=inputs.std(axis=1).astype(np.float32),
        input_vars=np.array(input_vars),
        years=np.array(years),
        episodes=np.array(args.episodes),
    )
    params, stats = fit_uptake(inputs[:, :, input_vars.index("RNUPTAKE")], temp, args.tbase)
    with open(out / "uptake_model.yaml", "w") as f:
        yaml.safe_dump({**params, "tbase": args.tbase}, f, sort_keys=False)
    with open(out / "fit.json", "w") as f:
        json.dump({"log_dir": str(log_dir), "years": years, "episodes": args.episodes, **params, **stats}, f, indent=1)
    print(f"[INFO] {out}: climatology {inputs.shape[0]} days x {input_vars}; uptake fit {params}")
    print(
        f"[INFO] uptake fit RMSE cumulative {stats['rmse_cumulative']:.3f}, daily {stats['rmse_daily']:.4f}; "
        f"season totals {np.mean(stats['season_totals']):.2f} +- {np.std(stats['season_totals']):.2f}"
    )


if __name__ == "__main__":
    main()
