"""Roll out a policy in a crop domain and save daily trajectories for STFM fitting.

    python -m rl.eval.gen_data \
      --log_dir _experiments/.../stfm/nitro/20261103_162732 \
      --crop_dir _config/_crop_config/nitro_mod --ys 2011 --ye 2015

One parallel env per year in ``[ys, ye]``. The true WOFOST model runs with the
``MParams`` of ``<crop_dir>/wheat.yaml``. ``--policy_fparams`` picks whether the
policy's own STFM (if it has one) acts with its trained FParams (``mparams``) or with
the crop_dir STFM FParams (``both``); this only changes which actions get taken.

Saved variables are read straight from the true model and the weather provider, not
from the policy observation, so they don't need to be in ``WConfig.crop_output``.
Recording is daily (via ``BaseEnv.day_callback``), whatever ``action_interval`` is.

Arrays in the ``.npz`` (D days, S policy steps, E years/envs; with
``--num_episodes > 1`` every array except the metadata gets a leading episode axis):

* ``crop``             (D, E, Vc) true-model variables after integrating each day
* ``crop_vars``        (Vc,)
* ``init_crop``        (E, Vc)    state right after reset, before day 0
* ``weather``          (D, E, Vw) daily drivers (all of ``WConfig.weather_input``)
* ``weather_vars``     (Vw,)
* ``actions_applied``  (D, E, 4)  N, P, K [kg/ha], W [cm] applied before that day
                                  (the lagged, executed action; zeros mid-step)
* ``step_start``       (D,)       True on days where the env called ``apply_action``.
                                  A replay must call ``apply_action`` on exactly these
                                  days: models keep the last applied supply until the next call.
* ``dates``            (D, E)     ISO date strings
* ``years``            (E,)
* ``rewards``          (S, E)
* ``actions_chosen``   (S, E, 4)  amounts the policy picked at each step
* ``meta``             JSON string: provenance plus the resolved MParams/FParams
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from wf_gym.policies.policy import create_policy
from wf_gym.util import load_env

from rl.eval.eval_new_domain import STFM, domain_overrides
from rl.eval.eval_util import add_common_eval_args, best_checkpoint
from rl.util import load_policy, load_runner

# True-model inputs and outputs of each STFM (as in the reference env configs).
STFM_IO = {
    "nitro": (["DTSR", "RNUPTAKE", "RPUPTAKE", "RKUPTAKE"], ["NAVAIL"]),
    "water": (["TRA", "EVWMX", "EVSMX", "RD"], ["SM"]),
    "pheno": ([], ["DVS"]),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log_dir", required=True, help="Saved training run directory")
    parser.add_argument("--checkpoint", help="Checkpoint filename in --log_dir (default: best logged reward)")
    parser.add_argument("--crop_dir", required=True, help="Crop config directory, e.g. _config/_crop_config/nitro_mod")
    parser.add_argument(
        "--stfm", choices=sorted(STFM), help="STFM file for --policy_fparams both (default: from log_dir)"
    )
    parser.add_argument(
        "--policy_fparams",
        choices=("mparams", "both"),
        default="mparams",
        help="mparams: policy's STFM keeps trained FParams; both: uses crop_dir FParams",
    )
    parser.add_argument("--vars", nargs="*", default=[], help="Extra true-model variables to save")
    parser.add_argument("--out", help="Output .npz (default: _data/<crop_dir>/<stfm>/<run>_<ys>-<ye>.npz)")
    add_common_eval_args(parser)
    return parser.parse_args()


def _dedupe(names) -> list[str]:
    return list(dict.fromkeys(names))


@torch.no_grad()
def collect_episode(env, policy, years: tuple[int, int], crop_vars, weather_vars, max_steps: int) -> dict:
    base = env.unwrapped
    days = {"crop": [], "weather": [], "actions_applied": [], "dates": [], "step_start": []}

    def record(day_in_step, dates, drv):
        days["crop"].append(base.model.get_output(va=crop_vars).cpu().numpy())
        days["weather"].append(torch.stack([getattr(drv, k) for k in weather_vars], dim=-1).cpu().numpy())
        applied = base._last_executed_amounts
        days["actions_applied"].append(
            applied.cpu().numpy() if day_in_step == 0 else np.zeros(applied.shape, dtype=np.float32)
        )
        days["step_start"].append(day_in_step == 0)
        days["dates"].append(np.datetime_as_string(np.asarray(dates, dtype="datetime64[D]")))

    env.reset(years)
    # Same policy reset as rl.util.run_episode_with_years
    policy_module = getattr(policy, "__self__", None)
    if policy_module is not None and hasattr(policy_module, "reset"):
        policy_module.reset()
    if hasattr(policy, "reset"):
        policy.reset()

    init_crop = base.model.get_output(va=crop_vars).cpu().numpy()
    obs = env.get_observations()
    rewards, actions_chosen = [], []
    base.day_callback = record
    try:
        for _ in range(max_steps):
            action = policy(obs)
            obs, rew, dones, _ = env.step(action, auto_reset=False)
            # Keep the final step: it holds the end-of-season state.
            rewards.append(rew.cpu().numpy())
            actions_chosen.append(base.true_action(action).cpu().numpy())
            if bool(torch.as_tensor(dones).any()):
                break
    finally:
        base.day_callback = None

    out = {k: np.stack(v) for k, v in days.items()}
    out["init_crop"] = init_crop
    out["rewards"] = np.stack(rewards)
    out["actions_chosen"] = np.stack(actions_chosen)
    return out


def main() -> None:
    args = parse_args()
    log_dir, crop_dir = Path(args.log_dir), Path(args.crop_dir)
    if not log_dir.is_dir():
        raise SystemExit(f"Not a directory: {log_dir}")
    if not (crop_dir / "wheat.yaml").is_file():
        raise SystemExit(f"Missing wheat.yaml in {crop_dir}")
    if args.ye < args.ys:
        raise SystemExit("--ye must be >= --ys")

    stfm = args.stfm or log_dir.parent.name
    if args.policy_fparams == "both" and stfm not in STFM:
        raise SystemExit(f"Cannot infer STFM from {log_dir}; pass --stfm")

    years = np.arange(args.ys, args.ye + 1)
    override = domain_overrides(crop_dir, stfm, args.policy_fparams)
    override = OmegaConf.merge(override, OmegaConf.create({"EnvConfig": {"device": args.device}}))
    env, env_cfg = load_env(str(log_dir), len(years), override)

    checkpoint = None
    if args.rl:
        checkpoint = args.checkpoint or best_checkpoint(str(log_dir))[0]
        print(f"[INFO][DATA] Using checkpoint {checkpoint}")
        runner = load_runner(env, str(log_dir / "configs" / "rl_config.yaml"), device=args.device)
        policy = load_policy(runner, str(log_dir / checkpoint), device=args.device)
    else:
        policy = create_policy(args.sp, env, env_cfg)

    crop_vars = _dedupe(
        list(env_cfg.WConfig.crop_output) + [v for ins, outs in STFM_IO.values() for v in ins + outs] + args.vars
    )
    weather_vars = list(env_cfg.WConfig.weather_input)
    env.unwrapped.model.get_output(va=crop_vars)  # fail fast on unknown names
    missing = [k for k in weather_vars if not hasattr(env.unwrapped._drv, k)]
    if missing:
        raise SystemExit(f"Weather drivers not available: {missing}")

    episodes = []
    for ep in range(args.num_episodes):
        data = collect_episode(env, policy, (args.ys, args.ye), crop_vars, weather_vars, args.max_steps)
        print(
            f"[INFO][DATA] Episode {ep}: {data['crop'].shape[0]} days, {data['rewards'].shape[0]} steps, "
            f"reward={data['rewards'].sum(axis=0).mean():.2f}"
        )
        episodes.append(data)
    if len(episodes) == 1:
        arrays = episodes[0]
    else:
        arrays = {k: np.stack([ep[k] for ep in episodes]) for k in episodes[0]}

    meta = {
        "log_dir": str(log_dir),
        "checkpoint": checkpoint,
        "policy": "rl" if args.rl else args.sp,
        "crop_dir": str(crop_dir),
        "stfm": stfm,
        "policy_fparams": args.policy_fparams,
        "action_interval": int(env_cfg.EnvConfig.action_interval),
        "lag_time": int(env_cfg.EnvConfig.lag_time),
        "fert_amount": float(env_cfg.EnvConfig.fert_amount),
        "irrig_amount": float(env_cfg.EnvConfig.irrig_amount),
        "start_month": int(env_cfg.WConfig.start_month),
        "start_day": int(env_cfg.WConfig.start_day),
        "latitude": float(env_cfg.WConfig.latitude),
        "longitude": float(env_cfg.WConfig.longitude),
        "MParams": OmegaConf.to_container(env_cfg.MParams, resolve=True),
        "FParams": OmegaConf.to_container(env_cfg.FParams, resolve=True),
        "FConfig": OmegaConf.to_container(env_cfg.FConfig, resolve=True),
    }

    out = (
        Path(args.out)
        if args.out
        else Path("_data")
        / crop_dir.name
        / stfm
        / f"{log_dir.parent.parent.name}_{log_dir.parent.name}_{log_dir.name}_{args.ys}-{args.ye}.npz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **arrays,
        crop_vars=np.array(crop_vars),
        weather_vars=np.array(weather_vars),
        years=years,
        meta=np.array(json.dumps(meta)),
    )
    print(f"[INFO][DATA] Wrote {out}")


if __name__ == "__main__":
    main()
