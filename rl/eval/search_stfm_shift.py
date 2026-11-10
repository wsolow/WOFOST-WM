"""Search for crop-parameter shifts where an updated STFM pays off.

    python -m rl.eval.search_stfm_shift --exp_dir _experiments/daily/default/idaho_lag7 --stfm nitro

A candidate shift changes the same parameters in the WOFOST ``MParams`` and in the
FParams of one STFM (``nitro``, ``pheno`` or ``water``), exactly like the hand-made
``mod_*`` crop configs. For every candidate the script evaluates, in the shifted domain:

* ``base/nitro`` and ``forecast/nitro`` agents (no STFM to update)
* ``stfm/<stfm>`` agents with stale FParams (``mparams``) and updated FParams (``both``)

and compares them with the same agents on their training domain. A shift is a
success when base and forecast lose reward, the updated STFM beats the stale one,
and the updated STFM beats base and forecast.

``--save <name> --candidate <cand>`` writes a full crop config directory
(``wheat.yaml`` plus the three STFM files) to ``_config/_crop_config/<name>``,
editing values in place so comments and formatting are kept.
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rl.eval.eval_util import add_common_eval_args, discover_run_groups, evaluate_many, resolve_checkpoints

STFM_FILES = {
    "nitro": "wheat_nitrogen.yaml",
    "pheno": "wheat_phenology.yaml",
    "water": "wheat_waterbalance.yaml",
}

# Candidate shifts. Each maps parameter -> new value, applied to MParams and to the
# FParams of the matching STFM wherever the parameter exists.
CANDIDATES = {
    "nitro": {
        # Same values as _config/_crop_config/mod_3 (sanity check against eval_new_domain).
        "mod3_reference": {"NMAX": 5.0, "NTHRESH": 5.0, "DVS_NPK_STOP": 1.625, "RNSOILMAX": 20, "RPSOILMAX": 1},
        # Fertilizer reaches the available pool slowly: NAVAIL keeps rising for days
        # after an application, so a 7-day look-ahead matters under a 7-day lag.
        "slow_absorb": {"RNABSORPTION": 0.15},
        "very_slow_absorb": {"RNABSORPTION": 0.07},
        # Hard cap on the daily surface -> available transfer.
        "rate_limit": {"RNSOILMAX": 3},
        # Lower ceiling on available N.
        "low_cap": {"NMAX": 10.0},
        # More surface N lost to runoff after rain.
        "runoff": {"RNPKRUNOFF": [0.0, 0.0, 0.01, 0.1, 0.5, 0.3, 1.0, 0.5, 5.0, 0.8]},
        "slow_absorb_runoff": {
            "RNABSORPTION": 0.15,
            "RNPKRUNOFF": [0.0, 0.0, 0.01, 0.1, 0.5, 0.3, 1.0, 0.5, 5.0, 0.8],
        },
        "slow_absorb_low_cap": {"RNABSORPTION": 0.15, "NMAX": 10.0},
        "rate_limit_low_cap": {"RNSOILMAX": 3, "NMAX": 10.0},
        # Round 2: the STFM look-ahead sees future rain, so runoff of surface N is
        # information only an updated STFM carries. Vary runoff strength and how long
        # fertilizer sits on the surface (absorption).
        "heavy_runoff": {"RNPKRUNOFF": [0.0, 0.0, 0.01, 0.2, 0.5, 0.5, 1.0, 0.7, 5.0, 0.95]},
        "mid_absorb_runoff": {
            "RNABSORPTION": 0.25,
            "RNPKRUNOFF": [0.0, 0.0, 0.01, 0.1, 0.5, 0.3, 1.0, 0.5, 5.0, 0.8],
        },
        "mid_absorb_heavy_runoff": {
            "RNABSORPTION": 0.3,
            "RNPKRUNOFF": [0.0, 0.0, 0.01, 0.2, 0.5, 0.5, 1.0, 0.7, 5.0, 0.95],
        },
        "slow_absorb_heavy_runoff": {
            "RNABSORPTION": 0.15,
            "RNPKRUNOFF": [0.0, 0.0, 0.01, 0.2, 0.5, 0.5, 1.0, 0.7, 5.0, 0.95],
        },
        "runoff_rate_limit": {
            "RNSOILMAX": 5,
            "RNPKRUNOFF": [0.0, 0.0, 0.01, 0.1, 0.5, 0.3, 1.0, 0.5, 5.0, 0.8],
        },
    },
    "pheno": {
        # Moderate development-rate shifts (mod_1 was so strong every agent collapsed).
        "fast_veg": {"TSUM1": 400},
        "slow_veg": {"TSUM1": 700},
        "fast_rep": {"TSUM2": 950},
        "fast_season": {"TSUM1": 450, "TSUM2": 1000},
        # Weaker photoperiod brake -> faster vegetative development.
        "short_day": {"DLO": 14.0},
        # Stronger photoperiod brake -> slower vegetative development.
        "long_day": {"DLO": 19.0},
        # More vernalisation required -> delayed development.
        "vern_more": {"VERNSAT": 70.0, "VERNBASE": 14.0},
        "vern_less": {"VERNSAT": 30.0, "VERNBASE": 6.0},
        # Round 2: true DVS is already observed, so a stale DVS forecast only misleads when
        # its accumulated drift is large. Move anthesis while keeping total thermal time
        # (TSUM1 + TSUM2 = 1737) so season length and yield potential stay similar.
        "early_anthesis": {"TSUM1": 420, "TSUM2": 1317},
        "very_early_anthesis": {"TSUM1": 340, "TSUM2": 1397},
        "late_anthesis": {"TSUM1": 680, "TSUM2": 1057},
        # Delayed emergence: the stale STFM emerges (and starts development) too early.
        "late_emergence": {"TSUMEM": 220},
        "late_emergence_early_anthesis": {"TSUMEM": 220, "TSUM1": 420, "TSUM2": 1317},
        "mild_fast_season": {"TSUM1": 500, "TSUM2": 1100},
        # Round 3: the pheno agent reacts strongly to its DVS forecast, but development-rate
        # shifts only open a small stale-vs-true DVS gap. Emergence timing shifts the whole
        # DVS curve; later emergence lengthened the season (helped everyone), so go earlier.
        "early_emergence": {"TSUMEM": 60},
        "very_early_emergence": {"TSUMEM": 30},
        "early_emergence_cold": {"TSUMEM": 60, "TBASEM": -3.0},
        "quick_emergence": {"TSUMEM": 60, "DTBEM": 1},
    },
    "water": {
        # Less plant-available water (field capacity minus wilting point 0.16 -> 0.08).
        "low_awc": {"SMFCF": 0.42, "SMW": 0.34, "SMLIM": 0.40},
        "high_wilt": {"SMW": 0.36, "SMLIM": 0.40},
        "low_fc": {"SMFCF": 0.40},
        # Fast drainage out of the root zone.
        "fast_drain": {"KSUB": 1.5, "SOPE": 1.5},
        # Shallow soil limits the rooted water store.
        "shallow": {"RDMSOL": 60.0},
        "dry_start": {"WAV": 0.2},
        "low_awc_drain": {"SMFCF": 0.42, "SMW": 0.34, "SMLIM": 0.40, "KSUB": 1.0, "SOPE": 1.0},
        "shallow_low_fc": {"RDMSOL": 60.0, "SMFCF": 0.40},
        # Round 2: the SM look-ahead sees future rain; smaller, leakier water stores make
        # the 7-day SM trajectory (and so irrigation timing under a 7-day lag) matter more.
        "very_shallow": {"RDMSOL": 45.0},
        "shallow_low_awc": {"RDMSOL": 60.0, "SMFCF": 0.42, "SMW": 0.34, "SMLIM": 0.40},
        "shallow_drain": {"RDMSOL": 60.0, "KSUB": 1.0, "SOPE": 1.0},
        "low_awc_low_fc": {"SMFCF": 0.40, "SMW": 0.33, "SMLIM": 0.38},
        "mid_shallow_low_awc": {"RDMSOL": 80.0, "SMFCF": 0.42, "SMW": 0.34, "SMLIM": 0.40},
        # Field capacity is what separates stale from updated SM forecasts (rooting depth
        # alone barely changes the forecast), so push SMFCF further.
        "very_low_fc": {"SMFCF": 0.38},
        "low_fc_drain": {"SMFCF": 0.40, "KSUB": 1.0, "SOPE": 1.0},
    },
}


def _section_keys(path: Path, section: str) -> set:
    return set(OmegaConf.load(path)[section].keys())


def build_overrides(base_crop_dir: Path, stfm: str, shift: dict) -> tuple:
    """Return (mparams_override, both_override) for a shift."""
    m_keys = _section_keys(base_crop_dir / "wheat.yaml", "MParams")
    f_keys = _section_keys(base_crop_dir / STFM_FILES[stfm], "FParams")
    unknown = [k for k in shift if k not in m_keys and k not in f_keys]
    if unknown:
        raise ValueError(f"Parameters not in MParams or {stfm} FParams: {unknown}")
    mparams = {"MParams": {k: v for k, v in shift.items() if k in m_keys}}
    fparams = {"FParams": {"forecasting": {k: v for k, v in shift.items() if k in f_keys}}}
    return OmegaConf.create(mparams), OmegaConf.create({**mparams, **fparams})


def _summ(results: list) -> dict:
    arr = np.asarray(results, dtype=float)
    mean = np.nanmean(arr, axis=0)
    return {
        "max_yield": float(mean[0]),
        "reward": float(mean[1]),
        "n_applied": float(mean[2]),
        "w_applied": float(mean[3]),
        "per_seed_reward": [float(x) for x in arr[:, 1]],
    }


def score(train: dict, shifted: dict) -> dict:
    """Criteria on mean reward."""
    d_base = shifted["base"]["reward"] - train["base"]["reward"]
    d_fcst = shifted["forecast"]["reward"] - train["forecast"]["reward"]
    gain = shifted["stfm_both"]["reward"] - shifted["stfm_mparams"]["reward"]
    margin = shifted["stfm_both"]["reward"] - max(shifted["base"]["reward"], shifted["forecast"]["reward"])
    seed_gain = [
        b - m for b, m in zip(shifted["stfm_both"]["per_seed_reward"], shifted["stfm_mparams"]["per_seed_reward"])
    ]
    ok = d_base < 0 and d_fcst < 0 and gain > 0 and margin > 0
    return {
        "d_base": d_base,
        "d_forecast": d_fcst,
        "stfm_gain": gain,
        "stfm_margin": margin,
        "seed_gain": seed_gain,
        "success": bool(ok),
        "robust": bool(ok and all(g > 0 for g in seed_gain)),
        "objective": float(min(gain, margin)) if d_base < 0 and d_fcst < 0 else float("-inf"),
    }


def _group(groups: dict, suffix: str) -> tuple:
    for parent, runs in groups.items():
        if Path(parent).parts[-2:] == tuple(suffix.split("/")):
            return parent, runs
    raise ValueError(f"No run group ending in {suffix}")


def run_search(args) -> None:
    exp_dir, base_crop_dir = Path(args.exp_dir), Path(args.base_crop_dir)
    groups = discover_run_groups([str(exp_dir)])
    sets = {
        "base": _group(groups, "base/nitro")[1],
        "forecast": _group(groups, "forecast/nitro")[1],
        "stfm": _group(groups, f"stfm/{args.stfm}")[1],
    }
    ckpts = {k: resolve_checkpoints(v, [None] * len(v)) for k, v in sets.items()}
    out = Path(args.out or exp_dir / f"stfm_search_{args.stfm}.jsonl")
    empty = OmegaConf.create({})

    def ev(key, override):
        return _summ(evaluate_many(sets[key], ckpts[key], args, override))

    t0 = time.time()
    train = {"base": ev("base", empty), "forecast": ev("forecast", empty), "stfm": ev("stfm", empty)}
    print(
        f"[SEARCH][{args.stfm}] train-domain rewards: "
        + ", ".join(f"{k}={v['reward']:.2f}" for k, v in train.items())
        + f" ({time.time() - t0:.0f}s)"
    )

    names = args.candidate or list(CANDIDATES[args.stfm])
    with out.open("a") as handle:
        for name in names:
            shift = CANDIDATES[args.stfm][name]
            mparams, both = build_overrides(base_crop_dir, args.stfm, shift)
            t0 = time.time()
            shifted = {
                "base": ev("base", mparams),
                "forecast": ev("forecast", mparams),
                "stfm_mparams": ev("stfm", mparams),
                "stfm_both": ev("stfm", both),
            }
            s = score(train, shifted)
            record = {
                "stfm": args.stfm,
                "candidate": name,
                "shift": shift,
                "train": train,
                "shifted": shifted,
                "score": s,
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(
                f"[SEARCH][{args.stfm}] {name:20} base {shifted['base']['reward']:6.2f} ({s['d_base']:+6.2f}) "
                f"fcst {shifted['forecast']['reward']:6.2f} ({s['d_forecast']:+6.2f}) "
                f"stfm stale {shifted['stfm_mparams']['reward']:6.2f} upd {shifted['stfm_both']['reward']:6.2f} "
                f"gain {s['stfm_gain']:+6.2f} margin {s['stfm_margin']:+6.2f} "
                f"{'SUCCESS' if s['success'] else ''}{' robust' if s['robust'] else ''} ({time.time() - t0:.0f}s)",
                flush=True,
            )
    print(f"[SEARCH][{args.stfm}] wrote {out}")


def _format(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def save_config(base_crop_dir: Path, dest: Path, stfm: str, shift: dict) -> None:
    """Copy the base crop config and edit the shifted values in place."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("wheat.yaml", *STFM_FILES.values()):
        shutil.copyfile(base_crop_dir / name, dest / name)
    targets = {"wheat.yaml": "MParams", STFM_FILES[stfm]: "FParams"}
    for name, section in targets.items():
        path = dest / name
        keys = _section_keys(path, section)
        text = path.read_text()
        for key, value in shift.items():
            if key not in keys:
                continue
            pattern = re.compile(rf"^(\s*{re.escape(key)}\s*:\s*)([^#\n]*?)(\s*(#.*)?)$", re.MULTILINE)
            text, count = pattern.subn(lambda m: m.group(1) + _format(value) + m.group(3), text, count=1)
            if count != 1:
                raise ValueError(f"Could not find {key} in {path}")
        path.write_text(text)
        loaded = OmegaConf.to_container(OmegaConf.load(path)[section])
        for key, value in shift.items():
            if key in keys and loaded[key] != value:
                raise ValueError(f"{path}: {key} = {loaded[key]!r}, expected {value!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp_dir", type=str, required=True)
    parser.add_argument("--stfm", choices=sorted(STFM_FILES), required=True)
    parser.add_argument("--base_crop_dir", type=str, default="_config/_crop_config/default")
    parser.add_argument("--candidate", type=str, nargs="+", help="Subset of candidate names (default: all)")
    parser.add_argument("--out", type=str, help="JSONL results file (default: <exp_dir>/stfm_search_<stfm>.jsonl)")
    parser.add_argument(
        "--save", type=str, help="Write the candidate as _config/_crop_config/<save> instead of searching"
    )
    add_common_eval_args(parser)
    args = parser.parse_args()

    if args.save:
        if not args.candidate or len(args.candidate) != 1:
            parser.error("--save needs exactly one --candidate")
        dest = Path("_config/_crop_config") / args.save
        save_config(Path(args.base_crop_dir), dest, args.stfm, CANDIDATES[args.stfm][args.candidate[0]])
        print(f"[SEARCH] wrote {dest}")
        return
    run_search(args)


if __name__ == "__main__":
    main()
