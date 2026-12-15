"""Parameter sets for the sensitivity experiment, in the unit cube of a ``ParamSpace``.

Every generator returns ``(thetas (P, d), meta list of P dicts)``; ``meta[i]["method"]`` names the generator
(``random`` covers the global and the localized draws, ``noise_walk`` the walks from the oracle and the default).
``generate`` prepends the two reference sets, ``default`` (the policy's trained FParams) and ``oracle``
(the new domain's FParams), and returns every set of the configured methods.
"""

from __future__ import annotations

import numpy as np

from wf_stfm_optim.env.params import ParamSpace

# FParams of Forecast_NPK_Soil_TensorBatch that act on the N balance (NAVAIL). RNPKRUNOFF is shared by N, P and K.
NITROGEN_PARAMS = frozenset(
    {"RNPKRUNOFF", "RNSOILMAX", "RNABSORPTION", "BG_N_SUPPLY", "NAVAILI", "NMAX", "NSOILBASE", "NSOILBASE_FR"}
)


def coord_mask(space: ParamSpace, coords, theta0: np.ndarray, theta_true: np.ndarray) -> np.ndarray:
    """(d,) bool: the coordinates random sampling and noise walks may change (see ``SensitivityCfg.coords``)."""
    names = [c.name for c in space.coords]
    if isinstance(coords, str):
        if coords == "all":
            mask = np.ones(space.dim, dtype=bool)
        elif coords == "nitrogen":
            mask = np.array([n in NITROGEN_PARAMS for n in names], dtype=bool)
        elif coords == "differing":
            mask = ~np.isclose(theta0, theta_true)
        else:
            coords = [coords]
    if not isinstance(coords, str):
        wanted = set(coords)
        unknown = wanted - set(names) - set(space.labels)
        if unknown:
            raise KeyError(
                f"sensitivity.coords {sorted(unknown)} are neither FParams nor coordinates of {space.labels}"
            )
        mask = np.array([c.name in wanted or c.label in wanted for c in space.coords], dtype=bool)
    if not mask.any():
        raise ValueError(f"sensitivity.coords={coords} selects no coordinate of {space.labels}")
    return mask


def interpolate(theta0: np.ndarray, theta_true: np.ndarray, cfg) -> tuple[np.ndarray, list[dict]]:
    """The line from the default (alpha 0) to the oracle (alpha 1), over every coordinate.

    Linear in each coordinate, so AFGEN x increments stay positive and tables stay ascending.
    """
    alphas = np.linspace(cfg.alpha_min, cfg.alpha_max, int(cfg.num))
    thetas = np.clip((1 - alphas[:, None]) * theta0[None] + alphas[:, None] * theta_true[None], 0.0, 1.0)
    return thetas, [{"method": "interp", "alpha": float(a)} for a in alphas]


def _uniform(n: int, k: int, sampler: str, rng: np.random.Generator) -> np.ndarray:
    """(n, k) points in [0, 1)^k."""
    if sampler == "sobol":
        from scipy.stats import qmc

        return qmc.Sobol(k, scramble=True, seed=rng).random(n)
    return rng.random((n, k))


def random_sample(theta_true: np.ndarray, mask: np.ndarray, cfg, rng: np.random.Generator):
    """``cfg.num`` uniform (or scrambled Sobol) samples of the masked coordinates over the unit cube; the others
    stay at the oracle."""
    n = int(cfg.num)
    thetas = np.tile(np.clip(theta_true, 0.0, 1.0), (n, 1))
    thetas[:, mask] = _uniform(n, int(mask.sum()), cfg.sampler, rng)
    return thetas, [{"method": "random", "index": i, "local": False} for i in range(n)]


def local_random_sample(theta0: np.ndarray, theta_true: np.ndarray, mask: np.ndarray, cfg, rng: np.random.Generator):
    """``cfg.local_num`` uniform samples of the masked coordinates over the bounding box of the default and oracle,
    widened by ``cfg.local_margin`` per side and clipped to the unit cube; the others stay at the oracle."""
    n = int(cfg.local_num)
    lo = np.clip(np.minimum(theta0, theta_true)[mask] - cfg.local_margin, 0.0, 1.0)
    hi = np.clip(np.maximum(theta0, theta_true)[mask] + cfg.local_margin, 0.0, 1.0)
    thetas = np.tile(np.clip(theta_true, 0.0, 1.0), (n, 1))
    thetas[:, mask] = lo + _uniform(n, int(mask.sum()), cfg.sampler, rng) * (hi - lo)
    return thetas, [{"method": "random", "index": i, "local": True} for i in range(n)]


def noise_walk(start: np.ndarray, mask: np.ndarray, cfg, rng: np.random.Generator, start_name: str = "oracle"):
    """``chains`` Gaussian random walks of ``steps`` steps from ``start``, clipped to the unit cube."""
    thetas, meta = [], []
    for chain in range(int(cfg.chains)):
        theta = np.asarray(start, dtype=np.float64).copy()
        for step in range(1, int(cfg.steps) + 1):
            theta = theta.copy()
            theta[mask] = np.clip(theta[mask] + cfg.std * rng.standard_normal(int(mask.sum())), 0.0, 1.0)
            thetas.append(theta)
            meta.append({"method": "noise_walk", "start": start_name, "chain": chain, "step": step})
    return np.array(thetas).reshape(-1, len(start)), meta


def generate(cfg, space: ParamSpace, theta0: np.ndarray, theta_true: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Every parameter set of the experiment: default, oracle, then the configured methods in order.

    ``cfg`` is the ``sensitivity`` section. Deterministic given ``cfg.seed``; each method has its own
    stream, so enabling or resizing one method does not change the sets of another.
    """
    theta0, theta_true = np.asarray(theta0, dtype=np.float64), np.asarray(theta_true, dtype=np.float64)
    if np.isnan(theta_true).any():
        raise ValueError("The oracle has no value for some coordinates (input-model parameters); use inputs.name=true")
    mask = coord_mask(space, cfg.coords, theta0, theta_true)
    blocks = [(np.stack([theta0, theta_true]), [{"method": "default"}, {"method": "oracle"}])]
    # One stream per generator; new generators are appended (spawn children are positional), so the sets of the
    # original three streams do not change when the later ones are added.
    names = ("interp", "random", "walk_oracle", "random_local", "walk_default")
    streams = {k: np.random.default_rng(s) for k, s in zip(names, np.random.SeedSequence(int(cfg.seed)).spawn(5))}
    starts = {"oracle": theta_true, "default": theta0}
    for method in cfg.methods:
        if method == "interp":
            blocks.append(interpolate(theta0, theta_true, cfg.interp))
        elif method == "random":
            blocks.append(random_sample(theta_true, mask, cfg.random, streams["random"]))
            if int(cfg.random.local_num) > 0:
                blocks.append(local_random_sample(theta0, theta_true, mask, cfg.random, streams["random_local"]))
        elif method == "noise_walk":
            for start in cfg.noise_walk.starts:
                walk = noise_walk(starts[start], mask, cfg.noise_walk, streams[f"walk_{start}"], start)
                blocks.append(walk)
        else:
            raise ValueError(f"Unknown method {method}")
    thetas = np.concatenate([b[0] for b in blocks])
    meta = [m for b in blocks for m in b[1]]
    for i, m in enumerate(meta):
        m["id"] = i
    return thetas, meta
