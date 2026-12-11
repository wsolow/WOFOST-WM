"""Search space over STFM FParams.

Every optimizer works in the unit cube [0, 1]^d. Each coordinate maps linearly onto
its bounds. Scalars are one coordinate. AFGEN tables ``[x0, y0, x1, y1, ...]`` are
fitted on both axes: ``x0``, the positive increments ``x_i - x_{i-1}`` (positive bounds
keep x strictly ascending) and every ``y_i``. Tables whose x values are not strictly
ascending (padded tables) fit only their y values.

Bounds come from an optional yaml (absolute values)::

    RNABSORPTION: [0.05, 1.0]
    RNPKRUNOFF:            # tables: any of x0 / dx / y; a plain list means y
      x0: [0.0, 0.0]       # lo == hi fixes the coordinate (not searched)
      dx: [0.005, 5.0]     # bounds for every x increment
      y: [0.0, 1.0]        # bounds for every y value

``input_names`` are parameters of the STFM's input model (``wf_gym.envs.stfm_inputs``, option D)
rather than of the STFM: they are searched like any other scalar, but ``apply`` writes them into
the input provider passed as ``inputs`` instead of the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import yaml

# Integer-valued or flag parameters; CMA-ES and the GP treat everything as continuous.
DISCRETE_PARAMS = frozenset({"IDSL", "IFUNRN", "DTBEM"})


@dataclass
class Coord:
    label: str
    name: str
    kind: str
    index: int
    lo: float
    hi: float


def _is_table(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 4


def _ascending(xs) -> bool:
    return all(b > a for a, b in zip(xs, xs[1:]))


class ParamSpace:
    def __init__(
        self,
        base: dict,
        names: list[str] | None = None,
        exclude: list[str] | tuple = (),
        bounds: dict | str | None = None,
        rel: float = 0.5,
        zero_bounds=(0.0, 1.0),
        input_names: list[str] | tuple = (),
    ):
        self.base = {k: (list(v) if isinstance(v, (list, tuple)) else float(v)) for k, v in base.items()}
        if isinstance(bounds, str):
            with open(bounds) as f:
                bounds = yaml.safe_load(f) or {}
        bounds = bounds or {}
        if names is None:
            names = [k for k in self.base if k not in DISCRETE_PARAMS]
            skipped = [k for k in self.base if k in DISCRETE_PARAMS]
            if skipped:
                print(f"[INFO][STFM] Not fitting discrete parameters {skipped}")
        unknown = [n for n in list(names) + list(bounds) if n not in self.base]
        if unknown:
            raise KeyError(f"Parameters {unknown} are not in the STFM FParams {sorted(self.base)}")
        self.names = [n for n in names if n not in set(exclude)]
        self.input_names = [n for n in input_names if n in self.names]
        missing = [n for n in input_names if n not in self.base]
        if missing:
            raise KeyError(f"Input-model parameters {missing} have no base value")
        self.rel = rel
        self.zero_bounds = tuple(float(b) for b in zero_bounds)

        self.all_coords: list[Coord] = []
        self.y_only: set[str] = set()
        for name in self.names:
            value, b = self.base[name], bounds.get(name)
            if not _is_table(value):
                lo, hi = self._bounds(value, b)
                self.all_coords.append(Coord(name, name, "scalar", 0, lo, hi))
                continue
            xs, ys = value[0::2], value[1::2]
            tb = b if isinstance(b, dict) else ({"y": b} if b is not None else {})
            if _ascending(xs):
                span = xs[-1] - xs[0]
                x0_default = (xs[0] - rel * span, xs[0] + rel * span) if xs[0] == 0 else None
                lo, hi = self._bounds(xs[0], tb.get("x0"), x0_default)
                self.all_coords.append(Coord(f"{name}.x0", name, "x0", 0, lo, hi))
                for i in range(1, len(xs)):
                    d = xs[i] - xs[i - 1]
                    lo, hi = tb.get("dx", (d * (1 - rel), d * (1 + rel)))
                    lo = max(float(lo), 1e-6)  # increments must stay positive
                    self.all_coords.append(Coord(f"{name}.dx{i}", name, "dx", i, lo, max(float(hi), lo)))
            else:
                self.y_only.add(name)
                print(f"[INFO][STFM] {name} x values are not strictly ascending; fitting y only")
            for i, y in enumerate(ys):
                lo, hi = self._bounds(y, tb.get("y"))
                self.all_coords.append(Coord(f"{name}.y{i}", name, "y", i, lo, hi))
        # Coordinates with lo == hi are fixed at that value and not searched
        self.coords = [c for c in self.all_coords if c.hi > c.lo]
        self._fixed = {(c.name, c.kind, c.index): c.lo for c in self.all_coords if c.hi <= c.lo}

    def _bounds(self, value: float, given, default=None) -> tuple[float, float]:
        if given is not None:
            lo, hi = float(given[0]), float(given[1])
        elif default is not None:
            lo, hi = default
        elif value == 0:
            lo, hi = self.zero_bounds
        else:
            lo, hi = sorted((value * (1 - self.rel), value * (1 + self.rel)))
        if hi < lo:
            raise ValueError(f"Bounds [{lo}, {hi}] are not ordered")
        return float(lo), float(hi)

    @property
    def dim(self) -> int:
        return len(self.coords)

    @property
    def labels(self) -> list[str]:
        return [c.label for c in self.coords]

    def _coord_values(self, params: dict) -> dict:
        """Raw coordinate values (x0, dx_i, y_i, scalar) of a parameter dict."""
        out = {}
        for c in self.all_coords:
            v = params[c.name]
            if c.kind == "scalar":
                out[(c.name, c.kind, c.index)] = float(v)
            elif c.kind == "x0":
                out[(c.name, c.kind, c.index)] = float(v[0])
            elif c.kind == "dx":
                out[(c.name, c.kind, c.index)] = float(v[2 * c.index] - v[2 * (c.index - 1)])
            else:
                out[(c.name, c.kind, c.index)] = float(v[2 * c.index + 1])
        return out

    def encode(self, params: dict) -> np.ndarray:
        """Unit-space vector (d,) of a parameter dict. Values outside the bounds are not clipped."""
        merged = {**self.base, **params}
        raw = self._coord_values(merged)
        return np.array([(raw[(c.name, c.kind, c.index)] - c.lo) / (c.hi - c.lo) for c in self.coords])

    def decode(self, U: np.ndarray) -> dict:
        """Parameter values for a batch of unit vectors (P, d): name -> (P,) or (P, 2n) arrays."""
        U = np.atleast_2d(np.asarray(U, dtype=np.float64))
        P = U.shape[0]
        raw = {key: np.full(P, v) for key, v in self._fixed.items()}
        for j, c in enumerate(self.coords):
            raw[(c.name, c.kind, c.index)] = c.lo + U[:, j] * (c.hi - c.lo)
        out = {}
        for name in self.names:
            value = self.base[name]
            if not _is_table(value):
                out[name] = raw[(name, "scalar", 0)]
                continue
            n = len(value) // 2
            table = np.tile(np.asarray(value, dtype=np.float64), (P, 1))
            if name not in self.y_only:
                x = raw[(name, "x0", 0)]
                table[:, 0] = x
                for i in range(1, n):
                    x = x + raw[(name, "dx", i)]
                    table[:, 2 * i] = x
            for i in range(n):
                table[:, 2 * i + 1] = raw[(name, "y", i)]
            out[name] = table
        return out

    def decode_torch(self, U: torch.Tensor) -> dict:
        """Differentiable ``decode`` for a (P, d) tensor; same float64 arithmetic, same order.

        Returns name -> (P,) or (P, 2n) tensors in ``U``'s dtype and device.
        """
        U = U.unsqueeze(0) if U.ndim == 1 else U
        P = U.shape[0]
        raw = {key: torch.full((P,), v, dtype=U.dtype, device=U.device) for key, v in self._fixed.items()}
        for j, c in enumerate(self.coords):
            raw[(c.name, c.kind, c.index)] = c.lo + U[:, j] * (c.hi - c.lo)
        out = {}
        for name in self.names:
            value = self.base[name]
            if not _is_table(value):
                out[name] = raw[(name, "scalar", 0)]
                continue
            n = len(value) // 2
            base = torch.as_tensor(value, dtype=U.dtype, device=U.device)
            if name in self.y_only:
                xs = [base[2 * i].expand(P) for i in range(n)]
            else:
                x = raw[(name, "x0", 0)]
                xs = [x]
                for i in range(1, n):
                    x = x + raw[(name, "dx", i)]
                    xs.append(x)
            ys = [raw[(name, "y", i)] for i in range(n)]
            out[name] = torch.stack([v for pair in zip(xs, ys) for v in pair], dim=1)
        return out

    def to_dict(self, u: np.ndarray) -> dict:
        """Full FParams dict (base values plus the fitted ones) for one unit vector."""
        values = self.decode(u[None])
        out = dict(self.base)
        for name, v in values.items():
            out[name] = v[0].tolist() if v.ndim == 2 else float(v[0])
        return out

    @property
    def input_coords(self) -> np.ndarray:
        """(d,) bool: coordinates that belong to the input model."""
        return np.array([c.name in self.input_names for c in self.coords], dtype=bool)

    def _tensors(self, U, repeat: int, device) -> dict:
        """name -> (P * repeat,) or (P * repeat, 2n) float32 tensors, row ``p * repeat + r`` = candidate ``p``."""
        values = self.decode_torch(U) if torch.is_tensor(U) else self.decode(U)
        out = {}
        for name, v in values.items():
            if torch.is_tensor(v):
                out[name] = v.repeat_interleave(repeat, dim=0).to(device=device, dtype=torch.float32)
            else:
                out[name] = torch.as_tensor(np.repeat(v, repeat, axis=0), dtype=torch.float32, device=device)
        return out

    def input_values(self, U, repeat: int, device) -> dict:
        """The input-model parameters of P candidates, as ``apply`` writes them: name -> (P * repeat,)."""
        if not self.input_names:
            return {}
        return {k: v for k, v in self._tensors(U, repeat, device).items() if k in self.input_names}

    def apply(self, model, U: np.ndarray, repeat: int = 1, inputs=None, skip_inputs: bool = False) -> None:
        """Write a batch of P unit vectors into ``model`` with ``num_models == P * repeat``.

        Model ``p * repeat + r`` gets candidate ``p``. Call ``model.reset()`` afterwards:
        some initial states are derived from parameters. A torch ``U`` keeps the autograd graph (params become differentiable functions of ``U``);
        a numpy ``U`` gives the same values without a graph. Input-model parameters go to ``inputs``
        (an input provider with ``set_param``), which is then required unless ``skip_inputs`` (a replay
        STFM, whose inputs are computed outside the model).
        """
        if self.input_names and inputs is None and not skip_inputs:
            raise ValueError(f"Parameters {self.input_names} belong to the input model: pass inputs=<provider>")
        if torch.is_tensor(U):
            values = self.decode_torch(U)
            P = values[self.names[0]].shape[0] if self.names else (U.shape[0] if U.ndim == 2 else 1)
        else:
            values = self.decode(U)
            P = np.atleast_2d(U).shape[0]
        if model.num_models != P * repeat:
            raise ValueError(f"Model has {model.num_models} copies, expected {P} x {repeat}")
        for name, v in values.items():
            if torch.is_tensor(v):
                t = v.repeat_interleave(repeat, dim=0).to(device=model.device, dtype=torch.float32)
            else:
                t = torch.as_tensor(np.repeat(v, repeat, axis=0), dtype=torch.float32, device=model.device)
            if name in self.input_names:
                if not skip_inputs:
                    inputs.set_param(name, t)
            else:
                set_param(model, name, t)


def set_param(model, name: str, value: torch.Tensor) -> None:
    """Set a parameter on the (sub)model that declares it."""
    if name in model.params.trait_names():
        setattr(model.params, name, value)
        return
    for sub in model.get_sub_models():
        if hasattr(sub, "params") and _declares(sub, name):
            set_param(sub, name, value)
            return
    raise KeyError(f"No (sub)model of {type(model).__name__} declares parameter {name}")


def _declares(model, name: str) -> bool:
    if name in model.params.trait_names():
        return True
    return any(hasattr(s, "params") and _declares(s, name) for s in model.get_sub_models())
