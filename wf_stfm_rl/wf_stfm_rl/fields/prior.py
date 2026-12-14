"""Fields: values for the true soil model's parameters, and a prior to sample them from.

A field is a full set of values for the true model's soil parameters: the keys the nitro
STFM's FParams share with the true model's MParams (the two models have the same
structure, so a field is also the exact target of the STFM refit). The prior varies only
the parameters in its spec; every other parameter keeps its base value (the trained
domain's).

Spec (yaml, absolute values)::

    NMAX: [5.0, 25.0]            # scalar: uniform on [lo, hi]
    BG_N_SUPPLY:                 # scalar with physical limits for out-of-distribution draws
      range: [-0.3, 0.1]
      limits: [-1.0, 1.0]
    RNPKRUNOFF:                  # table: y values only; the x knots keep their base values
      y: [[0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]   # [lo, hi] per knot,
                                 # or one [lo, hi] for every knot; lo == hi fixes that knot
      monotone: true             # sort the free y values ascending (runoff grows with rain)
      limits: [0.0, 1.0]

The spec may hold more parameters than ``FieldPrior(names=...)`` varies, so one bounds
file serves every choice of varied parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from omegaconf import OmegaConf


def _is_table(value) -> bool:
    return isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 4


@dataclass
class FieldBatch:
    """n fields: name -> (n,) scalars or (n, 2k) AFGEN tables, plus a label per field."""

    values: dict[str, np.ndarray]
    labels: list[str]

    def __post_init__(self):
        self.values = {k: np.asarray(v, dtype=np.float64) for k, v in self.values.items()}
        n = {len(v) for v in self.values.values()}
        if len(n) > 1 or (n and n.pop() != len(self.labels)):
            raise ValueError("Every parameter needs one value per label")

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def names(self) -> list[str]:
        return list(self.values)

    def select(self, idx) -> FieldBatch:
        idx = np.atleast_1d(np.asarray(idx))
        return FieldBatch({k: v[idx] for k, v in self.values.items()}, [self.labels[i] for i in idx])

    def as_dicts(self) -> list[dict]:
        """One plain dict per field (lists for tables), e.g. for MParams overrides."""
        return [
            {k: (v[i].tolist() if v.ndim == 2 else float(v[i])) for k, v in self.values.items()}
            for i in range(len(self))
        ]

    @staticmethod
    def concat(batches: Sequence[FieldBatch]) -> FieldBatch:
        names = batches[0].names
        if any(b.names != names for b in batches):
            raise ValueError("Field batches hold different parameters")
        return FieldBatch(
            {k: np.concatenate([b.values[k] for b in batches]) for k in names},
            [label for b in batches for label in b.labels],
        )


@dataclass
class _Coord:
    name: str
    knot: int | None  # None for scalars, y index for tables
    lo: float
    hi: float
    limits: tuple[float, float] = (-np.inf, np.inf)

    @property
    def label(self) -> str:
        return self.name if self.knot is None else f"{self.name}.y{self.knot}"


@dataclass
class FieldPrior:
    """Uniform box prior over the varied parameters of a base field."""

    base: dict
    spec: dict
    names: list[str]
    coords: list[_Coord] = field(init=False)
    monotone: set = field(init=False)

    def __post_init__(self):
        self.base = {k: (list(map(float, v)) if _is_table(v) else float(v)) for k, v in self.base.items()}
        missing = [n for n in self.names if n not in self.base]
        if missing:
            raise KeyError(f"Field parameters {missing} are not soil parameters {sorted(self.base)}")
        unbounded = [n for n in self.names if n not in self.spec]
        if unbounded:
            raise KeyError(f"No prior bounds for {unbounded}")
        self.coords, self.monotone = [], set()
        for name in self.names:
            entry, value = self.spec[name], self.base[name]
            if not _is_table(value):
                rng = entry["range"] if isinstance(entry, dict) else entry
                limits = tuple(entry.get("limits", (-np.inf, np.inf))) if isinstance(entry, dict) else (-np.inf, np.inf)
                self.coords.append(_Coord(name, None, float(rng[0]), float(rng[1]), limits))
                continue
            if not isinstance(entry, dict) or "y" not in entry:
                raise ValueError(f"Table {name} needs a 'y' entry in the prior spec")
            k = len(value) // 2
            ys = entry["y"]
            ys = [ys] * k if not isinstance(ys[0], (list, tuple)) else ys
            if len(ys) != k:
                raise ValueError(f"{name} has {k} knots but the spec gives {len(ys)} y bounds")
            limits = tuple(entry.get("limits", (-np.inf, np.inf)))
            for i, (lo, hi) in enumerate(ys):
                self.coords.append(_Coord(name, i, float(lo), float(hi), limits))
            if entry.get("monotone", False):
                free = {(c.lo, c.hi) for c in self.coords if c.name == name and c.hi > c.lo}
                if len(free) > 1:
                    raise ValueError(f"monotone {name}: the free knots must share one [lo, hi]")
                self.monotone.add(name)
        bad = [c.label for c in self.coords if c.hi < c.lo]
        if bad:
            raise ValueError(f"Bounds not ordered for {bad}")

    @classmethod
    def from_file(cls, path: str | Path, base: dict, names: Sequence[str]) -> FieldPrior:
        with open(path) as f:
            spec = yaml.safe_load(f) or {}
        return cls(base, spec, list(names))

    @property
    def labels(self) -> list[str]:
        return [c.label for c in self.coords]

    @property
    def dim(self) -> int:
        return len(self.coords)

    def _box(self, expand: float) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([c.lo for c in self.coords])
        hi = np.array([c.hi for c in self.coords])
        pad = expand * (hi - lo)
        lims = np.array([c.limits for c in self.coords])
        return np.maximum(lo - pad, lims[:, 0]), np.minimum(hi + pad, lims[:, 1])

    def _sort_monotone(self, X: np.ndarray) -> np.ndarray:
        for name in self.monotone:
            free = [j for j, c in enumerate(self.coords) if c.name == name and c.hi > c.lo]
            X[:, free] = np.sort(X[:, free], axis=1)
        return X

    def sample_coords(self, n: int, rng: np.random.Generator, ood: bool = False, expand: float = 0.25) -> np.ndarray:
        """(n, dim) coordinate values. ``ood``: from the box widened by ``expand`` (within
        each coordinate's limits), keeping only draws with a coordinate outside the box."""
        if not ood:
            lo, hi = self._box(0.0)
            return self._sort_monotone(lo + rng.random((n, self.dim)) * (hi - lo))
        lo, hi = self._box(expand)
        inner_lo, inner_hi = self._box(0.0)
        if np.allclose(lo, inner_lo) and np.allclose(hi, inner_hi):
            raise ValueError("The limits leave no room outside the prior box")
        out = []
        while len(out) < n:
            X = self._sort_monotone(lo + rng.random((4 * n, self.dim)) * (hi - lo))
            outside = ((X < inner_lo - 1e-12) | (X > inner_hi + 1e-12)).any(axis=1)
            out.extend(X[outside])
        return np.asarray(out[:n])

    def fields_from_coords(self, X: np.ndarray, labels: Sequence[str] | None = None) -> FieldBatch:
        X = np.atleast_2d(X)
        n = X.shape[0]
        values = {}
        for name, value in self.base.items():
            values[name] = np.tile(np.asarray(value), (n, 1)) if _is_table(value) else np.full(n, value)
        for j, c in enumerate(self.coords):
            if c.knot is None:
                values[c.name] = X[:, j].copy()
            else:
                values[c.name][:, 2 * c.knot + 1] = X[:, j]
        return FieldBatch(values, list(labels) if labels is not None else [f"field_{i}" for i in range(n)])

    def coords_of(self, fields: FieldBatch) -> np.ndarray:
        """(n, dim) coordinate values of any fields (e.g. held-out ones)."""
        cols = []
        for c in self.coords:
            v = fields.values[c.name]
            cols.append(v if c.knot is None else v[:, 2 * c.knot + 1])
        return np.stack(cols, axis=1)

    def with_coords(self, fields: FieldBatch, X: np.ndarray) -> FieldBatch:
        """Copy of ``fields`` with its prior coordinates set to ``X`` (n, dim); every other value kept."""
        values = {k: v.copy() for k, v in fields.values.items()}
        for j, c in enumerate(self.coords):
            if c.knot is None:
                values[c.name] = X[:, j].copy()
            else:
                values[c.name][:, 2 * c.knot + 1] = X[:, j]
        return FieldBatch(values, list(fields.labels))

    def drift(self, fields: FieldBatch, std: float, rng: np.random.Generator) -> FieldBatch:
        """One random-walk step: coordinates += N(0, (std x box width)^2), clipped to each
        coordinate's limits, monotone tables re-sorted. Coordinates fixed in the prior stay."""
        lo, hi = self._box(0.0)
        width = hi - lo
        X = self.coords_of(fields) + std * width * rng.standard_normal((len(fields), self.dim))
        lims = np.array([c.limits for c in self.coords])
        X = np.where(width > 0, np.clip(X, lims[:, 0], lims[:, 1]), self.coords_of(fields))
        return self.with_coords(fields, self._sort_monotone(X))

    def unit_coords(self, fields: FieldBatch) -> np.ndarray:
        """Coordinates scaled so the prior box is [0, 1] (fixed coordinates give 0); e.g. critic inputs."""
        lo, hi = self._box(0.0)
        return (self.coords_of(fields) - lo) / np.where(hi > lo, hi - lo, 1.0)

    def sample(
        self, n: int, rng: np.random.Generator, ood: bool = False, expand: float = 0.25, prefix: str = "field"
    ) -> FieldBatch:
        X = self.sample_coords(n, rng, ood, expand)
        tag = f"{prefix}_ood" if ood else prefix
        return self.fields_from_coords(X, [f"{tag}_{i}" for i in range(n)])

    def misspecified(self, fields: FieldBatch, atol: float = 1e-9) -> np.ndarray:
        """(n,) bool: the field differs from the base outside the prior's coordinates (a
        parameter the prior does not vary, or the x knots of a varied table). Such a field
        cannot be written as prior coordinates, and its fit-space encoding is a projection."""
        varied = {c.name for c in self.coords}
        out = np.zeros(len(fields), dtype=bool)
        for name, base in self.base.items():
            if name not in fields.values:
                continue
            v = fields.values[name]
            b = np.asarray(base, dtype=np.float64)
            if name in varied:
                if not _is_table(base):
                    continue
                v, b = v[:, 0::2], b[0::2]  # x knots stay the base's
            diff = np.abs(v - b) > atol
            out |= diff.reshape(len(fields), -1).any(axis=1)
        return out

    def contains(self, fields: FieldBatch, atol: float = 1e-9) -> np.ndarray:
        """(n,) bool: field lies in the prior box and matches the base everywhere else."""
        lo, hi = self._box(0.0)
        X = self.coords_of(fields)
        return ((X >= lo - atol) & (X <= hi + atol)).all(axis=1) & ~self.misspecified(fields, atol)


def soil_base(mparams: dict, soil_keys: Sequence[str]) -> dict:
    """The base field: the true model's MParams restricted to the soil keys."""
    missing = [k for k in soil_keys if k not in mparams]
    if missing:
        raise KeyError(f"MParams has no {missing}")
    return {k: mparams[k] for k in soil_keys}


def load_named_fields(
    crop_dirs: Sequence[str | Path], soil_keys: Sequence[str], crop_file: str = "wheat.yaml"
) -> FieldBatch:
    """Fields from crop config dirs (``<dir>/<crop_file>`` MParams), labelled by dir name."""
    dicts, labels = [], []
    for d in crop_dirs:
        path = Path(d) / crop_file
        doc = OmegaConf.load(path)
        if "MParams" not in doc:
            raise ValueError(f"{path} has no MParams section")
        dicts.append(soil_base(OmegaConf.to_container(doc.MParams, resolve=True), soil_keys))
        labels.append(Path(d).name)
    values = {k: np.asarray([dct[k] for dct in dicts], dtype=np.float64) for k in soil_keys}
    return FieldBatch(values, labels)
