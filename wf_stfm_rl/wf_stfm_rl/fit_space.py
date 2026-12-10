"""STFM refit space: ``wf_stfm_optim``'s ParamSpace, with chosen tables fitted on y only.

``ParamSpace`` fits an AFGEN table on both axes (x0, the x increments, every y) when
its x values ascend. Fields never vary the rain axis of ``RNPKRUNOFF``, so fitting it
only adds directions the data cannot pin down. ``FitSpace(y_only=[...])`` drops the x
coordinates of those tables: their x knots keep the base values (``ParamSpace.decode``
already handles y-only tables that way).
"""

from __future__ import annotations

from collections.abc import Sequence

from wf_stfm_optim.env.params import ParamSpace


class FitSpace(ParamSpace):
    def __init__(self, base: dict, *args, y_only: Sequence[str] = (), **kwargs):
        super().__init__(base, *args, **kwargs)
        unknown = [n for n in y_only if n not in self.names]
        if unknown:
            raise KeyError(f"y_only tables {unknown} are not fitted parameters {self.names}")
        not_tables = [n for n in y_only if not any(c.name == n and c.kind == "y" for c in self.all_coords)]
        if not_tables:
            raise ValueError(f"y_only parameters {not_tables} are not AFGEN tables")
        drop = set(y_only)
        is_x = lambda c: c.name in drop and c.kind in ("x0", "dx")
        self.all_coords = [c for c in self.all_coords if not is_x(c)]
        self.coords = [c for c in self.coords if not is_x(c)]
        self._fixed = {key: v for key, v in self._fixed.items() if not (key[0] in drop and key[1] in ("x0", "dx"))}
        self.y_only |= drop
