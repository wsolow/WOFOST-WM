"""Option B: a climatology of the inputs by day of season.

The STFM gets the multi-year mean of each input in ``vars`` on that day of the season,
whatever happens in the current season; other inputs stay true. The table never sees the
current season, so it carries no information about the domain the env is simulating (true
inputs do: the true model's uptake already reflects a shifted NMAX, say).

Unlike the true inputs, the rollout is not frozen at today's value: rollout day ``k`` reads
the table at the day it simulates (``last_day + 2 + k``).

The table is an ``.npz`` written by ``rl/stfm/make_input_climatology.py``::

    mean        (L, V) float32, row d = day d of the season
    input_vars  (V,)   names of the columns

Days past the table's end use its last row. Config (``FConfig.<name>.inputs``)::

    name: climatology
    path: _stfm_runs/_inputs/idaho_lag0/20261126_172824/climatology.npz
    vars: [DTSR, RNUPTAKE]   # default: every input var in the table
"""

from __future__ import annotations

import numpy as np
import torch

from wf_gym.envs.stfm_inputs.base import InputProvider


class ClimatologyInputs(InputProvider):
    name = "climatology"

    def __init__(self, cfg, input_vars, num_envs, device):
        super().__init__(cfg, input_vars, num_envs, device)
        path = self.cfg.get("path")
        if not path:
            raise ValueError("inputs.name=climatology needs inputs.path (see rl/stfm/make_input_climatology.py)")
        d = np.load(path, allow_pickle=False)
        table_vars = [str(v) for v in d["input_vars"]]
        vars_ = self.cfg.get("vars") or [v for v in self.input_vars if v in table_vars]
        missing = [v for v in vars_ if v not in table_vars or v not in self.input_vars]
        if missing:
            raise KeyError(
                f"Climatology vars {missing} not in both the table {table_vars} and input_vars {self.input_vars}"
            )
        self.cols = [self.input_vars.index(v) for v in vars_]
        self.table = torch.as_tensor(
            d["mean"][:, [table_vars.index(v) for v in vars_]], dtype=torch.float32, device=device
        )
        self.path = path

    def _at(self, day: np.ndarray) -> torch.Tensor:
        idx = torch.as_tensor(
            np.clip(np.asarray(day), 0, self.table.shape[0] - 1), device=self.device, dtype=torch.long
        )
        return self.table[idx]  # (E, len(cols))

    def _fill(self, true: torch.Tensor, day: np.ndarray) -> torch.Tensor:
        out = true.clone()
        out[:, self.cols] = self._at(day)
        return out

    def base_daily(self, env, fcfg, day):
        return self._fill(self.true_inputs(env), day)

    def base_rollout(self, env, fcfg, state, k):
        if "true" not in state:  # inputs outside ``vars`` stay frozen at today's true value
            state["true"] = self.true_inputs(env)
        return self._fill(state["true"], state["last_day"] + 2 + k)
