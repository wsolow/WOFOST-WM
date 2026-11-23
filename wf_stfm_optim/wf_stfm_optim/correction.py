"""Optional correction of the policy's STFM state with sampled values (off by default).

Applied in the day callback, after the env's STFM has integrated that day, so the
next observation the policy sees uses the corrected state.
"""

from __future__ import annotations

import torch


class StateCorrector:
    def apply(self, forecast_model, mask: torch.Tensor, values: torch.Tensor, output_vars: list[str]) -> None:
        """mask (E,) bool, values (E, Vout) observed outputs."""
        raise NotImplementedError


class NoCorrection(StateCorrector):
    def apply(self, forecast_model, mask, values, output_vars):
        return


class DirectInsertion(StateCorrector):
    """Overwrite each output state with its sampled value where ``mask``.

    Only right for outputs that are prognostic states (e.g. NAVAIL, DVS). Derived outputs
    (e.g. SM = WC / RD in the water balance) are overwritten again at the next integrate
    and need a model-specific corrector.
    """

    def apply(self, forecast_model, mask, values, output_vars):
        states = forecast_model.states
        for i, var in enumerate(output_vars):
            if var not in states.trait_names():
                raise KeyError(f"{var} is not a state of {type(forecast_model).__name__}")
            current = getattr(states, var)
            setattr(states, var, torch.where(mask, values[:, i].to(current.dtype), current))


def build_corrector(correct_state: bool) -> StateCorrector:
    return DirectInsertion() if correct_state else NoCorrection()
