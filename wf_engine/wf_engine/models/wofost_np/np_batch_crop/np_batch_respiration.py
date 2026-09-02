"""Handles Respiration of crop

Written by: Will Solow, 2025
"""

from datetime import date

import numpy as np
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    NpBatchAfgenTrait,
    ParamTemplate,
    RatesTemplate,
    VariableKiosk,
)


class WOFOST_Maintenance_Respiration_NpBatch(BatchTensorModel):
    """Maintenance respiration in WOFOST"""

    class Parameters(ParamTemplate):
        Q10 = NDArray(-99.0)
        RMR = NDArray(-99.0)
        RML = NDArray(-99.0)
        RMS = NDArray(-99.0)
        RMO = NDArray(-99.0)
        RFSETB = NpBatchAfgenTrait()

    class RateVariables(RatesTemplate):
        PMRES = NDArray(-99.0)

    def __init__(
        self,
        day: date,
        kiosk: VariableKiosk,
        parvalues: dict,
        device: str,
        num_models: int = 1,
    ) -> None:
        self.num_models = num_models
        super().__init__(day, kiosk, parvalues, device, num_models=self.num_models)

        self.rates = self.RateVariables(
            num_models=self.num_models, kiosk=self.kiosk, publish=["PMRES"], device=self.device
        )

    def __call__(self, day: date, drv, _emerging):
        """Calculate the maintenence respiration of the crop"""
        p = self.params
        k = self.kiosk

        RMRES = p.RMR * k.WRT + p.RML * k.WLV + p.RMS * k.WST + p.RMO * k.WSO

        RMRES = RMRES * p.RFSETB(k.DVS)
        TEFF = p.Q10 ** ((drv.TEMP - 25.0) / 10.0)
        self.rates.PMRES = RMRES * TEFF

        self.rates.PMRES = np.where(_emerging, 0.0, self.rates.PMRES)

        self.rates._update_kiosk()

        return self.rates.PMRES

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""

        self.rates.PMRES = np.where(inds, 0.0, self.rates.PMRES).detach()

        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.rates.PMRES
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
            return output_vars

    def get_extra_states(self) -> dict[str, np.ndarray]:
        """
        Get extra states
        """
        return {}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
