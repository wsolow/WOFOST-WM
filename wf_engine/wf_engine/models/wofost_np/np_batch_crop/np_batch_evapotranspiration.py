"""Simulation object for computing evaporation and transpiration based on CO2 effects

Written by Will Solow, 2025
"""

from datetime import date

import numpy as np
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    NpBatchAfgenTrait,
    ParamTemplate,
    RatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS


def SWEAF(ET0: np.ndarray, DEPNR: np.ndarray) -> np.ndarray:
    """Calculates the Soil Water Easily Available Fraction (SWEAF).

    :param ET0: The evapotranpiration from a reference crop.
    :param DEPNR: The crop dependency number.

    The fraction of easily available soil water between field capacity and
    wilting point is a function of the potential evapotranspiration rate
    (for a closed canopy) in cm/day, ET0, and the crop group number, DEPNR
    (from 1 (=drought-sensitive) to 5 (=drought-resistent)). The function
    SWEAF describes this relationship given in tabular form by Doorenbos &
    Kassam (1979) and by Van Keulen & Wolf (1986; p.108, table 20)
    http://edepot.wur.nl/168025.

    Modified by Will Solow, 2025
    To support Pytorch Tensors
    """
    A = 0.76
    B = 1.5

    sweaf = 1.0 / (A + B * ET0).clip(min=EPS) - (5.0 - DEPNR) * 0.10

    sweaf = sweaf + ((ET0 - 0.6) / (DEPNR * (DEPNR + 3.0))) * (DEPNR < 3.0)

    return np.clip(sweaf, 0.10, 0.95)


class EvapotranspirationCO2_NpBatch(BatchTensorModel):
    """Calculation of evaporation (water and soil) and transpiration rates
    taking into account the CO2 effect on crop transpiration.
    """

    _IDWST = NDArray(0)
    _IDOST = NDArray(0)

    class Parameters(ParamTemplate):
        CFET = NDArray(-99.0)
        DEPNR = NDArray(-99.0)
        KDIFTB = NpBatchAfgenTrait()
        IAIRDU = NDArray(-99.0)
        IOX = NDArray(-99.0)
        CRAIRC = NDArray(-99.0)
        SM0 = NDArray(-99.0)
        SMW = NDArray(-99.0)
        SMFCF = NDArray(-99.0)
        CO2 = NDArray(-99.0)
        CO2TRATB = NpBatchAfgenTrait()

    class RateVariables(RatesTemplate):
        EVWMX = NDArray(-99.0)
        EVSMX = NDArray(-99.0)
        TRAMX = NDArray(-99.0)
        TRA = NDArray(-99.0)
        IDOS = NDArray(0.0)
        IDWS = NDArray(0.0)
        RFWS = NDArray(-99.0)
        RFOS = NDArray(-99.0)
        RFTRA = NDArray(-99.0)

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
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["TRA", "EVWMX", "EVSMX", "RFTRA", "RFOS"],
            device=self.device,
        )

        self._IDOST = np.zeros((self.num_models,))
        self._IDWST = np.zeros((self.num_models,))

    def __call__(
        self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calls the Evapotranspiration object to compute value to be returned to
        model
        """
        p = self.params
        r = self.rates
        k = self.kiosk
        LAI = k.LAI
        SM = k.SM
        DSOS = k.DSOS

        RF_TRAMX_CO2 = p.CO2TRATB(p.CO2)

        ET0_CROP = np.clip(p.CFET * drv.ET0, min=0)

        KGLOB = 0.75 * p.KDIFTB(k.DVS)
        EKL = np.exp(-KGLOB * LAI)
        r.EVWMX = drv.E0 * EKL
        r.EVSMX = np.clip(drv.ES0 * EKL, min=0.0)
        r.TRAMX = ET0_CROP * (1.0 - EKL) * RF_TRAMX_CO2

        SWDEP = SWEAF(ET0_CROP, p.DEPNR)

        SMCR = (1.0 - SWDEP) * (p.SMFCF - p.SMW) + p.SMW

        r.RFWS = np.clip((SM - p.SMW) / (SMCR - p.SMW).clip(min=EPS), 0.0, 1.0)

        RFOSMX = np.clip((p.SM0 - SM) / p.CRAIRC.clip(min=EPS), 0.0, 1.0)

        r.RFOS = 1.0 + ((p.IAIRDU == 0) & (p.IOX == 1)) * (
            RFOSMX + (1.0 - np.minimum(DSOS, 4.0) / 4.0) * (1.0 - RFOSMX) - 1.0
        )

        r.RFTRA = r.RFOS * r.RFWS
        r.TRA = r.TRAMX * r.RFTRA

        rfws_mask = r.RFWS < 1.0
        r.IDWS = r.IDWS * (~rfws_mask) + rfws_mask
        self._IDWST[rfws_mask] += 1

        rfos_mask = r.RFOS < 1.0
        r.IDOS = r.IDOS * (~rfos_mask) + rfos_mask
        self._IDOST[rfos_mask] += 1

        zero_fill = [
            r.EVWMX,
            r.EVSMX,
            r.TRAMX,
            r.TRA,
            r.IDOS,
            r.IDWS,
            r.RFWS,
            r.RFOS,
            r.RFTRA,
            self._IDWST,
            self._IDOST,
        ]

        stacked = np.stack(zero_fill, axis=0)
        stacked[:, _emerging] = 0.0

        (
            r.EVWMX,
            r.EVSMX,
            r.TRAMX,
            r.TRA,
            r.IDOS,
            r.IDWS,
            r.RFWS,
            r.RFOS,
            r.RFTRA,
            self._IDWST,
            self._IDOST,
        ) = stacked

        self.rates._update_kiosk()
        return r.TRA, r.TRAMX

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds
        r = self.rates

        r.EVWMX = np.where(inds, 0.0, r.EVWMX).detach()
        r.EVSMX = np.where(inds, 0.0, r.EVSMX).detach()
        r.TRAMX = np.where(inds, 0.0, r.TRAMX).detach()
        r.TRA = np.where(inds, 0.0, r.TRA).detach()
        r.IDOS = np.where(inds, 0.0, r.IDOS).detach()
        r.IDWS = np.where(inds, 0.0, r.IDWS).detach()
        r.RFWS = np.where(inds, 0.0, r.RFWS).detach()
        r.RFOS = np.where(inds, 0.0, r.RFOS).detach()
        r.RFTRA = np.where(inds, 0.0, r.RFTRA).detach()

        self._IDOST = np.where(inds, 0.0, self._IDOST).detach()
        self._IDWST = np.where(inds, 0.0, self._IDWST).detach()

        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.rates.TRA
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
            return output_vars

    def get_extra_states(self) -> dict[str, np.ndarray]:
        """
        Get extra states
        """
        return {"_IDWST": self._IDWST, "_IDOST": self._IDOST}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
