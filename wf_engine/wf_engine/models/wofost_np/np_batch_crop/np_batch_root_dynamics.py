"""Class for computing root biomass dynamics and rooting depth

Written by: Will Solow, 2024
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
    StatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS


class WOFOST_Root_Dynamics_NpBatch(BatchTensorModel):
    """Root biomass dynamics and rooting depth."""

    class Parameters(ParamTemplate):
        RDI = NDArray(-99.0)
        RRI = NDArray(-99.0)
        RDMCR = NDArray(-99.0)
        RDMSOL = NDArray(-99.0)
        TDWI = NDArray(-99.0)
        IAIRDU = NDArray(-99)
        RDRRTB = NpBatchAfgenTrait()
        RDRROS = NpBatchAfgenTrait()
        NTHRESH = NDArray(-99.0)
        PTHRESH = NDArray(-99.0)
        KTHRESH = NDArray(-99.0)
        RDRRNPK = NpBatchAfgenTrait()

    class RateVariables(RatesTemplate):
        RR = NDArray(-99.0)
        GRRT = NDArray(-99.0)
        DRRT1 = NDArray(-99.0)
        DRRT2 = NDArray(-99.0)
        DRRT3 = NDArray(-99.0)
        DRRT = NDArray(-99.0)
        GWRT = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        RD = NDArray(-99.0)
        RDM = NDArray(-99.0)
        WRT = NDArray(-99.0)
        DWRT = NDArray(-99.0)
        TWRT = NDArray(-99.0)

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

        p = self.params

        rdmax = np.maximum(p.RDI, np.minimum(p.RDMCR, p.RDMSOL))
        RDM = rdmax
        RD = p.RDI

        WRT = p.TDWI * self.kiosk.FR
        DWRT = 0.0
        TWRT = WRT + DWRT

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["WRT", "TWRT", "RD"],
            RD=RD,
            RDM=RDM,
            WRT=WRT,
            DWRT=DWRT,
            TWRT=TWRT,
            device=self.device,
        )

        self.rates = self.RateVariables(
            num_models=self.num_models, kiosk=self.kiosk, publish=["GRRT", "DRRT"], device=self.device
        )

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> None:
        """Calculate state rates for integration"""
        p = self.params
        r = self.rates
        s = self.states
        k = self.kiosk

        r.GRRT = k.FR * k.DMI

        RDRNPK = np.maximum(
            np.maximum(k.SURFACE_N / p.NTHRESH.clip(min=EPS), k.SURFACE_P / p.PTHRESH.clip(min=EPS)),
            k.SURFACE_K / p.KTHRESH.clip(min=EPS),
        )
        r.DRRT1 = p.RDRRTB(k.DVS)
        r.DRRT2 = p.RDRROS(k.RFOS)
        r.DRRT3 = p.RDRRNPK(RDRNPK)

        r.DRRT = s.WRT * np.clip(np.maximum(r.DRRT1, r.DRRT2 + r.DRRT3), 0.0, 1.0)
        r.GWRT = r.GRRT - r.DRRT

        r.RR = np.minimum((s.RDM - s.RD), p.RRI)

        r.RR = np.where(k.FR == 0.0, 0.0, r.RR)

        r.RR = np.where(_emerging, 0.0, r.RR)
        r.GRRT = np.where(_emerging, 0.0, r.GRRT)
        r.DRRT1 = np.where(_emerging, 0.0, r.DRRT1)
        r.DRRT2 = np.where(_emerging, 0.0, r.DRRT2)
        r.DRRT3 = np.where(_emerging, 0.0, r.DRRT3)
        r.DRRT = np.where(_emerging, 0.0, r.DRRT)
        r.GWRT = np.where(_emerging, 0.0, r.GWRT)

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate rates for new states"""
        r = self.rates
        s = self.states

        s.WRT = s.WRT + r.GWRT
        s.DWRT = s.DWRT + r.DRRT
        s.TWRT = s.WRT + s.DWRT
        s.RD = s.RD + r.RR

        self.states._update_kiosk()

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset all states and rates to initial values"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates

        rdmax = np.maximum(p.RDI, np.minimum(p.RDMCR, p.RDMSOL))
        RDM = rdmax
        RD = p.RDI

        WRT = p.TDWI * self.kiosk.FR
        DWRT = 0.0
        TWRT = WRT + DWRT

        s.RD = np.where(inds, RD, s.RD).detach()
        s.RDM = np.where(inds, RDM, s.RDM).detach()
        s.WRT = np.where(inds, WRT, s.WRT).detach()
        s.DWRT = np.where(inds, DWRT, s.DWRT).detach()
        s.TWRT = np.where(inds, TWRT, s.TWRT).detach()

        r.RR = np.where(inds, 0.0, r.RR).detach()
        r.GRRT = np.where(inds, 0.0, r.GRRT).detach()
        r.DRRT1 = np.where(inds, 0.0, r.DRRT1).detach()
        r.DRRT2 = np.where(inds, 0.0, r.DRRT2).detach()
        r.DRRT3 = np.where(inds, 0.0, r.DRRT3).detach()
        r.DRRT = np.where(inds, 0.0, r.DRRT).detach()
        r.GWRT = np.where(inds, 0.0, r.GWRT).detach()

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.WRT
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
        return {}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
