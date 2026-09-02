"""
Performs bookkeeping for how NPK is translocated around roots, leaves, and stems

Written by: Will Solow, 2025
"""

from datetime import date

import numpy as np
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS


class NPK_Translocation_NpBatch(BatchTensorModel):
    class Parameters(ParamTemplate):
        NRESIDLV = NDArray(-99.0)
        NRESIDST = NDArray(-99.0)
        NRESIDRT = NDArray(-99.0)

        PRESIDLV = NDArray(-99.0)
        PRESIDST = NDArray(-99.0)
        PRESIDRT = NDArray(-99.0)

        KRESIDLV = NDArray(-99.0)
        KRESIDST = NDArray(-99.0)
        KRESIDRT = NDArray(-99.0)

        NPK_TRANSLRT_FR = NDArray(-99.0)
        DVS_NPK_TRANSL = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        NTRANSLOCATABLELV = NDArray(-99.0)
        NTRANSLOCATABLEST = NDArray(-99.0)
        NTRANSLOCATABLERT = NDArray(-99.0)

        PTRANSLOCATABLELV = NDArray(-99.0)
        PTRANSLOCATABLEST = NDArray(-99.0)
        PTRANSLOCATABLERT = NDArray(-99.0)

        KTRANSLOCATABLELV = NDArray(-99.0)
        KTRANSLOCATABLEST = NDArray(-99.0)
        KTRANSLOCATABLERT = NDArray(-99.0)

        NTRANSLOCATABLE = NDArray(-99.0)
        PTRANSLOCATABLE = NDArray(-99.0)
        KTRANSLOCATABLE = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        RNTRANSLOCATIONLV = NDArray(-99.0)
        RNTRANSLOCATIONST = NDArray(-99.0)
        RNTRANSLOCATIONRT = NDArray(-99.0)

        RPTRANSLOCATIONLV = NDArray(-99.0)
        RPTRANSLOCATIONST = NDArray(-99.0)
        RPTRANSLOCATIONRT = NDArray(-99.0)

        RKTRANSLOCATIONLV = NDArray(-99.0)
        RKTRANSLOCATIONST = NDArray(-99.0)
        RKTRANSLOCATIONRT = NDArray(-99.0)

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

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            NTRANSLOCATABLELV=0.0,
            NTRANSLOCATABLEST=0.0,
            NTRANSLOCATABLERT=0.0,
            PTRANSLOCATABLELV=0.0,
            PTRANSLOCATABLEST=0.0,
            PTRANSLOCATABLERT=0.0,
            KTRANSLOCATABLELV=0.0,
            KTRANSLOCATABLEST=0.0,
            KTRANSLOCATABLERT=0.0,
            NTRANSLOCATABLE=0.0,
            PTRANSLOCATABLE=0.0,
            KTRANSLOCATABLE=0.0,
            publish=["NTRANSLOCATABLE", "PTRANSLOCATABLE", "KTRANSLOCATABLE"],
            device=self.device,
        )

        self.rates = self.RateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=[
                "RNTRANSLOCATIONLV",
                "RNTRANSLOCATIONST",
                "RNTRANSLOCATIONRT",
                "RPTRANSLOCATIONLV",
                "RPTRANSLOCATIONST",
                "RPTRANSLOCATIONRT",
                "RKTRANSLOCATIONLV",
                "RKTRANSLOCATIONST",
                "RKTRANSLOCATIONRT",
            ],
            device=self.device,
        )

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> None:
        """Calculate rates for integration"""
        r = self.rates
        s = self.states
        k = self.kiosk

        r.RNTRANSLOCATIONLV = np.where(
            s.NTRANSLOCATABLE > 0,
            k.RNUPTAKESO * s.NTRANSLOCATABLELV / s.NTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RNTRANSLOCATIONST = np.where(
            s.NTRANSLOCATABLE > 0,
            k.RNUPTAKESO * s.NTRANSLOCATABLEST / s.NTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RNTRANSLOCATIONRT = np.where(
            s.NTRANSLOCATABLE > 0,
            k.RNUPTAKESO * s.NTRANSLOCATABLERT / s.NTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )

        r.RPTRANSLOCATIONLV = np.where(
            s.PTRANSLOCATABLE > 0,
            k.RPUPTAKESO * s.PTRANSLOCATABLELV / s.PTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RPTRANSLOCATIONST = np.where(
            s.PTRANSLOCATABLE > 0,
            k.RPUPTAKESO * s.PTRANSLOCATABLEST / s.PTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RPTRANSLOCATIONRT = np.where(
            s.PTRANSLOCATABLE > 0,
            k.RPUPTAKESO * s.PTRANSLOCATABLERT / s.PTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )

        r.RKTRANSLOCATIONLV = np.where(
            s.KTRANSLOCATABLE > 0,
            k.RKUPTAKESO * s.KTRANSLOCATABLELV / s.KTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RKTRANSLOCATIONST = np.where(
            s.KTRANSLOCATABLE > 0,
            k.RKUPTAKESO * s.KTRANSLOCATABLEST / s.KTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )
        r.RKTRANSLOCATIONRT = np.where(
            s.KTRANSLOCATABLE > 0,
            k.RKUPTAKESO * s.KTRANSLOCATABLERT / s.KTRANSLOCATABLE.clip(min=EPS),
            0.0,
        )

        r.RNTRANSLOCATIONLV = np.where(_emerging, 0.0, r.RNTRANSLOCATIONLV)
        r.RNTRANSLOCATIONST = np.where(_emerging, 0.0, r.RNTRANSLOCATIONST)
        r.RNTRANSLOCATIONRT = np.where(_emerging, 0.0, r.RNTRANSLOCATIONRT)

        r.RPTRANSLOCATIONLV = np.where(_emerging, 0.0, r.RPTRANSLOCATIONLV)
        r.RPTRANSLOCATIONST = np.where(_emerging, 0.0, r.RPTRANSLOCATIONST)
        r.RPTRANSLOCATIONRT = np.where(_emerging, 0.0, r.RPTRANSLOCATIONRT)

        r.RKTRANSLOCATIONLV = np.where(_emerging, 0.0, r.RKTRANSLOCATIONLV)
        r.RKTRANSLOCATIONST = np.where(_emerging, 0.0, r.RKTRANSLOCATIONST)
        r.RKTRANSLOCATIONRT = np.where(_emerging, 0.0, r.RKTRANSLOCATIONRT)

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate state rates"""
        p = self.params
        s = self.states
        k = self.kiosk

        s.NTRANSLOCATABLELV = np.clip(k.NAMOUNTLV - k.WLV * p.NRESIDLV, min=0.0)
        s.NTRANSLOCATABLEST = np.clip(k.NAMOUNTST - k.WST * p.NRESIDST, min=0.0)
        s.NTRANSLOCATABLERT = np.clip(k.NAMOUNTRT - k.WRT * p.NRESIDRT, min=0.0)

        s.PTRANSLOCATABLELV = np.clip(k.PAMOUNTLV - k.WLV * p.PRESIDLV, min=0.0)
        s.PTRANSLOCATABLEST = np.clip(k.PAMOUNTST - k.WST * p.PRESIDST, min=0.0)
        s.PTRANSLOCATABLERT = np.clip(k.PAMOUNTRT - k.WRT * p.PRESIDRT, min=0.0)

        s.KTRANSLOCATABLELV = np.clip(k.KAMOUNTLV - k.WLV * p.KRESIDLV, min=0.0)
        s.KTRANSLOCATABLEST = np.clip(k.KAMOUNTST - k.WST * p.KRESIDST, min=0.0)
        s.KTRANSLOCATABLERT = np.clip(k.KAMOUNTRT - k.WRT * p.KRESIDRT, min=0.0)

        s.NTRANSLOCATABLE = np.where(
            k.DVS > p.DVS_NPK_TRANSL,
            s.NTRANSLOCATABLELV + s.NTRANSLOCATABLEST + s.NTRANSLOCATABLERT,
            0.0,
        )
        s.PTRANSLOCATABLE = np.where(
            k.DVS > p.DVS_NPK_TRANSL,
            s.PTRANSLOCATABLELV + s.PTRANSLOCATABLEST + s.PTRANSLOCATABLERT,
            0.0,
        )
        s.KTRANSLOCATABLE = np.where(
            k.DVS > p.DVS_NPK_TRANSL,
            s.KTRANSLOCATABLELV + s.KTRANSLOCATABLEST + s.KTRANSLOCATABLERT,
            0.0,
        )

        self.states._update_kiosk()

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds
        r = self.rates
        s = self.states

        s.NTRANSLOCATABLELV = np.where(inds, 0.0, s.NTRANSLOCATABLELV).detach()
        s.NTRANSLOCATABLEST = np.where(inds, 0.0, s.NTRANSLOCATABLEST).detach()
        s.NTRANSLOCATABLERT = np.where(inds, 0.0, s.NTRANSLOCATABLERT).detach()

        s.PTRANSLOCATABLELV = np.where(inds, 0.0, s.PTRANSLOCATABLELV).detach()
        s.PTRANSLOCATABLEST = np.where(inds, 0.0, s.PTRANSLOCATABLEST).detach()
        s.PTRANSLOCATABLERT = np.where(inds, 0.0, s.PTRANSLOCATABLERT).detach()

        s.KTRANSLOCATABLELV = np.where(inds, 0.0, s.KTRANSLOCATABLELV).detach()
        s.KTRANSLOCATABLEST = np.where(inds, 0.0, s.KTRANSLOCATABLEST).detach()
        s.KTRANSLOCATABLERT = np.where(inds, 0.0, s.KTRANSLOCATABLERT).detach()

        s.NTRANSLOCATABLE = np.where(inds, 0.0, s.NTRANSLOCATABLE).detach()
        s.PTRANSLOCATABLE = np.where(inds, 0.0, s.PTRANSLOCATABLE).detach()
        s.KTRANSLOCATABLE = np.where(inds, 0.0, s.KTRANSLOCATABLE).detach()

        r.RNTRANSLOCATIONLV = np.where(inds, 0.0, r.RNTRANSLOCATIONLV).detach()
        r.RNTRANSLOCATIONST = np.where(inds, 0.0, r.RNTRANSLOCATIONST).detach()
        r.RNTRANSLOCATIONRT = np.where(inds, 0.0, r.RNTRANSLOCATIONRT).detach()

        r.RPTRANSLOCATIONLV = np.where(inds, 0.0, r.RPTRANSLOCATIONLV).detach()
        r.RPTRANSLOCATIONST = np.where(inds, 0.0, r.RPTRANSLOCATIONST).detach()
        r.RPTRANSLOCATIONRT = np.where(inds, 0.0, r.RPTRANSLOCATIONRT).detach()

        r.RKTRANSLOCATIONLV = np.where(inds, 0.0, r.RKTRANSLOCATIONLV).detach()
        r.RKTRANSLOCATIONST = np.where(inds, 0.0, r.RKTRANSLOCATIONST).detach()
        r.RKTRANSLOCATIONRT = np.where(inds, 0.0, r.RKTRANSLOCATIONRT).detach()

        s._update_kiosk()
        r._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.NTRANSLOCATABLE
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[:, i] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[:, i] = getattr(self.rates, v)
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
