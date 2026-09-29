"""
Performs bookkeeping for how NPK is translocated around roots, leaves, and stems

Written by: Will Solow, 2025
"""

from datetime import date

import torch
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    Tensor,
    VariableKiosk,
)
from wf_engine.util import EPS


class NPK_Translocation_TensorBatch(BatchTensorModel):
    class Parameters(ParamTemplate):
        NRESIDLV = Tensor(-99.0)
        NRESIDST = Tensor(-99.0)
        NRESIDRT = Tensor(-99.0)

        PRESIDLV = Tensor(-99.0)
        PRESIDST = Tensor(-99.0)
        PRESIDRT = Tensor(-99.0)

        KRESIDLV = Tensor(-99.0)
        KRESIDST = Tensor(-99.0)
        KRESIDRT = Tensor(-99.0)

        NPK_TRANSLRT_FR = Tensor(-99.0)
        DVS_NPK_TRANSL = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        NTRANSLOCATABLELV = Tensor(-99.0)
        NTRANSLOCATABLEST = Tensor(-99.0)
        NTRANSLOCATABLERT = Tensor(-99.0)

        PTRANSLOCATABLELV = Tensor(-99.0)
        PTRANSLOCATABLEST = Tensor(-99.0)
        PTRANSLOCATABLERT = Tensor(-99.0)

        KTRANSLOCATABLELV = Tensor(-99.0)
        KTRANSLOCATABLEST = Tensor(-99.0)
        KTRANSLOCATABLERT = Tensor(-99.0)

        NTRANSLOCATABLE = Tensor(-99.0)
        PTRANSLOCATABLE = Tensor(-99.0)
        KTRANSLOCATABLE = Tensor(-99.0)

    class RateVariables(RatesTemplate):
        RNTRANSLOCATIONLV = Tensor(-99.0)
        RNTRANSLOCATIONST = Tensor(-99.0)
        RNTRANSLOCATIONRT = Tensor(-99.0)

        RPTRANSLOCATIONLV = Tensor(-99.0)
        RPTRANSLOCATIONST = Tensor(-99.0)
        RPTRANSLOCATIONRT = Tensor(-99.0)

        RKTRANSLOCATIONLV = Tensor(-99.0)
        RKTRANSLOCATIONST = Tensor(-99.0)
        RKTRANSLOCATIONRT = Tensor(-99.0)

    def __init__(
        self,
        day: date,
        kiosk: VariableKiosk,
        parvalues: dict,
        device: torch.device,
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

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: torch.Tensor) -> None:
        """Calculate rates for integration"""
        r = self.rates
        s = self.states
        k = self.kiosk

        NTRANS_mask = s.NTRANSLOCATABLE > 0
        PTRANS_mask = s.PTRANSLOCATABLE > 0
        KTRANS_mask = s.KTRANSLOCATABLE > 0

        r.RNTRANSLOCATIONLV = NTRANS_mask * (k.RNUPTAKESO * s.NTRANSLOCATABLELV / s.NTRANSLOCATABLE.clamp(min=EPS))
        r.RNTRANSLOCATIONST = NTRANS_mask * (k.RNUPTAKESO * s.NTRANSLOCATABLEST / s.NTRANSLOCATABLE.clamp(min=EPS))
        r.RNTRANSLOCATIONRT = NTRANS_mask * (k.RNUPTAKESO * s.NTRANSLOCATABLERT / s.NTRANSLOCATABLE.clamp(min=EPS))

        r.RPTRANSLOCATIONLV = PTRANS_mask * (k.RPUPTAKESO * s.PTRANSLOCATABLELV / s.PTRANSLOCATABLE.clamp(min=EPS))
        r.RPTRANSLOCATIONST = PTRANS_mask * (k.RPUPTAKESO * s.PTRANSLOCATABLEST / s.PTRANSLOCATABLE.clamp(min=EPS))
        r.RPTRANSLOCATIONRT = PTRANS_mask * (k.RPUPTAKESO * s.PTRANSLOCATABLERT / s.PTRANSLOCATABLE.clamp(min=EPS))

        r.RKTRANSLOCATIONLV = KTRANS_mask * (k.RKUPTAKESO * s.KTRANSLOCATABLELV / s.KTRANSLOCATABLE.clamp(min=EPS))
        r.RKTRANSLOCATIONST = KTRANS_mask * (k.RKUPTAKESO * s.KTRANSLOCATABLEST / s.KTRANSLOCATABLE.clamp(min=EPS))
        r.RKTRANSLOCATIONRT = KTRANS_mask * (k.RKUPTAKESO * s.KTRANSLOCATABLERT / s.KTRANSLOCATABLE.clamp(min=EPS))

        r.RNTRANSLOCATIONLV[_emerging] = 0.0
        r.RNTRANSLOCATIONST[_emerging] = 0.0
        r.RNTRANSLOCATIONRT[_emerging] = 0.0

        r.RPTRANSLOCATIONLV[_emerging] = 0.0
        r.RPTRANSLOCATIONST[_emerging] = 0.0
        r.RPTRANSLOCATIONRT[_emerging] = 0.0

        r.RKTRANSLOCATIONLV[_emerging] = 0.0
        r.RKTRANSLOCATIONST[_emerging] = 0.0
        r.RKTRANSLOCATIONRT[_emerging] = 0.0

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate state rates"""
        p = self.params
        s = self.states
        k = self.kiosk

        s.NTRANSLOCATABLELV = torch.clamp(k.NAMOUNTLV - k.WLV * p.NRESIDLV, min=0.0)
        s.NTRANSLOCATABLEST = torch.clamp(k.NAMOUNTST - k.WST * p.NRESIDST, min=0.0)
        s.NTRANSLOCATABLERT = torch.clamp(k.NAMOUNTRT - k.WRT * p.NRESIDRT, min=0.0)

        s.PTRANSLOCATABLELV = torch.clamp(k.PAMOUNTLV - k.WLV * p.PRESIDLV, min=0.0)
        s.PTRANSLOCATABLEST = torch.clamp(k.PAMOUNTST - k.WST * p.PRESIDST, min=0.0)
        s.PTRANSLOCATABLERT = torch.clamp(k.PAMOUNTRT - k.WRT * p.PRESIDRT, min=0.0)

        s.KTRANSLOCATABLELV = torch.clamp(k.KAMOUNTLV - k.WLV * p.KRESIDLV, min=0.0)
        s.KTRANSLOCATABLEST = torch.clamp(k.KAMOUNTST - k.WST * p.KRESIDST, min=0.0)
        s.KTRANSLOCATABLERT = torch.clamp(k.KAMOUNTRT - k.WRT * p.KRESIDRT, min=0.0)

        DVS_mask = k.DVS > p.DVS_NPK_TRANSL

        s.NTRANSLOCATABLE = DVS_mask * (s.NTRANSLOCATABLELV + s.NTRANSLOCATABLEST + s.NTRANSLOCATABLERT)
        s.PTRANSLOCATABLE = DVS_mask * (s.PTRANSLOCATABLELV + s.PTRANSLOCATABLEST + s.PTRANSLOCATABLERT)
        s.KTRANSLOCATABLE = DVS_mask * (s.KTRANSLOCATABLELV + s.KTRANSLOCATABLEST + s.KTRANSLOCATABLERT)

        self.states._update_kiosk()

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset states and rates"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds
        r = self.rates
        s = self.states

        s.NTRANSLOCATABLELV[inds] = 0.0
        s.NTRANSLOCATABLEST[inds] = 0.0
        s.NTRANSLOCATABLERT[inds] = 0.0

        s.PTRANSLOCATABLELV[inds] = 0.0
        s.PTRANSLOCATABLEST[inds] = 0.0
        s.PTRANSLOCATABLERT[inds] = 0.0

        s.KTRANSLOCATABLELV[inds] = 0.0
        s.KTRANSLOCATABLEST[inds] = 0.0
        s.KTRANSLOCATABLERT[inds] = 0.0

        s.NTRANSLOCATABLE[inds] = 0.0
        s.PTRANSLOCATABLE[inds] = 0.0
        s.KTRANSLOCATABLE[inds] = 0.0

        r.RNTRANSLOCATIONLV[inds] = 0.0
        r.RNTRANSLOCATIONST[inds] = 0.0
        r.RNTRANSLOCATIONRT[inds] = 0.0

        r.RPTRANSLOCATIONLV[inds] = 0.0
        r.RPTRANSLOCATIONST[inds] = 0.0
        r.RPTRANSLOCATIONRT[inds] = 0.0

        r.RKTRANSLOCATIONLV[inds] = 0.0
        r.RKTRANSLOCATIONST[inds] = 0.0
        r.RKTRANSLOCATIONRT[inds] = 0.0

        s._update_kiosk()
        r._update_kiosk()

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None or len(va) == 0:
            return self.states.NTRANSLOCATABLE
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[:, i] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[:, i] = getattr(self.rates, v)
            return output_vars

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {}

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
