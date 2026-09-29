"""Overall implementation for the NPK dynamics of the crop including
subclasses to
    * NPK Demand Uptake
    * NPK Stress
    * NPK Translocation

Written by Will Solow, 2024
"""

from datetime import date

import torch
from traitlets_pcse import Instance
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    Tensor,
    TensorBatchAfgenTrait,
    VariableKiosk,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_nutrients.tensor_batch_npk_demand_uptake import (
    NPK_Demand_Uptake_TensorBatch as NPK_Demand_Uptake,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_nutrients.tensor_batch_npk_translocation import (
    NPK_Translocation_TensorBatch as NPK_Translocation,
)


class NPK_Crop_Dynamics_TensorBatch(BatchTensorModel):
    """Implementation of overall NPK crop dynamics."""

    translocation = Instance(BatchTensorModel)
    demand_uptake = Instance(BatchTensorModel)

    NAMOUNTLVI = Tensor(-99.0)
    NAMOUNTSTI = Tensor(-99.0)
    NAMOUNTRTI = Tensor(-99.0)
    NAMOUNTSOI = Tensor(-99.0)

    PAMOUNTLVI = Tensor(-99.0)
    PAMOUNTSTI = Tensor(-99.0)
    PAMOUNTRTI = Tensor(-99.0)
    PAMOUNTSOI = Tensor(-99.0)

    KAMOUNTLVI = Tensor(-99.0)
    KAMOUNTSTI = Tensor(-99.0)
    KAMOUNTRTI = Tensor(-99.0)
    KAMOUNTSOI = Tensor(-99.0)

    class Parameters(ParamTemplate):
        NMAXLV_TB = TensorBatchAfgenTrait()
        PMAXLV_TB = TensorBatchAfgenTrait()
        KMAXLV_TB = TensorBatchAfgenTrait()
        NMAXST_FR = Tensor(-99.0)
        NMAXRT_FR = Tensor(-99.0)
        PMAXST_FR = Tensor(-99.0)
        PMAXRT_FR = Tensor(-99.0)
        KMAXST_FR = Tensor(-99.0)
        KMAXRT_FR = Tensor(-99.0)
        NRESIDLV = Tensor(-99.0)
        NRESIDST = Tensor(-99.0)
        NRESIDRT = Tensor(-99.0)
        PRESIDLV = Tensor(-99.0)
        PRESIDST = Tensor(-99.0)
        PRESIDRT = Tensor(-99.0)
        KRESIDLV = Tensor(-99.0)
        KRESIDST = Tensor(-99.0)
        KRESIDRT = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        NAMOUNTLV = Tensor(-99.0)
        PAMOUNTLV = Tensor(-99.0)
        KAMOUNTLV = Tensor(-99.0)

        NAMOUNTST = Tensor(-99.0)
        PAMOUNTST = Tensor(-99.0)
        KAMOUNTST = Tensor(-99.0)

        NAMOUNTSO = Tensor(-99.0)
        PAMOUNTSO = Tensor(-99.0)
        KAMOUNTSO = Tensor(-99.0)

        NAMOUNTRT = Tensor(-99.0)
        PAMOUNTRT = Tensor(-99.0)
        KAMOUNTRT = Tensor(-99.0)

        NUPTAKETOTAL = Tensor(-99.0)
        PUPTAKETOTAL = Tensor(-99.0)
        KUPTAKETOTAL = Tensor(-99.0)
        NFIXTOTAL = Tensor(-99.0)

        NlossesTotal = Tensor(-99.0)
        PlossesTotal = Tensor(-99.0)
        KlossesTotal = Tensor(-99.0)

    class RateVariables(RatesTemplate):
        RNAMOUNTLV = Tensor(-99.0)
        RPAMOUNTLV = Tensor(-99.0)
        RKAMOUNTLV = Tensor(-99.0)

        RNAMOUNTST = Tensor(-99.0)
        RPAMOUNTST = Tensor(-99.0)
        RKAMOUNTST = Tensor(-99.0)

        RNAMOUNTRT = Tensor(-99.0)
        RPAMOUNTRT = Tensor(-99.0)
        RKAMOUNTRT = Tensor(-99.0)

        RNAMOUNTSO = Tensor(-99.0)
        RPAMOUNTSO = Tensor(-99.0)
        RKAMOUNTSO = Tensor(-99.0)

        RNDEATHLV = Tensor(-99.0)
        RNDEATHST = Tensor(-99.0)
        RNDEATHRT = Tensor(-99.0)

        RPDEATHLV = Tensor(-99.0)
        RPDEATHST = Tensor(-99.0)
        RPDEATHRT = Tensor(-99.0)

        RKDEATHLV = Tensor(-99.0)
        RKDEATHST = Tensor(-99.0)
        RKDEATHRT = Tensor(-99.0)

        RNLOSS = Tensor(-99.0)
        RPLOSS = Tensor(-99.0)
        RKLOSS = Tensor(-99.0)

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

        self.translocation = NPK_Translocation(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.demand_uptake = NPK_Demand_Uptake(day, self.kiosk, parvalues, self.device, num_models=self.num_models)

        p = self.params
        k = self.kiosk

        NAMOUNTLV = k.WLV * p.NMAXLV_TB(k.DVS)
        NAMOUNTST = k.WST * p.NMAXLV_TB(k.DVS) * p.NMAXST_FR
        NAMOUNTRT = k.WRT * p.NMAXLV_TB(k.DVS) * p.NMAXRT_FR
        NAMOUNTSO = torch.zeros(self.num_models, device=self.device)

        PAMOUNTLV = k.WLV * p.PMAXLV_TB(k.DVS)
        PAMOUNTST = k.WST * p.PMAXLV_TB(k.DVS) * p.PMAXST_FR
        PAMOUNTRT = k.WRT * p.PMAXLV_TB(k.DVS) * p.PMAXRT_FR
        PAMOUNTSO = torch.zeros(self.num_models, device=self.device)

        KAMOUNTLV = k.WLV * p.KMAXLV_TB(k.DVS)
        KAMOUNTST = k.WST * p.KMAXLV_TB(k.DVS) * p.KMAXST_FR
        KAMOUNTRT = k.WRT * p.KMAXLV_TB(k.DVS) * p.KMAXRT_FR
        KAMOUNTSO = torch.zeros(self.num_models, device=self.device)

        self.NAMOUNTLVI = NAMOUNTLV.clone()
        self.NAMOUNTSTI = NAMOUNTST.clone()
        self.NAMOUNTRTI = NAMOUNTRT.clone()
        self.NAMOUNTSOI = NAMOUNTSO.clone()
        self.PAMOUNTLVI = PAMOUNTLV.clone()
        self.PAMOUNTSTI = PAMOUNTST.clone()
        self.PAMOUNTRTI = PAMOUNTRT.clone()
        self.PAMOUNTSOI = PAMOUNTSO.clone()
        self.KAMOUNTLVI = KAMOUNTLV.clone()
        self.KAMOUNTSTI = KAMOUNTST.clone()
        self.KAMOUNTRTI = KAMOUNTRT.clone()
        self.KAMOUNTSOI = KAMOUNTSO.clone()

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=[
                "NAMOUNTLV",
                "NAMOUNTST",
                "NAMOUNTRT",
                "PAMOUNTLV",
                "PAMOUNTST",
                "PAMOUNTRT",
                "KAMOUNTLV",
                "KAMOUNTST",
                "KAMOUNTRT",
                "NAMOUNTSO",
                "PAMOUNTSO",
                "KAMOUNTSO",
            ],
            NAMOUNTLV=NAMOUNTLV,
            NAMOUNTST=NAMOUNTST,
            NAMOUNTRT=NAMOUNTRT,
            NAMOUNTSO=NAMOUNTSO,
            PAMOUNTLV=PAMOUNTLV,
            PAMOUNTST=PAMOUNTST,
            PAMOUNTRT=PAMOUNTRT,
            PAMOUNTSO=PAMOUNTSO,
            KAMOUNTLV=KAMOUNTLV,
            KAMOUNTST=KAMOUNTST,
            KAMOUNTRT=KAMOUNTRT,
            KAMOUNTSO=KAMOUNTSO,
            NUPTAKETOTAL=0,
            PUPTAKETOTAL=0.0,
            KUPTAKETOTAL=0.0,
            NFIXTOTAL=0.0,
            NlossesTotal=0,
            PlossesTotal=0.0,
            KlossesTotal=0.0,
            device=self.device,
        )

        self.rates = self.RateVariables(num_models=self.num_models, kiosk=self.kiosk, publish=[], device=self.device)

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: torch.Tensor) -> None:
        """Calculate state rates"""
        r = self.rates
        p = self.params
        k = self.kiosk

        self.demand_uptake.calc_rates(day, drv, _emerging)
        self.translocation.calc_rates(day, drv, _emerging)

        r.RNDEATHLV = p.NRESIDLV * k.DRLV
        r.RNDEATHST = p.NRESIDST * k.DRST
        r.RNDEATHRT = p.NRESIDRT * k.DRRT

        r.RPDEATHLV = p.PRESIDLV * k.DRLV
        r.RPDEATHST = p.PRESIDST * k.DRST
        r.RPDEATHRT = p.PRESIDRT * k.DRRT

        r.RKDEATHLV = p.KRESIDLV * k.DRLV
        r.RKDEATHST = p.KRESIDST * k.DRST
        r.RKDEATHRT = p.KRESIDRT * k.DRRT

        r.RNAMOUNTLV = k.RNUPTAKELV - k.RNTRANSLOCATIONLV - r.RNDEATHLV
        r.RNAMOUNTST = k.RNUPTAKEST - k.RNTRANSLOCATIONST - r.RNDEATHST
        r.RNAMOUNTRT = k.RNUPTAKERT - k.RNTRANSLOCATIONRT - r.RNDEATHRT
        r.RNAMOUNTSO = k.RNUPTAKESO

        r.RPAMOUNTLV = k.RPUPTAKELV - k.RPTRANSLOCATIONLV - r.RPDEATHLV
        r.RPAMOUNTST = k.RPUPTAKEST - k.RPTRANSLOCATIONST - r.RPDEATHST
        r.RPAMOUNTRT = k.RPUPTAKERT - k.RPTRANSLOCATIONRT - r.RPDEATHRT
        r.RPAMOUNTSO = k.RPUPTAKESO

        r.RKAMOUNTLV = k.RKUPTAKELV - k.RKTRANSLOCATIONLV - r.RKDEATHLV
        r.RKAMOUNTST = k.RKUPTAKEST - k.RKTRANSLOCATIONST - r.RKDEATHST
        r.RKAMOUNTRT = k.RKUPTAKERT - k.RKTRANSLOCATIONRT - r.RKDEATHRT
        r.RKAMOUNTSO = k.RKUPTAKESO

        r.RNLOSS = r.RNDEATHLV + r.RNDEATHST + r.RNDEATHRT
        r.RPLOSS = r.RPDEATHLV + r.RPDEATHST + r.RPDEATHRT
        r.RKLOSS = r.RKDEATHLV + r.RKDEATHST + r.RKDEATHRT

        # Evaluate to 0 when emerging
        r.RNAMOUNTLV[_emerging] = 0.0
        r.RPAMOUNTLV[_emerging] = 0.0
        r.RKAMOUNTLV[_emerging] = 0.0

        r.RNAMOUNTST[_emerging] = 0.0
        r.RPAMOUNTST[_emerging] = 0.0
        r.RKAMOUNTST[_emerging] = 0.0

        r.RNAMOUNTRT[_emerging] = 0.0
        r.RPAMOUNTRT[_emerging] = 0.0
        r.RKAMOUNTRT[_emerging] = 0.0

        r.RNAMOUNTSO[_emerging] = 0.0
        r.RPAMOUNTSO[_emerging] = 0.0
        r.RKAMOUNTSO[_emerging] = 0.0

        r.RNDEATHLV[_emerging] = 0.0
        r.RNDEATHST[_emerging] = 0.0
        r.RNDEATHRT[_emerging] = 0.0

        r.RPDEATHLV[_emerging] = 0.0
        r.RPDEATHST[_emerging] = 0.0
        r.RPDEATHRT[_emerging] = 0.0

        r.RKDEATHLV[_emerging] = 0.0
        r.RKDEATHST[_emerging] = 0.0
        r.RKDEATHRT[_emerging] = 0.0

        r.RNLOSS[_emerging] = 0.0
        r.RPLOSS[_emerging] = 0.0
        r.RKLOSS[_emerging] = 0.0

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate state rates"""
        r = self.rates
        s = self.states
        k = self.kiosk

        s.NAMOUNTLV = s.NAMOUNTLV + r.RNAMOUNTLV
        s.NAMOUNTST = s.NAMOUNTST + r.RNAMOUNTST
        s.NAMOUNTRT = s.NAMOUNTRT + r.RNAMOUNTRT
        s.NAMOUNTSO = s.NAMOUNTSO + r.RNAMOUNTSO

        s.PAMOUNTLV = s.PAMOUNTLV + r.RPAMOUNTLV
        s.PAMOUNTST = s.PAMOUNTST + r.RPAMOUNTST
        s.PAMOUNTRT = s.PAMOUNTRT + r.RPAMOUNTRT
        s.PAMOUNTSO = s.PAMOUNTSO + r.RPAMOUNTSO

        s.KAMOUNTLV = s.KAMOUNTLV + r.RKAMOUNTLV
        s.KAMOUNTST = s.KAMOUNTST + r.RKAMOUNTST
        s.KAMOUNTRT = s.KAMOUNTRT + r.RKAMOUNTRT
        s.KAMOUNTSO = s.KAMOUNTSO + r.RKAMOUNTSO

        self.translocation.integrate(day, delt)
        self.demand_uptake.integrate(day, delt)

        s.NUPTAKETOTAL = s.NUPTAKETOTAL + k.RNUPTAKE
        s.PUPTAKETOTAL = s.PUPTAKETOTAL + k.RPUPTAKE
        s.KUPTAKETOTAL = s.KUPTAKETOTAL + k.RKUPTAKE
        s.NFIXTOTAL = s.NFIXTOTAL + k.RNFIXATION

        s.NlossesTotal = s.NlossesTotal + r.RNLOSS
        s.PlossesTotal = s.PlossesTotal + r.RPLOSS
        s.KlossesTotal = s.KlossesTotal + r.RKLOSS

        self.states._update_kiosk()

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset states and rates"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds

        self.translocation.reset(inds=inds)
        self.demand_uptake.reset(inds=inds)

        p = self.params
        s = self.states
        r = self.rates
        k = self.kiosk

        self.NAMOUNTLVI[inds] = k.WLV * p.NMAXLV_TB(k.DVS)
        self.NAMOUNTSTI[inds] = k.WST * p.NMAXLV_TB(k.DVS) * p.NMAXST_FR
        self.NAMOUNTRTI[inds] = k.WRT * p.NMAXLV_TB(k.DVS) * p.NMAXRT_FR
        self.NAMOUNTSOI[inds] = 0.0
        self.PAMOUNTLVI[inds] = k.WLV * p.PMAXLV_TB(k.DVS)
        self.PAMOUNTSTI[inds] = k.WST * p.PMAXLV_TB(k.DVS) * p.PMAXST_FR
        self.PAMOUNTRTI[inds] = k.WRT * p.PMAXLV_TB(k.DVS) * p.PMAXRT_FR
        self.PAMOUNTSOI[inds] = 0.0
        self.KAMOUNTLVI[inds] = k.WLV * p.KMAXLV_TB(k.DVS)
        self.KAMOUNTSTI[inds] = k.WST * p.KMAXLV_TB(k.DVS) * p.KMAXST_FR
        self.KAMOUNTRTI[inds] = k.WRT * p.KMAXLV_TB(k.DVS) * p.KMAXRT_FR
        self.KAMOUNTSOI[inds] = 0.0

        s.NAMOUNTLV[inds] = self.NAMOUNTLVI
        s.NAMOUNTST[inds] = self.NAMOUNTSTI
        s.NAMOUNTRT[inds] = self.NAMOUNTRTI
        s.NAMOUNTSO[inds] = self.NAMOUNTSOI
        s.PAMOUNTLV[inds] = self.PAMOUNTLVI
        s.PAMOUNTST[inds] = self.PAMOUNTSTI
        s.PAMOUNTRT[inds] = self.PAMOUNTRTI
        s.PAMOUNTSO[inds] = self.PAMOUNTSOI
        s.KAMOUNTLV[inds] = self.KAMOUNTLVI
        s.KAMOUNTST[inds] = self.KAMOUNTSTI
        s.KAMOUNTRT[inds] = self.KAMOUNTRTI
        s.KAMOUNTSO[inds] = self.KAMOUNTSOI
        s.NUPTAKETOTAL[inds] = 0.0
        s.PUPTAKETOTAL[inds] = 0.0
        s.KUPTAKETOTAL[inds] = 0.0
        s.NFIXTOTAL[inds] = 0.0
        s.NlossesTotal[inds] = 0.0
        s.PlossesTotal[inds] = 0.0
        s.KlossesTotal[inds] = 0.0

        r.RNAMOUNTLV[inds] = 0.0
        r.RPAMOUNTLV[inds] = 0.0
        r.RKAMOUNTLV[inds] = 0.0

        r.RNAMOUNTST[inds] = 0.0
        r.RPAMOUNTST[inds] = 0.0
        r.RKAMOUNTST[inds] = 0.0

        r.RNAMOUNTRT[inds] = 0.0
        r.RPAMOUNTRT[inds] = 0.0
        r.RKAMOUNTRT[inds] = 0.0

        r.RNAMOUNTSO[inds] = 0.0
        r.RPAMOUNTSO[inds] = 0.0
        r.RKAMOUNTSO[inds] = 0.0

        r.RNDEATHLV[inds] = 0.0
        r.RNDEATHST[inds] = 0.0
        r.RNDEATHRT[inds] = 0.0

        r.RPDEATHLV[inds] = 0.0
        r.RPDEATHST[inds] = 0.0
        r.RPDEATHRT[inds] = 0.0

        r.RKDEATHLV[inds] = 0.0
        r.RKDEATHST[inds] = 0.0
        r.RKDEATHRT[inds] = 0.0

        r.RNLOSS[inds] = 0.0
        r.RPLOSS[inds] = 0.0
        r.RKLOSS[inds] = 0.0

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None or len(va) == 0:
            return self.states.NUPTAKETOTAL
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
                elif v in self.kiosk:
                    output_vars[:, i] = getattr(self.kiosk, v)
            return output_vars

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {
            "NAMOUNTLVI",
            self.NAMOUNTLVI,
            "NAMOUNTSTI",
            self.NAMOUNTSTI,
            "NAMOUNTRTI",
            self.NAMOUNTRTI,
            "NAMOUNTSOI",
            self.NAMOUNTSOI,
            "PAMOUNTLVI",
            self.PAMOUNTLVI,
            "PAMOUNTSTI",
            self.PAMOUNTSTI,
            "PAMOUNTRTI",
            self.PAMOUNTRTI,
            "PAMOUNTSOI",
            self.PAMOUNTSOI,
            "KAMOUNTLVI",
            self.KAMOUNTLVI,
            "KAMOUNTSTI",
            self.KAMOUNTSTI,
            "KAMOUNTRTI",
            self.KAMOUNTRTI,
            "KAMOUNTSOI",
            self.KAMOUNTSOI,
        }

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
