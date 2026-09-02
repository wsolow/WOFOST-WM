"""Overall implementation for the NPK dynamics of the crop including
subclasses to
    * NPK Demand Uptake
    * NPK Stress
    * NPK Translocation

Written by Will Solow, 2024
"""

from datetime import date

import numpy as np
from traitlets_pcse import Instance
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
from wf_engine.models.wofost_np.np_batch_crop.np_batch_nutrients.np_batch_npk_demand_uptake import (
    NPK_Demand_Uptake_NpBatch as NPK_Demand_Uptake,
)
from wf_engine.models.wofost_np.np_batch_crop.np_batch_nutrients.np_batch_npk_translocation import (
    NPK_Translocation_NpBatch as NPK_Translocation,
)


class NPK_Crop_Dynamics_NpBatch(BatchTensorModel):
    """Implementation of overall NPK crop dynamics."""

    translocation = Instance(BatchTensorModel)
    demand_uptake = Instance(BatchTensorModel)

    NAMOUNTLVI = NDArray(-99.0)
    NAMOUNTSTI = NDArray(-99.0)
    NAMOUNTRTI = NDArray(-99.0)
    NAMOUNTSOI = NDArray(-99.0)

    PAMOUNTLVI = NDArray(-99.0)
    PAMOUNTSTI = NDArray(-99.0)
    PAMOUNTRTI = NDArray(-99.0)
    PAMOUNTSOI = NDArray(-99.0)

    KAMOUNTLVI = NDArray(-99.0)
    KAMOUNTSTI = NDArray(-99.0)
    KAMOUNTRTI = NDArray(-99.0)
    KAMOUNTSOI = NDArray(-99.0)

    class Parameters(ParamTemplate):
        NMAXLV_TB = NpBatchAfgenTrait()
        PMAXLV_TB = NpBatchAfgenTrait()
        KMAXLV_TB = NpBatchAfgenTrait()
        NMAXST_FR = NDArray(-99.0)
        NMAXRT_FR = NDArray(-99.0)
        PMAXST_FR = NDArray(-99.0)
        PMAXRT_FR = NDArray(-99.0)
        KMAXST_FR = NDArray(-99.0)
        KMAXRT_FR = NDArray(-99.0)
        NRESIDLV = NDArray(-99.0)
        NRESIDST = NDArray(-99.0)
        NRESIDRT = NDArray(-99.0)
        PRESIDLV = NDArray(-99.0)
        PRESIDST = NDArray(-99.0)
        PRESIDRT = NDArray(-99.0)
        KRESIDLV = NDArray(-99.0)
        KRESIDST = NDArray(-99.0)
        KRESIDRT = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        NAMOUNTLV = NDArray(-99.0)
        PAMOUNTLV = NDArray(-99.0)
        KAMOUNTLV = NDArray(-99.0)

        NAMOUNTST = NDArray(-99.0)
        PAMOUNTST = NDArray(-99.0)
        KAMOUNTST = NDArray(-99.0)

        NAMOUNTSO = NDArray(-99.0)
        PAMOUNTSO = NDArray(-99.0)
        KAMOUNTSO = NDArray(-99.0)

        NAMOUNTRT = NDArray(-99.0)
        PAMOUNTRT = NDArray(-99.0)
        KAMOUNTRT = NDArray(-99.0)

        NUPTAKETOTAL = NDArray(-99.0)
        PUPTAKETOTAL = NDArray(-99.0)
        KUPTAKETOTAL = NDArray(-99.0)
        NFIXTOTAL = NDArray(-99.0)

        NlossesTotal = NDArray(-99.0)
        PlossesTotal = NDArray(-99.0)
        KlossesTotal = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        RNAMOUNTLV = NDArray(-99.0)
        RPAMOUNTLV = NDArray(-99.0)
        RKAMOUNTLV = NDArray(-99.0)

        RNAMOUNTST = NDArray(-99.0)
        RPAMOUNTST = NDArray(-99.0)
        RKAMOUNTST = NDArray(-99.0)

        RNAMOUNTRT = NDArray(-99.0)
        RPAMOUNTRT = NDArray(-99.0)
        RKAMOUNTRT = NDArray(-99.0)

        RNAMOUNTSO = NDArray(-99.0)
        RPAMOUNTSO = NDArray(-99.0)
        RKAMOUNTSO = NDArray(-99.0)

        RNDEATHLV = NDArray(-99.0)
        RNDEATHST = NDArray(-99.0)
        RNDEATHRT = NDArray(-99.0)

        RPDEATHLV = NDArray(-99.0)
        RPDEATHST = NDArray(-99.0)
        RPDEATHRT = NDArray(-99.0)

        RKDEATHLV = NDArray(-99.0)
        RKDEATHST = NDArray(-99.0)
        RKDEATHRT = NDArray(-99.0)

        RNLOSS = NDArray(-99.0)
        RPLOSS = NDArray(-99.0)
        RKLOSS = NDArray(-99.0)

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

        self.translocation = NPK_Translocation(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.demand_uptake = NPK_Demand_Uptake(day, self.kiosk, parvalues, self.device, num_models=self.num_models)

        p = self.params
        k = self.kiosk

        self.NAMOUNTLVI = NAMOUNTLV = k.WLV * p.NMAXLV_TB(k.DVS)
        self.NAMOUNTSTI = NAMOUNTST = k.WST * p.NMAXLV_TB(k.DVS) * p.NMAXST_FR
        self.NAMOUNTRTI = NAMOUNTRT = k.WRT * p.NMAXLV_TB(k.DVS) * p.NMAXRT_FR
        self.NAMOUNTSOI = NAMOUNTSO = 0.0

        self.PAMOUNTLVI = PAMOUNTLV = k.WLV * p.PMAXLV_TB(k.DVS)
        self.PAMOUNTSTI = PAMOUNTST = k.WST * p.PMAXLV_TB(k.DVS) * p.PMAXST_FR
        self.PAMOUNTRTI = PAMOUNTRT = k.WRT * p.PMAXLV_TB(k.DVS) * p.PMAXRT_FR
        self.PAMOUNTSOI = PAMOUNTSO = 0.0

        self.KAMOUNTLVI = KAMOUNTLV = k.WLV * p.KMAXLV_TB(k.DVS)
        self.KAMOUNTSTI = KAMOUNTST = k.WST * p.KMAXLV_TB(k.DVS) * p.KMAXST_FR
        self.KAMOUNTRTI = KAMOUNTRT = k.WRT * p.KMAXLV_TB(k.DVS) * p.KMAXRT_FR
        self.KAMOUNTSOI = KAMOUNTSO = 0.0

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

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> None:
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
        r.RNAMOUNTLV = np.where(_emerging, 0.0, r.RNAMOUNTLV)
        r.RPAMOUNTLV = np.where(_emerging, 0.0, r.RPAMOUNTLV)
        r.RKAMOUNTLV = np.where(_emerging, 0.0, r.RKAMOUNTLV)

        r.RNAMOUNTST = np.where(_emerging, 0.0, r.RNAMOUNTST)
        r.RPAMOUNTST = np.where(_emerging, 0.0, r.RPAMOUNTST)
        r.RKAMOUNTST = np.where(_emerging, 0.0, r.RKAMOUNTST)

        r.RNAMOUNTRT = np.where(_emerging, 0.0, r.RNAMOUNTRT)
        r.RPAMOUNTRT = np.where(_emerging, 0.0, r.RPAMOUNTRT)
        r.RKAMOUNTRT = np.where(_emerging, 0.0, r.RKAMOUNTRT)

        r.RNAMOUNTSO = np.where(_emerging, 0.0, r.RNAMOUNTSO)
        r.RPAMOUNTSO = np.where(_emerging, 0.0, r.RPAMOUNTSO)
        r.RKAMOUNTSO = np.where(_emerging, 0.0, r.RKAMOUNTSO)

        r.RNDEATHLV = np.where(_emerging, 0.0, r.RNDEATHLV)
        r.RNDEATHST = np.where(_emerging, 0.0, r.RNDEATHST)
        r.RNDEATHRT = np.where(_emerging, 0.0, r.RNDEATHRT)

        r.RPDEATHLV = np.where(_emerging, 0.0, r.RPDEATHLV)
        r.RPDEATHST = np.where(_emerging, 0.0, r.RPDEATHST)
        r.RPDEATHRT = np.where(_emerging, 0.0, r.RPDEATHRT)

        r.RKDEATHLV = np.where(_emerging, 0.0, r.RKDEATHLV)
        r.RKDEATHST = np.where(_emerging, 0.0, r.RKDEATHST)
        r.RKDEATHRT = np.where(_emerging, 0.0, r.RKDEATHRT)

        r.RNLOSS = np.where(_emerging, 0.0, r.RNLOSS)
        r.RPLOSS = np.where(_emerging, 0.0, r.RPLOSS)
        r.RKLOSS = np.where(_emerging, 0.0, r.RKLOSS)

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

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        self.translocation.reset(day, inds=inds)
        self.demand_uptake.reset(day, inds=inds)

        p = self.params
        s = self.states
        r = self.rates
        k = self.kiosk

        self.NAMOUNTLVI = NAMOUNTLV = np.where(inds, k.WLV * p.NMAXLV_TB(k.DVS), self.NAMOUNTLVI).detach()
        self.NAMOUNTSTI = NAMOUNTST = np.where(inds, k.WST * p.NMAXLV_TB(k.DVS) * p.NMAXST_FR, self.NAMOUNTSTI).detach()
        self.NAMOUNTRTI = NAMOUNTRT = np.where(inds, k.WRT * p.NMAXLV_TB(k.DVS) * p.NMAXRT_FR, self.NAMOUNTRTI).detach()
        self.NAMOUNTSOI = NAMOUNTSO = np.where(inds, 0.0, self.NAMOUNTSOI).detach()

        self.PAMOUNTLVI = PAMOUNTLV = np.where(inds, k.WLV * p.PMAXLV_TB(k.DVS), self.PAMOUNTLVI).detach()
        self.PAMOUNTSTI = PAMOUNTST = np.where(inds, k.WST * p.PMAXLV_TB(k.DVS) * p.PMAXST_FR, self.PAMOUNTSTI).detach()
        self.PAMOUNTRTI = PAMOUNTRT = np.where(inds, k.WRT * p.PMAXLV_TB(k.DVS) * p.PMAXRT_FR, self.PAMOUNTRTI).detach()
        self.PAMOUNTSOI = PAMOUNTSO = np.where(inds, 0.0, self.PAMOUNTSOI).detach()

        self.KAMOUNTLVI = KAMOUNTLV = np.where(inds, k.WLV * p.KMAXLV_TB(k.DVS), self.KAMOUNTLVI).detach()
        self.KAMOUNTSTI = KAMOUNTST = np.where(inds, k.WST * p.KMAXLV_TB(k.DVS) * p.KMAXST_FR, self.KAMOUNTSTI).detach()
        self.KAMOUNTRTI = KAMOUNTRT = np.where(inds, k.WRT * p.KMAXLV_TB(k.DVS) * p.KMAXRT_FR, self.KAMOUNTRTI).detach()
        self.KAMOUNTSOI = KAMOUNTSO = np.where(inds, 0.0, self.KAMOUNTSOI).detach()

        s.NAMOUNTLV = np.where(inds, NAMOUNTLV, s.NAMOUNTLV).detach()
        s.NAMOUNTST = np.where(inds, NAMOUNTST, s.NAMOUNTST).detach()
        s.NAMOUNTRT = np.where(inds, NAMOUNTRT, s.NAMOUNTRT).detach()
        s.NAMOUNTSO = np.where(inds, NAMOUNTSO, s.NAMOUNTSO).detach()
        s.PAMOUNTLV = np.where(inds, PAMOUNTLV, s.PAMOUNTLV).detach()
        s.PAMOUNTST = np.where(inds, PAMOUNTST, s.PAMOUNTST).detach()
        s.PAMOUNTRT = np.where(inds, PAMOUNTRT, s.PAMOUNTRT).detach()
        s.PAMOUNTSO = np.where(inds, PAMOUNTSO, s.PAMOUNTSO).detach()
        s.KAMOUNTLV = np.where(inds, KAMOUNTLV, s.KAMOUNTLV).detach()
        s.KAMOUNTST = np.where(inds, KAMOUNTST, s.KAMOUNTST).detach()
        s.KAMOUNTRT = np.where(inds, KAMOUNTRT, s.KAMOUNTRT).detach()
        s.KAMOUNTSO = np.where(inds, KAMOUNTSO, s.KAMOUNTSO).detach()
        s.NUPTAKETOTAL = np.where(inds, 0.0, s.NUPTAKETOTAL).detach()
        s.PUPTAKETOTAL = np.where(inds, 0.0, s.PUPTAKETOTAL).detach()
        s.KUPTAKETOTAL = np.where(inds, 0.0, s.KUPTAKETOTAL).detach()
        s.NFIXTOTAL = np.where(inds, 0.0, s.NFIXTOTAL).detach()
        s.NlossesTotal = np.where(inds, 0.0, s.NlossesTotal).detach()
        s.PlossesTotal = np.where(inds, 0.0, s.PlossesTotal).detach()
        s.KlossesTotal = np.where(inds, 0.0, s.KlossesTotal).detach()

        r.RNAMOUNTLV = np.where(inds, 0.0, r.RNAMOUNTLV).detach()
        r.RPAMOUNTLV = np.where(inds, 0.0, r.RPAMOUNTLV).detach()
        r.RKAMOUNTLV = np.where(inds, 0.0, r.RKAMOUNTLV).detach()

        r.RNAMOUNTST = np.where(inds, 0.0, r.RNAMOUNTST).detach()
        r.RPAMOUNTST = np.where(inds, 0.0, r.RPAMOUNTST).detach()
        r.RKAMOUNTST = np.where(inds, 0.0, r.RKAMOUNTST).detach()

        r.RNAMOUNTRT = np.where(inds, 0.0, r.RNAMOUNTRT).detach()
        r.RPAMOUNTRT = np.where(inds, 0.0, r.RPAMOUNTRT).detach()
        r.RKAMOUNTRT = np.where(inds, 0.0, r.RKAMOUNTRT).detach()

        r.RNAMOUNTSO = np.where(inds, 0.0, r.RNAMOUNTSO).detach()
        r.RPAMOUNTSO = np.where(inds, 0.0, r.RPAMOUNTSO).detach()
        r.RKAMOUNTSO = np.where(inds, 0.0, r.RKAMOUNTSO).detach()

        r.RNDEATHLV = np.where(inds, 0.0, r.RNDEATHLV).detach()
        r.RNDEATHST = np.where(inds, 0.0, r.RNDEATHST).detach()
        r.RNDEATHRT = np.where(inds, 0.0, r.RNDEATHRT).detach()

        r.RPDEATHLV = np.where(inds, 0.0, r.RPDEATHLV).detach()
        r.RPDEATHST = np.where(inds, 0.0, r.RPDEATHST).detach()
        r.RPDEATHRT = np.where(inds, 0.0, r.RPDEATHRT).detach()

        r.RKDEATHLV = np.where(inds, 0.0, r.RKDEATHLV).detach()
        r.RKDEATHST = np.where(inds, 0.0, r.RKDEATHST).detach()
        r.RKDEATHRT = np.where(inds, 0.0, r.RKDEATHRT).detach()

        r.RNLOSS = np.where(inds, 0.0, r.RNLOSS).detach()
        r.RPLOSS = np.where(inds, 0.0, r.RPLOSS).detach()
        r.RKLOSS = np.where(inds, 0.0, r.RKLOSS).detach()

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.NUPTAKETOTAL
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
                elif v in self.kiosk:
                    output_vars[:, i] = getattr(self.kiosk, v)
            return output_vars

    def get_extra_states(self) -> dict[str, np.ndarray]:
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

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
