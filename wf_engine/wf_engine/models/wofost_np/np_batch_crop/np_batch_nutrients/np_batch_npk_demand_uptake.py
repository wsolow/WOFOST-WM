"""Calculates NPK Demand for the crop and corresponding uptake from soil

Written by: Will Solow, 2025
"""

from collections import namedtuple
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

MaxNutrientConcentrations = namedtuple(
    "MaxNutrientConcentrations",
    [
        "NMAXLV",
        "PMAXLV",
        "KMAXLV",
        "NMAXST",
        "PMAXST",
        "KMAXST",
        "NMAXRT",
        "PMAXRT",
        "KMAXRT",
        "NMAXSO",
        "PMAXSO",
        "KMAXSO",
    ],
)


class NPK_Demand_Uptake_NpBatch(BatchTensorModel):
    """Calculates the crop N/P/K demand and its uptake from the soil."""

    class Parameters(ParamTemplate):
        NMAXLV_TB = NpBatchAfgenTrait()
        PMAXLV_TB = NpBatchAfgenTrait()
        KMAXLV_TB = NpBatchAfgenTrait()

        NMAXRT_FR = NDArray(-99.0)
        PMAXRT_FR = NDArray(-99.0)
        KMAXRT_FR = NDArray(-99.0)

        NMAXST_FR = NDArray(-99.0)
        PMAXST_FR = NDArray(-99.0)
        KMAXST_FR = NDArray(-99.0)

        NMAXSO = NDArray(-99.0)
        PMAXSO = NDArray(-99.0)
        KMAXSO = NDArray(-99.0)

        TCNT = NDArray(-99.0)
        TCPT = NDArray(-99.0)
        TCKT = NDArray(-99.0)

        NFIX_FR = NDArray(-99.0)
        RNUPTAKEMAX = NDArray(-99.0)
        RPUPTAKEMAX = NDArray(-99.0)
        RKUPTAKEMAX = NDArray(-99.0)

        DVS_NPK_STOP = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        RNUPTAKELV = NDArray(-99.0)
        RNUPTAKEST = NDArray(-99.0)
        RNUPTAKERT = NDArray(-99.0)
        RNUPTAKESO = NDArray(-99.0)

        RPUPTAKELV = NDArray(-99.0)
        RPUPTAKEST = NDArray(-99.0)
        RPUPTAKERT = NDArray(-99.0)
        RPUPTAKESO = NDArray(-99.0)

        RKUPTAKELV = NDArray(-99.0)
        RKUPTAKEST = NDArray(-99.0)
        RKUPTAKERT = NDArray(-99.0)
        RKUPTAKESO = NDArray(-99.0)

        RNUPTAKE = NDArray(-99.0)
        RPUPTAKE = NDArray(-99.0)
        RKUPTAKE = NDArray(-99.0)
        RNFIXATION = NDArray(-99.0)

        NDEMANDLV = NDArray(-99.0)
        NDEMANDST = NDArray(-99.0)
        NDEMANDRT = NDArray(-99.0)
        NDEMANDSO = NDArray(-99.0)

        PDEMANDLV = NDArray(-99.0)
        PDEMANDST = NDArray(-99.0)
        PDEMANDRT = NDArray(-99.0)
        PDEMANDSO = NDArray(-99.0)

        KDEMANDLV = NDArray(-99.0)
        KDEMANDST = NDArray(-99.0)
        KDEMANDRT = NDArray(-99.0)
        KDEMANDSO = NDArray(-99.0)

        NDEMAND = NDArray(-99.0)
        PDEMAND = NDArray(-99.0)
        KDEMAND = NDArray(-99.0)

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
            publish=[
                "RNUPTAKE",
                "RPUPTAKE",
                "RKUPTAKE",
                "RNFIXATION",
                "RKFIXATION",
                "RPFIXATION",
                "RNUPTAKELV",
                "RNUPTAKEST",
                "RNUPTAKERT",
                "RNUPTAKESO",
                "RPUPTAKELV",
                "RPUPTAKEST",
                "RPUPTAKERT",
                "RPUPTAKESO",
                "RKUPTAKELV",
                "RKUPTAKEST",
                "RKUPTAKERT",
                "RKUPTAKESO",
            ],
            device=self.device,
        )

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> None:
        """Calculate rates"""
        r = self.rates
        p = self.params
        k = self.kiosk

        delt = 1.0
        mc = self._compute_NPK_max_concentrations()

        r.NDEMANDLV = np.clip(mc.NMAXLV * k.WLV - k.NAMOUNTLV, min=0.0) + np.clip(k.GRLV * mc.NMAXLV, min=0.0) * delt
        r.NDEMANDST = np.clip(mc.NMAXST * k.WST - k.NAMOUNTST, min=0.0) + np.clip(k.GRST * mc.NMAXST, min=0.0) * delt
        r.NDEMANDRT = np.clip(mc.NMAXRT * k.WRT - k.NAMOUNTRT, min=0.0) + np.clip(k.GRRT * mc.NMAXRT, min=0.0) * delt
        r.NDEMANDSO = np.clip(mc.NMAXSO * k.WSO - k.NAMOUNTSO, min=0.0)

        r.PDEMANDLV = np.clip(mc.PMAXLV * k.WLV - k.PAMOUNTLV, min=0.0) + np.clip(k.GRLV * mc.PMAXLV, min=0.0) * delt
        r.PDEMANDST = np.clip(mc.PMAXST * k.WST - k.PAMOUNTST, min=0.0) + np.clip(k.GRST * mc.PMAXST, min=0.0) * delt
        r.PDEMANDRT = np.clip(mc.PMAXRT * k.WRT - k.PAMOUNTRT, min=0.0) + np.clip(k.GRRT * mc.PMAXRT, min=0.0) * delt
        r.PDEMANDSO = np.clip(mc.PMAXSO * k.WSO - k.PAMOUNTSO, min=0.0)

        r.KDEMANDLV = np.clip(mc.KMAXLV * k.WLV - k.KAMOUNTLV, min=0.0) + np.clip(k.GRLV * mc.KMAXLV, min=0.0) * delt
        r.KDEMANDST = np.clip(mc.KMAXST * k.WST - k.KAMOUNTST, min=0.0) + np.clip(k.GRST * mc.KMAXST, min=0.0) * delt
        r.KDEMANDRT = np.clip(mc.KMAXRT * k.WRT - k.KAMOUNTRT, min=0.0) + np.clip(k.GRRT * mc.KMAXRT, min=0.0) * delt
        r.KDEMANDSO = np.clip(mc.KMAXSO * k.WSO - k.KAMOUNTSO, min=0.0)

        r.NDEMAND = r.NDEMANDLV + r.NDEMANDST + r.NDEMANDRT
        r.PDEMAND = r.PDEMANDLV + r.PDEMANDST + r.PDEMANDRT
        r.KDEMAND = r.KDEMANDLV + r.KDEMANDST + r.KDEMANDRT

        r.RNUPTAKESO = np.minimum(r.NDEMANDSO, k.NTRANSLOCATABLE) / (p.TCNT.clip(min=EPS))
        r.RPUPTAKESO = np.minimum(r.PDEMANDSO, k.PTRANSLOCATABLE) / (p.TCPT.clip(min=EPS))
        r.RKUPTAKESO = np.minimum(r.KDEMANDSO, k.KTRANSLOCATABLE) / (p.TCKT.clip(min=EPS))

        NutrientLIMIT = np.where(k.RFTRA > 0.01, 1.0, 0.0)

        r.RNFIXATION = np.clip(p.NFIX_FR * r.NDEMAND, min=0.0) * NutrientLIMIT

        r.RNUPTAKE = np.where(
            k.DVS < p.DVS_NPK_STOP,
            (
                np.clip(np.minimum(r.NDEMAND - r.RNFIXATION, np.minimum(k.NAVAIL, p.RNUPTAKEMAX)), min=0.0)
                * NutrientLIMIT
            ),
            0.0,
        )
        r.RPUPTAKE = np.where(
            k.DVS < p.DVS_NPK_STOP,
            (np.clip(np.minimum(r.PDEMAND, np.minimum(k.PAVAIL, p.RPUPTAKEMAX)), min=0.0) * NutrientLIMIT),
            0.0,
        )
        r.RKUPTAKE = np.where(
            k.DVS < p.DVS_NPK_STOP,
            (np.clip(np.minimum(r.KDEMAND, np.minimum(k.KAVAIL, p.RKUPTAKEMAX)), min=0.0) * NutrientLIMIT),
            0.0,
        )

        r.RNUPTAKELV = np.where(
            r.NDEMAND == 0.0,
            0.0,
            (r.NDEMANDLV / (r.NDEMAND.clip(min=EPS))) * (r.RNUPTAKE + r.RNFIXATION),
        )
        r.RNUPTAKEST = np.where(
            r.NDEMAND == 0.0,
            0.0,
            (r.NDEMANDST / (r.NDEMAND.clip(min=EPS))) * (r.RNUPTAKE + r.RNFIXATION),
        )
        r.RNUPTAKERT = np.where(
            r.NDEMAND == 0.0,
            0.0,
            (r.NDEMANDRT / (r.NDEMAND.clip(min=EPS))) * (r.RNUPTAKE + r.RNFIXATION),
        )

        r.RPUPTAKELV = np.where(r.PDEMAND == 0.0, 0.0, (r.PDEMANDLV / (r.PDEMAND.clip(min=EPS))) * r.RPUPTAKE)
        r.RPUPTAKEST = np.where(r.PDEMAND == 0.0, 0.0, (r.PDEMANDST / (r.PDEMAND.clip(min=EPS))) * r.RPUPTAKE)
        r.RPUPTAKERT = np.where(r.PDEMAND == 0.0, 0.0, (r.PDEMANDRT / (r.PDEMAND.clip(min=EPS))) * r.RPUPTAKE)

        r.RKUPTAKELV = np.where(r.KDEMAND == 0.0, 0.0, (r.KDEMANDLV / (r.KDEMAND.clip(min=EPS))) * r.RKUPTAKE)
        r.RKUPTAKEST = np.where(r.KDEMAND == 0.0, 0.0, (r.KDEMANDST / (r.KDEMAND.clip(min=EPS))) * r.RKUPTAKE)
        r.RKUPTAKERT = np.where(r.KDEMAND == 0.0, 0.0, (r.KDEMANDRT / (r.KDEMAND.clip(min=EPS))) * r.RKUPTAKE)

        # Set to 0 based on _emerging
        r.RNUPTAKELV = np.where(_emerging, 0.0, r.RNUPTAKELV)
        r.RNUPTAKEST = np.where(_emerging, 0.0, r.RNUPTAKEST)
        r.RNUPTAKERT = np.where(_emerging, 0.0, r.RNUPTAKERT)
        r.RNUPTAKESO = np.where(_emerging, 0.0, r.RNUPTAKESO)

        r.RPUPTAKELV = np.where(_emerging, 0.0, r.RPUPTAKELV)
        r.RPUPTAKEST = np.where(_emerging, 0.0, r.RPUPTAKEST)
        r.RPUPTAKERT = np.where(_emerging, 0.0, r.RPUPTAKERT)
        r.RPUPTAKESO = np.where(_emerging, 0.0, r.RPUPTAKESO)

        r.RKUPTAKELV = np.where(_emerging, 0.0, r.RKUPTAKELV)
        r.RKUPTAKEST = np.where(_emerging, 0.0, r.RKUPTAKEST)
        r.RKUPTAKERT = np.where(_emerging, 0.0, r.RKUPTAKERT)
        r.RKUPTAKESO = np.where(_emerging, 0.0, r.RKUPTAKESO)

        r.RNUPTAKE = np.where(_emerging, 0.0, r.RNUPTAKE)
        r.RPUPTAKE = np.where(_emerging, 0.0, r.RPUPTAKE)
        r.RKUPTAKE = np.where(_emerging, 0.0, r.RKUPTAKE)
        r.RNFIXATION = np.where(_emerging, 0.0, r.RNFIXATION)

        r.NDEMANDLV = np.where(_emerging, 0.0, r.NDEMANDLV)
        r.NDEMANDST = np.where(_emerging, 0.0, r.NDEMANDST)
        r.NDEMANDRT = np.where(_emerging, 0.0, r.NDEMANDRT)
        r.NDEMANDSO = np.where(_emerging, 0.0, r.NDEMANDSO)

        r.PDEMANDLV = np.where(_emerging, 0.0, r.PDEMANDLV)
        r.PDEMANDST = np.where(_emerging, 0.0, r.PDEMANDST)
        r.PDEMANDRT = np.where(_emerging, 0.0, r.PDEMANDRT)
        r.PDEMANDSO = np.where(_emerging, 0.0, r.PDEMANDSO)

        r.KDEMANDLV = np.where(_emerging, 0.0, r.KDEMANDLV)
        r.KDEMANDST = np.where(_emerging, 0.0, r.KDEMANDST)
        r.KDEMANDRT = np.where(_emerging, 0.0, r.KDEMANDRT)
        r.KDEMANDSO = np.where(_emerging, 0.0, r.KDEMANDSO)

        r.NDEMAND = np.where(_emerging, 0.0, r.NDEMAND)
        r.PDEMAND = np.where(_emerging, 0.0, r.PDEMAND)
        r.KDEMAND = np.where(_emerging, 0.0, r.KDEMAND)

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate states - no states to integrate in NPK Demand Uptake"""

    def _compute_NPK_max_concentrations(self) -> MaxNutrientConcentrations:
        """Computes the maximum N/P/K concentrations in leaves, stems, roots and storage organs.

        Note that max concentrations are first derived from the dilution curve for leaves.
        Maximum concentrations for stems and roots are computed as a fraction of the
        concentration for leaves. Maximum concentration for storage organs is directly taken from
        the parameters N/P/KMAXSO.
        """

        p = self.params
        k = self.kiosk
        NMAXLV = p.NMAXLV_TB(k.DVS)
        PMAXLV = p.PMAXLV_TB(k.DVS)
        KMAXLV = p.KMAXLV_TB(k.DVS)
        max_NPK_conc = MaxNutrientConcentrations(
            NMAXLV=NMAXLV,
            PMAXLV=PMAXLV,
            KMAXLV=KMAXLV,
            NMAXST=(p.NMAXST_FR * NMAXLV),
            NMAXRT=p.NMAXRT_FR * NMAXLV,
            NMAXSO=p.NMAXSO,
            PMAXST=p.PMAXST_FR * PMAXLV,
            PMAXRT=p.PMAXRT_FR * PMAXLV,
            PMAXSO=p.PMAXSO,
            KMAXST=p.KMAXST_FR * KMAXLV,
            KMAXRT=p.KMAXRT_FR * KMAXLV,
            KMAXSO=p.KMAXSO,
        )

        return max_NPK_conc

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds
        r = self.rates

        r.RNUPTAKELV = np.where(inds, 0.0, r.RNUPTAKELV).detach()
        r.RNUPTAKEST = np.where(inds, 0.0, r.RNUPTAKEST).detach()
        r.RNUPTAKERT = np.where(inds, 0.0, r.RNUPTAKERT).detach()
        r.RNUPTAKESO = np.where(inds, 0.0, r.RNUPTAKESO).detach()

        r.RPUPTAKELV = np.where(inds, 0.0, r.RPUPTAKELV).detach()
        r.RPUPTAKEST = np.where(inds, 0.0, r.RPUPTAKEST).detach()
        r.RPUPTAKERT = np.where(inds, 0.0, r.RPUPTAKERT).detach()
        r.RPUPTAKESO = np.where(inds, 0.0, r.RPUPTAKESO).detach()

        r.RKUPTAKELV = np.where(inds, 0.0, r.RKUPTAKELV).detach()
        r.RKUPTAKEST = np.where(inds, 0.0, r.RKUPTAKEST).detach()
        r.RKUPTAKERT = np.where(inds, 0.0, r.RKUPTAKERT).detach()
        r.RKUPTAKESO = np.where(inds, 0.0, r.RKUPTAKESO).detach()

        r.RNUPTAKE = np.where(inds, 0.0, r.RNUPTAKE).detach()
        r.RPUPTAKE = np.where(inds, 0.0, r.RPUPTAKE).detach()
        r.RKUPTAKE = np.where(inds, 0.0, r.RKUPTAKE).detach()
        r.RNFIXATION = np.where(inds, 0.0, r.RNFIXATION).detach()

        r.NDEMANDLV = np.where(inds, 0.0, r.NDEMANDLV).detach()
        r.NDEMANDST = np.where(inds, 0.0, r.NDEMANDST).detach()
        r.NDEMANDRT = np.where(inds, 0.0, r.NDEMANDRT).detach()
        r.NDEMANDSO = np.where(inds, 0.0, r.NDEMANDSO).detach()

        r.PDEMANDLV = np.where(inds, 0.0, r.PDEMANDLV).detach()
        r.PDEMANDST = np.where(inds, 0.0, r.PDEMANDST).detach()
        r.PDEMANDRT = np.where(inds, 0.0, r.PDEMANDRT).detach()
        r.PDEMANDSO = np.where(inds, 0.0, r.PDEMANDSO).detach()

        r.KDEMANDLV = np.where(inds, 0.0, r.KDEMANDLV).detach()
        r.KDEMANDST = np.where(inds, 0.0, r.KDEMANDST).detach()
        r.KDEMANDRT = np.where(inds, 0.0, r.KDEMANDRT).detach()
        r.KDEMANDSO = np.where(inds, 0.0, r.KDEMANDSO).detach()

        r.NDEMAND = np.where(inds, 0.0, r.NDEMAND).detach()
        r.PDEMAND = np.where(inds, 0.0, r.PDEMAND).detach()
        r.KDEMAND = np.where(inds, 0.0, r.KDEMAND).detach()

        r._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.rates.NDEMAND
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.rates.trait_names():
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
