"""
Class to calculate various nutrient relates stress factors:

Written by: Will Solow, 2025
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


class NPK_Stress_NpBatch(BatchTensorModel):
    """Implementation of NPK stress calculation through [NPK]nutrition index."""

    class Parameters(ParamTemplate):
        NMAXLV_TB = NpBatchAfgenTrait()
        PMAXLV_TB = NpBatchAfgenTrait()
        KMAXLV_TB = NpBatchAfgenTrait()
        NCRIT_FR = NDArray(-99.0)
        PCRIT_FR = NDArray(-99.0)
        KCRIT_FR = NDArray(-99.0)
        NMAXRT_FR = NDArray(-99.0)
        NMAXST_FR = NDArray(-99.0)
        PMAXST_FR = NDArray(-99.0)
        PMAXRT_FR = NDArray(-99.0)
        KMAXRT_FR = NDArray(-99.0)
        KMAXST_FR = NDArray(-99.0)
        NRESIDLV = NDArray(-99.0)
        NRESIDST = NDArray(-99.0)
        PRESIDLV = NDArray(-99.0)
        PRESIDST = NDArray(-99.0)
        KRESIDLV = NDArray(-99.0)
        KRESIDST = NDArray(-99.0)
        NLUE_NPK = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        NNI = NDArray(-99.0)
        PNI = NDArray(-99.0)
        KNI = NDArray(-99.0)
        NPKI = NDArray(-99.0)
        RFNPK = NDArray(-99.0)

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
            num_models=self.num_models, kiosk=self.kiosk, publish=["NPKI", "NNI"], device=self.device
        )

    def __call__(
        self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Callable to compute stress parameters"""
        p = self.params
        r = self.rates
        k = self.kiosk

        NMAXLV = p.NMAXLV_TB(k.DVS)
        PMAXLV = p.PMAXLV_TB(k.DVS)
        KMAXLV = p.KMAXLV_TB(k.DVS)

        NMAXST = p.NMAXST_FR * NMAXLV
        PMAXST = p.PMAXRT_FR * PMAXLV
        KMAXST = p.KMAXST_FR * KMAXLV

        VBM = k.WLV + k.WST

        NcriticalLV = p.NCRIT_FR * NMAXLV * k.WLV
        NcriticalST = p.NCRIT_FR * NMAXST * k.WST

        PcriticalLV = p.PCRIT_FR * PMAXLV * k.WLV
        PcriticalST = p.PCRIT_FR * PMAXST * k.WST

        KcriticalLV = p.KCRIT_FR * KMAXLV * k.WLV
        KcriticalST = p.KCRIT_FR * KMAXST * k.WST

        vbm_mask = VBM > 0.0
        vbm_denom = VBM.clip(min=EPS)

        NcriticalVBM = self._safe_ratio(NcriticalLV + NcriticalST, vbm_mask, vbm_denom)
        PcriticalVBM = self._safe_ratio(PcriticalLV + PcriticalST, vbm_mask, vbm_denom)
        KcriticalVBM = self._safe_ratio(KcriticalLV + KcriticalST, vbm_mask, vbm_denom)

        NconcentrationVBM = self._safe_ratio(k.NAMOUNTLV + k.NAMOUNTST, vbm_mask, vbm_denom)
        PconcentrationVBM = self._safe_ratio(k.PAMOUNTLV + k.PAMOUNTST, vbm_mask, vbm_denom)
        KconcentrationVBM = self._safe_ratio(k.KAMOUNTLV + k.KAMOUNTST, vbm_mask, vbm_denom)

        NresidualVBM = self._safe_ratio(k.WLV * p.NRESIDLV + k.WST * p.NRESIDST, vbm_mask, vbm_denom)
        PresidualVBM = self._safe_ratio(k.WLV * p.PRESIDLV + k.WST * p.PRESIDST, vbm_mask, vbm_denom)
        KresidualVBM = self._safe_ratio(k.WLV * p.KRESIDLV + k.WST * p.KRESIDST, vbm_mask, vbm_denom)

        r.NNI = np.where(
            (NcriticalVBM - NresidualVBM) > 0.0,
            np.clip(
                (NconcentrationVBM - NresidualVBM) / (NcriticalVBM - NresidualVBM).clip(min=EPS),
                0.001,
                1.0,
            ),
            0.001,
        )
        r.PNI = np.where(
            (PcriticalVBM - PresidualVBM) > 0.0,
            np.clip(
                (PconcentrationVBM - PresidualVBM) / (PcriticalVBM - PresidualVBM).clip(min=EPS),
                0.001,
                1.0,
            ),
            0.001,
        )
        r.KNI = np.where(
            (KcriticalVBM - KresidualVBM) > 0.0,
            np.clip(
                (KconcentrationVBM - KresidualVBM) / (KcriticalVBM - KresidualVBM).clip(min=EPS),
                0.001,
                1.0,
            ),
            0.001,
        )

        r.NPKI = np.minimum(np.minimum(r.NNI, r.PNI), r.KNI)

        r.RFNPK = np.clip(
            1.0 - (p.NLUE_NPK * (1.0001 - r.NPKI) ** 2),
            0.0,
            1.0,
        )

        r.NNI = np.where(_emerging, 0.0, r.NNI)
        r.PNI = np.where(_emerging, 0.0, r.PNI)
        r.KNI = np.where(_emerging, 0.0, r.KNI)
        r.NPKI = np.where(_emerging, 0.0, r.NPKI)
        r.RFNPK = np.where(_emerging, 0.0, r.RFNPK)

        self.rates._update_kiosk()

        return r.NNI, r.NPKI, r.RFNPK

    def _safe_ratio(self, numer, mask, denom):
        """Helper function for division."""
        return np.where(mask, numer / denom, 0.0)

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds
        r = self.rates

        r.NNI = np.where(inds, 0.0, r.NNI).detach()
        r.PNI = np.where(inds, 0.0, r.PNI).detach()
        r.KNI = np.where(inds, 0.0, r.KNI).detach()
        r.NPKI = np.where(inds, 0.0, r.NPKI).detach()
        r.RFNPK = np.where(inds, 0.0, r.RFNPK).detach()

        r._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.rates.NPKI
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
