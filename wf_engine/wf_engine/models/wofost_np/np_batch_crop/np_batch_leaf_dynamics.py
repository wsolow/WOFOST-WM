"""Handles growth of leaf dynamics in the crop

Written by: Allard de Wit (allard.dewit@wur.nl), April 2014
Modified by Will Solow, 2024
"""

from datetime import date

import numpy as np
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    NpBatchAfgenTrait,
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS, np_appendleft


class WOFOST_Leaf_Dynamics_NPK_NpBatch(BatchTensorModel):
    """Leaf dynamics for the WOFOST crop model including leaf response to
    NPK stress.
    """

    LV = NDArray(-99.0)
    SLA = NDArray(-99.0)
    LVAGE = NDArray(-99.0)
    LVPOINTER = NDArray(-99.0)
    MAX_LEN = 365

    class Parameters(ParamTemplate):
        RGRLAI = NDArray(-99.0)
        SPAN = NDArray(-99.0)
        TBASE = NDArray(-99.0)
        PERDL = NDArray(-99.0)
        TDWI = NDArray(-99.0)
        SLATB = NpBatchAfgenTrait()
        KDIFTB = NpBatchAfgenTrait()
        RDRLV_NPK = NDArray(-99.0)
        NSLA_NPK = NDArray(-99.0)
        NLAI_NPK = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        LAIEM = NDArray(-99.0)
        LASUM = NDArray(-99.0)
        LAIEXP = NDArray(-99.0)
        LAIMAX = NDArray(-99.0)
        LAI = NDArray(-99.0)
        WLV = NDArray(-99.0)
        DWLV = NDArray(-99.0)
        TWLV = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        GRLV = NDArray(-99.0)
        DSLV1 = NDArray(-99.0)
        DSLV2 = NDArray(-99.0)
        DSLV3 = NDArray(-99.0)
        DSLV4 = NDArray(-99.0)
        DSLV = NDArray(-99.0)
        DALV = NDArray(-99.0)
        DRLV = NDArray(-99.0)
        SLAT = NDArray(-99.0)
        FYSAGE = NDArray(-99.0)
        GLAIEX = NDArray(-99.0)
        GLASOL = NDArray(-99.0)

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
        k = self.kiosk

        WLV = (p.TDWI * (1 - k.FR)) * k.FL
        DWLV = 0.0
        TWLV = WLV + DWLV

        SLA = np.zeros((self.num_models, self.MAX_LEN))
        LVAGE = np.zeros((self.num_models, self.MAX_LEN))
        LV = np.zeros((self.num_models, self.MAX_LEN))
        SLA[:, 0] = p.SLATB(k.DVS)
        LV[:, 0] = WLV

        LAIEM = LV[:, 0] * SLA[:, 0]
        LASUM = LAIEM
        LAIEXP = LAIEM
        LAIMAX = LAIEM
        SAI = PAI = 0
        if "SAI" in self.kiosk:
            SAI = k.SAI
        if "PAI" in self.kiosk:
            PAI = k.PAI
        LAI = LASUM + SAI + PAI

        self.LV = LV
        self.SLA = SLA
        self.LVAGE = LVAGE
        self.LVPOINTER = np.ones((self.num_models,))

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["LAI", "WLV", "TWLV"],
            LAIEM=LAIEM,
            LASUM=LASUM,
            LAIEXP=LAIEXP,
            LAIMAX=LAIMAX,
            LAI=LAI,
            WLV=WLV,
            DWLV=DWLV,
            TWLV=TWLV,
            device=self.device,
        )

        self.rates = self.RateVariables(
            num_models=self.num_models, kiosk=self.kiosk, publish=["GRLV", "DRLV"], device=self.device
        )

    def _calc_LAI(self) -> np.ndarray:
        """Compute LAI as Total leaf area Index as sum of leaf, pod and stem area"""
        k = self.kiosk
        SAI = PAI = 0
        if "SAI" in self.kiosk:
            SAI = k.SAI
        if "PAI" in self.kiosk:
            PAI = k.PAI
        return self.states.LASUM + SAI + PAI

    def calc_rates(self, day: date, drv, _emerging: np.ndarray) -> None:
        """Calculate state rates"""
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        r.GRLV = k.ADMI * k.FL
        r.DSLV1 = s.WLV * (1.0 - k.RFTRA) * p.PERDL

        LAICR = 3.2 / p.KDIFTB(k.DVS).clip(min=EPS)

        r.DSLV2 = s.WLV * np.clip(0.03 * (s.LAI - LAICR) / LAICR.clip(min=EPS), 0.0, 0.03)

        if "RF_FROST" in self.kiosk:
            r.DSLV3 = s.WLV * k.RF_FROST
        else:
            r.DSLV3 = np.zeros((self.num_models,))

        r.DSLV4 = s.WLV * p.RDRLV_NPK * (1.0 - k.NPKI)
        r.DSLV = np.maximum(np.maximum(r.DSLV1, r.DSLV2), r.DSLV3) + r.DSLV4

        DALV = (self.LVAGE > p.SPAN[:, np.newaxis]) * self.LV

        r.DALV = np.sum(DALV, axis=1)
        r.DRLV = np.maximum(r.DSLV, r.DALV)

        r.FYSAGE = np.clip((drv.TEMP - p.TBASE) / (35.0 - p.TBASE), min=0.0)
        sla_npk_factor = np.exp(-p.NSLA_NPK * (1.0 - k.NPKI))
        r.SLAT = p.SLATB(k.DVS) * sla_npk_factor

        factor = np.where((k.DVS < 0.2) & (s.LAI < 0.75), k.RFTRA * np.exp(-p.NLAI_NPK * (1.0 - k.NPKI)), 1.0)
        DTEFF = np.clip(drv.TEMP - p.TBASE, min=0.0)

        laiexp_mask = s.LAIEXP < 6.0
        r.GLAIEX = (s.LAIEXP * p.RGRLAI * DTEFF * factor) * laiexp_mask

        r.GLASOL = (r.GRLV * r.SLAT) * (laiexp_mask)

        r.SLAT = np.where(
            laiexp_mask & (r.GRLV > 0.0),
            np.minimum(r.GLAIEX, r.GLASOL) / r.GRLV.clip(min=EPS),
            r.SLAT,
        )
        # Evaluate to 0 when _emerging
        zero_fill = [
            r.GRLV,
            r.DSLV1,
            r.DSLV2,
            r.DSLV3,
            r.DSLV4,
            r.DSLV,
            r.DALV,
            r.DRLV,
            r.SLAT,
            r.FYSAGE,
            r.GLAIEX,
            r.GLASOL,
        ]

        stacked = np.stack(zero_fill, axis=0)
        stacked[:, _emerging] = 0.0

        (
            r.GRLV,
            r.DSLV1,
            r.DSLV2,
            r.DSLV3,
            r.DSLV4,
            r.DSLV,
            r.DALV,
            r.DRLV,
            r.SLAT,
            r.FYSAGE,
            r.GLAIEX,
            r.GLASOL,
        ) = stacked

        self.rates._update_kiosk()

    def process_LV(
        self,
        tLV: np.ndarray,
        tLVAGE: np.ndarray,
        tSLA: np.ndarray,
        tDRLV: np.ndarray,
        tLVPOINTER: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Process tLV, tLVAGE, tSLA tensors based on demand tDRLV (shape: batch_size,).
        tLV, tLVAGE, tSLA: tensors of shape (batch_size, history_length).
        Returns updated tensors and tDRLV.
        """
        batch_size, history_length = tLV.shape

        tLV_new = np.copy(tLV)
        tLVAGE_new = np.copy(tLVAGE)
        tSLA_new = np.copy(tSLA)
        tDRLV_new = np.copy(tDRLV)

        # Process from end to start (right to left)
        for i in reversed(range(history_length)):
            remaining = tDRLV_new > 0

            if not remaining.any():
                break
            LVweight = tLV_new[:, i]

            # Case 1: Full removal (demand >= LVweight)
            full_remove = (tDRLV_new >= LVweight) & remaining
            tDRLV_new = np.where(full_remove, tDRLV_new - LVweight, tDRLV_new)  # Not sure about this line
            tLV_new[:, i] = np.where(full_remove, np.asarray(0.0), tLV_new[:, i])
            tLVAGE_new[:, i] = np.where(full_remove, np.asarray(0.0), tLVAGE_new[:, i])
            tSLA_new[:, i] = np.where(full_remove, np.asarray(0.0), tSLA_new[:, i])
            tLVPOINTER = np.where(full_remove & (i < tLVPOINTER), tLVPOINTER - 1, tLVPOINTER)

            # Case 2: Partial removal (demand < LVweight)
            partial_remove = (tDRLV_new < LVweight) & remaining
            tLV_new[:, i] = np.where(partial_remove, LVweight - tDRLV_new, tLV_new[:, i])
            tDRLV_new = np.where(partial_remove, np.asarray(0.0), tDRLV_new)
        return tLV_new, tLVAGE_new, tSLA_new, tLVPOINTER

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate state rates to new state"""

        p = self.params
        r = self.rates
        s = self.states

        tLV = self.LV
        tSLA = self.SLA
        tLVAGE = self.LVAGE
        tDRLV = r.DRLV
        tLVPOINTER = self.LVPOINTER

        tLV, tLVAGE, tSLA, tLVPOINTER = self.process_LV(tLV, tLVAGE, tSLA, tDRLV, tLVPOINTER)

        updates = np.zeros_like(tLVAGE)

        mask = np.arange(tLV.shape[1])[np.newaxis, :] < (tLVPOINTER[:, np.newaxis] + 1)
        updates[mask] = np.broadcast_to(
            r.FYSAGE[:, np.newaxis],
            updates.shape,
        )[mask]
        tLVAGE = tLVAGE + updates

        tLV = np_appendleft(tLV, r.GRLV)
        tSLA = np_appendleft(tSLA, r.SLAT)
        tLVAGE = np_appendleft(tLVAGE, np.zeros((self.num_models,)))
        tLVPOINTER = tLVPOINTER + 1

        s.LASUM = np.sum(tLV * tSLA, axis=1)
        s.LAI = self._calc_LAI()
        s.LAIMAX = np.maximum(s.LAI, s.LAIMAX)
        s.LAIEXP = s.LAIEXP + r.GLAIEX

        s.WLV = np.sum(tLV, axis=1)
        s.DWLV = s.DWLV + r.DRLV
        s.TWLV = s.WLV + s.DWLV

        self.LV = tLV
        self.SLA = tSLA
        self.LVAGE = tLVAGE
        self.LVPOINTER = tLVPOINTER

        self.states._update_kiosk()

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates
        k = self.kiosk

        WLV = (p.TDWI * (1 - k.FR)) * k.FL
        DWLV = 0.0
        TWLV = WLV + DWLV

        SLA = np.zeros((self.num_models, self.MAX_LEN))
        LVAGE = np.zeros((self.num_models, self.MAX_LEN))
        LV = np.zeros((self.num_models, self.MAX_LEN))
        SLA[:, 0] = p.SLATB(k.DVS)
        LV[:, 0] = WLV

        LAIEM = LV[:, 0] * SLA[:, 0]
        LASUM = LAIEM
        LAIEXP = LAIEM
        LAIMAX = LAIEM
        SAI = PAI = 0
        if "SAI" in self.kiosk:
            SAI = k.SAI
        if "PAI" in self.kiosk:
            PAI = k.PAI
        LAI = LASUM + SAI + PAI

        self.LV = np.where(inds[:, np.newaxis], LV, self.LV).detach()
        self.SLA = np.where(inds[:, np.newaxis], SLA, self.SLA).detach()
        self.LVAGE = np.where(inds[:, np.newaxis], LVAGE, self.LVAGE).detach()
        self.LVPOINTER = np.where(inds, 1.0, self.LVPOINTER).detach()

        s.LAIEM = np.where(inds, LAIEM, s.LAIEM).detach()
        s.LASUM = np.where(inds, LASUM, s.LASUM).detach()
        s.LAIEXP = np.where(inds, LAIEXP, s.LAIEXP).detach()
        s.LAIMAX = np.where(inds, LAIMAX, s.LAIMAX).detach()
        s.LAI = np.where(inds, LAI, s.LAI).detach()
        s.WLV = np.where(inds, WLV, s.WLV).detach()
        s.DWLV = np.where(inds, DWLV, s.DWLV).detach()
        s.TWLV = np.where(inds, TWLV, s.TWLV).detach()

        r.GRLV = np.where(inds, 0.0, r.GRLV).detach()
        r.DSLV1 = np.where(inds, 0.0, r.DSLV1).detach()
        r.DSLV2 = np.where(inds, 0.0, r.DSLV2).detach()
        r.DSLV3 = np.where(inds, 0.0, r.DSLV3).detach()
        r.DSLV4 = np.where(inds, 0.0, r.DSLV4).detach()
        r.DSLV = np.where(inds, 0.0, r.DSLV).detach()
        r.DALV = np.where(inds, 0.0, r.DALV).detach()
        r.DRLV = np.where(inds, 0.0, r.DRLV).detach()
        r.SLAT = np.where(inds, 0.0, r.SLAT).detach()
        r.FYSAGE = np.where(inds, 0.0, r.FYSAGE).detach()
        r.GLAIEX = np.where(inds, 0.0, r.GLAIEX).detach()
        r.GLASOL = np.where(inds, 0.0, r.GLASOL).detach()

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.LAI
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
        return {"LV": self.LV, "SLA": self.SLA, "LVAGE": self.LVAGE}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
