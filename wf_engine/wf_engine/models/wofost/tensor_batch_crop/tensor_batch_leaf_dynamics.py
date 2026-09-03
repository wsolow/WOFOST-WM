"""Handles growth of leaf dynamics in the crop

Written by: Allard de Wit (allard.dewit@wur.nl), April 2014
Modified by Will Solow, 2024
"""

from datetime import date

import torch
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    Tensor,
    TensorBatchAfgenTrait,
    VariableKiosk,
)
from wf_engine.util import EPS, tensor_appendleft


class WOFOST_Leaf_Dynamics_NPK_TensorBatch(BatchTensorModel):
    """Leaf dynamics for the WOFOST crop model including leaf response to
    NPK stress.
    """

    LV = Tensor(-99.0)
    SLA = Tensor(-99.0)
    LVAGE = Tensor(-99.0)
    LVPOINTER = Tensor(-99.0)
    MAX_LEN = 365

    class Parameters(ParamTemplate):
        RGRLAI = Tensor(-99.0)
        SPAN = Tensor(-99.0)
        TBASE = Tensor(-99.0)
        PERDL = Tensor(-99.0)
        TDWI = Tensor(-99.0)
        SLATB = TensorBatchAfgenTrait()
        KDIFTB = TensorBatchAfgenTrait()
        RDRLV_NPK = Tensor(-99.0)
        NSLA_NPK = Tensor(-99.0)
        NLAI_NPK = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        LAIEM = Tensor(-99.0)
        LASUM = Tensor(-99.0)
        LAIEXP = Tensor(-99.0)
        LAIMAX = Tensor(-99.0)
        LAI = Tensor(-99.0)
        WLV = Tensor(-99.0)
        DWLV = Tensor(-99.0)
        TWLV = Tensor(-99.0)

    class RateVariables(RatesTemplate):
        GRLV = Tensor(-99.0)
        DSLV1 = Tensor(-99.0)
        DSLV2 = Tensor(-99.0)
        DSLV3 = Tensor(-99.0)
        DSLV4 = Tensor(-99.0)
        DSLV = Tensor(-99.0)
        DALV = Tensor(-99.0)
        DRLV = Tensor(-99.0)
        SLAT = Tensor(-99.0)
        FYSAGE = Tensor(-99.0)
        GLAIEX = Tensor(-99.0)
        GLASOL = Tensor(-99.0)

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

        p = self.params
        k = self.kiosk

        WLV = (p.TDWI * (1 - k.FR)) * k.FL
        DWLV = 0.0
        TWLV = WLV + DWLV

        SLA = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
        LVAGE = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
        LV = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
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
        self.LVPOINTER = torch.ones((self.num_models,)).to(self.device)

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

    def _calc_LAI(self) -> torch.Tensor:
        """Compute LAI as Total leaf area Index as sum of leaf, pod and stem area"""
        k = self.kiosk
        SAI = PAI = 0
        if "SAI" in self.kiosk:
            SAI = k.SAI
        if "PAI" in self.kiosk:
            PAI = k.PAI
        return self.states.LASUM + SAI + PAI

    def calc_rates(self, day: date, drv, _emerging: torch.Tensor) -> None:
        """Calculate state rates"""
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        r.GRLV = k.ADMI * k.FL
        r.DSLV1 = s.WLV * (1.0 - k.RFTRA) * p.PERDL

        LAICR = 3.2 / p.KDIFTB(k.DVS).clamp(min=EPS)

        r.DSLV2 = s.WLV * torch.clamp(0.03 * (s.LAI - LAICR) / LAICR.clamp(min=EPS), min=0.0, max=0.03)

        if "RF_FROST" in self.kiosk:
            r.DSLV3 = s.WLV * k.RF_FROST
        else:
            r.DSLV3 = torch.zeros((self.num_models,)).to(self.device)

        r.DSLV4 = s.WLV * p.RDRLV_NPK * (1.0 - k.NPKI)
        r.DSLV = torch.max(torch.max(r.DSLV1, r.DSLV2), r.DSLV3) + r.DSLV4

        DALV = (self.LVAGE > p.SPAN.unsqueeze(1)) * self.LV

        r.DALV = torch.sum(DALV, dim=1)
        r.DRLV = torch.max(r.DSLV, r.DALV)

        r.FYSAGE = torch.clamp((drv.TEMP - p.TBASE) / (35.0 - p.TBASE), min=0.0)
        sla_npk_factor = torch.exp(-p.NSLA_NPK * (1.0 - k.NPKI))
        r.SLAT = p.SLATB(k.DVS) * sla_npk_factor

        factor = torch.where((k.DVS < 0.2) & (s.LAI < 0.75), k.RFTRA * torch.exp(-p.NLAI_NPK * (1.0 - k.NPKI)), 1.0)
        DTEFF = torch.clamp(drv.TEMP - p.TBASE, min=0.0)

        laiexp_mask = s.LAIEXP < 6.0
        r.GLAIEX = (s.LAIEXP * p.RGRLAI * DTEFF * factor) * laiexp_mask

        r.GLASOL = (r.GRLV * r.SLAT) * (laiexp_mask)

        r.SLAT[laiexp_mask & (r.GRLV > 0.0)] = (torch.min(r.GLAIEX, r.GLASOL) / r.GRLV.clamp(min=EPS))[
            laiexp_mask & (r.GRLV > 0.0)
        ]

        # Evaluate to 0 when _emerging
        r.GRLV[_emerging] = 0.0
        r.DSLV1[_emerging] = 0.0
        r.DSLV2[_emerging] = 0.0
        r.DSLV3[_emerging] = 0.0
        r.DSLV4[_emerging] = 0.0
        r.DSLV[_emerging] = 0.0
        r.DALV[_emerging] = 0.0
        r.DRLV[_emerging] = 0.0
        r.SLAT[_emerging] = 0.0
        r.FYSAGE[_emerging] = 0.0
        r.GLAIEX[_emerging] = 0.0
        r.GLASOL[_emerging] = 0.0

        self.rates._update_kiosk()

    def process_LV(
        self,
        tLV: torch.Tensor,
        tLVAGE: torch.Tensor,
        tSLA: torch.Tensor,
        tDRLV: torch.Tensor,
        tLVPOINTER: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Process tLV, tLVAGE, tSLA tensors based on demand tDRLV (shape: batch_size,).
        tLV, tLVAGE, tSLA: tensors of shape (batch_size, history_length).
        Returns updated tensors and tDRLV.
        """
        batch_size, history_length = tLV.shape

        # Process from end to start (right to left)
        for i in reversed(range(history_length)):
            remaining = tDRLV > 0

            if not remaining.any():
                break
            LVweight = tLV[:, i]

            # Case 1: Full removal (demand >= LVweight)
            full_remove = (tDRLV >= LVweight) & remaining
            tDRLV[full_remove] = (tDRLV - LVweight)[full_remove]
            tLV[full_remove, i] = 0.0
            tLVAGE[full_remove, i] = 0.0
            tSLA[full_remove, i] = 0.0
            tLVPOINTER[full_remove & (i < tLVPOINTER)] = (tLVPOINTER - 1)[full_remove & (i < tLVPOINTER)]

            # Case 2: Partial removal (demand < LVweight)
            partial_remove = (tDRLV < LVweight) & remaining
            tLV[partial_remove, i] = (LVweight - tDRLV)[partial_remove]
            tDRLV[partial_remove] = 0.0
        return tLV, tLVAGE, tSLA, tLVPOINTER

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

        updates = torch.zeros_like(tLVAGE).to(self.device)

        mask = torch.arange(tLV.shape[1], device=self.device).unsqueeze(0) < (tLVPOINTER.unsqueeze(1) + 1)
        updates[mask] = r.FYSAGE.unsqueeze(1).expand_as(updates)[mask]
        tLVAGE = tLVAGE + updates

        tLV = tensor_appendleft(tLV, r.GRLV)
        tSLA = tensor_appendleft(tSLA, r.SLAT)
        tLVAGE = tensor_appendleft(tLVAGE, torch.zeros((self.num_models,)).to(self.device))
        tLVPOINTER = tLVPOINTER + 1

        s.LASUM = torch.sum(tLV * tSLA, dim=1)
        s.LAI = self._calc_LAI()
        s.LAIMAX = torch.max(s.LAI, s.LAIMAX)
        s.LAIEXP = s.LAIEXP + r.GLAIEX

        s.WLV = torch.sum(tLV, dim=1)
        s.DWLV = s.DWLV + r.DRLV
        s.TWLV = s.WLV + s.DWLV

        self.LV = tLV
        self.SLA = tSLA
        self.LVAGE = tLVAGE
        self.LVPOINTER = tLVPOINTER

        self.states._update_kiosk()

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset states and rates"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates
        k = self.kiosk

        WLV = (p.TDWI * (1 - k.FR)) * k.FL
        DWLV = 0.0
        TWLV = WLV + DWLV

        SLA = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
        LVAGE = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
        LV = torch.zeros((self.num_models, self.MAX_LEN)).to(self.device)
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

        self.LV[inds] = LV
        self.SLA[inds] = SLA
        self.LVAGE[inds] = LVAGE
        self.LVPOINTER[inds] = 1.0

        s.LAIEM[inds] = LAIEM
        s.LASUM[inds] = LASUM
        s.LAIEXP[inds] = LAIEXP
        s.LAIMAX[inds] = LAIMAX
        s.LAI[inds] = LAI
        s.WLV[inds] = WLV
        s.DWLV[inds] = DWLV
        s.TWLV[inds] = TWLV

        r.GRLV[inds] = 0.0
        r.DSLV1[inds] = 0.0
        r.DSLV2[inds] = 0.0
        r.DSLV3[inds] = 0.0
        r.DSLV4[inds] = 0.0
        r.DSLV[inds] = 0.0
        r.DALV[inds] = 0.0
        r.DRLV[inds] = 0.0
        r.SLAT[inds] = 0.0
        r.FYSAGE[inds] = 0.0
        r.GLAIEX[inds] = 0.0
        r.GLASOL[inds] = 0.0

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None:
            return self.states.LAI
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
            return output_vars

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {"LV": self.LV, "SLA": self.SLA, "LVAGE": self.LVAGE}

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
