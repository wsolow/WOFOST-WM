"""Python implementations of the WOFOST waterbalance modules for simulation
of and water-limited production under freely draining conditions.

Written by: Will Solow, 2025
"""

from datetime import date

import torch
from tensordict import TensorDict
from traitlets_pcse import Instance, List
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel, masked_set
from wf_engine.models.states_rates import (
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    Tensor,
    TensorBatchAfgen,
)
from wf_engine.util import EPS


class Forecast_WaterbalanceFD_TensorBatch(BatchTensorModel):
    """Waterbalance for freely draining soils under water-limited production."""

    RDold = Tensor(-99.0)
    RDM = Tensor(-99.0)

    DSLR = Tensor(-99.0)

    RINold = Tensor(-99)

    NINFTB = Instance(TensorBatchAfgen)

    _RIRR = Tensor(0.0)

    DEFAULT_RD = Tensor(10.0)

    _increments_W = List()

    class Parameters(ParamTemplate):
        SMFCF = Tensor(-99.0)
        SM0 = Tensor(-99.0)
        SMW = Tensor(-99.0)
        CRAIRC = Tensor(-99.0)
        SOPE = Tensor(-99.0)
        KSUB = Tensor(-99.0)
        RDMSOL = Tensor(-99.0)
        SMLIM = Tensor(-99.0)

        IFUNRN = Tensor(-99.0)
        SSMAX = Tensor(-99.0)
        SSI = Tensor(-99.0)
        WAV = Tensor(-99.0)
        NOTINF = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        SM = Tensor(-99.0)
        SS = Tensor(-99.0)
        SSI = Tensor(-99.0)
        WC = Tensor(-99.0)
        WI = Tensor(-99.0)
        WLOW = Tensor(-99.0)
        WLOWI = Tensor(-99.0)
        WWLOW = Tensor(-99.0)

        WTRAT = Tensor(-99.0)
        EVST = Tensor(-99.0)
        EVWT = Tensor(-99.0)
        TSR = Tensor(-99.0)
        RAINT = Tensor(-99.0)
        WART = Tensor(-99.0)
        TOTINF = Tensor(-99.0)
        TOTIRR = Tensor(-99.0)
        TOTIRRIG = Tensor(-99.0)
        PERCT = Tensor(-99.0)
        LOSST = Tensor(-99.0)
        DSI = Tensor(-99.0)

        WBALRT = Tensor(-99.0)
        WBALTT = Tensor(-99.0)
        DSOS = Tensor(-99)

    class RateVariables(RatesTemplate):
        EVS = Tensor(-99.0)
        EVW = Tensor(-99.0)
        WTRA = Tensor(-99.0)
        RIN = Tensor(-99.0)
        RIRR = Tensor(-99.0)
        PERC = Tensor(-99.0)
        LOSS = Tensor(-99.0)
        DW = Tensor(-99.0)
        DWLOW = Tensor(-99.0)
        DTSR = Tensor(-99.0)
        DSS = Tensor(-99.0)
        DRAINT = Tensor(-99.0)

    def __init__(
        self,
        day: date,
        parvalues: dict,
        device: torch.device,
        num_models: int = 1,
    ) -> None:
        self.num_models = num_models
        super().__init__(day, None, parvalues, device, num_models=self.num_models)

        p = self.params

        p.SM0 = torch.where(p.SM0 < p.SMW, p.SMW + 0.000001, p.SM0)

        SMLIM = torch.clamp(p.SMLIM, p.SMW, p.SM0)

        RD = torch.tile(self.DEFAULT_RD, (self.num_models,)).to(self.device)
        self._DEFAULT_RD = torch.tile(self.DEFAULT_RD, (self.num_models,)).to(self.device)
        RDM = torch.max(RD, p.RDMSOL)
        self.RDold = RD
        self.RDM = RDM
        SS = p.SSI

        SM = torch.clamp((p.SMW + p.WAV / (RD.clamp(min=EPS))), p.SMW, SMLIM)
        WC = SM * RD
        WI = WC

        WLOW = torch.clamp(
            (p.WAV + RDM * p.SMW - WC),
            min=torch.zeros(1, device=self.device),
            max=p.SM0 * (RDM - RD),
        )
        WLOWI = WLOW
        WWLOW = WC + WLOW

        self.DSLR = 5.0 - 4.0 * (SM >= (p.SMW + 0.5 * (p.SMFCF - p.SMW)))

        self.RINold = torch.zeros(self.num_models, device=self.device)
        self._RIRR = torch.zeros(self.num_models, device=self.device)
        NINFTB = (
            torch.tile(torch.as_tensor([0.0, 0.0, 0.5, 0.0, 1.5, 1.0]), (self.num_models,))
            .reshape((self.num_models, -1))
            .to(self.device)
            .to(torch.float32)
        )
        self.NINFTB = TensorBatchAfgen(NINFTB)
        self.states = self.StateVariables(
            num_models=self.num_models,
            publish=["SM", "DSOS", "TOTIRRIG", "DSI"],
            SM=SM,
            SS=SS,
            SSI=p.SSI,
            WC=WC,
            WI=WI,
            WLOW=WLOW,
            WLOWI=WLOWI,
            WWLOW=WWLOW,
            WTRAT=0.0,
            EVST=0.0,
            EVWT=0.0,
            TSR=0.0,
            RAINT=0.0,
            WART=0.0,
            TOTINF=0.0,
            TOTIRR=0.0,
            DSOS=0,
            PERCT=0.0,
            LOSST=0.0,
            WBALRT=-999.0,
            WBALTT=-999.0,
            TOTIRRIG=0.0,
            DSI=0,
            device=self.device,
        )
        self.rates = self.RateVariables(num_models=self.num_models, publish=["DTSR", "EVS"], device=self.device)

        self._increments_W = []
        self.zero_tensor = torch.zeros(1, device=self.device)

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, kiosk: TensorDict) -> None:
        """Calculate state rates for integration"""
        s = self.states
        p = self.params
        r = self.rates

        r.RIRR = self._RIRR
        self._RIRR = torch.zeros(self.num_models, device=self.device)

        if "TRA" not in kiosk:
            r.WTRA = torch.zeros(self.num_models).to(self.device)
            EVWMX = torch.tensor(drv.E0).to(self.device)
            EVSMX = torch.tensor(drv.ES0).to(self.device)
        else:
            r.WTRA = kiosk["TRA"]
            EVWMX = kiosk["EVWMX"]
            EVSMX = kiosk["EVSMX"]

        SS_mask = s.SS > 1
        r.EVW = EVWMX * (SS_mask)

        EVSMXT = EVSMX * (torch.sqrt(self.DSLR + 1) - torch.sqrt(self.DSLR))
        r.EVS = (~(SS_mask)) * torch.where(self.RINold >= 1, EVSMX, torch.min(EVSMX, EVSMXT + self.RINold))

        # In place on purpose (gradient-free counter); indexing the right side fixes the shape
        # mismatch when only some copies have SS > 1.
        self.DSLR[~SS_mask] = torch.where(self.RINold >= 1, 1, self.DSLR + 1)[~SS_mask]

        RINPRE = torch.where(
            p.IFUNRN == 0,
            (1.0 - p.NOTINF) * drv.RAIN,
            (1.0 - p.NOTINF * self.NINFTB(drv.RAIN)) * drv.RAIN,
        )

        RINPRE = RINPRE + r.RIRR + s.SS
        RINPRE = torch.where(s.SS > 0.1, torch.min(p.SOPE, RINPRE + r.RIRR - r.EVW), RINPRE)

        RD = self._determine_rooting_depth(kiosk)
        WE = p.SMFCF * RD

        PERC1 = torch.clamp((s.WC - WE) - r.WTRA - r.EVS, min=self.zero_tensor, max=p.SOPE)

        WELOW = p.SMFCF * (self.RDM - RD)
        r.LOSS = torch.clamp((s.WLOW - WELOW + PERC1), min=self.zero_tensor, max=p.KSUB)

        PERC2 = ((self.RDM - RD) * p.SM0 - s.WLOW) + r.LOSS
        r.PERC = torch.min(PERC1, PERC2)

        r.RIN = torch.min(RINPRE, (p.SM0 - s.SM) * RD + r.WTRA + r.EVS + r.PERC)
        self.RINold = r.RIN

        r.DW = r.RIN - r.WTRA - r.EVS - r.PERC
        r.DWLOW = r.PERC - r.LOSS

        Wtmp = s.WC + r.DW

        r.EVS = torch.where(Wtmp < 0.0, r.EVS + Wtmp, r.EVS)
        r.DW = torch.where(Wtmp < 0.0, -s.WC, r.DW)
        SStmp = drv.RAIN + r.RIRR - r.EVW - r.RIN
        r.DSS = torch.min(SStmp, (p.SSMAX - s.SS))
        r.DTSR = SStmp - r.DSS
        r.DRAINT = drv.RAIN

    def integrate(self, day: date, kiosk: TensorDict, delt: float = 1.0) -> None:
        """Integrate states from rates"""
        s = self.states
        p = self.params
        r = self.rates

        s.WTRAT = s.WTRAT + r.WTRA * delt
        s.EVWT = s.EVWT + r.EVW * delt
        s.EVST = s.EVST + r.EVS * delt

        s.RAINT = s.RAINT + r.DRAINT * delt
        s.TOTINF = s.TOTINF + r.RIN * delt
        s.TOTIRR = s.TOTIRR + r.RIRR * delt

        s.SS = s.SS + r.DSS * delt
        s.TSR = s.TSR + r.DTSR * delt

        s.WC = s.WC + r.DW * delt

        s.PERCT = s.PERCT + r.PERC * delt
        s.LOSST = s.LOSST + r.LOSS * delt

        s.WLOW = s.WLOW + r.DWLOW * delt
        s.WWLOW = s.WC + s.WLOW * delt

        RD = self._determine_rooting_depth(kiosk)
        RDchange = RD - self.RDold
        self._redistribute_water(RDchange)

        s.SM = s.WC / (RD.clamp(min=EPS))

        s.DSOS = s.DSOS + (s.SM >= (p.SM0 - p.CRAIRC))

        self.RDold = RD

    def apply_action(self, n: torch.Tensor, p: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> None:
        """Apply irrigation actions."""
        self._on_IRRIGATE(w)

    def _on_IRRIGATE(self, amount: float | None = None, efficiency: torch.Tensor | float = 0.7) -> None:
        """Recieves irrigation signal"""
        if amount is not None:
            self.states.TOTIRRIG += amount
            self._RIRR = amount * efficiency
            self.states.DSI = torch.where(amount == 0, self.states.DSI + 1, 0)

    def _determine_rooting_depth(self, kiosk: TensorDict) -> torch.Tensor:
        """Determines appropriate use of the rooting depth (RD)"""
        if "RD" in kiosk:
            return kiosk["RD"]
        else:
            return self._DEFAULT_RD

    def _redistribute_water(self, RDchange: torch.Tensor) -> None:
        """Redistributes the water between the root zone and the lower zone."""
        s = self.states
        p = self.params

        WDR = torch.where(
            RDchange > 0.001,
            torch.min(s.WLOW, s.WLOW * RDchange / (p.RDMSOL - self.RDold).clamp(min=EPS)),
            s.WC * RDchange / (self.RDold.clamp(min=EPS)),
        )
        WDR_mask = WDR != 0.0
        s.WLOW = torch.where(WDR_mask, s.WLOW - WDR, s.WLOW)
        s.WC = torch.where(WDR_mask, s.WC + WDR, s.WC)
        # In place on purpose: WART is a running total (additive, autograd-safe) and the
        # env's by-reference state restore in _rollout_forecast depends on this aliasing.
        s.WART[WDR_mask] = (s.WART + WDR)[WDR_mask]

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset the model"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates

        p.SM0 = torch.where(p.SM0 < p.SMW, p.SMW + 0.000001, p.SM0)

        SMLIM = torch.clamp(p.SMLIM, p.SMW, p.SM0)

        RD = torch.tile(self.DEFAULT_RD, (self.num_models,)).to(self.device)
        self._DEFAULT_RD = torch.tile(self.DEFAULT_RD, (self.num_models,)).to(self.device)

        RDM = torch.max(RD, p.RDMSOL)
        self.RDold = masked_set(self.RDold, inds, RD)
        self.RDM = masked_set(self.RDM, inds, RDM)

        SS = p.SSI
        SM = torch.clamp((p.SMW + p.WAV / (RD.clamp(min=EPS))), p.SMW, SMLIM)
        WC = SM * RD
        WI = WC

        WLOW = torch.clamp(
            (p.WAV + RDM * p.SMW - WC),
            min=torch.zeros(1, device=self.device),
            max=p.SM0 * (RDM - RD),
        )
        WLOWI = WLOW
        WWLOW = WC + WLOW

        self.DSLR = masked_set(self.DSLR, inds, 5.0 - 4.0 * (SM >= (p.SMW + 0.5 * (p.SMFCF - p.SMW))))

        self.RINold = masked_set(self.RINold, inds, 0.0)  # only the reset copies
        NINFTB = (
            torch.tile(torch.as_tensor([0.0, 0.0, 0.5, 0.0, 1.5, 1.0]), (self.num_models,))
            .reshape((self.num_models, -1))
            .to(self.device)
            .to(torch.float32)
        )
        self.NINFTB = TensorBatchAfgen(NINFTB)

        s.SM = masked_set(s.SM, inds, SM)
        s.SS = masked_set(s.SS, inds, SS)
        s.SSI = masked_set(s.SSI, inds, p.SSI)
        s.WC = masked_set(s.WC, inds, WC)
        s.WI = masked_set(s.WI, inds, WI)
        s.WLOW = masked_set(s.WLOW, inds, WLOW)
        s.WWLOW = masked_set(s.WWLOW, inds, WWLOW)
        s.WLOWI = masked_set(s.WLOWI, inds, WLOWI)
        s.WTRAT = masked_set(s.WTRAT, inds, 0.0)
        s.EVST = masked_set(s.EVST, inds, 0.0)
        s.EVWT = masked_set(s.EVWT, inds, 0.0)
        s.TSR = masked_set(s.TSR, inds, 0.0)
        s.RAINT = masked_set(s.RAINT, inds, 0.0)
        s.WART = masked_set(s.WART, inds, 0.0)
        s.TOTINF = masked_set(s.TOTINF, inds, 0.0)
        s.TOTIRR = masked_set(s.TOTIRR, inds, 0.0)
        s.DSOS = masked_set(s.DSOS, inds, 0.0)
        s.PERCT = masked_set(s.PERCT, inds, 0.0)
        s.LOSST = masked_set(s.LOSST, inds, 0.0)
        s.WBALRT = masked_set(s.WBALRT, inds, 999.0)
        s.WBALTT = masked_set(s.WBALTT, inds, -999.0)
        s.TOTIRRIG = masked_set(s.TOTIRRIG, inds, 0.0)
        s.DSI = masked_set(s.DSI, inds, 0.0)

        r.EVS = masked_set(r.EVS, inds, 0.0)
        r.EVW = masked_set(r.EVW, inds, 0.0)
        r.WTRA = masked_set(r.WTRA, inds, 0.0)
        r.RIN = masked_set(r.RIN, inds, 0.0)
        r.RIRR = masked_set(r.RIRR, inds, 0.0)
        r.PERC = masked_set(r.PERC, inds, 0.0)
        r.LOSS = masked_set(r.LOSS, inds, 0.0)
        r.DW = masked_set(r.DW, inds, 0.0)
        r.DWLOW = masked_set(r.DWLOW, inds, 0.0)
        r.DTSR = masked_set(r.DTSR, inds, 0.0)
        r.DSS = masked_set(r.DSS, inds, 0.0)
        r.DRAINT = masked_set(r.DRAINT, inds, 0.0)

        self._increments_W = []

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None or len(va) == 0:
            return self.states.SM
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states._valid_vars:
                    output_vars[:, i] = getattr(self.states, v)
                elif v in self.rates._valid_vars:
                    output_vars[:, i] = getattr(self.rates, v)
            return output_vars

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {
            "RDold": self.RDold,
            "RDM": self.RDM,
            "DSLR": self.DSLR,
            "RINold": self.RINold,
            "NINFTB": self.NINFTB,
            "_RIRR": self._RIRR,
            "DEFAULT_RD": self.DEFAULT_RD,
            "_increments_W": self._increments_W,
        }
