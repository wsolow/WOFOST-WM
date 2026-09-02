"""Python implementations of the WOFOST waterbalance modules for simulation
of and water-limited production under freely draining conditions.

Written by: Will Solow, 2025
"""

from datetime import date

import numpy as np
from traitlets_pcse import Instance, List
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    NpBatchAfgen,
    ParamTemplate,
    RatesTemplate,
    StatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS


class WaterbalanceFD_NpBatch(BatchTensorModel):
    """Waterbalance for freely draining soils under water-limited production."""

    RDold = NDArray(-99.0)
    RDM = NDArray(-99.0)

    DSLR = NDArray(-99.0)

    RINold = NDArray(-99)

    NINFTB = Instance(NpBatchAfgen)

    _RIRR = NDArray(0.0)

    DEFAULT_RD = NDArray(10.0)

    _increments_W = List()

    class Parameters(ParamTemplate):
        SMFCF = NDArray(-99.0)
        SM0 = NDArray(-99.0)
        SMW = NDArray(-99.0)
        CRAIRC = NDArray(-99.0)
        SOPE = NDArray(-99.0)
        KSUB = NDArray(-99.0)
        RDMSOL = NDArray(-99.0)
        SMLIM = NDArray(-99.0)

        IFUNRN = NDArray(-99.0)
        SSMAX = NDArray(-99.0)
        SSI = NDArray(-99.0)
        WAV = NDArray(-99.0)
        NOTINF = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        SM = NDArray(-99.0)
        SS = NDArray(-99.0)
        SSI = NDArray(-99.0)
        WC = NDArray(-99.0)
        WI = NDArray(-99.0)
        WLOW = NDArray(-99.0)
        WLOWI = NDArray(-99.0)
        WWLOW = NDArray(-99.0)

        WTRAT = NDArray(-99.0)
        EVST = NDArray(-99.0)
        EVWT = NDArray(-99.0)
        TSR = NDArray(-99.0)
        RAINT = NDArray(-99.0)
        WART = NDArray(-99.0)
        TOTINF = NDArray(-99.0)
        TOTIRR = NDArray(-99.0)
        TOTIRRIG = NDArray(-99.0)
        PERCT = NDArray(-99.0)
        LOSST = NDArray(-99.0)

        WBALRT = NDArray(-99.0)
        WBALTT = NDArray(-99.0)
        DSOS = NDArray(-99)

    class RateVariables(RatesTemplate):
        EVS = NDArray(-99.0)
        EVW = NDArray(-99.0)
        WTRA = NDArray(-99.0)
        RIN = NDArray(-99.0)
        RIRR = NDArray(-99.0)
        PERC = NDArray(-99.0)
        LOSS = NDArray(-99.0)
        DW = NDArray(-99.0)
        DWLOW = NDArray(-99.0)
        DTSR = NDArray(-99.0)
        DSS = NDArray(-99.0)
        DRAINT = NDArray(-99.0)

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

        p.SM0 = np.where(p.SM0 < p.SMW, p.SMW + 0.000001, p.SM0)

        SMLIM = np.clip(p.SMLIM, p.SMW, p.SM0)

        RD = np.tile(self.DEFAULT_RD, (self.num_models,))
        RDM = np.maximum(RD, p.RDMSOL)
        self.RDold = RD
        self.RDM = RDM
        SS = p.SSI

        SM = np.clip((p.SMW + p.WAV / (RD.clip(min=EPS))), p.SMW, SMLIM)
        WC = SM * RD
        WI = WC

        WLOW = np.clip(
            (p.WAV + RDM * p.SMW - WC),
            np.zeros(1),
            p.SM0 * (RDM - RD),
        )
        WLOWI = WLOW
        WWLOW = WC + WLOW

        self.DSLR = np.where((SM >= (p.SMW + 0.5 * (p.SMFCF - p.SMW))), 1.0, 5.0)

        self.RINold = np.zeros(self.num_models)
        self._RIRR = np.zeros(self.num_models)
        NINFTB = np.tile(np.asarray([0.0, 0.0, 0.5, 0.0, 1.5, 1.0]), (self.num_models,)).reshape((self.num_models, -1))
        self.NINFTB = NpBatchAfgen(NINFTB)
        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["SM", "DSOS"],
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
            device=self.device,
        )
        self.rates = self.RateVariables(
            num_models=self.num_models, kiosk=self.kiosk, publish=["DTSR", "EVS"], device=self.device
        )

        self._increments_W = []

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer) -> None:
        """Calculate state rates for integration"""
        s = self.states
        p = self.params
        r = self.rates
        k = self.kiosk

        r.RIRR = self._RIRR
        self._RIRR = np.zeros(self.num_models)

        if "TRA" not in self.kiosk:
            r.WTRA = np.zeros(self.num_models)
            EVWMX = np.tensor(drv.E0)
            EVSMX = np.tensor(drv.ES0)
        else:
            r.WTRA = k.TRA
            EVWMX = k.EVWMX
            EVSMX = k.EVSMX

        r.EVW = np.where(s.SS > 1, EVWMX, 0)

        EVSMXT = EVSMX * (np.sqrt(self.DSLR + 1) - np.sqrt(self.DSLR))
        r.EVS = np.where(
            s.SS > 1,
            0,
            np.where(self.RINold >= 1, EVSMX, np.minimum(EVSMX, EVSMXT + self.RINold)),
        )

        self.DSLR = np.where(s.SS > 1, self.DSLR, np.where(self.RINold >= 1, 1, self.DSLR + 1))

        RINPRE = np.where(
            p.IFUNRN == 0,
            (1.0 - p.NOTINF) * drv.RAIN,
            (1.0 - p.NOTINF * self.NINFTB(drv.RAIN)) * drv.RAIN,
        )
        RINPRE = RINPRE + r.RIRR + s.SS

        RINPRE = np.where(s.SS > 0.1, np.minimum(p.SOPE, RINPRE + r.RIRR - r.EVW), RINPRE)

        RD = self._determine_rooting_depth()
        WE = p.SMFCF * RD

        PERC1 = np.clip((s.WC - WE) - r.WTRA - r.EVS, 0, p.SOPE)

        WELOW = p.SMFCF * (self.RDM - RD)
        r.LOSS = np.clip((s.WLOW - WELOW + PERC1), 0, p.KSUB)

        PERC2 = ((self.RDM - RD) * p.SM0 - s.WLOW) + r.LOSS
        r.PERC = np.minimum(PERC1, PERC2)

        r.RIN = np.minimum(RINPRE, (p.SM0 - s.SM) * RD + r.WTRA + r.EVS + r.PERC)
        self.RINold = r.RIN

        r.DW = r.RIN - r.WTRA - r.EVS - r.PERC
        r.DWLOW = r.PERC - r.LOSS

        Wtmp = s.WC + r.DW

        r.EVS = np.where(Wtmp < 0.0, r.EVS + Wtmp, r.EVS)
        r.DW = np.where(Wtmp < 0.0, -s.WC, r.DW)

        SStmp = drv.RAIN + r.RIRR - r.EVW - r.RIN
        r.DSS = np.minimum(SStmp, (p.SSMAX - s.SS))
        r.DTSR = SStmp - r.DSS
        r.DRAINT = drv.RAIN

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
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
        assert np.any(s.WC >= 0.0), "Negative amount of water in root zone on day %s: %s" % (
            day,
            s.WC,
        )

        s.PERCT = s.PERCT + r.PERC * delt
        s.LOSST = s.LOSST + r.LOSS * delt

        s.WLOW = s.WLOW + r.DWLOW * delt
        s.WWLOW = s.WC + s.WLOW * delt

        RD = self._determine_rooting_depth()
        RDchange = RD - self.RDold
        self._redistribute_water(RDchange)

        s.SM = s.WC / (RD.clip(min=EPS))

        s.DSOS = np.where(s.SM >= (p.SM0 - p.CRAIRC), s.DSOS + 1, s.DSOS)

        self.RDold = RD

        self.states._update_kiosk()

    def _determine_rooting_depth(self) -> np.ndarray:
        """Determines appropriate use of the rooting depth (RD)"""
        if "RD" in self.kiosk:
            return self.kiosk.RD
        else:
            return self.DEFAULT_RD

    def _redistribute_water(self, RDchange: np.ndarray) -> None:
        """Redistributes the water between the root zone and the lower zone."""
        s = self.states
        p = self.params

        WDR = np.zeros((self.num_models,))

        WDR = np.where(
            RDchange > 0.001,
            np.minimum(s.WLOW, s.WLOW * RDchange / (p.RDMSOL - self.RDold).clip(min=EPS)),
            s.WC * RDchange / (self.RDold.clip(min=EPS)),
        )
        s.WLOW = np.where(WDR != 0.0, s.WLOW - WDR, s.WLOW)
        s.WC = np.where(WDR != 0.0, s.WC + WDR, s.WC)
        s.WART = np.where(WDR != 0.0, s.WART + WDR, s.WART)

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset the model"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates

        p.SM0 = np.where(p.SM0 < p.SMW, p.SMW + 0.000001, p.SM0)

        SMLIM = np.clip(p.SMLIM, p.SMW, p.SM0)

        RD = self.DEFAULT_RD
        RDM = np.maximum(RD, p.RDMSOL)
        self.RDold = np.where(inds, RD, self.RDold).detach()
        self.RDM = np.where(inds, RDM, self.RDM).detach()

        SS = p.SSI
        SM = np.clip((p.SMW + p.WAV / (RD.clip(min=EPS))), p.SMW, SMLIM)
        WC = SM * RD
        WI = WC

        WLOW = np.clip(
            (p.WAV + RDM * p.SMW - WC),
            np.zeros(1, device=self.device),
            p.SM0 * (RDM - RD),
        )
        WLOWI = WLOW
        WWLOW = WC + WLOW

        self.DSLR = np.where(inds, np.where((SM >= (p.SMW + 0.5 * (p.SMFCF - p.SMW))), 1.0, 5.0), self.DSLR).detach()

        self.RINold = 0.0
        NINFTB = np.tile([0.0, 0.0, 0.5, 0.0, 1.5, 1.0], self.num_models).astype(np.float32)
        self.NINFTB = NpBatchAfgen(np.reshape(NINFTB, (self.num_models, -1)).tolist())

        s.SM = np.where(inds, SM, s.SM).detach()
        s.SS = np.where(inds, SS, s.SS).detach()
        s.SSI = np.where(inds, p.SSI, s.SSI).detach()
        s.WC = np.where(inds, WC, s.WC).detach()
        s.WI = np.where(inds, WI, s.WI).detach()
        s.WLOW = np.where(inds, WLOW, s.WLOW).detach()
        s.WWLOW = np.where(inds, WWLOW, s.WWLOW).detach()
        s.WLOWI = np.where(inds, WLOWI, s.WLOWI).detach()
        s.WTRAT = np.where(inds, 0.0, s.WTRAT).detach()
        s.EVST = np.where(inds, 0.0, s.EVST).detach()
        s.EVWT = np.where(inds, 0.0, s.EVWT).detach()
        s.TSR = np.where(inds, 0.0, s.TSR).detach()
        s.RAINT = np.where(inds, 0.0, s.RAINT).detach()
        s.WART = np.where(inds, 0.0, s.WART).detach()
        s.TOTINF = np.where(inds, 0.0, s.TOTINF).detach()
        s.TOTIRR = np.where(inds, 0.0, s.TOTIRR).detach()
        s.DSOS = np.where(inds, 0.0, s.DSOS).detach()
        s.PERCT = np.where(inds, 0.0, s.PERCT).detach()
        s.LOSST = np.where(inds, 0.0, s.LOSST).detach()
        s.WBALRT = np.where(inds, 999.0, s.WBALRT).detach()
        s.WBALTT = np.where(inds, -999.0, s.WBALTT).detach()
        s.TOTIRRIG = np.where(inds, 0.0, s.TOTIRRIG).detach()

        r.EVS = np.where(inds, 0.0, r.EVS).detach()
        r.EVW = np.where(inds, 0.0, r.EVW).detach()
        r.WTRA = np.where(inds, 0.0, r.WTRA).detach()
        r.RIN = np.where(inds, 0.0, r.RIN).detach()
        r.RIRR = np.where(inds, 0.0, r.RIRR).detach()
        r.PERC = np.where(inds, 0.0, r.PERC).detach()
        r.LOSS = np.where(inds, 0.0, r.LOSS).detach()
        r.DW = np.where(inds, 0.0, r.DW).detach()
        r.DWLOW = np.where(inds, 0.0, r.DWLOW).detach()
        r.DTSR = np.where(inds, 0.0, r.DTSR).detach()
        r.DSS = np.where(inds, 0.0, r.DSS).detach()
        r.DRAINT = np.where(inds, 0.0, r.DRAINT).detach()

        self.states._update_kiosk()
        self.rates._update_kiosk()

        self._increments_W = []

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.SM
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[i, :] = getattr(self.rates, v)
            return output_vars

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)

    def get_extra_states(self) -> dict[str, np.ndarray]:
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
