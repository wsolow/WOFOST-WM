"""Implementations of the WOFOST waterbalance modules for simulation
of NPK limited production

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
    StatesTemplate,
    VariableKiosk,
)


class NPK_Soil_NpBatch(BatchTensorModel):
    """A simple module for soil N/P/K dynamics."""

    _NSOILI = NDArray(-99.0)
    _PSOILI = NDArray(-99.0)
    _KSOILI = NDArray(-99.0)

    _FERT_N_SUPPLY = NDArray(0.0)
    _FERT_P_SUPPLY = NDArray(0.0)
    _FERT_K_SUPPLY = NDArray(0.0)

    class Parameters(ParamTemplate):
        NSOILBASE = NDArray(-99.0)
        NSOILBASE_FR = NDArray(-99.0)

        PSOILBASE = NDArray(-99.0)
        PSOILBASE_FR = NDArray(-99.0)

        KSOILBASE = NDArray(-99.0)
        KSOILBASE_FR = NDArray(-99.0)

        NAVAILI = NDArray(-99.0)
        PAVAILI = NDArray(-99.0)
        KAVAILI = NDArray(-99.0)

        NMAX = NDArray(-99.0)
        PMAX = NDArray(-99.0)
        KMAX = NDArray(-99.0)

        BG_N_SUPPLY = NDArray(-99.0)
        BG_P_SUPPLY = NDArray(-99.0)
        BG_K_SUPPLY = NDArray(-99.0)

        RNSOILMAX = NDArray(-99.0)
        RPSOILMAX = NDArray(-99.0)
        RKSOILMAX = NDArray(-99.0)

        RNABSORPTION = NDArray(-99.0)
        RPABSORPTION = NDArray(-99.0)
        RKABSORPTION = NDArray(-99.0)

        RNPKRUNOFF = NpBatchAfgenTrait()

    class StateVariables(StatesTemplate):
        SURFACE_N = NDArray(-99.0)
        SURFACE_P = NDArray(-99.0)
        SURFACE_K = NDArray(-99.0)

        TOTN_RUNOFF = NDArray(-99.0)
        TOTP_RUNOFF = NDArray(-99.0)
        TOTK_RUNOFF = NDArray(-99.0)

        NSOIL = NDArray(-99.0)
        PSOIL = NDArray(-99.0)
        KSOIL = NDArray(-99.0)

        NAVAIL = NDArray(-99.0)
        PAVAIL = NDArray(-99.0)
        KAVAIL = NDArray(-99.0)

        TOTN = NDArray(-99.0)
        TOTP = NDArray(-99.0)
        TOTK = NDArray(-99.0)

    class RateVariables(RatesTemplate):
        RNSOIL = NDArray(-99.0)
        RPSOIL = NDArray(-99.0)
        RKSOIL = NDArray(-99.0)

        RNAVAIL = NDArray(-99.0)
        RPAVAIL = NDArray(-99.0)
        RKAVAIL = NDArray(-99.0)

        FERT_N_SUPPLY = NDArray(-99.0)
        FERT_P_SUPPLY = NDArray(-99.0)
        FERT_K_SUPPLY = NDArray(-99.0)

        RRUNOFF_N = NDArray(-99.0)
        RRUNOFF_P = NDArray(-99.0)
        RRUNOFF_K = NDArray(-99.0)

        RNSUBSOIL = NDArray(-99.0)
        RPSUBSOIL = NDArray(-99.0)
        RKSUBSOIL = NDArray(-99.0)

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
        self.NSOILI = p.NSOILBASE
        self.PSOILI = p.PSOILBASE
        self.KSOILI = p.KSOILBASE

        self._FERT_N_SUPPLY = np.zeros(self.num_models)
        self._FERT_P_SUPPLY = np.zeros(self.num_models)
        self._FERT_K_SUPPLY = np.zeros(self.num_models)

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["SURFACE_N", "SURFACE_P", "SURFACE_K", "NAVAIL", "PAVAIL", "KAVAIL"],
            NSOIL=p.NSOILBASE,
            PSOIL=p.PSOILBASE,
            KSOIL=p.KSOILBASE,
            NAVAIL=p.NAVAILI,
            PAVAIL=p.PAVAILI,
            KAVAIL=p.KAVAILI,
            TOTN=0.0,
            TOTP=0.0,
            TOTK=0.0,
            SURFACE_N=0,
            SURFACE_P=0,
            SURFACE_K=0,
            TOTN_RUNOFF=0,
            TOTP_RUNOFF=0,
            TOTK_RUNOFF=0,
            device=self.device,
        )

        self.rates = self.RateVariables(num_models=self.num_models, kiosk=self.kiosk, publish=[], device=self.device)

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer) -> None:
        """Compute Rates for model"""
        r = self.rates
        s = self.states
        p = self.params
        k = self.kiosk

        r.FERT_N_SUPPLY = self._FERT_N_SUPPLY
        r.FERT_P_SUPPLY = self._FERT_P_SUPPLY
        r.FERT_K_SUPPLY = self._FERT_K_SUPPLY

        r.RRUNOFF_N = s.SURFACE_N * p.RNPKRUNOFF(k.DTSR)
        r.RRUNOFF_P = s.SURFACE_P * p.RNPKRUNOFF(k.DTSR)
        r.RRUNOFF_K = s.SURFACE_K * p.RNPKRUNOFF(k.DTSR)

        r.RNSUBSOIL = np.minimum(p.RNSOILMAX, s.SURFACE_N * p.RNABSORPTION)
        r.RPSUBSOIL = np.minimum(p.RPSOILMAX, s.SURFACE_P * p.RPABSORPTION)
        r.RKSUBSOIL = np.minimum(p.RKSOILMAX, s.SURFACE_K * p.RKABSORPTION)

        r.RNSOIL = -np.clip(np.minimum(p.NSOILBASE_FR * self.NSOILI, s.NSOIL), min=0.0)
        r.RPSOIL = -np.clip(np.minimum(p.PSOILBASE_FR * self.PSOILI, s.PSOIL), min=0.0)
        r.RKSOIL = -np.clip(np.minimum(p.KSOILBASE_FR * self.KSOILI, s.KSOIL), min=0.0)

        r.RNAVAIL = r.RNSUBSOIL + p.BG_N_SUPPLY - k.RNUPTAKE - r.RNSOIL
        r.RPAVAIL = r.RPSUBSOIL + p.BG_P_SUPPLY - k.RPUPTAKE - r.RPSOIL
        r.RKAVAIL = r.RKSUBSOIL + p.BG_K_SUPPLY - k.RKUPTAKE - r.RKSOIL

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate states with rates"""
        r = self.rates
        s = self.states
        p = self.params

        s.SURFACE_N = s.SURFACE_N + (r.FERT_N_SUPPLY - r.RNSUBSOIL - r.RRUNOFF_N)
        s.SURFACE_P = s.SURFACE_P + (r.FERT_P_SUPPLY - r.RPSUBSOIL - r.RRUNOFF_P)
        s.SURFACE_K = s.SURFACE_K + (r.FERT_K_SUPPLY - r.RKSUBSOIL - r.RRUNOFF_K)

        s.TOTN_RUNOFF = s.TOTN_RUNOFF + r.RRUNOFF_N
        s.TOTP_RUNOFF = s.TOTP_RUNOFF + r.RRUNOFF_P
        s.TOTK_RUNOFF = s.TOTK_RUNOFF + r.RRUNOFF_K

        s.NSOIL = s.NSOIL + r.RNSOIL * delt
        s.PSOIL = s.PSOIL + r.RPSOIL * delt
        s.KSOIL = s.KSOIL + r.RKSOIL * delt

        s.NAVAIL = s.NAVAIL + r.RNAVAIL * delt
        s.PAVAIL = s.PAVAIL + r.RPAVAIL * delt
        s.KAVAIL = s.KAVAIL + r.RKAVAIL * delt

        s.NAVAIL = np.minimum(s.NAVAIL, p.NMAX)
        s.PAVAIL = np.minimum(s.PAVAIL, p.PMAX)
        s.KAVAIL = np.minimum(s.KAVAIL, p.KMAX)

        self.states._update_kiosk()

    def _on_APPLY_NPK(
        self,
        N_amount: float,
        P_amount: float,
        K_amount: float,
        N_recovery: float,
        P_recovery: float,
        K_recovery: float,
    ) -> None:
        """Apply NPK based on amounts and update relevant parameters"""
        s = self.states
        if N_amount is not None:
            self._FERT_N_SUPPLY = N_amount * N_recovery
            s.TOTN = s.TOTN + N_amount
        if P_amount is not None:
            self._FERT_P_SUPPLY = P_amount * P_recovery
            s.TOTP = s.TOTP + P_amount
        if K_amount is not None:
            self._FERT_K_SUPPLY = K_amount * K_recovery
            s.TOTK = s.TOTK + K_amount

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset the model"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        p = self.params
        s = self.states
        r = self.rates
        self.NSOILI = np.where(inds, p.NSOILBASE, self.NSOILI).detach()
        self.PSOILI = np.where(inds, p.PSOILBASE, self.PSOILI).detach()
        self.KSOILI = np.where(inds, p.KSOILBASE, self.KSOILI).detach()

        s.SURFACE_N = np.where(inds, 0.0, s.SURFACE_N).detach()
        s.SURFACE_P = np.where(inds, 0.0, s.SURFACE_P).detach()
        s.SURFACE_K = np.where(inds, 0.0, s.SURFACE_K).detach()

        s.TOTN_RUNOFF = np.where(inds, 0.0, s.TOTN_RUNOFF).detach()
        s.TOTP_RUNOFF = np.where(inds, 0.0, s.TOTP_RUNOFF).detach()
        s.TOTK_RUNOFF = np.where(inds, 0.0, s.TOTK_RUNOFF).detach()

        s.NSOIL = np.where(inds, p.NSOILBASE, s.NSOIL).detach()
        s.PSOIL = np.where(inds, p.PSOILBASE, s.PSOIL).detach()
        s.KSOIL = np.where(inds, p.KSOILBASE, s.KSOIL).detach()

        s.NAVAIL = np.where(inds, p.NAVAILI, s.NAVAIL).detach()
        s.PAVAIL = np.where(inds, p.PAVAILI, s.PAVAIL).detach()
        s.KAVAIL = np.where(inds, p.KAVAILI, s.KAVAIL).detach()

        s.TOTN = np.where(inds, 0.0, s.TOTN).detach()
        s.TOTP = np.where(inds, 0.0, s.TOTP).detach()
        s.TOTK = np.where(inds, 0.0, s.TOTK).detach()

        r.RNSOIL = np.where(inds, 0.0, r.RNSOIL).detach()
        r.RPSOIL = np.where(inds, 0.0, r.RPSOIL).detach()
        r.RKSOIL = np.where(inds, 0.0, r.RKSOIL).detach()

        r.RNAVAIL = np.where(inds, 0.0, r.RNAVAIL).detach()
        r.RPAVAIL = np.where(inds, 0.0, r.RPAVAIL).detach()
        r.RKAVAIL = np.where(inds, 0.0, r.RKAVAIL).detach()

        r.FERT_N_SUPPLY = np.where(inds, 0.0, r.FERT_N_SUPPLY).detach()
        r.FERT_P_SUPPLY = np.where(inds, 0.0, r.FERT_P_SUPPLY).detach()
        r.FERT_K_SUPPLY = np.where(inds, 0.0, r.FERT_K_SUPPLY).detach()

        r.RRUNOFF_N = np.where(inds, 0.0, r.RRUNOFF_N).detach()
        r.RRUNOFF_P = np.where(inds, 0.0, r.RRUNOFF_P).detach()
        r.RRUNOFF_K = np.where(inds, 0.0, r.RRUNOFF_K).detach()

        r.RNSUBSOIL = np.where(inds, 0.0, r.RNSUBSOIL).detach()
        r.RPSUBSOIL = np.where(inds, 0.0, r.RPSUBSOIL).detach()
        r.RKSUBSOIL = np.where(inds, 0.0, r.RKSUBSOIL).detach()

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.NAVAIL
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
            "_NSOILI": self._NSOILI,
            "_PSOILI": self._PSOILI,
            "_KSOILI": self._KSOILI,
            "_FERT_N_SUPPLY": self._FERT_N_SUPPLY,
            "_FERT_P_SUPPLY": self._FERT_P_SUPPLY,
            "_FERT_K_SUPPLY": self._FERT_K_SUPPLY,
        }
