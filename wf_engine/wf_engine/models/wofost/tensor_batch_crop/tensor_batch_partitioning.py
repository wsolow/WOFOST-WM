"""Implementation of model for partitioning in WOFOST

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
    TensorBatchAfgenTrait,
    VariableKiosk,
)
from wf_engine.util import EPS


class Partitioning_NPK_TensorBatch(BatchTensorModel):
    """Class for assimilate partitioning based on development stage (`DVS`)
    with influence of NPK stress.
    """

    _THRESHOLD_N_FLAG = Tensor(False)
    _THRESHOLD_N = Tensor(0.0)

    class Parameters(ParamTemplate):
        FRTB = TensorBatchAfgenTrait()
        FLTB = TensorBatchAfgenTrait()
        FSTB = TensorBatchAfgenTrait()
        FOTB = TensorBatchAfgenTrait()
        NPART = Tensor(-99.0)
        NTHRESH = Tensor(-99.0)
        PTHRESH = Tensor(-99.0)
        KTHRESH = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        FR = Tensor(-99.0)
        FL = Tensor(-99.0)
        FS = Tensor(-99.0)
        FO = Tensor(-99.0)

    class RateVariables(RatesTemplate):
        pass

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

        k = self.kiosk
        FR = self.params.FRTB(k.DVS)
        FL = self.params.FLTB(k.DVS)
        FS = self.params.FSTB(k.DVS)
        FO = self.params.FOTB(k.DVS)

        self._THRESHOLD_N_FLAG = torch.zeros((self.num_models,)).to(self.device).to(torch.bool)
        self._THRESHOLD_N = torch.zeros((self.num_models,)).to(self.device)

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=["FR", "FL", "FS", "FO"],
            FR=FR,
            FL=FL,
            FS=FS,
            FO=FO,
            device=self.device,
        )

        self.rates = self.RateVariables(num_models=self.num_models, kiosk=self.kiosk)

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: torch.Tensor) -> None:
        """Return partitioning factors based on current DVS."""

        self._THRESHOLD_N_FLAG = (self.kiosk.SURFACE_N > self.params.NTHRESH).to(torch.bool)
        self._THRESHOLD_N = torch.where(self.kiosk.SURFACE_N > self.params.NTHRESH, self.kiosk.SURFACE_N, 0.0)

        self._THRESHOLD_N_FLAG[_emerging] = False
        self._THRESHOLD_N[_emerging] = 0.0

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """
        Update partitioning factors based on development stage (DVS)
        and the Nitrogen nutrition Index (NNI)
        """
        p = self.params
        s = self.states
        k = self.kiosk

        FRTMOD = torch.clamp(1.0 / (k.RFTRA + 0.5).clamp(min=EPS), min=1.0)
        FLVMOD = torch.exp(-p.NPART * (1.0 - k.NNI))

        RFTRA_mask = k.RFTRA < k.NNI
        s.FR = torch.where(
            RFTRA_mask,
            torch.clamp(p.FRTB(k.DVS) * FRTMOD, max=0.6),
            p.FRTB(k.DVS),
        )
        s.FL = torch.where(RFTRA_mask, p.FLTB(k.DVS), p.FLTB(k.DVS) * FLVMOD)
        s.FS = torch.where(RFTRA_mask, p.FSTB(k.DVS), p.FSTB(k.DVS) + p.FLTB(k.DVS) - s.FL)
        s.FO = p.FOTB(k.DVS)

        FSOMOD = 1 / torch.exp(-p.NPART * (1.0 - (self._THRESHOLD_N / p.NTHRESH).clamp(min=EPS)))
        s.FO[self._THRESHOLD_N_FLAG] = (p.FOTB(k.DVS) * FSOMOD)[self._THRESHOLD_N_FLAG]
        s.FL[self._THRESHOLD_N_FLAG] = (p.FLTB(k.DVS) + p.FOTB(k.DVS) - s.FO)[self._THRESHOLD_N_FLAG]
        s.FS[self._THRESHOLD_N_FLAG] = p.FSTB(k.DVS)[self._THRESHOLD_N_FLAG]
        s.FR[self._THRESHOLD_N_FLAG] = p.FRTB(k.DVS)[self._THRESHOLD_N_FLAG]

        s._update_kiosk()

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset states and rates"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds

        k = self.kiosk
        s = self.states
        FR = self.params.FRTB(k.DVS)
        FL = self.params.FLTB(k.DVS)
        FS = self.params.FSTB(k.DVS)
        FO = self.params.FOTB(k.DVS)

        self._THRESHOLD_N_FLAG[inds] = False
        self._THRESHOLD_N[inds] = 0.0

        s.FR[inds] = FR[inds]
        s.FL[inds] = FL[inds]
        s.FS[inds] = FS[inds]
        s.FO[inds] = FO[inds]

        self.states._update_kiosk()

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None or len(va) == 0:
            return self.states.FO
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
            return output_vars

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {"_THRESHOLD_N_FLAG": self._THRESHOLD_N_FLAG, "_THRESHOLD_N": self._THRESHOLD_N}

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
