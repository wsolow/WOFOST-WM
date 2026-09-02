"""Implementation of model for partitioning in WOFOST

Written by: Will Solow, 2025
"""

from datetime import date

import numpy as np
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import NDArray, NpBatchAfgenTrait, ParamTemplate, StatesTemplate, VariableKiosk
from wf_engine.util import EPS


class Partitioning_NPK_NpBatch(BatchTensorModel):
    """Class for assimilate partitioning based on development stage (`DVS`)
    with influence of NPK stress.
    """

    _THRESHOLD_N_FLAG = NDArray(0.0)
    _THRESHOLD_N = NDArray(0.0)

    class Parameters(ParamTemplate):
        FRTB = NpBatchAfgenTrait()
        FLTB = NpBatchAfgenTrait()
        FSTB = NpBatchAfgenTrait()
        FOTB = NpBatchAfgenTrait()
        NPART = NDArray(-99.0)
        NTHRESH = NDArray(-99.0)
        PTHRESH = NDArray(-99.0)
        KTHRESH = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        FR = NDArray(-99.0)
        FL = NDArray(-99.0)
        FS = NDArray(-99.0)
        FO = NDArray(-99.0)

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

        k = self.kiosk
        FR = self.params.FRTB(k.DVS)
        FL = self.params.FLTB(k.DVS)
        FS = self.params.FSTB(k.DVS)
        FO = self.params.FOTB(k.DVS)

        self._THRESHOLD_N_FLAG = np.zeros((self.num_models,))
        self._THRESHOLD_N = np.zeros((self.num_models,))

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

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> None:
        """Return partitioning factors based on current DVS."""

        self._THRESHOLD_N_FLAG = np.where(self.kiosk.SURFACE_N > self.params.NTHRESH, 1.0, 0.0)
        self._THRESHOLD_N = np.where(self.kiosk.SURFACE_N > self.params.NTHRESH, self.kiosk.SURFACE_N, 0.0)

        self._THRESHOLD_N_FLAG = np.where(_emerging, 0.0, self._THRESHOLD_N_FLAG)
        self._THRESHOLD_N = np.where(_emerging, 0.0, self._THRESHOLD_N)

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """
        Update partitioning factors based on development stage (DVS)
        and the Nitrogen nutrition Index (NNI)
        """
        p = self.params
        s = self.states
        k = self.kiosk

        FRTMOD = np.clip(1.0 / (k.RFTRA + 0.5).clip(min=EPS), min=1.0)
        FLVMOD = np.exp(-p.NPART * (1.0 - k.NNI))

        s.FR = np.where(
            k.RFTRA < k.NNI,
            np.minimum(p.FRTB(k.DVS) * FRTMOD, 0.6),
            p.FRTB(k.DVS),
        )
        s.FL = np.where(k.RFTRA < k.NNI, p.FLTB(k.DVS), p.FLTB(k.DVS) * FLVMOD)
        s.FS = np.where(k.RFTRA < k.NNI, p.FSTB(k.DVS), p.FSTB(k.DVS) + p.FLTB(k.DVS) - s.FL)
        s.FO = p.FOTB(k.DVS)

        FSOMOD = 1 / np.exp(-p.NPART * (1.0 - (self._THRESHOLD_N / p.NTHRESH).clip(min=EPS)))
        s.FO = np.where(self._THRESHOLD_N_FLAG.astype(np.bool_), p.FOTB(k.DVS) * FSOMOD, s.FO)
        s.FL = np.where(self._THRESHOLD_N_FLAG.astype(np.bool_), p.FLTB(k.DVS) + p.FOTB(k.DVS) - s.FO, s.FL)
        s.FS = np.where(self._THRESHOLD_N_FLAG.astype(np.bool_), p.FSTB(k.DVS), s.FS)
        s.FR = np.where(self._THRESHOLD_N_FLAG.astype(np.bool_), p.FRTB(k.DVS), s.FR)

        s._update_kiosk()

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        k = self.kiosk
        s = self.states
        FR = self.params.FRTB(k.DVS)
        FL = self.params.FLTB(k.DVS)
        FS = self.params.FSTB(k.DVS)
        FO = self.params.FOTB(k.DVS)

        self._THRESHOLD_N_FLAG = np.where(inds, 0.0, self._THRESHOLD_N_FLAG).detach()
        self._THRESHOLD_N = np.where(inds, 0.0, self._THRESHOLD_N).detach()

        s.FR = np.where(inds, FR, s.FR).detach()
        s.FL = np.where(inds, FL, s.FL).detach()
        s.FS = np.where(inds, FS, s.FS).detach()
        s.FO = np.where(inds, FO, s.FO).detach()

        self.states._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.FO
        else:
            output_vars = np.empty(shape=(self.num_models, len(va)))
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[i, :] = getattr(self.states, v)
            return output_vars

    def get_extra_states(self) -> dict[str, np.ndarray]:
        """
        Get extra states
        """
        return {"_THRESHOLD_N_FLAG", self._THRESHOLD_N_FLAG, "_THRESHOLD_N", self._THRESHOLD_N}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
