"""SimulationObjects implementing |CO2| Assimilation for use with PCSE.

Written by: Will Solow, 2025
"""

from datetime import date

import numpy as np
from wf_engine.inputs.input_providers import DFTensorWeatherDataContainer
from wf_engine.inputs.weather_util import astro_np
from wf_engine.models.base_model import BatchTensorModel
from wf_engine.models.states_rates import (
    NDArray,
    NpBatchAfgenTrait,
    ParamTemplate,
    StatesTemplate,
    VariableKiosk,
)
from wf_engine.util import EPS, np_appendleft


def totass(
    DAYL: np.ndarray,
    AMAX: np.ndarray,
    EFF: np.ndarray,
    LAI: np.ndarray,
    KDIF: np.ndarray,
    AVRAD: np.ndarray,
    DIFPP: np.ndarray,
    DSINBE: np.ndarray,
    SINLD: np.ndarray,
    COSLD: np.ndarray,
    XGAUSS: np.ndarray,
    WGAUSS: np.ndarray,
    SCV: np.ndarray,
) -> np.ndarray:
    """This routine calculates the daily total gross CO2 assimilation by
    performing a Gaussian integration over time. At three different times of
    the day, irradiance is computed and used to calculate the instantaneous
    canopy assimilation, whereafter integration takes place. More information
    on this routine is given by Spitters et al. (1988).

    FORMAL PARAMETERS:  (I=input,O=output,C=control,IN=init,T=time)
    name   type meaning                                    units  class
    ----   ---- -------                                    -----  -----
    DAYL    R4  Astronomical daylength (base = 0 degrees)     h      I
    AMAX    R4  Assimilation rate at light saturation      kg CO2/   I
                                                          ha leaf/h
    EFF     R4  Initial light use efficiency              kg CO2/J/  I
                                                          ha/h m2 s
    LAI     R4  Leaf area index                             ha/ha    I
    KDIF    R4  Extinction coefficient for diffuse light             I
    AVRAD   R4  Daily shortwave radiation                  J m-2 d-1 I
    DIFPP   R4  Diffuse irradiation perpendicular to direction of
                light                                      J m-2 s-1 I
    DSINBE  R4  Daily total of effective solar height         s      I
    SINLD   R4  Seasonal offset of sine of solar height       -      I
    COSLD   R4  Amplitude of sine of solar height             -      I
    DTGA    R4  Daily total gross assimilation           kg CO2/ha/d O

    Authors: Daniel van Kraalingen
    Date   : April 1991

    Python version:
    Authors: Allard de Wit
    Date   : September 2011
    Modified by: Will Solow
    To support PyTorch Tensors, 2025
    """

    DTGA = np.zeros((LAI.shape[0],))
    HOUR = 12.0 + 0.5 * DAYL * XGAUSS
    SINB = np.clip(
        SINLD + COSLD * np.cos(2.0 * np.pi * (HOUR + 12.0) / 24.0),
        min=0.0,
    )
    PAR = 0.5 * AVRAD * SINB * (1.0 + 0.4 * SINB) / DSINBE.clip(min=EPS)
    PARDIF = np.minimum(PAR, SINB * DIFPP)
    PARDIR = PAR - PARDIF
    FGROS = assim(AMAX, EFF, LAI, KDIF, SINB, PARDIR, PARDIF, XGAUSS, WGAUSS, SCV)
    DTGA = DTGA + np.sum(FGROS * WGAUSS, axis=0)

    DTGA = DTGA * DAYL * ((AMAX > 0.0) & (LAI > 0.0) & (DAYL > 0.0))

    return DTGA


def assim(
    AMAX: np.ndarray,
    EFF: np.ndarray,
    LAI: np.ndarray,
    KDIF: np.ndarray,
    SINB: np.ndarray,
    PARDIR: np.ndarray,
    PARDIF: np.ndarray,
    XGAUSS: np.ndarray,
    WGAUSS: np.ndarray,
    SCV: np.ndarray,
) -> np.ndarray:
    """This routine calculates the gross CO2 assimilation rate of
    the whole crop, FGROS, by performing a Gaussian integration
    over depth in the crop canopy. At three different depths in
    the canopy, i.e. for different values of LAI, the
    assimilation rate is computed for given fluxes of photosynthe-
    tically active radiation, whereafter integration over depth
    takes place. More information on this routine is given by
    Spitters et al. (1988). The input variables SINB, PARDIR
    and PARDIF are calculated in routine TOTASS.

    Subroutines and functions called: none.
    Called by routine TOTASS.

    Author: D.W.G. van Kraalingen, 1986

    Python version:
    Allard de Wit, 2011
    Modified by: Will Solow
    To support PyTorch Tensors, 2025
    """

    REFH = (1.0 - np.sqrt(1.0 - SCV)) / (1.0 + np.sqrt(1.0 - SCV))
    REFS = REFH * 2.0 / (1.0 + 1.6 * SINB)
    KDIRBL = (0.5 / SINB.clip(min=EPS)) * KDIF / (0.8 * np.sqrt(1.0 - SCV))
    KDIRT = KDIRBL * np.sqrt(1.0 - SCV)

    LAIC = np.repeat((LAI * XGAUSS)[np.newaxis, :], 3, axis=0)

    PARDIF = PARDIF[:, np.newaxis]
    KDIF = KDIF[:, np.newaxis]
    REFS = REFS[:, np.newaxis]
    KDIRT = KDIRT[:, np.newaxis]

    VISDF = (1.0 - REFS) * PARDIF * KDIF.transpose(1, 0) * np.exp(-KDIF.transpose(1, 0) * LAIC)
    VIST = (1.0 - REFS) * PARDIR[:, np.newaxis] * KDIRT * np.exp(-KDIRT * LAIC)
    VISD = (1.0 - SCV) * PARDIR[:, np.newaxis] * KDIRBL[:, np.newaxis] * np.exp(-KDIRBL[:, np.newaxis] * LAIC)
    VISSHD = VISDF + VIST - VISD

    FGRSH = AMAX * (1.0 - np.exp(-VISSHD * EFF / np.clip(AMAX, min=2.0)))
    VISPP = ((1.0 - SCV) * PARDIR / SINB.clip(min=EPS))[:, np.newaxis]

    FGRSUN = np.where(
        VISPP <= 0.0,
        AMAX * (1.0 - np.exp(-VISSHD * EFF / np.clip(AMAX, min=2.0))),
        AMAX
        * (1.0 - (AMAX - FGRSH) * (1.0 - np.exp(-VISPP * EFF / np.clip(AMAX, min=2.0))) / (EFF * VISPP).clip(min=EPS)),
    )

    FSLLA = np.exp(-KDIRBL[:, np.newaxis] * LAIC)
    FGL = FSLLA * FGRSUN + (1.0 - FSLLA) * FGRSH
    FGROS = np.sum(FGL * WGAUSS, axis=1) * LAI

    return FGROS


class WOFOST_Assimilation_NpBatch(BatchTensorModel):
    """Class implementing a WOFOST/SUCROS style assimilation routine including
    effect of changes in atmospheric CO2 concentration.
    """

    _TMNSAV = NDArray(-99.0)

    class Parameters(ParamTemplate):
        AMAXTB = NpBatchAfgenTrait()
        EFFTB = NpBatchAfgenTrait()
        KDIFTB = NpBatchAfgenTrait()
        TMPFTB = NpBatchAfgenTrait()
        TMNFTB = NpBatchAfgenTrait()
        CO2AMAXTB = NpBatchAfgenTrait()
        CO2EFFTB = NpBatchAfgenTrait()
        CO2 = NDArray(-99.0)

    class StateVariables(StatesTemplate):
        PGASS = NDArray(-99.0)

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

        self._TMNSAV = np.zeros((self.num_models, 7))

        self.states = self.StateVariables(num_models=self.num_models, kiosk=self.kiosk, publish=["PGASS"], PGASS=0)

        self.XGAUSS = np.asarray([[0.1127017], [0.5000000], [0.8872983]])
        self.WGAUSS = np.asarray([[0.2777778], [0.4444444], [0.2777778]])
        self.SCV = np.asarray([0.2])

    def __call__(self, day: date, drv: DFTensorWeatherDataContainer, _emerging: np.ndarray) -> np.ndarray:
        """Computes the assimilation of CO2 into the crop"""
        p = self.params
        k = self.kiosk

        DVS = k.DVS
        LAI = k.LAI

        # TODO: is this slow?
        self._TMNSAV = np_appendleft(self._TMNSAV, np.where(_emerging, 0.0, drv.TMIN))

        TMINRA = np.sum(self._TMNSAV, axis=1) / self._TMNSAV.shape[1]

        DAYL, DAYLP, SINLD, COSLD, DIFPP, ATMTR, DSINBE, ANGOT = astro_np(day, drv.LAT, drv.IRRAD)

        AMAX = p.AMAXTB(DVS)
        AMAX = AMAX * p.CO2AMAXTB(p.CO2)
        AMAX = AMAX * p.TMPFTB(drv.TEMP)
        KDIF = p.KDIFTB(DVS)
        EFF = p.EFFTB(drv.TEMP) * p.CO2EFFTB(p.CO2)
        DTGA = totass(
            DAYL, AMAX, EFF, LAI, KDIF, drv.IRRAD, DIFPP, DSINBE, SINLD, COSLD, self.XGAUSS, self.WGAUSS, self.SCV
        )
        DTGA = DTGA * p.TMNFTB(TMINRA)

        self.states.PGASS = DTGA * 30.0 / 44.0

        # Only run when not emerging
        self.states.PGASS = (1 - _emerging) * self.states.PGASS

        self.states._update_kiosk()

        return self.states.PGASS

    def reset(self, day: date, inds: np.ndarray = None) -> None:
        """Reset states and rates"""
        inds = np.ones((self.num_models,)) if inds is None else inds

        self._TMNSAV = np.where(inds[:, np.newaxis], np.zeros((1, 7), device=self.device), self._TMNSAV).detach()
        self.states.PGASS = np.where(inds, 0.0, self.states.PGASS).detach()

        self.states._update_kiosk()

    def get_output(self, va: list[str] = None) -> np.ndarray:
        """
        Return the output
        """
        if va is None:
            return self.states.PGASS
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
        return {"_TMNSAV": self._TMNSAV}

    def set_model_specific_params(self, k: str, v: np.ndarray) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
