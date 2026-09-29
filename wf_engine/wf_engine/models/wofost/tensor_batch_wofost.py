"""
wofost.py

Main crop class for handling growth of the crop. Includes the base crop model
and WOFOST8 model for annual crop growth. All written on Tensors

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
    VariableKiosk,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_assimilation import (
    WOFOST_Assimilation_TensorBatch as Assimilation,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_evapotranspiration import (
    EvapotranspirationCO2_TensorBatch as Evapotranspiration,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_leaf_dynamics import (
    WOFOST_Leaf_Dynamics_NPK_TensorBatch as Leaf_Dynamics,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_npk_dynamics import (
    NPK_Crop_Dynamics_TensorBatch as NPK_crop,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_nutrients.tensor_batch_npk_stress import (
    NPK_Stress_TensorBatch as NPK_Stress,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_partitioning import (
    Partitioning_NPK_TensorBatch as Partitioning,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_phenology import (
    WOFOST_Phenology_TensorBatch as WOFOST_Phenology,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_respiration import (
    WOFOST_Maintenance_Respiration_TensorBatch as MaintenanceRespiration,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_root_dynamics import (
    WOFOST_Root_Dynamics_TensorBatch as Root_Dynamics,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_stem_dynamics import (
    WOFOST_Stem_Dynamics_TensorBatch as Stem_Dynamics,
)
from wf_engine.models.wofost.tensor_batch_crop.tensor_batch_storage_organ_dynamics import (
    WOFOST_Storage_Organ_Dynamics_TensorBatch as Storage_Organ_Dynamics,
)
from wf_engine.models.wofost.tensor_batch_soil.tensor_batch_classic_waterbalance import (
    WaterbalanceFD_TensorBatch as WaterbalanceFD,
)
from wf_engine.models.wofost.tensor_batch_soil.tensor_batch_npk_soil import NPK_Soil_TensorBatch as NPK_Soil
from wf_engine.util import EPS


class WOFOST_TensorBatch(BatchTensorModel):
    class Parameters(ParamTemplate):
        CVL = Tensor(-99.0)
        CVO = Tensor(-99.0)
        CVR = Tensor(-99.0)
        CVS = Tensor(-99.0)

    class StateVariables(StatesTemplate):
        TAGP = Tensor(-99.0)
        GASST = Tensor(-99.0)
        MREST = Tensor(-99.0)
        CTRAT = Tensor(-99.0)
        CEVST = Tensor(-99.0)

    class RateVariables(RatesTemplate):
        GASS = Tensor(-99.0)
        PGASS = Tensor(-99.0)
        MRES = Tensor(-99.0)
        ASRC = Tensor(-99.0)
        DMI = Tensor(-99.0)
        ADMI = Tensor(-99.0)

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

        self.pheno = WOFOST_Phenology(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.part = Partitioning(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.assim = Assimilation(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.mres = MaintenanceRespiration(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.evtra = Evapotranspiration(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.ro_dynamics = Root_Dynamics(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.st_dynamics = Stem_Dynamics(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.so_dynamics = Storage_Organ_Dynamics(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.lv_dynamics = Leaf_Dynamics(day, self.kiosk, parvalues, self.device, num_models=self.num_models)

        self.npk_crop_dynamics = NPK_crop(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.npk_stress = NPK_Stress(day, self.kiosk, parvalues, self.device, num_models=self.num_models)

        self.waterbalance = WaterbalanceFD(day, self.kiosk, parvalues, self.device, num_models=self.num_models)
        self.npk_soil = NPK_Soil(day, self.kiosk, parvalues, self.device, num_models=self.num_models)

        TAGP = self.kiosk.TWLV + self.kiosk.TWST + self.kiosk.TWSO

        self.states = self.StateVariables(
            num_models=self.num_models,
            kiosk=self.kiosk,
            publish=[],
            TAGP=TAGP,
            GASST=0.0,
            MREST=0.0,
            CTRAT=0.0,
            CEVST=0.0,
            device=self.device,
        )

        self.rates = self.RateVariables(
            num_models=self.num_models, kiosk=self.kiosk, publish=["ADMI", "DMI"], device=self.device
        )

    def calc_rates(self, day: date, drv: DFTensorWeatherDataContainer) -> None:
        """
        Calculate state rates for integration
        """
        p = self.params
        r = self.rates
        k = self.kiosk
        self.pheno.calc_rates(day, drv)
        _emerging = self.pheno._emerging

        # Only evaluates to non-zero when _emerging is false
        r.PGASS = self.assim(day, drv, _emerging)

        self.evtra(day, drv, _emerging)

        NNI, NPKI, RFNPK = self.npk_stress(day, drv, _emerging)

        reduction = torch.min(RFNPK, k.RFTRA)

        r.GASS = r.PGASS * reduction

        PMRES = self.mres(day, drv, _emerging)
        r.MRES = torch.min(r.GASS, PMRES)

        r.ASRC = r.GASS - r.MRES

        self.part.calc_rates(day, drv, _emerging)

        CVF = 1.0 / (
            (k.FL / p.CVL.clamp(min=EPS) + k.FS / p.CVS.clamp(min=EPS) + k.FO / p.CVO.clamp(min=EPS)) * (1.0 - k.FR)
            + k.FR / p.CVR.clamp(min=EPS)
        ).clamp(min=EPS)
        r.DMI = CVF * r.ASRC

        self.ro_dynamics.calc_rates(day, drv, _emerging)

        r.ADMI = (1.0 - k.FR) * r.DMI

        self.st_dynamics.calc_rates(day, drv, _emerging)
        self.so_dynamics.calc_rates(day, drv, _emerging)

        self.lv_dynamics.calc_rates(day, drv, _emerging)

        self.npk_crop_dynamics.calc_rates(day, drv, _emerging)

        if _emerging.any():
            r.GASS[_emerging] = 0.0
            r.PGASS[_emerging] = 0.0
            r.MRES[_emerging] = 0.0
            r.ASRC[_emerging] = 0.0
            r.DMI[_emerging] = 0.0
            r.ADMI[_emerging] = 0.0

        # runs regardless of _emerging value
        self.waterbalance.calc_rates(day, drv)
        self.npk_soil.calc_rates(day, drv)

        self.rates._update_kiosk()

    def integrate(self, day: date, delt: float = 1.0) -> None:
        """Integrate state rates"""
        r = self.rates
        s = self.states

        self.pheno.integrate(day, delt)
        self.part.integrate(day, delt)
        self.ro_dynamics.integrate(day, delt)

        self.so_dynamics.integrate(day, delt)
        self.st_dynamics.integrate(day, delt)
        self.lv_dynamics.integrate(day, delt)
        self.npk_crop_dynamics.integrate(day, delt)

        s.TAGP = self.kiosk.TWLV + self.kiosk.TWST + self.kiosk.TWSO

        s.GASST = s.GASST + r.GASS
        s.MREST = s.MREST + r.MRES

        s.CTRAT = s.CTRAT + self.kiosk.TRA
        s.CEVST = s.CEVST + self.kiosk.EVS

        self.waterbalance.integrate(day, delt)
        self.npk_soil.integrate(day, delt)

        self.states._update_kiosk()

    def apply_action(self, n: torch.Tensor, p: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> None:
        """Apply fertilization and irrigation actions."""
        self.npk_soil._on_APPLY_NPK(n, p, k)
        self.waterbalance._on_IRRIGATE(w)

    def reset(self, inds: torch.Tensor = None) -> None:
        """Reset the model"""
        inds = torch.ones((self.num_models,), device=self.device).to(torch.bool) if inds is None else inds

        s = self.states
        r = self.rates
        self.pheno.reset(inds=inds)
        self.part.reset(inds=inds)
        self.assim.reset(inds=inds)
        self.mres.reset(inds=inds)
        self.evtra.reset(inds=inds)
        self.ro_dynamics.reset(inds=inds)
        self.st_dynamics.reset(inds=inds)
        self.so_dynamics.reset(inds=inds)
        self.lv_dynamics.reset(inds=inds)

        self.npk_crop_dynamics.reset(inds=inds)
        self.npk_stress.reset(inds=inds)

        self.waterbalance.reset(inds=inds)
        self.npk_soil.reset(inds=inds)

        TAGP = self.kiosk.TWLV + self.kiosk.TWST + self.kiosk.TWSO

        s.TAGP[inds] = TAGP
        s.GASST[inds] = 0.0
        s.MREST[inds] = 0.0
        s.CTRAT[inds] = 0.0
        s.CEVST[inds] = 0.0

        r.GASS[inds] = 0.0
        r.PGASS[inds] = 0.0
        r.MRES[inds] = 0.0
        r.ASRC[inds] = 0.0
        r.DMI[inds] = 0.0
        r.ADMI[inds] = 0.0

        self.states._update_kiosk()
        self.rates._update_kiosk()

    def get_output(self, va: list[str] = None) -> torch.Tensor:
        """
        Return the output
        """
        if va is None or len(va) == 0:
            return self.rates.ADMI.unsqueeze(-1)
        else:
            output_vars = torch.empty(size=(self.num_models, len(va))).to(self.device)
            for i, v in enumerate(va):
                if v in self.states.trait_names():
                    output_vars[:, i] = getattr(self.states, v)
                elif v in self.rates.trait_names():
                    output_vars[:, i] = getattr(self.rates, v)
                elif v in self.kiosk:
                    output_vars[:, i] = getattr(self.kiosk, v)
                else:
                    raise Exception(f"`{v}` not in states, rates or kiosk. Ensure that `{v}` is published.")
            return output_vars

    def get_extra_states(self) -> dict[str, torch.Tensor]:
        """
        Get extra states
        """
        return {}

    def set_model_specific_params(self, k: str, v: torch.Tensor) -> None:
        """
        Set the specific parameters to handle overrides as needed
        Like casting to ints
        """
        setattr(self.params, k, v)
