"""STFM parameter optimization with active sampling for WofostGym."""

from wf_stfm_optim.config import STFMConfig, load_config
from wf_stfm_optim.data import STFMDataset, Trajectories
from wf_stfm_optim.env import STFMEnv
from wf_stfm_optim.optimizers import build_optimizer
from wf_stfm_optim.params import ParamSpace
from wf_stfm_optim.pipeline import STFMLoop
from wf_stfm_optim.samplers import build_sampler
from wf_stfm_optim.simulator import ParticleSTFM, STFMSimulator

# Forecasting model class -> STFM name used for crop config files and bounds
STFM_NAMES = {
    "Forecast_NPK_Soil_TensorBatch": "nitro",
    "Forecast_WaterbalanceFD_TensorBatch": "water",
    "Forecast_Phenology_TensorBatch": "pheno",
}

__all__ = [
    "STFM_NAMES",
    "ParamSpace",
    "ParticleSTFM",
    "STFMConfig",
    "STFMDataset",
    "STFMEnv",
    "STFMLoop",
    "STFMSimulator",
    "Trajectories",
    "build_optimizer",
    "build_sampler",
    "load_config",
]
