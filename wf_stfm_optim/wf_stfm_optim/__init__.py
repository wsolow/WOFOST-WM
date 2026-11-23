"""STFM parameter optimization with active sampling for WofostGym."""

from wf_stfm_optim.data import StfmDataset, Trajectories
from wf_stfm_optim.env import StfmEnv
from wf_stfm_optim.env.stfm_simulator import ParticleStfm, StfmSimulator
from wf_stfm_optim.optim import build_optimizer
from wf_stfm_optim.optim.params import ParamSpace
from wf_stfm_optim.samplers import build_sampler
from wf_stfm_optim.stfm_pipeline import StfmLoop
from wf_stfm_optim.util import StfmConfig, load_config

# Forecasting model class -> STFM name used for crop config files and bounds
STFM_NAMES = {
    "Forecast_NPK_Soil_TensorBatch": "nitro",
    "Forecast_WaterbalanceFD_TensorBatch": "water",
    "Forecast_Phenology_TensorBatch": "pheno",
}

__all__ = [
    "STFM_NAMES",
    "ParamSpace",
    "ParticleStfm",
    "StfmConfig",
    "StfmDataset",
    "StfmEnv",
    "StfmLoop",
    "StfmSimulator",
    "Trajectories",
    "build_optimizer",
    "build_sampler",
    "load_config",
]
