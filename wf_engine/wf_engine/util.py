"""
util.py

Utility functions for the model_egnine class

Modified by Will Solow, 2024
"""

import datetime
import importlib.util
import os
from inspect import getmembers, isclass

import numpy as np
import torch
import yaml

from wf_engine.models.base_model import Model

EPS = 1e-12
PHENOLOGY_INT = {"Ecodorm": 0, "Budbreak": 1, "Bloom": 2, "Veraison": 3, "Ripe": 4}


def param_loader(config: dict, save_dir: str = None, model_fname: str = None) -> dict:
    """
    Load the configuration of a model from dictionary
    """
    model_num = config["model_parameters"]

    fname = f"{os.getcwd()}/{config['config_fpath']}"
    if config.log_dir is None:
        try:
            model = yaml.safe_load(open(fname))
        except:
            raise Exception(f"Unable to load file: {fname}. Check that file exists")

        try:
            with open(f"{os.getcwd()}/{save_dir}/configs/{model_fname}.yaml", "w") as f:
                yaml.safe_dump(model, f)
        except:
            raise Exception(f"Unable to save file. Check that `{os.getcwd()}/{save_dir}/configs/` exists.")
    else:
        try:
            model = yaml.safe_load(open(config.log_dir))
        except:
            raise Exception(f"Unable to load file: {config.log_dir}. Check that file exists")

    try:
        cv = model["ModelParameters"]["Sets"][model_num]
    except:
        raise Exception(f"Incorrectly specified parameter file {fname}")

    for c in cv.keys():
        cv[c] = cv[c][0]

    return cv


def per_task_param_loader(crop_names: dict, config: dict, params: list) -> torch.Tensor:
    """
    Load the available configurations of a model from dictionary and put them on tensor
    """

    dtype = config.DataConfig.dtype.rsplit("_", 1)[0]
    fname = f"{os.getcwd()}/{config.PConfig.config_fpath}{dtype}.yaml"
    try:
        model = yaml.safe_load(open(fname))
    except:
        raise Exception(f"Unable to load file: {fname}. Check that file exists")
    init_params = []
    for n in crop_names[config.DataConfig.dtype]:
        try:
            cv = model["ModelParameters"]["Sets"][n]
        except:
            raise Exception(
                f"Incorrectly specified parameter file {fname}. Ensure that `{config.DataConfig.dtype}` contains parameter set `{n}`"
            )
        task_params = []
        for c in params:
            if c in cv.keys():
                task_params.append(cv[c][0])
        init_params.append(task_params)

    return torch.tensor(init_params)


def get_models(folder_path: str) -> list[type]:
    """
    Get all the models in the /models/ folder
    """
    constructors = {}

    # Loop through all files in the folder
    for filename in os.listdir(folder_path):
        if filename.endswith(".py"):
            file_path = os.path.join(folder_path, filename)

            # Remove the .py extension
            module_name = filename[:-3]

            spec = importlib.util.spec_from_file_location(module_name, file_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            for name, obj in getmembers(module):
                if isclass(obj) and (issubclass(obj, Model)):
                    constructors[f"{name}"] = obj
        elif os.path.isdir(f"{folder_path}/{filename}"):
            constr = get_models(f"{folder_path}/{filename}")
            constructors = constructors | constr

    return constructors


def int_to_day_of_year(day_number: int) -> datetime.datetime:
    """
    Converts an integer representing the day of the year to a date.
    """
    return datetime.datetime(1900, 1, 1) + datetime.timedelta(days=day_number - 1)


def tensor_appendleft(tensor: torch.Tensor, new_values: torch.Tensor) -> torch.Tensor:
    """
    Insert new_values at the left (index 0), shift tensor right, and drop last elements.
    Supports 1D or 2D tensors.
    """
    # Make sure new_values can broadcast to tensor shape except last dim = 1
    if not isinstance(new_values, torch.Tensor):
        new_values = torch.as_tensor(new_values, device=tensor.device, dtype=tensor.dtype)
    new_values = new_values.unsqueeze(-1) if new_values.ndim == 0 else new_values
    new_values = new_values.unsqueeze(-1) if new_values.dim() == tensor.dim() - 1 else new_values

    # Shift right by slicing all except last element on last dim
    shifted = torch.cat([new_values, tensor[..., :-1]], dim=-1)
    return shifted


def tensor_appendleft(tensor: torch.Tensor, new_values: torch.Tensor) -> torch.Tensor:
    """
    In-place appendleft: write new_values at index 0, shift right, drop last.
    Avoids allocating a full replacement tensor via cat when possible.
    """
    if not isinstance(new_values, torch.Tensor):
        new_values = torch.as_tensor(new_values, device=tensor.device, dtype=tensor.dtype)
    if new_values.dim() == tensor.dim() - 1:
        new_values = new_values.unsqueeze(-1)
    # Overlapping copy: clone the retained slice, then write
    retained = tensor[..., :-1].clone()
    tensor[..., 1:] = retained
    tensor[..., 0] = new_values.squeeze(-1) if new_values.shape[-1] == 1 else new_values[..., 0]
    return tensor


def np_appendleft(arr: np.ndarray, new_values: np.ndarray) -> np.ndarray:
    """
    Insert new_values at the left (index 0), shift tensor right, and drop last elements.
    Supports 1D or 2D tensors.
    """
    # Make sure new_values can broadcast to tensor shape except last dim = 1
    if not isinstance(new_values, np.ndarray):
        new_values = np.asarray(new_values)
    new_values = new_values[:, np.newaxis] if new_values.ndim == 0 else new_values
    new_values = new_values[:, np.newaxis] if new_values.ndim == arr.ndim - 1 else new_values

    # Shift right by slicing all except last element on last dim
    shifted = np.concatenate([new_values, arr[..., :-1]], axis=-1)
    return shifted


def tensor_pop(tensor: torch.Tensor, fill_value=0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Remove and return the last element from tensor along last dimension,
    shift everything left, fill last position with fill_value.
    Returns (shifted_tensor, popped_values).
    Supports 1D or 2D tensors.
    """
    popped = tensor[..., -1].clone()
    shifted = torch.cat([tensor[..., 1:], torch.full_like(tensor[..., -1:], fill_value)], dim=-1)

    return shifted, popped
