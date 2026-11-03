import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from wf_engine.inputs.input_providers import WeatherDataProvider

_BASELINE_CACHE_VERSION = 1
_BASELINE_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "baseline_yield"


def _canonicalize(value):
    """Canonicalize a value for consistent hashing and caching."""
    if torch.is_tensor(value):
        return {
            "type": "torch.Tensor",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.detach().cpu().tolist(),
        }
    if isinstance(value, np.ndarray):
        return {
            "type": "numpy.ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": value.tolist(),
        }
    if isinstance(value, dict):
        return {str(key): _canonicalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if all(hasattr(value, name) for name in ("x_list", "y_list", "slopes")):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "x_list": _canonicalize(value.x_list),
            "y_list": _canonicalize(value.y_list),
            "slopes": _canonicalize(value.slopes),
        }
    if hasattr(value, "__dict__"):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "attributes": _canonicalize(vars(value)),
        }
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}", "value": repr(value)}


def _model_cache_metadata(model):
    """Return the metadata of the WF Engine models."""
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameters": {
            str(key): _canonicalize(value)
            for key, value in sorted(model.get_params().items(), key=lambda item: str(item[0]))
        },
        "submodels": [_model_cache_metadata(submodel) for submodel in model.get_sub_models()],
    }


def _metadata_hash(metadata: dict) -> str:
    """Hast metadata with SHA256."""
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _baseline_cache_location(latitude: float, longitude: float) -> Path:
    """Return baseline location."""
    return _BASELINE_CACHE_DIR / f"lat_{latitude:.6f}_lon_{longitude:.6f}"


def _save_baseline_cache(
    metadata: dict, wso: torch.Tensor, wso_diff: torch.Tensor, latitude: float, longitude: float
) -> None:
    """Save the baseline cache to disk."""
    cache_dir = _baseline_cache_location(latitude, longitude)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{_metadata_hash(metadata)}.pt"
    payload = {
        "metadata": metadata,
        "WSO": wso.detach().cpu(),
        "WSODIFF": wso_diff.detach().cpu(),
    }
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".baseline-", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _assign_baseline(
    wso: torch.Tensor,
    wso_diff: torch.Tensor,
    inputdataprovider: WeatherDataProvider,
    device: torch.device | str,
) -> None:
    """Store the values in the input data provider on loading."""
    expected_shape = tuple(inputdataprovider.store.batch_size)
    if tuple(wso.shape) != expected_shape or tuple(wso_diff.shape) != expected_shape:
        raise ValueError(
            f"Baseline tensor shape mismatch: expected {expected_shape}, "
            f"got WSO={tuple(wso.shape)}, WSODIFF={tuple(wso_diff.shape)}"
        )
    inputdataprovider.store["WSO"] = wso.to(device)
    inputdataprovider.store["WSODIFF"] = wso_diff.to(device)


def _load_baseline_cache(
    metadata: dict,
    inputdataprovider: WeatherDataProvider,
    latitude: float,
    longitude: float,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load data from cache. Returns (WSO, WSODIFF) if found, otherwise None."""
    cache_dir = _baseline_cache_location(latitude, longitude)
    if not cache_dir.is_dir():
        return None
    expected_hash = _metadata_hash(metadata)
    candidates = sorted(cache_dir.glob("*.pt"), key=lambda path: path.name != f"{expected_hash}.pt")
    for path in candidates:
        try:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                payload = torch.load(path, map_location="cpu")
            if payload.get("metadata") != metadata:
                continue
            wso = payload["WSO"]
            wso_diff = payload["WSODIFF"]
            _assign_baseline(wso, wso_diff, inputdataprovider, device)
            return wso, wso_diff
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return None
