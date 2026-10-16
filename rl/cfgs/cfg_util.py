"""Shared parsing helpers for the config GUIs."""

import os
from pathlib import Path

CROP_FILES = (
    "wheat.yaml",
    "wheat_nitrogen.yaml",
    "wheat_phenology.yaml",
    "wheat_waterbalance.yaml",
)

REPO_ROOT = Path(os.getcwd())
CROP_DIR = REPO_ROOT / "_config" / "_crop_config"

DEFAULT_ENV_CONFIG = REPO_ROOT / "_config" / "_env_config" / "wofost.yaml"
REFERENCE_ROOT = REPO_ROOT / "_config" / "_env_config" / "reference"
OUTPUT_ROOT = REPO_ROOT / "_exp_config"
DEFAULT_CROP_DIR = "_config/_crop_config"


def format_value(value) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def parse_value(text: str, template):
    """Parse a GUI entry using the type of ``template``."""
    text = text.strip()
    if isinstance(template, list):
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if template and is_number(template[0]):
            return [parse_number(part) for part in parts]
        return parts
    if text == "":
        raise ValueError("empty value")
    if isinstance(template, bool):
        return text.lower() in {"1", "true", "yes"}
    if is_number(template):
        return parse_number(text)
    return text


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_number(text: str):
    if any(token in text.lower() for token in (".", "e")):
        return float(text)
    return int(text)
