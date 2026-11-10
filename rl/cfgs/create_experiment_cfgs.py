"""GUI for writing a daily experiment config tree.

Edit the paths below, then run:

    python -m rl.cfgs.create_experiment_cfgs

WConfig fields are filled from ``_config/_env_config/wofost.yaml``. Every other
field that is identical across ``_config/_env_config/reference`` is editable too.
Nitrogen, phenology, and water each keep the FConfig from that reference tree
(including each forecasting model's ``obs`` and ``len``), and the five observation
variants keep their own ``future_weather`` values.
"""

import copy
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import yaml

from rl.cfgs.cfg_util import (
    CROP_FILES,
    DEFAULT_CROP_DIR,
    DEFAULT_ENV_CONFIG,
    OUTPUT_ROOT,
    REFERENCE_ROOT,
    REPO_ROOT,
    format_value,
    parse_value,
)

SECTION_ORDER = ("MConfig", "FConfig", "WConfig", "EnvConfig")
VARIANT_FIELDS = (
    "EnvConfig.future_weather",
    "EnvConfig.normalize_obs",
    "EnvConfig.device",
)
# Set from the crop-directory field, not from the shared reference values.
# FConfig entries are dicts per forecasting model, so they never appear as shared fields.
CROP_PATH_FIELDS = ("MConfig.config_fpath",)


def _represent_bool(dumper, data):
    return dumper.represent_scalar("tag:yaml.org,2002:bool", "True" if data else "False")


def _represent_list(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


def _represent_dict(dumper, data):
    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=False)


yaml.SafeDumper.add_representer(bool, _represent_bool)
yaml.SafeDumper.add_representer(list, _represent_list)
yaml.SafeDumper.add_representer(dict, _represent_dict)


def _load_yaml(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def _flatten(doc: dict) -> dict[str, object]:
    flat = {}
    for section, values in doc.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            flat[f"{section}.{key}"] = value
    return flat


def load_reference_configs(root: Path) -> dict[tuple[str, str], dict]:
    """Map (stfm, filename stem) to the parsed reference config."""
    configs = {}
    for path in sorted(root.glob("*/*.yaml")):
        configs[(path.parent.name, path.stem)] = _load_yaml(path)
    if not configs:
        raise FileNotFoundError(f"No stfm/variant yaml files under {root}")
    return configs


def constant_fields(configs: dict[tuple[str, str], dict]) -> list[tuple[str, object]]:
    """Fields with one value in every reference config, excluding WConfig and variants."""
    flats = [_flatten(doc) for doc in configs.values()]
    keys = sorted(set.intersection(*(set(flat) for flat in flats)))
    shared = []
    for key in keys:
        if key.startswith("WConfig.") or key in VARIANT_FIELDS or key in CROP_PATH_FIELDS:
            continue
        values = [flat[key] for flat in flats]
        if all(value == values[0] for value in values):
            shared.append((key, copy.deepcopy(values[0])))
    return shared


def apply_overrides(template: dict, overrides: dict[str, object]) -> dict:
    doc = copy.deepcopy(template)
    for dotted, value in overrides.items():
        *parents, key = dotted.split(".")
        target = doc
        for part in parents:
            target = target[part]
        target[key] = value
    ordered = {section: doc[section] for section in SECTION_ORDER if section in doc}
    for section, values in doc.items():
        ordered.setdefault(section, values)
    return ordered


def crop_config_paths(crop_dir: str, template: dict) -> dict[str, str]:
    """Point MConfig at wheat.yaml and each FConfig model at its param file in ``crop_dir``."""
    directory = crop_dir.strip().rstrip("/")
    paths = {"MConfig.config_fpath": f"{directory}/wheat.yaml"}
    for name, fcfg in (template.get("FConfig") or {}).items():
        paths[f"FConfig.{name}.config_fpath"] = f"{directory}/{Path(str(fcfg['config_fpath'])).name}"
    return paths


def write_experiment_configs(
    parent: Path,
    overrides: dict[str, object],
    crop_dir: str,
    reference_root: Path = REFERENCE_ROOT,
) -> list[Path]:
    """Write one yaml per reference STFM/variant, with GUI overrides applied."""
    written = []
    for (stfm, stem), template in load_reference_configs(reference_root).items():
        destination = parent / stfm / f"{stem}.yaml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        document = apply_overrides(template, {**overrides, **crop_config_paths(crop_dir, template)})
        with destination.open("w") as handle:
            yaml.safe_dump(document, handle, sort_keys=False, default_flow_style=False)
        written.append(destination)
    return written


class ExperimentConfigApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Create experiment configs")
        self.reference = load_reference_configs(REFERENCE_ROOT)
        self.wconfig_defaults = _load_yaml(DEFAULT_ENV_CONFIG)["WConfig"]
        self.shared_defaults = constant_fields(self.reference)
        self.fields: dict[str, tuple[tk.Variable, object]] = {}

        self._build_form()
        self._build_footer()
        self.update_idletasks()
        self.geometry(f"{self.winfo_reqwidth()}x{self.winfo_reqheight()}")

    def _build_form(self):
        self.form = ttk.Frame(self, padding=12)
        self.form.pack(fill="both", expand=True)

        self._add_section(
            "Crop config",
            "Directory containing wheat.yaml, wheat_nitrogen.yaml, wheat_phenology.yaml, and wheat_waterbalance.yaml.",
        )
        row = ttk.Frame(self.form)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Crop directory", width=36).pack(side="left")
        self.crop_dir = tk.StringVar(value=DEFAULT_CROP_DIR)
        ttk.Entry(row, textvariable=self.crop_dir, width=88).pack(side="left", fill="x", expand=True)

        self._add_section("WConfig", "Controls weather data configuration.")
        for key in self.wconfig_defaults:
            self._add_field(f"WConfig.{key}", self.wconfig_defaults[key])

        self._add_section(
            "Environment Config",
            "Controls Environment and Model Parameters",
        )
        for key, value in self.shared_defaults:
            self._add_field(key, value)

    def _add_section(self, title: str, note: str):
        ttk.Label(self.form, text=title, font=("", 12, "bold")).pack(anchor="w", pady=(12, 0))
        ttk.Label(self.form, text=note).pack(anchor="w", pady=(0, 6))

    def _add_field(self, key: str, value):
        row = ttk.Frame(self.form)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=key, width=36).pack(side="left")
        if isinstance(value, bool):
            variable = tk.BooleanVar(value=value)
            ttk.Checkbutton(row, variable=variable).pack(side="left", anchor="w")
        else:
            variable = tk.StringVar(value=format_value(value))
            ttk.Entry(row, textvariable=variable, width=88).pack(side="left", fill="x", expand=True)
        self.fields[key] = (variable, value)

    def _build_footer(self):
        footer = ttk.Frame(self, padding=12)
        footer.pack(fill="x")
        ttk.Label(footer, text="Parent directory").pack(anchor="w")
        self.parent_name = tk.StringVar(value="new_experiment")
        ttk.Entry(footer, textvariable=self.parent_name, width=88).pack(fill="x", pady=(0, 8))
        ttk.Label(footer, text=f"Configs are written to {OUTPUT_ROOT}/<name>/").pack(anchor="w")
        ttk.Button(footer, text="Create experiment configs", command=self._create).pack(anchor="w", pady=8)
        self.status = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.status).pack(anchor="w")

    def collect_overrides(self) -> dict[str, object]:
        overrides = {}
        for key, (variable, template) in self.fields.items():
            if isinstance(variable, tk.BooleanVar):
                overrides[key] = bool(variable.get())
            else:
                overrides[key] = parse_value(variable.get(), template)
        return overrides

    def _create(self):
        name = self.parent_name.get().strip().strip("/")
        path = Path(name)
        if not name or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            self.status.set("Enter a directory path such as experiment/test.")
            return
        parent = OUTPUT_ROOT / path
        crop_dir = self.crop_dir.get().strip().rstrip("/")
        crop_path = Path(crop_dir)
        if not crop_dir or any(part in {"", ".", ".."} for part in crop_path.parts):
            self.status.set("Enter a crop config directory such as _config/_crop_config.")
            return
        resolved_crop = crop_path if crop_path.is_absolute() else REPO_ROOT / crop_path
        missing = [name for name in CROP_FILES if not (resolved_crop / name).is_file()]
        if missing:
            self.status.set(f"Missing {', '.join(missing)} in {resolved_crop}")
            return
        try:
            parent.mkdir(parents=True, exist_ok=True)
            written = write_experiment_configs(parent, self.collect_overrides(), crop_dir)
        except Exception as exc:
            self.status.set(f"Failed: {exc}")
            return
        self.status.set(f"Wrote {len(written)} configs to {parent}")


def main():
    app = ExperimentConfigApp()
    app.mainloop()


if __name__ == "__main__":
    main()
