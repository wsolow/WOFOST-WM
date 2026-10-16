"""GUI for writing a daily experiment config tree.

Edit the paths below, then run:

    python -m rl.create_experiment_cfgs

WConfig fields are filled from ``_config/_env_config/wofost.yaml``. Every other
field that is identical across ``_config/_env_config/reference`` is editable too.
Nitrogen, phenology, and water each keep the FConfig from that reference tree,
and the five observation variants keep their own ``future_weather`` and
``forecast_model_obs`` values.
"""

import copy
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_CONFIG = REPO_ROOT / "_config" / "_env_config" / "wofost.yaml"
REFERENCE_ROOT = REPO_ROOT / "_config" / "_env_config" / "reference"
OUTPUT_ROOT = REPO_ROOT / "_exp_config"

SECTION_ORDER = ("MConfig", "FConfig", "WConfig", "EnvConfig")
VARIANT_FIELDS = ("EnvConfig.future_weather", "EnvConfig.forecast_model_obs")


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
    """Map (stress, filename stem) to the parsed reference config."""
    configs = {}
    for path in sorted(root.glob("*/*.yaml")):
        configs[(path.parent.name, path.stem)] = _load_yaml(path)
    if not configs:
        raise FileNotFoundError(f"No stress/variant yaml files under {root}")
    return configs


def constant_fields(configs: dict[tuple[str, str], dict]) -> list[tuple[str, object]]:
    """Fields with one value in every reference config, excluding WConfig and variants."""
    flats = [_flatten(doc) for doc in configs.values()]
    keys = sorted(set.intersection(*(set(flat) for flat in flats)))
    shared = []
    for key in keys:
        if key.startswith("WConfig.") or key in VARIANT_FIELDS:
            continue
        values = [flat[key] for flat in flats]
        if all(value == values[0] for value in values):
            shared.append((key, copy.deepcopy(values[0])))
    return shared


def format_value(value) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def parse_value(text: str, template):
    text = text.strip()
    if isinstance(template, list):
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if template and _is_number(template[0]):
            return [_parse_number(part) for part in parts]
        return parts
    if _is_number(template):
        return _parse_number(text)
    return text


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_number(text: str):
    if any(token in text.lower() for token in (".", "e")):
        return float(text)
    return int(text)


def apply_overrides(template: dict, overrides: dict[str, object]) -> dict:
    doc = copy.deepcopy(template)
    for dotted, value in overrides.items():
        section, key = dotted.split(".", 1)
        doc[section][key] = value
    ordered = {section: doc[section] for section in SECTION_ORDER if section in doc}
    for section, values in doc.items():
        ordered.setdefault(section, values)
    return ordered


def write_experiment_configs(
    parent: Path, overrides: dict[str, object], reference_root: Path = REFERENCE_ROOT
) -> list[Path]:
    """Write one yaml per reference stress/variant, with GUI overrides applied."""
    written = []
    for (stress, stem), template in load_reference_configs(reference_root).items():
        destination = parent / stress / f"{stem}.yaml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        document = apply_overrides(template, overrides)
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

        self._add_section("WConfig", "Defaults from _config/_env_config/wofost.yaml.")
        for key in self.wconfig_defaults:
            self._add_field(f"WConfig.{key}", self.wconfig_defaults[key])

        self._add_section(
            "Shared settings",
            "Nitrogen, phenology, and water forecast blocks are copied from those files.",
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
        ttk.Label(footer, text="Parent directory name").pack(anchor="w")
        self.parent_name = tk.StringVar(value="new_experiment")
        ttk.Entry(footer, textvariable=self.parent_name, width=88).pack(fill="x", pady=(0, 8))
        ttk.Label(footer, text=f"Configs are written to {OUTPUT_ROOT}/<name>/").pack(anchor="w")
        ttk.Button(footer, text="create experiment configs", command=self._create).pack(anchor="w", pady=8)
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
        name = self.parent_name.get().strip()
        if not name or Path(name).name != name or name in {".", ".."}:
            self.status.set("Enter a single directory name, without slashes.")
            return
        parent = OUTPUT_ROOT / name
        try:
            written = write_experiment_configs(parent, self.collect_overrides())
        except Exception as exc:
            self.status.set(f"Failed: {exc}")
            return
        self.status.set(f"Wrote {len(written)} configs to {parent}")


def main():
    app = ExperimentConfigApp()
    app.mainloop()


if __name__ == "__main__":
    main()
