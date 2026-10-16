"""GUI for writing wheat crop parameters and the matching forecast files.

    python -m rl.cfgs.create_crop_cfgs

Scalar parameters come from ``_config/_crop_config/wheat.yaml``. List parameters
stay as they are in the original files. Nitrogen, phenology, and water-balance
files keep their own values until you change the matching scalar here.
"""

import math
import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import yaml

from rl.cfgs.cfg_util import CROP_DIR, CROP_FILES, DEFAULT_CROP_DIR, REPO_ROOT, format_value, is_number, parse_value

_KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:")
_COLUMNS = 6
WHEAT_FILE = Path(DEFAULT_CROP_DIR) / CROP_FILES[0]
FORECAST_FILES = CROP_FILES[0:]


def _load_params(path: Path, section: str) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)[section]


def scalar_sections(path: Path) -> list[tuple[str, list[str]]]:
    """Return (section title, scalar keys) in file order."""
    params = _load_params(path, "MParams")
    sections: list[tuple[str, list[str]]] = []
    title = "Parameters"
    keys: list[str] = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if keys:
                sections.append((title, keys))
                keys = []
            title = stripped.lstrip("#").strip() or title
            continue
        match = _KEY_LINE.match(line)
        if match is None:
            continue
        key = match.group(2)
        value = params.get(key)
        if value is not None and not isinstance(value, list):
            keys.append(key)
    if keys:
        sections.append((title, keys))
    return sections


def _equal(left, right) -> bool:
    if is_number(left) and is_number(right):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-9)
    return left == right


def _replace_scalars(text: str, updates: dict[str, str]) -> str:
    lines = []
    for line in text.splitlines():
        match = _KEY_LINE.match(line)
        if match is None or match.group(2) not in updates:
            lines.append(line)
            continue
        indent, key = match.group(1), match.group(2)
        if line.split(":", 1)[1].strip().startswith("["):
            lines.append(line)
            continue
        lines.append(f"{indent}{key}: {updates[key]}")
    ending = "\n" if text.endswith("\n") else ""
    return "\n".join(lines) + ending


def write_crop_configs(directory: Path, raw_values: dict[str, str]) -> list[Path]:
    """Write wheat.yaml and the three forecast files under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    wheat_text = WHEAT_FILE.read_text()
    wheat_params = _load_params(WHEAT_FILE, "MParams")
    changed = {}
    for key, text in raw_values.items():
        parsed = parse_value(text, wheat_params[key])
        if not _equal(parsed, wheat_params[key]):
            changed[key] = text.strip()

    written = []
    wheat_destination = directory / "wheat.yaml"
    wheat_destination.write_text(_replace_scalars(wheat_text, changed))
    written.append(wheat_destination)

    for name in FORECAST_FILES[1:]:
        source = CROP_DIR / name
        forecast_params = _load_params(source, "FParams")
        updates = {
            key: value
            for key, value in changed.items()
            if key in forecast_params and not isinstance(forecast_params[key], list)
        }
        destination = directory / name
        destination.write_text(_replace_scalars(source.read_text(), updates))
        written.append(destination)
    return written


class CropConfigApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Create crop configs")
        self.params = _load_params(WHEAT_FILE, "MParams")
        self.sections = scalar_sections(WHEAT_FILE)
        self.fields: dict[str, tuple[tk.StringVar, object]] = {}
        self._build_form()
        self._build_footer()
        self.update_idletasks()
        self.geometry(f"{self.winfo_reqwidth()}x{self.winfo_reqheight()}")

    def _build_form(self):
        self.form = ttk.Frame(self, padding=12)
        self.form.pack(fill="both", expand=True)
        row = 0
        for title, keys in self.sections:
            ttk.Label(self.form, text=title, font=("", 11, "bold")).grid(
                row=row, column=0, columnspan=_COLUMNS * 2, sticky="w", pady=(6, 0)
            )
            row += 1
            for index, key in enumerate(keys):
                grid_row = row + index // _COLUMNS
                grid_col = (index % _COLUMNS) * 2
                self._add_field(key, self.params[key], grid_row, grid_col)
            row += (len(keys) + _COLUMNS - 1) // _COLUMNS

    def _add_field(self, key: str, value, row: int, column: int):
        ttk.Label(self.form, text=key, width=16).grid(row=row, column=column, sticky="w", padx=(0, 4))
        variable = tk.StringVar(value=format_value(value))
        ttk.Entry(self.form, textvariable=variable, width=12).grid(
            row=row, column=column + 1, sticky="ew", padx=(0, 10)
        )
        self.fields[key] = (variable, value)

    def _build_footer(self):
        footer = ttk.Frame(self, padding=12)
        footer.pack(fill="x")
        ttk.Label(footer, text="Directory").pack(anchor="w")
        self.directory = tk.StringVar(value="_config/_crop_config")
        ttk.Entry(footer, textvariable=self.directory, width=88).pack(fill="x", pady=(0, 8))
        ttk.Label(
            footer,
            text="Creates wheat.yaml, wheat_nitrogen.yaml, wheat_phenology.yaml, and wheat_waterbalance.yaml.",
        ).pack(anchor="w")
        ttk.Button(footer, text="Create", command=self._create).pack(anchor="w", pady=8)
        self.status = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.status).pack(anchor="w")

    def _create(self):
        name = self.directory.get().strip().strip("/")
        path = Path(name)
        if not name or any(part in {"", ".", ".."} for part in path.parts):
            self.status.set("Enter a directory path.")
            return
        directory = path if path.is_absolute() else REPO_ROOT / path
        raw_values = {key: variable.get() for key, (variable, _) in self.fields.items()}
        try:
            written = write_crop_configs(directory, raw_values)
        except Exception as exc:
            self.status.set(f"Failed: {exc}")
            return
        self.status.set(f"Wrote {len(written)} files to {directory}")


def main():
    app = CropConfigApp()
    app.mainloop()


if __name__ == "__main__":
    main()
