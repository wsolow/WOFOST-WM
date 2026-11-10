"""Convert env configs to the multi-forecasting-model format.

    python scripts/migrate_forecast_configs.py [root ...] [--dry-run] [--no-backup]

Every yaml under each root (default ``_experiments`` and ``_exp_config``) that still
has ``EnvConfig.forecast_model_obs`` is converted:

* ``EnvConfig.forecast_model_obs`` / ``forecast_model_len`` are removed.
* If the forecast model was observed, the single ``FConfig`` becomes
  ``FConfig.forecasting`` with ``obs`` and ``len``.
* If it was not observed (``None``), ``FConfig`` becomes ``{}``.

Saved training runs (``configs/env_config.yaml``) also have their sibling
``forecast_model.yaml`` updated: ``FParams`` is nested under ``forecasting``, or
emptied when the model was not observed.

Originals are kept as ``*.yaml.bak`` unless ``--no-backup`` is given. Files without
``forecast_model_obs`` are treated as already converted and skipped.
"""

import argparse
import shutil
from pathlib import Path

import yaml

NAME = "forecasting"


class _FlowListDumper(yaml.SafeDumper):
    """Write lists inline, matching the hand-written and generated env configs."""


_FlowListDumper.add_representer(
    list, lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
)


def _write(path: Path, doc: dict, backup: bool, flow_lists: bool) -> None:
    if backup:
        shutil.copy2(path, path.with_suffix(".yaml.bak"))
    dumper = _FlowListDumper if flow_lists else yaml.SafeDumper
    path.write_text(yaml.dump(doc, Dumper=dumper, sort_keys=False, default_flow_style=False))


def migrate(path: Path, dry_run: bool, backup: bool) -> str | None:
    """Convert one env config; return a status line, or None if it is not an env config."""
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, dict) or not isinstance(doc.get("EnvConfig"), dict):
        return None
    if "forecast_model_obs" not in doc["EnvConfig"]:
        return "skip (already converted)"

    obs = doc["EnvConfig"].pop("forecast_model_obs")
    length = doc["EnvConfig"].pop("forecast_model_len", None)
    observed = obs not in (None, "None")
    doc["FConfig"] = {NAME: {**doc["FConfig"], "obs": obs, "len": length}} if observed else {}

    is_run = path.name == "env_config.yaml" and path.parent.name == "configs"
    fc_path = path.parent / "forecast_model.yaml"
    if not dry_run:
        _write(path, doc, backup, flow_lists=not is_run)
        if is_run and fc_path.exists():
            fparams = yaml.safe_load(fc_path.read_text()).get("FParams", {})
            _write(fc_path, {"FParams": {NAME: fparams} if observed else {}}, backup, flow_lists=False)
    return f"obs={obs} -> FConfig: {list(doc['FConfig'])}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="*", default=["_experiments", "_exp_config"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    for root in args.roots:
        for path in sorted(Path(root).rglob("*.yaml")):
            if path.parent.name == "configs" and path.name != "env_config.yaml":
                continue  # model / forecast / rl configs of a saved run
            status = migrate(path, args.dry_run, backup=not args.no_backup)
            if status is not None:
                print(f"{path}: {status}")


if __name__ == "__main__":
    main()
