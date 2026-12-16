"""Write ``plot/data/<crop>/{value_of_stfm,updating_stfm_params}.txt`` from eval_new_domain JSONs.

Reads the ``rl.eval.eval_new_domain`` summaries under
``_hpc_experiments/<crop>/<vars>/idaho_lag<delay>/default`` (wheat: ``_hpc_experiments/<vars>/...``):

    <domain>_domain_eval.json          RL groups base / forecast / stfm (``--fname <domain>``)
    base/sp_<domain>_domain_eval.json  Standard Practice (``--no-rl --fname sp_<domain>``, all_vars only)

and writes the tab-separated tables read by ``plot.bars_value_of_stfm`` and
``plot.bars_updating_stfm_params``:

* value_of_stfm: training-domain profit (the ``base`` evaluation) of each policy, per delay,
  for All Vars and Reduced Vars. Standard Practice comes from the all_vars SP evaluation.
* updating_stfm_params: Domain 1 = ``--domains[0]``, Domain 2 = ``--domains[1]``; Training =
  ``base``, Testing with Wrong STFM params = ``mparams``, Testing with Correct = ``both``.
  Policies come from ``--updating_vars`` (default reduced_vars, as in the wheat figure).

A value with no evaluation (no run with a checkpoint) is written as ``NA``.

Example:
    python3 -m plot.bars_data_from_eval --crop barley
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DELAYS = (0, 7)
VARS = (("all_vars", "All Vars"), ("reduced_vars", "Reduced Vars"))
POLICIES = (("Base", "base"), ("Forecast", "forecast"), ("STFM Nitro", "stfm"))


def _read(path):
    if not os.path.isfile(path):
        print(f"[warn] missing {path}")
        return {}
    with open(path) as f:
        return json.load(f)


def _profit(summary, variant, evaluation):
    """Mean profit of the group whose folder is ``variant``, or None."""
    for group, rec in summary.items():
        if os.path.basename(os.path.normpath(group)) == variant:
            value = rec[evaluation]["profit"]
            return None if value is None else value
    return None


def _fmt(value):
    return "NA" if value is None else f"{value:.2f}"


def crop_root(exp_root, crop):
    """``<exp_root>/<crop>``; wheat runs sit directly in ``<exp_root>``."""
    path = os.path.join(exp_root, crop)
    return path if os.path.isdir(path) else exp_root


def load(exp_root, crop, vars_name, delay, domain):
    root = crop_root(exp_root, crop)
    folder = os.path.join(root, vars_name, f"idaho_lag{delay}", "default")
    rl = _read(os.path.join(folder, f"{domain}_domain_eval.json"))
    sp = _read(os.path.join(root, "all_vars", f"idaho_lag{delay}", "default", "base", f"sp_{domain}_domain_eval.json"))
    return rl, sp


def value_of_stfm(exp_root, crop, domain, vars_present):
    lines = []
    for delay in DELAYS:
        cols = [(v, label) for v, label in VARS if v in vars_present]
        lines.append(f"\tProfit: Execution Delay {delay}\t")
        lines.append("\t" + "\t".join(label for _, label in cols))
        loaded = {v: load(exp_root, crop, v, delay, domain) for v, _ in cols}
        sp = loaded[cols[0][0]][1]
        sp_value = _profit(sp, "base", "base")
        lines.append("Standard Practice\t" + "\t".join(_fmt(sp_value) for _ in cols))
        for name, variant in POLICIES:
            lines.append(name + "\t" + "\t".join(_fmt(_profit(loaded[v][0], variant, "base")) for v, _ in cols))
        lines.append("\t" * len(cols))
    return "\n".join(lines[:-1]) + "\n"


def updating_stfm_params(exp_root, crop, domains, vars_name):
    evals = ("base", "mparams", "both")
    headers = ("Training", "Testing with Wrong STFM params", "Testing with Correct STFM params")
    domain_row, eval_row = [""], [""]
    for k, _ in enumerate(domains, start=1):
        # 7 columns per domain (value, blank) x 3 + blank, as in plot/data/wheat/updating_stfm_params.txt
        domain_row += [f"Domain {k}"] + [""] * 6
        eval_row += [headers[0], "", headers[1], "", headers[2], "", ""]
    lines = ["\t".join(domain_row), "\t".join(eval_row)]
    for b, delay in enumerate(DELAYS):
        if b:
            lines.append("\t" * (len(domain_row) - 1))
        loaded = [load(exp_root, crop, vars_name, delay, d) for d in domains]
        rows = [("Standard Practice", None)] + list(POLICIES)
        for name, variant in rows:
            cells = [name]
            for rl, sp in loaded:
                for e in evals:
                    if variant is None:
                        value = _profit(sp, "base", "mparams" if e == "both" else e)
                    else:
                        value = _profit(rl, variant, e)
                    cells += [_fmt(value), ""]
                cells += [""]
            lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crop", required=True)
    p.add_argument("--exp_root", default=os.path.join(ROOT, "_hpc_experiments"))
    p.add_argument("--domains", nargs=2, default=("nitro_mod1", "nitro_mod2"), help="Domain 1 and Domain 2 folders.")
    p.add_argument(
        "--updating_vars", default="reduced_vars", help="Observation set of the updating_stfm_params policies."
    )
    p.add_argument("--out_dir", default=None, help="Default: plot/data/<crop>")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(HERE, "data", args.crop)
    os.makedirs(out_dir, exist_ok=True)
    # Observation sets with at least one evaluation for the first domain.
    vars_present = [v for v, _ in VARS if any(load(args.exp_root, args.crop, v, d, args.domains[0])[0] for d in DELAYS)]
    for name, text in (
        ("value_of_stfm.txt", value_of_stfm(args.exp_root, args.crop, args.domains[0], vars_present)),
        ("updating_stfm_params.txt", updating_stfm_params(args.exp_root, args.crop, args.domains, args.updating_vars)),
    ):
        path = os.path.join(out_dir, name)
        with open(path, "w") as f:
            f.write(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
