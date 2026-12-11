"""Bar plot of eval profit from the ``domain_eval.json`` written by ``rl.eval.eval_new_domain``.

The JSON maps each policy directory (e.g. ``.../default/base``, ``.../default/forecast``,
``.../default/stfm``) to its results under three evaluations:

    base     -> "Default"
    mparams  -> "New Params"
    both     -> "New Params + Oracle STFM"

One group of bars is drawn per evaluation, with one bar per policy directory. Bar
height is the mean across runs; the error bar is +/- 1 std across runs and each
individual run is drawn as a dot.

Example:
    python3 -m plot.bars_domain_eval \
        --json _hpc_experiments/reduced_vars/idaho_lag0/default/nitro_mod5_domain_eval.json
    # -> plot/figures/bars/domain_eval_idaho_lag0_nitro_mod5_profit.png
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVALUATIONS = (
    ("base", "Default"),
    ("mparams", "New Params"),
    ("both", "New Params + Oracle STFM"),
)

# Fixed-order categorical palette (never cycled).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def load(path, metric="profit"):
    """Return [(policy_name, stfm_label, {evaluation: np.array of per-run values})]."""
    with open(path) as f:
        data = json.load(f)
    policies = []
    for key, record in data.items():
        per_eval = {}
        for evaluation, _ in EVALUATIONS:
            runs = [run[evaluation][metric] for run in record.get("runs", []) if evaluation in run]
            if runs:
                values = np.array(runs, dtype=float)
            else:  # fall back to the stored mean when per-run results are missing
                values = np.array([record[evaluation][metric]], dtype=float)
            per_eval[evaluation] = values[np.isfinite(values)]
        policies.append((os.path.basename(os.path.normpath(key)), record.get("stfm", "none"), per_eval))
    return policies


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", help="domain_eval.json written by rl.eval.eval_new_domain.")
    p.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output figure (default: plot/figures/bars/domain_eval_<lag>_<json name>_<metric>.png).",
    )
    p.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Legend labels, one per policy entry in the JSON (default: directory name).",
    )
    p.add_argument("--metric", default="profit", help="Metric to plot (default: profit).")
    p.add_argument("--ylabel", default="Profit", help="Metric to plot (default: profit).")
    p.add_argument("--ymin", type=float, default=None, help="Lower y limit (default: 0).")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    policies = load(args.json, args.metric)
    if args.labels is not None and len(args.labels) != len(policies):
        p.error(
            f"--labels has {len(args.labels)} entries but the JSON has {len(policies)} policies: "
            f"{[name for name, _, _ in policies]}"
        )
    if len(policies) > len(COLORS):
        p.error(f"at most {len(COLORS)} policies are supported, got {len(policies)}")

    n_pol = len(policies)
    group_width = 0.8
    bar_width = group_width / n_pol
    x = np.arange(len(EVALUATIONS))

    fig, ax = plt.subplots(figsize=(max(7, 1.2 * n_pol * len(EVALUATIONS)), 4.5))
    rng = np.random.default_rng(0)
    for i, (name, stfm, per_eval) in enumerate(policies):
        label = args.labels[i] if args.labels else name
        n_runs = max(len(v) for v in per_eval.values())
        offsets = x - group_width / 2 + bar_width * (i + 0.5)
        means = np.array([per_eval[e].mean() if len(per_eval[e]) else np.nan for e, _ in EVALUATIONS])
        stds = np.array([per_eval[e].std() if len(per_eval[e]) > 1 else 0.0 for e, _ in EVALUATIONS])
        color = COLORS[i]
        ax.bar(
            offsets,
            means,
            width=bar_width * 0.92,
            color=color,
            edgecolor="white",
            linewidth=1,
            label=f"{label}",
            zorder=2,
        )

        print(
            f"{label} (stfm={stfm}, n={n_runs}): "
            + ", ".join(f"{title}={m:.1f}±{s:.1f}" for (_, title), m, s in zip(EVALUATIONS, means, stds))
        )

    ax.set_xticks(x)
    ax.set_xticklabels([title for _, title in EVALUATIONS])
    ax.set_ylabel(f"Average {args.ylabel}")
    if args.ymin is not None:
        ax.set_ylim(bottom=args.ymin)
    if args.title:
        ax.set_title(args.title)
    ax.grid(True, axis="y", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=min(n_pol, 4), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()

    lag = next((part for part in os.path.abspath(args.json).split(os.sep) if part.startswith("idaho_lag")), "")
    stem = os.path.splitext(os.path.basename(args.json))[0].replace("_domain_eval", "") or "default"
    name = "_".join(x for x in ("domain_eval", lag, stem, args.metric) if x)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "bars", f"{name}.png")
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
