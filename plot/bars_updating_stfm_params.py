"""Grouped bar plot of season profit from ``plot/data/updating_stfm_params.txt``.

The text file is tab-separated. Its first two rows name the domain of each column
(``Domain 1``, ``Domain 2``) and the evaluation (``Training``, ``Testing with Wrong STFM
params``, ``Testing with Correct STFM params``). Then comes one block of policy rows per
execution delay (0, then 7), separated by a blank row.

One row of panels is drawn per execution delay and one column per domain, with a thick
black line between the domains. Each panel has two groups of bars:

    Train: Standard Practice, Base, Forecast, STFM
    Test:  Standard Practice, Base, Forecast, STFM (Training Params), STFM (Oracle Params)

"STFM (Training Params)" is the STFM row under "Testing with Wrong STFM params" and
"STFM (Oracle Params)" the STFM row under "Testing with Correct STFM params". The
baselines have no STFM, so they use the "Wrong" column (both columns are equal). A cell
``NA`` (no evaluation) is drawn as a missing bar marked "N/A".

Example:
    python3 -m plot.bars_updating_stfm_params
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "updating_stfm_params.txt")
DEFAULT_OUT = os.path.join(HERE, "figures", "bars", "updating_stfm_params.png")

DELAYS = (0, 7)  # execution delay of each block of policy rows, in file order
TRAIN, WRONG, CORRECT = "Training", "Wrong", "Correct"
BASELINES = ("Standard Practice", "Base", "Forecast")
STFM_ROW = "STFM Nitro"

# (label, color) for every bar; each group lists the bars it draws in order.
BARS = {
    "Standard Practice": ("Standard Practice", "#b3b3b3"),
    "Base": ("Base", "#9dc8f7"),
    "Forecast": ("Forecast", "#1b64be"),
    "STFM Train": ("STFM (Training Params)", "#f47230"),
    "STFM Oracle": ("STFM (Oracle Params)", "#a83a05"),
}
TEXT = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"


def _evaluation(header: str) -> str:
    header = header.lower()
    if "wrong" in header:
        return WRONG
    if "correct" in header:
        return CORRECT
    return TRAIN


def load(path):
    """Return {delay: {domain: {evaluation: {policy: profit}}}}."""
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f]

    domain_row, eval_row = rows[0], rows[1]
    columns = {}  # column index -> (domain, evaluation)
    domain = None
    for index, cell in enumerate(domain_row):
        if cell.strip():
            domain = cell.strip()
        if index < len(eval_row) and eval_row[index].strip():
            columns[index] = (domain, _evaluation(eval_row[index]))

    data = {}
    block = 0
    seen_rows = False
    for cells in rows[2:]:
        if not any(c.strip() for c in cells):
            if seen_rows:
                block += 1
                seen_rows = False
            continue
        seen_rows = True
        delay = DELAYS[block]
        policy = cells[0].strip()
        for index, (domain, evaluation) in columns.items():
            if index < len(cells) and cells[index].strip():
                cell = cells[index].strip()
                value = float("nan") if cell.upper() in ("NA", "N/A") else float(cell)
                data.setdefault(delay, {}).setdefault(domain, {}).setdefault(evaluation, {})[policy] = value
    return data


def groups_for(domain_data):
    """[(group label, [(bar key, value)])] for one panel."""
    train = domain_data[TRAIN]
    wrong = domain_data[WRONG]
    correct = domain_data[CORRECT]
    training = [(p, train[p]) for p in BASELINES] + [("STFM Train", train[STFM_ROW])]
    testing = [(p, wrong[p]) for p in BASELINES] + [
        ("STFM Train", wrong[STFM_ROW]),
        ("STFM Oracle", correct[STFM_ROW]),
    ]
    return [("Train", training), ("Test", testing)]


def plot(data, out):
    delays = [d for d in DELAYS if d in data]
    domains = list(data[delays[0]])
    fig, axes = plt.subplots(
        len(delays),
        len(domains),
        figsize=(5.6 * len(domains), 3.6 * len(delays)),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0, "hspace": 0.25},
    )
    ymax = np.nanmax([v for d in delays for dom in data[d].values() for ev in dom.values() for v in ev.values()])
    width = 1.0
    gap = 1.5  # space between the training and testing groups, in bar widths

    for r, delay in enumerate(delays):
        for c, domain in enumerate(domains):
            ax = axes[r, c]
            pos = 0.0
            centers, labels = [], []
            for group_label, bars in groups_for(data[delay][domain]):
                xs = pos + np.arange(len(bars)) * width
                for x, (key, value) in zip(xs, bars):
                    label, color = BARS[key]
                    ax.bar(x, value, width=width, color=color, edgecolor="black", linewidth=1.0, label=label, zorder=3)
                    if np.isnan(value):
                        ax.text(x, 0, "N/A", ha="center", va="bottom", rotation=90, fontsize=8, color=TEXT_SECONDARY)
                centers.append(xs.mean())
                labels.append(group_label)
                pos = xs[-1] + width + gap
            ax.set_xticks(centers)
            # Group names only on the bottom row; the row's delay is its x label.
            ax.set_xticklabels(labels if r == len(delays) - 1 else [], fontsize=11, color=TEXT)
            ax.set_xlim(-width * 1.2, pos - gap + width * 0.2)
            ax.set_ylim(0, ymax * 1.08)
            ax.tick_params(axis="x", length=0)
            ax.tick_params(axis="y", colors=TEXT_SECONDARY)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(domain, fontsize=12, color=TEXT)
            if c == 0:
                ax.set_ylabel("Seasonal Profit", fontsize=11, color=TEXT)
                ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
            else:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", left=False)
        # Plain vertical divider (butt caps) between domains.
        for ax in axes[r, :-1]:
            ax.plot(
                [1, 1],
                [0, 1],
                transform=ax.transAxes,
                color="black",
                linewidth=2.5,
                solid_capstyle="butt",
                clip_on=False,
                zorder=5,
            )

    # Legend: one entry per bar type, in BARS order.
    handles = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    order = [BARS[key][0] for key in BARS]
    fig.legend(
        [handles[label] for label in order],
        order,
        loc="upper center",
        ncol=len(order),
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.subplots_adjust(top=0.9, wspace=0, hspace=0.3)

    # One x label per row, centered under both domains.
    for r, delay in enumerate(delays):
        left, right = axes[r, 0].get_position(), axes[r, -1].get_position()
        offset = 0.045 if r == len(delays) - 1 else 0.012
        fig.text(
            (left.x0 + right.x1) / 2,
            left.y0 - offset,
            f"Execution Delay {delay}",
            ha="center",
            va="top",
            fontsize=12,
            color=TEXT,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA, help="Tab-separated updating_stfm_params.txt")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output image path")
    args = p.parse_args()
    plot(load(args.data), args.out)


if __name__ == "__main__":
    main()
