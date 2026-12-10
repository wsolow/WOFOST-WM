"""Bar plot of season profit from ``plot/data/wrong_stfm.txt``.

The text file is tab-separated. Its first row names the evaluations (``Training``,
``Testing with Wrong STFM params``, ``Testing with Correct STFM params``). Then come
three groups of three policy rows, separated by blank rows. Group k is drawn as
"Domain k". In each group the first row is the policy trained with the matching
(correct) STFM parameters; the other two rows are policies trained with wrong STFM
parameters. A row with no numbers is drawn as missing ("N/A").

Two panels share one y axis, divided by a thick black line: "Train" (the ``Training``
column) and "Test with Oracle Params" (the ``Testing with Correct STFM params`` column).
Each panel has one set of three bars per domain: correct params in blue, the two
wrong-param policies in orange and brown.

Example:
    python3 -m plot.bars_wrong_stfm
"""

import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "wrong_stfm.txt")
DEFAULT_OUT = os.path.join(HERE, "figures", "bars", "wrong_stfm.png")

# (panel title, column) for each side of the divider.
PANELS = (("Train", "training"), ("Test with Oracle Params", "correct"))
# Bar colors in row order: correct params, then the two wrong-param policies.
COLORS = ("#1b64be", "#f47230", "#a83a05")
LABELS = (
    "STFM Trained with Correct Params",
    "STFM Trained with Wrong Params (1)",
    "STFM Trained with Wrong Params (2)",
)
TEXT = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"


def _name(raw: str) -> str:
    """'Nitro Mod1' / 'Nitro Mod 2' -> 'Nitro Mod 1' / 'Nitro Mod 2'."""
    return re.sub(r"Mod\s*(\d+)", r"Mod \1", raw.strip())


def _column(header: str) -> str:
    header = header.lower()
    if "wrong" in header:
        return "wrong"
    if "correct" in header:
        return "correct"
    return "training"


def _number(cell: str):
    try:
        return float(cell)
    except ValueError:
        return None


def load(path):
    """Return [[(policy name, {column: profit or None})]] - one list per group."""
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    columns = {index: _column(cell) for index, cell in enumerate(rows[0]) if cell.strip()}

    groups, current = [], []
    for cells in rows[1:]:
        if not any(c.strip() for c in cells):
            if current:
                groups.append(current)
                current = []
            continue
        values = {name: (_number(cells[i]) if i < len(cells) else None) for i, name in columns.items()}
        current.append((_name(cells[0]), values))
    if current:
        groups.append(current)
    return groups


def plot(groups, out):
    fig, axes = plt.subplots(
        1, len(PANELS), figsize=(6.0 * len(PANELS), 4.4), sharey=True, squeeze=False, gridspec_kw={"wspace": 0}
    )
    axes = axes[0]
    ymax = max(v[c] for g in groups for _, v in g for _, c in PANELS if v[c] is not None)
    width = 1.0
    gap = 1.0  # space between domains, in bar widths

    for ax, (title, column) in zip(axes, PANELS):
        pos = 0.0
        centers = []
        for group in groups:
            xs = pos + np.arange(len(group)) * width
            for i, (x, (_, values)) in enumerate(zip(xs, group)):
                value = values[column]
                if value is None:
                    ax.text(x, ymax * 0.01, "N/A", ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
                    continue
                ax.bar(x, value, width=width, color=COLORS[i % len(COLORS)], edgecolor="black", linewidth=1.0, zorder=3)
            centers.append(xs.mean())
            pos = xs[-1] + width + gap
        ax.set_xticks(centers)
        ax.set_xticklabels([f"Domain {k + 1}" for k in range(len(groups))], fontsize=11, color=TEXT)
        ax.set_xlim(-width * 1.2, pos - gap + width * 0.2)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_title(title, fontsize=12, color=TEXT)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Seasonal Profit", fontsize=11, color=TEXT)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False)
    # Plain vertical divider (butt caps) between Train and Test.
    for ax in axes[:-1]:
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

    n_bars = max(len(g) for g in groups)
    handles = [matplotlib.patches.Patch(facecolor=COLORS[i], edgecolor="black", label=LABELS[i]) for i in range(n_bars)]
    fig.legend(
        handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0)
    )
    fig.subplots_adjust(top=0.84, wspace=0)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA, help="Tab-separated wrong_stfm.txt")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output image path")
    args = p.parse_args()
    plot(load(args.data), args.out)


if __name__ == "__main__":
    main()
