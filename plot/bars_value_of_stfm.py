"""Grouped bar plot of season profit from ``plot/data/value_of_stfm.txt``.

The text file holds one whitespace-separated block per execution delay. Each block has a
title row (``Profit: Execution Delay N``), a header row (``All Vars``, ``Reduced Vars``),
and one row per policy (Standard Practice, Base, Forecast, STFM Nitro). A cell ``NA``
(no evaluation) is drawn as a missing bar marked "N/A".

One panel is drawn per execution delay. "All Vars" is labeled "Privileged Info" and
"Reduced Vars" is labeled "Realistic Info". The STFM bar is drawn in the accent color
and the other policies in muted colors. Bars touch, each with a black border, and a
thick black line divides the execution-delay panels.

Example:
    python3 -m plot.bars_value_of_stfm
"""

import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "value_of_stfm.txt")
DEFAULT_OUT = os.path.join(HERE, "figures", "bars", "value_of_stfm.png")

SETTING_LABELS = {"All Vars": "Privileged Info", "Reduced Vars": "Realistic Info"}
POLICY_ORDER = ("Standard Practice", "Base", "Forecast", "STFM Nitro")
POLICY_LABELS = {"STFM Nitro": "STFM (Nitrogen)"}
# Muted comparisons, one accent for the STFM policy.
COLORS = {
    "Standard Practice": "#b3b3b3",
    "Base": "#9dc8f7",
    "Forecast": "#1b64be",
    "STFM Nitro": "#f47230",
}
TEXT = "#1f1f1f"
TEXT_SECONDARY = "#5e5e5e"


def _number(cell):
    """A profit cell; ``NA`` (no evaluation) -> NaN, drawn as a missing bar."""
    return float("nan") if cell.strip().upper() in ("NA", "N/A") else float(cell)


def load(path):
    """Return {delay: (settings, {policy: [value per setting]})}."""
    blocks = {}
    delay = None
    settings = None
    with open(path) as f:
        for raw in f:
            cells = [c.strip() for c in raw.rstrip("\n").split("\t")]
            if not any(cells):
                continue
            joined = " ".join(cells)
            match = re.search(r"Execution Delay\s+(\d+)", joined)
            if match:
                delay = int(match.group(1))
                settings = None
                blocks[delay] = (None, {})
                continue
            if not cells[0] and settings is None:
                settings = [c for c in cells[1:] if c]
                blocks[delay] = (settings, {})
                continue
            tokens = raw.split()
            k = len(settings)
            blocks[delay][1][" ".join(tokens[:-k])] = [_number(t) for t in tokens[-k:]]
    return blocks


def plot(blocks, out):
    delays = sorted(blocks)
    fig, axes = plt.subplots(1, len(delays), figsize=(5.2 * len(delays), 4.4), sharey=True, gridspec_kw={"wspace": 0})
    axes = np.atleast_1d(axes)
    policies = [p for p in POLICY_ORDER if all(p in blocks[d][1] for d in delays)]
    n = len(policies)
    width = 0.8 / n
    ymax = np.nanmax([v for d in delays for vals in blocks[d][1].values() for v in vals])

    for ax, delay in zip(axes, delays):
        settings, values = blocks[delay]
        x = np.arange(len(settings))
        for i, policy in enumerate(policies):
            xs = x - 0.4 + width * (i + 0.5)
            ys = values[policy]
            ax.bar(
                xs,
                ys,
                width=width,
                color=COLORS[policy],
                edgecolor="black",
                linewidth=1.0,
                label=POLICY_LABELS.get(policy, policy),
                zorder=3,
            )
            for xm, y in zip(xs, ys):
                if np.isnan(y):
                    ax.text(xm, 0, "N/A", ha="center", va="bottom", rotation=90, fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks(x)
        ax.set_xticklabels([SETTING_LABELS.get(s, s) for s in settings], fontsize=11, color=TEXT)
        ax.set_title(f"Execution Delay {delay}", fontsize=12, color=TEXT)
        ax.set_ylim(0, ymax * 1.08)
        ax.tick_params(axis="x", colors=TEXT, length=0)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("bottom", "left", "right"):
            ax.spines[side].set_color("black")

    # Solid black divider between the execution-delay panels.
    # Drawn as a plain line (butt caps) rather than a spine, so no caps stick out at the ends.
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
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False)

    axes[0].set_ylabel("Seasonal Profit", fontsize=11, color=TEXT)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=n, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.subplots_adjust(wspace=0)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA, help="Tab-separated value_of_stfm.txt")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output image path")
    args = p.parse_args()
    plot(load(args.data), args.out)


if __name__ == "__main__":
    main()
