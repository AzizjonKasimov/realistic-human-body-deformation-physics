"""Draws one or more punch traces (`print_ai_punch_trace`'s output, an AI that
follows a move list) as a picture: for each punch, how far forward of its
guard the fist was and where the move list wanted it, over the time after
the key, and below it what the fist was paid at each moment (0 to 0.30).

    cargo test --release --lib print_ai_punch_trace -- --ignored --nocapture > jab.txt   (RP_PUNCH, RP_AIS)
    python tools/motion/plot_punch_trace.py OUT.png jab.txt cross.txt [--title TEXT]

Colours from the data-viz reference palette (slot 1 blue for the list, slot 2
orange for the fist, both labelled on the lines), one axis per chart.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LIST, FIST, PAY = "#257de0", "#f47230", "#666666"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ROW = re.compile(r"^\s+(\d+) ms\s+out\s+(-?[\d.]+).*?list: out\s+(-?[\d.]+)\s+off\s+(-?[\d.]+)\s+elbow\s+(-?\d+)\s+paid ([\d.]+) \(fist ([\d.]+)")


def read(path: Path):
    name = path.read_text(encoding="utf-8").splitlines()[0].split(" from ")[0]
    rows = [ROW.match(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [[float(value) for value in row.groups()] for row in rows if row]
    return name, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    traces = [read(path) for path in args.traces]
    plt.rcParams.update({"font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    figure, axes = plt.subplots(2, len(traces), figsize=(6.2 * len(traces), 6.4), gridspec_kw={"height_ratios": [2.2, 1]}, squeeze=False)
    for column, (name, rows) in enumerate(traces):
        ms = [row[0] for row in rows]
        top, bottom = axes[0][column], axes[1][column]
        top.plot(ms, [row[2] for row in rows], color=LIST, linewidth=2, solid_capstyle="round")
        top.plot(ms, [row[1] for row in rows], color=FIST, linewidth=2, solid_capstyle="round")
        far = max(range(len(rows)), key=lambda k: rows[k][2])
        top.annotate("where the list\nwants the fist", (ms[far], rows[far][2]), xytext=(ms[far] + 40, rows[far][2] - 2), color=TEXT, va="top", fontsize=10)
        reached = max(range(len(rows)), key=lambda k: rows[k][1])
        top.annotate(
            "where the fist is",
            (ms[reached], rows[reached][1]),
            xytext=(ms[reached] + 160, rows[reached][1] * 0.5 + 12),
            color=TEXT,
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8},
        )
        top.set_title(f"{name}: the fist reached {rows[reached][1]:.0f} cm, the list asked {rows[far][2]:.0f} cm", color=TEXT, fontsize=12, loc="left")
        top.set_ylabel("forward of its guard (cm)")
        bottom.plot(ms, [row[6] for row in rows], color=PAY, linewidth=2, solid_capstyle="round")
        bottom.set_ylim(-0.01, 0.32)
        bottom.set_ylabel("paid for the fist\n(at most 0.30)")
        bottom.set_xlabel("time after the key (ms)")
        for axis in (top, bottom):
            axis.grid(True, color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                axis.spines[side].set_color(GRID)
            axis.set_xlim(0, max(ms))
    if args.title:
        figure.suptitle(args.title, color=TEXT, fontsize=13, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(args.out, dpi=130, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
