"""Draws how a run's quick-check numbers change with its training time.

Reads `output/ai_retrain/quick/checks.tsv` (`quick_check.ps1`) and draws one
small chart per number (punch speed, falls, jab and cross reach, shake in
fights and standing), the x axis the minutes trained, one line per run: its
saved AIs (`RUN/minute_N`, at N minutes) and its last (`RUN`, at the minutes
given). A starting AI (`--start NAME`) is drawn at 0 for every run, with the
spread of its checks on other fights as a grey band: how far the check's own
luck moves a number.

    python tools/motion/plot_checks.py OUT.png --start fixed20 --run luck_s0=20.7 --run "luck_s7=17.7=Run 2" --title "..."

With `--bars AI=LABEL` (up to four, split at the last `=`) it draws instead
one bar per AI on each number, from its latest check on the first set of
fights, as `checks.tsv` names it (a quick check with `-Set` names it
`AI [SETTINGS]`): the same AI under other settings, say. A grey band around
the first bar's value is as wide as a change must move a number to count
(the change-and-control rule in the project's notes).

    python tools/motion/plot_checks.py OUT.png --bars "fixed20=Today" --bars "fixed20 [muscle_rise=0.05]=Slower muscles"
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUMBERS = [
    ("m/s", "Punch speed (m/s)"),
    ("falls", "Falls in 40 fights"),
    ("jab reach", "Jab reach (share of the arm)"),
    ("cross reach", "Cross reach (share of the arm)"),
    ("shake in fights", "Shake in fights (x the person)"),
    ("shake standing", "Shake standing still (x the person)"),
]
COLOURS = ["#9fb8d8", "#f2b48a", "#2a7bde", "#d1462f"]
INK = "#333333"
# How far each number must move for a change to count (the change-and-control
# rule, 2026-12-13): the band drawn around the first bar.
COUNTS_PAST = {"m/s": 1.0, "falls": 50.0, "jab reach": 0.15, "cross reach": 0.15,
               "shake in fights": 2.0, "shake standing": 2.0}


def draw_bars(rows, args):
    """One bar per AI in `--bars` on each number, its latest check on the
    first set of fights, with a grey band around the first AI's value as wide
    as a change must move it to count."""
    specs = [spec.rsplit("=", 1) for spec in args.bars]
    if len(specs) > len(COLOURS) or any(len(spec) != 2 for spec in specs):
        raise SystemExit(f"--bars takes up to {len(COLOURS)} AI=LABEL")
    latest = {}
    for ai, _ in specs:
        checked = [row for row in rows if row["ai"] == ai and row["seeds"] == "1"]
        if not checked:
            raise SystemExit(f"no check of {ai!r} on the first set of fights in {args.checks}")
        latest[ai] = checked[-1]
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (key, label) in zip(axes.flat, NUMBERS):
        values = [float(latest[ai][key]) for ai, _ in specs]
        ax.axhspan(values[0] - COUNTS_PAST[key], values[0] + COUNTS_PAST[key], color="#e6e6e6", zorder=0)
        ax.bar(range(len(values)), values, width=0.6, color=COLOURS[:len(values)], zorder=2)
        for x, number in enumerate(values):
            ax.text(x, number, f"{number:g}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(values)), [name for _, name in specs], fontsize=9, color=INK)
        ax.set_ylim(0, max(max(values), values[0] + COUNTS_PAST[key]) * 1.12)
        ax.set_title(label, fontsize=10.5, color=INK, loc="left")
        ax.grid(True, axis="y", color="#eeeeee", zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=9, colors=INK)
    figure.suptitle(args.title, fontsize=12, color=INK, x=0.01, ha="left")
    figure.text(0.01, 0.01, f"Grey band: {specs[0][1]}'s number, give or take how far a change must move it to count "
                "(1 m/s, 50 falls, 0.15 of reach, 2 of shake).", fontsize=9, color=INK)
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    figure.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--checks", default="output/ai_retrain/quick/checks.tsv")
    parser.add_argument("--start", help="the AI every run started from")
    parser.add_argument("--run", action="append", help="RUN=MINUTES[=LABEL], the minutes its last AI trained, and its name on the chart")
    parser.add_argument("--bars", action="append", help="AI=LABEL, split at the last =: one bar per AI instead, the first judged against")
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    with open(args.checks, encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if args.bars:
        draw_bars(rows, args)
        return
    if not (args.start and args.run):
        parser.error("give --start and --run, or --bars")
    value = lambda row, key: float(row[key])  # noqa: E731
    start = [row for row in rows if row["ai"] == args.start]
    start_first = next((row for row in start if row["seeds"] == "1"), start[0])

    figure, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (key, label) in zip(axes.flat, NUMBERS):
        values = [value(row, key) for row in start]
        if len(values) > 1:
            ax.axhspan(min(values), max(values), color="#dddddd", zorder=0)
        for index, spec in enumerate(args.run):
            run, minutes, *named = spec.split("=")
            points = [(0.0, value(start_first, key))]
            for row in rows:
                if row["seeds"] != "1":
                    continue
                if row["ai"].startswith(f"{run}/minute_"):
                    points.append((float(row["ai"].split("_")[-1]), value(row, key)))
                elif row["ai"] == run:
                    points.append((float(minutes), value(row, key)))
            points.sort()
            ax.plot([p[0] for p in points], [p[1] for p in points], color=COLOURS[index], lw=2,
                    marker="o", ms=5, label=named[0] if named else f"run {index + 1}")
        ax.set_title(label, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("minutes trained further", fontsize=9, color=INK)
        ax.grid(True, color="#eeeeee")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=9, colors=INK)
    axes.flat[0].legend(frameon=False, fontsize=9)
    figure.suptitle(args.title, fontsize=12, color=INK, x=0.01, ha="left")
    figure.text(0.01, 0.01, "At 0: the starting AI. Grey band: the same starting AI checked on two different sets of "
                "test fights, so how far the test's own luck moves the number.", fontsize=9, color=INK)
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    figure.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
