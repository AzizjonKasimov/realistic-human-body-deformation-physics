"""Splits a fighter's shake by the moment it comes at: right after a key,
after being hit, after its own punch lands, and else by its move, so that a
change aimed at one kind of jolt can be judged by it.

    cargo test --release --lib print_still_shake -- --ignored --nocapture
        (with RP_AIS=RUN\\ais RP_STILL=ai RP_KEYS=1 RP_SEEDS=K
         RP_SERIES=output\\shake\\RUN_K.csv, one file a fight)
    python tools\\motion\\shake_moments.py output\\shake\\RUN_*.csv [--chart OUT.png --title "..."]

`--chart` also draws the split as a picture (the motion venv's Python, for
matplotlib): each kind of moment's share of the time beside its share of the
shake, and the lead hip's and the lower back's aims beside what they did.

It reads `print_still_shake`'s step-by-step series (`series_line` in
`ai_fighters.rs`, which since 2026-12-08 ends with how fast a punch the
fighter threw, `landed`, and one thrown at it, `struck`, landed that step),
reads each joint every other step (a thirtieth of a second, as the shake
read-out does), and puts each moment down to the first that applies: down
(left out), hit (within 0.3 s after a punch landed on it), its punch landing
(within 0.3 s after its own landed), key (within three actions after its move
changed), and else quiet in its move. It prints, for each kind, its share of
the time, the trunk's shake against the recorded person's (its two joints'
second difference, as `print_punch_reach_and_shake` has it) and its share of
all the trunk's shake; then, for the lower back, the hips, the knees and the
ankles, the second difference of what the AI aimed beside what the joint did,
so that the AI's own jumps can be told from what a blow does to the body.
Read-only.

Found with it (2026-12-08, run smooth5s, 6 fights): a quarter of the trunk's
shake came in the 12% of the time right after keys, a fifth after hits, and
the AI's own aims jumped 1.5 to 2.3 times as much at those moments as when
quiet.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

# The recorded person's trunk shake, degrees (`print_punch_reach_and_shake`).
RECORDED_TRUNK = 0.11
# `Clip::index`, as the series writes a fighter's move.
MOVES = {0: "step in", 1: "step out", 2: "bounce", 3: "stand", 4: "jab", 5: "cross"}
# Steps (sixtieths of a second) a blow or a key keeps counting.
AFTER_BLOW, AFTER_KEY = 18, 6
JOINTS = ["back", "lead_hip", "rear_hip", "lead_knee", "rear_knee", "lead_ankle", "rear_ankle"]


def kinds(rows: list) -> list:
    """Each step's kind of moment (`main`'s docstring), with its move when
    quiet."""
    out = []
    since_key = since_landed = since_struck = 10**6
    for i, row in enumerate(rows):
        since_key = 0 if i > 0 and row["move"] != rows[i - 1]["move"] else since_key + 1
        since_landed = 0 if float(row["landed"]) > 0 else since_landed + 1
        since_struck = 0 if float(row["struck"]) > 0 else since_struck + 1
        if row["down"] != "0":
            out.append("down")
        elif since_struck <= AFTER_BLOW:
            out.append("hit (0.3 s after)")
        elif since_landed <= AFTER_BLOW:
            out.append("its punch landing (0.3 s after)")
        elif since_key <= AFTER_KEY:
            out.append("key (3 actions after)")
        else:
            out.append("quiet, " + MOVES.get(int(row["move"]), row["move"]))
    return out


def draw(out: str, title: str, shares: list, joint: dict, joint_count: dict) -> None:
    """The split as a picture: `shares` as (kind, share of the time, share of
    the shake), largest shake first; then, by broad moment, what the AI
    aimed beside what the joint did for the lead hip and the lower back."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, light, strong, aimed = "#333333", "#9fb8d8", "#2a7bde", "#d1462f"
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = range(len(shares))[::-1]
    height = 0.38
    left.barh([r + height / 2 for r in rows], [s[1] * 100 for s in shares], height, color=light, label="share of the time")
    left.barh([r - height / 2 for r in rows], [s[2] * 100 for s in shares], height, color=strong, label="share of the shake")
    for r, (_, time, shake) in zip(rows, shares):
        left.text(time * 100 + 0.4, r + height / 2, f"{time:.0%}", va="center", fontsize=8.5, color=ink)
        left.text(shake * 100 + 0.4, r - height / 2, f"{shake:.0%}", va="center", fontsize=8.5, color=ink)
    left.set_yticks(list(rows), [s[0] for s in shares], fontsize=9, color=ink)
    left.set_xlabel("% of the fights' time, % of all the trunk's shake", fontsize=9, color=ink)
    left.set_title("When the trunk shakes", fontsize=10.5, color=ink, loc="left")
    left.legend(frameon=False, fontsize=9, loc="lower right")

    moments = [("key", "after\na key"), ("hit", "after\na hit"), ("its", "after its\npunch lands"), ("quiet", "quiet")]
    width = 0.2
    for column, (name, label) in enumerate([("lead_hip", "lead hip"), ("back", "lower back")]):
        for row, kind in enumerate(("aim", "turn")):
            values = [np.sqrt(joint[broad][f"{name}_{kind}"] / max(joint_count[broad], 1)) for broad, _ in moments]
            x = [i + (column * 2 + row - 1.5) * width for i in range(len(moments))]
            colour = aimed if kind == "aim" else strong
            shade = 1.0 if column == 0 else 0.45
            bars = right.bar(x, values, width * 0.92, color=colour, alpha=shade,
                             label=f"{label}: {'what the AI aimed' if kind == 'aim' else 'what the joint did'}")
            for bar, value in zip(bars, values):
                right.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.0f}", ha="center", fontsize=7.5, color=ink)
    right.set_xticks(range(len(moments)), [label for _, label in moments], fontsize=9, color=ink)
    right.set_ylabel("zigzag, degrees (second difference, root mean square)", fontsize=9, color=ink)
    right.set_title("The AI's aims zigzag far more than the joints move", fontsize=10.5, color=ink, loc="left")
    right.set_ylim(0, right.get_ylim()[1] * 1.45)
    right.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=9, colors=ink)
    figure.suptitle(title, fontsize=12, color=ink, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(out, dpi=110)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("series", nargs="+", type=Path, help="print_still_shake RP_SERIES files, one a fight")
    parser.add_argument("--chart", help="also draw the split as a picture, to this PNG")
    parser.add_argument("--title", default="Where the shake comes from")
    args = parser.parse_args()
    trunk = defaultdict(float)
    trunk_count = defaultdict(int)
    joint = defaultdict(lambda: defaultdict(float))
    joint_count = defaultdict(int)
    for path in args.series:
        rows = list(csv.DictReader(open(path)))
        if "landed" not in rows[0]:
            raise SystemExit(f"{path} has no landed and struck columns: record it again with today's print_still_shake")
        kind = kinds(rows)
        columns = {name: np.array([float(row[name]) for row in rows]) for name in ["back", "mid"] + [j + s for j in JOINTS for s in ("_aim", "_turn")]}
        for i in range(2, len(rows) - 2, 2):
            if "down" in (kind[i - 2], kind[i], kind[i + 2]):
                continue
            second = {name: x[i + 2] - 2.0 * x[i] + x[i - 2] for name, x in columns.items()}
            for name in ("back", "mid"):
                trunk[kind[i]] += second[name] ** 2
                trunk_count[kind[i]] += 1
            broad = kind[i].split(" ")[0].rstrip(",")
            joint_count[broad] += 1
            for name in second:
                joint[broad][name] += second[name] ** 2
    total, moments = sum(trunk.values()), sum(trunk_count.values())
    if not moments:
        raise SystemExit("no moment up in these series")
    print(f"{len(args.series)} fights; the trunk's shake {np.sqrt(total / moments) / RECORDED_TRUNK:.1f} times the recorded person's")
    print(f"{'moment':>34} {'time':>6} {'shake':>7} {'share of the shake':>19}")
    for kind in sorted(trunk, key=lambda k: -trunk[k]):
        shake = np.sqrt(trunk[kind] / trunk_count[kind]) / RECORDED_TRUNK
        print(f"{kind:>34} {trunk_count[kind] / moments:6.0%} {shake:6.1f}x {trunk[kind] / total:18.0%}")
    print("\nsecond difference, root mean square in degrees: what the AI aimed / what the joint did")
    print(f"{'moment':>8} " + " ".join(f"{name:>16}" for name in JOINTS))
    for broad in ["key", "hit", "its", "quiet"]:
        count = max(joint_count[broad], 1)
        label = "landing" if broad == "its" else broad
        cells = [f"{np.sqrt(joint[broad][name + '_aim'] / count):7.1f} /{np.sqrt(joint[broad][name + '_turn'] / count):5.1f}" for name in JOINTS]
        print(f"{label:>8} " + " ".join(f"{cell:>16}" for cell in cells))
    if args.chart:
        shares = [(kind, trunk_count[kind] / moments, trunk[kind] / total) for kind in sorted(trunk, key=lambda k: -trunk[k])]
        draw(args.chart, args.title, shares, joint, joint_count)


if __name__ == "__main__":
    main()
