"""Draws what a move list is: the body it asks for beside the AI's body.

Reads the file `print_list_frames` writes (one punch, step by step: where the
AI's move list wants each joint and where the AI's body is, in the fighter's
own frame) and draws a few moments side by side: the move list's body thin
and blue, the places the AI is paid for being near (both fists and the hips)
as big blue dots and the chest's lean as a thick blue line; the AI's body in
orange, from its bones, the fists and hips the pay measures as orange dots.

    python tools/motion/plot_list_frames.py OUT.png FRAMES.jsonl --title "..." [--at 17,67,117,167,300]
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LIST = "#2a7bde"
BODY = "#f07030"
INK = "#333333"

SEGMENTS = [
    ("hips", "sacrum"), ("sacrum", "waist"), ("waist", "neck"), ("neck", "skull_base"), ("skull_base", "skull_top"),
    ("hip0", "hips"), ("hips", "hip1"),
    ("hip0", "knee0"), ("knee0", "ankle0"), ("ankle0", "heel0"), ("heel0", "ball0"),
    ("hip1", "knee1"), ("knee1", "ankle1"), ("ankle1", "heel1"), ("heel1", "ball1"),
    ("neck", "shoulder0"), ("shoulder0", "elbow0"), ("elbow0", "wrist0"), ("wrist0", "knuckles0"),
    ("neck", "shoulder1"), ("shoulder1", "elbow1"), ("elbow1", "wrist1"), ("wrist1", "knuckles1"),
]
PAID = ["knuckles0", "knuckles1", "hips"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("frames")
    parser.add_argument("--title", default="What the move list is")
    parser.add_argument("--at", default="17,67,117,167,300", help="moments after the key, in ms")
    args = parser.parse_args()

    with open(args.frames, encoding="utf-8") as source:
        names = json.loads(source.readline())["names"]
        frames = [json.loads(line) for line in source if line.strip()]
    wanted_ms = [float(ms) for ms in args.at.split(",")]
    chosen = [min(frames, key=lambda frame: abs(frame["ms"] - ms)) for ms in wanted_ms]

    figure, axes = plt.subplots(1, len(chosen), figsize=(2.9 * len(chosen), 4.4), sharey=True)
    for ax, frame in zip(axes, chosen):
        at = dict(zip(names, frame["list"]))
        for a, b in SEGMENTS:
            ax.plot([at[a][0], at[b][0]], [at[a][1], at[b][1]], color=LIST, lw=2.2, alpha=0.55,
                    solid_capstyle="round", zorder=2)
        ax.plot([at["waist"][0], at["neck"][0]], [at["waist"][1], at["neck"][1]], color=LIST,
                lw=6, alpha=0.35, solid_capstyle="round", zorder=1)
        ax.scatter([at[name][0] for name in PAID], [at[name][1] for name in PAID], s=120, color=LIST,
                   edgecolor="white", linewidth=1.5, zorder=5)
        ends = frame["bones"]
        for k in range(0, len(ends), 2):
            ax.plot([ends[k][0], ends[k + 1][0]], [ends[k][1], ends[k + 1][1]], color=BODY, lw=3.2,
                    alpha=0.95, solid_capstyle="round", zorder=3)
        paid = frame["paid"]
        ax.scatter([p[0] for p in paid], [p[1] for p in paid], s=60, color=BODY, edgecolor="white",
                   linewidth=1.5, zorder=6)
        ax.set_title(f"{frame['ms']:.0f} ms after the key", fontsize=11, color=INK)
        ax.set_aspect("equal")
        ax.set_xlim(-0.45, 0.62)
        ax.set_ylim(-0.02, 1.0)
        ax.axhline(0.0, color="#999999", lw=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    figure.suptitle(args.title, fontsize=12.5, color=INK, x=0.01, ha="left")
    figure.text(0.01, 0.015,
                "Blue: where the move list wants the body (an invisible copy of the hand-written fighter, doing the move).\n"
                "Big blue dots: the fists and hips the AI is paid for being near; thick blue line: the chest's lean.  "
                "Orange: where the AI's body really is.",
                fontsize=9.5, color=INK, ha="left")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.02)
    figure.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
