"""Edits a recorded punch so that it punches as a trained boxer does.

    python tools/motion/edit_punch.py IN.csv OUT.csv --side lead|rear --peak SECONDS
        [--out-seconds 0.10] [--hold-seconds 0.017] [--back-seconds 0.18]
        [--reach 0.97] [--lean 0.0]

The recordings of the jab and the cross (ACCAD, Male 2 Martial Arts) never
straighten the punching arm: at full reach the elbow stands at 142 degrees
in the jab and 131 in the cross, and the fist peaks at 5.6 and 7.4 m/s,
where a trained boxer's straightens to about 170 degrees, at about 8 m/s
in a jab and 8 to 10 in a cross, out in about 0.11 s and 0.15 s (the
project's notes: Adamec et al. 2021, and docs/INJURY_REFERENCE.md). The
fighter's guard also holds its fist nearer its shoulder than the recorded
person's did, so laid over the fighter (`rp::recorded::Recording::pose_at`)
the recorded jab straightened the fighter's arm to 0.81 of its length.

This rewrites the punching arm's path in IN, a recording as
`tools/motion/clean.py` writes it (side view, body heights, facing +x), and
writes OUT with a note of what was changed above the old notes. The fist
moves, relative to its shoulder, from the fighter's own guard (scaled to
the recorded arm, so that laid over the fighter it starts where the
fighter's fist is) straight out to --reach of the arm's length on the line
from the shoulder to where another fighter's jaw stands, minimum-jerk
(Flash and Hogan 1985), out in --out-seconds and reaching it at --peak
seconds into the take, held --hold-seconds, and back to the guard in
--back-seconds, the guard kept the rest of the take. The elbow and wrist
follow by two-link inverse kinematics, the elbow below the line, the wrist
straight, every segment keeping its length. --lean leans the upper body
forward about the hips by that many radians at the peak, in and out with
the arm (a cross's weight going into the punch, which the recorded cross
lacks). Everything else is the recording's own.

The fighter's guard (`profile::stance`, printed by `cargo test --release
--lib print_fighter_guard -- --ignored --nocapture`), in body heights from
its shoulder: the lead fist (0.1617, 0.0417), the rear (0.1670, 0.0048); its
arm 0.3770 long; its jaw (the skull's base, `World::opponents_head`) 0.0870
above the lead shoulder and 0.0701 above the rear.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

# The fighter's guard and jaw, from its shoulder (see above).
GUARD = {"lead": (0.1617, 0.0417), "rear": (0.1670, 0.0048)}
JAW_ABOVE = {"lead": 0.0870, "rear": 0.0701}
FIGHTER_ARM = 0.3770
PARTS = ["head", "neck", "shoulder", "elbow", "wrist", "knuckles", "hip", "knee", "ankle", "heel", "ball"]
UPPER = ["head", "neck", "lead_shoulder", "rear_shoulder", "lead_elbow", "rear_elbow", "lead_wrist", "rear_wrist", "lead_knuckles", "rear_knuckles"]


def min_jerk(s: float) -> float:
    """The minimum-jerk path's share at time share `s` (0 to 1)."""
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", choices=["lead", "rear"], required=True)
    parser.add_argument("--peak", type=float, required=True, help="seconds into the take the fist reaches full reach")
    parser.add_argument("--out-seconds", type=float, default=0.10)
    parser.add_argument("--hold-seconds", type=float, default=0.017)
    parser.add_argument("--back-seconds", type=float, default=0.18)
    parser.add_argument("--reach", type=float, default=0.97, help="the share of the arm's length the fist reaches out to")
    parser.add_argument("--lean", type=float, default=0.0, help="radians the upper body leans forward at the peak")
    args = parser.parse_args()

    lines = args.input.read_text(encoding="utf-8").splitlines()
    notes = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line.strip() and not line.startswith("#")]
    header = body[0].split(",")
    col = {name: i for i, name in enumerate(header)}
    rows = [[float(v) if v.strip() not in ("", "nan") else math.nan for v in line.split(",")] for line in body[1:]]
    side = args.side

    def get(row, name):
        return (row[col[name + "_x"]], row[col[name + "_y"]])

    def put(row, name, place):
        row[col[name + "_x"]], row[col[name + "_y"]] = place

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def median(values):
        values = sorted(v for v in values if math.isfinite(v))
        return values[len(values) // 2]

    # The recorded arm's segments, each its middle length over the take.
    upper = median(dist(get(r, f"{side}_shoulder"), get(r, f"{side}_elbow")) for r in rows)
    fore = median(dist(get(r, f"{side}_elbow"), get(r, f"{side}_wrist")) for r in rows)
    hand = median(dist(get(r, f"{side}_wrist"), get(r, f"{side}_knuckles")) for r in rows)
    arm = upper + fore + hand
    scale = arm / FIGHTER_ARM
    start = rows[0][col["time"]]
    guard = (GUARD[side][0] * scale, GUARD[side][1] * scale)
    reach = args.reach * arm
    rise = JAW_ABOVE[side] * scale
    peak_place = (math.sqrt(max(reach * reach - rise * rise, 0.0)), rise)
    out_from = args.peak - args.out_seconds
    back_from = args.peak + args.hold_seconds
    back_to = back_from + args.back_seconds

    def fist_from_shoulder(t: float):
        """Where the fist is from the shoulder `t` seconds into the take."""
        if t <= out_from or t >= back_to:
            share = 0.0
        elif t < args.peak:
            share = min_jerk((t - out_from) / args.out_seconds)
        elif t <= back_from:
            share = 1.0
        else:
            share = 1.0 - min_jerk((t - back_from) / args.back_seconds)
        return (guard[0] + (peak_place[0] - guard[0]) * share, guard[1] + (peak_place[1] - guard[1]) * share)

    def lean_at(t: float) -> float:
        """How far forward the upper body is leaned `t` seconds in."""
        if args.lean == 0.0 or t <= out_from or t >= back_to:
            return 0.0
        if t < args.peak:
            return args.lean * min_jerk((t - out_from) / args.out_seconds)
        if t <= back_from:
            return args.lean
        return args.lean * (1.0 - min_jerk((t - back_from) / args.back_seconds))

    for row in rows:
        t = row[col["time"]] - start
        # The upper body leaned forward about the hips' middle: a turn
        # clockwise in a view with y up and the fighter facing +x.
        angle = lean_at(t)
        if angle:
            hips = tuple((a + b) / 2 for a, b in zip(get(row, "lead_hip"), get(row, "rear_hip")))
            c, s = math.cos(-angle), math.sin(-angle)
            for name in UPPER:
                x, y = get(row, name)
                dx, dy = x - hips[0], y - hips[1]
                put(row, name, (hips[0] + c * dx - s * dy, hips[1] + s * dx + c * dy))
        shoulder = get(row, f"{side}_shoulder")
        rel = fist_from_shoulder(t)
        knuckles = (shoulder[0] + rel[0], shoulder[1] + rel[1])
        # The elbow by two-link inverse kinematics, the hand in line with
        # the forearm: the elbow on the circle about the shoulder and the
        # one about the knuckles, below the line between them.
        lower = fore + hand
        d = max(min(dist(shoulder, knuckles), upper + lower - 1e-9), abs(upper - lower) + 1e-9)
        along = (upper * upper - lower * lower + d * d) / (2 * d)
        across = math.sqrt(max(upper * upper - along * along, 0.0))
        ux, uy = (knuckles[0] - shoulder[0]) / d, (knuckles[1] - shoulder[1]) / d
        elbow = (shoulder[0] + ux * along + uy * across, shoulder[1] + uy * along - ux * across)
        wrist = (elbow[0] + (knuckles[0] - elbow[0]) * fore / lower, elbow[1] + (knuckles[1] - elbow[1]) * fore / lower)
        put(row, f"{side}_elbow", elbow)
        put(row, f"{side}_wrist", wrist)
        put(row, f"{side}_knuckles", knuckles)

    note = [
        f"# Edited by tools/motion/edit_punch.py from {args.input.name} (the user's direction, 2026-12-04: the recorded",
        f"# punch barely straightened the arm and was slow): the {side} fist goes from the fighter's guard straight out",
        f"# to {args.reach:g} of the arm's length on the line to the other fighter's jaw, out in {args.out_seconds:g} s to full reach",
        f"# at {args.peak:g} s, held {args.hold_seconds:g} s, back in {args.back_seconds:g} s, minimum jerk; the elbow and wrist by",
        f"# inverse kinematics; the upper body leaned {args.lean:g} rad forward at the peak. Everything else as recorded.",
    ]
    out = note + notes + [",".join(header)]
    for row in rows:
        out.append(",".join("nan" if not math.isfinite(v) else f"{v:.6f}" for v in row))
    # Unix line endings, as every text file of the project has.
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output}: arm {arm:.3f} (scale {scale:.3f}), guard {guard[0]:.3f},{guard[1]:.3f}, full reach {peak_place[0]:.3f},{peak_place[1]:.3f}")


if __name__ == "__main__":
    main()
