"""Bends a recording's knees the way a knee bends: a knee bent backward is
mirrored across the line from its hip to its ankle, so that it bends forward
as far, the thigh and the shin keeping their lengths and the hip and the
ankle staying where they were.

    python tools/motion/fix_knees.py IN.csv OUT.csv [--why TEXT]

The recorded person's rear knee bent backward in the side view, by up to 17
degrees in the jab, 14 in the cross and 9 in stepping back (2026-12-05): a
person's knee does not bend that way and the fighter's cannot (it stops 2
degrees past straight). It is most likely the side view of a leg turned
out, as a boxer's rear leg is: a knee bending forward and out, flattened
into the side view, can land behind the line from hip to ankle. The user,
reviewing the recordings: "the back leg knee is like can move into
directions that our character cannot", and for stepping back, "could you
edit that as well?".

The fighter laid with a recording (`Recording::pose_at`) builds its own
knees from where the hips and feet are, so this changes what the recording
shows, not what the style judge is shown. It reads IN and writes OUT, with a
note of the edit above the old notes, nothing else; IN and OUT may be the
same file.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def bend(hip, knee, ankle) -> float:
    """How far the knee bends, in degrees: negative forward (the knee ahead
    of the line from hip to ankle, facing +x), positive backward."""
    t = (knee[0] - hip[0], knee[1] - hip[1])
    s = (ankle[0] - knee[0], ankle[1] - knee[1])
    return math.degrees(math.atan2(t[0] * s[1] - t[1] * s[0], t[0] * s[0] + t[1] * s[1]))


def mirrored(point, a, b):
    """`point` mirrored across the line through `a` and `b`."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    if length < 1e-12:
        return point
    along = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length
    foot = (a[0] + along * dx, a[1] + along * dy)
    return (2 * foot[0] - point[0], 2 * foot[1] - point[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--why", default="")
    args = parser.parse_args()

    lines = args.input.read_text(encoding="utf-8").splitlines()
    notes = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line.strip() and not line.startswith("#")]
    header = body[0].split(",")
    col = {name: i for i, name in enumerate(header)}
    rows = [[float(v) if v.strip() not in ("", "nan") else math.nan for v in line.split(",")] for line in body[1:]]
    changed = []
    for side in ("lead", "rear"):
        count, most = 0, 0.0
        for row in rows:
            get = lambda joint: (row[col[f"{side}_{joint}_x"]], row[col[f"{side}_{joint}_y"]])
            hip, knee, ankle = get("hip"), get("knee"), get("ankle")
            if not all(math.isfinite(v) for v in (*hip, *knee, *ankle)):
                continue
            backward = bend(hip, knee, ankle)
            if backward > 0.0:
                fixed = mirrored(knee, hip, ankle)
                row[col[f"{side}_knee_x"]], row[col[f"{side}_knee_y"]] = fixed
                count += 1
                most = max(most, backward)
        if count:
            changed.append(f"the {side} knee on {count} of {len(rows)} moments, by up to {most:.1f} degrees")
    if changed:
        note = [
            f"# Knees edited by tools/motion/fix_knees.py (2026-12-05): a knee bent backward ({'; '.join(changed)}), "
            "which a person's knee does not do and the fighter's cannot, mirrored across the line from hip to ankle to bend "
            f"forward as far: most likely the side view of a leg turned out.{(' ' + args.why) if args.why else ''}"
        ]
        notes = note + notes
    out = notes + [",".join(header)]
    for row in rows:
        out.append(",".join("nan" if not math.isfinite(v) else f"{v:.6f}" for v in row))
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.input.name}: {'; '.join(changed) if changed else 'no knee bent backward'} -> {args.output}")


if __name__ == "__main__":
    main()
