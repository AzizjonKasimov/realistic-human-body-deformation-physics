"""Edits a recording's timing: keeps part of it, plays a stretch of it faster,
and plays it all faster, then writes it sixty times a second again.

    python tools/motion/edit_timing.py IN.csv OUT.csv --keep FROM TO
        [--squeeze FROM TO TIMES] [--speed TIMES] [--why TEXT]

The user's directions (2026-12-05, reviewing the recordings the AI then
learned its style from): train on the punches alone, not on the recorded boxer
standing in his guard before them; leave out the end of stepping forward,
where he stops and stands up; and step faster, as fast as real boxers do.
`--keep` cuts the take to FROM-TO seconds; `--squeeze` plays FROM-TO (in the
take's own seconds) TIMES as fast, the rest as it was; `--speed` plays the
whole take TIMES as fast. Every joint is read between the recorded moments
by straight lines, and the take written from 0 s a sixtieth of a second at
a time, as `tools/motion/clean.py` writes it, with a note of the edit above
the old notes (`--why` adds a reason to it). It reads IN and writes OUT,
nothing else; IN and OUT may be the same file.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def read(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    notes = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line.strip() and not line.startswith("#")]
    header = body[0].split(",")
    rows = [[float(v) if v.strip() not in ("", "nan") else math.nan for v in line.split(",")] for line in body[1:]]
    return notes, header, rows


def at(rows, seconds: float) -> list:
    """Every column at `seconds` of the take, between its two nearest
    recorded moments."""
    times = [row[0] for row in rows]
    if seconds <= times[0]:
        return list(rows[0])
    if seconds >= times[-1]:
        return list(rows[-1])
    lo, hi = 0, len(times) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if times[mid] <= seconds:
            lo = mid
        else:
            hi = mid
    a, b = rows[lo], rows[hi]
    share = (seconds - times[lo]) / max(times[hi] - times[lo], 1e-12)
    return [x + (y - x) * share for x, y in zip(a, b)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep", type=float, nargs=2, metavar=("FROM", "TO"), required=True)
    parser.add_argument("--squeeze", type=float, nargs=3, metavar=("FROM", "TO", "TIMES"))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--why", default="")
    args = parser.parse_args()

    notes, header, rows = read(args.input)
    start, end = args.keep
    squeeze = args.squeeze or (start, start, 1.0)

    def new_time(old: float) -> float:
        """Where moment `old` of the take lands in the edited one."""
        a, b, times = squeeze
        if old <= a:
            t = old - start
        elif old <= b:
            t = (a - start) + (old - a) / times
        else:
            t = (a - start) + (b - a) / times + (old - b)
        return t / args.speed

    def old_time(new: float) -> float:
        """`new_time` the other way, by bisection: it only grows."""
        lo, hi = start, end
        for _ in range(60):
            mid = (lo + hi) / 2
            if new_time(mid) < new:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    length = new_time(end)
    count = int(math.floor(length * 60 + 1e-6))
    out_rows = []
    for frame in range(count + 1):
        seconds = frame / 60
        row = at(rows, old_time(seconds))
        row[0] = seconds
        out_rows.append(row)

    parts = [f"cut to {start:g}-{end:g} s of the take before"]
    if args.squeeze:
        parts.append(f"its {squeeze[0]:g}-{squeeze[1]:g} s played {squeeze[2]:g} times as fast")
    if args.speed != 1.0:
        parts.append(f"all of it played {args.speed:g} times as fast")
    note = [
        f"# Timing edited by tools/motion/edit_timing.py (2026-12-05): {', '.join(parts)}, "
        f"{length:.3f} s long, written sixty times a second.{(' ' + args.why) if args.why else ''}"
    ]
    out = note + notes + [",".join(header)]
    for row in out_rows:
        out.append(",".join("nan" if not math.isfinite(v) else f"{v:.6f}" for v in row))
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"{args.input.name}: {', '.join(parts)} -> {args.output} ({length:.3f} s, {len(out_rows)} moments)")


if __name__ == "__main__":
    main()
