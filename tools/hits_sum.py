"""Adds up the parts of the read-out print_fists_in_heads (RP_ROWS=1) and sets
its variants side by side: whether fists that land on a head stay outside it,
how they push it, and what a change of that must leave alone.

    python tools/hits_sum.py "NAME=FILE[,FILE...]" ["NAME=..."]

Each FILE is what one part printed (`readout.txt` of `cloud_readout.ps1`, or a
local run's output): its lines `P,...`, one a punch counted on a head, `F,...`,
one a fight, and `B,...`, one a blow. Counts are given for 100 fights, so runs of
other lengths compare. FILE@one+two takes only the lines print_same_punches printed
for the experiments one,two, and FILE@ those for none. Reads the files, prints, changes nothing.
"""

import glob
import math
import sys


def read(files):
    punches, fights, blows, hands = [], [], [], []
    # FILE@NAMES: the lines `print_same_punches` printed for one set of experiments.
    files = [file.split("@", 1) if "@" in file else [file, None] for file in files]
    for pattern, names in files:
        for file in glob.glob(pattern) or [pattern]:
            for line in open(file, encoding="utf-8", errors="replace"):
                if names is not None:
                    if not line.startswith(names.replace("+", ",") + "|"):
                        continue
                    line = line.split("|", 1)[1]
                cells = line.strip().split(",")
                if line.startswith("P,") and len(cells) in (18, 22):
                    punches.append(cells)
                elif line.startswith("F,") and len(cells) == 8:
                    fights.append([int(cell) for cell in cells[2:]])
                elif line.startswith("B,") and len(cells) == 4:
                    blows.append([float(cell) for cell in cells[2:]])
                elif line.startswith("H,") and len(cells) == 7:
                    hands.append((int(cells[4]), float(cells[5]), cells[6]))
    return punches, fights, blows, hands


def mean(values):
    values = list(values)
    return sum(values) / max(len(values), 1)


def at(values, share):
    values = sorted(values)
    return values[round((len(values) - 1) * share)] if values else math.nan


def steps(punches, column, step):
    cells = [punch[column].split(";") for punch in punches]
    return mean(float(cell[step]) for cell in cells if step < len(cell) and cell[step])


def seen_rows(punches):
    """How deep the fist is drawn inside the head, and inside the neck and the trunk
    below it (what counts for punches to the body, RP_STRUCK=body); the first runs of
    2026-12-27 did not measure it."""
    labels = ["seen in the head 2 cm or more", "  3 cm or more", "  4 cm or more", "  6 cm or more",
              "  its deepest, on average, cm", "  3 cm or more for, ms", "seen in the trunk 4 cm or more",
              "  8 cm or more"]
    if not punches or any(len(punch) < 22 for punch in punches):
        return [(label, "-") for label in labels]
    seen = [float(punch[18]) for punch in punches]
    share = lambda least, values=seen: f"{100.0 * mean(1.0 if v >= least else 0.0 for v in values):.1f}%"
    return list(zip(labels, [
        share(2.0), share(3.0), share(4.0), share(6.0), f"{mean(seen):.2f}",
        f"{mean(float(punch[19]) for punch in punches):.1f}",
        *(share(least, [float(punch[20]) for punch in punches]) for least in (4.0, 8.0)),
    ]))


def table(name, punches, fights, blows, hands):
    number = lambda column: [float(punch[column]) for punch in punches]
    share = lambda values: 100.0 * mean(1.0 if value else 0.0 for value in values)
    hundred = 100.0 / max(len(fights), 1)
    count = lambda column: sum(fight[column] for fight in fights) * hundred
    deep, inside, bounced, thrown, turned = (number(c) for c in (5, 6, 10, 11, 12))
    rows = [
        ("fights", f"{len(fights)}"),
        ("punches followed", f"{len(punches) * hundred:.0f}"),
        ("  landing at, m/s", f"{mean(number(4)):.2f}"),
        ("fist 1 cm or more in the skull", f"{share(d >= 1.0 for d in deep):.1f}%"),
        ("  2 cm or more", f"{share(d >= 2.0 for d in deep):.1f}%"),
        ("  3 cm or more", f"{share(d >= 3.0 for d in deep):.1f}%"),
        ("  at most, cm", f"{max(deep, default=0):.1f}"),
        ("half the fist or more in it", f"{share(s >= 0.5 for s in inside):.1f}%"),
        ("through the head", f"{share(p[7] == '1' for p in punches):.1f}%"),
        *seen_rows(punches),
        ("on the face, ms", f"{mean(number(9)):.0f}"),
        ("flung back at 1 m/s or more", f"{share(b >= 1.0 for b in bounced):.0f}%"),
        ("  at 3 m/s or more", f"{share(b >= 3.0 for b in bounced):.0f}%"),
        ("head thrown, cm", f"{mean(thrown):.1f}"),
        ("  5 cm or more", f"{share(t >= 5.0 for t in thrown):.0f}%"),
        ("  10 cm or more", f"{share(t >= 10.0 for t in thrown):.0f}%"),
        ("turning changed by the hit, rad/s", f"{mean(turned):.1f}"),
        ("  at 90%", f"{at(turned, 0.9):.1f}"),
        ("  17 or more (half a knockout)", f"{share(t >= 17.0 for t in turned):.0f}%"),
        ("  its peak, rad/s", f"{mean(number(14)):.1f}"),
        ("  again after the hit", f"{mean(number(13)):.1f}"),
        ("dazed", f"{count(0):.0f}"),
        ("knocked out", f"{count(1):.0f}"),
        ("fell with no knockout", f"{count(2):.0f}"),
        ("fibers torn: the arms' skin", f"{count(3):.0f}"),
        ("  all skin", f"{count(4):.0f}"),
        ("  muscle", f"{count(5):.0f}"),
        ("a hand seen 3 cm or more in a head", f"{len(hands) * hundred:.0f}"),
        *[(f"  its arm {doing}", f"{sum(hand[2] == doing for hand in hands) * hundred:.0f}")
          for doing in ("landed", "punching", "coming back", "beside")],
        ("  6 cm or more", f"{sum(hand[1] >= 6.0 for hand in hands) * hundred:.0f}"),
        ("  for, ms in all", f"{sum(hand[0] for hand in hands) * 1000 / 60 * hundred:.0f}"),
        ("a blow gives, N s", f"{mean(b[0] for b in blows):.2f}" if blows else "-"),
        ("  its fist gave up", f"{mean(b[1] for b in blows):.2f}" if blows else "-"),
    ]
    for step in (0, 1, 2, 3, 4, 6, 8):
        rows.append((f"{step} steps on: in the skull, cm", f"{steps(punches, 15, step):.2f}"))
    for step in (0, 1, 2, 3, 4, 6, 8):
        rows.append((f"{step} steps on: fist, head, m/s", f"{steps(punches, 16, step):.2f}, {steps(punches, 17, step):.2f}"))
    return name, rows


def main():
    if len(sys.argv) < 2 or any("=" not in given for given in sys.argv[1:]):
        sys.exit(__doc__)
    tables = []
    for given in sys.argv[1:]:
        name, files = given.split("=", 1)
        tables.append(table(name, *read(files.split(","))))
    widths = [max(len(name), *(len(value) for _, value in rows)) for name, rows in tables]
    print(f"{'':<36}" + "  ".join(f"{name:>{width}}" for (name, _), width in zip(tables, widths)))
    for at_row, (label, _) in enumerate(tables[0][1]):
        cells = [f"{rows[at_row][1]:>{width}}" for (_, rows), width in zip(tables, widths)]
        print(f"{label:<36}" + "  ".join(cells))
    print("counts are for 100 fights of 20 s")


if __name__ == "__main__":
    main()
