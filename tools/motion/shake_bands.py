"""Which frequencies carry a fighter's shake, and whether its lower back bends
because its pelvis rocks under it, from a fight's step-by-step series
(`print_still_shake` with `RP_SERIES=FILE`, the left fighter, 60 steps a
second): `python tools/motion/shake_bands.py FILE [FILE ...]` (the motion
venv's Python, for numpy).

For each file, over the stretches the fighter stood (two seconds or more):

- each of the lower back's, the mid spine's and the lead hip's turns'
  shares of the shake as the read-outs measure it (`print_still_shake`,
  `print_punch_reach_and_shake`: the second difference of a joint's turn
  read a thirtieth of a second apart), by band: the turn's power spectrum
  (Welch's method, detrended windows of 64 steps) weighed by how strongly
  that second difference answers each frequency, 16 sin^4(pi f / 30);
- by band, how hard the pelvis tips (its angle in the window) and the lower
  back bends (its turn), as the root of each one's acceleration's power,
  how closely the bend goes with the tipping (coherence, 0 to 1) and how
  many degrees the lower back bends a degree the pelvis tips. A trunk that
  stays where it is while the pelvis rocks under it bends a degree a
  degree.

- when that tipping comes: just after an end of a foot lands or lifts (from
  a step before to 0.1 s after), and while both feet stand, each against the
  share of the steps it is.

Found with it (2026-12-07, joints15's AI and its 5-minute continuations):
the trunk's shake is spread from 2 to 30 Hz, a third of it 2 to 6 Hz and a
third 6 to 15; above 2 to 4 Hz the lower back bends with the pelvis's
tipping nearly one for one; muscles that change their pull slower or
follow the AI's aims late (`muscle_rise`, and `muscle_lag`, a setting then) halved the part
from 15 to 30 Hz and left the rest as it was; and the pelvis rocks all the
time, only 1.2 to 1.8 times as hard just after a foot lands or lifts and as
hard with both feet down, so it is not the feet's landings.
"""

import csv
import sys

import numpy as np

STEP = 1.0 / 60.0
WINDOW = 64
BANDS = [(0.5, 2), (2, 4), (4, 6), (6, 10), (10, 15), (15, 30)]


def load(path):
    with open(path, newline="") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def stood(rows, least=2 * WINDOW):
    """The stretches of rows in which the fighter was not down."""
    out, run = [], []
    for row in rows:
        if row["down"]:
            if len(run) >= least:
                out.append(run)
            run = []
        else:
            run.append(row)
    if len(run) >= least:
        out.append(run)
    return out


def spectra(pieces, columns):
    """Each column's power spectrum and each pair's cross spectrum, over
    half-overlapping detrended Hann windows of the pieces."""
    window = np.hanning(WINDOW)
    sums, count = {}, 0
    for piece in pieces:
        series = {column: np.array([row[column] for row in piece]) for column in columns}
        for start in range(0, len(piece) - WINDOW + 1, WINDOW // 2):
            parts = {}
            for column, values in series.items():
                part = values[start:start + WINDOW]
                part = part - np.linspace(part[0], part[-1], WINDOW)
                parts[column] = np.fft.rfft(part * window)
            for a in columns:
                for b in columns:
                    value = parts[a] * np.conj(parts[b])
                    sums[(a, b)] = value if (a, b) not in sums else sums[(a, b)] + value
            count += 1
    return np.fft.rfftfreq(WINDOW, STEP), {key: value / max(count, 1) for key, value in sums.items()}


def report(path):
    rows = load(path)
    pieces = stood(rows)
    print(f"== {path}: {len(rows)} steps, {sum(len(piece) for piece in pieces)} of them in stretches stood")
    if not pieces:
        return
    columns = ["pelvis", "back", "mid", "lead_hip_turn"]
    columns = [column for column in columns if column in rows[0]]
    freqs, s = spectra(pieces, columns)
    read = 16.0 * np.sin(np.pi * freqs / 30.0) ** 4
    picks = [((freqs >= low) & (freqs < high)) for low, high in BANDS]
    print("  shares of the shake as read a thirtieth of a second apart, by band: "
          + ", ".join(f"{low}-{high} Hz" for low, high in BANDS))
    for column, name in [("back", "lower back"), ("mid", "mid spine"), ("lead_hip_turn", "lead hip")]:
        if column not in columns:
            continue
        seen = np.real(s[(column, column)]) * read
        shares = [seen[pick].sum() / seen.sum() for pick in picks]
        print(f"    {name:10} " + ", ".join(f"{100 * share:3.0f}%" for share in shares))
    accel = (2 * np.pi * freqs) ** 4
    print("  the pelvis's tipping against the lower back's bending, by band:")
    for (low, high), pick in zip(BANDS, picks):
        pp = np.real(s[("pelvis", "pelvis")][pick])
        bb = np.real(s[("back", "back")][pick])
        pb = s[("pelvis", "back")][pick]
        coherence = np.abs(pb.sum()) ** 2 / (pp.sum() * bb.sum())
        gain = np.abs(pb.sum()) / pp.sum()
        print(f"    {low:>4}-{high:<2} Hz: tipping {np.sqrt((pp * accel[pick]).sum()):8.0f}, bending {np.sqrt((bb * accel[pick]).sum()):8.0f}"
              f" (acceleration, relative units); coherence {coherence:.2f}, {gain:.2f} degrees of bend a degree of tipping")
    where_it_rocks(pieces)


def band_passed(values, low=2.0, high=15.0):
    """`values` with only its `low` to `high` Hz part kept."""
    spectrum = np.fft.rfft(values - values.mean())
    freqs = np.fft.rfftfreq(len(values), STEP)
    spectrum[(freqs < low) | (freqs > high)] = 0.0
    return np.fft.irfft(spectrum, len(values))


def where_it_rocks(pieces):
    """When the pelvis's 2 to 15 Hz tipping comes: its acceleration squared
    from a step before to 0.1 s after an end of a foot comes down onto the
    floor or lifts off it, and while both feet stand, each against the
    share of the steps it is."""
    energy, marks = [], {"just after a foot lands": [], "just after a foot lifts": [], "both feet down": []}
    seconds, lands, lifts = 0.0, 0, 0
    for piece in pieces:
        n = len(piece)
        seconds += n * STEP
        pelvis = np.array([row["pelvis"] for row in piece])
        accel = np.zeros(n)
        accel[1:-1] = pelvis[2:] - 2 * pelvis[1:-1] + pelvis[:-2]
        energy.append(band_passed(accel) ** 2)
        landed, lifted = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        for side in ["lead", "rear"]:
            up = np.array([row[f"{side}_lifted"] for row in piece])
            for i in range(1, n):
                if up[i] < up[i - 1]:
                    landed[max(0, i - 1):min(n, i + 6)] = True
                    lands += 1
                elif up[i] > up[i - 1]:
                    lifted[max(0, i - 1):min(n, i + 6)] = True
                    lifts += 1
        marks["just after a foot lands"].append(landed)
        marks["just after a foot lifts"].append(lifted)
        marks["both feet down"].append(np.array([row["lead_lifted"] < 2 and row["rear_lifted"] < 2 for row in piece]))
    energy = np.concatenate(energy)
    print(f"  where the pelvis's 2-15 Hz tipping comes ({lands / seconds:.1f} ends of feet landing and {lifts / seconds:.1f} lifting a second):")
    for name, parts in marks.items():
        mark = np.concatenate(parts)
        print(f"    {name:24} {100 * mark.mean():3.0f}% of the steps, {100 * energy[mark].sum() / energy.sum():3.0f}% of it"
              f" ({energy[mark].mean() / energy.mean():.2f} times as hard as on average)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        report(path)
