"""Find every punch in cleaned tracks and measure how it was thrown.

Reads the `tracks.csv` that `clean.py` writes (body heights, side view, the
body facing +x) and lists each punch: a fist's reach past its shoulder that
peaks well out, taken as the moment it lands. For each, the things coaches and
studies judge a straight punch by:

  fist     its fastest speed on the way out (m/s, the body 1.75 m tall);
           boxers' crosses peak at 7.75 and jabs 6.76 (Wan and Liu 2026)
  hips     how far the hips went forward over the 0.4 s before it landed
           (cm), and when they went fastest (ms before it landed); a
           boxer's rear leg pushes about 170 ms before a cross lands
           (Lenetsky et al. 2020)
  head     how far the head went forward (cm), and how far it ends past the
           lead knee (cm): "head leaned forward" is a fault (AIBA coaches'
           manual, page 40)
  heel     how far the rear heel rose (cm): a cross turns on the rear foot
  turn     how far the rear shoulder came forward of the lead one (cm)
  guard    how far the other hand's knuckles are from the head (cm) as it
           lands: the other hand stays at the chin
  elbow    the punching elbow's angle as it lands (degrees, 180 straight)
  back     how long the fist took to come halfway back (ms)

  .venv_motion\\Scripts\\python.exe -I tools\\motion\\punches.py TRACKS.csv [--min-reach BH] [--hand lead|rear]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HEIGHT_M = 1.75


def load(path: Path):
    header = path.read_text().splitlines()[0].split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    column = {name: i for i, name in enumerate(header)}
    times = data[:, 0]

    def joint(name):
        return data[:, [column[f"{name}_x"], column[f"{name}_y"]]]

    return times, joint


def angle_at(a, b, c):
    u, v = a - b, c - b
    cos = np.sum(u * v, axis=-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("--min-reach", type=float, default=0.25, help="body heights past the shoulder a fist must reach")
    parser.add_argument("--hand", choices=["lead", "rear"], default=None)
    args = parser.parse_args()

    times, joint = load(args.tracks)
    rate = 1.0 / np.median(np.diff(times))
    cm = HEIGHT_M * 100
    hips = (joint("lead_hip") + joint("rear_hip")) / 2
    head = joint("head")
    rows = []
    for hand in ("lead", "rear"):
        if args.hand and hand != args.hand:
            continue
        other = "rear" if hand == "lead" else "lead"
        fist = joint(f"{hand}_knuckles")
        shoulder = joint(f"{hand}_shoulder")
        reach = fist[:, 0] - shoulder[:, 0]
        speed = np.gradient(fist[:, 0], times) * HEIGHT_M
        half = max(2, int(round(0.15 * rate)))
        for i in range(half, len(times) - half):
            if not np.isfinite(reach[i]) or reach[i] < args.min_reach:
                continue
            window = reach[i - half : i + half + 1]
            if reach[i] < np.nanmax(window) or np.isnan(window).any():
                continue
            before = max(0, i - int(round(0.4 * rate)))
            out = slice(before, i + 1)
            # The fist's way out began where it last sat back near its guard.
            start = before + int(np.nanargmin(reach[out]))
            hips_v = np.gradient(hips[:, 0], times)
            j_hips = start + int(np.nanargmax(hips_v[start : i + 1])) if i > start else i
            heel = joint("rear_heel")[:, 1]
            back = None
            for k in range(i, min(len(times), i + int(rate))):
                if reach[k] < reach[start] + 0.5 * (reach[i] - reach[start]):
                    back = (times[k] - times[i]) * 1000
                    break
            rows.append(
                dict(
                    t=times[i],
                    hand=hand,
                    reach=reach[i],
                    fist=np.nanmax(speed[start : i + 1]),
                    hips=(hips[i, 0] - hips[start, 0]) * cm,
                    hips_ms=(times[i] - times[j_hips]) * 1000,
                    head=(head[i, 0] - head[start, 0]) * cm,
                    past_knee=(head[i, 0] - joint("lead_knee")[i, 0]) * cm,
                    heel=(heel[i] - heel[start]) * cm,
                    turn=((joint("rear_shoulder")[i, 0] - joint("lead_shoulder")[i, 0]) - (joint("rear_shoulder")[start, 0] - joint("lead_shoulder")[start, 0])) * cm,
                    guard=np.linalg.norm(joint(f"{other}_knuckles")[i] - head[i]) * cm,
                    elbow=angle_at(shoulder[i], joint(f"{hand}_elbow")[i], joint(f"{hand}_wrist")[i]),
                    out_ms=(times[i] - times[start]) * 1000,
                    back=back,
                )
            )
    rows.sort(key=lambda r: r["t"])
    print(f"{args.tracks}: {len(rows)} punches ({rate:.0f} frames a second)")
    print("   time hand  reach  fist m/s  out ms  hips cm (fastest ms before)  head cm  past knee  heel cm  turn cm  guard cm  elbow  back ms")
    for r in rows:
        back = f"{r['back']:6.0f}" if r["back"] is not None else "     -"
        print(
            f"{r['t']:7.2f} {r['hand']:4}  {r['reach']:5.2f}  {r['fist']:7.1f}  {r['out_ms']:6.0f}  "
            f"{r['hips']:6.1f} ({r['hips_ms']:4.0f})            {r['head']:6.1f}  {r['past_knee']:8.1f}  "
            f"{r['heel']:6.1f}  {r['turn']:6.1f}  {r['guard']:7.1f}  {r['elbow']:5.0f}  {back}"
        )


if __name__ == "__main__":
    main()
