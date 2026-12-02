"""Clean tracked side-view joints into the tracks the game's fighters follow.

Reads a `keypoints.npz` that `track.py` (a video) or `accad.py` (motion
capture) wrote, and writes `tracks.csv`: for every frame, the time in seconds
and each joint's place in body heights, seen from the side with the body
facing +x and y up, measured from the floor under the hips as the clip starts.
Joints are named by side as the game names them, lead and rear (the lead foot
is the one in front in the stance), not left and right.

  .venv_motion\\Scripts\\python.exe -I tools\\motion\\clean.py KEYPOINTS.npz OUT_DIR
      [--from S] [--to S] [--cutoff HZ] [--lead left|right]

What it does, in order:
  - turns image coordinates (y down) to y up, and mirrors a body facing left;
  - fixes frames where a tracker swapped the two sides' labels, which a body
    seen from the side invites (its far limbs are behind its near ones);
  - fills short gaps (up to 0.1 s) where a point was not seen;
  - smooths each joint with a zero-phase low-pass filter (default 10 Hz, at
    most 0.3 of the frame rate), as motion-capture studies of punches do;
  - scales the body so its legs are as long as the fighter's (the hip to the
    knee to the ankle, 0.499 body heights: `profile::THIGH + profile::SHIN`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

GAME_LEG = 0.245 + 0.254  # profile::THIGH + profile::SHIN, body heights
LIMB = ["shoulder", "elbow", "wrist", "knuckles", "hip", "knee", "ankle", "heel", "ball"]
SCORE_FLOOR = 0.3


def load(path: Path):
    data = np.load(path, allow_pickle=False)
    names = [str(n) for n in data["names"]]
    points = data["points"].astype(np.float64)
    scores = data["scores"].astype(np.float64)
    if str(data["model"]) != "accad_c3d":
        points[..., 1] *= -1  # image y grows down
    return names, points, scores, data["times"].astype(np.float64), float(data["fps"])


def raw_joint(names, points, scores, name):
    """frames x 2, NaN where not seen; builds the joints a source lacks."""
    def get(n):
        if n not in names:
            return None
        p = points[:, names.index(n)].copy()
        p[scores[:, names.index(n)] <= SCORE_FLOOR] = np.nan
        return p

    found = get(name)
    if found is not None:
        return found
    side = name.split("_")[0]
    if name.endswith("_knuckles"):
        # Sapiens2 numbers a finger's points from its tip: the knuckle, where
        # the finger meets the hand, is its "third joint".
        fingers = [get(f"{side}_{f}") for f in ("forefinger_third_joint", "middle_finger_third_joint")]
        fingers = [f for f in fingers if f is not None]
        if fingers:
            return np.nanmean(np.stack(fingers), axis=0)
        return get(f"{side}_wrist")
    if name.endswith("_ball"):
        # Sapiens2 marks the big toe's tip; the ball of the foot lies about
        # 0.72 of the way from the heel to it.
        heel, toe = get(f"{side}_heel"), get(f"{side}_big_toe")
        if heel is not None and toe is not None:
            return heel + 0.72 * (toe - heel)
        return None
    if name == "neck":
        a, b = get("left_shoulder"), get("right_shoulder")
        return (a + b) / 2
    if name == "head":
        ears = [e for e in (get("left_ear"), get("right_ear")) if e is not None]
        return np.nanmean(np.stack(ears), axis=0)
    return None


def fill_gaps(track, times, longest=0.1):
    out = track.copy()
    for axis in range(2):
        values = out[:, axis]
        seen = np.isfinite(values)
        if seen.sum() < 2:
            continue
        filled = np.interp(times, times[seen], values[seen])
        # Only gaps up to `longest` seconds are filled.
        gap_start = None
        for i in range(len(values) + 1):
            missing = i < len(values) and not seen[i]
            if missing and gap_start is None:
                gap_start = i
            elif not missing and gap_start is not None:
                inside = 0 < gap_start and i < len(values)
                if inside and times[i] - times[gap_start - 1] <= longest:
                    values[gap_start:i] = filled[gap_start:i]
                gap_start = None
    return out


def unswap(left, right):
    """Swap the two sides' labels on frames where that keeps each side's
    joints nearer where they were a frame before (`left`, `right`: dicts of
    joint name to frames x 2)."""
    frames = len(next(iter(left.values())))
    swapped = 0
    for f in range(1, frames):
        keep = cross = 0.0
        count = 0
        for name in left:
            a0, b0 = left[name][f - 1], right[name][f - 1]
            a1, b1 = left[name][f], right[name][f]
            if not (np.isfinite(a0).all() and np.isfinite(b0).all() and np.isfinite(a1).all() and np.isfinite(b1).all()):
                continue
            keep += np.linalg.norm(a1 - a0) + np.linalg.norm(b1 - b0)
            cross += np.linalg.norm(a1 - b0) + np.linalg.norm(b1 - a0)
            count += 1
        if count >= 3 and cross < 0.6 * keep:
            for name in left:
                left[name][f], right[name][f] = right[name][f].copy(), left[name][f].copy()
            swapped += 1
    return swapped


def smooth(track, rate, cutoff):
    out = track.copy()
    cutoff = min(cutoff, 0.3 * rate)
    b, a = butter(2, cutoff / (rate / 2))
    for axis in range(2):
        values = out[:, axis]
        seen = np.isfinite(values)
        # Filter each run of seen frames on its own.
        start = None
        for i in range(len(values) + 1):
            inside = i < len(values) and seen[i]
            if inside and start is None:
                start = i
            elif not inside and start is not None:
                if i - start > 9:
                    values[start:i] = filtfilt(b, a, values[start:i])
                start = None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keypoints", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--from", dest="start", type=float, default=None)
    parser.add_argument("--to", dest="end", type=float, default=None)
    parser.add_argument("--cutoff", type=float, default=10.0, help="low-pass filter, Hz")
    parser.add_argument("--lead", choices=["left", "right"], default=None, help="the lead side (default: the foot in front)")
    args = parser.parse_args()

    names, points, scores, times, rate = load(args.keypoints)
    keep = np.ones(len(times), bool)
    if args.start is not None:
        keep &= times >= args.start
    if args.end is not None:
        keep &= times <= args.end
    points, scores, times = points[keep], scores[keep], times[keep] - times[keep][0]

    tracks = {"head": raw_joint(names, points, scores, "head"), "neck": raw_joint(names, points, scores, "neck")}
    sides = {"left": {}, "right": {}}
    for side in sides:
        for part in LIMB:
            sides[side][part] = raw_joint(names, points, scores, f"{side}_{part}")
    swaps = unswap(sides["left"], sides["right"])

    # Facing: the nose ahead of the head's middle.
    nose = raw_joint(names, points, scores, "nose")
    facing = np.nanmedian(nose[:, 0] - tracks["head"][:, 0]) if nose is not None else 1.0
    mirror = -1.0 if facing < 0 else 1.0
    for group in (tracks, sides["left"], sides["right"]):
        for name in group:
            group[name] = group[name] * np.array([mirror, 1.0])

    # Lead: the foot in front over the first half second both feet are seen.
    both = np.isfinite(sides["left"]["ankle"][:, 0]) & np.isfinite(sides["right"]["ankle"][:, 0])
    if not both.any():
        raise SystemExit("the feet are never both seen")
    first_seen = times[np.argmax(both)]
    early = both & (times <= first_seen + 0.5)
    lead = args.lead or (
        "left"
        if np.nanmean(sides["left"]["ankle"][early, 0]) > np.nanmean(sides["right"]["ankle"][early, 0])
        else "right"
    )
    rear = "right" if lead == "left" else "left"
    for part in LIMB:
        tracks[f"lead_{part}"] = sides[lead][part]
        tracks[f"rear_{part}"] = sides[rear][part]

    for name in tracks:
        tracks[name] = smooth(fill_gaps(tracks[name], times), rate, args.cutoff)

    # Scale by the legs; measure from the floor under the hips at the start.
    legs = []
    for side in ("lead", "rear"):
        thigh = np.linalg.norm(tracks[f"{side}_hip"] - tracks[f"{side}_knee"], axis=1)
        shin = np.linalg.norm(tracks[f"{side}_knee"] - tracks[f"{side}_ankle"], axis=1)
        legs.append(np.nanmedian(thigh + shin))
    scale = GAME_LEG / np.nanmean(legs)
    hips = (tracks["lead_hip"] + tracks["rear_hip"]) / 2
    floor = np.nanmin([np.nanmin(tracks[f"{s}_{p}"][:, 1]) for s in ("lead", "rear") for p in ("heel", "ball", "ankle")])
    # Across from where the hips stand over the first half second they are
    # seen (a tracker can see the feet frames before it is sure of the hips).
    hips_seen = np.isfinite(hips[:, 0])
    first_hips = times[np.argmax(hips_seen)]
    origin = np.array([np.nanmean(hips[hips_seen & (times <= first_hips + 0.5), 0]), floor])
    for name in tracks:
        tracks[name] = (tracks[name] - origin) * scale

    args.out.mkdir(parents=True, exist_ok=True)
    order = ["head", "neck"] + [f"{s}_{p}" for s in ("lead", "rear") for p in LIMB]
    header = ["time"] + [f"{n}_{axis}" for n in order for axis in "xy"]
    rows = np.column_stack([times] + [tracks[n] for n in order])
    np.savetxt(args.out / "tracks.csv", rows, delimiter=",", header=",".join(header), comments="", fmt="%.5f")
    print(
        f"{len(times)} frames over {times[-1]:.2f} s at {rate:g} fps; lead {lead}, "
        f"{'mirrored, ' if mirror < 0 else ''}{swaps} frames' sides swapped back, "
        f"scaled by {scale:.6f} -> {args.out / 'tracks.csv'}"
    )


if __name__ == "__main__":
    main()
