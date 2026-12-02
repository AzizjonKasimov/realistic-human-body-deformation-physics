"""Turn an ACCAD motion-capture recording (C3D) into side-view joints.

ACCAD's Open Motion Project (Ohio State University, CC BY 3.0,
https://accad.osu.edu/research/motion-lab/mocap-system-and-data) recorded a
martial artist's punches at 120 frames a second with Vicon's Plug-in Gait
markers. This reads one recording, works out the joints the game's fighters
use from the markers, turns the body so it punches toward +x, and keeps the
side view (forward and up): the same `keypoints.npz` layout `track.py` writes
for a video, so `retarget.py` reads either.

  .venv_motion\\Scripts\\python.exe -I tools\\motion\\accad.py RECORDING.c3d --out output\\motion\\NAME

Its old files trip the `c3d` package's checks of their analog channels, which
they do not use, so the points are read here straight from the file.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

# Plug-in Gait markers per joint, with how each joint is placed from them.
SIDES = ("left", "right")


def _float(raw: bytes, processor: int) -> float:
    """A 32-bit float in the file's processor format (84 Intel, 85 DEC)."""
    if processor == 85:
        # DEC F: the two 16-bit halves swapped, exponent biased one more,
        # so the IEEE value read from the swapped bytes is four times it.
        swapped = raw[2:4] + raw[0:2]
        return struct.unpack("<f", swapped)[0] / 4.0
    return struct.unpack("<f", raw)[0]


def read_points(path: Path):
    """(labels, rate, points[frames, markers, 3] in mm, with NaN where a
    marker was not seen)."""
    import c3d

    data = path.read_bytes()
    parameter_block = data[0]
    processor = data[(parameter_block - 1) * 512 + 3]
    words = struct.unpack("<256h", data[:512])
    used = words[1]
    analog_total = max(words[2], 0)
    first, last = words[3], words[4]
    scale = _float(data[12:16], processor)
    data_block = words[8]
    rate = _float(data[20:24], processor)

    # The labels come from the parameter section, which the c3d package reads
    # well; only its analog checks fail on these files.
    c3d.Reader._check_metadata = lambda self: None
    with open(path, "rb") as handle:
        labels = [label.strip().split(":")[-1] for label in c3d.Reader(handle).point_labels]
    labels = labels[:used]

    frames = last - first + 1
    is_float = scale < 0
    value = 4 if is_float else 2
    per_frame = used * 4 * value + analog_total * value
    offset = (data_block - 1) * 512
    points = np.full((frames, used, 3), np.nan)
    for f in range(frames):
        start = offset + f * per_frame
        chunk = data[start : start + used * 4 * value]
        if is_float:
            if processor == 85:
                raw = [_float(chunk[i : i + 4], processor) for i in range(0, len(chunk), 4)]
                values = np.asarray(raw, dtype=np.float64).reshape(used, 4)
            else:
                values = np.frombuffer(chunk, dtype="<f4").astype(np.float64).reshape(used, 4)
            xyz, residual = values[:, :3], values[:, 3]
        else:
            values = np.frombuffer(chunk, dtype="<i2").astype(np.float64).reshape(used, 4)
            xyz, residual = values[:, :3] * scale, values[:, 3]
        seen = residual >= 0
        points[f, seen] = xyz[seen]
    return labels, rate, points


def joints_from_markers(labels, points):
    """Joint centres from Plug-in Gait markers, named as Sapiens2 names them
    (plus `neck` and each hand's `knuckles`), in mm."""
    at = {name: points[:, i] for i, name in enumerate(labels)}

    def mean(*names):
        return np.nanmean(np.stack([at[n] for n in names]), axis=0)

    joints = {}
    head = mean("LFHD", "RFHD", "LBHD", "RBHD")
    front = mean("LFHD", "RFHD")
    joints["nose"] = front + (front - head) * 0.6
    joints["left_ear"] = mean("LFHD", "LBHD")
    joints["right_ear"] = mean("RFHD", "RBHD")
    joints["neck"] = mean("C7", "CLAV")
    for side, s in zip(SIDES, "LR"):
        joints[f"{side}_shoulder"] = at[f"{s}SHO"]
        joints[f"{side}_elbow"] = at[f"{s}ELB"]
        joints[f"{side}_wrist"] = mean(f"{s}WRA", f"{s}WRB")
        joints[f"{side}_knuckles"] = at[f"{s}FIN"]
        joints[f"{side}_knee"] = at[f"{s}KNE"]
        joints[f"{side}_ankle"] = at[f"{s}ANK"]
        joints[f"{side}_heel"] = at[f"{s}HEE"]
        # Plug-in Gait's toe marker sits on the second metatarsal's head: the
        # ball of the foot, where the game measures a foot from (drawn as the
        # foot's end, `big_toe`, by `sheet.py`).
        joints[f"{side}_ball"] = at[f"{s}TOE"]
        joints[f"{side}_big_toe"] = at[f"{s}TOE"]
    # Hip joint centres from the pelvis markers (Davis et al. 1991's
    # regression, simplified): from the middle of the two front pelvis
    # markers, back 0.24 and down 0.30 of their distance apart, out to 0.36.
    asis_l, asis_r = at["LFWT"], at["RFWT"]
    psis = mean("LBWT", "RBWT")
    mid = (asis_l + asis_r) / 2
    width = np.linalg.norm(asis_l - asis_r, axis=1, keepdims=True)
    lateral = (asis_l - asis_r) / width
    back = psis - mid
    back -= lateral * np.sum(back * lateral, axis=1, keepdims=True)
    back /= np.linalg.norm(back, axis=1, keepdims=True)
    up = np.cross(lateral, back)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    # Make "up" point up whatever the lab's axes.
    if np.nanmean(np.sum(up * (head - mid), axis=1)) < 0:
        up = -up
    for side, sign in zip(SIDES, (1.0, -1.0)):
        joints[f"{side}_hip"] = mid + width * (0.24 * back - 0.30 * up + sign * 0.36 * lateral)
    return joints


def side_view(joints, punching_hand: str):
    """Turn the joints so the vertical is +y and the punch goes toward +x,
    and keep (forward, up) in mm."""
    stacked = np.stack(list(joints.values()))  # joints x frames x 3
    head = joints["nose"]
    feet = (joints["left_ankle"] + joints["right_ankle"]) / 2
    vertical = np.nanmean(head - feet, axis=0)
    axis_up = int(np.argmax(np.abs(vertical)))
    up_sign = np.sign(vertical[axis_up])
    horizontal = [a for a in range(3) if a != axis_up]
    if punching_hand:
        # Forward: the way the punching fist travels farthest from its start.
        fist = joints[f"{punching_hand}_knuckles"][:, horizontal]
        travel = fist - fist[np.isfinite(fist).all(axis=1)][0]
        far = np.nanargmax(np.linalg.norm(travel, axis=1))
        forward = travel[far] / np.linalg.norm(travel[far])
    else:
        # Forward: the way the face looks over the first half second, for a
        # move with no punch (a step, a block, a duck).
        face = (joints["nose"] - (joints["left_ear"] + joints["right_ear"]) / 2)[:, horizontal]
        seen = face[np.isfinite(face).all(axis=1)][:60]
        forward = seen.mean(axis=0)
        forward /= np.linalg.norm(forward)
    out = {}
    for name, xyz in joints.items():
        h = xyz[:, horizontal]
        out[name] = np.stack([h @ forward, up_sign * xyz[:, axis_up]], axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hand", choices=SIDES, default=None, help="the punching hand (default: from the file name)")
    parser.add_argument("--no-punch", action="store_true", help="a move with no punch: forward is where the face looks")
    args = parser.parse_args()

    labels, rate, points = read_points(args.recording)
    hand = None if args.no_punch else (args.hand or ("left" if "left" in args.recording.stem.lower() else "right"))
    joints = side_view(joints_from_markers(labels, points), hand)
    names = list(joints)
    stacked = np.stack([joints[n] for n in names], axis=1).astype(np.float32)  # frames x joints x 2
    scores = np.isfinite(stacked).all(axis=2).astype(np.float32)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "keypoints.npz",
        points=np.nan_to_num(stacked),
        scores=scores,
        times=np.arange(len(stacked)) / rate,
        frames=np.arange(len(stacked)),
        names=np.asarray(names),
        fps=rate,
        source=str(args.recording),
        model="accad_c3d",
        units="mm, side view: x forward toward the punch, y up",
        hand=hand or "none",
    )
    print(f"{args.recording.name}: {len(stacked)} frames at {rate:g} Hz, {len(names)} joints -> {args.out}")


if __name__ == "__main__":
    main()
