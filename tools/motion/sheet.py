"""Draw tracked side-view joints as stick figures: a sheet of frames, or a film.

Reads a `keypoints.npz` that `track.py` (a video, image pixels with y down) or
`accad.py` (motion capture, mm with y up) wrote, and draws the body seen from
the side, facing right, the near (rear) limbs in front:

  .venv_motion\\Scripts\\python.exe tools\\motion\\sheet.py KEYPOINTS.npz OUT.png
      [--from S] [--to S] [--every SECONDS] [--cols N] [--film OUT.mp4 [--slow K]]
      [--lead left|right] [--flip]

Each frame is labelled with its time from --from, so a sheet shows the order
the body moves in. `--flip` mirrors a body that faces left. `--film` writes a
video at real speed, or K times slower with --slow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

LINKS = [
    ("nose", "neck"),
    ("neck", "{s}_shoulder"),
    ("{s}_shoulder", "{s}_elbow"),
    ("{s}_elbow", "{s}_wrist"),
    ("{s}_wrist", "{s}_knuckles"),
    ("neck", "{s}_hip"),
    ("{s}_hip", "{s}_knee"),
    ("{s}_knee", "{s}_ankle"),
    ("{s}_ankle", "{s}_heel"),
    ("{s}_heel", "{s}_big_toe"),
    ("{s}_ankle", "{s}_big_toe"),
]
NEAR = (60, 150, 255)  # the rear limbs, nearer the camera (BGR)
FAR = (255, 170, 70)  # the lead limbs, behind the trunk
TRUNK = (225, 225, 225)


def load(path: Path):
    data = np.load(path, allow_pickle=False)
    names = [str(n) for n in data["names"]]
    points = data["points"].astype(np.float64)
    scores = data["scores"].astype(np.float64)
    model = str(data["model"]) if "model" in data else ""
    if model != "accad_c3d":
        points = points.copy()
        points[..., 1] *= -1  # image y grows down
    return names, points, scores, data["times"].astype(np.float64)


def joint(names, points, scores, name, frame, floor=0.3):
    """A joint's place in one frame, building `neck` and `knuckles` from
    other points when the source lacks them; None if not seen."""
    if name in names:
        i = names.index(name)
        if scores[frame, i] > floor:
            return points[frame, i]
        return None
    if name == "neck":
        a = joint(names, points, scores, "left_shoulder", frame, floor)
        b = joint(names, points, scores, "right_shoulder", frame, floor)
        return None if a is None or b is None else (a + b) / 2
    if name.endswith("_knuckles"):
        side = name.split("_")[0]
        found = [
            joint(names, points, scores, f"{side}_{f}", frame, floor)
            for f in ("forefinger_third_joint", "middle_finger_third_joint")
        ]
        found = [p for p in found if p is not None]
        if found:
            return np.mean(found, axis=0)
        return joint(names, points, scores, f"{side}_wrist", frame, floor)
    return None


def figure(names, points, scores, frame, lead):
    rear = "right" if lead == "left" else "left"
    lines = []
    for side, color in ((lead, FAR), (None, TRUNK), (rear, NEAR)):
        for a, b in LINKS:
            if ("{s}" in a or "{s}" in b) and side is None:
                continue
            if "{s}" not in a and "{s}" not in b and side is not None:
                continue
            pa = joint(names, points, scores, a.format(s=side), frame)
            pb = joint(names, points, scores, b.format(s=side), frame)
            if pa is not None and pb is not None:
                lines.append((pa, pb, TRUNK if ("{s}" not in b and "{s}" not in a) else color))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keypoints", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--from", dest="start", type=float, default=None)
    parser.add_argument("--to", dest="end", type=float, default=None)
    parser.add_argument("--every", type=float, default=1 / 30, help="seconds between drawn frames")
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--cell", type=int, default=260, help="pixels a frame is drawn in")
    parser.add_argument("--lead", choices=["left", "right"], default="left", help="the lead (front) hand: left for orthodox")
    parser.add_argument("--flip", action="store_true", help="mirror a body that faces left")
    parser.add_argument("--film", type=Path, default=None)
    parser.add_argument("--slow", type=float, default=1.0)
    args = parser.parse_args()

    names, points, scores, times = load(args.keypoints)
    if args.flip:
        points = points.copy()
        points[..., 0] *= -1
    start = times[0] if args.start is None else args.start
    end = times[-1] if args.end is None else args.end
    chosen, next_time = [], start
    for f, t in enumerate(times):
        if start <= t <= end and t + 1e-9 >= next_time:
            chosen.append(f)
            next_time = t + args.every
    if not chosen:
        raise SystemExit("no frames in that time")

    # One scale and floor for every frame, so the body's moves read as moves.
    seen = []
    for f in chosen:
        for a, b, _ in figure(names, points, scores, f, args.lead):
            seen += [a, b]
    seen = np.asarray(seen)
    low, high = seen.min(axis=0), seen.max(axis=0)
    span = max(high[0] - low[0], high[1] - low[1]) * 1.1
    centre = (low + high) / 2

    def to_pixels(p, size):
        x = (p[0] - centre[0]) / span * size + size / 2
        y = size / 2 - (p[1] - centre[1]) / span * size
        return int(round(x)), int(round(y))

    def draw_frame(f, size):
        image = np.full((size, size, 3), 24, np.uint8)
        floor_y = to_pixels((0, low[1]), size)[1]
        cv2.line(image, (0, floor_y), (size, floor_y), (70, 70, 70), 1)
        for a, b, color in figure(names, points, scores, f, args.lead):
            cv2.line(image, to_pixels(a, size), to_pixels(b, size), color, max(2, size // 90), cv2.LINE_AA)
        label = f"{(times[f] - start) * 1000:.0f} ms"
        cv2.putText(image, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return image

    cells = [draw_frame(f, args.cell) for f in chosen]
    rows = (len(cells) + args.cols - 1) // args.cols
    sheet = np.full((rows * args.cell, args.cols * args.cell, 3), 24, np.uint8)
    for k, cell in enumerate(cells):
        r, c = divmod(k, args.cols)
        sheet[r * args.cell : (r + 1) * args.cell, c * args.cell : (c + 1) * args.cell] = cell
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)
    print(f"{len(chosen)} frames from {start:.3f} s to {end:.3f} s -> {args.out}")

    if args.film:
        frames = [f for f, t in enumerate(times) if start <= t <= end]
        rate = 1.0 / np.median(np.diff(times)) / args.slow
        writer = cv2.VideoWriter(str(args.film), cv2.VideoWriter_fourcc(*"mp4v"), min(rate, 60.0), (480, 480))
        step = max(1, int(round(rate / 60.0)))
        for f in frames[::step]:
            writer.write(draw_frame(f, 480))
        writer.release()
        print(f"film at {rate:.0f} frames a second ({args.slow:g}x slower) -> {args.film}")


if __name__ == "__main__":
    main()
