"""Track one person's body through a video with Meta's Sapiens2 pose model.

Sapiens2 (Meta, April 2026, https://github.com/facebookresearch/sapiens2) finds
308 points on a person in one image: the body, the feet (heels and toes), the
hands, and the face. It looks at one frame at a time, inside a box round the
person; this tool keeps that box on one person from frame to frame by the
points it found in the frame before, so no person detector is needed (the
clip should show one person, or the person to track largest).

Writes, in --out:
  keypoints.npz   every tracked frame's points: x and y in the video's pixels
                  and a score from 0 to 1, with the frame's time in the video
  preview.mp4     the video with the tracked body drawn on it

Run it with the motion environment's Python (README, "Recorded Motion"):
  .venv_motion\\Scripts\\python.exe tools\\motion\\track.py VIDEO --out output\\motion\\NAME
  [--start S] [--end S] [--every N] [--model 0.4b|0.8b] [--no-flip]

A folder of images works as a video too, read in name order at --fps.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# The points the box is kept round: the body and feet (Sapiens2's first 23
# points, nose to right heel) and the hands. The face's 200-odd points are
# left out so a turned head does not pull the box.
BODY_POINTS = list(range(23))
SCORE_FLOOR = 0.3


def motion_home() -> Path:
    """Where the motion environment lives: `RP_MOTION_HOME`, else the
    `.venv_motion` folder of this checkout or, in a worktree, of the main
    checkout."""
    env = os.environ.get("RP_MOTION_HOME")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".venv_motion").is_dir():
            return parent / ".venv_motion"
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        cwd=here.parent,
        check=True,
    ).stdout.strip()
    return Path(common).parent / ".venv_motion"


def load_model(size: str, device: str):
    """The pose model, with its keypoint layout and heatmap decoder attached
    as Sapiens2's own demo (`tools/vis/vis_pose.py`) attaches them."""
    from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo
    from sapiens.pose.models import init_model

    home = motion_home()
    configs = home / "src/sapiens2/sapiens/pose/configs"
    config = (
        configs
        / "keypoints308/shutterstock_goliath_3po"
        / f"sapiens2_{size}_keypoints308_shutterstock_goliath_3po-1024x768.py"
    )
    checkpoint = home / f"models/pose/sapiens2_{size}_pose.safetensors"
    if not checkpoint.exists():
        sys.exit(f"no model at {checkpoint}: see README, Recorded Motion")
    model = init_model(str(config), str(checkpoint), device=device)
    model.pose_metainfo = parse_pose_metainfo(
        dict(from_file=str(configs / "_base_/keypoints308.py"))
    )
    codec = dict(model.cfg.codec)
    assert codec.pop("type") == "UDPHeatmap"
    model.codec = UDPHeatmap(**codec)
    return model


def frames_of(source: Path, fps_for_images: float):
    """Yield (index, time in seconds, BGR image) for a video or an image folder."""
    if source.is_dir():
        names = sorted(
            p for p in source.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        for i, path in enumerate(names):
            yield i, i / fps_for_images, cv2.imread(str(path))
        return
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        sys.exit(f"cannot open {source}")
    i = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        # The container's own time for the frame: phones save slow motion and
        # some clips with a frame rate that changes, so counting frames at the
        # nominal rate drifts.
        seconds = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        yield i, seconds, image
        i += 1
    capture.release()


def video_rate(source: Path, fps_for_images: float) -> float:
    if source.is_dir():
        return fps_for_images
    capture = cv2.VideoCapture(str(source))
    rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()
    return rate


def infer(model, images, boxes, flip: bool, device: str):
    """Points and scores for each image, inside its box (x1, y1, x2, y2)."""
    inputs, metas = [], []
    for image, box in zip(images, boxes):
        data = dict(
            img=image,
            bbox=np.asarray(box, dtype=np.float32)[None],
            bbox_score=np.ones(1, dtype=np.float32),
        )
        data = model.data_preprocessor(model.pipeline(data))
        inputs.append(data["inputs"])
        metas.append(data["data_samples"]["meta"])
    batch = torch.cat(inputs, dim=0).to(device)
    with torch.no_grad(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
    ):
        heat = model(batch)
        if flip:
            flipped = model(batch.flip(-1)).flip(-1)
            heat = (heat + flipped[:, model.pose_metainfo["flip_indices"]]) / 2.0
    heat = heat.float().cpu().numpy()
    results = []
    for i, meta in enumerate(metas):
        points, scores = model.codec.decode(heat[i])
        points = (
            points / meta["input_size"] * meta["bbox_scale"]
            + meta["bbox_center"]
            - 0.5 * meta["bbox_scale"]
        )
        results.append((points[0].astype(np.float32), scores[0].astype(np.float32)))
    return results


def box_round(points, scores, width, height, hand_points):
    """A box round the confident body, feet, and hand points, padded so a
    punch thrown before the next frame stays inside it."""
    keep = [i for i in BODY_POINTS + hand_points if scores[i] > SCORE_FLOOR]
    if len(keep) < 8:
        return None
    found = points[keep]
    x1, y1 = found.min(axis=0)
    x2, y2 = found.max(axis=0)
    pad = 0.12 * max(x2 - x1, y2 - y1)
    return [
        max(0.0, x1 - pad),
        max(0.0, y1 - pad),
        min(width - 1.0, x2 + pad),
        min(height - 1.0, y2 + pad),
    ]


def draw(image, points, scores, links, colors):
    out = image.copy()
    scale = max(1, round(max(image.shape[:2]) / 900))
    for (a, b), color in zip(links, colors):
        if scores[a] > SCORE_FLOOR and scores[b] > SCORE_FLOOR:
            pa = tuple(int(v) for v in points[a])
            pb = tuple(int(v) for v in points[b])
            cv2.line(out, pa, pb, tuple(int(c) for c in color[::-1]), 2 * scale, cv2.LINE_AA)
    for i in BODY_POINTS:
        if scores[i] > SCORE_FLOOR:
            cv2.circle(out, tuple(int(v) for v in points[i]), 3 * scale, (255, 255, 255), -1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="a video file or a folder of images")
    parser.add_argument("--out", type=Path, required=True, help="folder to write into")
    parser.add_argument("--model", default="0.4b", choices=["0.4b", "0.8b", "1b", "5b"])
    parser.add_argument("--start", type=float, default=0.0, help="first second to track")
    parser.add_argument("--end", type=float, default=None, help="last second to track")
    parser.add_argument("--every", type=int, default=1, help="track every Nth frame")
    parser.add_argument("--batch", type=int, default=4, help="frames per pass on the GPU")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate of an image folder")
    parser.add_argument("--no-flip", action="store_true", help="skip the mirrored second pass (twice as fast, less accurate)")
    parser.add_argument("--box", type=str, default=None, help="x1,y1,x2,y2 to start from instead of the whole frame")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.device)
    info = model.pose_metainfo
    names = [info["keypoint_id2name"][i] for i in range(len(info["keypoint_id2name"]))]
    hand_points = [i for i, n in enumerate(names) if ("thumb" in n or "finger" in n or "hand_root" in n)]
    links = [tuple(link) for link in info["skeleton_links"]]
    link_colors = info.get("skeleton_link_colors", [[0, 255, 0]] * len(links))
    body_links = [
        (link, color)
        for link, color in zip(links, link_colors)
        if link[0] < 23 and link[1] < 23 or (link[0] in hand_points and link[1] in hand_points)
    ]

    rate = video_rate(args.source, args.fps)
    writer = None
    box = [float(v) for v in args.box.split(",")] if args.box else None
    kept_points, kept_scores, kept_times, kept_index, kept_boxes = [], [], [], [], []
    pending = []
    started = time.time()

    def flush():
        nonlocal box, writer
        # Frames go through in order: each box comes from the frame before,
        # so a batch shares the box of the last frame tracked before it.
        images = [p[2] for p in pending]
        h, w = images[0].shape[:2]
        if box is None:
            # First frame: the whole frame, then again round what was found.
            first = infer(model, images[:1], [[0, 0, w - 1, h - 1]], not args.no_flip, args.device)[0]
            box = box_round(*first, w, h, hand_points) or [0, 0, w - 1, h - 1]
        results = infer(model, images, [box] * len(images), not args.no_flip, args.device)
        for (index, seconds, image), (points, scores) in zip(pending, results):
            kept_points.append(points)
            kept_scores.append(scores)
            kept_times.append(seconds)
            kept_index.append(index)
            kept_boxes.append(box)
            if writer is None:
                writer = cv2.VideoWriter(
                    str(args.out / "preview.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    min(rate / args.every, 60.0),
                    (w, h),
                )
            picture = draw(image, points, scores, [l for l, _ in body_links], [c for _, c in body_links])
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(picture, (x1, y1), (x2, y2), (80, 80, 80), 1)
            writer.write(picture)
        last_points, last_scores = results[-1]
        box = box_round(last_points, last_scores, w, h, hand_points) or box
        pending.clear()

    for index, seconds, image in frames_of(args.source, args.fps):
        if seconds < args.start or index % args.every:
            continue
        if args.end is not None and seconds > args.end:
            break
        pending.append((index, seconds, image))
        if len(pending) == args.batch:
            flush()
    if pending:
        flush()
    if writer is not None:
        writer.release()

    np.savez_compressed(
        args.out / "keypoints.npz",
        points=np.stack(kept_points),
        scores=np.stack(kept_scores),
        times=np.asarray(kept_times),
        frames=np.asarray(kept_index),
        boxes=np.asarray(kept_boxes, dtype=np.float32),
        names=np.asarray(names),
        fps=rate,
        source=str(args.source),
        model=f"sapiens2_{args.model}",
    )
    spent = time.time() - started
    print(
        f"tracked {len(kept_points)} frames in {spent:.0f} s "
        f"({len(kept_points) / max(spent, 1e-9):.1f} a second) -> {args.out}"
    )


if __name__ == "__main__":
    main()
