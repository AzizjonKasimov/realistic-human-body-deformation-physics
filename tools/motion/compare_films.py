"""Sets films of the Moves fighter one above the other, as one MP4 at the
real speed, to compare runs of the movement AI by eye (a before above an
after).

    python tools/motion/compare_films.py OUT.mp4 --row "LABEL=FRAMES_DIR" [--row ...]
        [--crop X,Y,W,H] [--fps 30] [--scale 1.0] [--still OUT.png --at SECONDS]

Each FRAMES_DIR holds the frames `moves --film DIR` saved (`frame-0000.png`,
...), all filmed with the same presses (`--script`, or the same `--seed`).
Each row is cut to `--crop` (the frame's own pixels; the whole frame without
it), labelled in its corner, and the rows are stacked in the order given; a
row that ends early holds its last frame. `--still` also saves the stacked
picture at `--at` seconds. `--presses GESTURE` (the gesture the films were
played with, as `check_one_ai.ps1 -Presses` gives it) shows each key pressed
over the fighter it was pressed for, for 0.4 s from its press, read by each
frame's step from its name (`frame-0012.png` is step 12): the user could not
tell from a film which keys the fighters answered (2026-12-08).

It reads the frames and writes OUT.mp4 through ffmpeg (which must be on the
PATH), nothing else. Run it from Git Bash, whose Python has Pillow.
"""

import argparse
import glob
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont


def font(size: int):
    """A plain font at `size`, or Pillow's own small one where none is found."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# What each key a gesture presses reads as on the film, and how many steps
# (sixtieths of a second) it stays up after its press.
KEY_NAMES = {"jab": "JAB", "cross": "CROSS", "step=in": "STEP IN", "step=out": "STEP OUT"}
KEY_SHOWN = 24


def presses_of(gesture: str) -> list:
    """The keys a gesture (`scenarios::Gesture::parse`) presses for the
    side-view fighters, as (step, fighter, name): `wait=N` and a move over N
    steps (`u,v/N`) move time on, every other part takes none; a key with a 2
    (`jab2`, `step2=in`) is the second fighter's."""
    out, step = [], 0
    for part in gesture.split(":")[1:]:
        part = part.strip()
        if part.startswith("wait="):
            step += int(float(part[5:]))
            continue
        if "/" in part and "," in part:
            step += int(float(part.split("/")[1]))
            continue
        fighter = 1 if ("2=" in part or part.endswith("2")) else 0
        key = part.replace("2=", "=").rstrip("2") if fighter else part
        if key in KEY_NAMES:
            out.append((step, fighter, KEY_NAMES[key]))
    return out


def step_of(frame: str) -> int:
    """The step a capture frame was saved at, from its name."""
    digits = "".join(ch for ch in frame.rsplit("frame-", 1)[-1] if ch.isdigit())
    return int(digits) if digits else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--row", action="append", required=True, help="LABEL=FRAMES_DIR, top row first")
    parser.add_argument("--crop", help="X,Y,W,H in the frames' own pixels")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--scale", type=float, default=1.0, help="shrink or enlarge the stacked film")
    parser.add_argument("--still", help="also save the stacked picture at --at seconds")
    parser.add_argument("--at", type=float, default=0.0)
    parser.add_argument("--presses", help="the gesture the films were played with: shows each key over its fighter")
    args = parser.parse_args()
    presses = presses_of(args.presses) if args.presses else []

    rows = []
    for row in args.row:
        label, _, folder = row.partition("=")
        frames = sorted(glob.glob(f"{folder}/frame-*.png"))
        if not frames:
            sys.exit(f"no frames in {folder} (moves --film {folder} saves them)")
        rows.append((label, frames))
    crop = None
    if args.crop:
        x, y, w, h = (int(part) for part in args.crop.split(","))
        crop = (x, y, x + w, y + h)

    first = Image.open(rows[0][1][0])
    width, height = (crop[2] - crop[0], crop[3] - crop[1]) if crop else first.size
    out_size = (int(width * args.scale) // 2 * 2, int(height * len(rows) * args.scale) // 2 * 2)
    count = max(len(frames) for _, frames in rows)
    label_font = font(max(16, height // 22))

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_size[0]}x{out_size[1]}", "-r", str(args.fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out,
        ],
        stdin=subprocess.PIPE,
    )
    still_at = round(args.at * args.fps)
    for index in range(count):
        stacked = Image.new("RGB", (width, height * len(rows)))
        for place, (label, frames) in enumerate(rows):
            image = Image.open(frames[min(index, len(frames) - 1)]).convert("RGB")
            if crop:
                image = image.crop(crop)
            draw = ImageDraw.Draw(image)
            box = draw.textbbox((12, 8), label, font=label_font)
            draw.rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6], fill=(0, 0, 0))
            draw.text((12, 8), label, fill=(255, 255, 255), font=label_font)
            # The keys just pressed, the left fighter's on the left and the
            # right one's on the right, under the label.
            step = step_of(frames[min(index, len(frames) - 1)])
            for fighter in (0, 1):
                shown = [name for at, who, name in presses if who == fighter and at <= step < at + KEY_SHOWN]
                if not shown:
                    continue
                text = "key: " + shown[-1]
                size = draw.textbbox((0, 0), text, font=label_font)
                x = 12 if fighter == 0 else image.width - (size[2] - size[0]) - 20
                y = box[3] + 18
                key_box = draw.textbbox((x, y), text, font=label_font)
                draw.rectangle([key_box[0] - 8, key_box[1] - 6, key_box[2] + 8, key_box[3] + 6], fill=(150, 30, 30))
                draw.text((x, y), text, fill=(255, 255, 255), font=label_font)
            stacked.paste(image, (0, place * height))
        if stacked.size != out_size:
            stacked = stacked.resize(out_size, Image.LANCZOS)
        ffmpeg.stdin.write(stacked.tobytes())
        if args.still and index == min(still_at, count - 1):
            stacked.save(args.still)
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {args.out}: {len(rows)} rows, {count} frames at {args.fps} a second ({count / args.fps:.1f} s)")


if __name__ == "__main__":
    main()
