"""Sets films of the Moves fighter, or of the app's AI fights, one above the
other, as one MP4 at the real speed or slowed, to compare runs by eye (a
before above an after).

    python tools/motion/compare_films.py OUT.mp4 --row "LABEL=FRAMES_DIR" [--row ...]
        [--crop X,Y,W,H] [--fps 30] [--scale 1.0] [--still OUT.png --at SECONDS]
        [--landed "LABEL=LOG"]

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

`--landed LABEL=LOG` shows, on the row LABEL, each key the fight pressed
(as `--presses` does) and each punch the game counted
over the fighter that threw it, in red on the frame of the step it was
counted on and in yellow for a fifth of a second of play after: LOG
is the app's printout for that film (`realistic_physics --capture ...
--ai-fight SEED`, whose `landed: the left fighter's Cross on the Head at step
683 (7.4 m/s)` lines name each one; capture.ps1 films the same way). The
frames of an `--every 1` capture are named by their step as the Moves
page's are. Played at `--fps 12`, a film runs five times slower than the
fight: the user checks there that every punch counted shows the fist on the
skin (2026-12-15). The same LOG's `rocked: the right fighter at step 273`
lines mark the fighter rocked (`rocked.rs`) for a second of play, in purple.

It reads the frames and writes OUT.mp4 through ffmpeg (which must be on the
PATH), nothing else. Run it from Git Bash, whose Python has Pillow.
"""

import argparse
import glob
import re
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
# How many steps a punch the game counted stays up on the film.
LANDED_SHOWN = 12
LANDED_LINE = re.compile(r"landed: the (left|right) fighter's (\w+) on the (\w+) at step (\d+) \(([\d.]+) m/s\)")
ROCKED_LINE = re.compile(r"rocked: the (left|right) fighter at step (\d+)")
KEY_LINE = re.compile(r"key: the (left|right) fighter's (\w+) at step (\d+)")
KEY_WORDS = {"Jab": "JAB", "Cross": "CROSS", "StepIn": "STEP IN", "StepOut": "STEP OUT"}
ROCKED_SHOWN = 60


def landings_of(log: str) -> list:
    """The punches the game counted in a capture's printout (`landed: ...`,
    `capture.rs`), as (step, fighter, text)."""
    out = []
    with open(log, encoding="utf-8", errors="replace") as lines:
        for line in lines:
            found = LANDED_LINE.search(line)
            if found:
                side, kind, part, step, speed = found.groups()
                text = f"COUNTED: {kind.lower()} on the {part.lower()}, {speed} m/s"
                out.append((int(step), 0 if side == "left" else 1, text))
            rocked = ROCKED_LINE.search(line)
            if rocked:
                side, step = rocked.groups()
                out.append((int(step), 0 if side == "left" else 1, "ROCKED"))
            key = KEY_LINE.search(line)
            if key:
                side, made, step = key.groups()
                out.append((int(step), 0 if side == "left" else 1, "key: " + KEY_WORDS.get(made, made.upper())))
    return out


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
    parser.add_argument(
        "--landed", action="append", default=[],
        help="LABEL=LOG: the app's capture printout for the row LABEL; shows each punch counted",
    )
    args = parser.parse_args()
    presses = presses_of(args.presses) if args.presses else []
    landed = {}
    for item in args.landed:
        label, _, log = item.partition("=")
        landed[label] = landings_of(log)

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
                logged = [(at, who, text[5:]) for at, who, text in landed.get(label, []) if text.startswith("key: ")]
                shown = [name for at, who, name in presses + logged if who == fighter and at <= step < at + KEY_SHOWN]
                if not shown:
                    continue
                text = "key: " + shown[-1]
                size = draw.textbbox((0, 0), text, font=label_font)
                x = 12 if fighter == 0 else image.width - (size[2] - size[0]) - 20
                y = box[3] + 18
                key_box = draw.textbbox((x, y), text, font=label_font)
                draw.rectangle([key_box[0] - 8, key_box[1] - 6, key_box[2] + 8, key_box[3] + 6], fill=(150, 30, 30))
                draw.text((x, y), text, fill=(255, 255, 255), font=label_font)
            # The punches the game counted, each over the fighter that threw
            # it, lower down.
            for fighter in (0, 1):
                shown = [
                    (at, text)
                    for at, who, text in landed.get(label, [])
                    if who == fighter
                    and not text.startswith("key: ")
                    and at <= step < at + (ROCKED_SHOWN if text == "ROCKED" else LANDED_SHOWN)
                ]
                if not shown:
                    continue
                at, text = shown[-1]
                now = at == step
                size = draw.textbbox((0, 0), text, font=label_font)
                x = 12 if fighter == 0 else image.width - (size[2] - size[0]) - 20
                y = box[3] + 2 * (box[3] - box[1]) + 40
                mark_box = draw.textbbox((x, y), text, font=label_font)
                fill, ink = ((200, 0, 0), (255, 255, 255)) if now else ((240, 200, 0), (0, 0, 0))
                if text == "ROCKED":
                    fill, ink = (130, 40, 170), (255, 255, 255)
                draw.rectangle([mark_box[0] - 8, mark_box[1] - 6, mark_box[2] + 8, mark_box[3] + 6], fill=fill)
                draw.text((x, y), text, fill=ink, font=label_font)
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
