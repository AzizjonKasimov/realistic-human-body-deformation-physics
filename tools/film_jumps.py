"""Finds where a film's picture jumps: each picture that differs far more from the one before it than its
neighbours do from theirs.

    python tools\\film_jumps.py FILM.mp4 [--times 2.5] [--least 4]
    python tools\\film_jumps.py FOLDER            (its PNG pictures, in the order of their names)

Prints each jump's time and picture, how many times more changed than beside it, and how much of the picture; and
fails (exit 1) when there is one. The cuts a film is made of, and the game's own cut to a hard hit, are jumps too:
each must be one you meant. Look at the pictures round every other. Needs Pillow and NumPy, and ffmpeg for a film.

The user saw it first in a film sent to them (2027-01-01: "Even in your video that you prepared it is visible"): after
each kick the picture went back to an older moment for five frames, which nobody had looked for.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH = 480


def pictures(path: Path):
    """The film's pictures, or the folder's, small and grey, and how many a second."""
    if path.is_dir():
        for file in sorted(path.glob("*.png")):
            with Image.open(file) as image:
                small = image.convert("L").resize((WIDTH, round(image.height * WIDTH / image.width)))
            yield np.asarray(small, dtype=np.float32)
        return
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip().split(",")
    height = round(int(size[1]) * WIDTH / int(size[0]))
    film = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={WIDTH}:{height}", "-f", "rawvideo",
                             "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    while len(raw := film.stdout.read(WIDTH * height)) == WIDTH * height:
        yield np.frombuffer(raw, dtype=np.uint8).reshape(height, WIDTH).astype(np.float32)
    film.wait()


def frames_a_second(path: Path) -> float:
    if path.is_dir():
        return 60.0
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    over, under = rate.split("/")
    return float(over) / float(under)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("film", type=Path, help="a film, or a folder of PNG pictures")
    p.add_argument("--times", type=float, default=2.5, help="how many times more than its neighbours a jump changes")
    p.add_argument("--least", type=float, default=4.0, help="the least change that counts, of 255 levels of grey on average")
    args = p.parse_args()
    before, changes, shares = None, [], []
    for picture in pictures(args.film):
        if before is not None:
            apart = np.abs(picture - before)
            changes.append(float(apart.mean()))
            shares.append(100.0 * float((apart > 25.0).mean()))
        before = picture
    if len(changes) < 3:
        print(f"{args.film}: {len(changes) + 1} pictures, too few to judge")
        return 2
    rate, jumps = frames_a_second(args.film), 0
    for at, change in enumerate(changes):
        beside = changes[max(at - 4, 0):at] + changes[at + 1:at + 5]
        times = change / (float(np.median(beside)) + 0.3)
        if times >= args.times and change >= args.least:
            jumps += 1
            print(f"  picture {at + 2}, at {(at + 1) / rate:.2f} s: {times:.1f} times the change beside it, {shares[at]:.0f}% of the picture")
    print(f"{args.film}: {len(changes) + 1} pictures, {jumps} jump{'' if jumps == 1 else 's'}")
    return int(jumps > 0)


if __name__ == "__main__":
    sys.exit(main())
