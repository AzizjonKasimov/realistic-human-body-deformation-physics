"""Films punches in the MuJoCo copy, each thrown at a fighter standing still
from the same distance, one row above another: the base AI's own punch and
the scripted punches `teacher_search.py` found (`--script`, several allowed),
to show by eye what the body can do and what the AI does (2026-12-17, the
body check). Each row is filmed after every physics step (240 a second) and
played at 30 frames a second: `--slow 8` is eight times slower than real,
`--slow 1` real speed. Each row is labelled with what its punch did.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\film_punch.py --base RUN\\policy.pt --folder output\\mujoco_muscles --script best=SCRIPT.json --hand cross --spacing 0.44 --out FILM.mp4 [--slow 4]

Writes only `--out` (and its rows beside it while it works).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import teacher_search as ts  # noqa: E402

WIDTH, HEIGHT = 960, 540
PHYSICS_PER_SECOND = 240


def what_it_did(r: dict) -> str:
    if r["fell"]:
        return "the puncher fell"
    if r["landed"]:
        return f"landed at {r['speed']:.1f} m/s, turning the head {r['turn']:.1f} rad/s"
    return f"missed by {100 * r['miss']:.0f} cm"


def film_row(script: dict | None, hand: int, spacing: float, title: str, out: Path, slow: int,
             before: float, after: float) -> str:
    """One punch filmed to `out`; gives what it did."""
    said = f"{title}: {what_it_did(ts.throw(script, hand, spacing))}"
    every = max(PHYSICS_PER_SECOND // (30 * slow), 1)
    key_at = ts.SETTLE
    font = ImageFont.load_default(size=22)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
        stdin=subprocess.PIPE)
    seen = {"n": 0, "renderer": None}

    def shoot(p) -> None:
        n = seen["n"]
        seen["n"] += 1
        t = n / PHYSICS_PER_SECOND
        if n % every or not key_at - before <= t <= key_at + after:
            return
        if seen["renderer"] is None:
            seen["renderer"] = mujoco.Renderer(p.model, HEIGHT, WIDTH)
        renderer = seen["renderer"]
        renderer.update_scene(p.data, camera="side")
        frame = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(frame)
        draw.text((16, 12), said, fill=(255, 255, 255), font=font)
        draw.text((16, 42), f"{t - key_at:+.3f} s from the key" + (f", {slow} times slower" if slow > 1 else ""),
                  fill=(200, 200, 200), font=font)
        ffmpeg.stdin.write(np.asarray(frame).tobytes())

    ts.throw(script, hand, spacing, on_physics_step=shoot)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    return said


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="the AI that moves both fighters (a policy.pt)")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--script", action="append", default=[],
                        help="NAME=FILE: a row for the scripted punch in FILE (teacher_search's JSON)")
    parser.add_argument("--hand", choices=["jab", "cross"], default="cross")
    parser.add_argument("--spacing", type=float, default=0.44, help="body heights apart")
    parser.add_argument("--slow", type=int, default=4, help="times slower than real (1, 2, 4 or 8)")
    parser.add_argument("--before", type=float, default=0.2, help="seconds filmed before the key")
    parser.add_argument("--after", type=float, default=0.8, help="seconds filmed after the key")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="the AI's own", help="the first row's title, before the punch's name")
    parser.add_argument("--other", action="append", default=[],
                        help="NAME=POLICY: a row for another AI's own punch (a policy.pt), thrown as the base's")
    args = parser.parse_args()
    ts._load(str(args.base), str(args.folder))
    hand = {"jab": 0, "cross": 1}[args.hand]
    rows = [(f"{args.name} {args.hand}", None)]
    for item in args.script:
        name, file = item.split("=", 1)
        rows.append((name, json.loads(Path(file).read_text(encoding="utf-8"))[args.hand]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, (title, script) in enumerate(rows):
        part = args.out.with_name(f"{args.out.stem}_row{i}.mp4")
        print(film_row(script, hand, args.spacing, title, part, args.slow, args.before, args.after), flush=True)
        parts.append(part)
    for item in args.other:
        # Another AI moving both fighters, its own punch thrown as the base's was.
        name, policy = item.split("=", 1)
        ts._load(policy, str(args.folder))
        part = args.out.with_name(f"{args.out.stem}_row{len(parts)}.mp4")
        print(film_row(None, hand, args.spacing, f"{name} {args.hand}", part, args.slow, args.before, args.after),
              flush=True)
        parts.append(part)
    if len(parts) == 1:
        parts[0].replace(args.out)
    else:
        inputs = [x for part in parts for x in ("-i", str(part))]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex",
                        f"vstack=inputs={len(parts)}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(args.out)], check=True)
        for part in parts:
            part.unlink()
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
