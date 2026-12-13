"""Draws the MuJoCo copy of the fighter beside the engine's, in the same
stance, at the same size: one still, the engine's on the left.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\picture.py [--folder output/mujoco] [--out FILE]

The engine's fighter comes from `stance_moment.jsonl` (`print_skeleton`
writes it as `tools/draw_moment.py` reads it: skin and bones, see-through),
the copy from MuJoCo's own renderer through `fighter.xml`'s side camera,
orthographic, scaled to the engine's pixels.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import Fighter  # noqa: E402

TOOLS = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 600, 640  # engine pixels, at scale 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/stance_side_by_side.png"))
    args = parser.parse_args()

    skeleton = json.loads((args.folder / "skeleton.json").read_text(encoding="utf-8"))
    stand_x, floor_y = skeleton["units"]["stand_px"]
    m_per_px = skeleton["units"]["m_per_px"]
    crop = (stand_x - WIDTH / 2, floor_y - HEIGHT + 40, WIDTH, HEIGHT)
    engine_png = args.folder / "stance_engine.png"
    subprocess.run(
        [sys.executable, "-I", str(TOOLS / "draw_moment.py"), str(args.folder / "stance_moment.jsonl"), str(engine_png),
         "--steps", "0", "--crop", ",".join(f"{v:.0f}" for v in crop), "--scale", "1", "--cols", "1", "--past", "180"],
        check=True,
    )
    engine = Image.open(engine_png).convert("RGB")

    f = Fighter(args.folder)
    f.reset_stance()
    m, d = f.model, f.data
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = m.camera("side").id
    # Centre the camera where the crop's centre is, metres from the stand.
    centre_z = (floor_y - (crop[1] + HEIGHT / 2)) * m_per_px
    m.cam_pos[camera.fixedcamid] = [0.0, -6.0, centre_z]
    m.cam_mode[camera.fixedcamid] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    m.cam_fovy[camera.fixedcamid] = HEIGHT * m_per_px
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, height=engine.height, width=engine.width) as renderer:
        renderer.update_scene(d, camera=camera)
        copy = Image.fromarray(renderer.render())

    gap = 20
    label_h = 40
    out = Image.new("RGB", (engine.width + copy.width + gap, max(engine.height, copy.height) + label_h), (15, 15, 17))
    out.paste(engine, (0, label_h))
    out.paste(copy, (engine.width + gap, label_h))
    draw = ImageDraw.Draw(out)
    # The floor under the copy, where the engine's is drawn.
    floor_row = label_h + int(round(floor_y - crop[1]))
    draw.rectangle((engine.width + gap, floor_row, out.width, out.height), fill=(35, 29, 26))
    draw.line((engine.width + gap, floor_row, out.width, floor_row), fill=(120, 86, 72), width=1)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 8), "Our engine (soft body)", fill=(230, 230, 230), font=font)
    draw.text((engine.width + gap + 10, 8), "MuJoCo copy (rigid)", fill=(230, 230, 230), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
