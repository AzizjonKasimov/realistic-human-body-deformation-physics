"""Films two copies of the fighter practising against each other in MuJoCo
(`pair_env.PairPractice`), both moved by an AI, as the training sees them:
MuJoCo's own side camera (orthographic, following the two), 30 frames a
second, each frame labelled with each fighter's move and the punches landed
so far, written to an mp4 with ffmpeg.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\film_pair.py output\\mujoco\\runs\\RUN\\policy.pt --out FILM.mp4 [--seconds 12] [--seed 1]

The keys come from the practice's own players (drawn by `--seed`); a try
that ends starts again in the film, as in practice. `--engine-fight SEED`
films instead the engine's random test fight SEED as `engine_fights.py`
plays it in the copy (the engine's keys on its steps, both fighters 0.78
body heights apart, the body as built), to set beside the engine's own film
of it (capture mode's `--side --ai-fight SEED`); `--stand` the same start
with no key at all (capture mode's `--side --gesture "hammer:-1.6,0.95:wait=240"`
in the engine). `--bones` draws each copy's bones over its body, the back's
and the neck's larger, with every joint of the back a dot: a back of
vertebrae has eight, one of rods two. An AI that gets its fighter up by itself
(`ppo.py --rises`) goes on after a fall, as in its practice; `--lying` begins
every try with both fighters on the floor. Read-only apart from `--out`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_env as pe  # noqa: E402
from pair_env import PairPractice  # noqa: E402

MOVES = ["stand", "step in", "step out", "jab", "cross"]
WIDTH, HEIGHT = 960, 540
BONE, BACK_BONE, BACK_JOINT = (214, 206, 182), (255, 250, 232), (255, 120, 40)


def draw_bones(frame: Image.Image, renderer: mujoco.Renderer, model, data) -> None:
    """The bones of every copy in the scene `renderer` last drew, over their
    bodies in `frame`, and the joints of their backs (text above)."""
    view = renderer.scene.camera[0]
    scale = frame.height / (view.frustum_top - view.frustum_bottom)
    # The side camera looks along y, the world's x to the right and z up.
    at = lambda p: (frame.width / 2 + (p[0] - view.pos[0]) * scale, frame.height / 2 - (p[2] - view.pos[2]) * scale)  # noqa: E731
    draw = ImageDraw.Draw(frame)
    thick = max(2, round(0.012 * scale))
    joints = []
    for back in (False, True):
        for body in range(1, model.nbody):
            name = model.body(body).name
            if "bone" not in name or name.endswith("_spine") != back:
                continue
            own = name[:name.index("bone")] + name[name.index("bone"):].split("_")[0]
            ends = [at(data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{own}_{end}")]) for end in "ab"]
            if name.endswith("_skull"):
                (x, y), (u, v) = ends
                r = 0.095 * scale
                mx, my = (x + u) / 2, (y + v) / 2
                draw.ellipse((mx - r, my - r, mx + r, my + r), outline=BONE, width=thick)
                continue
            draw.line(ends, fill=BACK_BONE if back else BONE, width=thick * 2 if back else thick)
            if back:
                first = model.body_jntadr[body]
                hinges = [j for j in range(first, first + model.body_jntnum[body]) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
                joints += [(at(data.xanchor[j]), "neck" in model.joint(j).name) for j in hinges]
    for (x, y), neck in joints:
        if not neck:
            r = thick * 0.9
            draw.ellipse((x - r, y - r, x + r, y + r), fill=BACK_JOINT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--engine-fight", type=int, help="film the engine's random test fight of this seed")
    parser.add_argument("--stand", action="store_true",
                        help="no key for either fighter, 0.78 body heights apart, to its first fall")
    parser.add_argument("--bones", action="store_true", help="draw each copy's bones and its back's joints over its body")
    parser.add_argument("--lying", action="store_true", help="every try begun with both fighters lying on the floor")
    args = parser.parse_args()
    if args.stand:
        # No fight has seed 0's keys: none are pressed.
        args.engine_fight = 0
    import torch
    from ppo import Player, engine_action

    saved = torch.load(args.policy, map_location="cpu", weights_only=False)
    player = Player(saved)
    pe.RISES, pe.START_DOWN, pe.START_HALFWAY = "riser" in saved or args.lying, float(args.lying), 0.0
    if args.engine_fight is not None:
        from engine_fights import SPACING, engine_keys

        pe.START_SPACINGS = (SPACING,)
        p = PairPractice(args.folder, args.engine_fight, vary=False)
        obs = p.reset()
        for s in p.sides:
            s.player = pe.IDLE
        script, step = ([] if args.stand else engine_keys(args.engine_fight)), [0]

        def press():
            if step[0] < len(script):
                for s, key in zip(p.sides, script[step[0]]):
                    if key != pe.NO_KEY:
                        s.keys.append(key)
            step[0] += 1

        p.on_engine_step = press
    else:
        p = PairPractice(args.folder, args.seed, vary=False)
        obs = p.reset()
    renderer = mujoco.Renderer(p.model, HEIGHT, WIDTH)
    font = ImageFont.load_default(size=20)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(args.out)],
        stdin=subprocess.PIPE,
    )
    landed = [0, 0]
    for _ in range(int(round(args.seconds * 30))):
        with torch.no_grad():
            act = engine_action(torch.tanh(player(torch.as_tensor(obs, dtype=torch.float32)))).numpy()
        obs, pay, fell, out, info = p.step(act)
        for k in range(2):
            landed[k] += int(info[k]["landed"])
        renderer.update_scene(p.data, camera="side")
        frame = Image.fromarray(renderer.render())
        if args.bones:
            draw_bones(frame, renderer, p.model, p.data)
        draw = ImageDraw.Draw(frame)
        for k, x in ((0, 16), (1, WIDTH - 300)):
            doing = "down" if p.sides[k].floored else MOVES[int(info[k]["move"])]
            draw.text((x, 12), f"{'left' if k == 0 else 'right'}: {doing}", fill=(255, 255, 255), font=font)
            draw.text((x, 38), f"landed on the head: {landed[k]}", fill=(255, 255, 255), font=font)
        if fell.any():
            draw.text((WIDTH // 2 - 60, 12), "a fall" if p.rises else "a fall: again", fill=(255, 120, 120), font=font)
        ffmpeg.stdin.write(np.asarray(frame).tobytes())
        if args.engine_fight is not None and ((fell.any() and not p.rises) or p.over):
            # The engine's fight is filmed to its first fall, as compared.
            break
        if p.over:
            obs = p.reset()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"-> {args.out}: {args.seconds:.0f} s; landed on the head: left {landed[0]}, right {landed[1]}")


if __name__ == "__main__":
    main()
