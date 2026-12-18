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
in the engine). Read-only apart from `--out`.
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
from pair_env import PairPractice  # noqa: E402

MOVES = ["stand", "step in", "step out", "jab", "cross"]
WIDTH, HEIGHT = 960, 540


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
    args = parser.parse_args()
    if args.stand:
        # No fight has seed 0's keys: none are pressed.
        args.engine_fight = 0
    import torch
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    saved = torch.load(args.policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(args.folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])
    if args.engine_fight is not None:
        import pair_env as pe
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
            act = engine_action(torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32))))).numpy()
        obs, pay, fell, out, info = p.step(act)
        for k in range(2):
            landed[k] += int(info[k]["landed"])
        renderer.update_scene(p.data, camera="side")
        frame = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(frame)
        for k, x in ((0, 16), (1, WIDTH - 300)):
            draw.text((x, 12), f"{'left' if k == 0 else 'right'}: {MOVES[int(info[k]['move'])]}", fill=(255, 255, 255), font=font)
            draw.text((x, 38), f"landed on the head: {landed[k]}", fill=(255, 255, 255), font=font)
        if fell.any():
            draw.text((WIDTH // 2 - 60, 12), "a fall: again", fill=(255, 120, 120), font=font)
        ffmpeg.stdin.write(np.asarray(frame).tobytes())
        if args.engine_fight is not None and (fell.any() or out.any() or p.knocked_out):
            # The engine's fight is filmed to its first fall, as compared.
            break
        if fell.any() or out.any():
            obs = p.reset()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"-> {args.out}: {args.seconds:.0f} s; landed on the head: left {landed[0]}, right {landed[1]}")


if __name__ == "__main__":
    main()
