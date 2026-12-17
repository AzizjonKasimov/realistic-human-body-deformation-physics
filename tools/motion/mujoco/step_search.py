"""Finds the fastest step the MuJoCo copy's fighter can take with its own
muscles without falling, to tell whether the body or the AI's practice holds
its steps back: a scripted step, the legs' turns from the stance in two
parts (the push, then the swing and the plant), and the back's lean, found
by CMA-ES (pycma) as `teacher_search.py` finds a punch. The step key is
pressed as a held key presses it, once every `pair_env.WALK_SECONDS`, for
`--hold` seconds; the script is laid over the base AI's own aims for the
first `step_for` seconds of each walk, the AI keeping the rest of the body in
balance. A try scores the hips' mean speed the way the key asks over the
hold (m/s), a fall within `--watch` seconds after the hold costs more than
any speed earns, and a chest left more than `--recover` radians off its lean
at the first key costs up to half a fall.

Found on 2026-12-17 (the user: the AI "was hard time moving and keeping
balance", and goals first in practice): practice asks for 1.03 m/s forward
and 0.99 back (`fighter_meta.json`'s `move_speeds`, the recorded boxer's
sped up 1.5 times), and the best AI so far (muscles_gpu) stepped at 0.47
and 0.46 in practice, about the same after three times the practice.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\step_search.py --base RUN\\policy.pt --folder output\\mujoco_muscles --out STEPS.json [--way in|out|both] [--evals 480]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\step_search.py --base RUN\\policy.pt --folder output\\mujoco_muscles --show STEPS.json

Writes only `--out`.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_env  # noqa: E402
import teacher_search as ts  # noqa: E402
from pair_env import IDLE, IN_KEY, OUT_KEY, WALK_SECONDS, PairPractice  # noqa: E402

# Stood still this long before the first key (s), the key held this long,
# and the stepper watched this long after it.
SETTLE, HOLD, WATCH = 0.5, 1.8, 2.0
# How far apart the two stand at the start (body heights): far enough that
# three steps in do not reach the other fighter, and as near as the fight's
# for steps back.
APART = {IN_KEY: 1.3, OUT_KEY: 0.55}
RECOVER_LEAN, RECOVER_COST, FALL_COST = 0.35, 1.5, 3.0
# The chest leaning further from upright than this (degrees) at any moment
# costs `FORM_COST` for each `LEAN_SCALE` degrees past it (`--max-lean`; 0:
# not checked), so a step cannot win by diving forward, as the punch search's
# best punches did without such a limit (2026-12-17).
MAX_LEAN, FORM_COST, LEAN_SCALE = 30.0, 1.5, 10.0
LEGS = {"lead_hip": 7, "lead_knee": 8, "lead_ankle": 9, "rear_hip": 13, "rear_knee": 14, "rear_ankle": 15}
BACK = {"lower_back": 0, "middle_back": 1}
LEG_REACH, TRUNK_REACH = 0.6, 0.4


def params() -> list:
    """The script's numbers in CMA-ES's order, each with its least and most:
    the times in seconds, the turns in radians from the stance."""
    return ([("push_for", 0.05, 0.35), ("step_for", 0.2, WALK_SECONDS)]
            + [(f"push_{name}", -LEG_REACH, LEG_REACH) for name in LEGS]
            + [(f"swing_{name}", -LEG_REACH, LEG_REACH) for name in LEGS]
            + [(name, -TRUNK_REACH, TRUNK_REACH) for name in BACK])


PARAMS = params()


def from_coordinates(x) -> dict:
    return {name: lo + (hi - lo) * float(np.clip(v, 0.0, 1.0)) for (name, lo, hi), v in zip(PARAMS, x)}


def to_coordinates(script: dict) -> list:
    return [(script[name] - lo) / (hi - lo) for name, lo, hi in PARAMS]


def scripted(action: np.ndarray, age: float, script: dict, body) -> np.ndarray:
    """`action` (the AI's) with `script` laid over it `age` seconds into a walk."""
    out = action.copy()
    if age >= script["step_for"]:
        return out
    part = "push" if age < script["push_for"] else "swing"
    for name, joint in LEGS.items():
        out[joint] = body.action_for(joint, script[f"{part}_{name}"])
    for name, joint in BACK.items():
        out[joint] = body.action_for(joint, script[name])
    return out


def settle(settings: dict) -> None:
    global HOLD, WATCH, RECOVER_LEAN, LEG_REACH, TRUNK_REACH, PARAMS, MAX_LEAN
    HOLD, WATCH, RECOVER_LEAN = settings["hold"], settings["watch"], settings["recover"]
    MAX_LEAN = settings["max_lean"]
    LEG_REACH, TRUNK_REACH = settings["leg_reach"], settings["trunk_reach"]
    PARAMS = params()


def _init(base: str, folder: str, settings: dict) -> None:
    settle(settings)
    ts._load(base, folder)


def walk(script: dict | None, key: int, on_physics_step=None) -> dict:
    """The step key `key` held for `HOLD` seconds with `script` (or the AI's
    own step, None) laid over each walk: what the stepper did.
    `on_physics_step(p)` is called after each physics step, for films."""
    act, engine = ts._ACT
    pair_env.START_SPACINGS = (APART[key],)
    p = PairPractice(ts._FOLDER, 0, vary=False, pay="damage")
    obs = p.reset()
    if on_physics_step is not None:
        p.on_physics_step = lambda: on_physics_step(p)
    for s in p.sides:
        s.player = IDLE
    s0 = p.sides[0]
    for _ in range(int(round(SETTLE * 30))):
        obs, *_ = p.step(engine(act(obs)))
    hips0 = float(s0.f.own(s0.f.pelvis[1])[0])
    lean0 = s0.f.leans()[1]
    way = 1.0 if key == IN_KEY else -1.0
    held = int(round(HOLD * 30))
    every = int(round(WALK_SECONDS * 30))
    fastest, hips_end = 0.0, hips0
    lean_most = abs(math.degrees(lean0))
    for i in range(held + int(round(WATCH * 30))):
        if i < held and i % every == 0:
            s0.keys.append(key)
        own = act(obs)
        if script is not None and i < held:
            own[0] = scripted(own[0], (i % every) / 30.0, script, ts._BODY)
        before = float(s0.f.own(s0.f.pelvis[1])[0])
        obs, pay, fell, out, info = p.step(engine(own))
        after = float(s0.f.own(s0.f.pelvis[1])[0])
        lean_most = max(lean_most, abs(math.degrees(s0.f.leans()[1])))
        if i < held:
            fastest = max(fastest, way * (after - before) * p.H * 30.0)
            hips_end = after
        if fell[0]:
            return {"fell": True, "speed": way * (after - hips0) * p.H / max((i + 1) / 30.0, 1e-6)}
    return {"fell": False, "speed": way * (hips_end - hips0) * p.H / HOLD, "fastest": fastest,
            "lean_off": abs(float(s0.f.leans()[1]) - float(lean0)), "lean_most": lean_most}


def score(result: dict) -> float:
    if result["fell"]:
        return -FALL_COST
    lean = RECOVER_COST * float(np.clip((result["lean_off"] - RECOVER_LEAN) / RECOVER_LEAN, 0.0, 1.0)) \
        if RECOVER_LEAN > 0.0 else 0.0
    form = FORM_COST * max(result["lean_most"] - MAX_LEAN, 0.0) / LEAN_SCALE if MAX_LEAN > 0.0 else 0.0
    return result["speed"] - lean - form


def evaluate(job) -> float:
    x, key = job
    return score(walk(from_coordinates(x), key))


def said(script: dict | None, key: int, r: dict) -> str:
    who = "the AI's own step" if script is None else "the body's best step (scripted)"
    who += " in" if key == IN_KEY else " back"
    if r["fell"]:
        return f"{who}: the stepper fell"
    return (f"{who}: {r['speed']:.2f} m/s on average over {HOLD:.1f} s held, {r['fastest']:.2f} at the fastest; "
            f"the chest leant {r['lean_most']:.0f} degrees at most and stood {math.degrees(r['lean_off']):.0f} off its "
            f"lean {WATCH:.1f} s after")


def show(script: dict | None, key: int) -> None:
    print(f"   {said(script, key, walk(script, key))}")


def film(rows: list, out: Path, slow: int) -> None:
    """Each (script, key) of `rows` filmed one above another into `out`, from
    the first key to the watch's end, `slow` times slower than real."""
    import subprocess

    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height, per_second = 960, 540, 240
    every = max(per_second // (30 * slow), 1)
    font = ImageFont.load_default(size=22)
    parts = []
    for i, (script, key) in enumerate(rows):
        title = said(script, key, walk(script, key))
        part = out.with_name(f"{out.stem}_row{i}.mp4")
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(part)],
            stdin=subprocess.PIPE)
        seen = {"n": 0, "renderer": None}

        def shoot(p, seen=seen, ffmpeg=ffmpeg, title=title, key=key) -> None:
            n = seen["n"]
            seen["n"] += 1
            t = n / per_second - SETTLE
            if n % every or t < 0.0:
                return
            if seen["renderer"] is None:
                seen["renderer"] = mujoco.Renderer(p.model, height, width)
            seen["renderer"].update_scene(p.data, camera="side")
            frame = Image.fromarray(seen["renderer"].render())
            draw = ImageDraw.Draw(frame)
            draw.text((16, 12), title, fill=(255, 255, 255), font=font)
            held = "key held" if t < HOLD else "key let go"
            draw.text((16, 42), f"{t:.2f} s, {held}" + (f", {slow} times slower" if slow > 1 else ""),
                      fill=(200, 200, 200), font=font)
            ffmpeg.stdin.write(np.asarray(frame).tobytes())

        walk(script, key, on_physics_step=shoot)
        ffmpeg.stdin.close()
        ffmpeg.wait()
        print(title, flush=True)
        parts.append(part)
    inputs = [x for part in parts for x in ("-i", str(part))]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex",
                    f"vstack=inputs={len(parts)}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                   check=True)
    for part in parts:
        part.unlink()
    print(f"-> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="the AI that moves both fighters (a policy.pt)")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, help="write the best script per way here (JSON)")
    parser.add_argument("--show", type=Path, help="take a saved script's steps and say what they did")
    parser.add_argument("--film", type=Path, help="with --show: film the AI's own step above the script's (mp4)")
    parser.add_argument("--slow", type=int, default=1, help="with --film: times slower than real (1, 2, 4 or 8)")
    parser.add_argument("--way", choices=["in", "out", "both"], default="both")
    parser.add_argument("--evals", type=int, default=480, help="tries of the search per way")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold", type=float, default=HOLD, help="seconds the step key is held")
    parser.add_argument("--watch", type=float, default=WATCH, help="seconds after the hold the stepper must stay up")
    parser.add_argument("--recover", type=float, default=RECOVER_LEAN,
                        help="radians the chest may stand off its lean when the watch ends (0: not checked)")
    parser.add_argument("--leg-reach", type=float, default=LEG_REACH, help="radians the legs may turn from the stance")
    parser.add_argument("--trunk-reach", type=float, default=TRUNK_REACH, help="radians the back may turn from the stance")
    parser.add_argument("--max-lean", type=float, default=MAX_LEAN,
                        help="degrees from upright the chest may lean before it costs (0: not checked)")
    args = parser.parse_args()
    settings = {"hold": args.hold, "watch": args.watch, "recover": args.recover, "leg_reach": args.leg_reach,
                "trunk_reach": args.trunk_reach, "max_lean": args.max_lean}
    settle(settings)
    keys = {"in": [IN_KEY], "out": [OUT_KEY], "both": [IN_KEY, OUT_KEY]}[args.way]
    names = {IN_KEY: "in", OUT_KEY: "out"}

    if args.show:
        _init(str(args.base), str(args.folder), settings)
        scripts = json.loads(args.show.read_text(encoding="utf-8"))
        if args.film:
            for key in keys:
                name = args.film.with_name(f"{args.film.stem}_{names[key]}{args.film.suffix}")
                film([(None, key), (scripts[names[key]], key)], name, args.slow)
            return
        for key in keys:
            print(f"step {names[key]}:")
            show(None, key)
            show(scripts[names[key]], key)
        return

    import cma

    found = {}
    with mp.Pool(args.workers, initializer=_init, initargs=(str(args.base), str(args.folder), settings)) as pool:
        for key in keys:
            start = {name: 0.0 for name, _, _ in PARAMS}
            start.update({"push_for": 0.15, "step_for": 0.45})
            es = cma.CMAEvolutionStrategy(to_coordinates(start), 0.2,
                                          {"bounds": [0.0, 1.0], "seed": args.seed + 1, "verbose": -9, "popsize": 16})
            began, done, best = time.time(), 0, (math.inf, None)
            while done < args.evals:
                xs = es.ask()
                losses = [-v for v in pool.map(evaluate, [(x, key) for x in xs])]
                es.tell(xs, losses)
                done += len(xs)
                i = int(np.argmin(losses))
                if losses[i] < best[0]:
                    best = (losses[i], list(xs[i]))
                print(f"step {names[key]}: {done} tries in {time.time() - began:.0f} s, best {-best[0]:.3f}", flush=True)
            found[names[key]] = from_coordinates(best[1])
    _init(str(args.base), str(args.folder), settings)
    for key in keys:
        print(f"step {names[key]}: {json.dumps({k: round(v, 3) for k, v in found[names[key]].items()})}")
        show(None, key)
        show(found[names[key]], key)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
