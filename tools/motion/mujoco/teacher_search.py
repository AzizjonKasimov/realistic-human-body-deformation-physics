"""Finds a scripted punch with the body behind it, for the MuJoCo gym's AI
to copy (`copy_teacher.py --script FILE`): the punching arm straightened and
aimed, the chest and pelvis turned, and the trunk and legs driving the punch,
as force-plate studies of boxers show (the rear leg pushing and the weight
going onto the lead foot before the fist lands: Lenetsky et al. 2020,
`notes/improving-the-engine.md`, Boxing technique). Each part's turn from the
stance, and when the arm sets off and how long the punch goes out, are found
by CMA-ES (pycma, as `fit_copy.py` fits the copy) to do the most damage to a
fighter standing still 0.50, 0.56 and 0.62 body heights off: how hard the
landing turns its head within a blow, as the engine's knockouts and the
gym's damage pay measure it, and its chance to rock that fighter (Rowson et
al. 2012, `rocked.rs`), both by how soon after the key it lands; a miss
scores how far short it passed, and a fall of the puncher within `--watch`
seconds of the key (3 by default) costs more than any landing earns, and a
puncher whose chest has not come back to within `--recover` radians of its
lean at the key by then costs up to half a fall. The base AI (`--base`)
moves both fighters, the puncher's own aims kept but where the script sets
them; `--trunk-reach` and `--leg-reach` bound how far from the stance the
script may turn the back and the legs.

Found on 2026-12-15 (the user's go for punches with the body behind them,
"Yes, start step 2"): today's AI's punches fell 25 to 84 cm short of the jaw
from those distances in both worlds (`print_ai_diagnosis`, `throw_check.py`),
the jab straightening its arm about half way.

The same day, the punch found with 1.5 s of watching and the back and legs
free to turn a radian (`search3.json`) lunged: the lower back at its
33-degree end, the hips 25 to 54 degrees, the rear ankle 57; it landed at
6.7 to 9.1 m/s, and copied into the AI it fell 84 times in 8 fighter-minutes
of its own check (30 before) and 94 times in the engine's 40 fights. Real
boxers lean the chest at most about 23 degrees in a jab and 32 in a cross
(the recordings, `print_recordings_for_viewing`) and land a cross at about
6.2 m/s, a jab at 5.2 (Wan and Liu 2026).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\teacher_search.py --base RUN\\policy.pt --folder output\\mujoco_firm --out SCRIPT.json [--evals 480] [--hand cross]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\teacher_search.py --base RUN\\policy.pt --folder output\\mujoco_firm --show SCRIPT.json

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
from fighter_env import JOINTS  # noqa: E402
from pair_env import CROSS_KEY, IDLE, JAB_KEY, KNOCKOUT_TURN, PairPractice, damage_share  # noqa: E402

SPACINGS = (0.48, 0.54, 0.60)
# Stood still this long before the key, and watched this long after it (s).
SETTLE, WATCH = 0.5, 3.0
# How far the chest's lean may stand from its lean at the key when the watch
# ends (rad; 0: not checked), and what standing out of it costs at most.
RECOVER_LEAN, RECOVER_COST = 0.2, 1.5
# The arm aimed back at its guard for this long once the punch has gone out,
# as `copy_teacher.BACK_FOR`.
BACK_FOR = 0.3
# What a fall of the puncher costs, against a landing's few points.
FALL_COST = 3.0
# Rowson et al. 2012's concussion curve, as `rocked.rs` has it, and how much
# a rock's chance weighs beside the head's turning (the gym's `--pay rock`).
ROCK_EVEN_ODDS, ROCK_SLOPE, ROCK_WEIGHT = 28.3, 0.4439, 2.0

# The joints the script may turn besides the punching arm, by the index of
# `fighter_meta.json`'s `hinge_names`, with how far from the stance (rad).
BODY = {"lower_back": 0, "middle_back": 1, "lead_hip": 7, "lead_knee": 8, "lead_ankle": 9,
        "rear_hip": 13, "rear_knee": 14, "rear_ankle": 15}
BODY_REACH = 1.0
ARMS = ([4, 5, 6], [10, 11, 12])
TRUNK = (0, 1)
# How far from the stance the back's and the legs' joints may turn (rad;
# `--trunk-reach`, `--leg-reach`), and the lead leg's apart (`--lead-leg-reach`;
# None: as the legs'): search 4's cross bent the lead hip 15 and the knee 34
# degrees, lifting the lead foot, and its AI fell back off its sliding rear
# foot, the lead leg in the air (2026-12-15); a boxer's cross plants the lead
# foot and puts the weight on it (Lenetsky et al. 2020; Dinu and Louis 2020).
TRUNK_REACH, LEG_REACH, LEAD_LEG_REACH = BODY_REACH, BODY_REACH, None
LEAD_LEG = ("lead_hip", "lead_knee", "lead_ankle")
# The script's numbers in CMA-ES's order, each with its least and most: the
# shoulder's aim and the trunk's turns as actions (-1 to 1, as the AI's), the
# times in seconds, the body's turns in radians from the stance.
def reach_of(name: str, joint: int) -> float:
    if joint in TRUNK:
        return TRUNK_REACH
    if name in LEAD_LEG and LEAD_LEG_REACH is not None:
        return LEAD_LEG_REACH
    return LEG_REACH


def params() -> list:
    return [("shoulder", -1.0, 1.0), ("out_for", 0.12, 0.28), ("arm_delay", 0.0, 0.12), ("legs_for", 0.05, 0.30),
            ("chest", -1.0, 1.0), ("pelvis", -1.0, 1.0)] + [
        (name, -reach_of(name, joint), reach_of(name, joint)) for name, joint in BODY.items()]


PARAMS = params()
# A fist landing fast earns this much more for each m/s, beside the damage:
# without it the search's punches landed as slow shoves of the whole body,
# 2 to 3 m/s (2026-12-15, the first search).
SPEED_WEIGHT = 0.1
# A boxer's form (`--max-lean`, `--max-foot-lift`; 0: not checked): the
# chest leaning further from upright than this (degrees) at any moment from
# the key to the watch's end, or a foot's middle rising more than this (cm)
# off where it stood at the key, costs `FORM_COST` for each `LEAN_SCALE`
# degrees or `LIFT_SCALE` cm past it. Without them the search's best cross on
# the copy of 2026-12-17 landed at 8.3 m/s by diving: the chest near flat and
# the rear leg kicked up behind; real boxers lean the chest at most about 23
# degrees in a jab and 32 in a cross (the recordings) and keep both feet on
# the floor, the rear heel rising.
# The same for the punching fist rising more than `MAX_FIST_RISE` (cm) over
# the struck jaw while the punch is out (`--max-fist-rise`): the cross found
# with the lean and the feet held landed at 8.1 m/s, then swung on up over
# the other's head like an uppercut; a straight punch goes out and back along
# the line to the jaw.
MAX_LEAN, MAX_FOOT_LIFT, MAX_FIST_RISE = 0.0, 0.0, 0.0
# `--show --trace S`: each action of the first S seconds after the key,
# printed (2026-12-17, the user: the AI's punches looked "hard for them to
# punch", not only slow): the punching arm's aims as sent (-1 to 1 of each
# joint's range), the elbow's and the shoulder's turning, and the fist's
# speed, so that a punch asked for half-heartedly tells from one the body
# held back.
TRACE = 0.0
# How a landing's damage scores (`--score`): "rock", the head's turning over a
# knockout's and twice its chance to rock, as the gym's `--pay rock`; or
# "hard", the turning over a knockout's squared and the rock chance, as
# `--pay hard`, the user's choice of 2026-12-17 ("so that the reward will be
# substantially bigger with more head damage").
SCORE = "rock"
FORM_COST, LEAN_SCALE, LIFT_SCALE = 1.5, 10.0, 5.0


def rock_value(turn: float) -> float:
    """A landing's damage as the search scores it: the head's turning over a
    knockout's, and twice its chance to rock."""
    chance = 1.0 / (1.0 + math.exp(-ROCK_SLOPE * (turn - ROCK_EVEN_ODDS)))
    return min(turn / KNOCKOUT_TURN, 1.0) + ROCK_WEIGHT * chance


def from_coordinates(x) -> dict:
    return {name: lo + (hi - lo) * float(np.clip(v, 0.0, 1.0)) for (name, lo, hi), v in zip(PARAMS, x)}


def to_coordinates(script: dict) -> list:
    return [(script[name] - lo) / (hi - lo) for name, lo, hi in PARAMS]


class Body:
    """The stance's actions and each joint's range, to turn turns into actions."""

    def __init__(self, folder: Path):
        from ppo import stance_action

        meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
        self.ranges = np.array(meta["turn_ranges"])
        self.stance = stance_action(folder)

    def action_for(self, joint: int, turn: float) -> float:
        lo, hi = self.ranges[joint]
        return float(np.clip(2.0 * (turn - lo) / (hi - lo) - 1.0, -1.0, 1.0))


def scripted(action: np.ndarray, punch, script: dict, body: Body) -> np.ndarray:
    """`action` (the AI's 18) with `script` laid over it while `punch` goes
    out and comes back."""
    out = action.copy()
    age = punch.age
    arm = ARMS[punch.hand]
    if age < script["out_for"]:
        if age < script.get("legs_for", script["out_for"]):
            for name, joint in BODY.items():
                # A script without legs leaves them to the AI's own aims,
                # which keep its balance (`"legs": false`).
                if script.get("legs", True) or joint in TRUNK:
                    out[joint] = body.action_for(joint, script[name])
        out[JOINTS + 0] = script["pelvis"]
        out[JOINTS + 1] = script["chest"]
        if age >= script["arm_delay"]:
            out[arm[0]] = script["shoulder"]
            out[arm[1]] = -1.0
    elif age < script["out_for"] + BACK_FOR:
        out[arm] = body.stance[arm]
        out[JOINTS:] = 0.0
    return out


# Each worker's base AI and body, loaded once.
_ACT = None
_BODY = None
_FOLDER = None


def settle(settings: dict) -> None:
    """Sets the search's settings (`main`'s options) in this process: each
    worker is a fresh process on Windows, which kept the defaults, so
    `--spacings` was thrown at the defaults' distances in the workers."""
    global SPACINGS, WATCH, RECOVER_LEAN, TRUNK_REACH, LEG_REACH, LEAD_LEG_REACH, PARAMS, MAX_LEAN, MAX_FOOT_LIFT
    global MAX_FIST_RISE, SCORE
    SPACINGS = tuple(settings["spacings"])
    WATCH, RECOVER_LEAN = settings["watch"], settings["recover"]
    TRUNK_REACH, LEG_REACH = settings["trunk_reach"], settings["leg_reach"]
    LEAD_LEG_REACH = settings.get("lead_leg_reach")
    MAX_LEAN, MAX_FOOT_LIFT = settings.get("max_lean", 0.0), settings.get("max_foot_lift", 0.0)
    MAX_FIST_RISE = settings.get("max_fist_rise", 0.0)
    SCORE = settings.get("score", "rock")
    PARAMS = params()


def _load(base: str, folder: str, settings: dict | None = None) -> None:
    global _ACT, _BODY, _FOLDER
    import torch

    if settings is not None:
        settle(settings)

    torch.set_num_threads(1)
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    _FOLDER = Path(folder)
    saved = torch.load(base, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(_FOLDER)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])

    def act(obs):
        with torch.no_grad():
            mean = torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32)))).numpy()
        return mean

    def engine(actions):
        return engine_action(torch.as_tensor(actions)).numpy()

    _ACT = (act, engine)
    _BODY = Body(_FOLDER)


def throw(script: dict | None, hand: int, spacing: float, on_physics_step=None) -> dict:
    """The scripted punch of `hand` (the base AI's own with `script` None)
    thrown at the other fighter standing still `spacing` body heights off:
    what it did. `on_physics_step(p)` is called after each physics step, for
    films (`film_punch.py`)."""
    act, engine = _ACT
    pair_env.START_SPACINGS = (spacing,)
    p = PairPractice(_FOLDER, 0, vary=False, pay="damage")
    obs = p.reset()
    if on_physics_step is not None:
        p.on_physics_step = lambda: on_physics_step(p)
    for s in p.sides:
        s.player = IDLE
    s0, s1 = p.sides
    for _ in range(int(round(SETTLE * 30))):
        obs, *_ = p.step(engine(act(obs)))
    s0.keys.append(JAB_KEY if hand == 0 else CROSS_KEY)
    obs, *_ = p.step(engine(act(obs)))
    punch = s0.punch
    nearest = 9.0
    hips0 = float(s0.f.own(s0.f.pelvis[1])[0])
    hips_most = 0.0
    lean0 = s0.f.leans()[1]
    # The form read-outs: the chest's lean from upright at its most (degrees),
    # and each foot's middle risen at its most off where it stood (cm).
    feet0 = [float(s0.f.own(foot)[1]) for foot in s0.f.feet]
    lean_most, lift_most, rise_most = abs(math.degrees(lean0)), 0.0, -100.0
    arm = ARMS[hand]
    fist_then = p.data.site_xpos[s0.knuckles[hand]].copy()
    if TRACE > 0.0:
        print(f"      s   shoulder aim  elbow aim  wrist aim | shoulder turns  elbow turns (rad/s) | fist m/s")
    for i in range(int(round(WATCH * 30))):
        own = act(obs)
        if s0.punch is not None and script is not None:
            own[0] = scripted(own[0], s0.punch, script, _BODY)
        obs, pay, fell, out, info = p.step(engine(own))
        if TRACE > 0.0 and (i + 1) / 30.0 <= TRACE:
            fist = p.data.site_xpos[s0.knuckles[hand]].copy()
            turning = p.data.qvel[s0.f.vadr[arm]]
            print(f"   {(i + 1) / 30.0:5.3f}  {own[0][arm[0]]:+11.2f}  {own[0][arm[1]]:+9.2f}  {own[0][arm[2]]:+9.2f} | "
                  f"{turning[0]:+14.1f}  {turning[1]:+11.1f}          | {float(np.linalg.norm(fist - fist_then)) * 30.0:7.2f}")
            fist_then = fist
        hips_most = max(hips_most, (float(s0.f.own(s0.f.pelvis[1])[0]) - hips0) * p.H)
        lean_most = max(lean_most, abs(math.degrees(s0.f.leans()[1])))
        lift_most = max(lift_most, max((float(s0.f.own(foot)[1]) - y0) * p.H * 100.0
                                       for foot, y0 in zip(s0.f.feet, feet0)))
        if s0.punch is not None:
            fist, jaw = p.data.site_xpos[s0.knuckles[hand]], p.data.site_xpos[s1.jaw_site]
            rise_most = max(rise_most, 100.0 * float(fist[2] - jaw[2]))
        if fell[0]:
            return {"fell": True, "landed": punch.landed_after is not None,
                    "turn": getattr(punch, "head_turn", 0.0), "speed": punch.landed_speed or 0.0}
        if punch.landed_after is None:
            k, j = p.data.site_xpos[s0.knuckles[hand]], p.data.site_xpos[s1.jaw_site]
            nearest = min(nearest, float(np.hypot(j[0] - k[0], k[2] - j[2])))
        if out[0]:
            break
    landed = punch.landed_after is not None
    return {"fell": False, "landed": landed, "turn": float(getattr(punch, "head_turn", 0.0)) if landed else 0.0,
            "speed": float(punch.landed_speed or 0.0), "after": float(punch.landed_after or 0.0),
            "miss": 0.0 if landed else nearest, "hips_cm": 100.0 * hips_most,
            "lean_off": abs(float(s0.f.leans()[1]) - float(lean0)), "lean_most": lean_most,
            "lift_most": lift_most, "rise_most": rise_most}


def unrecovered(result: dict) -> float:
    """What a puncher still out of its lean as the watch ends costs, and a
    boxer's form broken (`MAX_LEAN`, `MAX_FOOT_LIFT`)."""
    cost = 0.0
    if RECOVER_LEAN > 0.0:
        cost += RECOVER_COST * float(np.clip((result["lean_off"] - RECOVER_LEAN) / RECOVER_LEAN, 0.0, 1.0))
    if MAX_LEAN > 0.0:
        cost += FORM_COST * max(result["lean_most"] - MAX_LEAN, 0.0) / LEAN_SCALE
    if MAX_FOOT_LIFT > 0.0:
        cost += FORM_COST * max(result["lift_most"] - MAX_FOOT_LIFT, 0.0) / LIFT_SCALE
    if MAX_FIST_RISE > 0.0:
        cost += FORM_COST * max(result["rise_most"] - MAX_FIST_RISE, 0.0) / LIFT_SCALE
    return cost


def score(result: dict) -> float:
    if result["fell"]:
        return -FALL_COST
    if result["landed"]:
        soon = damage_share(KNOCKOUT_TURN, result["after"])
        turn = result["turn"]
        value = rock_value(turn)
        if SCORE == "hard":
            value += min(turn / KNOCKOUT_TURN, 1.0) ** 2 - min(turn / KNOCKOUT_TURN, 1.0)
        return (value + SPEED_WEIGHT * result["speed"]) * soon - unrecovered(result)
    return -result["miss"] - unrecovered(result)


def evaluate(job) -> float:
    x, hand = job
    script = from_coordinates(x)
    return float(np.mean([score(throw(script, hand, spacing)) for spacing in SPACINGS]))


def show(script: dict, hand: int) -> None:
    for spacing in SPACINGS:
        r = throw(script, hand, spacing)
        if r["fell"]:
            what = "the puncher fell"
        elif r["landed"]:
            what = (f"landed at {r['speed']:.1f} m/s, {1000 * (r['after'] + 1 / 30):.0f} ms after the key, turning the head "
                    f"{r['turn']:.1f} rad/s (rock chance {rock_value(r['turn']) - min(r['turn'] / KNOCKOUT_TURN, 1.0):.2f} "
                    f"/ {ROCK_WEIGHT:.0f})")
        else:
            what = f"missed by {100 * r['miss']:.0f} cm"
        lean = f", the chest {math.degrees(r['lean_off']):.0f} degrees off its lean {WATCH:.1f} s on" if "lean_off" in r else ""
        form = (f"; the chest leant {r['lean_most']:.0f} degrees at most, a foot rose {r['lift_most']:.0f} cm, "
                f"the fist went {r['rise_most']:.0f} cm over the jaw" if "lean_most" in r else "")
        print(f"   from {spacing:.2f} body heights: {what}; hips forward {r.get('hips_cm', 0.0):.0f} cm at most{lean}{form}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="the AI that moves both fighters (a policy.pt)")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, help="write the best script per hand here (JSON)")
    parser.add_argument("--show", type=Path, help="throw a saved script's punches and say what they did")
    parser.add_argument("--hand", choices=["jab", "cross", "both"], default="both")
    parser.add_argument("--evals", type=int, default=480, help="tries of the search per hand")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spacings", type=float, nargs="*", help="throw from these distances (body heights)")
    parser.add_argument("--start", type=Path, help="start the search from a saved script (JSON) rather than the old copied punch")
    parser.add_argument("--watch", type=float, default=WATCH, help="seconds after the key the puncher must stay up")
    parser.add_argument("--recover", type=float, default=RECOVER_LEAN,
                        help="radians the chest may stand off its lean at the key when the watch ends (0: not checked)")
    parser.add_argument("--trunk-reach", type=float, default=TRUNK_REACH, help="radians the back may turn from the stance")
    parser.add_argument("--leg-reach", type=float, default=LEG_REACH, help="radians the legs may turn from the stance")
    parser.add_argument("--lead-leg-reach", type=float, help="radians the lead leg may turn (default: as --leg-reach)")
    parser.add_argument("--max-lean", type=float, default=MAX_LEAN,
                        help="degrees from upright the chest may lean before it costs (0: not checked)")
    parser.add_argument("--max-foot-lift", type=float, default=MAX_FOOT_LIFT,
                        help="cm a foot's middle may rise before it costs (0: not checked)")
    parser.add_argument("--score", choices=["rock", "hard"], default="rock",
                        help="a landing's damage scored as the gym's --pay rock, or squared as --pay hard")
    parser.add_argument("--trace", type=float, default=0.0,
                        help="with --show: print each action of this many seconds after the key (the arm's aims, turning, fist speed)")
    parser.add_argument("--max-fist-rise", type=float, default=MAX_FIST_RISE,
                        help="cm the punching fist may go over the struck jaw before it costs (0: not checked)")
    args = parser.parse_args()
    settings = {"spacings": list(args.spacings or SPACINGS), "watch": args.watch, "recover": args.recover,
                "trunk_reach": args.trunk_reach, "leg_reach": args.leg_reach, "lead_leg_reach": args.lead_leg_reach,
                "max_lean": args.max_lean, "max_foot_lift": args.max_foot_lift, "max_fist_rise": args.max_fist_rise,
                "score": args.score}
    settle(settings)
    hands = {"jab": [0], "cross": [1], "both": [0, 1]}[args.hand]
    names = ("jab", "cross")

    if args.show:
        global TRACE
        TRACE = args.trace
        _load(str(args.base), str(args.folder), settings)
        scripts = json.loads(args.show.read_text(encoding="utf-8"))
        for hand in hands:
            print(f"{names[hand]}: {json.dumps(scripts[names[hand]])}")
            show(scripts[names[hand]], hand)
        return

    import cma

    # Start where the copied punches began (`copy_teacher.SCRIPT`), the body
    # in its stance.
    starts = {0: {"shoulder": 0.40, "out_for": 0.26, "arm_delay": 0.0, "legs_for": 0.2, "chest": -1.0, "pelvis": 0.0},
              1: {"shoulder": 0.25, "out_for": 0.20, "arm_delay": 0.0, "legs_for": 0.2, "chest": 1.0, "pelvis": 1.0}}
    saved = json.loads(args.start.read_text(encoding="utf-8")) if args.start else {}
    found = {}
    with mp.Pool(args.workers, initializer=_load, initargs=(str(args.base), str(args.folder), settings)) as pool:
        for hand in hands:
            start = saved.get(names[hand]) or dict(starts[hand], **{name: 0.0 for name in BODY})
            es = cma.CMAEvolutionStrategy(to_coordinates(start), 0.1 if args.start else 0.2,
                                          {"bounds": [0.0, 1.0], "seed": args.seed + 1, "verbose": -9,
                                           "popsize": 16})
            began = time.time()
            done = 0
            best = (math.inf, None)
            while done < args.evals:
                xs = es.ask()
                losses = [-v for v in pool.map(evaluate, [(x, hand) for x in xs])]
                es.tell(xs, losses)
                done += len(xs)
                i = int(np.argmin(losses))
                if losses[i] < best[0]:
                    best = (losses[i], list(xs[i]))
                print(f"{names[hand]}: {done} tries in {time.time() - began:.0f} s, best score {-best[0]:.3f}", flush=True)
            found[names[hand]] = from_coordinates(best[1])
    _load(str(args.base), str(args.folder), settings)
    for hand in hands:
        print(f"{names[hand]}: {json.dumps({k: round(v, 3) for k, v in found[names[hand]].items()})}")
        show(found[names[hand]], hand)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
