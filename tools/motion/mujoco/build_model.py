"""Builds a rigid MuJoCo copy of the movement AI's fighter from the engine's
skeleton read-out (`print_skeleton`, `output/mujoco/skeleton.json`).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\build_model.py [--skeleton FILE] [--out DIR]

Writes `fighter.xml` (MJCF) and `fighter_meta.json` (what the practice gym,
`fighter_env.py`, needs to read the copy as the engine reads its fighter)
into `--out` (default `output/mujoco`).

The copy, seen from the side as the engine's fighter is (planar: the pelvis
slides forward and up and turns, every joint turns about the same axis):
- each of the 17 bones the AI moves is a rigid body with its piece's mass,
  centre and turning mass (the bone with its share of the flesh, `sides.rs`);
  the four ribs, held to the chest by joints of their own in the engine, are
  welded to it here;
- each of the 16 joints the AI turns is a hinge at the point its second bone
  turns about, counted as the AI counts it (0 at the joint's aim in the
  stance, `follow::read_fighter`), within the engine's range;
- the trunk turns as the engine's does (`one_ai::trunk_turns`,
  `World::aim_joints`): each shoulder's joint slides forward and back
  across the chest and each hip's along the pelvis, on slide joints held
  by stiff servos, the gym moving their aims from the AI's two trunk
  outputs no faster than the engine's seats move (`fighter_env.Practice`);
- each joint's muscles are a position servo with the engine's stiffness and
  damping (`JointDrive`), its aim moved toward what the AI asks with one time
  constant for the muscles switching on (15 ms in the engine, 50 ms off), the
  damping holding the joint to the aim's speed as the engine's does
  (`World::aim_joints`'s `swing_speed`), and the whole held within the
  muscles' strength each way (the joint's `actuatorfrcrange`);
- with shoulders (`src/simulation/shoulders.rs`, the export's `shoulders`), each
  arm hangs on a shoulder blade, a body of its own that slides on the chest
  within its range, pushed by a force the gym works out from its muscles and the
  trunk's turning (`fighter_env.Shoulders`) in place of a servo;
- the soles are two spheres each, heel and ball, gripping with the engine's
  floor grip (0.9, `Materials::floor_grip`): on stiff feet (the export's
  `rest_m`) round each end of the foot's
  bone, as wide as the height the engine's hold bears that end from;
  otherwise where the flesh of the lead foot's sole meets the floor in the
  stance, the heel's touching nothing (`HEEL_TOUCHES`). Each of the trunk's
  bones is a capsule set forward of it, its front where the skin lies (the
  export's `skin_across_m`), since the spine runs along the back
  (`trunk_capsule`); every other bone is a capsule as thick as its skin lies
  from it. They touch the floor but not
  each other.
- a sparring partner for the punches: the fighter's mirror image standing
  `OPPONENT_APART` body heights off, facing it (MuJoCo's mocap body, which
  the gym moves), its trunk fixed, its guard's arms on springy shoulders
  and elbows, and its head on springs forward and up, which gives as a fist
  lands; it touches only the fighter's arms (upper arms, forearms, fists),
  which touch nothing else of it but the floor.
- the soft flesh's hold on the wrists, which leaves the engine's short of
  their aims, as a spring and a damper (`FLESH_HOLD`), and turning mass on
  the wrists and the back, whose muscles would otherwise shake them from
  step to step (`WRIST_ARMATURE`, `BACK_ARMATURE`);
- the ends of the joints' ranges and the floor as firm as the game's
  (`FIRM_SECONDS`), and a neck slowed by its discs and ligaments
  (`NECK_DAMPING`), whose muscles build their force slowly: the joints of the
  meta's `answering`, whose pull the gym solves within the step
  (`fighter_env.Fighter.answer`).
- a back of vertebrae (`Materials::fighter_spine`, the export's `spine`,
  2026-12-19): each of its nine joints a hinge with its own range and its
  discs' and ligaments' spring, and its two long muscles, in the places of
  the rods' hinges among the AI's 16, MuJoCo's fixed tendons: a servo on the
  sum of the joints a muscle crosses, pulling each of them alike, as the
  engine's do (`spine.rs`).
The game's own fighters stand on this very skeleton (`one_skeleton.rs`, through
`export_skeleton.py`), so what is set here holds for both; change it here alone.
Not copied: the soft flesh and joints otherwise (the neck's and head's hold
among them), tiring. The muscles' strength falling with speed
(`muscle_speed_strength`) and, in the pair, their switching on and off
(`muscle_activation`) are the gym's (`fighter_env`, `pair_env`), step by
step, on the joints the meta names (`SPEED_STRENGTH_JOINTS`,
`SWITCHING_JOINTS`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# The hinges the AI turns, in its order (`profile::Hinge::ALL`), with the
# names its inputs and outputs go by (`learner_health.py`).
HINGE_NAMES = [
    "lower_back", "middle_back", "neck", "head",
    "lead_shoulder", "lead_elbow", "lead_wrist", "lead_hip", "lead_knee", "lead_ankle",
    "rear_shoulder", "rear_elbow", "rear_wrist", "rear_hip", "rear_knee", "rear_ankle",
]
# The muscles' one time constant for switching on, in seconds (the engine:
# 15 ms on, 50 ms off, `stance.rs`); the gym may change it per try.
MUSCLE_TIME = 0.02
# The physics' own step: four for each of the engine's 60 steps a second,
# as the engine's substeps; 8 for each of the AI's 30 actions a second.
TIMESTEP = 1.0 / 240.0
# The sole's spheres: how thick, in metres.
SOLE_RADIUS = 0.012
# How firmly a joint stops at the ends of its range and the floor bears what
# lies on it: within the two steps MuJoCo allows at least (`solref`), nearly all
# of it at once (`solimp`). MuJoCo's own are 3 to 18 times softer: in the game a
# limp body lying on its folded back bent it 59 degrees past its end, a struck
# head went twice as far past its own and sprang back harder, and a foot stamped
# down at the end of a cross sank 12 mm into the floor, its bone showing through
# its sole (2026-12-25).
FIRM_SECONDS = 2.0 * TIMESTEP
STOP_TAKES = "0.95 0.99 0.01 0.5 2"
# MuJoCo bears two shapes on each other midway between what the two ask for (4.1
# has no weight of its own for either). With these the floor bears every shape as
# fast as a joint stops, and one fighter meets the other about as softly as with
# MuJoCo's own 0.02 s, as flesh does. No firmer than so: where the floor took 0.99 of a
# push at once, 0.975 here, a few of 2,048 worlds a minute blew up on the GPU, in its
# single precision, and an AI learned nothing but no numbers from them (2026-12-26).
# What the game's floor lacks for that it makes up by stopping a foot before it goes
# in (`src/skeleton`, `Model::stops_ahead`).
SHAPE_SECONDS, SHAPE_TAKES = 0.016, "0.9 0.95 0.001 0.5 2"
FLOOR_SECONDS, FLOOR_TAKES = 0.0005, "0.9999 0.9999 0.001 0.5 2"
# How much harder than the floor's push its friction holds (MuJoCo's
# impratio, with elliptic cones): at 1, MuJoCo's soft friction let a planted
# rear foot creep back 45 cm in 3 s at a fifth of its grip.
IMPRATIO = 10
# The toes of a whole foot (`src/simulation/feet.rs`): in the engine they have
# no motion of their own, only a spring, and their weight is the foot's. The
# copy hangs them on a hinge, as light as it can hold still: this much of the
# foot's weight, in kg, and this turning mass on the hinge (kg m^2).
TOES_KG = 0.05
TOES_ARMATURE = 0.005
# Every capsule at least this thick, in metres.
THINNEST = 0.02
# Turning mass added to each leg joint (MuJoCo's armature, kg m^2). Without
# it the copy's feet bounced on the floor about ten times a second while it
# stood still, and each bounce slid the rear foot back: 30 cm in 2 s holding
# the stance, where the engine's feet stay within 1 cm (`replay.py`,
# 2026-12-13). Fitted by `fit_copy.py` on the engine's runs of ten scripts:
# it took the copy's gap to the engine from 5.27 to 3.10 (centimetres and
# hundredths of a radian), on the scripts kept out of the fit too. Armature
# on the arms closed a little more but slowed the jab to 4.85 m/s against
# the engine's 5.73, so the arms have none.
LEG_ARMATURE = 0.02
LEG_JOINTS = {"lead_hip", "lead_knee", "lead_ankle", "rear_hip", "rear_knee", "rear_ankle"}
# The flesh's hold on the wrists: a spring (N m/rad) resting where the
# settled fighter's wrist stands, and a damper (N m s/rad). Given the same
# aims, the engine's wrists settled at 72 to 83% of the copy's turn, where
# nothing but their muscles held the copy's (`hold_check.py`, 2026-12-14):
# most likely the engine's soft flesh round them, which the rigid copy
# lacks. Fitted with CMA-ES on the engine's holds of each wrist, 0.3 rad up
# and down for 1.2 s, with the armature below: the copy's gap to them went
# from 0.137 to 0.012 rad. The engine's neck and head are held so too (35 to
# 42% and 52 to 63% of the copy's turn), but a spring and damper fitted
# there (232 and 154 N m/rad, 14.9 and 2.7 N m s/rad) halved how far the
# AIs' landings turned the struck head, the damage the punches are paid by,
# and the springs alone doubled how far the scripted jab turned it
# (`replay.py --blows`): not copied until a hold that matches both is found.
FLESH_HOLD = {"lead_wrist": (15.9, 1.15), "rear_wrist": (15.9, 1.15)}
# Turning mass added to each wrist (armature, kg m^2), fitted with the
# wrists' hold. Without it the hand was so light that one of the copy's steps
# at the wrist's full strength changed its turning by about 67 rad/s: aimed
# anew, its pull swung between its full strength each way from step to step
# and the hand flew past its aim to the end of its range (1.4 to 1.9 times
# the move, where the engine's settles without swinging past), and while
# the AIs practised in pairs the wrists' speed swung so on 30 to 39% of the
# physics steps, the elbows' on 6 to 8% (2026-12-14). With it, 0.4% and
# 0.2%. The engine's own muscles cannot swing so: they give only what the
# speed their pull leaves lets them (`JointDrive::give_at_own_speed`).
WRIST_ARMATURE = 0.0046
WRIST_JOINTS = {"lead_wrist", "rear_wrist"}
# Turning mass added to the back's two bends (armature, kg m^2), for the same
# fault, which the neck had too (2026-12-19). MuJoCo damps a
# muscle over the step itself only while it pulls under its strength; one
# asked for more pulls its full strength for the whole step, and where the
# pieces between two muscles are light enough (under half the damping times
# the step: 0.16 at the back, 0.02 at the neck) that flips their speed, so
# the next step asks for as much the other way. The middle of the back swung
# between +20 and -25 rad/s from step to step and folded within 0.3 s of
# holding the stance, a back of vertebrae worst (its joints went 0.10 rad
# off the engine's on average over holds of the trunk's and neck's joints,
# `hold_check.py`; 0.013 with these), and the rods' back swung 93% past an
# aim that the engine's settles at within 20%. Reckoned through a bend's
# joints together, 0.1 is a few hundredths of the trunk's own turning mass.
BACK_ARMATURE = 0.1
BACK_JOINTS = {"lower_back", "middle_back"}
# How much the neck's own discs and ligaments slow each of its two joints, in
# N m s/rad: 0.19 for the two in a row, where a model of the neck slows its 8
# small joints from the chest to the skull by 0.78 to 2.75 each, 0.17 in a row
# (PMC6023174, Table 1; a model's settings, not measured). Until 2026-12-26 the
# copy had a turning mass of 0.01 kg m^2 there instead, for the fault above, which
# muscles solved within the step do not have (`fighter_env.Fighter.answer`): with
# it a blow of 16 N s on the jaw turned the game's head by 23 rad/s, where the
# engine's own neck, fitted to real ones, let it turn by 31. With neither the head
# turned as fast as that but sprang back twice as far, and the flesh of the neck
# and the chest tore several times as often as it had.
NECK_DAMPING = 0.375
NECK_JOINTS = {"neck", "head"}
# How far a soft-pinned joint (the export's `pin`) may part before it stops,
# in metres: the engine's soft hold has no stop, but its fibres tear long
# before this.
PIN_ROOM = 0.05
# The joints whose muscles weaken with speed (`muscle_speed_strength`) and,
# in the pair, switch on and off (`muscle_activation`) as the engine's do,
# by the AI's order (`fighter_env.strength_shares`, `pair_env`): the arms,
# the neck and the head as before, and the legs. With neither rule on the
# legs, the AIs' own leg moves carried the copy's hips about 1.6 times as
# far as the engine's (a step in, its actions replayed: 0.78 and 0.72 m/s
# where the engine's went 0.46 and 0.45), and practice past about 2 million
# samples learned to lean on those long steps, which fall short in the
# engine (`replay_ai.py`, 2026-12-14). With both: 0.68 and 0.63, the hips
# dipping as the engine's do and the leg joints turning as its do. Since
# 2026-12-16 every joint switches on and off and the back weakens with speed
# too, as the engine's and real muscles do (Thelen 2003's 15 and 50 ms): with
# the arms and back switched on at once, the AIs' crosses came out of the
# copy a fifth faster than out of the engine for the same actions (the fist
# at most 7.2 to 7.5 m/s against 5.2 to 5.9, `replay_ai.py --blows`), which
# practice learned to lean on; with them, 4.5 to 6.1 against 5.1 to 5.2.
SPEED_STRENGTH_JOINTS = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
SWITCHING_JOINTS = list(range(16))
# Whether the heel's sphere touches the floor. With a hard heel to rock on,
# the copy's lead foot stepped 11 cm forward as the 3.4-million-sample AI
# crossed, its hips going forward, where the engine's foot slid 4 cm back
# and its hips went back at 0.18 m/s; without it the copy's went back at
# 0.10 (`replay_ai.py`, 2026-12-14). With the leg rules too, the engine's
# random keys found the longer practice's AI worse in the copy as in the
# engine (a fighter-minute's head turning 82 to 64 rad/s, the engine's 94 to
# 41), where the copy without the three had found it no worse (95 to 97).
# The engine's lead heel does bear weight, mostly through its soft flesh
# (about 0.2 of the body's weight, its hold 0.06 to 0.1; `foot_loads.py`):
# a heel, hard or soft (a 0.03 s contact), brought the copy's loads nearer
# (the rear foot's 60% standing to 64 and 68%, the engine's 66%), but made
# its steps in the AIs' own moves, replayed open loop, longer still than
# the engine's (the 3.4-million-sample AI's step in 87 and 105 cm against
# 84 without a heel and the engine's 55), so none is built in.
HEEL_TOUCHES = False
# The sparring partner: how far apart the two fighters' stand points are as
# built, in body heights (the game's, `view::FIGHTER_SPACING`); its head's
# springs (N/m, N s/m) and mass (kg, a head and a neck); its guard's
# shoulders' and elbows' springs (N m/rad, N m s/rad); its head's sphere,
# how far toward the fighter from its skull's middle and how big (metres).
OPPONENT_APART = 0.52
HEAD_SPRING, HEAD_DAMPING, HEAD_MASS = 3000.0, 150.0, 5.0
GUARD_SPRING, GUARD_DAMPING = 300.0, 15.0
HEAD_FORWARD, HEAD_RADIUS = 0.02, 0.10
# The trunk's slides: their servos' stiffness (N/m) and damping (N s/m),
# stiff enough to carry an arm or a leg as the engine's seats move them.
SEAT_SPRING, SEAT_DAMPING, SEAT_FORCE = 40000.0, 900.0, 4000.0
# The most a shoulder's muscles are ever told to push it with, either way (N): over
# what they can give stretched (`shoulders.rs`).
SHOULDER_FORCE = 2000.0
# Collision groups: the floor (1), the fighter (2), its arms (4), the
# partner (8); each pair that touches: floor and fighter, arms and partner.
FIGHTER, ARMS, PARTNER = ("2", "1"), ("6", "9"), ("8", "4")
# Two fighters practising against each other (`pair.xml`, `pair_env.py`), as
# the engine's practice has them (`pairs.rs`, the user's go of 2026-12-14):
# the second is the first turned to face it, its names begun with `b_`, built
# this many body heights apart, hips to hips (the practice sets each try's
# gap). What of one touches what of the other follows the engine's side view
# (`mover::stand_in_the_way`, `clash.rs`): an arm held beside its fighter,
# as an arm in the guard is unless its fighter blocks, meets nothing of the
# other; an arm throwing a punch meets the other's body (trunk and head) and
# legs, and passes the other's punching arm; legs pass legs; bodies meet
# bodies. Each part's (contype, conaffinity), the first fighter's body 2,
# legs 4 and punching arms 8, the second's 16, 32 and 64, everything touching
# the floor (1); `striking` is what the practice gives an arm while its punch
# is under way. Unlike the engine, where a leg meets the other's trunk, here
# legs pass the other's body too (`--legs-meet-bodies` as the engine has it):
# practised where a raised leg could shove the other's trunk while the rear
# sole held, the AIs learned to kick with the front leg, and in the engine,
# where the shove's push back slid the rear foot, they fell over backward
# (2026-12-15; the user: "make it the same so that the leg will just pass
# through").
PAIR_PREFIXES = ("", "b_")
PAIR_BUILT_APART = 0.52
PAIR_BITS = (
    {"body": ("2", "81"), "legs": ("4", "65"), "arms": ("0", "1"), "striking": ("8", "49")},
    {"body": ("16", "11"), "legs": ("32", "9"), "arms": ("0", "1"), "striking": ("64", "7")},
)
# The bits as the engine has them, legs meeting the other's body.
PAIR_BITS_LEGS_MEET_BODIES = (
    {"body": ("2", "113"), "legs": ("4", "81"), "arms": ("0", "1"), "striking": ("8", "49")},
    {"body": ("16", "15"), "legs": ("32", "11"), "arms": ("0", "1"), "striking": ("64", "7")},
)


# How round the front of the trunk is at most, in metres (`trunk_capsule`).
TRUNK_ROUND = 0.08
# How high a knee's joint stands over the floor with the knee on it, in metres:
# on the front of the bent knee, the kneecap in its groove, about 5 cm from where
# the joint turns, as the engine's fighters' knees bear on the floor
# (`bony_ends.rs`). Rounded off as thick as the whole thigh's flesh, the copy
# knelt 8 cm up, and an AI that had learned to get up off its knees there could not
# bring a foot forward under the engine's fighter (2026-12-20).
KNEE_REST = 0.052


def own_to_world(place, height_m: float) -> np.ndarray:
    """A place in the fighter's own frame (forward and up, body heights) in
    the copy's world (metres: x forward, z up, y out of the picture)."""
    return np.array([place[0] * height_m, 0.0, place[1] * height_m])


def angle_of(a: np.ndarray, b: np.ndarray) -> float:
    """The angle of the line from `a` to `b` in the picture's plane,
    counterclockwise from forward (x), as the fighter's own frame counts."""
    return math.atan2(b[2] - a[2], b[0] - a[0])


def fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skeleton", type=Path, default=Path("output/mujoco/skeleton.json"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--legs-meet-bodies", action="store_true",
                        help="build the pair with legs meeting the other fighter's body, as the engine has it")
    parser.add_argument("--flesh-hold", type=Path,
                        help="a JSON of hinge name: [spring N m/rad, damper N m s/rad] as fit_holds.py writes, "
                             "laid over FLESH_HOLD (hinges with a spring and a damper of 0 left out)")
    args = parser.parse_args()
    global PAIR_BITS
    if args.legs_meet_bodies:
        PAIR_BITS = PAIR_BITS_LEGS_MEET_BODIES
    if args.flesh_hold:
        for name, (spring, damper) in json.loads(args.flesh_hold.read_text(encoding="utf-8")).items():
            if name not in HINGE_NAMES:
                raise SystemExit(f"--flesh-hold: no hinge {name}")
            if spring > 0.0 or damper > 0.0:
                FLESH_HOLD[name] = (float(spring), float(damper))

    s = json.loads(args.skeleton.read_text(encoding="utf-8"))
    H = s["units"]["height_m"]
    if s["units"]["facing"] != 1:
        raise SystemExit("the read-out is of a fighter facing left; build from one facing right")
    bones = {b["index"]: b for b in s["bones"]}
    joints = s["joints"]
    rig = s["rig"]
    hinges = [next(j for j in joints if j["index"] == index) for index in rig["hinges"]]

    # Each bone's ends in the copy's world as the fighter stands settled.
    ends = {i: (own_to_world(b["a"], H), own_to_world(b["b"], H)) for i, b in bones.items()}

    # A back of vertebrae: its joints, each a hinge of the copy beside the
    # AI's, and the two hinges of the AI's that are long muscles over them.
    # A long muscle's turn is the sum of its joints' (MuJoCo's fixed tendon),
    # so each joint counts its own turn less an even share of how far the
    # muscle's aim in the stance lies from where its joints were built.
    spine = s.get("spine")
    levels: dict[int, dict] = {}  # the vertebra's bone: its joint
    long_muscles: dict[int, list[dict]] = {}  # the AI's hinge: its joints
    if spine:
        by_index = {j["index"]: j for j in joints}
        for k, (first, after) in enumerate(spine["regions"]):
            crossed = []
            for level in range(first, after):
                j = by_index[spine["joints"][level]]
                crossed.append({"name": spine["names"][level].replace("-", "_").lower(), "joint": j,
                                "stiffness": spine["stiffness"][level], "damping": spine["damping"][level],
                                "share": spine["share"][level]})
            off = (sum(c["joint"]["turn"] for c in crossed) - hinges[k]["turn"]) / len(crossed)
            for c in crossed:
                c["off"] = off
                levels[c["joint"]["b"]] = c
            long_muscles[k] = crossed

    # The tree: each hinge's second bone hangs from its first.
    parent_of = {h["b"]: (h["a"], k) for k, h in enumerate(hinges) if k not in long_muscles}
    parent_of.update({bone: (c["joint"]["a"], None) for bone, c in levels.items()})
    root = rig["pelvis"]
    ribs = [b["index"] for b in s["bones"] if b["part"] in ("rib", "breastbone", "collarbone")]
    # Each arm on its shoulder blade, and that on the chest: by the blade, the arm's
    # hinge and how far the blade slides.
    shoulders = s.get("shoulders")
    blades: dict[int, tuple[int, list[float]]] = {}
    if shoulders:
        for blade, k, reaches in zip(shoulders["blades"], (4, 10), shoulders["ranges_m"]):
            chest, _ = parent_of[hinges[k]["b"]]
            parent_of[hinges[k]["b"]] = (blade, k)
            parent_of[blade] = (chest, None)
            blades[blade] = (k, reaches)
    children: dict[int, list[int]] = {}
    for child, (parent, _) in parent_of.items():
        children.setdefault(parent, []).append(child)

    # Each body's origin: the root's at the hips (the pelvis's lower end,
    # where the AI reads its hips), a child's where it turns about its
    # parent (its joint's anchor on it).
    origin = {root: ends[root][1].copy()}
    for child, (parent, k) in parent_of.items():
        turns_at = hinges[blades[child][0]] if child in blades else hinges[k] if k is not None else levels[child]["joint"]
        origin[child] = own_to_world(turns_at["anchor_b"], H)

    # The pieces' mass, centre and turning mass; the ribs' added to the chest.
    # A whole rib cage's have none of their own: the engine weighs them in the
    # piece of the vertebrae they are fixed on (`rib_cage.rs`).
    def inertial(index: int):
        p = bones[index]["piece"]
        return p["mass_kg"], own_to_world(p["centre"], H), p["inertia_kgm2"]

    pieces = {i: inertial(i) for i in bones if bones[i]["piece"]}
    # Each rib on the bone it is joined to: the chest's one rod, or the block
    # of vertebrae it hangs from.
    ribs_on: dict[int, list[int]] = {}
    for j in joints:
        if j["b"] in ribs:
            ribs_on.setdefault(j["a"], []).append(j["b"])
    for chest, hung in ribs_on.items():
        hung = [r for r in hung if r in pieces]
        m, c, inertia = pieces[chest]
        total = m + sum(pieces[r][0] for r in hung)
        centre = (m * c + sum(pieces[r][0] * pieces[r][1] for r in hung)) / total
        turning = inertia + m * np.sum((c - centre) ** 2)
        for r in hung:
            mr, cr, ir = pieces[r]
            turning += ir + mr * np.sum((cr - centre) ** 2)
        pieces[chest] = (total, centre, turning)

    # The soles. On stiff feet (the export's `rest_m`) the engine's hold
    # bears each end of a foot's bone, heel and ball, from its own height above
    # the floor, whatever the foot's pitch: a sphere round each end, as wide as
    # that height, touches the floor where the hold begins to bear. Otherwise,
    # where the lead foot's flesh meets the floor, heel and ball, in the foot
    # bone's own frame (from its first end, along it), so that both feet stand
    # on the same soles however the stance pitches them.
    lead_foot, rear_foot = rig["feet"]
    rests = {f["bone"]: f.get("rest_m") for f in s["feet"]}
    firm = all(rests.get(foot) for foot in (lead_foot, rear_foot))
    sole = next(f for f in s["feet"] if f["bone"] == lead_foot)
    fa, fb = ends[lead_foot]
    along = (fb - fa) / np.linalg.norm(fb - fa)
    up = np.array([-along[2], 0.0, along[0]])
    sole_points = []
    for x in sole["sole_span"]:
        floor_point = np.array([x * H, 0.0, 0.0])
        # The sphere's centre a radius above the floor point, in the bone's frame.
        centre_world = floor_point + np.array([0.0, 0.0, SOLE_RADIUS])
        rel = centre_world - fa
        sole_points.append((float(rel @ along), float(rel @ up)))

    def sole_world(foot: int):
        a, b = ends[foot]
        if firm:
            return [a, b]
        along = (b - a) / np.linalg.norm(b - a)
        up = np.array([-along[2], 0.0, along[0]])
        return [a + u * along + v * up for u, v in sole_points]

    def sole_radius(foot: int, at: int) -> str:
        return f"{float(rests[foot][at]):.6f}" if firm else f"{SOLE_RADIUS}"

    friction_feet = s["materials"]["floor_grip"]
    friction_rest = s["materials"]["floor_friction"]
    # A whole foot's toes, which bend at its ball on a spring.
    toes_of = {f["bone"]: f["toes"] for f in s["feet"] if f.get("toes")}
    for foot in toes_of:
        mass, centre, turning = pieces[foot]
        pieces[foot] = (mass - TOES_KG, centre, turning)

    # The turn each hinge reads as the fighter stands settled (`turn`), so
    # that the copy's joint coordinate is the AI's turn: MuJoCo's `ref` is
    # the coordinate of the pose the model is written in.
    lines = []
    lines.append('<mujoco model="side_fighter">')
    lines.append(f'  <compiler angle="radian" autolimits="true"/>')
    lines.append(f'  <option timestep="{TIMESTEP:.8f}" integrator="implicitfast" cone="elliptic" impratio="{IMPRATIO}" gravity="0 0 {-s["materials"]["gravity"]:.5f}"/>')
    lines.append('  <default>')
    lines.append('    <geom contype="2" conaffinity="1" condim="3" friction="%.3f 0.005 0.0001" solref="%g 1" solimp="%s" '
                 'rgba="0.75 0.62 0.52 1"/>' % (friction_rest, SHAPE_SECONDS, SHAPE_TAKES))
    lines.append(f'    <joint type="hinge" axis="0 -1 0" limited="true" actuatorfrclimited="true" '
                 f'solreflimit="{FIRM_SECONDS:.10f} 1" solimplimit="{STOP_TAKES}"/>')
    lines.append('  </default>')
    lines.append('  <visual><global offwidth="1600" offheight="1200"/></visual>')
    lines.append('  <worldbody>')
    lines.append('    <light pos="0 -4 3" dir="0 1 -0.6" diffuse="0.9 0.9 0.9"/>')
    lines.append(f'    <geom name="floor" type="plane" size="20 2 0.1" contype="1" conaffinity="1" friction="0.1 0.005 0.0001" solref="{FLOOR_SECONDS:g} 1" solimp="{FLOOR_TAKES}" rgba="0.35 0.35 0.38 1"/>')
    # A side view drawn flat, as the engine draws its fighters (orthographic,
    # 2.2 m tall), following the hips.
    lines.append('    <camera name="side" mode="trackcom" pos="0 -6 0.95" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="2.2"/>')

    def bone_sites(index: int, body_origin: np.ndarray, indent: str, prefix: str):
        a, b = ends[index]
        out = []
        for name, point in (("a", a), ("b", b), ("mid", (a + b) / 2)):
            out.append(f'{indent}<site name="{prefix}bone{index}_{name}" pos="{fmt(point - body_origin)}" size="0.006"/>')
        return out

    # Where the ends of the chest lie on its lowest and its highest block
    # (`World::chest_ends`), by which its lean is read.
    chest_sites = {}
    if spine:
        first = spine["regions"][1][0]
        chest_sites = {"chest_low": (spine["bones"][first - 1], spine["chest_ends"][0]),
                       "chest_high": (spine["bones"][-1], spine["chest_ends"][1])}
    arm_bones = set(rig["upper_arms"]) | set(rig["forearms"]) | set(rig["hands"])
    leg_bones = set(rig["thighs"]) | set(rig["shins"]) | set(rig["feet"])
    # The fighter alone touches the floor with all of it, and the sparring
    # partner with its arms.
    alone = {"body": FIGHTER, "arms": ARMS}

    def flesh_way(index: int, way: float) -> float:
        """How far bone `index`'s flesh reaches from it `way` eighths of a turn
        clockwise from beyond its `b` end, as the copy's frame turns (the
        engine counts them counterclockwise with y down, `clash::flesh_toward`):
        its flesh that way, between the two nearest ways in proportion, its
        flesh all round where none lies a way."""
        bone = bones[index]
        round_ = bone["flesh_round_m"]
        below = math.floor(way)
        share = way - below
        at = lambda w: round_[int(w) % 8] if round_[int(w) % 8] > 0.0 else bone["flesh_m"]  # noqa: E731
        return at(below) * (1.0 - share) + at(below + 1) * share

    def head_capsule(index: int, body_origin: np.ndarray, indent: str, prefix: str, bits: dict) -> str:
        """The head as the engine's flesh shapes it (`flesh_round`): its skull
        lies nearer the back of the head than the face, so its flesh reaches
        12 cm toward the face and 7 cm back (the copy's round capsule reached
        8 cm each way, and the copied cross that lands in the engine from 0.52
        body heights fell short in the copy). A capsule along the skull, moved
        toward the face by half the difference and as thick as half their sum,
        its ends drawn in to the flesh beyond the skull's ends."""
        a, b = ends[index]
        along = (b - a) / np.linalg.norm(b - a)
        face = np.array([along[2], 0.0, -along[0]])  # a quarter turn clockwise: toward the face
        front, back = flesh_way(index, 2.0), flesh_way(index, 6.0)
        radius = (front + back) / 2.0
        shift = face * (front - back) / 2.0
        top, bottom = flesh_way(index, 0.0), flesh_way(index, 4.0)
        a2 = a + along * max(radius - bottom, 0.0) + shift
        b2 = b - along * max(radius - top, 0.0) + shift
        extra = "" if bits is alone else f' contype="{bits["body"][0]}" conaffinity="{bits["body"][1]}"'
        return (f'{indent}<geom name="{prefix}bone{index}" type="capsule" fromto="{fmt(a2 - body_origin)} '
                f'{fmt(b2 - body_origin)}" size="{radius:.4f}"{extra}/>')

    def trunk_capsule(index: int, body_origin: np.ndarray, indent: str, prefix: str, bits: dict) -> str:
        """A trunk bone's share of the body's front, as the fighter stands: a
        capsule along the bone, set forward of it so that it reaches the skin
        straight in front (`TRUNK_ROUND` thick at most; what lies behind it
        meets the floor alone, `trunk_back`). Round the bone itself, as thick as its skin lies from
        it on the whole, the old copies' chests reached 6 cm in front of their
        spines, where the chest reaches 16 to 21, so that two fighters
        practised some 15 cm inside each other and were thrown off each other
        by the engine's skins; and a vertebra's was a ball 36 cm across, a fat
        belly and neck that the arms punched into (2026-12-20). Lying across
        the bone from skin to skin instead, the slices of two fighters pressed
        together slid between each other like the teeth of two combs and
        pushed each other up and down (`test_pair_gpu.py --lockstep` parted
        on it)."""
        a, b = ends[index]
        ahead, behind = bones[index]["skin_across_m"]
        radius = min((ahead + behind) / 2.0, TRUNK_ROUND)
        set_forward = np.array([ahead - radius, 0.0, 0.0]) - body_origin
        extra = "" if bits is alone else f' contype="{bits["body"][0]}" conaffinity="{bits["body"][1]}"'
        return (f'{indent}<geom name="{prefix}bone{index}" type="capsule" fromto="{fmt(a + set_forward)} '
                f'{fmt(b + set_forward)}" size="{radius:.4f}"{extra}/>')

    def trunk_back(index: int, body_origin: np.ndarray, indent: str, prefix: str) -> str:
        """The same bone's share of the body's back: a capsule as thick as the
        front's, set so that it reaches the skin straight behind. It meets the
        floor alone, so that a fighter can lie on its back (2026-12-20, for
        practice that goes on after a fall): with the front's alone, the copy
        dropped on its back lay on its head, an upper arm and a thigh, its
        trunk touching nothing."""
        a, b = ends[index]
        ahead, behind = bones[index]["skin_across_m"]
        radius = min((ahead + behind) / 2.0, TRUNK_ROUND)
        set_back = np.array([radius - behind, 0.0, 0.0]) - body_origin
        return (f'{indent}<geom name="{prefix}back{index}" type="capsule" fromto="{fmt(a + set_back)} '
                f'{fmt(b + set_back)}" size="{radius:.4f}" contype="0" conaffinity="1"/>')

    def capsule(index: int, body_origin: np.ndarray, indent: str, prefix: str, bits: dict, contact: bool = True):
        if index == rig["skull"] and contact:
            return head_capsule(index, body_origin, indent, prefix, bits)
        if contact and bones[index].get("skin_across_m"):
            return trunk_capsule(index, body_origin, indent, prefix, bits)
        a, b = ends[index]
        radius = max(bones[index]["flesh_m"], THINNEST)
        if index in rig["thighs"]:
            b = b - (b - a) / np.linalg.norm(b - a) * max(radius - KNEE_REST, 0.0)
        if not contact:
            extra = ' contype="0" conaffinity="0"'
        elif index in arm_bones:
            extra = f' contype="{bits["arms"][0]}" conaffinity="{bits["arms"][1]}"'
        elif bits is alone:
            extra = ""
        else:
            part = "legs" if index in leg_bones else "body"
            extra = f' contype="{bits[part][0]}" conaffinity="{bits[part][1]}"'
        return (f'{indent}<geom name="{prefix}bone{index}" type="capsule" fromto="{fmt(a - body_origin)} '
                f'{fmt(b - body_origin)}" size="{radius:.4f}"{extra}/>')

    def toes_block(toes: dict, foot: int, body_origin: np.ndarray, indent: str, prefix: str, touch: str) -> list[str]:
        """The toes of the whole foot whose bone is `foot`: light, on a hinge
        at its ball with the engine's spring and range, the boot's round front
        a sphere bearing on the floor."""
        ball, tip = own_to_world(toes["turns_at"], H), own_to_world(toes["front"], H)
        middle = (tip - ball) / 2.0
        turning = TOES_KG * float(middle @ middle) / 3.0
        low, high = toes["range"]
        name = f"{prefix}toes{foot}"
        return [
            f'{indent}<body name="{name}" pos="{fmt(ball - body_origin)}">',
            f'{indent}  <inertial pos="{fmt(middle)}" mass="{TOES_KG}" diaginertia="{turning:.6g} {turning:.6g} {turning:.6g}"/>',
            f'{indent}  <joint name="{name}" ref="{toes["bent"]:.6f}" springref="0" range="{low:.6f} {high:.6f}" '
            f'stiffness="{toes["stiffness"]:.6g}" damping="{toes["damping"]:.6g}" armature="{TOES_ARMATURE:g}" actuatorfrclimited="false"/>',
            f'{indent}  <geom name="{name}" type="capsule" fromto="0 0 0 {fmt(tip - ball)}" size="{THINNEST}" contype="0" conaffinity="0"/>',
            f'{indent}  <geom name="{prefix}sole{foot}_2" type="sphere" pos="{fmt(tip - ball)}" size="{toes["round_m"]:.6f}" '
            f'friction="{friction_feet:.3f} 0.005 0.0001" rgba="0.3 0.3 0.3 1"{touch}/>',
            f"{indent}</body>",
        ]

    def body_block(index: int, depth: int, prefix: str = "", bits: dict = alone, root_at=None,
                   root_quat: str | None = None) -> list[str]:
        """The fighter's bodies from bone `index` down; the root at `root_at`
        (its hips, as built, if None) turned by `root_quat`."""
        indent = "    " + "  " * depth
        o = origin[index]
        if index == root:
            pos = o if root_at is None else root_at
        else:
            parent, _ = parent_of[index]
            pos = o - origin[parent]
        name = f"{prefix}bone{index}_{bones[index]['part'].replace(' ', '_')}"
        turned = f' quat="{root_quat}"' if index == root and root_quat else ""
        out = [f'{indent}<body name="{name}" pos="{fmt(pos)}"{turned}>']
        inner = indent + "  "
        mass, centre, turning = pieces[index]
        out.append(f'{inner}<inertial pos="{fmt(centre - o)}" mass="{mass:.5f}" diaginertia="{turning:.6g} {turning:.6g} {turning:.6g}"/>')
        if index == root:
            out.append(f'{inner}<joint name="{prefix}root_x" type="slide" axis="1 0 0" limited="false" actuatorfrclimited="false"/>')
            out.append(f'{inner}<joint name="{prefix}root_z" type="slide" axis="0 0 1" limited="false" actuatorfrclimited="false"/>')
            out.append(f'{inner}<joint name="{prefix}root_turn" type="hinge" axis="0 -1 0" limited="false" actuatorfrclimited="false"/>')
        elif index in blades:
            k, (low, high) = blades[index]
            way = np.array([seat_of[hinges[k]["index"]]["way_m_per_px"][0], 0.0, seat_of[hinges[k]["index"]]["way_m_per_px"][1]])
            out.append(f'{inner}<joint name="{prefix}{HINGE_NAMES[k]}_seat" type="slide" axis="{fmt(way / np.linalg.norm(way))}" '
                       f'range="{low:.6f} {high:.6f}" actuatorfrclimited="false"/>')
        else:
            _, k = parent_of[index]
            level = levels.get(index)
            h = hinges[k] if level is None else None
        if index in blades:
            pass
        elif index != root and level is not None:
            # A joint between two vertebrae: its range and its spring, resting
            # where the back was built.
            j, off = level["joint"], level["off"]
            low, high = j["turn_range"]
            out.append(
                f'{inner}<joint name="{prefix}{level["name"]}" ref="{j["turn"] - off:.6f}" range="{low - off:.6f} {high - off:.6f}" '
                f'stiffness="{level["stiffness"]:.6g}" springref="{-off:.6f}" damping="{level["damping"]:.6g}" actuatorfrclimited="false"/>'
            )
        elif index != root:
            low, high = h["turn_range"]
            # A shoulder's or hip's joint slides across the chest or along
            # the pelvis before it turns (the trunk's turn).
            seat = seat_of.get(h["index"])
            if seat is not None and parent_of[index][0] not in blades:
                way = np.array([seat["way_m_per_px"][0], 0.0, seat["way_m_per_px"][1]])
                way = way / np.linalg.norm(way)
                out.append(f'{inner}<joint name="{prefix}{HINGE_NAMES[k]}_seat" type="slide" axis="{fmt(way)}" range="-0.3 0.3" actuatorfrclimited="false"/>')
            hinge = HINGE_NAMES[k]
            # A head or neck joint the engine holds at its own soft rate
            # (`Materials::neck_pin_hertz`): two slides at its anchor, along
            # the main ways of the mass its two pieces put there, each a
            # spring and damper as stiff as the engine's soft hold stands for
            # (that mass times the rate squared; twice the damping ratio
            # times the rate times that mass), so the struck head moves on
            # its neck as in the engine.
            pin = h.get("pin")
            if pin:
                omega = 2.0 * np.pi * pin["hertz"]
                masses, ways = np.linalg.eigh(np.array(pin["mass_kg"], dtype=float))
                for n in range(2):
                    mass, way = masses[n], ways[:, n]
                    out.append(
                        f'{inner}<joint name="{prefix}{hinge}_pin{n}" type="slide" axis="{fmt(np.array([way[0], 0.0, way[1]]))}" '
                        f'range="{-PIN_ROOM:g} {PIN_ROOM:g}" stiffness="{mass * omega * omega:.6g}" '
                        f'damping="{2.0 * pin["damping_ratio"] * omega * mass:.6g}" actuatorfrclimited="false"/>'
                    )
            extra = ""
            if hinge in LEG_JOINTS:
                extra += f' armature="{LEG_ARMATURE:g}"'
            if hinge in WRIST_JOINTS:
                extra += f' armature="{WRIST_ARMATURE:g}"'
            if hinge in BACK_JOINTS:
                extra += f' armature="{BACK_ARMATURE:g}"'
            if hinge in NECK_JOINTS:
                extra += f' damping="{NECK_DAMPING:g}"'
            if hinge in FLESH_HOLD:
                spring, damper = FLESH_HOLD[hinge]
                extra += f' stiffness="{spring:g}" springref="{h["turn"]:.6f}" damping="{damper:g}"'
            out.append(
                f'{inner}<joint name="{prefix}{hinge}" ref="{h["turn"]:.6f}" range="{low:.6f} {high:.6f}" '
                f'actuatorfrcrange="{-h["strength_down_turn"]:.4f} {h["strength_up_turn"]:.4f}"{extra}/>'
            )
        if index in (lead_foot, rear_foot):
            out.append(capsule(index, o, inner, prefix, bits, contact=False))
            sole_bits = "" if bits is alone else f' contype="{bits["legs"][0]}" conaffinity="{bits["legs"][1]}"'
            for at, point in enumerate(sole_world(index)):
                # The heel (0) behind the ankle, the ball (1) ahead of it; on
                # firm feet the heel bears as the engine's does.
                touch = sole_bits if at == 1 or HEEL_TOUCHES or firm else ' contype="0" conaffinity="0"'
                # A firm sole's sphere does not roll: the engine holds the
                # bone's end where it stands, so turning the foot about it
                # costs the grip times the sphere's reach (MuJoCo's rolling
                # friction, `condim` 6). Free to roll, the copy's steps in
                # carried the hips 88 and 108 cm where the engine's went 63
                # and 62; held so, 60 and 65 (twice as hard, 50 and 44).
                roll = (f' condim="6"', f"{friction_feet * float(rests[index][at]):.6f}") if firm else ("", "0.0001")
                out.append(
                    f'{inner}<geom name="{prefix}sole{index}_{at}" type="sphere" pos="{fmt(point - o)}" size="{sole_radius(index, at)}" '
                    f'friction="{friction_feet:.3f} 0.005 {roll[1]}"{roll[0]} rgba="0.3 0.3 0.3 1"{touch}/>'
                )
            if index in toes_of:
                out += toes_block(toes_of[index], index, o, inner, prefix, sole_bits)
        else:
            out.append(capsule(index, o, inner, prefix, bits, contact=index not in blades))
            if index != rig["skull"] and bones[index].get("skin_across_m"):
                out.append(trunk_back(index, o, inner, prefix))
        out += bone_sites(index, o, inner, prefix)
        for name, (bone, place) in chest_sites.items():
            if bone == index:
                out.append(f'{inner}<site name="{prefix}{name}" pos="{fmt(own_to_world(place, H) - o)}" size="0.006"/>')
        for r in ribs_on.get(index, []):
            out.append(capsule(r, o, inner, prefix, bits, contact=False))
        for child in sorted(children.get(index, [])):
            out += body_block(child, depth + 1, prefix, bits)
        out.append(f"{indent}</body>")
        return out

    def mirror(point: np.ndarray) -> np.ndarray:
        """A place on the fighter as it lies on its mirror image, in the
        partner's own frame (its stand point the origin, facing back)."""
        return np.array([-point[0], 0.0, point[2]])

    def partner_capsule(index: int, origin_here: np.ndarray, indent: str) -> str:
        a, b = ends[index]
        radius = max(bones[index]["flesh_m"], THINNEST)
        return (f'{indent}<geom name="partner_bone{index}" type="capsule" fromto="{fmt(mirror(a) - origin_here)} '
                f'{fmt(mirror(b) - origin_here)}" size="{radius:.4f}" contype="{PARTNER[0]}" conaffinity="{PARTNER[1]}" '
                f'rgba="0.55 0.62 0.75 1"/>')

    def partner_block() -> list[str]:
        """The sparring partner: the fighter's mirror image, its trunk fixed
        to a mocap body, its guard's arms and its head on springs."""
        out = [f'    <body name="partner" mocap="true" pos="{OPPONENT_APART * H:.6g} 0 0">']
        zero = np.zeros(3)
        back = spine["bones"] if spine else [rig["lumbar"], rig["thoracic"]]
        for index in (rig["pelvis"], *back, rig["cervical"]):
            out.append(partner_capsule(index, zero, "      "))
        # The head on springs forward and up from where it stands, its
        # weight held up (gravcomp), the jaw the fighter's punches aim at
        # (`one_ai`'s jaw: the skull's lower end, `mover::AIM_UP_THE_SKULL`).
        skull = rig["skull"]
        sa, sb = ends[skull]
        neck = mirror(sa)
        out.append(f'      <body name="partner_head" pos="{fmt(neck)}" gravcomp="1">')
        out.append(f'        <inertial pos="0 0 0" mass="{HEAD_MASS}" diaginertia="0.02 0.02 0.02"/>')
        out.append(f'        <joint name="partner_head_x" type="slide" axis="1 0 0" limited="false" actuatorfrclimited="false" stiffness="{HEAD_SPRING}" damping="{HEAD_DAMPING}"/>')
        out.append(f'        <joint name="partner_head_z" type="slide" axis="0 0 1" limited="false" actuatorfrclimited="false" stiffness="{HEAD_SPRING}" damping="{HEAD_DAMPING}"/>')
        centre = mirror((sa + sb) / 2) - neck + np.array([-HEAD_FORWARD, 0.0, 0.0])
        out.append(f'        <geom name="partner_head" type="sphere" pos="{fmt(centre)}" size="{HEAD_RADIUS}" contype="{PARTNER[0]}" conaffinity="{PARTNER[1]}" rgba="0.55 0.62 0.75 1"/>')
        out.append('        <site name="partner_jaw" pos="0 0 0" size="0.01" rgba="1 0.2 0.2 1"/>')
        out.append("      </body>")
        # Its guard: each arm on a springy shoulder and elbow, the hand fixed
        # to the forearm; the gym sets where the springs hold them each try.
        for side, (upper, fore, hand) in enumerate(zip(rig["upper_arms"], rig["forearms"], rig["hands"])):
            name = "lead" if side == 0 else "rear"
            shoulder_joint = hinges[4 if side == 0 else 10]
            elbow_joint = hinges[5 if side == 0 else 11]
            shoulder = mirror(own_to_world(shoulder_joint["anchor_b"], H))
            elbow = mirror(own_to_world(elbow_joint["anchor_b"], H))
            out.append(f'      <body name="partner_{name}_upper" pos="{fmt(shoulder)}" gravcomp="1">')
            mu, cu, iu = pieces[upper]
            out.append(f'        <inertial pos="{fmt(mirror(cu) - shoulder)}" mass="{mu:.4f}" diaginertia="{iu:.5g} {iu:.5g} {iu:.5g}"/>')
            out.append(f'        <joint name="partner_{name}_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5" actuatorfrclimited="false" stiffness="{GUARD_SPRING}" damping="{GUARD_DAMPING}"/>')
            out.append(partner_capsule(upper, shoulder, "        "))
            out.append(f'        <body name="partner_{name}_fore" pos="{fmt(elbow - shoulder)}" gravcomp="1">')
            mf, cf, i_f = pieces[fore]
            out.append(f'          <inertial pos="{fmt(mirror(cf) - elbow)}" mass="{mf + pieces[hand][0]:.4f}" diaginertia="{i_f:.5g} {i_f:.5g} {i_f:.5g}"/>')
            out.append(f'          <joint name="partner_{name}_elbow" type="hinge" axis="0 1 0" range="-1.5 1.5" actuatorfrclimited="false" stiffness="{GUARD_SPRING * 0.67:.4g}" damping="{GUARD_DAMPING * 0.67:.4g}"/>')
            out.append(partner_capsule(fore, elbow, "          "))
            out.append(partner_capsule(hand, elbow, "          "))
            out.append("        </body>")
            out.append("      </body>")
        out.append("    </body>")
        return out

    trunk = s["trunk"]
    seat_of = {seat["joint"]: seat for seat in trunk["shoulders"] + trunk["hips"]}
    head = list(lines)

    # Each hinge's muscles: a filtered servo and the damping's pull toward
    # the aim's speed. With the aim a filtered toward what the AI asks (u)
    # with time constant T, act1 = (K - D/T) a - K q - D q' and act2 = (D/T) u
    # sum to K (a - q) - D (q' - a'), a' = (u - a) / T: the engine's drive,
    # held to the aim's speed (`swing_speed`).
    def actuators(prefix: str) -> list[str]:
        out = []
        for k, h in enumerate(hinges):
            K, D = h["stiffness"], h["damping"]
            low, high = h["turn_range"]
            name = prefix + HINGE_NAMES[k]
            on = "tendon" if k in long_muscles else "joint"
            out.append(
                f'    <general name="{name}_servo" {on}="{name}" dyntype="filterexact" dynprm="{MUSCLE_TIME}" '
                f'gaintype="fixed" gainprm="{K - D / MUSCLE_TIME:.6g}" biastype="affine" biasprm="0 {-K:.6g} {-D:.6g}" '
                f'ctrlrange="{low:.6f} {high:.6f}"/>'
            )
            out.append(
                f'    <general name="{name}_speed" {on}="{name}" gaintype="fixed" gainprm="{D / MUSCLE_TIME:.6g}" '
                f'ctrlrange="{low:.6f} {high:.6f}"/>'
            )
        for name in ("lead_shoulder", "rear_shoulder", "lead_hip", "rear_hip"):
            if blades and name.endswith("shoulder"):
                out.append(
                    f'    <motor name="{prefix}{name}_seat_drive" joint="{prefix}{name}_seat" '
                    f'ctrlrange="{-SHOULDER_FORCE:g} {SHOULDER_FORCE:g}" forcerange="{-SHOULDER_FORCE:g} {SHOULDER_FORCE:g}"/>'
                )
                continue
            out.append(
                f'    <position name="{prefix}{name}_seat_drive" joint="{prefix}{name}_seat" kp="{SEAT_SPRING:g}" '
                f'kv="{SEAT_DAMPING:g}" forcerange="{-SEAT_FORCE:g} {SEAT_FORCE:g}" ctrlrange="-0.3 0.3"/>'
            )
        # The muscles of a whole foot's toes (`feet.rs`): two for each foot, one
        # that presses them down, harder the further they are bent up, and one
        # that lifts them, each switched on from 0 to 1.
        for side, foot in zip(("lead", "rear"), rig["feet"]):
            toes = toes_of.get(foot)
            if not toes or "press" not in toes:
                continue
            straight, more, most = toes["press"]
            told = f'joint="{prefix}toes{foot}" dyntype="filterexact" dynprm="{toes["muscle_seconds"]}" ctrlrange="0 1"'
            out.append(f'    <general name="{prefix}{side}_toes_press" {told} gaintype="affine" '
                       f'gainprm="{-straight:g} {-more:g} 0" forcerange="{-most:g} 0"/>')
            out.append(f'    <general name="{prefix}{side}_toes_lift" {told} gaintype="fixed" gainprm="{toes["lift"]:g}"/>')
        return out

    def tendons(prefixes) -> list[str]:
        """The long muscles over a back's joints, each way no stronger than
        its strength."""
        if not long_muscles:
            return []
        out = ["  <tendon>"]
        for prefix in prefixes:
            for k, crossed in long_muscles.items():
                h = hinges[k]
                out.append(f'    <fixed name="{prefix}{HINGE_NAMES[k]}" armature="{BACK_ARMATURE:g}" actuatorfrclimited="true" '
                           f'actuatorfrcrange="{-h["strength_down_turn"]:.4f} {h["strength_up_turn"]:.4f}">')
                out += [f'      <joint joint="{prefix}{c["name"]}" coef="1"/>' for c in crossed]
                out.append("    </fixed>")
        out.append("  </tendon>")
        return out

    lines += body_block(root, 0)
    lines += partner_block()
    lines.append("  </worldbody>")
    lines += tendons([""])
    lines.append("  <actuator>")
    lines += actuators("")
    lines.append("  </actuator>")
    lines.append("</mujoco>")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fighter.xml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # The two fighters face to face: the second turned half round about the
    # upright (MuJoCo's quaternion 0 0 0 1), its hips `PAIR_BUILT_APART` body
    # heights ahead of the first's.
    hips = origin[root]
    pair = list(head)
    pair += body_block(root, 0, PAIR_PREFIXES[0], PAIR_BITS[0])
    pair += body_block(root, 0, PAIR_PREFIXES[1], PAIR_BITS[1], hips + np.array([PAIR_BUILT_APART * H, 0.0, 0.0]),
                       "0 0 0 1")
    pair.append("  </worldbody>")
    pair += tendons(PAIR_PREFIXES)
    pair.append("  <actuator>")
    for prefix in PAIR_PREFIXES:
        pair += actuators(prefix)
    pair.append("  </actuator>")
    pair.append("</mujoco>")
    (args.out / "pair.xml").write_text("\n".join(pair) + "\n", encoding="utf-8")

    # What the gym reads the copy by, as the engine reads its fighter.
    meta = {
        "height_m": H,
        "timestep": TIMESTEP,
        "muscle_time": MUSCLE_TIME,
        "hinge_names": HINGE_NAMES,
        "hinge_bones": [[h["a"], h["b"]] for h in hinges],
        "turn_ranges": [h["turn_range"] for h in hinges],
        "turn_now": [h["turn"] for h in hinges],
        "stiffness": [h["stiffness"] for h in hinges],
        "damping": [h["damping"] for h in hinges],
        "strength_up": [h["strength_up_turn"] for h in hinges],
        "strength_down": [h["strength_down_turn"] for h in hinges],
        "max_torque": [h["max_torque"] for h in hinges],
        "fastest": [h["fastest"] for h in hinges],
        "toes": next((toes for toes in toes_of.values() if "press" in toes), None),
        "speed_strength_joints": SPEED_STRENGTH_JOINTS,
        "firm_soles": firm,
        "switching_joints": SWITCHING_JOINTS,
        # The hinges whose muscles take time to change how hard they pull, and how
        # long by their whole strength (`JointDrive::rise`), in seconds.
        "answering": {name: h["rise"] for name, h in zip(HINGE_NAMES, hinges) if h["rise"] > 0.0},
        # The angle between each hinge's two bones, as the copy is written,
        # less the turn the engine read there: turn = angle - this.
        "rest_own": [
            angle_of(*ends[h["b"]]) - angle_of(*ends[h["a"]]) - h["turn"] for h in hinges
        ],
        "rig": rig,
        "observation": s["observation"],
        "move_speeds": s["move_speeds"],
        "guard_room_m": s["guard_room_m"],
        "settings": s["settings"],
        "partner_apart": OPPONENT_APART,
        "trunk": {"stance_hip_turn": s["trunk"]["stance_hip_turn"], "stance_shoulders": s["trunk"]["stance_shoulders"]},
        "shoulders": shoulders,
        "hands_geoms": [f"bone{h}" for h in rig["hands"]],
        # The pair (`pair.xml`): each fighter's names' beginning, how far
        # apart their hips were built, and each one's head and arms by name
        # (each begun with its prefix).
        "pair": {
            "prefixes": list(PAIR_PREFIXES),
            "built_apart": PAIR_BUILT_APART,
            "head_geom": f"bone{rig['skull']}",
            "arm_geoms": [[f"bone{b}" for b in arm] for arm in zip(rig["upper_arms"], rig["forearms"], rig["hands"])],
            "beside": [[int(v) for v in bits["arms"]] for bits in PAIR_BITS],
            "striking": [[int(v) for v in bits["striking"]] for bits in PAIR_BITS],
        },
    }
    if long_muscles:
        # The joints each long muscle crosses, each one's share of a bend and
        # where it stands settled, and the sites the chest's lean is read by.
        meta["long_muscles"] = {
            HINGE_NAMES[k]: {"joints": [c["name"] for c in crossed], "share": [c["share"] for c in crossed],
                             "now": [c["joint"]["turn"] - c["off"] for c in crossed]}
            for k, crossed in long_muscles.items()
        }
        meta["chest_sites"] = ["chest_low", "chest_high"]
        # What the trunk and neck carry less in the copy than in the engine,
        # standing settled (`fighter_env.EXTRA_LOAD` for the rods): what the
        # copy's pieces weigh on each hinge, a long muscle's by its joints'
        # shares, less what the engine's muscles hold there.
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(args.out / "fighter.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        carried = lambda name: float(data.qfrc_bias[model.jnt_dofadr[model.joint(name).id]])  # noqa: E731
        extra = {}
        for k in range(4):
            if k in long_muscles:
                weighs = sum(c["share"] * carried(c["name"]) for c in long_muscles[k])
            else:
                weighs = carried(HINGE_NAMES[k])
            extra[HINGE_NAMES[k]] = round(weighs - hinges[k]["muscles_nm"], 2)
            print(f"  {HINGE_NAMES[k]:12s} the copy's pieces weigh {weighs:+6.1f} N m, the engine's muscles hold "
                  f"{hinges[k]['muscles_nm']:+6.1f}: load {extra[HINGE_NAMES[k]]:+.1f}")
        meta["extra_load"] = extra
    (args.out / "fighter_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    total_mass = sum(piece[0] for i, piece in pieces.items() if i not in ribs) + TOES_KG * len(toes_of)
    print(f"{len(bones) - len(ribs)} bodies ({len(ribs)} ribs welded to the chest), {len(hinges)} hinges, "
          f"{total_mass:.1f} kg -> {args.out / 'fighter.xml'}, and two of them face to face -> {args.out / 'pair.xml'}")


if __name__ == "__main__":
    main()
