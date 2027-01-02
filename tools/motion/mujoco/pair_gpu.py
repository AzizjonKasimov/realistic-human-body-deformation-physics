"""The pairs' practice on the GPU: `pair_env.PairPractice`'s rules for every world at once, the
physics in MuJoCo Warp (MJWarp), its constraints solved by `row_solver.RowSolver`: where the movement AI trains (the user's go of 2026-12-15 to
build the GPU gym in stages, and of 2026-12-16 to train only here, `pair_env.PairPractice` kept
as the checker).

    copies = PairGpu(folder, worlds, seed, pay="rock")   # 2 rows a world, as `pair_env.PairList`
    obs = copies.reset()                                  # torch tensors on the GPU
    obs, pay, fell, out, final, infos = copies.step(actions)

Rows, columns and meanings are `PairList`'s: rows 2w and 2w + 1 are world
w's two fighters, its first fighter's first; a world whose try ended begins again within `step`,
its fighters' last sight of the old try in `final`. Every rule is `PairPractice`'s:
- each physics step (a Warp kernel before MJWarp's step, `_pre_step`, and one after, `_post_step`,
  the eight steps of an action captured in one CUDA graph; for the muscles that answer within the
  step, `Fighter.answer`, one in the middle of it, `_answer`; for shoulders with muscles, one that
  pushes them, `_push_shoulders`, and one that reads where they are, `_read_shoulders`): the blows
  under way pushed on, the aims set a moment late, the trunk's seats, each joint's muscles switched on as asked and no
  stronger than their speed lets them, the step, the heads' turning, a punch landing and its blow
  begun, and the blows measured and paid;
- each step of the engine and each action (torch, for every world at once): the effort, guard
  and unasked tallies, the players' keys, the pay, the punches going on or over and the keys
  taking effect, what each fighter sees, and the tries ending and beginning, each body varied.
With `whole` (the default, 2026-12-16) a whole action, physics and torch together, is one CUDA graph
replayed at each `step`; `ppo.py` trains on it (`ppo.GpuCopies`).
What differs from the CPU copies:
- MJWarp computes in single precision (one action from the same state: joints about 3e-8 rad
  apart at the median, measured on 2026-12-15), the random numbers are the GPU's own, and
  MJWarp's parallel sums do not keep one order (`deterministic`, below): never bit for bit, so
  `test_pair_gpu.py` checks it one action at a time from `PairPractice`'s own states and by
  statistics over many tries, not by equality. Where a threshold lies within rounding the two
  may part: a try's first physics step (the muscles switched on at what they pull, so each
  joint's strength limit is its force and whether the implicit step damps it is the rounding's
  to say: PairPractice nudged by 1e-9 rad parts from itself by up to 3e-2 rad there), a sole at
  exactly no distance from the floor, and an arm's capsule crossing the other fighter's chest
  capsule, where the contact's direction is undefined and MJWarp and MuJoCo choose differently.
- The practice's clocks (a punch's age, a walk's time left, the try's time) are in double
  precision, added to as `PairPractice` adds to them, since single precision lands on their
  thresholds (a punch's 15th action is 0.49999999999999994 s old there, its effort still free).
- MJWarp fixes which geoms may touch as it loads a model: the model is loaded with every pair any
  world may let touch (each leg kicking, each arm guarding), and a contact filter switches their contacts per
  world (`_arm_filter`), as `PairPractice.leg_meets`, `arms_guard` and `bodies_pass` set the CPU model's bits.
- A landing's blow takes the struck point's speed as `_start_blow` does, the head's speed at its
  centre of mass and its turning about the head's origin (not the point's true speed; see there),
  and the weight behind the fist as `weight_behind_fist` does (`pair_env.ARM_WEIGHT`).
- A kick's hit (`PairPractice._follow_push`) is read off the constraints' forces by two kernels of its
  own (`_kick_contacts`, `_kick_step`), launched only with `pair_env.KICKS`, and whether the two fighters' trunks
  are clear of each other (`PairPractice.bodies_clear`) by a third, `_trunks_clear`, as an action ends.
- Only the pays measured by the blow's damage (`damage`, `rock`, `hard`); the fist's speed pay
  (`speed`, a control) is not here. The touch's own push in `_start_blow` (`given`) is not here
  either: this model's hands never touch a head (checked as it loads).
After changing `PairPractice.step` or `reset`, bring `PairGpu` in step and run
`test_pair_gpu.py --lockstep` (and `--stats`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import fighter_env as fe
import pair_env as pe
from row_solver import RowSolver

# Built without the backward pass that Warp makes of every kernel for gradients (nothing here
# asks for any), and with short loops alone written out: 5 s in place of 270 to 550 each time a
# rule or one of its numbers changed (2026-12-26).
wp.set_module_options({"enable_backward": False, "max_unroll": 4})

J = fe.JOINTS
# MJWarp's actuators' parameters.
vec10 = mjw._src.types.vec10f
A = fe.ACTION_SECONDS
# The heads' turning kept for this many physics steps (a blow is measured over `pe.BLOW_SPAN`
# of them, from at most 4 before its landing).
RING = 32
# The pays by their blow's damage, as `_post_step` tells them apart.
PAY_MODES = {"damage": 0, "rock": 1, "hard": 2, "cube": 3}
# The model's values each world has its own of (`put_model(batch_sizes=...)`).
BATCHED = ("body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "actuator_dynprm",
           "geom_friction", "jnt_actfrcrange")
# What a world's data holds between actions that the next action reads before its first physics
# step: kept for the worlds not begun again when `forward` runs for the ones that are.
KEPT = ("site_xpos", "xipos", "actuator_force")
# How the practice's constraints are solved, unless `PairGpu` is told otherwise: among their rows
# (`row_solver.RowSolver`), or by MJWarp's own Newton solver, which gives the same answers three times as
# slowly (`test_pair_gpu.py --library-solver`, to set the two side by side).
BY_ROWS = True
# The practice's own torch state between actions (beside the kernels' `s`), which the per-action
# rules may set anew rather than in place: an action captured whole (`whole`) copies each back
# into the tensor the next replay reads.
STATE = ("p_guard", "p_set_off", "p_thrown", "p_bent_back", "p_back_paid", "p_counted", "player", "move", "age",
         "walk_left", "walk_forward", "first", "p_age", "p_landed_after", "punch_key", "walk_key", "last",
         "hips_before", "turns_before", "jaw_began", "others_before", "others_began", "load", "time", "obs", "shove_in",
         "shove_left", "place", "called", "creep",
         "floored", "up_for", "on_feet", "limit",
         "k_age", "k_set_off", "k_paid", "k_cost", "k_out", "k_off", "k_counted", "k_worst_after", "k_landed_after", "since_kick",
         "since_kicked", "kick_hurts", "hurting", "belly_since", "belly_joules", "rock_since", "rock_depth", "up_whole",
         "down_whole", "left_whole", "block_left", "guards", "arms_left", "k_arms_felt", "passing", "limp_left",
         "held", "held_for", "walks_on", "stood_at", "holds", "aims", "settled", "near_him", "k_over", "p_over", "p_off", "p_come", "knock_in", "knock_limp", "knock_back", "k_touched", "k_touched_after")

PI = wp.constant(math.pi)
TWO_PI = wp.constant(2.0 * math.pi)
# The toes' two places in an action (`fighter_env.TOES`), as a slice: a list of them would be copied
# to the GPU at each use, which a captured graph cannot do.
TOES = slice(fe.TOES[0], fe.TOES[-1] + 1)
BLADES = slice(fe.BLADES[0], fe.BLADES[-1] + 1)
BLOW_SECONDS = wp.constant(pe.BLOW_SECONDS)
BLOW_SPAN = wp.constant(pe.BLOW_SPAN)
BLOW_SUBSTEPS = wp.constant(pe.BLOW_SUBSTEPS)
FIST_REACH = wp.constant(pe.FIST_REACH)
KICK_FULL_HIT, KICK_HARDEST = wp.constant(pe.KICK_FULL_HIT), wp.constant(pe.KICK_HARDEST)
LANDING_SPEED = wp.constant(pe.LANDING_SPEED)
KNOCKOUT_TURN = wp.constant(pe.KNOCKOUT_TURN)
LANDING_PAY = wp.constant(fe.LANDING_PAY)
# What a full hit of the body earns (`PairPractice._hits_his_body`).
BODY_PAY = wp.constant(fe.LANDING_PAY * pe.KICK_PAY)
LANDING_SOON = wp.constant(fe.LANDING_SOON)
PUNCH_LATE = wp.constant(fe.PUNCH_LATE)
KICK_SOON, KICK_LATE = wp.constant(pe.KICK_SOON), wp.constant(pe.KICK_LATE)
ROCK_EVEN_ODDS = wp.constant(pe.ROCK_EVEN_ODDS)
ROCK_SLOPE = wp.constant(pe.ROCK_SLOPE)
ROCK_WEIGHT = wp.constant(pe.ROCK_WEIGHT)
CUBE_SCALE = wp.constant(pe.CUBE_SCALE)
STRAIGHT = wp.constant(pe.STRAIGHT)
MUSCLE_ON = wp.constant(fe.MUSCLE_ON_SECONDS)
MUSCLE_OFF = wp.constant(fe.MUSCLE_OFF_SECONDS)
HILL = wp.constant(fe.HILL_CURVATURE)
STRETCHED_MOST = wp.constant(fe.STRETCHED_MOST)
STRETCHED_AT = wp.constant(fe.STRETCHED_AT)
WP_RING = wp.constant(RING)


@wp.func
def _wrap(angle: float) -> float:
    # `fighter_env.wrap`: into [-pi, pi), as Python's floored modulo does.
    return angle - TWO_PI * wp.floor((angle + PI) / TWO_PI)


@wp.func
def _speed_strength(v: float) -> float:
    # `fighter_env.speed_strength`.
    if v >= 0.0:
        if v >= 1.0:
            return 0.0
        return (1.0 - v) / (1.0 + v / HILL)
    short = (STRETCHED_AT - wp.min(-v, STRETCHED_AT)) / STRETCHED_AT
    return STRETCHED_MOST - (STRETCHED_MOST - 1.0) * short * short


@wp.func
def _z_axis(q: wp.quat) -> wp.vec3:
    # A geom's own z axis in the world (MJWarp's quaternions are MuJoCo's: w, x, y, z), as its
    # `rot_vec_quat` turns (0, 0, 1): the capsule's axis.
    s = q[0]
    u = wp.vec3(q[1], q[2], q[3])
    up = wp.vec3(0.0, 0.0, 1.0)
    return 2.0 * u[2] * u + (s * s - wp.dot(u, u)) * up + 2.0 * s * wp.cross(u, up)


@wp.func
def _knuckles_off(
    w: int, g: int, point: wp.vec3, geom_xpos: wp.array2d(dtype=wp.vec3), geom_xquat: wp.array2d(dtype=wp.quat),
    geom_size: wp.array2d(dtype=wp.vec3),
) -> float:
    # `PairPractice.knuckles_off`: how far `point` is from the skin of geom `g`, a capsule.
    axis = _z_axis(geom_xquat[w, g])
    size = geom_size[0, g]
    a = geom_xpos[w, g] - size[1] * axis
    ba = 2.0 * size[1] * axis
    along = wp.clamp(wp.dot(point - a, ba) / wp.max(wp.dot(ba, ba), 1e-12), 0.0, 1.0)
    return wp.length(point - (a + along * ba)) - size[0]


@wp.func
def _damage_share(turn: float, after: float) -> float:
    # `pair_env.damage_share`.
    soon = wp.clamp((PUNCH_LATE - after) / (PUNCH_LATE - LANDING_SOON), 0.0, 1.0)
    return wp.min(turn / KNOCKOUT_TURN, 1.0) * soon


@wp.func
def _share(pay_mode: int, turn: float, after: float) -> float:
    # `pair_env.damage_share`, `rock_share`, `hard_share`, `cube_share`.
    if pay_mode == 0:
        return _damage_share(turn, after)
    soon = _damage_share(KNOCKOUT_TURN, after)
    chance = 1.0 / (1.0 + wp.exp(-ROCK_SLOPE * (turn - ROCK_EVEN_ODDS)))
    if pay_mode == 1:
        return _damage_share(turn, after) + ROCK_WEIGHT * chance * soon
    hard = wp.min(turn / KNOCKOUT_TURN, 1.0)
    if pay_mode == 3:
        return CUBE_SCALE * hard * hard * hard * soon + ROCK_WEIGHT * chance * soon
    return hard * hard * soon + ROCK_WEIGHT * chance * soon


@wp.func
def _hit_share(joules: float) -> float:
    # `pair_env.kick_share` of a hit above the belt.
    return wp.min(wp.max(joules, 0.0) / KICK_FULL_HIT, KICK_HARDEST)


@wp.func
def _straight_share(straight: float) -> float:
    # `pair_env.straight_share`.
    if STRAIGHT <= 0.0:
        return 1.0
    return wp.clamp(straight / STRAIGHT, 0.0, 1.0)


@wp.struct
class ShoulderRule:
    """`fighter_env.Shoulders`' numbers, in its three's order: the trunk's turn, the lead blade,
    the rear one; `ahead` and `back` the most each gives each way."""

    ahead: wp.vec3
    back: wp.vec3
    fastest: wp.vec3
    damping: wp.vec3
    low: wp.vec3
    high: wp.vec3
    with_the_turn: wp.vec3
    stiffness: float
    follows: float
    switch_on: float
    switch_off: float
    weighs: float
    slow: float
    stops: float
    rounds: int


@wp.func
def _switched(rule: ShoulderRule, on: float, share: float, h: float) -> float:
    # How far one way's muscles are switched on, a step after they were `on`, asked for `share`.
    if share > on:
        return on + (share - on) * wp.min(h / rule.switch_on, 1.0)
    return on + (share - on) * wp.min(h / rule.switch_off, 1.0)


@wp.func
def _shoulder_force(
    rule: ShoulderRule, one: int, turning: float, h: float, pull: float, eases: float, at: float, speed: float,
    gives_ahead: float, gives_back: float,
) -> wp.vec3:
    # `Shoulders.push`'s `pushed`: what pushes one of the three with the trunk turning at `turning`,
    # how that changes with it, and what of it its muscles give.
    turn = rule.with_the_turn[one]
    wanted = pull + eases * turning
    muscles = wp.clamp(wanted, -gives_back, gives_ahead)
    force = muscles - rule.slow * (speed + turn * turning)
    falls = -rule.slow * turn
    if muscles == wanted:
        falls = falls + eases
    there = at + turn * turning * h
    past = there - wp.clamp(there, rule.low[one], rule.high[one])
    if past != 0.0:
        force = force - rule.stops * past
        falls = falls - rule.stops * turn * h
    return wp.vec3(force, falls, muscles)


@wp.kernel
def _push_shoulders(
    sub: int, h: float, rule: ShoulderRule, seat_act: wp.array2d(dtype=int), seat_q: wp.array2d(dtype=int),
    seat_v: wp.array2d(dtype=int), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float), delay: wp.array2d(dtype=int), asked: wp.array3d(dtype=float),
    told: wp.array3d(dtype=float), left: wp.array3d(dtype=float), turned: wp.array2d(dtype=float),
    turning: wp.array2d(dtype=float), aim: wp.array3d(dtype=float), on: wp.array4d(dtype=float),
    gave: wp.array3d(dtype=float),
):
    """`Shoulders.push`, one thread a fighter, before each physics step."""
    w, k = wp.tid()
    if sub == delay[w, k]:
        for one in range(3):
            told[w, k, one] = asked[w, k, one]
    lead_speed = float(qvel[w, seat_v[k, 0]])
    rear_speed = float(qvel[w, seat_v[k, 1]])
    was_turned = float(turned[w, k])
    was_turning = float(turning[w, k])
    at = wp.vec3(was_turned, qpos[w, seat_q[k, 0]] + lead_speed * h - was_turned,
                 qpos[w, seat_q[k, 1]] + rear_speed * h + was_turned)
    speeds = wp.vec3(0.0, lead_speed, rear_speed)
    follows = 1.0 - wp.exp(-h / rule.follows)
    pull = wp.vec3()
    eases = wp.vec3()
    gives_ahead = wp.vec3()
    gives_back = wp.vec3()
    for one in range(3):
        turn = rule.with_the_turn[one]
        to = wp.clamp(told[w, k, one], rule.low[one], rule.high[one])
        held = float(aim[w, k, one])
        pull[one] = rule.stiffness * (held - at[one]) + rule.damping[one] * ((to - held) / rule.follows - speeds[one])
        aim[w, k, one] = held + (to - held) * follows
        eases[one] = -turn * (rule.stiffness * h + rule.damping[one])
        # Its muscles switch on by what is asked of them, the trunk turning as it does now.
        wanted = pull[one] + eases[one] * was_turning
        goes = (speeds[one] + turn * was_turning) / rule.fastest[one]
        most_ahead = rule.ahead[one] * left[w, k, one]
        most_back = rule.back[one] * left[w, k, one]
        on_ahead = _switched(rule, on[w, k, one, 0], wp.clamp(wanted / most_ahead, 0.0, 1.0), h)
        on_back = _switched(rule, on[w, k, one, 1], wp.clamp(-wanted / most_back, 0.0, 1.0), h)
        on[w, k, one, 0] = on_ahead
        on[w, k, one, 1] = on_back
        gives_ahead[one] = most_ahead * _speed_strength(goes) * on_ahead
        gives_back[one] = most_back * _speed_strength(-goes) * on_back
    # How fast the trunk turns by the step's end.
    heavy = rule.weighs / h
    now = float(was_turning)
    for _round in range(rule.rounds):
        gap = float(heavy * (was_turning - now))
        falls = float(heavy)
        for one in range(3):
            pushed = _shoulder_force(rule, one, now, h, pull[one], eases[one], at[one], speeds[one], gives_ahead[one], gives_back[one])
            gap = gap + rule.with_the_turn[one] * pushed[0]
            falls = falls - rule.with_the_turn[one] * pushed[1]
        now = now + gap / falls
    turns = float(0.0)
    for one in range(3):
        pushed = _shoulder_force(rule, one, now, h, pull[one], eases[one], at[one], speeds[one], gives_ahead[one], gives_back[one])
        turns = turns + rule.with_the_turn[one] * pushed[0]
        if one > 0:
            ctrl[w, seat_act[k, one - 1]] = pushed[0]
            gave[w, k, one - 1] = pushed[2]
    now = was_turning + turns / heavy
    turning[w, k] = now
    turned[w, k] = was_turned + now * h


@wp.kernel
def _read_shoulders(
    seat_q: wp.array2d(dtype=int), seat_v: wp.array2d(dtype=int), qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float), seats: wp.array3d(dtype=float), seat_speeds: wp.array3d(dtype=float),
):
    """`Fighter.read_shoulders`, one thread a shoulder, after each physics step."""
    w, k, i = wp.tid()
    seats[w, k, i] = qpos[w, seat_q[k, i]]
    seat_speeds[w, k, i] = qvel[w, seat_v[k, i]]


@wp.kernel
def _pre_step(
    sub: int, h: float, turns_trunk: int, first_seat: int, nbody: int,
    # The fighters' tables: (fighter, ...).
    servo: wp.array2d(dtype=int), speed_act: wp.array2d(dtype=int), seat_act: wp.array2d(dtype=int),
    jid: wp.array2d(dtype=int), vadr: wp.array2d(dtype=int), tendon: wp.array2d(dtype=int),
    crossed: wp.array3d(dtype=int), crossed_at: wp.array3d(dtype=int), filtered_at: wp.array(dtype=int),
    fastest: wp.array(dtype=float),
    speed_on: wp.array(dtype=int), switching: wp.array(dtype=int), seat_most: wp.array(dtype=float),
    seat_pickup: wp.array(dtype=float), head_body: wp.array(dtype=int), hand_body: wp.array2d(dtype=int),
    chest_body: wp.array(dtype=int), push_body: wp.array3d(dtype=int),
    # MJWarp's arrays.
    qvel: wp.array2d(dtype=float), actuator_force: wp.array2d(dtype=float), xipos: wp.array2d(dtype=wp.vec3),
    ctrl: wp.array2d(dtype=float), xfrc: wp.array2d(dtype=wp.spatial_vector), frcrange: wp.array2d(dtype=wp.vec2),
    ten_frcrange: wp.array2d(dtype=wp.vec2), qpos: wp.array2d(dtype=float), filtered: wp.array2d(dtype=float),
    gain: wp.array2d(dtype=vec10), bias: wp.array2d(dtype=vec10),
    # The practice: (world, fighter, ...).
    aims: wp.array3d(dtype=float), seat_aims: wp.array3d(dtype=float), delay: wp.array2d(dtype=int),
    seats: wp.array3d(dtype=float), seat_speeds: wp.array3d(dtype=float), seat_wanted: wp.array3d(dtype=float),
    up: wp.array3d(dtype=float), down: wp.array3d(dtype=float), act: wp.array4d(dtype=float),
    act_new: wp.array2d(dtype=int), push_on: wp.array3d(dtype=int), push_hand: wp.array3d(dtype=int),
    push_at: wp.array3d(dtype=wp.vec3), push_way: wp.array3d(dtype=wp.vec3), push_momentum: wp.array3d(dtype=float),
    push_done: wp.array3d(dtype=int), shove: wp.array2d(dtype=float),
    has_toes: int, toes_act: wp.array2d(dtype=int), toes_asked: wp.array3d(dtype=float),
    # The muscles that answer within the step (`_answer`): each hinge's place among them, or -1.
    answer_at: wp.array(dtype=int), qadr: wp.array2d(dtype=int), a_k: wp.array3d(dtype=float),
    a_d: wp.array3d(dtype=float), a_t: wp.array2d(dtype=float), a_asked: wp.array3d(dtype=float),
    a_given: wp.array3d(dtype=float), a_now: wp.array3d(dtype=wp.vec2),
):
    """What `PairPractice.step` does before each physics step, one thread a world."""
    w = wp.tid()
    # The blows under way pass on this step's share (`_push_blows`, which clears the last push).
    for b in range(nbody):
        xfrc[w, b] = wp.spatial_vector()
    # A shove under way at each fighter's chest (`pair_env.PUSHES`).
    for k in range(2):
        if shove[w, k] != 0.0:
            c = chest_body[k]
            xfrc[w, c] = xfrc[w, c] + wp.spatial_vector(wp.vec3(shove[w, k], 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0))
    # Two slots a striker: a new punch may land the physics step after the last one did.
    for k in range(2):
        for i in range(2):
            if push_on[w, k, i] != 0:
                done = push_done[w, k, i]
                t0 = float(done) * h
                t1 = wp.min(float(done + 1) * h, BLOW_SECONDS)
                share = 0.5 * (wp.cos(PI * t0 / BLOW_SECONDS) - wp.cos(PI * t1 / BLOW_SECONDS))
                force = push_way[w, k, i] * (push_momentum[w, k, i] * share / h)
                at = push_at[w, k, i]
                struck = push_body[w, k, i]
                xfrc[w, struck] = xfrc[w, struck] + wp.spatial_vector(force, wp.cross(at - xipos[w, struck], force))
                fist = hand_body[k, push_hand[w, k, i]]
                xfrc[w, fist] = xfrc[w, fist] + wp.spatial_vector(-force, wp.cross(at - xipos[w, fist], -force))
                if t1 < BLOW_SECONDS:
                    push_done[w, k, i] = done + 1
                else:
                    push_on[w, k, i] = 0
    for k in range(2):
        # The new aims a moment late (0 to 2 of the copy's steps).
        if sub == delay[w, k]:
            for j in range(16):
                ctrl[w, servo[k, j]] = aims[w, k, j]
                ctrl[w, speed_act[k, j]] = aims[w, k, j]
            if has_toes != 0:
                for i in range(4):
                    ctrl[w, toes_act[k, i]] = toes_asked[w, k, i]
            if turns_trunk != 0:
                for i in range(4):
                    seat_wanted[w, k, i] = seat_aims[w, k, i]
        # The trunk's seats (`Fighter.move_trunk`: their speed every 4 physics steps, and the slide
        # each step), but for shoulders with muscles (`_push_shoulders`).
        if turns_trunk != 0:
            if sub % 4 == 0:
                dt = 4.0 * h
                for i in range(first_seat, 4):
                    reach = seat_most[i] * dt
                    step = wp.clamp(seat_wanted[w, k, i] - seats[w, k, i], -reach, reach)
                    change = step / dt - seat_speeds[w, k, i]
                    most = seat_pickup[i] * dt
                    if wp.abs(change) > most:
                        step = (seat_speeds[w, k, i] + wp.sign(change) * most) * dt
                    seat_speeds[w, k, i] = step / dt
            for i in range(first_seat, 4):
                seats[w, k, i] = seats[w, k, i] + seat_speeds[w, k, i] * h
                ctrl[w, seat_act[k, i]] = seats[w, k, i]
        # Each way's muscles switched on toward what the joint last asked (`switch_muscles`), and
        # no stronger than their speed lets them (`strength_shares`).
        fresh = act_new[w, k]
        for j in range(16):
            v = float(0.0)
            # A long muscle over several joints (`fighter_env.LongMuscle`) is a tendon, whose speed
            # is theirs together: added up from their speeds now, as `Fighter.speeds` does, since
            # MJWarp's own `ten_velocity` is still the one the last step began with.
            t = tendon[k, j]
            turning = float(0.0)
            turned = float(0.0)
            if t >= 0:
                for i in range(crossed.shape[2]):
                    dof = crossed[k, j, i]
                    if dof >= 0:
                        turning = turning + qvel[w, dof]
                        turned = turned + qpos[w, crossed_at[k, j, i]]
            if speed_on[j] != 0:
                if t >= 0:
                    v = turning / fastest[j]
                else:
                    v = qvel[w, vadr[k, j]] / fastest[j]
            a_up = float(1.0)
            a_down = float(1.0)
            answers = answer_at[j]
            if answers >= 0 and fresh != 0:
                # Already pulling as asked (`Fighter.begin_answering`).
                turns = qvel[w, vadr[k, j]]
                aim = filtered[w, filtered_at[servo[k, j]]]
                asks = (a_k[w, k, answers] * (aim - qpos[w, qadr[k, j]] - h * turns)
                        + a_d[w, k, answers] * ((ctrl[w, servo[k, j]] - aim) / a_t[w, k] - turns))
                a_asked[w, k, answers] = asks
                a_given[w, k, answers] = wp.clamp(asks, -down[w, k, j], up[w, k, j])
            if switching[j] != 0:
                wanted = actuator_force[w, servo[k, j]] + actuator_force[w, speed_act[k, j]]
                if answers >= 0:
                    wanted = a_asked[w, k, answers]
                if t >= 0:
                    # A long muscle's from where it stands (`Fighter.asked`).
                    a = servo[k, j]
                    b = speed_act[k, j]
                    wanted = (gain[w, a][0] * filtered[w, filtered_at[a]] + gain[w, b][0] * ctrl[w, b]
                              + bias[w, a][0] + bias[w, a][1] * turned + bias[w, a][2] * turning)
                ask_up = wp.clamp(wanted / up[w, k, j], 0.0, 1.0)
                ask_down = wp.clamp(-wanted / down[w, k, j], 0.0, 1.0)
                if fresh != 0:
                    a_up = ask_up
                    a_down = ask_down
                else:
                    a_up = act[w, k, 0, j]
                    a_down = act[w, k, 1, j]
                    t_up = MUSCLE_OFF
                    if ask_up > a_up:
                        t_up = MUSCLE_ON
                    t_down = MUSCLE_OFF
                    if ask_down > a_down:
                        t_down = MUSCLE_ON
                    a_up = a_up + (ask_up - a_up) * wp.min(h / t_up, 1.0)
                    a_down = a_down + (ask_down - a_down) * wp.min(h / t_down, 1.0)
                act[w, k, 0, j] = a_up
                act[w, k, 1, j] = a_down
            limits = wp.vec2(-down[w, k, j] * _speed_strength(-v) * a_down, up[w, k, j] * _speed_strength(v) * a_up)
            if t >= 0:
                ten_frcrange[w, t] = limits
            elif answers >= 0:
                a_now[w, k, answers] = limits
            else:
                frcrange[w, jid[k, j]] = limits
        act_new[w, k] = 0


@wp.kernel
def _answer(
    h: float, joint: wp.array(dtype=int), rise: wp.array(dtype=float), servo: wp.array2d(dtype=int),
    qadr: wp.array2d(dtype=int), vadr: wp.array2d(dtype=int), filtered_at: wp.array(dtype=int),
    qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), filtered: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float), friction_row: wp.array2d(dtype=int), bias: wp.array2d(dtype=vec10),
    efc_d: wp.array2d(dtype=float), efc_aref: wp.array2d(dtype=float), efc_frictionloss: wp.array2d(dtype=float),
    up: wp.array3d(dtype=float), down: wp.array3d(dtype=float), a_k: wp.array3d(dtype=float),
    a_d: wp.array3d(dtype=float), a_t: wp.array2d(dtype=float), a_given: wp.array3d(dtype=float),
    a_now: wp.array3d(dtype=wp.vec2), a_pull: wp.array3d(dtype=float), a_within: wp.array3d(dtype=wp.vec2),
):
    """`Fighter.answer`, one thread for each answering hinge of each fighter of each world, between
    MJWarp's `step1`, which makes the solver's rows, and `step2`, which solves them."""
    w, k, i = wp.tid()
    j = joint[i]
    a, dof = servo[k, j], vadr[k, j]
    most = wp.max(up[w, k, j], down[w, k, j]) * h / rise[i]
    given = a_given[w, k, i]
    now = a_now[w, k, i]
    low = wp.clamp(now[0], given - most, given + most)
    high = wp.clamp(now[1], given - most, given + most)
    stiff, damp = a_k[w, k, i], a_d[w, k, i]
    aim, turns = filtered[w, filtered_at[a]], qvel[w, dof]
    pull = stiff * (aim - qpos[w, qadr[k, j]] - h * turns) + damp * ((ctrl[w, a] - aim) / a_t[w, k] - turns)
    falls = h * (damp + h * stiff)
    middle, half = (low + high) / 2.0, wp.max((high - low) / 2.0, 1e-6)
    gives = bias[w, a]
    gives[0] = middle
    bias[w, a] = gives
    row = friction_row[w, dof]
    if row >= 0:
        efc_d[w, row] = falls
        efc_aref[w, row] = (pull - middle) / falls
        efc_frictionloss[w, row] = half
    a_pull[w, k, i] = pull
    a_within[w, k, i] = wp.vec2(middle - half, middle + half)


@wp.kernel
def _answered(
    h: float, joint: wp.array(dtype=int), servo: wp.array2d(dtype=int), vadr: wp.array2d(dtype=int),
    qacc: wp.array2d(dtype=float), a_k: wp.array3d(dtype=float), a_d: wp.array3d(dtype=float),
    a_pull: wp.array3d(dtype=float), a_within: wp.array3d(dtype=wp.vec2),
    a_asked: wp.array3d(dtype=float), a_given: wp.array3d(dtype=float), actuator_force: wp.array2d(dtype=float),
):
    """`Fighter.answered`, after the step."""
    w, k, i = wp.tid()
    j = joint[i]
    falls = h * (a_d[w, k, i] + h * a_k[w, k, i])
    asked = a_pull[w, k, i] - falls * qacc[w, vadr[k, j]]
    within = a_within[w, k, i]
    given = wp.clamp(asked, within[0], within[1])
    a_asked[w, k, i] = asked
    a_given[w, k, i] = given
    actuator_force[w, servo[k, j]] = given


@wp.kernel
def _post_step(
    sub: int, h: float, pay_mode: int, hit_cost: float,
    # The fighters' tables.
    facing: wp.array(dtype=float), skull_a: wp.array(dtype=int), skull_b: wp.array(dtype=int),
    head_geom: wp.array(dtype=int), knuckle: wp.array2d(dtype=int),
    body_rootid: wp.array(dtype=int), punch_weight: wp.array(dtype=float), arm_weight: int,
    arm_body: wp.array2d(dtype=int), back_geom: wp.array2d(dtype=int), geom_body: wp.array(dtype=int), hurt: wp.array(dtype=int),
    p_at_body: wp.array2d(dtype=int), p_hit: wp.array2d(dtype=float), fist_hit: wp.array2d(dtype=float),
    guard_geom: wp.array2d(dtype=int), guard_body: wp.array2d(dtype=int), guarding: wp.array2d(dtype=int),
    p_outside: wp.array2d(dtype=int),
    p_clear: wp.array3d(dtype=int), p_blocked: wp.array2d(dtype=int), push_body: wp.array3d(dtype=int),
    arms_took: wp.array3d(dtype=float),
    fist_way: int, hand_root: wp.array2d(dtype=int), fore_ends: wp.array3d(dtype=int),
    # MJWarp's arrays.
    site_xpos: wp.array2d(dtype=wp.vec3), geom_xpos: wp.array2d(dtype=wp.vec3), geom_xquat: wp.array2d(dtype=wp.quat),
    geom_size: wp.array2d(dtype=wp.vec3), xipos: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3),
    cvel: wp.array2d(dtype=wp.spatial_vector),
    subtree_com: wp.array2d(dtype=wp.vec3), body_mass: wp.array2d(dtype=float), body_inertia: wp.array2d(dtype=wp.vec3),
    # The practice.
    skull_angle: wp.array2d(dtype=float), spins: wp.array3d(dtype=float), nspins: wp.array(dtype=int),
    p_on: wp.array2d(dtype=int), p_hand: wp.array2d(dtype=int), p_landed: wp.array2d(dtype=int),
    p_landed_sub: wp.array2d(dtype=int), p_landed_speed: wp.array2d(dtype=float),
    p_landed_after: wp.array2d(dtype=float), p_age: wp.array2d(dtype=float), p_id: wp.array2d(dtype=int),
    p_paid_on: wp.array2d(dtype=int), p_paid: wp.array2d(dtype=float), p_head_turn: wp.array2d(dtype=float),
    knuckles_then: wp.array3d(dtype=wp.vec3), arm_then: wp.array3d(dtype=wp.vec3),
    p_landed_weight: wp.array2d(dtype=float), p_straight: wp.array2d(dtype=float), blow_on: wp.array3d(dtype=int), blow_start: wp.array3d(dtype=int),
    blow_punch: wp.array3d(dtype=int), blow_after: wp.array3d(dtype=float), blow_straight: wp.array3d(dtype=float),
    push_on: wp.array3d(dtype=int),
    push_hand: wp.array3d(dtype=int), push_at: wp.array3d(dtype=wp.vec3), push_way: wp.array3d(dtype=wp.vec3),
    push_momentum: wp.array3d(dtype=float), push_done: wp.array3d(dtype=int), owed: wp.array2d(dtype=float),
    knocked_out: wp.array(dtype=int), crowded: wp.array(dtype=int), turned: wp.array2d(dtype=float),
):
    """What `PairPractice.step` does after each physics step, one thread a world."""
    w = wp.tid()
    # How fast each head turned over the step.
    n = nspins[w]
    for k in range(2):
        a = site_xpos[w, skull_a[k]]
        b = site_xpos[w, skull_b[k]]
        angle = wp.atan2(b[2] - a[2], (b[0] - a[0]) * facing[k])
        spins[w, k, n % WP_RING] = _wrap(angle - skull_angle[w, k]) / h
        skull_angle[w, k] = angle
    n = n + 1
    nspins[w] = n
    # A punch under way landing: its knuckles within the fist's reach of the other's head's
    # capsule (`knuckles_off`), or of an arm's that blocks it (`guard_met`), faster than `LANDING_SPEED`.
    for k in range(2):
        if p_on[w, k] != 0 and p_landed[w, k] == 0:
            o = 1 - k
            hand = p_hand[w, k]
            point = site_xpos[w, knuckle[k, hand]]
            met = int(-1)
            nearest = float(1e9)
            for i in range(guard_geom.shape[1]):
                if guarding[w, o] == 0:
                    p_clear[w, k, i] = 0
                else:
                    off = _knuckles_off(w, guard_geom[o, i], point, geom_xpos, geom_xquat, geom_size)
                    if off > FIST_REACH:
                        p_clear[w, k, i] = 1
                    elif p_clear[w, k, i] != 0 and off < nearest:
                        met = i
                        nearest = off
            # What it is aimed at (`fighter_env.Punch.at_body`), and how far off that its knuckles are.
            on = head_geom[o]
            aim_off = _knuckles_off(w, on, point, geom_xpos, geom_xquat, geom_size)
            if p_at_body[w, k] != 0:
                aim_off = float(1e9)
                for i in range(back_geom.shape[1]):
                    off = _knuckles_off(w, back_geom[o, i], point, geom_xpos, geom_xquat, geom_size)
                    if off < aim_off:
                        aim_off = off
                        on = back_geom[o, i]
            # (`fighter_env.Punch.outside`.)
            comes = p_outside[w, k] != 0 and aim_off <= FIST_REACH
            p_outside[w, k] = int(aim_off > FIST_REACH or p_outside[w, k] != 0 and aim_off >= 0.0)
            if met >= 0 or comes:
                moved = point - knuckles_then[w, k, hand]
                points = point - site_xpos[w, hand_root[k, hand]]
                straight = wp.dot(moved, points) / wp.max(wp.length(moved) * wp.length(points), 1e-12)
                since = h * float(sub % 4 + 1)
                lands = True
                if fist_way != 0:
                    # Only while it goes the way it points (`pair_env.FIST_WAY`).
                    since = h
                    lands = straight > 0.0
                speed = wp.length(moved) / since
                if lands and speed > LANDING_SPEED:
                    fore = site_xpos[w, fore_ends[k, hand, 1]] - site_xpos[w, fore_ends[k, hand, 0]]
                    straight = wp.min(straight, wp.dot(moved, fore) / wp.max(wp.length(moved) * wp.length(fore), 1e-12))
                    p_straight[w, k] = straight
                    p_landed[w, k] = 1
                    p_landed_sub[w, k] = sub
                    p_landed_speed[w, k] = speed
                    p_landed_after[w, k] = p_age[w, k]
                    # The blow (`_start_blow`): the weight behind the fist and the head going on
                    # together along the fist's way, passed over `BLOW_SECONDS`.
                    way = wp.vec3(moved[0], 0.0, moved[2])
                    size_way = wp.length(way)
                    # The weight behind the fist (`weight_behind_fist`): its upper arm, forearm and
                    # hand moved along the fist's way since `knuckles_then`, by mass, over the
                    # knuckles' own move, between the hand's mass and the arm's.
                    weight = punch_weight[hand]
                    if size_way >= 1e-9:
                        way = way / size_way
                        if arm_weight != 0:
                            carried = float(0.0)
                            whole = float(0.0)
                            least = float(0.0)
                            for part in range(3):
                                part_body = arm_body[k, hand * 3 + part]
                                mass = body_mass[w, part_body]
                                carried = carried + mass * wp.dot(xipos[w, part_body] - arm_then[w, k, hand * 3 + part], way)
                                whole = whole + mass
                                least = mass
                            weight = wp.clamp(carried / size_way, least, whole)
                    p_landed_weight[w, k] = weight
                    p_blocked[w, k] = int(met >= 0)
                    drove = float(0.0)
                    if size_way >= 1e-9:
                        struck = geom_body[on]
                        if met >= 0:
                            struck = guard_body[o, met]
                        # The struck point's speed as `_start_blow` takes it: the head's speed at its
                        # centre of mass (`mj_objectVelocity` of the body) and its turning about the
                        # head's origin (`xpos`), which is not where that speed is (about 6 cm off).
                        motion = cvel[w, struck]
                        spin = wp.spatial_top(motion)
                        centre = xipos[w, struck]
                        centre_speed = wp.spatial_bottom(motion) - wp.cross(centre - subtree_com[w, body_rootid[struck]], spin)
                        place_speed = centre_speed + wp.cross(spin, point - xpos[w, struck])
                        closing = speed - wp.dot(place_speed, way)
                        lever = point - xipos[w, struck]
                        arm = lever[2] * way[0] - lever[0] * way[2]
                        struck_inverse = 1.0 / body_mass[w, struck] + arm * arm / body_inertia[w, struck][1]
                        momentum = wp.max(closing, 0.0) / (1.0 / weight + struck_inverse)
                        drove = 0.5 * momentum * wp.max(closing, 0.0)
                        if met >= 0:
                            # Spent on his arm, which feels it (`pair_env.ARM_FULL`).
                            arms_took[w, o, met // 3] = arms_took[w, o, met // 3] + drove
                        if momentum > 0.0:
                            free = int(-1)
                            for i in range(2):
                                if free < 0 and push_on[w, k, i] == 0:
                                    free = i
                            if free < 0:
                                crowded[w] = crowded[w] + 1
                            else:
                                push_on[w, k, free] = 1
                                push_body[w, k, free] = struck
                                push_hand[w, k, free] = hand
                                push_at[w, k, free] = point
                                push_way[w, k, free] = way
                                push_momentum[w, k, free] = momentum
                                push_done[w, k, free] = 0
                    # Measured from this engine step's first physics step (one that was blocked does the head nothing).
                    slot = int(-1)
                    for i in range(2):
                        if slot < 0 and blow_on[w, o, i] == 0:
                            slot = i
                    if met >= 0:
                        slot = -1
                    elif p_at_body[w, k] != 0:
                        # (`PairPractice._hits_his_body`.)
                        slot = -1
                        joules = float(0.0)
                        if hurt[on] == 1:
                            joules = drove
                        paid = BODY_PAY * _hit_share(joules) * _damage_share(KNOCKOUT_TURN, p_age[w, k]) * _straight_share(straight)
                        p_hit[w, k] = joules
                        fist_hit[w, o] = wp.max(fist_hit[w, o], joules)
                        p_paid_on[w, k] = 1
                        p_paid[w, k] = paid
                        owed[w, k] = owed[w, k] + paid
                        if guarding[w, o] != 0:
                            owed[w, o] = owed[w, o] - hit_cost * BODY_PAY * _hit_share(joules)
                    elif slot < 0:
                        crowded[w] = crowded[w] + 1
                    if slot >= 0:
                        blow_on[w, o, slot] = 1
                        blow_start[w, o, slot] = n - 1 - sub % 4
                        blow_punch[w, o, slot] = p_id[w, k]
                        blow_after[w, o, slot] = p_age[w, k]
                        blow_straight[w, o, slot] = straight
    # Each blow measured in full is paid to its striker by the damage it did (`_measure_blows`).
    for o in range(2):
        for i in range(2):
            if blow_on[w, o, i] != 0:
                start = blow_start[w, o, i]
                if n >= start + BLOW_SPAN:
                    turn = float(0.0)
                    for s in range(start, start + BLOW_SPAN - BLOW_SUBSTEPS + 1):
                        hi = spins[w, o, s % WP_RING]
                        lo = hi
                        for q in range(1, BLOW_SUBSTEPS):
                            x = spins[w, o, (s + q) % WP_RING]
                            hi = wp.max(hi, x)
                            lo = wp.min(lo, x)
                        turn = wp.max(turn, hi - lo)
                    k = 1 - o
                    paid = LANDING_PAY * _share(pay_mode, turn, blow_after[w, o, i]) * _straight_share(blow_straight[w, o, i])
                    if p_on[w, k] != 0 and p_id[w, k] == blow_punch[w, o, i]:
                        p_head_turn[w, k] = turn
                        p_paid_on[w, k] = 1
                        p_paid[w, k] = paid
                    owed[w, k] = owed[w, k] + paid
                    # (The one struck pays for the harm, however late it came: `pair_env.HIT_COST`.)
                    if guarding[w, o] != 0:
                        owed[w, o] = owed[w, o] - hit_cost * LANDING_PAY * _share(pay_mode, turn, 0.0)
                    turned[w, o] = wp.max(turned[w, o], turn)
                    if turn >= KNOCKOUT_TURN:
                        knocked_out[w] = 1
                    blow_on[w, o, i] = 0
    # Where the knuckles were, for the next landings' speed (`PairPractice._where_arms_are`).
    if fist_way != 0 or sub % 4 == 3:
        for k in range(2):
            for hand in range(2):
                knuckles_then[w, k, hand] = site_xpos[w, knuckle[k, hand]]
                for part in range(3):
                    arm_then[w, k, hand * 3 + part] = xipos[w, arm_body[k, hand * 3 + part]]


@wp.kernel
def _kick_contacts(
    nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
    frame: wp.array(dtype=wp.mat33), pos: wp.array(dtype=wp.vec3), condim: wp.array(dtype=int),
    efc_address: wp.array2d(dtype=int), efc_force: wp.array2d(dtype=float), height: float,
    leg_of: wp.array(dtype=int), kicks: wp.array(dtype=int), of: wp.array(dtype=int), struck: wp.array(dtype=int),
    facing: wp.array(dtype=float), head: wp.array(dtype=int), k_force: wp.array2d(dtype=float),
    k_touch: wp.array2d(dtype=float), k_head: wp.array2d(dtype=int), hurt: wp.array(dtype=int), h: float,
    geom_bodyid: wp.array(dtype=int), rootid: wp.array(dtype=int), moves: wp.array2d(dtype=int),
    cdof: wp.array2d(dtype=wp.spatial_vector), cvel: wp.array2d(dtype=wp.spatial_vector), com: wp.array2d(dtype=wp.vec3),
    qvel: wp.array2d(dtype=float), k_driven: wp.array3d(dtype=float), k_foul: wp.array2d(dtype=float),
):
    """What each fighter's legs push the other with over the physics step just solved, along the way it
    faces, how high up a foot or a shin touches the other's body, and whether its head, and the energy they
    drive into his belly and chest, and into him below the belt (`hurt`, 1 and 2), and into each of his arms that block
    (3 and 4), and how hard they push him below the belt: a thread a contact."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    if efc_address[c, 0] < 0:
        return
    g = geom[c]
    w = worldid[c]
    force = wp.vec3()
    for i in range(wp.min(condim[c], 3)):
        force[i] = efc_force[w, efc_address[c, i]]
    world = force @ frame[c]
    # Either of the two may be a leg that kicks, or both.
    for side in range(2):
        leg = g[side]
        on = g[1 - side]
        k = leg_of[leg]
        if k < 0 or of[on] != 1 - k:
            continue
        # (The force that the contact's second geom feels.)
        way = 1.0 - 2.0 * float(side)
        wp.atomic_add(k_force, w, k, way * facing[k] * world[0])
        if force[0] > 0.0 and kicks[leg] != 0 and struck[on] != 0:
            wp.atomic_max(k_touch, w, k, pos[c][2] / height)
            if on == head[1 - k]:
                wp.atomic_max(k_head, w, k, 1)
        if hurt[on] != 0:
            # How fast the two came together (`PairPractice.closing`): as the step began, which the bodies'
            # own speeds still tell, and as it ended.
            normal = frame[c][0]
            closing = float(0.0)
            for i in range(2):
                way = 0.5 - float(i)
                body = geom_bodyid[g[i]]
                off = pos[c] - com[w, rootid[body]]
                began = cvel[w, body]
                closing = closing + way * wp.dot(normal, wp.spatial_bottom(began) + wp.cross(wp.spatial_top(began), off))
                for dof in range(moves.shape[1]):
                    if moves[body, dof] != 0:
                        by = cdof[w, dof]
                        closing = closing + way * qvel[w, dof] * wp.dot(
                            normal, wp.spatial_bottom(by) + wp.cross(wp.spatial_top(by), off))
            wp.atomic_add(k_driven, w, k, hurt[on] - 1, force[0] * h * closing)
            if hurt[on] == 2:
                wp.atomic_add(k_foul, w, k, force[0] * h)


@wp.func
def _between(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3) -> float:
    # `pair_env.between`.
    along = a1 - a0
    across = b1 - b0
    r = a0 - b0
    a = wp.dot(along, along)
    e = wp.dot(across, across)
    f = wp.dot(across, r)
    c = wp.dot(along, r)
    s = float(0.0)
    t = float(0.0)
    if a <= 1e-12:
        if e > 1e-12:
            t = wp.clamp(f / e, 0.0, 1.0)
    elif e <= 1e-12:
        s = wp.clamp(-c / a, 0.0, 1.0)
    else:
        b = wp.dot(along, across)
        beside = a * e - b * b
        if beside > 1e-9:
            s = wp.clamp((b * f - c * e) / beside, 0.0, 1.0)
        t = (b * s + f) / e
        if t < 0.0:
            t = 0.0
            s = wp.clamp(-c / a, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = wp.clamp((b - c) / a, 0.0, 1.0)
    return wp.length(a0 + s * along - b0 - t * across)


@wp.func
def _clear(
    w: int, g: int, others: wp.array(dtype=int), half: wp.array(dtype=float), geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat), geom_size: wp.array2d(dtype=wp.vec3),
) -> int:
    # `PairPractice.clear`.
    mine = _z_axis(geom_xquat[w, g]) * half[g]
    at = geom_xpos[w, g]
    for i in range(others.shape[0]):
        o = others[i]
        theirs = _z_axis(geom_xquat[w, o]) * half[o]
        there = geom_xpos[w, o]
        if _between(at - mine, at + mine, there - theirs, there + theirs) <= geom_size[0, g][0] + geom_size[0, o][0]:
            return 0
    return 1


@wp.kernel
def _kick_step(
    sub: int, h: float, span: int, foot_ends: wp.array2d(dtype=int), site_xpos: wp.array2d(dtype=wp.vec3),
    k_on: wp.array2d(dtype=int), k_force: wp.array2d(dtype=float), k_touch: wp.array2d(dtype=float),
    k_landed: wp.array2d(dtype=int), k_landed_sub: wp.array2d(dtype=int), k_speed: wp.array2d(dtype=float),
    k_up: wp.array2d(dtype=float), k_steps: wp.array2d(dtype=int), k_push: wp.array2d(dtype=float),
    foot_then: wp.array3d(dtype=wp.vec3), foot_speed: wp.array2d(dtype=float),
    leg_geom: wp.array2d(dtype=int), leg_bits: wp.array4d(dtype=int), contype: wp.array2d(dtype=int),
    conaffinity: wp.array2d(dtype=int), k_meets: wp.array3d(dtype=int), trunk: wp.array2d(dtype=int),
    thighs: wp.array2d(dtype=int), half: wp.array(dtype=float), geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat), geom_size: wp.array2d(dtype=wp.vec3),
    guard_geom: wp.array2d(dtype=int), guarding: wp.array2d(dtype=int), guard_bits: wp.array2d(dtype=int),
    k_arms: wp.array3d(dtype=int), k_subs: wp.array2d(dtype=int),
    k_driven: wp.array3d(dtype=float), k_sum: wp.array3d(dtype=float), k_past: wp.array4d(dtype=float),
    k_most: wp.array3d(dtype=float), k_foul: wp.array2d(dtype=float), k_fouled: wp.array2d(dtype=float), k_head: wp.array2d(dtype=int),
    k_headed: wp.array2d(dtype=int), k_since: wp.array2d(dtype=float), nspins: wp.array(dtype=int),
    blow_on: wp.array3d(dtype=int), blow_start: wp.array3d(dtype=int), blow_punch: wp.array3d(dtype=int),
    blow_after: wp.array3d(dtype=float), blow_straight: wp.array3d(dtype=float), crowded: wp.array(dtype=int),
):
    """`PairPractice._follow_push`, one thread a fighter, and how fast its faster foot goes."""
    w, k = wp.tid()
    if k_on[w, k] != 0:
        if k_landed[w, k] == 0 and k_touch[w, k] > 0.0 and foot_speed[w, k] > LANDING_SPEED:
            k_landed[w, k] = 1
            k_landed_sub[w, k] = sub
            k_speed[w, k] = foot_speed[w, k]
            k_up[w, k] = k_touch[w, k]
        if k_landed[w, k] != 0:
            if k_steps[w, k] < span:
                k_push[w, k] = k_push[w, k] + k_force[w, k] * h
                k_fouled[w, k] = k_fouled[w, k] + k_foul[w, k]
            at = k_steps[w, k] % BLOW_SUBSTEPS
            for where in range(2):
                k_sum[w, k, where] = k_sum[w, k, where] + k_driven[w, k, where]
                before = k_past[w, k, where, at]
                k_past[w, k, where, at] = k_sum[w, k, where]
                k_most[w, k, where] = wp.max(k_most[w, k, where], k_sum[w, k, where] - before)
            k_steps[w, k] = k_steps[w, k] + 1
        # What it drives into each of his arms, from the key on.
        at = k_subs[w, k] % BLOW_SUBSTEPS
        for where in range(2, 4):
            k_sum[w, k, where] = k_sum[w, k, where] + k_driven[w, k, where]
            before = k_past[w, k, where, at]
            k_past[w, k, where, at] = k_sum[w, k, where]
            k_most[w, k, where] = wp.max(k_most[w, k, where], k_sum[w, k, where] - before)
        k_subs[w, k] = k_subs[w, k] + 1
        again = k_headed[w, k] == 0 or k_subs[w, k] - k_headed[w, k] >= span
        if k_head[w, k] != 0 and again and foot_speed[w, k] > LANDING_SPEED:
            k_headed[w, k] = k_subs[w, k]
            o = 1 - k
            slot = int(-1)
            for i in range(2):
                if slot < 0 and blow_on[w, o, i] == 0:
                    slot = i
            if slot < 0:
                wp.atomic_add(crowded, w, 1)
            else:
                blow_on[w, o, slot] = 1
                blow_start[w, o, slot] = nspins[w] - 1 - sub % 4
                blow_punch[w, o, slot] = -1
                # (`pair_env.as_a_punch`.)
                blow_after[w, o, slot] = LANDING_SOON + (k_since[w, k] - KICK_SOON) * (PUNCH_LATE - LANDING_SOON) / (KICK_LATE - KICK_SOON)
                blow_straight[w, o, slot] = 1.0
        for i in range(leg_geom.shape[1]):
            g = leg_geom[k, i]
            met = k_meets[w, k, i]
            if met == 0 and _clear(w, g, trunk[1 - k], half, geom_xpos, geom_xquat, geom_size) != 0:
                met = 1
            if met == 1 and k_landed[w, k] != 0 and _clear(w, g, thighs[1 - k], half, geom_xpos, geom_xquat, geom_size) != 0:
                met = 2
            arms = int(0)
            if guarding[w, 1 - k] != 0:
                arms = k_arms[w, k, i]
                if arms == 0:
                    arms = _clear(w, g, guard_geom[1 - k], half, geom_xpos, geom_xquat, geom_size)
            if met != k_meets[w, k, i] or arms != k_arms[w, k, i]:
                k_meets[w, k, i] = met
                k_arms[w, k, i] = arms
                contype[w, g] = leg_bits[k, met, 0, i]
                conaffinity[w, g] = leg_bits[k, met, 1, i] | (arms * guard_bits[1 - k, 0])
    k_force[w, k] = 0.0
    for where in range(4):
        k_driven[w, k, where] = 0.0
    k_foul[w, k] = 0.0
    k_touch[w, k] = 0.0
    k_head[w, k] = 0
    fastest = float(0.0)
    for i in range(foot_ends.shape[1]):
        now = site_xpos[w, foot_ends[k, i]]
        fastest = wp.max(fastest, wp.length(now - foot_then[w, k, i]) / h)
        foot_then[w, k, i] = now
    foot_speed[w, k] = fastest


@wp.kernel
def _trunks_clear(
    trunk: wp.array2d(dtype=int), half: wp.array(dtype=float), geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat), geom_size: wp.array2d(dtype=wp.vec3), apart: wp.array(dtype=int),
):
    """`PairPractice.bodies_clear`, a thread a world."""
    w = wp.tid()
    clear = int(1)
    for i in range(trunk.shape[1]):
        clear = clear * _clear(w, trunk[0, i], trunk[1], half, geom_xpos, geom_xquat, geom_size)
    apart[w] = clear


@wp.kernel
def _arm_filter(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
                contype: wp.array2d(dtype=int), conaffinity: wp.array2d(dtype=int), kind: wp.array(dtype=int)):
    """A contact is solved only where its world's own bits let its two geoms touch, as MuJoCo's
    own filter reads its bits on the CPU."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    g = geom[c]
    w = worldid[c]
    if (contype[w, g[0]] & conaffinity[w, g[1]]) == 0 and (contype[w, g[1]] & conaffinity[w, g[0]]) == 0:
        kind[c] = kind[c] & ~1  # off ContactType.CONSTRAINT


def _long(x, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.long, device=device)


def _float(x, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


def _wrap_t(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


class PairGpu:
    """`PairList`'s interface for `worlds` pair worlds on the GPU (module text): `reset` and
    `step` give torch tensors on `device`, rows 2w and 2w + 1 world w's fighters."""

    def __init__(self, folder: Path, worlds: int, seed: int = 0, vary: bool = True, pay: str = "rock",
                 device: str = "cuda:0", nconmax: int | None = None, njmax: int | None = None, deterministic: bool = False,
                 whole: bool = True, by_rows: bool | None = None):
        if pay not in PAY_MODES:
            raise ValueError(f"the GPU copies are paid by a blow's damage: one of {tuple(PAY_MODES)}")
        wp.init()
        self.folder, self.W, self.n, self.vary, self.pay = Path(folder), worlds, 2 * worlds, vary, pay
        self.deterministic = deterministic
        # The constraints solved among their rows (`row_solver`), or by MJWarp's own Newton solver,
        # to set the two side by side.
        self.by_rows = BY_ROWS if by_rows is None else by_rows
        # A step paid by the hips or the whole body (`pair_env.STEP_PAY`, set before building).
        self.step_pay = pe.STEP_PAY
        # A punch's hips paid for standing still or not (`pair_env.PUNCH_STILL`).
        self.punch_still = pe.PUNCH_STILL
        # Each fighter shoved now and then (`pair_env.PUSHES`).
        self.pushes = pe.PUSHES
        # Whether they kick (`pair_env.KICKS`), and what coming nearer to him earns, which a run may lower as
        # it goes on (`pair_env.KICK_TOWARD_SHARE`; in place, since an action's recorded graph reads it).
        self.kicks = pe.KICKS
        # Whether they block, and whether the AI picks a punch's arm (`pair_env.BLOCKS`, `ONE_PUNCH`).
        self.blocks, self.one_punch = pe.BLOCKS, pe.ONE_PUNCH
        self.kick_toward = torch.tensor(float(pe.KICK_TOWARD_SHARE), device=device)
        self.fist_toward = pe.FIST_TOWARD_SHARE
        # What turning the face off the other costs, and resting on a joint's stops
        # (`pair_env.EYES`, `ENDS`).
        self.eyes, self.ends = pe.EYES, pe.ENDS
        # What standing too near the other costs (`pair_env.CROWDING`).
        self.crowding, self.crowding_room = pe.CROWDING, pe.CROWDING_ROOM
        # Each fighter's place, where its steps' keys send it (`pair_env.PLACES`).
        self.places = pe.PLACES
        # What tiring its arms costs, and how weak they may begin (`pair_env.TIRING`, `TIRED_ARMS`).
        self.tiring, self.tired_arms = pe.TIRING, pe.TIRED_ARMS
        # How far each punch leaves a fighter ahead of its place (`pair_env.PUNCH_CREEP`).
        self.punch_creep = pe.PUNCH_CREEP
        # Practice going on after a fall, and the share of fighters that begin lying (`pair_env.RISES`).
        self.rises, self.start_down, self.limp = pe.RISES, pe.START_DOWN if pe.RISES else 0.0, pe.LIMP
        self.dev = torch.device(device)
        # A blocking stream, made by Warp, with torch's view of it: Warp frees its temporary arrays
        # on CUDA's legacy stream, which waits for work on blocking streams but not on the
        # non-blocking ones `torch.cuda.Stream()` makes (on one, MJWarp's step read freed memory
        # and a world's joints parted from PairPractice's by 0.05 rad in an action, until the GPU
        # was made to wait after each physics step).
        self.wp_stream = wp.Stream(str(self.dev))
        self.stream = wp.stream_to_torch(self.wp_stream)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        # A CPU world, for every table and the model's own values (`PairPractice` reads its copy).
        ref = pe.PairPractice(self.folder, seed, vary=False, punches=True, pay="damage")
        self.ref = ref
        mjm, sides = ref.model, ref.sides
        self.mjm = mjm
        f0 = sides[0].f
        self.H, self.h = float(ref.H), float(mjm.opt.timestep)
        dev = self.dev
        both = lambda get: np.array([get(s) for s in sides])  # noqa: E731
        self.facing = _float(both(lambda s: s.f.facing), dev)
        self.root_speeds = _long(both(lambda s: int(s.f.root_speed)), dev)
        self.ranges = _float(f0.ranges, dev)
        # The joints `_past_ends` reads, the middle of each one's range and how far about it is free.
        self.ends_at = torch.as_tensor(fe.ENDS_PLACES, device=dev)
        low, high = self.ranges[self.ends_at].T
        self.ends_middle, self.ends_room = (low + high) / 2, fe.SOFT_RANGE * (high - low) / 2
        self.rest_own = _float(f0.rest_own, dev)
        self.turn_now = _float(f0.turn_now, dev)
        self.max_torque = _float(f0.max_torque, dev)
        self.total_strength = float(f0.total_strength)
        self.trunk_still = _float(f0.trunk_still, dev)
        self.turns_trunk = bool(f0.turns_trunk)
        # What moves the shoulders, if they have muscles (`fighter_env.Shoulders`).
        self.shoulder_rule = f0.shoulders
        if self.shoulder_rule is not None:
            self.shoulder_chest = _float(self.shoulder_rule.chest, dev)
            self.shoulder_go = _float(self.shoulder_rule.go, dev)
            self.blade_most = _float(self.shoulder_rule.strength[1:].max(axis=1), dev)
            self.shoulder_q = _long(both(lambda s: s.f.seat_q[:2]), dev)
        self.stance_hip_turn = float(f0.stance_hip_turn)
        self.chest_turned_in, self.chest_turned_out = _float(fe.CHEST_TURNED_IN, dev), _float(fe.CHEST_TURNED_OUT, dev)
        self.room = float(f0.meta["guard_room_m"])
        self.built_apart = float(ref.built_apart)
        self.move_speeds = _float(list(ref.speeds) + [0.0, 0.0], dev)
        self.arm_length = _float(ref.arm_length, dev)
        self.stance_hips, self.stance_neck, self.stance_feet = ref.stance_hips, ref.stance_neck, _float(ref.stance_feet, dev)
        # The ways of lying a try may begin with, and where each joint stands in each fighter.
        self.lying = None
        if self.start_down > 0.0:
            self.lying, self.halfway = _float(ref.lying, dev), _float(ref.halfway, dev)
            self.lying_at = _long(both(lambda s: s.lying_at), dev)
        self.pelvis_a, self.pelvis_b = _long(both(lambda s: s.f.pelvis[0]), dev), _long(both(lambda s: s.f.pelvis[1]), dev)
        # Each fighter's hips' site as a plain number: indexing by one element of a GPU tensor reads
        # it back to the CPU, which a graph cannot.
        self.hips_site = [int(s.f.pelvis[1]) for s in sides]
        self.thorax_a, self.thorax_b = _long(both(lambda s: s.f.thorax[0]), dev), _long(both(lambda s: s.f.thorax[1]), dev)
        self.feet, self.fists = _long(both(lambda s: s.f.feet), dev), _long(both(lambda s: s.f.fists), dev)
        # Each fighter's `fighter_env.BODY_PARTS`, which the other's AI sees.
        self.parts = _long(both(lambda s: s.f.parts), dev)
        self.bone_a, self.bone_b = _long(both(lambda s: s.f.bone_a), dev), _long(both(lambda s: s.f.bone_b), dev)
        self.arm_a = _long(both(lambda s: [[a for a, _ in ends] for ends, _ in s.f.arms]), dev)
        self.arm_b = _long(both(lambda s: [[b for _, b in ends] for ends, _ in s.f.arms]), dev)
        self.arm_j = _long([joints for _, joints in f0.arms], dev)
        self.arm_share = _float([1.0, 1.0, 0.5], dev)
        # Each arm's place, and its first joint's.
        self.both_arms, self.arm_first = _long([0, 1], dev), _long([arm[0] for arm in fe.ARM_PLACES], dev)
        # How a blow to the body turns each joint, and whose strength it takes (`pair_env.HURTS`).
        self.hurts, self.place_cost, self.folds = pe.HURTS, pe.PLACE_COST, _float(pe.FOLDS, dev)
        # What a hit costs the one it lands on (`pair_env.HIT_COST`).
        self.hit_cost, self.up_pay, self.walk_pay = pe.HIT_COST, pe.UP_PAY, pe.WALK_PAY
        self.legs_lose = _float([float(j in fe.LEG_PLACES) for j in range(J)], dev)
        self.arms_lose = _float([float(j in fe.ARM_PLACES[0] + fe.ARM_PLACES[1]) for j in range(J)], dev)
        # Each joint's arm, the lead one 0, or none.
        self.arm_of = _long([0 if j in fe.ARM_PLACES[0] else 1 if j in fe.ARM_PLACES[1] else -1 for j in range(J)], dev)
        self.knuckles, self.shoulders = _long(both(lambda s: s.knuckles), dev), _long(both(lambda s: s.shoulders), dev)
        # Each fighter's arms' upper arm, forearm and hand, as bodies, hand by hand (`arm_parts`).
        self.arm_body = _long(both(lambda s: np.concatenate(s.arm_parts)), dev)
        self.jaw_site = _long(both(lambda s: s.jaw_site), dev)
        self.skull_a = _long(both(lambda s: s.skull_ends[0, 0]), dev)
        self.skull_b = _long(both(lambda s: s.skull_ends[0, 1]), dev)
        self.servo, self.speed_act = _long(both(lambda s: s.f.servo), dev), _long(both(lambda s: s.f.speed_act), dev)
        # The hinges with a joint of their own, and the long muscles of a back of vertebrae: each
        # one's joints, what share of a bend each takes and where each stands settled.
        self.single = _long(f0.single, dev)
        self.answers_j = _long(f0.answering, dev)
        self.qadr = _long(both(lambda s: s.f.qadr[s.f.single]), dev)
        self.vadr = _long(both(lambda s: s.f.vadr[s.f.single]), dev)
        # The arms' joints, which tire: each one's place, arm, speed, rate and fastest (`PairPractice.tire`).
        self.tire_j, self.tire_arm = _long(pe.TIRES, dev), _long([0, 0, 0, 1, 1, 1], dev)
        self.tire_v = _long(both(lambda s: s.f.vadr[pe.TIRES]), dev)
        self.tire_rates, self.tire_fastest = _float(pe.TIRE_RATES, dev), _float(pe.TIRE_FASTEST, dev)
        self.long = [
            (j, _long(both(lambda s, j=j: s.f.long[j].qadr), dev), _long(both(lambda s, j=j: s.f.long[j].vadr), dev),
             _float(muscle.share, dev), _float(muscle.now, dev))
            for j, muscle in f0.long.items()
        ]
        self.root_x1 = int(sides[1].f.root_x)
        self.bodies = _long(both(lambda s: s.bodies), dev)
        self.soles = _long(both(lambda s: s.soles), dev)
        self.extra = _float(both(lambda s: s.extra), dev)
        self.beside = [tuple(s.beside) for s in sides]
        # Each fighter's legs' geoms, and their bits standing (`PairPractice.leg_meets`).
        self.leg_geoms = [_long(s.leg_geoms, dev) for s in sides]
        self.leg_bits = [torch.as_tensor(s.leg_bits[0], dtype=torch.int32, device=dev) for s in sides]
        # Each one's arms whole, and their bits while it blocks (`PairPractice.arms_guard`); and its trunk's and head's
        # geoms, and the bit that says they are its own (`bodies_pass`).
        self.guard_geoms, self.guard_bits = [_long(s.guard_geoms, dev) for s in sides], [tuple(s.guard_bits) for s in sides]
        self.trunk_geoms = [_long(s.trunk, dev) for s in sides]
        self.trunk_bit = [int(mjm.geom_contype[s.head_geom]) for s in sides]
        self.block_held = torch.as_tensor(pe.BLOCK_HELD, dtype=torch.float64, device=dev)
        self.feet_ends = _long(both(lambda s: s.foot_ends), dev)
        self.upright = _long(both(lambda s: s.upright), dev)
        self.up0, self.down0 = _float(ref.up0, dev), _float(ref.down0, dev)
        self.K0, self.D0 = _float(ref.K, dev), _float(ref.D, dev)
        self.base_mass = _float(ref.base["body_mass"], dev)
        self.base_inertia = _float(ref.base["body_inertia"], dev)
        self.base_grip = float(ref.base["friction"][sides[0].soles[0], 0])
        self.spacings = _float(pe.START_SPACINGS, dev)
        self.players = _long(pe.PLAYERS, dev)
        # The aims' jump's weights while a punch goes out, by its hand, and the joints whose work
        # counts while a punch's is free (`PairPractice`'s).
        weights = np.ones((2, J))
        places = np.zeros((2, J), dtype=bool)
        for hand in range(2):
            weights[hand, fe.ARM_PLACES[hand]] = 0.0
            weights[hand, fe.TRUNK_PLACES + fe.LEG_PLACES] = getattr(fe, "PUNCH_BODY_JUMP", 0.25)
            places[hand, fe.ARM_PLACES[1 - hand] + fe.NECK_AND_HEAD] = True
        self.punch_weights = _float(weights, dev)
        self.effort_places = torch.as_tensor(places, device=dev)
        # And while a kick does.
        weights, places = np.full(J, getattr(fe, "PUNCH_BODY_JUMP", 0.25)), np.zeros(J, dtype=bool)
        weights[fe.LEG_PLACES + fe.ARM_PLACES[0] + fe.ARM_PLACES[1]] = 0.0
        places[fe.NECK_AND_HEAD] = True
        self.kick_weights, self.kick_places = _float(weights, dev), torch.as_tensor(places, device=dev)
        self.no_legs = torch.as_tensor([place not in fe.LEG_PLACES for place in fe.ENDS_PLACES], device=dev)
        # The players' keys by player and pick (`pair_env.drawn_key`): rows random, pressing near,
        # pressing far (beyond `IN_REACH`), paced, idle, pressing, mashing, kicking or blocking with the other down (and
        # near his middle, or farther off), mashing near, mashing far; a kicker where a kick is for, too far off and too
        # near; one who blocks near, and far; any of those who walks away from the other while he is down; and one who holds his keys.
        table = np.zeros((16, 10), dtype=np.int64)
        for pick in range(10):
            table[0, pick] = pe.drawn_key(pe.RANDOM, pick, 0.0)
            table[1, pick] = pe.drawn_key(pe.PRESSING, pick, 0.0)
            table[2, pick] = pe.drawn_key(pe.PRESSING, pick, pe.IN_REACH + 1.0)
            table[3, pick] = pe.drawn_key(pe.PACED, pick, 0.0)
            table[4, pick] = pe.drawn_key(pe.IDLE, pick, 0.0)
            table[5, pick] = pe.drawn_key(pe.PRESSING, pick, 0.0, True)
            table[6, pick] = pe.drawn_key(pe.MASHING, pick, 0.0)
            table[7, pick] = pe.drawn_key(pe.MASHING, pick, pe.IN_REACH + 1.0)
            table[8, pick] = pe.drawn_key(pe.KICKER, pick, (pe.KICK_NEAR + pe.KICK_FAR) / 2.0)
            table[9, pick] = pe.drawn_key(pe.KICKER, pick, pe.KICK_FAR + 1.0)
            table[10, pick] = pe.drawn_key(pe.KICKER, pick, 0.0)
            table[11, pick] = pe.drawn_key(pe.BLOCKER, pick, 0.0)
            table[12, pick] = pe.drawn_key(pe.BLOCKER, pick, pe.IN_REACH + 1.0)
            table[13, pick] = pe.drawn_key(pe.PRESSING, pick, pe.FALLEN_NEAR[1] + 1.0, True)
            table[14, pick] = pe.drawn_key(pe.PRESSING, pick, 0.0, True, leaves=True)
            table[15, pick] = pe.drawn_key(pe.HOLDER, pick, 0.0)
        self.key_table = _long(table, dev)
        # By player: RANDOM, PRESSING, PACED, IDLE, MASHING, KICKER, BLOCKER, HOLDER.
        self.key_row = _long([0, 1, 3, 4, 6, 8, 11, 15], dev)
        self.key_every = _long([pe.MOVE_EVERY, pe.MOVE_EVERY, pe.PACED_EVERY, pe.MOVE_EVERY, pe.MASH_EVERY, pe.MASH_EVERY,
                                pe.MASH_EVERY, pe.HOLD_EVERY], dev)
        # The man who is not there (`fighter_env.NOBODY`), and how fast a walk is asked, out and in.
        self.nobody = _float(fe.NOBODY, dev)
        # With `profile`, the seconds `step` spends in each of its parts, the GPU finished before
        # each clock reading (`spent`; `test_pair_gpu.py --time --profile`).
        self.profile = False
        self.spent: dict[str, float] = {}
        self._clock_at = 0.0
        # Room for each world's contacts and constraint rows: past it MJWarp drops some, printing
        # "overflow", and the GPU's fighters part from the CPU's. A back of vertebrae brings 14 more
        # joints with ends to their ranges and more pieces to lie on the floor (the most rows a CPU
        # world had over four worlds' falls, 75 against 40, `--lockstep`, 2026-12-19).
        more = 2 if f0.long else 1
        # Two fighters on the floor, for as long as they need to rise, touch it with more of them.
        more = more * 3 // 2 if self.rises else more
        self._load_model(mjm, sides, nconmax or 24 * more, njmax or 96 * more)
        self._make_state()
        self._capture()
        # Whether `step` replays the action's graph (False: launches its kernels one by one).
        self.use_graph = True
        # `whole`: each action, its per-action rules too, one CUDA graph (`_capture_action`, made
        # at the first `step` after a plain one): one launch an action instead of about a thousand
        # (2026-12-16: 1.5 to 2 times as fast at 1,024 to 2,048 worlds; `test_pair_gpu.py
        # --whole-check`). Steps given their keys (`forced_keys`) or timed by part (`profile`)
        # go plain.
        self.whole = whole
        self.action_graph = None
        # What each world has of its own (`worlds_own`).
        self._worlds_own = None

    def _clock(self, part: str | None = None) -> None:
        """With `profile`, the time since the last reading added to `part`."""
        if not self.profile:
            return
        torch.cuda.synchronize(self.dev)
        now = time.perf_counter()
        if part is not None:
            self.spent[part] = self.spent.get(part, 0.0) + now - self._clock_at
        self._clock_at = now

    # -- the model on the GPU --------------------------------------------------
    def _load_model(self, mjm, sides, nconmax: int, njmax: int) -> None:
        W, dev = self.W, self.dev
        gpu = mujoco.MjModel.from_xml_path(str(self.folder / "pair.xml"))
        # The hinges whose muscles answer within the step (`Fighter.answer`): a row of the solver's
        # for each, and no limit of MuJoCo's.
        self.answering = sides[0].f.answering
        for s in sides:
            gpu.dof_frictionloss[s.f.vadr[self.answering]] = 1.0
            gpu.jnt_actfrcrange[s.f.jids[self.answering]] = (-fe.NO_LIMIT, fe.NO_LIMIT)
        # Every pair any world may let touch.
        for s in sides:
            if self.kicks:
                gpu.geom_contype[s.leg_geoms] |= s.leg_bits[2, 0]
                gpu.geom_conaffinity[s.leg_geoms] |= s.leg_bits[2, 1]
            if self.blocks:
                o = next(o for o in sides if o is not s)
                gpu.geom_contype[s.guard_geoms] |= s.guard_bits[0]
                gpu.geom_conaffinity[s.leg_geoms] |= o.guard_bits[0]
        for b in range(gpu.nbody):
            geoms = np.flatnonzero(gpu.geom_bodyid == b)
            gpu.body_contype[b] = np.bitwise_or.reduce(gpu.geom_contype[geoms]) if len(geoms) else 0
            gpu.body_conaffinity[b] = np.bitwise_or.reduce(gpu.geom_conaffinity[geoms]) if len(geoms) else 0
        # The touch's own push on a landing (`_start_blow`'s `given`) is not here: no hand may
        # touch a head.
        for s in sides:
            for o in sides:
                for hg in s.hand_geoms:
                    hg2 = o.head_geom
                    if (gpu.geom_contype[hg] & gpu.geom_conaffinity[hg2]) or (gpu.geom_contype[hg2] & gpu.geom_conaffinity[hg]):
                        raise NotImplementedError("a hand may touch a head: `_start_blow`'s touch is not on the GPU")
        with wp.ScopedStream(self.wp_stream):
            batched = BATCHED + (("tendon_actfrcrange",) if gpu.ntendon else ())
            self.m = mjw.put_model(gpu, batch_sizes={name: W for name in batched})
            # `deterministic`: contacts and constraint rows in a fixed order and sums that do not hang
            # on the order threads finish in (MJWarp's `DeterminismType.ALL`), so that a state stepped
            # again gives the same bits. Only for checks with few worlds: at 256 worlds it took 722 ms
            # an action against 9 and 5.6 GB, and at 2,048 it ran out of memory (the order-free sums;
            # the orders alone cost 7% but left an arm crossing the other's chest, where the contact's
            # direction is undefined, stepping 0.05 to 0.07 rad apart from one run to the next).
            if self.deterministic:
                self.m.opt.deterministic = mjw.DeterminismType.ALL
            self.d = mjw.make_data(gpu, nworld=W, nconmax=nconmax, njmax=njmax)
            self.row_solver = None
            if self.by_rows:
                self.m.opt.run_qacc_smooth = False
                self.row_solver = RowSolver(gpu, W, njmax, str(self.dev))
        self.nbody, self.nsite, self.nu, self.nq, self.nv = gpu.nbody, gpu.nsite, gpu.nu, gpu.nq, gpu.nv
        t = wp.to_torch
        m, d = self.m, self.d
        self.t_mass, self.t_inertia = t(m.body_mass), t(m.body_inertia)
        self.t_gain, self.t_bias, self.t_dyn = t(m.actuator_gainprm), t(m.actuator_biasprm), t(m.actuator_dynprm)
        self.t_friction, self.t_frc = t(m.geom_friction), t(m.jnt_actfrcrange)
        self.t_qpos, self.t_qvel, self.t_act, self.t_ctrl = t(d.qpos), t(d.qvel), t(d.act), t(d.ctrl)
        self.t_qfrc = t(d.qfrc_applied)
        self.t_xpos = t(d.site_xpos)
        self.t_force = t(d.actuator_force)
        self.t_actuator_velocity = t(d.actuator_velocity)
        # Each world's own contact bits, as the CPU's model has them (the arms beside their fighter).
        self.contype = wp.array(np.tile(mjm.geom_contype, (W, 1)).astype(np.int32), device=str(self.dev))
        self.conaffinity = wp.array(np.tile(mjm.geom_conaffinity, (W, 1)).astype(np.int32), device=str(self.dev))
        self.t_contype, self.t_conaffinity = t(self.contype), t(self.conaffinity)
        contype, conaffinity = self.contype, self.conaffinity

        def contactfilter(m_, d_):
            wp.launch(_arm_filter, dim=d_.naconmax,
                      inputs=[d_.nacon, d_.contact.geom, d_.contact.worldid, contype, conaffinity, d_.contact.type])

        self.m.callback.contactfilter = contactfilter
        # The fighters' tables for the kernels.
        a = lambda x, dtype=wp.int32: wp.array(np.asarray(x), dtype=dtype)  # noqa: E731
        both = lambda get: np.array([get(s) for s in sides])  # noqa: E731
        meta = sides[0].f.meta
        self.k_servo, self.k_speed = a(both(lambda s: s.f.servo)), a(both(lambda s: s.f.speed_act))
        self.k_seat = a(both(lambda s: s.f.seat_act) if self.turns_trunk else np.zeros((2, 4)))
        self.k_seat_q = a(both(lambda s: s.f.seat_q) if self.turns_trunk else np.zeros((2, 4)))
        self.k_seat_v = a(both(lambda s: s.f.seat_v) if self.turns_trunk else np.zeros((2, 4)))
        if self.shoulder_rule is not None:
            of, rule = self.shoulder_rule, ShoulderRule()
            rule.ahead, rule.back = wp.vec3(*of.strength[:, 0]), wp.vec3(*of.strength[:, 1])
            rule.fastest, rule.damping = wp.vec3(*of.fastest), wp.vec3(*of.damping)
            rule.low, rule.high, rule.with_the_turn = wp.vec3(*of.low), wp.vec3(*of.high), wp.vec3(*of.WITH_THE_TURN)
            rule.stiffness, rule.follows, rule.weighs = of.stiffness, of.follows, of.weighs
            rule.switch_on, rule.switch_off = of.switch_on, of.switch_off
            rule.slow, rule.stops, rule.rounds = of.slow, of.stops, of.rounds
            self.k_shoulder_rule = rule
        # The toes' muscles, the lead foot's that press and that lift, then the rear's (`Fighter.set_toes`).
        self.has_toes = sides[0].f.toes_act is not None
        self.k_toes = a(both(lambda s: s.f.toes_act.reshape(-1)) if self.has_toes else np.zeros((2, 4)))
        self.toes_most = _float(np.tile(sides[0].f.toes_most, 2) if self.has_toes else np.zeros(4), self.dev)
        # (A long muscle's places among the joints are never read, its tendon's are.)
        none = lambda places: np.where(places == fe.NO_JOINT, 0, places)  # noqa: E731
        self.k_jid, self.k_vadr = a(both(lambda s: none(s.f.jids))), a(both(lambda s: none(s.f.vadr)))
        self.k_tendon = a(both(lambda s: [s.f.long[j].tendon if j in s.f.long else -1 for j in range(J)]))
        # A model with no tendon has none of these to hand the kernel.
        most = max([len(muscle.vadr) for muscle in sides[0].f.long.values()], default=1)
        crossed, crossed_at = np.full((2, J, most), -1, dtype=np.int32), np.full((2, J, most), -1, dtype=np.int32)
        for k, side in enumerate(sides):
            for j, muscle in side.f.long.items():
                crossed[k, j, : len(muscle.vadr)] = muscle.vadr
                crossed_at[k, j, : len(muscle.qadr)] = muscle.qadr
        self.k_crossed, self.k_crossed_at = a(crossed), a(crossed_at)
        self.k_filtered_at = a(gpu.actuator_actadr)
        answer_at = np.full(J, -1)
        answer_at[self.answering] = np.arange(len(self.answering))
        self.k_answer_at, self.k_qadr = a(answer_at), a(both(lambda s: none(s.f.qadr)))
        # (Never launched with none: a place kept, since Warp takes no empty array.)
        self.k_answer = a(self.answering if len(self.answering) else [0])
        self.k_rise = a(sides[0].f.rise if len(self.answering) else [1.0], wp.float32)
        self.pulls_plain = _float(answer_at < 0, self.dev)
        self.k_fist_way, self.k_hand_root = int(pe.FIST_WAY), a(both(lambda s: s.hand_roots))
        self.k_fore_ends = a(both(lambda s: s.fore_ends))
        self.ten_frcrange = m.tendon_actfrcrange if gpu.ntendon else wp.zeros((W, 1), dtype=wp.vec2)
        self.t_ten_frc = t(self.ten_frcrange)
        self.k_fastest = a(self.ref.fastest, wp.float32)
        speed_joints, switching = sides[0].f.speed_strength_joints, sides[0].switching
        self.k_speed_on = a([int(j in speed_joints) for j in range(J)])
        self.k_switching = a([int(j in switching) for j in range(J)])
        self.k_seat_most, self.k_seat_pickup = a(fe.SEAT_SPEED, wp.float32), a(fe.SEAT_PICKUP, wp.float32)
        self.k_head_body, self.k_hand_body = a(both(lambda s: s.head_body)), a(both(lambda s: s.hand_bodies))
        self.k_chest = a(both(lambda s: s.chest_body))
        self.k_facing = a(both(lambda s: s.f.facing), wp.float32)
        self.k_skull_a = a(both(lambda s: s.skull_ends[0, 0]))
        self.k_skull_b = a(both(lambda s: s.skull_ends[0, 1]))
        self.k_head_geom, self.k_knuckle = a(both(lambda s: s.head_geom)), a(both(lambda s: s.knuckles))
        self.k_rootid = a(gpu.body_rootid)
        self.k_punch_weight = a(pe.PUNCH_WEIGHT, wp.float32)
        self.k_arm_weight = int(pe.ARM_WEIGHT)
        self.k_guard_geom, self.k_guard_body = a(both(lambda s: s.guard_geoms)), a(both(lambda s: s.guard_bodies))
        self.k_guard_bits = a(both(lambda s: np.array(s.guard_bits)))
        self.k_arm_body = a(both(lambda s: np.concatenate(s.arm_parts)))
        # Whose legs each geom is of and whether it is a foot or a shin, whose it is, and whether of
        # his body (`_kick_contacts`).
        leg_of, whose = np.full(gpu.ngeom, -1), np.full(gpu.ngeom, -1)
        kicks, struck = np.zeros(gpu.ngeom, dtype=int), np.zeros(gpu.ngeom, dtype=int)
        for k, side in enumerate(sides):
            leg_of[list(side.whole_legs)], whose[list(side.all_geoms)] = k, k
            kicks[list(side.kick_geoms)], struck[list(side.struck_geoms)] = 1, 1
        self.k_leg_of, self.k_kicks, self.k_whose, self.k_struck = a(leg_of), a(kicks), a(whose), a(struck)
        # Of his body, what a blow hurts (1) and what lies below his belt (2).
        hurt = np.zeros(gpu.ngeom, dtype=int)
        for side in sides:
            hurt[list(side.hurt_geoms)], hurt[list(side.low_geoms)] = 1, 2
            hurt[side.guard_geoms] = 3 + np.arange(len(side.guard_geoms)) // 3
        self.k_hurt, self.k_geom_body = a(hurt), a(gpu.geom_bodyid)
        # And of both, what a punch at his body lands on.
        self.k_back_geom = a(both(lambda s: s.back_geoms))
        self.k_foot_ends = a(both(lambda s: s.foot_ends))
        self.k_leg_geom = a(both(lambda s: s.leg_geoms))
        self.k_leg_bits = a(both(lambda s: s.leg_bits))
        self.k_trunk, self.k_thighs = a(both(lambda s: sorted(s.struck_geoms))), a(both(lambda s: s.thigh_geoms))
        self.k_half = a(np.where(gpu.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE, gpu.geom_size[:, 1], 0.0), wp.float32)
        if sorted(speed_joints) != sorted(meta.get("speed_strength_joints", fe.SPEED_STRENGTH_JOINTS)):
            raise RuntimeError("the fighters read their speed joints differently")

    def _make_state(self) -> None:
        W, dev = self.W, self.dev
        f = lambda *shape: wp.zeros((W,) + shape, dtype=wp.float32)  # noqa: E731
        i = lambda *shape: wp.zeros((W,) + shape, dtype=wp.int32)  # noqa: E731
        v = lambda *shape: wp.zeros((W,) + shape, dtype=wp.vec3)  # noqa: E731
        # What the kernels read and write (the practice, (world, fighter, ...)).
        answers = max(len(self.answering), 1)
        self.k_state = dict(
            a_k=f(2, answers), a_d=f(2, answers), a_t=f(2), a_asked=f(2, answers), a_given=f(2, answers),
            a_pull=f(2, answers), a_now=wp.zeros((W, 2, answers), dtype=wp.vec2),
            a_within=wp.zeros((W, 2, answers), dtype=wp.vec2),
            aims=f(2, J), toes_asked=f(2, 4), seat_aims=f(2, 4), delay=i(2), seats=f(2, 4), seat_speeds=f(2, 4), seat_wanted=f(2, 4),
            up=f(2, J), down=f(2, J), act=f(2, 2, J), act_new=i(2), push_on=i(2, 2), push_hand=i(2, 2),
            push_at=v(2, 2), push_way=v(2, 2), push_momentum=f(2, 2), push_done=i(2, 2), skull_angle=f(2),
            spins=f(2, RING), nspins=i(),
            p_on=i(2), p_hand=i(2), p_landed=i(2), p_landed_sub=i(2), p_landed_speed=f(2), p_landed_after=f(2),
            p_age=f(2), p_id=i(2), p_paid_on=i(2), p_paid=f(2), p_head_turn=f(2), knuckles_then=v(2, 2),
            arm_then=v(2, 6), p_landed_weight=f(2), p_straight=f(2),
            blow_on=i(2, 2), blow_start=i(2, 2), blow_punch=i(2, 2), blow_after=f(2, 2), blow_straight=f(2, 2), owed=f(2),
            knocked_out=i(), crowded=i(), shove=f(2),
            # How far this action's blows have turned each one's head (`pair_env.HURTS`).
            turned=f(2),
            # The shoulders' (`fighter_env.Shoulders`): what the action asks, what they are told, the
            # share of its strength each has, and where the trunk and their muscles are.
            sh_asked=f(2, 3), sh_told=f(2, 3), sh_left=f(2, 3), sh_turned=f(2), sh_turning=f(2), sh_aim=f(2, 3),
            sh_on=f(2, 3, 2), sh_gave=f(2, 2),
            # A kick's (`pair_env.Kick`): what its foot and shin push with this physics step and how high
            # up they touch, how it landed, for how many steps and with what it has pushed since; and where
            # the feet's ends were and how fast the fastest went.
            k_on=i(2), k_force=f(2), k_touch=f(2), k_landed=i(2), k_landed_sub=i(2), k_speed=f(2), k_up=f(2),
            k_steps=i(2), k_push=f(2), foot_then=v(2, 4), foot_speed=f(2), k_meets=i(2, pe.LEG_PARTS),
            # The energy it drives into his belly and chest, and into him below the belt, with this physics
            # step and all in all, what it had at each of the last steps of a blow's time, and the most within
            # one, and what it pushes him with below the belt now and has so far; whether it touches the head
            # now or has hit it, and its age as the action began.
            # (And into each of his arms that block, from its key on, for which its physics steps are counted.)
            k_driven=f(2, 4), k_sum=f(2, 4), k_past=f(2, 4, pe.BLOW_SUBSTEPS), k_most=f(2, 4), k_foul=f(2), k_fouled=f(2),
            k_head=i(2), k_headed=i(2), k_subs=i(2), k_arms=i(2, pe.LEG_PARTS),
            k_since=f(2),
            # Whether each one's arms stop what meets them now, which parts of them the other's knuckles have been clear of
            # since, whether its punch landed on one, which body each blow passed on struck, and what this action's
            # punches drove into each arm (`pair_env.BLOCKS`); and whether the two trunks are clear of each other.
            guarding=i(2), p_clear=i(2, 6), p_outside=i(2), p_at_body=i(2), p_hit=f(2), fist_hit=f(2), p_blocked=i(2), push_body=i(2, 2), arms_took=f(2, 2), trunks_apart=i(),
        )
        # Their torch views (the same memory).
        self.s = {name: wp.to_torch(array) for name, array in self.k_state.items()}
        z = lambda *shape, dtype=torch.float32: torch.zeros((W, 2) + shape, dtype=dtype, device=dev)  # noqa: E731
        # What only the per-action rules read (torch).
        self.p_guard, self.p_set_off, self.p_thrown = z(), z(dtype=torch.bool), z(dtype=torch.bool)
        self.p_bent_back, self.p_back_paid, self.p_counted = z(dtype=torch.bool), z(dtype=torch.bool), z(dtype=torch.bool)
        # The practice's clocks in double precision, added to as `PairPractice` adds to them: a
        # punch's age of 15 actions is 0.49999999999999994 s there (its effort still free) and a
        # walk's time left after 18 is not quite 0, where single precision lands on the threshold.
        f64 = torch.float64
        self.player, self.move, self.age = z(dtype=torch.long), z(dtype=torch.long), z(dtype=f64)
        self.walk_left, self.walk_forward, self.first = z(dtype=f64), z(dtype=torch.bool), z(dtype=torch.bool)
        # The next shove's time and the actions a shove under way has left (`pair_env.PUSHES`).
        self.shove_in, self.shove_left = z(dtype=f64), z(dtype=torch.long)
        self.p_age, self.p_landed_after = z(dtype=f64), z(dtype=f64)
        self.k_age, self.k_landed_after = z(dtype=f64), z(dtype=f64)
        self.k_touched, self.k_touched_after = z(dtype=torch.bool), z(dtype=f64)
        self.k_set_off, self.k_counted = z(dtype=torch.bool), z(dtype=torch.bool)
        # How old each was as it did its worst, if that came long after it touched him, else 0 (`pair_env.Kick.worst_after`).
        self.k_worst_after = z(dtype=f64)
        self.k_paid, self.k_cost, self.k_out, self.k_off = z(), z(), z(), z()
        # What hurts each (`pair_env.HURTS`): whether its kick hurts the other by now, whether blows hurt in the
        # world at all, the last two kicks to its body, when it was dazed and how deep; and its muscles' strength
        # unhurt, `up`, `down` and `sh_left` being what of it each action has.
        self.kick_hurts = z(dtype=torch.bool)
        self.hurting = torch.zeros(W, dtype=torch.bool, device=dev)
        self.belly_since, self.belly_joules = torch.full((W, 2, 2), math.inf, device=dev), z(2)
        self.rock_since, self.rock_depth = torch.full((W, 2), math.inf, device=dev), z()
        self.up_whole, self.down_whole, self.left_whole = z(J), z(J), z(3)
        # How long each one's player holds the block's key still, whether its arms block, what each arm has left of its
        # strength and has felt of the kick under way, and whether the two walk through each other (`pair_env.BLOCKS`,
        # `ARM_FULL`, `PairPractice.bodies_pass`).
        self.block_left, self.guards, self.arms_left, self.k_arms_felt = z(dtype=f64), z(dtype=torch.bool), z(2) + 1.0, z(2)
        self.passing = torch.zeros(W, dtype=torch.bool, device=dev)
        # How long each lies limp still (`pair_env.LIMP`).
        self.limp_left = z(dtype=f64)
        # In how many seconds each is knocked out, for how long, and how fast he is thrown back (`pair_env.KNOCKS`).
        self.knocks = pe.KNOCKS
        self.knock_in, self.knock_limp, self.knock_back = z(dtype=f64) + math.inf, z(dtype=f64), z(dtype=f64)
        # And how near one who is down its player goes before he strikes (`pair_env.FALLEN_NEAR`).
        self.near_him = z(dtype=f64) + pe.FALLEN_NEAR[1]
        # Or whether its player walks away from him (`pair_env.LEAVES`).
        self.leaves = z(dtype=torch.bool)
        # Whether a blow's key waits until it stands where the blow reaches him, for how long it has been on its way there, and for how
        # many actions it has stood there (`PairPractice.goes_there_first`).
        self.holds, self.aims, self.settled = z(dtype=torch.bool), z(dtype=f64), z(dtype=torch.long)
        # Which way each one's player holds a step's key, for how many actions, whether that walks it on by now, and where it stood
        # an action ago (`PairPractice.walks_on`).
        self.held, self.held_for, self.walks_on, self.stood_at = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.bool), z()
        # Whether the other lay on the floor as each one's kick began (`pair_env.Kick.over_him`).
        self.k_over = z(dtype=torch.bool)
        # The same of a punch, how far from his jaw its fist was then, and how much nearer it has come (`pair_env.FIST_TOWARD_SHARE`).
        self.p_over, self.p_off, self.p_come = z(dtype=torch.bool), z() + 1.0, z()
        # How long ago each one's last kick's key came, and a kick landed on it.
        self.since_kick, self.since_kicked = (torch.full((W, 2), math.inf, dtype=f64, device=dev) for _ in range(2))
        self.punch_key, self.walk_key = z(dtype=torch.long), z(dtype=torch.long)
        self.last = z(fe.ACT)
        self.hips_before, self.turns_before, self.jaw_began = z(2), z(J), z(2)
        # Where each saw the other's body an action ago, and from its hips as the try began
        # (`PairPractice.observe`).
        self.others_before, self.others_began = z(len(fe.BODY_PARTS), 2), z(len(fe.BODY_PARTS), 2)
        # Each one's place along the way it faces (`pair_env.PLACES`).
        self.place, self.creep = z(), z()
        # The arms' muscles' units called up, each way (`PairPractice.tire`).
        self.called = z(len(pe.TIRES), 2)
        self.load = z(J)
        # Down on the floor, how long ago each stood up from it, and how long the try lasts
        # (`pair_env.RISES`).
        self.floored, self.up_for = z(dtype=torch.bool), torch.full((W, 2), math.inf, dtype=f64, device=dev)
        # Down, how long each has been on its feet without a break, bent over.
        self.on_feet = torch.zeros((W, 2), dtype=f64, device=dev)
        self.limit = torch.full((W,), fe.TRY_SECONDS, dtype=f64, device=dev)
        self.time = torch.zeros(W, dtype=f64, device=dev)
        self.obs = z(fe.OBS)
        # Where the sites were and what the muscles pulled after each step of the engine.
        self.seen_x = [wp.zeros((W, self.nsite), dtype=wp.vec3) for _ in range(2)]
        self.seen_force = [wp.zeros((W, self.nu), dtype=wp.float32) for _ in range(2)]
        self.t_seen_x = [wp.to_torch(x) for x in self.seen_x]
        self.t_seen_force = [wp.to_torch(x) for x in self.seen_force]
        self.seen_v = [wp.zeros_like(self.d.qvel) for _ in range(2)]
        self.t_seen_v = [wp.to_torch(x) for x in self.seen_v]
        # What the shoulder blades' muscles gave then.
        self.seen_gave = [wp.zeros_like(self.k_state["sh_gave"]) for _ in range(2)]
        self.t_seen_gave = [wp.to_torch(x) for x in self.seen_gave]
        self.t_xipos = wp.to_torch(self.d.xipos)

    def _kernels(self, sub: int) -> None:
        m, d, s, h = self.m, self.d, self.k_state, self.h
        step2 = self.row_solver.step2 if self.by_rows else mjw.step2
        wp.launch(_pre_step, dim=self.W, inputs=[
            sub, h, int(self.turns_trunk), 2 if self.shoulder_rule is not None else 0, self.nbody,
            self.k_servo, self.k_speed, self.k_seat, self.k_jid, self.k_vadr, self.k_tendon, self.k_crossed,
            self.k_crossed_at, self.k_filtered_at, self.k_fastest,
            self.k_speed_on,
            self.k_switching, self.k_seat_most, self.k_seat_pickup, self.k_head_body, self.k_hand_body, self.k_chest,
            s["push_body"],
            d.qvel, d.actuator_force, d.xipos, d.ctrl, d.xfrc_applied, m.jnt_actfrcrange,
            self.ten_frcrange, d.qpos, d.act, m.actuator_gainprm, m.actuator_biasprm,
            s["aims"], s["seat_aims"], s["delay"], s["seats"], s["seat_speeds"], s["seat_wanted"], s["up"], s["down"],
            s["act"], s["act_new"], s["push_on"], s["push_hand"], s["push_at"], s["push_way"], s["push_momentum"],
            s["push_done"], s["shove"], int(self.has_toes), self.k_toes, s["toes_asked"],
            self.k_answer_at, self.k_qadr, s["a_k"], s["a_d"], s["a_t"], s["a_asked"], s["a_given"], s["a_now"]])
        if self.shoulder_rule is not None:
            wp.launch(_push_shoulders, dim=(self.W, 2), inputs=[
                sub, h, self.k_shoulder_rule, self.k_seat, self.k_seat_q, self.k_seat_v, d.qpos, d.qvel, d.ctrl, s["delay"],
                s["sh_asked"], s["sh_told"], s["sh_left"], s["sh_turned"], s["sh_turning"], s["sh_aim"], s["sh_on"],
                s["sh_gave"]])
        if len(self.answering):
            mjw.step1(m, d)
            hinges = (self.W, 2, len(self.answering))
            wp.launch(_answer, dim=hinges, inputs=[
                h, self.k_answer, self.k_rise, self.k_servo, self.k_qadr, self.k_vadr, self.k_filtered_at, d.qpos, d.qvel,
                d.act, d.ctrl, d.dof_frictionadr, m.actuator_biasprm, d.efc.D, d.efc.aref, d.efc.frictionloss,
                s["up"], s["down"], s["a_k"], s["a_d"], s["a_t"], s["a_given"], s["a_now"], s["a_pull"], s["a_within"]])
            step2(m, d)
            wp.launch(_answered, dim=hinges, inputs=[
                h, self.k_answer, self.k_servo, self.k_vadr, d.qacc, s["a_k"], s["a_d"], s["a_pull"], s["a_within"],
                s["a_asked"], s["a_given"], d.actuator_force])
        else:
            mjw.step1(m, d)
            step2(m, d)
        wp.launch(_post_step, dim=self.W, inputs=[
            sub, h, PAY_MODES[self.pay], self.hit_cost,
            self.k_facing, self.k_skull_a, self.k_skull_b, self.k_head_geom, self.k_knuckle,
            self.k_rootid, self.k_punch_weight, self.k_arm_weight, self.k_arm_body,
            self.k_back_geom, self.k_geom_body, self.k_hurt, s["p_at_body"], s["p_hit"], s["fist_hit"],
            self.k_guard_geom, self.k_guard_body, s["guarding"], s["p_outside"], s["p_clear"], s["p_blocked"], s["push_body"], s["arms_took"],
            self.k_fist_way, self.k_hand_root, self.k_fore_ends,
            d.site_xpos, d.geom_xpos, d.geom_xquat, m.geom_size, d.xipos, d.xpos, d.cvel, d.subtree_com, m.body_mass,
            m.body_inertia,
            s["skull_angle"], s["spins"], s["nspins"], s["p_on"], s["p_hand"], s["p_landed"], s["p_landed_sub"],
            s["p_landed_speed"], s["p_landed_after"], s["p_age"], s["p_id"], s["p_paid_on"], s["p_paid"],
            s["p_head_turn"], s["knuckles_then"], s["arm_then"], s["p_landed_weight"], s["p_straight"], s["blow_on"], s["blow_start"], s["blow_punch"], s["blow_after"], s["blow_straight"],
            s["push_on"], s["push_hand"], s["push_at"], s["push_way"], s["push_momentum"], s["push_done"],
            s["owed"], s["knocked_out"], s["crowded"], s["turned"]])
        if self.kicks:
            c = d.contact
            wp.launch(_kick_contacts, dim=d.naconmax, inputs=[
                d.nacon, c.geom, c.worldid, c.frame, c.pos, c.dim, c.efc_address, d.efc.force, self.H, self.k_leg_of,
                self.k_kicks, self.k_whose, self.k_struck, self.k_facing, self.k_head_geom, s["k_force"], s["k_touch"], s["k_head"],
                self.k_hurt, h, self.k_geom_body, self.k_rootid, m.body_isdofancestor, d.cdof, d.cvel, d.subtree_com, d.qvel,
                s["k_driven"], s["k_foul"]])
            wp.launch(_kick_step, dim=(self.W, 2), inputs=[
                sub, h, pe.KICK_SPAN, self.k_foot_ends, d.site_xpos, s["k_on"], s["k_force"], s["k_touch"], s["k_landed"],
                s["k_landed_sub"], s["k_speed"], s["k_up"], s["k_steps"], s["k_push"], s["foot_then"], s["foot_speed"],
                self.k_leg_geom, self.k_leg_bits, self.contype, self.conaffinity, s["k_meets"], self.k_trunk, self.k_thighs,
                self.k_half, d.geom_xpos, d.geom_xquat, m.geom_size, self.k_guard_geom, s["guarding"], self.k_guard_bits,
                s["k_arms"], s["k_subs"], s["k_driven"], s["k_sum"], s["k_past"], s["k_most"],
                s["k_foul"], s["k_fouled"], s["k_head"], s["k_headed"],
                s["k_since"], s["nspins"], s["blow_on"], s["blow_start"], s["blow_punch"], s["blow_after"], s["blow_straight"],
                s["crowded"]])
        if self.shoulder_rule is not None:
            wp.launch(_read_shoulders, dim=(self.W, 2, 2), inputs=[
                self.k_seat_q, self.k_seat_v, d.qpos, d.qvel, s["seats"], s["seat_speeds"]])
        if sub % 4 == 3:
            wp.copy(self.seen_x[sub // 4], d.site_xpos)
            wp.copy(self.seen_force[sub // 4], d.actuator_force)
            wp.copy(self.seen_v[sub // 4], d.qvel)
            wp.copy(self.seen_gave[sub // 4], s["sh_gave"])
        if sub == fe.STEPS_PER_ACTION - 1 and self.rises:
            wp.launch(_trunks_clear, dim=self.W, inputs=[
                self.k_trunk, self.k_half, d.geom_xpos, d.geom_xquat, m.geom_size, s["trunks_apart"]])

    def _capture(self) -> None:
        """An action's eight physics steps as one CUDA graph."""
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.wp_stream):
            # Compiled and loaded before the capture: an action of worlds just begun (`reset`
            # begins them all again).
            self._begin(torch.ones(self.W, dtype=torch.bool, device=self.dev))
            for sub in range(fe.STEPS_PER_ACTION):
                self._kernels(sub)
            with wp.ScopedCapture(stream=self.wp_stream) as capture:
                for sub in range(fe.STEPS_PER_ACTION):
                    self._kernels(sub)
        self.graph = capture.graph

    # -- reading every world at once -----------------------------------------------
    def _own_x(self, X: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
        shape = (1, 2) + (1,) * (sites.dim() - 1)
        return X[:, sites, 0] * self.facing.view(shape) / self.H

    def _turns(self, X: torch.Tensor) -> torch.Tensor:
        facing = self.facing.view(1, 2, 1)
        a, b = X[:, self.bone_a[..., 0]], X[:, self.bone_a[..., 1]]
        angle_a = torch.atan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * facing)
        a, b = X[:, self.bone_b[..., 0]], X[:, self.bone_b[..., 1]]
        angle_b = torch.atan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * facing)
        return _wrap_t(angle_b - angle_a - self.rest_own)

    def _guard_off(self, X: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
        a, b = X[:, self.arm_a], X[:, self.arm_b]  # (W, fighter, arm, part, xyz)
        along_x = (b[..., 0] - a[..., 0]) * self.facing.view(1, 2, 1, 1) * self.arm_share
        along_z = (b[..., 2] - a[..., 2]) * self.arm_share
        off = torch.cumsum(turns[:, :, self.arm_j], dim=-1)
        c, s = torch.cos(-off), torch.sin(-off)
        held_x, held_z = along_x * c - along_z * s, along_x * s + along_z * c
        return torch.hypot(along_x.sum(-1) - held_x.sum(-1), along_z.sum(-1) - held_z.sum(-1))

    def _seat_aims(self, actions: torch.Tensor) -> torch.Tensor:
        hip = actions[..., 18].clamp(-1.0, 1.0)
        chest = actions[..., 19].clamp(-1.0, 1.0)[..., None]
        stance = self.stance_hip_turn
        hip_turn = torch.where(hip >= 0.0, stance + hip * (fe.HIP_TURNS[1] - stance), stance + hip * (stance - fe.HIP_TURNS[0]))
        slide = torch.where(chest >= 0.0, self.chest_turned_in * chest, self.chest_turned_out * (-chest))
        if self.shoulder_rule is not None:
            slide = torch.zeros_like(slide)  # (told their muscles: `_shoulder_aims`)
        return torch.stack([slide[..., 0], slide[..., 1], hip_turn - stance, -(hip_turn - stance)], dim=-1) * self.H

    def _shoulder_aims(self, actions: torch.Tensor) -> torch.Tensor:
        """`Shoulders.aims` of every fighter."""
        chest = actions[..., 19].clamp(-1.0, 1.0)[..., None]
        turned = torch.where(chest >= 0.0, self.shoulder_chest[0], self.shoulder_chest[1]) * chest.abs()
        asked = actions[..., BLADES].clamp(-1.0, 1.0)
        blades = turned[..., 1:] + asked * torch.where(asked >= 0.0, self.shoulder_go[1], self.shoulder_go[0])
        return torch.cat([turned[..., :1], blades], dim=-1)

    def _looks(self) -> torch.Tensor:
        """`PairPractice.looks` of every fighter."""
        strikes = self.s["p_on"].bool() | self.s["k_on"].bool() | (self.punch_key != pe.NO_KEY) & ~(self.holds & (self.punch_key == pe.KICK_KEY))
        return self.floored | strikes | (self.block_left > 1e-6)

    def _observe(self, X, hips_x, hips_z, jaw_x, jaw_z, others, others_before, looks) -> torch.Tensor:
        """`Fighter.observation` of every fighter against `hips_before` and `turns_before`, the
        other's jaw at `jaw_x`, `jaw_z` and its body at `others` (`_others`), an action ago at
        `others_before`, for those that look at him (`looks`), and nobody there for the rest."""
        H = self.H
        jaw_x = torch.where(looks, jaw_x, hips_x + self.nobody[fe.JAW_PART, 0])
        jaw_z = torch.where(looks, jaw_z, self.nobody[fe.JAW_PART, 1])
        nobody = self.nobody + torch.stack([hips_x, torch.zeros_like(hips_x)], dim=-1)[:, :, None]
        others = torch.where(looks[..., None, None], others, nobody)
        others_before = torch.where(looks[..., None, None], others_before, nobody)
        turns = self._turns(X)
        o = torch.zeros((self.W, 2, fe.OBS), device=self.dev)
        o[..., fe.HIPS] = hips_z
        o[..., fe.SPEED] = (hips_x - self.hips_before[..., 0]) / A
        o[..., fe.SPEED + 1] = (hips_z - self.hips_before[..., 1]) / A
        high_x, high_z = self._own_x(X, self.pelvis_a), X[:, self.pelvis_a, 2] / H
        o[..., fe.LEANS] = torch.atan2(high_x - hips_x, high_z - hips_z)
        low_x, low_z = self._own_x(X, self.thorax_a), X[:, self.thorax_a, 2] / H
        top_x, top_z = self._own_x(X, self.thorax_b), X[:, self.thorax_b, 2] / H
        o[..., fe.LEANS + 1] = torch.atan2(top_x - low_x, top_z - low_z)
        o[..., fe.TURNS:fe.TURNS + J] = turns
        o[..., fe.TURN_SPEEDS:fe.TURN_SPEEDS + J] = _wrap_t(turns - self.turns_before) / A * 0.1
        feet_x, feet_z = self._own_x(X, self.feet), X[:, self.feet, 2] / H
        fists_x, fists_z = self._own_x(X, self.fists), X[:, self.fists, 2] / H
        for side in range(2):
            at = fe.PLACES + 4 * side
            o[..., at] = feet_x[..., side] - hips_x
            o[..., at + 1] = feet_z[..., side] - hips_z
            o[..., at + 2] = fists_x[..., side] - hips_x
            o[..., at + 3] = fists_z[..., side] - hips_z
        if self.turns_trunk:
            seats, speeds = self.s["seats"], self.s["seat_speeds"]
            o[..., fe.TRUNK:fe.TRUNK + 6] = torch.stack([
                10.0 * (self.stance_hip_turn + seats[..., 2] / H), 10.0 * seats[..., 0] / H, 10.0 * seats[..., 1] / H,
                speeds[..., 2] / H, speeds[..., 0] / H, speeds[..., 1] / H], dim=-1)
        else:
            o[..., fe.TRUNK:fe.TRUNK + 6] = self.trunk_still
        told = torch.where(self.move == fe.KICKING, fe.KICK, torch.where(self.move == fe.BLOCKING, fe.BLOCK, fe.MOVE + self.move))
        o.scatter_(2, told[..., None], 1.0)
        o[..., fe.AT_BODY] = (((self.move == fe.JAB) | (self.move == fe.CROSS)) & self.s["p_at_body"].bool()).float()
        o[..., fe.AGE] = (self.age.clamp(max=fe.MOVE_AGE_MOST) / fe.MOVE_AGE_MOST).float()
        o[..., fe.OTHER] = 1.0
        o[..., fe.OTHER + 1] = jaw_x - hips_x
        o[..., fe.OTHER + 2] = jaw_z - hips_z
        o[..., fe.LAST:fe.BODY] = self.last[..., :fe.SEEN_ACT]
        away = others - torch.stack([hips_x, hips_z], dim=-1)[:, :, None]
        o[..., fe.BODY:fe.PLACE] = torch.cat([away, (others - others_before) / A], dim=-1).flatten(2)
        if self.places:
            o[..., fe.PLACE] = self.place - self._stands_at(X)
        if self.rises:
            lately = 0.5 * (1.0 - self.up_for / pe.STEADY_SECONDS).clamp(min=0.0).float()
            o[..., pe.DOWN_SEEN] = self.floored.float()
            o[..., pe.OTHER_DOWN_SEEN] = self.floored.flip(1).float() + torch.where(self.floored, 0.0, lately)
        return o, turns

    def _rise_share(self, X, hips_z) -> torch.Tensor:
        """`PairPractice.rise_share` of every fighter."""
        neck = X[:, self.thorax_b, 2] / self.H
        return (pe.RISE_HIPS * (hips_z / self.stance_hips).clamp(0.0, 1.0)
                + (1.0 - pe.RISE_HIPS) * (neck / self.stance_neck).clamp(0.0, 1.0))

    def _jaws(self, X):
        """Where each fighter sees the other's jaw, in its own frame (body heights)."""
        other = self.jaw_site.flip(0)
        return X[:, other, 0] * self.facing / self.H, X[:, other, 2] / self.H

    def _fist_off(self, X, hand, at_body) -> torch.Tensor:
        """`PairPractice.fist_off` of every fighter's `hand`."""
        jaw_x, jaw_z = self._jaws(X)
        belly = self._others(X)[:, :, fe.BELLY_PART]
        jaw_x, jaw_z = torch.where(at_body, belly[..., 0], jaw_x), torch.where(at_body, belly[..., 1], jaw_z)
        x = self._own_x(X, self.fists).gather(2, hand[..., None])[..., 0] - jaw_x
        z = (X[:, self.fists, 2] / self.H).gather(2, hand[..., None])[..., 0] - jaw_z
        return torch.sqrt(x * x + z * z)

    def _stands_at(self, X) -> torch.Tensor:
        """`PairPractice.stands_at` of every fighter."""
        return (self._own_x(X, self.pelvis_b) + self._own_x(X, self.feet).sum(-1)) / 3.0

    def _walks_on(self, X) -> None:
        """`PairPractice.walks_on` of every fighter."""
        at, was = self._stands_at(X), self.walks_on
        held = (self.held != 0) & (self.held_for >= pe.TAP_ACTIONS)
        self.held_for = torch.where(self.held != 0, self.held_for + 1, 0)
        self.walks_on = held & ~self.floored & (self.block_left <= A + 1e-6)
        stops = was & ~self.walks_on & ~self.floored
        ahead = torch.where(self.walks_on, self.held * pe.PLACE_MOST, torch.where(self.walk_forward, pe.STOPS_IN, -pe.STOPS_IN))
        kicks = self.walks_on & (self.punch_key == pe.KICK_KEY)
        on = self.walks_on & ~kicks & ~self._kick_goes_out()
        self.place = torch.where(on | stops, at + ahead, torch.where(kicks, at, self.place))
        self.walk_left = torch.where(self.walks_on, pe.PLACE_WALK_SECONDS + A, torch.where(stops, 0.0, self.walk_left))
        self.walk_forward = torch.where(self.walks_on, self.held > 0, self.walk_forward)

    def _keep_place(self, X) -> None:
        """`PairPractice.keep_place` of every fighter, by the step's key that came last."""
        at = self._stands_at(X)
        # (A step's key waits for a kick going out.)
        now = ~self._kick_goes_out()
        stepped_in, stepped_out = now & (self.walk_key == pe.IN_KEY), now & (self.walk_key == pe.OUT_KEY)
        room = (X[:, self.hips_site[1], 0] - X[:, self.hips_site[0], 0])[:, None] / self.H - pe.PLACE_ROOM
        most = torch.where((room > pe.PLACE_AT) & ~self.passing[:, None], room, math.inf)
        inward = torch.minimum(torch.maximum(self.place, at) + pe.STEP_IN_PLACE, at + most)
        outward = torch.minimum(self.place, at) - pe.STEP_PLACE
        place = torch.where(stepped_in, inward, torch.where(stepped_out, outward, self.place))
        place = torch.minimum(torch.maximum(place, at - pe.PLACE_MOST), at + pe.PLACE_MOST)
        self.place = torch.where(self.floored, at, place)

    def _goes_there_first(self, X) -> None:
        """`PairPractice.goes_there_first` of every fighter."""
        middle = self._to_his_middle(X)
        (far, near), (punch,) = pe.STRIKE_FROM
        off = torch.where((middle - far).abs() <= (middle - near).abs(), middle - far, middle - near)
        off = torch.where(self.punch_key == pe.KICK_KEY, off, middle - punch)
        low = (X[:, self.jaw_site, 2] / self.H < pe.LIES_UNDER) | (self.limp_left > 0.0)
        # (Who walks away from him strikes as he goes.)
        lies = (self.floored & low).flip(1) & ~self.floored & ~(self.walks_on & ~self.walk_forward)
        goes = (self.punch_key != pe.NO_KEY) & lies & (off.abs() <= pe.STRIKE_WALKS) & ~(self.aims > pe.STRIKE_WAITS - 1e-6)
        # (Told to step away he lets it be.)
        away = goes & (self.walk_key == pe.OUT_KEY)
        self.punch_key, goes = torch.where(away, pe.NO_KEY, self.punch_key), goes & ~away
        busy, there = goes & (self.s["p_on"].bool() | self.s["k_on"].bool()), off.abs() < pe.STRIKE_NEAR
        walks = goes & ~busy
        settled = torch.where(walks & there, self.settled + 1, torch.where(busy, self.settled, 0))
        now = walks & (settled > pe.STRIKE_SETTLES)
        walks = walks & ~now
        self.holds = busy | walks
        self.walks_on = self.walks_on & ~walks
        self.aims = torch.where(walks, self.aims + A, torch.where(busy, self.aims, 0.0))
        self.settled = torch.where(now, 0, settled)
        self.walk_key = torch.where(goes, pe.NO_KEY, self.walk_key)
        self.place = torch.where(walks, self._stands_at(X) + torch.where(there, 0.0, off.clamp(-pe.STEP_PLACE, pe.STEP_IN_PLACE)).to(self.place.dtype), self.place)
        self.walk_left = torch.where(walks, torch.where(there, 0.0, pe.PLACE_WALK_SECONDS).double(), self.walk_left)
        self.walk_forward = torch.where(walks, off > 0.0, self.walk_forward)

    def _to_his_middle(self, X) -> torch.Tensor:
        """`PairPractice.to_his_middle` of every fighter."""
        middle = X[:, self.upright, 0].mean(-1).flip(1)
        return (middle - X[:, self.pelvis_b, 0]) * self.facing / self.H

    def _others(self, X) -> torch.Tensor:
        """Where each fighter sees each part of the other's body, in its own frame (body heights):
        (world, fighter, part, forward and up), as `PairPractice.others`."""
        at = X[:, self.parts.flip(0)]
        return torch.stack([at[..., 0] * self.facing.view(1, 2, 1), at[..., 2]], dim=-1) / self.H

    def _seen(self, X, hips_x):
        """`PairPractice.sees` of every fighter: the other's jaw, forward and up, and each part of his body (`_others`)."""
        jaw_x, jaw_z = self._jaws(X)
        others = self._others(X)
        past = self.floored & (self._to_his_middle(X) < 0.0)
        jaw_x = torch.where(past, 2.0 * hips_x - jaw_x, jaw_x)
        turned = torch.stack([2.0 * hips_x[..., None] - others[..., 0], others[..., 1]], dim=-1)
        return jaw_x, jaw_z, torch.where(past[..., None, None], turned, others)

    def _eyes_off(self, X) -> torch.Tensor:
        """`Fighter.eyes_off` of every fighter, from the other's jaw as it is now."""
        jaw_x, jaw_z = self._own_x(X, self.skull_a), X[:, self.skull_a, 2] / self.H
        top_x, top_z = self._own_x(X, self.skull_b), X[:, self.skull_b, 2] / self.H
        (other_x, other_z), looks = self._jaws(X), self._looks()
        other_x = torch.where(looks, other_x, self._own_x(X, self.pelvis_b) + self.nobody[fe.JAW_PART, 0])
        other_z = torch.where(looks, other_z, self.nobody[fe.JAW_PART, 1])
        rise = torch.atan2(other_z - jaw_z, (other_x - jaw_x).clamp(min=0.05))
        off = torch.atan2(top_x - jaw_x, top_z - jaw_z) - fe.EYES_LEVEL + rise
        return (off.abs() - fe.EYES_ROOM).clamp(min=0.0)

    def _past_ends(self, X, kick) -> torch.Tensor:
        """`Fighter.past_ends` of every fighter, without the legs' of those that `kick`."""
        off = self._turns(X).index_select(-1, self.ends_at) - self.ends_middle
        past = (off.abs() - self.ends_room).clamp(min=0.0)
        return torch.where(kick[..., None] & ~self.no_legs, 0.0, past).sum(-1)

    def _foot_off(self, X) -> torch.Tensor:
        """`PairPractice.foot_off` of every fighter."""
        flat = X[..., ::2]  # (forward and up; a list of columns would come from the CPU, which a recorded graph cannot)
        hips, jaw = flat[:, self.upright[:, 0]].flip(1), flat[:, self.upright[:, 1]].flip(1)
        belly = hips + pe.BELLY_UP * (jaw - hips)
        up = (jaw - belly)[:, :, None]
        from_belly = flat[:, self.feet_ends] - belly[:, :, None]
        share = ((from_belly * up).sum(-1) / (up * up).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
        return (from_belly - share[..., None] * up).norm(dim=-1).amin(-1) / self.H

    def _leg_stands(self, mask: torch.Tensor) -> None:
        """`PairPractice.leg_meets` with nothing met, for the fighters of `mask` (world, fighter)."""
        if not self.kicks:
            return
        for name in ("k_meets", "k_arms"):
            meets = self.s[name]
            meets.copy_(torch.where(mask[..., None], 0, meets))
        for k in range(2):
            geoms, bits = self.leg_geoms[k], self.leg_bits[k]
            rows = mask[:, k, None]
            self.t_contype[:, geoms] = torch.where(rows, bits[0], self.t_contype[:, geoms])
            self.t_conaffinity[:, geoms] = torch.where(rows, bits[1], self.t_conaffinity[:, geoms])

    def _arms_guard(self, mask: torch.Tensor, guards: bool) -> None:
        """`PairPractice.arms_guard` for the fighters of `mask` (world, fighter)."""
        for k in range(2):
            geoms, rows = self.guard_geoms[k], mask[:, k, None]
            ct, ca = self.guard_bits[k] if guards else self.beside[k]
            self.t_contype[:, geoms] = torch.where(rows, ct, self.t_contype[:, geoms])
            self.t_conaffinity[:, geoms] = torch.where(rows, ca, self.t_conaffinity[:, geoms])
        self.guards = torch.where(mask, guards, self.guards)
        self.s["guarding"].copy_(self.guards.int())

    def _bodies_pass(self, passing: torch.Tensor) -> None:
        """`PairPractice.bodies_pass` in every world ((W,), bool)."""
        self.passing = passing
        for k in range(2):
            geoms, his = self.trunk_geoms[k], self.trunk_bit[1 - k]
            mine = self.t_conaffinity[:, geoms]
            self.t_conaffinity[:, geoms] = torch.where(passing[:, None], mine & ~his, mine | his)

    def _uniform(self, *shape, low=0.0, high=1.0) -> torch.Tensor:
        return low + (high - low) * torch.rand(shape, device=self.dev, generator=self.gen)

    # -- worlds begun again -------------------------------------------------------
    def _begin(self, again: torch.Tensor) -> None:
        """`PairPractice.reset` for the worlds of `again` (bool, (W,)), their sights in `self.obs`."""
        W, dev, s, H = self.W, self.dev, self.s, self.H
        r2 = again[:, None].expand(W, 2)

        def put(target, value, index=None):
            """`target` (or `target[index]`, the worlds along its first axis) set to `value` in the
            worlds begun again."""
            old = target if index is None else target[index]
            new = torch.where(again.view((W,) + (1,) * (old.dim() - 1)), value, old)
            if index is None:
                target.copy_(new)
            else:
                target[index] = new

        # Each body varied (`_vary_body`).
        nb = self.bodies.shape[1]
        if self.vary:
            scale = self._uniform(W, 2, nb, low=0.85, high=1.15)
            strength = self._uniform(W, 2, 1, low=0.85, high=1.15) * self._uniform(W, 2, J, low=0.9, high=1.1)
            tight = self._uniform(W, 2, 1, low=0.8, high=1.2)
            T = self._uniform(W, 2, 1, low=fe.MUSCLE_TIMES[0], high=fe.MUSCLE_TIMES[1])
            grip = self._uniform(W, 2, 1, low=fe.SOLE_GRIP[0], high=fe.SOLE_GRIP[1])
            load = self.extra * self._uniform(W, 2, 1, low=0.5, high=1.5) \
                + 3.0 * torch.randn((W, 2, J), device=dev, generator=self.gen)
            delay = torch.randint(0, 3, (W, 2), device=dev, generator=self.gen)
            shoulders = self._uniform(W, 2, 1, low=0.85, high=1.15) * self._uniform(W, 2, 3, low=0.9, high=1.1)
            if self.tired_arms < 1.0:
                left = self._uniform(W, 2, 2, low=self.tired_arms, high=1.0)
                strength = strength.clone()
                strength[:, :, self.tire_j] *= left[:, :, self.tire_arm]
                shoulders = torch.cat([shoulders[..., :1], shoulders[..., 1:] * left], dim=-1)
        else:
            shoulders = torch.ones((W, 2, 3), device=dev)
            scale = torch.ones((W, 2, nb), device=dev)
            strength, tight = torch.ones((W, 2, J), device=dev), torch.ones((W, 2, 1), device=dev)
            T = torch.full((W, 2, 1), fe.MUSCLE_TIME_DEFAULT, device=dev)
            grip = torch.full((W, 2, 1), self.base_grip, device=dev)
            load = self.extra.expand(W, 2, J).clone()
            delay = torch.zeros((W, 2), dtype=torch.long, device=dev)
        every = slice(None)
        for k in range(2):
            b = self.bodies[k]
            put(self.t_mass, self.base_mass[b] * scale[:, k], (every, b))
            put(self.t_inertia, self.base_inertia[b] * scale[:, k, :, None], (every, b))
            K, D = self.K0 * tight[:, k], self.D0 * tight[:, k]
            if len(self.answering):
                # Those that answer pull in the solver alone (`Fighter.tune`).
                put(s["a_k"], K[:, self.answers_j], (every, k))
                put(s["a_d"], D[:, self.answers_j], (every, k))
                put(s["a_t"], T[:, k, 0], (every, k))
                K, D = K * self.pulls_plain, D * self.pulls_plain
            servo, speed = self.servo[k], self.speed_act[k]
            put(self.t_gain, K - D / T[:, k], (every, servo, 0))
            put(self.t_bias, torch.zeros_like(K), (every, servo, 0))
            put(self.t_bias, -K, (every, servo, 1))
            put(self.t_bias, -D, (every, servo, 2))
            put(self.t_dyn, T[:, k].expand(W, J), (every, servo, 0))
            put(self.t_gain, D / T[:, k], (every, speed, 0))
            put(self.t_friction, grip[:, k].expand(W, self.soles.shape[1]), (every, self.soles[k], 0))
        put(self.up_whole, self.up0 * strength)
        put(self.down_whole, self.down0 * strength)
        put(self.left_whole, shoulders)
        put(self.load, load)
        put(s["delay"], delay.int())
        self._arms_guard(r2, False)
        self._leg_stands(r2)
        self._clock("begun again: bodies varied")
        # The worlds' data begun again, both fighters standing in their stances.
        keep = {name: wp.to_torch(getattr(self.d, name)).clone() for name in KEPT}
        mjw.reset_data(self.m, self.d, reset=wp.from_torch(again))
        self._clock("begun again: data reset")
        stance = self.turn_now.expand(W, 2, J)
        noise = None
        if self.vary:
            noise = 0.03 * torch.randn((W, 2, J), device=dev, generator=self.gen)
            stance = stance + noise
        for k in range(2):
            put(self.t_qpos, stance[:, k, self.single], (every, self.qadr[k]))
            for j, qadr, _vadr, share, now in self.long:
                turned = now.expand(W, -1)
                put(self.t_qpos, turned if noise is None else turned + noise[:, k, j, None] * share, (every, qadr[k]))
        gap = self.spacings[torch.randint(0, len(self.spacings), (W,), device=dev, generator=self.gen)]
        put(self.floored, torch.zeros_like(self.floored))
        if pe.LEAVES > 0.0:
            put(self.leaves, self._uniform(W, 2) < pe.LEAVES)
        put(self.up_for, torch.full_like(self.up_for, math.inf))
        put(self.on_feet, torch.zeros_like(self.on_feet))
        put(self.limit, torch.full_like(self.limit, fe.TRY_SECONDS))
        if self.lying is not None:
            # Some begin lying on the floor (`pair_env.START_DOWN`).
            lies = self._uniform(W, 2) < self.start_down
            if pe.ONE_DOWN:
                # (`pair_env.ONE_DOWN`.)
                first = self._uniform(W) < 0.5
                lies = torch.stack([first, ~first], dim=1)
            which = torch.randint(0, len(self.lying), (W, 2), device=dev, generator=self.gen)
            halfway = self._uniform(W, 2) < pe.START_HALFWAY
            ways = torch.where(halfway[..., None], self.halfway[which], self.lying[which])
            apart = self._uniform(W, low=pe.LYING_APART[0], high=pe.LYING_APART[1])
            if pe.HIT_THE_FALLEN:
                # (`pair_env.FALLEN_APART`.)
                gap = torch.where(lies.any(dim=1), self._uniform(W, low=pe.FALLEN_APART[0], high=pe.FALLEN_APART[1]), gap)
            gap = torch.where(lies.all(dim=1) | (lies & halfway).any(dim=1), apart, gap)
            if self.knocks > 0.0:
                # (`pair_env.KNOCKS`.)
                knocked, second = self._uniform(W) < self.knocks, self._uniform(W) < 0.5
                his = torch.stack([knocked & ~second, knocked & second], dim=1)
                by = self._uniform(W, 2, low=pe.KNOCK_BY[0], high=0.5 if pe.ONE_DOWN else pe.KNOCK_BY[1]).double()
                put(self.knock_in, torch.where(his, by, math.inf))
                put(self.knock_limp, self._uniform(W, 2, low=pe.KNOCK_LIMP, high=max(self.limp, pe.KNOCK_LIMP)).double())
                put(self.knock_back, self._uniform(W, 2, low=pe.KNOCK_BACK[0], high=pe.KNOCK_BACK[1]).double())
                lies = lies & ~knocked[:, None]
            put(self.floored, lies)
            put(self.near_him, self._uniform(W, 2, low=pe.FALLEN_NEAR[0], high=pe.FALLEN_NEAR[1]).double())
            put(self.limp_left, torch.where(lies & ~halfway, self._uniform(W, 2, low=0.0, high=self.limp), 0.0).double())
            put(self.limit, torch.where(lies.any(dim=1), pe.RISE_TRY_SECONDS, fe.TRY_SECONDS).double())
            for k in range(2):
                at = self.lying_at[k]
                put(self.t_qpos, torch.where(lies[:, k, None], ways[:, k], self.t_qpos[:, at]), (every, at))
        self._bodies_pass(torch.where(again, self.floored.any(dim=1), self.passing))
        put(self.t_qpos, (self.built_apart - gap) * H, (every, self.root_x1))
        for k in range(2):
            put(self.t_qfrc, self.load[:, k, self.single], (every, self.vadr[k]))
            for j, _qadr, vadr, _share, _now in self.long:
                put(self.t_qfrc, self.load[:, k, j, None].expand(W, vadr.shape[1]), (every, vadr[k]))
        self._clock("begun again: stances set")
        # What the next action reads of the worlds begun again before their first physics step
        # (`KEPT`, the sites, the bodies' centres and the muscles' pull), as `mj_forward` leaves them:
        # only the parts of the forward pass those need, the same kernels as `mjw.forward`'s, where
        # the whole pass for every world took 14 ms an action at 4,096 worlds. Each fighter stands
        # still, so its muscles' speeds are 0 (`mjw.forward` works them out from qvel = 0).
        mjw.kinematics(self.m, self.d)
        mjw.com_pos(self.m, self.d)
        if self.long:
            # How far each long muscle is turned, which its servo reads.
            mjw.tendon(self.m, self.d)
        mjw.transmission(self.m, self.d)
        self.t_actuator_velocity.masked_fill_(again[:, None], 0.0)
        mjw.fwd_actuation(self.m, self.d)
        self._clock("begun again: forward")
        for name, before in keep.items():
            now = wp.to_torch(getattr(self.d, name))
            now.copy_(torch.where(again.view((W,) + (1,) * (now.dim() - 1)), now, before))
        # The practice begun again.
        X = self.t_xpos
        put(self.time, torch.zeros_like(self.time))
        for name in ("knocked_out", "nspins"):
            put(s[name], torch.zeros(W, dtype=torch.int32, device=dev))
        put(self.arms_left, torch.ones_like(self.arms_left))
        put(self.block_left, torch.zeros_like(self.block_left))
        for name in ("blow_on", "push_on", "p_on", "owed", "seats", "seat_speeds", "seat_wanted", "push_done",
                     "k_on", "k_force", "k_touch", "k_head", "foot_speed", "arms_took", "p_clear"):
            put(s[name], torch.zeros_like(s[name]))
        put(s["foot_then"], X[:, wp.to_torch(self.k_foot_ends).long()])
        for name in ("since_kick", "since_kicked", "belly_since", "rock_since"):
            put(getattr(self, name), torch.full_like(getattr(self, name), math.inf))
        for name in ("belly_joules", "rock_depth"):
            put(getattr(self, name), torch.zeros_like(getattr(self, name)))
        if self.hurts > 0.0:
            put(self.hurting, torch.rand(W, device=dev, generator=self.gen) < self.hurts)
        put(s["act_new"], torch.ones_like(s["act_new"]))
        if self.shoulder_rule is not None:
            # `Shoulders.begin`, where the world begun has them (a fighter lying, slid).
            slid = self.t_qpos[:, self.shoulder_q]
            of = self.shoulder_rule
            turned = (0.5 * (slid[..., 0] - slid[..., 1])).clamp(float(of.low[0]), float(of.high[0]))
            aim = torch.stack([turned, slid[..., 0] - turned, slid[..., 1] + turned], dim=-1)
            put(s["sh_turned"], turned)
            for name in ("sh_aim", "sh_told"):
                put(s[name], aim)
            for name in ("sh_turning", "sh_on", "sh_gave"):
                put(s[name], torch.zeros_like(s[name]))
            put(s["seats"], torch.cat([slid, torch.zeros_like(slid)], dim=-1))
        a, b = X[:, self.skull_a], X[:, self.skull_b]
        put(s["skull_angle"], torch.atan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * self.facing))
        put(s["knuckles_then"], X[:, self.knuckles])
        put(s["arm_then"], self.t_xipos[:, self.arm_body])
        put(self.player, self.players[torch.randint(0, len(self.players), (W, 2), device=dev, generator=self.gen)])
        put(self.move, torch.full((W, 2), fe.STAND, dtype=torch.long, device=dev))
        for name in ("walk_left", "age", "last", "p_age", "p_landed_after"):
            put(getattr(self, name), torch.zeros_like(getattr(self, name)))
        put(self.walk_forward, torch.ones_like(self.walk_forward))
        for name in ("first", "punch_key", "walk_key", "holds", "aims", "settled", "held", "held_for", "walks_on"):
            put(getattr(self, name), torch.zeros_like(getattr(self, name)))
        # The try's first shove (`pair_env.PUSHES`), drawn only with them, so that the practice
        # without them draws as before.
        if self.pushes and self.vary:
            put(self.shove_in, self._uniform(W, 2, low=pe.SHOVE_EVERY[0], high=pe.SHOVE_EVERY[1]).double())
            put(self.shove_left, torch.zeros_like(self.shove_left))
            put(s["shove"], torch.zeros_like(s["shove"]))
        # What each sees as it begins (`observe(k, None)`: itself still), then its readings.
        hips_x, hips_z = self._own_x(X, self.pelvis_b), X[:, self.pelvis_b, 2] / H
        turns = self._turns(X)
        put(self.hips_before, torch.stack([hips_x, hips_z], dim=-1))
        put(self.turns_before, turns)
        jaw_x, jaw_z = self._jaws(X)
        put(self.jaw_began, torch.stack([jaw_x - hips_x, jaw_z - hips_z], dim=-1))
        others = self._others(X)
        put(self.others_before, others)
        put(self.others_began, others - torch.stack([hips_x, hips_z], dim=-1)[:, :, None])
        put(self.place, self._stands_at(X))
        put(self.stood_at, self._stands_at(X))
        put(self.called, torch.zeros_like(self.called))
        if self.punch_creep > 0.0:
            put(self.creep, self._uniform(W, 2, low=0.0, high=self.punch_creep))
        # (The other's body seen still: those begun again are all that is read of this.)
        o, _ = self._observe(X, hips_x, hips_z, jaw_x, jaw_z, others, others, self._looks())
        put(self.obs, o)

    def _handed(self, outputs, caller):
        """`outputs`, made on the copies' stream, handed to the caller's."""
        caller.wait_stream(self.stream)
        for t in outputs:
            t.record_stream(caller)
        return outputs

    def reset(self) -> torch.Tensor:
        """Every world begun again."""
        caller = torch.cuda.current_stream(self.dev)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.wp_stream):
            kept = {name: getattr(self, name) for name in STATE}
            self._begin(torch.ones(self.W, dtype=torch.bool, device=self.dev))
            self._keep_places(kept)
            out = self.obs.reshape(self.n, fe.OBS).clone()
        return self._handed((out,), caller)[0]

    def worlds_own(self) -> list[torch.Tensor]:
        """Every tensor that holds something of each world, between two actions: its bodies and how they vary, how they lie and move, and all
        that its practice remembers. What is written over them makes a world what another is, or was (`drill.py`)."""
        if self._worlds_own is None:
            self._worlds_own = [wp.to_torch(value) for holder in (self.d, self.m, self.row_solver) for value in vars(holder).values()
                                if isinstance(value, wp.array) and value.shape[0] == self.W] + list(self.s.values())
        # (What the practice remembers anew each time: an action played by itself, not as a graph, leaves other tensors in its place.
        # And each once, however many names it has.)
        own = self._worlds_own + [value for value in vars(self).values() if isinstance(value, torch.Tensor)]
        return list({value.data_ptr(): value for value in own if value.dim() and value.shape[0] == self.W}.values())

    def _keep_places(self, kept: dict[str, torch.Tensor]) -> None:
        """What was set anew among `STATE` copied back into the tensors `kept` from before, which a recorded
        action's graph reads. (Left where a reset between two actions put it, `guards` was never read again: told that a
        fighter blocked already, his arms stopped nothing in the second of two checks; 2027-01-01.)"""
        for name, tensor in kept.items():
            now = getattr(self, name)
            if now is not tensor:
                tensor.copy_(now)
                setattr(self, name, tensor)

    # -- an action for every world ------------------------------------------------------
    def step(self, actions: torch.Tensor, forced_keys=None):
        """One action for every fighter ((2W, `ACT`)); gives (what each sees next, its pay, whether
        it fell, whether its try ran out, what it saw as its try ended, its info rows), torch
        tensors on the GPU. `forced_keys` (whether a key comes, its pick; each (W, 2 steps of the
        engine, 2 fighters)) takes the place of the GPU's own draws (`test_pair_gpu.py`)."""
        caller = torch.cuda.current_stream(self.dev)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.wp_stream):
            actions = torch.as_tensor(actions, device=self.dev).float()
            graphed = self.whole and self.use_graph and forced_keys is None and not self.profile
            if graphed and self.action_graph is not None:
                self.actions_in.copy_(actions.reshape(self.actions_in.shape))
                self.action_graph.replay()
                # Copies: the graph's own outputs are written again at the next replay.
                out = tuple(t.clone() for t in self.action_out)
            else:
                out = self._step(actions, forced_keys)
                if graphed:
                    # After a plain action, so that everything the action uses is made and loaded.
                    self._capture_action()
        return self._handed(out, caller)

    def _capture_action(self) -> None:
        """A whole action, `_step` of the actions in `actions_in`, as one CUDA graph: torch's
        operations and Warp's kernels together, Warp told that torch captures (`external`), so
        that the per-action rules' many small launches go at once. Nothing runs while it is
        captured; `step` replays it."""
        self.actions_in = torch.zeros((self.n, fe.ACT), device=self.dev)
        kept = {name: getattr(self, name) for name in STATE}
        graph = torch.cuda.CUDAGraph()
        # The keys, the bodies varied and the stances drawn afresh at each replay.
        graph.register_generator_state(self.gen)
        with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
            wp.capture_begin(stream=self.wp_stream, external=True, capture_mode=wp.CaptureMode.THREAD_LOCAL)
            try:
                out = self._step(self.actions_in, None, whole=True)
            finally:
                # Holds what Warp allocated in the capture for as long as the graph is replayed.
                self._wp_action = wp.capture_end(stream=self.wp_stream)
            # What the action set anew, copied back where its next replay reads it.
            self._keep_places(kept)
        self.action_graph, self.action_out = graph, out

    def _step(self, actions: torch.Tensor, forced_keys, whole: bool = False):
        W, H, s = self.W, self.H, self.s
        self._clock()
        actions = actions.reshape(W, 2, -1)
        if self.knocks > 0.0:
            # One is knocked out (`pair_env.KNOCKS`).
            self.knock_in = self.knock_in - A
            out = self.knock_in <= 0.0
            self.limp_left = torch.where(out, self.knock_limp, self.limp_left)
            thrown = torch.where(out & ~self.floored, self.knock_back * self.facing, 0.0)
            self.t_qvel.index_add_(1, self.root_speeds, -thrown.to(self.t_qvel.dtype))
            self.knock_in = torch.where(out, math.inf, self.knock_in)
        along = (actions[..., :J].clamp(-1.0, 1.0) + 1.0) / 2.0
        aims = self.ranges[:, 0] + along * (self.ranges[:, 1] - self.ranges[:, 0])
        # Hurt, each is turned further than it asks, by muscles of less strength (`PairPractice.hurt_now`).
        folded, tone, trunk = self._hurt_now()
        bent = (aims + folded[..., None] * self.folds).clamp(self.ranges[:, 0], self.ranges[:, 1])
        s["aims"].copy_(torch.where(folded[..., None] > 0.0, bent, aims))
        s["up"].copy_(self.up_whole * tone)
        s["down"].copy_(self.down_whole * tone)
        arms = tone[..., self.arm_first]
        s["sh_left"].copy_(self.left_whole * torch.cat([trunk[..., None], arms], dim=-1))
        s["turned"].zero_()
        self.is_hurt = tone.amin(-1) < 0.95
        toes = actions[..., TOES]
        s["toes_asked"].copy_(torch.stack([-toes, toes], dim=-1).clamp(0.0, 1.0).flatten(2))
        if self.turns_trunk:
            s["seat_aims"].copy_(self._seat_aims(actions))
        if self.shoulder_rule is not None:
            s["sh_asked"].copy_(self._shoulder_aims(actions))
        X = self.t_xpos
        hips_x_before = self._own_x(X, self.pelvis_b)
        body_x_before = self._body_x()
        punch = s["p_on"].bool()
        hand = torch.where(punch, s["p_hand"].long(), -1)
        hand_row = torch.where(punch, s["p_hand"].long(), 0)
        kick = s["k_on"].bool()
        s["p_landed_sub"].fill_(-1)
        s["k_landed_sub"].fill_(-1)
        s["k_since"].copy_(self.k_age.float())
        self._clock("aims set")
        if self.use_graph and not whole:
            wp.capture_launch(self.graph)
        else:
            # Step by step, so that a check can look between the physics steps; or recorded into
            # the whole action's graph (`whole`).
            for sub in range(fe.STEPS_PER_ACTION):
                self._kernels(sub)
        self._clock("physics steps and their rules")
        # The two steps of the engine (`_engine_step`): effort, guard, arms straightened unasked,
        # and the players' keys.
        effort, guard, unasked, tiring = (torch.zeros((W, 2), device=self.dev) for _ in range(4))
        # The landings of this action, timed by the punch's own clock.
        self.p_landed_after = torch.where(s["p_landed_sub"] >= 0, self.p_age, self.p_landed_after)
        free = punch & (self.p_age < fe.PUNCH_EFFORT_FREE)
        places = self.effort_places[hand_row]
        # Each arm whose work, its shoulder blade's with it, is a punch's or a kick's.
        arms_free = free[..., None] & (hand[..., None] == self.both_arms)
        if self.kicks:
            landed = s["k_landed_sub"] >= 0
            self.k_landed_after = torch.where(landed, self.k_age, self.k_landed_after)
            touches = kick & ((s["k_landed"] > 0) | (s["k_most"][..., 2:].sum(-1) > pe.KICK_TOUCHES)) & ~self.k_touched
            self.k_touched_after = torch.where(touches, self.k_age, self.k_touched_after)
            self.k_touched = self.k_touched | touches
            self.since_kicked = torch.where(landed.flip(1), 0.0, self.since_kicked)
            goes = kick & (self.k_age < pe.KICK_EFFORT_FREE)
            free, arms_free = free | goes, arms_free | goes[..., None]
            places = torch.where(kick[..., None], self.kick_places, places)
        for at in range(2):
            Xs, force = self.t_seen_x[at], self.t_seen_force[at]
            torque = force[:, self.servo] + force[:, self.speed_act]
            share = (torque.abs() / self.max_torque).clamp(0.0, 1.0)
            worked = self.max_torque * share * share
            effort = effort + torch.where(free, (worked * places).sum(-1), worked.sum(-1)) / self.total_strength
            if self.shoulder_rule is not None:
                # `Fighter.blades_effort`, those of the arms whose effort is free left out.
                share = (self.t_seen_gave[at].abs() / self.blade_most).clamp(0.0, 1.0)
                worked = fe.BLADE_LEVER * self.blade_most * share * share
                worked = torch.where(arms_free, 0.0, worked)
                effort = effort + worked.sum(-1) / self.total_strength
            tiring = tiring + self._tire(torque, self.t_seen_v[at], punch & (self.p_age < pe.PUNCH_TIRES_FREE), hand_row)
            turns = self._turns(Xs)
            off = (self._guard_off(Xs, turns) - self.room).clamp(min=0.0)
            held = ~kick & (self.move != fe.BLOCKING)
            guard = guard + torch.where((hand != 0) & held, off[..., 0], 0.0) + torch.where((hand != 1) & held, off[..., 1], 0.0)
            knuckles = Xs[:, self.knuckles]
            straight = (knuckles - Xs[:, self.shoulders]).norm(dim=-1) / self.arm_length
            past = ((straight - fe.UNASKED_REACH) / (1.0 - fe.UNASKED_REACH)).clamp(0.0, 1.0)
            for side in range(2):
                is_hand = hand == side
                st = straight[..., side]
                thrown = is_hand & ~self.p_thrown & (st > fe.PUNCH_THROWN)
                bent = is_hand & self.p_thrown & (st < fe.PUNCH_BENT_BACK)
                self.p_thrown |= thrown
                self.p_bent_back |= bent
                adds = torch.where(is_hand, self.p_bent_back, ~kick)
                unasked = unasked + torch.where(adds, past[..., side], 0.0)
            apart = (Xs[:, self.hips_site[1], 0] - Xs[:, self.hips_site[0], 0]) / H
            if forced_keys is None:
                hit = torch.rand((W, 2), device=self.dev, generator=self.gen) * self.key_every[self.player] < 1.0
                pick = torch.randint(0, 10, (W, 2), device=self.dev, generator=self.gen)
            else:
                hit, pick = forced_keys[0][:, at].to(self.dev), forced_keys[1][:, at].to(self.dev).long()
            pressing, mashing, far = self.player == pe.PRESSING, self.player == pe.MASHING, apart[:, None] > pe.IN_REACH
            row = torch.where(pressing & far, 2, torch.where(mashing & far, 7, self.key_row[self.player]))
            if self.kicks:
                kicker = self.player == pe.KICKER
                row = torch.where(kicker & (apart[:, None] > pe.KICK_FAR), 9, row)
                row = torch.where(kicker & (apart[:, None] < pe.KICK_NEAR), 10, row)
                mashing = mashing | kicker
            blocker = self.player == pe.BLOCKER
            row, mashing = torch.where(blocker & far, 12, row), mashing | blocker
            if self.rises:
                fallen = self.floored.flip(1)
                off = torch.zeros_like(fallen)
                if pe.HIT_THE_FALLEN:
                    off = self._to_his_middle(Xs) > self.near_him
                over_him = torch.where(self.leaves, 14, torch.where(off, 13, 5))
                row = torch.where(fallen & (pressing | mashing), over_him, row)
            key = torch.where(hit & (self.player != pe.IDLE), self.key_table[row, pick], pe.NO_KEY)
            # A step's key goes down, which is a step's too, or comes up.
            holds = key >= pe.HOLD_IN
            held = (key == pe.HOLD_IN).long() - (key == pe.HOLD_OUT).long()
            new = holds & (held != self.held)
            self.held_for = torch.where(new, 0, self.held_for)
            self.held = torch.where(holds, held, self.held)
            key = torch.where(holds, torch.where(new & (held > 0), pe.IN_KEY, torch.where(new & (held < 0), pe.OUT_KEY, pe.NO_KEY)), key)
            punched = (key == pe.JAB_KEY) | (key == pe.CROSS_KEY) | (key == pe.BODY_KEY) | (key == pe.KICK_KEY)
            # (A mashing player's next punch, or step, not before the last is over.)
            stepping = self.walk_left > (pe.PLACE_WALK_SECONDS - pe.WALK_SECONDS if self.places else 0.0)
            waits = torch.where(punched, punch | kick, stepping) & (key != pe.BLOCK_KEY)
            # (Nor any while he holds the block's.)
            key = torch.where(mashing & waits | (self.block_left > 0.0), pe.NO_KEY, key)
            punched = punched & (key != pe.NO_KEY)
            if self.rises:
                # (No key for a fighter that is down, and no punch at one.)
                spared = punched & (fallen & (not pe.HIT_THE_FALLEN) | self.holds | (self._to_his_middle(Xs) < 0.0))
                key = torch.where(self.floored | spared, pe.NO_KEY, key)
                punched = punched & ~(self.floored | spared)
            walked = (key == pe.IN_KEY) | (key == pe.OUT_KEY)
            self.punch_key = torch.where(punched, key, self.punch_key)
            self.walk_key = torch.where(walked, key, self.walk_key)
            # A block's, held: a step waiting is not taken any more.
            blocks = key == pe.BLOCK_KEY
            self.block_left = torch.where(blocks, self.block_held[pick], self.block_left)
            self.walk_key = torch.where(blocks, pe.NO_KEY, self.walk_key)
        self._clock("engine steps' tallies and keys")
        return self._after(actions, hips_x_before, punch, hand, hand_row, effort, guard, unasked,
                           body_x_before, tiring, kick)

    def _kicks_felt(self) -> torch.Tensor:
        """`pair_env.Kick.felt` of each fighter's kick."""
        most = self.s["k_most"]
        return most[..., 0] + (pe.KICK_THROUGH * most[..., 2:].sum(-1)).clamp(max=pe.KICK_THROUGH_MOST)

    def _blow_hurts(self) -> torch.Tensor:
        """`pair_env.blow_hurts` of each kick to each body."""
        return ((self.belly_joules - pe.BODY_FELT) / (pe.BODY_FULL - pe.BODY_FELT)).clamp(0.0, 1.0)

    def _hurt_now(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`PairPractice.hurt_now` of every fighter."""
        hurts, since = self._blow_hurts(), self.belly_since

        def of(course):
            begins, full, least, most, goes = course
            stays = least + (most - least) * hurts
            share = torch.where(since < full, (since - begins) / (full - begins), 1.0 - (since - full - stays) / goes)
            share = share.clamp(0.0, 1.0)
            return (hurts * share * share * (3.0 - 2.0 * share)).sum(-1).clamp(max=1.0)

        folded, gone = of(pe.FOLDED), of(pe.LEGS_GONE)
        since, depth = self.rock_since, self.rock_depth
        dazed = depth * pe.DAZED_SHARE
        back = depth + (dazed - depth) * (since - pe.ROCK_LAPSE) / pe.ROCK_RECOVERS
        fades = dazed * ((pe.ROCK_DAZED - since) / pe.DAZE_FADES).clamp(max=1.0)
        lost = torch.where(since < pe.ROCK_LAPSE, depth, torch.where(since < pe.ROCK_LAPSE + pe.ROCK_RECOVERS, back,
                                                                      torch.where(since < pe.ROCK_DAZED, fades, 0.0)))
        whole = torch.where(self.floored, 1.0, 1.0 - lost)
        whole = torch.where(self.limp_left > 0.0, 0.0, whole)
        tone = 1.0 - pe.LEGS_LOSE * gone[..., None] * self.legs_lose - pe.ARMS_LOSE * folded[..., None] * self.arms_lose
        # What its arms stopped has left them (`pair_env.ARM_FULL`).
        left = pe.ARM_LEAST + (1.0 - pe.ARM_LEAST) * self.arms_left
        tone = tone * torch.where(self.arm_of < 0, 1.0, left[..., self.arm_of.clamp(min=0)])
        return folded, (whole[..., None] * tone).clamp(min=pe.LEAST_TONE), whole.clamp(min=pe.LEAST_TONE)

    def _blows_fall(self) -> torch.Tensor:
        """`PairPractice.blows_fall` of every fighter."""
        body = (self.belly_since < pe.BODY_FALLS) & (self._blow_hurts() >= pe.BODY_FALLS_FROM)
        return body.any(-1) | (self.rock_since < pe.ROCK_FALLS)

    def _hurt_by_blows(self, kick) -> None:
        """`PairPractice._hurt_by_blows` for every world, `kick` the fighters that kick."""
        s, W = self.s, self.W
        self.belly_since, self.rock_since = self.belly_since + A, self.rock_since + A
        world = self.hurting[:, None]
        if self.kicks:
            touched = kick & self.k_touched & world
            new, goes_on = (touched & ~self.kick_hurts).flip(1), touched.flip(1)
            self.kick_hurts = self.kick_hurts | touched
            drove = self._kicks_felt().flip(1)
            since, joules = self.belly_since, self.belly_joules
            last = torch.where(new, drove, torch.where(goes_on, torch.maximum(joules[..., 0], drove), joules[..., 0]))
            # (One that had done nothing that hurts, and does now, begins here.)
            late = goes_on & (joules[..., 0] < pe.BODY_FELT) & (drove >= pe.BODY_FELT) & (since[..., 0] > pe.KICK_SPAN * self.h)
            self.belly_since = torch.stack([torch.where(new | late, 0.0, since[..., 0]), torch.where(new, since[..., 0], since[..., 1])], dim=-1)
            self.belly_joules = torch.stack([last, torch.where(new, joules[..., 0], joules[..., 1])], dim=-1)
        fist = world & (s["fist_hit"] > 0.0)
        since, joules = self.belly_since, self.belly_joules
        self.belly_since = torch.stack([torch.where(fist, 0.0, since[..., 0]), torch.where(fist, since[..., 0], since[..., 1])], dim=-1)
        self.belly_joules = torch.stack([torch.where(fist, s["fist_hit"].to(joules.dtype), joules[..., 0]), torch.where(fist, joules[..., 0], joules[..., 1])], dim=-1)
        s["fist_hit"].zero_()
        dazed = world & (s["turned"] >= pe.ROCK_EVEN_ODDS)
        self.rock_since = torch.where(dazed, 0.0, self.rock_since)
        self.rock_depth = torch.where(dazed, (pe.ROCK_DEPTH * s["turned"] / pe.KNOCKOUT_TURN).clamp(max=1.0), self.rock_depth)
        self.limp_left = (self.limp_left - A).clamp(min=0.0)
        # Each one's arms come back to their strength, and lose some to what they stopped.
        took = s["arms_took"].clone()
        if self.kicks:
            into = s["k_most"][..., 2:]
            took = took + torch.where(kick[..., None], into - self.k_arms_felt, 0.0).flip(1)
            self.k_arms_felt = torch.where(kick[..., None], into, self.k_arms_felt)
        back = 1.0 - (1.0 - self.arms_left) * math.exp(-A / pe.ARM_RECOVERS)
        self.arms_left = torch.where(world[..., None], back * torch.exp(-took / pe.ARM_FULL), self.arms_left)
        s["arms_took"].zero_()

    def _tire(self, torque: torch.Tensor, qvel: torch.Tensor, free: torch.Tensor, hand_row: torch.Tensor) -> torch.Tensor:
        """`PairPractice.tire` of every fighter, its punching arm left out where `free`."""
        pull = (torque / self.max_torque)[:, :, self.tire_j]
        speed = qvel[:, self.tire_v] / self.tire_fastest
        ways = torch.stack([speed, -speed], dim=-1).clamp(0.0, 1.0)
        strength = ((1.0 - ways) / (1.0 + ways / fe.HILL_CURVATURE)).clamp(min=pe.LEAST_STRENGTH)
        load = (torch.stack([pull, -pull], dim=-1).clamp(min=0.0) / strength).clamp(max=1.0)
        rate = (self.tire_rates[:, None] * (1.0 + (pe.FAST_FATIGUE - 1.0) * ways) * self.called).sum(-1)
        self.called = self.called + pe.CALLED_UP * (load - self.called) / 60.0
        return torch.where(free[..., None] & (self.tire_arm == hand_row[..., None]), 0.0, rate).sum(-1)

    def _body_x(self) -> torch.Tensor:
        """Each fighter's whole body's centre of mass along the way it faces, in body heights
        (`PairPractice.body_x`): what `pair_env.STEP_PAY` "body" pays a step by."""
        mass = self.t_mass[:, self.bodies]
        x = self.t_xipos[:, self.bodies, 0]
        return (mass * x).sum(-1) / mass.sum(-1) * self.facing.view(1, 2) / self.H

    def _after(self, actions, hips_x_before, punch, hand, hand_row, effort, guard, unasked,
               body_x_before, tiring, kick):
        """`PairPractice._after` and `_next_move` for every world, then the worlds whose try ended
        begun again."""
        W, H, s, dev = self.W, self.H, self.s, self.dev
        X = self.t_xpos
        self.time += A
        finite = torch.isfinite(self.t_qpos).all(dim=1)
        hips_x, hips_z = self._own_x(X, self.pelvis_b), X[:, self.pelvis_b, 2] / H
        low_x, low_z = self._own_x(X, self.thorax_a), X[:, self.thorax_a, 2] / H
        top_x, top_z = self._own_x(X, self.thorax_b), X[:, self.thorax_b, 2] / H
        lean_chest = torch.atan2(top_x - low_x, top_z - low_z)
        fell = (hips_z < fe.FALLEN_HIPS) | (lean_chest.abs() > fe.FALLEN_LEAN) | ~finite[:, None]
        was_down = self.floored
        rose = went = felled = torch.zeros_like(was_down)
        if self.rises:
            # Up again, or down: a fall unless it had only just stood up (`pair_env.RISES`).
            hips_stand = hips_z > self.stance_hips - pe.UP_HIPS
            on_feet = torch.where(was_down & hips_stand & (lean_chest.abs() < pe.FEET_LEAN), self.on_feet + A, 0.0)
            rose = (was_down & hips_stand & finite[:, None]
                    & ((lean_chest.abs() < pe.UP_LEAN) | (on_feet > pe.FEET_SECONDS - 0.5 * A)))
            self.on_feet = torch.where(rose, 0.0, on_feet)
            went = ~was_down & fell
            up_for = self.up_for + A
            self.up_for = torch.where(rose, 0.0, torch.where(was_down, self.up_for, up_for))
            # (A fall that a blow brought is not the fighter's own.)
            felled = went & (self.hurting[:, None] & self._blows_fall() | (self.limp_left > 0.0))
            fell = (went & (up_for >= pe.STEADY_SECONDS) & ~felled) | ~finite[:, None]
            self.floored = (was_down & ~rose) | went
            # Over one who is down the other walks, until the two are clear of each other.
            self._bodies_pass(self.floored.any(dim=1) | (self.passing & (s["trunks_apart"] == 0)))
        speed = (hips_x - hips_x_before) / A * H
        body_speed = (self._body_x() - body_x_before) / A * H
        reach = self._own_x(X, self.fists) - hips_x[..., None]
        # The pay: what its landings earned as their blows were measured, its fist back soon.
        paid = s["owed"].clone()
        s["owed"].zero_()
        if self.kicks:
            # What the kicks to their bodies cost the two (`pair_env.HIT_COST`).
            landed, touched = kick & (s["k_landed"] > 0), kick & self.k_touched
            hit = (self._kicks_felt() / pe.KICK_FULL_HIT).clamp(0.0, pe.KICK_HARDEST)
            low = (s["k_most"][..., 1] / pe.KICK_FULL_HIT).clamp(0.0, pe.KICK_HARDEST)
            harm = torch.where(touched, hit + pe.LOW_COST * low, self.k_cost)
            paid = paid - self.hit_cost * fe.LANDING_PAY * pe.KICK_PAY * (harm - self.k_cost).flip(1) * self.guards
            self.k_cost = harm
        out = reach.gather(2, hand_row[..., None])[..., 0] - self.p_guard
        paid_on = s["p_paid_on"].bool()
        back = punch & paid_on & self.p_set_off & (out < fe.FIST_SET_OFF) & ~self.p_back_paid
        self.p_back_paid |= back
        since = self.p_age + A - self.p_landed_after
        back_share = ((fe.BACK_LATE - since) / (fe.BACK_LATE - fe.BACK_SOON)).clamp(0.0, 1.0).float()
        paid = paid + torch.where(back, s["p_paid"] * fe.BACK_PAY * back_share, 0.0)
        if self.fist_toward > 0.0:
            # How near a punch's fist comes to one who lies on the floor (`pair_env.FIST_TOWARD_SHARE`).
            nearer = 1.0 - self._fist_off(X, hand_row, s["p_at_body"].bool()) / self.p_off.clamp(min=1e-3)
            gained = torch.where(punch & self.p_over, (nearer - self.p_come).clamp(min=0.0), 0.0)
            self.p_come = self.p_come + gained
            soon = ((fe.PUNCH_LATE - self.p_age) / (fe.PUNCH_LATE - fe.LANDING_SOON)).clamp(0.0, 1.0).float()
            paid = paid + fe.LANDING_PAY * self.fist_toward * gained * soon
        stepped = body_speed if self.step_pay == "body" else speed
        wrong = torch.where(punch, speed if self.punch_still else torch.zeros_like(speed),
                            stepped - self.move_speeds[self.move.clamp(max=len(self.move_speeds) - 1)])
        task = paid + torch.exp(-4.0 * wrong * wrong)
        off = self.place - self._stands_at(X)
        if self.places:
            # `pair_env.place_share`.
            free = torch.where(punch, pe.PLACE_FREE_PUNCHING, pe.PLACE_FREE)
            miss = (off.abs() - free).clamp(min=0.0) / pe.PLACE_WIDTH
            share = 1.0 / (1.0 + miss * miss)
            told = (self.move == fe.ADVANCE) | (self.move == fe.RETREAT) | (self.move == fe.BLOCKING) | (punch & self.p_over & (off > 0.0))
            task = paid + share - torch.where(told, self.place_cost * (1.0 - share), 0.0)
            # Told to walk on, each is paid for how fast it goes that way (`pair_env.WALK_PAY`).
            gone = (self._stands_at(X) - self.stood_at) / A * H
            share = torch.where(self.walk_forward, gone / pe.WALK_SPEEDS[0], -gone / pe.WALK_SPEEDS[1]).clamp(-1.0, pe.WALK_MOST)
            task = torch.where(self.walks_on, paid + self.walk_pay * share, task)
        if self.kicks:
            # The damage it does, and how near a foot comes to him (`pair_env.KICK_FULL_HIT`, `KICK_TOWARD_SHARE`).
            late = lambda after: ((pe.KICK_LATE - after) / (pe.KICK_LATE - pe.KICK_SOON)).clamp(0.0, 1.0).float()  # noqa: E731
            come = 1.0 - self._foot_off(X) / self.k_off.clamp(min=1e-3)
            gained = torch.where(kick, (come - self.k_out).clamp(min=0.0), 0.0)
            self.k_out = self.k_out + gained
            paid = paid + fe.LANDING_PAY * self.kick_toward * gained * late(self.k_age)
            # (`pair_env.kick_share`.)
            fair = (1.0 - s["k_fouled"] / pe.FOUL).clamp(0.0, 1.0)
            earns = torch.where(self.k_over, hit - pe.LOW_COST_DOWN * low, hit * fair - pe.LOW_COST * low)
            share = torch.where(touched, earns, self.k_paid)
            worse = touched & (share > self.k_paid) & (self.k_age > self.k_touched_after + pe.KICK_SPAN * self.h)
            self.k_worst_after = torch.where(worse, self.k_age, self.k_worst_after)
            paid = paid + torch.where(touched, fe.LANDING_PAY * pe.KICK_PAY * (share - self.k_paid) * late(self.k_touched_after), 0.0)
            self.k_paid = share
            # Both feet stand again, and the kick is over (`_follow_kick`): soon after the hit, it earns a share
            # of what that did (`pair_env.KICK_BACK_PAY`).
            stands = touched & self.k_set_off & (self._feet_up(X) < pe.KICK_BACK) & ~(went | fell)
            since = self.k_age + A - torch.where(self.k_worst_after > 0.0, self.k_worst_after, self.k_touched_after)
            soon = ((fe.BACK_LATE - since) / (fe.BACK_LATE - fe.BACK_SOON)).clamp(0.0, 1.0).float()
            earned = fe.LANDING_PAY * pe.KICK_PAY * share.clamp(min=0.0) * late(self.k_touched_after)
            paid = paid + torch.where(stands, earned * pe.KICK_BACK_PAY * soon, 0.0)
            task = torch.where(kick, paid + 1.0, task)
        weights = torch.where(self.first[..., None], 0.0,
                              torch.where(punch[..., None], self.punch_weights[hand_row],
                                          torch.where(kick[..., None], self.kick_weights, torch.where(
                                              (self.move == fe.BLOCKING)[..., None], fe.PUNCH_BODY_JUMP, 1.0))))
        jump = (weights * (actions[..., :J] - self.last[..., :J]) ** 2).mean(-1)
        if self.has_toes:
            # The toes' muscles priced as the other joints': the legs' weight, their work besides.
            jump = jump + weights[..., fe.LEG_PLACES[0]] * ((actions[..., TOES] - self.last[..., TOES]) ** 2).sum(-1) / J
            effort = effort + 2.0 * (self.toes_most * self.s["toes_asked"] ** 2).sum(-1) / self.total_strength
        if self.shoulder_rule is not None:
            # The shoulder blades' as the arms' joints' are priced, each its arm's.
            blades = (actions[..., BLADES] - self.last[..., BLADES]) ** 2
            jump = jump + (weights[..., self.arm_first] * blades).sum(-1) / J
        eyes, ends = self._eyes_off(X), self._past_ends(X, kick)
        apart = (X[:, self.hips_site[1], 0] - X[:, self.hips_site[0], 0]) / H
        crowd = torch.where(was_down.any(dim=1), 0.0, (self.crowding_room - apart).clamp(min=0.0))[:, None].expand(W, 2)
        pay = (task - fe.EFFORT_COST * effort / 2 - fe.GUARD_COST * guard / 2
               - fe.UNASKED_PUNCH_COST * unasked / 2 - fe.AIM_JUMP_COST * jump - self.eyes * eyes
               - self.ends * ends - self.crowding * crowd - self.tiring * tiring / 2 + self.up_pay)
        if self.rises:
            # Down, for how far up it is.
            task = torch.where(was_down, paid + pe.RISE_PAY * self._rise_share(X, hips_z), task)
            pay = torch.where(was_down, task - pe.RISE_EFFORT * effort / 2 - pe.RISE_JUMP * jump, pay)
        # A world that broke, a joint of it no number any more, pays nothing and begins again.
        pay = torch.where(finite[:, None], pay, 0.0)
        self.last = actions.clone()
        counted = punch & paid_on & ~self.p_counted
        blocked = punch & s["p_blocked"].bool() & ~self.p_counted
        self.p_counted |= counted | blocked
        zero = torch.zeros((W, 2), device=dev)
        walks = torch.where(self.walks_on & ~was_down, torch.where(self.walk_forward, 1.0, -1.0), 0.0)
        info = {"task": task, "effort": effort / 2, "guard": guard / 2, "jump": jump, "speed": speed,
                "body_speed": body_speed,
                "move": self.move.float(), "proper": zero, "landed": counted.float(),
                "landing_speed": torch.where(counted, s["p_landed_speed"], 0.0), "guard_hit": blocked.float(),
                "guard_hit_speed": torch.where(blocked, s["p_landed_speed"], 0.0), "blocks": (self.move == fe.BLOCKING).float(),
                "kick_arms": zero, "other_down": was_down.flip(1).float(), "arms_left": self.arms_left.mean(-1),
                "head_turn": torch.where(counted, s["p_head_turn"], 0.0), "shaping": zero,
                "landing_weight": torch.where(counted, s["p_landed_weight"], 0.0), "eyes": eyes, "ends": ends,
                "down": was_down.float(), "rose": rose.float(), "crowd": crowd, "paid": paid,
                "place_off": off.abs() if self.places else zero, "tiring": tiring / 2,
                "walks": walks, "went": walks * (self._stands_at(X) - self.stood_at) / A * H,
                "pushes": ((walks > 0.0) & ((apart > 0.0) & (apart < pe.PUSHED_FROM) & ~self.passing)[:, None]).float(),
                "straight": torch.where(counted, s["p_straight"], 0.0), "hurt": self.is_hurt.float(), "hurt_fell": felled.float(),
                "body_landed": (counted & s["p_at_body"].bool()).float(), "body_hit": torch.where(counted, s["p_hit"], 0.0)}
        info |= {name: zero for name in ("kicked", "kick_landed", "kick_speed", "kick_up", "kick_told", "kick_push", "kick_hit", "kick_low",
                                         "kick_foul", "kick_out", "kick_fell", "kick_felled", "kick_over", "kick_back")}
        if self.kicks:
            lands = landed & ~self.k_counted
            self.k_counted = self.k_counted | lands
            down_now = went if self.rises else fell
            info |= {"kick_landed": lands.float(), "kick_speed": torch.where(lands, s["k_speed"], 0.0),
                     "kick_up": torch.where(lands, s["k_up"], 0.0),
                     "kick_fell": (down_now & (self.since_kick < pe.KICK_FALLS)).float(),
                     "kick_felled": (down_now & (self.since_kicked < pe.KICK_FALLS)).float()}
            self.since_kick, self.since_kicked = self.since_kick + A, self.since_kicked + A
        self._hurt_by_blows(kick)
        if self.kicks:
            over, kick = kick, self._follow_kick(X, kick)
            over = over & ~kick
            info["kick_out"] = torch.where(over, self.k_out, 0.0)
            info["kick_arms"] = torch.where(over, s["k_most"][..., 2:].sum(-1), 0.0)
            over = over & landed
            info["kick_over"] = info["kick_told"] = over.float()
            worst = torch.where(self.k_worst_after > 0.0, self.k_worst_after, self.k_landed_after)
            info["kick_back"] = torch.where(over, self.k_age - worst, 0.0).float()
            for name, what in (("kick_push", s["k_push"]), ("kick_hit", s["k_most"][..., 0]), ("kick_low", s["k_most"][..., 1]), ("kick_foul", s["k_fouled"])):
                info[name] = torch.where(over, what, 0.0)
        self._clock("pay")
        # Two who stand in one another step back (`PairPractice.makes_room`), one told to strike a man on the floor goes where he can, and
        # their places are moved by the steps' keys that came over the action; then the moves.
        apart = (X[:, self.hips_site[1], 0] - X[:, self.hips_site[0], 0])[:, None] / H
        self._walks_on(X)
        strikes, walks = s["p_on"].bool() | s["k_on"].bool(), self.walk_left > 0.0
        walks_in = walks & self.walk_forward
        inside = self.passing[:, None] & (apart.abs() < pe.IN_ONE_ANOTHER) & ~self.floored.any(dim=1, keepdim=True)
        near = (apart > 0.0) & (apart < pe.PUSHED_FROM) & ~self.passing[:, None] & ~self.floored.any(dim=1, keepdim=True)
        makes_room = inside & ~walks.any(dim=1, keepdim=True) | near & walks_in.flip(1) & ~walks
        makes_room = makes_room & ~(strikes | (self.block_left > A + 1e-6))
        self.walk_key = torch.where(makes_room, pe.OUT_KEY, self.walk_key)
        if self.rises and pe.HIT_THE_FALLEN:
            self._goes_there_first(X)
        self._keep_place(X)
        info["punched"], info["kicked"], info["rear"] = self._next_move(punch, reach, hand_row, self.place - self._stands_at(X))
        if self.rises:
            # Down, it is asked to stand, with no step and no blow under way, nor any key waiting.
            down = self.floored
            self.punch_key = torch.where(down, pe.NO_KEY, self.punch_key)
            self.walk_key = torch.where(down, pe.NO_KEY, self.walk_key)
            s["p_on"].copy_(torch.where(down, 0, s["p_on"]))
            self._leg_stands(down & s["k_on"].bool())
            s["k_on"].copy_(torch.where(down, 0, s["k_on"]))
            self._arms_guard(down & self.guards, False)
            self.block_left = torch.where(down, 0.0, self.block_left)
            self.walk_left = torch.where(down, 0.0, self.walk_left)
            self.move = torch.where(down, fe.STAND, self.move)
            self.first = self.first & ~down
            self.age = torch.where(went, 0.0, self.age)
        self.stood_at = self._stands_at(X)
        self._clock("punches and moves")
        # How each try ends: a fall ends it for both, the other as a time limit; a knockout and the
        # time limit for both.
        knocked = s["knocked_out"].bool()
        if self.rises:
            # A fall ends only the try of the fighter that fell, which goes on from where it lies.
            ended = ~finite
            out = knocked | (self.time >= self.limit) | ((apart[:, 0] < 0.0) & ~self.passing)
            if pe.ONE_DOWN:
                out = out | ~(self.floored | (self.limp_left > 0.0) | (self.knock_in < math.inf)).any(dim=1)
            ran_out = out[:, None] & ~fell
        else:
            ended = fell.any(dim=1)
            ran_out = (ended[:, None] & ~fell) | knocked[:, None] | (self.time >= fe.TRY_SECONDS)[:, None]
        # What each sees next, but a fighter that fell; one whose other fell sees the other standing
        # as it did when the try began (`PairPractice._after`).
        now_x, now_z, others = self._seen(X, hips_x)
        if self.rises:
            o, turns = self._observe(X, hips_x, hips_z, now_x, now_z, others, self.others_before, self._looks())
            o = torch.where(finite[:, None, None], o, 0.0)
        else:
            then = fell.flip(1)
            began_x, began_z = hips_x + self.jaw_began[..., 0], hips_z + self.jaw_began[..., 1]
            began = torch.stack([hips_x, hips_z], dim=-1)[:, :, None] + self.others_began
            o, turns = self._observe(X, hips_x, hips_z, torch.where(then, began_x, now_x), torch.where(then, began_z, now_z),
                                     torch.where(then[..., None, None], began, others),
                                     torch.where(then[..., None, None], began, self.others_before), self._looks())
            # (Masks rather than indexing by them, which would wait on the GPU: none in a graph.)
            o = o.masked_fill(fell[..., None], 0.0)
        stood = (~(ended | knocked))[:, None]
        self.hips_before = torch.where(stood[..., None], torch.stack([hips_x, hips_z], dim=-1), self.hips_before)
        self.turns_before = torch.where(stood[..., None], turns, self.turns_before)
        self.others_before = torch.where(stood[..., None, None], others, self.others_before)
        self.obs = o
        done = fell | ran_out
        again = (ended | ran_out.any(dim=1)) if self.rises else done.any(dim=1)
        final = torch.where(again[:, None, None], o, 0.0)
        names = pe.INFO_NAMES
        infos = torch.stack([info[name] for name in names], dim=-1).nan_to_num(0.0, 0.0, 0.0)
        self._clock("sights and tries' ends")
        self._shoves()
        # Every action, whether or not any try ended (those not begun again stay as they are): a
        # graph cannot ask, and so every action draws the same random numbers either way.
        self._begin(again)
        self._clock("begun again: practice and sights")
        n = self.n
        return (self.obs.reshape(n, fe.OBS).clone(), pay.reshape(n), fell.reshape(n), ran_out.reshape(n),
                final.reshape(n, fe.OBS), infos.reshape(n, -1))

    def _shoves(self) -> None:
        """`PairPractice._shoves` for every fighter: a shove under way counts down, and a new one
        comes when its time does, drawn for every fighter every action (a graph cannot ask)."""
        if not (self.pushes and self.vary):
            return
        W, s = self.W, self.s
        on = self.shove_left > 0
        self.shove_left = torch.where(on, self.shove_left - 1, self.shove_left)
        s["shove"].copy_(torch.where(on & (self.shove_left == 0), 0.0, s["shove"]))
        self.shove_in = self.shove_in - A
        new = self.shove_in <= 0.0
        every = self._uniform(W, 2, low=pe.SHOVE_EVERY[0], high=pe.SHOVE_EVERY[1]).double()
        way = torch.where(self._uniform(W, 2) < 0.5, -1.0, 1.0)
        force = way * self._uniform(W, 2, low=pe.SHOVE_FORCE[0], high=pe.SHOVE_FORCE[1])
        self.shove_in = torch.where(new, every, self.shove_in)
        self.shove_left = torch.where(new, pe.SHOVE_ACTIONS, self.shove_left)
        s["shove"].copy_(torch.where(new, force, s["shove"]))

    def over_him(self) -> torch.Tensor:
        """Which fighters, a row each, are on their feet while the other is down."""
        return (~self.floored & self.floored.flip(1)).reshape(-1)

    def strikes_now(self) -> torch.Tensor:
        """Which fighters, a row each, begin a kick or a punch with the action to come."""
        s = self.s
        return (s["k_on"].bool() & (self.k_age < 1e-6) | s["p_on"].bool() & (self.p_age < 1e-6)).reshape(-1)

    def _kick_goes_out(self) -> torch.Tensor:
        """`PairPractice.kick_goes_out` of every fighter."""
        return self.s["k_on"].bool() & (self.k_age < pe.KICK_GOES_OUT - 1e-6)

    def _feet_up(self, X) -> torch.Tensor:
        """`PairPractice.feet_up` of every fighter."""
        return (X[:, self.feet, 2] / self.H - self.stance_feet).amax(-1)

    def _follow_kick(self, X, kick):
        """`PairPractice._follow_kick` for the fighters that `kick`; gives which still do."""
        s = self.s
        self.k_age = torch.where(kick, self.k_age + A, self.k_age)
        up = self._feet_up(X)
        over = torch.where(self.k_set_off, up < pe.KICK_BACK, ~(up > pe.KICK_SET_OFF) & (self.k_age > pe.KICK_WAITS))
        over = kick & (over | (self.k_age > pe.KICK_MOST))
        self.k_set_off = torch.where(kick & ~self.k_set_off, up > pe.KICK_SET_OFF, self.k_set_off)
        self._leg_stands(over)
        s["k_on"].copy_((kick & ~over).int())
        return kick & ~over

    def _next_move(self, punch, reach, hand_row, place_off) -> tuple[torch.Tensor, torch.Tensor]:
        """`PairPractice._next_move` for every fighter, its place `place_off`
        forward of where it stands; gives whether a punch began, and a kick, and whether that punch is the rear arm's."""
        s = self.s
        kick, kicking = s["k_on"].bool(), self._kick_goes_out()
        self.first.zero_()
        age = torch.where(punch, self.p_age + A, self.p_age)
        self.p_age = age
        out = reach.gather(2, hand_row[..., None])[..., 0] - self.p_guard
        over = torch.where(self.p_set_off, out < fe.FIST_SET_OFF, ~(out > fe.FIST_SET_OFF) & (age > fe.PUNCH_WAITS))
        self.p_set_off = torch.where(punch & ~self.p_set_off, out > fe.FIST_SET_OFF, self.p_set_off)
        p_on = punch & ~over
        self.walk_left = (self.walk_left - A).clamp(min=0.0)
        self.block_left = (self.block_left - A).clamp(min=0.0)
        was = self.move.clone()
        walked = (self.walk_key != pe.NO_KEY) & ~kicking
        self.walk_left = torch.where(walked, pe.PLACE_WALK_SECONDS if self.places else pe.WALK_SECONDS, self.walk_left)
        self.walk_forward = torch.where(walked, self.walk_key == pe.IN_KEY, self.walk_forward)
        if self.places:
            # `PairPractice.arrived`.
            arrived = torch.where(self.walk_forward, place_off < pe.PLACE_NEAR, place_off > -pe.PLACE_NEAR)
            self.walk_left = torch.where(arrived, 0.0, self.walk_left)
        at_body = self.punch_key == pe.BODY_KEY
        new_hand = torch.where(self.punch_key == pe.JAB_KEY, 0, 1)
        new_hand = torch.where(at_body | self.one_punch, (self.last[..., fe.ARM] > 0.0).long(), new_hand)
        waits = self.holds | (p_on & (self.p_age < pe.PUNCH_GOES_OUT - 1e-6)) | kicking | (kick & (self.punch_key == pe.KICK_KEY))
        strikes = (self.punch_key != pe.NO_KEY) & ~waits
        kicks = strikes & (self.punch_key == pe.KICK_KEY)
        began = strikes & ~kicks
        # Who blocks now: whatever is left of a blow or a step of his is over, and he holds his ground.
        going_out = kicking | (p_on & (self.p_age < pe.PUNCH_GOES_OUT - 1e-6))
        blocks = self.blocks & (self.block_left > 1e-6) & ~strikes & ~going_out
        starts = blocks & ~self.guards
        p_on = p_on & ~blocks
        self._arms_guard(starts, True)
        self._arms_guard(self.guards & ~blocks, False)
        self.place = torch.where(starts, self.place - place_off, self.place)
        self.walk_left = torch.where(blocks, 0.0, self.walk_left)
        # The new punches (`fighter_env.Punch`).
        guard = reach.gather(2, new_hand[..., None])[..., 0]
        self.p_guard = torch.where(began, guard, self.p_guard)
        self.p_over = torch.where(began, self.floored.flip(1), self.p_over)
        self.p_off = torch.where(began, self._fist_off(self.t_xpos, new_hand, at_body), self.p_off)
        self.p_come = torch.where(began, 0.0, self.p_come)
        for name in ("p_set_off", "p_thrown", "p_bent_back", "p_back_paid", "p_counted"):
            setattr(self, name, getattr(self, name) & ~began)
        b32 = began.int()
        s["p_hand"].copy_(torch.where(began, new_hand.int(), s["p_hand"]))
        s["p_at_body"].copy_(torch.where(began, at_body.int(), s["p_at_body"]))
        for name in ("p_landed", "p_paid_on", "p_blocked", "p_outside"):
            s[name].copy_(s[name] * (1 - b32))
        s["p_clear"].copy_(s["p_clear"] * (1 - b32)[..., None])
        for name in ("p_landed_speed", "p_landed_weight", "p_straight", "p_landed_after", "p_paid", "p_head_turn", "p_hit"):
            s[name].copy_(torch.where(began, 0.0, s[name]))
        self.p_age = torch.where(began, 0.0, self.p_age)
        self.p_landed_after = torch.where(began, 0.0, self.p_landed_after)
        # The kernels' single-precision copy of the punches' clock (landings take it as theirs).
        s["p_age"].copy_(self.p_age.float())
        s["p_id"].add_(b32)
        self.place = torch.where(began, self.place - self.creep, self.place)
        self.move = torch.where(began, torch.where(new_hand == 0, fe.JAB, fe.CROSS), self.move)
        self.age = torch.where(began, fe.PUNCH_CLOCK_START, self.age)
        self.first = strikes.clone()
        p_on = (p_on & ~kicks) | began
        s["p_on"].copy_(p_on.int())
        k_on = kick
        if self.kicks:
            # A kick is over as a punch begins; and the new kicks (`pair_env.Kick`).
            ended = kick & (began | blocks)
            self._leg_stands(ended)
            k_on = (kick & ~ended) | kicks
            s["k_on"].copy_(k_on.int())
            fresh = ~kicks
            for name in ("k_landed", "k_steps", "k_headed", "k_subs"):
                s[name].copy_(s[name] * fresh.int())
            for name in ("k_push", "k_speed", "k_up", "k_fouled"):
                s[name].copy_(torch.where(kicks, 0.0, s[name]))
            for name in ("k_sum", "k_most"):
                s[name].copy_(torch.where(kicks[..., None], 0.0, s[name]))
            s["k_past"].copy_(torch.where(kicks[..., None, None], 0.0, s["k_past"]))
            self.k_set_off, self.k_counted = self.k_set_off & fresh, self.k_counted & fresh
            self.k_worst_after = torch.where(kicks, 0.0, self.k_worst_after)
            self.kick_hurts = self.kick_hurts & fresh
            self.k_age = torch.where(kicks, 0.0, self.k_age)
            self.k_landed_after = torch.where(kicks, 0.0, self.k_landed_after)
            self.k_touched, self.k_touched_after = self.k_touched & fresh, torch.where(kicks, 0.0, self.k_touched_after)
            self.k_paid, self.k_out = torch.where(kicks, 0.0, self.k_paid), torch.where(kicks, 0.0, self.k_out)
            self.k_cost = torch.where(kicks, 0.0, self.k_cost)
            self.k_over = torch.where(kicks, self.floored.flip(1), self.k_over)
            self.k_arms_felt = torch.where(kicks[..., None], 0.0, self.k_arms_felt)
            self.k_off = torch.where(kicks, self._foot_off(self.t_xpos), self.k_off)
            self.since_kick = torch.where(kicks, 0.0, self.since_kick)
            self.move = torch.where(kicks, fe.KICKING, self.move)
            self.age = torch.where(kicks, 0.0, self.age)
        going_on = ~strikes & ~blocks & (p_on | k_on)
        rest = ~strikes & ~blocks & ~p_on & ~k_on
        self.move = torch.where(blocks, fe.BLOCKING, self.move)
        self.age = torch.where(blocks, torch.where(was == fe.BLOCKING, self.age + A, 0.0), self.age)
        move = torch.where(self.walk_left > 0.0, torch.where(self.walk_forward, fe.ADVANCE, fe.RETREAT), fe.STAND)
        self.move = torch.where(rest, move, self.move)
        again = (self.walk_left > 0.0) & (self.age + A >= pe.WALK_SECONDS - 1e-6)
        aged = torch.where(rest & ((move != was) | walked | again), 0.0, self.age + A)
        self.age = torch.where(going_on | rest, aged, self.age)
        self.punch_key = torch.where(waits, self.punch_key, pe.NO_KEY)
        self.walk_key = torch.where(kicking, self.walk_key, pe.NO_KEY)
        return began.float(), kicks.float(), (began & (new_hand == 1)).float()

    def crowded(self) -> int:
        """How many times a world had more blows under way than its slots hold (should be 0)."""
        return int(self.s["crowded"].sum())

    def rows(self) -> tuple[int, int]:
        """The most constraint rows any world had that count, and how often a world had more than the row
        solver holds (`RowSolver.crowded`; should be 0)."""
        solver = self.row_solver
        return (0, 0) if solver is None else (int(solver.busiest.numpy()[0]), int(solver.crowded.numpy().sum()))
