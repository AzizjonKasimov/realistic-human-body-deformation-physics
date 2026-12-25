"""Two copies of the fighter practising against each other in one MuJoCo
world (`pair.xml`), as the engine's one AI practises (`src/simulation/
pairs.rs`, `train_env`): both moved by the AI learning,
their moves told them by players as the engine's are, each paid as the
engine pays a fighter (the rules of `fighter_env.Practice`), and each taking
the other's real punches. The user's go (2026-12-14), after the sparring
partner, a mirror image on springs, stopped every copied punch on its guard
where the same punch lands in the engine, and stood out of reach for 76% of
the punch keys.

As the engine's practice:
- a try starts with the hips one of `START_SPACINGS` body heights apart,
  both fighters in their stances;
- each fighter's player is drawn anew each try (`PLAYERS`): random keys,
  pressing in and punching once in reach, keys at a person's pace, or none
  (and mashing the punches, with `PLAYERS_MASHING`);
  each key comes on a step of the engine (1/60 s) at random, a punch's key
  starting its punch at the next action and a step's key a walk of
  `WALK_SECONDS`, which goes before a punch under way;
- a fall ends the try for the fighter that fell, as a failure, and for the
  other as a time limit does, and so does the time limit for both; with
  `RISES` (`ppo.py --rises`) only the fighter that fell begins a new one,
  where it lies, and gets itself up;
- no pushes but the blows, unless `PUSHES` (`ppo.py --pushes`) shoves each
  fighter at the chest now and then;
- what touches what follows the engine's side view (`build_model.PAIR_BITS`):
  an arm meets the other fighter only while its punch is under way, so an
  arm held in the guard stops nothing, as in the engine. So no
  punch meets a guard here, and the guard's pay of the practice alone
  (`GUARD_HIT_SHARE`) has nothing to pay.
Not here: knockouts, the world's sides, joints hurt (counted only, in the
engine).

Training runs these rules on the GPU, every world at once (`pair_gpu.PairGpu`);
these plain worlds, one at a time on the CPU, are what it is checked against
(the user's decision of 2026-12-16 to train only on the GPU and keep them as
the checker): after changing what `PairPractice.step` or `reset` do, bring
`PairGpu` in step and run `test_pair_gpu.py --lockstep`. `ppo.py` runs a
short one as each run starts and stops if the two part, so a rule changed
here alone never trains.

    copies = PairList(folder, seeds)        # 2 rows a world
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

import fighter_env as fe
from fighter_env import (ACT, ACTION_SECONDS, ARM_PLACES, CROSS, JAB, JOINTS, LEG_PLACES, NECK_AND_HEAD, OBS,
                         STEPS_PER_ACTION, TRUNK_PLACES, Fighter, Punch, back_share, landing_share, step_physics,
                         strength_shares)

# How far apart the hips stand as a try starts, in body heights, one drawn
# at random (`pairs::START_SPACINGS`).
START_SPACINGS = (0.45, 0.50, 0.55, 0.62, 0.70, 0.78)
# The same with a third of the tries begun too near (`ppo.py --near-starts`), as the
# game leaves two fighters after a knockdown: nearly none of practice was so near, and
# an AI that found itself there stayed (2026-12-21, `lay_moves.py --returns`).
NEAR_SPACINGS = (0.22, 0.30, 0.38, 0.45, 0.50, 0.55, 0.62, 0.70, 0.78)
# A key on a step of the engine at one chance in this many (`MOVE_EVERY`:
# about four a second; `PACED_EVERY`: one and a half).
MOVE_EVERY, PACED_EVERY = 15, 40
# How long a step's key walks (`ai_fighters::WALK_SECONDS`), and how far
# apart the hips may be, in body heights, for a pressing player to take the
# other as within reach (`mover::NEAREST_STAND` 0.50 and `pairs::IN_REACH`).
WALK_SECONDS = 0.6
IN_REACH = 0.62
# The players and how often each is drawn (`PairEnv::reset`).
RANDOM, PRESSING, PACED, IDLE = 0, 1, 2, 3
PLAYERS = np.array([RANDOM, RANDOM, PRESSING, PRESSING, PACED, PACED, IDLE])
# One more, with `ppo.py --mashers` (2026-12-21): a player who mashes the punch
# buttons, a punch as soon as the last is over, one of two, and never a step back;
# out of reach it steps in, a key as soon as the last step is `WALK_SECONDS` old,
# as the game asks for a held step. A pressing player steps back every 2.5 s, and
# against the fighter that never does, the game's one at the ropes, an AI that had
# practised with no other came nearer with every punch until the two stood chest
# to chest (the game's bout trial, its "presser").
MASHING, MASH_EVERY = 4, 4
PLAYERS_MASHING = np.array([RANDOM, MASHING, MASHING, PRESSING, PACED, PACED, IDLE])
# How long a punch goes out undisturbed, in seconds from its key: the next punch's key waits so
# long for it (the engine's `ai_fighters::PUNCH_GOES_OUT`). Taken at once, as before 2026-12-21,
# it cut the punch before it off half way, so that of a player's keys in quick succession, or of
# this practice's random ones, about half the punches never arrived.
PUNCH_GOES_OUT = 0.2
# Keys: none, the jab, the cross, a step in, a step out.
NO_KEY, JAB_KEY, CROSS_KEY, IN_KEY, OUT_KEY = 0, 1, 2, 3, 4
# The punches paid by the damage they do (the user's decision, 2026-12-14:
# "score it mostly based on the damage it made for the brain"): how much a
# landing on the head changes how fast the struck head turns within a blow's
# time, as the engine's knockouts measure it (`knockout.rs`): its turning
# over each physics step (the engine's substep, 1/240 s), the most it
# changes within `BLOW_SUBSTEPS` of them (17 ms), over the `BLOW_SPAN` steps
# from the landing's engine step on. A landing earns `LANDING_PAY` times that
# over a knockout's (`KNOCKOUT_TURN`, which ends the try as in the engine), by
# how soon after its key (as `landing_share`), and no pay goes to the fist's
# speed, the arm's length or its straightening (`pay="speed"`: the pay before,
# for a control).
KNOCKOUT_TURN = 34.0
# What a step is paid by (`ppo.py --step-pay`, read as the practice is
# built): "hips", how fast the hips go the way the key asks, as before; or
# "body", how fast the whole body's centre of mass goes, so that bending
# forward, which sends the hips back at once, no longer pays as a step back
# (2026-12-17, the body check: the AI stepped back at 0.23 m/s bending its
# chest 44 degrees, where the body steps back at 0.83). A punch's pay for
# standing still while it goes out stays on the hips, so that leaning into
# it costs nothing. Every row logs both (`speed`, `body_speed`).
STEP_PAY = "hips"
STEP_PAYS = ("hips", "body")
# Whether a punch under way pays the hips for standing still (`exp(-4 v^2)`
# an action, as before), so that a punch out of reach is not chased (the
# user's direction of 2026-12-08), or pays as if they stood still whatever
# they do (`ppo.py --punch-hips-free`): the user lifted it on 2026-12-17 ("I
# am totally fine to step in for punches because this is usually how strong
# punches are made"), once the AI's punches were found to carry no weight of
# the body (the hips -2 to +1.5 cm over a punch, 1.8 kg behind the fist).
PUNCH_STILL = True
# Whether each fighter is shoved now and then while it practises (`ppo.py
# --pushes`), as the solo practice pushed its fighter (`fighter_env.Practice`)
# and robot makers push theirs in training so that what is learned stands up
# to what the simulator lacks (NVIDIA's legged_gym pushes its robots now and
# then): at the chest, forward or back along the floor, `SHOVE_FORCE` newtons
# for `SHOVE_ACTIONS` actions, every `SHOVE_EVERY` seconds, with the bodies
# varied (`vary`) only. The user's go of 2026-12-18 ("Yes, try pushes"), after
# the AIs practised past hipsfree17b were found to stand in the copy and tip
# back over the rear foot in the engine, where its legs give a few degrees
# more under the body's weight (`notes`, Why the AI falls more in the engine).
# Drawn from their own random numbers (`PairPractice.shove_rng`), so that the
# practice without them draws as before.
PUSHES = False
SHOVE_EVERY = (1.5, 4.0)
SHOVE_ACTIONS = 3
SHOVE_FORCE = (50.0, 250.0)
BLOW_SUBSTEPS = 4
BLOW_SPAN = 12
PAYS = ("damage", "speed", "rock", "hard", "cube")
# With `pay="rock"` (2026-12-15, the user's go for punches that hurt), a
# landing also earns `ROCK_WEIGHT` times its chance to rock the struck
# fighter, concussed on its feet, as the engine now decides it (`rocked.rs`,
# Rowson et al. 2012: even odds at 28.3 rad/s, 0.4439 a rad/s), by how soon
# after its key: the head's turning over a knockout's earns as before, so a
# soft punch still teaches, and a hard one earns several times as much, as
# its damage in the game is many times a soft one's. Today's pay counted
# three punches as one punch three times as hard.
# With `pay="hard"` (2026-12-15, `hard_share`), the head's turning over a
# knockout's is paid by its square: practised on the rock pay, the AI learned
# to land more often and softer (163 head landings at 10.8 rad/s against 117
# at 11.4, rocks 1.7 expected against 3.7), two taps earning what one punch
# twice as hard did; a concussion's chance rises far faster than the turning.
# With `pay="cube"` (2026-12-21, `cube_share`, the user: "increase the punching
# damage ... a bit more"), by its cube: a landing that turns the head a quarter as
# hard as a knockout (8.5 rad/s, about the middle one then) earns what it did by the
# square, one half as hard twice that, and a tap of 5 rad/s about half.
ROCK_EVEN_ODDS, ROCK_SLOPE, ROCK_WEIGHT = 28.3, 0.4439, 2.0
CUBE_SCALE = 4.0
# A landed punch's blow, as the engine gives it (`World::land_fist_blows`,
# `measure_fist_blow`): the weight behind the fist, 2.9 kg behind a cross and
# 0.45 of it behind a jab (Walilko et al. 2005, Smith et al. 2000;
# `ToolMode::Fist`, `JAB_WEIGHT`), and the head it lands on go on together
# along the fist's way, as two bodies that meet and do not bounce, less the
# momentum the touch itself gave; passed as a half sine wave over
# `BLOW_SECONDS` at the knuckles, and taken from the punching hand. Without
# it the same AI's landings turned the copy's head 0.87 rad/s for each m/s
# of the fist, where the engine's turned 1.85 (2026-12-14).
PUNCH_WEIGHT = (0.45 * 2.9, 2.9)
# With `ARM_WEIGHT`, as the engine's fighters since 2026-12-16
# (`World::weight_behind_fist`), the weight behind a landing fist is instead
# the momentum its arm carries along the fist's way, over the fist's speed
# (`PairPractice.weight_behind_fist`): no less than the hand's own mass, no
# more than the whole arm's. Off (`ppo.py --fixed-weight`), `PUNCH_WEIGHT`, for
# a control.
ARM_WEIGHT = True
# With `LANDED_ARM_PASSES`, as the engine's fighters since 2026-12-16, a
# landed punch hits the head once, by its blow: from the landing until the
# punch is over its arm meets nothing of the other fighter (`arm_strikes`). Its
# fist meeting nothing, the forearm behind it pressed on the struck head after
# 89 of 208 landings, about 6 N s each, as much as the blow (muscles_gpu, 16
# fighter-minutes).
LANDED_ARM_PASSES = True
BLOW_SECONDS = 0.008
# A punch lands as the engine's does (`World::land_fist`, `punch::LANDING_SPEED`,
# `ToolMode::Fist`): its fist meets nothing itself, its knuckles landing
# once they come within the fist's contact radius (7 px, 2.2 cm) of the
# head's skin going faster than 2 m/s; "a fist barely moving that touches the
# other fighter's guard beside it, as a punch begins, has not landed". Met by
# the whole hand, a punch begun with the guard's hand against the other's
# face (0.40 body heights apart) was stopped there and counted as landed at
# 0 m/s, where the engine's same jab landed at 5.5 m/s (2026-12-14).
LANDING_SPEED = 2.0
FIST_REACH = 0.022
# With `FIST_WAY`, as the game's fighters since 2026-12-24 (`World::no_landing`), a
# fist lands only while its knuckles go the way it points, and how fast they go, which
# way, and the weight behind them are read over the one physics step in which they
# touch, as the game reads its substep. Off (`ppo.py --fist-any-way`, a control), any
# way at all, read since the engine's step began, as before 2026-12-26: from 0.43 to
# 0.49 body heights a jab's arm is still bent and its fist points up at 60 to 80
# degrees while it goes forward and down under the chin, which the practice took for a
# landing and the game does not. The AI had so never learned to avoid it, and of the
# jabs of a player who only jabs 37% counted in the game's bouts.
FIST_WAY = True
# With `STRAIGHT` over 0 (`ppo.py --straight DEGREES`, the cosine of them), a landing is
# paid by how straight it lands: in full while the fist flies within so many degrees of
# the way it points and of the way its forearm does, whichever is further off, less the
# further off, nothing at a right angle. (By the fist alone, bending the wrist down would
# earn as much as bringing the elbow behind it.) The rule
# above alone leaves the AI at its edge: the one practised without it landed its jabs
# 82 to 88 degrees off at almost every distance, the fist pointing 30 to 60 degrees up
# as it came forward and down like a hammer (its crosses 71 to 87), so that whether the
# game counted one hung on a degree or two (2026-12-26). A boxer's fist lands behind its
# own knuckles, the forearm behind it.
STRAIGHT = 0.0
# The neck's and the head's muscles switch on as the engine's do
# (`fighter_env.switch_muscles`): with them, and the blow and the knuckles'
# landing above, the same AI's landings on the head turned it 1.88 rad/s for
# each m/s of the fist in the copy, 8.0 rad/s on average, where the engine's
# turned it 1.85 and 8.5 (from 0.87 and 4.2 without the three; 2026-12-14).
# These for a copy whose meta names none; copies built since 2026-12-14 name
# theirs (`build_model.SWITCHING_JOINTS`, the legs' too).
SWITCHING_JOINTS = [2, 3]


# What tiring its arms costs the AI (`ppo.py --tiring`), an action, for each share
# a second of their muscles' motor units it tires, both arms' shoulders, elbows and
# wrists together, as the engine tires them (`src/simulation/fatigue.rs`): an
# active unit tires `FAST_FATIGUE` times as fast in a muscle shortening at its
# fastest as in one holding still, and a muscle pulling while it shortens needs
# more of its units for the same pull. The punching arm is left free for
# `PUNCH_TIRES_FREE` seconds from its key: a punch is worth its strength. And how
# weak an arm may begin a try (`--tired-arms`: each arm's strength left, drawn
# from this to 1).
#
# The copy's arms never tired, and nothing told the AI what it spent
# (2026-12-21): in the game's one-minute bouts its arms lost two to three times
# what the hand-written fighters' of then did over as many punches, down to 40% of
# their strength, 85% of it not in the punch but in the other arm, the way back, the
# steps and the stance. Its crosses, 6.5 m/s fresh, then landed at 4.3; and with
# tired arms, which it had never practised, the two came to stand chest to chest.
# With muscles that never tire (`muscle_fatigue=0`) the same AI's crosses landed
# at 6.6 m/s on average, not 5.3, and the two were pressed together a quarter as
# long.
TIRING, TIRED_ARMS = 0.0, 1.0
PUNCH_TIRES_FREE = 0.2
TIRES = ARM_PLACES[0] + ARM_PLACES[1]
TIRE_RATES = np.array([0.0182, 0.0129, 0.01238] * 2)
TIRE_FASTEST = np.array([20.0, 30.0, 50.0] * 2)
FAST_FATIGUE, LEAST_STRENGTH, CALLED_UP = 30.0, 0.05, 10.0


def practise_as(saved: dict, places: bool = False) -> None:
    """Sets the practice about to be built to show a saved AI (`ppo.save`) what it
    learned on: its place, if it learned with one (or with `places`, for a file
    that does not say)."""
    global PLACES
    PLACES = bool(saved.get("places", False) or places)


# How far each of a fighter's punches leaves it ahead of its place, in body heights,
# besides what the copy's own body does (`ppo.py --punch-creep MOST`: each fighter's,
# drawn from 0 to this for each try): its place goes back so far as a punch begins.
# The engine's soft soles stay on the floor where the copy's hard ones let the lead
# foot drift back, 2 cm over a jab from the same posture with the same commands
# (`same_start.py`, 2026-12-21, whatever the grip): an AI that had learned to be
# carried back so crept forward in the engine, 0.53 to 0.16 body heights from a
# fighter who never moved in 45 s of mashed punches (`print_ai_mashing`), where the
# copy's stayed at 0.50.
PUNCH_CREEP = 0.0


def place_share(off: float, punching: bool) -> float:
    """What standing `off` body heights from its place pays a fighter each
    action, 1 at the most (`PLACES`)."""
    miss = max(abs(off) - (PLACE_FREE_PUNCHING if punching else PLACE_FREE), 0.0)
    return 1.0 / (1.0 + (miss / PLACE_WIDTH) ** 2)


def damage_share(turn: float, after: float) -> float:
    """How much of a punch's pay a landing that changes the struck head's
    turning by `turn` rad/s, `after` s after its key, earns."""
    soon = min(max((fe.PUNCH_LATE - after) / (fe.PUNCH_LATE - fe.LANDING_SOON), 0.0), 1.0)
    return min(turn / KNOCKOUT_TURN, 1.0) * soon


def rock_share(turn: float, after: float) -> float:
    """`damage_share`, and `ROCK_WEIGHT` times the landing's chance to rock
    the struck fighter, by how soon after its key it landed."""
    soon = damage_share(KNOCKOUT_TURN, after)
    chance = 1.0 / (1.0 + math.exp(-ROCK_SLOPE * (turn - ROCK_EVEN_ODDS)))
    return damage_share(turn, after) + ROCK_WEIGHT * chance * soon


def hard_share(turn: float, after: float) -> float:
    """`rock_share` with the head's turning over a knockout's paid by its
    square: a punch twice as hard earns four times as much."""
    soon = damage_share(KNOCKOUT_TURN, after)
    chance = 1.0 / (1.0 + math.exp(-ROCK_SLOPE * (turn - ROCK_EVEN_ODDS)))
    return min(turn / KNOCKOUT_TURN, 1.0) ** 2 * soon + ROCK_WEIGHT * chance * soon


def cube_share(turn: float, after: float) -> float:
    """`hard_share` by the cube of the head's turning (`CUBE_SCALE`)."""
    soon = damage_share(KNOCKOUT_TURN, after)
    chance = 1.0 / (1.0 + math.exp(-ROCK_SLOPE * (turn - ROCK_EVEN_ODDS)))
    return CUBE_SCALE * min(turn / KNOCKOUT_TURN, 1.0) ** 3 * soon + ROCK_WEIGHT * chance * soon


def straight_share(straight: float) -> float:
    """How much of its pay a landing earns whose fist flew at an angle with the
    cosine `straight` to the way it and its forearm point (`STRAIGHT`)."""
    return min(max(straight / STRAIGHT, 0.0), 1.0) if STRAIGHT > 0.0 else 1.0


def blow_turn(spins: list, start: int) -> float:
    """The most a head's turning changed within `BLOW_SUBSTEPS` physics steps,
    over `BLOW_SPAN` of them from `start` (`spins`: rad/s, one a step)."""
    most = 0.0
    for i in range(start, start + BLOW_SPAN - BLOW_SUBSTEPS + 1):
        part = spins[i:i + BLOW_SUBSTEPS]
        most = max(most, max(part) - min(part))
    return most


def drawn_key(player: int, pick: int, apart: float, fallen: bool = False) -> int:
    """The key `player` draws for `pick` (0 to 9) with the hips `apart` body
    heights apart (`PairEnv::drawn_move`); with the other `fallen`, a pressing
    player steps away from it, as the game walks the fighter left standing to
    its corner."""
    if player in (PRESSING, MASHING) and fallen:
        return OUT_KEY if pick <= 6 else NO_KEY
    if player == PACED:
        return JAB_KEY if pick <= 3 else CROSS_KEY if pick <= 6 else IN_KEY if pick == 7 else OUT_KEY if pick == 8 else NO_KEY
    if player == RANDOM:
        return (JAB_KEY, JAB_KEY, CROSS_KEY, CROSS_KEY, IN_KEY, OUT_KEY)[pick] if pick <= 5 else NO_KEY
    if player == PRESSING:
        if apart > IN_REACH:
            return IN_KEY if pick <= 6 else JAB_KEY if pick == 7 else CROSS_KEY if pick == 8 else NO_KEY
        return JAB_KEY if pick <= 2 else CROSS_KEY if pick <= 5 else IN_KEY if pick == 6 else OUT_KEY if pick == 7 else NO_KEY
    if player == MASHING:
        return IN_KEY if apart > IN_REACH else JAB_KEY if pick <= 4 else CROSS_KEY
    return NO_KEY


# What practice charges the AI for turning its face off the other fighter
# (`Fighter.eyes_off`), for each radian past what its eyes turn themselves, an
# action: 0 as before, set by `ppo.py --eyes`. Nothing in practice had asked the
# AI where its face was, and the AIs learned to stand leaning back with the neck
# at the end of its range and the face to the ceiling (realneck17's neck aimed 36
# degrees back of the 38 it has, `print_back_standing`, 2026-12-19; the user: "its
# head is hanging at the back. So I think we should do something about it"). A
# boxer cannot fight what he does not see. It holds the AI to no pose: the trunk
# and the neck may go any way that keeps the other in sight.
EYES = 0.0
# What practice charges the AI for resting its trunk, neck and legs on the ends
# of their ranges (`Fighter.past_ends`), for each radian past nine tenths of
# the way, an action: 0 as before, set by `ppo.py --ends`. A stop costs the
# muscles nothing, so the AIs practised on learned to hang on theirs, hips
# forward and chest behind them, as a person slouching hangs on the ligaments
# in front of the hip: each practice from stepped17 to spine4 stood with its
# chest further back (+25, +18, +13, +7, -6, -13, then -30 degrees) and worked
# its muscles less (0.016 of their strength, then 0.010), the rear hip and
# ankle at their stops (2026-12-20); and the engine's stops give a few degrees
# more than the copy's, so that is also where the two part. Robot makers charge
# their robots so (legged_gym: -10 a radian where following the command earns
# 1.5). Like `EYES`, it holds the AI to no pose. At 1 it changed nothing (14
# million samples from the same AI left the chest at -7 degrees, -9 without);
# at 5 the chest stood at +23, the joints off their stops, and after 14 million
# more at +18 (2026-12-20).
ENDS = 0.0
# What practice charges each of two standing fighters for being nearer the other
# than `CROWDING_ROOM` (their hips, in body heights), for each body height nearer,
# an action: 0 as before, set by `ppo.py --crowding`. Nothing held the
# fighters to any distance, and a step in carries them 26 cm but a step back
# 11, and a jab 5 more: in the game's bouts they stood pressed together, under
# 0.30, 42% of the time (2026-12-21, the user: "I would like to fix the pressing
# against each other first"). Punches thrown from there are weaker too, 3.8 m/s
# and 7.2 rad/s of head turning each against 5.3 and 8.8 from 0.40 to 0.60
# (`gaps.py`). X-Box charges its boxing robots so: 60 for each metre nearer than
# 0.75, where keeping their range earns 5 (Liu et al. 2026). A fighter may still
# dip in to land a punch, for a price; stepping in when the player says is still
# paid, up to where the room ends.
CROWDING = 0.0
CROWDING_ROOM = 0.45
# Whether each fighter has a place of its own, where its steps' keys send it
# (`PairPractice.keep_place`), and every moment pays for standing there in place
# of going at the key's speed (`ppo.py --places`, 2026-12-21, the user: "the AI
# would not want to step back almost never when I would press the button"). Paid
# by the hips' speed, a step back was a lean: the hips went 16 cm back in half a
# second and came 5 forward again, a step in went 26 and stayed (`gaps.py`), and
# in the engine 1.4 s of either went 24 cm back and 87 forward (`print_ai_walk`);
# and nothing brought a fighter back after a jab, which left it 5 cm nearer each
# time. A key moves the place `STEP_PLACE` body heights (30 cm) back or
# `STEP_IN_PLACE` in (44 cm; at 30 the user found a step in "a bit too short")
# from where the fighter stands, in no nearer the other fighter
# than `CROWDING_ROOM`, and never more than `PLACE_MOST` off (a little more
# than a step in, whose fighter leans back as it sets off), so that keys
# pressed in a row do not pile up and a fighter pushed far off does not walk
# all the way back. Where it stands is its hips and its two feet on average:
# the feet must go, not the weight alone. Standing up off the floor, its place
# is where it stands. This is how robots are taught to get somewhere rather
# than to keep a speed (Rudin et al. 2022, whose robots are paid 1 / (1 + d^2)
# for where they end up).
PLACES = False
# Sent 44 cm in, the AI went 30, its one stride, and stood there for the rest of the
# walk: a walk that goes on past `WALK_SECONDS` begins its stride again.
STEP_PLACE, STEP_IN_PLACE = 0.17, 0.25
PLACE_MOST = 0.30
# How far off its place a fighter may stand at no cost, standing and stepping and
# while a punch goes out (14 cm, so that the body may step into a punch and must
# come back), and how fast the pay falls off past that: half at `PLACE_WIDTH`.
PLACE_FREE, PLACE_FREE_PUNCHING, PLACE_WIDTH = 0.015, 0.08, 0.06
# With places, a step's move lasts until the fighter stands within this of its
# place the way it was sent, `PLACE_WALK_SECONDS` after its key at the latest, in
# place of `WALK_SECONDS`: told to stand after 0.6 s wherever it had got to, the
# AI, whose step back was slow, never got there, and 5 million samples of the pay
# alone had not taught it to (run place1, 2026-12-21).
PLACE_NEAR, PLACE_WALK_SECONDS = 0.03, 1.5
# Whether practice goes on after a fall, the AI getting its fighter up by itself
# (`ppo.py --rises`; the user's go of 2026-12-20, "Yes, start"), as the engine's
# fighters do. A fall costs what it did: it ends the fighter's try as a
# failure, all the pay it would have had lost, and a new try begins for it
# where it lies. The other fighter's goes on, so that it too meets a fighter on
# the floor. Down, a fighter is asked to stand, its keys left alone, and nobody
# throws a punch at it (`HIT_THE_FALLEN`), until its hips stand within
# `UP_HIPS` body heights of the stance's and its chest leans less than
# `UP_LEAN` radians from upright (the engine's `rise::AI_UP_HIPS`,
# `AI_UP_LEAN`), or stay there `FEET_SECONDS` with its chest bent over less
# than `FEET_LEAN`. Sinking back within `STEADY_SECONDS` of standing up ends
# and costs nothing more: charged as a fall, every try at rising that is not
# yet sure to last would teach the AI to stay down.
RISES = False
# What an action is paid down on the floor: `RISE_PAY` times how far up the
# fighter is (`PairPractice.rise_share`: 0.1 lying, 1 in the stance), less the
# muscles' work at `RISE_EFFORT`'s price and the aims' jumps at `RISE_JUMP`'s.
# Standing pays about 0.95 an action, so that staying down on the knees (0.5)
# earns less. Paid by the share's square, with the work and the jumps at their
# prices standing (2.0 and 0.5; run rise2, 2026-12-20), the first steps up off the
# floor cost more than they earned: the jumps of its trials alone cost a learner
# 0.32 an action, where lying pays 0.08 and sitting 0.28.
RISE_PAY = 0.8
RISE_EFFORT = 0.5
RISE_JUMP = 0.05
# How much of how far up it is the hips count for, the rest the foot of the neck:
# half each (run riser1, 2026-12-20), raising the hips over the head paid as much
# as kneeling up. The headstands some get-ups go through are chance, though: of 1,024
# fighters 10 to 84 did one in three runs with half, 4 to 141 in three with a
# quarter, and 82 in one with nothing for the hips (2026-12-22).
RISE_HIPS = 0.25
UP_HIPS, UP_LEAN = 0.06, 0.5
# On its feet that long, its hips up there, a fighter bent over is up too, as a
# referee takes it (the engine's `rise::AI_FEET_LEAN`, `AI_FEET_SECONDS`): told it
# was down, the AI one2 stood so, at rest or leaning on the other, 8 s and more after
# 4 falls in 100; up at that lean at once, 8 in 100 fell again within a second, still
# on their way (2026-12-20).
FEET_LEAN, FEET_SECONDS = 1.0, 1.0
STEADY_SECONDS = 1.0
# The share of fighters that begin a try on the floor (`lying.lying_pool`), how
# many of those are halfway up rather than lying, how long such a try lasts, and how
# far apart the hips are (body heights) where both are on the floor or one is
# halfway up, so that they do not begin inside each other.
START_DOWN = 0.0
START_HALFWAY = 0.5
RISE_TRY_SECONDS = 8.0
LYING_APART = (1.1, 1.5)
# Whether a punch may be thrown at a fighter who is down (the user's idea of
# 2026-12-20, for after the AI gets up by itself): not yet, as in the engine
# (`World::command_ai`).
HIT_THE_FALLEN = False
# Where what the AI sees tells that its fighter is down (1), which chooses the part
# of the AI that moves it (`ppo.Player`), and, for the learner's value alone, that
# the other is (1) and how lately its own stood up (0.5 to 0 over
# `STEADY_SECONDS`, added): its last action's toes' places, which the copy never
# uses and the AI's network never reads (`ppo.MASKED`).
DOWN_SEEN, OTHER_DOWN_SEEN = fe.LAST + 16, fe.LAST + 17


class Side:
    """One fighter of the pair: its reader, what varies with its body, and
    what its practice keeps between actions."""

    def __init__(self, f: Fighter):
        self.f = f
        m, meta, prefix = f.model, f.meta, f.prefix
        rig = meta["rig"]
        self.bodies = [b for b in range(m.nbody) if m.body(b).name.startswith(prefix + "bone")]
        self.soles = [g for g in range(m.ngeom) if m.geom(g).name.startswith(prefix + "sole")]
        self.switching = meta.get("switching_joints", SWITCHING_JOINTS)
        self.hand_geoms = [m.geom(prefix + name).id for name in meta["hands_geoms"]]
        self.head_geom = m.geom(prefix + meta["pair"]["head_geom"]).id
        # Each arm's geoms but its hand's, which meet the other fighter while
        # its punch is under way (the fist itself meets nothing: its knuckles
        # land, `LANDING_SPEED`), and what they touch held beside the fighter
        # and throwing a punch (contype, conaffinity).
        self.arm_geoms = [np.array([m.geom(prefix + name).id for name in arm[:2]]) for arm in meta["pair"]["arm_geoms"]]
        # The bodies those geoms are on, and each such body's geoms.
        self.arm_bodies = [sorted({int(m.geom_bodyid[g]) for g in arm}) for arm in self.arm_geoms]
        self.body_geoms = {b: np.flatnonzero(m.geom_bodyid == b) for arm in self.arm_bodies for b in arm}
        which = meta["pair"]["prefixes"].index(prefix)
        self.beside = meta["pair"]["beside"][which]
        self.striking = meta["pair"]["striking"][which]
        self.jaw_site = f.site(rig["skull"], "a")
        self.skull_ends = np.array([[f.site(rig["skull"], "a"), f.site(rig["skull"], "b")]])
        self.head_body = int(m.geom_bodyid[self.head_geom])
        self.hand_bodies = [int(m.geom_bodyid[g]) for g in self.hand_geoms]
        self.knuckles = [f.site(hand, "b") for hand in rig["hands"]]
        # The other end of each hand's bone: the way from it to the knuckles is where the fist points.
        self.hand_roots = [f.site(hand, "a") for hand in rig["hands"]]
        # And each forearm's ends, from the elbow on.
        self.fore_ends = [(f.site(fore, "a"), f.site(fore, "b")) for fore in rig["forearms"]]
        # Each arm's upper arm, forearm and hand, as bodies (`weight_behind_fist`).
        self.arm_parts = [np.array([int(m.site_bodyid[f.site(bone, "a")]) for bone in bones])
                          for bones in zip(rig["upper_arms"], rig["forearms"], rig["hands"])]
        self.shoulders = [f.site(upper, "a") for upper in rig["upper_arms"]]
        self.extra = fe.extra_load(meta)
        # Where a shove lands (`PUSHES`): the chest, as the solo practice's.
        self.chest_body = m.body(f"{prefix}bone{rig['thoracic']}_spine").id
        self.shove_in, self.shove_left, self.shove_force = math.inf, 0, 0.0
        # Whether it is down on the floor, and how long ago it stood up from it (`RISES`; its
        # muscles' strengths are `up` and `down`).
        self.floored, self.up_for = False, math.inf
        # Down, how long it has been on its feet without a break, bent over (`FEET_SECONDS`).
        self.on_feet = 0.0


class PairPractice:
    """Two copies practising against each other (module text): `reset` and
    `step` give both fighters' rows, the first fighter's first."""

    def __init__(self, folder: Path, seed: int, vary: bool = True, punches: bool = True, pay: str = "damage"):
        if not punches:
            raise ValueError("the pair practice is for the punches; practise standing and stepping alone (Practice)")
        if pay not in PAYS:
            raise ValueError(f"pay is one of {PAYS}")
        self.pay = pay
        if STEP_PAY not in STEP_PAYS:
            raise ValueError(f"STEP_PAY is one of {STEP_PAYS}")
        self.step_pay = STEP_PAY
        self.punch_still = PUNCH_STILL
        self.pushes = PUSHES
        self.eyes, self.ends = EYES, ENDS
        # What standing too near the other costs (`CROWDING`).
        self.crowding, self.crowding_room = CROWDING, CROWDING_ROOM
        # Each fighter's place, where its steps' keys send it (`PLACES`).
        self.places = PLACES
        self.tiring, self.tired_arms, self.punch_creep = TIRING, TIRED_ARMS, PUNCH_CREEP
        self.rises, self.start_down = RISES, START_DOWN
        # Their own random numbers too (`START_DOWN`).
        self.rise_rng = np.random.default_rng(seed + 104729)
        # The shoves' own random numbers (`PUSHES`), apart from the keys' and the bodies'.
        self.shove_rng = np.random.default_rng(seed + 7919)
        self.model = mujoco.MjModel.from_xml_path(str(Path(folder) / "pair.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        prefixes = ("", "b_")
        self.sides = [Side(Fighter(Path(folder), m, self.data, prefix, facing))
                      for prefix, facing in zip(prefixes, (1.0, -1.0))]
        f0 = self.sides[0].f
        meta = f0.meta
        self.H = f0.H
        self.rng = np.random.default_rng(seed)
        self.vary = vary
        self.base = {
            "body_mass": m.body_mass.copy(),
            "body_inertia": m.body_inertia.copy(),
            "friction": m.geom_friction.copy(),
        }
        self.K = np.array(meta["stiffness"])
        self.D = np.array(meta["damping"])
        self.up0 = np.array(meta["strength_up"])
        self.down0 = np.array(meta["strength_down"])
        self.fastest = np.array(meta["fastest"])
        self.speeds = [0.0, meta["move_speeds"]["advance"], meta["move_speeds"]["retreat"]]
        self.built_apart = meta["pair"]["built_apart"]
        # Called after each of the engine's steps (1/60 s) inside an action,
        # for the tools that read the copies as often as the engine reads its
        # fighters; nothing else.
        self.on_engine_step = None
        # Called after each physics step (1/240 s), for films in slow motion
        # (`film_punch.py`); nothing else.
        self.on_physics_step = None
        mujoco.mj_resetData(m, self.data)
        for s in self.sides:
            s.f.stand()
        mujoco.mj_forward(m, self.data)
        p = self.data.site_xpos
        rig = meta["rig"]
        self.arm_length = [sum(np.linalg.norm(p[f0.site(b, "b")] - p[f0.site(b, "a")]) for b in (upper, fore, hand))
                           for upper, fore, hand in zip(rig["upper_arms"], rig["forearms"], rig["hands"])]
        # How high the hips and the foot of the neck stand in the stance (body
        # heights), and the ways of lying a try may begin with (`RISES`).
        self.stance_hips, self.stance_neck = (float(f0.own(site)[1]) for site in (f0.pelvis[1], f0.thorax[1]))
        self.lying = None
        if self.rises and self.start_down > 0.0:
            from lying import fighter_joints, lying_pool

            pool = lying_pool(Path(folder))
            self.lying, self.halfway = pool["qpos"], pool["halfway"]
            for s, prefix in zip(self.sides, prefixes):
                names, s.lying_at = fighter_joints(m, prefix)
                if names != [str(name) for name in pool["names"]]:
                    raise RuntimeError(f"{folder}'s ways of lying are another body's: delete lying.npz")
        self.reset()

    # -- the bodies, varied each try ------------------------------------
    def _vary_body(self, s: Side) -> None:
        m, r, vary, f = self.model, self.rng, self.vary, s.f
        scale = r.uniform(0.85, 1.15, len(s.bodies)) if vary else np.ones(len(s.bodies))
        m.body_mass[s.bodies] = self.base["body_mass"][s.bodies] * scale
        m.body_inertia[s.bodies] = self.base["body_inertia"][s.bodies] * scale[:, None]
        strength = (r.uniform(0.85, 1.15) * r.uniform(0.9, 1.1, JOINTS)) if vary else np.ones(JOINTS)
        if vary and self.tired_arms < 1.0:
            for arm in ARM_PLACES:
                strength[arm] *= r.uniform(self.tired_arms, 1.0)
        s.up, s.down = self.up0 * strength, self.down0 * strength
        tight = r.uniform(0.8, 1.2) if vary else 1.0
        T = r.uniform(*fe.MUSCLE_TIMES) if vary else fe.MUSCLE_TIME_DEFAULT
        f.tune(self.K * tight, self.D * tight, T)
        m.geom_friction[s.soles, 0] = r.uniform(*fe.SOLE_GRIP) if vary else self.base["friction"][s.soles[0], 0]
        load = s.extra * (r.uniform(0.5, 1.5) if vary else 1.0)
        if vary:
            load = load + r.normal(0.0, 3.0, JOINTS)
        s.load = load
        s.delay = int(r.integers(0, 3)) if vary else 0

    def apart(self) -> float:
        """How far apart the two fighters' hips stand, in body heights."""
        p = self.data.site_xpos
        return float(p[self.sides[1].f.pelvis[1]][0] - p[self.sides[0].f.pelvis[1]][0]) / self.H

    def reset(self) -> np.ndarray:
        m, d, r = self.model, self.data, self.rng
        for s in self.sides:
            self._vary_body(s)
            for hand in range(2):
                self.arm_strikes(s, hand, False)
        mujoco.mj_resetData(m, d)
        for s in self.sides:
            s.f.stand()
            if self.vary:
                s.f.turn_to(r.normal(0.0, 0.03, JOINTS))
        # The second fighter slid toward the first, its root's x pointing
        # back along the world's, to the try's gap.
        gap = float(r.choice(START_SPACINGS))
        # Some begin lying on the floor (`START_DOWN`).
        self.limit = fe.TRY_SECONDS
        for s in self.sides:
            s.floored, s.up_for, s.on_feet = False, math.inf, 0.0
        if self.lying is not None:
            rising = False
            for s in self.sides:
                s.floored = bool(self.rise_rng.random() < self.start_down)
                if s.floored:
                    halfway = bool(self.rise_rng.random() < START_HALFWAY)
                    rising = rising or halfway
                    ways = self.halfway if halfway else self.lying
                    d.qpos[s.lying_at] = ways[int(self.rise_rng.integers(len(ways)))]
            if any(s.floored for s in self.sides):
                self.limit = RISE_TRY_SECONDS
            if rising or all(s.floored for s in self.sides):
                gap = float(self.rise_rng.uniform(*LYING_APART))
        self.over = False
        d.qpos[self.sides[1].f.root_x] = (self.built_apart - gap) * self.H
        mujoco.mj_forward(m, d)
        d.qfrc_applied[:] = 0.0
        for s in self.sides:
            s.f.load(s.load)
        self.time = 0.0
        self.knocked_out = False
        for s in self.sides:
            # How fast its head turned over each physics step of the try, the
            # blows on it being measured, and what its own landings have
            # earned since its last action (`pay="damage"`).
            s.spins, s.blows, s.owed = [], [], 0.0
            s.activation = None
            # Blows being passed on to the other's head: (struck side, its
            # point, the way, the momentum, the substeps passed).
            s.pushing = []
            s.skull_angle = float(s.f.bone_angle(s.skull_ends)[0])
            s.player = int(r.choice(PLAYERS))
            s.move, s.walk_left, s.walk_forward, s.age = fe.STAND, 0.0, True, 0.0
            s.punch, s.first_after_key = None, False
            s.keys = []
            s.last = np.zeros(ACT, dtype=np.float32)
            self._where_arms_are(s)
            s.knuckles_began = s.knuckles_then
            s.seats, s.seat_speeds, s.seat_wanted = np.zeros(4), np.zeros(4), np.zeros(4)
            if s.f.turns_trunk:
                d.ctrl[s.f.seat_act] = 0.0
            # The first shove of the try (`PUSHES`).
            shoved = self.pushes and self.vary
            s.shove_in = float(self.shove_rng.uniform(*SHOVE_EVERY)) if shoved else math.inf
            s.shove_left, s.shove_force = 0, 0.0
        for k, s in enumerate(self.sides):
            s.phi = self.potential(s)
            # Where it sees the other's jaw from its hips as the try begins
            # (`_after`, a try the other's fall ends).
            s.jaw_began = self.jaw(k) - s.f.own(s.f.pelvis[1])
            s.others_before, s.others_began = None, self.others(k) - s.f.own(s.f.pelvis[1])
            s.place = self.stands_at(k)
            s.called = np.zeros((len(TIRES), 2))
            s.creep = r.uniform(0.0, self.punch_creep) if self.punch_creep > 0.0 else 0.0
        obs = np.stack([self.observe(k, None) for k in range(2)])
        for k, s in enumerate(self.sides):
            s.before, s.others_before = s.f.reading(), self.others(k)
        return obs

    # -- what the practice reads ------------------------------------------
    def other(self, k: int) -> Side:
        return self.sides[1 - k]

    def jaw(self, k: int) -> np.ndarray:
        """Where the other fighter's jaw is, in fighter `k`'s own frame."""
        return self.sides[k].f.own(self.other(k).jaw_site)

    def others(self, k: int) -> np.ndarray:
        """Where each of the other fighter's `fighter_env.BODY_PARTS` is, in
        fighter `k`'s own frame, a row each."""
        return self.sides[k].f.places(self.other(k).f.parts)

    def stands_at(self, k: int) -> float:
        """Where fighter `k` stands along the way it faces, in body heights: its
        hips and the middles of its two feet on average (`PLACES`)."""
        f = self.sides[k].f
        return float((f.own(f.pelvis[1])[0] + f.own(f.feet[0])[0] + f.own(f.feet[1])[0]) / 3.0)

    def keep_place(self, k: int) -> None:
        """Fighter `k`'s place for its next action: moved by the last step's key
        that came over the last one, if any, kept `CROWDING_ROOM` from the other's
        hips, whatever brought it nearer, and within `PLACE_MOST` of where it
        stands; down, where it lies."""
        s, at = self.sides[k], self.stands_at(k)
        walked = [key for key in s.keys if key in (IN_KEY, OUT_KEY)]
        if walked and walked[-1] == IN_KEY:
            s.place = max(s.place, at) + STEP_IN_PLACE
        elif walked:
            s.place = min(s.place, at) - STEP_PLACE
        # (Past each other, neither is in the other's way.)
        apart = self.apart()
        room = apart - self.crowding_room if apart > 0.0 else math.inf
        s.place = at if s.floored else min(max(min(s.place, at + room), at - PLACE_MOST), at + PLACE_MOST)

    def arrived(self, k: int) -> tuple[bool, bool]:
        """Whether fighter `k` stands as far in as its place, or as far back
        (within `PLACE_NEAR`), where a step in, or out, ends."""
        off = self.sides[k].place - self.stands_at(k)
        return off < PLACE_NEAR, off > -PLACE_NEAR

    def observe(self, k: int, before, as_began: bool = False) -> np.ndarray:
        """What fighter `k` sees, the other where it is now, or, `as_began`,
        standing still as it stood from `k`'s hips when the try began."""
        s = self.sides[k]
        trunk = s.f.trunk_seen(s.seats, s.seat_speeds) if s.f.turns_trunk else None
        jaw, others, others_before = self.jaw(k), self.others(k), s.others_before
        if as_began:
            hips = s.f.own(s.f.pelvis[1])
            jaw, others, others_before = hips + s.jaw_began, hips + s.others_began, None
        place_off = s.place - self.stands_at(k) if self.places else 0.0
        seen = s.f.observation(before, s.move, s.age, s.last, jaw, trunk, others, others_before, place_off)
        if self.rises:
            seen[DOWN_SEEN] = float(s.floored)
            lately = 0.0 if s.floored else 0.5 * max(1.0 - s.up_for / STEADY_SECONDS, 0.0)
            seen[OTHER_DOWN_SEEN] = float(self.other(k).floored) + lately
        return seen

    def rise_share(self, s: Side) -> float:
        """How far up off the floor side `s` is, 0 to 1: by how high the foot
        of its neck stands against the stance's, and `RISE_HIPS` of it by how
        high its hips do."""
        hips, neck = s.f.own(s.f.pelvis[1])[1], s.f.own(s.f.thorax[1])[1]
        return float(RISE_HIPS * np.clip(hips / self.stance_hips, 0.0, 1.0)
                     + (1.0 - RISE_HIPS) * np.clip(neck / self.stance_neck, 0.0, 1.0))

    def stands(self, s: Side) -> bool:
        """Whether side `s`, down, stands again (`RISES`), an action later."""
        hips_stand, lean = s.f.own(s.f.pelvis[1])[1] > self.stance_hips - UP_HIPS, abs(s.f.leans()[1])
        s.on_feet = s.on_feet + ACTION_SECONDS if hips_stand and lean < FEET_LEAN else 0.0
        # (Half an action's slack for the sum's rounding.)
        return bool(hips_stand and (lean < UP_LEAN or s.on_feet > FEET_SECONDS - 0.5 * ACTION_SECONDS))

    def reach(self, s: Side, hand: int) -> float:
        r = s.f.reading()
        return float(r["fists"][hand][0] - r["hips"][0])

    def straightness(self, s: Side, hand: int) -> float:
        p = self.data.site_xpos
        return float(np.linalg.norm(p[s.knuckles[hand]] - p[s.shoulders[hand]]) / self.arm_length[hand])

    def potential(self, s: Side) -> float:
        """The punches' shaping potential (`fighter_env.PUNCH_SHAPE`), none when
        punches are paid by their damage. Paid with the damage too (run
        pay_guide, 2026-12-14), it taught the copy's punches faster, 23% of
        them landing in pairs and turning heads 187 rad/s a fighter-minute
        where the damage's alone did 12% and 95, but taught them to the copy:
        straightened to their full length, as it pays, they turned heads 44
        rad/s a fighter-minute in the engine, the damage's alone 93 (the
        copy's arm moves otherwise than the engine's at its full length,
        `replay.py --blows`)."""
        punch = s.punch
        if self.pay != "speed" or punch is None or punch.proper_done or punch.landed_after is not None:
            return 0.0
        return fe.PUNCH_SHAPE * self.straightness(s, punch.hand)

    def arm_strikes(self, s: Side, hand: int, striking: bool) -> None:
        """Arm `hand` of side `s` meets the other fighter (striking) or
        nothing of it (held beside its fighter)."""
        m = self.model
        contype, conaffinity = s.striking if striking else s.beside
        m.geom_contype[s.arm_geoms[hand]] = contype
        m.geom_conaffinity[s.arm_geoms[hand]] = conaffinity
        # MuJoCo passes over two bodies whose geoms, all together, cannot
        # touch, by what the model set as it loaded (`body_contype`, the OR of
        # its geoms', and `body_conaffinity`): set only on the geoms, a
        # punching fist went through the other's head 152 times in 80 s and
        # never landed (run pair20b, 2026-12-14; the user saw it in the film).
        for b in s.arm_bodies[hand]:
            geoms = s.body_geoms[b]
            m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[geoms])
            m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[geoms])

    def knuckles_reach(self, s: Side, hand: int, o: Side) -> float:
        """How far side `s`'s knuckles are from side `o`'s head's skin, in
        metres (the head's capsule)."""
        m, d = self.model, self.data
        g = o.head_geom
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2]
        half = float(m.geom_size[g][1])
        a, b = d.geom_xpos[g] - half * axis, d.geom_xpos[g] + half * axis
        point = d.site_xpos[s.knuckles[hand]]
        along = float(np.clip((point - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-12), 0.0, 1.0))
        return float(np.linalg.norm(point - (a + along * (b - a)))) - float(m.geom_size[g][0])

    def touching(self, geom: int, others) -> bool:
        d = self.data
        n = d.ncon
        if n == 0:
            return False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        return bool(np.any(((g1 == geom) & np.isin(g2, others)) | (np.isin(g1, others) & (g2 == geom))))

    def _seat_step(self, s: Side) -> None:
        dt = 4 * self.model.opt.timestep
        step = np.clip(s.seat_wanted - s.seats, -fe.SEAT_SPEED * dt, fe.SEAT_SPEED * dt)
        change = step / dt - s.seat_speeds
        most = fe.SEAT_PICKUP * dt
        too_fast = np.abs(change) > most
        step = np.where(too_fast, (s.seat_speeds + np.sign(change) * most) * dt, step)
        s.seat_speeds = step / dt

    def _where_arms_are(self, s: Side) -> None:
        """Where side `s`'s knuckles and its arms' parts are, which a landing is
        measured from (`FIST_WAY`: the physics step's beginning, else the engine
        step's)."""
        d = self.data
        s.knuckles_then = [d.site_xpos[k].copy() for k in s.knuckles]
        s.arm_then = [d.xipos[parts].copy() for parts in s.arm_parts]

    # -- an action ------------------------------------------------------
    def step(self, actions: np.ndarray):
        """Plays one action of each fighter (`actions`, 2 rows of 20); gives
        what each sees next, its pay, whether it fell, whether its try ran
        out (the time limit, or the other's fall), and its info."""
        m, d = self.model, self.data
        actions = np.asarray(actions, dtype=np.float32)
        sides = self.sides
        aims = [s.f.aims(a) for s, a in zip(sides, actions)]
        hips_before = [s.f.own(s.f.pelvis[1]) for s in sides]
        bodies_before = [self.body_x(k) for k in range(2)]
        tally = [{"effort": 0.0, "guard": 0.0, "unasked": 0.0, "proper": 0.0, "tiring": 0.0} for _ in sides]
        steps = 0
        h = m.opt.timestep
        strengths = [(s.up, s.down) for s in sides]
        for sub in range(STEPS_PER_ACTION):
            self._push_blows()
            for s in sides:
                if s.shove_force != 0.0:
                    d.xfrc_applied[s.chest_body, 0] += s.shove_force
            for s, a, aim in zip(sides, actions, aims):
                f = s.f
                if sub == s.delay:
                    f.set_aims(aim)
                    f.set_toes(a)
                    if f.turns_trunk:
                        s.seat_wanted = f.seat_aims(a)
                if f.turns_trunk:
                    if sub % 4 == 0:
                        self._seat_step(s)
                    s.seats = s.seats + s.seat_speeds * h
                    d.ctrl[f.seat_act] = s.seats
                shares = strength_shares(f.speeds() / self.fastest, f.speed_strength_joints)
                if s.activation is None:
                    f.begin_answering(s.up, s.down)
                wanted = f.asked()
                s.activation = fe.switch_muscles(s.activation, wanted, s.up, s.down, h, s.switching)
                shares = shares * s.activation.reshape(-1)
                f.set_strength(s.up * shares[:JOINTS], s.down * shares[JOINTS:])
            step_physics(m, d, [s.f for s in sides], strengths)
            if self.on_physics_step is not None:
                self.on_physics_step()
            for s in sides:
                angle = float(s.f.bone_angle(s.skull_ends)[0])
                s.spins.append(float(fe.wrap(angle - s.skull_angle)) / h)
                s.skull_angle = angle
            for k, s in enumerate(sides):
                punch = s.punch
                if punch is None or punch.landed_after is not None:
                    continue
                if self.knuckles_reach(s, punch.hand, self.other(k)) <= FIST_REACH:
                    p = d.site_xpos[s.knuckles[punch.hand]]
                    moved = p - s.knuckles_then[punch.hand]
                    speed = float(np.linalg.norm(moved)) / (h if FIST_WAY else h * (sub % 4 + 1))
                    if speed <= LANDING_SPEED:
                        continue
                    along = lambda way: float(moved @ way) / max(float(np.linalg.norm(moved) * np.linalg.norm(way)), 1e-12)  # noqa: E731
                    straight = along(p - d.site_xpos[s.hand_roots[punch.hand]])
                    if FIST_WAY and straight <= 0.0:
                        continue
                    elbow, wrist = s.fore_ends[punch.hand]
                    punch.landed_straight = min(straight, along(d.site_xpos[wrist] - d.site_xpos[elbow]))
                    punch.landed_speed = speed
                    punch.landed_after = punch.age
                    punch.landed_weight = self.weight_behind_fist(s, punch.hand, moved)
                    self._start_blow(s, self.other(k), punch, moved)
                    if LANDED_ARM_PASSES:
                        self.arm_strikes(s, punch.hand, False)
                    if self.pay in ("damage", "rock", "hard", "cube"):
                        # Measured from this engine step's first physics step.
                        o = self.other(k)
                        o.blows.append((len(o.spins) - 1 - sub % 4, s, punch))
            if self.pay in ("damage", "rock", "hard", "cube"):
                self._measure_blows()
            if FIST_WAY or sub % 4 == 3:
                for s in sides:
                    self._where_arms_are(s)
            if sub % 4 == 3:
                # A step of the engine (1/60 s) has played: what its practice
                # reads each step, and the players' keys.
                steps += 1
                if self.on_engine_step is not None:
                    self.on_engine_step()
                for k, s in enumerate(sides):
                    self._engine_step(k, s, tally[k])
        out = self._after(actions, hips_before, tally, max(steps, 1), bodies_before)
        self._shoves()
        return out

    def _shoves(self) -> None:
        """After an action: a shove under way counts down, and a new one comes
        when its time does (`PUSHES`), to push through the next actions."""
        if not (self.pushes and self.vary):
            return
        for s in self.sides:
            if s.shove_left > 0:
                s.shove_left -= 1
                if s.shove_left == 0:
                    s.shove_force = 0.0
            s.shove_in -= ACTION_SECONDS
            if s.shove_in <= 0.0:
                s.shove_in = float(self.shove_rng.uniform(*SHOVE_EVERY))
                s.shove_left = SHOVE_ACTIONS
                way = -1.0 if self.shove_rng.random() < 0.5 else 1.0
                s.shove_force = way * float(self.shove_rng.uniform(*SHOVE_FORCE))

    def weight_behind_fist(self, s: Side, hand: int, moved: np.ndarray) -> float:
        """The weight behind side `s`'s fist of `hand`, its knuckles having
        moved `moved` since `_where_arms_are` (`ARM_WEIGHT`), as the
        engine's (`World::weight_behind_fist`) over its substep: each of the
        arm's upper arm, forearm and hand moved through that time along the
        fist's way, by its mass, over the knuckles' own move that way, no less
        than the hand's mass and no more than the arm's."""
        way = np.array([moved[0], 0.0, moved[2]])
        fist = float(np.linalg.norm(way))
        if not ARM_WEIGHT or fist < 1e-9:
            return PUNCH_WEIGHT[hand]
        parts = s.arm_parts[hand]
        masses = self.model.body_mass[parts]
        carried = float(masses @ ((self.data.xipos[parts] - s.arm_then[hand]) @ (way / fist)))
        return float(np.clip(carried / fist, masses[-1], masses.sum()))

    def _start_blow(self, s: Side, o: Side, punch: Punch, moved: np.ndarray) -> None:
        """The blow of side `s`'s punch landing on side `o`'s head
        (`weight_behind_fist`): the momentum that leaves the weight behind the fist
        and the head going on together along the fist's way, less what the
        touch gave this physics step, to be passed over `BLOW_SECONDS`."""
        m, d = self.model, self.data
        way = np.array([moved[0], 0.0, moved[2]])
        if np.linalg.norm(way) < 1e-9:
            return
        way /= np.linalg.norm(way)
        at = d.site_xpos[s.knuckles[punch.hand]].copy()
        head = o.head_body
        middle = d.xipos[head]
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, head, velocity, 0)
        spin, origin_speed = velocity[:3], velocity[3:]
        place_speed = origin_speed + np.cross(spin, at - d.xpos[head])
        closing = punch.landed_speed - float(place_speed @ way)
        lever = at - middle
        arm = lever[2] * way[0] - lever[0] * way[2]
        inertia = float(m.body_inertia[head][1])
        struck_inverse = 1.0 / float(m.body_mass[head]) + arm * arm / inertia
        # What the touch already gave the head along the way this step.
        given = 0.0
        force = np.zeros(6)
        for c in range(d.ncon):
            con = d.contact[c]
            if {con.geom1, con.geom2} == {s.hand_geoms[punch.hand], o.head_geom}:
                mujoco.mj_contactForce(m, d, c, force)
                world = con.frame.reshape(3, 3).T @ force[:3]
                # The force geom2 feels from geom1, counted on the head.
                on_head = world if con.geom2 == o.head_geom else -world
                given += float(on_head @ way) * m.opt.timestep
        momentum = max(closing, 0.0) / (1.0 / punch.landed_weight + struck_inverse) - given
        if momentum > 0.0:
            s.pushing.append((o, punch.hand, at, way, momentum, 0))

    def _push_blows(self) -> None:
        """Each blow under way passes this physics step's share of its
        momentum to the struck head at the knuckles, along the fist's way, and
        the same back to the punching hand (`land_fist_blows`)."""
        m, d = self.model, self.data
        h = m.opt.timestep
        d.xfrc_applied[:] = 0.0
        for s in self.sides:
            going = []
            for o, hand, at, way, momentum, done in s.pushing:
                t0, t1 = done * h, min((done + 1) * h, BLOW_SECONDS)
                share = 0.5 * (math.cos(math.pi * t0 / BLOW_SECONDS) - math.cos(math.pi * t1 / BLOW_SECONDS))
                force = way * momentum * share / h
                for body, push in ((o.head_body, force), (s.hand_bodies[hand], -force)):
                    d.xfrc_applied[body, :3] += push
                    d.xfrc_applied[body, 3:] += np.cross(at - d.xipos[body], push)
                if t1 < BLOW_SECONDS:
                    going.append((o, hand, at, way, momentum, done + 1))
            s.pushing = going

    def _measure_blows(self) -> None:
        """Each blow measured in full (`BLOW_SPAN` physics steps on) is paid to
        the fighter whose punch it was, by the damage it did; one past a
        knockout's ends the try (`_after`)."""
        for o in self.sides:
            waiting = []
            for start, s, punch in o.blows:
                if len(o.spins) < start + BLOW_SPAN:
                    waiting.append((start, s, punch))
                    continue
                turn = blow_turn(o.spins, start)
                punch.head_turn = turn
                share = {"rock": rock_share, "hard": hard_share, "cube": cube_share}.get(self.pay, damage_share)
                punch.landing_paid = fe.LANDING_PAY * share(turn, punch.landed_after) * straight_share(punch.landed_straight)
                s.owed += punch.landing_paid
                if turn >= KNOCKOUT_TURN:
                    self.knocked_out = True
            o.blows = waiting

    def tire(self, s: Side, free: int | None) -> float:
        """How much of its arms' muscles a fighter tires a second now, the arm
        `free` left out, and their units called up over a step of the engine
        (`TIRING`; `MuscleGroup::work`, whose units already tired it leaves
        out)."""
        f = s.f
        torque = (self.data.actuator_force[f.servo] + self.data.actuator_force[f.speed_act])[TIRES] / f.max_torque[TIRES]
        speed = f.speeds()[TIRES] / TIRE_FASTEST
        ways = np.clip(np.stack([speed, -speed], axis=-1), 0.0, 1.0)
        strength = np.maximum((1.0 - ways) / (1.0 + ways / fe.HILL_CURVATURE), LEAST_STRENGTH)
        load = np.minimum(np.maximum(np.stack([torque, -torque], axis=-1), 0.0) / strength, 1.0)
        tiring = (TIRE_RATES[:, None] * (1.0 + (FAST_FATIGUE - 1.0) * ways) * s.called).sum(-1)
        s.called = s.called + CALLED_UP * (load - s.called) / 60.0
        if free is not None:
            tiring = np.delete(tiring, slice(3 * free, 3 * free + 3))
        return float(tiring.sum())

    def _engine_step(self, k: int, s: Side, tally: dict) -> None:
        d, f = self.data, s.f
        now = [d.site_xpos[q].copy() for q in s.knuckles]
        speeds = [float(np.linalg.norm(q - then)) / (4 * self.model.opt.timestep) for q, then in zip(now, s.knuckles_began)]
        s.knuckles_began = now
        punch = s.punch
        hand = punch.hand if punch is not None else None
        if punch is not None and punch.age < fe.PUNCH_EFFORT_FREE:
            tally["effort"] += f.effort(ARM_PLACES[1 - hand] + NECK_AND_HEAD)
        else:
            tally["effort"] += f.effort()
        tally["tiring"] += self.tire(s, hand if punch is not None and punch.age < PUNCH_TIRES_FREE else None)
        offs = f.guard_off()
        tally["guard"] += sum(max(0.0, off - f.meta["guard_room_m"]) for side, off in enumerate(offs) if side != hand)
        for side in range(2):
            straight = self.straightness(s, side)
            past = min(max((straight - fe.UNASKED_REACH) / (1.0 - fe.UNASKED_REACH), 0.0), 1.0)
            if side == hand:
                if not punch.thrown and straight > fe.PUNCH_THROWN:
                    punch.thrown = True
                elif punch.thrown and straight < fe.PUNCH_BENT_BACK:
                    punch.bent_back = True
                if punch.bent_back:
                    tally["unasked"] += past
            else:
                tally["unasked"] += past
        if punch is not None and not punch.proper_done:
            punch.fastest = max(punch.fastest, speeds[hand])
            if punch.landed_after is not None or self.straightness(s, hand) > fe.PROPER_REACH:
                punch.proper_done = True
                if self.pay == "speed":
                    fist = d.site_xpos[s.knuckles[hand]][2] / self.H
                    off = (fist - self.jaw(k)[1]) * fe.METRES / fe.PROPER_AIM
                    tally["proper"] += fe.PROPER_PUNCH_PAY * landing_share(punch.fastest, punch.age) * math.exp(-off * off)
        # The player's key on this step of the engine, if one comes.
        every = {PACED: PACED_EVERY, MASHING: MASH_EVERY}.get(s.player, MOVE_EVERY)
        if s.player != IDLE and self.rng.integers(every) == 0:
            fallen = self.other(k).floored
            key = drawn_key(s.player, int(self.rng.integers(10)), self.apart(), fallen)
            if s.player == MASHING:
                # Not before the last is over.
                stepping = s.walk_left > (PLACE_WALK_SECONDS - WALK_SECONDS if self.places else 0.0)
                if stepping if key in (IN_KEY, OUT_KEY) else s.punch is not None:
                    key = NO_KEY
            # (Nothing for a fighter that is down to do but rise, and no punch at one: `RISES`.)
            spared = fallen and not HIT_THE_FALLEN and key in (JAB_KEY, CROSS_KEY)
            if key != NO_KEY and not s.floored and not spared:
                s.keys.append(key)

    def body_x(self, k: int) -> float:
        """Fighter `k`'s whole body's centre of mass along the way it faces, in
        body heights: what `STEP_PAY` "body" pays a step by."""
        s = self.sides[k]
        mass = self.model.body_mass[s.bodies]
        return float(mass @ self.data.xipos[s.bodies, 0] / mass.sum()) * s.f.facing / self.H

    def _after(self, actions, hips_before, tally, steps, bodies_before):
        d = self.data
        self.time += ACTION_SECONDS
        broke = not np.all(np.isfinite(d.qpos))
        fell = [s.f.fallen() or broke for s in self.sides]
        was_down, rose, went = [s.floored for s in self.sides], [False, False], [False, False]
        if self.rises:
            for k, s in enumerate(self.sides):
                low, fell[k] = fell[k], broke
                if s.floored:
                    rose[k] = not broke and self.stands(s)
                    if rose[k]:
                        s.floored, s.up_for, s.on_feet = False, 0.0, 0.0
                else:
                    s.up_for += ACTION_SECONDS
                    if low:
                        # A fall, unless it had only just stood up.
                        fell[k] = fell[k] or s.up_for >= STEADY_SECONDS
                        s.floored = went[k] = True
        pays, infos = [], []
        # How much nearer than `CROWDING_ROOM` the two stand, both on their feet.
        crowd = 0.0 if any(was_down) else max(0.0, self.crowding_room - self.apart())
        for k, (s, action) in enumerate(zip(self.sides, actions)):
            hips = s.f.own(s.f.pelvis[1])
            speed = (hips[0] - hips_before[k][0]) / ACTION_SECONDS * self.H
            body_speed = (self.body_x(k) - bodies_before[k]) / ACTION_SECONDS * self.H
            punch = s.punch
            # By the damage, what its landings earned as their blows were
            # measured (`_measure_blows`), even a punch's that is over.
            paid, s.owed = s.owed, 0.0
            if punch is not None:
                if self.pay == "speed" and punch.landed_after is not None and punch.landing_paid is None:
                    punch.landing_paid = fe.LANDING_PAY * landing_share(punch.landed_speed, punch.landed_after)
                    paid += punch.landing_paid
                out = self.reach(s, punch.hand) - punch.guard
                if punch.landing_paid is not None and punch.set_off and out < fe.FIST_SET_OFF and not punch.back_paid:
                    punch.back_paid = True
                    paid += punch.landing_paid * fe.BACK_PAY * back_share(punch.age + ACTION_SECONDS - punch.landed_after)
                task = paid + (math.exp(-4.0 * speed**2) if self.punch_still else 1.0)
            else:
                stepped = body_speed if self.step_pay == "body" else speed
                task = paid + math.exp(-4.0 * (stepped - self.speeds[s.move]) ** 2)
            off = s.place - self.stands_at(k)
            if self.places:
                task = paid + place_share(off, punch is not None)
            weights = np.ones(JOINTS)
            if s.first_after_key:
                weights[:] = 0.0
            elif punch is not None:
                weights[ARM_PLACES[punch.hand]] = 0.0
                weights[TRUNK_PLACES + LEG_PLACES] = fe.PUNCH_BODY_JUMP
            jump = float(np.mean(weights * (action[:JOINTS] - s.last[:JOINTS]) ** 2))
            t = tally[k]
            if s.f.toes_act is not None:
                # The toes' muscles priced as the other joints': the legs' weight, their work besides.
                jump += float(weights[LEG_PLACES[0]] * np.sum((action[fe.TOES] - s.last[fe.TOES]) ** 2) / JOINTS)
                t["effort"] += steps * s.f.toes_effort(action)
            # How far its face is off the other's as the action ends (`EYES`).
            eyes = s.f.eyes_off(self.jaw(k))
            ends = s.f.past_ends()
            pay = (task + t["proper"] - fe.EFFORT_COST * t["effort"] / steps - fe.GUARD_COST * t["guard"] / steps
                   - fe.UNASKED_PUNCH_COST * t["unasked"] / steps - fe.AIM_JUMP_COST * jump - self.eyes * eyes
                   - self.ends * ends - self.crowding * crowd - self.tiring * t["tiring"] / steps)
            if was_down[k]:
                # Down, for how far up it is: where its hands, its face and its joints are is its own
                # business.
                task = paid + RISE_PAY * self.rise_share(s)
                pay = task - RISE_EFFORT * t["effort"] / steps - RISE_JUMP * jump
            if broke:
                pay = 0.0
            s.last = action.copy()
            # `paid` is the punch's landing and coming-back pay within `task`,
            # `unasked` the straight arms' cost before its price: for
            # `pay_breakdown.py`, which weighs a punch's parts.
            info = {"task": task, "effort": t["effort"] / steps, "guard": t["guard"] / steps, "jump": jump,
                    "speed": speed, "body_speed": body_speed, "move": s.move, "proper": t["proper"], "landed": 0.0, "landing_speed": 0.0,
                    "punched": 0.0, "guard_hit": 0.0, "guard_hit_speed": 0.0, "paid": paid,
                    "unasked": t["unasked"] / steps, "head_turn": 0.0, "landing_weight": 0.0, "eyes": eyes, "ends": ends,
                    "down": float(was_down[k]), "rose": float(rose[k]), "crowd": crowd,
                    "place_off": abs(off) if self.places else 0.0, "tiring": t["tiring"] / steps, "straight": 0.0}
            if punch is not None and punch.landing_paid is not None and not getattr(punch, "counted", False):
                punch.counted = True
                info["landed"], info["landing_speed"] = 1.0, punch.landed_speed
                info["head_turn"] = getattr(punch, "head_turn", 0.0)
                info["landing_weight"] = punch.landed_weight
                info["straight"] = punch.landed_straight
            pays.append(pay)
            infos.append(info)
        for k, (s, info) in enumerate(zip(self.sides, infos)):
            self.keep_place(k)
            self._next_move(s, info, self.arrived(k))
        for s, now in zip(self.sides, went):
            if s.floored:
                # Down, it is asked to stand, with no step and no punch under way.
                if s.punch is not None:
                    self.arm_strikes(s, s.punch.hand, False)
                s.punch, s.walk_left, s.move, s.first_after_key = None, 0.0, fe.STAND, False
                s.age = 0.0 if now else s.age
        # A knockout ends the try for both as a time limit does, as the
        # engine's pairs end it (`pairs.rs`).
        out_of_time = self.knocked_out or self.time >= self.limit
        ended = broke if self.rises else any(fell)
        ran_out = [(ended and not fell[k]) or (out_of_time and not (self.rises and fell[k])) for k in range(2)]
        # Whether both begin again (a fighter's fall alone ends only its own try with `RISES`).
        self.over = ended or out_of_time
        obs = np.zeros((2, OBS), dtype=np.float32)
        for k, s in enumerate(self.sides):
            phi = 0.0 if fell[k] else self.potential(s)
            shaping = fe.SHAPE_GAMMA * phi - s.phi
            s.phi = phi
            pays[k] += shaping
            infos[k]["shaping"] = shaping
            if self.rises:
                # Fallen too, it goes on from where it lies, and the other is seen where it is.
                if not broke:
                    obs[k] = self.observe(k, s.before)
            elif not fell[k]:
                # A try ended by the other's fall is valued on from what this
                # fighter sees with the other standing as it did when the try
                # began (the learner values a try out of time from its last
                # sight), since against one who stands is how it goes on. Seen
                # down on the floor, the other's jaw lay where no moment of
                # practice had shown it, the value put on it drifted, and fed
                # back, it took the pay a moment to -156 within 7 minutes (run
                # pair20, 2026-12-14). Seen where it was as the action began,
                # already falling, it did the same more slowly: such a moment
                # is followed only by itself, so that what is wrong in its
                # value comes back a hundredfold (`gamma` 0.99), and after 11
                # million samples the critic put -2,350 on those ends, +40 on
                # the tries out of time, and the AI stopped learning (runs
                # spine5_ends and spine5_ctl, 2026-12-20).
                obs[k] = self.observe(k, s.before, as_began=fell[1 - k])
        if not ended and not self.knocked_out:
            for k, s in enumerate(self.sides):
                s.before, s.others_before = s.f.reading(), self.others(k)
        return obs, np.array(pays, dtype=np.float32), np.array(fell), np.array(ran_out), infos

    def _next_move(self, s: Side, info: dict, arrived: tuple[bool, bool]) -> None:
        """The punch under way goes on or is over, and the keys that came over
        the action take effect, as the engine's AI fighters take them
        (`World::follow_punch`, `World::choose_move`): a punch's key starts
        its punch, a step's key a walk, which goes before a punch under way
        and, with places, ends as the fighter has `arrived`."""
        s.first_after_key = False
        punch = s.punch
        if punch is not None:
            punch.age += ACTION_SECONDS
            out = self.reach(s, punch.hand) - punch.guard
            if punch.set_off:
                over = out < fe.FIST_SET_OFF
            else:
                punch.set_off = out > fe.FIST_SET_OFF
                over = not punch.set_off and punch.age > fe.PUNCH_WAITS
            if over:
                s.punch = None
                self.arm_strikes(s, punch.hand, False)
        s.walk_left = max(s.walk_left - ACTION_SECONDS, 0.0)
        keys, s.keys = s.keys, []
        punched = [key for key in keys if key in (JAB_KEY, CROSS_KEY)]
        walked = [key for key in keys if key in (IN_KEY, OUT_KEY)]
        if punched and s.punch is not None and s.punch.age < PUNCH_GOES_OUT - 1e-6:
            # The next punch waits for the one going out.
            s.keys, punched = punched[-1:], []
        if walked:
            s.walk_left = PLACE_WALK_SECONDS if self.places else WALK_SECONDS
            s.walk_forward = walked[-1] == IN_KEY
        if self.places and arrived[0 if s.walk_forward else 1]:
            s.walk_left = 0.0
        was = s.move
        if punched:
            hand = 0 if punched[-1] == JAB_KEY else 1
            if s.punch is not None:
                self.arm_strikes(s, s.punch.hand, False)
            s.punch = Punch(hand, self.reach(s, hand))
            self.arm_strikes(s, hand, True)
            s.place -= s.creep
            s.move, s.age, s.first_after_key = (JAB if hand == 0 else CROSS), fe.PUNCH_CLOCK_START, True
            info["punched"] = 1.0
            return
        # (With places, a step in with no room to go leaves a punch alone.)
        if walked and s.punch is not None and s.walk_left > 0.0:
            self.arm_strikes(s, s.punch.hand, False)
            s.punch = None
        if s.punch is not None:
            s.age += ACTION_SECONDS
            return
        s.move = (fe.ADVANCE if s.walk_forward else fe.RETREAT) if s.walk_left > 0.0 else fe.STAND
        # (A walk still short of its place after one stride begins another: `STEP_IN_PLACE`.)
        again = s.walk_left > 0.0 and s.age + ACTION_SECONDS >= WALK_SECONDS - 1e-6
        s.age = 0.0 if s.move != was or walked or again else s.age + ACTION_SECONDS


INFO_NAMES = ("task", "effort", "guard", "jump", "speed", "move", "proper", "landed", "landing_speed", "punched",
              "guard_hit", "guard_hit_speed", "shaping", "head_turn", "landing_weight", "body_speed", "eyes", "ends",
              "down", "rose", "crowd", "place_off", "tiring", "straight")


class PairList:
    """`PairGpu`'s interface over `PairPractice` worlds on the CPU, one at a
    time (`test_pair_gpu.py --stats`), two rows each (the first fighter's,
    then the second's): `len(seeds)` rows, the world of rows 2k and 2k + 1
    seeded by seeds[2k]."""

    def __init__(self, folder: Path, seeds, vary: bool = True, punches: bool = True, info=INFO_NAMES, pay: str = "damage"):
        if len(seeds) % 2:
            raise ValueError("pairs need an even number of rows")
        self.worlds = [PairPractice(Path(folder), int(seeds[k]), vary, punches, pay) for k in range(0, len(seeds), 2)]
        self.n = len(seeds)
        self.info_names = list(info)

    def reset(self) -> np.ndarray:
        return np.concatenate([w.reset() for w in self.worlds])

    def step(self, actions: np.ndarray):
        n = self.n
        obs = np.zeros((n, OBS), dtype=np.float32)
        final = np.zeros((n, OBS), dtype=np.float32)
        pay = np.zeros(n, dtype=np.float32)
        fell = np.zeros(n, dtype=bool)
        out = np.zeros(n, dtype=bool)
        infos = np.zeros((n, len(self.info_names)), dtype=np.float32)
        for w, world in enumerate(self.worlds):
            rows = slice(2 * w, 2 * w + 2)
            o, r, f, t, info = world.step(actions[rows])
            pay[rows], fell[rows], out[rows] = r, f, t
            infos[rows] = [[i[name] for name in self.info_names] for i in info]
            if world.over:
                final[rows] = o
                o = world.reset()
            obs[rows] = o
        return obs, pay, fell, out, final, infos
