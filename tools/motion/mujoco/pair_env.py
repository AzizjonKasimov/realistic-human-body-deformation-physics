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
  punch meets a guard here, but for the arms of one who blocks (`BLOCKS`,
  `ppo.py --blocks`), which stop what meets them. Legs pass the other fighter, but
  for those that kick (`KICKS`, `ppo.py --kicks`). While one of the two is down, all
  of them passes all of the other, but for strikes, until they are clear again.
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
from fighter_env import (ACT, ACTION_SECONDS, ARM, ARM_PLACES, BLOCKING, CROSS, JAB, JOINTS, KICKING, LEG_PLACES, NECK_AND_HEAD,
                         OBS, STEPS_PER_ACTION, TRUNK_PLACES, Fighter, Punch, back_share, landing_share, step_physics,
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
# Whether the fighters kick (`ppo.py --kicks`): a sixth key, at which a fighter strikes with his legs,
# whichever of them and however he likes. The AI finds its strikes by itself, shown none, paid for the
# damage they do (the user, 2027-01-01: "just allow AI to find the good strikes by itself ... just give
# a reward for the amount of damage dealt to body or head by the legs"). From the key until both feet are
# down again his legs meet the other's body and head, and from a landing on his thighs too
# (`build_model.PAIR_BITS`, `PairPractice.leg_meets`): each part of them once it is clear of them, since
# legs pass what they meet then. Met while it lay in them, his thigh threw
# the leg out the way it had come from: kicks "pushed" with -526 N s on average (2026-12-31).
# (The engine has its parts pass so, `World::note_passing_parts`.) The players draw the key too
# (`drawn_key`), and two of the players a try draws from are kickers: they keep the
# distance a kick is for, nearer than `KICK_FAR` and farther than `KICK_NEAR` (hips to
# hips, in body heights), and kick as soon as the last blow is over.
KICKS = False
KICKER = 5
PLAYERS_KICKING = np.array([RANDOM, MASHING, MASHING, PRESSING, PACED, PACED, KICKER, KICKER, IDLE])


# Whether the fighters block (`ppo.py --blocks`): a seventh key, held, for as long as which his arms stop what meets them
# (the user, 2027-01-01: "use the arms to defend against the punches", "I actually meant to have a button for
# blocking"). The other's fist lands on the arm it comes to before his head (`PairPractice.guard_met`) and does the head
# nothing, and the legs of a kick press on his arms (`build_model.PAIR_BITS`, "guard"). At all other times his arms stop
# nothing (`mover::Stands`). A fist or a part of a leg meets an arm once it has been clear of it, as all else here
# does (`KICKS`). Where a hand belongs nobody tells him: every hit costs him what it does to him
# (`HIT_COST`), and so he finds it himself. He holds his ground meanwhile: his place is where he stood as the key came.
# One of the players a try draws from holds it most of the time, and strikes now and then (`drawn_key`).
BLOCKS = False
BLOCKER = 6
# How long a player holds it, in seconds, by the pick that drew it.
BLOCK_HELD = np.array([0.5, 3.0, 1.0, 2.0, 0.7, 2.5, 1.4, 0.9, 1.7, 1.2])
# What his arms stop hurts them (`HURTS`): a blow that drives `ARM_FULL` joules into one leaves it a share of 1/e of what it
# could give beyond the least it always can (`ARM_LEAST`), and that comes back by as much in `ARM_RECOVERS` seconds. So arms
# that are hit again and again sink, and nobody can stand behind them for a whole fight. An estimate: that arms and hands are
# hurt by blocking is known (Gesslein et al. 2021, doi:10.1177/2325967120973996), how much strength a blow costs them is not.
ARM_FULL, ARM_RECOVERS, ARM_LEAST = 200.0, 6.0, 0.15
# And a kick is felt through them (the user, 2027-01-02: "I want kicks to have some effect even with a block, but block still
# should help to some extent"): this share of what they stop of it, and no more than so many joules, goes on into the belly and
# the chest they lie on, and hurts him, and costs and earns, as a kick there does (the engine's `guard::KICK_THROUGH`, which
# says why so much). A kick has touched him once it has landed, or has driven more than `KICK_TOUCHES` joules into them.
KICK_THROUGH, KICK_THROUGH_MOST, KICK_TOUCHES = 0.4, 90.0, 1.0
# Whether the AI picks the arm of each punch itself (`ppo.py --one-punch`; the user, 2027-01-01: "merge jab and cross buttons and
# just allow AIs to punch with whichever arm is convenient at the moment"), by the last number of what it
# does (`fighter_env.ARM`) as a punch's key takes effect, whichever of the two keys it was.
ONE_PUNCH = False


# Players who hold a step's key, to walk on and on, and press everything else meanwhile, and change their mind when they like,
# wherever the other stands: as people do (the user, 2027-01-02: "when hold left button to walk towars the oponent and then
# would press punch then it often would not punch"). The players of before pressed one key at a time and mostly waited until what
# it asked for was over. Ubisoft's simulated characters became quick to answer by practising with a player who moves the stick
# at random and hard (DReCon, Bergamin et al. 2019).
HOLDER, HOLD_EVERY = 7, 30
# Whether they strike too, or only walk, in and out and into the other (`ppo.py --walk-school`).
HOLDER_STRIKES = True
# A step's key held for this many actions, 0.27 s, is no tap any more, which takes one step: from then on his place lies
# `PLACE_MOST` ahead of him the way he goes until it is let go, and then he stops `STOPS_IN` on (`World::walks_on`).
TAP_ACTIONS, STOPS_IN = 8, 0.08
# From how near, hip to hip in body heights, one who only stands gives way to one who walks into him, chest to chest then, by a
# step back, as if its key had come (`World::pushed`): so who walks on into the other pushes him (the user, 2027-01-02: "when I
# keeep coming towarsds the opponent then my character can start pushing the oponent with its weight"). Left to his own balance
# he braced himself, and was moved 15 cm in two seconds, where he goes back 96 now; and a learner that learned nothing but to be
# walked into leaned far back with a leg straight up (run pushed_a).
PUSHED_FROM = 0.28
# What an action of walking on pays at the speed asked, in metres a second, in and out (`ppo.py --walk-pay`), in place of what
# standing in one's place does: by how fast his hips and feet go on average, no more for going faster, and as much less the
# wrong way. People walk at 1.4 m/s. (Paid half as much again for 1.5 times that, he ran bent low with his hands at his belly, and
# toppled who stood in his way: run walk_a, 2027-01-02.)
WALK_PAY, WALK_SPEEDS, WALK_MOST = 0.0, (1.4, 1.2), 1.0
# How near the other's hips one step in takes a fighter, in body heights, where a cross still lands, unless he stands there, or
# nearer, already (within `PLACE_AT`): a second step, or a step's key held, goes on into him (`one_ai::PLACE_ROOM`).
PLACE_ROOM, PLACE_AT = 0.50, 0.05


def players_kicking(kickers: int, blockers: int = 0, holders: int = 0) -> np.ndarray:
    """`PLAYERS_KICKING` with this many kickers, so many who block, and so many who hold their keys."""
    others = PLAYERS_KICKING[PLAYERS_KICKING != KICKER]
    return np.concatenate([others, np.full(kickers, KICKER), np.full(blockers, BLOCKER), np.full(holders, HOLDER)])


KICK_NEAR, KICK_FAR = 0.50, 0.72
# How long a kick goes out undisturbed, in seconds from its key, as a punch does
# (`PUNCH_GOES_OUT`): every other key waits so long for it, a step's too, since the fighter
# stands on one leg meanwhile. The first kick found landed 0.26 to 0.40 s after its key.
KICK_GOES_OUT = 0.4
# How far over where it is in the stance, in body heights, the middle of the kicking foot goes for
# the kick to have set off, and back within for it to be over; how long a kick waits for its foot
# to set off, and lasts at most, in seconds. The next kick's key waits until it is over.
KICK_SET_OFF, KICK_BACK = 0.08, 0.03
KICK_WAITS, KICK_MOST = 0.6, 1.2
# What a strike of the legs is paid by: the damage it does. To the body, the energy it drives into his belly
# or his chest: the most of it within a blow's time (`BLOW_SUBSTEPS`, 17 ms) from the touch on until the kick is
# over, as a share of `KICK_FULL_HIT` joules, up to `KICK_HARDEST` full ones. (Until 2027-01-02 in the first
# `KICK_SPAN` physics steps of it alone, 0.25 s, as what it pushes with still is. Over a man on the floor the leg
# stands in him as it sets off and touches him at once, 0.03 to 0.07 s after the key: the stamp that came half a second
# later earned nothing and hurt nobody, and in 32 million samples the AI never learned one.) That is
# what hurts what lies in there: the crash tests' measure for it, how fast times how far a body is pressed in,
# follows the energy that the body takes up, which no push and no speed alone does (Viano and Lau; Sturdivan,
# Viano and Champion 2004, doi:10.1097/01.ta.0000074108.36517.d4). Kicks of 200 to 256 J, timed in taekwondo, press
# a chest at 0.9 to 1.4 m/s of it, where 1.0 is one chance in four of a severe injury (Serina and Lieu 1991,
# doi:10.1016/0021-9290(91)90173-K; Lau and Viano 1986, who give a belly 1.2). To the head, how hard it turns
# it, as a fist's landing there is paid. Never by its speed, nor by how soon it lands
# (`fighter_env.LANDING_SOON`), but for one later than `KICK_SOON` seconds after its key, and not at all from
# `KICK_LATE`.
#
# By how hard the legs pushed all of him, from his hips up, as until 2027-01-01, a slow shove with the whole
# body's weight behind it earned more than a quick kick that hurts more, and a kick on the front of his shorts
# as much as one in the belly: the AI's landed at 1.00 m on average, and his belt is at 1.04 (the user: "the
# fighters kick in genital areas, which is, kind of illegal, and also they don't do much of a damage").
KICK_SPAN, KICK_FULL_HIT, KICK_HARDEST = 60, 200.0, 3.0
# (And a kick's second touch of his head, so many physics steps after the one before it, is a blow of its own.)
# And how many times a knockout's landing a full hit of the body earns (`ppo.py --kick-pay`).
KICK_PAY = 1.0
# The trunk's bones from the belt down, whose part of a blow earns nothing (a foul, and nothing there is hurt):
# the pelvis and the lowest vertebra, over which the top of the shorts lies (`clothes::WAIST`) as a belt lies
# over the top of the hips. Nor does his neck's: a kick at the throat is a foul too. And a kick that pushes him
# there, before or after it hits his belly, loses by it as by a referee: all its pay at `FOUL` newton seconds,
# a quarter of a good kick's push. Without that the foot slid down his shorts after one hit in three, and
# pushed on there (run both_a, 2027-01-01). And the energy it drives in there is taken off what it earns
# (`kick_share`), as a referee takes a point for a low blow: earning only nothing by them, an AI whose kicks from
# its stance all landed in the belly still threw 12 in 100 of a fight's at his shorts, on the move or too near.
BELOW_THE_BELT, FOUL = 2, 20.0
# How many times what it would earn in the belly a hit there costs the kicker, and with `HIT_COST` the one he kicks
# (`ppo.py --low-cost`). At 1, one who leans out of a kick's way took it on his shorts as gladly as in the belly, and of
# the kicks that landed in whole fights 8 in 100 drove 20 J or more in there, 2 before he had learned to (run def_b,
# 2027-01-01). Real fighters guard nothing better.
LOW_COST = 1.0
# The same for a kick begun while he lies on the floor, where its push down there takes nothing off it either: he lies with his
# feet toward the kicker, and his hips are what a foot comes to first. Charged as standing (4 times), a school for such kicks
# alone learned to kick more and more softly: of those that touched him 4 in 10 touched him there, which cost more than the
# others earned (run over_c, 2027-01-01). (Paid only for what such a kick hurts, the joules over `BODY_FELT`, he learned to kick
# less and no harder: 13 in 100 of his kicks there hurt, 28 before; run over_g.)
LOW_COST_DOWN = 0.5
KICK_SOON, KICK_LATE = 0.6, 0.9
# And both feet on the floor again soon after the hit earn this share of what it earned, as a fist back at its
# guard does (`fighter_env.BACK_PAY`, `back_share`: in full within 0.3 s of it, nothing from 0.8 s;
# `ppo.py --kick-back-pay`). The one pay beside the damage, by the user's yes of 2027-01-01: paid for that alone,
# the AI left the leg up his front for 0.6 s after the hit, in one kick of 20 for nearly a second or more.
KICK_BACK_PAY = fe.BACK_PAY
# And, for `KICK_TOWARD_SHARE` of that (`ppo.py --kick-toward`), by how much nearer a foot comes to the
# other's body or head than it was at the key (`PairPractice.foot_off`): no technique, only where he is, for
# an AI that has never kicked. Paid for the damage alone, one lifted a leg so seldom that of 115,000 kicks
# 34 touched him (run find_a, 2027-01-01). 0 once it strikes: what earns then is the damage.
KICK_TOWARD_SHARE = 0.0
# The same for a punch at one who lies on the floor (`ppo.py --fist-toward`): by how much nearer its fist comes to his jaw. An AI
# that stands throws it over him, and never comes upon a stoop by chance.
FIST_TOWARD_SHARE = 0.0
# How long the legs', the trunk's and the arms' work is free from a kick's key, in seconds, as a punch's arm's. Nor does
# a kick's arm cost for being straight, or for its aims' jumps: a kicker swings his hands back as his leg goes out (the
# user, 2027-01-01, of his own front kick), and in this physics that is right: both swung back then, a kick drives in 5
# to 22% more than with still arms, and swung forward 30 to 40% less (`swing.py` in that day's findings). Charged for it,
# and with no bold tries of the arms, an AI came out of practice with arms that cost its kick 12%.
KICK_EFFORT_FREE = 0.6
# How long after a kick's key its fighter's fall counts as the kick's, and after its landing
# the other's, in seconds, for the log.
KICK_FALLS = 1.5
# How long a punch goes out undisturbed, in seconds from its key: the next punch's key waits so
# long for it (the engine's `ai_fighters::PUNCH_GOES_OUT`). Taken at once, as before 2026-12-21,
# it cut the punch before it off half way, so that of a player's keys in quick succession, or of
# this practice's random ones, about half the punches never arrived.
PUNCH_GOES_OUT = 0.2
# Keys: none, the jab, the cross, a step in, a step out, a kick, a block (held), a step's key held from now on, in or out
# (`HOLDER`), and let go.
# (`BODY_KEY` is a punch at his body, with the arm the AI takes; the other two are at his head.)
NO_KEY, JAB_KEY, CROSS_KEY, IN_KEY, OUT_KEY, KICK_KEY, BLOCK_KEY, BODY_KEY, HOLD_IN, HOLD_OUT, LET_GO = range(11)
STRIKE_KEYS = (JAB_KEY, CROSS_KEY, BODY_KEY, KICK_KEY)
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
# A punch is at his head or at his body (`Punch.at_body`), and goes through all else of him, past it as one sees it from the
# side, but for the arms of one who blocks (the user, 2027-01-02: "if they're aiming for the head, then they can go
# through other body parts and then just like hit the head. If they want to punch the body, then they can just go
# through other body parts, unless it's, the other fighter is using block"; the engine's `mover::Target`). So its arm
# meets nothing of his, and its blow alone hits him: the forearm behind a fist that had landed pressed on the struck
# head after 89 of 208 landings, about 6 N s each, as much as the blow (muscles_gpu, 16 fighter-minutes).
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


# What a hit costs the one it lands on, as a share of what the same harm pays (`ppo.py --hit-cost`): a fist's or a foot's
# on the head by how hard it turns it, a leg's on the body by the energy it drives in, below the belt too, or he would
# learn to take it there. Until 2027-01-01 a hit cost nothing, so nobody had learned to get out of its way, and a
# player who hammered KICK won every bout (the user, asked whether the AI should learn to defend itself: "yeah ok let's
# teach to defend itself"). What is shown or asked of him is nothing more: how he keeps out of it is his to find.
# So fighters who practise against each other are paid elsewhere too, by the damage given less the damage taken
# (Won, Gopinath and Hodgins 2021, doi:10.1145/3450626.3459761, boxers in a simulation).
HIT_COST = 0.0
# What every action on his feet earns besides, with that (`ppo.py --up-pay`). Hits that cost as much as they pay took the
# pay of an action from 2.0 on average to -1.8 (run def_a, 2027-01-01), and where standing loses, to fall and lie there,
# where nobody strikes (`HIT_THE_FALLEN`), is the way out: what it had feared to lose was worth more than that before.
UP_PAY = 0.0


# The share of the tries in which a blow hurts the one it lands on for a while, as in the game (`ppo.py --hurts`),
# so that an AI practises standing, striking and getting up hurt and dazed too. In the game a third of the kicks of
# one who was either landed below the belt (2027-01-01), states that practice did not know. In the other tries blows
# hurt nobody: there are ten times as many in practice as in a fight, and it would hardly know anything else.
#
# A kick that drives `BODY_FELT` joules or more into the belly or the chest folds him over it, as far as one of
# `BODY_FULL` can (`src/simulation/winded.rs`): his joints turned further than his AI asks (`FOLDS`, radians), his
# arms weaker, and a moment later his legs. Each of the two by its course, in seconds since the landing: when it
# begins, when it is there in full, how long it stays after the lightest and after the hardest, how long it takes to go.
HURTS = 0.0
BODY_FELT, BODY_FULL = 60.0, 250.0
FOLDED, LEGS_GONE = (0.05, 0.2, 0.3, 1.3, 1.2), (0.35, 0.55, 0.2, 1.6, 1.5)
FOLDS = np.array([-0.35, -0.5, -0.2, -0.2] + [-0.5, 0.2, 0.0, 0.6, -0.7, 0.2] * 2)
LEGS_LOSE, ARMS_LOSE = 1.0, 0.5
# A landing on the head that turns it by `ROCK_EVEN_ODDS` or more and knocks nobody out dazes him (`rocked.rs`; there
# by chance, at even odds from there): all his muscles lose as much of their tone as the blow came near a knockout,
# `ROCK_DEPTH` times that, for `ROCK_LAPSE` seconds, then come back within `ROCK_RECOVERS` to `DAZED_SHARE` of it,
# which fades over the last `DAZE_FADES` of `ROCK_DAZED`. (His keys come late there too, which is not in this.) Down,
# he gets up with his whole strength.
ROCK_DEPTH, ROCK_LAPSE, ROCK_RECOVERS, ROCK_DAZED, DAZE_FADES, DAZED_SHARE = 1.05, 0.3, 1.0, 8.0, 2.0, 0.25
# The least of its strength a muscle keeps: the practice divides by it.
LEAST_TONE = 0.02
# A fall so soon after a blow to the body that hurt so much, as a share of what the hardest does, or after a daze, in
# seconds, is the blow's and costs nothing more than the time down.
BODY_FALLS, BODY_FALLS_FROM, ROCK_FALLS = 3.0, 0.25, 2.0


def blow_hurts(joules: float) -> float:
    """How much a blow of `joules` to the body hurts, as a share of what the hardest does (`World::hurts`)."""
    return min(max((joules - BODY_FELT) / (BODY_FULL - BODY_FELT), 0.0), 1.0)


def course_at(since: float, hurts: float, course: tuple) -> float:
    """How much there is of what follows `course`, `since` seconds after a blow that hurts `hurts` (`winded::Course`)."""
    begins, full, least, most, goes = course
    stays = least + (most - least) * hurts
    share = (since - begins) / (full - begins) if since < full else 1.0 - (since - full - stays) / goes
    share = min(max(share, 0.0), 1.0)
    return share * share * (3.0 - 2.0 * share)


def rock_loses(since: float, depth: float) -> float:
    """The share of their tone the muscles of one dazed `since` seconds ago, `depth` deep, have lost (`Rocked::lost`)."""
    dazed = depth * DAZED_SHARE
    if since < ROCK_LAPSE:
        return depth
    if since < ROCK_LAPSE + ROCK_RECOVERS:
        return depth + (dazed - depth) * (since - ROCK_LAPSE) / ROCK_RECOVERS
    return dazed * min((ROCK_DAZED - since) / DAZE_FADES, 1.0) if since < ROCK_DAZED else 0.0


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


def kick_share(hit: float, low: float, foul: float, over_him: bool = False) -> float:
    """How much of a knockout's pay a leg's hit of `hit` joules on the body earns (`KICK_FULL_HIT`), with `foul`
    newton seconds of push below the belt (`FOUL`), less what its hit of `low` joules there costs; `over_him`, the kick
    having begun while he lay on the floor (`LOW_COST_DOWN`)."""
    of = lambda joules: min(max(joules, 0.0) / KICK_FULL_HIT, KICK_HARDEST)  # noqa: E731
    if over_him:
        return of(hit) - LOW_COST_DOWN * of(low)
    return of(hit) * min(max(1.0 - foul / FOUL, 0.0), 1.0) - LOW_COST * of(low)


def harm_share(hit: float, low: float) -> float:
    """How much of a knockout's pay a leg's hit of `hit` joules on the body, and `low` below the belt, costs the one it
    lands on, at a `HIT_COST` of 1."""
    of = lambda joules: min(max(joules, 0.0) / KICK_FULL_HIT, KICK_HARDEST)  # noqa: E731
    return of(hit) + LOW_COST * of(low)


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


def drawn_key(player: int, pick: int, apart: float, fallen: bool = False, near: float | None = None, leaves: bool = False) -> int:
    """The key `player` draws for `pick` (0 to 9) with the hips `apart` body
    heights apart (`PairEnv::drawn_move`); with the other `fallen`, a pressing
    player walks in on him, `apart` then the way to his middle, and from within
    `near` of it (`FALLEN_NEAR`) strikes at him (`HIT_THE_FALLEN`), or steps away from him, in a
    try in which he `leaves` (`LEAVES`), and in all before 2027-01-01, as the game walked the
    fighter left standing to its corner."""
    if player == HOLDER:
        if not HOLDER_STRIKES and pick >= 5:
            return NO_KEY
        return (HOLD_IN, HOLD_IN, HOLD_OUT, HOLD_OUT, LET_GO, JAB_KEY, BODY_KEY, CROSS_KEY, KICK_KEY if KICKS else CROSS_KEY, NO_KEY)[pick]
    if player in (PRESSING, MASHING, KICKER, BLOCKER) and fallen:
        if not HIT_THE_FALLEN or leaves:
            return OUT_KEY if pick <= 6 else NO_KEY
        if apart > (FALLEN_NEAR[1] if near is None else near):
            return IN_KEY if pick <= 7 else NO_KEY
        if KICKS and pick <= 3:
            return KICK_KEY
        return JAB_KEY if pick <= 4 else BODY_KEY if pick == 5 else CROSS_KEY if pick <= 7 else IN_KEY if pick == 8 else OUT_KEY
    if player == BLOCKER:
        return (BLOCK_KEY if pick <= 6 else JAB_KEY if pick == 7 else BODY_KEY if pick == 8
                else IN_KEY if apart > IN_REACH else KICK_KEY if KICKS else OUT_KEY)
    # (With blocks, two of the others block at a pick that drew nothing.)
    if BLOCKS and pick == {RANDOM: 7, PRESSING: 9 if apart <= IN_REACH else None}.get(player):
        return BLOCK_KEY
    if player == KICKER:
        if apart > KICK_FAR:
            return IN_KEY
        if apart < KICK_NEAR:
            return OUT_KEY if pick <= 5 else JAB_KEY if pick <= 7 else BODY_KEY if pick == 8 else CROSS_KEY
        return KICK_KEY if pick <= 6 else JAB_KEY if pick == 7 else BODY_KEY if pick == 8 else NO_KEY
    # (With kicks, each of the others kicks at one of the picks that drew nothing, or a cross.)
    if KICKS and pick == {RANDOM: 6, PACED: 9, PRESSING: 9 if apart > IN_REACH else 8}.get(player):
        return KICK_KEY
    if player == PACED:
        return JAB_KEY if pick <= 2 else CROSS_KEY if pick <= 4 else BODY_KEY if pick <= 6 else IN_KEY if pick == 7 else OUT_KEY if pick == 8 else NO_KEY
    if player == RANDOM:
        return (JAB_KEY, BODY_KEY, CROSS_KEY, CROSS_KEY, IN_KEY, OUT_KEY)[pick] if pick <= 5 else NO_KEY
    if player == PRESSING:
        if apart > IN_REACH:
            return IN_KEY if pick <= 6 else JAB_KEY if pick == 7 else CROSS_KEY if pick == 8 else NO_KEY
        return JAB_KEY if pick <= 1 else CROSS_KEY if pick <= 3 else BODY_KEY if pick <= 5 else IN_KEY if pick == 6 else OUT_KEY if pick == 7 else NO_KEY
    if player == MASHING:
        return IN_KEY if apart > IN_REACH else JAB_KEY if pick <= 3 else CROSS_KEY if pick <= 6 else BODY_KEY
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
# What standing off its place costs a fighter told to step, until it is there, an action, as a share of the pay it
# misses there (`ppo.py --place-cost`). A kick's landing earns as much as two hundred actions in its place, and the
# nearer it stays the more of them land: practised with kicks (2027-01-01) the AIs stood 22 cm off it on average, 12
# before, and one press of a step back took the fighter of run arms_a 15 cm back in the game, 31 before. At 2 all the
# time, a step back taught again went from 0.39 m/s to 0.32 within 8 million samples (run step_b); at 6 for one told to
# step it held at 0.40 through 14 million, and one press in the game at 33 cm (run step_d).
PLACE_COST = 0.0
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
# Whether the players go on striking at a fighter who is down (`ppo.py --hit-the-fallen`), and walk in on him for it, as the
# game's have since 2026-12-29 (the user: "I want to allow fighters to continue, punching even when somebody's getting
# rocked or knocked down"; 2027-01-01: "it wpuld be nice if fighters can hit a fighter who is down"). Until
# 2027-01-01 they stepped away from him, and the AI, whose players had never walked in on one who lay there, would
# not do it in the game either ("it feels like there is an invisible wall").
HIT_THE_FALLEN = False
# For how long, at the most, one who begins a try lying on the floor lies there limp, in seconds, drawn for each from 0 to this
# (`ppo.py --limp`), as one knocked out lies in the game (`rise::Down`), where a knockout ends a try of practice: without that
# a fighter on the floor is half way up again before the other has walked up to him.
LIMP = 0.0
# The share of tries in which one of the two, whichever, is knocked out soon after they begin (`ppo.py --knocks`), as by a blow in
# the game: `KNOCK_BY` seconds on he goes limp, for `KNOCK_LIMP` to `LIMP` seconds, and is thrown back by `KNOCK_BACK` metres a
# second. A real knockout ends a try of practice, and so the AI had never seen a man fall limp before it: told to walk up to
# one, it came to 1.16 m of him, where it goes to 0.70 of one who lay there from the start, and fell itself in 16 tries of 100
# rather than 4 (`fallen_check.py --falls`, run all_b), and in the engine in 8 of 12 (2027-01-01).
KNOCKS = 0.0
KNOCK_BY, KNOCK_LIMP, KNOCK_BACK = (0.1, 3.0), 0.8, (0.3, 1.5)
# How near his middle (half way from his hips to his jaw, along the floor, in body heights) a player goes before he strikes at
# him, drawn for each try between these two: of 4,096 kicks with a leg thrown at random the 40 hardest, 250 to 530 J, began 0.27
# to 0.64 from it, 36 of them over 0.40 (2027-01-01). One who stands may walk as far as his middle over him, and no further here:
# in the game he turns round then.
FALLEN_NEAR = (0.30, 0.65)
# How far apart the hips of the two are, in body heights, where a try begins with one of them lying on the floor and the other on
# his feet (with `HIT_THE_FALLEN`). One who is hit falls back: in the engine his middle lies 0.9 to 1.2 from the other then, and
# an AI that had only seen men lie within 0.8 stood before such a one and waited, told to step in and in
# (`print_over_the_fallen`, run all_a, 2027-01-01).
FALLEN_APART = (0.40, 1.20)
# The share of tries in which a player walks away from one who lies on the floor, for as long as he lies there, in place of in on him
# (`ppo.py --leaves`), as the game walks both fighters to their corners between rounds. Once every player walked in on one who is
# down (`HIT_THE_FALLEN`) the AI forgot the way back from him: told to step away for 8 s it took one step, where one that had
# practised with the players of before went on to the ropes (runs all_e and def_f, 2027-01-02).
LEAVES = 0.0
# Told to strike one who lies on the floor, his head under `LIES_UNDER`, or who falls there limp, a fighter first goes where that blow reaches
# him: as far from his middle as the nearest that `STRIKE_FROM` has for a kick, or for a punch, give or take `STRIKE_NEAR`, in body heights, if
# that is no more than `STRIKE_WALKS` off (one who is knocked back lies 0.9 to 1.2 away). There he stands for `STRIKE_SETTLES` actions, and then
# strikes; he does so anyway `STRIKE_WAITS` seconds on, and lets it be when he is told to step away
# (`World::goes_there_first`). Until 2027-01-02 he struck from wherever he was and however he stood, in the middle of a step as often
# as not: an AI that had drilled a stamp of 290 J hurt with one of its kicks in 39 in the game, and hammered punches had it walk back from him.
LIES_UNDER, STRIKE_FROM, STRIKE_NEAR, STRIKE_WALKS, STRIKE_SETTLES, STRIKE_WAITS = 0.25, ((0.58, 0.28), (0.12,)), 0.06, 1.2, 4, 3.0
# How near each other, hip to hip in body heights, two on their feet stand in one another: each then takes a step back, as if its
# key had come, unless he strikes, blocks or steps back already (`World::in_one_another`, `turning::IN_ONE_ANOTHER`).
IN_ONE_ANOTHER = 0.30
# Whether every try begins with one of the two on the floor, whichever, or, for the share of `KNOCKS`, knocked out within half a
# second, and is out of time once both stand (`ppo.py --one-down`): a school for blows at one who is down has him there half of its
# time rather than a seventh of it.
ONE_DOWN = False
# Where what the AI sees tells that its fighter is down (1), which chooses the part
# of the AI that moves it (`ppo.Player`), and, for the learner's value alone, that
# the other is (1) and how lately its own stood up (0.5 to 0 over
# `STEADY_SECONDS`, added): its last action's toes' places, which the copy never
# uses and the AI's network never reads (`ppo.MASKED`).
DOWN_SEEN, OTHER_DOWN_SEEN = fe.LAST + 16, fe.LAST + 17


# How far up the line from the hips to the jaw his belt is, where the belly begins (`foot_off`).
BELLY_UP = 0.24
# The legs' parts that touch, the lead one's and then the rear one's: the thigh, the shin, the heel, the
# ball and the toes.
LEG_PARTS = 10


def between(a0, a1, b0, b1) -> float:
    """How far apart two lines are at their nearest (Ericson, Real-Time Collision Detection, 5.1.9)."""
    along, across, r = a1 - a0, b1 - b0, a0 - b0
    a, e, f = float(along @ along), float(across @ across), float(across @ r)
    c, held = float(along @ r), lambda x: min(max(x, 0.0), 1.0)
    if a <= 1e-12:
        s, t = 0.0, held(f / e) if e > 1e-12 else 0.0
    elif e <= 1e-12:
        s, t = held(-c / a), 0.0
    else:
        b = float(along @ across)
        beside = a * e - b * b
        s = held((b * f - c * e) / beside) if beside > 1e-9 else 0.0
        t = (b * s + f) / e
        if t < 0.0:
            s, t = held(-c / a), 0.0
        elif t > 1.0:
            s, t = held((b - c) / a), 1.0
    return float(np.linalg.norm(a0 + s * along - b0 - t * across))


class Kick:
    """A kick asked for and under way (`KICKS`): its age since the key, whether its foot has set off,
    how it landed and what it has pushed with since (`PairPractice._follow_push`), and what of that,
    and of the leg's going out, has been paid."""

    def __init__(self):
        self.age = 0.0
        self.set_off = False
        # How long after the key the action began in which it touched, how fast the foot came, how
        # high up it touched (body heights), and the physics steps since.
        self.landed_after = None
        self.landed_speed, self.landed_up, self.steps = 0.0, 0.0, 0
        self.push = 0.0
        # The energy it has driven into his belly and chest, and into him below the belt, in joules, what it
        # had at each of the last steps of a blow's time, and the most within one yet (`hit`, `low`); what it
        # has pushed him with below the belt, in newton seconds; and whether it has hit the head.
        self.driven, self.past = np.zeros(2), np.zeros((2, BLOW_SUBSTEPS))
        self.hit, self.low, self.foul, self.headed = 0.0, 0.0, 0.0, 0
        # How old it was as it did its worst, if that came later than `KICK_SPAN` after it touched him.
        self.worst_after = None
        # Whether he lay on the floor as it began (`LOW_COST_DOWN`).
        self.over_him = False
        # What each part of the legs meets by now: nothing of the other (0), his body (1), his thighs too (2); and
        # whether it meets his arms, should he block (`BLOCKS`).
        self.meets = np.zeros(LEG_PARTS, dtype=int)
        self.arms = np.zeros(LEG_PARTS, dtype=bool)
        # The energy it has driven into each of his arms, in joules, since its key, what it had at each of the last
        # steps of a blow's time, the most within one, and what of that his arms have felt; and its physics steps so far.
        self.into_arms, self.arms_past = np.zeros(2), np.zeros((2, BLOW_SUBSTEPS))
        self.arms_most, self.arms_felt, self.age_steps = np.zeros(2), np.zeros(2), 0
        # How long after the key the action began in which it first touched him, his arms too (`KICK_TOUCHES`).
        self.touched_after = None
        # How far off him the nearer foot was at the key, and the share of that way it has come (paid, once).
        self.paid, self.off, self.out = 0.0, 0.0, 0.0
        # What of the harm it does him he has paid for (`HIT_COST`).
        self.cost = 0.0
        self.counted = False
        # Whether it hurts him by now (`HURTS`).
        self.struck = False

    @property
    def felt(self) -> float:
        """What of it all his belly and chest feel, in joules: the hit, and what goes on through his arms (`KICK_THROUGH`)."""
        return self.hit + min(KICK_THROUGH * float(self.arms_most.sum()), KICK_THROUGH_MOST)


def as_a_punch(after: float) -> float:
    """How late after its key a punch earns what a kick does that lands `after` seconds from its own (`KICK_SOON`, `KICK_LATE`)."""
    return fe.LANDING_SOON + (after - KICK_SOON) * (fe.PUNCH_LATE - fe.LANDING_SOON) / (KICK_LATE - KICK_SOON)


class HeadKick:
    """A leg's hit on the head, paid as a fist's landing there `after` seconds from its key
    (`PairPractice._measure_blows`, `as_a_punch`)."""

    def __init__(self, after: float):
        self.landed_after, self.landed_straight = after, 1.0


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
        which = meta["pair"]["prefixes"].index(prefix)
        # What its arms touch held beside it (contype, conaffinity): nothing of the other, whose head and body their fists land on
        # as their knuckles come to them (`LANDING_SPEED`).
        self.beside = meta["pair"]["beside"][which]
        # Both its arms whole, the lead one's upper arm, forearm and hand, then the rear one's, which stop what meets
        # them while it blocks (`BLOCKS`): the geoms, the bodies they are on, and their bits then (a copy from before
        # the block has none).
        self.guard_geoms = np.array([m.geom(prefix + name).id for arm in meta["pair"]["arm_geoms"] for name in arm])
        self.guard_bodies = [int(b) for b in m.geom_bodyid[self.guard_geoms]]
        self.body_geoms = {b: np.flatnonzero(m.geom_bodyid == b) for b in self.guard_bodies}
        self.can_block = "guard" in meta["pair"]
        self.guard_bits = meta["pair"]["guard"][which] if self.can_block else self.beside
        # Its legs, which kick: each one's thigh's, shin's and foot's geoms, each one's bits standing,
        # kicking and having landed (a copy from before the kick has none of those), and which of them
        # push the other as a kick; and the geoms of its body, which a kick is at.
        named = [m.geom(g).name for g in range(m.ngeom)]
        parts = []
        for thigh, shin, foot in zip(rig["thighs"], rig["shins"], rig["feet"]):
            soles = [g for g, name in enumerate(named) if name.startswith(f"{prefix}sole{foot}_")]
            parts += [m.geom(f"{prefix}bone{thigh}").id, m.geom(f"{prefix}bone{shin}").id, *soles]
        self.leg_geoms = np.array(parts)
        thighs = [0, LEG_PARTS // 2]
        # By what each part meets (`Kick.meets`): (nothing, his body, his thighs too; contype and
        # conaffinity; the parts).
        standing = np.stack([m.geom_contype[self.leg_geoms], m.geom_conaffinity[self.leg_geoms]])
        self.leg_bits = np.stack([standing] * 3)
        self.can_kick = "landed" in meta["pair"]
        for meets, state in ((1, "kicking"), (2, "landed")):
            if self.can_kick:
                self.leg_bits[meets] = np.array(meta["pair"][state][which])[:, None]
                # Its thighs still meet the other's leg that has landed on them, as every thigh does.
                self.leg_bits[meets, 1, thighs] |= standing[1, thighs]
        self.leg_bodies = sorted({int(m.geom_bodyid[g]) for g in self.leg_geoms})
        self.body_geoms |= {b: np.flatnonzero(m.geom_bodyid == b) for b in self.leg_bodies}
        self.whole_legs = set(int(g) for g in self.leg_geoms)
        self.kick_geoms = self.whole_legs - {int(self.leg_geoms[thigh]) for thigh in thighs}
        self.all_geoms = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.bodies}
        body_bit = m.geom_contype[self.head_geom]
        self.struck_geoms = {g for g, name in enumerate(named)
                             if name.startswith(f"{prefix}bone") and m.geom_contype[g] == body_bit}
        # Those of its body, whose bits say that they meet the other's (`PairPractice.bodies_pass`): theirs, and without.
        self.trunk = np.array(sorted(self.struck_geoms))
        self.trunk_bodies = sorted({int(m.geom_bodyid[g]) for g in self.trunk})
        self.body_geoms |= {b: np.flatnonzero(m.geom_bodyid == b) for b in self.trunk_bodies}
        # Of those, his belly's and chest's, and those below his belt (`BELOW_THE_BELT`).
        back = [m.geom(f"{prefix}bone{b}").id for b in range(rig["pelvis"], rig["thoracic"] + 1)]
        self.low_geoms, self.hurt_geoms = set(back[:BELOW_THE_BELT]), set(back[BELOW_THE_BELT:])
        # And both, which a punch at his body lands on (`Punch.at_body`).
        self.back_geoms = np.array(back)
        self.thigh_geoms = [m.geom(f"{prefix}bone{b}").id for b in rig["thighs"]]
        # From its belly to its head, what a foot is to come to (`PairPractice.foot_off`).
        self.upright = [f.pelvis[1], f.site(rig["skull"], "a")]
        # Each foot's ball and heel.
        self.foot_ends = [f.site(foot, end) for foot in rig["feet"] for end in "ba"]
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
        # The last two kicks to its body, each with how long ago it landed and its joules; how long ago it was last
        # dazed, and how deep; and how far this action's blows have turned its head (`HURTS`).
        self.belly, self.rock, self.turned = [[math.inf, 0.0], [math.inf, 0.0]], [math.inf, 0.0], 0.0
        # How much of its strength each arm has that what it stopped has left it, beyond the least (`ARM_FULL`), and the
        # joules this action's blows drove into each.
        self.arms_left, self.arms_took = np.ones(2), np.zeros(2)
        # The joules that a fist drove into his belly or chest over the action.
        self.fist_hit = 0.0
        # How long its player holds the block's key still, and whether its arms stop what meets them (`BLOCKS`).
        self.block_left, self.guards = 0.0, False
        # Which way its player holds a step's key, 1 in and -1 out, for how many actions he has, whether that walks it on by
        # now (`TAP_ACTIONS`), and where it stood an action ago.
        self.held, self.held_for, self.walks_on, self.stood_at = 0, 0, False, 0.0
        # How long it lies limp still (`LIMP`), and how near one who is down its player goes (`FALLEN_NEAR`).
        self.limp_left, self.near_him = 0.0, FALLEN_NEAR[1]
        # Whether its player walks away from one who is down (`LEAVES`).
        self.leaves = False
        # Whether a blow's key waits until it stands where the blow reaches him, for how long it has been on its way there, and for
        # how many actions it has stood there (`PairPractice.goes_there_first`).
        self.holds, self.aims, self.settled = False, 0.0, 0
        # In how many seconds it is knocked out, for how long it lies limp then, and how fast it is thrown back (`KNOCKS`).
        self.knock_in, self.knock_limp, self.knock_back = math.inf, 0.0, 0.0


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
        self.kicks = KICKS
        self.hurts, self.place_cost, self.hit_cost, self.up_pay, self.walk_pay = HURTS, PLACE_COST, HIT_COST, UP_PAY, WALK_PAY
        # Whether they block, and whether the AI picks a punch's arm (`BLOCKS`, `ONE_PUNCH`).
        self.blocks, self.one_punch = BLOCKS, ONE_PUNCH
        # Whether blows hurt in this try (`HURTS`), drawn by numbers of its own.
        self.hurt_rng, self.hurting = np.random.default_rng(seed + 15485863), False
        self.eyes, self.ends = EYES, ENDS
        # What standing too near the other costs (`CROWDING`).
        self.crowding, self.crowding_room = CROWDING, CROWDING_ROOM
        # Each fighter's place, where its steps' keys send it (`PLACES`).
        self.places = PLACES
        self.tiring, self.tired_arms, self.punch_creep = TIRING, TIRED_ARMS, PUNCH_CREEP
        self.rises, self.start_down, self.limp = RISES, START_DOWN, LIMP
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
        if self.kicks and not self.sides[0].can_kick:
            raise ValueError(f"{folder} was built before the kick: its legs have no bits to kick with (build_model.py)")
        if self.blocks and not self.sides[0].can_block:
            raise ValueError(f"{folder} was built before the block: its arms have no bits to block with (build_model.py)")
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
        # And the middle of each foot (`KICK_SET_OFF`).
        self.stance_feet = [float(f0.own(foot)[1]) for foot in f0.feet]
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
        tired = [r.uniform(self.tired_arms, 1.0) if vary and self.tired_arms < 1.0 else 1.0 for _ in ARM_PLACES]
        for arm, left in zip(ARM_PLACES, tired):
            strength[arm] *= left
        s.up, s.down = self.up0 * strength, self.down0 * strength
        if f.shoulders is not None:
            # The trunk's turning and the shoulder blades' muscles, a tired arm's blade as tired.
            whole = r.uniform(0.85, 1.15) * r.uniform(0.9, 1.1, 3) if vary else np.ones(3)
            s.left = whole * np.array([1.0, *tired])
            f.shoulders.left = s.left.copy()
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
            self.arms_guard(s, False)
            self.leg_meets(s, 0)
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
            s.floored, s.up_for, s.on_feet, s.limp_left = False, math.inf, 0.0, 0.0
            s.near_him = float(self.rise_rng.uniform(*FALLEN_NEAR))
            s.leaves = LEAVES > 0.0 and bool(self.rise_rng.random() < LEAVES)
            s.knock_in, s.knock_limp, s.knock_back = math.inf, 0.0, 0.0
        knocked = KNOCKS > 0.0 and bool(self.rise_rng.random() < KNOCKS)
        if knocked:
            s = self.sides[int(self.rise_rng.integers(2))]
            s.knock_in = float(self.rise_rng.uniform(KNOCK_BY[0], 0.5 if ONE_DOWN else KNOCK_BY[1]))
            s.knock_limp = float(self.rise_rng.uniform(KNOCK_LIMP, max(LIMP, KNOCK_LIMP)))
            s.knock_back = float(self.rise_rng.uniform(*KNOCK_BACK))
        if self.lying is not None:
            rising, first = False, int(self.rise_rng.integers(2)) if ONE_DOWN else 0
            for k, s in enumerate(self.sides):
                s.floored = not knocked and (k == first if ONE_DOWN else bool(self.rise_rng.random() < self.start_down))
                if s.floored:
                    halfway = bool(self.rise_rng.random() < START_HALFWAY)
                    if self.limp > 0.0 and not halfway:
                        s.limp_left = float(self.rise_rng.uniform(0.0, self.limp))
                    rising = rising or halfway
                    ways = self.halfway if halfway else self.lying
                    d.qpos[s.lying_at] = ways[int(self.rise_rng.integers(len(ways)))]
            if any(s.floored for s in self.sides):
                self.limit = RISE_TRY_SECONDS
            if rising or all(s.floored for s in self.sides):
                gap = float(self.rise_rng.uniform(*LYING_APART))
            elif HIT_THE_FALLEN and any(s.floored for s in self.sides):
                gap = float(self.rise_rng.uniform(*FALLEN_APART))
        self.over = False
        self.bodies_pass(any(s.floored for s in self.sides))
        d.qpos[self.sides[1].f.root_x] = (self.built_apart - gap) * self.H
        mujoco.mj_forward(m, d)
        d.qfrc_applied[:] = 0.0
        for s in self.sides:
            s.f.load(s.load)
        self.time = 0.0
        self.knocked_out = False
        self.hurting = self.hurts > 0.0 and bool(self.hurt_rng.random() < self.hurts)
        for s in self.sides:
            s.belly, s.rock, s.turned = [[math.inf, 0.0], [math.inf, 0.0]], [math.inf, 0.0], 0.0
            s.arms_left, s.arms_took, s.block_left = np.ones(2), np.zeros(2), 0.0
            # How fast its head turned over each physics step of the try, the
            # blows on it being measured, and what its own landings have
            # earned since its last action (`pay="damage"`).
            s.spins, s.blows, s.owed = [], [], 0.0
            s.activation = None
            # Blows being passed on to the other: (the struck body, the punching hand, the
            # point, the way, the momentum, the substeps passed).
            s.pushing = []
            s.skull_angle = float(s.f.bone_angle(s.skull_ends)[0])
            s.player = int(r.choice(PLAYERS))
            s.move, s.walk_left, s.walk_forward, s.age = fe.STAND, 0.0, True, 0.0
            s.punch, s.first_after_key = None, False
            s.kick, s.since_kick, s.since_kicked = None, math.inf, math.inf
            s.foot_then, s.foot_speed = d.site_xpos[s.foot_ends].copy(), 0.0
            s.keys = []
            s.holds, s.aims, s.settled = False, 0.0, 0
            s.held, s.held_for, s.walks_on = 0, 0, False
            s.last = np.zeros(ACT, dtype=np.float32)
            self._where_arms_are(s)
            s.knuckles_began = s.knuckles_then
            s.f.begin_trunk(s)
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
            s.place = s.stood_at = self.stands_at(k)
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

    def fist_off(self, k: int, hand: int, at_body: bool) -> float:
        """How far fighter `k`'s fist is from the other's jaw, or from his belly where it is `at_body`, in body heights."""
        at = self.others(k)[fe.BELLY_PART] if at_body else self.jaw(k)
        return float(np.linalg.norm(np.asarray(self.sides[k].f.reading()["fists"][hand]) - at))

    def others(self, k: int) -> np.ndarray:
        """Where each of the other fighter's `fighter_env.BODY_PARTS` is, in
        fighter `k`'s own frame, a row each."""
        return self.sides[k].f.places(self.other(k).f.parts)

    def looks(self, k: int) -> bool:
        """Whether fighter `k` sees the other: while he strikes, blocks or gets up off the floor, and not yet on his way to kick one who
        lies there (`World::looks`)."""
        s = self.sides[k]
        asked = [key for key in s.keys if key in STRIKE_KEYS][-1:]
        asked = bool(asked) and not (s.holds and asked == [KICK_KEY])
        strikes = s.punch is not None or s.kick is not None or asked
        return s.floored or strikes or s.block_left > 1e-6

    def sees(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The other's jaw and the parts of his body as fighter `k` sees them: where they are, or, not looking at him, where a man
        would stand in his stance a step ahead (`fighter_env.NOBODY`)."""
        if self.looks(k):
            return self.sees_him(k)
        there = fe.NOBODY + [float(self.sides[k].f.own(self.sides[k].f.pelvis[1])[0]), 0.0]
        return there[fe.JAW_PART], there

    def sees_him(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The other's jaw and the parts of his body where they are, or, for a fighter `k` who is down with
        the middle of the other behind his hips, as far before them (`World::down_past_him`)."""
        jaw, others = self.jaw(k), self.others(k)
        if self.sides[k].floored and self.to_his_middle(k) < 0.0:
            hips = float(self.sides[k].f.own(self.sides[k].f.pelvis[1])[0])
            jaw = np.array([2.0 * hips - jaw[0], jaw[1]])
            others = np.stack([2.0 * hips - others[:, 0], others[:, 1]], axis=1)
        return jaw, others

    def in_one_another(self) -> bool:
        """Whether the two stand in one another, both on their feet and passing each other still (`IN_ONE_ANOTHER`)."""
        return self.passing and abs(self.apart()) < IN_ONE_ANOTHER and not any(s.floored for s in self.sides)

    def makes_room(self, k: int, walks: list[bool], walks_in: bool) -> None:
        """Has fighter `k`, who only stands, take a step back, as if its key had come, from one it stands in (`IN_ONE_ANOTHER`), unless one of
        the two walks (`walks`), and so out of the other; and from the other who `walks_in` on him, chest to chest (`PUSHED_FROM`)."""
        s = self.sides[k]
        strikes = s.punch is not None or s.kick is not None
        inside = self.in_one_another() and not any(walks)
        pushed = walks_in and self.pushed() and not walks[k] and not any(o.floored for o in self.sides)
        if (inside or pushed) and not (strikes or s.block_left > ACTION_SECONDS + 1e-6):
            s.keys.append(OUT_KEY)

    def walks_on(self, k: int) -> None:
        """A step's key held on past a tap walks fighter `k` on that way, his place as far ahead of him as it may lie, until it is let
        go: then he stops. He stands to kick, from its key until the leg is out (`World::walks_on`)."""
        s, at = self.sides[k], self.stands_at(k)
        was, held = s.walks_on, s.held != 0 and s.held_for >= TAP_ACTIONS
        s.held_for = s.held_for + 1 if s.held else 0
        s.walks_on = held and not s.floored and s.block_left <= ACTION_SECONDS + 1e-6
        if s.walks_on:
            s.walk_left, s.walk_forward = PLACE_WALK_SECONDS + ACTION_SECONDS, s.held > 0
            kicks = [key for key in s.keys if key in STRIKE_KEYS][-1:] == [KICK_KEY]
            if kicks or not self.kick_goes_out(s):
                s.place = at if kicks else at + s.held * PLACE_MOST
        elif was and not s.floored:
            s.place, s.walk_left = at + (STOPS_IN if s.walk_forward else -STOPS_IN), 0.0

    def pushed(self) -> bool:
        """Whether the two stand so near that who walks in pushes the other (`PUSHED_FROM`)."""
        return 0.0 < self.apart() < PUSHED_FROM and not self.passing

    def goes_there_first(self, k: int) -> None:
        """Told to strike one who lies on the floor, fighter `k` first goes where his blow reaches him, and the key waits until he has stood
        there for a moment (`STRIKE_FROM`); a blow of his still under way is over first. Meanwhile a step in of his player's is not taken, and a
        step away calls the blow off."""
        s, o = self.sides[k], self.other(k)
        low = float(self.data.site_xpos[o.jaw_site][2]) / self.H < LIES_UNDER or o.limp_left > 0.0
        strikes = [key for key in s.keys if key in STRIKE_KEYS]
        off, s.holds = math.inf, False
        # (Who walks away from him strikes as he goes.)
        leaves = s.walks_on and not s.walk_forward
        if strikes and o.floored and not s.floored and not leaves and low:
            off = min((self.to_his_middle(k) - reaches for reaches in STRIKE_FROM[int(strikes[-1] != KICK_KEY)]), key=abs)
        if abs(off) > STRIKE_WALKS or s.aims > STRIKE_WAITS - 1e-6:
            s.aims, s.settled = 0.0, 0
            return
        if OUT_KEY in s.keys:
            s.keys, s.aims, s.settled = [OUT_KEY], 0.0, 0
            return
        s.keys = strikes[-1:]
        if s.punch is not None or s.kick is not None:
            s.holds = True
            return
        there = abs(off) < STRIKE_NEAR
        s.settled = s.settled + 1 if there else 0
        if s.settled > STRIKE_SETTLES:
            s.aims, s.settled = 0.0, 0
            return
        s.holds, s.aims, s.walks_on = True, s.aims + ACTION_SECONDS, False
        # (No farther at once than a step's key sends him.)
        s.place = self.stands_at(k) + (0.0 if there else min(max(off, -STEP_PLACE), STEP_IN_PLACE))
        s.walk_left, s.walk_forward = 0.0 if there else PLACE_WALK_SECONDS, off > 0.0

    def stands_at(self, k: int) -> float:
        """Where fighter `k` stands along the way it faces, in body heights: its
        hips and the middles of its two feet on average (`PLACES`)."""
        f = self.sides[k].f
        return float((f.own(f.pelvis[1])[0] + f.own(f.feet[0])[0] + f.own(f.feet[1])[0]) / 3.0)

    def keep_place(self, k: int) -> None:
        """Fighter `k`'s place for its next action: moved by the last step's key
        that came over the last one, if any, and within `PLACE_MOST` of where it
        stands; down, where it lies."""
        s, at = self.sides[k], self.stands_at(k)
        # (A step's key waits for a kick going out, `KICK_GOES_OUT`.)
        walked = [] if self.kick_goes_out(s) else [key for key in s.keys if key in (IN_KEY, OUT_KEY)]
        if walked and walked[-1] == IN_KEY:
            room = self.apart() - PLACE_ROOM
            most = room if room > PLACE_AT and not self.passing else math.inf
            s.place = min(max(s.place, at) + STEP_IN_PLACE, at + most)
        elif walked:
            s.place = min(s.place, at) - STEP_PLACE
        s.place = at if s.floored else min(max(s.place, at - PLACE_MOST), at + PLACE_MOST)

    def to_his_middle(self, k: int) -> float:
        """How far ahead of fighter `k`'s hips the middle of the other lies, half way from his hips to his jaw, along the
        floor, in body heights (`FALLEN_NEAR`)."""
        s, p = self.sides[k], self.data.site_xpos
        middle = 0.5 * float(sum(p[site][0] for site in self.other(k).upright))
        return (middle - float(p[s.f.pelvis[1]][0])) * s.f.facing / self.H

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
        (jaw, others), others_before = self.sees(k), s.others_before if self.looks(k) else None
        if as_began:
            hips = s.f.own(s.f.pelvis[1])
            jaw, others, others_before = hips + s.jaw_began, hips + s.others_began, None
        place_off = s.place - self.stands_at(k) if self.places else 0.0
        at_body = s.punch is not None and s.punch.at_body
        seen = s.f.observation(before, s.move, s.age, s.last, jaw, trunk, others, others_before, place_off, at_body)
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

    def _tell_bodies(self, s: Side, bodies) -> None:
        """MuJoCo passes over two bodies whose geoms, all together, cannot touch, by what the model set as it loaded
        (`body_contype`, the OR of its geoms', and `body_conaffinity`): set only on the geoms, a punching fist went
        through the other's head 152 times in 80 s and never landed (run pair20b, 2026-12-14; the user saw it in the
        film). So each of `bodies` is told what its geoms meet now."""
        m = self.model
        for b in bodies:
            geoms = s.body_geoms[b]
            m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[geoms])
            m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[geoms])

    def arms_guard(self, s: Side, guards: bool) -> None:
        """Both arms of side `s`, whole, stop what meets them, or nothing (`BLOCKS`)."""
        m, s.guards = self.model, guards
        m.geom_contype[s.guard_geoms], m.geom_conaffinity[s.guard_geoms] = s.guard_bits if guards else s.beside
        self._tell_bodies(s, s.guard_bodies)

    def leg_meets(self, s: Side, meets, arms=False) -> None:
        """Each part of side `s`'s legs meets what `meets` says (`Kick.meets`; one number for all):
        0, as a leg does that it stands on, nothing of the other fighter; and his arms too where `arms` says so."""
        m, o = self.model, self.sides[1 - self.sides.index(s)]
        parts = np.arange(LEG_PARTS)
        m.geom_contype[s.leg_geoms] = s.leg_bits[meets, 0, parts]
        m.geom_conaffinity[s.leg_geoms] = s.leg_bits[meets, 1, parts] | np.where(arms, o.guard_bits[0], 0)
        self._tell_bodies(s, s.leg_bodies)

    def bodies_pass(self, passing: bool) -> None:
        """The two fighters' trunks and heads pass each other, or meet: while one is down, and until they are clear of
        each other again, one walks over the other, as in the game (`World::note_passing_parts`)."""
        m, self.passing = self.model, passing
        for s, o in zip(self.sides, self.sides[::-1]):
            his = int(m.geom_contype[o.head_geom])
            mine = m.geom_conaffinity[s.trunk]
            m.geom_conaffinity[s.trunk] = mine & ~his if passing else mine | his
            self._tell_bodies(s, s.trunk_bodies)

    def bodies_clear(self) -> bool:
        """Whether no part of the one's trunk and head lies in the other's."""
        a, b = self.sides
        return all(self.clear(g, b.trunk) for g in a.trunk)

    def guard_met(self, s: Side, o: Side, punch: Punch) -> int | None:
        """Which part of his arms (`Side.guard_geoms`) the knuckles of side `s`'s punch have come to, side `o` blocking: the
        nearest within the fist's reach of its skin, of those that they have been clear of since the two began."""
        if not o.guards:
            punch.clear[:] = False
            return None
        off = np.array([self.knuckles_off(s, punch.hand, g) for g in o.guard_geoms])
        near = punch.clear & (off <= FIST_REACH)
        punch.clear |= off > FIST_REACH
        return int(np.argmin(np.where(near, off, np.inf))) if near.any() else None

    def clear(self, g: int, others) -> bool:
        """Whether geom `g` lies outside each of `others`, all balls and capsules."""
        return all(self.flesh_off(g, o) > 1.0 for o in others)

    def flesh_off(self, g: int, o: int) -> float:
        """How near geoms `g` and `o`, balls and capsules, come to each other, as a share of the flesh both carry."""
        m, d = self.model, self.data

        def line(g):
            half = d.geom_xmat[g].reshape(3, 3)[:, 2] * (m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
            return d.geom_xpos[g] - half, d.geom_xpos[g] + half

        return between(*line(g), *line(o)) / (m.geom_size[g][0] + m.geom_size[o][0])

    def kick_goes_out(self, s: Side) -> bool:
        """Whether side `s`'s kick is on its way out, and every other key waits for it."""
        return s.kick is not None and s.kick.age < KICK_GOES_OUT - 1e-6

    def foot_off(self, s: Side, o: Side) -> float:
        """How far side `s`'s nearer foot is from the line from side `o`'s belly to its head, in body heights."""
        p = self.data.site_xpos
        hips, jaw = (p[site][[0, 2]] for site in o.upright)
        belly = hips + BELLY_UP * (jaw - hips)
        up = jaw - belly
        off = []
        for end in s.foot_ends:
            from_belly = p[end][[0, 2]] - belly
            share = min(max(float(from_belly @ up) / max(float(up @ up), 1e-12), 0.0), 1.0)
            off.append(float(np.linalg.norm(from_belly - share * up)))
        return min(off) / self.H

    def _follow_push(self, s: Side, o: Side, sub: int) -> None:
        """After physics step `sub` of the action: side `s`'s kick lands as a foot or a shin of it first touches
        side `o`'s body or head, a foot having come faster than `LANDING_SPEED`, and from then on what its legs
        push `o` with, along the way `s` faces, adds up for `KICK_SPAN` steps, and the energy that it drives
        into him, of which its hit is the most within a blow's time. A hit on the head is measured by how it
        turns, as a fist's."""
        m, d, kick = self.model, self.data, s.kick
        push, touches, up, head, driven, foul = 0.0, False, 0.0, False, np.zeros(2), 0.0
        into_arms = np.zeros(2)
        force = np.zeros(6)
        for c in range(d.ncon):
            con = d.contact[c]
            leg, on = (con.geom1, con.geom2) if con.geom1 in s.whole_legs else (con.geom2, con.geom1)
            if leg not in s.whole_legs or on not in o.all_geoms or con.efc_address < 0:
                continue
            mujoco.mj_contactForce(m, d, c, force)
            world = con.frame.reshape(3, 3).T @ force[:3]
            # (The force that the contact's second geom feels.)
            push += float(world[0]) * s.f.facing * (1.0 if on == con.geom2 else -1.0)
            if force[0] > 0.0 and leg in s.kick_geoms and on in o.struck_geoms:
                touches, up, head = True, max(up, float(con.pos[2]) / self.H), head or on == o.head_geom
            if on in o.hurt_geoms or on in o.low_geoms:
                driven[int(on in o.low_geoms)] += force[0] * m.opt.timestep * self.closing(con)
                foul += force[0] * m.opt.timestep * float(on in o.low_geoms)
            if on in o.guard_geoms:
                into_arms[int(np.flatnonzero(o.guard_geoms == on)[0]) // 3] += force[0] * m.opt.timestep * self.closing(con)
        if kick.landed_after is None and touches and s.foot_speed > LANDING_SPEED:
            kick.landed_after, kick.landed_speed, kick.landed_up = kick.age, s.foot_speed, up
            o.since_kicked = 0.0
        if kick.landed_after is not None:
            if kick.steps < KICK_SPAN:
                kick.push += push * m.opt.timestep
                kick.foul += foul
            kick.driven += driven
            before = kick.past[:, kick.steps % BLOW_SUBSTEPS].copy()
            kick.past[:, kick.steps % BLOW_SUBSTEPS] = kick.driven
            kick.steps += 1
            kick.hit, kick.low = (max(most, float(now)) for most, now in zip((kick.hit, kick.low), kick.driven - before))
        # What it drives into each of his arms, from the key on, whether it gets past them or not.
        kick.into_arms += into_arms
        before = kick.arms_past[:, kick.age_steps % BLOW_SUBSTEPS].copy()
        kick.arms_past[:, kick.age_steps % BLOW_SUBSTEPS] = kick.into_arms
        kick.age_steps += 1
        kick.arms_most = np.maximum(kick.arms_most, kick.into_arms - before)
        if kick.touched_after is None and (kick.landed_after is not None or kick.arms_most.sum() > KICK_TOUCHES):
            kick.touched_after = kick.age
        if head and (kick.headed == 0 or kick.age_steps - kick.headed >= KICK_SPAN) and s.foot_speed > LANDING_SPEED:
            kick.headed = kick.age_steps
            # (From this engine step's first physics step, as a fist's.)
            o.blows.append((len(o.spins) - 1 - sub % 4, s, HeadKick(as_a_punch(kick.age))))
        # Each part of the leg meets his body once it is clear of it, and his thighs, once the kick has
        # landed and it is clear of them; and his arms while he blocks, once it is clear of both.
        met, arms = kick.meets.copy(), kick.arms.copy()
        for part, g in enumerate(s.leg_geoms):
            kick.arms[part] = o.guards and (kick.arms[part] or self.clear(g, o.guard_geoms))
            if kick.meets[part] == 0 and self.clear(g, o.struck_geoms):
                kick.meets[part] = 1
            if kick.meets[part] == 1 and kick.landed_after is not None and self.clear(g, o.thigh_geoms):
                kick.meets[part] = 2
        if np.any(met != kick.meets) or np.any(arms != kick.arms):
            self.leg_meets(s, kick.meets, kick.arms)

    def closing(self, con) -> float:
        """How fast the two sides of contact `con` came together over the physics step just solved, in metres a
        second: as it began and as it ended, halved. Times what they pushed each other with, that is the energy
        which the blow took from their motion, whatever else pushed on them."""
        m, d = self.model, self.data
        normal, jac, each = con.frame[:3], np.zeros((3, m.nv)), 0.0
        for geom, way in ((con.geom1, 1.0), (con.geom2, -1.0)):
            mujoco.mj_jac(m, d, jac, None, con.pos, m.geom_bodyid[geom])
            each += way * 0.5 * float(normal @ jac @ (self.qvel_then + d.qvel))
        return each

    def knuckles_off(self, s: Side, hand: int, g: int) -> float:
        """How far side `s`'s knuckles are from the skin of geom `g`, a capsule, in metres."""
        m, d = self.model, self.data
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

    def _where_arms_are(self, s: Side) -> None:
        """Where side `s`'s knuckles and its arms' parts are, which a landing is
        measured from (`FIST_WAY`: the physics step's beginning, else the engine
        step's)."""
        d = self.data
        s.knuckles_then = [d.site_xpos[k].copy() for k in s.knuckles]
        s.arm_then = [d.xipos[parts].copy() for parts in s.arm_parts]

    # -- an action ------------------------------------------------------
    def step(self, actions: np.ndarray):
        """Plays one action of each fighter (`actions`, 2 rows of `ACT`); gives
        what each sees next, its pay, whether it fell, whether its try ran
        out (the time limit, or the other's fall), and its info."""
        m, d = self.model, self.data
        actions = np.asarray(actions, dtype=np.float32)
        sides = self.sides
        for s in sides:
            s.knock_in -= ACTION_SECONDS
            if s.knock_in <= 0.0:
                s.knock_in, s.limp_left = math.inf, s.knock_limp
                d.qvel[s.f.root_speed] -= 0.0 if s.floored else s.knock_back * s.f.facing
        aims = [s.f.aims(a) for s, a in zip(sides, actions)]
        # Hurt, each is turned further than it asks, by muscles of less strength (`HURTS`).
        strengths = []
        for k, s in enumerate(sides):
            folded, tone, whole = self.hurt_now(s)
            if folded > 0.0:
                low, high = s.f.ranges.T
                aims[k] = np.clip(aims[k] + folded * FOLDS, low, high)
            strengths.append((s.up * tone, s.down * tone))
            s.is_hurt = bool(tone.min() < 0.95)
            if s.f.shoulders is not None:
                s.f.shoulders.left = s.left * np.array([whole, *(tone[arm[0]] for arm in ARM_PLACES)])
            s.turned = 0.0
        hips_before = [s.f.own(s.f.pelvis[1]) for s in sides]
        bodies_before = [self.body_x(k) for k in range(2)]
        tally = [{"effort": 0.0, "guard": 0.0, "unasked": 0.0, "proper": 0.0, "tiring": 0.0} for _ in sides]
        steps = 0
        h = m.opt.timestep
        for sub in range(STEPS_PER_ACTION):
            self._push_blows()
            for s in sides:
                if s.shove_force != 0.0:
                    d.xfrc_applied[s.chest_body, 0] += s.shove_force
            for s, a, aim, (up, down) in zip(sides, actions, aims, strengths):
                f = s.f
                if sub == s.delay:
                    f.set_aims(aim)
                    f.set_toes(a)
                    f.aim_trunk(s, a)
                f.move_trunk(s, sub)
                shares = strength_shares(f.speeds() / self.fastest, f.speed_strength_joints)
                if s.activation is None:
                    f.begin_answering(up, down)
                wanted = f.asked()
                s.activation = fe.switch_muscles(s.activation, wanted, up, down, h, s.switching)
                shares = shares * s.activation.reshape(-1)
                f.set_strength(up * shares[:JOINTS], down * shares[JOINTS:])
            self.qvel_then = d.qvel.copy()
            step_physics(m, d, [s.f for s in sides], strengths)
            for s in sides:
                s.f.read_shoulders(s)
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
                o = self.other(k)
                met = self.guard_met(s, o, punch)
                # What it is aimed at, and nothing else of him but the arms of one who blocks (`Punch.at_body`).
                aimed = o.back_geoms if punch.at_body else [o.head_geom]
                off, on = min((self.knuckles_off(s, punch.hand, g), g) for g in aimed)
                comes = punch.outside and off <= FIST_REACH
                punch.outside = off > FIST_REACH or punch.outside and off >= 0.0
                if met is not None or comes:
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
                    punch.blocked = met is not None
                    drove = self._start_blow(s, punch, moved, int(m.geom_bodyid[on]) if met is None else o.guard_bodies[met])
                    if punch.blocked:
                        # It is spent on his arm, which feels it, and does his head nothing (`BLOCKS`).
                        o.arms_took[met // 3] += drove
                    elif punch.at_body:
                        self._hits_his_body(s, o, punch, drove if on in o.hurt_geoms else 0.0)
                    elif self.pay in ("damage", "rock", "hard", "cube"):
                        # Measured from this engine step's first physics step.
                        o.blows.append((len(o.spins) - 1 - sub % 4, s, punch))
            if self.kicks:
                for k, s in enumerate(sides):
                    if s.kick is not None:
                        self._follow_push(s, self.other(k), sub)
                    now = d.site_xpos[s.foot_ends].copy()
                    s.foot_speed = float(np.max(np.linalg.norm(now - s.foot_then, axis=1))) / h
                    s.foot_then = now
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

    def hurt_now(self, s: Side) -> tuple[float, np.ndarray, float]:
        """How far side `s` is folded over his belly now, from 0 to 1, the share of its strength each of his joints'
        muscles has, and his trunk's own alone (`HURTS`)."""
        of = lambda course: min(sum(blow_hurts(j) * course_at(since, blow_hurts(j), course) for since, j in s.belly), 1.0)  # noqa: E731
        folded = of(FOLDED)
        tone = np.ones(JOINTS)
        tone[LEG_PLACES] -= LEGS_LOSE * of(LEGS_GONE)
        tone[ARM_PLACES[0] + ARM_PLACES[1]] -= ARMS_LOSE * folded
        for arm, left in zip(ARM_PLACES, s.arms_left):
            tone[arm] *= ARM_LEAST + (1.0 - ARM_LEAST) * left
        whole = 1.0 if s.floored else 1.0 - rock_loses(*s.rock)
        if s.limp_left > 0.0:
            whole = 0.0
        return folded, np.maximum(whole * tone, LEAST_TONE), max(whole, LEAST_TONE)

    def blows_fall(self, s: Side) -> bool:
        """Whether a fall of side `s` now is a blow's (`BODY_FALLS`, `ROCK_FALLS`)."""
        body = any(since < BODY_FALLS and blow_hurts(joules) >= BODY_FALLS_FROM for since, joules in s.belly)
        return body or s.rock[0] < ROCK_FALLS

    def _hurt_by_blows(self) -> None:
        """After an action: the clocks of the blows that hurt go on, and what the action's own did begins
        (`HURTS`)."""
        for k, s in enumerate(self.sides):
            for blow in (*s.belly, s.rock):
                blow[0] += ACTION_SECONDS
            kick = self.other(k).kick
            if self.hurting and kick is not None and kick.touched_after is not None:
                if not kick.struck:
                    kick.struck = True
                    s.belly = [[0.0, kick.felt], s.belly[0]]
                elif s.belly[0][1] < BODY_FELT <= kick.felt and s.belly[0][0] > KICK_SPAN * self.model.opt.timestep:
                    # It had done nothing that hurts, and does now: here the blow begins.
                    s.belly[0][0] = 0.0
                s.belly[0][1] = max(s.belly[0][1], kick.felt)
            if self.hurting and s.fist_hit > 0.0:
                s.belly = [[0.0, s.fist_hit], s.belly[0]]
            s.fist_hit = 0.0
            if self.hurting and s.turned >= ROCK_EVEN_ODDS:
                s.rock = [0.0, min(ROCK_DEPTH * s.turned / KNOCKOUT_TURN, 1.0)]
            s.limp_left = max(s.limp_left - ACTION_SECONDS, 0.0)
            # His arms come back to their strength, and lose some to what they stopped (`ARM_FULL`).
            if kick is not None:
                s.arms_took = s.arms_took + kick.arms_most - kick.arms_felt
                kick.arms_felt = kick.arms_most.copy()
            if self.hurting:
                s.arms_left = ((1.0 - (1.0 - s.arms_left) * math.exp(-ACTION_SECONDS / ARM_RECOVERS))
                               * np.exp(-s.arms_took / ARM_FULL))
            s.arms_took = np.zeros(2)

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

    def _start_blow(self, s: Side, punch: Punch, moved: np.ndarray, head: int) -> float:
        """The blow of side `s`'s punch landing on body `head`, the other's head, or a part of his arm that
        blocks (`weight_behind_fist`): the momentum that leaves the weight behind the fist
        and the head going on together along the fist's way, less what the
        touch gave this physics step, to be passed over `BLOW_SECONDS`. Gives the energy that takes from
        their motion, in joules."""
        m, d = self.model, self.data
        way = np.array([moved[0], 0.0, moved[2]])
        if np.linalg.norm(way) < 1e-9:
            return 0.0
        way /= np.linalg.norm(way)
        at = d.site_xpos[s.knuckles[punch.hand]].copy()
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
            if s.hand_geoms[punch.hand] in (con.geom1, con.geom2) and head in m.geom_bodyid[[con.geom1, con.geom2]]:
                mujoco.mj_contactForce(m, d, c, force)
                world = con.frame.reshape(3, 3).T @ force[:3]
                # The force geom2 feels from geom1, counted on the head.
                on_head = world if m.geom_bodyid[con.geom2] == head else -world
                given += float(on_head @ way) * m.opt.timestep
        momentum = max(closing, 0.0) / (1.0 / punch.landed_weight + struck_inverse) - given
        if momentum > 0.0:
            s.pushing.append((head, punch.hand, at, way, momentum, 0))
        return 0.5 * max(momentum, 0.0) * max(closing, 0.0)

    def _hits_his_body(self, s: Side, o: Side, punch: Punch, joules: float) -> None:
        """Side `s`'s punch has driven `joules` into side `o`'s belly or chest: it is paid, and hurts, as a kick of as many does
        (`kick_share`, `src/simulation/winded.rs`)."""
        punch.hit, o.fist_hit = joules, max(o.fist_hit, joules)
        full = fe.LANDING_PAY * KICK_PAY
        soon = min(max((fe.PUNCH_LATE - punch.age) / (fe.PUNCH_LATE - fe.LANDING_SOON), 0.0), 1.0)
        punch.landing_paid = full * kick_share(joules, 0.0, 0.0) * soon * straight_share(punch.landed_straight)
        s.owed += punch.landing_paid
        o.owed -= self.hit_cost * full * harm_share(joules, 0.0) * o.guards

    def _push_blows(self) -> None:
        """Each blow under way passes this physics step's share of its
        momentum to the struck head at the knuckles, along the fist's way, and
        the same back to the punching hand (`land_fist_blows`)."""
        m, d = self.model, self.data
        h = m.opt.timestep
        d.xfrc_applied[:] = 0.0
        for s in self.sides:
            going = []
            for struck, hand, at, way, momentum, done in s.pushing:
                t0, t1 = done * h, min((done + 1) * h, BLOW_SECONDS)
                share = 0.5 * (math.cos(math.pi * t0 / BLOW_SECONDS) - math.cos(math.pi * t1 / BLOW_SECONDS))
                force = way * momentum * share / h
                for body, push in ((struck, force), (s.hand_bodies[hand], -force)):
                    d.xfrc_applied[body, :3] += push
                    d.xfrc_applied[body, 3:] += np.cross(at - d.xipos[body], push)
                if t1 < BLOW_SECONDS:
                    going.append((struck, hand, at, way, momentum, done + 1))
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
                o.turned = max(o.turned, turn)
                share = {"rock": rock_share, "hard": hard_share, "cube": cube_share}.get(self.pay, damage_share)
                punch.landing_paid = fe.LANDING_PAY * share(turn, punch.landed_after) * straight_share(punch.landed_straight)
                s.owed += punch.landing_paid
                # (The one struck pays for the harm, however late it came.)
                o.owed -= self.hit_cost * fe.LANDING_PAY * share(turn, 0.0) * o.guards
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
            tally["effort"] += f.effort(ARM_PLACES[1 - hand] + NECK_AND_HEAD) + f.blades_effort(free=hand)
        elif s.kick is not None and s.kick.age < KICK_EFFORT_FREE:
            # The legs', the trunk's and the arms' work is a kick's.
            tally["effort"] += f.effort(NECK_AND_HEAD)
        else:
            tally["effort"] += f.effort() + f.blades_effort()
        tally["tiring"] += self.tire(s, hand if punch is not None and punch.age < PUNCH_TIRES_FREE else None)
        offs = f.guard_off()
        # (Its arms balance a fighter who kicks, and go where they stop what comes at one who blocks: no guard is asked
        # of them.)
        if s.kick is None and s.move != BLOCKING:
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
            elif s.kick is None:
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
        every = {PACED: PACED_EVERY, MASHING: MASH_EVERY, KICKER: MASH_EVERY, BLOCKER: MASH_EVERY, HOLDER: HOLD_EVERY}.get(s.player, MOVE_EVERY)
        if s.player != IDLE and self.rng.integers(every) == 0:
            fallen, pick = self.other(k).floored, int(self.rng.integers(10))
            if fallen and HIT_THE_FALLEN:
                key = drawn_key(s.player, pick, self.to_his_middle(k), True, s.near_him, s.leaves)
            else:
                key = drawn_key(s.player, pick, self.apart(), fallen)
            if s.player in (MASHING, KICKER, BLOCKER) and key != BLOCK_KEY:
                # Not before the last is over.
                stepping = s.walk_left > (PLACE_WALK_SECONDS - WALK_SECONDS if self.places else 0.0)
                if stepping if key in (IN_KEY, OUT_KEY) else s.punch is not None or s.kick is not None:
                    key = NO_KEY
            if key in (HOLD_IN, HOLD_OUT, LET_GO):
                # A step's key goes down, which is a step's too, or comes up; down on the floor too, for when he is up again.
                held = (key == HOLD_IN) - (key == HOLD_OUT)
                key = NO_KEY if held in (0, s.held) else IN_KEY if held > 0 else OUT_KEY
                s.held_for = s.held_for if held == s.held else 0
                s.held = held
            # (Nothing for a fighter that is down to do but rise, and no blow at one: `RISES`. Nor another while one waits:
            # `goes_there_first`; nor at one whom he has walked past, whom he would turn round to in the game.)
            spared = (fallen and not HIT_THE_FALLEN or s.holds or self.to_his_middle(k) < 0.0) and key in STRIKE_KEYS
            # (Nor any other while he holds the block's.)
            if key != NO_KEY and not s.floored and not spared and s.block_left <= 0.0:
                if key == BLOCK_KEY:
                    # A step waiting is not taken any more: he holds his ground.
                    s.block_left, s.keys = float(BLOCK_HELD[pick]), [key for key in s.keys if key not in (IN_KEY, OUT_KEY)]
                else:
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
        felled = [False, False]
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
                        # A fall, unless it had only just stood up, or a blow put it down.
                        by_blow = self.hurting and self.blows_fall(s) or s.limp_left > 0.0
                        fell[k] = fell[k] or s.up_for >= STEADY_SECONDS and not by_blow
                        felled[k] = by_blow
                        s.floored = went[k] = True
            # Over one who is down the other walks, until the two are clear of each other.
            down = any(s.floored for s in self.sides)
            if down != self.passing and (down or self.bodies_clear()):
                self.bodies_pass(down)
        # What the kicks to their bodies cost the two (`HIT_COST`).
        for s, o in zip(self.sides, self.sides[::-1]):
            if s.kick is not None and s.kick.touched_after is not None:
                harm = harm_share(s.kick.felt, s.kick.low)
                o.owed -= self.hit_cost * fe.LANDING_PAY * KICK_PAY * (harm - s.kick.cost) * o.guards
                s.kick.cost = harm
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
                if punch.over_him and FIST_TOWARD_SHARE > 0.0:
                    gained = max(1.0 - self.fist_off(k, punch.hand, punch.at_body) / max(punch.off, 1e-3) - punch.come, 0.0)
                    punch.come += gained
                    soon = min(max((fe.PUNCH_LATE - punch.age) / (fe.PUNCH_LATE - fe.LANDING_SOON), 0.0), 1.0)
                    paid += fe.LANDING_PAY * FIST_TOWARD_SHARE * gained * soon
                task = paid + (math.exp(-4.0 * speed**2) if self.punch_still else 1.0)
            else:
                stepped = body_speed if self.step_pay == "body" else speed
                wanted = self.speeds[s.move] if s.move < len(self.speeds) else 0.0
                task = paid + math.exp(-4.0 * (stepped - wanted) ** 2)
            off = s.place - self.stands_at(k)
            if self.places:
                share = place_share(off, punch is not None)
                # (One who blocks holds his ground. Costing him nothing, a school for blocks alone taught him to walk
                # away backward behind his arms, out of reach of every blow: run block_e, 2027-01-02.)
                # (Nor does one who punches at a man on the floor go back from him, where he may step in as far as he likes: in schools
                # that charged nothing for it the AI stood 31 cm off its place on average, and hammering PUNCH over him took it 25
                # to 47 cm back: 2027-01-02.)
                told = s.move in (fe.ADVANCE, fe.RETREAT, BLOCKING) or punch is not None and punch.over_him and off > 0.0
                task = paid + share - (self.place_cost * (1.0 - share) if told else 0.0)
                if s.walks_on and not s.floored:
                    # Told to walk on, he is paid for how fast he goes that way (`WALK_PAY`).
                    way, asked = (1.0, WALK_SPEEDS[0]) if s.walk_forward else (-1.0, WALK_SPEEDS[1])
                    share = way * (self.stands_at(k) - s.stood_at) / ACTION_SECONDS * self.H / asked
                    task = paid + self.walk_pay * min(max(share, -1.0), WALK_MOST)
            kick = s.kick
            if kick is not None:
                # A kick is paid by the damage it does, and at first by how near a foot comes to him, wherever its
                # fighter goes meanwhile (`KICK_FULL_HIT`, `KICK_TOWARD_SHARE`).
                late = lambda after: min(max((KICK_LATE - after) / (KICK_LATE - KICK_SOON), 0.0), 1.0)  # noqa: E731
                come = 1.0 - self.foot_off(s, self.other(k)) / max(kick.off, 1e-3)
                gained = max(come - kick.out, 0.0)
                kick.out += gained
                paid += fe.LANDING_PAY * KICK_TOWARD_SHARE * gained * late(kick.age)
                if kick.touched_after is not None:
                    share = kick_share(kick.felt, kick.low, kick.foul, kick.over_him)
                    if share > kick.paid and kick.age > kick.touched_after + KICK_SPAN * self.model.opt.timestep:
                        kick.worst_after = kick.age
                    paid += fe.LANDING_PAY * KICK_PAY * (share - kick.paid) * late(kick.touched_after)
                    kick.paid = share
                    if kick.set_off and self.feet_up(s) < KICK_BACK and not (went[k] or fell[k]):
                        # Both feet stand again, and the kick is over (`_follow_kick`).
                        earned = fe.LANDING_PAY * KICK_PAY * max(share, 0.0) * late(kick.touched_after)
                        since = kick.age + ACTION_SECONDS - (kick.worst_after or kick.touched_after)
                        paid += earned * KICK_BACK_PAY * back_share(since)
                task = paid + 1.0
            # Which way it is told to walk on, how fast it goes that way, in metres a second, and whether it walks into the other.
            walks = (1.0 if s.walk_forward else -1.0) if s.walks_on and not s.floored else 0.0
            gone = walks * (self.stands_at(k) - s.stood_at) / ACTION_SECONDS * self.H
            weights = np.ones(JOINTS)
            if s.first_after_key:
                weights[:] = 0.0
            elif kick is not None:
                weights[:] = fe.PUNCH_BODY_JUMP
                weights[LEG_PLACES + ARM_PLACES[0] + ARM_PLACES[1]] = 0.0
            elif punch is not None:
                weights[ARM_PLACES[punch.hand]] = 0.0
                weights[TRUNK_PLACES + LEG_PLACES] = fe.PUNCH_BODY_JUMP
            elif s.move == BLOCKING:
                # (What comes at him comes at once: so must he.)
                weights[:] = fe.PUNCH_BODY_JUMP
            jump = float(np.mean(weights * (action[:JOINTS] - s.last[:JOINTS]) ** 2))
            t = tally[k]
            if s.f.toes_act is not None:
                # The toes' muscles priced as the other joints': the legs' weight, their work besides.
                jump += float(weights[LEG_PLACES[0]] * np.sum((action[fe.TOES] - s.last[fe.TOES]) ** 2) / JOINTS)
                t["effort"] += steps * s.f.toes_effort(action)
            if s.f.shoulders is not None:
                # The shoulder blades' aims' jumps as the arms' joints' are priced, each its arm's.
                blades = weights[[arm[0] for arm in ARM_PLACES]]
                jump += float(np.sum(blades * (action[fe.BLADES] - s.last[fe.BLADES]) ** 2) / JOINTS)
            # How far its face is off the other's as the action ends (`EYES`).
            eyes = s.f.eyes_off(self.sees(k)[0])
            ends = s.f.past_ends(legs=kick is None)
            pay = (task + t["proper"] - fe.EFFORT_COST * t["effort"] / steps - fe.GUARD_COST * t["guard"] / steps
                   - fe.UNASKED_PUNCH_COST * t["unasked"] / steps - fe.AIM_JUMP_COST * jump - self.eyes * eyes
                   - self.ends * ends - self.crowding * crowd - self.tiring * t["tiring"] / steps + self.up_pay)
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
                    "place_off": abs(off) if self.places else 0.0, "tiring": t["tiring"] / steps, "straight": 0.0,
                    "kicked": 0.0, "kick_landed": 0.0, "kick_speed": 0.0, "kick_up": 0.0, "kick_told": 0.0, "kick_push": 0.0, "kick_hit": 0.0,
                    "kick_low": 0.0, "kick_foul": 0.0, "kick_out": 0.0, "kick_fell": 0.0, "kick_felled": 0.0,
                    "kick_over": 0.0, "kick_back": 0.0, "body_landed": 0.0, "body_hit": 0.0,
                    "hurt": float(s.is_hurt), "hurt_fell": float(felled[k]),
                    "blocks": float(s.move == BLOCKING), "rear": 0.0, "kick_arms": 0.0, "other_down": float(was_down[1 - k]),
                    "arms_left": float(s.arms_left.mean()), "walks": walks, "went": gone,
                    "pushes": float(walks > 0.0 and self.pushed())}
            if kick is not None and kick.landed_after is not None and not kick.counted:
                kick.counted = True
                info["kick_landed"], info["kick_speed"], info["kick_up"] = 1.0, kick.landed_speed, kick.landed_up
            # A fall soon after its own kick's key, or after a kick landed on it.
            down_now = went[k] if self.rises else fell[k]
            info["kick_fell"] = float(down_now and s.since_kick < KICK_FALLS)
            info["kick_felled"] = float(down_now and s.since_kicked < KICK_FALLS)
            s.since_kick, s.since_kicked = s.since_kick + ACTION_SECONDS, s.since_kicked + ACTION_SECONDS
            if punch is not None and punch.blocked and not getattr(punch, "counted", False):
                # It landed on an arm that blocked it.
                punch.counted = True
                info["guard_hit"], info["guard_hit_speed"] = 1.0, punch.landed_speed
            if punch is not None and punch.landing_paid is not None and not getattr(punch, "counted", False):
                punch.counted = True
                info["landed"], info["landing_speed"] = 1.0, punch.landed_speed
                info["head_turn"] = getattr(punch, "head_turn", 0.0)
                info["landing_weight"] = punch.landed_weight
                info["straight"] = punch.landed_straight
                info["body_landed"], info["body_hit"] = float(punch.at_body), punch.hit
            pays.append(pay)
            infos.append(info)
        self._hurt_by_blows()
        for k, s in enumerate(self.sides):
            self.walks_on(k)
        walks = [s.walk_left > 0.0 for s in self.sides]
        walks_in = [walk and s.walk_forward for walk, s in zip(walks, self.sides)]
        for k, (s, info) in enumerate(zip(self.sides, infos)):
            self._follow_kick(s, info)
            self.makes_room(k, walks, walks_in[1 - k])
            self.goes_there_first(k)
            self.keep_place(k)
            self._next_move(k, s, info, self.arrived(k))
            s.stood_at = self.stands_at(k)
        for s, now in zip(self.sides, went):
            if s.floored:
                # Down, it is asked to stand, with no step and no blow under way, nor any key waiting.
                s.keys = []
                if s.kick is not None:
                    self.leg_meets(s, 0)
                if s.guards:
                    self.arms_guard(s, False)
                s.punch, s.kick, s.walk_left, s.move, s.first_after_key = None, None, 0.0, fe.STAND, False
                s.block_left = 0.0
                s.age = 0.0 if now else s.age
        # A knockout ends the try for both as a time limit does, as the
        # engine's pairs end it (`pairs.rs`).
        # (So does walking past each other and out of one another, where the game turns both round.)
        past = self.apart() < 0.0 and not self.passing
        out_of_time = self.knocked_out or self.time >= self.limit or past
        if ONE_DOWN:
            out_of_time = out_of_time or not any(s.floored or s.limp_left > 0.0 or s.knock_in < math.inf for s in self.sides)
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
                s.before, s.others_before = s.f.reading(), self.sees_him(k)[1]
        return obs, np.array(pays, dtype=np.float32), np.array(fell), np.array(ran_out), infos

    def feet_up(self, s: Side) -> float:
        """How far over where it stands in the stance the higher foot of side `s` is, in body heights."""
        return max(float(s.f.own(foot)[1]) - stands for foot, stands in zip(s.f.feet, self.stance_feet))

    def _follow_kick(self, s: Side, info: dict) -> None:
        """The kick under way an action on: over once a foot, having set off, is back down and both stand, or
        once it has waited, or lasted, too long; `info` told how near to him a foot had come, and of one that
        landed how long after that it was over."""
        kick = s.kick
        if kick is None:
            return
        kick.age += ACTION_SECONDS
        up = self.feet_up(s)
        if kick.set_off:
            over = up < KICK_BACK
        else:
            kick.set_off = up > KICK_SET_OFF
            over = not kick.set_off and kick.age > KICK_WAITS
        if over or kick.age > KICK_MOST:
            self._end_kick(s)
            info["kick_out"], info["kick_arms"] = kick.out, float(kick.arms_most.sum())
            if kick.landed_after is not None:
                info["kick_over"], info["kick_back"] = 1.0, kick.age - (kick.worst_after or kick.landed_after)
                info["kick_told"], info["kick_push"], info["kick_foul"] = 1.0, kick.push, kick.foul
                info["kick_hit"], info["kick_low"] = kick.hit, kick.low

    def _end_kick(self, s: Side) -> None:
        s.kick = None
        self.leg_meets(s, 0)

    def _next_move(self, k: int, s: Side, info: dict, arrived: tuple[bool, bool]) -> None:
        """The punch of side `s`, fighter `k`, under way goes on or is over, and the keys that came over
        the action take effect, as the engine's AI fighters take them
        (`World::follow_punch`, `World::choose_move`): a punch's key starts
        its punch, a step's key a walk, which
        ends as the fighter has `arrived`; and a block's key,
        while it is held and no blow goes out or begins, the block."""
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
        s.walk_left = max(s.walk_left - ACTION_SECONDS, 0.0)
        s.block_left = max(s.block_left - ACTION_SECONDS, 0.0)
        keys, s.keys = s.keys, []
        punched = [key for key in keys if key in STRIKE_KEYS]
        walked = [key for key in keys if key in (IN_KEY, OUT_KEY)]
        kicking = self.kick_goes_out(s)
        if punched and (s.holds or kicking or s.punch is not None and s.punch.age < PUNCH_GOES_OUT - 1e-6
                        or s.kick is not None and punched[-1] == KICK_KEY):
            # The next blow waits for the one going out, and a kick for the kick before to be over.
            s.keys, punched = punched[-1:], []
        if walked and kicking:
            s.keys, walked = s.keys + walked[-1:], []
        if walked:
            s.walk_left = PLACE_WALK_SECONDS if self.places else WALK_SECONDS
            s.walk_forward = walked[-1] == IN_KEY
        if self.places and arrived[0 if s.walk_forward else 1]:
            s.walk_left = 0.0
        was = s.move
        going_out = kicking or s.punch is not None and s.punch.age < PUNCH_GOES_OUT - 1e-6
        if s.block_left > 1e-6 and not punched and not going_out:
            # He blocks: whatever is left of a blow or a step is over, and he holds his ground.
            if s.kick is not None:
                self._end_kick(s)
            if not s.guards:
                self.arms_guard(s, True)
                s.place = self.stands_at(k)
            s.punch, s.walk_left, s.move = None, 0.0, BLOCKING
            s.age = s.age + ACTION_SECONDS if was == BLOCKING else 0.0
            return
        if s.guards:
            self.arms_guard(s, False)
        if punched and punched[-1] == KICK_KEY:
            s.punch, s.kick = None, Kick()
            s.kick.over_him = self.sides[1 - self.sides.index(s)].floored
            s.kick.off = self.foot_off(s, next(o for o in self.sides if o is not s))
            s.move, s.age, s.first_after_key, s.since_kick = KICKING, 0.0, True, 0.0
            info["kicked"] = 1.0
            return
        if punched:
            hand, at_body = 0 if punched[-1] == JAB_KEY else 1, punched[-1] == BODY_KEY
            if self.one_punch or at_body:
                # The arm it would take now (`ONE_PUNCH`).
                hand = int(s.last[ARM] > 0.0)
            if s.kick is not None:
                self._end_kick(s)
            s.punch = Punch(hand, self.reach(s, hand), at_body)
            s.punch.over_him, s.punch.off = self.other(k).floored, self.fist_off(k, hand, at_body)
            s.place -= s.creep
            s.move, s.age, s.first_after_key = (JAB if hand == 0 else CROSS), fe.PUNCH_CLOCK_START, True
            info["punched"], info["rear"] = 1.0, float(hand)
            return
        # (A step's key cuts no blow off: his place moves on with it.)
        if s.punch is not None or s.kick is not None:
            s.age += ACTION_SECONDS
            return
        s.move = (fe.ADVANCE if s.walk_forward else fe.RETREAT) if s.walk_left > 0.0 else fe.STAND
        # (A walk still short of its place after one stride begins another: `STEP_IN_PLACE`.)
        again = s.walk_left > 0.0 and s.age + ACTION_SECONDS >= WALK_SECONDS - 1e-6
        s.age = 0.0 if s.move != was or walked or again else s.age + ACTION_SECONDS


INFO_NAMES = ("task", "effort", "guard", "jump", "speed", "move", "proper", "landed", "landing_speed", "punched",
              "guard_hit", "guard_hit_speed", "shaping", "head_turn", "landing_weight", "body_speed", "eyes", "ends",
              "down", "rose", "crowd", "place_off", "tiring", "straight", "kicked", "kick_landed", "kick_speed", "kick_up",
              "kick_told", "kick_push", "kick_hit", "kick_low", "kick_foul", "kick_out", "kick_fell",
              "kick_felled", "kick_over", "kick_back", "hurt", "hurt_fell", "blocks", "rear", "kick_arms", "other_down",
              "arms_left", "paid", "walks", "went", "pushes", "body_landed", "body_hit")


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
