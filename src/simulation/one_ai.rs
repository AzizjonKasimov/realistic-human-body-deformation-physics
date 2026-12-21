//! One AI for all of a side-view fighter's moves, never held to a recorded
//! motion (the user's rule, 2026-12-04: recordings may teach the AI how a
//! person moves, as a style it is scored on, but nothing holds it to a
//! recorded pose or to a band around one).
//!
//! It sees the fighter's own body (how its hips stand and move, each joint's
//! turn and speed, where its feet and fists are), the move the player wants
//! (`MOVES`), how long ago that move began, and where the other fighter's jaw
//! is; never the recording's poses or how far into one it is. It aims each
//! joint anywhere in that joint's own range (`free_turns`), not past a
//! recorded pose. Training rewards it for what the move is for
//! (`task_reward`: standing still, going forward or back at a walk, a punch
//! landing on the head) and for moving as a person does, scored by a judge
//! that learns to tell the recorded moves from the AI's (`train.py --one-ai`,
//! after Peng et al. 2021, "AMP: Adversarial Motion Priors"), from what the
//! fighter did over each action (`amp_features`) against the same of the
//! recordings (`amp_reference`).
//!
//! It starts from the five AIs of one move each, copying what they do
//! (`teacher_action`), then practises on its own.

use super::follow::{fighter_of, has_toes, lean_up, read_fighter, read_pose, Follower, Reading};
use super::mover::{Mover, Trunk};
use super::training::{Clip, ACTION_SCALE, ACTION_SIZE, METRES, POSE_JOINTS};
use super::*;
use crate::profile::Place;
use crate::profile::{Hinge, Side};

/// The moves the one AI makes, in the order of the move it sees
/// (`free_observation`): the five the game plays.
pub const MOVES: [Clip; 5] = [
    Clip::Stand,
    Clip::Advance,
    Clip::Retreat,
    Clip::Jab,
    Clip::Cross,
];

/// How long after a move began the AI's clock of it stops counting, in
/// seconds: longer than a punch takes, and a step or the guard looks alike
/// from then on.
const MOVE_AGE_MOST: f64 = 2.0;

/// How many numbers the one AI sees for a fighter whose feet bend at the
/// toes: its body (49), the move (5), the move's age (1), and the other's
/// jaw (3).
pub const FREE_OBSERVATION: usize = 5 + 2 * POSE_JOINTS + 8 + 4 + MOVES.len() + 1 + 3;

/// How many more numbers the one AI sees of a fighter whose trunk turns
/// (`trunk_now`): how far its pelvis and each shoulder are turned, and how
/// fast. They come after its feet and fists, and its toes', if any.
pub const TRUNK_SEEN: usize = 6;

/// How many more numbers the one AI sees with
/// `Materials::ai_present_speeds`: how fast its pelvis and its chest lean
/// (`present_motion`), after its trunk's and before the move, so that what
/// is read counting from either end keeps its place (the joints' turns
/// from the start, the move's flags and age from the end, `one_ai.py`).
pub const PRESENT_SEEN: usize = 2;

/// The moments, in seconds from now, at which the one AI sees where its move
/// list wants it, with `Materials::ai_targets` (`targets_seen`): now, and a
/// moment ahead so that it can get ready, as HoloBoxing's controller sees
/// its targets 20 to 100 ms ahead (Ma, Zhang et al. 2026) and GMT's 2 s
/// ahead (Chen et al. 2025).
pub const TARGET_TIMES: [f64; 3] = [0.0, 0.1, 0.2];

/// How many numbers the one AI sees of its targets, with
/// `Materials::ai_targets`: at each of `TARGET_TIMES`, where its lead fist,
/// its rear fist and its hips should be from where its hips are (two each)
/// and how far its chest should lean (one). They come after its present
/// speeds, if any, and before the move, so that what is read counting from
/// either end keeps its place.
pub const TARGETS_SEEN: usize = 7 * TARGET_TIMES.len();

/// The parts of the other fighter's body the one AI sees with
/// `Materials::ai_sees_body`, in the order it sees them (`body_places`): the
/// ends of its trunk's bones and its head, then each limb's joints, the
/// lead side's before the rear's. The practice in MuJoCo shows the same
/// (`fighter_env.BODY_PARTS`). Others who taught humanoids to box show them
/// the opponent's hands and trunk, or its hips, hands and feet
/// (RoboStriker, Yin et al. 2026; HoloBoxing, Ma, Zhang et al. 2026; X-Box,
/// Liu et al. 2026); here the whole body, and its speeds, which none of
/// them give.
pub const BODY_PARTS: [&str; 17] = [
    "hips",
    "waist",
    "neck",
    "jaw",
    "crown",
    "lead shoulder",
    "rear shoulder",
    "lead elbow",
    "rear elbow",
    "lead fist",
    "rear fist",
    "lead knee",
    "rear knee",
    "lead heel",
    "rear heel",
    "lead ball",
    "rear ball",
];

/// Where each of `BODY_PARTS` is, in body heights in a fighter's own frame.
pub(crate) type BodyPlaces = [Place; BODY_PARTS.len()];

/// How many numbers the one AI sees of the other fighter's body, with
/// `Materials::ai_sees_body`: each part's place from the AI's own hips and
/// its speed, two each (`body_seen`). They come last, after its own last
/// action, so that what is read counting from the start keeps its place.
pub const BODY_SEEN: usize = 4 * BODY_PARTS.len();

/// How far a step's key moves the place of the one AI's fighter, in body
/// heights, back (30 cm) and in (44 cm: at 30, the user, 2026-12-21: "now step
/// in is a bit too short"), and how far off it that place may lie at most,
/// with `Materials::ai_keeps_place`; and how near the other fighter's hips a
/// step in may take its own: the practice's (`pair_env.STEP_PLACE`,
/// `STEP_IN_PLACE`, `PLACE_MOST`, `CROWDING_ROOM`).
pub(crate) const STEP_PLACE: f64 = 0.17;
pub(crate) const STEP_IN_PLACE: f64 = 0.25;
const PLACE_MOST: f64 = 0.30;
pub(crate) const PLACE_ROOM: f64 = 0.45;

/// How near its place, in body heights, a fighter must stand for a step to
/// end there, and how long after its key a step ends at the latest, in
/// seconds, in place of `ai_fighters::WALK_SECONDS`: told to stand after that,
/// wherever it had got to, the AI, whose step back was slow, never got there
/// (`pair_env.PLACE_NEAR`, `PLACE_WALK_SECONDS`).
pub(crate) const PLACE_NEAR: f64 = 0.03;
pub(crate) const PLACE_WALK_SECONDS: f64 = 1.5;

/// Where a fighter stands along the way it faces, in body heights in its own
/// frame: its hips and the middles of its two feet on average, so that a step
/// must take the feet, not the weight alone (`pair_env.stands_at`).
pub(crate) fn stands_at(fighter: &Reading) -> f64 {
    (fighter.hips.0 + fighter.feet[0].0 + fighter.feet[1].0) / 3.0
}

/// The place of the one AI's fighter for its next action, with
/// `Materials::ai_keeps_place`: `place` (none: a fighter just begun, or down,
/// is at its place) as the step's key that came since its last action moves it
/// (`stepped`, whether in), from where the fighter stands, `at`, or beyond;
/// never nearer the other fighter than `PLACE_ROOM`, whatever brought it
/// there, the `room` to there less than none where it stands too near; and
/// never more than `PLACE_MOST` off (`pair_env.PairPractice.keep_place`).
/// Kept so only from a step's key, as first built (2026-12-21), the place of a
/// fighter that got up against the other, or crept up to it over a run of
/// punches, was where it stood: two fighters 0.22 apart stayed so for good.
pub(crate) fn place_kept(place: Option<f64>, at: f64, stepped: Option<bool>, room: f64) -> f64 {
    let place = place.unwrap_or(at);
    let moved = match stepped {
        Some(true) => place.max(at) + STEP_IN_PLACE,
        Some(false) => place.min(at) - STEP_PLACE,
        None => place,
    };
    moved.min(at + room).clamp(at - PLACE_MOST, at + PLACE_MOST)
}

/// Where each of `BODY_PARTS` of side-view fighter `other` is, in fighter
/// `body`'s own frame: its fists by the middles of its hands and its chest by
/// its two ends, as a fighter reads its own (`read_fighter`, `chest_ends`),
/// its jaw where punches aim (`World::opponents_head`).
pub(crate) fn body_places(world: &World, body: usize, other: usize) -> BodyPlaces {
    let (_, frame) = fighter_of(world, body);
    let (rig, _) = fighter_of(world, other);
    let bone = |index: usize| &world.bones[index];
    let fist = |side: usize| {
        let hand = bone(rig.hands[side]);
        lerp(hand.a, hand.b, 0.5)
    };
    let (waist, neck) = world.chest_ends(&rig);
    let skull = bone(rig.skull);
    [
        bone(rig.pelvis).b,
        waist,
        neck,
        lerp(skull.a, skull.b, super::mover::AIM_UP_THE_SKULL),
        skull.b,
        bone(rig.upper_arms[0]).a,
        bone(rig.upper_arms[1]).a,
        bone(rig.forearms[0]).a,
        bone(rig.forearms[1]).a,
        fist(0),
        fist(1),
        bone(rig.shins[0]).a,
        bone(rig.shins[1]).a,
        bone(rig.feet[0]).a,
        bone(rig.feet[1]).a,
        bone(rig.feet[0]).b,
        bone(rig.feet[1]).b,
    ]
    .map(|place| frame.own(place))
}

/// What the one AI sees of the other fighter's body (`BODY_SEEN` numbers),
/// its parts at `now` in the AI's fighter's own frame and at `before` an
/// action ago, `dt` seconds (none: a fighter just begun sees it still), its
/// own hips at `hips`: for each part, how far forward and up it is from
/// those hips, in body heights, then how fast it moved forward and up over
/// the action, in body heights a second. All zeros with no other fighter.
pub(crate) fn body_seen(
    now: Option<&BodyPlaces>,
    before: Option<&BodyPlaces>,
    hips: Place,
    dt: f64,
) -> [f32; BODY_SEEN] {
    let mut out = [0.0; BODY_SEEN];
    let Some(now) = now else {
        return out;
    };
    let before = before.unwrap_or(now);
    for ((seen, now), before) in out.chunks_exact_mut(4).zip(now).zip(before) {
        seen[0] = (now.0 - hips.0) as f32;
        seen[1] = (now.1 - hips.1) as f32;
        seen[2] = ((now.0 - before.0) / dt) as f32;
        seen[3] = ((now.1 - before.1) / dt) as f32;
    }
    out
}

/// What a fighter's move list wants of it at a moment (`targets_of`): where
/// its knuckles (the lead's first) and the middle of its hips should be, in
/// body heights in its own frame, and how far its chest should lean
/// forward from upright, in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Targets {
    pub(crate) fists: [Place; 2],
    pub(crate) hips: Place,
    pub(crate) chest: f64,
}

/// What the move list, a ghost of the hand-written moves (`Mover::ghost_of`),
/// wants now: where its pose puts the knuckles and the hips, and the lean of
/// the line from the waist to the foot of the neck, as `follow::chest_lean`
/// reads a fighter's thoracic bone, which runs between those two.
pub(crate) fn targets_of(ghost: &Mover) -> Targets {
    let joints = crate::profile::Joints::of(&ghost.pose());
    Targets {
        fists: joints.knuckles,
        hips: joints.hips,
        chest: lean_up(joints.waist, joints.neck),
    }
}

/// What the one AI sees of its targets (`TARGETS_SEEN` numbers): the move
/// list `ghost` taken on by steps `dt` long to each of `TARGET_TIMES` (a duck
/// no faster than `duck_most`, `World::duck_most`), no key pressed in
/// between, and at each, where it wants the lead fist, the rear fist and the
/// hips from `hips`, where the fighter's hips are now, and its chest's lean.
pub(crate) fn targets_seen(ghost: &Mover, hips: Place, dt: f64, duck_most: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(TARGETS_SEEN);
    let mut ahead = ghost.clone();
    let mut steps = 0;
    for &time in &TARGET_TIMES {
        let at = libm::round(time / dt) as usize;
        while steps < at {
            ahead.advance_ghost(dt, duck_most);
            steps += 1;
        }
        let wanted = targets_of(&ahead);
        for place in [wanted.fists[0], wanted.fists[1], wanted.hips] {
            out.push((place.0 - hips.0) as f32);
            out.push((place.1 - hips.1) as f32);
        }
        out.push(wanted.chest as f32);
    }
    out
}

/// How much each target counts in `target_share`: each fist, the hips, and
/// the chest's lean, together 1.
const FIST_SHARE: f64 = 0.3;
const HIPS_SHARE: f64 = 0.25;
const CHEST_SHARE: f64 = 0.15;

/// How fast a target's share falls off with the distance from it: for a
/// place, exp(-40 d^2) with d in metres, DeepMimic's reward for its
/// character's hands and feet (Peng et al. 2018), about 0.87 at 6 cm, 0.67
/// at 10 and 0.2 at 20; for the chest, exp(-10 a^2) with a in radians,
/// about 0.67 at 0.2 rad (11 degrees) and 0.2 at 0.4.
const TARGET_SHARPNESS: f64 = 40.0;
const CHEST_SHARPNESS: f64 = 10.0;

/// How far a place's slowly falling pay reaches, in metres (`target_share`'s
/// `tail`): exp(-d / 0.25), about 0.79 at 6 cm, 0.45 at 20, 0.20 at 40 and
/// 0.09 at 60, where exp(-40 d^2) gives 0.03 at 30 and 0.0005 at 40. The
/// punch trace of run tgt150k (2026-12-12) found the cross's fist paid
/// 0.00 for 0.2 s once the list's fist had run 40 to 60 cm ahead of it, so
/// that throwing it earned no more than not throwing it.
const TARGET_TAIL_METRES: f64 = 0.25;

/// How near side-view fighter `fighter` is to what its move list wants
/// (`wanted`), from 0 to 1, its chest leaning `chest` radians forward
/// (`follow::chest_lean`): each fist and the hips by how far they are from
/// where they should be, and the chest by how far its lean is from the one
/// it should have (`training::Practice::target_pay`). The feet are the AI's
/// own to place. With `tail` above 0, that share of each place's pay falls
/// off slowly with the distance instead (`TARGET_TAIL_METRES`), so that a
/// fist far behind its target still earns something for coming nearer
/// (`training::Practice::target_tail`). The hips count `hips` times their
/// share (1 as before; `training::Practice::target_hips`), so that most of
/// all is `target_most(hips)`.
pub(crate) fn target_share(
    fighter: &Reading,
    chest: f64,
    wanted: &Targets,
    tail: f64,
    hips: f64,
) -> f64 {
    let near = |a: Place, b: Place| place_near(a, b, tail);
    let fists: f64 = (0..2)
        .map(|side| FIST_SHARE * near(fighter.fists[side], wanted.fists[side]))
        .sum();
    let held = hips * HIPS_SHARE * near(fighter.hips, wanted.hips);
    let lean = CHEST_SHARE * libm::exp(-CHEST_SHARPNESS * (chest - wanted.chest).powi(2));
    fists + held + lean
}

/// How near a place `a` is to where it should be, `b`, from 0 to 1
/// (`target_share`): exp(-40 d^2) with d in metres, `tail` of it falling
/// off slowly instead (`TARGET_TAIL_METRES`).
fn place_near(a: Place, b: Place, tail: f64) -> f64 {
    let squared = ((a.0 - b.0) * METRES).powi(2) + ((a.1 - b.1) * METRES).powi(2);
    (1.0 - tail) * libm::exp(-TARGET_SHARPNESS * squared)
        + tail * libm::exp(-squared.sqrt() / TARGET_TAIL_METRES)
}

/// How near side-view fighter `fighter`'s hips are to where its move list
/// wants them, from 0 to 1, as `target_share` reads each place: the balance
/// the list teaches, paid beside another pay (`training::Practice::
/// target_help`).
pub(crate) fn hips_share(fighter: &Reading, wanted: &Targets, tail: f64) -> f64 {
    place_near(fighter.hips, wanted.hips, tail)
}

/// The most `target_share` pays, everything where it should be, the hips
/// counting `hips` times their share.
#[cfg(test)]
pub(crate) fn target_most(hips: f64) -> f64 {
    2.0 * FIST_SHARE + hips * HIPS_SHARE + CHEST_SHARE
}

/// How many numbers the one AI's critics see past all its actor sees, with
/// `training::Practice::critic_inputs` (`critic_body_inputs`, then the other
/// fighter's move, `World::critic_inputs`): how hard the floor pushes each
/// foot up and forward (4); the other fighter's hips (2), its fists (4) and
/// how far its chest leans (1); and the move it makes, one number each, and
/// the move's age (6).
pub const CRITIC_INPUTS: usize = 4 + 2 + 4 + 1 + MOVES.len() + 1;

/// The force the critics read the floor's push in (`critic_body_inputs`):
/// kilonewtons, a fighter's weight about 0.7 of one.
const CRITIC_NEWTONS: f64 = 1000.0;

/// How many numbers describe what a fighter did over one action, for the
/// judge of how human it moves (`amp_features`): the joints' turns, the
/// hips' height, where the feet and fists are from the hips, the hips'
/// speed, and the joints' speeds.
pub const AMP_FEATURES: usize = POSE_JOINTS + 1 + 8 + 2 + POSE_JOINTS;

/// How far each joint the AI turns can turn, as the AI's turns count it
/// (`follow::read_fighter`: from the joint's aim in the stance, the way a
/// pose turns it), the low end first: each of `Hinge::ALL`'s joints, then
/// the toes, from the world's own ranges for side-view fighter `body`.
pub(crate) fn turn_ranges(world: &World, body: usize) -> [(f64, f64); ACTION_SIZE] {
    let (rig, frame) = fighter_of(world, body);
    let mut ranges = [(0.0, 0.0); ACTION_SIZE];
    let range = |index: usize| super::mover::turn_range(&world.bone_joints[index], frame.facing);
    for (place, &hinge) in rig.hinges.iter().enumerate() {
        ranges[place] = range(hinge);
    }
    if let Some(toes) = rig.toes {
        for (side, &joint) in toes.joints.iter().enumerate() {
            ranges[POSE_JOINTS + side] = range(joint);
        }
    }
    ranges
}

/// The one AI's action as each joint's turn (`ACTION_SIZE` numbers, each
/// between -1 and 1): -1 the low end of the joint's range, 1 the high end
/// (`turn_ranges`); the toes of a fighter without them none.
pub(crate) fn free_turns(world: &World, body: usize, action: &[f32]) -> [f64; ACTION_SIZE] {
    let ranges = turn_ranges(world, body);
    let joints = if has_toes(world, body) {
        ACTION_SIZE
    } else {
        POSE_JOINTS
    };
    let mut turns = [0.0; ACTION_SIZE];
    for place in 0..joints.min(action.len()) {
        let (low, high) = ranges[place];
        let along = (f64::from(action[place]).clamp(-1.0, 1.0) + 1.0) / 2.0;
        turns[place] = low + along * (high - low);
    }
    turns
}

/// How many numbers the one AI's action holds past its joints' and its
/// toes' places for a fighter whose trunk turns (one built in a boxer's
/// stance, `Materials::boxer_stance`): how far it turns its pelvis and its
/// chest (`trunk_turns`). They come after the toes' two places whether or
/// not its feet have toes, so that an AI that learned to turn toes (18
/// numbers) is never taken for one turning a trunk: a stiff foot's fighter
/// leaves the toes' places unread. Seen from the side, a body turns by its hips and
/// shoulders sliding forward and back past each other, the hips leading:
/// 2D game rigs turn a figure that way, and a chest turned over hips left
/// square reads as a twisted spine.
pub const TRUNK_AIMS: usize = 2;

/// How far the one AI turns a fighter's pelvis, as `Pose::hip_turn` counts
/// it, from side-on with the rear hip forward to side-on with the lead hip
/// forward: a man's hip joints stand about 0.1 body heights apart (17 to 18
/// cm between their centres), so side-on each lies 0.05 forward or back of
/// their middle.
const HIP_TURNS: (f64, f64) = (-0.05, 0.05);

/// How far each shoulder slides across the chest from the stance's
/// (`Pose::shoulders`, the lead shoulder's first) with the chest turned all
/// the way, its rear shoulder forward and its lead shoulder forward: as far
/// as the hand-written cross and jab slide them at full reach
/// (`Mover::pose_and_strike_line`), which the shoulders follow without
/// slipping out of place (`recorded::SHOULDER_BACK_MOST`).
const CHEST_TURNED_IN: [f64; 2] = [-0.055, 0.135];
const CHEST_TURNED_OUT: [f64; 2] = [0.045, -0.020];

/// Whether side-view fighter `body`'s trunk turns: its hips slide along its
/// pelvis as its pelvis turns (`fighter::Rig::hip_slide`).
pub(crate) fn turns_trunk(world: &World, body: usize) -> bool {
    world.bodies[body]
        .fighter
        .as_ref()
        .is_some_and(|rig| rig.hip_slide.is_some())
}

/// How many numbers the one AI's action holds for side-view fighter `body`:
/// each joint's turn (`free_turns`), the toes' for a fighter whose feet bend
/// at them, and, for a fighter whose trunk turns, the toes' places and the
/// trunk's turns after them (`trunk_turns`).
pub(crate) fn free_action_size(world: &World, body: usize) -> usize {
    if turns_trunk(world, body) {
        ACTION_SIZE + TRUNK_AIMS
    } else if has_toes(world, body) {
        ACTION_SIZE
    } else {
        POSE_JOINTS
    }
}

/// How far the one AI's action turns side-view fighter `body`'s trunk, for
/// a fighter whose trunk turns and an action with the numbers for it, after
/// its joints' and toes' places (`free_action_size`): the first its pelvis,
/// 0 as its stance turns it, 1 and -1 the ends of `HIP_TURNS`; the second
/// its chest, 0 as its stance holds it, 1 turned in all the way
/// (`CHEST_TURNED_IN`) and -1 out (`CHEST_TURNED_OUT`). None leaves the
/// trunk as the stance turns it.
pub(crate) fn trunk_turns(world: &World, body: usize, action: &[f32]) -> Option<Trunk> {
    if !turns_trunk(world, body) || action.len() < ACTION_SIZE + TRUNK_AIMS {
        return None;
    }
    let (rig, _) = fighter_of(world, body);
    let stance = rig.stance.pose();
    let hip = f64::from(action[ACTION_SIZE]).clamp(-1.0, 1.0);
    let chest = f64::from(action[ACTION_SIZE + 1]).clamp(-1.0, 1.0);
    let slide = if chest >= 0.0 {
        CHEST_TURNED_IN.map(|most| most * chest)
    } else {
        CHEST_TURNED_OUT.map(|most| -most * chest)
    };
    // As the chest's: 0 the stance's own turn, so that an AI that has not
    // learned to turn its trunk (its numbers for it near 0) stands as its
    // stance turns it; 1 turned all the way one way, -1 the other.
    let hip_turn = if hip >= 0.0 {
        stance.hip_turn + hip * (HIP_TURNS.1 - stance.hip_turn)
    } else {
        stance.hip_turn + hip * (stance.hip_turn - HIP_TURNS.0)
    };
    Some(Trunk {
        hip_turn,
        shoulders: [
            stance.shoulders[0] + slide[0],
            stance.shoulders[1] + slide[1],
        ],
    })
}

/// How far side-view fighter `body`'s trunk is turned now and how fast it
/// turns, for a fighter whose trunk turns (`turns_trunk`): where its lead
/// hip sits along the pelvis from the hips' middle (`Pose::hip_turn`), and
/// how far each shoulder has slid across the chest from where its stance
/// holds it (`Pose::shoulders`), ten times body heights; then how fast each
/// slides, in body heights a second. The seats slide toward the AI's aim no
/// faster than a trunk turns (`mover::TRUNK_SHOULDER_SPEED`,
/// `TRUNK_SHOULDER_PICKUP`), so the AI sees where its trunk has got to, as
/// it sees its joints' turns and speeds.
pub(crate) fn trunk_now(world: &World, body: usize) -> Option<[f64; TRUNK_SEEN]> {
    let (rig, frame) = fighter_of(world, body);
    let hip_slide = rig.hip_slide?;
    let stance = rig.stance.pose();
    let slid = |hinge: Hinge, built: Vec2, slide: Vec2| {
        let joint = &world.bone_joints[rig.hinge(hinge)];
        let seat = dot(subtract(joint.seat, built), slide) / frame.height;
        (seat, dot(joint.seat_speed, slide) / frame.height)
    };
    let (hip, hip_speed) = slid(Hinge::Hip(Side::Lead), rig.hip_seats[0], hip_slide);
    let (lead, lead_speed) = slid(
        Hinge::Shoulder(Side::Lead),
        rig.shoulder_seats[0],
        rig.shoulder_slide,
    );
    let (rear, rear_speed) = slid(
        Hinge::Shoulder(Side::Rear),
        rig.shoulder_seats[1],
        rig.shoulder_slide,
    );
    Some([
        10.0 * (stance.hip_turn + hip),
        10.0 * lead,
        10.0 * rear,
        hip_speed,
        lead_speed,
        rear_speed,
    ])
}

/// How a side-view fighter stood at one step, for the speeds the one AI
/// sees with `Materials::ai_present_speeds` (`present_motion`): as
/// `read_fighter` reads it, and how far its pelvis and its chest leaned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stood {
    reading: Reading,
    leans: [f64; PRESENT_SEEN],
}

/// How side-view fighter `body` stands now (`Stood`).
pub(crate) fn stood(world: &World, body: usize) -> Stood {
    let (rig, frame) = fighter_of(world, body);
    let pelvis = &world.bones[rig.pelvis];
    let (waist, neck) = world.chest_ends(&rig);
    Stood {
        reading: read_fighter(world, body),
        leans: [
            lean_up(frame.own(pelvis.b), frame.own(pelvis.a)),
            lean_up(frame.own(waist), frame.own(neck)),
        ],
    }
}

/// How side-view fighter `body` moved over the world's last step, from how
/// it stood a step before (`step_ago`), in its own frame: its hips' speed,
/// in body heights a second; each joint's turning speed, in radians a
/// second, as `read_fighter` turns it; and how fast its pelvis and its
/// chest lean forward, in radians a second, which the joints' speeds, each
/// between two bones, do not give (`Materials::ai_present_speeds`). Read
/// from where the fighter stood, not from its bones' `previous` places: the
/// engine moves bones after each step's solve, and for a cross a joint's
/// solver speed came out 0.7 rad/s where it turned 1.75 over the step.
pub(crate) fn present_motion(
    world: &World,
    body: usize,
    step_ago: &Stood,
) -> (Place, [f64; POSE_JOINTS], [f64; PRESENT_SEEN]) {
    let dt = world.materials.fixed_dt;
    let now = stood(world, body);
    let (hips, then) = (now.reading.hips, step_ago.reading.hips);
    let mut joints = [0.0; POSE_JOINTS];
    for (place, speed) in joints.iter_mut().enumerate() {
        *speed = wrap_angle(now.reading.turns[place] - step_ago.reading.turns[place]) / dt;
    }
    let leans = [0, 1].map(|at| wrap_angle(now.leans[at] - step_ago.leans[at]) / dt);
    (
        ((hips.0 - then.0) / dt, (hips.1 - then.1) / dt),
        joints,
        leans,
    )
}

/// The one AI's action that turns each joint `turns` (`free_turns` the other
/// way), each held within its joint's range.
pub(crate) fn free_action(world: &World, body: usize, turns: &[f64; ACTION_SIZE]) -> Vec<f32> {
    let ranges = turn_ranges(world, body);
    let joints = if has_toes(world, body) {
        ACTION_SIZE
    } else {
        POSE_JOINTS
    };
    (0..joints)
        .map(|place| {
            let (low, high) = ranges[place];
            let along = (turns[place] - low) / (high - low).max(1e-9);
            (2.0 * along - 1.0).clamp(-1.0, 1.0) as f32
        })
        .collect()
}

/// What the one AI sees of side-view fighter `body`, `follow` following its
/// move `clip` (`MOVES`) begun `move_age` seconds ago: how its hips stand
/// and how fast they move against `previous`, how it stood an action ago (a
/// fighter just begun sees itself still); how its pelvis and chest lean;
/// each joint's turn and speed; where its feet and fists are from its hips;
/// its toes' turns and speeds, if its feet bend at them; how far its trunk
/// is turned and how fast, if it turns (`trunk_now`); with
/// `Materials::ai_present_speeds`, the speeds as the solver carries them on
/// and how fast its pelvis and chest lean (`present_motion`); with
/// `Materials::ai_targets`, where its move list wants it (`targets`,
/// `targets_seen`); the move, one number each, and the move's age, or zeros
/// for an AI that follows targets in play (`hide_move`: training shows its
/// actor less and less of them, `one_ai.py`'s `--hide-moves-over`); and
/// whether there is another fighter, and where its jaw is from the hips
/// (`jaw`, in `body`'s own frame).
#[allow(clippy::too_many_arguments)]
pub(crate) fn free_observation(
    world: &World,
    body: usize,
    previous: Option<&Reading>,
    clip: Clip,
    move_age: f64,
    jaw: Option<Place>,
    step_ago: Option<&Stood>,
    targets: Option<&[f32]>,
    hide_move: bool,
) -> Vec<f32> {
    let dt = super::follow::action_seconds(world);
    let fighter = read_fighter(world, body);
    let before = previous.copied().unwrap_or(fighter);
    let (rig, frame) = fighter_of(world, body);
    let pelvis = &world.bones[rig.pelvis];
    let (waist, neck) = world.chest_ends(&rig);
    let mut out = Vec::with_capacity(FREE_OBSERVATION + TRUNK_SEEN + PRESENT_SEEN + TARGETS_SEEN);
    // The speeds over the world's last step, or as the change over the last
    // action (`Materials::ai_present_speeds`; a fighter with no step behind
    // it yet, as before).
    let present_speeds = world.materials.ai_present_speeds;
    let present = step_ago
        .filter(|_| present_speeds)
        .map(|ago| present_motion(world, body, ago));
    out.push(fighter.hips.1 as f32);
    let hips_speed = match present {
        Some((hips, _, _)) => hips,
        None => (
            (fighter.hips.0 - before.hips.0) / dt,
            (fighter.hips.1 - before.hips.1) / dt,
        ),
    };
    out.push(hips_speed.0 as f32);
    out.push(hips_speed.1 as f32);
    out.push(lean_up(frame.own(pelvis.b), frame.own(pelvis.a)) as f32);
    out.push(lean_up(frame.own(waist), frame.own(neck)) as f32);
    for place in 0..POSE_JOINTS {
        out.push(fighter.turns[place] as f32);
    }
    for place in 0..POSE_JOINTS {
        let speed = match &present {
            Some((_, joints, _)) => joints[place],
            None => (fighter.turns[place] - before.turns[place]) / dt,
        };
        out.push((speed * 0.1) as f32);
    }
    for side in 0..2 {
        out.push((fighter.feet[side].0 - fighter.hips.0) as f32);
        out.push((fighter.feet[side].1 - fighter.hips.1) as f32);
        out.push((fighter.fists[side].0 - fighter.hips.0) as f32);
        out.push((fighter.fists[side].1 - fighter.hips.1) as f32);
    }
    if has_toes(world, body) {
        for place in POSE_JOINTS..ACTION_SIZE {
            out.push(fighter.turns[place] as f32);
        }
        for place in POSE_JOINTS..ACTION_SIZE {
            out.push(((fighter.turns[place] - before.turns[place]) / dt * 0.1) as f32);
        }
    }
    if let Some(trunk) = trunk_now(world, body) {
        out.extend(trunk.map(|value| value as f32));
    }
    if present_speeds {
        let leans = present.map_or([0.0; PRESENT_SEEN], |(_, _, leans)| leans);
        out.extend(leans.map(|speed| (speed * 0.1) as f32));
    }
    if let Some(targets) = targets {
        out.extend_from_slice(targets);
    }
    out.extend(move_inputs(Some((clip, move_age)).filter(|_| !hide_move)));
    match jaw {
        Some(jaw) => {
            out.push(1.0);
            out.push((jaw.0 - fighter.hips.0) as f32);
            out.push((jaw.1 - fighter.hips.1) as f32);
        }
        None => out.extend([0.0; 3]),
    }
    out
}

/// A fighter's move `clip` begun `move_age` seconds ago, as the one AI sees
/// its own (`free_observation`): one number each of `MOVES`, then the
/// move's age, counted to `MOVE_AGE_MOST`; zeros for none.
pub(crate) fn move_inputs(made: Option<(Clip, f64)>) -> [f32; MOVES.len() + 1] {
    let mut out = [0.0; MOVES.len() + 1];
    if let Some((clip, move_age)) = made {
        for (place, &each) in MOVES.iter().enumerate() {
            out[place] = if each == clip { 1.0 } else { 0.0 };
        }
        out[MOVES.len()] = (move_age.min(MOVE_AGE_MOST) / MOVE_AGE_MOST) as f32;
    }
    out
}

/// What the one AI's critics see of side-view fighter `body`'s feet and of
/// fighter `other` past what its actor sees
/// (`training::Practice::critic_inputs`), all but the other's move
/// (`World::critic_inputs` adds it): how hard the floor pushed each foot up
/// and forward over the last substep, in kilonewtons, the lead's first (as
/// `feet_on_floor` reads it: the foot's hold and its leg's share of the push
/// on the hips across; 0 for a foot off the floor or swung by a step); then,
/// in `body`'s own frame from its hips, in body heights, where `other`'s
/// hips and its lead and rear fists are, and how far `other`'s chest leans
/// forward in its own frame. All zeros for `other` when there is none.
pub(crate) fn critic_body_inputs(world: &World, body: usize, other: Option<usize>) -> Vec<f32> {
    let mut out = Vec::with_capacity(CRITIC_INPUTS);
    let (rig, frame) = fighter_of(world, body);
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let newtons = world.newtons() * h * CRITIC_NEWTONS;
    for side in 0..2 {
        let held = world
            .foot_holds
            .iter()
            .position(|hold| hold.bone == rig.feet[side])
            .filter(|&index| !world.foot_holds[index].swinging);
        let (up, forward) = held.map_or((0.0, 0.0), |index| {
            let hold = &world.foot_holds[index];
            let hips = -world.foot_bearing.get(index).map_or(0.0, |back| back.x);
            let across = hold.impulse[0].x + hold.impulse[1].x + hips;
            (
                -(hold.impulse[0].y + hold.impulse[1].y) / newtons,
                frame.facing * across / newtons,
            )
        });
        out.push(up as f32);
        out.push(forward as f32);
    }
    let hips = frame.own(world.bones[rig.pelvis].b);
    match other.filter(|&other| world.bodies[other].fighter.is_some()) {
        Some(other) => {
            let (theirs, their_frame) = fighter_of(world, other);
            let from_hips = |point: Vec2| {
                let place = frame.own(point);
                [(place.0 - hips.0) as f32, (place.1 - hips.1) as f32]
            };
            out.extend(from_hips(world.bones[theirs.pelvis].b));
            for &hand in &theirs.hands {
                let b = &world.bones[hand];
                out.extend(from_hips(Vec2 {
                    x: (b.a.x + b.b.x) / 2.0,
                    y: (b.a.y + b.b.y) / 2.0,
                }));
            }
            let (waist, neck) = world.chest_ends(&theirs);
            out.push(lean_up(their_frame.own(waist), their_frame.own(neck)) as f32);
        }
        None => out.extend([0.0; 7]),
    }
    out
}

/// Side-view fighter `body` read as a recorded pose reads
/// (`follow::read_pose`), for the judge to set beside the recordings: its
/// joints' turns and its hips as `read_fighter` reads them, its feet at the
/// balls and its fists at the knuckles.
pub(crate) fn amp_reading(world: &World, body: usize) -> Reading {
    let (rig, frame) = fighter_of(world, body);
    let mut reading = read_fighter(world, body);
    for side in 0..2 {
        reading.feet[side] = frame.own(world.bones[rig.feet[side]].b);
        reading.fists[side] = frame.own(world.bones[rig.hands[side]].b);
    }
    reading
}

/// What a body did over `dt` seconds, from `before` to `now`
/// (`amp_reading`, or a recorded pose's `read_pose`), for the judge: the
/// joints' turns, the hips' height, where the feet and fists are from the
/// hips, all as it stands now; the hips' speed; and the joints' speeds, a
/// tenth of radians a second.
pub(crate) fn amp_features(before: &Reading, now: &Reading, dt: f64) -> [f32; AMP_FEATURES] {
    let mut out = [0.0f32; AMP_FEATURES];
    let mut at = 0;
    let mut push = |value: f64| {
        out[at] = value as f32;
        at += 1;
    };
    for place in 0..POSE_JOINTS {
        push(now.turns[place]);
    }
    push(now.hips.1);
    for side in 0..2 {
        push(now.feet[side].0 - now.hips.0);
        push(now.feet[side].1 - now.hips.1);
        push(now.fists[side].0 - now.hips.0);
        push(now.fists[side].1 - now.hips.1);
    }
    push((now.hips.0 - before.hips.0) / dt);
    push((now.hips.1 - before.hips.1) / dt);
    for place in 0..POSE_JOINTS {
        push(wrap_angle(now.turns[place] - before.turns[place]) / dt * 0.1);
    }
    out
}

/// How far a punch's fist moves forward of where it stood in its guard, from
/// the hips, in body heights (5 cm), before the punch counts as set off: a
/// fighter's punch is marked a strike then (`ai_fighters`,
/// `World::follow_punch`), and over once its fist is back within this of its
/// guard (`punch_sets_off` for a recorded punch).
pub(crate) const FIST_SET_OFF: f64 = 0.03;

/// Where the one AI's clock of a punch starts as the punch is asked for
/// (what it sees as the move's age, `free_observation`), in seconds; every
/// other move's starts at 0. The AI released with engine v0.22 learned to
/// set its fist off 0.37 to 0.47 s into its punch's clock, from recordings
/// that began with the recorded boxer standing in his guard; with its clock
/// started here, its fist moved 0.13 to 0.15 s after the key, the cross
/// landing at 0.25 to 0.27 s (`print_ai_reaction`, run retrain1). The
/// recordings now begin where the punch begins, its legs and hips starting
/// it (the user's direction, 2026-12-05), the fist setting off 0.13 s (the
/// jab) and 0.19 s (the cross) in: a clock started here carries the AI's
/// timing over to them, and an AI trained afresh learns from any start
/// (DReCon, Bergamin et al. 2019, starts a move's clock where its motion
/// starts).
pub(crate) const PUNCH_CLOCK_START: f64 = 0.3;

/// When the fist of punch `clip`'s recording, laid on `stance`, has moved
/// `FIST_SET_OFF` forward of where it stood at the take's start, from the
/// hips, in seconds into the take, at a thirtieth of a second; 0 for a move
/// that is no punch.
#[cfg(test)]
pub(crate) fn punch_sets_off(clip: Clip, stance: crate::profile::Stance) -> f64 {
    if !clip.is_strike() {
        return 0.0;
    }
    let side = usize::from(clip == Clip::Cross);
    let readings = clip.readings(stance);
    let reach = |reading: &Reading| reading.fists[side].0 - reading.hips.0;
    let guard = readings.first().map_or(0.0, reach);
    readings
        .iter()
        .position(|reading| reach(reading) - guard > FIST_SET_OFF)
        .map_or(0.0, |frame| frame as f64 / 30.0)
}

/// Where the one AI's clock of move `clip` starts as the move is asked for,
/// in seconds (`PUNCH_CLOCK_START`).
pub(crate) fn move_clock_start(clip: Clip) -> f64 {
    if clip.is_strike() {
        PUNCH_CLOCK_START
    } else {
        0.0
    }
}

/// What the recordings did over each thirtieth of a second
/// (`amp_features`), every move of `MOVES` laid on the stance a fighter
/// built with `materials` stands in, within the fighter's joints' ranges,
/// as the AIs that follow them see them (`Clip::readings`), from its first
/// moment to its last: the judge's examples of a person moving, and which
/// move each is (`move_index`). Each recording begins where its move
/// begins: a punch with its legs and hips starting it, the recorded boxer's
/// standing in his guard before it cut away, and stepping forward ending
/// where he stops, before he stands up (the user's directions, 2026-12-05;
/// `tools/motion/edit_timing.py`).
pub fn amp_reference(materials: &Materials) -> (Vec<f32>, Vec<u8>) {
    let stance = crate::profile::Stance::of(materials.boxer_stance);
    let mut features = Vec::new();
    let mut moves = Vec::new();
    for (index, &clip) in MOVES.iter().enumerate() {
        let readings = clip.readings(stance);
        for pair in readings.windows(2) {
            features.extend(amp_features(&pair[0], &pair[1], 1.0 / 30.0));
            moves.push(index as u8);
        }
    }
    (features, moves)
}

/// How fast the hips go along the floor over move `clip`'s held part as
/// recorded, in metres a second, forward positive (`Clip::held`).
pub(crate) fn recorded_speed(clip: Clip) -> f64 {
    // The hips move alike laid on either stance.
    let readings = clip.readings(crate::profile::Stance::Classic);
    let (from, to) = clip.held();
    let first = super::training::frame_of(from).min(readings.len() - 1);
    let last = super::training::frame_of(to).min(readings.len() - 1);
    if last <= first {
        return 0.0;
    }
    (readings[last].hips.0 - readings[first].hips.0) * METRES / ((last - first) as f64 / 30.0)
}

/// How fast a punch landing on the head is paid in full, in metres a
/// second: about the fastest a trained boxer's cross lands (8 to 10 m/s,
/// Adamec et al. 2021).
pub(crate) const HARD_PUNCH: f64 = 9.0;

/// How soon after its key a punch lands for its speed to be paid in full,
/// and how late for it to be paid nothing, in seconds: a trained boxer's
/// cross takes 0.31 +/- 0.06 s from the fist setting off to landing
/// (Cheraghi et al. 2014), and a player at the keys wants it at once.
const PUNCH_SOON: f64 = 0.35;
pub(crate) const PUNCH_LATE: f64 = 0.7;

/// How much of the pay for a hard hit a punch landing on the head at `speed`
/// metres a second, `after` seconds after its key, earns
/// (`training::Practice::hard_hit_pay`): its speed over a hard punch's
/// (`HARD_PUNCH`), squared, so that a hit twice as fast earns four times
/// as much, and in full when it lands by `PUNCH_SOON`, nothing from
/// `PUNCH_LATE`.
pub(crate) fn hard_hit_share(speed: f64, after: f64) -> f64 {
    let hard = (speed / HARD_PUNCH).min(1.0);
    let soon = ((PUNCH_LATE - after) / (PUNCH_LATE - PUNCH_SOON)).clamp(0.0, 1.0);
    hard * hard * soon
}

/// How soon after its key a punch paid as it lands (`training::Practice::
/// landing_pay`) lands for its pay to be in full, in seconds: paid in full
/// up to `PUNCH_SOON`, run landpay5b's jab waited about 250 ms after its key
/// to wind up and still landed within it, at 12 m/s; the user wants the
/// punches to answer at once, and the muscle body's own fast jab lands 100
/// ms after its key (run muscles5's check-up).
const LANDING_SOON: f64 = 0.2;

/// How much of a punch's landing pay it earns, landing on the head at
/// `speed` metres a second, `after` seconds after its key: as
/// `hard_hit_share`, but in full only by `LANDING_SOON`.
pub(crate) fn landing_share(speed: f64, after: f64) -> f64 {
    let hard = (speed / HARD_PUNCH).min(1.0);
    let soon = ((PUNCH_LATE - after) / (PUNCH_LATE - LANDING_SOON)).clamp(0.0, 1.0);
    hard * hard * soon
}

/// How much of a landed punch's pay its fist earns again by coming back to
/// the guard (`training::Practice::landing_pay`): a quarter, so that the
/// landing stays what the punch is for.
pub(crate) const BACK_PAY: f64 = 0.25;

/// How soon after a punch lands its fist is back at its guard for its
/// coming back to be paid in full, and how late for it to be paid nothing,
/// in seconds: a fist left out is open to a counter, so a boxer brings it
/// straight back, here given about as long as a trained boxer's straight
/// punch takes to go out (0.31 s, Cheraghi et al. 2014).
const BACK_SOON: f64 = 0.3;
const BACK_LATE: f64 = 0.8;

/// How much of a landed punch's coming-back pay its fist earns, back at its
/// guard `since` seconds after the punch landed: all of it by `BACK_SOON`,
/// none from `BACK_LATE`.
pub(crate) fn back_share(since: f64) -> f64 {
    ((BACK_LATE - since) / (BACK_LATE - BACK_SOON)).clamp(0.0, 1.0)
}

/// What move `clip` is for, rewarded over an action `dt` seconds long after
/// which the fighter reads `now` and before which it read `before`: in the
/// guard, its hips still; stepping forward or back, going that way as fast
/// as the recorded step (`recorded_speed`); a punch, once it has hit
/// (`hit`, the fastest it landed on the head in metres a second, 0 for a
/// fist that came to the jaw without landing), half and the other half by
/// how hard it landed (`HARD_PUNCH`) and how soon after its key
/// (`landed_after`, in seconds: in full by `PUNCH_SOON`, nothing from
/// `PUNCH_LATE`), from then on; before, within reach (`fist_off`, the
/// fist's distance from the other's jaw in metres), up to half for coming
/// to it (exp(-4 d^2), DeepMimic's strike), and out of reach, a quarter.
pub(crate) fn task_reward(
    clip: Clip,
    before: &Reading,
    now: &Reading,
    dt: f64,
    hit: Option<f64>,
    landed_after: Option<f64>,
    fist_off: Option<f64>,
) -> f64 {
    let speed = (now.hips.0 - before.hips.0) / dt * METRES;
    let going = |wanted: f64| libm::exp(-4.0 * (speed - wanted) * (speed - wanted));
    match clip {
        Clip::Advance | Clip::Retreat => going(recorded_speed(clip)),
        Clip::Jab | Clip::Cross => {
            if let Some(speed) = hit {
                let soon = landed_after.map_or(1.0, |after| {
                    ((PUNCH_LATE - after) / (PUNCH_LATE - PUNCH_SOON)).clamp(0.0, 1.0)
                });
                0.5 + 0.5 * (speed / HARD_PUNCH).min(1.0) * soon
            } else if let Some(off) = fist_off {
                0.5 * libm::exp(-4.0 * off * off)
            } else {
                0.25
            }
        }
        Clip::Stand | Clip::Bounce => going(0.0),
    }
}

/// What one of the five AIs of one move each would do for side-view
/// fighter `body` now, its move followed by `follow` (`teacher`: the move's
/// AI, seeing what it learned on, `seen`), as the one AI's action
/// (`free_action`): the turns that AI would ask, the recorded pose for the
/// action's end turned by its action, read as each joint's turn.
pub(crate) fn teacher_action(
    world: &World,
    body: usize,
    follow: &Follower,
    teacher: &super::play::Policy,
    seen: &[f32],
) -> Vec<f32> {
    let chosen = teacher.act(&seen[..teacher.inputs().min(seen.len())]);
    let (pose, _) = follow.pose_ahead(super::follow::action_seconds(world));
    let recorded = read_pose(&pose, follow.stance);
    let mut turns = [0.0; ACTION_SIZE];
    for (place, turn) in turns.iter_mut().enumerate() {
        let added = chosen.get(place).map_or(0.0, |&value| {
            f64::from(value).clamp(-1.0, 1.0) * ACTION_SCALE
        });
        // The toes: no pose turns them.
        let base = if place < POSE_JOINTS {
            recorded.turns[place]
        } else {
            0.0
        };
        *turn = base + added;
    }
    free_action(world, body, &turns)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The move list's pay (`target_share`): a fist on its target earns its
    /// whole share; one 40 cm behind earns next to nothing more than one 50
    /// cm behind, unless part of the pay falls off slowly (`tail`), when
    /// coming nearer pays.
    #[test]
    fn a_fist_far_behind_its_target_is_paid_for_coming_nearer_only_with_a_tail() {
        let wanted = Targets {
            fists: [(0.5, 0.8), (0.3, 0.8)],
            hips: (0.0, 0.5),
            chest: 0.2,
        };
        let at = |lead_off_metres: f64| Reading {
            fists: [(0.5 - lead_off_metres / METRES, 0.8), (0.3, 0.8)],
            hips: (0.0, 0.5),
            ..Reading::zero()
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(close(target_share(&at(0.0), 0.2, &wanted, 0.0, 1.0), 1.0));
        assert!(close(target_share(&at(0.0), 0.2, &wanted, 0.5, 1.0), 1.0));
        assert!(close(
            target_share(&at(0.0), 0.2, &wanted, 0.5, 4.0),
            target_most(4.0)
        ));
        // The hips alone, for the move list's balance beside another pay:
        // in full at their target, as `target_share` reads them elsewhere.
        assert!(close(hips_share(&at(0.3), &wanted, 0.5), 1.0));
        let off = Reading {
            hips: (0.1 / METRES, 0.5),
            ..Reading::zero()
        };
        assert!(close(
            hips_share(&off, &wanted, 0.0),
            libm::exp(-40.0 * 0.01)
        ));
        let nearer = |tail: f64| {
            target_share(&at(0.4), 0.2, &wanted, tail, 1.0)
                - target_share(&at(0.5), 0.2, &wanted, tail, 1.0)
        };
        assert!(
            nearer(0.0) < 0.001,
            "no tail paid {:.4} for 10 cm nearer",
            nearer(0.0)
        );
        assert!(
            nearer(0.5) > 0.005,
            "half a tail paid only {:.4} for 10 cm nearer",
            nearer(0.5)
        );
    }

    /// Prints, as one JSON object a line, each recording the style judge
    /// learns from laid on the fighter's boxer's stance, as the judge sees
    /// it (`amp_reference`), a sixtieth of a second at a time: each joint's
    /// place in body heights, facing +x (`profile::Joints`: the hips'
    /// middle, the foot of the spine, the waist, the foot of the neck, the
    /// base and top of the skull, then each side's hip, knee, ankle, heel,
    /// ball of the foot, shoulder, elbow, wrist and knuckles, the lead
    /// side's first), with the part the judge is shown; and the jab and the
    /// cross as captured before they were edited (`jab_accad.csv`,
    /// `cross_accad.csv`), which the judge is not shown. For the recordings'
    /// viewer (`tools/motion/recordings_page.py`; `cargo test --release
    /// --lib print_recordings_for_viewing -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints the judge's recordings for the viewer; run with --ignored --nocapture"]
    fn print_recordings_for_viewing() {
        use crate::profile::{Joints, Stance};
        let stance = Stance::Boxer;
        let originals = [
            crate::recorded::Recording::parse(include_str!("../recorded/jab_accad.csv")),
            crate::recorded::Recording::parse(include_str!("../recorded/cross_accad.csv")),
        ];
        let takes: [(&str, Clip, Option<usize>); 7] = [
            ("stand", Clip::Stand, None),
            ("advance", Clip::Advance, None),
            ("retreat", Clip::Retreat, None),
            ("jab", Clip::Jab, None),
            ("cross", Clip::Cross, None),
            ("jab_accad", Clip::Jab, Some(0)),
            ("cross_accad", Clip::Cross, Some(1)),
        ];
        let place = |p: Place| format!("{:.4},{:.4}", p.0, p.1);
        for (name, clip, original) in takes {
            let recording = original.map_or_else(|| clip.recording(), |at| &originals[at]);
            // Sixty a second, as captured, for an even film and a fist's
            // true fastest; the judge reads every other one.
            let count = libm::round(recording.duration() * 60.0) as usize;
            let poses: Vec<_> = (0..=count)
                .map(|frame| {
                    super::super::training::laid_within_ranges(
                        recording,
                        frame as f64 / 60.0,
                        stance,
                    )
                })
                .collect();
            // Where a punch's fist sets off, on this take as laid.
            let side = usize::from(clip == Clip::Cross);
            let reach = |pose: &crate::profile::Pose| {
                let read = read_pose(pose, stance);
                read.fists[side].0 - read.hips.0
            };
            let sets_off = if clip.is_strike() {
                let guard = reach(&poses[0]);
                poses
                    .iter()
                    .position(|pose| reach(pose) - guard > FIST_SET_OFF)
                    .map_or(0.0, |frame| frame as f64 / 60.0)
            } else {
                0.0
            };
            // The judge is shown each recording whole (`amp_reference`).
            let judged = original.is_none().then_some(0.0);
            let frames: Vec<String> = poses
                .iter()
                .map(|pose| {
                    let j = Joints::of(pose);
                    let mut places = vec![
                        place(j.hips),
                        place(j.sacrum),
                        place(j.waist),
                        place(j.neck),
                        place(j.skull_base),
                        place(j.skull_top),
                    ];
                    for s in 0..2 {
                        for p in [
                            j.hip[s],
                            j.knee[s],
                            j.ankle[s],
                            j.heel[s],
                            j.ball[s],
                            j.shoulder[s],
                            j.elbow[s],
                            j.wrist[s],
                            j.knuckles[s],
                        ] {
                            places.push(place(p));
                        }
                    }
                    format!("[{}]", places.join(","))
                })
                .collect();
            println!(
                "{{\"name\":\"{name}\",\"duration\":{:.4},\"sets_off\":{sets_off:.4},\"judged_from\":{},\"frames\":[{}]}}",
                recording.duration(),
                judged.map_or("null".to_string(), |from| format!("{from:.4}")),
                frames.join(",")
            );
        }
    }

    /// The one AI's turns and its actions map onto each other, within every
    /// joint's range, and the stance's own turns lie within the ranges.
    #[test]
    fn free_turns_cover_each_joints_range_and_map_back() {
        let world = create_side_fighters(Materials {
            fighters_by_ai: true,
            ..Materials::default()
        });
        for body in 0..2 {
            // The toes' places only on feet that bend at them: the built-in
            // AI's body has stiff feet since engine v0.23.
            let joints = if has_toes(&world, body) {
                ACTION_SIZE
            } else {
                POSE_JOINTS
            };
            let ranges = turn_ranges(&world, body);
            for (place, &(low, high)) in ranges.iter().enumerate().take(joints) {
                assert!(high > low, "joint {place}: {low} to {high}");
                // The stance stands each joint at no turn.
                assert!(
                    low <= 0.02 && high >= -0.02,
                    "joint {place}: {low} to {high}"
                );
            }
            let action: Vec<f32> = (0..ACTION_SIZE)
                .map(|place| (place as f32 / ACTION_SIZE as f32) * 1.8 - 0.9)
                .collect();
            let turns = free_turns(&world, body, &action);
            let back = free_action(&world, body, &turns);
            for (a, b) in action.iter().zip(&back).take(joints) {
                assert!((a - b).abs() < 1e-5, "{a} came back as {b}");
            }
        }
    }

    /// With `Materials::ai_present_speeds` the one AI sees its joints' and
    /// its hips' speeds as they moved over the world's last step, the same
    /// as reading the fighter a step apart gives (where it saw the change
    /// over its last action, two steps), and two numbers more, how fast its
    /// pelvis and chest lean.
    #[test]
    fn present_speeds_are_the_last_steps_motion() {
        use super::super::mover::Move;
        // The hand-written fighters, throwing a cross: whatever moves a
        // fighter, it is read the same way.
        let mut world = create_side_fighters(Materials {
            ai_present_speeds: true,
            ..Materials::default()
        });
        let dt = world.materials.fixed_dt;
        let width = crate::scenarios::SCENARIO_WIDTH;
        world.command(0, Move::Cross);
        for _ in 0..6 {
            world.step(dt, &InputState::default(), width);
        }
        let ago = stood(&world, 0);
        world.step(dt, &InputState::default(), width);
        let now = read_fighter(&world, 0);
        let seen = free_observation(
            &world,
            0,
            None,
            Clip::Stand,
            0.0,
            None,
            Some(&ago),
            None,
            false,
        );
        // The hips' speeds after their height; each joint's speed after the
        // two leans and the joints' turns, a tenth of it in radians a second.
        let hips = (now.hips.0 - ago.reading.hips.0) / dt;
        assert!(
            (f64::from(seen[1]) - hips).abs() < 1e-4,
            "{} against {hips}",
            seen[1]
        );
        let hips = (now.hips.1 - ago.reading.hips.1) / dt;
        assert!(
            (f64::from(seen[2]) - hips).abs() < 1e-4,
            "{} against {hips}",
            seen[2]
        );
        let mut fastest = 0.0_f64;
        for place in 0..POSE_JOINTS {
            let speed = 0.1 * wrap_angle(now.turns[place] - ago.reading.turns[place]) / dt;
            fastest = fastest.max(speed.abs());
            let shown = f64::from(seen[5 + POSE_JOINTS + place]);
            assert!(
                (shown - speed).abs() < 1e-4,
                "joint {place}: {shown} against {speed}"
            );
        }
        assert!(fastest > 0.01, "nothing moved, so the check shows nothing");
        // Two numbers more, before the move's flags, its age and the jaw,
        // which keep their places counted from the end.
        world.materials.ai_present_speeds = false;
        let before = free_observation(
            &world,
            0,
            None,
            Clip::Stand,
            0.0,
            None,
            Some(&ago),
            None,
            false,
        );
        assert_eq!(seen.len(), before.len() + PRESENT_SEEN);
        assert_eq!(seen[seen.len() - 9..], before[before.len() - 9..]);
    }

    /// The recorded punches begin where the punch begins: the fist sets off
    /// within a quarter of a second of the recording's start, after the
    /// legs and hips have begun it, not after the recorded boxer has stood
    /// in his guard.
    #[test]
    fn each_recorded_punch_begins_where_the_punch_begins() {
        use crate::profile::Stance;
        for stance in Stance::ALL {
            for clip in [Clip::Jab, Clip::Cross] {
                let set_off = punch_sets_off(clip, stance);
                assert!(
                    (0.05..0.25).contains(&set_off),
                    "{clip:?} sets off at {set_off:.2} s"
                );
            }
        }
        assert_eq!(punch_sets_off(Clip::Stand, Stance::Classic), 0.0);
    }

    /// The judge's examples: every pair of recorded moments of every move,
    /// finite, each named by its move.
    #[test]
    fn the_judges_examples_cover_every_move() {
        let (features, moves) = amp_reference(&Materials::default());
        assert_eq!(features.len(), moves.len() * AMP_FEATURES);
        assert!(features.iter().all(|value| value.is_finite()));
        for index in 0..MOVES.len() {
            assert!(
                moves.iter().filter(|&&made| made as usize == index).count() > 20,
                "move {index}"
            );
        }
        // Stepping forward goes forward, back goes back.
        assert!(recorded_speed(Clip::Advance) > 0.1);
        assert!(recorded_speed(Clip::Retreat) < -0.1);
    }
}
