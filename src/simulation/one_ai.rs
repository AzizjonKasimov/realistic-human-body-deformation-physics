//! One AI for all of a side-view fighter's moves, never held to a recorded
//! motion, nor scored against one (the user's rules, 2026-12-04 and
//! 2026-12-06).
//!
//! It sees the fighter's own body (how its hips stand and move, each joint's
//! turn and speed, where its feet and fists are), the move the player wants
//! (`MOVES`), how long ago that move began, and where the other fighter's jaw
//! is; never the recording's poses or how far into one it is. It aims each
//! joint anywhere in that joint's own range (`free_turns`), not past a
//! recorded pose. Training rewards it for what the move is for
//! (`task_reward`: standing still, going forward or back at a walk, a punch
//! landing on the head), with what `training::Practice` pays and charges
//! besides.

use super::mover::Trunk;
use super::reading::{fighter_of, lean_up, read_fighter, Reading};
use super::training::{Clip, ACTION_SIZE, METRES, POSE_JOINTS};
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

/// How many numbers the one AI sees at least: its body (45), its trunk's turn, the
/// move (5), the move's age (1), and the other's jaw (3).
pub const FREE_OBSERVATION: usize = 5 + 2 * POSE_JOINTS + 8 + TRUNK_SEEN + MOVES.len() + 1 + 3;

/// How many of them are its trunk's (`trunk_now`): how far its pelvis and each
/// shoulder are turned, and how fast. They come after its feet and fists.
pub const TRUNK_SEEN: usize = 6;

/// How many more numbers the one AI sees with
/// `Materials::ai_present_speeds`: how fast its pelvis and its chest lean
/// (`present_motion`), after its trunk's and before the move, so that what
/// is read counting from either end keeps its place (the joints' turns
/// from the start, the move's flags and age from the end, `one_ai.py`).
pub const PRESENT_SEEN: usize = 2;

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

/// Where the jaw stands among `BODY_PARTS`.
pub(crate) const JAW: usize = 3;

/// Where each of `BODY_PARTS` is, in body heights in a fighter's own frame.
pub(crate) type BodyPlaces = [Place; BODY_PARTS.len()];

/// What an AI sees that does not look at the other fighter (`World::looks`), or has nobody before it: a
/// man in his stance, his hips 0.8 body heights ahead of its own, a step out of reach, standing still. Each of
/// `BODY_PARTS`, forward of its hips and up from the floor (`fighter_env.NOBODY`, which the practice shows).
pub(crate) const NOBODY: BodyPlaces = [
    (0.8000, 0.5072),
    (0.8208, 0.6689),
    (0.7855, 0.7976),
    (0.7477, 0.8647),
    (0.7295, 0.9368),
    (0.7130, 0.7776),
    (0.7963, 0.7945),
    (0.5955, 0.6335),
    (0.7137, 0.6279),
    (0.5566, 0.7974),
    (0.6393, 0.7791),
    (0.6658, 0.2814),
    (0.8861, 0.2694),
    (0.7050, 0.0327),
    (1.0390, 0.0683),
    (0.6190, 0.0131),
    (0.9701, 0.0133),
];

/// How many numbers the one AI sees of the other fighter's body, with
/// `Materials::ai_sees_body`: each part's place from the AI's own hips and
/// its speed, two each (`body_seen`). They come last, after its own last
/// action, so that what is read counting from the start keeps its place.
pub const BODY_SEEN: usize = 4 * BODY_PARTS.len();

/// How many numbers it sees after its place, the last of all: whether it is asked for a
/// kick (`Clip::Kick`), all of the moves' numbers 0 then. An AI from before its kick takes
/// fewer numbers and never sees it (`Policy::inputs`; `fighter_env.KICK`).
pub(crate) const KICK_SEEN: usize = 1;
/// And after it, in the same way, whether it is asked to block (`Clip::Block`,
/// `fighter_env.BLOCK`).
pub(crate) const BLOCK_SEEN: usize = 1;
/// And last, whether the punch it makes is at the other's body (`Move::BodyPunch`, `fighter_env.AT_BODY`).
pub(crate) const AT_BODY_SEEN: usize = 1;

/// How far a step's key moves the place of the one AI's fighter, in body
/// heights, back (30 cm) and in (44 cm: at 30, the user, 2026-12-21: "now step
/// in is a bit too short"), and how far off it that place may lie at most,
/// with `Materials::ai_keeps_place`: the practice's (`pair_env.STEP_PLACE`,
/// `STEP_IN_PLACE`, `PLACE_MOST`).
pub(crate) const STEP_PLACE: f64 = 0.17;
pub(crate) const STEP_IN_PLACE: f64 = 0.25;
pub(crate) const PLACE_MOST: f64 = 0.30;
/// How near the other's hips one step in takes a fighter, in body heights, where a cross still lands, unless it stands
/// there, or nearer, already (within `PLACE_AT`): a second step, or a step's key held, goes on into him (`pair_env.PLACE_ROOM`).
pub(crate) const PLACE_ROOM: f64 = 0.50;
const PLACE_AT: f64 = 0.05;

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
/// (`stepped`, whether in), from where the fighter stands, `at`, or beyond, and
/// never more than `PLACE_MOST` off (`pair_env.PairPractice.keep_place`). One step in from farther off stops where
/// its blows reach the other, `apart` ahead of it ([`PLACE_ROOM`]); from there nothing stops it: who steps or walks on into him
/// pushes him (the user, 2027-01-02: "I don't like that the fighters only come close to a certain distance and will not go
/// beyond that").
pub(crate) fn place_kept(place: Option<f64>, at: f64, stepped: Option<bool>, apart: f64) -> f64 {
    let place = place.unwrap_or(at);
    let moved = match stepped {
        Some(true) => {
            let room = apart - PLACE_ROOM;
            let most = if room > PLACE_AT { room } else { f64::INFINITY };
            (place.max(at) + STEP_IN_PLACE).min(at + most)
        }
        Some(false) => place.min(at) - STEP_PLACE,
        None => place,
    };
    moved.clamp(at - PLACE_MOST, at + PLACE_MOST)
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

/// How far each joint the AI turns can turn, as the AI's turns count it
/// (`reading::read_fighter`: from the joint's aim in the stance, the way a
/// pose turns it), the low end first: each of `Hinge::ALL`'s joints,
/// from the world's own ranges for side-view fighter `body`; the toes' places
/// none, whose muscles are asked, not turned (`toes_asked`).
pub(crate) fn turn_ranges(world: &World, body: usize) -> [(f64, f64); ACTION_SIZE] {
    let (rig, frame) = fighter_of(world, body);
    let mut ranges = [(0.0, 0.0); ACTION_SIZE];
    let range = |index: usize| super::mover::turn_range(&world.bone_joints[index], frame.facing);
    for (place, &hinge) in rig.hinges.iter().enumerate() {
        ranges[place] = range(hinge);
    }
    ranges
}

/// The one AI's action as each joint's turn (`ACTION_SIZE` numbers, each
/// between -1 and 1): -1 the low end of the joint's range, 1 the high end
/// (`turn_ranges`); the toes' places none.
pub(crate) fn free_turns(world: &World, body: usize, action: &[f32]) -> [f64; ACTION_SIZE] {
    let ranges = turn_ranges(world, body);
    let mut turns = [0.0; ACTION_SIZE];
    for place in 0..POSE_JOINTS.min(action.len()) {
        let (low, high) = ranges[place];
        let along = (f64::from(action[place]).clamp(-1.0, 1.0) + 1.0) / 2.0;
        turns[place] = low + along * (high - low);
    }
    turns
}

/// What the one AI's action asks of the toes of a fighter on whole feet, the
/// lead foot's first, in the toes' two places after the joints': -1 presses
/// them down their hardest, 1 lifts them, 0 leaves them to their spring
/// (`feet.rs`), as an AI that never learned to use them does. None for a
/// fighter on other feet.
pub(crate) fn toes_asked(action: &[f32]) -> [f64; 2] {
    [0, 1].map(|side| {
        action
            .get(POSE_JOINTS + side)
            .map_or(0.0, |&asked| f64::from(asked).clamp(-1.0, 1.0))
    })
}

/// How many numbers the one AI's action holds past its joints' and its
/// toes' places for its trunk: how far it turns its pelvis and its
/// chest (`trunk_turns`). Seen from the side, a body turns by its hips and
/// shoulders sliding forward and back past each other, the hips leading:
/// 2D game rigs turn a figure that way, and a chest turned over hips left
/// square reads as a twisted spine.
pub const TRUNK_AIMS: usize = 2;

/// How many numbers more it holds for the shoulders (`shoulders.rs`): how far each
/// of its shoulder blades goes forward or back on the ribs by itself, the lead one's
/// first, besides where the trunk's turn takes both. An AI from before them gives
/// none, and moves none.
pub const BLADE_AIMS: usize = 2;

/// And one more, its last, for the arm the next punch is thrown with, should its key come now
/// (`punches_with`; the user, 2027-01-01: "just allow AIs to punch with whichever arm is
/// convenient at the moment"). It is not shown it among its last action's numbers.
pub const ARM_CHOICE: usize = 1;

/// How many numbers of its last action the one AI sees at the most, and how many its action
/// holds: each joint's turn (`free_turns`), the toes' places (`toes_asked`), the trunk's turns
/// (`trunk_turns`) and the blades', and the arm's.
pub const SEEN_ACTION: usize = ACTION_SIZE + TRUNK_AIMS + BLADE_AIMS;
pub const FREE_ACTION: usize = SEEN_ACTION + ARM_CHOICE;

/// The side whose arm an AI that answered `action` throws a punch with now: the rear one where the
/// number for it is over 0. None for an AI from before it chose.
pub(crate) fn punches_with(action: &[f32]) -> Option<Side> {
    action
        .get(SEEN_ACTION)
        .map(|&arm| if arm > 0.0 { Side::Rear } else { Side::Lead })
}

/// How far the one AI turns a fighter's pelvis, as `Pose::hip_turn` counts
/// it, from side-on with the rear hip forward to side-on with the lead hip
/// forward: a man's hip joints stand about 0.1 body heights apart (17 to 18
/// cm between their centres), so side-on each lies 0.05 forward or back of
/// their middle.
const HIP_TURNS: (f64, f64) = (-0.05, 0.05);

/// How far each shoulder slides across the chest from the stance's
/// (`Pose::shoulders`, the lead shoulder's first) with the chest turned all
/// the way, its rear shoulder forward and its lead shoulder forward: as far
/// as a cross and a jab slide them at full reach, which the shoulders follow
/// without slipping out of place (`recorded::SHOULDER_BACK_MOST`).
const CHEST_TURNED_IN: [f64; 2] = [-0.055, 0.135];
const CHEST_TURNED_OUT: [f64; 2] = [0.045, -0.020];

/// How the trunk of a fighter with shoulders, built with them `lay` forward of the
/// chest's middle, does what turning its chest all the way in (or out) asks
/// (`CHEST_TURNED_IN`), in body heights: how far its turn brings the lead shoulder
/// forward and the rear one back, and how far both its blades go forward with that.
///
/// The two shoulders' slides there are not each other's opposites: what they have in
/// common is both blades going forward, and where that is farther than a blade goes, the
/// trunk turns the rest of the way for the punching one.
pub(super) fn chest_turns(lay: [f64; 2], inward: bool) -> (f64, f64) {
    let [lead, rear] = if inward {
        CHEST_TURNED_IN
    } else {
        CHEST_TURNED_OUT
    };
    let (turned, both) = (0.5 * (lead - rear), 0.5 * (lead + rear));
    let [_, [_, most], _] = super::shoulders::reaches_from(lay);
    let rest = (both - most).max(0.0);
    let turned = if inward { turned - rest } else { turned + rest };
    (turned, both.min(most))
}

/// How far each shoulder slides, and how far each blade of that goes by itself, with
/// the chest turned `chest` of the way in (or out, below 0) and the action's own word on
/// the blades (`BLADE_AIMS`): 1 as much farther forward as a blade goes, -1 as much
/// farther back, 0 where the chest's turn has it.
fn slides_with_blades(world: &World, body: usize, chest: f64, action: &[f32]) -> [[f64; 2]; 2] {
    let (rig, _) = fighter_of(world, body);
    let (turned, both) = chest_turns(rig.stance.pose().shoulders, chest >= 0.0);
    let (turned, both) = (turned * chest.abs(), both * chest.abs());
    let blades = [0, 1].map(|side| {
        let asked = action.get(ACTION_SIZE + TRUNK_AIMS + side);
        let asked = asked.map_or(0.0, |&asked| f64::from(asked).clamp(-1.0, 1.0));
        let far = if asked >= 0.0 {
            crate::shoulder::BLADE_FORWARD
        } else {
            crate::shoulder::BLADE_BACK
        };
        both + asked * far
    });
    [[turned + blades[0], blades[1] - turned], blades]
}

/// How far the one AI's action turns side-view fighter `body`'s trunk, for an action
/// with the numbers for it, after its joints' and toes' places (`FREE_ACTION`): the
/// first its pelvis, 0 as its stance turns it, 1 and -1 the ends of `HIP_TURNS`; the
/// second its chest, 0 as its stance holds it, 1 turned in all the way
/// (`CHEST_TURNED_IN`) and -1 out (`CHEST_TURNED_OUT`). None leaves the trunk as the
/// stance turns it.
pub(crate) fn trunk_turns(world: &World, body: usize, action: &[f32]) -> Option<Trunk> {
    if action.len() < ACTION_SIZE + TRUNK_AIMS {
        return None;
    }
    let (rig, _) = fighter_of(world, body);
    let stance = rig.stance.pose();
    let hip = f64::from(action[ACTION_SIZE]).clamp(-1.0, 1.0);
    let chest = f64::from(action[ACTION_SIZE + 1]).clamp(-1.0, 1.0);
    let [slide, blades] = slides_with_blades(world, body, chest, action);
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
        blades,
    })
}

/// How far side-view fighter `body`'s trunk is turned now and how fast it turns:
/// where its lead hip sits along the pelvis from the hips' middle
/// (`Pose::hip_turn`), and how far each shoulder has slid across the chest from
/// where its stance holds it (`Pose::shoulders`), ten times body heights; then how
/// fast each slides, in body heights a second. They slide toward the AI's aim no
/// faster than a trunk turns (`mover::TRUNK_HIP_SPEED`, `shoulder_muscles.rs`), so
/// the AI sees where its trunk has got to, as it sees its joints' turns and speeds.
pub(crate) fn trunk_now(world: &World, body: usize) -> [f64; TRUNK_SEEN] {
    let (rig, frame) = fighter_of(world, body);
    let stance = rig.stance.pose();
    let slid = |hinge: Hinge, built: Vec2, slide: Vec2| {
        let joint = &world.bone_joints[rig.hinge(hinge)];
        let seat = dot(subtract(joint.seat, built), slide) / frame.height;
        (seat, dot(joint.seat_speed, slide) / frame.height)
    };
    let (hip, hip_speed) = slid(Hinge::Hip(Side::Lead), rig.hip_seats[0], rig.hip_slide);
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
    [
        10.0 * (stance.hip_turn + hip),
        10.0 * lead,
        10.0 * rear,
        hip_speed,
        lead_speed,
        rear_speed,
    ]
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
#[cfg(test)]
pub(crate) fn free_action(world: &World, body: usize, turns: &[f64; ACTION_SIZE]) -> Vec<f32> {
    let ranges = turn_ranges(world, body);
    (0..POSE_JOINTS)
        .map(|place| {
            let (low, high) = ranges[place];
            let along = (turns[place] - low) / (high - low).max(1e-9);
            (2.0 * along - 1.0).clamp(-1.0, 1.0) as f32
        })
        .collect()
}

/// What the one AI sees of side-view fighter `body`, making its move `clip`
/// (`MOVES`) begun `move_age` seconds ago: how its hips stand and how fast they move
/// against `previous`, how it stood an action ago (a fighter just begun sees itself
/// still); how its pelvis and chest lean; each joint's turn and speed; where its
/// feet and fists are from its hips; how far its trunk is turned and how fast
/// (`trunk_now`); with `Materials::ai_present_speeds`, the speeds as the solver
/// carries them on and how fast its pelvis and chest lean (`present_motion`); the
/// move, one number each, and the move's age; and whether there is another fighter,
/// and where its jaw is from the hips (`jaw`, in `body`'s own frame).
pub(crate) fn free_observation(
    world: &World,
    body: usize,
    previous: Option<&Reading>,
    clip: Clip,
    move_age: f64,
    jaw: Option<Place>,
    step_ago: Option<&Stood>,
) -> Vec<f32> {
    let dt = super::reading::action_seconds(world);
    let fighter = read_fighter(world, body);
    let before = previous.copied().unwrap_or(fighter);
    let (rig, frame) = fighter_of(world, body);
    let pelvis = &world.bones[rig.pelvis];
    let (waist, neck) = world.chest_ends(&rig);
    let mut out = Vec::with_capacity(FREE_OBSERVATION + PRESENT_SEEN);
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
    out.extend(trunk_now(world, body).map(|value| value as f32));
    if present_speeds {
        let leans = present.map_or([0.0; PRESENT_SEEN], |(_, _, leans)| leans);
        out.extend(leans.map(|speed| (speed * 0.1) as f32));
    }
    out.extend(move_inputs(Some((clip, move_age))));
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
/// `feet_on_floor` reads it; 0 for a foot off the floor); then,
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
            .find(|hold| hold.bone == rig.feet[side]);
        let (up, forward) = held.map_or((0.0, 0.0), |hold| {
            let given = hold.given();
            (-given.y / newtons, frame.facing * given.x / newtons)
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

/// How far a punch's fist moves forward of where it stood in its guard, from
/// the hips, in body heights (5 cm), before the punch counts as set off: a
/// fighter's punch is marked a strike then (`ai_fighters`,
/// `World::follow_punch`), and over once its fist is back within this of its
/// guard (`recorded_moves::punch_sets_off` for a recorded punch).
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

/// Where the one AI's clock of move `clip` starts as the move is asked for,
/// in seconds (`PUNCH_CLOCK_START`).
pub(crate) fn move_clock_start(clip: Clip) -> f64 {
    if clip.is_strike() {
        PUNCH_CLOCK_START
    } else {
        0.0
    }
}

/// How fast the recorded person steps forward and back, in metres a second,
/// forward positive (`recorded_moves::recorded_speed`): numbers here, held to the recordings by
/// `the_steps_speeds_are_the_recordings`, so that the game, which reads no
/// recording, does not carry them all in its download.
pub(crate) const STEP_IN_SPEED: f64 = 1.027008213362295;
pub(crate) const STEP_OUT_SPEED: f64 = -0.9949098815376634;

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
/// as the recorded step (`STEP_IN_SPEED`); a punch, once it has hit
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
        Clip::Advance => going(STEP_IN_SPEED),
        Clip::Retreat => going(STEP_OUT_SPEED),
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
        Clip::Stand => going(0.0),
        // Learned in the practice in MuJoCo alone (`pair_env.KICKS`), which pays its push.
        Clip::Kick | Clip::Block => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one AI's turns and its actions map onto each other, within every
    /// joint's range, and the stance's own turns lie within the ranges.
    #[test]
    fn free_turns_cover_each_joints_range_and_map_back() {
        let world = create_side_fighters(Materials::default());
        for body in 0..2 {
            let joints = POSE_JOINTS;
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
        // Seven steps into a cross.
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        let width = crate::scenarios::SCENARIO_WIDTH;
        for step in 0..86 {
            if step == 80 {
                world.command(0, Move::Cross);
            }
            world.step(dt, &InputState::default(), width);
        }
        world.materials.ai_present_speeds = true;
        let ago = stood(&world, 0);
        world.step(dt, &InputState::default(), width);
        let now = read_fighter(&world, 0);
        let seen = free_observation(&world, 0, None, Clip::Stand, 0.0, None, Some(&ago));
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
        let before = free_observation(&world, 0, None, Clip::Stand, 0.0, None, Some(&ago));
        assert_eq!(seen.len(), before.len() + PRESENT_SEEN);
        assert_eq!(seen[seen.len() - 9..], before[before.len() - 9..]);
    }
}
