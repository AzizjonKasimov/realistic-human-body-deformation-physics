//! The side-view fighters' skeletons (`crate::skeleton`), each solved as one: its
//! joints, their ends, its muscles and the floor under it, as MuJoCo moves the copy
//! of them their AI practises in. It is the very skeleton they practise on: how much
//! its parts weigh, how firmly its joints stop and the floor bears it, and how its
//! neck is slowed are all read from the file the practice's copy is written into
//! (`SKELETON`). What the practice never meets, a joint whose muscles have let go
//! (`limp_damping`), one that slips or comes out (`World::loosen_joint`) and a bone
//! that breaks, is the engine's own.
//!
//! Until engine v0.42 a fighter's bones were held to each other joint by joint by soft
//! ties, the game's fighters' until v0.35: whatever pushed one light bone flung it
//! until the others held it back.
//!
//! What stays the engine's: the flesh and all that pushes on it, the skin, the
//! fists and what they strike. The two meet at the pieces, each bone with the
//! flesh held to it (`sides.rs`), whose weight the skeleton's bones have:
//! - What pushes a bone in a pass, with its flesh (`World::move_piece`) or
//!   alone, as the flesh's ties pull it, is counted as the impulse it is and
//!   given to the skeleton, which is solved again from the substep's beginning
//!   with all it was given in it.
//! - The bones are put where that takes them, to the last digit, so no joint
//!   parts; and the flesh held to each goes with it as one piece, as the
//!   joints moved it before.

use super::kicks::KickShapes;
use super::reading::fighter_of;
use super::sides::BonePiece;
use super::stance::speed_strength;
use super::*;
use crate::skeleton::{Answer, Fighter, Model, Moved, Pulls, Room, Skeletons, Way, Weight};
use std::sync::Arc;

/// The skeleton as MuJoCo compiled it from the engine's own
/// (`tools/motion/mujoco/export_skeleton.py`).
const SKELETON: &str = include_str!("../trained/skeleton.txt");

/// The AI's joints (`profile::Hinge::ALL`) by the names they have there.
const HINGES: [&str; 16] = [
    "lower_back",
    "middle_back",
    "neck",
    "head",
    "lead_shoulder",
    "lead_elbow",
    "lead_wrist",
    "lead_hip",
    "lead_knee",
    "lead_ankle",
    "rear_shoulder",
    "rear_elbow",
    "rear_wrist",
    "rear_hip",
    "rear_knee",
    "rear_ankle",
];
/// Those of them whose muscles do not weaken with speed in the practice
/// (`build_model.SPEED_STRENGTH_JOINTS`): the neck's and the head's.
const STEADY: [usize; 2] = [2, 3];
/// The trunk's slides, the shoulders' and the hips', by their hinges' places.
const SEATS: [usize; 4] = [4, 10, 7, 13];
/// The slides that let the two joints of the neck give along it, the neck's on
/// the chest and the head's on the neck; the other two let them give across.
const ALONG_THE_NECK: [&str; 2] = ["neck_pin0", "head_pin1"];
const THE_NECK_GIVES: [&str; 4] = ["neck_pin0", "neck_pin1", "head_pin0", "head_pin1"];
/// How long muscles take to switch on and off, in seconds
/// (`stance::JointDrive::activation`).
pub(super) const SWITCH_ON: f64 = 0.015;
pub(super) const SWITCH_OFF: f64 = 0.05;
/// What slows a limb's joint whose muscles have let go, in newton metre seconds
/// a radian: what its own tissues do in a relaxed person. Without it a
/// knocked-out fighter's leg swung on and on, each swing as wide as the one
/// before, where a relaxed person's keeps about 0.8 of it (`relaxed.rs`, found on
/// 2026-12-26). The drag on the flesh slows no limb: the flesh only follows its bones.
/// - A whole relaxed arm swinging about its shoulder is slowed by 0.39, a leg
///   about its hip by 2.24 (16 men, Minetti et al. 2020,
///   doi:10.1098/rspb.2020.1410).
/// - The knee and the elbow: what has the lower leg and the forearm swing as
///   relaxed people's do (`relaxed.rs`).
/// - The ankle: enough for a hanging foot not to flap; ours, not measured.
/// - The wrists, the neck and the back's vertebrae are always slowed by the
///   skeleton's own.
fn limp_damping(place: usize) -> f64 {
    match HINGES[place].split_once('_') {
        Some((_, "shoulder")) => 0.39,
        Some((_, "elbow")) => 0.09,
        Some((_, "hip")) => 2.24,
        Some((_, "knee")) => 0.3,
        Some((_, "ankle")) => 0.1,
        _ => 0.0,
    }
}

type Metres = crate::skeleton::Vec2;

/// The fighters on their skeletons.
#[derive(Clone, Debug)]
pub(super) struct OneSkeleton {
    pub(super) solved: Skeletons,
    pub(super) fighters: Vec<OnSkeleton>,
    /// Which of a fighter's bones each of the world's bones is.
    of_bone: Vec<Option<(usize, usize)>>,
    /// Bones shoved from outside over this step, and how hard, all together,
    /// to the window's right, in newtons (`World::shove_bones`).
    shoves: Vec<(Vec<usize>, f64)>,
    /// Whether they stand as they are, whatever pushes on them
    /// (`World::hold_skeletons_still`).
    still: bool,
}

/// One fighter on its skeleton.
#[derive(Clone, Debug)]
pub(super) struct OnSkeleton {
    pub(super) body: usize,
    pub(super) facing: f64,
    bones: Vec<OnBone>,
    hinges: [OnHinge; 16],
    /// The muscle and the joint of each of the trunk's slides (`SEATS`), where
    /// its seat was built, and which way it slides.
    seats: [(usize, usize, Vec2, Vec2); 4],
    /// Which of the world's shoulders its own are, and the force that pushes each and
    /// the joint it slides on (`shoulders.rs`); none for a fighter without shoulders.
    shoulders: Option<(usize, [(usize, usize); 2])>,
    /// Each whole foot's toes: its hold, their joint, and the muscles that
    /// press and that lift them.
    toes: Vec<(usize, usize, [usize; 2])>,
    /// The shapes it kicks with and is kicked at (`kicks.rs`).
    pub(super) kick: KickShapes,
    /// Each of its shapes that a foot stands on: the shape, the foot's hold,
    /// and which end of the foot it is, its heel, its ball or its toes.
    soles: Vec<(usize, usize, usize)>,
}

impl OnSkeleton {
    /// The world's bone that lies on its skeleton's bone `link`, if one does.
    pub(super) fn bone_on(&self, link: usize) -> Option<usize> {
        self.bones
            .iter()
            .find(|on| on.link == link)
            .map(|on| on.bone)
    }

    /// How far the end of the world's bone `bone` that went the farther went over the
    /// substep solved last, in pixels.
    pub(super) fn went(&self, bone: usize) -> f64 {
        (self.bones.iter().filter(|on| on.bone == bone))
            .flat_map(|on| on.went)
            .map(|went| hypot(went.x, went.y))
            .fold(0.0, f64::max)
    }
}

#[derive(Clone, Copy, Debug)]
struct OnHinge {
    pulls: Pulls,
    /// Its muscles: the servo, and the pull toward the aim's speed.
    servo: usize,
    pace: usize,
    /// How far the muscles are switched on, turning it up and down.
    on: [f64; 2],
}

/// One of the world's bones that the skeleton moves.
#[derive(Clone, Copy, Debug)]
struct OnBone {
    bone: usize,
    link: usize,
    ends: [Metres; 2],
    /// Where its ends were put last, and how far that moved them this substep.
    put: [Vec2; 2],
    went: [Vec2; 2],
    /// Where its own speed would have taken them this substep.
    free: [Vec2; 2],
    /// What has moved it with its flesh since it was put (`move_piece`), and
    /// what the flesh has been moved with it this substep.
    shoved: (Vec2, f64),
    carried: (Vec2, f64),
    /// What a tool has moved it with its flesh this substep, of all that moved it.
    struck: (Vec2, f64),
    /// The world's joint it turns on, if any, and what blows put through that, as it
    /// has been over the last `JOINT_FEELS` seconds (`JointLoad`).
    joint: Option<usize>,
    bears: JointLoad,
}

/// How much a world held as another joined it: where the other's begins in its lists.
pub(super) struct Before {
    pub(super) bodies: usize,
    pub(super) bones: usize,
    pub(super) joints: usize,
    pub(super) shoulders: usize,
    pub(super) foot_holds: usize,
}

/// What a blow puts through a joint beyond what goes through it anyway: how hard it
/// pulls the two bones apart or shears them past each other, in newtons, and how
/// hard it bends them on past the end of their range, in newton metres.
#[derive(Clone, Copy, Debug, Default)]
struct JointLoad {
    parts: f64,
    /// Down past the one end and up past the other.
    bends: [f64; 2],
}

/// What the ligaments of a joint and the bone they are tied to bear before it comes
/// out, in a healthy man: pulled apart or sheared, in newtons, and bent on past either
/// end of its range, the one it turns down to first, in newton metres: nothing at an
/// end where flesh meets flesh, as a bent elbow's and knee's and the thigh on the
/// belly. The sources, and which are estimates from the ligaments alone, are in
/// `docs/INJURY_REFERENCE.md` (Joints out of place).
struct JointHolds {
    parts: f64,
    bends: [Option<f64>; 2],
}

/// How many times as much a joint bears pulled apart with the muscles round it
/// tensed: a neck's 4.2 kN against 1.8 slack (Van Ee et al. 2000,
/// doi:10.4271/2000-01-SC07), taken for every joint.
const TENSED: f64 = 2.3;
/// The share of what puts a joint out at which it slips, its first ligament torn:
/// about what the first to go bear of what all do (a half at the shoulder, McMahon
/// 1998 and Stefko 1997; four fifths of an elbow's turning, Duma et al. 2004).
const SLIPS_AT: f64 = 0.6;
/// How far a joint that has slipped lets its bones slide each way, in metres, and one
/// that is out; and how far past its range each turns, in radians. A dislocated
/// joint's ends lie about a joint's width apart, held there by what is left of its
/// capsule and by the muscles across it.
const SLIPPED: (f64, f64) = (0.010, 0.17);
const OUT: (f64, f64) = (0.028, 0.70);

/// What the joint that bone `beyond` turns on bears; `None` for one that no blow puts
/// out, as those of the back (`World::vertebra_name`).
fn joint_holds(beyond: BonePart) -> Option<JointHolds> {
    let both = |bends: f64| [Some(bends); 2];
    let (parts, bends) = match beyond {
        BonePart::UpperArm => (713.0, both(20.0)),
        BonePart::Forearm => (800.0, [Some(120.0), None]),
        BonePart::Hand => (1000.0, both(15.0)),
        BonePart::Thigh => (3000.0, [Some(80.0), None]),
        BonePart::Shin => (2500.0, [None, Some(108.0)]),
        BonePart::Foot => (2000.0, both(60.0)),
        BonePart::Skull => (1780.0, both(25.0)),
        _ => return None,
    };
    Some(JointHolds { parts, bends })
}

/// How long a load lasts before a joint has all of it, in seconds: over about as long
/// a blow is over, and a step a tool strikes in fast, four times as finely cut, reads
/// as any other.
const JOINT_FEELS: f64 = 0.004;

/// How far a piece moved and turned about its middle, `centre`, for its bone's ends to
/// have moved by `moved` from where they lay at `was`.
///
/// A bone that turns draws its ends in toward each other from where they would fly on
/// to, and so its flesh: told where the bone's own middle went alone, that of a head,
/// 3 cm before its bone, flew on outward, and its ties pushed a boxer struck there
/// forward by 60 N from nowhere (2026-12-27, `struck.rs`).
fn as_one_piece(was: [Vec2; 2], moved: [Vec2; 2], centre: Vec2) -> (Vec2, f64) {
    let along = subtract(was[1], was[0]);
    let long = dot(along, along).max(EPSILON);
    let apart = subtract(moved[1], moved[0]);
    let (turn, drawn) = (cross(along, apart) / long, dot(along, apart) / long);
    let from = subtract(centre, lerp(was[0], was[1], 0.5));
    let goes = add(scale(soft::perpendicular(from), turn), scale(from, drawn));
    (add(lerp(moved[0], moved[1], 0.5), goes), turn)
}

/// How a piece's motion moves what lay at `at`.
fn moves(piece: (Vec2, f64), centre: Vec2, at: Vec2) -> Vec2 {
    add(
        piece.0,
        scale(soft::perpendicular(subtract(at, centre)), piece.1),
    )
}

impl OnSkeleton {
    /// Goes by the numbers its skeleton's bones and joints have since others were
    /// put in between them.
    fn follow(&mut self, moved: &Moved) {
        for bone in &mut self.bones {
            bone.link = moved.links[bone.link];
        }
        let hinges = self.hinges.iter_mut().map(|hinge| &mut hinge.pulls);
        for pulls in hinges {
            if let Pulls::Joint(joint) = pulls {
                *joint = moved.joints[*joint];
            }
        }
        for (_, joint, _) in &mut self.toes {
            *joint = moved.joints[*joint];
        }
        for (_, slide) in self.shoulders.iter_mut().flat_map(|(_, slides)| slides) {
            *slide = moved.joints[*slide];
        }
    }
}

/// What slows the two halves of a broken bone against each other, in newton seconds
/// a metre and newton metre seconds a radian: the torn, swollen flesh between them.
/// Set by eye: slowed less, the halves of a forearm rattled on in a hanging arm.
const BREAK_DAMPING: (f64, f64) = (60.0, 0.3);

impl World {
    /// Whether the skeleton moves bone `bone`.
    pub(super) fn on_skeleton(&self, bone: usize) -> bool {
        self.one_skeleton
            .as_ref()
            .is_some_and(|one| one.of_bone.get(bone).is_some_and(Option::is_some))
    }

    /// Whether joint `joint` is one of a skeleton's own.
    pub(super) fn joint_on_skeleton(&self, joint: usize) -> bool {
        self.one_skeleton.is_some()
            && self
                .bone_joints
                .get(joint)
                .is_some_and(|joint| self.on_skeleton(joint.a) && self.on_skeleton(joint.b))
    }

    /// The joint that holds bone `bone` on the one before it, if one does.
    fn joint_before(&self, bone: usize) -> Option<usize> {
        let mut joints = self.bone_joints.iter();
        joints.position(|joint| joint.b == bone && !joint.muscle_only && !joint.fixed)
    }

    /// Notes what the tool that presses a fighter puts through each joint of his
    /// skeleton over the substep `h` long just solved (`OnBone::bears`): what goes
    /// through it now less what would with everything else as it is and the tool not
    /// there, for which the substep is solved once more without its pushes. Taken
    /// whole, the loads told little of a blow: a fighter's own steps bring his foot
    /// down so that up to 11 kN go through his ankle for a moment and 3.6 kN m into
    /// his straight knee (`print_joint_loads`, 48 fights, 2026-12-27), and no one
    /// shall put out his own joints on a flat floor (the user's rule, 2026-12-05).
    fn note_joint_loads(&self, one: &mut OneSkeleton, h: f64) {
        let fades = 1.0 - (h / JOINT_FEELS).min(1.0);
        let still = (Vec2::default(), 0.0);
        let mut struck = false;
        for bone in one.fighters.iter_mut().flat_map(|on| &mut on.bones) {
            bone.bears.parts *= fades;
            bone.bears.bends = bone.bears.bends.map(|bends| bends * fades);
            struck |= bone.struck != still;
        }
        if !struck {
            return;
        }
        let through = |solved: &Skeletons| -> Vec<(Vec<Metres>, Vec<f64>)> {
            let fighters = solved.fighters.iter().enumerate();
            fighters
                .map(|(f, fighter)| {
                    (
                        fighter.carried(&solved.contacts, f),
                        fighter.stopped.clone(),
                    )
                })
                .collect()
        };
        let with = through(&one.solved);
        let mut other = one.solved.clone();
        for (f, on) in one.fighters.iter().enumerate() {
            for bone in on.bones.iter().filter(|bone| bone.struck != still) {
                if let Some(piece) = self.bone_pieces.get(bone.bone).cloned().flatten() {
                    let (shift, turn) = bone.struck;
                    let back = (scale(shift, -1.0), -turn);
                    self.push_skeleton_piece(&mut other, f, bone.link, &piece, back, h);
                }
            }
        }
        other.solve();
        let without = through(&other);
        for (f, on) in one.fighters.iter_mut().enumerate() {
            let fighter = &one.solved.fighters[f];
            for bone in &mut on.bones {
                let ([ahead, up], [ahead_less, up_less]) =
                    (with[f].0[bone.link], without[f].0[bone.link]);
                let push = [ahead - ahead_less, up - up_less];
                // Along the bone from its joint, pushed on it, the two press
                // together; pulled back, they part.
                let [from, to] = bone.ends.map(|end| fighter.place_on(bone.link, end));
                let along = [(to[0] - from[0]) * fighter.facing, to[1] - from[1]];
                let long = libm::hypot(along[0], along[1]).max(1e-9);
                let presses = (push[0] * along[0] + push[1] * along[1]) / long;
                let shears = (push[0] * along[1] - push[1] * along[0]) / long;
                let hinge = fighter.model.links[bone.link].joints.end - 1;
                // Pushed up it is at its lower end, and down at its upper one.
                let bends = with[f].1[hinge] - without[f].1[hinge];
                let more = 1.0 - fades;
                bone.bears.parts += more * libm::hypot(shears, presses.min(0.0));
                bone.bears.bends[0] += more * bends.max(0.0);
                bone.bears.bends[1] += more * (-bends).max(0.0);
            }
        }
    }

    /// Metres for each pixel.
    fn metres(&self) -> f64 {
        self.mm_per_px() * 0.001
    }

    /// Puts every side-view fighter on its skeleton, as it stands
    /// now: each new one as it is built, before its flesh settles.
    pub(super) fn put_on_skeletons(&mut self) {
        let mut model = Model::read(SKELETON);
        model.step = self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        // The flesh stops at the floor, and so must the bones in it.
        model.stops_ahead = true;
        let metres = self.metres();
        let floor_y = self.floor_y;
        let in_metres = |at: Vec2| [at.x * metres, (floor_y - at.y) * metres];
        let bodies: Vec<usize> = (0..self.bodies.len())
            .filter(|&body| self.bodies[body].fighter.is_some())
            .collect();
        let mut places = Vec::new();
        let mut fighters = Vec::new();
        for &body in &bodies {
            let (rig, frame) = fighter_of(self, body);
            let facing = frame.facing;
            let first = rig.pelvis;
            let bones: Vec<OnBone> = model
                .bones
                .iter()
                .map(|&(bone, link, ends)| {
                    let at = &self.bones[first + bone];
                    OnBone {
                        bone: first + bone,
                        link,
                        ends,
                        put: [at.a, at.b],
                        went: [Vec2::default(); 2],
                        free: [at.a, at.b],
                        shoved: (Vec2::default(), 0.0),
                        carried: (Vec2::default(), 0.0),
                        struck: (Vec2::default(), 0.0),
                        joint: self.joint_before(first + bone),
                        bears: JointLoad::default(),
                    }
                })
                .collect();
            let hinges = std::array::from_fn(|place| {
                let name = HINGES[place];
                let [with, against] = self.bone_joints[rig.hinges[place]].drive.activation;
                OnHinge {
                    pulls: match model.long_muscles.iter().position(|long| long.name == name) {
                        Some(long) => Pulls::LongMuscle(long),
                        None => Pulls::Joint(model.joint(name)),
                    },
                    servo: model.muscle(&format!("{name}_servo")),
                    pace: model.muscle(&format!("{name}_speed")),
                    // The window's angles run against its turns for one facing right.
                    on: if facing > 0.0 {
                        [against, with]
                    } else {
                        [with, against]
                    },
                }
            });
            let seats = SEATS.map(|place| {
                let side = usize::from(place >= 10);
                let (built, slide) = if place == 4 || place == 10 {
                    (rig.shoulder_seats[side], rig.shoulder_slide)
                } else {
                    (rig.hip_seats[side], rig.hip_slide)
                };
                let name = HINGES[place];
                (
                    model.muscle(&format!("{name}_seat_drive")),
                    rig.hinges[place],
                    built,
                    slide,
                )
            });
            let shoulders = self.shoulders_of(body).map(|index| {
                let slides = [0, 1].map(|side| {
                    let (muscle, ..) = seats[side];
                    match model.muscles[muscle].pulls {
                        Pulls::Joint(slide) => (muscle, slide),
                        Pulls::LongMuscle(_) => unreachable!("a shoulder slides on one joint"),
                    }
                });
                (index, slides)
            });
            let mut toes = Vec::new();
            for (side, bone) in ["lead", "rear"].into_iter().zip(rig.toes) {
                let hold = self
                    .foot_holds
                    .iter()
                    .position(|hold| hold.toes.is_some_and(|toes| toes.bone == bone));
                let joint = model
                    .joints
                    .iter()
                    .position(|joint| joint.name == format!("toes{}", bone - first - 1));
                if let (Some(hold), Some(joint)) = (hold, joint) {
                    let muscles =
                        ["press", "lift"].map(|way| model.muscle(&format!("{side}_toes_{way}")));
                    toes.push((hold, joint, muscles));
                }
            }
            let mut soles = Vec::new();
            for (hold, held) in self.foot_holds.iter().enumerate() {
                if self.bones[held.bone].body as usize != body {
                    continue;
                }
                for end in 0..3 {
                    let name = format!("sole{}_{end}", held.bone - first);
                    let shape = model.shapes.iter().position(|shape| shape.name == name);
                    soles.extend(shape.map(|shape| (shape, hold, end)));
                }
            }
            // Where its hips are: the root's own place, from the pelvis's
            // ends as they lie.
            let way = |from: Metres, to: Metres, facing: f64| {
                libm::atan2(to[1] - from[1], (to[0] - from[0]) * facing)
            };
            let turn_of = |on: &OnBone| {
                let [a, b] = on.put.map(in_metres);
                wrap_angle(way(a, b, facing) - way(on.ends[0], on.ends[1], 1.0))
            };
            let pelvis = &bones[0];
            let turn = turn_of(pelvis);
            let (cos, sin) = (libm::cos(turn), libm::sin(turn));
            let [a, _] = pelvis.put.map(in_metres);
            let own = pelvis.ends[0];
            let hips = [
                a[0] - facing * (cos * own[0] - sin * own[1]),
                a[1] - (sin * own[0] + cos * own[1]),
            ];
            places.push((hips[0], facing));
            let mut at: Vec<f64> = model.joints.iter().map(|joint| joint.built).collect();
            at[1] = hips[1] - model.links[0].at[1];
            let turns: Vec<f64> = bones.iter().map(turn_of).collect();
            for (index, on) in bones.iter().enumerate() {
                let link = &model.links[on.link];
                let hinge = link.joints.end - 1;
                // A shoulder blade slides on the chest and turns with it.
                if model.joints[hinge].way != Way::Turn {
                    continue;
                }
                let parent = link
                    .parent
                    .and_then(|parent| bones.iter().position(|on| on.link == parent));
                let under = parent.map_or(0.0, |parent| turns[parent]);
                at[hinge] = model.joints[hinge].built + wrap_angle(turns[index] - under);
            }
            // The toes are bent as their foot has them: their bone here runs to the
            // middle of the boot's front, the world's to their tip.
            for &(hold, joint, _) in &toes {
                if let Some(toes) = self.foot_holds[hold].toes {
                    at[joint] = toes.bent;
                }
            }
            let aims = self.bodies[body]
                .mover
                .as_ref()
                .and_then(|mover| mover.asked_turns)
                .unwrap_or_default();
            fighters.push((
                OnSkeleton {
                    body,
                    facing,
                    bones,
                    hinges,
                    seats,
                    shoulders,
                    toes,
                    soles,
                    kick: KickShapes::of(&model, &rig, first),
                },
                at,
                aims,
            ));
        }
        let mut solved = Skeletons::new(model, &places);
        let mut of_bone = vec![None; self.bones.len()];
        for (f, (on, at, aims)) in fighters.iter().enumerate() {
            let fighter = &mut solved.fighters[f];
            let model = Arc::clone(&fighter.model);
            fighter.at.copy_from_slice(at);
            // The fighters' own shapes meet the floor; what they meet of each
            // other is the engine's flesh to say (`clash.rs`), but for a leg that
            // kicks (`kicks.rs`).
            for bits in &mut fighter.bits {
                *bits = [bits[0] & 1, bits[1] & 1];
            }
            for (hinge, &aim) in on.hinges.iter().zip(aims) {
                if let Some((_, slot)) = model.muscles[hinge.servo].switches {
                    fighter.switched[slot] = aim;
                }
            }
            // The shoulder blades slide on the chest by themselves from now on.
            if let Some((index, _)) = on.shoulders {
                for shoulder in &self.shoulders[index].sides {
                    self.bones[shoulder.blade].fixed = 0;
                }
            }
            for (index, on) in on.bones.iter().enumerate() {
                // The toes are bones fixed on their foot (`feet.rs`), which
                // the skeleton bends (`put_bones`).
                if self.bones[on.bone].fixed == 0 {
                    of_bone[on.bone] = Some((f, index));
                    self.bones[on.bone].in_skeleton = true;
                }
            }
        }
        solved.place();
        self.one_skeleton = Some(Box::new(OneSkeleton {
            solved,
            fighters: fighters.into_iter().map(|(on, _, _)| on).collect(),
            of_bone,
            shoves: Vec::new(),
            still: false,
        }));
    }

    /// Has the skeletons stand `still` as they are, whatever pushes on them, or move
    /// again: while a new fighter's flesh settles on its bones
    /// (`fighter::create_side_fighter_in`).
    pub(super) fn hold_skeletons_still(&mut self, still: bool) {
        if let Some(one) = &mut self.one_skeleton {
            one.still = still;
        }
    }

    /// Sets the springs in each neck (`THE_NECK_GIVES`) to bear what hangs on them as the
    /// skeletons stand still: the head's weight and the neck's own, and the pull of the
    /// flesh round them, in the substep just done. A neck is as long as it was drawn with
    /// the head on it. With its springs at rest there the head sank 9 mm on the neck, all
    /// the way to its stops, as every fight began (2026-12-28).
    pub(super) fn bear_the_heads(&mut self) {
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        for fighter in &mut one.solved.fighters {
            let borne = fighter.hangs_on_its_joints();
            for (j, joint) in Arc::make_mut(&mut fighter.model)
                .joints
                .iter_mut()
                .enumerate()
            {
                if THE_NECK_GIVES.contains(&&*joint.name) {
                    joint.rest = fighter.at[j] - borne[j] / joint.spring;
                }
            }
        }
    }

    /// Takes in the skeletons of a world that joins this one (`World::add_body`),
    /// whose lists begin where `ours` ended.
    pub(super) fn join_skeletons(&mut self, theirs: Option<Box<OneSkeleton>>, ours: &Before) {
        let Some(theirs) = theirs else {
            return;
        };
        let Some(one) = &mut self.one_skeleton else {
            debug_assert!(
                self.bodies.iter().all(|body| body.fighter.is_none()),
                "a fighter without a skeleton"
            );
            return;
        };
        let first = one.fighters.len();
        one.of_bone.resize(ours.bones, None);
        let of_bone = theirs.of_bone.into_iter();
        (one.of_bone).extend(of_bone.map(|of| of.map(|(f, bone)| (first + f, bone))));
        one.solved.fighters.extend(theirs.solved.fighters);
        for mut on in theirs.fighters {
            on.body += ours.bodies;
            for bone in &mut on.bones {
                bone.bone += ours.bones;
                bone.joint = bone.joint.map(|joint| joint + ours.joints);
            }
            for (_, joint, ..) in &mut on.seats {
                *joint += ours.joints;
            }
            if let Some((shoulders, _)) = &mut on.shoulders {
                *shoulders += ours.shoulders;
            }
            for (hold, ..) in &mut on.toes {
                *hold += ours.foot_holds;
            }
            for (_, hold, _) in &mut on.soles {
                *hold += ours.foot_holds;
            }
            one.fighters.push(on);
        }
    }

    /// What piece `piece` of bone `on` weighs, its middle in the frame of its link:
    /// where the bone lies, by its own line, is where that frame does.
    fn weight_on_link(&self, on: &OnBone, facing: f64, piece: &BonePiece) -> Weight {
        let metres = self.metres();
        let bone = &self.bones[on.bone];
        // In the fighter's own way, forward and up.
        let own =
            |from: Vec2, to: Vec2| [(to.x - from.x) * facing * metres, (from.y - to.y) * metres];
        let (line, middle) = (
            own(bone.previous_a, bone.previous_b),
            own(bone.previous_a, piece.centre),
        );
        let [from, to] = on.ends;
        let there = [to[0] - from[0], to[1] - from[1]];
        // Turned as the bone's line is turned into the link's frame.
        let long = libm::hypot(line[0], line[1]) * libm::hypot(there[0], there[1]);
        let cos = (line[0] * there[0] + line[1] * there[1]) / long.max(1e-12);
        let sin = (line[0] * there[1] - line[1] * there[0]) / long.max(1e-12);
        Weight {
            mass: piece.mass * soft::KG_PER_MASS,
            centre: [
                from[0] + cos * middle[0] - sin * middle[1],
                from[1] + sin * middle[0] + cos * middle[1],
            ],
            turning: piece.inertia * soft::KG_PER_MASS * metres * metres,
        }
    }

    /// Parts the skeleton where its bone `first` has just broken (`fracture_bone`),
    /// `share` of the way along it: `second` is the piece beyond, with all that
    /// hangs on it. Both lie where the whole bone lay.
    pub(super) fn part_on_skeleton(&mut self, first: usize, second: usize, share: f64) {
        self.measure_bone_pieces();
        let Some(mut one) = self.one_skeleton.take() else {
            return;
        };
        if let Some(&Some((f, index))) = one.of_bone.get(first) {
            let on = &mut one.fighters[f];
            let whole = on.bones[index];
            let between = |ends: [Metres; 2]| -> Metres {
                [0, 1].map(|way| ends[0][way] + (ends[1][way] - ends[0][way]) * share)
            };
            let halves = |ends: [Vec2; 2]| {
                let middle = lerp(ends[0], ends[1], share);
                [[ends[0], middle], [middle, ends[1]]]
            };
            let crack = between(whole.ends);
            let [puts, wents, frees] = [whole.put, whole.went, whole.free].map(halves);
            let still = (Vec2::default(), 0.0);
            let [near, mut beyond] = [0, 1].map(|half| OnBone {
                bone: [first, second][half],
                link: whole.link,
                ends: [[whole.ends[0], crack], [crack, whole.ends[1]]][half],
                put: puts[half],
                went: wents[half],
                free: frees[half],
                shoved: still,
                carried: still,
                struck: still,
                joint: self.joint_before([first, second][half]),
                bears: JointLoad::default(),
            });
            let weights = [&near, &beyond].map(|on| {
                let piece = self.bone_pieces.get(on.bone).cloned().flatten();
                piece.map(|piece| self.weight_on_link(on, one.fighters[f].facing, &piece))
            });
            if let [Some(near_weighs), Some(beyond_weighs)] = weights {
                let on = &mut one.fighters[f];
                // What hangs on the piece beyond goes with it.
                let far: Vec<usize> = (on.bones.iter())
                    .filter(|other| {
                        let mut joints = self.bone_joints.iter();
                        joints.any(|joint| {
                            joint.a == second && joint.b == other.bone && !joint.muscle_only
                        })
                    })
                    .map(|other| other.link)
                    .collect();
                let along = {
                    let [from, to] = whole.ends;
                    let way = [to[0] - from[0], to[1] - from[1]];
                    let long = libm::hypot(way[0], way[1]).max(1e-9);
                    [way[0] / long, way[1] / long]
                };
                let materials = &self.materials;
                let turn = FRACTURE_LINK_ANGLE + materials.fracture_link_angle_slack;
                let room = Room {
                    slide: materials.fracture_link_slack * self.mm_per_px() * 0.001,
                    turn: [-turn, turn],
                    slide_damping: BREAK_DAMPING.0,
                    turn_damping: BREAK_DAMPING.1,
                };
                let fighter = &mut one.solved.fighters[f];
                let mut model = (*fighter.model).clone();
                let (link, moved, taken) = model.part_link(
                    whole.link,
                    (crack, along),
                    &far,
                    &room,
                    [near_weighs, beyond_weighs],
                );
                fighter.go_on_as(model, &moved, &taken);
                on.follow(&moved);
                on.bones[index] = near;
                beyond.link = link;
                beyond.ends = beyond
                    .ends
                    .map(|end| [end[0] - crack[0], end[1] - crack[1]]);
                on.bones.push(beyond);
                one.of_bone.resize(self.bones.len(), None);
                one.of_bone[second] = Some((f, one.fighters[f].bones.len() - 1));
                self.bones[second].in_skeleton = true;
            }
        }
        self.one_skeleton = Some(one);
    }

    /// Puts out the joints of the skeletons that a blow of the substep just done
    /// loaded with more than they bear (`joint_holds`), and slips those it loaded with
    /// `SLIPS_AT` of it.
    pub(super) fn judge_skeletons_joints(&mut self) {
        let mut due = Vec::new();
        for on in self.one_skeleton.iter().flat_map(|one| &one.fighters) {
            for bone in &on.bones {
                let Some(index) = bone.joint else {
                    continue;
                };
                let joint = &self.bone_joints[index];
                let beyond = self.bones[bone.bone].part;
                let (Some(holds), false, false) =
                    (joint_holds(beyond), joint.broken, joint.fracture_link)
                else {
                    continue;
                };
                let limp = self.muscles_let_go(on.body, joint.drive.limb);
                let parts = holds.parts * if limp { 1.0 } else { TENSED };
                let share = (holds.bends.iter().zip(bone.bears.bends))
                    .filter_map(|(holds, bends)| Some(bends / (*holds)?))
                    .fold(bone.bears.parts / parts, f64::max);
                let out = share >= 1.0;
                if out || (share >= SLIPS_AT && !joint.subluxated) {
                    due.push((index, share));
                }
            }
        }
        for (index, share) in due {
            self.loosen_joint(index, share);
        }
    }

    /// Slips joint `index` of a skeleton out of place, or puts it out, loaded with
    /// `share` of what puts it out.
    pub(super) fn loosen_joint(&mut self, index: usize, share: f64) {
        let joint = self.bone_joints[index];
        let out = share >= 1.0;
        let Some(mut one) = self.one_skeleton.take() else {
            return;
        };
        let place = one.of_bone.get(joint.b).copied().flatten();
        if let Some((f, bone)) = place {
            let on = &mut one.fighters[f];
            let link = on.bones[bone].link;
            let before = joint.subluxated.then_some(SLIPPED).unwrap_or_default();
            let (slide, turn) = if out { OUT } else { SLIPPED };
            let room = Room {
                slide: slide - before.0,
                turn: [before.1 - turn, turn - before.1],
                slide_damping: BREAK_DAMPING.0,
                turn_damping: if joint.subluxated {
                    0.0
                } else {
                    BREAK_DAMPING.1
                },
            };
            let fighter = &mut one.solved.fighters[f];
            let mut model = (*fighter.model).clone();
            // Along the bone before it and across that.
            let along = (on.bones.iter())
                .find(|before| before.bone == joint.a)
                .map_or([0.0, 1.0], |before| {
                    let [from, to] = before.ends;
                    let way = [to[0] - from[0], to[1] - from[1]];
                    let long = libm::hypot(way[0], way[1]).max(1e-9);
                    [way[0] / long, way[1] / long]
                });
            let moved = model.loosen_link(link, along, &room, &fighter.at);
            fighter.go_on_as(model, &moved, &[]);
            on.follow(&moved);
            // What held it in its seat has let go.
            let joints = one.solved.fighters[f].model.links[link].joints.clone();
            for &(muscle, ..) in &one.fighters[f].seats {
                let fighter = &mut one.solved.fighters[f];
                if let Pulls::Joint(slide) = fighter.model.muscles[muscle].pulls {
                    if joints.contains(&slide) {
                        fighter.gains[muscle] = [[0.0; 3]; 2];
                    }
                }
            }
        }
        self.one_skeleton = Some(one);
        let (first, second) = (self.bones[joint.a], self.bones[joint.b]);
        let at = midpoint(
            joint_seat(&joint, &first, first.a, first.b),
            bone_point(second, joint.t_b),
        );
        let kind = if out {
            EventKind::JointTorn
        } else {
            EventKind::JointSlipped
        };
        self.note(
            kind,
            Subject::Joint(index),
            at,
            Some(Actor::Tool),
            Measure::Strength,
            share,
            if out { 1.0 } else { SLIPS_AT },
        );
        let hurt = &mut self.bone_joints[index];
        if out {
            hurt.broken = true;
            self.stats.broken_bone_joints += 1;
            self.let_go_of_torn_limb(&joint);
        } else {
            hurt.subluxated = true;
            hurt.subluxation = (share - SLIPS_AT) / (1.0 - SLIPS_AT) * 0.68 + 0.22;
            self.stats.bone_joint_subluxations += 1;
            self.debug.bone_joint_subluxations += 1;
        }
        self.stats.joint_ligament_damage_events += 1;
        self.debug.joint_ligament_damage_events += 1;
        let load = self.materials.bone_joint_subluxation_impulse * share.clamp(0.6, 1.5);
        self.apply_joint_ligament_damage(at, load);
    }

    /// How far joint `index` of a skeleton lets its second bone lie from where the
    /// whole joint has it, in pixels: only one that slipped or is out gives, and a
    /// neck's two, which give as a real one does (`Materials::neck_pin_room_mm`). A
    /// hip's place on the turning pelvis is no give.
    pub(super) fn skeleton_joint_slip(&self, index: usize) -> f64 {
        let one = self.one_skeleton.as_ref();
        let beyond = self.bone_joints[index].b;
        let place = one.and_then(|one| Some((one, one.of_bone.get(beyond).copied()??)));
        let Some((one, (f, bone))) = place else {
            return 0.0;
        };
        let (on, fighter) = (&one.fighters[f], &one.solved.fighters[f]);
        let slides = fighter.model.links[on.bones[bone].link].joints.clone();
        let seated = |slide: usize| {
            on.seats.iter().any(|&(muscle, ..)| {
                fighter.model.muscles[muscle].pulls == Pulls::Joint(slide)
                    && fighter.model.joints[slide].name.ends_with("_seat")
            })
        };
        let give: f64 = (slides.start..slides.end - 1)
            .filter(|&slide| !seated(slide))
            .map(|slide| fighter.at[slide] * fighter.at[slide])
            .sum();
        give.sqrt() / self.metres()
    }

    /// How far a bone that joint `index` joins lies from where its skeleton had it as the
    /// last step ended, the farther of the two, in pixels: a skeleton's joints cannot
    /// part, so its bones do only where something moved one of them by itself. `None` for
    /// a joint of no skeleton.
    pub fn joint_parted(&self, index: usize) -> Option<f64> {
        let one = self.one_skeleton.as_ref()?;
        let metres = self.metres();
        let off = |bone: usize| -> Option<f64> {
            let (f, place) = one.of_bone.get(bone).copied()??;
            let (on, fighter) = (&one.fighters[f].bones[place], &one.solved.fighters[f]);
            let [a, b] = on.ends.map(|end| {
                let at = fighter.place_ahead(on.link, end);
                Vec2 {
                    x: at[0] / metres,
                    y: self.floor_y - at[1] / metres,
                }
            });
            let drawn = &self.bones[bone];
            Some(distance(drawn.a, a).max(distance(drawn.b, b)))
        };
        let joint = self.bone_joints.get(index)?;
        Some(off(joint.a)?.max(off(joint.b)?))
    }

    /// The skeleton that joint `index` is one of the sixteen of that the AI turns
    /// (`HINGES`), and its place among them.
    fn hinge_of(&self, index: usize) -> Option<(&OnSkeleton, &Fighter, usize)> {
        let one = self.one_skeleton.as_ref()?;
        let body = self.joint_body(self.bone_joints.get(index)?);
        let rig = self.bodies.get(body)?.fighter.as_ref()?;
        let place = rig.hinges.iter().position(|&own| own == index)?;
        let f = one.fighters.iter().position(|on| on.body == body)?;
        Some((&one.fighters[f], &one.solved.fighters[f], place))
    }

    /// Where the muscles across joint `index` aim it now, in radians off the angle it was
    /// built at: where the AI asks, as they follow it, a moment late. `None` for a joint
    /// the AI does not turn.
    pub fn joint_aim(&self, index: usize) -> Option<f64> {
        let (on, fighter, place) = self.hinge_of(index)?;
        let servo = on.hinges[place].servo;
        let turn = match fighter.model.muscles[servo].switches {
            Some((_, slot)) => fighter.switched[slot],
            None => fighter.told[servo],
        };
        Some(self.bone_joints[index].drive.aim - on.facing * turn)
    }

    /// What the muscles across joint `index` were asked for over the last substep, in
    /// newton metres the window's way: their spring's and their damping's pull toward
    /// their aim, before what they had switched on held them back.
    #[cfg(test)]
    pub(super) fn joint_asked(&self, index: usize) -> Option<f64> {
        let (on, fighter, place) = self.hinge_of(index)?;
        let hinge = &on.hinges[place];
        Some(-on.facing * (fighter.asked[hinge.servo] + fighter.asked[hinge.pace]))
    }

    /// The torque the stop at an end of joint `index`'s range gave over the step's last
    /// substep, in newton metres, signed as the joint turns; `None` for one that is not
    /// a skeleton's hinge.
    pub fn joint_stop(&self, index: usize) -> Option<f64> {
        let one = self.one_skeleton.as_ref()?;
        let beyond = self.bone_joints.get(index)?.b;
        let (f, bone) = one.of_bone.get(beyond).copied()??;
        let (on, fighter) = (&one.fighters[f], &one.solved.fighters[f]);
        let joints = &fighter.model.links[on.bones[bone].link].joints;
        // The window's angles run against its turns for one facing right.
        Some(-on.facing * fighter.stopped[joints.end - 1])
    }

    /// Shoves the bones `trunk` of a fighter with their flesh by `newton_seconds` to
    /// the window's right over the coming step, `dt` long.
    pub(super) fn shove_bones(&mut self, trunk: Vec<usize>, newton_seconds: f64, dt: f64) {
        if let Some(one) = &mut self.one_skeleton {
            one.shoves.push((trunk, newton_seconds / dt.max(EPSILON)));
        }
    }

    /// Sets the skeletons moving with their bodies thrown whole at `velocity`,
    /// in pixels a second (`World::set_body_velocity`).
    pub(super) fn throw_skeletons(&mut self, velocity: Vec2) {
        let metres = self.metres();
        let h = self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        for (on, fighter) in one.fighters.iter_mut().zip(&mut one.solved.fighters) {
            // The hips' own slides, forward and up, and nothing turning.
            fighter.speed.fill(0.0);
            fighter.speed[0] = velocity.x * on.facing * metres;
            fighter.speed[1] = -velocity.y * metres;
            for bone in &mut on.bones {
                bone.went = [scale(velocity, h); 2];
            }
        }
    }

    /// Has the floor pass the first skeleton's shins, and so the knees at their
    /// tops, for the test of what a knee on the floor bears on.
    #[cfg(test)]
    pub(super) fn lift_knees_off_the_floor(&mut self) {
        let shins = fighter_of(self, 0).0.shins;
        if let Some(one) = &mut self.one_skeleton {
            let of_bones = one.fighters[0].bones.iter();
            let links: Vec<usize> = of_bones
                .filter(|on| shins.contains(&on.bone))
                .map(|on| on.link)
                .collect();
            let fighter = &mut one.solved.fighters[0];
            for (shape, bits) in fighter.model.shapes.iter().zip(&mut fighter.bits) {
                if links.contains(&shape.link) {
                    *bits = [0; 2];
                }
            }
        }
    }

    /// Takes the limbs' joints' ends away, for the test of what they hold: a
    /// joint then bends on past its range as far as a fall takes it.
    #[cfg(test)]
    pub(super) fn take_joint_ends_away(&mut self) {
        for fighter in (self.one_skeleton.iter_mut()).flat_map(|one| &mut one.solved.fighters) {
            for joint in &mut Arc::make_mut(&mut fighter.model).joints {
                if ["wrist", "ankle"]
                    .iter()
                    .any(|end| joint.name.ends_with(end))
                {
                    joint.range = None;
                }
            }
        }
    }

    /// Holds every joint of the skeletons where it is, their hips too, but for
    /// those that move the bones `free`, as a table's edge holds a thigh: made
    /// too heavy to move.
    #[cfg(test)]
    pub(super) fn hold_skeleton_but(&mut self, free: &[usize]) {
        if let Some(one) = &mut self.one_skeleton {
            let of_bones = one.fighters[0].bones.iter();
            let links: Vec<usize> = of_bones
                .filter(|on| free.contains(&on.bone))
                .map(|on| on.link)
                .collect();
            let model = Arc::make_mut(&mut one.solved.fighters[0].model);
            for joint in &mut model.joints {
                if !links.contains(&joint.link) {
                    joint.armature = 1e9;
                }
            }
        }
    }

    /// What the flesh of body `body`, a new fighter whose skeleton stood still until now,
    /// pushes each of its hinges with, up its turn, in newton metres: the pull of its
    /// skin and all that a rigid copy of it lacks (`skeleton_export.rs`). A long muscle's
    /// joints each count by the share of a bend they take.
    #[cfg(test)]
    pub(super) fn flesh_turns(&self, body: usize) -> [f64; 16] {
        let one = self.one_skeleton.as_ref().expect("on its skeleton");
        let f = one.fighters.iter().position(|on| on.body == body);
        let f = f.expect("a fighter");
        let fighter = &one.solved.fighters[f];
        one.fighters[f].hinges.map(|hinge| match hinge.pulls {
            Pulls::Joint(j) => fighter.pushed[j],
            Pulls::LongMuscle(long) => {
                let first: usize = (fighter.model.long_muscles[..long].iter())
                    .map(|before| before.over.len())
                    .sum();
                let over = fighter.model.long_muscles[long].over.iter().enumerate();
                over.map(|(at, &(j, _))| spine::share_of_region(first + at) * fighter.pushed[j])
                    .sum()
            }
        })
    }

    /// How far each shoulder of body `body` has slid over its chest from where
    /// it was built, in metres, how fast it slides, and how hard its muscles
    /// push it along, in newtons, the lead side's first.
    #[cfg(test)]
    pub(super) fn shoulders_slid(&self, body: usize) -> Option<[[f64; 3]; 2]> {
        let one = self.one_skeleton.as_ref()?;
        let f = one.fighters.iter().position(|on| on.body == body)?;
        let (on, fighter) = (&one.fighters[f], &one.solved.fighters[f]);
        Some([0, 1].map(|side| {
            let (muscle, ..) = on.seats[side];
            let Pulls::Joint(j) = fighter.model.muscles[muscle].pulls else {
                return [0.0; 3];
            };
            [fighter.at[j], fighter.speed[j], fighter.muscles[j]]
        }))
    }

    /// Moves the skeletons `dx` pixels across with their bodies (`World::move_across`).
    pub(super) fn move_skeletons_across(&mut self, dx: f64) {
        let metres = self.metres();
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        for (on, fighter) in one.fighters.iter_mut().zip(&mut one.solved.fighters) {
            fighter.stand += dx * metres;
            for bone in &mut on.bones {
                for end in bone.put.iter_mut().chain(&mut bone.free) {
                    end.x += dx;
                }
            }
        }
        one.solved.place();
    }

    /// Mirrors the skeleton of body `of`, or all, about `middle` with their bodies (`World::mirror`): how
    /// each is bent and moves is told from the way it faces, and stays.
    pub(super) fn mirror_skeletons(&mut self, of: Option<usize>, middle: f64) {
        let metres = self.metres();
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        let is_of = |body: usize| of.is_none_or(|one| one == body);
        for (on, fighter) in one.fighters.iter_mut().zip(&mut one.solved.fighters) {
            if !is_of(on.body) {
                continue;
            }
            fighter.stand = 2.0 * middle * metres - fighter.stand;
            fighter.facing = -fighter.facing;
            on.facing = -on.facing;
            for (_, _, built, slide) in &mut on.seats {
                (built.y, slide.y) = (-built.y, -slide.y);
            }
            for bone in &mut on.bones {
                for end in bone.put.iter_mut().chain(&mut bone.free) {
                    end.x = 2.0 * middle - end.x;
                }
                for went in &mut bone.went {
                    went.x = -went.x;
                }
                for (shift, turn) in [&mut bone.shoved, &mut bone.carried, &mut bone.struck] {
                    (shift.x, *turn) = (-shift.x, -*turn);
                }
            }
        }
        for (shoved, push) in &mut one.shoves {
            let body = shoved.first().map(|&bone| self.bones[bone].body as usize);
            if body.is_none_or(is_of) {
                *push = -*push;
            }
        }
        one.solved.place();
    }

    /// Brings the skeleton of body `body` to a stop as it stands.
    pub(super) fn stop_skeleton(&mut self, body: usize) {
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        for (on, fighter) in one.fighters.iter_mut().zip(&mut one.solved.fighters) {
            if on.body != body {
                continue;
            }
            fighter.stop();
            for bone in &mut on.bones {
                bone.went = [Vec2::default(); 2];
                bone.free = bone.put;
                (bone.shoved, bone.carried, bone.struck) = Default::default();
            }
        }
        one.solved.place();
    }

    /// Moves the skeletons up by `up` pixels with their bodies moved by hand.
    #[cfg(test)]
    pub(super) fn raise_skeletons(&mut self, up: f64) {
        self.lower_the_floor_under_skeletons(up);
        let bones = (self.one_skeleton.iter_mut())
            .flat_map(|one| &mut one.fighters)
            .flat_map(|on| &mut on.bones);
        for bone in bones {
            for end in bone.put.iter_mut().chain(&mut bone.free) {
                end.y -= up;
            }
        }
    }

    /// Tells the skeletons, which count their height from the floor, that it lies `by`
    /// pixels lower than it did.
    pub(super) fn lower_the_floor_under_skeletons(&mut self, by: f64) {
        let metres = self.metres();
        if let Some(one) = &mut self.one_skeleton {
            for fighter in &mut one.solved.fighters {
                fighter.at[1] += by * metres;
            }
            one.solved.place();
        }
    }

    /// The step is over, and what shoved its fighters with it.
    pub(super) fn end_skeletons_step(&mut self) {
        if let Some(one) = &mut self.one_skeleton {
            one.shoves.clear();
        }
    }

    /// Counts a push that moved bone `bone` with its flesh by `shift` and
    /// `turn` (`move_piece`), for its skeleton.
    pub(super) fn shove_skeleton(&mut self, bone: usize, shift: Vec2, turn: f64) {
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        if let Some(&Some((f, index))) = one.of_bone.get(bone) {
            let on = &mut one.fighters[f].bones[index];
            on.shoved = (add(on.shoved.0, shift), on.shoved.1 + turn);
            if self.striking {
                on.struck = (add(on.struck.0, shift), on.struck.1 + turn);
            }
        }
    }

    /// Counts what bone `bone`'s flesh was moved with it (`move_flesh_with_sides`).
    pub(super) fn note_flesh_carried(&mut self, bone: usize, by: (Vec2, f64)) {
        let Some(one) = &mut self.one_skeleton else {
            return;
        };
        if let Some(&Some((f, index))) = one.of_bone.get(bone) {
            let carried = &mut one.fighters[f].bones[index].carried;
            *carried = (add(carried.0, by.0), carried.1 + by.1);
        }
    }

    /// A substep `h` long begins, the pieces measured: each skeleton as it
    /// stands and moves, its muscles told what the AI asks, and whatever
    /// pushed its bones since the last one ended given to it.
    pub(super) fn begin_skeletons(&mut self, h: f64) {
        let Some(mut one) = self.one_skeleton.take() else {
            return;
        };
        // A step that a tool strikes in fast takes more, shorter substeps
        // (`World::finer_substeps`), in each of which it goes that much less far.
        let shorter = h / one.solved.fighters[0].model.step;
        if shorter != 1.0 {
            for bone in one.fighters.iter_mut().flat_map(|on| &mut on.bones) {
                bone.went = bone.went.map(|went| scale(went, shorter));
            }
        }
        for fighter in &mut one.solved.fighters {
            self.fit_model(&mut fighter.model, h);
        }
        for f in 0..one.fighters.len() {
            let body = one.fighters[f].body;
            let (kick, guards) = (self.kicking(body), self.guards(body));
            (one.fighters[f].kick).let_touch(&mut one.solved.fighters[f], f, kick, guards);
            one.solved.fighters[f].let_be();
            if !one.still {
                self.command_muscles(&mut one, f, h);
            }
        }
        if !one.still {
            one.solved.begin();
        }
        let fall = Vec2 {
            x: 0.0,
            y: self.gravity_px() * h * h,
        };
        let substeps = self.materials.substeps.max(1) as f64;
        let bone_keeps = libm::pow(self.materials.bone_damping, 1.0 / substeps);
        let flesh_keeps = 1.0 / (1.0 + h * self.materials.linear_drag);
        for f in 0..one.fighters.len() {
            for index in 0..one.fighters[f].bones.len() {
                let on = &mut one.fighters[f].bones[index];
                if one.of_bone[on.bone].is_none() {
                    continue;
                }
                let bone = &mut self.bones[on.bone];
                let was = [bone.previous_a, bone.previous_b];
                let now = [bone.a, bone.b];
                let mut late = [Vec2::default(); 2];
                for end in 0..2 {
                    // By itself the bone went a little slower (`integrate_bones`);
                    // whatever else moved it pushed it.
                    let goes = |keeps: f64| add(add(on.put[end], scale(on.went[end], keeps)), fall);
                    let off = subtract(now[end], goes(bone_keeps));
                    late[end] = subtract(off, subtract(was[end], on.put[end]));
                    // The flesh held to it is moved with it from where that went
                    // by itself (`integrate_points`), which is slowed less.
                    // Moved from where the bone went, the flesh of every limb ran
                    // on ahead of its bone and drew it along, and a limp leg
                    // swung on and on (2026-12-26).
                    on.free[end] = goes(flesh_keeps);
                }
                on.shoved = (Vec2::default(), 0.0);
                on.struck = (Vec2::default(), 0.0);
                on.carried = (Vec2::default(), 0.0);
                (bone.previous_a, bone.previous_b) = (on.put[0], on.put[1]);
                (bone.a, bone.b) = (on.free[0], on.free[1]);
                on.put = on.free;
                let mass = bone.mass;
                self.push_skeleton_ends(&mut one, f, index, late, mass, h);
            }
        }
        // Each piece shoved by its weight's share.
        let metres = self.metres();
        for shove in 0..one.shoves.len() {
            let (trunk, newtons) = one.shoves[shove].clone();
            let pieces: Vec<&BonePiece> = trunk
                .iter()
                .filter_map(|&bone| self.bone_pieces.get(bone)?.as_ref())
                .collect();
            let all: f64 = pieces.iter().map(|piece| piece.mass).sum();
            for piece in pieces {
                let Some((f, index)) = one.of_bone[piece.bone] else {
                    continue;
                };
                let link = one.fighters[f].bones[index].link;
                let at = [
                    piece.centre.x * metres,
                    (self.floor_y - piece.centre.y) * metres,
                ];
                let push = [newtons * piece.mass / all.max(EPSILON), 0.0];
                one.solved.fighters[f].push_at(link, at, push);
            }
        }
        self.one_skeleton = Some(one);
    }

    /// Has a fighter's skeleton go by the world's settings, in a substep `h` long.
    /// The model is shared by all it is alike in, a copy of the world too, so it is
    /// touched only where it differs.
    fn fit_model(&self, model: &mut Arc<Model>, h: f64) {
        let gravity = self.materials.gravity;
        // How far the neck gives along itself (`Materials::neck_pin_room_mm`).
        let room = self.materials.neck_pin_room_mm * 0.001;
        let along = |name: &str| room > 0.0 && ALONG_THE_NECK.contains(&name);
        let fits = model.gravity == gravity
            && model.step == h
            && (model.joints.iter())
                .all(|joint| !along(&joint.name) || joint.range == Some([-room, room]));
        if fits {
            return;
        }
        let model = Arc::make_mut(model);
        (model.gravity, model.step) = (gravity, h);
        for joint in &mut model.joints {
            if along(&joint.name) {
                joint.range = Some([-room, room]);
            }
        }
    }

    /// Gives fighter `f`'s bone `index` the impulses that moved its ends, each
    /// with half its own `mass`, by `moved` over a substep `h` long.
    fn push_skeleton_ends(
        &self,
        one: &mut OneSkeleton,
        f: usize,
        index: usize,
        moved: [Vec2; 2],
        mass: f64,
        h: f64,
    ) {
        let metres = self.metres();
        let on = one.fighters[f].bones[index];
        let bone = &self.bones[on.bone];
        let newtons = 0.5 * mass * soft::KG_PER_MASS * metres / (h * h);
        for (moved, at) in moved.into_iter().zip([bone.previous_a, bone.previous_b]) {
            if moved == Vec2::default() {
                continue;
            }
            let place = [at.x * metres, (self.floor_y - at.y) * metres];
            let push = [moved.x * newtons, -moved.y * newtons];
            one.solved.fighters[f].push_at(on.link, place, push);
        }
    }

    /// Tells fighter `f`'s muscles what they aim at and how hard they can pull
    /// now, as the practice tells its copy's (`pair_env.PairPractice.step`):
    /// the engine's own muscles (`JointDrive`), tired, dazed, limp or whole.
    fn command_muscles(&mut self, one: &mut OneSkeleton, f: usize, h: f64) {
        let on = &mut one.fighters[f];
        let fighter = &mut one.solved.fighters[f];
        let model = &*Arc::clone(&fighter.model);
        let body = on.body;
        let newton_metres = self.newton_metres();
        let metres = self.metres();
        let tone = self.muscle_strength(body) * self.rock_tone(body);
        let state = &self.bodies[body];
        let Some(rig) = state.fighter.as_ref() else {
            return;
        };
        let aims = state
            .mover
            .as_ref()
            .and_then(|mover| mover.asked_turns)
            .unwrap_or_default();
        for (place, hinge) in on.hinges.iter_mut().enumerate() {
            let joint = &self.bone_joints[rig.hinges[place]];
            let drive = &joint.drive;
            let tone = tone * self.winded_tone(body, drive.limb);
            let (least, most) = drive.bounds(self.drive_limit(joint) * tone / newton_metres);
            // Up its turn, which runs against the window's angles for a
            // fighter facing right.
            let [up, down] = if on.facing > 0.0 {
                [-least, most]
            } else {
                [most, -least]
            };
            let [_, speed] = fighter.turned_by(hinge.pulls);
            // Muscles that build force slowly answer within the step
            // (`skeleton::Answer`).
            let rise = self.muscle_rise_of(joint);
            let answering = match hinge.pulls {
                Pulls::Joint(j) if rise > 0.0 => Some(j),
                _ => None,
            };
            let asked = match (hinge.pulls, answering) {
                (_, Some(j)) => fighter.answered[j][1],
                (Pulls::Joint(_), _) => fighter.asked[hinge.servo] + fighter.asked[hinge.pace],
                (Pulls::LongMuscle(_), _) => fighter.asks(hinge.pulls),
            };
            for (switched, wanted) in hinge.on.iter_mut().zip([(asked, up), (-asked, down)]) {
                let wanted = if wanted.1 > 0.0 {
                    (wanted.0 / wanted.1).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let seconds = if wanted > *switched {
                    SWITCH_ON
                } else {
                    SWITCH_OFF
                };
                *switched += (wanted - *switched) * (h / seconds).min(1.0);
            }
            let by_speed = if STEADY.contains(&place) || drive.fastest <= 0.0 {
                [1.0; 2]
            } else {
                [speed, -speed].map(|speed| speed_strength(speed / drive.fastest))
            };
            let mut now = [
                -down * hinge.on[1] * by_speed[1],
                up * hinge.on[0] * by_speed[0],
            ];
            // No faster than they build force (`JointDrive::rise`): a struck
            // head moves off before its neck's muscles answer.
            if let Some(j) = answering {
                let (given, most) = (fighter.answered[j][0], up.max(down) * h / rise);
                now = now.map(|limit| limit.clamp(given - most, given + most));
            }
            match hinge.pulls {
                // Answering muscles keep within their strength themselves.
                Pulls::Joint(j) => fighter.strength[j] = answering.is_none().then_some(now),
                Pulls::LongMuscle(long) => fighter.long_strength[long] = now,
            }
            let let_go = self.muscles_let_go(body, drive.limb);
            let (stiffness, damping) = if let_go {
                (0.0, 0.0)
            } else {
                (drive.stiffness * tone, drive.damping)
            };
            let time = model.muscles[hinge.servo]
                .switches
                .map_or(1.0, |(time, _)| time);
            fighter.told[hinge.servo] = aims[place];
            fighter.told[hinge.pace] = aims[place];
            if let Some(j) = answering {
                let aim = model.muscles[hinge.servo]
                    .switches
                    .map_or(aims[place], |(_, slot)| fighter.switched[slot]);
                fighter.answers[j] = Some(Answer {
                    stiffness,
                    damping,
                    aim: [aim, (aims[place] - aim) / time],
                    within: now,
                });
                fighter.gains[hinge.servo] = [[0.0; 3]; 2];
                fighter.gains[hinge.pace] = [[0.0; 3]; 2];
                continue;
            }
            // Its muscles let go, a joint is only slowed, by its own tissues,
            // which no muscle's strength bounds.
            if let_go {
                if let Pulls::Joint(j) = hinge.pulls {
                    fighter.strength[j] = None;
                }
                fighter.gains[hinge.servo] = [[0.0; 3], [0.0, 0.0, -limp_damping(place)]];
                fighter.gains[hinge.pace] = [[0.0; 3]; 2];
                continue;
            }
            fighter.gains[hinge.servo] = [
                [stiffness - damping / time, 0.0, 0.0],
                [0.0, -stiffness, -damping],
            ];
            fighter.gains[hinge.pace] = [[damping / time, 0.0, 0.0], [0.0; 3]];
        }
        // The hips' slides, and those of shoulders without muscles, go where they
        // are told.
        let slides = if on.shoulders.is_some() { 2 } else { 0 };
        for &(muscle, joint, built, slide) in &on.seats[slides..] {
            let slid = dot(subtract(self.bone_joints[joint].seat, built), slide);
            fighter.told[muscle] = slid * metres;
        }
        let tone = tone * self.winded_tone(body, Limb::LeftLeg);
        for &(hold, _, [press, lift]) in &on.toes {
            let asked = self.foot_holds[hold].toes.map_or(0.0, |toes| toes.asked);
            fighter.told[press] = (-asked).max(0.0) * tone;
            fighter.told[lift] = asked.max(0.0) * tone;
        }
        if let Some((index, slides)) = on.shoulders {
            let slid = slides.map(|(_, slide)| fighter.at[slide]);
            let speed = slides.map(|(_, slide)| fighter.speed[slide]);
            let pushes = self.push_shoulders(index, slid, speed, h);
            for ((muscle, _), push) in slides.into_iter().zip(pushes) {
                fighter.told[muscle] = push;
            }
        }
    }

    /// Solves the skeletons with all that has pushed on their bones this
    /// substep so far, `h` long, and puts the bones where that takes them,
    /// their flesh with them.
    pub(super) fn solve_skeletons(&mut self, h: f64) {
        if self.one_skeleton.is_none() {
            return;
        }
        // What pushed the ribs and the toes pushed the bones they are fixed on.
        self.carry_fixed_bones(h);
        let Some(mut one) = self.one_skeleton.take() else {
            return;
        };
        self.gather_pushes(&mut one, h);
        if one.still {
            for fighter in &mut one.solved.fighters {
                fighter.stand_still();
            }
        } else {
            one.solved.solve();
        }
        self.put_bones(&mut one);
        self.one_skeleton = Some(one);
        self.move_flesh_with_sides();
        self.place_fixed_bones();
    }

    /// Gives the skeletons what has pushed on their bones since they were put
    /// last, in a substep `h` long.
    fn gather_pushes(&self, one: &mut OneSkeleton, h: f64) {
        for f in 0..one.fighters.len() {
            for index in 0..one.fighters[f].bones.len() {
                let on = one.fighters[f].bones[index];
                if one.of_bone[on.bone].is_none() {
                    continue;
                }
                let bone = self.bones[on.bone];
                let Some(piece) = self.bone_pieces.get(on.bone).cloned().flatten() else {
                    continue;
                };
                let was = [bone.previous_a, bone.previous_b];
                // What moved the bone alone: all but what moved its piece.
                let mut alone = [bone.a, bone.b];
                for end in 0..2 {
                    let with_flesh = moves(on.shoved, piece.centre, was[end]);
                    alone[end] = subtract(subtract(alone[end], on.put[end]), with_flesh);
                }
                self.push_skeleton_ends(one, f, index, alone, bone.mass, h);
                if on.shoved != (Vec2::default(), 0.0) {
                    self.push_skeleton_piece(&mut one.solved, f, on.link, &piece, on.shoved, h);
                }
            }
        }
    }

    /// Gives bone `link` of fighter `f` the impulse that moved `piece`, the bone with
    /// its flesh, by `shift` and turned it by `turn` over a substep `h` long.
    fn push_skeleton_piece(
        &self,
        solved: &mut Skeletons,
        f: usize,
        link: usize,
        piece: &BonePiece,
        (shift, turn): (Vec2, f64),
        h: f64,
    ) {
        let metres = self.metres();
        let newtons = piece.mass * soft::KG_PER_MASS * metres / (h * h);
        let at = [
            piece.centre.x * metres,
            (self.floor_y - piece.centre.y) * metres,
        ];
        let push = [shift.x * newtons, -shift.y * newtons];
        let turning = piece.inertia * soft::KG_PER_MASS * metres * metres;
        let fighter = &mut solved.fighters[f];
        fighter.push_at(link, at, push);
        fighter.turn_link(link, -turn * turning / (h * h));
    }

    /// How readily bone `bone` moves along `way` where it is pushed that way at `at`,
    /// its whole skeleton with it (`Fighter::gives`): one over the weight behind it
    /// there, in the engine's units. None for a bone no skeleton moves.
    pub(super) fn skeleton_gives(&self, bone: usize, at: Vec2, way: Vec2) -> Option<f64> {
        let one = self.one_skeleton.as_ref()?;
        let (f, index) = (*one.of_bone.get(bone)?)?;
        let link = one.fighters[f].bones[index].link;
        let metres = self.metres();
        let place = [at.x * metres, (self.floor_y - at.y) * metres];
        let fighter = &one.solved.fighters[f];
        Some(fighter.gives(link, place, [way.x, -way.y]) * soft::KG_PER_MASS)
    }

    /// Puts each skeleton's bones where the substep under way takes them, and
    /// counts how that moves their flesh.
    fn put_bones(&mut self, one: &mut OneSkeleton) {
        let metres = self.metres();
        for f in 0..one.fighters.len() {
            one.solved.fighters[f].lay_ahead();
            let fighter = &one.solved.fighters[f];
            for on in &mut one.fighters[f].bones {
                if one.of_bone[on.bone].is_none() {
                    continue;
                }
                let ends = on.ends.map(|end| {
                    let at = fighter.place_ahead(on.link, end);
                    Vec2 {
                        x: at[0] / metres,
                        y: self.floor_y - at[1] / metres,
                    }
                });
                let bone = &mut self.bones[on.bone];
                (bone.a, bone.b) = (ends[0], ends[1]);
                let was = [bone.previous_a, bone.previous_b];
                on.put = ends;
                on.went = [subtract(ends[0], was[0]), subtract(ends[1], was[1])];
                on.shoved = (Vec2::default(), 0.0);
                let Some(piece) = self.bone_pieces.get(on.bone).cloned().flatten() else {
                    continue;
                };
                let moved = [subtract(ends[0], on.free[0]), subtract(ends[1], on.free[1])];
                let (shift, turn) = as_one_piece(was, moved, piece.centre);
                self.side_motion[on.bone] = (subtract(shift, on.carried.0), turn - on.carried.1);
            }
            for &(hold, joint, _) in &one.fighters[f].toes {
                self.bend_toes_to(hold, fighter.at_ahead(joint));
            }
            if let Some((index, slides)) = one.fighters[f].shoulders {
                let slid = slides.map(|(_, slide)| fighter.at_ahead(slide));
                let speed = slides.map(|(_, slide)| fighter.speed_ahead(slide));
                self.shoulders_are_at(index, slid, speed);
            }
        }
    }

    /// The substep `h` long is done: the skeletons go on to where it took
    /// them, their muscles' work is told to what reads it (`fatigue.rs`), and
    /// what the floor bore their feet with to the feet's holds.
    pub(super) fn finish_skeletons(&mut self, h: f64) {
        let Some(mut one) = self.one_skeleton.take_if(|one| !one.still) else {
            return;
        };
        self.note_joint_loads(&mut one, h);
        one.solved.finish();
        self.note_floor_under_feet(&one, h);
        let newton_metres = self.newton_metres();
        for (on, fighter) in one.fighters.iter().zip(&one.solved.fighters) {
            let Some(rig) = self.bodies[on.body].fighter.as_ref() else {
                continue;
            };
            let limp = rig
                .hinges
                .map(|joint| self.muscles_let_go(on.body, self.bone_joints[joint].drive.limb));
            for (place, hinge) in on.hinges.iter().enumerate() {
                let given = match hinge.pulls {
                    // What slows a limp joint is no muscle (`limp_damping`).
                    _ if limp[place] => 0.0,
                    Pulls::Joint(j) => fighter.muscles[j] + fighter.answered[j][0],
                    Pulls::LongMuscle(_) => fighter.pulls[hinge.servo] + fighter.pulls[hinge.pace],
                };
                let joint = &mut self.bone_joints[rig.hinges[place]];
                joint.drive_impulse = -on.facing * given * newton_metres * h;
                let [up, down] = hinge.on;
                joint.drive.activation = if on.facing > 0.0 {
                    [down, up]
                } else {
                    [up, down]
                };
            }
        }
        self.one_skeleton = Some(one);
    }

    /// Notes in each foot's hold what the floor pushed its heel, its ball and its
    /// toes with over the substep `h` long, and the most it would have held them
    /// across with, for what reads how a foot stands (`feet_on_floor.rs`).
    fn note_floor_under_feet(&mut self, one: &OneSkeleton, h: f64) {
        let newton = self.newtons() * h;
        for (f, on) in one.fighters.iter().enumerate() {
            for &(shape, hold, end) in &on.soles {
                let (mut push, mut grip) = (Vec2::default(), 0.0);
                for contact in &one.solved.contacts {
                    if contact.from.is_some() || contact.on != (f, shape) {
                        continue;
                    }
                    let [up, across, _] = contact.push;
                    push.x += contact.across()[0] * across * newton;
                    push.y -= up * newton;
                    grip += contact.grip.slide * up * newton;
                }
                let hold = &mut self.foot_holds[hold];
                if end < 2 {
                    (hold.impulse[end], hold.grip[end]) = (push, grip);
                } else if let Some(toes) = &mut hold.toes {
                    (toes.impulse, toes.grip) = (push, grip);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{self, Hinge, Side, Stance};
    use crate::scenarios::SCENARIO_WIDTH;
    use crate::simulation::ai_fighters::built_in_body;
    use crate::simulation::fighter::{create_side_fighters, create_side_fighters_with};
    use crate::simulation::mover::{Driven, Move};

    fn fighters() -> World {
        create_side_fighters(Materials::default())
    }

    /// A joint that a blow loads with less than `SLIPS_AT` of what puts it out holds
    /// whole; with more it slips out of place, and with all of it it comes out, either
    /// way bruising the flesh round it.
    #[test]
    fn a_joint_slips_before_it_comes_out_and_bruises_its_flesh() {
        let holds = joint_holds(BonePart::Forearm).expect("what an elbow bears");
        for (share, slips, comes_out) in [
            (SLIPS_AT - 0.1, false, false),
            (SLIPS_AT + 0.1, true, false),
            (1.1, false, true),
        ] {
            let mut world = fighters();
            let elbow = fighter_of(&world, 0).0.hinge(Hinge::Elbow(Side::Rear));
            let one = world.one_skeleton.as_mut().expect("its skeletons");
            let mut bones = one.fighters[0].bones.iter_mut();
            let forearm = bones.find(|bone| bone.joint == Some(elbow));
            forearm.expect("a forearm").bears.parts = share * TENSED * holds.parts;
            world.judge_skeletons_joints();
            let joint = world.bone_joints[elbow];
            assert_eq!(
                (joint.subluxated, joint.broken),
                (slips, comes_out),
                "loaded with {share} of what puts it out"
            );
            let hurt = i32::from(slips || comes_out);
            assert_eq!(world.stats.joint_ligament_damage_events, hurt);
            assert_eq!(world.stats.bone_joint_subluxations, i32::from(slips));
            assert_eq!(world.stats.broken_bone_joints, i32::from(comes_out));
            let bruised = world.points.iter().any(|point| point.contusion > 0.0);
            assert_eq!(bruised, hurt == 1, "loaded with {share}: flesh bruised");
        }
    }

    /// Nothing moves a fighter's bone off its skeleton, on which its joints cannot part:
    /// through a second in its guard, a shove that knocks it over, a bone that breaks as it
    /// falls, and the fall, every bone lies where the skeleton has it, and one moved by
    /// hand is found (`World::joint_parted`, the watchdog `joint_apart`).
    #[test]
    fn every_bone_lies_where_its_skeleton_has_it() {
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        let parted = |world: &World| {
            let joints = 0..world.bone_joints.len();
            joints
                .filter_map(|joint| world.joint_parted(joint))
                .fold(0.0, f64::max)
        };
        let mut most = 0.0f64;
        for step in 0..150 {
            let mut input = InputState::default();
            if step == 60 {
                input.moves[1] = Some((1, Move::Shoved(200)));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            most = most.max(parted(&world));
            if step == 90 {
                let arm = fighter_of(&world, 1).0.forearms[0];
                let hard = world.bones[arm].fracture_impulse * 1.2;
                world.fracture_bone(arm, 0.4, Vec2 { x: 1.0, y: 0.0 }, hard);
                assert!(world.bone_joints.iter().any(|joint| joint.fracture_link));
                most = most.max(parted(&world));
            }
        }
        assert!(world.fighter_fallen(1), "the shove knocked nobody over");
        assert!(most < 0.01, "a bone lay {most:.3} px off its skeleton");
        let shin = fighter_of(&world, 0).0.shins[0];
        world.bones[shin].b.x += 5.0;
        assert!((parted(&world) - 5.0).abs() < 0.01);
    }

    /// A wrist that slipped out of place stays in its socket while its fighter goes on
    /// jabbing at the air: its bones slide past each other hardly further than a slipped
    /// joint's may (`SLIPPED`, a centimetre each way, so 14 mm across the corner), and it
    /// does not come out.
    #[test]
    fn a_slipped_wrist_stays_in_its_socket() {
        let mut world = create_side_fighters_with(Materials::default(), 1.2, &built_in_body());
        let wrist = fighter_of(&world, 0).0.hinge(Hinge::Wrist(Side::Lead));
        world.loosen_joint(wrist, 0.7);
        let dt = world.materials.fixed_dt;
        let mut slid = 0.0f64;
        for step in 0..300 {
            let mut input = InputState::default();
            if step >= 60 && step % 40 == 30 {
                input.moves[0] = Some((0, Move::Jab));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            slid = slid.max(world.joint_slip(wrist).expect("a joint of a skeleton"));
        }
        let mm = slid * world.mm_per_px();
        assert!(
            !world.bone_joints[wrist].broken,
            "the slipped wrist came out"
        );
        assert!(
            (1.0..24.0).contains(&mm),
            "the slipped wrist slid {mm:.1} mm"
        );
    }

    /// The muscles follow what the AI asks a moment late, as they do in its practice
    /// (`fighter_env.MUSCLE_TIME_DEFAULT`): the lead hip asked at once for 0.6 rad
    /// more than its stance, its aim goes `1 - exp(-step / 0.02)` of the way in the
    /// first step, and nearly all of it in six actions.
    #[test]
    fn muscles_follow_the_ai_a_moment_late() {
        const ASKED: f64 = 0.6;
        let lead_hip = Hinge::Hip(Side::Lead);
        let place = (Hinge::ALL.iter().position(|&hinge| hinge == lead_hip)).expect("the hip");
        let mut world = fighters();
        world.bodies[0].ai = None;
        let hip = fighter_of(&world, 0).0.hinge(lead_hip);
        let dt = world.materials.fixed_dt;
        let mut aims = |turn: f64| {
            let mut turns = [0.0; 16];
            turns[place] = turn;
            world.bodies[0].mover.as_mut().expect("its mover").driven = Some(Driven {
                pose: Stance::WholeFeet.pose(),
                turns,
                toes: [0.0; 2],
                trunk: None,
            });
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            world.joint_aim(hip).expect("where a hip is aimed")
        };
        let stood = (0..12).map(|_| aims(0.0)).last().expect("an aim");
        let moved: Vec<f64> = (0..12).map(|_| (aims(ASKED) - stood).abs()).collect();
        let first = ASKED * (1.0 - libm::exp(-dt / 0.02));
        assert!(
            (moved[0] - first).abs() < 0.05 * ASKED,
            "in the first step its aim moved {:.3} rad, not {first:.3}",
            moved[0]
        );
        assert!(moved[11] > 0.95 * ASKED, "in six actions {:.3}", moved[11]);
    }

    /// The floor meets the round front of a boot where the boot is drawn, however
    /// far the foot is tipped: as a fighter's heels rise as high as they go, the
    /// skeleton's toes (`Shape`) stay where the engine's are (`World::toes_front`).
    /// Met under their bone's end alone, a foot tipped past upright stood on its
    /// boot with no grip.
    #[test]
    fn the_floor_meets_the_boots_front_however_the_foot_is_tipped() {
        let mut world = fighters();
        world.bodies[0].ai = None;
        let foot = fighter_of(&world, 0).0.feet[Side::Rear.index()];
        let (mut tipped, mut off) = (0.0f64, 0.0f64);
        let mut stood = None;
        for step in 0..90 {
            let up = (step as f64 / 60.0).min(1.0);
            let mut pose = Stance::WholeFeet.pose();
            for foot in &mut pose.feet {
                foot.pitch += 0.9 * up;
                foot.ball.1 = 0.0;
                *foot = profile::on_its_ball(*foot);
            }
            pose.hips.1 += 0.066 * libm::sin(0.9 * up);
            world.bodies[0].mover.as_mut().expect("its mover").driven = Some(Driven {
                pose,
                turns: [0.0; 16],
                toes: [0.0; 2],
                trunk: None,
            });
            world.step(
                world.materials.fixed_dt,
                &InputState::default(),
                SCENARIO_WIDTH,
            );
            let one = world.one_skeleton.as_ref().expect("its skeletons");
            let (on, fighter) = (&one.fighters[0], &one.solved.fighters[0]);
            let toes = |&&(_, hold, end): &&(usize, usize, usize)| {
                end == 2 && world.foot_holds[hold].bone == foot
            };
            let &(shape, ..) = on.soles.iter().find(toes).expect("its toes");
            let shape = &fighter.model.shapes[shape];
            let at = fighter.place_on(shape.link, shape.ends[0]);
            let drawn = world.toes_front(foot);
            let metres = world.metres();
            let drawn = [drawn.x * metres, (world.floor_y - drawn.y) * metres];
            off = off.max(1000.0 * libm::hypot(at[0] - drawn[0], at[1] - drawn[1]));
            let bone = world.bones[foot];
            let lies = libm::atan2(bone.b.y - bone.a.y, bone.b.x - bone.a.x);
            tipped = tipped.max(lies - *stood.get_or_insert(lies));
        }
        let tipped = tipped.to_degrees();
        assert!(tipped > 30.0, "the foot tipped only {tipped:.0} degrees");
        assert!(
            off < 2.0,
            "the skeleton's toes lie {off:.1} mm off the boot's front"
        );
    }

    /// Prints how far the two joints of the neck give, in millimetres, the
    /// neck's on the chest and the head's on the neck, in random fights: the
    /// most in the quarter second after each punch on the head of a fighter that
    /// stands through it, the most of each second otherwise standing, and the
    /// most of each time it is down; the fights it gave the furthest along itself
    /// in, with the step; and how much the head shakes on a fighter that stands
    /// and was not struck, as the middle size of its speed's change from one step
    /// to the next (`cargo test --release --lib print_neck_give -- --ignored
    /// --nocapture`; `RP_FIGHTS`, `RP_FIRST`, `RP_SECONDS` and `RP_SET` as
    /// `print_torn_places` takes them).
    #[test]
    #[ignore]
    fn print_neck_give() {
        use crate::simulation::on_all_cores::in_order;
        let number = |name: &str| -> Option<f64> { std::env::var(name).ok()?.parse().ok() };
        let fights = number("RP_FIGHTS").map_or(16, |fights| fights as usize);
        let first = number("RP_FIRST").map_or(1, |first| first as u64);
        let seconds = number("RP_SECONDS").unwrap_or(20.0);
        const WHEN: [&str; 3] = ["struck on the head", "standing otherwise", "down"];
        let mut all: [Vec<[f64; 4]>; 3] = Default::default();
        let mut furthest: Vec<(f64, usize, u64)> = Vec::new();
        let mut shakes = (0.0f64, 0usize);
        let settings = crate::simulation::ai_fighters::tests::ai_settings();
        in_order(
            fights,
            |index| neck_gives_in(&settings, first + index as u64, seconds),
            |index, (found, (most, step), (shake, steps))| {
                furthest.push((most, step, first + index as u64));
                shakes = (shakes.0 + shake, shakes.1 + steps);
                for (sum, more) in all.iter_mut().zip(found) {
                    sum.extend(more);
                }
            },
        );
        println!("how far the neck's joints give, mm, over {fights} fights of {seconds:.0} s:");
        for (when, found) in WHEN.iter().zip(&all) {
            for (joint, name) in ["neck, along", "head, along", "neck, across", "head, across"]
                .iter()
                .enumerate()
            {
                let mut most: Vec<f64> = found.iter().map(|give| give[joint]).collect();
                most.sort_by(f64::total_cmp);
                let at = |share: f64| {
                    let place = (share * most.len().saturating_sub(1) as f64) as usize;
                    most.get(place).copied().unwrap_or(0.0)
                };
                println!(
                    "  {when:<20} {name:<18} {:>5} times: half of them over {:.1}, a tenth over {:.1}, a hundredth over {:.1}, most {:.1}",
                    most.len(),
                    at(0.5),
                    at(0.9),
                    at(0.99),
                    at(1.0)
                );
            }
        }
        furthest.sort_by(|p, q| q.0.total_cmp(&p.0));
        let worst: Vec<String> = (furthest.iter().take(8))
            .map(|(most, step, seed)| format!("fight {seed}, step {step}: {most:.0}"))
            .collect();
        println!("  the furthest along the neck: {}", worst.join("; "));
        println!(
            "  the head standing, not struck: its speed changes by {:.3} m/s a step, over {} steps",
            (shakes.0 / shakes.1.max(1) as f64).sqrt(),
            shakes.1
        );
    }

    /// The most the neck's joints gave at each of `print_neck_give`'s times in
    /// fight `seed`, on fighters with `settings`; the most either gave along the
    /// neck, and the step; and the squares of how far the speed of a head that
    /// stood and was not struck changed at each step, summed, and those steps.
    fn neck_gives_in(
        settings: &[(String, String)],
        seed: u64,
        seconds: f64,
    ) -> ([Vec<[f64; 4]>; 3], (f64, usize), (f64, usize)) {
        let mut world = crate::simulation::many_falls::fighters_on(settings, SIDE_FIGHTER_SPACING);
        let mut furthest = (0.0f64, 0);
        let mut shakes = (0.0f64, 0);
        let mut heads = [[Vec2::default(); 2]; 2];
        let dt = world.materials.fixed_dt;
        let window = (0.25 / dt) as usize;
        let mut moves = crate::simulation::side_fights::RandomMoves::new(seed);
        let mut found: [Vec<[f64; 4]>; 3] = Default::default();
        // Of each fighter: when it was struck last, when its present time began
        // and which it is, and the most its joints gave in it.
        let mut struck = [None; 2];
        let mut now = [(1usize, 0usize, [0.0f64; 4]); 2];
        for step in 1..=(seconds / dt) as usize {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            for punch in world.landed_punches() {
                if format!("{:?}", punch.struck) == "Head" {
                    struck[punch.on] = Some(step);
                }
            }
            let one = world.one_skeleton.as_ref().expect("fighters on skeletons");
            for (on, fighter) in one.fighters.iter().zip(&one.solved.fighters) {
                let gives = ["neck_pin0", "head_pin1", "neck_pin1", "head_pin0"].map(|name| {
                    let joints = fighter.model.joints.iter().enumerate();
                    joints
                        .filter(|(_, joint)| joint.name.starts_with(name))
                        .map(|(j, _)| fighter.at[j] * fighter.at[j])
                        .sum::<f64>()
                        .sqrt()
                        * 1000.0
                });
                let body = on.body;
                let when = if world.fighter_fallen(body) {
                    2
                } else if struck[body].is_some_and(|at| step - at < window) {
                    0
                } else {
                    1
                };
                let (last, since, most) = &mut now[body];
                let over = *last != when
                    || (when == 1 && step - *since >= (1.0 / dt) as usize)
                    || (when == 0 && struck[body] == Some(step));
                if over {
                    found[*last].push(*most);
                    (*last, *since, *most) = (when, step, [0.0; 4]);
                }
                for (most, give) in most.iter_mut().zip(gives) {
                    *most = most.max(give);
                }
                // Where the middle of its head was these two steps.
                let (rig, _) = fighter_of(&world, body);
                let skull = world.bones[rig.skull];
                let head = midpoint(skull.a, skull.b);
                let [before, then] = heads[body];
                heads[body] = [then, head];
                if when == 1 && step > 2 {
                    let change = subtract(subtract(head, then), subtract(then, before));
                    let speed = hypot(change.x, change.y) * world.metres() / dt;
                    shakes = (shakes.0 + speed * speed, shakes.1 + 1);
                }
                let along = gives[0].max(gives[1]);
                if along > furthest.0 {
                    furthest = (along, step);
                }
            }
        }
        for (last, _, most) in now {
            found[last].push(most);
        }
        (found, furthest, shakes)
    }

    /// A neck pushed along itself, as a fighter's is that lands on the top of his
    /// head, stops where a real one breaks (`Materials::neck_pin_room_mm`): in the
    /// random fights whose falls pushed it the furthest, with nothing torn off it.
    /// With the 5 cm each of its joints had, the neck went in past the foot of the
    /// skull, and what flesh lay between was thrown out and torn.
    ///
    /// Which fights those are hangs on the body: after a change to it,
    /// `print_neck_give` finds them anew (`RP_SET=neck_pin_room_mm=0`, 900 fights of
    /// 5 s in two minutes on GitHub's computers).
    #[test]
    fn a_neck_pushed_along_itself_stops_as_a_real_one_does() {
        const FIGHTS: [(u64, f64); 3] = [(895, 3.6), (793, 3.6), (779, 4.3)];
        let furthest = |changed: &[(String, String)]| -> f64 {
            let gives = crate::simulation::on_all_cores::all_in_order(FIGHTS.len(), |index| {
                let (seed, seconds) = FIGHTS[index];
                neck_gives_in(changed, seed, seconds).1 .0
            });
            gives.into_iter().fold(0.0, f64::max)
        };
        let most = furthest(&[]);
        assert!(most < 25.0, "it gave {most:.0} mm");
        let without = furthest(&[("neck_pin_room_mm".into(), "0".into())]);
        assert!(without > 40.0, "without its stop, {without:.0} mm");
    }

    /// How a fighter stands, in a line: its hips' height and place and its
    /// chest's lean, its fastest flesh, and how far its bones' flesh lies from
    /// its place on them, the farthest.
    fn told(world: &World, body: usize, start: f64) -> String {
        let (rig, frame) = fighter_of(world, body);
        let metres = world.metres();
        let hips = world.bones[rig.pelvis].b;
        let chest = world.bones[rig.thoracic];
        let lean = libm::atan2(
            (chest.b.x - chest.a.x) * frame.facing,
            chest.a.y - chest.b.y,
        );
        let dt = world.materials.fixed_dt;
        let mine = world
            .points
            .iter()
            .filter(|point| usize::from(point.body) == body);
        let fastest = mine
            .map(|point| distance(point.position, point.previous) * metres / dt)
            .fold(0.0, f64::max);
        format!(
            "hips {:.3} m up, {:+.3} on; chest leans {:+.0} deg; flesh {fastest:5.2} m/s",
            (world.floor_y - hips.y) * metres,
            (hips.x - start) * frame.facing * metres,
            lean.to_degrees(),
        )
    }

    /// `cargo test --profile quick --lib print_joint_loads -- --ignored --nocapture`:
    /// what blows put through each joint (`JointLoad`), the hardest, in every tuned
    /// play of the sandbox and in random fights (`RP_FIGHTS`, 0, from `RP_FIRST`, 1),
    /// with the play it was in. For setting what a joint bears (`JOINT_HOLDS`).
    #[test]
    #[ignore = "prints what the joints bear; run with --ignored --nocapture"]
    fn print_joint_loads() {
        let number = |name: &str, otherwise: usize| -> usize {
            std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
        };
        type Most = std::collections::BTreeMap<String, [(f64, String); 2]>;
        let read = |world: &World, most: &mut Most, when: &dyn Fn() -> String| {
            let one = world.one_skeleton.as_ref().expect("its skeletons");
            for bone in one.fighters.iter().flat_map(|on| &on.bones) {
                let Some(joint) = bone.joint.filter(|&joint| {
                    let joint = &world.bone_joints[joint];
                    !joint.fracture_link && world.vertebra_name(joint.b).is_none()
                }) else {
                    continue;
                };
                let of = &world.bone_joints[joint];
                let name = format!(
                    "{}-{}",
                    world.bones[of.a].part.name(),
                    world.bones[of.b].part.name()
                );
                let kept = most.entry(name).or_insert_with(Default::default);
                for (kept, bears) in kept.iter_mut().zip([
                    bone.bears.parts,
                    bone.bears.bends[0].max(bone.bears.bends[1]),
                ]) {
                    if bears > kept.0 {
                        *kept = (bears, when());
                    }
                }
            }
        };
        let (fights, first) = (number("RP_FIGHTS", 0), number("RP_FIRST", 1));
        let plays: Vec<crate::scenarios::Scenario> = crate::scenarios::scenarios();
        let told = crate::simulation::on_all_cores::all_in_order(fights + plays.len(), |at| {
            let mut most = Most::new();
            if at < fights {
                let seed = first + at;
                let mut world = fighters();
                let mut moves = side_fights::RandomMoves::new(seed as u64);
                let dt = world.materials.fixed_dt;
                for step in 0..1200 {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        input.moves[body] = made.map(|made| (body, made));
                    }
                    world.step(dt, &input, SCENARIO_WIDTH);
                    read(&world, &mut most, &|| format!("fight {seed}, step {step}"));
                }
            } else {
                let play = &plays[at - fights];
                let mut world = create_lone_boxer(play.materials());
                let dt = world.materials.fixed_dt;
                for frame in 0..play.frames() {
                    let input = play.input(frame, dt, crate::world_frame());
                    world.step(dt, &input, SCENARIO_WIDTH);
                    read(&world, &mut most, &|| {
                        format!("{}, step {frame}", play.name)
                    });
                }
            }
            most
        });
        for (what, told) in [("fights", &told[..fights]), ("the plays", &told[fights..])] {
            println!("{what}: the hardest load on each joint of each, the hardest five, and the middle one's");
            let mut all = std::collections::BTreeMap::<String, [Vec<(f64, String)>; 2]>::new();
            for (joint, loads) in told.iter().flatten() {
                let kept = all.entry(joint.clone()).or_default();
                for (kept, load) in kept.iter_mut().zip(loads) {
                    kept.push(load.clone());
                }
            }
            for (joint, loads) in all {
                for (mut loads, unit) in loads.into_iter().zip(["N", "N m"]) {
                    loads.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let middle = loads[loads.len() / 2].0;
                    let hardest: Vec<String> = (loads.iter().take(5))
                        .map(|(load, when)| format!("{load:.0} ({when})"))
                        .collect();
                    println!(
                        "  {joint:<26} {unit:<3} {}; middle {middle:.0}",
                        hardest.join("  ")
                    );
                }
            }
        }
    }

    /// Each bone the skeleton moves as the engine's piece of it, the bone with
    /// its flesh, against the skeleton's link: its kilograms, how far apart
    /// their middles lie, in millimetres, and how hard each is to turn about
    /// its own, in kg cm2; read as the fighters stand in their first step.
    fn weighed(world: &mut World) -> Vec<(String, [f64; 2], f64, [f64; 2])> {
        world.measure_bone_pieces();
        let metres = world.metres();
        let one = world.one_skeleton.as_ref().expect("its skeletons");
        let (on, fighter) = (&one.fighters[0], &one.solved.fighters[0]);
        let model = &fighter.model;
        (on.bones.iter())
            .filter(|on| one.of_bone[on.bone].is_some())
            .map(|on| {
                let piece = world.bone_pieces[on.bone].as_ref().expect("its piece");
                let link = &model.links[on.link];
                let middle = fighter.place_on(on.link, link.centre);
                let apart = libm::hypot(
                    piece.centre.x * metres - middle[0],
                    (world.floor_y - piece.centre.y) * metres - middle[1],
                );
                let kg = soft::KG_PER_MASS;
                // A foot's toes are a link of their own here, and one piece
                // with it in the engine.
                let toes: f64 = (one.fighters[0].bones.iter())
                    .filter(|toes| {
                        toes.bone != on.bone
                            && one.of_bone[toes.bone].is_none()
                            && world.carrier(toes.bone) == on.bone
                    })
                    .map(|toes| model.links[toes.link].mass)
                    .sum();
                (
                    crate::inspect::bone_name(world, on.bone),
                    [piece.mass * kg, link.mass + toes],
                    1000.0 * apart,
                    [
                        piece.inertia * kg * metres * metres * 1e4,
                        link.turning * 1e4,
                    ],
                )
            })
            .collect()
    }

    /// `cargo test --release --lib print_pieces_against_links -- --ignored
    /// --nocapture`: what each bone with its flesh weighs in the engine and in
    /// the skeleton (`weighed`).
    #[test]
    #[ignore = "prints what the skeleton weighs against the engine; run with --ignored --nocapture"]
    fn print_pieces_against_links() {
        println!("bone: kg in the engine and in the skeleton, mm between their middles, kg cm2 to turn in each");
        for (name, [mass, link_mass], apart, [turning, link_turning]) in weighed(&mut fighters()) {
            println!(
                "  {name:<34} {mass:6.3} {link_mass:6.3} ({:+5.1}%)  {apart:5.1} mm  {turning:7.1} {link_turning:7.1} ({:+5.1}%)",
                100.0 * (link_mass / mass - 1.0),
                100.0 * (link_turning / turning - 1.0),
            );
        }
    }

    /// The skeleton moves bones that weigh what the engine's do with their
    /// flesh, and are as hard to turn: a head measured before the boxers had
    /// faces was 7% easier to turn, a neck 12%, and punches turned heads
    /// farther (2026-12-25). After a change to the body that fails this,
    /// `tools/motion/mujoco/refresh_skeleton.ps1` measures it anew.
    #[test]
    fn the_skeleton_weighs_what_the_engine_moves() {
        assert_weighs_alike(&mut fighters());
    }

    /// Asks that every link of the left fighter's skeleton weighs what the engine moves
    /// as its bone (`weighed`).
    fn assert_weighs_alike(world: &mut World) {
        for (name, [mass, link_mass], _, [turning, link_turning]) in weighed(world) {
            let (heavier, harder) = (link_mass / mass - 1.0, link_turning / turning - 1.0);
            assert!(
                heavier.abs() < 0.005 && harder.abs() < 0.03,
                "{name}: {:+.1}% as heavy, {:+.1}% as hard to turn",
                100.0 * heavier,
                100.0 * harder
            );
        }
    }

    /// So do the two halves of a broken shin, each with its flesh. Weighed by the
    /// break as bare bone and by the knee with its flesh, the piece between them was
    /// driven ever faster, and the leg burst (2026-12-25).
    #[test]
    fn the_halves_of_a_broken_shin_weigh_what_the_engine_moves() {
        let mut world = fighters();
        let shin = fighter_of(&world, 0).0.shins[Side::Rear.index()];
        let strong = world.bones[shin].fracture_impulse;
        world.fracture_bone(shin, 0.3, Vec2 { x: 1.0, y: 0.0 }, strong * 1.1);
        assert!(world.bone_joints.iter().any(|joint| joint.fracture_link));
        assert_weighs_alike(&mut world);
        let halves = (0..world.bones.len())
            .filter(|&bone| (world.bones[bone].body, world.bones[bone].part) == (0, BonePart::Shin))
            .filter(|&bone| world.bones[bone].fractured);
        for half in halves {
            let (own, piece) = (world.bones[half].mass, world.bone_pieces[half].as_ref());
            let mass = piece.expect("its piece").mass;
            assert!(mass > 2.0 * own, "{mass:.1} with its flesh, {own:.1} alone");
        }
    }

    /// The farthest a bone of its feet shows out of a fighter's skin, in pixels,
    /// on the frames after it comes down on the floor at `speed` m/s.
    fn shown_as_it_lands(speed: f64) -> f64 {
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        for _ in 0..30 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        let one = world.one_skeleton.as_mut().expect("its skeletons");
        // The hips' own slide up and down.
        one.solved.fighters[0].speed[1] = -speed;
        let feet = fighter_of(&world, 0).0.feet;
        let mut most = 0.0f64;
        for _ in 0..12 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            for found in crate::inspect::bare_bones(&world) {
                if feet.contains(&world.carrier(found.bone)) {
                    most = most.max(found.out);
                }
            }
        }
        most
    }

    /// A fighter's neck is as long as it was drawn with the head on it: over the first
    /// second of a fight, in which it stands in its stance, neither of its joints gives by
    /// more than 3 mm. With their springs at rest where the neck was drawn, the head sank
    /// 9 mm and to the stops within four steps (`World::bear_the_heads`).
    #[test]
    fn a_neck_is_as_long_as_it_was_drawn_with_the_head_on_it() {
        let most_given = |mut world: World| {
            let dt = world.materials.fixed_dt;
            let mut most = 0.0f64;
            for _ in 0..60 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                let one = world.one_skeleton.as_ref().expect("its skeletons");
                for fighter in &one.solved.fighters {
                    let joints = fighter.model.joints.iter().zip(&fighter.at);
                    most = joints
                        .filter(|(joint, _)| THE_NECK_GIVES.contains(&&*joint.name))
                        .fold(most, |most, (_, at)| most.max(1000.0 * at.abs()));
                }
            }
            most
        };
        let borne = most_given(fighters());
        assert!(borne < 3.0, "it gave {borne:.1} mm");
        let mut world = fighters();
        for fighter in &mut world.one_skeleton.as_mut().expect("both").solved.fighters {
            for joint in &mut Arc::make_mut(&mut fighter.model).joints {
                if THE_NECK_GIVES.contains(&&*joint.name) {
                    joint.rest = joint.built;
                }
            }
        }
        let sank = most_given(world);
        assert!(sank > 8.0, "with its springs at rest it gave {sank:.1} mm");
    }

    /// A foot that comes down hard keeps its bone in its sole: at 3 and 3.5 m/s no
    /// bone shows, where on a floor as soft as the practice's was until 2026-12-26
    /// (`build_model.FLOOR_SECONDS`) 2.0 and 2.9 pixels of it did (3 is what the
    /// fights' check counts).
    #[test]
    fn a_stamping_foot_keeps_its_bone_in_its_sole() {
        for speed in [3.0, 3.5] {
            let shown = shown_as_it_lands(speed);
            assert!(
                shown < 1.0,
                "coming down at {speed} m/s, its bone showed {shown:.1} px"
            );
        }
    }

    /// `cargo test --release --lib print_sinks_in_the_floor -- --ignored
    /// --nocapture`: how deep the skeleton's shapes sink into the floor in
    /// random fights (`RP_FIGHTS`, 16, from `RP_FIRST`, 1), in millimetres: the
    /// steps each part spent deeper than 4, 7 and 10, and its deepest. The flesh
    /// stops at the floor, so a foot's bone that sinks 9 shows under its sole.
    #[test]
    #[ignore = "prints how deep the bones sink into the floor; run with --ignored --nocapture"]
    fn print_sinks_in_the_floor() {
        let number = |name: &str, otherwise: usize| -> usize {
            std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
        };
        let (fights, first) = (number("RP_FIGHTS", 16), number("RP_FIRST", 1));
        let settings = crate::simulation::ai_fighters::tests::ai_settings();
        let played = crate::simulation::on_all_cores::all_in_order(fights, |index| {
            let mut world =
                create_side_fighters_with(Materials::default(), SIDE_FIGHTER_SPACING, &settings);
            let mut moves = side_fights::RandomMoves::new((first + index) as u64);
            let dt = world.materials.fixed_dt;
            let mut parts = std::collections::BTreeMap::<String, ([u32; 3], f64)>::new();
            let mut down = 0u32;
            for _ in 0..1200 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                down += (0..2).filter(|&body| world.fighter_fallen(body)).count() as u32;
                let one = world.one_skeleton.as_ref().expect("its skeletons");
                for contact in &one.solved.contacts {
                    let (None, (f, shape)) = (contact.from, contact.on) else {
                        continue;
                    };
                    let deep = -1000.0 * contact.apart;
                    let part = parts
                        .entry(one.solved.fighters[f].model.shapes[shape].name.clone())
                        .or_default();
                    for (count, least) in part.0.iter_mut().zip([4.0, 7.0, 10.0]) {
                        *count += u32::from(deep > least);
                    }
                    part.1 = part.1.max(deep);
                }
            }
            (parts, down)
        });
        let mut all = std::collections::BTreeMap::<String, ([u32; 3], f64)>::new();
        for (parts, _) in &played {
            for (name, (counts, most)) in parts {
                let sum = all.entry(name.clone()).or_default();
                for (sum, count) in sum.0.iter_mut().zip(counts) {
                    *sum += count;
                }
                sum.1 = sum.1.max(*most);
            }
        }
        let down: u32 = played.iter().map(|(_, down)| down).sum();
        println!("{fights} fights; a fighter down on {down} steps; steps deeper than 4, 7 and 10 mm, and the deepest:");
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        for (name, ([a, b, c], most)) in all.iter().filter(|(_, (_, most))| *most > 4.0) {
            println!("  {name:<12} {a:5} {b:5} {c:5}   {most:5.1} mm");
        }
    }

    /// `cargo test --release --lib print_bones_near_breaking -- --ignored
    /// --nocapture`: how near random fights (`RP_FIGHTS`, 32, from `RP_FIRST`, 1;
    /// `RP_SET` for settings) come to breaking a bone: for each kind of bone the
    /// hardest load it bore, as a share of the one that breaks it.
    #[test]
    #[ignore = "prints how near fights come to breaking a bone; run with --ignored --nocapture"]
    fn print_bones_near_breaking() {
        let number = |name: &str, otherwise: usize| -> usize {
            std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
        };
        let (fights, first) = (number("RP_FIGHTS", 32), number("RP_FIRST", 1));
        let settings = crate::simulation::ai_fighters::tests::ai_settings();
        let played = crate::simulation::on_all_cores::all_in_order(fights, |index| {
            let mut world =
                create_side_fighters_with(Materials::default(), SIDE_FIGHTER_SPACING, &settings);
            let mut moves = side_fights::RandomMoves::new((first + index) as u64);
            let dt = world.materials.fixed_dt;
            let mut most = std::collections::BTreeMap::<String, (f64, usize)>::new();
            let mut broken = 0;
            for step in 0..1200 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                for bone in &world.bones {
                    let share = bone.break_load / bone.fracture_impulse.max(EPSILON);
                    let kept = most.entry(format!("{:?}", bone.part)).or_default();
                    if share > kept.0 {
                        *kept = (share, step);
                    }
                }
                broken = world.bones.iter().filter(|bone| bone.fractured).count();
            }
            (most, broken)
        });
        let mut all = std::collections::BTreeMap::<String, Vec<(f64, usize, usize)>>::new();
        for (index, (most, broken)) in played.iter().enumerate() {
            if *broken > 0 {
                println!("fight {}: {broken} pieces of broken bone", first + index);
            }
            for (part, &(share, step)) in most {
                let shares = all.entry(part.clone()).or_default();
                shares.push((share, first + index, step));
            }
        }
        println!("{fights} fights: the hardest load on each kind of bone as a share of what breaks it, the hardest three (fight, step), and the middle fight's");
        for (part, mut shares) in all {
            shares.sort_by(|a, b| b.0.total_cmp(&a.0));
            let hardest: Vec<String> = (shares.iter().take(3))
                .map(|(share, fight, step)| format!("{share:.2} ({fight}, {step})"))
                .collect();
            let middle = shares[shares.len() / 2].0;
            println!("  {part:<12} {}   middle {middle:.2}", hardest.join("  "));
        }
    }

    /// `cargo test --release --lib print_breaks_in_fights -- --ignored --nocapture`:
    /// what becomes of a fight as one of its bones breaks (`RP_SIDES`, the settings
    /// side by side, `;` between them; the game's alone if not): each kind of bone
    /// broken in the left fighter a second and a half in, and for three seconds
    /// after it the fastest flesh, how far flesh strays off its bones and stretches,
    /// the steps bone shows through whole skin, and how the fighter ends.
    #[test]
    #[ignore = "prints what becomes of a fight as a bone breaks; run with --ignored --nocapture"]
    fn print_breaks_in_fights() {
        type Pick = fn(&super::super::fighter::Rig) -> usize;
        let bones: [(&str, Pick); 11] = [
            ("no bone", |_| usize::MAX),
            ("forearm", |rig| rig.forearms[0]),
            ("rear upper arm", |rig| rig.upper_arms[1]),
            ("thigh", |rig| rig.thighs[0]),
            ("rear shin", |rig| rig.shins[1]),
            ("hand", |rig| rig.hands[0]),
            ("foot", |rig| rig.feet[0]),
            ("chest", |rig| rig.thoracic),
            ("neck", |rig| rig.cervical),
            ("fifth rib", |rig| rig.rib_cage.ribs[4]),
            ("tenth rib", |rig| rig.rib_cage.ribs[9]),
        ];
        let sides = std::env::var("RP_SIDES").unwrap_or_default();
        let sides: Vec<Vec<(String, String)>> = (sides.split(';'))
            .map(|side| crate::parse_settings(&[side.to_string()]).expect("RP_SIDES's settings"))
            .collect();
        let told = crate::simulation::on_all_cores::all_in_order(bones.len() * sides.len(), |at| {
            let ((name, pick), side) = (bones[at / sides.len()], &sides[at % sides.len()]);
            let mut settings = built_in_body();
            settings.extend(side.iter().cloned());
            let mut world = create_side_fighters_with(Materials::default(), 0.6, &settings);
            let dt = world.materials.fixed_dt;
            let metres = world.metres();
            let mut moves = side_fights::RandomMoves::new(3);
            let (mut fastest, mut shown, mut off, mut stretched) = (0.0f64, 0, 0.0f64, 0.0f64);
            let mut not_a_number = None;
            for step in 0..270 {
                if step == 90 {
                    let bone = pick(&fighter_of(&world, 0).0);
                    if let Some(broken) = world.bones.get(bone).copied() {
                        let hard = broken.fracture_impulse * 1.2;
                        world.bones[bone].break_load = hard;
                        world.fracture_bone(bone, 0.5, Vec2 { x: -1.0, y: 0.0 }, hard);
                    }
                }
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                if step < 90 {
                    continue;
                }
                let finite = world
                    .points
                    .iter()
                    .all(|point| point.position.y.is_finite());
                if !finite {
                    not_a_number = Some(step);
                    break;
                }
                for point in world.points.iter().filter(|point| point.body == 0) {
                    fastest = fastest.max(distance(point.position, point.previous) * metres / dt);
                }
                let strays = crate::inspect::strays(&world);
                off = off.max(strays[0].off);
                stretched = stretched.max(strays[0].stretched);
                shown += u32::from(
                    crate::inspect::bare_bones(&world)
                        .iter()
                        .any(|found| world.bones[found.bone].body == 0 && found.out >= 3.0),
                );
            }
            let ends = if let Some(step) = not_a_number {
                format!("NOT A NUMBER on step {step}")
            } else if world.fighter_fallen(0) {
                "down".into()
            } else {
                "on its feet".into()
            };
            let side: Vec<String> = side
                .iter()
                .map(|(name, value)| format!("{name}={value}"))
                .collect();
            format!("  {name:<15} {:<22} flesh {fastest:5.1} m/s, off its bones {off:5.1} px, stretched {stretched:5.1} px; bone shown on {shown} steps; {ends}", side.join(","))
        });
        for line in told {
            println!("{line}");
        }
    }

    /// `cargo test --release --lib print_rocked_standing -- --ignored --nocapture`:
    /// how often a fighter standing in its guard goes down once rocked, by how near
    /// the blow came to a knockout (0.7 to 0.9 of it: most dazes come at 0.7 to
    /// 0.85), on several settings side by side (`RP_SIDES`, `;` between them; the
    /// game's alone if not), each from `RP_TRIES` (16) moments: down within three
    /// seconds, and how far its hips sank at the most on average.
    #[test]
    #[ignore = "prints how rocked fighters stand; run with --ignored --nocapture"]
    fn print_rocked_standing() {
        let tries: usize =
            std::env::var("RP_TRIES").map_or(16, |tries| tries.parse().expect("a number"));
        let sides = std::env::var("RP_SIDES").unwrap_or_default();
        const DEPTHS: [f64; 5] = [0.7, 0.75, 0.8, 0.85, 0.9];
        for side in sides.split(';') {
            let changed = crate::parse_settings(&[side.to_string()]).expect("RP_SIDES's settings");
            let stood = super::super::many_falls::fighters_on(&changed, 1.0);
            let told = crate::simulation::on_all_cores::all_in_order(DEPTHS.len() * tries, |at| {
                let (depth, wait) = (DEPTHS[at / tries], 80 + 3 * (at % tries));
                let mut world = stood.clone();
                let dt = world.materials.fixed_dt;
                let cm = world.mm_per_px() * 0.1;
                let limit = world.materials.knockout_turn;
                let hips = |world: &World| {
                    let rig = world.bodies[0].fighter.as_ref().expect("a fighter");
                    (world.floor_y - world.bones[rig.pelvis].b.y) * cm
                };
                for _ in 0..wait {
                    world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                }
                let from = hips(&world);
                world.rock(0, depth * limit);
                let (mut fell, mut sank) = (false, 0.0f64);
                for _ in 0..180 {
                    world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                    fell |= world.fighter_fallen(0);
                    sank = sank.max(from - hips(&world));
                }
                (fell, sank)
            });
            let lines: Vec<String> = (told.chunks(tries).zip(DEPTHS))
                .map(|(chunk, depth)| {
                    let fell = chunk.iter().filter(|(fell, _)| *fell).count();
                    let sank: f64 = chunk.iter().map(|(_, sank)| sank).sum::<f64>() / tries as f64;
                    format!("{depth}: {fell}/{tries} down, hips {sank:.0} cm")
                })
                .collect();
            println!("{side}: {}", lines.join("; "));
        }
    }

    /// Each of the left fighter's joints on its skeleton: how far it is turned,
    /// in degrees, and what its muscles pull with, in newton metres up its turn.
    fn pulls(world: &World) -> String {
        let one = world.one_skeleton.as_ref().expect("its skeletons");
        let (on, fighter) = (&one.fighters[0], &one.solved.fighters[0]);
        let joints = HINGES.iter().zip(&on.hinges).map(|(name, hinge)| {
            let [turn, _] = fighter.turned_by(hinge.pulls);
            let given = match hinge.pulls {
                Pulls::Joint(j) => fighter.muscles[j] + fighter.answered[j][0],
                Pulls::LongMuscle(_) => fighter.pulls[hinge.servo] + fighter.pulls[hinge.pace],
            };
            format!("{name} {:+.2} {given:+.2}", turn.to_degrees())
        });
        joints.collect::<Vec<_>>().join(", ")
    }

    /// `cargo test --release --lib print_standing_on_skeletons -- --ignored
    /// --nocapture`: two fighters told nothing for four seconds; and how the left
    /// one's joints stand and pull, to set beside the practice's copy told
    /// nothing (`stance_pulls.py`).
    #[test]
    #[ignore = "prints how the fighters stand; run with --ignored --nocapture"]
    fn print_standing_on_skeletons() {
        let mut world = fighters();
        let starts = [0, 1].map(|body| world.bones[fighter_of(&world, body).0.pelvis].b.x);
        let dt = world.materials.fixed_dt;
        for step in 0..240 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            if step < 3 || step % 20 == 19 {
                let lines = [0, 1].map(|body| told(&world, body, starts[body]));
                println!("{:4}: {} | {}", step + 1, lines[0], lines[1]);
                if step < 60 {
                    println!("      {}", pulls(&world));
                }
            }
        }
    }
}
