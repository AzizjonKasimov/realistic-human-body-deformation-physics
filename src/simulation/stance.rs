//! How a body stands on its skeleton: its tissue keeps its place on the bones
//! it lies over, the muscles across each joint hold it at the angle they are
//! aimed at, as stiffly and as strongly as a person's do, and the feet stand
//! on the floor by its friction.
//!
//! The joints' muscles are rebuilt from Box2D's motor joint (Erin Catto, MIT:
//! `src/motor_joint.c`): a soft spring toward a relative angle whose torque is
//! capped, warm started from the impulse it carried. Its stiffness and damping
//! are given in physical units, as Jolt's spring parts take them (Jorrit
//! Rouwe, MIT: `SpringPart.h`), so a joint is as stiff as the measured one
//! however light its bones are against the flesh they carry. Each joint's
//! stiffness, damping, and strength come from measurements of people
//! (`fighter.rs`, `docs/INJURY_REFERENCE.md`).

use super::mover::round_to_range;
use super::soft::{JointTurn, Softness, KG_PER_MASS};
use super::*;

/// Where a point of tissue keeps its place on the skeleton: on the bones of
/// its part of the body nearest it as the body was built, at most two, each
/// counting by its weight, at the place on each where the point lay then, in
/// that bone's own frame, so the place moves and turns with the bones. Across
/// a joint the bones each side of it share the flesh there, so it bends
/// smoothly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostureBinding {
    pub bones: [usize; 2],
    pub weights: [f64; 2],
    /// Where the point sits on each bone: `tau` of the way from its `a` end
    /// to its `b` end, and `sigma` of its length across it, a quarter turn
    /// counterclockwise, as a muscle's tie to its bone sits (`soft.rs`).
    pub tau: [f64; 2],
    pub sigma: [f64; 2],
}

impl Default for PostureBinding {
    fn default() -> Self {
        Self {
            bones: [MISSING_BONE; 2],
            weights: [0.0; 2],
            tau: [0.0; 2],
            sigma: [0.0; 2],
        }
    }
}

/// The muscles across a joint, holding it at the angle it was built at: as
/// stiffly as `stiffness`, in newton metres per radian, damped by `damping`,
/// in newton metre seconds per radian, and with at most `max_torque`, in
/// newton metres, a person's strength there; the limb they move, if any.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointDrive {
    pub stiffness: f64,
    pub damping: f64,
    pub max_torque: f64,
    pub limb: Limb,
    /// How far past the angle it was built at the muscles aim, in radians:
    /// learned as the body settles, so that the weight they carry leaves the
    /// joint at that angle (`learn_the_guards_weight`).
    pub aim: f64,
    /// How much further the muscles aim the joint for now, in radians
    /// (`mover.rs`).
    pub swing: f64,
    /// How fast that aim is turning, in radians a second: a side-view
    /// fighter's moves turn its joints' aims all the time (`mover.rs`), and
    /// the muscles' damping holds the joint to the aim's speed rather than
    /// to rest, so the joint follows the aim instead of trailing it. 0 for a
    /// joint aimed at one angle.
    pub swing_speed: f64,
    /// How long the muscles take to change how hard they pull by their
    /// whole strength, in seconds; 0 for muscles that pull as hard as their
    /// stiffness and damping ask at once. A muscle builds force over tens
    /// of milliseconds, and a blow is over sooner: a neck braced by muscles
    /// that answered within a substep stopped a struck head as no neck can
    /// (`fighter.rs`).
    pub rise: f64,
    /// The muscles turning the joint each way, which tire as they work and
    /// give no more than they have left (`fatigue.rs`): the first turns it
    /// with positive torque in the window's angles, the second with
    /// negative. Muscles with no rates never tire.
    pub muscles: [MuscleGroup; 2],
    /// The most the muscles turning the joint each way give, in newton
    /// metres, in `muscles`' order, where the two ways differ from
    /// `max_torque`: a fighter's ankle with `Materials::ankle_push_strength`
    /// or `ankle_lift_strength` changed. `None` gives `max_torque` each way.
    pub each_way: Option<[f64; 2]>,
    /// The fastest the muscles turn the joint, in radians a second, past
    /// which they give nothing (`Materials::muscle_speed_strength`); 0 for
    /// muscles whose strength does not go with their speed.
    pub fastest: f64,
    /// How far each way's muscles are switched on, as shares of their
    /// strength, in `muscles`' order (`Materials::muscle_activation`): a
    /// fighter's start switched on, so that it is built holding its guard.
    pub activation: [f64; 2],
    /// The impulse the muscles were last asked for, before what they had
    /// switched on held it back (`World::solve_joint_drives`): what switches
    /// them on and off (`World::warm_start_joint_drives`).
    pub wanted: f64,
}

/// How long a muscle takes to switch on toward what is asked of it, and to
/// switch off, in seconds (`Materials::muscle_activation`): Thelen (2003)'s
/// activation and deactivation times, OpenSim's defaults for its muscles.
const MUSCLE_ON_SECONDS: f64 = 0.015;
const MUSCLE_OFF_SECONDS: f64 = 0.05;

/// The most a stretched muscle gives, as a share of its strength held
/// still, and how fast it must be stretched, as a share of its fastest
/// shortening, to give it (`speed_strength`): between MuJoCo's default for
/// its muscles (1.2) and an isolated muscle's (about 1.8), reached as
/// MuJoCo's curve reaches it.
const STRETCHED_MOST: f64 = 1.4;
const STRETCHED_AT: f64 = 0.4;

/// A muscle's strength as a share of what it gives held still, shortening
/// at `v` of its fastest (negative while it is stretched): Hill's hyperbola
/// shortening (Hill 1938, its curvature `fatigue::HILL_CURVATURE`), to
/// nothing at its fastest; rising along MuJoCo's curve to `STRETCHED_MOST`
/// stretched.
pub(super) fn speed_strength(v: f64) -> f64 {
    if v >= 1.0 {
        0.0
    } else if v >= 0.0 {
        (1.0 - v) / (1.0 + v / super::fatigue::HILL_CURVATURE)
    } else {
        let short = (STRETCHED_AT - (-v).min(STRETCHED_AT)) / STRETCHED_AT;
        STRETCHED_MOST - (STRETCHED_MOST - 1.0) * short * short
    }
}

impl JointDrive {
    /// The shares of their strength each way's muscles can give now, in
    /// `muscles`' order: as far as they are switched on (`activation`, with
    /// `switched`), and, with `by_speed`, as their strength goes with how
    /// fast they shorten or stretch at the joint's `speed`, in radians a
    /// second, positive turning it as positive torque does.
    pub fn can_give(&self, speed: f64, switched: bool, by_speed: bool) -> [f64; 2] {
        let mut shares = if switched {
            self.activation
        } else {
            [1.0, 1.0]
        };
        if by_speed && self.fastest > 0.0 {
            shares[0] *= speed_strength(speed / self.fastest);
            shares[1] *= speed_strength(-speed / self.fastest);
        }
        shares
    }

    /// The impulse the muscles give in place of `wanted` in a pass, as strong
    /// each way as `can_give` lets them at the speed the joint turns once
    /// they have given it, not at the speed it turned at before
    /// (`Materials::muscle_speed_implicit`): turning at `speed` (radians a
    /// second, positive as positive torque turns it) with `applied` given
    /// already this substep, each unit more turning its two pieces `1 /
    /// mass` faster against each other; within `least` and `most`, their
    /// whole strength each way over the substep (`bounds`). Found where the
    /// share of their strength that speed leaves them gives the impulse
    /// itself, by halving, as an implicit step finds it. Judged from the
    /// joint's two pieces alone, more impulse turns them faster than the rest
    /// of the body lets them, so each pass moves the impulse only a little
    /// from what was given, and never past where the speed it leaves allows:
    /// it cannot overshoot and swing back pass after pass, as a strength
    /// read at the speed before the pull did; the passes and the substeps,
    /// each warm started from the last (`World::warm_start_joint_drives`),
    /// bring it where the body's speed lets it be.
    pub fn give_at_own_speed(
        &self,
        wanted: f64,
        applied: f64,
        speed: f64,
        mass: f64,
        (least, most): (f64, f64),
        switched: bool,
    ) -> f64 {
        if mass <= 0.0 {
            return wanted.clamp(least, most);
        }
        let shares =
            |impulse: f64| self.can_give(speed + (impulse - applied) / mass, switched, true);
        // How far an impulse is past what the speed it leaves lets each way's
        // muscles give: rising with the impulse, as giving more turns the
        // joint faster that way, which leaves the muscles pulling that way
        // weaker and those pulling the other way stronger.
        let past_forward = |impulse: f64| impulse - most * shares(impulse)[0];
        let past_back = |impulse: f64| impulse - least * shares(impulse)[1];
        let halve = |past: &dyn Fn(f64) -> f64, mut low: f64, mut high: f64| {
            for _ in 0..40 {
                let middle = 0.5 * (low + high);
                if past(middle) > 0.0 {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            0.5 * (low + high)
        };
        if wanted > 0.0 && past_forward(wanted) > 0.0 {
            halve(&past_forward, 0.0, wanted)
        } else if wanted < 0.0 && past_back(wanted) < 0.0 {
            halve(&past_back, wanted, 0.0)
        } else {
            wanted
        }
    }

    /// The least and most a drive may give, from its whole strength each
    /// way, `limit` (`max_torque`'s): each way only as strong as its muscles
    /// are (`each_way`), and only as much as they have left.
    pub fn bounds(&self, limit: f64) -> (f64, f64) {
        let (forward, back) = match self.each_way {
            Some([forward, back]) if self.max_torque > 0.0 => {
                (forward / self.max_torque, back / self.max_torque)
            }
            _ => (1.0, 1.0),
        };
        (
            -limit * back * self.muscles[1].capacity(),
            limit * forward * self.muscles[0].capacity(),
        )
    }
}

/// A limb, on the viewer's left or right, or none for the head and trunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Limb {
    #[default]
    None,
    LeftArm,
    RightArm,
    LeftLeg,
    RightLeg,
}

impl Limb {
    /// Its place among the limbs, or `None` for the head and trunk.
    pub fn index(self) -> Option<usize> {
        match self {
            Limb::None => None,
            Limb::LeftArm => Some(0),
            Limb::RightArm => Some(1),
            Limb::LeftLeg => Some(2),
            Limb::RightLeg => Some(3),
        }
    }

    /// Whether a break of a bone of `part` in this limb leaves it hanging:
    /// with a broken upper arm, forearm or collarbone a person cannot hold
    /// the arm up and holds it against the body (Pecci and Kreher 2008;
    /// AAOS OrthoInfo), and a broken thigh or shin bears no weight. A limb
    /// with a broken hand or foot still holds.
    fn falls_when_broken(self, part: BonePart) -> bool {
        match self {
            Limb::LeftArm | Limb::RightArm => {
                matches!(
                    part,
                    BonePart::UpperArm | BonePart::Forearm | BonePart::Collarbone
                )
            }
            Limb::LeftLeg | Limb::RightLeg => matches!(part, BonePart::Thigh | BonePart::Shin),
            Limb::None => false,
        }
    }
}

/// A foot standing on the floor, held where it stands by the friction under
/// it: it stays there while the leg leans over it, slides once it is pushed
/// sideways harder than friction holds, and comes off the floor as it is
/// lifted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootHold {
    /// The foot's bone, both of whose ends stand on the floor.
    pub bone: usize,
    /// Where each end of the bone stands, its `a` end first.
    pub planted: [Vec2; 2],
    /// The impulse it gave each end last substep, which warm starts the
    /// next.
    pub impulse: [Vec2; 2],
    /// The most the floor let each end be pushed across last substep, as an
    /// impulse: its grip, 0 for an end off the floor. Only the tools that
    /// print it read it (`training.rs`).
    pub grip: [f64; 2],
    /// Whether each end has come up off the floor, so that it stands again
    /// wherever it comes down.
    pub lifted: [bool; 2],
    /// How much higher than its ball the foot's heel rests on the floor,
    /// in pixels: as much as its bone's heel end is built above its ball
    /// (`World::rest_heel`), so that standing flat it bears on both. 0 for a
    /// foot whose heel is borne only once it has sunk as low as its ball.
    pub heel_rest: f64,
    /// The toes of a whole foot (`feet.rs`), which turn about its bone's `b`
    /// end, the ball.
    pub toes: Option<FootToes>,
}

impl FootHold {
    /// The floor lets go of the foot's toes.
    pub(super) fn let_toes_go(&mut self) {
        if let Some(toes) = &mut self.toes {
            toes.let_go();
        }
    }

    /// All the impulse the hold gave the foot last substep: at its heel, at
    /// its ball, and at its toes' tip.
    pub fn given(&self) -> Vec2 {
        let ends = add(self.impulse[0], self.impulse[1]);
        self.toes.map_or(ends, |toes| add(ends, toes.impulse))
    }
}

/// How much a dry floor's friction holds a foot sideways, as a share of the
/// weight on it: OSHA's guideline asks a walking surface for a static
/// coefficient of friction of at least 0.5 against a shoe, which a dry floor
/// gives or betters.
pub(super) const FOOT_FRICTION: f64 = 0.6;

/// The most a sole's pressed flesh holds an end of a foot up with, in the
/// body's weights: more than a fighter's legs ever push it down with.
pub(super) const SOLE_HOLDS: f64 = 4.0;

/// How firmly a planted foot is held, in hertz on the leg's weight, damped
/// critically: as firmly as the hips are held, a foot standing on the floor
/// moves only as far as its friction lets it.
const FOOT_HOLD_HERTZ: f64 = 15.0;

/// The weight of a leg, in kilograms, which a planted foot's hold is set by:
/// about a sixth of the body (de Leva 1996: thigh 14.2%, shin 4.3%, foot
/// 1.4% of a man's mass).
const LEG_MASS_KG: f64 = 0.199 * tissue::BODY_MASS_KG;

/// How far above where it stands a foot may rise, in pixels, and still
/// stand on the floor: past that, it has come off it and nothing holds it
/// until it comes down again.
pub(super) const FOOT_LIFT_MARGIN: f64 = 3.0;

/// How much of a joint's turn off its guard, and of the hips' sinking, the
/// muscles take up on each step of a new body's settling: a twelfth, so the
/// body learns its weight within its second of settling, more slowly than
/// its limbs sway.
const LEARN_WEIGHT_RATE: f64 = 0.08;

/// How a point's place on the skeleton lies when the substep began, how fast
/// it moves, and how hard it is to move against the point.
struct PostureHold {
    target: Vec2,
    velocity: Vec2,
    inverse_mass: f64,
    /// For each bone: its index, its weight, its `tau` and `sigma`, and one
    /// over the mass at each of its ends.
    bones: [(usize, f64, f64, f64, f64); 2],
    /// For each bone that is a vertebra (`spine.rs`), how far the point's
    /// place lies from the middle of the mass it carries: the point pulls on
    /// the vertebra's whole slice of the trunk there.
    levers: [Option<Vec2>; 2],
}

impl PostureHold {
    /// How a point of inverse mass `point_inverse_mass` bound to the skeleton
    /// by `binding` is held this substep.
    fn of(
        point_inverse_mass: f64,
        binding: PostureBinding,
        bones: &[BoneSegment],
        slices: Option<&[Option<sides::BonePiece>]>,
        h: f64,
    ) -> Option<Self> {
        let mut target = Vec2::default();
        let mut velocity = Vec2::default();
        let mut inverse_mass = point_inverse_mass;
        let mut held = [(MISSING_BONE, 0.0, 0.0, 0.0, 0.0); 2];
        let mut levers = [None; 2];
        let mut total = 0.0;
        for slot in 0..2 {
            let index = binding.bones[slot];
            let Some(bone) = bones.get(index) else {
                continue;
            };
            let weight = binding.weights[slot];
            let (tau, sigma) = (binding.tau[slot], binding.sigma[slot]);
            let anchor = |a: Vec2, b: Vec2| {
                add(lerp(a, b, tau), scale(perpendicular(subtract(b, a)), sigma))
            };
            target = add(
                target,
                scale(anchor(bone.previous_a, bone.previous_b), weight),
            );
            let moving = anchor(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            );
            velocity = add(velocity, scale(moving, weight));
            held[slot] = (index, weight, tau, sigma, 0.0);
            total += weight;
            // A vertebra is a short bone of a tenth of a kilogram whose flesh
            // reaches 20 cm in front of it. Pulling on it alone, the flesh
            // spun it about in its slice of the trunk, which the joints then
            // moved with it to put it back, further each step, until the
            // back flew apart (`self_harm::print_self_harm`, pairs, seed 2,
            // 2026-12-19): it pulls on the slice.
            if let Some(slice) = slices.and_then(|slices| slices.get(index)?.as_ref()) {
                let lever = subtract(anchor(bone.previous_a, bone.previous_b), slice.centre);
                inverse_mass +=
                    weight * weight * (1.0 / slice.mass + dot(lever, lever) / slice.inertia);
                levers[slot] = Some(lever);
                continue;
            }
            // A broken piece asleep on the floor stays put.
            let end = if bone.sleeping && free_bone_fragment(*bone) {
                0.0
            } else {
                bone.inverse_end_mass()
            };
            inverse_mass += weight
                * weight
                * end
                * ((1.0 - tau) * (1.0 - tau) + tau * tau + 2.0 * sigma * sigma);
            held[slot].4 = end;
        }
        (total > 0.5 && inverse_mass > EPSILON).then_some(Self {
            target,
            velocity,
            inverse_mass,
            bones: held,
            levers,
        })
    }
}

/// A quarter turn counterclockwise.
fn perpendicular(value: Vec2) -> Vec2 {
    Vec2 {
        x: -value.y,
        y: value.x,
    }
}

/// Where `p` sits on a bone running from `a` to `b`: how far along it, as a
/// share of its length, and how far across it, a quarter turn
/// counterclockwise, as a share of its length.
pub(super) fn bone_frame(a: Vec2, b: Vec2, p: Vec2) -> (f64, f64) {
    let along = subtract(b, a);
    let length_sq = dot(along, along).max(EPSILON);
    let offset = subtract(p, a);
    (
        dot(offset, along) / length_sq,
        cross(along, offset) / length_sq,
    )
}

/// The two of `bones` nearest `at` as they were built, the nearer first, those
/// its flesh keeps its place on (`World::bind_posture`).
pub(super) fn nearest_two(world: &World, bones: &[usize], at: Vec2) -> [usize; 2] {
    let mut nearest = [(f64::INFINITY, MISSING_BONE); 2];
    for &index in bones {
        let bone = &world.bones[index];
        let gap = distance_to_segment(at, bone.home_a, bone.home_b);
        if gap < nearest[0].0 {
            nearest = [(gap, index), nearest[0]];
        } else if gap < nearest[1].0 {
            nearest[1] = (gap, index);
        }
    }
    nearest.map(|(_, bone)| bone)
}

impl World {
    /// One newton metre in the engine's units of torque (`KG_PER_MASS` and
    /// pixels).
    pub(super) fn newton_metres(&self) -> f64 {
        let m_per_px = self.mm_per_px() * 0.001;
        1.0 / (KG_PER_MASS * m_per_px * m_per_px)
    }

    /// One newton in the engine's units of force.
    pub(super) fn newtons(&self) -> f64 {
        1.0 / (KG_PER_MASS * self.mm_per_px() * 0.001)
    }

    /// How far joint `joint` is turned off the angle it was built at, in
    /// radians, or `None` for one that no longer joins two bones.
    pub fn joint_turn(&self, joint: usize) -> Option<f64> {
        let joint = self.bone_joints.get(joint)?;
        let (a, b) = (self.bones.get(joint.a)?, self.bones.get(joint.b)?);
        Some(wrap_angle(
            bone_angle(*b) - bone_angle(*a) - joint.rest_angle,
        ))
    }

    /// What joint `joint` gave its bones over the step's last substep: the
    /// force its hold on them gave, in newtons, and the torque the stop at
    /// the end of its range gave, in newton metres, signed as the joint
    /// turns; or `None` for no such joint. A stop that gives far less than
    /// the load on its joint is being bent past its range.
    pub fn joint_effort(&self, joint: usize) -> Option<(f64, f64)> {
        let joint = self.bone_joints.get(joint)?;
        let h = self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        let hold = if joint.subluxated {
            joint.impulse.abs()
        } else {
            hypot(joint.hold_impulse.x, joint.hold_impulse.y)
        };
        Some((
            hold / h / self.newtons(),
            joint.angular_impulse / h / self.newton_metres(),
        ))
    }

    /// The force joint `joint`'s hold gave its second bone over the step's
    /// last substep, in newtons, across the screen and down it; its first
    /// bone took the same back. `None` for no such joint, and nothing for
    /// one slipped out of place or loosened, which holds only the gap
    /// between its bones (`joint_effort` gives how hard).
    pub fn joint_pull(&self, joint: usize) -> Option<Vec2> {
        let joint = self.bone_joints.get(joint)?;
        let h = self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        Some(scale(joint.hold_impulse, 1.0 / h / self.newtons()))
    }

    /// Where point `point` keeps its place on the skeleton now
    /// (`PostureBinding`), or `None` for one bound to no bone.
    pub fn posture_target(&self, point: usize) -> Option<Vec2> {
        let hold = self.point_holds.get(point)?;
        let mut target = Vec2::default();
        let mut total = 0.0;
        for slot in 0..2 {
            let binding = hold.posture;
            let Some(bone) = self.bones.get(binding.bones[slot]) else {
                continue;
            };
            let anchor = add(
                lerp(bone.a, bone.b, binding.tau[slot]),
                scale(perpendicular(subtract(bone.b, bone.a)), binding.sigma[slot]),
            );
            target = add(target, scale(anchor, binding.weights[slot]));
            total += binding.weights[slot];
        }
        (total > 0.5).then_some(target)
    }

    /// The torque the muscles across joint `joint` gave on the last substep,
    /// in newton metres.
    pub fn joint_torque(&self, joint: usize) -> f64 {
        let substep = self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        self.bone_joints.get(joint).map_or(0.0, |joint| {
            joint.drive_impulse / substep / self.newton_metres()
        })
    }

    /// Binds every point of tissue to the bones `candidates` names for it,
    /// the two nearest each counting by how near (see `PostureBinding`), as
    /// the body lies when built.
    pub(super) fn bind_posture(&mut self, candidates: impl Fn(&Point) -> Vec<usize>) {
        let spacing = self.materials.point_spacing.max(1.0);
        for index in 0..self.points.len() {
            let point = self.points[index];
            let mut near: Vec<(f64, usize)> = candidates(&point)
                .into_iter()
                .filter_map(|bone| {
                    let segment = self.bones.get(bone)?;
                    Some((
                        distance_to_segment(point.home, segment.home_a, segment.home_b),
                        bone,
                    ))
                })
                .collect();
            near.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            let mut nearest = [(f64::INFINITY, MISSING_BONE); 2];
            if let Some(&first) = near.first() {
                nearest[0] = first;
            }
            // Where the next two bones lie as near as each other, it holds
            // to its nearest bone only, not to the one built first.
            let tied = |a: (f64, usize), b: (f64, usize)| (a.0 - b.0).abs() < body::TIE_DISTANCE;
            match (near.get(1), near.get(2)) {
                (Some(&second), Some(&third)) if tied(second, third) => {}
                (Some(&second), _) => nearest[1] = second,
                _ => {}
            }
            let mut binding = PostureBinding::default();
            let mut total = 0.0;
            for (slot, &(gap, bone)) in nearest.iter().enumerate() {
                if bone == MISSING_BONE {
                    continue;
                }
                let segment = self.bones[bone];
                let (tau, sigma) = bone_frame(segment.home_a, segment.home_b, point.home);
                binding.bones[slot] = bone;
                binding.weights[slot] = 1.0 / (gap * gap + spacing * spacing);
                binding.tau[slot] = tau;
                binding.sigma[slot] = sigma;
                total += binding.weights[slot];
            }
            if total > 0.0 {
                for weight in &mut binding.weights {
                    *weight /= total;
                }
            }
            self.point_holds[index].posture = binding;
        }
    }

    /// The body holds its stance: every point of tissue is drawn back toward
    /// its place on the skeleton, softly, as the tissue holds its shape round
    /// the bones, and the bones take the pull back, so the flesh's weight
    /// hangs on the skeleton; less as the body loses blood.
    pub(super) fn solve_posture(&mut self, h: f64) {
        let zeta = self.materials.posture_damping_ratio;
        let turgor_by_body: Vec<f64> = self
            .turgor_by_body()
            .into_iter()
            .map(|turgor| turgor.max(0.0).sqrt())
            .collect();
        let slices = self.vertebrae_slices();
        // Working flesh keeps to where its place is (`firm_muscles.rs`), as the
        // step's last substep finds it.
        let mut places = Vec::new();
        if self.materials.muscles_firm_up && self.solver_progress >= 1.0 {
            places = std::mem::take(&mut self.flesh_places);
            places.clear();
            places.extend(self.points.iter().map(|point| point.previous));
        }
        for index in 0..self.points.len() {
            let point = self.points[index];
            // A ghost is not flesh of its own and has no place to keep, and
            // flesh inside a shaped bone moves as part of it
            // (`shaped_bones.rs`).
            if point.pinned || point.is_ghost() || self.moves_as_bone(index) {
                continue;
            }
            // A scrap cut off a side-view fighter falls: held to its place,
            // it hung in the air beside him.
            if self.has_come_off(index) {
                self.point_holds[index].posture_impulse = Vec2::default();
                continue;
            }
            let turgor = turgor_by_body
                .get(point.body as usize)
                .copied()
                .unwrap_or(1.0);
            let hertz = match point.layer {
                TissueLayer::Skin => self.materials.skin_posture_hertz,
                TissueLayer::Muscle => self.materials.muscle_posture_hertz,
            } * turgor;
            if hertz <= 0.0 {
                continue;
            }
            let point_hold = self.point_holds[index];
            let Some(hold) = PostureHold::of(
                self.inverse_masses[index],
                point_hold.posture,
                &self.bones,
                slices.as_deref(),
                h,
            ) else {
                continue;
            };
            if let Some(place) = places.get_mut(index) {
                *place = hold.target;
            }
            let omega = 2.0 * PI * hertz;
            // As stiff as the point is heavy, whatever the bones weigh.
            let stiffness = point.mass * KG_PER_MASS * omega * omega;
            let mass = 1.0 / hold.inverse_mass;
            let softness = Softness::of_spring(stiffness, mass, zeta, h);
            // Off its place as its muscle shakes it (`firm_muscles.rs`).
            let moved = &point_hold.of_muscle.moved;
            let error = subtract(subtract(point.previous, hold.target), moved.off());
            let speed = subtract(
                scale(subtract(point.position, point.previous), 1.0 / h),
                add(hold.velocity, moved.speed()),
            );
            let given = point_hold.posture_impulse;
            let impulse = Vec2 {
                x: softness.impulse(mass, speed.x, error.x, given.x),
                y: softness.impulse(mass, speed.y, error.y, given.y),
            };
            self.point_holds[index].posture_impulse = add(given, impulse);
            self.apply_posture(index, &hold, impulse, h);
        }
        if !places.is_empty() {
            self.flesh_places = places;
        }
    }

    /// Gives point `index` the impulse `impulse` toward its place, and its
    /// bones the same back, each by its weight.
    fn apply_posture(&mut self, index: usize, hold: &PostureHold, impulse: Vec2, h: f64) {
        let w = self.inverse_masses[index];
        let point = &mut self.points[index];
        point.position = add(point.position, scale(impulse, w * h));
        for (&(bone, weight, tau, sigma, end), lever) in hold.bones.iter().zip(hold.levers) {
            if let Some(lever) = lever {
                if let Some(slice) = self.side_piece(bone) {
                    self.push_piece(&slice, lever, scale(impulse, -weight), h);
                }
                continue;
            }
            if bone == MISSING_BONE || end <= 0.0 {
                continue;
            }
            let share = scale(impulse, weight);
            let turned = perpendicular(share);
            let change_a = scale(add(scale(share, 1.0 - tau), scale(turned, sigma)), -end);
            let change_b = scale(subtract(scale(share, tau), scale(turned, sigma)), -end);
            let segment = &mut self.bones[bone];
            segment.a = add(segment.a, scale(change_a, h));
            segment.b = add(segment.b, scale(change_b, h));
        }
    }

    /// Each vertebra's slice of the trunk, by its bone, as the joints move it
    /// this substep (`side_piece`); `None` in a world with no back of
    /// vertebrae, whose flesh pulls on its bones alone.
    fn vertebrae_slices(&self) -> Option<Vec<Option<sides::BonePiece>>> {
        (!self.vertebrae.is_empty()).then(|| {
            (0..self.bones.len())
                .map(|bone| self.side_piece(bone).filter(|_| self.vertebra(bone)))
                .collect()
        })
    }

    /// Gives every point the impulse that held it in its place last substep.
    pub(super) fn warm_start_posture(&mut self, h: f64) {
        let slices = self.vertebrae_slices();
        for index in 0..self.points.len() {
            let point = self.points[index];
            let point_hold = self.point_holds[index];
            if point.pinned
                || point_hold.posture_impulse == Vec2::default()
                || self.moves_as_bone(index)
                || self.has_come_off(index)
            {
                continue;
            }
            let Some(hold) = PostureHold::of(
                self.inverse_masses[index],
                point_hold.posture,
                &self.bones,
                slices.as_deref(),
                h,
            ) else {
                continue;
            };
            self.apply_posture(index, &hold, point_hold.posture_impulse, h);
        }
    }

    /// Lets go of the hips and the feet: nothing holds the body up any more,
    /// as when it is thrown or falls.
    pub fn release_hips(&mut self) {
        self.hip_holds.clear();
        self.foot_holds.clear();
    }

    /// Each foot standing on the floor is held where it stands
    /// (`FootHold`): pushed up by its sole and never down, and sideways no
    /// harder than it grips the floor under the weight it bears. Pushed
    /// harder, it slides and stands where it ends up; lifted off the floor,
    /// nothing holds it until it comes down again. A leg hanging limp bears no
    /// weight, and its foot is not held.
    pub(super) fn solve_foot_holds(&mut self, h: f64) {
        let (stiffness, damping) = self.foot_hold_spring();
        // The body's weight, as an impulse over the substep.
        let weight = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        let pieces = std::mem::take(&mut self.foot_pieces);
        for (index, piece) in pieces.iter().enumerate() {
            let hold = self.foot_holds[index];
            let Some(piece) = piece
                .as_ref()
                .filter(|_| self.standing_foot(&hold).is_some() && !self.on_skeleton(hold.bone))
            else {
                continue;
            };
            // A foot grips by all the weight the floor bears of it, as a real
            // foot does: its hold's push and the push
            // on its flesh by each end, heel and ball, over the last substep
            // (`World::measure_foot_flesh`). It is not held down at all: the
            // floor only pushes. Gripping by its hold's push alone, a lead
            // foot standing on its heel's soft flesh gripped with a third to
            // a fifth of that, and slid.
            let flesh = self.foot_flesh_push.get(index).copied().unwrap_or([0.0; 2]);
            for end in 0..2 {
                let bone = self.bones[hold.bone];
                let (place, previous) = if end == 0 {
                    (bone.a, bone.previous_a)
                } else {
                    (bone.b, bone.previous_b)
                };
                let planted = hold.planted[end];
                // Its flesh bearing it by this end, the foot stands where it
                // stands, though its bone has risen off the hold: a heel
                // resting on its soft flesh.
                let borne_by_flesh = flesh[end] > 0.0;
                if previous.y < planted.y - FOOT_LIFT_MARGIN && !borne_by_flesh {
                    let state = &mut self.foot_holds[index];
                    state.impulse[end] = Vec2::default();
                    state.grip[end] = 0.0;
                    state.lifted[end] = true;
                    continue;
                }
                if hold.lifted[end] {
                    // Down again: it stands where it came down.
                    let state = &mut self.foot_holds[index];
                    state.planted[end].x = previous.x;
                    state.grip[end] = 0.0;
                    state.lifted[end] = false;
                    continue;
                }
                let given = hold.impulse[end];
                let mut error = subtract(previous, planted);
                // A foot stands on its sole: the floor pushes it up,
                // bone and flesh together, wherever its end sinks below the
                // pressed sole (`BoneSegment::sole`), and never pulls it down.
                // The heel of a foot that rests flat rests above the ball
                // (`FootHold::heel_rest`).
                let rest = if end == 0 { hold.heel_rest } else { 0.0 };
                error.y = previous.y - (self.floor_y - bone.sole - rest);
                let speed = scale(subtract(place, previous), 1.0 / h);
                // How hard the foot, bone and flesh, is to move at this end,
                // each way.
                let lever = subtract(previous, piece.centre);
                let mass_x = 1.0 / (1.0 / piece.mass + lever.y * lever.y / piece.inertia);
                // A foot whose ankle stands at its stop takes the floor's
                // push with its shin (`stopped_ends.rs`).
                let mass_y = 1.0 / self.give_to_floor(piece, previous);
                let soft_x = Softness::of_stiffness(stiffness, damping, mass_x, h);
                let soft_y = Softness::of_stiffness(stiffness, damping, mass_y, h);
                let pull = Vec2 {
                    x: given.x + soft_x.impulse(mass_x, speed.x, error.x, given.x),
                    y: given.y + soft_y.impulse(mass_y, speed.y, error.y, given.y),
                };
                // The floor's push solved first, the foot grips by it.
                let up = pull.y.clamp(-SOLE_HOLDS * weight, 0.0);
                let borne = (-up).max(0.0) + flesh[end];
                let friction = self.materials.floor_grip * borne;
                let total = Vec2 {
                    x: pull.x.clamp(-friction, friction),
                    y: up,
                };
                let state = &mut self.foot_holds[index];
                state.impulse[end] = total;
                state.grip[end] = friction;
                // Pushed harder than friction holds, it slides: it stands
                // again wherever the push leaves it.
                if pull.x.abs() > friction {
                    state.planted[end].x = previous.x;
                }
                self.push_from_floor(piece, previous, subtract(total, given), h);
            }
            self.solve_toes(index, piece, h);
        }
        self.foot_pieces = pieces;
    }

    /// Each standing foot's bone and the flesh held to it, as one piece, as
    /// this substep begins: the floor holds the sole, flesh and bone
    /// together, as the piece its ankle holds it by (`sides.rs`), so that
    /// the floor and the ankle move the same flesh with it, alike in both
    /// fighters. Held by its bone alone, a foot struck by a bat kept its bone
    /// where it stood while the blow shoved its flesh away, leaving the bone
    /// outside its skin.
    ///
    /// A foot a tool or a fist strikes is knocked off its footing while it
    /// is struck, as a blow overpowers the floor's friction, and stands again
    /// where it comes down: held on, the light foot bone was dragged back
    /// toward where it stood, and the flesh the blow shoved on left it
    /// outside the skin (feet in 53 of 2,000 random blows, 15 on `main`).
    pub(super) fn measure_feet(&mut self) {
        let mut pieces = Vec::with_capacity(self.foot_holds.len());
        for index in 0..self.foot_holds.len() {
            let hold = self.foot_holds[index];
            let piece = if self.standing_foot(&hold).is_some() && !self.foot_struck(&hold) {
                self.bone_pieces.get(hold.bone).cloned().flatten()
            } else {
                None
            };
            if piece.is_none() {
                let state = &mut self.foot_holds[index];
                state.impulse = [Vec2::default(); 2];
                state.grip = [0.0; 2];
                state.lifted = [true; 2];
                state.let_toes_go();
            }
            pieces.push(piece);
        }
        self.foot_pieces = pieces;
    }

    /// Whether a tool or a fist presses on the foot `hold` holds, or on the
    /// shin above it, this step.
    fn foot_struck(&self, hold: &FootHold) -> bool {
        let Some(foot) = self.bones.get(hold.bone) else {
            return false;
        };
        let leg: Vec<usize> = (0..self.bones.len())
            .filter(|&index| {
                let bone = self.bones[index];
                bone.body == foot.body
                    && bone.limb == foot.limb
                    && matches!(bone.part, BonePart::Foot | BonePart::Shin)
            })
            .collect();
        self.pressed_points().any(|point| {
            let binding = self.point_holds[point].posture;
            (0..2).any(|slot| binding.weights[slot] >= 0.5 && leg.contains(&binding.bones[slot]))
        })
    }

    /// The bone of the foot `hold` holds, if it stands on the floor bearing
    /// weight: whole, on a leg that does not hang limp and whose hip, knee,
    /// and ankle still join it to the body. Held on after a hard bat blow
    /// tore the knee and the ankle apart, the foot stayed where it stood
    /// while the shin was knocked away from it and out of its flesh.
    fn standing_foot(&self, hold: &FootHold) -> Option<BoneSegment> {
        let bone = *self.bones.get(hold.bone)?;
        let body = bone.body as usize;
        let leg_torn = self.bone_joints.iter().any(|joint| {
            joint.broken && joint.drive.limb == bone.limb && self.joint_body(joint) == body
        });
        let stands = !bone.pinned
            && !bone.fractured
            && !bone.splinter
            && !leg_torn
            && !self.limp(body, bone.limb);
        stands.then_some(bone)
    }

    /// Lets the foot whose bone is `foot`, already planted, rest on its heel
    /// `rise` pixels above its ball (`FootHold::heel_rest`).
    pub(super) fn rest_heel(&mut self, foot: usize, rise: f64) {
        for hold in &mut self.foot_holds {
            if hold.bone == foot {
                hold.heel_rest = rise;
            }
        }
    }

    /// The places the foot `hold` holds stands on the floor by, and whether
    /// each touches it, by the measure the floor holds a foot by
    /// (`ends_on_floor`): the two ends of its bone, and, on a whole
    /// foot, its toes' tip. `began`
    /// reads where the substep began, as the holds do; else where the bones
    /// are now. A foot resting on its toes, its heel raised, has neither end
    /// of its bone down: judged by those alone, the legs that carry a
    /// fighter's hips took it for standing on one foot.
    pub(super) fn foot_contacts(&self, hold: &FootHold, began: bool) -> Vec<(Vec2, bool)> {
        let Some(bone) = self.bones.get(hold.bone) else {
            return Vec::new();
        };
        let (a, b) = if began {
            (bone.previous_a, bone.previous_b)
        } else {
            (bone.a, bone.b)
        };
        let ends = [a, b];
        // The heel of a foot that rests flat rests above the ball
        // (`FootHold::heel_rest`), so it is judged from as much lower.
        let heel = Vec2 {
            x: a.x,
            y: a.y + hold.heel_rest,
        };
        let touching = self.ends_on_floor(bone, [heel, ends[1]]);
        let mut contacts = vec![(ends[0], touching[0]), (ends[1], touching[1])];
        if let Some(toes) = hold.toes.and_then(|toes| self.bones.get(toes.bone)) {
            let tip = if began { toes.previous_b } else { toes.b };
            contacts.push((tip, self.ends_on_floor(toes, [tip, tip])[0]));
        }
        contacts
    }

    /// Whether the foot whose bone is `bone` stands on the floor at either
    /// end (`ends_on_floor`).
    #[cfg(test)]
    pub(super) fn foot_on_floor(&self, bone: usize) -> bool {
        // A whole foot stands by its toes' tip too (`foot_contacts`).
        match self.foot_holds.iter().find(|hold| hold.bone == bone) {
            Some(hold) => self
                .foot_contacts(hold, false)
                .iter()
                .any(|&(_, touches)| touches),
            None => self
                .bones
                .get(bone)
                .is_some_and(|foot| self.ends_on_floor(foot, [foot.a, foot.b]).contains(&true)),
        }
    }

    /// Which of the foot bone `foot`'s ends, standing at `ends`, stand on
    /// the floor, by the same measure the floor holds a foot by
    /// (`solve_foot_holds`).
    pub(super) fn ends_on_floor(&self, foot: &BoneSegment, ends: [Vec2; 2]) -> [bool; 2] {
        let floor = self.floor_y - foot.sole.max(foot.radius.max(1.0)) - FOOT_LIFT_MARGIN;
        ends.map(|end| end.y >= floor)
    }

    pub(super) fn warm_start_foot_holds(&mut self, h: f64) {
        let pieces = std::mem::take(&mut self.foot_pieces);
        for (index, piece) in pieces.iter().enumerate() {
            let hold = self.foot_holds[index];
            let (Some(bone), Some(piece)) = (self.standing_foot(&hold), piece.as_ref()) else {
                continue;
            };
            if self.on_skeleton(hold.bone) {
                continue;
            }
            for end in 0..2 {
                if hold.impulse[end] == Vec2::default() {
                    continue;
                }
                let previous = if end == 0 {
                    bone.previous_a
                } else {
                    bone.previous_b
                };
                self.push_from_floor(piece, previous, hold.impulse[end], h);
            }
            self.warm_start_toes(index, piece, h);
        }
        self.foot_pieces = pieces;
    }

    /// The hold's stiffness and damping at each end of a foot's bone, in the
    /// engine's units: the leg springs back on it at `FOOT_HOLD_HERTZ`,
    /// critically damped.
    pub(super) fn foot_hold_spring(&self) -> (f64, f64) {
        let leg = LEG_MASS_KG / KG_PER_MASS;
        let omega = 2.0 * PI * FOOT_HOLD_HERTZ;
        (leg * omega * omega / 2.0, 2.0 * leg * omega / 2.0)
    }

    /// The muscles learn the guard's weight as a new body settles: on each
    /// step every held joint aims a share further past the angle it was
    /// built at, the way its weight turns it off, and the hold on the hips a
    /// share higher as the body sinks on it, until the weight leaves the
    /// body in the guard as built. A person sets the muscles holding a limb
    /// for the load it carries, so that it rests where they mean it to, and
    /// the muscles' stiffness resists only a change from there (Feldman 1986,
    /// the equilibrium-point model). Each joint's hold learns it as well: a
    /// soft joint gives a few pixels under the weight it carries, where a
    /// real one gives under a millimetre, so it holds its second bone that
    /// much past where it was built, and the bone rests there.
    ///
    /// The hips' hold learns only how far the pelvis sinks as a whole, both
    /// ends alike, never how it tilts: the trunk stands on the pelvis like
    /// an upturned pendulum, and a hold that also learned to tilt the pelvis
    /// back under it rocked it further each time, until at full gravity the
    /// body fell over within six seconds of settling.
    pub(super) fn learn_the_guards_weight(&mut self) {
        for index in 0..self.bone_joints.len() {
            let joint = self.bone_joints[index];
            if !self.joint_holds(&joint) {
                continue;
            }
            let (a, b) = (self.bones[joint.a], self.bones[joint.b]);
            let built = |bone: BoneSegment| BoneSegment {
                a: bone.home_a,
                b: bone.home_b,
                ..bone
            };
            let (off, meant) = if joint.seat == Vec2::default() {
                (
                    joint_hold_offset(&a, joint.t_a, bone_point(b, joint.t_b), 0.0),
                    joint_hold_offset(
                        &built(a),
                        joint.t_a,
                        bone_point(built(b), joint.t_b),
                        joint.rest,
                    ),
                )
            } else {
                // From the joint's seat off its first bone's line, as the
                // seat lies now and as it was built there.
                let from_seat = |bone: &BoneSegment, anchor: Vec2| {
                    subtract(joint_hold_offset(bone, joint.t_a, anchor, 0.0), joint.seat)
                };
                let meant = from_seat(&built(a), bone_point(built(b), joint.t_b));
                let gap = hypot(meant.x, meant.y);
                let stretch = if gap > EPSILON { joint.rest / gap } else { 0.0 };
                (
                    from_seat(&a, bone_point(b, joint.t_b)),
                    scale(meant, stretch),
                )
            };
            if !joint.muscle_only {
                self.bone_joints[index].hold =
                    subtract(joint.hold, scale(subtract(off, meant), LEARN_WEIGHT_RATE));
            }
            if joint.drive.stiffness <= 0.0 {
                continue;
            }
            if let Some(turn) = self.joint_turn(index) {
                self.bone_joints[index].drive.aim -= LEARN_WEIGHT_RATE * turn;
            }
        }
    }

    /// Whether body `body` is a side-view fighter whose muscles keep within
    /// its joints' ranges (`fighter::Rig::aims_within_ranges`).
    pub(super) fn aims_within_ranges(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
            .is_some_and(fighter::Rig::aims_within_ranges)
    }

    /// The muscles across each whole joint hold it at the angle the guard
    /// sets (`JointDrive`), with at most their strength; a joint whose bones
    /// are broken or that has come out of place holds nothing, and a limb it
    /// held drops.
    pub(super) fn solve_joint_drives(&mut self, h: f64) {
        let newton_metres = self.newton_metres();
        // Box2D caps a joint's stiffness at a quarter of the substep rate on
        // its bones' own mass (`joint.c`), past which it rings.
        let cap = 2.0 * PI * 0.25 / h;
        let sides = std::mem::take(&mut self.joint_sides);
        for index in 0..self.bone_joints.len() {
            let joint = self.bone_joints[index];
            // A fighter coming to after a knockout has its muscles back only
            // as far as they have come back (`rise.rs`), and a rocked one
            // only as far as its tone has (`rocked.rs`). One that lies limp
            // has none: nothing here turns its joints or slows them.
            let body = self.joint_body(&joint);
            let strength = self.muscle_strength(body) * self.rock_tone(body);
            let limit = self.drive_limit(&joint) * h * strength;
            if limit <= 0.0 {
                self.bone_joints[index].drive_impulse = 0.0;
                continue;
            }
            // A back of vertebrae's long muscles are solved with its joints
            // (`spine.rs`).
            if self.in_spine(index) || self.joint_on_skeleton(index) {
                continue;
            }
            let turn = JointTurn::of(&joint, &self.bones);
            if turn.inverse_mass <= 0.0 {
                continue;
            }
            // A joint that holds its bones with their flesh turns them with
            // it (`sides.rs`).
            let pieces = sides.get(index).and_then(Option::as_ref);
            let mass = pieces.map_or(1.0 / turn.inverse_mass, |pieces| pieces.turning_mass(false));
            // A limb hanging from a break holds no pose.
            let (stiffness, damping) =
                if self.muscles_let_go(self.joint_body(&joint), joint.drive.limb) {
                    (0.0, 0.0)
                } else {
                    (joint.drive.stiffness, joint.drive.damping)
                };
            // A probe's tighter or looser muscles for the fighters the AI
            // moves (`Materials::ai_joint_stiffness`); as built otherwise.
            let tight = self.materials.ai_joint_stiffness;
            let (stiffness, damping) = if tight != 1.0 && self.ai_moving(self.joint_body(&joint)) {
                (stiffness * tight, damping * tight)
            } else {
                (stiffness, damping)
            };
            let stiffness = (stiffness * strength * newton_metres).min(mass * cap * cap);
            let damping = damping * newton_metres;
            let softness = Softness::of_stiffness(stiffness, damping, mass, h);
            // How far the joint is from its aim: within a half turn either
            // way, or, for a fighter whose muscles keep within its joints'
            // ranges (`Rig::aims_within_ranges`), the way round inside the
            // range, as a joint with ends to its range turns (ROS's
            // controllers take the shorter way round only for joints with
            // none): a shoulder turns through about 230 degrees, and pulled
            // the shorter way toward an aim 211 degrees off, its arm was
            // driven out past the end it stood near, into its stop, until
            // it slipped (`self_harm::print_self_harm`, alone, seeds 6, 32).
            let angle = if self.aims_within_ranges(self.joint_body(&joint)) {
                let range = (joint.min_angle, joint.max_angle);
                round_to_range(wrap_angle(turn.angle - joint.rest_angle), range)
                    - round_to_range(joint.drive.aim + joint.drive.swing, range)
            } else {
                wrap_angle(turn.angle - joint.rest_angle - joint.drive.aim - joint.drive.swing)
            };
            let turning = turn.speed(&self.bones, h);
            let speed = turning - joint.drive.swing_speed;
            // Each way no harder than the muscles turning it that way have
            // left (`fatigue.rs`), and, for muscles that take time to switch
            // on or whose strength goes with their speed, than they can give
            // now (`JointDrive::can_give`).
            let (least, most) = joint.drive.bounds(limit);
            let (switched, by_speed) = (
                self.materials.muscle_activation,
                self.materials.muscle_speed_strength,
            );
            let [forward, back] = joint.drive.can_give(turning, switched, by_speed);
            let (least_now, most_now) = (least * back, most * forward);
            // With `Materials::muscle_speed_implicit`, as strong as the speed
            // the joint turns at once they have pulled lets them
            // (`JointDrive::give_at_own_speed`), from all they have given
            // already this substep.
            let implicit = by_speed && self.materials.muscle_speed_implicit;
            let given = if implicit {
                joint.drive_impulse
            } else {
                joint.drive_impulse.clamp(least_now, most_now)
            };
            let wanted = (given + softness.impulse(mass, speed, angle, given)).clamp(least, most);
            if switched {
                // What the spring and the damping ask as the joint turns now,
                // whatever the muscles give of it yet. Taken for what one more
                // round of the solver would bring, which judges a joint by
                // the two pieces it joins alone, the hips of the AI's
                // fighters gave 72 to 80% of what their aims asked and the
                // ankles 51 to 62, and they fell forward over a foot they
                // had not the strength to bring along (2026-12-20).
                let asked = (damping + h * stiffness) * speed + stiffness * angle;
                self.bone_joints[index].drive.wanted = (-h * asked).clamp(least, most);
            }
            let mut total = if implicit {
                joint
                    .drive
                    .give_at_own_speed(wanted, given, turning, mass, (least, most), switched)
            } else {
                wanted.clamp(least_now, most_now)
            };
            // No faster than its muscles build force, over the passes of this
            // substep (`World::muscle_rise_of`).
            let rise = self.muscle_rise_of(&joint);
            if rise > 0.0 {
                let passes = self.materials.contact_passes.max(1) as f64;
                let change = limit * h / (rise * passes);
                total = total.clamp(given - change, given + change);
            }
            self.bone_joints[index].drive_impulse = total;
            match pieces {
                Some(pieces) => self.turn_joint_sides(pieces, total - given, h),
                None => self.apply_joint_turn(&joint, &turn, total - given, h),
            }
        }
        self.joint_sides = sides;
    }

    /// The most torque the muscles across `joint` give, in the engine's
    /// units: none across a broken joint or bone, less the further the joint
    /// has come out of place. A limb hanging from a break only damps.
    pub(super) fn drive_limit(&self, joint: &BoneJoint) -> f64 {
        if !self.joint_holds(joint)
            || joint.drive.stiffness <= 0.0
            || self.spans_a_torn_joint(joint)
        {
            return 0.0;
        }
        joint.drive.max_torque * (1.0 - joint.subluxation).max(0.0) * self.newton_metres()
    }

    /// Whether body `body`'s `limb` hangs from a broken bone, its muscles
    /// letting go.
    pub fn limp(&self, body: usize, limb: Limb) -> bool {
        limb.index().is_some_and(|index| {
            self.bodies
                .get(body)
                .is_some_and(|state| state.limp_limbs[index])
        })
    }

    /// A bone of `part` in body `body`'s `limb` broke: if that leaves the
    /// limb hanging, its muscles let go.
    pub(super) fn let_go_of_broken_limb(&mut self, body: usize, limb: Limb, part: BonePart) {
        if limb.falls_when_broken(part) {
            self.let_limb_go(body, limb);
        }
    }

    /// Joint `joint` tore apart: a shoulder or an elbow leaves the arm
    /// hanging, as a broken bone does, its muscles let go: an elbow torn right
    /// apart is extremely painful (AAOS OrthoInfo, Elbow Dislocation), and no
    /// one holds the arm up. Held in its guard at the shoulder all the same,
    /// and swung with the body as the other arm punched, its forearm whipped
    /// about at 13 m/s and tore out of its flesh. A torn wrist leaves the rest
    /// of the arm to hold itself up.
    pub(super) fn let_go_of_torn_limb(&mut self, joint: &BoneJoint) {
        let part = |bone: usize| self.bones.get(bone).map(|bone| (bone.part, bone.limb));
        let (Some((inner, _)), Some((outer, limb))) = (part(joint.a), part(joint.b)) else {
            return;
        };
        let shoulder = outer == BonePart::UpperArm;
        let elbow = (inner, outer) == (BonePart::UpperArm, BonePart::Forearm);
        if shoulder || elbow {
            self.let_limb_go(self.joint_body(joint), limb);
        }
    }

    /// The muscles of body `body`'s `limb` let go, as a broken bone makes
    /// them, and it hangs, only damped: as a person's arm hangs once they are
    /// knocked out.
    pub fn let_limb_go(&mut self, body: usize, limb: Limb) {
        let Some(index) = limb.index() else {
            return;
        };
        if body >= self.bodies.len() {
            return;
        }
        if !self.bodies[body].limp_limbs[index] {
            self.note(
                EventKind::LimbWentLimp,
                Subject::Limb(limb),
                Vec2::default(),
                None,
                Measure::None,
                0.0,
                0.0,
            );
        }
        self.bodies[body].limp_limbs[index] = true;
        // The pull the muscles carried goes with them.
        for index in 0..self.bone_joints.len() {
            let joint = self.bone_joints[index];
            if joint.drive.limb == limb && self.joint_body(&joint) == body {
                self.bone_joints[index].drive_impulse = 0.0;
            }
        }
    }

    pub(super) fn warm_start_joint_drives(&mut self, h: f64) {
        let sides = std::mem::take(&mut self.joint_sides);
        for index in 0..self.bone_joints.len() {
            // A skeleton solved whole has its muscles in it.
            if self.joint_on_skeleton(index) {
                continue;
            }
            let joint = self.bone_joints[index];
            let body = self.joint_body(&joint);
            let strength = self.muscle_strength(body) * self.rock_tone(body);
            let (least, most) = joint.drive.bounds(self.drive_limit(&joint) * h * strength);
            let (switched, by_speed) = (
                self.materials.muscle_activation,
                self.materials.muscle_speed_strength,
            );
            if switched {
                // Each way's muscles switch on toward what the joint last
                // asked of them, and off, no faster than muscles do.
                let wanted = joint.drive.wanted;
                let asked = [
                    if most > 0.0 {
                        (wanted / most).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    if least < 0.0 {
                        (wanted / least).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                ];
                let drive = &mut self.bone_joints[index].drive;
                for (on, asked) in drive.activation.iter_mut().zip(asked) {
                    let seconds = if asked > *on {
                        MUSCLE_ON_SECONDS
                    } else {
                        MUSCLE_OFF_SECONDS
                    };
                    *on += (asked - *on) * (h / seconds).min(1.0);
                }
            }
            let joint = self.bone_joints[index];
            // With `Materials::muscle_speed_implicit`, the speed's share is
            // left to the passes (`JointDrive::give_at_own_speed`): the last
            // substep's impulse starts this one as the muscles had it.
            let by_speed_now = by_speed && !self.materials.muscle_speed_implicit;
            let (least, most) = if switched || by_speed_now {
                let turning = JointTurn::of(&joint, &self.bones).speed(&self.bones, h);
                let [forward, back] = joint.drive.can_give(turning, switched, by_speed_now);
                (least * back, most * forward)
            } else {
                (least, most)
            };
            let given = joint.drive_impulse.clamp(least, most);
            self.bone_joints[index].drive_impulse = given;
            if given != 0.0 {
                match sides.get(index).and_then(Option::as_ref) {
                    Some(pieces) => self.turn_joint_sides(pieces, given, h),
                    None => {
                        let turn = JointTurn::of(&joint, &self.bones);
                        self.apply_joint_turn(&joint, &turn, given, h);
                    }
                }
            }
        }
        self.joint_sides = sides;
    }

    /// Moves the skeleton's places for tissue and the hip hold off bone
    /// `bone`, broken at `break_t` of the way along it, onto its two pieces:
    /// the first keeps its index and the stretch before the break, `second`
    /// the rest.
    pub(super) fn split_stance_at_break(&mut self, bone: usize, second: usize, break_t: f64) {
        let first_share = break_t.max(0.05);
        let second_share = (1.0 - break_t).max(0.05);
        for hold in &mut self.point_holds {
            let binding = &mut hold.posture;
            for slot in 0..2 {
                if binding.bones[slot] != bone {
                    continue;
                }
                if binding.tau[slot] < break_t {
                    binding.tau[slot] /= first_share;
                    binding.sigma[slot] /= first_share;
                } else {
                    binding.bones[slot] = second;
                    binding.tau[slot] = (binding.tau[slot] - break_t) / second_share;
                    binding.sigma[slot] /= second_share;
                }
            }
        }
        for hold in &mut self.hip_holds {
            if hold.bone == bone && hold.end_b {
                hold.bone = second;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A side-view fighter's arm hangs once its shoulder or its elbow has torn
    /// apart, and holds itself up with its wrist torn.
    #[test]
    fn a_fighters_arm_hangs_from_a_torn_shoulder_or_elbow() {
        const ARM: [BonePart; 3] = [BonePart::UpperArm, BonePart::Forearm, BonePart::Hand];
        for (first, hangs) in [(0, true), (1, true), (2, false)] {
            for limb in [Limb::LeftArm, Limb::RightArm] {
                let mut world = create_lone_boxer(Materials::default());
                let of = |joint: &BoneJoint| {
                    let bone = &world.bones[joint.b];
                    (bone.part, bone.limb) == (ARM[first], limb)
                };
                let joint = world.bone_joints.iter().position(of).expect("a joint");
                // All that hangs on the joint pulled three times its rest gap
                // off it, it tears, and no other.
                let away = 3.0 * world.bone_joints[joint].rest.max(1.0);
                for bone in &mut world.bones {
                    if bone.limb == limb && ARM[first..].contains(&bone.part) {
                        bone.a.x += away;
                        bone.b.x += away;
                    }
                }
                world.judge_bone_joints();
                let torn: Vec<usize> = (0..world.bone_joints.len())
                    .filter(|&index| world.bone_joints[index].broken)
                    .collect();
                assert_eq!(torn, [joint], "torn at the {:?}", ARM[first]);
                let limp = world.limp(0, limb);
                assert_eq!(limp, hangs, "{limb:?}, torn at the {:?}", ARM[first]);
            }
        }
    }

    /// Told to jab and to cross, a boxer throws no punch with an arm that
    /// hangs, and throws the other's as ever.
    #[test]
    fn a_limp_arm_throws_no_punch() {
        for (hanging, thrown) in [
            (None, [true, true]),
            (Some(Limb::LeftArm), [false, true]),
            (Some(Limb::RightArm), [true, false]),
        ] {
            let punches = [Move::Jab, Move::Cross].map(|made| {
                let mut world = create_lone_boxer(Materials::default());
                if let Some(arm) = hanging {
                    world.let_limb_go(0, arm);
                }
                let dt = world.materials.fixed_dt;
                // His AI takes him after 60 steps.
                (0..100).any(|step| {
                    let mut input = InputState::default();
                    if step == 70 {
                        input.moves[0] = Some((0, made));
                    }
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    world
                        .fighter_doing(0)
                        .is_some_and(|doing| doing.punch.is_some())
                })
            });
            assert_eq!(punches, thrown, "his jab and his cross, {hanging:?} limp");
        }
    }

    /// A muscle whose strength goes with its speed gives, in a pass, the
    /// impulse whose own speed leaves it exactly that strong, or what it is
    /// asked if less (`JointDrive::give_at_own_speed`): at a joint turning
    /// either way, pushed either way, switched on fully or partly, the
    /// impulse never passes what was asked, and where it falls short of it,
    /// the share of their strength the speed it leaves gives the muscles
    /// matches it.
    #[test]
    fn a_muscle_gives_what_its_own_speed_lets_it() {
        let drive = JointDrive {
            stiffness: 800.0,
            max_torque: 200.0,
            fastest: 15.0,
            activation: [0.7, 0.4],
            ..JointDrive::default()
        };
        let (least, most) = (-2.0, 2.0);
        let mass = 0.5;
        for &switched in &[false, true] {
            for &speed in &[-12.0, -3.0, 0.0, 2.0, 9.0, 14.0, 20.0] {
                for &applied in &[-1.5, 0.0, 0.8] {
                    for &wanted in &[-2.0, -0.6, 0.0, 0.3, 1.2, 2.0] {
                        let given = drive.give_at_own_speed(
                            wanted,
                            applied,
                            speed,
                            mass,
                            (least, most),
                            switched,
                        );
                        let at = speed + (given - applied) / mass;
                        let [forward, back] = drive.can_give(at, switched, true);
                        let case = format!(
                            "switched {switched}, speed {speed}, applied {applied}, wanted {wanted}: gave {given:.6} at {at:.4} rad/s"
                        );
                        if wanted >= 0.0 {
                            assert!(given <= wanted + 1e-9, "past what was asked; {case}");
                            assert!(given >= -1e-9, "pulled the other way; {case}");
                            assert!(given <= most * forward + 1e-6, "past its strength; {case}");
                            if given < wanted - 1e-6 {
                                assert!(
                                    (given - most * forward).abs() < 1e-6,
                                    "short of what it was asked and of its strength; {case}"
                                );
                            }
                        } else {
                            assert!(given >= wanted - 1e-9, "past what was asked; {case}");
                            assert!(given <= 1e-9, "pulled the other way; {case}");
                            assert!(given >= least * back - 1e-6, "past its strength; {case}");
                            if given > wanted + 1e-6 {
                                assert!(
                                    (given - least * back).abs() < 1e-6,
                                    "short of what it was asked and of its strength; {case}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A leg hanging limp bears no weight, and its foot is not held.
    #[test]
    fn a_limp_leg_stands_on_nothing() {
        let mut world = create_lone_boxer(Materials::default());
        let hold = world.foot_holds[0];
        assert!(world.standing_foot(&hold).is_some());
        let leg = world.bones[hold.bone].limb;
        world.let_limb_go(0, leg);
        assert!(world.standing_foot(&hold).is_none());
    }
}
