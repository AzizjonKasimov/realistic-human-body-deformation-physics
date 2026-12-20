//! How the body holds its stance on its skeleton: its tissue keeps its place
//! on the bones it lies over, the muscles across each joint hold the joint at
//! the angle the guard sets, as stiffly and as strongly as a person's do, and
//! the hips are held up, since the body does not keep its own balance yet.
//!
//! The joints' muscles are rebuilt from Box2D's motor joint (Erin Catto, MIT:
//! `src/motor_joint.c`): a soft spring toward a relative angle whose torque is
//! capped, warm started from the impulse it carried. Its stiffness and damping
//! are given in physical units, as Jolt's spring parts take them (Jorrit
//! Rouwe, MIT: `SpringPart.h`), so a joint is as stiff as the measured one
//! however light its bones are against the flesh they carry. Each joint's
//! stiffness, damping, and strength come from measurements of people
//! (`body.rs`, `docs/INJURY_REFERENCE.md`).

use super::mover::round_to_range;
use super::sides::BonePiece;
use super::soft::{JointTurn, Softness, KG_PER_MASS};
use super::toes::ToeHold;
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
    /// How much further the muscles aim the joint for now, in radians: out
    /// toward a punch's pose while the arm throws one (`punch.rs`), else 0.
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
    /// switched on held it back (`World::solve_joint_drives`,
    /// `Materials::muscles_asked_whole`): what switches them on and off
    /// (`World::warm_start_joint_drives`).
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

/// How much of its braced damping a joint keeps in a limb hanging limp: a
/// relaxed joint is damped a few times less than a tensed one (Bennett et al.
/// 1992; Gomi and Osu 1998, 0.76 N·m·s/rad at the relaxed elbow against
/// several at a tensed one).
pub(super) const LIMP_DAMPING_SHARE: f64 = 0.25;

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
    /// with a broken collarbone, upper arm, or forearm a person cannot hold
    /// the arm up and holds it against the body (Pecci and Kreher 2008;
    /// AAOS OrthoInfo), and a broken thigh or shin bears no weight. A limb
    /// with a broken hand or foot still holds.
    fn falls_when_broken(self, part: BonePart) -> bool {
        match self {
            Limb::LeftArm | Limb::RightArm => matches!(
                part,
                BonePart::Collarbone | BonePart::UpperArm | BonePart::Forearm
            ),
            Limb::LeftLeg | Limb::RightLeg => matches!(part, BonePart::Thigh | BonePart::Shin),
            Limb::None => false,
        }
    }
}

/// One end of the pelvis, held where it stood as the body was built: the
/// hips are held up, since the body does not keep its own balance yet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HipHold {
    pub bone: usize,
    /// Which end of the bone: its `b` end, or else its `a` end.
    pub end_b: bool,
    pub home: Vec2,
    /// How far from `home` the hold aims: learned as the body settles, so
    /// that the body's weight leaves the hips at `home` rather than sunk
    /// (`learn_the_guards_weight`).
    pub aim: Vec2,
    /// The impulse it gave last substep, which warm starts the next.
    pub impulse: Vec2,
    /// How a side-view fighter's moves carry this end of its hips
    /// (`mover.rs`); `None` for hips held where they stood.
    pub carry: Option<Carry>,
}

/// How a side-view fighter's moves carry one end of its hips: the legs
/// under a fighter put its hips where its moves want them, as far as a
/// standing person's can. The hold stands in for them, since the body does
/// not keep its own balance yet: it follows where the move puts the hips,
/// pushes sideways no harder than the feet's grip on the floor lets a
/// person push, holds up no more than legs can bear, and never pulls down,
/// so the hips sink no faster than they fall. A blow that pushes harder
/// than that moves the fighter.
///
/// The legs keep the hips tilted as the move has them, too, with no more
/// than the strength of both hips' muscles (`World::solve_hip_tilts`). The
/// two ends' holds push the pelvis but hardly turn it, a hand's breadth
/// apart as they are, and what kept it from turning was the feet on the
/// floor; a foot a step swings is held by nothing, and a fighter ducking,
/// its weight forward of its hips, that stepped back twice pulled its other
/// foot off the floor and tipped over about its hips, its head a metre from
/// where its moves put it, and hung there: in every random fight both
/// fighters ended so, throwing their punches at the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carry {
    /// Where the move puts this end of the hips, from where it was built,
    /// and how fast that place is moving, in pixels and pixels a second.
    pub offset: Vec2,
    pub speed: Vec2,
    /// Where the move puts this end of the hips from each foot's ankle, the
    /// lead foot's first, in pixels: where legs that carry the hips put them
    /// over the feet standing where they are (`balance.rs`).
    pub from_ankles: [Vec2; 2],
    /// How firmly the hips are held across and upward, in hertz on the
    /// body's weight.
    pub hertz: Vec2,
    /// The hardest the hold pushes across and upward, in newtons.
    pub limit: Vec2,
    /// How firmly the hips are kept tilted as the move has them, in hertz
    /// on the whole body's turning about its hips; how hard the body is to
    /// turn about them, in the engine's units of mass times pixels squared;
    /// and the hardest the legs turn the hips, in newton metres.
    pub tilt_hertz: f64,
    pub tilt_inertia: f64,
    pub tilt_limit: f64,
    /// The turning impulse the hold gave the pelvis last substep, which
    /// warm starts the next: the hold on the pelvis's `b` end keeps it.
    pub tilt_impulse: f64,
}

/// A leg standing on its foot, as its joints hold it (`World::standing_leg`):
/// its knee and ankle joints, where each joint holds the bone beyond it as
/// built, and where the foot's anchor stands now.
struct StandingLeg {
    knee: usize,
    ankle: usize,
    hip_built: Vec2,
    knee_built: Vec2,
    ankle_built: Vec2,
    ankle_at: Vec2,
}

/// A foot standing on the floor, held where it stands as the friction under
/// a foot bearing its share of the body's weight holds it. The body is held
/// up at the hips (`HipHold`), which carry its weight, so its feet press the
/// floor too lightly for friction to hold them: as a punch or a lean shifted
/// the hips, the legs swung from them like a pendulum, the feet sliding
/// 40 cm and the near one lifting 8 cm. Held as a loaded foot is, a foot
/// stays where it stands and the leg leans between it and the hips; pushed
/// sideways harder than friction holds, it slides, and lifted harder than
/// its share of the weight presses it down, it comes off the floor.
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
    /// A side-view fighter's step is carrying the foot through the air
    /// (`mover.rs`): the floor holds none of it until the step sets it down.
    pub swinging: bool,
    /// How much of what its leg would bear the foot bears, from 1 standing
    /// to 0 about to lift: a step hands a foot's weight to the other foot
    /// before lifting it, and gives it back once it is down (`mover.rs`,
    /// `balance.rs`).
    pub load: f64,
    /// Where a step carries the swinging foot, its bone's middle, and how
    /// fast, in pixels and pixels a second (`mover.rs`), and the push the
    /// leg gave it last substep, which warm starts the next
    /// (`World::carry_swinging_foot`).
    pub swing_to: Vec2,
    pub swing_speed: Vec2,
    pub swing_impulse: Vec2,
    /// On a foot that bends at its toes (`toes.rs`), how far past its bone's
    /// `b` end, along the bone, the ball of the foot stands, in pixels: the
    /// point the toes turn about, which is the end the floor bears. 0 for a
    /// foot whose bone ends at its ball.
    pub ball_reach: f64,
    /// How much higher than its ball the foot's heel rests on the floor,
    /// in pixels: as much as its bone's heel end is built above its ball,
    /// for a foot that rests flat (`Materials::feet_rest_flat`), so that
    /// standing flat it bears on both. 0 for a foot whose heel is borne
    /// only once it has sunk as low as its ball.
    pub heel_rest: f64,
    /// Its toes on the floor, if it has toes (`toes.rs`).
    pub toes: Option<ToeHold>,
}

impl FootHold {
    /// Where the ball of the foot is with its bone's ends at `a` and `b`:
    /// the bone's `b` end, or, on a foot that bends at its toes,
    /// `ball_reach` past it along the bone.
    pub fn ball(&self, a: Vec2, b: Vec2) -> Vec2 {
        if self.ball_reach == 0.0 {
            return b;
        }
        let along = normalized(subtract(b, a), Vec2 { x: 1.0, y: 0.0 });
        add(b, scale(along, self.ball_reach))
    }
}

/// How much a dry floor's friction holds a foot sideways, as a share of the
/// weight on it: OSHA's guideline asks a walking surface for a static
/// coefficient of friction of at least 0.5 against a shoe, which a dry floor
/// gives or betters.
pub(super) const FOOT_FRICTION: f64 = 0.6;

/// How much of the feet's grip legs that carry the hips push them across
/// with at most: force controllers keep their pushes inside a friction cone
/// shrunk from the real one, so that a contact never stands at the edge of
/// slipping. Pushed across with all the grip there was, a fighter stepping
/// in slid its lead foot back 16 cm.
const GRIP_TO_SPARE: f64 = 0.8;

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
            // A point on the midline lies as near each collarbone; taking
            // the one built first, it held to the left side's alone, so where
            // the next two lie alike it holds to its nearest bone only.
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
        for index in 0..self.points.len() {
            let point = self.points[index];
            // A ghost is not flesh of its own and has no place to keep, and
            // flesh inside a shaped bone moves as part of it
            // (`shaped_bones.rs`).
            if point.pinned || point.is_ghost() || self.moves_as_bone(index) {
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
            let omega = 2.0 * PI * hertz;
            // As stiff as the point is heavy, whatever the bones weigh.
            let stiffness = point.mass * KG_PER_MASS * omega * omega;
            let mass = 1.0 / hold.inverse_mass;
            let softness = Softness::of_spring(stiffness, mass, zeta, h);
            let error = subtract(point.previous, hold.target);
            let speed = subtract(
                scale(subtract(point.position, point.previous), 1.0 / h),
                hold.velocity,
            );
            let given = point_hold.posture_impulse;
            let impulse = Vec2 {
                x: softness.impulse(mass, speed.x, error.x, given.x),
                y: softness.impulse(mass, speed.y, error.y, given.y),
            };
            self.point_holds[index].posture_impulse = add(given, impulse);
            self.apply_posture(index, &hold, impulse, h);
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

    /// The hips are held where they stood, as firmly as legs hold up a body
    /// (`Materials::hip_hold_hertz`): the body does not keep its own balance
    /// yet, so it cannot fall.
    pub(super) fn solve_hip_hold(&mut self, h: f64) {
        let (stiffness, damping) = self.hip_hold_spring();
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(&bone) = self.bones.get(hold.bone) else {
                continue;
            };
            let w = bone.inverse_end_mass();
            if w <= 0.0 {
                continue;
            }
            // Legs that carry a fighter's hips push them only from a foot on
            // the floor (`balance.rs`).
            let legs = if hold.carry.is_some() {
                self.legs_carry(self.bone_body(hold.bone))
            } else {
                None
            };
            if legs == Some(false) {
                self.hip_holds[index].impulse = Vec2::default();
                continue;
            }
            // Getting up, the legs carry the hips through the poses as a
            // spring does, from the feet and knees under them (`rise.rs`).
            let rising = legs == Some(true) && self.rising(self.bone_body(hold.bone));
            let (place, previous) = if hold.end_b {
                (bone.b, bone.previous_b)
            } else {
                (bone.a, bone.previous_a)
            };
            // The pelvis moves with its flesh, as its joints hold it
            // (`sides.rs`): held on the bone's end alone while the joints
            // moved bone and flesh as one, the flesh round the hips shook at
            // 500 px/s standing still.
            let piece = self.bone_pieces.get(hold.bone).cloned().flatten();
            let lever = piece.as_ref().map(|piece| subtract(previous, piece.centre));
            let masses = match (&piece, lever) {
                (Some(piece), Some(lever)) => (
                    1.0 / (1.0 / piece.mass + lever.y * lever.y / piece.inertia),
                    1.0 / (1.0 / piece.mass + lever.x * lever.x / piece.inertia),
                ),
                _ => (1.0 / w, 1.0 / w),
            };
            // A punch carries the hips toward what it hits (`punch.rs`), a
            // lean away from it (`lean.rs`), and they sink as far as the leg
            // below needs to still reach its planted foot.
            let mut shift = self.bodies[self.bone_body(hold.bone)].hip_shift;
            shift.y += self.lunge_drop(&hold, shift.x);
            // Legs carrying the hips set them where the pose's legs reach,
            // not where the settling learned to hold them up (`aim`).
            let learned = if legs == Some(true) {
                Vec2::default()
            } else {
                hold.aim
            };
            let mut target = add(add(hold.home, learned), shift);
            let mut speed = scale(subtract(place, previous), 1.0 / h);
            let mut springs = [(stiffness, damping); 2];
            if let Some(carry) = hold.carry {
                // A fighter's moves carry its hips: toward where the move
                // puts them, at the speed it moves them; legs that carry
                // them, over the feet where they stand (`balance.rs`).
                target = add(target, carry.offset);
                if legs == Some(true) {
                    let body = self.bone_body(hold.bone);
                    if let Some(over_feet) = self.hips_over_the_feet(body, carry.from_ankles) {
                        target = over_feet;
                    }
                    let posed = target.x;
                    target.x += self.shift_over_the_feet(body);
                    if hold.end_b {
                        let cm = self.mm_per_px() * 0.1;
                        if let Some(report) = self.balance_reports.get_mut(body) {
                            report.aim_off_cm = (previous.x - target.x) * cm;
                            report.pose_off_cm = (previous.x - posed) * cm;
                            report.sunk_cm = (previous.y - target.y) * cm;
                        }
                    }
                }
                speed = subtract(speed, carry.speed);
                springs = if rising {
                    self.carry_springs(&Carry {
                        hertz: rise::RISE_HERTZ,
                        ..carry
                    })
                } else if legs == Some(true) {
                    self.carry_springs(&Carry {
                        hertz: Vec2 {
                            x: self.materials.legs_across_hertz,
                            y: carry.hertz.y,
                        },
                        ..carry
                    })
                } else {
                    self.carry_springs(&carry)
                };
            }
            let error = subtract(previous, target);
            let (soft_x, soft_y) = (
                Softness::of_stiffness(springs[0].0, springs[0].1, masses.0, h),
                Softness::of_stiffness(springs[1].0, springs[1].1, masses.1, h),
            );
            let mut impulse = Vec2 {
                x: soft_x.impulse(masses.0, speed.x, error.x, hold.impulse.x),
                y: soft_y.impulse(masses.1, speed.y, error.y, hold.impulse.y),
            };
            if legs == Some(true) && !rising {
                // Legs push the hips up with the weight above them, at the
                // hips, and their joints, holding the pose, keep the hips'
                // height: held up to a height of its own as well, the hold
                // pushed the hips up with two and a half body weights while
                // the legs' joints, bent as the pose has them, pulled them
                // back down.
                let up = if hold.end_b {
                    let body = self.bone_body(hold.bone);
                    -self.weight_on_the_legs(body, h) * self.muscle_strength(body)
                } else {
                    0.0
                };
                // On top of the weight, a spring toward the height the pose
                // puts the hips over the feet, if any (`legs_up_hertz`).
                let hertz = self.materials.legs_up_hertz;
                impulse.y = if hertz > 0.0 && hold.end_b {
                    let omega = 2.0 * PI * hertz;
                    let body = tissue::BODY_MASS_KG / KG_PER_MASS;
                    let soft = Softness::of_stiffness(
                        body * omega * omega,
                        2.0 * self.materials.hip_hold_damping_ratio * body * omega,
                        masses.1,
                        h,
                    );
                    let sprung = hold.impulse.y - up;
                    soft.impulse(masses.1, speed.y, error.y, sprung)
                } else {
                    up - hold.impulse.y
                };
            }
            if let Some(carry) = hold.carry {
                // No harder across than the feet grip the floor, no harder
                // up than legs bear, and never down (the window's y runs
                // down, so holding up is negative); a fighter coming to after
                // a knockout, only as hard as its muscles have come back.
                let body = self.bone_body(hold.bone);
                let strength = self.muscle_strength(body);
                // None while the movement AI moves the fighter
                // (`carry_strength_of`).
                let carried = self.carry_strength_of(body);
                let newtons = self.newtons() * h * carried * strength;
                let total = add(hold.impulse, impulse);
                // Legs push the hips across no harder than the feet's grip
                // on all the weight they bear, the whole body's, half at
                // each end of the pelvis, with room to spare
                // (`GRIP_TO_SPARE`).
                let across = if legs == Some(true) {
                    let borne = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
                    FOOT_FRICTION * GRIP_TO_SPARE * borne * 0.5 * carried * strength
                } else {
                    carry.limit.x * newtons
                };
                let held = Vec2 {
                    x: total.x.clamp(-across, across),
                    y: total.y.clamp(-carry.limit.y * newtons, 0.0),
                };
                impulse = subtract(held, hold.impulse);
            }
            self.hip_holds[index].impulse = add(hold.impulse, impulse);
            match (&piece, lever) {
                (Some(piece), Some(lever)) => self.push_piece(piece, lever, impulse, h),
                _ => self.push_hip(hold, scale(impulse, w * h)),
            }
            if legs == Some(true) {
                self.push_back_on_the_feet(self.bone_body(hold.bone), previous, impulse, 0.0, h);
            }
        }
        self.solve_hip_tilts(h);
    }

    /// The pelvis `hold` carries by its `b` end with its flesh, as the
    /// substep began; how far it is turned past where its fighter's move
    /// has it, in radians; and how fast it is turning past it.
    pub(super) fn hip_tilt(&self, hold: &HipHold, h: f64) -> Option<(BonePiece, f64, f64)> {
        let carry = hold
            .carry
            .filter(|carry| hold.end_b && carry.tilt_limit > 0.0)?;
        let other = self
            .hip_holds
            .iter()
            .find(|other| other.bone == hold.bone && !other.end_b)?;
        let other_carry = other.carry?;
        let bone = self.bones.get(hold.bone)?;
        let piece = self.bone_pieces.get(hold.bone).cloned().flatten()?;
        // From the pelvis's `a` end to its `b` end: as the move has it, and
        // as it lies.
        let aimed = subtract(
            add(add(hold.home, hold.aim), carry.offset),
            add(add(other.home, other.aim), other_carry.offset),
        );
        let lies = subtract(bone.previous_b, bone.previous_a);
        let (aimed_sq, lies_sq) = (dot(aimed, aimed), dot(lies, lies));
        if aimed_sq <= EPSILON || lies_sq <= EPSILON {
            return None;
        }
        let error = libm::atan2(cross(aimed, lies), dot(aimed, lies));
        let moving = scale(
            subtract(
                subtract(bone.b, bone.previous_b),
                subtract(bone.a, bone.previous_a),
            ),
            1.0 / h,
        );
        let turning = cross(lies, moving) / lies_sq;
        let aim_turning = cross(aimed, subtract(carry.speed, other_carry.speed)) / aimed_sq;
        Some((piece, error, turning - aim_turning))
    }

    /// The legs under each side-view fighter keep its hips tilted as its
    /// moves have them (`Carry`): a spring on how far the pelvis is turned
    /// from where the move has it, as firm on the whole body's turning about
    /// its hips as `Carry::tilt_hertz`, turning the pelvis with its flesh no
    /// harder than `Carry::tilt_limit`.
    fn solve_hip_tilts(&mut self, h: f64) {
        let newton_metres = self.newton_metres();
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let (Some(carry), Some((piece, error, speed))) = (hold.carry, self.hip_tilt(&hold, h))
            else {
                continue;
            };
            // Legs that carry the hips turn them only from a foot on the
            // floor, and the feet take the turn back (`balance.rs`).
            let body = self.bone_body(hold.bone);
            let legs = self.legs_carry(body);
            if legs == Some(false) || (legs == Some(true) && !self.legs_take_the_turn(body)) {
                if let Some(carry) = &mut self.hip_holds[index].carry {
                    carry.tilt_impulse = 0.0;
                }
                continue;
            }
            let hertz = if legs == Some(true) {
                self.materials.legs_tilt_hertz
            } else {
                carry.tilt_hertz
            };
            let omega = 2.0 * PI * hertz;
            let stiffness = carry.tilt_inertia * omega * omega;
            let damping = 2.0 * self.materials.hip_hold_damping_ratio * carry.tilt_inertia * omega;
            let soft = Softness::of_stiffness(stiffness, damping, piece.inertia, h);
            let limit = carry.tilt_limit
                * newton_metres
                * h
                * self.carry_strength_of(body)
                * self.muscle_strength(body);
            let given = carry.tilt_impulse.clamp(-limit, limit);
            let total =
                (given + soft.impulse(piece.inertia, speed, error, given)).clamp(-limit, limit);
            if let Some(carry) = &mut self.hip_holds[index].carry {
                carry.tilt_impulse = total;
            }
            self.turn_piece(&piece, total - given, h);
            if legs == Some(true) {
                self.push_back_on_the_feet(body, piece.centre, Vec2::default(), total - given, h);
            }
        }
    }

    /// How far the end of the pelvis `hold` holds must sink, the hips
    /// shifted `shift` pixels across, for the leg below it to still reach
    /// its foot planted on the floor: a leg is no longer than it was built,
    /// hip to ankle as its joints hold it (`standing_leg`), as a person
    /// shifting their hips far to one side sinks into it. Held up at their
    /// height, hips shifted a quarter metre across pulled the far foot off
    /// the floor and tore its ankle.
    pub(super) fn lunge_drop(&self, hold: &HipHold, shift: f64) -> f64 {
        if shift == 0.0 {
            return 0.0;
        }
        let leg = (0..self.bone_joints.len())
            .filter(|&index| {
                let joint = &self.bone_joints[index];
                joint.a == hold.bone && (joint.t_a > 0.5) == hold.end_b
            })
            .find_map(|index| self.standing_leg(index));
        let Some(leg) = leg else {
            return 0.0;
        };
        let hip = add(leg.hip_built, hold.aim);
        let length = distance(leg.hip_built, leg.ankle_built);
        let across = (leg.ankle_at.x - (hip.x + shift)).abs().min(length);
        let highest = leg.ankle_at.y - (length * length - across * across).sqrt();
        (highest - hip.y).max(0.0)
    }

    /// The leg joint `hip` holds to the pelvis, where it stands on its foot
    /// (`standing_foot`): its knee and ankle, where each of its joints
    /// holds the bone beyond as built, and where the foot's holds its
    /// anchor now. Each joint holds its second bone's anchor where it was
    /// built on its first, so the thigh runs rigidly from its anchor at the
    /// hip to the shin's at the knee, and the shin from there to the foot's
    /// at the ankle; measured from the bones' own ends instead, a standing
    /// leg came out 6 px longer than it is.
    fn standing_leg(&self, hip: usize) -> Option<StandingLeg> {
        let joined = |index: usize, a: BonePart, b: BonePart| {
            let joint = &self.bone_joints[index];
            matches!(
                (self.bones.get(joint.a), self.bones.get(joint.b)),
                (Some(x), Some(y)) if x.part == a && y.part == b
            )
        };
        if !joined(hip, BonePart::Pelvis, BonePart::Thigh) {
            return None;
        }
        let joint = self.bone_joints[hip];
        let thigh = self.bones[joint.b];
        let body = thigh.body as usize;
        let find = |a: BonePart, b: BonePart| {
            (0..self.bone_joints.len()).find(|&index| {
                let other = &self.bone_joints[index];
                other.drive.limb == thigh.limb
                    && self.joint_body(other) == body
                    && joined(index, a, b)
            })
        };
        let knee = find(BonePart::Thigh, BonePart::Shin)?;
        let ankle = find(BonePart::Shin, BonePart::Foot)?;
        let hold = self.foot_holds.iter().find(|foot| {
            self.bones
                .get(foot.bone)
                .is_some_and(|bone| bone.body == thigh.body && bone.limb == thigh.limb)
        })?;
        let foot = self.standing_foot(hold)?;
        let (knee_joint, ankle_joint) = (self.bone_joints[knee], self.bone_joints[ankle]);
        let shin = self.bones[knee_joint.b];
        Some(StandingLeg {
            knee,
            ankle,
            hip_built: lerp(thigh.home_a, thigh.home_b, joint.t_b),
            knee_built: lerp(shin.home_a, shin.home_b, knee_joint.t_b),
            ankle_built: lerp(foot.home_a, foot.home_b, ankle_joint.t_b),
            ankle_at: lerp(hold.planted[0], hold.planted[1], ankle_joint.t_b),
        })
    }

    /// While a punch or a lean carries the hips across, aims each standing
    /// leg's hip, knee, and ankle so that the leg reaches from where its hip
    /// is now to its foot planted on the floor, as a person's legs lean in
    /// under hips shifted far to one side: the far leg straightens and the
    /// near one bends, the thigh and shin solved as two sides of a triangle
    /// whose third runs from hip to ankle (`standing_leg`), and the ankle
    /// keeps the foot flat on the floor. Each angle is taken between two
    /// directions, never from the window's axes, so two fighters standing as
    /// mirror images aim their legs as mirror images to the last bit. Held
    /// at the angles they stand at, the hips' and knees' muscles, turning
    /// the legs with their flesh (`sides.rs`), swung each leg out with the
    /// hips: leaned back 25 cm, the far foot rose 16 px off the floor and
    /// slid 35 px.
    pub(super) fn lean_legs_in(&mut self) {
        let turn_between = |from: Vec2, to: Vec2| libm::atan2(cross(from, to), dot(from, to));
        for hip in 0..self.bone_joints.len() {
            let joint = self.bone_joints[hip];
            let (Some(pelvis), Some(thigh)) = (self.bones.get(joint.a), self.bones.get(joint.b))
            else {
                continue;
            };
            if pelvis.part != BonePart::Pelvis || thigh.part != BonePart::Thigh {
                continue;
            }
            // A side-view fighter's legs are aimed by its moves (`mover.rs`).
            if self
                .bodies
                .get(thigh.body as usize)
                .is_some_and(|state| state.fighter.is_some())
            {
                continue;
            }
            let (pelvis, thigh) = (*pelvis, *thigh);
            let shift = self
                .bodies
                .get(thigh.body as usize)
                .map_or(Vec2::default(), |state| state.hip_shift);
            let Some(leg) = self.standing_leg(hip) else {
                continue;
            };
            let mut swings = [0.0; 3];
            if shift != Vec2::default() {
                let hip_at = lerp(thigh.a, thigh.b, joint.t_b);
                let (t, s) = (
                    distance(leg.hip_built, leg.knee_built),
                    distance(leg.knee_built, leg.ankle_built),
                );
                let span =
                    distance(hip_at, leg.ankle_at).clamp((t - s).abs() + 1.0e-6, t + s - 1.0e-6);
                // The triangle's angle at the hip, between the thigh and the
                // line to the ankle, and at the knee, between thigh and shin.
                let at_hip =
                    libm::acos(((t * t + span * span - s * s) / (2.0 * t * span)).clamp(-1.0, 1.0));
                let at_knee =
                    libm::acos(((t * t + s * s - span * span) / (2.0 * t * s)).clamp(-1.0, 1.0));
                let thigh_built = subtract(leg.knee_built, leg.hip_built);
                let shin_built = subtract(leg.ankle_built, leg.knee_built);
                let side =
                    turn_between(subtract(leg.ankle_built, leg.hip_built), thigh_built).signum();
                let reach = subtract(leg.ankle_at, hip_at);
                let (sin, cos) = (libm::sin(side * at_hip), libm::cos(side * at_hip));
                let thigh_aim = Vec2 {
                    x: reach.x * cos - reach.y * sin,
                    y: reach.x * sin + reach.y * cos,
                };
                let bend_built = turn_between(thigh_built, shin_built);
                let bend_aim = bend_built.signum() * (PI - at_knee);
                let pelvis_tilt = turn_between(
                    subtract(pelvis.home_b, pelvis.home_a),
                    subtract(pelvis.b, pelvis.a),
                );
                let thigh_turn = turn_between(thigh_built, thigh_aim);
                swings[0] = wrap_angle(thigh_turn - pelvis_tilt);
                swings[1] = wrap_angle(bend_aim - bend_built);
                // The foot stays as flat as it stood: the shin's turn undone.
                swings[2] = -wrap_angle(thigh_turn + swings[1]);
            }
            for (index, swing) in [hip, leg.knee, leg.ankle].into_iter().zip(swings) {
                self.bone_joints[index].drive.swing = swing;
            }
        }
    }

    /// Moves the end of the pelvis `hold` holds by `shift`.
    fn push_hip(&mut self, hold: HipHold, shift: Vec2) {
        let bone = &mut self.bones[hold.bone];
        if hold.end_b {
            bone.b = add(bone.b, shift);
        } else {
            bone.a = add(bone.a, shift);
        }
    }

    /// Lets go of the hips and the feet: nothing holds the body up any more,
    /// as when it is thrown or falls.
    pub fn release_hips(&mut self) {
        self.hip_holds.clear();
        self.foot_holds.clear();
    }

    /// Each foot standing on the floor is held where it stands
    /// (`FootHold`): sideways no harder than the floor's friction under its
    /// share of the body's weight, and down, never up (the floor holds it
    /// up), no harder than that weight. Pushed harder, it slides and stands
    /// where it ends up; lifted off the floor, nothing holds it until it
    /// comes down again. A leg hanging limp bears no weight, and its foot
    /// is not held.
    pub(super) fn solve_foot_holds(&mut self, h: f64) {
        let (stiffness, damping) = self.foot_hold_spring();
        // Half the body's weight on each foot and half of that on each end
        // of its bone, as an impulse over the substep.
        let weight = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * 0.25 * h;
        let friction = FOOT_FRICTION * weight;
        // The body's weight, as an impulse over the substep.
        let weight_unit = weight * 4.0;
        let pieces = std::mem::take(&mut self.foot_pieces);
        for (index, piece) in pieces.iter().enumerate() {
            let hold = self.foot_holds[index];
            let Some(piece) = piece
                .as_ref()
                .filter(|_| self.standing_foot(&hold).is_some())
            else {
                continue;
            };
            if hold.swinging {
                self.foot_holds[index].impulse = [Vec2::default(); 2];
                self.foot_holds[index].grip = [0.0; 2];
                self.foot_holds[index].let_toes_go();
                self.carry_swinging_foot(index, piece, h);
                continue;
            }
            // A fighter's foot its legs push on (`balance.rs`) grips by the
            // weight really on it, the legs' push and its own leg's weight,
            // shared by the ends of it that touch the floor, and is not held
            // down at all: the floor only pushes. Shared half and half, a rear
            // foot standing on its ball, its heel raised, gripped with half
            // its weight and slid, while its heel held on to the air.
            let foot_bone = self.bones[hold.bone];
            let floor =
                self.floor_y - foot_bone.sole.max(foot_bone.radius.max(1.0)) - FOOT_LIFT_MARGIN;
            let touching = [
                foot_bone.previous_a.y >= floor - hold.heel_rest,
                hold.ball(foot_bone.previous_a, foot_bone.previous_b).y >= floor,
            ];
            let bears = self.legs_carry(foot_bone.body as usize).map(|_| {
                let pushed = self
                    .foot_bearing
                    .get(index)
                    .map_or(0.0, |push| push.y.max(0.0));
                let leg = LEG_MASS_KG * self.materials.gravity * self.newtons() * h;
                let ends = touching.iter().filter(|&&touches| touches).count().max(1) as f64;
                (pushed + leg) / ends
            });
            // A foot that grips by its flesh too (`Materials::feet_grip_by_flesh`):
            // the floor's push on its flesh by each end, heel and ball, over
            // the last substep (`World::measure_foot_flesh`).
            let by_flesh = self.materials.feet_grip_by_flesh
                && self.materials.feet_grip_by_floor
                && bears.is_some();
            let flesh = if by_flesh {
                self.foot_flesh_push.get(index).copied().unwrap_or([0.0; 2])
            } else {
                [0.0; 2]
            };
            for end in 0..2 {
                let (weight, friction) = match bears {
                    Some(bears) if touching[end] => (0.0, FOOT_FRICTION * bears),
                    Some(_) => (0.0, 0.0),
                    None => (weight, friction),
                };
                let bone = self.bones[hold.bone];
                let (place, previous) = if end == 0 {
                    (bone.a, bone.previous_a)
                } else {
                    (
                        hold.ball(bone.a, bone.b),
                        hold.ball(bone.previous_a, bone.previous_b),
                    )
                };
                let planted = hold.planted[end];
                // Its flesh bearing it by this end, the foot stands where it
                // stands, though its bone has risen off the hold: a heel
                // resting on its soft flesh.
                let borne_by_flesh = by_flesh && flesh[end] > 0.0;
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
                // A foot the legs press on stands on its sole: the floor
                // pushes it up, bone and flesh together, wherever its end
                // sinks below the pressed sole (`BoneSegment::sole`), and
                // never pulls it down. Stopped there by its bone alone, the
                // bone stayed while the legs' push carried the foot's flesh
                // on, and a cross dragged the flesh of the rear foot off it.
                // The heel of a foot that rests flat rests above the ball
                // (`FootHold::heel_rest`).
                let rest = if end == 0 { hold.heel_rest } else { 0.0 };
                let sole = bears.map(|_| self.floor_y - bone.sole - rest);
                if let Some(level) = sole {
                    error.y = previous.y - level;
                }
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
                let up = match sole {
                    Some(_) => pull.y.clamp(-SOLE_HOLDS * weight_unit, 0.0),
                    None => pull.y.clamp(0.0, weight),
                };
                // Gripped by how hard the floor bears it now, the floor's
                // push solved first (`Materials::feet_grip_by_floor`).
                let friction = if self.materials.feet_grip_by_floor && sole.is_some() {
                    if by_flesh {
                        // By all the floor bears of it here: its hold's
                        // push and its flesh's.
                        self.materials.floor_grip * ((-up).max(0.0) + flesh[end])
                    } else {
                        self.materials.floor_grip * (-up).max(0.0)
                    }
                } else {
                    friction
                };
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
            // The toes of a foot that bends at them stand on the floor at
            // their tip (`toes.rs`).
            self.solve_toe_hold(index, h);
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

    /// Whether the foot whose bone is `bone` stands on the floor at either
    /// end (`ends_on_floor`).
    pub(super) fn foot_on_floor(&self, bone: usize) -> bool {
        // A foot that bends at its toes stands by its ball and its toes'
        // tip too (`foot_contacts`).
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
            if hold.swinging {
                self.warm_start_swinging_foot(index, piece, h);
                continue;
            }
            for end in 0..2 {
                if hold.impulse[end] == Vec2::default() {
                    continue;
                }
                let previous = if end == 0 {
                    bone.previous_a
                } else {
                    hold.ball(bone.previous_a, bone.previous_b)
                };
                self.push_from_floor(piece, previous, hold.impulse[end], h);
            }
            self.warm_start_toe_hold(index, h);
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

    pub(super) fn warm_start_hip_hold(&mut self, h: f64) {
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(&bone) = self.bones.get(hold.bone) else {
                continue;
            };
            let w = bone.inverse_end_mass();
            if w <= 0.0 || hold.impulse == Vec2::default() {
                continue;
            }
            // Legs that carry a fighter's hips push them only from a foot on
            // the floor, and the feet take the push back (`balance.rs`).
            let body = self.bone_body(hold.bone);
            let legs = if hold.carry.is_some() {
                self.legs_carry(body)
            } else {
                None
            };
            if legs == Some(false) {
                self.hip_holds[index].impulse = Vec2::default();
                continue;
            }
            let previous = if hold.end_b {
                bone.previous_b
            } else {
                bone.previous_a
            };
            match self.bone_pieces.get(hold.bone).cloned().flatten() {
                Some(piece) => {
                    let lever = subtract(previous, piece.centre);
                    self.push_piece(&piece, lever, hold.impulse, h);
                }
                None => self.push_hip(hold, scale(hold.impulse, w * h)),
            }
            if legs == Some(true) {
                self.push_back_on_the_feet(body, previous, hold.impulse, 0.0, h);
            }
        }
        // And the turn that kept a fighter's hips tilted as its move has
        // them.
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(carry) = hold
                .carry
                .filter(|carry| hold.end_b && carry.tilt_impulse != 0.0)
            else {
                continue;
            };
            let body = self.bone_body(hold.bone);
            let legs = self.legs_carry(body);
            if legs == Some(false) {
                if let Some(carry) = &mut self.hip_holds[index].carry {
                    carry.tilt_impulse = 0.0;
                }
                continue;
            }
            if let Some(piece) = self.bone_pieces.get(hold.bone).cloned().flatten() {
                self.turn_piece(&piece, carry.tilt_impulse, h);
                if legs == Some(true) {
                    self.push_back_on_the_feet(
                        body,
                        piece.centre,
                        Vec2::default(),
                        carry.tilt_impulse,
                        h,
                    );
                }
            }
        }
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
            // The toes' spring rests with them straight, whatever the floor
            // bends them to under a foot standing on its ball: taught to
            // hold them straight against it, they would press the floor
            // with all their strength for as long as the fighter stands.
            if joint.drive.stiffness <= 0.0 || self.toe_joint(index) {
                continue;
            }
            if let Some(turn) = self.joint_turn(index) {
                self.bone_joints[index].drive.aim -= LEARN_WEIGHT_RATE * turn;
            }
        }
        let sunk: Vec<Vec2> = self
            .hip_holds
            .iter()
            .filter(|hold| self.learns_hip_height(hold))
            .filter_map(|hold| {
                let bone = self.bones.get(hold.bone)?;
                let at = if hold.end_b { bone.b } else { bone.a };
                Some(subtract(at, hold.home))
            })
            .collect();
        if sunk.is_empty() {
            return;
        }
        let sunk = scale(
            sunk.iter().fold(Vec2::default(), |sum, &end| add(sum, end)),
            1.0 / sunk.len() as f64,
        );
        for index in 0..self.hip_holds.len() {
            if self.learns_hip_height(&self.hip_holds[index]) {
                let hold = &mut self.hip_holds[index];
                hold.aim = subtract(hold.aim, scale(sunk, LEARN_WEIGHT_RATE));
            }
        }
    }

    /// Whether the hold `hold` learns how far up to hold the hips as the body
    /// settles: legs that carry a fighter's hips hold them where the pose
    /// puts them over the feet, and learn nothing (`balance.rs`).
    fn learns_hip_height(&self, hold: &HipHold) -> bool {
        hold.carry.is_none() || self.legs_carry(self.bone_body(hold.bone)).is_none()
    }

    /// The stiffness and damping, across and upward, of one end of a
    /// fighter's hips carried as `carry` says, in the engine's units: half
    /// the body's weight on each of the pelvis's two ends.
    fn carry_springs(&self, carry: &Carry) -> [(f64, f64); 2] {
        let half = tissue::BODY_MASS_KG / KG_PER_MASS * 0.5;
        [carry.hertz.x, carry.hertz.y].map(|hertz| {
            let omega = 2.0 * PI * hertz;
            (
                half * omega * omega,
                2.0 * self.materials.hip_hold_damping_ratio * half * omega,
            )
        })
    }

    /// The hold's stiffness and damping at each end of the pelvis, in the
    /// engine's units: the whole body springs back on it at
    /// `hip_hold_hertz`, damped by `hip_hold_damping_ratio`.
    fn hip_hold_spring(&self) -> (f64, f64) {
        let body = tissue::BODY_MASS_KG / KG_PER_MASS;
        let omega = 2.0 * PI * self.materials.hip_hold_hertz;
        let ends = self.hip_holds.len().max(1) as f64;
        (
            body * omega * omega / ends,
            2.0 * self.materials.hip_hold_damping_ratio * body * omega / ends,
        )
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
            // only as far as its tone has (`rocked.rs`).
            let body = self.joint_body(&joint);
            let strength = self.muscle_strength(body) * self.rock_tone(body);
            let limit = self.drive_limit(&joint) * h * strength;
            if limit <= 0.0 {
                self.bone_joints[index].drive_impulse = 0.0;
                continue;
            }
            // A punch's or a lean's muscles move the whole limb or trunk
            // (`punch.rs`, `lean.rs`), and a back of vertebrae's long ones
            // are solved with its joints (`spine.rs`).
            if self.punch_drives(index) || self.lean_drives(index) || self.in_spine(index) {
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
            // A limb hanging from a break holds no pose, nor does any joint
            // of a body knocked out, but their relaxed muscles still damp
            // how they swing.
            let (stiffness, damping) =
                if self.muscles_let_go(self.joint_body(&joint), joint.drive.limb) {
                    (0.0, joint.drive.damping * LIMP_DAMPING_SHARE)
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
                self.bone_joints[index].drive.wanted = if self.materials.muscles_asked_whole {
                    // What the spring and the damping ask as the joint turns
                    // now, whatever the muscles give of it yet.
                    let asked = (damping + h * stiffness) * speed + stiffness * angle;
                    (-h * asked).clamp(least, most)
                } else {
                    wanted
                };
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
            if self.punch_drives(index) || self.lean_drives(index) {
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

    /// However long a new body goes on learning its weight, it stands in the
    /// guard as built: when the hips' hold learned to tilt the pelvis too,
    /// the body rocked further each time and fell over within six seconds
    /// at full gravity.
    #[test]
    fn learning_the_weight_longer_keeps_the_guard() {
        let mut world = create_layered_body(1280.0, 720.0, Materials::default());
        let dt = world.materials.fixed_dt;
        for _ in 0..270 {
            world.step(dt, &InputState::default(), 1280.0);
            world.learn_the_guards_weight();
        }
        let worst = world
            .bones
            .iter()
            .map(|bone| distance(bone.a, bone.home_a).max(distance(bone.b, bone.home_b)))
            .fold(0.0, f64::max);
        assert!(
            worst < 2.0,
            "a bone stands {worst:.1} px from where it was built"
        );
    }

    /// How far body `body`'s feet rise off where they stood, and slide
    /// along the floor, at most, over `steps` steps of `world` with `input`
    /// on the first.
    fn feet_moved(world: &mut World, body: usize, input: InputState, steps: usize) -> (f64, f64) {
        let dt = world.materials.fixed_dt;
        let feet: Vec<usize> = (0..world.bones.len())
            .filter(|&index| {
                let bone = world.bones[index];
                bone.part == BonePart::Foot && bone.body as usize == body
            })
            .collect();
        let start: Vec<(Vec2, Vec2)> = feet
            .iter()
            .map(|&foot| (world.bones[foot].a, world.bones[foot].b))
            .collect();
        let (mut rose, mut slid) = (0.0_f64, 0.0_f64);
        for step in 0..steps {
            let input = if step == 0 {
                input
            } else {
                InputState {
                    leans: input.leans,
                    ..InputState::default()
                }
            };
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            for (&foot, &(a, b)) in feet.iter().zip(&start) {
                let bone = world.bones[foot];
                rose = rose.max(a.y - bone.a.y).max(b.y - bone.b.y);
                slid = slid.max((bone.a.x - a.x).abs()).max((bone.b.x - b.x).abs());
            }
        }
        (rose, slid)
    }

    /// A fighter punching keeps its feet where they stand, the legs leaning
    /// as the hips go in: held up at the hips, its legs swung from them like
    /// a pendulum, both feet sliding 40 cm toward the other fighter and the
    /// near one rising 8 cm.
    #[test]
    fn a_puncher_keeps_its_feet_on_the_floor() {
        let mut world = create_fighters(Materials::default());
        let arm = world.inner_arm(0);
        let input = InputState {
            punches: [Some((0, arm)), None, None, None],
            ..InputState::default()
        };
        let (rose, slid) = feet_moved(&mut world, 0, input, 120);
        assert!(rose < 4.0, "a foot rose {rose:.1} px off the floor");
        assert!(slid < 6.0, "a foot slid {slid:.1} px along the floor");
    }

    /// A fighter leaning back a quarter metre keeps both feet on the floor,
    /// sinking into the lean as the legs reach: held up at their height, the
    /// hips pulled the near foot off the floor and tore its ankle.
    #[test]
    fn a_leaning_fighter_keeps_its_feet_on_the_floor() {
        let mut world = create_fighters(Materials::default());
        let input = InputState {
            leans: [Some((1, true)), None],
            ..InputState::default()
        };
        let (rose, slid) = feet_moved(&mut world, 1, input, 120);
        assert!(rose < 4.0, "a foot rose {rose:.1} px off the floor");
        // A couple of centimetres, as the legs take up the lean: unheld,
        // the feet slid 38 cm.
        assert!(slid < 8.0, "a foot slid {slid:.1} px along the floor");
        assert_eq!(
            world.stats.broken_bone_joints, 0,
            "leaning back tore a joint"
        );
    }

    /// A leg hanging limp bears no weight, and its foot is not held.
    #[test]
    fn a_limp_leg_stands_on_nothing() {
        let mut world = create_layered_body(1280.0, 720.0, Materials::default());
        let hold = world.foot_holds[0];
        assert!(world.standing_foot(&hold).is_some());
        let leg = world.bones[hold.bone].limb;
        world.let_limb_go(0, leg);
        assert!(world.standing_foot(&hold).is_none());
    }
}
