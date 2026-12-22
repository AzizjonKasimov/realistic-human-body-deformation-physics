//! What holds a side-view fighter up while it settles: as its body is built
//! and its muscles learn its weight (`fighter.rs`), and for the first second
//! of a fight, until its AI takes it (`ai_fighters.rs`). From then on only
//! its own muscles keep it up.
//!
//! The hold puts the hips where the stance has them over the feet, tilted as
//! the stance has them. It pushes them from the feet standing on the floor,
//! not from nowhere: each leg presses its foot down with the weight it bears,
//! and the turn on the pelvis comes back on the thighs, so that the floor
//! bears the fighter's weight and the body settles loaded as it will stand
//! once the hold lets go. A fighter with no foot on the floor is not held at
//! all. The two feet share a push as legs standing apart do, each pushing
//! along the line from its ankle to the hips (Pratt, Chew, Torres, Dilworth
//! and Pratt 2001's virtual model control, which turns a push on the body
//! into the legs' pushes), and the turn on the pelvis as the weight is shared
//! (Coros, Beaudoin and van de Panne 2010). The hold is solved as the
//! solver's other soft constraints are, which never overshoot.

use super::mover::{Frame, Mover};
use super::sides::BonePiece;
use super::soft::{Softness, KG_PER_MASS};
use super::stance::FOOT_FRICTION;
use super::*;
use crate::profile::{Hinge, Joints, Side};

/// How firmly the hips are held across over the feet, in hertz on the body's
/// weight.
const ACROSS_HERTZ: f64 = 2.0;
/// The hardest the hold pushes each end of the pelvis up, in body weights:
/// half of the two and a half body weights legs bear.
const UP_LIMIT: f64 = 1.25;
/// How much of the feet's grip the hold pushes across with at most: force
/// controllers keep their pushes inside a friction cone shrunk from the real
/// one, so that a contact never stands at the edge of slipping.
const GRIP_TO_SPARE: f64 = 0.8;
/// How firmly the hips are kept tilted, in hertz on the whole body's turning
/// about them, and the hardest the legs turn them, in newton metres: with the
/// strength of both hips' muscles (`fighter.rs`, `hinge_drive`), which are
/// what turns a standing person's pelvis on its legs.
const TILT_HERTZ: f64 = 3.0;
const TILT_LIMIT: f64 = 2.0 * fighter::HIP_STRENGTH;
/// How far inside the planted feet's ends the capture point is kept, as a
/// share of how far apart those ends are: a centre of mass coming within
/// reach of a foot's edge tips the body over it.
const CAPTURE_MARGIN: f64 = 0.15;
/// The least share of the weight a leg bears standing still that it keeps
/// bearing while the legs push the hips across.
const LEAST_LOAD: f64 = 0.25;

/// How a settling fighter's stance carries one end of its hips
/// (`HipHold::carry`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carry {
    /// Where the stance puts this end of the hips, from where it was built,
    /// and how fast that place is moving as the stance bounces, in pixels and
    /// pixels a second.
    pub offset: Vec2,
    pub speed: Vec2,
    /// Where the stance puts this end of the hips from each foot's ankle, the
    /// lead foot's first, in pixels: the hold puts them so over the feet
    /// standing where they are.
    pub from_ankles: [Vec2; 2],
    /// How hard the body is to turn about its hips, in the engine's units of
    /// mass times pixels squared.
    pub tilt_inertia: f64,
    /// The turning impulse the hold gave the pelvis last substep, which
    /// warm starts the next: the hold on the pelvis's `b` end keeps it.
    pub tilt_impulse: f64,
}

/// A settling fighter's feet standing on the floor, as the substep began.
#[derive(Clone, Debug)]
pub(super) struct Settling {
    /// Where its legs push its hips from, between its two hip joints.
    hips: Vec2,
    feet: Vec<PlantedFoot>,
    /// The mass the legs hold up at the hips: all of the body but the
    /// planted legs, in the engine's units, and its share of the body's.
    above: f64,
    moving: f64,
    /// Where the body's capture point lies, across the window, and where
    /// the planted feet's ends reach, back and front.
    capture: f64,
    support: (f64, f64),
    /// All the hold has given the hips so far this substep, as a push and a
    /// turn about them, and what each leg has been given back for it: how
    /// hard its foot was pressed at the ankle, and how its thigh was turned.
    given: (Vec2, f64),
    pressed: Vec<(f64, f64)>,
}

/// A foot standing on the floor, as the substep began.
#[derive(Clone, Debug)]
pub(super) struct PlantedFoot {
    side: Side,
    /// Its hold's place in [`World::foot_holds`].
    pub(super) hold: usize,
    /// Where the leg's ankle joint holds the shin, and the foot's piece and
    /// the thigh's.
    pub(super) ankle: Vec2,
    foot: BonePiece,
    thigh: BonePiece,
}

impl World {
    /// Has side-view fighter `body`'s hips held from where they stand, as it
    /// begins to settle.
    pub(super) fn begin_holding_hips(&mut self, body: usize) {
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.clone())
        else {
            return;
        };
        // How hard the whole body is to turn about its hips, as it stands.
        let hips = self.bones[rig.pelvis].b;
        let about_hips = |at: Vec2| {
            let from = subtract(at, hips);
            dot(from, from)
        };
        let flesh: f64 = self
            .points
            .iter()
            .filter(|point| point.body as usize == body && !point.pinned && !point.is_ghost())
            .map(|point| point.mass * about_hips(point.position))
            .sum();
        let bones: f64 = self
            .bones
            .iter()
            .filter(|bone| bone.body as usize == body)
            .map(|bone| bone.mass * 0.5 * (about_hips(bone.a) + about_hips(bone.b)))
            .sum();
        // Where the stance as built puts each end of the hips from the
        // ankles.
        let from_ankles = self.fighter_frame(body).map(|frame| {
            let joints = Joints::of(&rig.stance.pose());
            let ends = self.pelvis_ends(&frame, &joints);
            let ankles = joints.ankle.map(|ankle| frame.world(ankle));
            ends.map(|end| ankles.map(|ankle| subtract(end, ankle)))
        });
        for hold in &mut self.hip_holds {
            if hold.bone == rig.pelvis {
                hold.carry = Some(Carry {
                    offset: Vec2::default(),
                    speed: Vec2::default(),
                    from_ankles: from_ankles
                        .map_or([Vec2::default(); 2], |from| from[usize::from(hold.end_b)]),
                    tilt_inertia: flesh + bones,
                    tilt_impulse: 0.0,
                });
            }
        }
    }

    /// Has the hold carry each end of a settling fighter's hips where its
    /// stance, `joints`, puts it now.
    pub(super) fn carry_hips(
        &mut self,
        rig: &fighter::Rig,
        frame: &Frame,
        mover: &mut Mover,
        joints: &Joints,
        dt: f64,
    ) {
        let ends = self.pelvis_ends(frame, joints);
        let ankles = joints.ankle.map(|ankle| frame.world(ankle));
        let was = mover.last_hips.unwrap_or(ends);
        for hold in &mut self.hip_holds {
            if hold.bone != rig.pelvis {
                continue;
            }
            let end = usize::from(hold.end_b);
            if let Some(carry) = &mut hold.carry {
                carry.offset = subtract(ends[end], hold.home);
                carry.speed = scale(subtract(ends[end], was[end]), 1.0 / dt.max(EPSILON));
                carry.from_ankles = ankles.map(|ankle| subtract(ends[end], ankle));
            }
        }
        mover.last_hips = Some(ends);
    }

    /// Where `joints` puts each end of a fighter's pelvis standing in
    /// `frame`, its `a` end first: the pelvis's bone runs from a joint's rest
    /// gap short of the foot of the spine down to the hips (`fighter.rs`).
    fn pelvis_ends(&self, frame: &Frame, joints: &Joints) -> [Vec2; 2] {
        let gap = self.materials.point_spacing * 0.70;
        let (hips, sacrum) = (frame.world(joints.hips), frame.world(joints.sacrum));
        let up = normalized(subtract(sacrum, hips), Vec2 { x: 0.0, y: -1.0 });
        [subtract(sacrum, scale(up, gap)), hips]
    }

    /// Whether side-view fighter `body`'s hips are held now: while its body
    /// is built, and until something moves it or it goes down.
    pub(super) fn hips_held(&self, body: usize) -> bool {
        self.bodies.get(body).is_some_and(|state| {
            state.fighter.is_some()
                && state
                    .mover
                    .as_ref()
                    .is_none_or(|mover| mover.driven.is_none() && mover.down.is_none())
        })
    }

    /// Measures each settling fighter's feet as this substep begins. One
    /// whose hold has just let go is measured once more: the hold begins the
    /// substep with what it gave in the last, and takes it back.
    pub(super) fn measure_settling(&mut self) {
        self.settling = (0..self.bodies.len())
            .map(|body| {
                let rig = self.bodies[body].fighter.as_ref()?;
                let lets_go = self.hip_holds.iter().any(|hold| {
                    hold.bone == rig.pelvis
                        && (hold.impulse != Vec2::default()
                            || hold.carry.is_some_and(|carry| carry.tilt_impulse != 0.0))
                });
                (self.hips_held(body) || lets_go).then(|| self.settling_of(body, rig))
            })
            .collect();
    }

    /// Where fighter `rig`'s legs push its hips from, as the substep began:
    /// between its two hip joints.
    pub(super) fn between_hip_joints(&self, rig: &fighter::Rig) -> Vec2 {
        let seats = Side::BOTH.map(|side| {
            let joint = &self.bone_joints[rig.hinge(Hinge::Hip(side))];
            let pelvis = &self.bones[joint.a];
            joint_seat(joint, pelvis, pelvis.previous_a, pelvis.previous_b)
        });
        scale(add(seats[0], seats[1]), 0.5)
    }

    /// Fighter `body`'s feet standing on the floor, and what its legs hold up.
    fn settling_of(&self, body: usize, rig: &fighter::Rig) -> Settling {
        let feet: Vec<PlantedFoot> = Side::BOTH
            .iter()
            .filter_map(|&side| self.planted_foot(body, rig, side))
            .collect();
        let hips = self.between_hip_joints(rig);
        // All of the body but the planted legs hangs on the hips.
        let planted: Vec<usize> = feet
            .iter()
            .flat_map(|foot| {
                let s = foot.side.index();
                [rig.thighs[s], rig.shins[s], rig.feet[s]]
            })
            .collect();
        let above: f64 = (0..self.bones.len())
            .filter(|&index| self.bones[index].body as usize == body && !planted.contains(&index))
            .map(|index| {
                self.bone_pieces
                    .get(index)
                    .and_then(Option::as_ref)
                    .map_or(0.0, |piece| piece.mass)
            })
            .sum();
        // The capture point: where the centre of mass would come to rest
        // over a point it could stop on, as far ahead of it as it moves in
        // the time an upturned pendulum of its height takes to fall a
        // radian (Pratt, Carff, Drakunov and Goswami 2006). Measured from
        // the hips, so that mirror images sum alike.
        let (mut mass, mut moment, mut momentum) = (0.0, Vec2::default(), Vec2::default());
        let h = self.solver_dt.max(EPSILON);
        for point in &self.points {
            if point.body as usize != body || point.pinned || point.is_ghost() {
                continue;
            }
            mass += point.mass;
            moment = add(moment, scale(subtract(point.position, hips), point.mass));
            momentum = add(
                momentum,
                scale(subtract(point.position, point.previous), point.mass / h),
            );
        }
        for bone in &self.bones {
            if bone.body as usize != body {
                continue;
            }
            let middle = lerp(bone.a, bone.b, 0.5);
            let was = lerp(bone.previous_a, bone.previous_b, 0.5);
            mass += bone.mass;
            moment = add(moment, scale(subtract(middle, hips), bone.mass));
            momentum = add(momentum, scale(subtract(middle, was), bone.mass / h));
        }
        let (centre, speed) = (
            add(hips, scale(moment, 1.0 / mass)),
            scale(momentum, 1.0 / mass),
        );
        let height = (self.floor_y - centre.y).max(1.0);
        let capture = centre.x + speed.x * (height / self.gravity_px().max(EPSILON)).sqrt();
        // The floor presses only where a foot touches it, so a raised heel
        // bears nothing; a foot touching it at neither end yet counts both.
        let ends: Vec<f64> = feet
            .iter()
            .flat_map(|foot| {
                let contacts = self.foot_contacts(&self.foot_holds[foot.hold], true);
                let none = !contacts.iter().any(|&(_, touches)| touches);
                contacts
                    .into_iter()
                    .filter(|&(_, touches)| touches || none)
                    .map(|(at, _)| at.x)
                    .collect::<Vec<f64>>()
            })
            .collect();
        let support = (
            ends.iter().copied().fold(f64::INFINITY, f64::min),
            ends.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        );
        Settling {
            hips,
            above,
            moving: (above / mass).clamp(0.1, 1.0),
            capture,
            support,
            given: (Vec2::default(), 0.0),
            pressed: vec![(0.0, 0.0); feet.len()],
            feet,
        }
    }

    /// Fighter `body`'s foot on `side`, if it stands on the floor bearing
    /// weight: its leg not hanging limp, the foot touching the floor at one
    /// end at least, and its ankle holding the shin.
    pub(super) fn planted_foot(
        &self,
        body: usize,
        rig: &fighter::Rig,
        side: Side,
    ) -> Option<PlantedFoot> {
        let s = side.index();
        let limb = match side {
            Side::Lead => Limb::LeftLeg,
            Side::Rear => Limb::RightLeg,
        };
        if self.limp(body, limb) {
            return None;
        }
        let index = self
            .foot_holds
            .iter()
            .position(|hold| hold.bone == rig.feet[s])?;
        let hold = &self.foot_holds[index];
        if hold.lifted == [true; 2]
            || !self
                .foot_contacts(hold, true)
                .iter()
                .any(|&(_, touches)| touches)
        {
            return None;
        }
        Some(PlantedFoot {
            side,
            hold: index,
            ankle: self
                .joint_sides
                .get(rig.hinge(Hinge::Ankle(side)))?
                .as_ref()?
                .anchor(),
            foot: self.foot_pieces.get(index)?.clone()?,
            thigh: self.bone_pieces.get(rig.thighs[s])?.clone()?,
        })
    }

    /// Where the end of settling fighter `body`'s hips that its stance puts
    /// `from_ankles` from each ankle is held, over its feet standing where
    /// they are now; none for one not held, or with no foot on the floor.
    fn held_over_the_feet(&self, body: usize, from_ankles: [Vec2; 2]) -> Option<Vec2> {
        let settling = self.settling.get(body)?.as_ref()?;
        if settling.feet.is_empty() {
            return None;
        }
        let sum = settling.feet.iter().fold(Vec2::default(), |sum, foot| {
            add(sum, add(foot.ankle, from_ankles[foot.side.index()]))
        });
        let mut over = scale(sum, 1.0 / settling.feet.len() as f64);
        // Further across as the weight runs toward an edge of the feet, to
        // keep the capture point inside their ends by `CAPTURE_MARGIN`.
        let (back, front) = settling.support;
        if front > back {
            let margin = (front - back) * CAPTURE_MARGIN;
            let beyond = settling.capture - settling.capture.clamp(back + margin, front - margin);
            over.x += -beyond / settling.moving;
        }
        Some(over)
    }

    /// Holds each settling fighter's hips where its stance has them, across
    /// as a spring no harder than its feet grip, and up with the weight its
    /// legs bear, and tilted as its stance has them; or, once it is no longer
    /// held, takes back what the last substep left in the hold.
    pub(super) fn hold_settling_hips(&mut self, h: f64) {
        let newtons = self.newtons() * h;
        let half = tissue::BODY_MASS_KG / KG_PER_MASS * 0.5;
        let omega = 2.0 * PI * ACROSS_HERTZ;
        let damped = 2.0 * self.materials.hip_hold_damping_ratio;
        let (stiffness, damping) = (half * omega * omega, damped * half * omega);
        // Half the grip of the feet on all the body's weight at each end.
        let borne = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        let grip = FOOT_FRICTION * GRIP_TO_SPARE * borne * 0.5;
        let lift = UP_LIMIT * (tissue::BODY_MASS_KG * STANDARD_GRAVITY) * newtons;
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(carry) = hold.carry else {
                continue;
            };
            let body = self.bone_body(hold.bone);
            let (Some(target), Some(piece)) = (
                self.held_over_the_feet(body, carry.from_ankles),
                self.bone_pieces.get(hold.bone).cloned().flatten(),
            ) else {
                self.hip_holds[index].impulse = Vec2::default();
                continue;
            };
            let held = self.hips_held(body);
            let bone = self.bones[hold.bone];
            let (place, previous) = if hold.end_b {
                (bone.b, bone.previous_b)
            } else {
                (bone.a, bone.previous_a)
            };
            let lever = subtract(previous, piece.centre);
            let mass_x = 1.0 / (1.0 / piece.mass + lever.y * lever.y / piece.inertia);
            let speed_x = (place.x - previous.x) * (1.0 / h) - carry.speed.x;
            let across = Softness::of_stiffness(stiffness, damping, mass_x, h).impulse(
                mass_x,
                speed_x,
                previous.x - target.x,
                hold.impulse.x,
            );
            // The legs push the hips up with the weight above them, at the
            // hips, and their joints, holding the stance, keep the hips'
            // height.
            let up = if hold.end_b && self.settling[body].is_some() {
                -self.settling[body]
                    .as_ref()
                    .map_or(0.0, |settling| settling.above * self.gravity_px() * h)
            } else {
                0.0
            };
            let total = add(
                hold.impulse,
                Vec2 {
                    x: across,
                    y: up - hold.impulse.y,
                },
            );
            // Never down: the window's y runs down, so holding up is negative.
            let (grip, lift) = if held { (grip, lift) } else { (0.0, 0.0) };
            let given = Vec2 {
                x: total.x.clamp(-grip, grip),
                y: total.y.clamp(-lift, 0.0),
            };
            let impulse = subtract(given, hold.impulse);
            self.hip_holds[index].impulse = add(hold.impulse, impulse);
            self.push_piece(&piece, lever, impulse, h);
            self.push_back_on_the_feet(body, previous, impulse, 0.0, h);
        }
        self.tilt_settling_hips(h);
    }

    /// The pelvis `hold` carries by its `b` end with its flesh, as the
    /// substep began; how far it is turned past where its fighter's stance
    /// has it, in radians; and how fast it is turning past it.
    fn hip_tilt(&self, hold: &HipHold, h: f64) -> Option<(BonePiece, f64, f64)> {
        let carry = hold.carry.filter(|_| hold.end_b)?;
        let other = self
            .hip_holds
            .iter()
            .find(|other| other.bone == hold.bone && !other.end_b)?;
        let other_carry = other.carry?;
        let bone = self.bones.get(hold.bone)?;
        let piece = self.bone_pieces.get(hold.bone).cloned().flatten()?;
        // From the pelvis's `a` end to its `b` end: as the stance has it, and
        // as it lies.
        let aimed = subtract(
            add(hold.home, carry.offset),
            add(other.home, other_carry.offset),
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

    /// Keeps each settling fighter's hips tilted as its stance has them: a
    /// spring on how far the pelvis is turned from it, turning the pelvis
    /// with its flesh, whose turn comes back on the thighs.
    fn tilt_settling_hips(&mut self, h: f64) {
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let (Some(carry), Some((piece, error, speed))) = (hold.carry, self.hip_tilt(&hold, h))
            else {
                continue;
            };
            let body = self.bone_body(hold.bone);
            if self.held_over_the_feet(body, carry.from_ankles).is_none() {
                self.set_tilt_impulse(index, 0.0);
                continue;
            }
            let omega = 2.0 * PI * TILT_HERTZ;
            let stiffness = carry.tilt_inertia * omega * omega;
            let damping = 2.0 * self.materials.hip_hold_damping_ratio * carry.tilt_inertia * omega;
            let soft = Softness::of_stiffness(stiffness, damping, piece.inertia, h);
            let limit = if self.hips_held(body) {
                TILT_LIMIT * self.newton_metres() * h
            } else {
                0.0
            };
            let given = carry.tilt_impulse.clamp(-limit, limit);
            let total =
                (given + soft.impulse(piece.inertia, speed, error, given)).clamp(-limit, limit);
            self.set_tilt_impulse(index, total);
            self.turn_piece(&piece, total - given, h);
            self.push_back_on_the_feet(body, piece.centre, Vec2::default(), total - given, h);
        }
    }

    fn set_tilt_impulse(&mut self, hold: usize, impulse: f64) {
        if let Some(carry) = &mut self.hip_holds[hold].carry {
            carry.tilt_impulse = impulse;
        }
    }

    /// Begins the substep with what the hold on each settling fighter's hips
    /// gave in the last (`hold_settling_hips`).
    pub(super) fn warm_start_settling_hips(&mut self, h: f64) {
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(carry) = hold.carry.filter(|_| hold.impulse != Vec2::default()) else {
                continue;
            };
            let body = self.bone_body(hold.bone);
            let (Some(_), Some(piece)) = (
                self.held_over_the_feet(body, carry.from_ankles),
                self.bone_pieces.get(hold.bone).cloned().flatten(),
            ) else {
                self.hip_holds[index].impulse = Vec2::default();
                continue;
            };
            let bone = self.bones[hold.bone];
            let previous = if hold.end_b {
                bone.previous_b
            } else {
                bone.previous_a
            };
            self.push_piece(&piece, subtract(previous, piece.centre), hold.impulse, h);
            self.push_back_on_the_feet(body, previous, hold.impulse, 0.0, h);
        }
        for index in 0..self.hip_holds.len() {
            let hold = self.hip_holds[index];
            let Some(carry) = hold
                .carry
                .filter(|carry| hold.end_b && carry.tilt_impulse != 0.0)
            else {
                continue;
            };
            let body = self.bone_body(hold.bone);
            let (Some(_), Some(piece)) = (
                self.held_over_the_feet(body, carry.from_ankles),
                self.bone_pieces.get(hold.bone).cloned().flatten(),
            ) else {
                self.set_tilt_impulse(index, 0.0);
                continue;
            };
            self.turn_piece(&piece, carry.tilt_impulse, h);
            self.push_back_on_the_feet(body, piece.centre, Vec2::default(), carry.tilt_impulse, h);
        }
    }

    /// Gives back on settling fighter `body`'s planted feet the push `push`,
    /// an impulse over the substep `h`, that its hold gave the pelvis at
    /// `at`, and the turn `turn` it gave it. What the legs are given follows
    /// all the hold has given this substep, not each push as it comes: the
    /// hold gives its push a little at a time, warm started and then pass by
    /// pass, and each little push shared out on its own, as if it were all,
    /// put 64 N across on a lead foot bearing none of the weight.
    fn push_back_on_the_feet(&mut self, body: usize, at: Vec2, push: Vec2, turn: f64, h: f64) {
        let Some(mut settling) = self.settling.get_mut(body).and_then(Option::take) else {
            return;
        };
        // All the hold has given, as a push at the hips and a turn about
        // them.
        settling.given.0 = add(settling.given.0, push);
        settling.given.1 += turn + cross(subtract(at, settling.hips), push);
        let (push, turn) = settling.given;
        let (pushes, shares) = along_the_legs(&settling, push);
        for (index, foot) in settling.feet.iter().enumerate() {
            // Each leg presses its foot into the floor with the weight it
            // bears, and turns its thigh back against the pelvis; the push
            // across is the floor's own, which its grip gives.
            let (back, turned) = (-pushes[index].y, -turn * shares[index]);
            // Take back what the leg was given so far, and give it what all
            // the hold has given asks of it.
            let (was_back, was_turned) = settling.pressed[index];
            if back != was_back {
                let lever = subtract(foot.ankle, foot.foot.centre);
                let pressed = Vec2 {
                    x: 0.0,
                    y: back - was_back,
                };
                self.push_piece(&foot.foot, lever, pressed, h);
            }
            if turned != was_turned {
                self.turn_piece(&foot.thigh, turned - was_turned, h);
            }
            settling.pressed[index] = (back, turned);
        }
        self.settling[body] = Some(settling);
    }
}

/// How the legs standing on a settling fighter's feet share `push` on its
/// hips: each pushes along the line from its ankle to the hips, as legs
/// standing apart do; and each leg's share of the weight. A leg only pushes
/// on the floor, never pulls it: where the push across would take one to
/// pull, the legs give as much of it as they can with both pushing, and each
/// takes what is left as its share of the weight says. For each leg: the
/// push it gives the hips; and its share.
fn along_the_legs(settling: &Settling, push: Vec2) -> (Vec<Vec2>, Vec<f64>) {
    let hips = settling.hips;
    let pushes: Vec<Vec2> = match settling.feet.as_slice() {
        [first, second] => {
            let line = |foot: &PlantedFoot| {
                normalized(subtract(hips, foot.ankle), Vec2 { x: 0.0, y: -1.0 })
            };
            let (first_up, second_up) = (line(first), line(second));
            let apart = cross(first_up, second_up);
            let along = |wanted: Vec2| -> [f64; 2] {
                if apart.abs() > 1.0e-6 {
                    [
                        cross(wanted, second_up) / apart,
                        cross(first_up, wanted) / apart,
                    ]
                } else {
                    [dot(wanted, first_up) * 0.5, dot(wanted, second_up) * 0.5]
                }
            };
            let upright = along(Vec2 { x: 0.0, y: push.y });
            let all = along(push);
            // Each leg keeps at least a share of the weight it bears standing
            // still: a boxer keeps weight on both feet.
            let least = upright.map(|along| along * LEAST_LOAD);
            let pushing = |along: [f64; 2]| (0..2).all(|k| along[k] >= least[k]);
            if pushing(all) {
                vec![scale(first_up, all[0]), scale(second_up, all[1])]
            } else if upright.iter().all(|&along| along >= 0.0) {
                // As much of the push across as keeps both legs pushing.
                let most = (0..2).fold(1.0_f64, |most, k| {
                    if all[k] < least[k] && upright[k] > all[k] {
                        most.min((upright[k] - least[k]) / (upright[k] - all[k]))
                    } else {
                        most
                    }
                });
                let given = [0, 1].map(|k| upright[k] + (all[k] - upright[k]) * most);
                vec![scale(first_up, given[0]), scale(second_up, given[1])]
            } else {
                // The legs cannot share even the weight both pushing: the
                // one standing nearer under the hips takes it all.
                let mut pushes = vec![Vec2::default(); 2];
                let nearer =
                    usize::from((second.ankle.x - hips.x).abs() < (first.ankle.x - hips.x).abs());
                pushes[nearer] = push;
                pushes
            }
        }
        _ => vec![push; settling.feet.len()],
    };
    let bearing: Vec<f64> = pushes.iter().map(|push| (-push.y).max(0.0)).collect();
    let borne: f64 = bearing.iter().sum();
    let shares: Vec<f64> = if borne > EPSILON {
        bearing.iter().map(|bears| bears / borne).collect()
    } else {
        vec![1.0 / settling.feet.len().max(1) as f64; settling.feet.len()]
    };
    let left = pushes.iter().fold(push, |left, &leg| subtract(left, leg));
    let pushes = pushes
        .iter()
        .zip(&shares)
        .map(|(&leg, &share)| add(leg, scale(left, share)))
        .collect();
    (pushes, shares)
}
