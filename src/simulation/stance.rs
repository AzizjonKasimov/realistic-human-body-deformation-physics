//! How a body stands on its skeleton: its tissue keeps its place on the bones
//! it lies over, and the muscles across each joint hold it at the angle they are
//! aimed at, as stiffly and as strongly as a person's do.
//!
//! A joint's muscles are a spring toward the angle they are aimed at, whose torque
//! is bounded ([`JointDrive`]); the skeleton pulls with them (`one_skeleton.rs`,
//! `World::command_muscles`). Each joint's stiffness, damping, and strength come
//! from measurements of people (`fighter.rs`, `docs/INJURY_REFERENCE.md`).

use super::soft::{Softness, KG_PER_MASS};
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
    /// How far past the angle it was built at the muscles aim in the stance, in radians,
    /// so that the weight they carry leaves the joint at that angle
    /// (`fighter::stance_aim`). Where they aim it now: [`World::joint_aim`].
    pub aim: f64,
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
    /// The fastest the muscles turn the joint, in radians a second, past which they
    /// give nothing (`speed_strength`); 0 for muscles whose strength does not go
    /// with their speed.
    pub fastest: f64,
    /// How far each way's muscles are switched on, as shares of their
    /// strength, in `muscles`' order: a muscle takes time to pull and to let go
    /// (`one_skeleton::SWITCH_ON`). A fighter's start as holding its stance asks.
    pub activation: [f64; 2],
}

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
    /// The shares of their strength each way's muscles can give now, in `muscles`'
    /// order: as far as they are switched on (`activation`), and as their strength
    /// goes with how fast they shorten or stretch at the joint's `speed`, in radians
    /// a second, positive turning it as positive torque does.
    pub fn can_give(&self, speed: f64) -> [f64; 2] {
        let mut shares = self.activation;
        if self.fastest > 0.0 {
            shares[0] *= speed_strength(speed / self.fastest);
            shares[1] *= speed_strength(-speed / self.fastest);
        }
        shares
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

/// A side-view fighter's foot, and what the floor under it gave it last substep
/// (`World::note_floor_under_feet`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootHold {
    /// The foot's bone, both of whose ends stand on the floor.
    pub bone: usize,
    /// The impulse the floor gave each end last substep, its `a` end first.
    pub impulse: [Vec2; 2],
    /// The most the floor let each end be pushed across last substep, as an
    /// impulse: its grip, 0 for an end off the floor. Only the tools that
    /// print it read it.
    pub grip: [f64; 2],
    /// Whether a tool or a fist has knocked it off its footing, or its leg can bear
    /// nothing: the hold on a settling fighter's hips no longer pushes from it
    /// (`settling.rs`).
    pub(super) knocked_off: bool,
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
    /// All the impulse the floor gave the foot last substep: at its heel, at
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

/// How far above where it stands a foot may rise, in pixels, and still
/// stand on the floor: past that, it has come off it and nothing holds it
/// until it comes down again.
pub(super) const FOOT_LIFT_MARGIN: f64 = 3.0;

/// How a point's place on the skeleton lies when the substep began, how fast
/// it moves, and how hard it is to move against the point.
struct PostureHold {
    target: Vec2,
    velocity: Vec2,
    inverse_mass: f64,
    /// For each bone: its index, its weight, its `tau` and `sigma`, and one
    /// over the mass at each of its ends.
    bones: [(usize, f64, f64, f64, f64); 2],
    /// For each bone of a skeleton, how far the point's place lies from the middle
    /// of the mass it carries: the point pulls on all of that there.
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
        let slices = self.pieces_on_skeletons();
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

    /// Each bone of a skeleton with its flesh, as the skeleton moves it
    /// this substep (`side_piece`); `None` in a world with no fighter, whose flesh
    /// pulls on its bones alone.
    fn pieces_on_skeletons(&self) -> Option<Vec<Option<sides::BonePiece>>> {
        self.one_skeleton.is_some().then(|| {
            (0..self.bones.len())
                .map(|bone| self.side_piece(bone).filter(|_| self.on_skeleton(bone)))
                .collect()
        })
    }

    /// Gives every point the impulse that held it in its place last substep.
    pub(super) fn warm_start_posture(&mut self, h: f64) {
        let slices = self.pieces_on_skeletons();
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

    /// Lets go of the hips: nothing holds the body up any more, as when it is thrown
    /// or falls.
    pub fn release_hips(&mut self) {
        self.hip_holds.clear();
    }

    /// Each standing foot's bone and the flesh held to it, as one piece, as
    /// this substep begins, which the hold on a settling fighter's hips presses down
    /// (`settling.rs`). One that a tool or a fist strikes, or whose leg can bear
    /// nothing, is knocked off its footing.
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
                state.knocked_off = true;
                if let Some(toes) = &mut state.toes {
                    (toes.impulse, toes.grip) = (Vec2::default(), 0.0);
                }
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

    /// The places the foot of `hold` stands on the floor by, and whether each
    /// touches it (`ends_on_floor`), as the substep began: the two ends of its bone,
    /// and, on a whole foot, its toes' tip. A foot resting on its toes, its heel
    /// raised, has neither end of its bone down: judged by those alone, the legs
    /// that carry a fighter's hips took it for standing on one foot.
    pub(super) fn foot_contacts(&self, hold: &FootHold) -> Vec<(Vec2, bool)> {
        let Some(bone) = self.bones.get(hold.bone) else {
            return Vec::new();
        };
        let (a, b) = (bone.previous_a, bone.previous_b);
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
            let tip = toes.previous_b;
            contacts.push((tip, self.ends_on_floor(toes, [tip, tip])[0]));
        }
        contacts
    }

    /// Whether the foot whose bone is `bone` stood on the floor as the last substep
    /// began (`foot_contacts`).
    #[cfg(test)]
    pub(super) fn foot_on_floor(&self, bone: usize) -> bool {
        let hold = self.foot_holds.iter().find(|hold| hold.bone == bone);
        hold.is_some_and(|hold| (self.foot_contacts(hold).iter()).any(|&(_, touches)| touches))
    }

    /// Which of the foot bone `foot`'s ends, standing at `ends`, stand on
    /// the floor: those no more than `FOOT_LIFT_MARGIN` over where they rest.
    pub(super) fn ends_on_floor(&self, foot: &BoneSegment, ends: [Vec2; 2]) -> [bool; 2] {
        let floor = self.floor_y - foot.sole.max(foot.radius.max(1.0)) - FOOT_LIFT_MARGIN;
        ends.map(|end| end.y >= floor)
    }

    /// The most torque the muscles across `joint` give, in the engine's
    /// units: none across a broken joint or bone, less the further the joint
    /// has come out of place.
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
                world.loosen_joint(joint, 1.0);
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
