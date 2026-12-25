//! The skin and muscle that run on across a side-view fighter's joints. Each
//! part of its limbs has a sheet of flesh of its own (`fighter.rs`), like the
//! parts of an artist's mannequin, and only the skeleton joined one part to
//! the next. A sledgehammer on a raised forearm broke its bone and tore the
//! muscle off it, and the forearm's flesh, with the hand in it, slid off the
//! bone and hung in the air a forearm's length from the elbow, bare bone
//! between. A real limb's flesh is one from the shoulder to the hand and holds
//! a smashed limb together: skin tears at about 21 MPa (Ni Annaidh et al.
//! 2012, doi:10.1016/j.jmbbm.2011.08.016), so the skin round an elbow alone
//! bears about a tonne.
//!
//! So the flesh nearest each joint, in the part beyond it, hangs on the joint
//! by cords, each from a point of muscle to where the joint sits on the bone
//! before it. The part turns about that place, so no turn of the joint
//! stretches a cord: each is slack, `SLACK_MM` longer than it was built, and
//! moves nothing in a body whose limbs are whole. A cord is solved as a
//! one-sided soft constraint on its length, speculative while slack (Box2D
//! v3's distance joint's upper limit, Erin Catto, MIT).
//!
//! The joint's end of a cord pulls its bone with all that moves with it, as
//! the joints do (`sides.rs`). It pulled the bone's light line alone until
//! 2026-12-24, and the chest's line took the ribs and the breastbone fixed on
//! it along (`rib_cage.rs`) for nothing, so that a boxer in the air was pushed
//! by up to 17 N from nowhere (`from_nowhere.rs`).

use super::sides::BonePiece;
use super::soft::{bone_place, perpendicular, speed_up_bone, Softness};
use super::*;

/// How many points of muscle hang on each joint.
const CORDS: usize = 6;

/// How much farther from the joint than it was built a point gets before its
/// cord pulls, in millimetres: what skin and muscle give before they pull
/// hard, and what they are squeezed and shaken by in a brisk move, set by
/// judgement. At 20, a punch pulled the cords of its shoulder taut, which,
/// once they pulled the chest's whole weight, tore the skin off the upper arm
/// in 36 of 36 runs of hammered punch keys, against none at 40 (2026-12-24,
/// `hammering_the_punch_keys_puts_out_no_joint_and_hurts_little`).
const SLACK_MM: f64 = 40.0;

/// The hardest a cord pulls, in newtons: six share about a tonne.
const STRENGTH: f64 = 1700.0;

/// A cord from a point of a limb's flesh to the joint before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sleeve {
    /// The joint, which the cord meets where it sits on its first bone.
    pub joint: usize,
    /// The point of muscle, of the part beyond the joint.
    pub point: usize,
    /// How long the cord is when it starts to pull, in pixels.
    pub slack: f64,
    /// The impulse it pulled with last substep, which warm starts the next;
    /// never more than nothing, as it only pulls.
    pub impulse: f64,
}

/// How a cord lies when the substep began: how long, along which line from
/// the joint to its flesh, and how its joint's bone takes a pull: with all
/// that moves with it, `lever` from the middle of it, or, a bone with nothing
/// on it, by its ends.
struct SleeveLine {
    length: f64,
    normal: Vec2,
    bone: usize,
    tau: f64,
    sigma: f64,
    piece: Option<(BonePiece, Vec2)>,
    /// How hard the two ends are to move apart.
    inverse_mass: f64,
}

impl World {
    /// Hangs the flesh beyond joint `joint` on it, the body as it was built.
    pub(super) fn add_sleeve(&mut self, joint: usize) {
        let held = self.bone_joints[joint];
        let (first, second) = (self.bones[held.a], self.bones[held.b]);
        let at = joint_seat(&held, &first, first.home_a, first.home_b);
        let mut near: Vec<(f64, usize)> = (self.points.iter().enumerate())
            .filter(|(_, point)| {
                point.layer == TissueLayer::Muscle
                    && (point.body, point.sheet) == (second.body, second.sheet)
                    && !point.is_ghost()
            })
            .map(|(index, point)| (distance(point.home, at), index))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let slack = SLACK_MM / self.mm_per_px();
        self.sleeves
            .extend(near.into_iter().take(CORDS).map(|(built, point)| Sleeve {
                joint,
                point,
                slack: built + slack,
                impulse: 0.0,
            }));
    }

    fn sleeve_line(&self, sleeve: &Sleeve) -> Option<SleeveLine> {
        let joint = self.bone_joints.get(sleeve.joint)?;
        let (bone, point) = (self.bones.get(joint.a)?, self.points.get(sleeve.point)?);
        let (a, b) = bone_place(bone);
        let seat = joint_seat(joint, bone, a, b);
        let along = subtract(point.previous, seat);
        let length = hypot(along.x, along.y);
        if length <= EPSILON {
            return None;
        }
        let rest = bone.rest_length.max(EPSILON);
        let (tau, sigma) = (joint.t_a + joint.seat.x / rest, joint.seat.y / rest);
        // A pull at the joint's place moves the bone's ends by their shares
        // of it, and turns the bone by the place's distance off its line.
        let reach = (1.0 - tau).powi(2) + tau.powi(2) + 2.0 * sigma.powi(2);
        let normal = scale(along, 1.0 / length);
        let piece = (self.bone_pieces.get(joint.a).cloned().flatten())
            .filter(|_| !bone.pinned)
            .map(|piece| {
                let lever = subtract(seat, piece.centre);
                (piece, lever)
            });
        let bone_inverse = piece
            .as_ref()
            .map_or(bone.inverse_end_mass() * reach, |(piece, lever)| {
                1.0 / piece.mass + cross(*lever, normal).powi(2) / piece.inertia
            });
        Some(SleeveLine {
            length,
            normal,
            bone: joint.a,
            tau,
            sigma,
            piece,
            inverse_mass: self.inverse_masses[sleeve.point] + bone_inverse,
        })
    }

    /// Each cord pulls its flesh and its joint together once stretched past
    /// its slack, and while slack only as hard as keeps it from stretching
    /// past that within the substep; no harder than `STRENGTH`.
    pub(super) fn solve_sleeves(&mut self, h: f64) {
        let hertz = self.materials.bone_tie_hertz.min(0.25 / h);
        let softness = Softness::new(2.0 * PI * hertz, self.materials.bone_tie_damping_ratio, h);
        let most = STRENGTH * self.newtons() * h;
        for index in 0..self.sleeves.len() {
            let sleeve = self.sleeves[index];
            let Some(line) = self
                .sleeve_line(&sleeve)
                .filter(|l| l.inverse_mass > EPSILON)
            else {
                self.sleeves[index].impulse = 0.0;
                continue;
            };
            let bone = &self.bones[line.bone];
            let point = &self.points[sleeve.point];
            let (a, b) = (
                subtract(bone.a, bone.previous_a),
                subtract(bone.b, bone.previous_b),
            );
            let joint = add(
                lerp(a, b, line.tau),
                scale(perpendicular(subtract(b, a)), line.sigma),
            );
            let moved = subtract(subtract(point.position, point.previous), joint);
            let speed = dot(line.normal, moved) / h;
            let mass = 1.0 / line.inverse_mass;
            let error = line.length - sleeve.slack;
            let impulse = if error < 0.0 {
                -mass * (speed + error / h)
            } else {
                softness.impulse(mass, speed, error, sleeve.impulse)
            };
            let total = (sleeve.impulse + impulse).clamp(-most, 0.0);
            self.sleeves[index].impulse = total;
            self.pull_sleeve(&sleeve, &line, total - sleeve.impulse, h);
        }
        self.move_flesh_with_sides();
    }

    /// Gives every cord the pull it ended the last substep with.
    pub(super) fn warm_start_sleeves(&mut self, h: f64) {
        for index in 0..self.sleeves.len() {
            let sleeve = self.sleeves[index];
            if sleeve.impulse == 0.0 {
                continue;
            }
            match self.sleeve_line(&sleeve) {
                Some(line) => self.pull_sleeve(&sleeve, &line, sleeve.impulse, h),
                None => self.sleeves[index].impulse = 0.0,
            }
        }
        self.move_flesh_with_sides();
    }

    /// Gives `sleeve`'s flesh `impulse` along `line` and its joint's bone the
    /// same back.
    fn pull_sleeve(&mut self, sleeve: &Sleeve, line: &SleeveLine, impulse: f64, h: f64) {
        if impulse == 0.0 {
            return;
        }
        let push = scale(line.normal, impulse);
        let point = &mut self.points[sleeve.point];
        let change = scale(push, self.inverse_masses[sleeve.point] * h);
        point.position = add(point.position, change);
        if let Some((piece, lever)) = &line.piece {
            self.push_piece(piece, *lever, scale(push, -1.0), h);
            return;
        }
        let bone = &mut self.bones[line.bone];
        let (w, turned) = (-bone.inverse_end_mass(), perpendicular(push));
        let change_a = scale(
            add(scale(push, 1.0 - line.tau), scale(turned, line.sigma)),
            w,
        );
        let change_b = scale(
            subtract(scale(push, line.tau), scale(turned, line.sigma)),
            w,
        );
        speed_up_bone(bone, change_a, change_b, h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{Hinge, Side};
    use crate::scenarios::{Gesture, Play, Scenario, SCENARIO_WIDTH};

    /// Plays `play` on a lone boxer, looking at it after each step.
    fn watch(play: &str, mut look: impl FnMut(i32, &World)) {
        let scenario = Scenario::custom(Play::Gesture(Gesture::parse(play).expect("a gesture")));
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        for frame in 0..scenario.frames() {
            let input = scenario.input(frame, dt, crate::world_frame());
            world.step(dt, &input, SCENARIO_WIDTH);
            look(frame, &world);
        }
    }

    /// How far the nearest flesh of the part beyond joint `joint`, on sheet
    /// `sheet`, is from it.
    fn gap(world: &World, joint: usize, sheet: u8) -> f64 {
        let held = &world.bone_joints[joint];
        let first = &world.bones[held.a];
        let at = joint_seat(held, first, first.a, first.b);
        (world.points.iter())
            .filter(|point| (point.body, point.sheet) == (first.body, sheet))
            .map(|point| distance(point.position, at))
            .fold(f64::INFINITY, f64::min)
    }

    /// Every joint of the arms and legs has its cords, and none pulls while
    /// the boxer stands, is shoved over and gets up again. A punch going out
    /// stretches the flesh at its shoulder and elbow about as far as their
    /// slack, and they pull little at most.
    #[test]
    fn a_whole_body_s_sleeves_pull_only_in_a_punch_and_little() {
        let world = create_lone_boxer(Materials::default());
        assert_eq!(world.sleeves.len(), 10 * CORDS);
        let play = "fist:0.62,0.30:wait=60:jab:wait=40:cross:wait=40:down:-0.30,0.30/9:up:0.62,0.20/20:wait=200";
        let mut hardest: f64 = 0.0;
        watch(play, |frame, world| {
            let h = world.materials.fixed_dt / world.materials.substeps as f64;
            let pull = (world.sleeves.iter())
                .map(|sleeve| -sleeve.impulse / (h * world.newtons()))
                .fold(0.0, f64::max);
            let punching = world
                .fighter_doing(0)
                .is_some_and(|doing| doing.punch.is_some());
            assert!(
                pull == 0.0 || punching,
                "step {frame}: a cord pulls with {pull:.0} N, and he does not punch"
            );
            hardest = hardest.max(pull);
        });
        assert!(
            hardest < 120.0,
            "a cord pulls with {hardest:.0} N in a punch"
        );
    }

    /// Two seconds after a sledgehammer swung at his guard from `from` body
    /// heights in front of him in `frames` steps, `blows` times, each at its
    /// height and on its step: how far down each arm that has let go points, of
    /// its length, and how many blows left a piece of bone held by the flesh of
    /// another limb or of his body.
    fn after_the_guard(from: f64, frames: i32, blows: &[(f64, i32)]) -> (Vec<f64>, usize) {
        let told = super::super::on_all_cores::all_in_order(blows.len(), |index| {
            let (down, wait) = blows[index];
            let play = format!(
                "hammer:{from},{down}:wait={wait}:down:0.00,{down}/{frames}:wait=10:up:0.62,0.24/14:wait=120"
            );
            let (mut hang, mut astray) = (Vec::new(), false);
            watch(&play, |_, world| {
                let rig = world.bodies[0].fighter.as_ref().expect("a fighter");
                hang.clear();
                for side in Side::BOTH {
                    let arm = &world.bones[rig.upper_arms[side.index()]];
                    if world.limp(0, arm.limb) && !world.fighter_fallen(0) {
                        hang.push((arm.b.y - arm.a.y) / arm.rest_length);
                    }
                }
                astray = (world.bone_attachments.iter())
                    .filter(|tie| tie.holds_piece && !tie.broken)
                    .any(|tie| {
                        let by = world.point_holds[tie.point].posture.bones[0];
                        world.bones[by].limb != world.bones[tie.bone].limb
                    });
            });
            (hang, astray)
        });
        let astray = told.iter().filter(|(_, astray)| *astray).count();
        (
            told.into_iter().flat_map(|(hang, _)| hang).collect(),
            astray,
        )
    }

    /// An arm a sledgehammer has smashed as he held it before his chest hangs
    /// two seconds later, none of its pieces held by the flesh of his body
    /// behind it. Pinned to his back by them, one in seven stayed up there.
    #[test]
    fn a_smashed_arm_hangs_by_its_own_flesh() {
        let blows: Vec<(f64, i32)> = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32]
            .iter()
            .flat_map(|&down| [(down, 100), (down, 121)])
            .collect();
        let (hanging, astray) = after_the_guard(0.80, 9, &blows);
        assert_eq!(astray, 0, "a piece of an arm is held by his body");
        assert!(hanging.len() >= 6, "only {} arms let go", hanging.len());
        let up = hanging.iter().filter(|&&down| down < 0.5).count();
        assert!(
            10 * up <= hanging.len(),
            "the upper arms point down by {hanging:.2?} of their length"
        );
    }

    /// How often a smashed arm stays up, and a piece of it is held by another
    /// limb or his body, for swings at his guard from firm to as hard as they go.
    #[test]
    #[ignore = "a read-out, half a minute"]
    fn print_hanging() {
        let blows: Vec<(f64, i32)> = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32]
            .iter()
            .flat_map(|&down| (0..6).map(move |late| (down, 100 + 7 * late)))
            .collect();
        for (from, frames) in [(0.62, 12), (0.70, 10), (0.80, 9)] {
            let (hanging, astray) = after_the_guard(from, frames, &blows);
            let up = hanging.iter().filter(|&&down| down < 0.5).count();
            println!(
                "from {from} in {frames} steps: {up} of {} limp arms stay up; {astray} of {} blows leave a piece held by another limb or his body",
                hanging.len(),
                blows.len()
            );
        }
    }

    /// A sledgehammer on the raised arms breaks a forearm or both; their flesh
    /// stays at the elbows, and two seconds later an arm that has let go hangs.
    /// It slid off the bone, 10 cm from them, and with it the hand. Judged over
    /// eight blows, as the arms let go in some.
    #[test]
    fn a_broken_forearm_s_flesh_stays_at_the_elbow() {
        let blows: Vec<(f64, i32)> = [0.23, 0.24, 0.25, 0.26]
            .iter()
            .flat_map(|&down| [(down, 100), (down, 120)])
            .collect();
        let told = super::super::on_all_cores::all_in_order(blows.len(), |index| {
            let (down, wait) = blows[index];
            let play = format!(
                "hammer:0.62,{down}:wait={wait}:down:0.00,{down}/12:wait=10:up:0.62,0.24/14:wait=160"
            );
            let (mut widest, mut broken) = (0.0_f64, 0);
            let mut hang = Vec::new();
            watch(&play, |_, world| {
                let rig = world.bodies[0].fighter.as_ref().expect("a fighter");
                hang.clear();
                for side in Side::BOTH {
                    let elbow = rig.hinge(Hinge::Elbow(side));
                    let forearm = world.bones[rig.forearms[side.index()]].sheet;
                    widest = widest.max(gap(world, elbow, forearm));
                    let arm = &world.bones[rig.upper_arms[side.index()]];
                    if world.limp(0, arm.limb) && !world.fighter_fallen(0) {
                        hang.push((arm.b.y - arm.a.y) / arm.rest_length);
                    }
                }
                broken = world.bodies[0].fractures[BonePart::Forearm.index()];
            });
            (broken, widest, hang)
        });
        let cm = create_lone_boxer(Materials::default()).mm_per_px() / 10.0;
        let mut hanging = Vec::new();
        for ((down, wait), (broken, widest, hang)) in blows.iter().zip(told) {
            let blow = format!("{down} down after {wait} steps");
            assert!(broken > 0, "{blow}: no forearm broke, which shows nothing");
            let widest = widest * cm;
            assert!(widest < 6.0, "{blow}: flesh {widest:.0} cm from its elbow");
            hanging.extend(hang);
        }
        let up = hanging.iter().filter(|&&down| down < 0.5).count();
        assert!(hanging.len() >= 6, "only {} arms let go", hanging.len());
        assert!(
            10 * up <= hanging.len(),
            "the upper arms point down by {hanging:.2?} of their length"
        );
    }
}
