//! A foot that bends at its toes (`Materials::fighter_toes`).
//!
//! A side-view fighter's foot was one stiff piece standing on the two ends
//! of its bone, the heel and a ball that lay almost at the foot's tip, 0.86
//! of its length from the back of the heel where a person's toes turn at
//! 0.72. A person rolls over the ball of the foot as the heel rises, the
//! toes staying flat on the floor; the stiff foot could only tip up onto its
//! tip, with a longer lever for the calf to lift the body over. A movement
//! AI stepping the fighter forward stood its rear ankle at its toes-up stop
//! on a third of its steps and pushed down with all the ankle's strength on
//! a fifth (`training::JointUse`, `play_check --hold-move advance`).
//!
//! With toes, the foot's bone ends a joint's gap short of the ball, a bone
//! for the toes runs on from the ball to near the foot's tip in the same
//! flesh, as the hand's runs on from the forearm's, and a joint at the ball
//! turns them. The floor bears the foot at its heel and at the ball, the
//! point the toes turn about (`FootHold::ball`), and the toes at their tip
//! (`ToeHold`), each gripping by how hard the floor bears it, so a foot
//! whose heel rises turns about its ball while its toes stay down and press.
//!
//! The joint turns up 60 degrees and down 30: the big toe's joint turns up
//! about 42 degrees in walking and 58 in a full heel raise (Nawoczenski,
//! Baumhauer and Umberger 1999). Its muscles are a soft spring and a weak
//! pull: the toes' flexors give 6 to 14 N m at their hardest (Goldmann and
//! Brueggemann 2012), and walkers given passive toes did best with a spring
//! of 25 to 57 N m a radian (Falisse et al. 2022; Cho et al. 2025). Every
//! comparison found of a walker with and without toes had the toes walk
//! faster or with less effort (the project's notes list them).
//!
//! No move of the fighter's own turns the toes: they hang straight on their
//! spring, and a movement AI turns them past that as it turns every other
//! joint (`mover::Driven::toes`).

use super::body::DRIVE_DAMPING_TIME;
use super::soft::Softness;
use super::stance::{FOOT_FRICTION, SOLE_HOLDS};
use super::*;

/// How far the toes turn up on the foot, and how far they curl down, from
/// straight, in radians.
pub(super) const TOES_UP: f64 = 1.05;
pub(super) const TOES_DOWN: f64 = 0.52;

/// How strongly the muscles and the sole's tendon across the toes' joint
/// turn it at most, in newton metres, and how stiffly they hold it, in
/// newton metres a radian: as stiff as every other joint of a limb, pulling
/// its hardest a quarter of a radian from its aim (`fighter::hinge_drive`).
const TOE_STRENGTH: f64 = 10.0;
const TOE_STIFFNESS: f64 = TOE_STRENGTH / 0.25;

/// How thick the toes' bone is, in pixels (the foot's is 4).
pub(super) const TOE_BONE_RADIUS: f64 = 3.0;

/// What the toes' bones weigh of a foot's (`tissue.rs` weighs a foot's bones
/// together): the toes' bones are about a sixth of a foot's bone.
pub(super) const TOE_BONE_SHARE: f64 = 1.0 / 6.0;

/// The muscles across a toe joint of the leg `limb`.
pub(super) fn drive(limb: Limb) -> JointDrive {
    JointDrive {
        stiffness: TOE_STIFFNESS,
        damping: TOE_STIFFNESS * DRIVE_DAMPING_TIME,
        max_torque: TOE_STRENGTH,
        limb,
        aim: 0.0,
        swing: 0.0,
        swing_speed: 0.0,
        rise: 0.0,
        muscles: Default::default(),
        each_way: None,
        ..JointDrive::default()
    }
}

/// A fighter's toes, by their places in the world's lists, the lead side's
/// first (`fighter::Rig::toes`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Toes {
    pub(super) bones: [usize; 2],
    pub(super) joints: [usize; 2],
}

/// The toes of a foot on the floor (`FootHold::toes`): the floor bears their
/// tip up where it sinks below the pressed flesh under it
/// (`BoneSegment::sole`), never pulls it down, and grips it by how hard it
/// bears it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToeHold {
    /// The toes' bone, whose `b` end is their tip.
    pub bone: usize,
    /// Where along the floor the tip stands.
    pub planted: f64,
    /// The impulse the floor gave the tip last substep, which warm starts
    /// the next, and the most it let the tip be pushed across with: its
    /// grip, 0 off the floor.
    pub impulse: Vec2,
    pub grip: f64,
}

impl FootHold {
    /// The floor lets go of the foot's toes.
    pub(super) fn let_toes_go(&mut self) {
        if let Some(toes) = &mut self.toes {
            toes.impulse = Vec2::default();
            toes.grip = 0.0;
        }
    }
}

impl World {
    /// Gives the foot whose bone is `foot`, already planted
    /// (`World::plant_foot`), its toes, whose bone is `toes`: the floor
    /// bears the foot at the point the toes turn about, which rests
    /// `ball_up` pixels above the floor before the sole is pressed, and the
    /// toes at their tip.
    pub(super) fn plant_toes(&mut self, foot: usize, toes: usize, ball_up: f64) {
        let (Some(foot_bone), Some(toe_bone)) =
            (self.bones.get(foot).copied(), self.bones.get(toes).copied())
        else {
            return;
        };
        let floor_y = self.floor_y;
        for hold in &mut self.foot_holds {
            if hold.bone != foot {
                continue;
            }
            hold.ball_reach = distance(foot_bone.b, toe_bone.a);
            hold.planted[1] = Vec2 {
                x: hold.ball(foot_bone.a, foot_bone.b).x,
                y: floor_y - ball_up,
            };
            hold.toes = Some(ToeHold {
                bone: toes,
                planted: toe_bone.b.x,
                impulse: Vec2::default(),
                grip: 0.0,
            });
        }
    }

    /// The toes' bone and the flesh held to it, as one piece, if the toes of
    /// the foot hold `index` are whole.
    fn toes_piece(&self, index: usize) -> Option<(ToeHold, sides::BonePiece)> {
        let toes = self.foot_holds.get(index)?.toes?;
        let bone = self.bones.get(toes.bone)?;
        if bone.pinned || bone.fractured || bone.splinter {
            return None;
        }
        let piece = self.bone_pieces.get(toes.bone)?.clone()?;
        Some((toes, piece))
    }

    /// The floor holds the tip of the toes of the standing foot whose hold
    /// is `index` (`solve_foot_holds`), as it holds an end of a foot that
    /// grips by the floor's push (`Materials::feet_grip_by_floor`): up where
    /// the tip sinks below its pressed sole, never down, and across no
    /// harder than its grip, `Materials::floor_grip` of the push up; pushed
    /// across harder, the tip slides and stands where it ends up. A tip
    /// clear of the floor is given nothing, and what the warm start gave it
    /// is taken back.
    pub(super) fn solve_toe_hold(&mut self, index: usize, h: f64) {
        let Some((toes, piece)) = self.toes_piece(index) else {
            if let Some(hold) = self.foot_holds.get_mut(index) {
                hold.let_toes_go();
            }
            return;
        };
        let bone = self.bones[toes.bone];
        let (place, previous) = (bone.b, bone.previous_b);
        let given = toes.impulse;
        let error = Vec2 {
            x: previous.x - toes.planted,
            y: previous.y - (self.floor_y - bone.sole),
        };
        let speed = scale(subtract(place, previous), 1.0 / h);
        // How hard the toes, bone and flesh, are to move at their tip, each
        // way.
        let lever = subtract(previous, piece.centre);
        let mass_x = 1.0 / (1.0 / piece.mass + lever.y * lever.y / piece.inertia);
        let mass_y = 1.0 / self.give_to_floor(&piece, previous);
        let (stiffness, damping) = self.foot_hold_spring();
        let soft_x = Softness::of_stiffness(stiffness, damping, mass_x, h);
        let soft_y = Softness::of_stiffness(stiffness, damping, mass_y, h);
        let pull = Vec2 {
            x: given.x + soft_x.impulse(mass_x, speed.x, error.x, given.x),
            y: given.y + soft_y.impulse(mass_y, speed.y, error.y, given.y),
        };
        // The body's weight, as an impulse over the substep.
        let weight = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        let up = pull.y.clamp(-SOLE_HOLDS * weight, 0.0);
        let grip = if self.materials.feet_grip_by_floor {
            self.materials.floor_grip
        } else {
            FOOT_FRICTION
        };
        let friction = grip * (-up).max(0.0);
        let total = Vec2 {
            x: pull.x.clamp(-friction, friction),
            y: up,
        };
        if let Some(state) = self.foot_holds[index].toes.as_mut() {
            state.impulse = total;
            state.grip = friction;
            if pull.x.abs() > friction {
                state.planted = previous.x;
            }
        }
        self.push_from_floor(&piece, previous, subtract(total, given), h);
    }

    /// Gives the toes of the foot hold `index` the impulse the floor ended
    /// the last substep with (`warm_start_foot_holds`).
    pub(super) fn warm_start_toe_hold(&mut self, index: usize, h: f64) {
        let Some((toes, piece)) = self.toes_piece(index) else {
            return;
        };
        if toes.impulse == Vec2::default() {
            return;
        }
        let previous = self.bones[toes.bone].previous_b;
        self.push_from_floor(&piece, previous, toes.impulse, h);
    }

    /// Lets the foot whose bone is `foot`, already planted, rest on its heel
    /// `rise` pixels above its ball (`Materials::feet_rest_flat`,
    /// `FootHold::heel_rest`).
    pub(super) fn rest_heel(&mut self, foot: usize, rise: f64) {
        for hold in &mut self.foot_holds {
            if hold.bone == foot {
                hold.heel_rest = rise;
            }
        }
    }

    /// The places the foot `hold` holds stands on the floor by, and whether
    /// each touches it, by the measure the floor holds a foot by
    /// (`ends_on_floor`): the two ends of its bone, or, on a foot that
    /// bends at its toes, its heel, its ball, and its toes' tip. `began`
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
        let ends = [a, hold.ball(a, b)];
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

    /// Whether joint `index` is a fighter's toes'.
    pub(super) fn toe_joint(&self, index: usize) -> bool {
        self.bodies.iter().any(|state| {
            state
                .fighter
                .as_ref()
                .and_then(|rig| rig.toes)
                .is_some_and(|toes| toes.joints.contains(&index))
        })
    }

    /// How far each of fighter `body`'s toe joints is turned from straight,
    /// in radians, up positive, the lead foot's first; `None` for a body
    /// with no toes.
    pub fn toe_turns(&self, body: usize) -> Option<[f64; 2]> {
        let rig = self.bodies.get(body)?.fighter.as_ref()?;
        let toes = rig.toes?;
        let facing = self.fighter_frame(body)?.facing;
        Some(toes.joints.map(|index| {
            let joint = &self.bone_joints[index];
            let turn = wrap_angle(
                bone_angle(self.bones[joint.b])
                    - bone_angle(self.bones[joint.a])
                    - joint.rest_angle,
            );
            // The window's angles run the other way from the figure's for a
            // fighter facing right.
            -facing * turn
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::fighter::create_side_fighter_in;
    use super::super::mover::Driven;
    use super::*;
    use crate::profile;
    use crate::scenarios::SCENARIO_WIDTH;

    /// A fighter as a movement AI's is built (`training::Env::new`), with
    /// toes or with the game's stiff feet, its hips held as the game holds
    /// them.
    fn fighter(with_toes: bool) -> World {
        fighter_resting(with_toes, false)
    }

    /// That fighter, its feet resting flat on heel and ball or, as the
    /// game's do, on the ball alone (`Materials::feet_rest_flat`).
    fn fighter_resting(with_toes: bool, flat: bool) -> World {
        let materials = Materials {
            reuse_soft_work: true,
            feet_grip_by_floor: true,
            floor_grip: 0.9,
            fighter_toes: with_toes,
            feet_rest_flat: flat,
            ..Materials::default()
        };
        let mut world = create_side_fighter_in(crate::world_frame(), materials);
        let dt = world.materials.fixed_dt;
        for _ in 0..60 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world
    }

    /// One line a foot: how high its heel, its ball, and its toes' tip
    /// stand above the floor, how far its ankle and its toes are turned,
    /// and how hard the floor bore each of the three on the last substep.
    fn foot_lines(world: &World) -> Vec<String> {
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let floor = world.floor_y();
        let cm = world.mm_per_px() * 0.1;
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        let newtons = world.newtons() * h;
        let toe_turns = world.toe_turns(0);
        (0..2)
            .map(|side| {
                let foot = world.bones[rig.feet[side]];
                let hold = world
                    .foot_holds
                    .iter()
                    .find(|hold| hold.bone == rig.feet[side])
                    .expect("the foot's hold");
                let ball = hold.ball(foot.a, foot.b);
                let ankle = world
                    .joint_turn(rig.hinge(profile::Hinge::Ankle(profile::Side::BOTH[side])))
                    .unwrap_or(0.0);
                let mut line = format!(
                    "{} foot: heel {:.1} cm up, ball {:.1}; ankle turned {:+.0} deg; the floor bore \
                     the heel with {:.0} N, the ball {:.0}",
                    ["lead", "rear"][side],
                    (floor - foot.a.y) * cm,
                    (floor - ball.y) * cm,
                    ankle.to_degrees(),
                    -hold.impulse[0].y / newtons,
                    -hold.impulse[1].y / newtons,
                );
                if let (Some(toes), Some(turns), Some(held)) = (rig.toes, toe_turns, hold.toes) {
                    let bone = world.bones[toes.bones[side]];
                    // The toes' bone with its share of the flesh held to it
                    // (`sides::share_of`), as the joints move it.
                    let flesh: f64 = world
                        .points
                        .iter()
                        .zip(&world.point_holds)
                        .map(|(point, hold)| {
                            (0..2)
                                .filter(|&slot| hold.posture.bones[slot] == toes.bones[side])
                                .map(|slot| point.mass * sides::share_of(hold.posture.weights[slot]))
                                .sum::<f64>()
                        })
                        .sum();
                    line.push_str(&format!(
                        ", the toes' tip {:.0}; the tip {:.1} cm up, the toes bent {:+.0} deg up, \
                         their muscles pressing them down with {:+.1} N m; the toes weigh {:.0} g \
                         with their flesh",
                        -held.impulse.y / newtons,
                        (floor - bone.b.y) * cm,
                        turns[side].to_degrees(),
                        // Pressing the toes down is positive in the window's
                        // angles for a fighter facing right.
                        world.bone_joints[toes.joints[side]].drive_impulse
                            / (world.newton_metres() * h),
                        (bone.mass + flesh) * soft::KG_PER_MASS * 1000.0,
                    ));
                }
                line
            })
            .collect()
    }

    /// Prints how a fighter stands on stiff feet, on feet that bend at the
    /// toes, and on such feet resting flat on heel and ball
    /// (`Materials::feet_rest_flat`), and how each rises onto the balls of
    /// its feet, its hips held as the game holds them and its heels raised
    /// by its pose (`cargo test --release --lib print_toes -- --ignored
    /// --nocapture`); `RP_DRAW=FILE` writes the moments for
    /// `tools/draw_moment.py`, the stiff feet's steps numbered from 0, the
    /// toes' from 1000, and the flat-resting feet's from 2000.
    #[test]
    #[ignore = "prints how the toes stand and bend; run with --ignored --nocapture"]
    fn print_toes() {
        let draw = std::env::var("RP_DRAW").ok();
        if let Some(path) = &draw {
            std::fs::write(path, "").expect("RP_DRAW names a file to write");
        }
        for (kind, (name, with_toes, flat)) in [
            ("stiff feet", false, false),
            ("feet that bend at the toes", true, false),
            ("feet that bend at the toes and rest flat", true, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut world = fighter_resting(with_toes, flat);
            println!("{name}:");
            for line in foot_lines(&world) {
                println!("  standing: {line}");
            }
            // Up onto the balls of both feet over a second, held there for
            // half a second: the pose pitches the feet and lifts the hips
            // with the ankles.
            let dt = world.materials.fixed_dt;
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            for step in 0..90 {
                let raised = (step as f64 / 60.0).min(1.0);
                let pitch = 0.6 * raised * raised * (3.0 - 2.0 * raised);
                let mut pose = profile::stance();
                for foot in &mut pose.feet {
                    foot.pitch += pitch;
                }
                pose.hips.1 += 0.066 * libm::sin(pitch);
                if let Some(mover) = world.bodies[0].mover.as_mut() {
                    mover.driven = Some(Driven {
                        pose,
                        turns: [0.0; 16],
                        toes: [0.0; 2],
                        trunk: None,
                    });
                }
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                if step % 30 == 29 {
                    for line in foot_lines(&world) {
                        println!("  heels raised {:.0} deg: {line}", pitch.to_degrees());
                    }
                }
                if let Some(path) = &draw {
                    use std::io::Write as _;
                    let mut file = std::fs::OpenOptions::new()
                        .append(true)
                        .open(path)
                        .expect("RP_DRAW names a file to write");
                    let numbered = step + 1000 * kind;
                    writeln!(
                        file,
                        "{}",
                        super::super::folded_joints::moment_json(&world, numbered, rig.feet[1])
                    )
                    .expect("write the moment");
                }
            }
        }
    }

    /// Raises `world`'s fighter onto the balls of its feet over a second,
    /// its pose pitching both feet `pitch` radians and lifting its hips
    /// with its ankles, and holds it there half a second.
    fn raise_heels(world: &mut World, pitch: f64) {
        let dt = world.materials.fixed_dt;
        for step in 0..90 {
            let raised = (step as f64 / 60.0).min(1.0);
            let pitch = pitch * raised * raised * (3.0 - 2.0 * raised);
            let mut pose = profile::stance();
            for foot in &mut pose.feet {
                foot.pitch += pitch;
            }
            pose.hips.1 += 0.066 * libm::sin(pitch);
            if let Some(mover) = world.bodies[0].mover.as_mut() {
                mover.driven = Some(Driven {
                    pose,
                    turns: [0.0; 16],
                    toes: [0.0; 2],
                    trunk: None,
                });
            }
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
    }

    /// A fighter built without toes has none: its feet are one bone each,
    /// held by the floor at that bone's two ends, as the game's are.
    #[test]
    fn a_fighter_built_without_toes_has_stiff_feet() {
        let (stiff, bending) = (fighter(false), fighter(true));
        let rig = stiff.bodies[0].fighter.clone().expect("a fighter");
        assert!(rig.toes.is_none() && stiff.toe_turns(0).is_none());
        assert!(stiff
            .foot_holds
            .iter()
            .all(|hold| hold.ball_reach == 0.0 && hold.toes.is_none()));
        // Two bones and two joints more with toes, in the same flesh.
        assert_eq!(bending.bones.len(), stiff.bones.len() + 2);
        assert_eq!(bending.bone_joints.len(), stiff.bone_joints.len() + 2);
        assert_eq!(bending.points.len(), stiff.points.len());
        let foot = stiff.bones[rig.feet[0]];
        for hold in &stiff.foot_holds {
            assert_eq!(hold.ball(foot.a, foot.b), foot.b);
        }
    }

    /// Standing, a fighter's toes lie on the floor nearly straight: the
    /// lead foot's, flat on its sole, within a few degrees of straight, and
    /// the rear foot's, its heel raised by the stance, bent up about as far
    /// as the foot is pitched, pressing the floor.
    #[test]
    fn a_standing_fighters_toes_lie_on_the_floor() {
        let world = fighter(true);
        let turns = world.toe_turns(0).expect("its toes");
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let toes = rig.toes.expect("its toes");
        let cm = world.mm_per_px() * 0.1;
        assert!(
            turns[0].abs() < 0.2 && (0.1..0.5).contains(&turns[1]),
            "standing, the toes are bent {:.0} and {:.0} deg up",
            turns[0].to_degrees(),
            turns[1].to_degrees()
        );
        for side in 0..2 {
            let tip = (world.floor_y() - world.bones[toes.bones[side]].b.y) * cm;
            assert!(
                (0.5..2.5).contains(&tip),
                "standing, a foot's toes' tip is {tip:.1} cm above the floor"
            );
        }
        let held = world.foot_holds.iter().filter_map(|hold| hold.toes);
        assert!(
            held.clone().count() == 2 && held.clone().all(|toes| toes.impulse.y <= 0.0),
            "the floor pulls no toes down"
        );
        assert!(
            held.map(|toes| toes.grip).sum::<f64>() > 0.0,
            "the floor bears the toes of a standing fighter"
        );
    }

    /// As a fighter rises onto the balls of its feet, the toes of the foot
    /// that bears it stay down on the floor and bend at the ball, where a
    /// stiff foot tips up onto its tip: the heel rises, the toes' tip stays
    /// within their flesh's thickness of the floor, and they bend up by
    /// tens of degrees, inside their range.
    #[test]
    fn toes_stay_down_as_the_heel_rises() {
        let mut world = fighter(true);
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let toes = rig.toes.expect("its toes");
        let cm = world.mm_per_px() * 0.1;
        let heel_before = (world.floor_y() - world.bones[rig.feet[1]].a.y) * cm;
        raise_heels(&mut world, 0.6);
        let turns = world.toe_turns(0).expect("its toes");
        let heel = (world.floor_y() - world.bones[rig.feet[1]].a.y) * cm;
        let tip = (world.floor_y() - world.bones[toes.bones[1]].b.y) * cm;
        assert!(
            heel > heel_before + 3.0,
            "the rear heel rose from {heel_before:.1} to {heel:.1} cm"
        );
        assert!(
            tip < 2.5,
            "the rear toes' tip stands {tip:.1} cm above the floor"
        );
        assert!(
            turns[1] > 0.5 && turns[1] < TOES_UP + 0.1,
            "the rear toes are bent {:.0} deg up",
            turns[1].to_degrees()
        );
        assert!(world
            .points
            .iter()
            .all(|point| point.position.x.is_finite() && point.position.y.is_finite()));
    }

    /// Two fighters whose feet bend at the toes stand as mirror images of
    /// each other and stay so through a second, both with their hips held
    /// as the game holds them and standing on their own as a movement AI's
    /// fighter does: the second's toes are the first's mirrored, their
    /// holds on the floor with them, and the legs that carry the hips count
    /// a foot resting on its toes as standing (`foot_contacts`). Counted by
    /// the ends of its bone alone, a rear foot on its toes was not, each
    /// fighter stood on one foot as its legs saw it, and the two were 6 px
    /// off mirror images within three steps.
    #[test]
    fn fighters_with_toes_stay_mirror_images() {
        for on_their_own in [false, true] {
            let materials = Materials {
                fighter_toes: true,
                ..Materials::default()
            };
            let mut world = super::super::fighter::create_side_fighters(materials);
            assert_eq!(world.body_count(), 2);
            if on_their_own {
                world.materials.carry_strength = 0.0;
                world.materials.feet_grip_by_floor = true;
            }
            let dt = world.materials.fixed_dt;
            for _ in 0..60 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            }
            let middle = SCENARIO_WIDTH * 0.5;
            let half = world.points.len() / 2;
            let uneven = (0..half)
                .map(|index| {
                    let (a, b) = (
                        world.points[index].position,
                        world.points[half + index].position,
                    );
                    (a.x + b.x - 2.0 * middle).abs().max((a.y - b.y).abs())
                })
                .fold(0.0, f64::max);
            assert!(
                uneven < 1.0e-6,
                "two fighters with toes stood {uneven:.2e} px off mirror images (on their own: {on_their_own})"
            );
            let turns = [world.toe_turns(0), world.toe_turns(1)].map(|turns| turns.expect("toes"));
            for side in 0..2 {
                assert!(
                    (turns[0][side] - turns[1][side]).abs() < 1.0e-9,
                    "the fighters' toes are bent {:?} and {:?}",
                    turns[0],
                    turns[1]
                );
            }
        }
    }

    /// The legs that carry a fighter's hips count both its feet as standing
    /// while it stands in its stance on feet that bend at the toes, its
    /// rear foot resting on its ball and its toes with the heel raised.
    #[test]
    fn a_foot_resting_on_its_toes_stands() {
        let world = fighter(true);
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        for foot in rig.feet {
            assert!(
                world.foot_on_floor(foot),
                "a foot of a standing fighter is off the floor"
            );
        }
        assert_eq!(
            world.balance_reports[0].planted, [true; 2],
            "the legs count a foot of a standing fighter as off the floor"
        );
    }

    /// A foot built to rest flat bears on its heel as well as its ball where
    /// it stands flat, as a fighter's lead foot does in its stance, on stiff
    /// feet and on feet with toes; one built as the game's bears nothing on
    /// its heel, whose end of the bone hangs above where the floor would
    /// bear it.
    #[test]
    fn a_foot_resting_flat_bears_on_its_heel() {
        let heel_and_ball = |world: &World| {
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            let h = world.materials.fixed_dt / world.materials.substeps as f64;
            let newtons = world.newtons() * h;
            let hold = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[0])
                .expect("the lead foot's hold");
            (-hold.impulse[0].y / newtons, -hold.impulse[1].y / newtons)
        };
        for with_toes in [false, true] {
            let (heel, ball) = heel_and_ball(&fighter_resting(with_toes, true));
            assert!(
                heel > 50.0 && ball > 50.0,
                "resting flat, the floor bears the lead heel with {heel:.0} N and its ball with {ball:.0} (toes: {with_toes})"
            );
            let (heel, ball) = heel_and_ball(&fighter_resting(with_toes, false));
            assert!(
                heel < 1.0 && ball > 50.0,
                "resting on its ball, the floor bears the lead heel with {heel:.0} N and its ball with {ball:.0} (toes: {with_toes})"
            );
        }
    }

    /// An ankle built to pull its toes up further does, by as much, and
    /// points them down as far as before (`Materials::ankle_lift_range`).
    #[test]
    fn an_ankle_built_to_bend_further_does() {
        let built = |range: f64| {
            let materials = Materials {
                ankle_lift_range: range,
                ..Materials::default()
            };
            let world = create_side_fighter_in(crate::world_frame(), materials);
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            profile::Side::BOTH.map(|side| {
                let joint = world.bone_joints[rig.hinge(profile::Hinge::Ankle(side))];
                (joint.min_angle, joint.max_angle)
            })
        };
        let (narrow, wide) = (built(super::super::fighter::ANKLE_LIFT_RANGE), built(0.70));
        for side in 0..2 {
            // Facing right, pulling the toes up turns the foot the window's
            // negative way: the low end of the joint's range.
            let further = narrow[side].0 - wide[side].0;
            assert!(
                (further - 0.30).abs() < 1.0e-9 && narrow[side].1 == wide[side].1,
                "an ankle built for 0.70 rad turns {further:.3} rad further up than one built for 0.40"
            );
        }
    }
}
