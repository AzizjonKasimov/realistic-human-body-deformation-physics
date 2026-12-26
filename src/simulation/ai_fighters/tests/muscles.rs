//! Whether the muscles of a fighter the AI moves give what their joints ask of
//! them (`World::solve_joint_drives`). Found with `print_leaning`'s `RP_MOVES`
//! and `tools/motion/mujoco/same_start.py` (2026-12-20, the user: "there are
//! too many falls"): the AI's hips and ankles gave half to four fifths of what
//! its aims asked, where the MuJoCo copy it practised in gave all of it, and
//! it fell forward over a lead foot that did not step.

use super::falls::{fight_input, fight_play};
use super::*;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::fighter_of;
use crate::simulation::soft::JointTurn;

/// The joints of the legs among the AI's sixteen (`Hinge::ALL`): each side's
/// hip, knee and ankle.
const LEGS: [usize; 6] = [7, 8, 9, 13, 14, 15];

/// Whether a side of the world holds a bone of the leg with these joints off
/// it by its flesh (`World::hold_limbs_off_the_sides`). The side pushes the
/// bone back once the joints and their muscles are solved, so where it does,
/// the joint ends each pass turned otherwise than its muscles worked against,
/// and what they gave tells of the side: over twelve check fights the ankles
/// gave 1.15 of what was asked on the steps, one in 200, on which a side held
/// their foot, or 0.76 with the side's push before the muscles, and 0.99 on
/// all other steps either way (2026-12-22). So those steps are measured apart,
/// by `an_ais_legs_give_it_with_their_backs_to_a_side_too`.
fn a_side_holds(world: &World, joints: [usize; 3]) -> bool {
    joints.iter().any(|&joint| {
        let joint = world.bone_joints[joint];
        [joint.a, joint.b].iter().any(|&bone| {
            let bone = world.bones[bone];
            let leg = matches!(bone.part, BonePart::Thigh | BonePart::Shin | BonePart::Foot);
            let keeps = WORLD_SIDE_MARGIN + bone.flesh + 1.0;
            let (least, most) = (bone.a.x.min(bone.b.x), bone.a.x.max(bone.b.x));
            leg && (least < keeps || most > crate::scenarios::SCENARIO_WIDTH - keeps)
        })
    })
}

/// How much of what their springs and damping asked two fighters' leg muscles
/// gave, each joint together with its other side's: hips, knees, ankles.
#[derive(Clone, Copy, Default)]
struct Given {
    together: [f64; 3],
    squares: [f64; 3],
    /// Over how many steps of a joint.
    steps: [usize; 3],
}

impl Given {
    fn add(&mut self, other: &Given) {
        for kind in 0..3 {
            self.together[kind] += other.together[kind];
            self.squares[kind] += other.squares[kind];
            self.steps[kind] += other.steps[kind];
        }
    }

    /// The share that fits all the steps best, so that the steps that asked
    /// for the most count the most.
    fn share(&self) -> [f64; 3] {
        [0, 1, 2].map(|kind| self.together[kind] / self.squares[kind].max(1e-9))
    }
}

/// What the leg muscles gave of what they were asked while `world` played
/// `steps` steps of `input`, from its second second on: on the steps on which
/// no side of the world held the joint's leg, and on those on which one did
/// (`a_side_holds`). Only where a joint hardly turned and was asked for less
/// than its strength, so that neither its speed nor its strength held it
/// back.
fn given_of_asked(
    mut world: World,
    steps: usize,
    input: impl Fn(usize) -> InputState,
) -> [Given; 2] {
    let newton_metres = world.newton_metres();
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let dt = world.materials.fixed_dt;
    let mut measured = [Given::default(); 2];
    for index in 0..steps {
        world.step(dt, &input(index), crate::scenarios::SCENARIO_WIDTH);
        for body in (0..2).filter(|&body| index >= 60 && world.ai_moving(body)) {
            let (rig, _) = fighter_of(&world, body);
            let held = [0, 3]
                .map(|leg| a_side_holds(&world, [0, 1, 2].map(|at| rig.hinges[LEGS[leg + at]])));
            for (leg, &place) in LEGS.iter().enumerate() {
                let joint = world.bone_joints[rig.hinges[place]];
                let turn = JointTurn::of(&joint, &world.bones);
                let angle =
                    wrap_angle(turn.angle - joint.rest_angle - joint.drive.aim - joint.drive.swing);
                let speed = turn.speed(&world.bones, h);
                let asked = -(joint.drive.stiffness * angle
                    + joint.drive.damping * (speed - joint.drive.swing_speed));
                let given = joint.drive_impulse / (newton_metres * h);
                if speed.abs() < 0.3 && asked.abs() < 0.6 * joint.drive.max_torque {
                    let of = &mut measured[usize::from(held[leg / 3])];
                    of.together[leg % 3] += asked * given;
                    of.squares[leg % 3] += asked * asked;
                    of.steps[leg % 3] += 1;
                }
            }
        }
    }
    measured
}

/// `given_of_asked` of two fighters whose hips start `spacing` body heights
/// apart, far enough to stand near the world's sides, and who step back
/// against them every second and a half for six seconds.
fn backed_to_the_sides(spacing: f64) -> [Given; 2] {
    given_of_asked(fighters_at(spacing), 360, |index| {
        let mut input = InputState::default();
        if index % 90 == 30 {
            input.moves[0] = Some((0, Move::StepOut));
            input.moves[1] = Some((1, Move::StepOut));
        }
        input
    })
}

/// `given_of_asked` in the first eleven seconds of random fight `seed`, on the
/// steps on which no side of the world held the leg.
fn given_in_fight(seed: u64) -> Given {
    let (_, _, fight) = fight_play(seed, 660);
    let [given, _] = given_of_asked(fighters(), 660, |index| fight_input(&fight, index));
    given
}

/// Prints what the legs of the fighters the AI moves gave of what its aims
/// asked of them, fight by fight and together, to tell a change of the body
/// from the chance of one fight (`cargo test --release --lib print_legs_given
/// -- --ignored --nocapture`, `RP_SEEDS=FROM-TO` for the fights, 1 to 24 if
/// not, `RP_AIS` and `RP_SET` as every read-out).
#[test]
#[ignore = "prints what the legs give of what they are asked; run with --ignored --nocapture"]
fn print_legs_given() {
    let (from, to) = std::env::var("RP_SEEDS").map_or((1, 24), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let seeds: Vec<u64> = (from..=to).collect();
    let fights = all_in_order(seeds.len(), |at| given_in_fight(seeds[at]));
    println!("hips, knees, ankles gave, of what was asked, on so many steps:");
    let mut all = Given::default();
    for (seed, given) in seeds.iter().zip(&fights) {
        println!("  fight {seed}: {:.2?} on {:?}", given.share(), given.steps);
        all.add(given);
    }
    println!("together: {:.3?} on {:?}", all.share(), all.steps);
}

/// The AI's legs give what their aims ask of them, as the MuJoCo copy's do;
/// switched on only as far as one more round of the solver would bring them,
/// the hips and the ankles gave much less. Judged from eight fights together:
/// 48 together gave 0.93 to 0.95 at each joint on two sound bodies, and one
/// alone 0.73 to 1.08 (`print_legs_given`, 2026-12-26).
#[test]
fn an_ais_legs_give_what_they_are_asked() {
    let mut given = Given::default();
    for fight in all_in_order(8, |at| given_in_fight(1 + at as u64)) {
        given.add(&fight);
    }
    let (share, steps) = (given.share(), given.steps);
    println!("hips, knees, ankles gave {share:.2?} of what was asked on {steps:?} steps");
    for ((name, share), steps) in ["hips", "knees", "ankles"].iter().zip(share).zip(steps) {
        assert!(
            steps >= 60,
            "the {name} were measured on {steps} steps only"
        );
        assert!(
            (0.85..1.1).contains(&share),
            "the {name} gave {share:.2} of what they were asked"
        );
    }
}

/// With its back to a side of the world too, where the side holds a foot and
/// pushes it as the muscles turn it, an AI's legs give near what they are
/// asked. The limit above is wider than in the open for that push: over nine
/// such plays the ankles gave 1.06, and one play alone up to 1.23. Without the
/// fix the first test is for, three gave 1.29 at the ankles and 0.80 at the
/// knees (2026-12-22). Nine plays since 2026-12-23, when the AI on whole feet
/// stood with its hips off the sides on most steps of the first three, and
/// twelve since 2026-12-24, when the hips of the AI that moves its toes were
/// held on 59 steps of nine.
#[test]
fn an_ais_legs_give_it_with_their_backs_to_a_side_too() {
    let mut held = Given::default();
    for play in all_in_order(12, |at| backed_to_the_sides(1.4 + 0.05 * at as f64)) {
        held.add(&play[1]);
    }
    let (share, steps) = (held.share(), held.steps);
    println!("hips, knees, ankles gave {share:.2?} of what was asked on {steps:?} steps");
    for ((name, share), steps) in ["hips", "knees", "ankles"].iter().zip(share).zip(steps) {
        assert!(steps >= 60, "a side held the {name} on {steps} steps only");
        assert!(
            (0.85..1.2).contains(&share),
            "the {name} gave {share:.2} of what they were asked"
        );
    }
}

/// How a foot stands as an ankle is measured: off the floor, borne by its heel
/// too, or on its front alone.
const STANDS: [&str; 3] = ["off the floor", "its heel down", "on its front alone"];

/// What one kind of foot's ankles gave of what they were asked, and what each
/// phase of the solver that runs once the muscles have pulled turned them by
/// then, against the damping, as shares of what was asked.
#[derive(Clone, Default)]
struct Ankles {
    together: f64,
    squares: f64,
    steps: usize,
    after: Vec<(&'static str, f64)>,
}

impl Ankles {
    fn took(&mut self, phase: &'static str, by: f64) {
        match self.after.iter_mut().find(|(name, _)| *name == phase) {
            Some((_, sum)) => *sum += by,
            None => self.after.push((phase, by)),
        }
    }

    fn add(&mut self, other: &Ankles) {
        self.together += other.together;
        self.squares += other.squares;
        self.steps += other.steps;
        for &(phase, by) in &other.after {
            self.took(phase, by);
        }
    }
}

/// Prints what the ankles of the fighters the AI moves gave of what its aims
/// asked of them (`given_of_asked`'s measure), each side's apart and by how
/// the foot stood, and which phase of the solver took the rest: what turns a
/// foot once its muscles have pulled, they pulled as if it did not (`cargo
/// test --release --lib print_ankles_given -- --ignored --nocapture`,
/// `RP_SEEDS=FROM-TO` for the fights, 1 to 6 if not, `RP_AIS` and `RP_SET` as
/// every read-out).
#[test]
#[ignore = "prints what the ankles give of what they are asked; run with --ignored --nocapture"]
fn print_ankles_given() {
    let (from, to) = std::env::var("RP_SEEDS").map_or((1, 6), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let seeds: Vec<u64> = (from..=to).collect();
    let fights = all_in_order(seeds.len(), |at| ankles_in_a_fight(seeds[at]));
    println!("fights {from} to {to}, 11 s each:");
    for (side, name) in ["lead", "rear"].iter().enumerate() {
        for (stands, how) in STANDS.iter().enumerate() {
            let mut sum = Ankles::default();
            for fight in &fights {
                sum.add(&fight[side][stands]);
            }
            let share = |by: f64| by / sum.squares.max(1e-9);
            println!(
                "  {name} ankle, the foot {how}: gave {:.2} of what was asked on {} steps, {:.0} N m at a time",
                share(sum.together),
                sum.steps,
                (sum.squares / sum.steps.max(1) as f64).sqrt()
            );
            let mut after = sum.after.clone();
            after.sort_by(|p, q| q.1.abs().total_cmp(&p.1.abs()));
            for (phase, by) in after.iter().filter(|(_, by)| share(*by).abs() >= 0.02) {
                println!("      {:+.2} {phase}", share(*by));
            }
        }
    }
}

/// `print_ankles_given` of check fight `seed`: by side, the lead first, and by
/// `STANDS`.
fn ankles_in_a_fight(seed: u64) -> [[Ankles; 3]; 2] {
    let steps = 660;
    let (_, _, fight) = fight_play(seed, steps);
    let mut world = fighters();
    let newton_metres = world.newton_metres();
    let (dt, h) = (
        world.materials.fixed_dt,
        world.materials.fixed_dt / world.materials.substeps as f64,
    );
    let mut ankles: [[Ankles; 3]; 2] = Default::default();
    let joints: Vec<(usize, usize, usize)> = (0..2)
        .flat_map(|body| {
            let (rig, _) = fighter_of(&world, body);
            [2, 5].map(|leg| (body, leg / 3, rig.hinges[LEGS[leg]]))
        })
        .collect();
    let traced: Vec<Traced> = joints
        .iter()
        .flat_map(|&(.., joint)| {
            let joint = world.bone_joints[joint];
            [Traced::Bone(joint.a), Traced::Bone(joint.b)]
        })
        .collect();
    world.trace(&traced);
    for index in 0..steps {
        world.step(
            dt,
            &fight_input(&fight, index),
            crate::scenarios::SCENARIO_WIDTH,
        );
        let stages = world.traced_stages();
        let pulled = stages
            .iter()
            .filter(|stage| stage.phase == "joint muscles")
            .map(|stage| stage.call)
            .max()
            .unwrap_or(usize::MAX);
        for (slot, &(body, side, joint)) in joints.iter().enumerate() {
            if index < 60 || !world.ai_moving(body) {
                continue;
            }
            let joint = world.bone_joints[joint];
            let turn = JointTurn::of(&joint, &world.bones);
            let angle =
                wrap_angle(turn.angle - joint.rest_angle - joint.drive.aim - joint.drive.swing);
            let speed = turn.speed(&world.bones, h);
            let asked = -(joint.drive.stiffness * angle
                + joint.drive.damping * (speed - joint.drive.swing_speed));
            if speed.abs() >= 0.3 || asked.abs() >= 0.6 * joint.drive.max_torque {
                continue;
            }
            let (rig, _) = fighter_of(&world, body);
            let hold = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[side]);
            let borne = hold.map_or([0.0; 3], |hold| {
                [
                    hold.impulse[0].y,
                    hold.impulse[1].y,
                    hold.toes.map_or(0.0, |toes| toes.impulse.y),
                ]
            });
            let stands = match borne {
                [heel, ..] if heel < 0.0 => 1,
                [_, ball, toes] if ball < 0.0 || toes < 0.0 => 2,
                _ => 0,
            };
            let of = &mut ankles[side][stands];
            of.together += asked * joint.drive_impulse / (newton_metres * h);
            of.squares += asked * asked;
            of.steps += 1;
            for stage in stages.iter().filter(|stage| stage.call > pulled) {
                let way = match stage.target {
                    target if target == 2 * slot => -1.0,
                    target if target == 2 * slot + 1 => 1.0,
                    _ => continue,
                };
                let turned = way * (stage.spin_after - stage.spin_before);
                of.took(stage.phase, asked * joint.drive.damping * turned);
            }
        }
    }
    ankles
}
