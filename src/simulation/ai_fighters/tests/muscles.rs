//! Whether the muscles of a fighter the AI moves give what their joints ask of
//! them (`Materials::muscles_asked_whole`). Found with `print_leaning`'s
//! `RP_MOVES` and `tools/motion/mujoco/same_start.py` (2026-12-20, the user:
//! "there are too many falls"): the AI's hips and ankles gave half to four
//! fifths of what its aims asked, where the MuJoCo copy it practised in gave
//! all of it, and it fell forward over a lead foot that did not step.

use super::falls::{fight_input, fight_play};
use super::*;
use crate::simulation::follow::fighter_of;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::soft::JointTurn;

/// The joints of the legs among the AI's sixteen (`Hinge::ALL`): each side's
/// hip, knee and ankle.
const LEGS: [usize; 6] = [7, 8, 9, 13, 14, 15];

/// Whether a side of the world holds a bone of the leg with these joints off
/// it by its flesh (`Materials::sides_hold_flesh`). The side pushes the bone
/// back once the joints and their muscles are solved, so where it does, the
/// joint ends each pass turned otherwise than its muscles worked against, and
/// what they gave tells of the side: over twelve check fights the ankles gave
/// 1.15 of what was asked on the steps, one in 200, on which a side held their
/// foot, or 0.76 with the side's push before the muscles, and 0.99 on all
/// other steps either way (2026-12-22). So those steps are measured apart, by
/// `an_ais_legs_give_it_with_their_backs_to_a_side_too`.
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

/// The AI's legs give what their aims ask of them, as the MuJoCo copy's do;
/// switched on only as far as one more round of the solver would bring them,
/// the hips and the ankles gave much less.
#[test]
fn an_ais_legs_give_what_they_are_asked() {
    // Ten seconds of check fight 3.
    let (_, _, fight) = fight_play(3, 660);
    let [whole, held_back] = [true, false].map(|whole| {
        let mut world = fighters();
        world.materials.muscles_asked_whole = whole;
        given_of_asked(world, 660, |index| fight_input(&fight, index))[0].share()
    });
    println!("hips, knees, ankles gave {whole:.2?} of what was asked, {held_back:.2?} before");
    for (name, share) in ["hips", "knees", "ankles"].iter().zip(whole) {
        assert!(
            (0.85..1.1).contains(&share),
            "the {name} gave {share:.2} of what they were asked"
        );
    }
    assert!(
        held_back[0] < whole[0] - 0.08 && held_back[2] < whole[2] - 0.1,
        "this fight shows nothing with this AI: {held_back:.2?} without the fix"
    );
}

/// With its back to a side of the world too, where the side holds a foot and
/// pushes it as the muscles turn it, an AI's legs give near what they are
/// asked. The limit above is wider than in the open for that push: over nine
/// such plays the ankles gave 1.06, as many as with each bone stopped at the
/// side alone (1.07, `sides_hold_flesh` false), and one play alone up to 1.23.
/// Without the fix the first test is for, these three give 1.29 at the ankles
/// and 0.80 at the knees (2026-12-22).
#[test]
fn an_ais_legs_give_it_with_their_backs_to_a_side_too() {
    let mut held = Given::default();
    for play in all_in_order(3, |at| backed_to_the_sides([1.4, 1.6, 1.8][at])) {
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
