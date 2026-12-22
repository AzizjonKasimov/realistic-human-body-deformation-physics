//! Whether the muscles of a fighter the AI moves give what their joints ask of
//! them (`Materials::muscles_asked_whole`). Found with `print_leaning`'s
//! `RP_MOVES` and `tools/motion/mujoco/same_start.py` (2026-12-20, the user:
//! "there are too many falls"): the AI's hips and ankles gave half to four
//! fifths of what its aims asked, where the MuJoCo copy it practised in gave
//! all of it, and it fell forward over a lead foot that did not step.

use super::falls::{fight_input, fight_play};
use super::*;
use crate::simulation::follow::fighter_of;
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
/// other steps either way (2026-12-22).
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
/// gave over ten seconds of check fight 3, each joint together with its other
/// side's: hips, knees, ankles. Only where a joint hardly turned and was asked
/// for less than its strength, so that neither its speed nor its strength
/// held it back, and no side of the world held its leg (`a_side_holds`); the
/// share that fits all those steps best, so that the steps that asked for the
/// most count the most.
fn given_of_asked(whole: bool) -> [f64; 3] {
    let mut world = fighters();
    world.materials.muscles_asked_whole = whole;
    let newton_metres = world.newton_metres();
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let dt = world.materials.fixed_dt;
    let (_, _, gesture) = fight_play(3, 660);
    let mut together = [0.0; 3];
    let mut squares = [0.0; 3];
    for index in 0..660 {
        let input = fight_input(&gesture, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for body in (0..2).filter(|&body| index >= 60 && world.ai_moving(body)) {
            let (rig, _) = fighter_of(&world, body);
            let held = [0, 3]
                .map(|leg| a_side_holds(&world, [0, 1, 2].map(|at| rig.hinges[LEGS[leg + at]])));
            for (leg, &place) in LEGS.iter().enumerate().filter(|(leg, _)| !held[leg / 3]) {
                let joint = world.bone_joints[rig.hinges[place]];
                let turn = JointTurn::of(&joint, &world.bones);
                let angle =
                    wrap_angle(turn.angle - joint.rest_angle - joint.drive.aim - joint.drive.swing);
                let speed = turn.speed(&world.bones, h);
                let asked = -(joint.drive.stiffness * angle
                    + joint.drive.damping * (speed - joint.drive.swing_speed));
                let given = joint.drive_impulse / (newton_metres * h);
                if speed.abs() < 0.3 && asked.abs() < 0.6 * joint.drive.max_torque {
                    together[leg % 3] += asked * given;
                    squares[leg % 3] += asked * asked;
                }
            }
        }
    }
    [0, 1, 2].map(|kind| together[kind] / squares[kind].max(1e-9))
}

/// The AI's legs give what their aims ask of them, as the MuJoCo copy's do;
/// switched on only as far as one more round of the solver would bring them,
/// the hips and the ankles gave much less.
#[test]
fn an_ais_legs_give_what_they_are_asked() {
    let (whole, held_back) = (given_of_asked(true), given_of_asked(false));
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
