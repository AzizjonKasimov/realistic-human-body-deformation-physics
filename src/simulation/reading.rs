//! How a side-view fighter stands, read as numbers for the movement AI: each
//! joint's turn from the stance, and where its hips, fists and feet are
//! (`Reading`). A pose of a recording is read the same way (`read_pose`), so
//! that the style judge can set the two side by side (`one_ai.rs`). Every
//! fighter is read by the frame it faces in, so an AI acts on what it saw as
//! it learned whichever fighter it moves, a mirror image included.

use super::fighter::Rig;
use super::mover::Frame;
use super::training::{ACTION_SIZE, POSE_JOINTS, STEPS_PER_ACTION};
use super::*;
use crate::profile::{self, Hinge, Joints, Place, Stance};

/// How the body stood, read the same way from the world and from a pose:
/// each joint's turn (a pose's joints, then the toes, which no pose turns),
/// and where its hips, fists, and feet are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reading {
    pub(crate) turns: [f64; ACTION_SIZE],
    pub(crate) hips: Place,
    pub(crate) fists: [Place; 2],
    pub(crate) feet: [Place; 2],
}

/// How far the line from `low` up to `high` leans forward from upright, in
/// radians.
pub(crate) fn lean_up(low: Place, high: Place) -> f64 {
    libm::atan2(high.0 - low.0, high.1 - low.1)
}

/// A pose read as a fighter built in `stance` is read: each joint's turn
/// from the stance, as `World::aim_joints` asks it, and where its hips,
/// fists, and feet are.
pub(crate) fn read_pose(pose: &profile::Pose, stance: Stance) -> Reading {
    let joints = Joints::of(pose);
    let asked = joints.directions();
    let stood = Joints::of(&stance.pose()).directions();
    let mut turns = [0.0; ACTION_SIZE];
    for (place, &hinge) in Hinge::ALL.iter().enumerate() {
        turns[place] = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
    }
    Reading {
        turns,
        hips: joints.hips,
        fists: joints.knuckles,
        feet: joints.ball,
    }
}

/// Side-view fighter `body`'s bones by name, and the frame it faces in.
pub(crate) fn fighter_of(world: &World, body: usize) -> (Rig, Frame) {
    let rig = world.bodies[body].fighter.clone().expect("a fighter");
    let frame = world.fighter_frame(body).expect("a fighter's frame");
    (rig, frame)
}

/// Whether side-view fighter `body`'s feet bend at their toes
/// (`Materials::fighter_toes`).
pub(crate) fn has_toes(world: &World, body: usize) -> bool {
    world.bodies[body]
        .fighter
        .as_ref()
        .is_some_and(|rig| rig.toes.is_some())
}

/// How long each of the AI's actions lasts, in seconds: `STEPS_PER_ACTION`
/// steps of the world.
pub(crate) fn action_seconds(world: &World) -> f64 {
    world.materials.fixed_dt * STEPS_PER_ACTION as f64
}

/// Side-view fighter `body` as it stands now, in its own frame (body
/// heights, facing +x).
pub(crate) fn read_fighter(world: &World, body: usize) -> Reading {
    let (rig, frame) = fighter_of(world, body);
    let mut turns = [0.0; ACTION_SIZE];
    if let Some(toes) = world.toe_turns(body) {
        turns[POSE_JOINTS..].copy_from_slice(&toes);
    }
    for (place, hinge) in rig.hinges.iter().enumerate() {
        let joint = &world.bone_joints[*hinge];
        let relative = wrap_angle(
            bone_angle(world.bones[joint.b])
                - bone_angle(world.bones[joint.a])
                - joint.rest_angle
                - joint.drive.aim,
        );
        // The muscles are aimed `-facing` times a pose's turn past the
        // joint's own angle (`World::aim_joints`).
        turns[place] = -frame.facing * relative;
        if trying("old_zero") && rig.sprung_toes.is_some() {
            let new =
                crate::profile::Joints::of(&crate::profile::Stance::WholeFeet.pose()).directions();
            let old =
                crate::profile::Joints::of(&crate::profile::Stance::Boxer.pose()).directions();
            let hinge = crate::profile::Hinge::ALL[place];
            turns[place] += wrap_angle(new.turn(hinge) - old.turn(hinge));
        }
    }
    let old_middle = |bone: usize| {
        // the middle of the stiff foot's bone, in the whole foot's frame
        let b = &world.bones[bone];
        let (h, e) = ((-0.020, 0.00455), (0.066, -0.0150));
        let along = (e.0 - h.0, e.1 - h.1);
        let m = (0.032 - h.0, -0.00372 - h.1);
        let sq = along.0 * along.0 + along.1 * along.1;
        let tau = (m.0 * along.0 + m.1 * along.1) / sq;
        let sigma = (along.0 * m.1 - along.1 * m.0) / sq;
        let line = subtract(b.b, b.a);
        // the figure's up is the window's down: across flips for one facing right
        let sigma = -sigma * frame.facing;
        frame.own(add(
            lerp(b.a, b.b, tau),
            scale(
                Vec2 {
                    x: -line.y,
                    y: line.x,
                },
                sigma,
            ),
        ))
    };
    let middle = |bone: usize| {
        if trying("old_zero") && rig.sprung_toes.is_some() && rig.feet.contains(&bone) {
            return old_middle(bone);
        }
        let b = &world.bones[bone];
        frame.own(Vec2 {
            x: (b.a.x + b.b.x) / 2.0,
            y: (b.a.y + b.b.y) / 2.0,
        })
    };
    Reading {
        turns,
        hips: frame.own(world.bones[rig.pelvis].b),
        fists: [middle(rig.hands[0]), middle(rig.hands[1])],
        feet: [middle(rig.feet[0]), middle(rig.feet[1])],
    }
}

/// How far side-view fighter `body`'s chest leans forward from upright, in
/// radians, in its own frame.
pub(crate) fn chest_lean(world: &World, body: usize) -> f64 {
    let (rig, frame) = fighter_of(world, body);
    let (waist, neck) = world.chest_ends(&rig);
    lean_up(frame.own(waist), frame.own(neck))
}
