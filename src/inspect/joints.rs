//! Joints against their ranges: which of the world's joints stand turned
//! past the ends of their ranges, and how far, and what each joint on a bone
//! is doing now. A joint's range ends in a stop (`soft.rs`,
//! `solve_joint_limit`), and a stop that cannot bear what presses on its
//! joint lets it fold on past its range until it slips out of place or
//! tears (`judge_bone_joints`): a fighter that fell on its folded arm stood
//! its forearm upright on its fist with 455 N through the wrist, whose stop
//! gave 27 N m, and the wrist folded 65 degrees past its range. The random
//! side-view fights count the steps a joint stands folded so
//! ([`crate::SideFight::joints_folded`]), `print_folded_joints` lists where
//! and when, and the trace of a bone (`print_bare_bones`, the game's bout
//! trial) prints [`joint_lines`] with it. And what pulls a joint's bones
//! apart: [`follow_joint`] and [`followed_joint`] give, phase by phase, how
//! far each parted its two anchors.

use super::names::{bone_name, joint_name};
use crate::simulation::{BonePart, Traced, Vec2, World};

/// A joint turned past an end of its range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BentJoint {
    /// Its place in [`World::bone_joints`].
    pub joint: usize,
    /// How far past the end of its range it is turned, in radians, signed
    /// as the joint turns: negative past the lower end.
    pub past: f64,
    /// Its own muscles are turning it further past its range: a pose that
    /// asks for more than the joint bends, as a fighter's rear ankle is
    /// asked while it stands on the ball of that foot, rather than a load
    /// the stop cannot bear.
    pub driven: bool,
}

/// Every joint of `world` that still joins two bones, slipped out of place
/// or not, and is turned past its range now, with how far. A torn joint,
/// one a break loosened, and the hinge between a broken bone's pieces hold
/// no range and are left out.
pub fn bent_joints(world: &World) -> Vec<BentJoint> {
    world
        .bone_joints()
        .iter()
        .enumerate()
        .filter(|(_, joint)| !joint.broken && !joint.post_fracture_limited && !joint.fracture_link)
        // Seen from the side, a collarbone swings right round as the trunk turns under
        // it; it is fixed at both ends and bends nowhere (`simulation::shoulders`).
        .filter(|(_, joint)| {
            let bone = world.bones().get(joint.b);
            !(joint.fixed && bone.is_some_and(|bone| bone.part == BonePart::Collarbone))
        })
        .filter_map(|(index, joint)| {
            let turned = world.joint_turn(index)?;
            let past = turned - turned.clamp(joint.min_angle, joint.max_angle);
            (past != 0.0).then_some(BentJoint {
                joint: index,
                past,
                driven: joint.drive_impulse * past > 0.0,
            })
        })
        .collect()
}

/// A line for each joint on bone `bone`, as the step left it: how far it is
/// turned against its range, how far it has lately been pulled past its rest
/// length and the loads its two bones carry (what slips or tears it,
/// `judge_bone_joints`), the force its hold gave its second bone over the
/// last substep, in newtons, across the screen and down it, the torque its
/// muscles gave ([`World::joint_torque`]) and the turn they aim it at, on
/// the same scale as its turn and range (`JointDrive::aim` and `swing`), the
/// torque the stop at the end of its range gave ([`World::joint_effort`]),
/// and whether it has slipped out of place or torn. A joint folded far past
/// its range whose stop gives little is bearing more than the stop can; one
/// whose muscles aim it far past its range is asked for more than it bends.
pub fn joint_lines(world: &World, bone: usize) -> Vec<String> {
    let bones = world.bones();
    let mut lines = Vec::new();
    for (index, joint) in world.bone_joints().iter().enumerate() {
        if joint.a != bone && joint.b != bone {
            continue;
        }
        let other = if joint.a == bone { joint.b } else { joint.a };
        let turned = world.joint_turn(index).unwrap_or(f64::NAN);
        let past = turned - turned.clamp(joint.min_angle, joint.max_angle);
        let load = |index: usize| bones.get(index).map_or(0.0, |bone| bone.load);
        let (held, stopped) = world.joint_effort(index).unwrap_or_default();
        let pull = world.joint_pull(index).unwrap_or_default();
        let muscles = world.joint_torque(index);
        // Within a half turn of zero, as the muscles take it (`stance.rs`).
        let mut aimed = joint.drive.aim + joint.drive.swing;
        while aimed > std::f64::consts::PI {
            aimed -= 2.0 * std::f64::consts::PI;
        }
        while aimed < -std::f64::consts::PI {
            aimed += 2.0 * std::f64::consts::PI;
        }
        lines.push(format!(
            "{} [{index}] with {} [{other}]: turned {turned:+.2} rad, its range {:+.2} to {:+.2}{}, stretched {:+.0}% of {:.1} px, loads {:.0} and {:.0}, held with {held:.0} N ({:+.0} across, {:+.0} down), its muscles gave {muscles:+.1} N m aiming at {aimed:+.2} and its stop {stopped:+.1}{}{}",
            joint_name(world, index),
            bone_name(world, other),
            joint.min_angle,
            joint.max_angle,
            if past == 0.0 {
                String::new()
            } else {
                format!(" ({:.0} degrees past)", past.abs().to_degrees())
            },
            joint.stress * 100.0,
            joint.rest,
            load(joint.a),
            load(joint.b),
            pull.x,
            pull.y,
            if joint.subluxated { ", slipped" } else { "" },
            if joint.broken { ", torn" } else { "" },
        ));
    }
    lines
}

/// Starts following joint `joint`'s two bones through each phase of every
/// later step ([`World::trace`]; `world.trace(&[])` stops), for
/// [`followed_joint`].
pub fn follow_joint(world: &mut World, joint: usize) {
    if let Some(joint) = world.bone_joints().get(joint).copied() {
        world.trace(&[Traced::Bone(joint.a), Traced::Bone(joint.b)]);
    }
}

/// What the last step's phases did to the gap of the joint
/// [`follow_joint`] follows: a first line with how far apart its two
/// anchors stand now against its rest gap, then a line for each phase that
/// moved the second bone's anchor against the first's by `least` pixels or
/// more, the phase's runs added up over the step, or, with `each_run`, a
/// line for each run with when in the step it ran: how far it pulled the
/// anchors apart along the line between them (negative: together) and
/// moved them across it, and how far apart that left them. What pulls a
/// joint's bones apart until it slips or tears (`judge_bone_joints`) shows
/// here as the phase that parts them, against the joints' own pull back.
pub fn followed_joint(world: &World, joint: usize, least: f64, each_run: bool) -> Vec<String> {
    let Some(held) = world.bone_joints().get(joint).copied() else {
        return Vec::new();
    };
    let (Some((seat, anchor)), Some(a), Some(b)) = (
        world.joint_anchors(joint),
        world.bones().get(held.a),
        world.bones().get(held.b),
    ) else {
        return Vec::new();
    };
    let middle = |bone: &crate::simulation::BoneSegment| Vec2 {
        x: (bone.a.x + bone.b.x) * 0.5,
        y: (bone.a.y + bone.b.y) * 0.5,
    };
    let sub = |p: Vec2, q: Vec2| Vec2 {
        x: p.x - q.x,
        y: p.y - q.y,
    };
    let add = |p: Vec2, q: Vec2| Vec2 {
        x: p.x + q.x,
        y: p.y + q.y,
    };
    let turned = |value: Vec2, angle: f64| {
        let (sin, cos) = (libm::sin(angle), libm::cos(angle));
        Vec2 {
            x: value.x * cos - value.y * sin,
            y: value.x * sin + value.y * cos,
        }
    };
    let length = |value: Vec2| libm::hypot(value.x, value.y);
    // Each bone's middle, and its anchor from there, walked back run by
    // run from where the step left them.
    let mut middles = [middle(a), middle(b)];
    let mut offs = [sub(seat, middles[0]), sub(anchor, middles[1])];
    let apart_now = length(sub(anchor, seat));
    let mut lines = vec![format!(
        "{} [{joint}]: its anchors {apart_now:.1} px apart, {:+.0}% of its rest gap of {:.1} px",
        joint_name(world, joint),
        (apart_now / held.rest.max(1.0e-9) - 1.0) * 100.0,
        held.rest
    )];
    let stages = world.traced_stages();
    let mut calls: Vec<usize> = stages.iter().map(|stage| stage.call).collect();
    calls.sort_unstable();
    calls.dedup();
    // Each run: its phase, when it ran, how far it parted the anchors along
    // the line between them and across it, and how far apart it left them.
    let mut runs: Vec<(&'static str, usize, f64, f64, f64, f64)> = Vec::new();
    for &call in calls.iter().rev() {
        let mut phase = "";
        let mut time = 0.0;
        let mut moved = [Vec2::default(); 2];
        let mut turns = [0.0; 2];
        for stage in stages.iter().filter(|stage| stage.call == call) {
            phase = stage.phase;
            time = stage.time;
            if let (Some(slot), Some(turn)) =
                (moved.get_mut(stage.target), turns.get_mut(stage.target))
            {
                *slot = stage.moved;
                *turn = stage.turned;
            }
        }
        let after = sub(add(middles[1], offs[1]), add(middles[0], offs[0]));
        // The step's prediction is taken back, untraced, as the solver
        // splits the step into substeps.
        if phase != "predict" {
            for side in 0..2 {
                middles[side] = sub(middles[side], moved[side]);
                offs[side] = turned(offs[side], -turns[side]);
            }
        }
        let before = sub(add(middles[1], offs[1]), add(middles[0], offs[0]));
        let gap = length(before).max(1.0e-9);
        let along = Vec2 {
            x: before.x / gap,
            y: before.y / gap,
        };
        let change = sub(after, before);
        runs.push((
            phase,
            call,
            time,
            change.x * along.x + change.y * along.y,
            -change.x * along.y + change.y * along.x,
            length(after),
        ));
    }
    runs.reverse();
    let mut shown: Vec<(&'static str, usize, f64, f64, f64, f64)> = Vec::new();
    for run in runs {
        match shown.iter_mut().find(|known| !each_run && known.0 == run.0) {
            Some(known) => {
                known.3 += run.3;
                known.4 += run.4;
                known.5 = run.5;
            }
            None => shown.push(run),
        }
    }
    for (phase, call, time, apart, across, left) in shown {
        if apart.abs() >= least || across.abs() >= least {
            let when = if each_run {
                format!(" at {time:.2} (run {call})")
            } else {
                String::new()
            };
            lines.push(format!(
                "{phase:>24}{when}: parted them {apart:+.2} px, moved them {across:+.2} across{}",
                if each_run {
                    format!(", {left:.1} px apart after")
                } else {
                    String::new()
                }
            ));
        }
    }
    lines
}
