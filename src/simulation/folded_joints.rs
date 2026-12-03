//! Where and when a side-view fighter's joints stand folded past their
//! ranges, in random fights or a recorded one: a printing diagnostic
//! (`print_folded_joints`), which can follow a bone's joints and a joint's
//! gap step by step and phase by phase, and write the steps it follows for
//! `tools/draw_moment.py` to draw. Tests only.

use super::*;
use crate::inspect::{bent_joints, bone_name, joint_lines, joint_name};
use crate::simulation::on_all_cores::{in_order, say};

/// One stretch of steps a joint stood folded past its range.
struct Fold {
    joint: usize,
    from: usize,
    to: usize,
    /// The farthest it stood past its range, in degrees, the step it
    /// stood so, and what its hold and its range's stop gave then, in
    /// newtons and newton metres.
    most: f64,
    at: usize,
    held: f64,
    stopped: f64,
    /// Its fighter was down at some step of it, and knocked out.
    down: bool,
    knocked_out: bool,
    /// It slipped out of place or tore in it.
    slipped: bool,
    torn: bool,
}

/// A joint's name without its fighter: "lead wrist".
fn kind(world: &World, joint: usize) -> String {
    let name = joint_name(world, joint);
    ["the left fighter's ", "the right fighter's ", "the "]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
        .unwrap_or(&name)
        .to_string()
}

/// The gesture `RP_REPLAY` gives, if any: the last line holding moves
/// of the file it names, without the bout trial's "gesture of ...: " in
/// front, or, where it names no file, the gesture itself
/// (`block2=on:wait=20:cross:wait=50`).
fn recorded() -> Option<Vec<Vec<(usize, Move)>>> {
    let given = std::env::var("RP_REPLAY").ok()?;
    let text = std::fs::read_to_string(&given).unwrap_or(given);
    let line = text
        .lines()
        .rev()
        .find(|line| line.contains("wait="))
        .expect("RP_REPLAY holds a recorded gesture");
    let spec = match line.strip_prefix("gesture of ") {
        Some(rest) => rest.split_once(": ").map_or(rest, |(_, spec)| spec),
        None => line,
    };
    Some(crate::scenarios::replayed_moves(spec).expect("RP_REPLAY's gesture"))
}

/// Prints where and when a joint stands folded past its range in random
/// side-view fights (`cargo test --release --lib print_folded_joints --
/// --ignored --nocapture`): each stretch of steps a joint stood
/// `RP_FOLD_DEG` degrees (default [`JOINT_FOLDS_DEG`]) or more past its
/// range with its own muscles not pushing it there (`RP_DRIVEN=1` lists
/// those too: a pose asking for more than the joint bends, as a
/// fighter's rear ankle is asked on most steps of a fight), how far at
/// the most, what its hold and its stop gave then, whether its fighter
/// was down, and whether it slipped or tore; then the joints that fold
/// most over all the fights, standing and down.
/// `RP_FIGHTS`, `RP_FIRST`, `RP_SEED`, and `RP_SECONDS` (default 20)
/// choose the fights, and `RP_SET` with `RP_SET_AT=STEP` a setting from
/// a step on, as `print_bare_bones` takes them. `RP_REPLAY=FILE` plays
/// instead the fight recorded in FILE step for step
/// (`scenarios::replayed_moves`): a bout of the Fight page's trial
/// (`RP_GESTURE=1`), which plays here as it did there; or the gesture
/// written out in its place (`RP_REPLAY=block2=on:wait=20:cross:wait=50`),
/// with `RP_SPACING` how far apart the fighters stand, in body heights,
/// where not as a fight's do. `RP_JOINTS_OF=N`
/// with `RP_JOINT_STEPS=FROM-TO` prints, for each of those steps, where
/// bone N and the bones jointed to it lie and what each of its joints is
/// doing (`inspect::joint_lines`), with `RP_PHASES=1` what each phase of
/// the step did to it and its flesh and the limbs pressing on it
/// (`inspect::followed_phases`), or with `RP_JOINT=J` how far each phase
/// pulled joint J's two anchors apart (`inspect::followed_joint`); and
/// `RP_DRAW=FILE` writes those steps
/// to FILE as well, a line of JSON each (`moment_json`), which
/// `python tools/draw_moment.py FILE OUT.png` draws: the fighters' skin
/// and bones and the joints past their ranges, with no window.
#[test]
#[ignore]
fn print_folded_joints() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let fights = number("RP_FIGHTS").map_or(16, |fights| fights as u64);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let only = number("RP_SEED").map(|seed| seed as u64);
    let seconds = number("RP_SECONDS").unwrap_or(20.0);
    let least = number("RP_FOLD_DEG").unwrap_or(JOINT_FOLDS_DEG);
    let follow = number("RP_JOINTS_OF").map(|bone| bone as usize);
    let follow_steps = std::env::var("RP_JOINT_STEPS")
        .ok()
        .and_then(|value| {
            let (from, to) = value.split_once('-')?;
            Some(from.parse::<usize>().ok()?..=to.parse::<usize>().ok()?)
        })
        .unwrap_or(1..=0);
    let replay = recorded();
    if let Ok(path) = std::env::var("RP_DRAW") {
        std::fs::write(&path, "").expect("RP_DRAW names a file to write");
    }
    let seeds: Vec<u64> = match &replay {
        Some(_) => vec![0],
        // `RP_SEED` plays that fight alone; else `RP_FIGHTS` fights from
        // `RP_FIRST` on.
        None => match only {
            Some(seed) => vec![seed],
            None => (first..first + fights).collect(),
        },
    };
    // Each kind of joint: its folds, the fights it folded in, the steps
    // it stood folded, and the farthest, standing and down.
    let mut kinds: std::collections::BTreeMap<String, [(u32, u32, u32, f64); 2]> =
        Default::default();
    in_order(
        seeds.len(),
        |index| {
            folds_told(
                seeds[index],
                replay.as_deref(),
                seconds,
                least,
                follow,
                &follow_steps,
            )
        },
        |_, (told, folds)| {
            print!("{told}");
            let mut seen: Vec<(String, usize)> = Vec::new();
            for (kind, down, steps, most) in folds {
                let entry = &mut kinds.entry(kind.clone()).or_default()[usize::from(down)];
                entry.0 += 1;
                if !seen.contains(&(kind.clone(), usize::from(down))) {
                    seen.push((kind, usize::from(down)));
                    entry.1 += 1;
                }
                entry.2 += steps;
                entry.3 = entry.3.max(most);
            }
        },
    );
    println!(
        "\nJoints folded {least:.0} degrees or more past their ranges in {} fights (folds, fights, steps, the most in degrees):",
        seeds.len()
    );
    for (kind, [standing, down]) in &kinds {
        println!(
            "  {kind:<22} standing {:>3} {:>3} {:>5} {:>4.0}   down {:>3} {:>3} {:>5} {:>4.0}",
            standing.0, standing.1, standing.2, standing.3, down.0, down.1, down.2, down.3
        );
    }
}

/// The world as a step left it, as a line of JSON for
/// `tools/draw_moment.py`: the step, the floor, each body's outlines of
/// skin, every bone (its ends, its radius, its body, whether it is the
/// bone followed), and every joint that still joins two bones (where it
/// is, how far past its range, the force its hold gave, the torque its
/// stop and its muscles gave, and how far it has lately been pulled past
/// its rest length).
pub(super) fn moment_json(world: &World, step: usize, followed: usize) -> String {
    let pair = |at: Vec2| format!("[{:.2},{:.2}]", at.x, at.y);
    let outlines: Vec<String> = world
        .outlines
        .iter()
        .filter_map(|outline| {
            let points = outline.points();
            let first = world.points.get(*points.first()?)?;
            (first.layer == TissueLayer::Skin).then(|| {
                format!(
                    "{{\"body\":{},\"sheet\":{},\"points\":[{}]}}",
                    first.body,
                    first.sheet,
                    points
                        .iter()
                        .map(|&point| pair(world.points[point].position))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            })
        })
        .collect();
    let bones: Vec<String> = world
        .bones
        .iter()
        .enumerate()
        .map(|(index, bone)| {
            format!(
                "{{\"index\":{index},\"name\":\"{}\",\"body\":{},\"sheet\":{},\"a\":{},\"b\":{},\"radius\":{:.2},\"followed\":{}}}",
                bone_name(world, index),
                bone.body,
                bone.sheet,
                pair(bone.a),
                pair(bone.b),
                bone.radius,
                index == followed
            )
        })
        .collect();
    let joints: Vec<String> = world
        .bone_joints
        .iter()
        .enumerate()
        .filter(|(_, joint)| !joint.broken && !joint.fracture_link)
        .filter_map(|(index, joint)| {
            let (seat, anchor) = world.joint_anchors(index)?;
            let turned = world.joint_turn(index)?;
            let past = turned - turned.clamp(joint.min_angle, joint.max_angle);
            let (held, stopped) = world.joint_effort(index)?;
            let pull = world.joint_pull(index)?;
            Some(format!(
                "{{\"index\":{index},\"name\":\"{}\",\"a\":{},\"b\":{},\"at\":{},\"past_deg\":{:.1},\"held_n\":{held:.0},\"pull\":{},\"stop_nm\":{stopped:.1},\"stretched\":{:.3},\"muscles_nm\":{:.1},\"slipped\":{}}}",
                joint_name(world, index),
                joint.a,
                joint.b,
                pair(lerp(seat, anchor, 0.5)),
                past.to_degrees(),
                pair(pull),
                joint.stress,
                world.joint_torque(index),
                joint.subluxated
            ))
        })
        .collect();
    format!(
        "{{\"step\":{step},\"seconds\":{:.3},\"floor\":{:.2},\"mm_per_px\":{:.4},\"outlines\":[{}],\"bones\":[{}],\"joints\":[{}]}}",
        step as f64 * world.materials.fixed_dt,
        world.floor_y(),
        world.mm_per_px(),
        outlines.join(","),
        bones.join(","),
        joints.join(",")
    )
}

/// What `print_folded_joints` prints of random fight `seed`, or of the
/// recorded fight `replay`, and each fold's kind of joint, whether its
/// fighter was down, its steps, and its most.
fn folds_told(
    seed: u64,
    replay: Option<&[Vec<(usize, Move)>]>,
    seconds: f64,
    least: f64,
    follow: Option<usize>,
    follow_steps: &std::ops::RangeInclusive<usize>,
) -> (String, Vec<(String, bool, u32, f64)>) {
    let mut told = String::new();
    let settings: Vec<(String, String)> = std::env::var("RP_SET")
        .ok()
        .map(|items| crate::parse_settings(&[items]).expect("RP_SET takes name=value"))
        .unwrap_or_default();
    let set_at: usize = std::env::var("RP_SET_AT")
        .ok()
        .and_then(|step| step.parse().ok())
        .unwrap_or(0);
    let mut materials = Materials::default();
    if set_at == 0 {
        crate::apply_settings(&mut materials, &settings).expect("RP_SET's settings");
    }
    let mut world = match std::env::var("RP_SPACING")
        .ok()
        .and_then(|spacing| spacing.parse::<f64>().ok())
    {
        Some(spacing) => create_side_fighters_at(materials, spacing),
        None => create_side_fighters(materials),
    };
    let dt = world.materials.fixed_dt;
    let mut moves = RandomMoves::new(seed);
    let steps = match replay {
        Some(replay) => replay.len().min((seconds / dt) as usize),
        None => (seconds / dt) as usize,
    };
    let mut open: Vec<Fold> = Vec::new();
    let mut folds: Vec<Fold> = Vec::new();
    for step in 1..=steps {
        if set_at > 0 && step == set_at {
            for (name, value) in &settings {
                world.set_setting(name, value).expect("RP_SET's settings");
            }
        }
        let mut input = InputState::default();
        match replay {
            Some(replay) => {
                for (slot, &made) in input.moves.iter_mut().zip(&replay[step - 1]) {
                    *slot = Some(made);
                }
            }
            None => {
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        input.moves[body] = Some((body, made));
                    }
                }
            }
        }
        // `RP_PHASES=1` also follows the bone through each phase of the
        // followed steps (`inspect::followed_phases`; `RP_BARE_MIN` the
        // least movement printed, `RP_BARE_RUNS=1` each run of a phase).
        let followed = follow.filter(|_| follow_steps.contains(&step));
        let phases = followed.filter(|_| std::env::var("RP_PHASES").is_ok());
        let flesh = phases.map_or(Vec::new(), |bone| {
            crate::inspect::follow_bone(&mut world, bone)
        });
        // `RP_JOINT=N` follows joint N's two anchors through each phase
        // of the followed steps instead (`inspect::followed_joint`).
        let joint = std::env::var("RP_JOINT")
            .ok()
            .and_then(|joint| joint.parse::<usize>().ok())
            .filter(|_| followed.is_some());
        if let Some(joint) = joint {
            crate::inspect::follow_joint(&mut world, joint);
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        if let Some(bone) = followed {
            let body = world.bones[bone].body as usize;
            say!(
                told,
                "  step {step} ({:.2} s): the floor at {:.1}{}{}",
                step as f64 * dt,
                world.floor_y(),
                if world.fighter_fallen(body) {
                    ", its fighter down"
                } else {
                    ""
                },
                if world.knocked_out(body) {
                    ", knocked out"
                } else {
                    ""
                },
            );
            let mut shown = vec![bone];
            for joint in &world.bone_joints {
                for (near, far) in [(joint.a, joint.b), (joint.b, joint.a)] {
                    if near == bone && !shown.contains(&far) {
                        shown.push(far);
                    }
                }
            }
            for index in shown {
                let segment = world.bones[index];
                say!(
                    told,
                    "    {} [{index}] from ({:.1}, {:.1}) to ({:.1}, {:.1})",
                    bone_name(&world, index),
                    segment.a.x,
                    segment.a.y,
                    segment.b.x,
                    segment.b.y
                );
            }
            for line in joint_lines(&world, bone) {
                say!(told, "    {line}");
            }
            if let Some(joint) = joint {
                let least = std::env::var("RP_BARE_MIN")
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0.1);
                let each_run = std::env::var("RP_BARE_RUNS").is_ok();
                for line in crate::inspect::followed_joint(&world, joint, least, each_run) {
                    say!(told, "    {line}");
                }
                for line in world.traced_clashes() {
                    say!(told, "    {line}");
                }
                world.trace(&[]);
            } else if phases.is_some() {
                let least = std::env::var("RP_BARE_MIN")
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0.5);
                let each_run = std::env::var("RP_BARE_RUNS").is_ok();
                let lines = crate::inspect::followed_phases(&world, bone, &flesh, least, each_run);
                for line in lines.iter().skip(1) {
                    say!(told, "    {line}");
                }
                for line in world.traced_clashes() {
                    say!(told, "    {line}");
                }
                world.trace(&[]);
            }
            if let Ok(path) = std::env::var("RP_DRAW") {
                use std::io::Write as _;
                let mut file = std::fs::OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .expect("RP_DRAW names a file to write");
                writeln!(file, "{}", moment_json(&world, step, bone)).expect("write the moment");
            }
        }
        // Folds a joint's own muscles push it into, as a pose asking for
        // more than the joint bends does, are left out unless
        // `RP_DRIVEN=1` asks for them.
        let driven_too = std::env::var("RP_DRIVEN").is_ok();
        let bent = bent_joints(&world);
        for bent in bent
            .iter()
            .filter(|bent| bent.past.abs().to_degrees() >= least && (driven_too || !bent.driven))
        {
            let joint = world.bone_joints[bent.joint];
            let body = world.bones[joint.a].body as usize;
            let degrees = bent.past.abs().to_degrees();
            let at = match open.iter().position(|fold| fold.joint == bent.joint) {
                Some(at) => at,
                None => {
                    open.push(Fold {
                        joint: bent.joint,
                        from: step,
                        to: step,
                        most: 0.0,
                        at: step,
                        held: 0.0,
                        stopped: 0.0,
                        down: false,
                        knocked_out: false,
                        slipped: false,
                        torn: false,
                    });
                    open.len() - 1
                }
            };
            let fold = &mut open[at];
            fold.to = step;
            if degrees > fold.most {
                let (held, stopped) = world.joint_effort(bent.joint).unwrap_or_default();
                (fold.most, fold.at, fold.held, fold.stopped) = (degrees, step, held, stopped);
            }
            fold.down |= world.fighter_fallen(body);
            fold.knocked_out |= world.knocked_out(body);
            fold.slipped |= joint.subluxated;
        }
        // A fold is over once its joint has stood within the least for
        // three steps, or tore.
        let mut still = Vec::new();
        for mut fold in open.drain(..) {
            fold.torn = world.bone_joints[fold.joint].broken;
            if fold.torn || step > fold.to + 3 {
                folds.push(fold);
            } else {
                still.push(fold);
            }
        }
        open = still;
    }
    folds.append(&mut open);
    folds.sort_by_key(|fold| (fold.from, fold.joint));
    say!(
        told,
        "{}: {} folds of {least:.0} degrees or more past a joint's range, world digest {:016x} after {steps} steps",
        match replay {
            Some(_) => "the recorded fight".to_string(),
            None => format!("seed {seed}"),
        },
        folds.len(),
        crate::inspect::digest(&world)
    );
    let mut summed = Vec::new();
    for fold in &folds {
        say!(
            told,
            "  steps {}-{} ({} steps): {} [{}] {:.0} degrees past at the most, on step {}, held with {:.0} N, its stop giving {:.1} N m; its fighter {}{}{}{}",
            fold.from,
            fold.to,
            fold.to - fold.from + 1,
            joint_name(&world, fold.joint),
            fold.joint,
            fold.most,
            fold.at,
            fold.held,
            fold.stopped.abs(),
            if fold.down { "down" } else { "standing" },
            if fold.knocked_out { ", knocked out" } else { "" },
            if fold.slipped { "; slipped" } else { "" },
            if fold.torn { "; torn" } else { "" },
        );
        summed.push((
            kind(&world, fold.joint),
            fold.down,
            (fold.to - fold.from + 1) as u32,
            fold.most,
        ));
    }
    (told, summed)
}
