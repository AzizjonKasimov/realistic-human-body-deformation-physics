//! How an AI's fighter's back bends, and whether its outside bends with it
//! (`cargo test --release --lib print_back_bend -- --ignored --nocapture`).
//!
//! The user's eye (2026-12-19), on the film of the softer back: the spine was
//! said to bend, but "the outside didn't even change", the head hung at the
//! back, and "it feels like there is only one point where it bends". A lone
//! fighter on the AI's body (`RP_AIS` and `RP_SET`, as the other read-outs
//! take them), its hips held from nowhere and its weight taken away so that
//! its muscles work against its flesh alone, is bent as far forward, then as
//! far back, as its back's aims go, half a second on the way and a second
//! held, and for each pose this prints:
//!
//! - each trunk joint's aim, its turn, and its muscles' torque past what the
//!   stance takes: what the flesh round it resists with;
//! - how far the flesh held to each trunk bone turned (the turn that fits its
//!   points best) against how far the bone did: an outside that does not
//!   follow the spine turns less;
//! - the skin's outline along the back and along the belly, from the foot of
//!   the spine to the foot of the neck: how far its direction turned from end
//!   to end, how much longer or shorter it grew, and the most of that turn
//!   that any tenth of its length took: a tenth where the back bends evenly,
//!   most of it where it kinks at one joint.
//!
//! `RP_DRAW=FILE` writes each pose for `tools/draw_moment.py`.
//! `print_back_standing` prints the same joints' aims, turns and torques, and
//! each trunk bone's lean from upright, while the AI stands with no key.

use super::*;
use crate::profile::Hinge;
use crate::simulation::follow::lean_up;
use crate::simulation::mover::Driven;

/// How long a pose is taken up over, and held before it is read, in seconds.
const BEND_SECONDS: f64 = 0.5;
const HELD_SECONDS: f64 = 1.0;

/// The joints of the trunk the AI turns, by their places among `Hinge::ALL`,
/// the lowest first.
fn back_places() -> Vec<usize> {
    Hinge::ALL
        .iter()
        .enumerate()
        .filter(|(_, hinge)| matches!(hinge, Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head))
        .map(|(place, _)| place)
        .collect()
}

/// The bones of the fighter's back, from the pelvis up to the foot of the
/// neck, with their names.
fn back_bones(rig: &crate::simulation::fighter::Rig) -> Vec<(String, usize)> {
    let Some(spine) = rig.spine else {
        return vec![
            ("lower back".to_string(), rig.lumbar),
            ("chest".to_string(), rig.thoracic),
        ];
    };
    ["L5", "L4", "L3", "L2", "L1", "T10-T12", "T7-T9", "T1-T6"]
        .into_iter()
        .map(String::from)
        .zip(spine.bones)
        .collect()
}

/// The turn that takes the points `from` to `to` best, in radians, the
/// window's way round.
fn turn_between(from: &[Vec2], to: &[Vec2]) -> f64 {
    let count = from.len().max(1) as f64;
    let middle = |points: &[Vec2]| {
        scale(
            points.iter().fold(Vec2::default(), |sum, &at| add(sum, at)),
            1.0 / count,
        )
    };
    let (a, b) = (middle(from), middle(to));
    let (mut across, mut along) = (0.0, 0.0);
    for (&p, &q) in from.iter().zip(to) {
        let (p, q) = (subtract(p, a), subtract(q, b));
        across += p.x * q.y - p.y * q.x;
        along += dot(p, q);
    }
    libm::atan2(across, along)
}

/// What a pose is read by: where every point and bone stands, and each trunk
/// joint's turn and torque.
struct Held {
    points: Vec<Vec2>,
    bones: Vec<(Vec2, Vec2)>,
    turns: Vec<f64>,
    torques: Vec<f64>,
}

fn held(world: &World) -> Held {
    let (rig, frame) = fighter_of(world, 0);
    let reading = read_fighter(world, 0);
    let places = back_places();
    Held {
        points: world.points.iter().map(|point| point.position).collect(),
        bones: world.bones.iter().map(|bone| (bone.a, bone.b)).collect(),
        turns: places.iter().map(|&place| reading.turns[place]).collect(),
        torques: places
            .iter()
            .map(|&place| -frame.facing * world.joint_torque(rig.hinges[place]))
            .collect(),
    }
}

/// The skin's outline behind (`behind`) or in front of the fighter's back, in
/// order from the foot of the spine up to the foot of the neck: each point,
/// and how far up the back it was built.
fn outline_along(world: &World, behind: bool) -> Vec<usize> {
    let (rig, frame) = fighter_of(world, 0);
    let bones: Vec<usize> = back_bones(&rig).into_iter().map(|(_, bone)| bone).collect();
    let mut along: Vec<(f64, usize)> = Vec::new();
    for outline in &world.outlines {
        for &point in outline.points() {
            let at = &world.points[point];
            if at.layer != TissueLayer::Skin
                || at.sheet != world.bones[rig.pelvis].sheet
                || at.is_ghost()
            {
                continue;
            }
            let nearest = bones
                .iter()
                .enumerate()
                .map(|(order, &bone)| {
                    let bone = &world.bones[bone];
                    let t = crate::simulation::segment_t(at.home, bone.home_a, bone.home_b);
                    let on = lerp(bone.home_a, bone.home_b, t);
                    (distance(at.home, on), order as f64 + t, on, *bone)
                })
                .min_by(|p, q| p.0.total_cmp(&q.0));
            let Some((_, up, _, bone)) = nearest else {
                continue;
            };
            // Past either end of the back, the outline is the hips' or the
            // neck's and the shoulders'.
            if up <= 0.0 || up >= bones.len() as f64 {
                continue;
            }
            let way = subtract(bone.home_b, bone.home_a);
            let off = subtract(at.home, bone.home_a);
            let side = (way.x * off.y - way.y * off.x) * frame.facing;
            if (side < 0.0) == behind {
                along.push((up, point));
            }
        }
    }
    along.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
    along.into_iter().map(|(_, point)| point).collect()
}

/// How an outline `line` changed from `before` to `after`: how far its
/// direction turned from end to end (radians, the window's way round), how
/// many times as long it is, and the largest share of the turn that any tenth
/// of its length took.
fn outline_change(line: &[usize], before: &[Vec2], after: &[Vec2]) -> (f64, f64, f64) {
    let length = |at: &[Vec2]| -> f64 {
        line.windows(2)
            .map(|pair| distance(at[pair[0]], at[pair[1]]))
            .sum()
    };
    // Each stretch's own turn, at its middle along the line as it was.
    let mut at = 0.0;
    let mut turns: Vec<(f64, f64, f64)> = Vec::new();
    for pair in line.windows(2) {
        let (p, q) = (
            subtract(before[pair[1]], before[pair[0]]),
            subtract(after[pair[1]], after[pair[0]]),
        );
        let long = hypot(p.x, p.y);
        let turn = libm::atan2(p.x * q.y - p.y * q.x, dot(p, q));
        turns.push((at + long * 0.5, long, turn));
        at += long;
    }
    // Smoothed over a twelfth of the line either way, as the eye takes an
    // outline: one stretch of the mesh turns by the points' own jitter.
    let whole = at.max(EPSILON);
    let smooth = |middle: f64| -> f64 {
        let (mut sum, mut weight) = (0.0, 0.0);
        for &(place, long, turn) in &turns {
            let near = (1.0 - (place - middle).abs() / (whole / 12.0)).max(0.0) * long;
            sum += turn * near;
            weight += near;
        }
        sum / weight.max(EPSILON)
    };
    let cuts = 60;
    let line_turns: Vec<f64> = (0..=cuts)
        .map(|k| smooth(whole * (0.06 + 0.88 * f64::from(k) / f64::from(cuts))))
        .collect();
    let end_to_end = line_turns[cuts as usize] - line_turns[0];
    let tenth = (cuts / 10) as usize;
    let most = (0..line_turns.len() - tenth)
        .map(|k| (line_turns[k + tenth] - line_turns[k]) / end_to_end)
        .fold(0.0, f64::max);
    (
        end_to_end,
        length(after) / length(before).max(EPSILON),
        most,
    )
}

/// A lone fighter on the AI's body, settled, its hips held from nowhere and
/// its weight taken away.
fn weightless_fighter() -> World {
    let settings: Vec<String> = ai_settings()
        .into_iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    let mut materials = crate::simulation::training::ai_materials(&settings);
    materials.legs_carry = false;
    let mut world = create_side_fighter_in(crate::world_frame(), materials);
    world.materials.gravity = 0.0;
    hold_pose(&mut world, [0.0; POSE_JOINTS], [0.0; POSE_JOINTS]);
    world
}

/// Has the fighter's muscles turn its joints from `from` past the stance to
/// `to`, and hold them there.
fn hold_pose(world: &mut World, from: [f64; POSE_JOINTS], to: [f64; POSE_JOINTS]) {
    let dt = world.materials.fixed_dt;
    let stance = fighter_of(world, 0).0.stance.pose();
    let steps = ((BEND_SECONDS + HELD_SECONDS) / dt).round() as usize;
    for step in 1..=steps {
        let come = (step as f64 * dt / BEND_SECONDS).min(1.0);
        let come = come * come * (3.0 - 2.0 * come);
        let mut turns = [0.0; POSE_JOINTS];
        for (turn, (from, to)) in turns.iter_mut().zip(from.iter().zip(&to)) {
            *turn = from + (to - from) * come;
        }
        if let Some(mover) = world.bodies[0].mover.as_mut() {
            mover.driven = Some(Driven {
                pose: stance,
                turns,
                toes: [0.0; 2],
                trunk: None,
            });
        }
        step_world(world, &[]);
    }
}

#[test]
#[ignore = "prints how the AI's fighter's back bends and whether its outside follows; run with --ignored --nocapture"]
fn print_back_bend() {
    let world = weightless_fighter();
    let (rig, frame) = fighter_of(&world, 0);
    let ranges = one_ai::turn_ranges(&world, 0);
    let places = back_places();
    let stood = held(&world);
    let draw = std::env::var("RP_DRAW").ok();
    let mut drawn = vec![crate::simulation::folded_joints::moment_json(
        &world, 0, rig.pelvis,
    )];
    let cm = world.mm_per_px() / 10.0;
    // `RP_BEND=DEGREES` bends the back by that much in all, its two parts
    // each by as much of it as of the whole range, to set two backs side by
    // side at the same bend.
    let asked: Option<f64> = std::env::var("RP_BEND")
        .ok()
        .and_then(|value| value.parse().ok());
    // Forward is the figure's negative way (`fighter::hinge_range`).
    for (number, (name, forward)) in [("forward", true), ("back", false)].into_iter().enumerate() {
        let mut to = [0.0; POSE_JOINTS];
        for &place in &places {
            // The neck and head keep their stance: the back alone is asked.
            if matches!(Hinge::ALL[place], Hinge::Back | Hinge::Mid) {
                to[place] = if forward {
                    ranges[place].0
                } else {
                    ranges[place].1
                };
            }
        }
        if let Some(asked) = asked {
            let all: f64 = to.iter().sum::<f64>().abs().to_degrees();
            for turn in &mut to {
                *turn *= (asked / all.max(1.0e-9)).min(1.0);
            }
        }
        let mut posed = world.clone();
        hold_pose(&mut posed, [0.0; POSE_JOINTS], to);
        drawn.push(crate::simulation::folded_joints::moment_json(
            &posed,
            number + 1,
            rig.pelvis,
        ));
        let now = held(&posed);
        println!("The back bent as far {name} as its aims go:");
        for (k, &place) in places.iter().enumerate() {
            let turned = now.turns[k] - stood.turns[k];
            let resisted = now.torques[k] - stood.torques[k];
            println!(
                "  {:<12} aimed {:+6.1} deg, turned {:+6.1}; its muscles pull {:+5.0} N m more than in the stance{}",
                crate::simulation::training::place_name(place),
                to[place].to_degrees(),
                turned.to_degrees(),
                resisted,
                if turned.abs() > 0.05 {
                    format!(", {:.0} N m a radian", (resisted / turned).abs())
                } else {
                    String::new()
                }
            );
            // Whether the muscles give what their stiffness asks for how far
            // the joint stands from its aim, and what else holds it: its
            // range's stop, or its muscles not switched on as far.
            let joint = &posed.bone_joints[rig.hinges[place]];
            let short = to[place] - now.turns[k];
            println!(
                "  {:<12} stands {:+.1} deg short of its aim: at {:.0} N m a radian its muscles would pull {:+.0} N m, and pull {:+.0} (switched on {:.2} and {:.2}); its stop gives {:+.0} N m",
                "",
                short.to_degrees(),
                joint.drive.stiffness,
                short * joint.drive.stiffness,
                now.torques[k],
                joint.drive.activation[0],
                joint.drive.activation[1],
                -frame.facing * posed.joint_effort(rig.hinges[place]).map_or(0.0, |effort| effort.1),
            );
        }
        if let Some(spine) = rig.spine {
            use crate::simulation::spine::LEVELS;
            let turns: Vec<String> = spine
                .joints
                .iter()
                .zip(&LEVELS)
                .map(|(&joint, level)| {
                    let turn = |world: &World| world.joint_turn(joint).unwrap_or(0.0);
                    let turned = -frame.facing * (turn(&posed) - turn(&world));
                    let joint = &posed.bone_joints[joint];
                    let now = turn(&posed);
                    let past = now - now.clamp(joint.min_angle, joint.max_angle);
                    format!(
                        "{} {:+.1}{}",
                        level.name,
                        turned.to_degrees(),
                        if past != 0.0 {
                            format!(" ({:+.1} past)", (-frame.facing * past).to_degrees())
                        } else {
                            String::new()
                        }
                    )
                })
                .collect();
            println!("  joint by joint (deg): {}", turns.join(", "));
        }
        // The flesh of each part of the back against the bones it is held
        // to, each point's two by their weights.
        let bone_turn = |bone: usize| {
            let own = |(a, b): (Vec2, Vec2)| subtract(b, a);
            let (was, is) = (own(stood.bones[bone]), own(now.bones[bone]));
            libm::atan2(was.x * is.y - was.y * is.x, dot(was, is))
        };
        let parts = match rig.spine {
            Some(spine) => {
                let (lower, chest) = spine.bones.split_at(crate::simulation::spine::LUMBAR);
                [lower.to_vec(), chest.to_vec()]
            }
            None => [vec![rig.lumbar], vec![rig.thoracic]],
        };
        for (name, bones) in ["lower back", "chest"].into_iter().zip(&parts) {
            for (layer, what) in [(TissueLayer::Muscle, "muscle"), (TissueLayer::Skin, "skin")] {
                let carried: Vec<usize> = (0..posed.points.len())
                    .filter(|&point| {
                        posed.points[point].layer == layer
                            && bones.contains(&posed.point_holds[point].posture.bones[0])
                    })
                    .collect();
                let gather =
                    |at: &[Vec2]| carried.iter().map(|&point| at[point]).collect::<Vec<_>>();
                let flesh = turn_between(&gather(&stood.points), &gather(&now.points));
                let held: f64 = carried
                    .iter()
                    .flat_map(|&point| {
                        let hold = posed.point_holds[point].posture;
                        (0..2).map(move |slot| (hold.bones[slot], hold.weights[slot]))
                    })
                    .filter(|&(bone, weight)| weight > 0.0 && bone < now.bones.len())
                    .map(|(bone, weight)| weight * bone_turn(bone))
                    .sum::<f64>()
                    / carried.len().max(1) as f64;
                println!(
                    "  the {name:<10}'s {what:<6} ({:3} points) turned {:+6.1} deg, the bones it is held to {:+6.1}: {:3.0}% of it",
                    carried.len(),
                    flesh.to_degrees() * frame.facing,
                    held.to_degrees() * frame.facing,
                    100.0 * flesh / held
                );
            }
        }
        for (what, behind) in [("back", true), ("belly and chest", false)] {
            let line = outline_along(&world, behind);
            let (turn, longer, most) = outline_change(&line, &stood.points, &now.points);
            let long: f64 = line
                .windows(2)
                .map(|pair| distance(stood.points[pair[0]], stood.points[pair[1]]))
                .sum();
            println!(
                "  the outline along the {what} ({} points, {:.0} cm) turned {:+6.1} deg from end to end and is {:+.0}% longer ({:+.1} cm); the most in a tenth of it: {:.0}% of the turn",
                line.len(),
                long * cm,
                turn.to_degrees() * frame.facing,
                100.0 * (longer - 1.0),
                long * cm * (longer - 1.0),
                100.0 * most
            );
        }
        let torn = posed.springs.iter().filter(|spring| spring.broken).count()
            - world.springs.iter().filter(|spring| spring.broken).count();
        let slipped = posed
            .bone_joints
            .iter()
            .filter(|joint| joint.subluxated)
            .count();
        println!("  fibres torn on the way: {torn}; joints slipped: {slipped}");
    }
    if let Some(path) = draw {
        std::fs::write(&path, drawn.join("\n") + "\n").expect("RP_DRAW's file");
        println!("the stance, bent forward and bent back -> {path}");
    }
}

#[test]
#[ignore = "prints the AI's fighter's back while it stands with no key; run with --ignored --nocapture"]
fn print_back_standing() {
    let mut world = fighters_at(0.9);
    let dt = world.materials.fixed_dt;
    let places = back_places();
    let names: Vec<String> = places
        .iter()
        .map(|&place| crate::simulation::training::place_name(place))
        .collect();
    let ranges = one_ai::turn_ranges(&world, 0);
    for (name, &place) in names.iter().zip(&places) {
        println!(
            "{name}: turns {:+.0} to {:+.0} deg",
            ranges[place].0.to_degrees(),
            ranges[place].1.to_degrees()
        );
    }
    println!("Standing with no key, the left fighter (forward negative for a joint; a lean forward positive):");
    for step in 1..=300 {
        step_world(&mut world, &[]);
        if step != 55 && (step < 60 || step % 30 != 0) {
            continue;
        }
        let (rig, frame) = fighter_of(&world, 0);
        let now = held(&world);
        let joints: Vec<String> = places
            .iter()
            .enumerate()
            .map(|(k, &place)| {
                let joint = &world.bone_joints[rig.hinges[place]];
                format!(
                    "{} aimed {:+.0} turned {:+.0} ({:+.0} N m)",
                    names[k],
                    (-frame.facing * joint.drive.swing).to_degrees(),
                    now.turns[k].to_degrees(),
                    now.torques[k]
                )
            })
            .collect();
        let pelvis = &world.bones[rig.pelvis];
        let mut leans = vec![format!(
            "hips {:+.0}",
            lean_up(frame.own(pelvis.b), frame.own(pelvis.a)).to_degrees()
        )];
        let ends = |bone: usize| (world.bones[bone].a, world.bones[bone].b);
        for (name, (low, high)) in [
            ("lower back", world.lower_back_ends(&rig)),
            ("chest", world.chest_ends(&rig)),
            ("neck", ends(rig.cervical)),
            ("head", ends(rig.skull)),
        ] {
            leans.push(format!(
                "{name} {:+.0}",
                lean_up(frame.own(low), frame.own(high)).to_degrees()
            ));
        }
        println!(
            "  {:.2} s: {}\n          leans: {}{}",
            step as f64 * dt,
            joints.join("; "),
            leans.join(", "),
            if world.fighter_fallen(0) {
                "   DOWN"
            } else {
                ""
            }
        );
    }
}
