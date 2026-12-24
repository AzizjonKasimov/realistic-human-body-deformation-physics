//! What puts a joint out of place in the AI's fights (`print_joint_slips`).

use super::super::super::side_fights::RandomMoves;
use super::super::super::*;
use super::fighters_set_from;

/// The first step of random fight `seed` that puts a joint out of place or
/// tears it, with the joints it does that to.
fn first_slip(seed: u64, steps: usize) -> Option<(usize, Vec<usize>)> {
    let mut found = None;
    play(seed, steps, |world, step, before| {
        let now: Vec<usize> = (0..before.len())
            .filter(|&joint| {
                let joint_now = &world.bone_joints[joint];
                (joint_now.subluxated || joint_now.broken) && !before[joint]
            })
            .collect();
        if now.is_empty() {
            return true;
        }
        found = Some((step, now));
        false
    });
    found
}

/// Plays random fight `seed`, `after` seeing the world after each step with
/// which joints were out of place before it, until it says to stop.
fn play(seed: u64, steps: usize, mut after: impl FnMut(&mut World, usize, &[bool]) -> bool) {
    let mut world = fighters_set_from(0, crate::SIDE_FIGHTER_SPACING);
    let dt = world.materials.fixed_dt;
    let mut moves = RandomMoves::new(seed);
    for step in 0..steps {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        let out: Vec<bool> = world
            .bone_joints
            .iter()
            .map(|joint| joint.subluxated || joint.broken)
            .collect();
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        if !after(&mut world, step, &out) {
            return;
        }
    }
}

/// Random fights of the AI's (`RP_SEEDS=1-400`), and for each that puts a
/// joint out of place, the last steps before it: the blows passed on and the
/// weight of what they moved, the load on the joint's bones, how far its hold
/// is stretched, and what each phase of the step did to the bone the joint
/// hangs on (`inspect::follow_bone`).
#[test]
#[ignore = "prints what puts joints out of place; run with --ignored --nocapture"]
fn print_joint_slips() {
    let seeds: Vec<u64> = {
        let text = std::env::var("RP_SEEDS").unwrap_or("1-24".into());
        text.split(',')
            .flat_map(|part| {
                let (from, to) = part.split_once('-').unwrap_or((part, part));
                from.trim().parse::<u64>().expect("a seed")..=to.trim().parse().expect("a seed")
            })
            .collect()
    };
    let steps = 1200;
    let told = on_all_cores::all_in_order(seeds.len(), |at| {
        let seed = seeds[at];
        let (slipped_at, joints) = first_slip(seed, steps)?;
        let mut told = format!("fight {seed}, step {slipped_at}: joints {joints:?} out of place\n");
        let mut flesh = Vec::new();
        let each_run = std::env::var("RP_RUNS").is_ok();
        play(seed, steps, |world, step, _| {
            let joint = world.bone_joints[joints[0]];
            if step + 5 == slipped_at {
                flesh = crate::inspect::follow_bone(world, joint.a);
                return true;
            }
            if step + 5 < slipped_at {
                return true;
            }
            let mm = world.mm_per_px();
            // What each bone moves with its flesh, reckoned within a step only.
            let mut weighed = world.clone();
            weighed.measure_bone_pieces();
            let weight = |bone: usize| {
                weighed.bone_pieces[bone]
                    .as_ref()
                    .map_or(0.0, |piece| piece.mass * soft::KG_PER_MASS)
            };
            told += &format!("  step {step}\n");
            for punch in world.landed_punches() {
                told += &format!(
                    "    fighter {} lands a {:?} on fighter {}'s {:?} at {:.1} m/s, {:.1} kg behind it\n",
                    punch.by,
                    punch.kind,
                    punch.on,
                    punch.struck,
                    punch.speed,
                    punch.weight
                );
            }
            for (by, met) in &world.blows_met {
                told += &format!(
                    "    fighter {by}'s blow goes to bone {} ({:?}, carried by {}), a piece of {:.1} kg, {:.1} N s\n",
                    met.struck,
                    world.bones[met.struck].part,
                    world.carrier(met.struck),
                    weight(met.struck),
                    met.impulse * soft::KG_PER_MASS * mm * 0.001
                );
            }
            for &index in &joints {
                let joint = world.bone_joints[index];
                let (a, b) = (world.bones[joint.a], world.bones[joint.b]);
                let apart = distance(joint_seat(&joint, &a, a.a, a.b), bone_point(b, joint.t_b));
                told += &format!(
                    "    joint {index}: bones {} ({:?}, {:.1} kg) and {} ({:?}, {:.1} kg), {:.1} mm apart of {:.1}, loads {:.0} and {:.0}\n",
                    joint.a,
                    a.part,
                    weight(joint.a),
                    joint.b,
                    b.part,
                    weight(joint.b),
                    apart * mm,
                    joint.rest * mm,
                    a.load,
                    b.load
                );
            }
            for line in crate::inspect::followed_phases(world, joint.a, &flesh, 0.3, each_run) {
                told += &format!("      {line}\n");
            }
            step < slipped_at
        });
        Some(told)
    });
    let slipped = told.iter().flatten().count();
    for line in told.iter().flatten() {
        println!("{line}");
    }
    println!(
        "{slipped} of {} fights put a joint out of place",
        seeds.len()
    );
}
