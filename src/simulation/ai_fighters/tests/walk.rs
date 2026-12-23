//! How an AI's fighter stands and steps when told to (`cargo test --release
//! --lib print_ai_walk -- --ignored --nocapture`, `RP_AIS=RUN\ais`): the
//! check of the MuJoCo practice gym's AIs (2026-12-13,
//! `tools/motion/mujoco/`), which learn only to stand and to step forward and
//! back, and of any other AI the same way.
//!
//! The left fighter is told, from a moment of its stance: stand 4 s, then
//! one step in, one out, one out and one in, each key pressed once (a step
//! walks 0.6 s, `WALK_SECONDS`) and followed by 2 s of standing; the right one
//! stands `RP_SPACING` body heights off (0.9 if not: far enough that the left
//! one's step in does not reach it, near enough for an AI that watches the
//! other fighter, and inside the game's world, which is 4 m wide), told
//! nothing. Eight such plays, each begun a few steps later than the last (as
//! `print_ai_reaction` presses), on all cores. For standing, stepping in and
//! stepping out: how fast the hips went along the floor while the step was
//! asked (0.7 s; the step's pay asks 1.03 m/s in and 0.99 out,
//! `one_ai::STEP_IN_SPEED`), how far, the falls (the fighter going down,
//! `World::fighter_fallen`), the share of steps down, how far the hands
//! stood off their guards (`World::guard_off`), and each joint group's
//! wobble against the recorded person's (`print_punch_reach_and_shake`'s
//! measure); and how far one press carries the hips, up to 1.5 s after it.
//! Then how near steps in pressed again and again bring it to the other one, as
//! a player walks in, and how far steps out pressed so take it off. A first
//! check that an AI stands and steps at all; the falls in the random fights
//! (`quick_check.ps1`) are the fuller one.

use super::*;

/// The left fighter's script: what it is told at a part's start, and how
/// long the part lasts.
const SCRIPT: [(Option<Move>, f64); 9] = [
    (None, 4.0),
    (Some(Move::StepIn), 0.7),
    (None, 2.0),
    (Some(Move::StepOut), 0.7),
    (None, 2.0),
    (Some(Move::StepOut), 0.7),
    (None, 2.0),
    (Some(Move::StepIn), 0.7),
    (None, 2.0),
];
const PART_NAMES: [&str; 3] = ["stand", "step in", "step out"];
/// How long after a step's key its fighter's hips are looked at, in seconds:
/// a step goes on after the 0.7 s its part lasts.
const MOMENTS: [f64; 5] = [0.25, 0.5, 0.75, 1.0, 1.5];

/// Which of `PART_NAMES` a part of the script is.
fn kind(made: Option<Move>) -> usize {
    match made {
        None => 0,
        Some(Move::StepIn) => 1,
        _ => 2,
    }
}

#[derive(Default, Clone)]
struct Part {
    metres: f64,
    seconds: f64,
    falls: u32,
    down_steps: u32,
    steps: u32,
    guard: f64,
    guard_steps: u32,
    wobble: [(f64, u32); 4],
    /// How far the hips had gone at each of `MOMENTS` after a key, in metres,
    /// summed over the keys, and how many keys.
    went: [f64; MOMENTS.len()],
    keys: u32,
}

#[test]
#[ignore = "prints how an AI's fighter stands and steps when told to; run with --ignored --nocapture"]
fn print_ai_walk() {
    let spacing = std::env::var("RP_SPACING")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.9);
    let starts: Vec<usize> = (0..8).map(|k| 90 + 7 * k).collect();
    let plays = crate::simulation::on_all_cores::all_in_order(starts.len(), |index| {
        let mut world = fighters_at(spacing);
        let dt = world.materials.fixed_dt;
        let metres = METRES;
        for _ in 0..starts[index] {
            step_world(&mut world, &[]);
        }
        let mut parts = vec![Part::default(); PART_NAMES.len()];
        let mut was_down = world.fighter_fallen(0);
        let mut turns: Vec<[f64; ACTION_SIZE]> = Vec::new();
        // The last step's key: which way, where the hips were, and how long ago.
        let mut key = (0, 0.0, f64::INFINITY);
        for &(made, seconds) in &SCRIPT {
            if made.is_some() {
                key = (kind(made), read_fighter(&world, 0).hips.0, 0.0);
                parts[key.0].keys += 1;
            }
            let steps = (seconds / dt).round() as usize;
            let from = read_fighter(&world, 0).hips.0;
            turns.clear();
            for step in 0..steps {
                let pressed: Vec<(usize, Move)> = match made {
                    Some(made) if step == 0 => vec![(0, made)],
                    _ => Vec::new(),
                };
                step_world(&mut world, &pressed);
                for (at, moment) in MOMENTS.iter().enumerate() {
                    if key.2 < *moment && key.2 + dt >= *moment {
                        let gone = read_fighter(&world, 0).hips.0 - key.1;
                        parts[key.0].went[at] += gone * metres;
                    }
                }
                key.2 += dt;
                let part = &mut parts[kind(made)];
                let down = world.fighter_fallen(0);
                if down && !was_down {
                    part.falls += 1;
                }
                was_down = down;
                part.steps += 1;
                if down {
                    part.down_steps += 1;
                    turns.clear();
                    continue;
                }
                for side in [Side::Lead, Side::Rear] {
                    part.guard += world.guard_off(0, side);
                    part.guard_steps += 1;
                }
                // Read once an action, a thirtieth of a second apart.
                if step % STEPS_PER_ACTION == 0 {
                    turns.push(read_fighter(&world, 0).turns);
                    let n = turns.len();
                    if n >= 3 {
                        add_wobble(
                            &mut part.wobble,
                            &turns[n - 3],
                            &turns[n - 2],
                            &turns[n - 1],
                        );
                    }
                }
            }
            let part = &mut parts[kind(made)];
            part.metres += (read_fighter(&world, 0).hips.0 - from) * metres;
            part.seconds += steps as f64 * dt;
        }
        parts
    });
    let recorded = recorded_wobble();
    println!(
        "The left fighter told to stand and step ({} plays, the other {spacing} body heights off, told nothing):",
        plays.len()
    );
    for (at, name) in PART_NAMES.iter().enumerate() {
        let each: Vec<&Part> = plays.iter().map(|parts| &parts[at]).collect();
        let speeds: Vec<f64> = each.iter().map(|p| p.metres / p.seconds).collect();
        let mut sorted = speeds.clone();
        sorted.sort_by(f64::total_cmp);
        let falls: u32 = each.iter().map(|p| p.falls).sum();
        let down: u32 = each.iter().map(|p| p.down_steps).sum();
        let steps: u32 = each.iter().map(|p| p.steps).sum();
        let guard: f64 = each.iter().map(|p| p.guard).sum::<f64>()
            / f64::from(each.iter().map(|p| p.guard_steps).sum::<u32>().max(1));
        let mut wobble = [(0.0f64, 0u32); 4];
        for part in &each {
            for (sum, mine) in wobble.iter_mut().zip(part.wobble) {
                sum.0 += mine.0;
                sum.1 += mine.1;
            }
        }
        let times = |group: usize| {
            wobble_degrees(wobble[group]) / wobble_degrees(recorded[group]).max(1e-9)
        };
        println!(
            "  {:>8} {:.1} s: hips {:+.2} m/s (least {:+.2}, most {:+.2}), {:+.2} m; {falls} falls, down {:.0}% of steps; hands off guard {:.1} cm; shake (times the person's) arms {:.1}, trunk {:.1}, neck and head {:.1}, legs {:.1}",
            name,
            each[0].seconds,
            speeds.iter().sum::<f64>() / speeds.len() as f64,
            sorted[0],
            sorted[sorted.len() - 1],
            each.iter().map(|p| p.metres).sum::<f64>() / each.len() as f64,
            100.0 * f64::from(down) / f64::from(steps.max(1)),
            100.0 * guard,
            times(0),
            times(1),
            times(2),
            times(3),
        );
        let keys: u32 = each.iter().map(|p| p.keys).sum();
        if keys > 0 {
            let gone: Vec<String> = (0..MOMENTS.len())
                .map(|at| {
                    let sum: f64 = each.iter().map(|p| p.went[at]).sum();
                    format!(
                        "{:+.0} cm at {} s",
                        100.0 * sum / f64::from(keys),
                        MOMENTS[at]
                    )
                })
                .collect();
            println!("           one press: {}", gone.join(", "));
        }
    }
    for made in [Move::StepIn, Move::StepOut] {
        for every in PRESSED_EVERY {
            let apart: Vec<String> = pressed_again(made, every)
                .iter()
                .map(|apart| format!("{apart:.2}"))
                .collect();
            println!(
                "  {made:?} pressed every {every} s: the two stand {} body heights apart, second by second",
                apart.join(", ")
            );
        }
    }
}

/// How often a player walking presses a step's key, in seconds: a quick one,
/// one a step, and an unhurried one.
const PRESSED_EVERY: [f64; 3] = [0.25, 0.5, 1.0];
/// How near two fighters stand for a player to press no more steps in, in body
/// heights: within a punch's reach, as the Fight game's tests walk in.
const NEAR_ENOUGH: f64 = 0.56;
/// How long the steps are pressed, in seconds.
const WALKING_SECONDS: usize = 8;

/// How far apart the two fighters stand at each second (`World::fighter_stands`)
/// as the left one is told `made` every `every` seconds, a step in only while
/// the other is not near enough; the right one is told nothing.
fn pressed_again(made: Move, every: f64) -> Vec<f64> {
    let into = made == Move::StepIn;
    let mut world = if into { fighters() } else { fighters_at(0.6) };
    let height = crate::world_frame().height;
    let apart = |world: &World| {
        let stands = |body| world.fighter_stands(body).expect("a fighter");
        (stands(1) - stands(0)) / height
    };
    // Its AI takes a fighter after a second in its stance.
    for _ in 0..70 {
        step_world(&mut world, &[]);
    }
    let a_second = (1.0 / world.materials.fixed_dt).round() as usize;
    let between = (every * a_second as f64).round() as usize;
    let mut told = Vec::with_capacity(WALKING_SECONDS);
    for step in 0..WALKING_SECONDS * a_second {
        let press = step % between == 0 && (!into || apart(&world) > NEAR_ENOUGH);
        let keys = [(0, made)];
        step_world(&mut world, if press { &keys } else { &[] });
        if (step + 1) % a_second == 0 {
            told.push(apart(&world));
        }
    }
    told
}

/// A fighter told to step in again and again walks up to the other one within
/// three seconds and stays there, however fast its key is pressed. On the first
/// whole feet (`feet.rs`), whose boots gripped the floor only under the ends of
/// their toes' bones, the AI then walked the fighter in and slid it back out,
/// 1.2 body heights off after 7 s, which every other check here had missed
/// (2026-12-23).
#[test]
fn steps_in_pressed_again_and_again_walk_in() {
    for every in PRESSED_EVERY {
        let apart = pressed_again(Move::StepIn, every);
        assert!(
            apart[2..].iter().all(|&apart| apart < NEAR_ENOUGH + 0.06),
            "told to step in every {every} s, the fighter stands {apart:.2?} body heights off, second by second"
        );
    }
}
