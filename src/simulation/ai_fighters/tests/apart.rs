//! How far apart the two fighters stand in the random fights, and what moves
//! each of them nearer or farther (2026-12-25: on the skeleton solved whole,
//! `Materials::one_skeleton`, they came to stand 20 cm farther apart than on
//! the one solved joint by joint, though one step went as far on both).

use super::*;
use crate::simulation::on_all_cores::all_in_order;

/// What a fighter was doing or what had just happened to it, the first that
/// holds.
const DOING: [&str; 7] = [
    "down or getting up",
    "just hit",
    "its punch just landed",
    "punching",
    "stepping in",
    "stepping back",
    "standing",
];

/// What moved the place a fighter's steps send it to (`one_ai::place_kept`).
const PLACED: [&str; 5] = [
    "a step in's key",
    "a step back's key",
    "drawn forward with it",
    "drawn back with it",
    "a fall",
];

/// How long after a blow what a fighter does still counts as the blow's, in
/// steps.
const JUST: usize = 30;

/// What moved the fighters of one or more fights: how far forward each thing
/// of [`DOING`] took them, in body heights, and for how many steps; how far
/// each of [`PLACED`] took their places, and how often; the distance between
/// them each second, summed; and the punches thrown and landed.
#[derive(Clone)]
struct Moved {
    forward: [f64; DOING.len()],
    steps: [u32; DOING.len()],
    placed: [(f64, u32); PLACED.len()],
    apart: Vec<f64>,
    punches: [u32; 2],
}

fn moved_in(seed: u64, seconds: usize, settings: &str) -> Moved {
    let mut set = ai_settings();
    set.extend(crate::parse_settings(&[settings.to_owned()]).expect("a side's settings"));
    let materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    let mut world = with_ais(create_side_fighters_with(
        materials,
        SIDE_FIGHTER_SPACING,
        &set,
    ));
    let height = crate::world_frame().height;
    let mut moves = RandomMoves::new(seed);
    let mut found = Moved {
        forward: [0.0; DOING.len()],
        steps: [0; DOING.len()],
        placed: [(0.0, 0); PLACED.len()],
        apart: Vec::new(),
        punches: [0; 2],
    };
    let mut hit = [usize::MAX; 2];
    let mut landed = [usize::MAX; 2];
    let mut stood = [0, 1].map(|body| one_ai::stands_at(&read_fighter(&world, body)));
    let mut places = [None::<f64>; 2];
    let mut fell = [false; 2];
    let mut clips = [(Clip::Stand, 0.0f64); 2];
    for step in 0..seconds * 60 {
        let keys: Vec<(usize, Move)> = moves
            .next_step()
            .into_iter()
            .enumerate()
            .filter_map(|(body, made)| made.map(|made| (body, made)))
            .collect();
        step_world(&mut world, &keys);
        for punch in world.landed_punches() {
            (landed[punch.by], hit[punch.on]) = (step, step);
            found.punches[1] += 1;
        }
        for body in 0..2 {
            let at = one_ai::stands_at(&read_fighter(&world, body));
            let ai = world.bodies[body].ai.as_ref().expect("its AI");
            let just = |since: usize| step.checked_sub(since).is_some_and(|ago| ago < JUST);
            let doing = if world.fighter_fallen(body) {
                0
            } else if just(hit[body]) {
                1
            } else if just(landed[body]) {
                2
            } else if ai.clip.is_strike() {
                3
            } else if let Some(walk) = ai.walk {
                if walk.forward {
                    4
                } else {
                    5
                }
            } else {
                6
            };
            found.forward[doing] += at - stood[body];
            found.steps[doing] += 1;
            stood[body] = at;
            if ai.clip.is_strike() && (clips[body].0 != ai.clip || ai.move_age < clips[body].1) {
                found.punches[0] += 1;
            }
            clips[body] = (ai.clip, ai.move_age);
            // A place given up in a fall is found again where it gets up: the
            // fall's whole way is one move.
            if world.fighter_fallen(body) {
                fell[body] = true;
            } else if let Some(now) = ai.place {
                let was = places[body].replace(now).unwrap_or(now);
                let by = match ai.walk {
                    _ if fell[body] => 4,
                    Some(walk) if world.just_pressed(&walk) => usize::from(!walk.forward),
                    _ if now > was => 2,
                    _ => 3,
                };
                found.placed[by].0 += now - was;
                found.placed[by].1 += u32::from(was != now);
                fell[body] = false;
            }
        }
        if step % 60 == 59 {
            let hips = |body: usize| {
                let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
                world.bones[rig.pelvis].b.x
            };
            found.apart.push((hips(1) - hips(0)).abs() / height);
        }
    }
    found
}

/// Prints how far apart the fighters stand in random fights, second by second,
/// what they were doing as they came nearer or went farther, and what moved
/// the places they stand at, on each side of `RP_SIDES` (settings, as `RP_SET`
/// takes them, the sides parted by `;`; the skeleton solved joint by joint and
/// whole if not): `cargo test --release --lib print_how_far_apart -- --ignored
/// --nocapture`. `RP_FIGHTS` (16), `RP_FIRST` (1) and `RP_SECONDS` (20) choose
/// the fights.
#[test]
#[ignore = "prints how far apart the fighters stand; run with --ignored --nocapture"]
fn print_how_far_apart() {
    let number = |name: &str, otherwise: usize| -> usize {
        std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
    };
    let (fights, first) = (number("RP_FIGHTS", 16), number("RP_FIRST", 1));
    let seconds = number("RP_SECONDS", 20);
    let sides: Vec<String> = std::env::var("RP_SIDES")
        .unwrap_or_else(|_| "one_skeleton=false;one_skeleton=true".into())
        .split(';')
        .map(str::to_owned)
        .collect();
    let all = all_in_order(sides.len() * fights, |index| {
        moved_in(
            (first + index % fights) as u64,
            seconds,
            &sides[index / fights],
        )
    });
    // Centimetres for a body height, and the fighters whose moves are summed.
    let cm = 100.0 * crate::scenarios::BODY_HEIGHT_M;
    let fighters = (2 * fights) as f64;
    println!(
        "{fights} fights of {seconds} s; forward is toward the other fighter; cm a fighter a fight"
    );
    for (side, name) in sides.iter().enumerate() {
        let played = &all[side * fights..(side + 1) * fights];
        let average = |of: &dyn Fn(&Moved) -> f64| played.iter().map(of).sum::<f64>() / fighters;
        println!("{name}:");
        let gaps: Vec<String> = (0..seconds)
            .step_by(2)
            .map(|second| {
                let gap = 2.0 * average(&|fight| fight.apart[second]);
                format!("{gap:.2}")
            })
            .collect();
        let whole = 2.0
            * average(&|fight| fight.apart.iter().sum::<f64>() / fight.apart.len().max(1) as f64);
        println!(
            "  hips apart every 2 s from 1 s on, in body heights: {}; on average {whole:.3}",
            gaps.join(" ")
        );
        let sum = |which: usize| {
            played
                .iter()
                .map(|fight| f64::from(fight.punches[which]))
                .sum::<f64>()
        };
        println!(
            "  punches thrown {:.0}, landed {:.0} ({:.0}%)",
            sum(0),
            sum(1),
            100.0 * sum(1) / sum(0).max(1.0)
        );
        for (index, what) in DOING.iter().enumerate() {
            let took = average(&|fight| f64::from(fight.steps[index])) / 60.0;
            let went = cm * average(&|fight| fight.forward[index]);
            println!(
                "  {what:<24} {took:5.2} s  {went:+7.1} cm  {:+6.1} cm/s",
                went / took.max(1e-9)
            );
        }
        for (index, what) in PLACED.iter().enumerate() {
            let went = cm * average(&|fight| fight.placed[index].0);
            let times = average(&|fight| f64::from(fight.placed[index].1));
            println!("  its place: {what:<24} {times:6.2} times  {went:+7.1} cm");
        }
    }
}

/// How long after a punch's key its fighters are looked at, in steps.
const AFTER: [usize; 4] = [12, 30, 60, 120];

/// How far one punch took both fighters forward, in centimetres, at each of
/// [`AFTER`]: the puncher and the other; and whether it landed.
struct Thrown {
    went: [[f64; 2]; AFTER.len()],
    landed: bool,
}

/// The left fighter told `made`, `start` steps after the two began `spacing`
/// body heights apart, the right one told nothing.
fn thrown_at(settings: &str, spacing: f64, made: Option<Move>, start: usize) -> Thrown {
    let mut set = ai_settings();
    set.extend(crate::parse_settings(&[settings.to_owned()]).expect("a side's settings"));
    let materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    let mut world = with_ais(create_side_fighters_with(materials, spacing, &set));
    for _ in 0..start {
        step_world(&mut world, &[]);
    }
    let read = |world: &World| [0, 1].map(|body| one_ai::stands_at(&read_fighter(world, body)));
    let from = read(&world);
    let cm = 100.0 * crate::scenarios::BODY_HEIGHT_M;
    let mut found = Thrown {
        went: [[0.0; 2]; AFTER.len()],
        landed: false,
    };
    for step in 1..=AFTER[AFTER.len() - 1] {
        let keys: Vec<(usize, Move)> = made
            .filter(|_| step == 1)
            .map(|made| (0, made))
            .into_iter()
            .collect();
        step_world(&mut world, &keys);
        found.landed |= world.landed_punches().iter().any(|punch| punch.by == 0);
        if let Some(at) = AFTER.iter().position(|&after| after == step) {
            let now = read(&world);
            found.went[at] = [0, 1].map(|body| cm * (now[body] - from[body]));
        }
    }
    found
}

/// Prints how far one punch takes both fighters, on each side of `RP_SIDES`
/// (`print_how_far_apart`), from each of `RP_SPACINGS` body heights apart
/// (0.50, 0.60, 0.70 and 1.1, where it meets nobody), averaged over eight
/// throws begun a few steps apart, less what they drift told nothing
/// (`cargo test --release --lib print_one_punch_apart -- --ignored
/// --nocapture`).
#[test]
#[ignore = "prints how far one punch takes two fighters apart; run with --ignored --nocapture"]
fn print_one_punch_apart() {
    const THROWS: usize = 8;
    let sides: Vec<String> = std::env::var("RP_SIDES")
        .unwrap_or_else(|_| "one_skeleton=false;one_skeleton=true".into())
        .split(';')
        .map(str::to_owned)
        .collect();
    let spacings: Vec<f64> =
        std::env::var("RP_SPACINGS").map_or(vec![0.50, 0.60, 0.70, 1.1], |list| {
            list.split(',')
                .map(|value| value.trim().parse().expect("a spacing"))
                .collect()
        });
    let told = [None, Some(Move::Jab), Some(Move::Cross)];
    let rows = spacings.len() * told.len();
    let all = all_in_order(sides.len() * rows * THROWS, |index| {
        let (row, throw) = (index / THROWS % rows, index % THROWS);
        thrown_at(
            &sides[index / (rows * THROWS)],
            spacings[row / told.len()],
            told[row % told.len()],
            60 + 7 * throw,
        )
    });
    println!(
        "cm forward after one punch, the puncher and the other, less their drift told nothing:"
    );
    for (side, name) in sides.iter().enumerate() {
        println!("{name}:");
        for (which, spacing) in spacings.iter().enumerate() {
            let throws = |kind: usize| {
                let from = (side * rows + which * told.len() + kind) * THROWS;
                &all[from..from + THROWS]
            };
            for (kind, made) in told.iter().enumerate() {
                let Some(made) = made else { continue };
                let landed = throws(kind).iter().filter(|throw| throw.landed).count();
                let line: Vec<String> = AFTER
                    .iter()
                    .enumerate()
                    .map(|(at, after)| {
                        let [by, on] = [0, 1].map(|body| {
                            let mean = |kind: usize| {
                                (throws(kind).iter())
                                    .map(|throw| throw.went[at][body])
                                    .sum::<f64>()
                                    / THROWS as f64
                            };
                            mean(kind) - mean(0)
                        });
                        format!("{:.1} s {by:+5.1} {on:+5.1}", *after as f64 / 60.0)
                    })
                    .collect();
                println!(
                    "  {spacing:.2} {:<6} landed {landed}/{THROWS}   {}",
                    format!("{made:?}"),
                    line.join("   ")
                );
            }
        }
    }
}
