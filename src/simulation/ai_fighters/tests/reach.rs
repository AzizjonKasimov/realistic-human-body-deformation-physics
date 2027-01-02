//! From how far away an AI's punches land (`cargo test --release --lib
//! print_reach -- --ignored --nocapture`, `RP_AIS` for a training run's AI):
//! two fighters built from near to far stand a second and a half in their
//! stance, then the left one is told one jab, or one cross, and the right one
//! nothing. For each distance: how far apart they stand as the key is pressed,
//! where the puncher's shoulders and the other's head are by then against
//! where each stands, and whether the fist lands on the head and how fast.
//! `print_ai_diagnosis` throws them from three distances; one a centimetre and
//! a half nearer or farther can part a hit from a miss.

use super::*;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::fighter_of;

/// The distances the fighters are built at, in hundredths of a body height.
const FROM: usize = 24;
const TO: usize = 66;
/// How long they stand before the key, and how long the punch is watched, in
/// steps.
const STANDING: usize = 90;
const WATCHED: usize = 60;

/// One punch from one distance: how far apart the two stand at its key, the
/// puncher's shoulders and hips and the other's skull forward of where each
/// stands, in body heights, and the speed it landed on the head at.
struct Thrown {
    apart: f64,
    shoulders: f64,
    hips: f64,
    skull: f64,
    landed: Option<f64>,
}

fn throw(made: Move, spacing: f64) -> Thrown {
    let mut world = fighters_at(spacing);
    for _ in 0..STANDING {
        step_world(&mut world, &[]);
    }
    let height = crate::world_frame().height;
    let stands = [0, 1].map(|body| world.fighter_stands(body).expect("a fighter"));
    let rigs = [0, 1].map(|body| fighter_of(&world, body).0);
    let middle = |bones: &[usize]| {
        let sum: f64 = bones.iter().map(|&bone| world.bones[bone].a.x).sum();
        sum / bones.len() as f64
    };
    let mut thrown = Thrown {
        apart: (stands[1] - stands[0]) / height,
        shoulders: (middle(&rigs[0].upper_arms) - stands[0]) / height,
        hips: (middle(&[rigs[0].pelvis]) - stands[0]) / height,
        skull: (stands[1] - middle(&[rigs[1].skull])) / height,
        landed: None,
    };
    for step in 0..WATCHED {
        let keys = [(0, made)];
        step_world(&mut world, if step == 0 { &keys } else { &[] });
        let on_the_head = world
            .landed_punches()
            .iter()
            .find(|punch| punch.by == 0 && punch.struck == Struck::Head);
        if let (Some(punch), None) = (on_the_head, thrown.landed) {
            thrown.landed = Some(punch.speed);
        }
    }
    thrown
}

#[test]
#[ignore = "prints from how far an AI's punches land; run with --ignored --nocapture"]
fn print_reach() {
    for made in [Move::Jab, Move::Cross] {
        let thrown = all_in_order(TO - FROM + 1, |at| throw(made, (FROM + at) as f64 / 100.0));
        println!("{made:?}, built apart, standing apart at the key, landing on the head at:");
        for (at, thrown) in thrown.iter().enumerate() {
            println!(
                "  {:.2}  {:.3}  {}",
                (FROM + at) as f64 / 100.0,
                thrown.apart,
                thrown
                    .landed
                    .map_or("missed".to_string(), |speed| format!("{speed:.1} m/s"))
            );
        }
        let mean = |of: fn(&Thrown) -> f64| {
            thrown.iter().map(of).sum::<f64>() / thrown.len() as f64 * 175.0
        };
        let farthest = thrown
            .iter()
            .filter(|thrown| thrown.landed.is_some())
            .map(|thrown| thrown.apart)
            .fold(0.0, f64::max);
        println!(
            "  farthest that landed: {farthest:.3} body heights apart; the puncher's shoulders {:+.1} cm and its hips {:+.1} cm forward of where it stands, the other's skull {:+.1} cm",
            mean(|thrown| thrown.shoulders),
            mean(|thrown| thrown.hips),
            mean(|thrown| thrown.skull),
        );
    }
}

/// One of a run of jabs: how far apart the two stood at its key, the speed it
/// landed on the head at and how long after the key, in steps, and what of the
/// other fighter's pressed on its arm on the way there, and how hard against
/// its way, in newton-seconds.
struct InARow {
    apart: f64,
    landed: Option<(f64, usize)>,
    pressed: Vec<(String, f64)>,
}

/// `count` jabs, or crosses, thrown `every` steps from `spacing` body heights,
/// at a fighter told nothing.
fn in_a_row(settings: &str, made: Move, spacing: f64, count: usize, every: usize) -> Vec<InARow> {
    let mut set = ai_settings();
    set.extend(crate::parse_settings(&[settings.to_owned()]).expect("a side's settings"));
    let materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    let mut world = with_ais(create_side_fighters_with(materials, spacing, &set));
    for _ in 0..STANDING {
        step_world(&mut world, &[]);
    }
    let height = crate::world_frame().height;
    let rig = fighter_of(&world, 0).0;
    let side = usize::from(made == Move::Cross);
    let arm = [rig.upper_arms[side], rig.forearms[side], rig.hands[side]];
    let substeps = world.materials.substeps as f64;
    let mut found = Vec::new();
    for _ in 0..count {
        let stands = [0, 1].map(|body| world.fighter_stands(body).expect("a fighter"));
        let mut thrown = InARow {
            apart: (stands[1] - stands[0]) / height,
            landed: None,
            pressed: Vec::new(),
        };
        for step in 0..every {
            let keys = [(0, made)];
            step_world(&mut world, if step == 0 { &keys } else { &[] });
            let hit = (world.landed_punches().iter())
                .find(|punch| punch.by == 0 && punch.struck == Struck::Head)
                .map(|punch| punch.speed);
            if let (Some(speed), None) = (hit, thrown.landed) {
                thrown.landed = Some((speed, step + 1));
            }
            if thrown.landed.is_some() {
                continue;
            }
            for (first, second, push) in world.clash_pushes() {
                let (by, back) = if arm.contains(&first) {
                    (second, -push.x)
                } else if arm.contains(&second) {
                    (first, push.x)
                } else {
                    continue;
                };
                let name =
                    crate::inspect::bone_name(&world, by).replace("the right fighter's ", "");
                match thrown.pressed.iter_mut().find(|(known, _)| *known == name) {
                    Some((_, sum)) => *sum += back * substeps,
                    None => thrown.pressed.push((name, back * substeps)),
                }
            }
        }
        found.push(thrown);
    }
    found
}

/// Prints how punches thrown one after another land from near, where a player
/// who only jabs fights, on each side of `RP_SIDES`
/// (`apart::print_how_far_apart`): `RP_COUNT` of them (8), `RP_EVERY` steps
/// apart (60), jabs unless `RP_CROSS=1` (`cargo test --release --lib
/// print_punches_in_a_row -- --ignored --nocapture`).
#[test]
#[ignore = "prints how punches in a row land; run with --ignored --nocapture"]
fn print_punches_in_a_row() {
    let number = |name: &str, otherwise: usize| -> usize {
        std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
    };
    let (count, every) = (number("RP_COUNT", 8), number("RP_EVERY", 60));
    let made = if std::env::var("RP_CROSS").is_ok() {
        Move::Cross
    } else {
        Move::Jab
    };
    let sides: Vec<String> = std::env::var("RP_SIDES")
        .unwrap_or_default()
        .split(';')
        .map(str::to_owned)
        .collect();
    let spacings = [0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56];
    let all = all_in_order(sides.len() * spacings.len(), |index| {
        let (side, at) = (index / spacings.len(), index % spacings.len());
        in_a_row(&sides[side], made, spacings[at], count, every)
    });
    for (side, name) in sides.iter().enumerate() {
        println!(
            "{name}: {made:?}s in a row; apart at the key, m/s on the head after so many steps"
        );
        for (at, spacing) in spacings.iter().enumerate() {
            let line: Vec<String> = all[side * spacings.len() + at]
                .iter()
                .map(|thrown| {
                    let how = thrown.landed.map_or("missed".to_owned(), |(speed, after)| {
                        format!("{speed:.1} after {after}")
                    });
                    let pressed: Vec<String> = (thrown.pressed.iter())
                        .filter(|(_, sum)| sum.abs() >= 0.3)
                        .map(|(by, sum)| format!("{by} {sum:+.1}"))
                        .collect();
                    let by = if pressed.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", pressed.join(", "))
                    };
                    format!("{:.3} {how}{by}", thrown.apart)
                })
                .collect();
            println!("  {spacing:.2}: {}", line.join(" | "));
        }
    }
}

/// Prints what stops a punch's fist on its way: from `RP_FROM` body heights
/// (0.48), each step from the punch's setting off, where its fist is from the
/// other's jaw, how fast it goes and the way it points, and how much each phase
/// of the step changed its speed, in metres a second forward and up (`RP_MADE=cross`
/// for a cross, `body` for one at his body, `RP_BLOCKS=1` at one who blocks, `RP_SET` for settings; `cargo test --release --lib
/// print_what_stops_a_fist -- --ignored --nocapture`).
#[test]
#[ignore = "prints what stops a punch's fist; run with --ignored --nocapture"]
fn print_what_stops_a_fist() {
    let spacing = std::env::var("RP_FROM").map_or(0.48, |value| value.parse().expect("a distance"));
    let made = match std::env::var("RP_MADE").as_deref() {
        Ok("cross") => Move::Cross,
        Ok("body") => Move::BodyPunch,
        _ => Move::Jab,
    };
    let mut world = fighters_at(spacing);
    let blocks = std::env::var("RP_BLOCKS").is_ok();
    for step in 0..STANDING {
        let keys = [(1, Move::Block(true))];
        step_world(&mut world, if blocks && step == 50 { &keys } else { &[] });
    }
    let rigs = [0, 1].map(|body| fighter_of(&world, body).0);
    let hand = rigs[0].hands[usize::from(made != Move::Jab)];
    let metres = world.mm_per_px() * 0.001;
    let dt = world.materials.fixed_dt;
    for step in 1..=20 {
        world.trace(&[crate::simulation::Traced::Bone(hand)]);
        let keys = [(0, made)];
        step_world(&mut world, if step == 1 { &keys } else { &[] });
        let stages = world.traced_stages().to_vec();
        world.trace(&[]);
        let bone = &world.bones[hand];
        // The skull's lower end, where the punches aim.
        let jaw = world.bones[rigs[1].skull].a;
        let hips = world.bones[rigs[0].pelvis].b;
        let mut phases: Vec<(&str, f64, f64)> = Vec::new();
        for stage in &stages {
            let gained = subtract(stage.velocity_after, stage.velocity_before);
            let (x, y) = (gained.x * metres, -gained.y * metres);
            match phases.iter_mut().find(|(name, ..)| *name == stage.phase) {
                Some((_, sum_x, sum_y)) => (*sum_x, *sum_y) = (*sum_x + x, *sum_y + y),
                None => phases.push((stage.phase, x, y)),
            }
        }
        phases.retain(|(_, x, y)| x.abs().max(y.abs()) >= 0.4);
        let strike = world.mover_line(0);
        println!("      {}", strike.rsplit("; ").next().unwrap_or_default());
        let told: Vec<String> = (phases.iter())
            .map(|(name, x, y)| format!("{name} {x:+.1} {y:+.1}"))
            .collect();
        let points = libm::atan2(bone.a.y - bone.b.y, bone.b.x - bone.a.x).to_degrees();
        let landed = world.landed_punches().iter().any(|punch| punch.by == 0);
        println!(
            "step {step:2}: fist {:+5.1} {:+5.1} cm from the jaw ({:5.1} up, its own hips {:+5.1} {:5.1} up), going {:+5.1} {:+5.1} m/s, points {points:+4.0} deg{}: {}",
            100.0 * metres * (bone.b.x - jaw.x),
            100.0 * metres * (jaw.y - bone.b.y),
            100.0 * metres * (world.floor_y - jaw.y),
            100.0 * metres * (hips.x - jaw.x),
            100.0 * metres * (world.floor_y - hips.y),
            (bone.b.x - bone.previous_b.x) * metres / dt,
            (bone.previous_b.y - bone.b.y) * metres / dt,
            if landed { ", LANDED" } else { "" },
            told.join("; ")
        );
        for (first, second, push) in world.clash_pushes() {
            if first == hand || second == hand {
                let name = |bone| crate::inspect::bone_name(&world, bone);
                println!(
                    "        {} on {}: {:+.2} {:+.2} N s",
                    name(second),
                    name(first),
                    push.x,
                    -push.y
                );
            }
        }
    }
}

/// Prints how straight the punches of random fights land (`RP_FIGHTS` of them, 40,
/// from `RP_FIRST`, 1; `RP_AIS` for a run's AI, `RP_SET` for settings): how many
/// degrees off the way the fist points, and off the way its forearm does, the
/// knuckles fly as they touch, and how fast, the jabs and the crosses apart. A
/// fist that flies 90 degrees or more off lands on nothing (`World::cannot_land`), so
/// punches near it count or not by a hair (2026-12-26; `cargo test --release --lib
/// print_how_straight_fists_land -- --ignored --nocapture`).
#[test]
#[ignore = "prints how straight punches land; run with --ignored --nocapture"]
fn print_how_straight_fists_land() {
    let number = |name: &str, otherwise: usize| -> usize {
        std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
    };
    let (fights, first) = (number("RP_FIGHTS", 40), number("RP_FIRST", 1));
    let off = |a: Vec2, b: Vec2| {
        let far = libm::hypot(a.x, a.y) * libm::hypot(b.x, b.y);
        libm::acos((dot(a, b) / far.max(1e-12)).clamp(-1.0, 1.0)).to_degrees()
    };
    let played = all_in_order(fights, |index| {
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        let mut moves = RandomMoves::new((first + index) as u64);
        let mut landed: [Vec<[f64; 3]>; 2] = [Vec::new(), Vec::new()];
        for _ in 0..1200 {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            for trace in &world.landings_traced {
                let rig = fighter_of(&world, trace.body).0;
                let side = usize::from(trace.hand == rig.hands[1]);
                let fore = world.bones[rig.forearms[side]];
                landed[side].push([
                    off(trace.flew, trace.heading),
                    off(trace.flew, subtract(fore.b, fore.a)),
                    trace.speed,
                ]);
            }
        }
        landed
    });
    for (side, name) in ["jabs", "crosses"].into_iter().enumerate() {
        let mut all: Vec<[f64; 3]> = (played.iter())
            .flat_map(|landed| landed[side].iter().copied())
            .collect();
        if all.is_empty() {
            println!("{name}: none landed");
            continue;
        }
        let count = all.len() as f64;
        let speed = all.iter().map(|one| one[2]).sum::<f64>() / count;
        let share = |most: f64| {
            100.0 * all.iter().filter(|one| one[0].max(one[1]) <= most).count() as f64 / count
        };
        let shares = [30.0, 45.0, 60.0, 75.0].map(share);
        all.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let fist = all[all.len() / 2][0];
        all.sort_by(|a, b| a[1].total_cmp(&b[1]));
        let forearm = all[all.len() / 2][1];
        println!(
            "{name}: {} landed at {speed:.2} m/s; in the middle {fist:.0} degrees off the way the fist points and {forearm:.0} off the forearm's; both within 30, 45, 60 and 75: {:.0}, {:.0}, {:.0} and {:.0}%",
            all.len(), shares[0], shares[1], shares[2], shares[3]
        );
    }
}
