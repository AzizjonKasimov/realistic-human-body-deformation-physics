//! How the AI fighters' wrists hold in random fights, beside their elbows
//! (`cargo test --release --lib print_wrists -- --ignored --nocapture`;
//! `RP_AIS`, `RP_SET`, `RP_SEEDS` and `RP_SKIP_HOLDS` as
//! `print_ai_fight_punches` takes them). The user, 2026-12-17: the AIs'
//! fists "look so jiggly", their wrists perhaps too weak to hold a punch, as
//! boxers wrap theirs to hold them. For each wrist and elbow, over every
//! step its fighter stood: how hard its turn shook from step to step (the
//! turn's second difference, in radians a second squared) beside how hard
//! the AI's aim for it shook (a joint whose turn shakes where its aim does
//! not shakes by itself; one whose aim shakes as much is shaken by the AI),
//! how often its turning changed way, and on how many steps it stood at a
//! stop of its range. For each punch that landed on a head: how far the
//! punching hand stood off the angle its wrist was built at as it landed,
//! how far it folded over the landing's step and the two after, and how far
//! it and its aim swung over the tenth of a second before; with the punch's
//! speed and the weight behind it, by how far the wrist folded.
//!
//! `print_neck_hold` (2026-12-17, the AI on the real neck falling twice as
//! often in the engine as on the old, where the copy showed no more falls):
//! how far each neck joint's two anchors part in the same fights, and how
//! often a joint slips out of place (`BoneJoint::subluxated`), after which
//! it holds as a slack rope.

use super::*;
use crate::profile::{Hinge, Side};
use crate::simulation::follow::fighter_of;
use crate::simulation::sight::PunchKind;

/// How long each fight lasts, as `print_ai_fight_punches` plays it.
const FIGHT_SECONDS: f64 = 20.0;
/// The steps before a landing its wrist's swing is read over: a tenth of a
/// second.
const BEFORE: usize = 6;
/// The steps after a landing's own that its wrist's fold is read over.
const AFTER: usize = 2;
/// How near a stop of its range a joint must stand to count as at it, in
/// radians (2 degrees).
const AT_STOP: f64 = 0.035;
/// The joints read: each wrist, then each elbow.
const JOINTS: [(&str, Hinge); 4] = [
    ("lead wrist", Hinge::Wrist(Side::Lead)),
    ("rear wrist", Hinge::Wrist(Side::Rear)),
    ("lead elbow", Hinge::Elbow(Side::Lead)),
    ("rear elbow", Hinge::Elbow(Side::Rear)),
];

/// One joint of one fighter over a fight, a step at a time: its turn off the
/// angle it was built at, the AI's aim for it, whether the fighter stood,
/// and whether the joint stood at a stop of its range.
#[derive(Default)]
struct Track {
    turn: Vec<f64>,
    aim: Vec<f64>,
    stood: Vec<bool>,
    at_stop: Vec<bool>,
}

/// A punch that landed on a head: whose, its wrist's track (0 the lead
/// wrist's, 1 the rear's), the step it landed on, how fast and with how much
/// weight behind it, and which way its fighter faced.
struct Landing {
    body: usize,
    joint: usize,
    step: usize,
    speed: f64,
    weight: f64,
    facing: f64,
}

/// One fight: each fighter's four joints, and the punches landed on heads.
#[derive(Default)]
struct Fight {
    tracks: [[Track; 4]; 2],
    landings: Vec<Landing>,
}

/// Joint `hinge` of fighter `body`: its turn off the angle it was built at,
/// the AI's aim for it (`JointDrive::aim` and `swing`, off the same angle),
/// and whether it stands at a stop of its range.
fn read_joint(world: &World, body: usize, hinge: Hinge) -> Option<(f64, f64, bool)> {
    let rig = world.bodies.get(body)?.fighter.as_ref()?;
    let joint = world.bone_joints.get(rig.hinge(hinge))?;
    let turn = crate::simulation::wrap_angle(
        crate::simulation::bone_angle(world.bones[joint.b])
            - crate::simulation::bone_angle(world.bones[joint.a])
            - joint.rest_angle,
    );
    // The range is kept off the angle the joint was built at, as the turn.
    let at_stop = turn <= joint.min_angle + AT_STOP || turn >= joint.max_angle - AT_STOP;
    Some((turn, joint.drive.aim + joint.drive.swing, at_stop))
}

/// The fight `seed` plays (`RandomMoves`, as `print_ai_fight_punches`).
fn play(seed: u64) -> Fight {
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    let skip_holds = std::env::var("RP_SKIP_HOLDS").is_ok();
    let mut moves = RandomMoves::new(seed);
    let mut fight = Fight::default();
    for step in 0..(FIGHT_SECONDS / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            let skipped = |made: &Move| {
                skip_holds && matches!(made, Move::LeanBack(_) | Move::Duck(_) | Move::Block(_))
            };
            if let Some(made) = made.filter(|made| !skipped(made)) {
                input.moves[body] = Some((body, made));
            }
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for (body, tracks) in fight.tracks.iter_mut().enumerate() {
            let stood = !world.fighter_fallen(body);
            for (track, (_, hinge)) in tracks.iter_mut().zip(JOINTS) {
                let (turn, aim, at_stop) =
                    read_joint(&world, body, hinge).unwrap_or((0.0, 0.0, false));
                track.turn.push(turn);
                track.aim.push(aim);
                track.stood.push(stood);
                track.at_stop.push(at_stop);
            }
        }
        for punch in world.landed_punches() {
            if punch.struck != Struck::Head || punch.by > 1 {
                continue;
            }
            fight.landings.push(Landing {
                body: punch.by,
                joint: usize::from(punch.kind == PunchKind::Cross),
                step,
                speed: punch.speed,
                weight: punch.weight,
                facing: fighter_of(&world, punch.by).1.facing,
            });
        }
    }
    fight
}

/// How hard `values` shook from step to step over the steps its fighter
/// stood: the sum of the squared second differences and how many there
/// were, and how often it changed way.
fn shook(values: &[f64], stood: &[bool]) -> (f64, u32, u32) {
    let (mut squares, mut count, mut turned) = (0.0, 0, 0);
    for t in 1..values.len().saturating_sub(1) {
        if !(stood[t - 1] && stood[t] && stood[t + 1]) {
            continue;
        }
        let (before, after) = (values[t] - values[t - 1], values[t + 1] - values[t]);
        let second = after - before;
        squares += second * second;
        count += 1;
        if before * after < 0.0 && before.abs() > 1e-4 && after.abs() > 1e-4 {
            turned += 1;
        }
    }
    (squares, count, turned)
}

/// The value `share` of the way up the sorted list `sorted`.
fn quantile(sorted: &[f64], share: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

/// Prints how the AI fighters' wrists and elbows hold in the random fights
/// `RP_SEEDS` names (1 to 40 if not), played on all cores, and how the
/// punching wrists stood and folded as their punches landed on heads.
#[test]
#[ignore = "prints how the AI fighters' wrists hold in random fights; run with --ignored --nocapture"]
fn print_wrists() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let played = std::sync::Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let fight = play(seed);
                played.lock().expect("the fights played").push(fight);
            });
        }
    });
    let played = played.into_inner().expect("the fights played");
    let dt = Materials::default().fixed_dt;

    // Each joint's shake, its aim's, how often it changed way, and how often
    // it stood at a stop, over every fighter of every fight.
    for (place, (name, _)) in JOINTS.iter().enumerate() {
        let (mut turn, mut aim, mut stops, mut steps) =
            ((0.0, 0u32, 0u32), (0.0, 0u32), 0u32, 0u32);
        for fight in &played {
            for tracks in &fight.tracks {
                let track = &tracks[place];
                let (squares, count, turned) = shook(&track.turn, &track.stood);
                turn = (turn.0 + squares, turn.1 + count, turn.2 + turned);
                let (squares, count, _) = shook(&track.aim, &track.stood);
                aim = (aim.0 + squares, aim.1 + count);
                for (&stood, &at_stop) in track.stood.iter().zip(&track.at_stop) {
                    steps += u32::from(stood);
                    stops += u32::from(stood && at_stop);
                }
            }
        }
        if place == 0 {
            println!(
                "{} fights, {:.1} fighter-minutes standing",
                played.len(),
                f64::from(steps) * dt / 60.0
            );
        }
        let rms = |sum: f64, count: u32| (sum / f64::from(count.max(1))).sqrt() / (dt * dt);
        println!(
            "  {name}: its turn shook {:.0} rad/s² from step to step (its aim {:.0}), changed way {:.1} times a second, at a stop of its range on {:.1}% of the steps",
            rms(turn.0, turn.1),
            rms(aim.0, aim.1),
            f64::from(turn.2) / (f64::from(turn.1.max(1)) * dt),
            100.0 * f64::from(stops) / f64::from(steps.max(1)),
        );
    }

    // Each landing on a head: the punching wrist as it landed, its fold,
    // and its swing and its aim's over the tenth of a second before.
    struct Seen {
        bend: f64,
        fold: f64,
        fold_way: f64,
        swing: f64,
        aim_swing: f64,
        speed: f64,
        weight: f64,
        cross: bool,
    }
    let mut seen = Vec::new();
    for fight in &played {
        for landing in &fight.landings {
            let track = &fight.tracks[landing.body][landing.joint];
            let step = landing.step;
            if step < BEFORE || step + AFTER >= track.turn.len() || !track.stood[step - 1] {
                continue;
            }
            let before = track.turn[step - 1];
            let (fold, fold_way) = (step..=step + AFTER)
                .map(|t| track.turn[t] - before)
                .map(|change| (change.abs(), change))
                .fold(
                    (0.0, 0.0),
                    |most, now| if now.0 > most.0 { now } else { most },
                );
            let span = |values: &[f64]| {
                let part = &values[step - BEFORE..step];
                part.iter().copied().fold(f64::MIN, f64::max)
                    - part.iter().copied().fold(f64::MAX, f64::min)
            };
            seen.push(Seen {
                bend: (before * landing.facing).to_degrees(),
                fold: fold.to_degrees(),
                fold_way: (fold_way * landing.facing).to_degrees(),
                swing: span(&track.turn).to_degrees(),
                aim_swing: span(&track.aim).to_degrees(),
                speed: landing.speed,
                weight: landing.weight,
                cross: landing.joint == 1,
            });
        }
    }
    let crosses = seen.iter().filter(|one| one.cross).count();
    println!(
        "{} punches landed on a head ({} jabs, {} crosses)",
        seen.len(),
        seen.len() - crosses,
        crosses
    );
    if seen.is_empty() {
        return;
    }
    let of = |pick: &dyn Fn(&Seen) -> f64| sorted(seen.iter().map(pick).collect());
    let bend = of(&|one| one.bend);
    let fold = of(&|one| one.fold);
    let fold_way = of(&|one| one.fold_way);
    let swing = of(&|one| one.swing);
    let aim_swing = of(&|one| one.aim_swing);
    println!(
        "  the wrist off the angle it was built at as the fist landed (degrees, the fighter's facing's way): median {:+.1}, middle half {:+.1} to {:+.1}, 5% to 95% {:+.1} to {:+.1}",
        quantile(&bend, 0.5),
        quantile(&bend, 0.25),
        quantile(&bend, 0.75),
        quantile(&bend, 0.05),
        quantile(&bend, 0.95),
    );
    println!(
        "  folded over the landing's step and the two after: median {:.1} degrees, 75% {:.1}, 90% {:.1}, most {:.1}; which way (facing's): median {:+.1}, middle half {:+.1} to {:+.1}",
        quantile(&fold, 0.5),
        quantile(&fold, 0.75),
        quantile(&fold, 0.9),
        quantile(&fold, 1.0),
        quantile(&fold_way, 0.5),
        quantile(&fold_way, 0.25),
        quantile(&fold_way, 0.75),
    );
    println!(
        "  swung over the tenth of a second before: median {:.1} degrees, 90% {:.1}; its aim swung median {:.1}, 90% {:.1}",
        quantile(&swing, 0.5),
        quantile(&swing, 0.9),
        quantile(&aim_swing, 0.5),
        quantile(&aim_swing, 0.9),
    );
    for (low, high) in [(0.0, 5.0), (5.0, 15.0), (15.0, f64::INFINITY)] {
        let part: Vec<&Seen> = seen
            .iter()
            .filter(|one| one.fold >= low && one.fold < high)
            .collect();
        if part.is_empty() {
            continue;
        }
        let n = part.len() as f64;
        println!(
            "  folded {low:.0} to {high:.0} degrees: {} landings, {:.2} m/s, {:.2} kg behind the fist",
            part.len(),
            part.iter().map(|one| one.speed).sum::<f64>() / n,
            part.iter().map(|one| one.weight).sum::<f64>() / n,
        );
    }
}

/// The farthest one neck joint's anchors stood apart in the fights: how far
/// (mm), in which fight, on which step, for which fighter, and how many steps
/// after a punch last landed on it (`None`: none had in that fight).
type Farthest = (f64, u64, usize, usize, Option<usize>);

/// Prints how far the neck's and the head's joints part in the random fights
/// `RP_SEEDS` names (1 to 40 if not), on every step their fighter stood, with
/// the fight, step and fighter where each parted farthest and how long after
/// a punch landed on it, and every joint of the AI fighters that slipped out
/// of place, by name.
#[test]
#[ignore = "prints how the AI fighters' neck joints hold in random fights; run with --ignored --nocapture"]
fn print_neck_hold() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let held = [Hinge::Neck, Hinge::Head];
    let none: Farthest = (0.0, 0, 0, 0, None);
    let played = std::sync::Mutex::new((
        [Vec::<f64>::new(), Vec::<f64>::new()],
        std::collections::BTreeMap::<String, u32>::new(),
        0u32,
        [none; 2],
    ));
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let mut world = fighters();
                let dt = world.materials.fixed_dt;
                let m_per_px = world.mm_per_px() * 0.001;
                let skip_holds = std::env::var("RP_SKIP_HOLDS").is_ok();
                let mut moves = RandomMoves::new(seed);
                let mut parted = [Vec::new(), Vec::new()];
                let mut farthest: [Farthest; 2] = [(0.0, seed, 0, 0, None); 2];
                let mut struck_at = [None::<usize>; 2];
                let mut slips = std::collections::BTreeMap::<String, u32>::new();
                let mut was = vec![false; world.bone_joints.len()];
                for step in 0..(FIGHT_SECONDS / dt) as usize {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        let skipped = |made: &Move| {
                            skip_holds
                                && matches!(
                                    made,
                                    Move::LeanBack(_) | Move::Duck(_) | Move::Block(_)
                                )
                        };
                        if let Some(made) = made.filter(|made| !skipped(made)) {
                            input.moves[body] = Some((body, made));
                        }
                    }
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    for punch in world.landed_punches() {
                        if let Some(at) = struck_at.get_mut(punch.on) {
                            *at = Some(step);
                        }
                    }
                    for body in 0..2 {
                        if world.fighter_fallen(body) {
                            continue;
                        }
                        let Some(rig) = world.bodies[body].fighter.as_ref() else {
                            continue;
                        };
                        for ((list, hinge), most) in
                            parted.iter_mut().zip(held).zip(farthest.iter_mut())
                        {
                            let joint = world.bone_joints[rig.hinge(hinge)];
                            let (a, b) = (world.bones[joint.a], world.bones[joint.b]);
                            let apart = subtract(
                                crate::simulation::bone_point(b, joint.t_b),
                                crate::simulation::joint_seat(&joint, &a, a.a, a.b),
                            );
                            let mm = hypot(apart.x, apart.y) * m_per_px * 1000.0;
                            list.push(mm);
                            if mm > most.0 {
                                *most = (mm, seed, step, body, struck_at[body].map(|at| step - at));
                            }
                        }
                    }
                    for (index, joint) in world.bone_joints.iter().enumerate() {
                        if joint.subluxated && !was[index] && world.joint_body(joint) < 2 {
                            *slips
                                .entry(crate::inspect::joint_name(&world, index))
                                .or_default() += 1;
                        }
                        was[index] = joint.subluxated;
                    }
                }
                let mut all = played.lock().expect("the fights played");
                for (list, more) in all.0.iter_mut().zip(parted) {
                    list.extend(more);
                }
                for (name, count) in slips {
                    *all.1.entry(name).or_default() += count;
                }
                all.2 += 1;
                for (most, more) in all.3.iter_mut().zip(farthest) {
                    // The lower seed where two fights part as far, so that
                    // the threads' order cannot change the line.
                    if more.0 > most.0 || (more.0 == most.0 && more.1 < most.1) {
                        *most = more;
                    }
                }
            });
        }
    });
    let (parted, slips, fights, farthest) = played.into_inner().expect("the fights played");
    println!("{fights} fights");
    for ((name, list), (mm, seed, step, body, struck)) in
        ["neck (chest to neck)", "head (neck to skull)"]
            .iter()
            .zip(parted)
            .zip(farthest)
    {
        let list = sorted(list);
        println!(
            "  the {name} joint's anchors apart on the steps its fighter stood (mm): median {:.1}, 90% {:.1}, 99% {:.1}, 99.9% {:.1}, most {:.1}",
            quantile(&list, 0.5),
            quantile(&list, 0.9),
            quantile(&list, 0.99),
            quantile(&list, 0.999),
            quantile(&list, 1.0),
        );
        let after = struck.map_or("no punch had landed on it yet".to_string(), |steps| {
            format!("{steps} steps after a punch last landed on it")
        });
        println!(
            "    the most, {mm:.1} mm: fight {seed}, step {step}, the {} fighter, {after}",
            if body == 0 { "left" } else { "right" },
        );
    }
    if slips.is_empty() {
        println!("  no joint slipped out of place");
    }
    for (name, count) in slips {
        println!("  slipped out of place: {name}, {count} times");
    }
}
