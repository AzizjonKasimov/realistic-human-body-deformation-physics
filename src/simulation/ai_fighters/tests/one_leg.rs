//! How the fighters the AI moves stand on one leg, slide on it, and push the
//! other, and whether anything but the floor, gravity and the other fighter
//! moves them (`cargo test --release --lib print_one_leg -- --ignored
//! --nocapture`). Built on what the user saw (2026-12-20): "very often the AI
//! stands on one leg and somehow slides forward and pushes the opponent. This
//! is unrealistic and probably something wrong with the engine".
//!
//! The fights are `print_ai_falls`'s (seeds 1 to 40, `RP_SEEDS` others, `RP_AIS`
//! a run's AI, `RP_SET` settings changed), every step a fighter is up read:
//!
//! - the stretches it stood on one foot, the other's heel and ball both
//!   `OFF_FLOOR_CM` or more off the floor: how many, how long, which foot was
//!   up and how high, how far the standing foot slid along the floor and the
//!   hips went, and how far the other fighter was pushed back meanwhile;
//! - how hard the floor bore the standing foot while it slid, against the
//!   body's weight, and how often it bore nearly nothing (a foot hopping);
//! - which of its parts pressed on which of the other's, and how hard;
//! - every push on it by the phase of the solver that gave it
//!   (`World::weigh_pushes`). Its muscles, joints and flesh push one part of
//!   it against another, so together they cannot push the whole of it
//!   anywhere; what they do push it by comes from nothing.
//!
//! It lists the longest slides forward on one foot, for a film
//! (`RP_FALLS=FOLDER` with `print_ai_falls` writes each fight's gesture).

use std::sync::Mutex;

use super::falls::{fight_input, fight_play};
use super::*;
use crate::simulation::follow::fighter_of;

/// How far off the floor a foot's heel and ball must both be to count as up.
const OFF_FLOOR_CM: f64 = 3.0;
/// How long a fighter must stand on one foot for it to count, in steps: a
/// quick step takes a foot off the floor for about a quarter of a second.
const A_STRETCH: usize = 6;
/// How fast a foot must move along the floor to count as sliding, in metres
/// a second.
const SLIDING: f64 = 0.1;
/// The share of the body's weight under which the floor bears a foot nearly
/// nothing.
const HARDLY_BORNE: f64 = 0.1;
const FIGHT_SECONDS: f64 = 20.0;
/// A foot bearing this share of the body's weight or more over a step, going
/// along the floor this fast, in metres a second, is held back by its grip,
/// the floor's push on it times `Materials::floor_grip`; held back with under
/// half of that, it slides for free (`Step::free_cm`).
const LOADED: f64 = 0.2;
const GOING: f64 = 0.2;

/// The phases in which the world outside a body pushes it: the floor on its
/// flesh and its bones, gravity and the air's drag, and the other fighter's
/// skin and fists. The floor's hold on a foot and two limbs' push on each
/// other through their flesh are counted as the impulses they gave
/// (`Pushes::holds`, `Pushes::met`): their phases move the bones alone, and
/// the flesh follows in another. Every other phase is a body's own parts
/// pushing on each other.
const FLOOR: &[&str] = &["bones on the ground", "world bounds"];
const FALLING: &[&str] = &["integrate", "predict"];
const OTHER: &[&str] = &[
    "outline contact",
    "fist contact",
    "strikes land",
    "blows land",
];

/// A body's own parts, in the groups that each ought to push it by nothing:
/// the joints, their muscles, the holds and the clashes move bones, whose
/// flesh follows in a phase of its own, so they count as one, less what the
/// floor and the other fighter gave through them.
const OWN: &[(&str, &[&str])] = &[
    (
        "joints, muscles, and their flesh",
        &[
            "warm start: hip hold",
            "warm start: foot hold",
            "warm start: joint muscles",
            "warm start: punch muscles",
            "warm start: lean muscles",
            "warm start: joints",
            "warm start: tendons",
            "warm start: flesh follows",
            "hip hold",
            "chest hold",
            "supports",
            "foot hold",
            "joint muscles",
            "punch muscles",
            "lean muscles",
            "limbs clash",
            "joints",
            "tendons",
            "flesh follows",
        ],
    ),
    (
        "the flesh's springs",
        &[
            "warm start: fibers",
            "warm start: areas",
            "warm start: fat",
            "fibers",
            "fat",
            "areas",
        ],
    ),
    (
        "the flesh's ties to the bones",
        &[
            "warm start: muscle ties",
            "warm start: posture",
            "muscle ties",
            "posture",
        ],
    ),
    ("the skin's outline", &["outline hold", "ghosts"]),
    (
        "bones and skin",
        &[
            "bones",
            "skin on bone",
            "skin holds bones",
            "skin holds pieces",
            "bony flesh",
        ],
    ),
];

/// What one fighter did on one step.
#[derive(Clone, Copy, Default)]
struct Step {
    up: bool,
    /// How high each foot's lower end is off the floor, the lead's first.
    off_cm: [f64; 2],
    /// How far each foot's ends went forward while on the floor.
    slid_cm: [f64; 2],
    /// The floor's push on each foot up, and forward, in newtons.
    borne: [f64; 2],
    across: [f64; 2],
    /// How far each foot slid for free ([`LOADED`]), either way.
    free_cm: [f64; 2],
    /// Where the hips are, forward, in centimetres.
    hips_cm: f64,
    /// The push forward from the other fighter, the floor and gravity with
    /// the air, and from its own parts, in newtons.
    from_other: f64,
    from_floor: f64,
    falling: f64,
    from_nothing: f64,
    /// And by each group of its own parts (`OWN`), the rest last.
    own: [f64; 6],
}

impl Step {
    /// The foot it stands on alone, if the other is up.
    fn standing_foot(&self) -> Option<usize> {
        if !self.up {
            return None;
        }
        let up = self.off_cm.map(|off| off >= OFF_FLOOR_CM);
        match up {
            [true, false] => Some(1),
            [false, true] => Some(0),
            _ => None,
        }
    }
}

/// A stretch a fighter stood on one foot.
#[derive(Clone, Debug)]
struct Stretch {
    seed: u64,
    body: usize,
    from: usize,
    steps: usize,
    foot: usize,
    highest_cm: f64,
    slid_cm: f64,
    hips_cm: f64,
    /// How far the other's hips went the way this one faces.
    other_cm: f64,
    /// The push it gave the other that way, in newton-seconds, and the part
    /// of it its raised leg gave.
    pushed: f64,
    by_leg: f64,
}

struct Fight {
    steps: [Vec<Step>; 2],
    stretches: Vec<Stretch>,
    /// Each pair of parts that pressed, the fighter's own first, with the
    /// push it gave the other forward, in newton-seconds, and the steps.
    met: Vec<(String, f64, u32)>,
}

/// Plays `seconds` of check fight `seed`, its pushes weighed as the caller
/// set `world` to (`World::weigh_pushes`, `World::weigh_contacts`).
fn play(mut world: World, seed: u64, seconds: f64) -> Fight {
    let dt = world.materials.fixed_dt;
    let h = dt / world.materials.substeps.max(1) as f64;
    let weight = crate::simulation::tissue::BODY_MASS_KG * world.materials.gravity;
    let steps = (seconds / dt) as usize;
    let (_, _, gesture) = fight_play(seed, steps);
    let cm = world.mm_per_px() * 0.1;
    let newtons = world.newtons() * h;
    let mut fight = Fight {
        steps: Default::default(),
        stretches: Vec::new(),
        met: Vec::new(),
    };
    // The push each fighter's legs gave the other each step.
    let mut by_legs: [Vec<f64>; 2] = Default::default();
    let ends = |world: &World, body: usize| {
        let (rig, frame) = fighter_of(world, body);
        [0, 1].map(|side| {
            let hold = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[side])
                .copied();
            let bone = world.bones[rig.feet[side]];
            let ball = hold.map_or(bone.b, |hold| hold.ball(bone.a, bone.b));
            let floor = world.floor_y - bone.sole;
            let rest = hold.map_or(0.0, |hold| hold.heel_rest);
            (
                [bone.a.x * frame.facing, ball.x * frame.facing],
                [floor - rest - bone.a.y, floor - ball.y],
                hold,
            )
        })
    };
    for index in 0..steps {
        let before = [ends(&world, 0), ends(&world, 1)];
        let input = fight_input(&gesture, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let pushes = world.take_pushes();
        // The phases of the solver's loop push over substeps and those round
        // it over the whole step, in newton-seconds both.
        for body in 0..2 {
            let (rig, frame) = fighter_of(&world, body);
            let after = ends(&world, body);
            let mut step = Step {
                up: !world.fighter_fallen(body),
                hips_cm: world.bones[rig.pelvis].b.x * frame.facing * cm,
                ..Step::default()
            };
            for side in 0..2 {
                let (was, now) = (&before[body][side], &after[side]);
                step.off_cm[side] = now.1[0].min(now.1[1]) * cm;
                // The end nearer the floor carries the foot.
                let end = usize::from(now.1[1] < now.1[0]);
                if now.1[end] * cm < 1.0 && was.1[end] * cm < 1.0 {
                    step.slid_cm[side] = (now.0[end] - was.0[end]) * cm;
                }
                let place = world
                    .foot_holds
                    .iter()
                    .position(|hold| hold.bone == rig.feet[side]);
                if let Some(push) = place.and_then(|place| pushes.holds.get(place)) {
                    let slid = step.slid_cm[side];
                    let going = slid * 0.01 / dt;
                    let up = -push.y / dt;
                    let back = -push.x * frame.facing * going.signum() / dt;
                    if up >= LOADED * weight
                        && going.abs() >= GOING
                        && back < 0.5 * world.materials.floor_grip * up
                    {
                        step.free_cm[side] = slid.abs();
                    }
                }
                if let Some(hold) = now.2 {
                    step.borne[side] = -(hold.impulse[0].y + hold.impulse[1].y) / newtons;
                    step.across[side] =
                        (hold.impulse[0].x + hold.impulse[1].x) * frame.facing / newtons;
                }
            }
            let forward = |named: &[&str]| pushes.of(body, named).x * frame.facing / dt;
            let clashed: f64 = pushes
                .met
                .iter()
                .map(|&(first, _, push)| {
                    if world.bones[first].body as usize == body {
                        push.x
                    } else {
                        -push.x
                    }
                })
                .sum();
            let held: f64 = world
                .foot_holds
                .iter()
                .zip(&pushes.holds)
                .filter(|(hold, _)| world.bones[hold.bone].body as usize == body)
                .map(|(_, push)| push.x)
                .sum();
            step.from_other = forward(OTHER) + clashed * frame.facing / dt;
            step.from_floor = forward(FLOOR) + held * frame.facing / dt;
            step.falling = forward(FALLING);
            let all: f64 = pushes
                .phases
                .iter()
                .filter_map(|(_, pushed)| pushed.get(body))
                .map(|push| push.x * frame.facing / dt)
                .sum();
            step.from_nothing = all - step.from_other - step.from_floor - step.falling;
            for (place, (_, named)) in OWN.iter().enumerate() {
                step.own[place] = forward(named);
            }
            step.own[0] -= (clashed + held) * frame.facing / dt;
            step.own[5] = step.from_nothing - step.own[..5].iter().sum::<f64>();
            fight.steps[body].push(step);
            // What its parts gave the other, forward.
            let mut legs = 0.0;
            for &(first, second, push) in &pushes.met {
                let (own, others, given) = if world.bones[first].body as usize == body {
                    (first, second, -push.x)
                } else {
                    (second, first, push.x)
                };
                let given = given * frame.facing;
                let part = world.bones[own].part;
                if matches!(
                    part,
                    crate::simulation::BonePart::Thigh
                        | crate::simulation::BonePart::Shin
                        | crate::simulation::BonePart::Foot
                ) {
                    legs += given;
                }
                let name = format!(
                    "{} on {}, bone to bone",
                    part.name(),
                    world.bones[others].part.name()
                );
                match fight.met.iter_mut().find(|(seen, _, _)| *seen == name) {
                    Some((_, sum, count)) => {
                        *sum += given;
                        *count += 1;
                    }
                    None => fight.met.push((name, given, 1)),
                }
            }
            for &(first, second, push) in &pushes.skins {
                let (own, others, given) = if first.0 as usize == body {
                    (first, second, -push.x)
                } else {
                    (second, first, push.x)
                };
                let given = given * frame.facing;
                if crate::simulation::fighter::leg_sheet(own.1) {
                    legs += given;
                }
                let name = format!(
                    "{} on {}, skin to skin",
                    crate::simulation::fighter::sheet_name(own.1),
                    crate::simulation::fighter::sheet_name(others.1)
                );
                match fight.met.iter_mut().find(|(seen, _, _)| *seen == name) {
                    Some((_, sum, count)) => {
                        *sum += given;
                        *count += 1;
                    }
                    None => fight.met.push((name, given, 1)),
                }
            }
            by_legs[body].push(legs);
        }
    }
    for body in 0..2 {
        let own = &fight.steps[body];
        let other = &fight.steps[1 - body];
        let mut from = 0;
        while from < own.len() {
            let Some(foot) = own[from].standing_foot() else {
                from += 1;
                continue;
            };
            let mut to = from;
            while to < own.len() && own[to].standing_foot() == Some(foot) {
                to += 1;
            }
            if to - from >= A_STRETCH {
                let stretch = &own[from..to];
                let last = to - 1;
                fight.stretches.push(Stretch {
                    seed,
                    body,
                    from,
                    steps: to - from,
                    foot,
                    highest_cm: stretch
                        .iter()
                        .map(|step| step.off_cm[1 - foot])
                        .fold(0.0, f64::max),
                    slid_cm: stretch.iter().map(|step| step.slid_cm[foot]).sum(),
                    hips_cm: own[last].hips_cm - own[from].hips_cm,
                    // The other faces the other way.
                    other_cm: other[from].hips_cm - other[last].hips_cm,
                    pushed: stretch.iter().map(|step| -step.from_other * dt).sum(),
                    by_leg: by_legs[body][from..to].iter().sum(),
                });
            }
            from = to;
        }
    }
    fight
}

/// While the AI moves a fighter, the floor alone changes where its feet
/// stand, as they lift or slip: the hand-written moves, which every step
/// still work out a pose for it, leave them be
/// (`Materials::feet_stand_where_put`). With them setting each heel's place
/// off the ball's as their pose has the foot, a heel with the body's weight on
/// it was drawn forward along the floor.
#[test]
fn the_moves_leave_an_ais_feet_where_they_stand() {
    let mut world = fighters();
    for _ in 0..90 {
        step_world(&mut world, &[]);
    }
    assert!(
        (0..2).all(|body| world.ai_moving(body)),
        "the AIs move them"
    );
    let places = |world: &World| -> Vec<[f64; 2]> {
        world
            .foot_holds
            .iter()
            .map(|hold| hold.planted.map(|end| end.x))
            .collect()
    };
    let stood = places(&world);
    let dt = world.materials.fixed_dt;
    world.drive_movers(dt);
    assert_eq!(places(&world), stood, "the moves shifted a foot's place");
    world.materials.feet_stand_where_put = false;
    world.drive_movers(dt);
    assert_ne!(places(&world), stood, "this test shows nothing");
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// How many steps in a row a foot must slide for free to be carried along: one
/// coming down still moves while the weight comes onto it, within a step or
/// two.
const CARRIED_STEPS: usize = 3;

/// A foot of a fighter the AI moves, with weight on it, slides only against
/// the floor's grip: over 12.5 s of check fight 25, the feet slide for free
/// ([`LOADED`]) for `CARRIED_STEPS` or longer next to nowhere. With the hand-written moves setting the
/// heels' places on the floor (`Materials::feet_stand_where_put` off), the
/// floor carried the left fighter's rear foot half a metre forward there, the
/// user's "the AI stands on one leg and somehow slides forward" (2026-12-20).
#[test]
fn an_ais_foot_with_weight_on_it_slides_only_against_its_grip() {
    let free = |stand: bool| -> f64 {
        let mut world = fighters();
        world.materials.feet_stand_where_put = stand;
        world.weigh_contacts();
        let fight = play(world, 25, 12.5);
        let mut carried = 0.0;
        for own in &fight.steps {
            for side in 0..2 {
                // Each stretch of steps the foot slid for free without a
                // break, and how far it went over it.
                let mut stretch = (0, 0.0);
                for step in own.iter().chain(std::iter::once(&Step::default())) {
                    if step.up && step.free_cm[side] > 0.0 {
                        stretch = (stretch.0 + 1, stretch.1 + step.free_cm[side]);
                        continue;
                    }
                    if stretch.0 >= CARRIED_STEPS {
                        carried += stretch.1;
                    }
                    stretch = (0, 0.0);
                }
            }
        }
        carried
    };
    let (now, carried) = (free(true), free(false));
    println!(
        "slid for free: {now:.1} cm, and {carried:.1} cm with the moves setting the heels' places"
    );
    assert!(now < 5.0, "the feet slid {now:.1} cm for free");
    assert!(
        carried > now + 10.0,
        "this fight shows nothing with this AI (the feet slid {carried:.1} cm for free without the fix): \
         take one `print_one_leg` lists with RP_SET=feet_stand_where_put=false"
    );
}

/// The fighters' stretches on one foot, their slides, whom they push and with
/// what, and the pushes that come from nothing, over the check fights.
#[test]
#[ignore = "prints the AI fighters' stands and slides on one leg; run with --ignored --nocapture"]
fn print_one_leg() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let played = Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let mut world = fighters();
                world.weigh_pushes(true);
                let fight = play(world, seed, FIGHT_SECONDS);
                played.lock().expect("the fights").push((seed, fight));
            });
        }
    });
    let mut played = played.into_inner().expect("the fights");
    played.sort_by_key(|(seed, _)| *seed);

    let world = fighters();
    let dt = world.materials.fixed_dt;
    let weight = crate::simulation::tissue::BODY_MASS_KG * world.materials.gravity;
    let steps: Vec<Step> = played
        .iter()
        .flat_map(|(_, fight)| fight.steps.iter().flatten().copied())
        .filter(|step| step.up)
        .collect();
    let minutes = steps.len() as f64 * dt / 60.0;
    let share = |count: usize, of: usize| 100.0 * count as f64 / of.max(1) as f64;
    println!(
        "{} fights, {minutes:.1} fighter-minutes standing; the body weighs {weight:.0} N",
        played.len()
    );
    let mut on = [0usize; 2];
    let mut in_air = 0;
    for step in &steps {
        match step.standing_foot() {
            Some(foot) => on[foot] += 1,
            None if step.off_cm.iter().all(|&off| off >= OFF_FLOOR_CM) => in_air += 1,
            None => {}
        }
    }
    println!(
        "on the rear foot alone (lead foot {OFF_FLOOR_CM:.0}+ cm up) {:.1}% of the steps, on the lead foot alone {:.1}%, both feet up {:.1}%",
        share(on[1], steps.len()),
        share(on[0], steps.len()),
        share(in_air, steps.len())
    );
    let stretches: Vec<&Stretch> = played
        .iter()
        .flat_map(|(_, fight)| fight.stretches.iter())
        .collect();
    for foot in [1, 0] {
        let of: Vec<&&Stretch> = stretches.iter().filter(|s| s.foot == foot).collect();
        if of.is_empty() {
            continue;
        }
        let forward: Vec<&&&Stretch> = of.iter().filter(|s| s.slid_cm >= 5.0).collect();
        let pushing = of.iter().filter(|s| s.pushed >= 5.0).count();
        println!(
            "{} foot alone: {} stretches of {:.2} s or more ({:.1} a fighter-minute), {:.2} s at the middle, the other foot up to {:.0} cm at the middle; its foot slid {:+.1} cm at the middle, 5 cm or more forward in {} ({:.0}%), back in {} ({:.0}%); pushed the other by 5 N s or more in {}",
            ["lead", "rear"][foot],
            of.len(),
            A_STRETCH as f64 * dt,
            of.len() as f64 / minutes,
            median(of.iter().map(|s| s.steps as f64 * dt).collect()),
            median(of.iter().map(|s| s.highest_cm).collect()),
            median(of.iter().map(|s| s.slid_cm).collect()),
            forward.len(),
            share(forward.len(), of.len()),
            of.iter().filter(|s| s.slid_cm <= -5.0).count(),
            share(of.iter().filter(|s| s.slid_cm <= -5.0).count(), of.len()),
            pushing
        );
    }
    // The foot it stands on, sliding and not, on one foot and on two.
    let metres = 0.01 / dt;
    for (name, one) in [("on one foot", true), ("on two feet", false)] {
        let mut read: Vec<(f64, f64, f64)> = Vec::new();
        for step in &steps {
            match (step.standing_foot(), one) {
                (Some(foot), true) => read.push((
                    step.slid_cm[foot] * metres,
                    step.borne[foot] / weight,
                    step.across[foot],
                )),
                (None, false) => {
                    for foot in 0..2 {
                        if step.off_cm[foot] < 1.0 {
                            read.push((
                                step.slid_cm[foot] * metres,
                                step.borne[foot] / weight,
                                step.across[foot],
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        let count = read.len();
        for (way, sliding) in [
            (
                "sliding forward",
                read.iter()
                    .filter(|r| r.0 >= SLIDING)
                    .copied()
                    .collect::<Vec<_>>(),
            ),
            (
                "sliding back",
                read.iter()
                    .filter(|r| r.0 <= -SLIDING)
                    .copied()
                    .collect::<Vec<_>>(),
            ),
            (
                "still",
                read.iter()
                    .filter(|r| r.0.abs() < SLIDING)
                    .copied()
                    .collect::<Vec<_>>(),
            ),
        ] {
            println!(
                "  {name}, the foot {way}: {:.0}% of the steps, {:.2} m/s at the middle; the floor bore it with {:.2} of the weight at the middle, under {HARDLY_BORNE} on {:.0}%; pushed it {:+.0} N forward on average",
                share(sliding.len(), count),
                median(sliding.iter().map(|r| r.0).collect()),
                median(sliding.iter().map(|r| r.1).collect()),
                share(
                    sliding.iter().filter(|r| r.1 < HARDLY_BORNE).count(),
                    sliding.len()
                ),
                sliding.iter().map(|r| r.2).sum::<f64>() / sliding.len().max(1) as f64
            );
        }
    }
    // A foot with weight on it sliding with next to nothing holding it back.
    for side in 0..2 {
        let free: Vec<f64> = steps
            .iter()
            .map(|step| step.free_cm[side])
            .filter(|&cm| cm > 0.0)
            .collect();
        println!(
            "{} foot slid for free ({:.0}%+ of the weight on it, the floor holding it back with under half its grip): {:.1} cm a fighter-minute, on {:.2}% of the steps",
            ["lead", "rear"][side],
            100.0 * LOADED,
            free.iter().sum::<f64>() / minutes,
            share(free.len(), steps.len())
        );
    }
    // What pressed on the other.
    let mut met: Vec<(String, f64, u32)> = Vec::new();
    for (_, fight) in &played {
        for (name, push, count) in &fight.met {
            match met.iter_mut().find(|(seen, _, _)| seen == name) {
                Some((_, sum, all)) => {
                    *sum += push;
                    *all += count;
                }
                None => met.push((name.clone(), *push, *count)),
            }
        }
    }
    met.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("what pushed the other back, in N s a fighter-minute (forward as it faces):");
    for (name, push, count) in met.iter().take(14) {
        println!(
            "  {name}: {:.1} ({} steps a minute)",
            push / minutes,
            (f64::from(*count) / minutes) as u32
        );
    }
    let size = |pick: fn(&Step) -> f64| {
        steps.iter().map(|step| pick(step).abs()).sum::<f64>() / steps.len().max(1) as f64
    };
    println!(
        "on average a step: the floor {:.0} N across, the other fighter {:.0} N, drag {:.1} N, its own parts (from nothing) {:.1} N, over 50 N on {:.1}% of the steps; summed, they push it {:+.2} N forward",
        size(|s| s.from_floor),
        size(|s| s.from_other),
        size(|s| s.falling),
        size(|s| s.from_nothing),
        share(
            steps.iter().filter(|s| s.from_nothing.abs() > 50.0).count(),
            steps.len()
        ),
        steps.iter().map(|s| s.from_nothing).sum::<f64>() / steps.len().max(1) as f64
    );
    // Apart from the other fighter, and against it.
    for (name, touching) in [("clear of the other", false), ("pressing on it", true)] {
        let of: Vec<&Step> = steps
            .iter()
            .filter(|s| (s.from_other != 0.0) == touching)
            .collect();
        println!(
            "  {name} ({:.0}% of the steps): from nothing {:.1} N on average, over 50 N on {:.1}% of them, {:+.2} N forward in all",
            share(of.len(), steps.len()),
            of.iter().map(|s| s.from_nothing.abs()).sum::<f64>() / of.len().max(1) as f64,
            share(of.iter().filter(|s| s.from_nothing.abs() > 50.0).count(), of.len()),
            of.iter().map(|s| s.from_nothing).sum::<f64>() / of.len().max(1) as f64
        );
        for place in 0..6 {
            let name = OWN.get(place).map_or("the rest", |(name, _)| *name);
            let size = of.iter().map(|s| s.own[place].abs()).sum::<f64>() / of.len().max(1) as f64;
            let sum = of.iter().map(|s| s.own[place]).sum::<f64>() / of.len().max(1) as f64;
            println!("    {name}: {size:.1} N on average, {sum:+.2} N forward in all");
        }
    }
    let mut longest = stretches.clone();
    longest.sort_by(|a, b| b.slid_cm.total_cmp(&a.slid_cm));
    println!("the longest slides forward on one foot:");
    for s in longest.iter().take(16) {
        println!(
            "  seed {} {} fighter, step {} ({:.2} s) for {:.2} s on its {} foot: the foot slid {:+.0} cm, the hips {:+.0}, the other foot {:.0} cm up; the other went {:+.0} cm back, pushed by {:.0} N s, {:.0} by a leg",
            s.seed,
            ["left", "right"][s.body],
            s.from,
            s.from as f64 * dt,
            s.steps as f64 * dt,
            ["lead", "rear"][s.foot],
            s.slid_cm,
            s.hips_cm,
            s.highest_cm,
            s.other_cm,
            s.pushed,
            s.by_leg
        );
    }
}

/// Follows one fighter's feet step by step (`RP_ONE_LEG=SEED:BODY:FROM:TO`,
/// its body 0 for the left; `cargo test --release --lib print_foot_slide --
/// --ignored --nocapture`): for each foot and each end of it, the heel's
/// first, how high it is off the floor and how fast it goes along it, the
/// floor's push on it up and forward and the grip that bounds that, whether
/// the hold has it lifted, the floor's push on its flesh, and how far its
/// hold's place lies from it.
#[test]
#[ignore = "follows a fighter's feet step by step; run with --ignored --nocapture"]
fn print_foot_slide() {
    let asked = std::env::var("RP_ONE_LEG").expect("RP_ONE_LEG is SEED:BODY:FROM:TO");
    let asked: Vec<usize> = asked
        .split(':')
        .map(|part| part.trim().parse().expect("RP_ONE_LEG's numbers"))
        .collect();
    let [seed, body, from, to] = asked[..] else {
        panic!("RP_ONE_LEG is SEED:BODY:FROM:TO");
    };
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    let h = dt / world.materials.substeps.max(1) as f64;
    let (_, _, gesture) = fight_play(seed as u64, (FIGHT_SECONDS / dt) as usize);
    let cm = world.mm_per_px() * 0.1;
    let newtons = world.newtons() * h;
    world.weigh_pushes(true);
    for index in 0..to {
        let input = fight_input(&gesture, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let pushes = world.take_pushes();
        if index < from {
            continue;
        }
        let (rig, frame) = fighter_of(&world, body);
        let other = fighter_of(&world, 1 - body);
        println!(
            "step {index}: hips {:+.1} cm from the other's; {}",
            (world.bones[rig.pelvis].b.x - world.bones[other.0.pelvis].b.x) * cm,
            fighter_state(&world, body)
        );
        for side in 0..2 {
            let Some((place, hold)) = world
                .foot_holds
                .iter()
                .enumerate()
                .find(|(_, hold)| hold.bone == rig.feet[side])
            else {
                continue;
            };
            let bone = world.bones[hold.bone];
            let flesh = world
                .foot_flesh_push
                .get(place)
                .copied()
                .unwrap_or_default();
            let over_step = pushes.holds.get(place).copied().unwrap_or_default();
            let ends: Vec<String> = (0..2)
                .map(|end| {
                    let (now, was) = if end == 0 {
                        (bone.a, bone.previous_a)
                    } else {
                        (
                            hold.ball(bone.a, bone.b),
                            hold.ball(bone.previous_a, bone.previous_b),
                        )
                    };
                    let rest = if end == 0 { hold.heel_rest } else { 0.0 };
                    format!(
                        "{} {:+5.1} cm up {:+5.2} m/s, up {:4.0} N forward {:+5.0} of {:4.0} N, flesh {:4.0} N, place {:+.2} cm{}",
                        ["heel", "ball"][end],
                        (world.floor_y - bone.sole - rest - now.y) * cm,
                        (now.x - was.x) * frame.facing * cm * 0.01 / dt,
                        -hold.impulse[end].y / newtons,
                        hold.impulse[end].x * frame.facing / newtons,
                        hold.grip[end] / newtons,
                        flesh[end] / newtons,
                        (was.x - hold.planted[end].x) * frame.facing * cm,
                        if hold.lifted[end] { " lifted" } else { "" }
                    )
                })
                .collect();
            println!(
                "   {} foot{}: over the step up {:4.0} N forward {:+5.0} N | {}",
                ["lead", "rear"][side],
                if hold.swinging { " swinging" } else { "" },
                -over_step.y / dt,
                over_step.x * frame.facing / dt,
                ends.join(" | ")
            );
        }
    }
}
