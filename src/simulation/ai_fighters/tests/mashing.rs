//! How near a player who mashes the punch buttons gets to the other fighter,
//! and why (2026-12-21, the user: "I would like to fix the pressing against
//! each other"): the game's bout trial has such a player, its "presser", in
//! whose bouts the two came to stand chest to chest, where the MuJoCo
//! practice's (`pair_env.MASHING`) keep their distance.
//!
//! The left fighter throws a punch as soon as its last is over, a jab or a
//! cross by chance, and steps in when out of reach; the right one, as the
//! game's opponent with the ropes behind it, never steps, and punches now and
//! then. Read for `RP_AIS`'s AI, `RP_SET`'s settings and `RP_SEEDS`'s fights
//! (`cargo test --release --lib print_ai_mashing -- --ignored --nocapture`).
//! With `RP_BURST=5` the player punches for 5 s and rests for 5 s by turns, as
//! the elite boxers the arms' tiring was set from did (`fatigue.rs`), whose
//! punches slowed from the sixth burst on.

use super::*;

/// How long a fight is, in seconds; the player's reach and the distance under
/// which the two are pressed together (the game's `opponent::REACH` and
/// `trial::PRESSED`), in body heights.
const FIGHT: usize = 60;
const REACH: f64 = 0.70;
const PRESSED: f64 = 0.30;

/// What a second of a fight showed: the hips' distance, each fighter's place
/// ahead of where it stands, each one's arms' strength left, and whether one
/// was down.
struct Second {
    apart: f64,
    ahead: [f64; 2],
    arms: [f64; 2],
    down: bool,
    /// The masher's punches in it: thrown, landed on the other with their
    /// speeds added up, and those that turned its head with their turns
    /// added up.
    thrown: u32,
    landed: (u32, f64),
    turned: (u32, f64),
}

/// A fight, a second a row, and the share of its steps on which the two stood
/// pressed together.
fn mashed(seed: u64) -> (Vec<Second>, f64, u32) {
    let mut world = fighters_at(0.78);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut chance = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let height = crate::world_frame().height;
    let (mut seconds, mut pressed, mut thrown) = (Vec::new(), 0u32, 0u32);
    // `RP_PAUSE=N`: no punch key within N steps of the last, so that none
    // comes for a punch already asked for and about to begin.
    let pause = std::env::var("RP_PAUSE").map_or(1, |steps| steps.parse().expect("steps"));
    let mut keyed = 0usize;
    let burst: usize = std::env::var("RP_BURST").map_or(0, |s| s.parse().expect("seconds"));
    let (mut threw, mut landed, mut turned) = (0u32, (0u32, 0.0), (0u32, 0.0));
    let mut measured = world.head_blows(1).0;
    for step in 0..FIGHT * 60 {
        let bursting = burst == 0 || (step / 60) % (2 * burst) < burst;
        let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
        let apart = (stands(1) - stands(0)).abs() / height;
        let doing = |body| world.fighter_doing(body).unwrap_or_default();
        let (player, other) = (doing(0), doing(1));
        let mut keys = Vec::new();
        if step >= 30 && bursting && player.punch.is_none() && !player.fallen {
            if apart > REACH {
                if player.step.is_none() {
                    keys.push((0, Move::StepIn));
                }
            } else if !other.fallen && step >= keyed + pause {
                thrown += 1;
                threw += 1;
                keyed = step;
                keys.push((
                    0,
                    if chance() < 0.5 {
                        Move::Jab
                    } else {
                        Move::Cross
                    },
                ));
            }
        }
        if step >= 30 && other.punch.is_none() && !other.fallen && chance() < 1.0 / 90.0 {
            keys.push((
                1,
                if chance() < 0.5 {
                    Move::Jab
                } else {
                    Move::Cross
                },
            ));
        }
        step_world(&mut world, &keys);
        for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
            landed = (landed.0 + 1, landed.1 + punch.speed);
        }
        let (blows, turn) = world.head_blows(1);
        if blows != measured {
            turned = (turned.0 + 1, turned.1 + turn);
            measured = blows;
        }
        pressed += u32::from(apart < PRESSED && !player.fallen && !other.fallen);
        if step % 60 == 59 {
            let ahead = [0, 1].map(|body| {
                let ai = world.bodies[body].ai.as_ref().expect("its AI");
                ai.place.map_or(f64::NAN, |place| {
                    place - one_ai::stands_at(&read_fighter(&world, body))
                })
            });
            seconds.push(Second {
                apart,
                ahead,
                arms: [0, 1]
                    .map(|body| world.fighter_stamina(body).map_or(1.0, |left| left.both())),
                down: player.fallen || other.fallen,
                thrown: std::mem::take(&mut threw),
                landed: std::mem::take(&mut landed),
                turned: std::mem::take(&mut turned),
            });
        }
    }
    (seconds, f64::from(pressed) / (FIGHT * 60) as f64, thrown)
}

#[test]
#[ignore = "prints how near a masher gets; run with --ignored --nocapture"]
fn print_ai_mashing() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=8).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let fights: Vec<_> = std::thread::scope(|scope| {
        let playing: Vec<_> = seeds
            .iter()
            .map(|&seed| scope.spawn(move || mashed(seed)))
            .collect();
        playing
            .into_iter()
            .map(|fight| fight.join().expect("a fight"))
            .collect()
    });
    for (&seed, (seconds, share, thrown)) in seeds.iter().zip(&fights) {
        println!("seed {seed}: pressed together {:.0}% of {FIGHT} s, {thrown} punches; second: apart, the masher's and the other's place ahead of them, their arms' strength", 100.0 * share);
        for (at, second) in seconds.iter().enumerate().filter(|(at, _)| at % 5 == 4) {
            println!(
                "   {:3}  {:.2}  {:+.2} {:+.2}  {:.2} {:.2}{}",
                at + 1,
                second.apart,
                second.ahead[0],
                second.ahead[1],
                second.arms[0],
                second.arms[1],
                if second.down { "  (one down)" } else { "" }
            );
        }
    }
    println!("the masher's punches, all fights, 10 s at a time: thrown a fight, landed at, turning the head, its arms' strength left");
    for tens in 0..FIGHT / 10 {
        let rows: Vec<&Second> = fights
            .iter()
            .flat_map(|fight| &fight.0[tens * 10..tens * 10 + 10])
            .collect();
        let sum = |of: fn(&Second) -> (u32, f64)| {
            rows.iter().fold((0u32, 0.0), |all, second| {
                let (count, value) = of(second);
                (all.0 + count, all.1 + value)
            })
        };
        let (landed, turned) = (sum(|second| second.landed), sum(|second| second.turned));
        let left = fights
            .iter()
            .map(|fight| fight.0[tens * 10 + 9].arms[0])
            .sum::<f64>()
            / fights.len() as f64;
        println!(
            "   to {:3} s: {:4.0}  {:.2} m/s x{}  {:.1} rad/s x{}  {left:.2}",
            tens * 10 + 10,
            f64::from(rows.iter().map(|second| second.thrown).sum::<u32>()) / fights.len() as f64,
            landed.1 / f64::from(landed.0.max(1)),
            landed.0,
            turned.1 / f64::from(turned.0.max(1)),
            turned.0,
        );
    }
    let all: f64 = fights.iter().map(|fight| fight.1).sum::<f64>() / fights.len() as f64;
    println!(
        "pressed together {:.1}% of the time over {} fights",
        100.0 * all,
        fights.len()
    );
}

/// Prints how two fighters who begin too near each other part, neither told
/// anything, and then with one told to step back every half second
/// (`cargo test --release --lib print_ai_parting -- --ignored --nocapture`).
#[test]
#[ignore = "prints how two fighters too near part; run with --ignored --nocapture"]
fn print_ai_parting() {
    let height = crate::world_frame().height;
    for told in [false, true] {
        for spacing in [0.22, 0.30, 0.36] {
            let mut world = fighters_at(spacing);
            let mut line = String::new();
            for step in 0..=600 {
                if [0, 30, 60, 120, 180, 300, 420, 600].contains(&step) {
                    let hips = |body: usize| {
                        let rig = world.bodies[body].fighter.clone().expect("a fighter");
                        world.bones[rig.pelvis].b.x
                    };
                    let ahead = |body: usize| {
                        world.bodies[body]
                            .ai
                            .as_ref()
                            .and_then(|ai| ai.place)
                            .map_or(0.0, |place| {
                                place - one_ai::stands_at(&read_fighter(&world, body))
                            })
                    };
                    line += &format!(
                        "  {:.1} s {:.2} ({:+.2} {:+.2})",
                        step as f64 / 60.0,
                        (hips(1) - hips(0)) / height,
                        ahead(0),
                        ahead(1)
                    );
                }
                let keys = if told && step > 0 && step % 30 == 0 {
                    vec![(0, Move::StepOut)]
                } else {
                    Vec::new()
                };
                step_world(&mut world, &keys);
            }
            println!(
                "from {spacing}, {}: apart (each one's place ahead of it){line}",
                if told {
                    "the left stepping back"
                } else {
                    "told nothing"
                }
            );
        }
    }
}

/// What an arm's going up over its own head came after, in
/// `print_ai_arms_over_heads`: how many times, and for how long in all, in
/// steps.
#[derive(Default, Clone, Copy)]
struct Strays {
    times: u32,
    steps: u32,
    /// Of the times: its own punch had just landed; it had just been hit; the
    /// other was punching too.
    landed: u32,
    hit: u32,
    both: u32,
}

/// How often a fighter's elbow goes up over its own head, where a boxer's
/// never does, between two players who both mash the punch buttons 0.52 body
/// heights apart (`cargo test --release --lib print_ai_arms_over_heads --
/// --ignored --nocapture`, `RP_AIS`). Made on 2026-12-21, a film of the first
/// straight punches showing an arm thrown up over its head for half a second
/// after two crosses landed at once.
#[test]
#[ignore = "prints how often an arm goes up over its own head; run with --ignored --nocapture"]
fn print_ai_arms_over_heads() {
    const SECONDS: usize = 20;
    let fights = crate::simulation::on_all_cores::all_in_order(28, |seed| {
        let mut world = fighters_at(0.52);
        let mut state = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut chance = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut strays = [Strays::default(); 2];
        let (mut over, mut since_landed, mut since_hit) = ([0u32; 2], [99u32; 2], [99u32; 2]);
        let (mut thrown, mut standing) = (0u32, 0u32);
        for step in 0..SECONDS * 60 {
            let mut keys = Vec::new();
            for body in 0..2 {
                if step >= 30 && chance() < 1.0 / 20.0 {
                    thrown += 1;
                    keys.push((
                        body,
                        if chance() < 0.5 {
                            Move::Jab
                        } else {
                            Move::Cross
                        },
                    ));
                }
            }
            step_world(&mut world, &keys);
            for body in 0..2 {
                since_landed[body] += 1;
                since_hit[body] += 1;
            }
            for punch in world.landed_punches() {
                since_landed[punch.by] = 0;
                since_hit[1 - punch.by] = 0;
            }
            for body in 0..2 {
                if world.fighter_fallen(body) {
                    over[body] = 0;
                    continue;
                }
                standing += 1;
                let rig = world.bodies[body].fighter.clone().expect("a fighter");
                let frame = world.fighter_frame(body).expect("a frame");
                let crown = frame.own(world.bones[rig.skull].b).1;
                let up = [0, 1]
                    .into_iter()
                    .any(|side| frame.own(world.bones[rig.forearms[side]].a).1 > crown);
                over[body] = if up { over[body] + 1 } else { 0 };
                strays[body].steps += u32::from(up);
                if over[body] == 3 {
                    let other = world.fighter_doing(1 - body).unwrap_or_default();
                    strays[body].times += 1;
                    strays[body].landed += u32::from(since_landed[body] < 20);
                    strays[body].hit += u32::from(since_hit[body] < 20);
                    strays[body].both += u32::from(other.punch.is_some());
                }
            }
        }
        (strays, thrown, standing)
    });
    let mut all = Strays::default();
    let (mut thrown, mut standing) = (0, 0);
    for (strays, punches, stood) in &fights {
        for one in strays {
            all.times += one.times;
            all.steps += one.steps;
            all.landed += one.landed;
            all.hit += one.hit;
            all.both += one.both;
        }
        thrown += punches;
        standing += stood;
    }
    println!(
        "{thrown} punches asked for in {:.0} fighter-seconds on their feet: an elbow over its own head {} times ({:.1} in a hundred punches), {:.1}% of the time; after its own punch landed {}, after it was hit {}, the other punching too {}",
        f64::from(standing) / 60.0,
        all.times,
        100.0 * f64::from(all.times) / f64::from(thrown.max(1)),
        100.0 * f64::from(all.steps) / f64::from(standing.max(1)),
        all.landed,
        all.hit,
        all.both,
    );
}
