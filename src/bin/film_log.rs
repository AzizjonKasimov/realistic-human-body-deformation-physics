//! Plays the AI fighters' random fights with no window, on several threads,
//! and prints for each fight the steps on which a punch lands and a fighter
//! goes down or stands again, and the world's digest at the end, which must be
//! the one the app's capture prints for the same fight: to choose what a
//! video films. For filming only.
//!
//!     film_log FIRST LAST STEPS THREADS [NAME=VALUE ...]
//!     film_log --scripts FILE STEPS THREADS [NAME=VALUE ...]
//!
//! With `--scripts` it plays fights of one's own in place of the random ones:
//! each line of FILE is a number and both players' presses, as
//! `scenarios::replayed_moves` reads them
//! (`7 wait=70:step=in:wait=40:jab:wait=9:cross2`), which the app's
//! `--side --gesture` films step for step alike.
//!
//! `RP_AIS` names the `ais` folder of a training run whose AI moves both
//! fighters in place of the one built in, on the body it learned on, as the
//! app's capture takes it.

use realistic_physics as rp;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whose moves a fight plays: the engine's random ones, or a script's, each
/// step's with their fighters.
enum Moves {
    Random(rp::RandomMoves),
    Script(Vec<Vec<(usize, rp::Move)>>),
}

impl Moves {
    /// Each fighter's move on `step`, counted from 1.
    fn on(&mut self, step: u64) -> [Option<rp::Move>; 2] {
        match self {
            Moves::Random(moves) => moves.next_step(),
            Moves::Script(steps) => {
                let mut made = [None, None];
                for &(body, act) in steps.get(step as usize - 1).into_iter().flatten() {
                    made[body] = Some(act);
                }
                made
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |at: usize| args[at].parse::<u64>().expect("a number");
    // Each fight by its number, with its script when it has one.
    let fights: Vec<(u64, Option<String>)> = if args[0] == "--scripts" {
        std::fs::read_to_string(&args[1])
            .expect("a file of scripts")
            .lines()
            .filter_map(|line| line.split_once(' '))
            .map(|(name, script)| (name.parse().expect("a number"), Some(script.to_string())))
            .collect()
    } else {
        (number(0)..=number(1)).map(|seed| (seed, None)).collect()
    };
    let (steps, threads) = (number(2), number(3));
    let settings = args[4..]
        .iter()
        .map(|setting| {
            let (name, value) = setting.split_once('=').expect("NAME=VALUE");
            (name.to_string(), value.to_string())
        })
        .collect();
    rp::scenarios::use_settings(settings);
    if let Ok(folder) = std::env::var("RP_AIS") {
        rp::use_ais_from(std::path::Path::new(&folder)).expect("RP_AIS: an AI's folder");
    }
    let next = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let at = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some((name, script)) = fights.get(at) else {
                    break;
                };
                let moves = match script {
                    Some(script) => Moves::Script(
                        rp::scenarios::replayed_moves(script).expect("a script of presses"),
                    ),
                    None => Moves::Random(rp::RandomMoves::new(*name)),
                };
                print!("{}", play(*name, moves, steps));
            });
        }
    });
}

fn play(seed: u64, mut moves: Moves, steps: u64) -> String {
    let side = |body: usize| if body == 0 { "left" } else { "right" };
    let mut told = String::new();
    let mut world =
        rp::create_side_fighters_at(rp::scenarios::set_materials(), rp::SIDE_FIGHTER_SPACING);
    let dt = world.materials().fixed_dt;
    let mut fell = [false; 2];
    let mut blows = [0u32; 2];
    for step in 1..=steps {
        let mut input = rp::InputState::default();
        for (body, made) in moves.on(step).into_iter().enumerate() {
            // Named by its words, since later versions have fewer moves.
            if let Some(made) = made {
                let word = format!("{made:?}");
                if !(word.starts_with("Lean")
                    || word.starts_with("Duck")
                    || word.starts_with("Block"))
                {
                    input.moves[body] = Some((body, made));
                    writeln!(told, "{seed} {step} key {} {word}", side(body)).unwrap();
                }
            }
        }
        world.step(dt, &input, rp::scenarios::SCENARIO_WIDTH);
        for punch in world.landed_punches() {
            writeln!(
                told,
                "{seed} {step} landed {} {:?} {:?} {:.1}",
                side(punch.by),
                punch.kind,
                punch.struck,
                punch.speed
            )
            .unwrap();
        }
        // How hard a punch turned the head it landed on, in radians a second,
        // once the blow is measured: 34.2 is a knockout.
        for (body, seen) in blows.iter_mut().enumerate() {
            let (count, turn) = world.head_blows(body);
            if count != *seen {
                *seen = count;
                writeln!(told, "{seed} {step} turned {} {turn:.1}", side(body)).unwrap();
            }
        }
        for (body, was_down) in fell.iter_mut().enumerate() {
            let down = world.fighter_fallen(body);
            if down != *was_down {
                *was_down = down;
                writeln!(
                    told,
                    "{seed} {step} {} {}{}",
                    if down { "down" } else { "up" },
                    side(body),
                    if world.knocked_out(body) {
                        " knocked-out"
                    } else {
                        ""
                    }
                )
                .unwrap();
            }
        }
    }
    writeln!(
        told,
        "{seed} {steps} end digest {:016x} by_ai {}",
        rp::inspect::digest(&world),
        by_ai(&world)
    )
    .unwrap();
    told
}

/// The AI moves every fighter since v0.28.
fn by_ai(_: &rp::World) -> bool {
    true
}
