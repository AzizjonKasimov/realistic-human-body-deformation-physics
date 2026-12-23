//! Plays the AI fighters' random fights with no window, on several threads,
//! and prints for each fight the steps on which a punch lands and a fighter
//! goes down or stands again, and the world's digest at the end, which must be
//! the one the app's capture prints for the same fight: to choose what a
//! video films. For filming only.
//!
//!     film_log FIRST LAST STEPS THREADS [NAME=VALUE ...]

use realistic_physics as rp;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |at: usize| args[at].parse::<u64>().expect("a number");
    let (first, last, steps, threads) = (number(0), number(1), number(2), number(3));
    let settings = args[4..]
        .iter()
        .map(|setting| {
            let (name, value) = setting.split_once('=').expect("NAME=VALUE");
            (name.to_string(), value.to_string())
        })
        .collect();
    rp::scenarios::use_settings(settings);
    let next = AtomicU64::new(first);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let seed = next.fetch_add(1, Ordering::Relaxed);
                if seed > last {
                    break;
                }
                print!("{}", play(seed, steps));
            });
        }
    });
}

fn play(seed: u64, steps: u64) -> String {
    let side = |body: usize| if body == 0 { "left" } else { "right" };
    let mut told = String::new();
    let mut world =
        rp::create_side_fighters_at(rp::scenarios::set_materials(), rp::SIDE_FIGHTER_SPACING);
    let dt = world.materials().fixed_dt;
    let mut moves = rp::RandomMoves::new(seed);
    let mut fell = [false; 2];
    for step in 1..=steps {
        let mut input = rp::InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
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

/// Whether the AI moves the fighters, as it must here.
fn by_ai(world: &rp::World) -> bool {
    world.materials().fighters_by_ai
}
