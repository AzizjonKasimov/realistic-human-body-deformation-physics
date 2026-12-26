//! Plays the game's random fights and gives a fingerprint of how each ends, for
//! `tools\parity.ps1`: played natively and by this same program built for the
//! browser, they tell whether the game's two fighters, their AI and their
//! skeletons, fight there as they do here to the last bit. The app's own
//! self-test plays the sandbox's boxer alone, whose joints and AI are others.
//!
//! `fight_digest SEED STEPS` prints the fingerprint and how long a step took;
//! built for the browser it is a module whose `fight_digest(seed, steps)`
//! returns it (`tools\fight_digest.mjs` plays that in Node, whose engine is
//! Chrome's and Edge's).

use realistic_physics as rp;

/// Plays random fight `seed` for `steps` steps, as the game plays its fighters,
/// and fingerprints the world it leaves.
fn play(seed: u32, steps: u32) -> u64 {
    let mut world = rp::create_side_fighters(rp::Materials {
        reuse_soft_work: true,
        ..rp::Materials::default()
    });
    let mut moves = rp::RandomMoves::new(u64::from(seed));
    let dt = world.materials().fixed_dt;
    for _ in 0..steps {
        let mut input = rp::InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, rp::scenarios::SCENARIO_WIDTH);
    }
    rp::inspect::digest(&world)
}

#[no_mangle]
pub extern "C" fn fight_digest(seed: u32, steps: u32) -> u64 {
    play(seed, steps)
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let given: Vec<u32> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().expect("SEED and STEPS are whole numbers"))
        .collect();
    let [seed, steps] = given[..] else {
        eprintln!("fight_digest SEED STEPS");
        std::process::exit(2);
    };
    // The fighter is built once and kept; that is not a step's time.
    play(seed, 0);
    let begun = std::time::Instant::now();
    let digest = play(seed, steps);
    let ms = begun.elapsed().as_secs_f64() * 1000.0 / f64::from(steps.max(1));
    println!("{digest:016x} {ms:.3}");
}
