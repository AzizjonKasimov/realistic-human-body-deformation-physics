//! Where and when flesh tears in random side-view fights: a printing
//! diagnostic (`print_torn_places`). Tests only.

use super::*;
use crate::inspect::subject_name;
use crate::simulation::on_all_cores::in_order;
use std::collections::BTreeMap;

/// How long after a fighter went down its tears still count as its fall's, in
/// seconds.
const FALLING: f64 = 1.0;

/// How near, in pixels, a tear lies to the other fighter's flesh to count as
/// made against it.
const AT_THE_OTHER: f64 = 12.0;

/// When a fiber tore: standing against the other fighter, standing clear of
/// it, in the first second of a fall, and lying or rising after it.
const WHEN: [&str; 4] = ["against the other", "standing clear", "falling", "down"];

/// Prints how many fibers of skin and muscle tore at each place of the body in
/// random side-view fights, and when ([`WHEN`]), the places that tear most
/// first, then the fights that tore most (`cargo test --release --lib
/// print_torn_places -- --ignored --nocapture`). `RP_FIGHTS` (default 16),
/// `RP_FIRST`, `RP_SEED`, and `RP_SECONDS` (default 20) choose the fights, and
/// `RP_SET` the settings, as `print_folded_joints` takes them.
#[test]
#[ignore]
fn print_torn_places() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let fights = number("RP_FIGHTS").map_or(16, |fights| fights as u64);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let seconds = number("RP_SECONDS").unwrap_or(20.0);
    let seeds: Vec<u64> = match number("RP_SEED") {
        Some(seed) => vec![seed as u64],
        None => (first..first + fights).collect(),
    };
    let mut places: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut by_fight: Vec<(u32, u64)> = Vec::new();
    in_order(
        seeds.len(),
        |index| torn_in(seeds[index], seconds),
        |index, torn| {
            by_fight.push((torn.values().flatten().sum(), seeds[index]));
            for (place, when) in torn {
                let entry = places.entry(place).or_default();
                for (sum, count) in entry.iter_mut().zip(when) {
                    *sum += count;
                }
            }
        },
    );
    let mut places: Vec<(String, [u32; 4])> = places.into_iter().collect();
    places.sort_by_key(|(_, when)| std::cmp::Reverse(when.iter().sum::<u32>()));
    println!(
        "fibers torn in {} fights of {seconds:.0} s, by place and when:",
        seeds.len()
    );
    println!(
        "  {:<34} {:>18} {:>15} {:>8} {:>6}",
        "", WHEN[0], WHEN[1], WHEN[2], WHEN[3]
    );
    let mut all = [0; 4];
    for (place, when) in &places {
        println!(
            "  {place:<34} {:>18} {:>15} {:>8} {:>6}",
            when[0], when[1], when[2], when[3]
        );
        for (sum, count) in all.iter_mut().zip(when) {
            *sum += count;
        }
    }
    println!(
        "  {:<34} {:>18} {:>15} {:>8} {:>6}",
        "in all", all[0], all[1], all[2], all[3]
    );
    by_fight.sort_by_key(|&(torn, seed)| (std::cmp::Reverse(torn), seed));
    let most: Vec<String> = (by_fight.iter().take(8))
        .map(|(torn, seed)| format!("fight {seed}: {torn}"))
        .collect();
    println!("  the most: {}", most.join(", "));
}

/// The fibers torn in fight `seed`, `seconds` long: "skin, hips" and so on,
/// each with how many tore at each time of [`WHEN`].
fn torn_in(seed: u64, seconds: f64) -> BTreeMap<String, [u32; 4]> {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    world.keep_journal();
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut torn: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut went_down = [None; 2];
    let mut told = 0;
    for step in 1..=(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for (body, since) in went_down.iter_mut().enumerate() {
            *since = world.fighter_fallen(body).then(|| since.unwrap_or(step));
        }
        let events: Vec<_> = world.journal().map_or(Vec::new(), |journal| {
            let new = journal.events[told..].to_vec();
            told = journal.events.len();
            new
        });
        for event in events {
            let (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(index)) =
                (event.kind, event.subject)
            else {
                continue;
            };
            let body = world.points[world.springs[index].a].body;
            let near = |point: &Point| {
                point.body != body
                    && hypot(point.position.x - event.at.x, point.position.y - event.at.y)
                        < AT_THE_OTHER
            };
            let when = match went_down[usize::from(body)] {
                Some(since) if (step - since) as f64 * dt < FALLING => 2,
                Some(_) => 3,
                None if world.points.iter().any(near) => 0,
                None => 1,
            };
            let place = subject_name(&world, event.subject);
            let place = place
                .replace("the left fighter's ", "")
                .replace("the right fighter's ", "");
            torn.entry(place).or_default()[when] += 1;
        }
    }
    torn
}
