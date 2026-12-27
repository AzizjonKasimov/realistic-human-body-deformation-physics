//! What a fighter's shoulders do in the AI's fights (`cargo test --release
//! --lib print_shoulders -- --ignored --nocapture`, `RP_SEEDS=FROM-TO` for the
//! fights, 1 to 16 if not, `RP_AIS` and `RP_SET` as every read-out).
//!
//! For each thing a fighter does: how far its shoulders have slid over its
//! chest from where they were built, how fast they slide, how hard they are
//! pushed along it, and how far each one's joint lies outside the chest's skin
//! (below 0 inside it): an arm whose joint lies outside hangs on nothing that
//! is seen.

use super::*;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::fighter_of;
use crate::simulation::side_fights::RandomMoves;

/// What a fighter does with one of its shoulders.
const WHEN: [&str; 5] = [
    "standing or stepping",
    "its punch going out",
    "its punch landed or missed",
    "the other arm's punch",
    "down or getting up",
];

/// Of one thing it does: how far a shoulder has slid (cm), how fast (m/s), how
/// hard it is pushed (N), and how far outside the skin it lies (cm).
type Slid = [Vec<f32>; 4];

/// `at` of the way from the least to the most of `list`.
fn share_of_list(list: &[f32], at: f64) -> f32 {
    let mut sorted = list.to_vec();
    sorted.sort_by(f32::total_cmp);
    let place = (at * sorted.len().saturating_sub(1) as f64) as usize;
    sorted.get(place).copied().unwrap_or(0.0)
}

/// How far `at` lies outside the skin of sheet `part` of a body, in pixels;
/// below 0 inside it.
fn outside_skin(world: &World, part: (u8, u8), at: Vec2) -> f64 {
    let mut found = f64::INFINITY;
    for outline in &world.outlines {
        let points = outline.points();
        let first = &world.points[points[0]];
        if first.layer != TissueLayer::Skin || (first.body, first.sheet) != part {
            continue;
        }
        let places: Vec<Vec2> = (points.iter())
            .map(|&point| world.points[point].position)
            .collect();
        let near = (0..places.len())
            .map(|edge| {
                let (a, b) = (places[edge], places[(edge + 1) % places.len()]);
                distance_to_segment(at, a, b)
            })
            .fold(f64::INFINITY, f64::min);
        let inside = shaped_bones::inside(&places, at);
        found = found.min(if inside { -near } else { near });
    }
    found
}

fn slid_in(seed: u64, seconds: f64) -> [Slid; 5] {
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    let cm = world.mm_per_px() * 0.1;
    let mut moves = RandomMoves::new(seed);
    let mut found: [Slid; 5] = Default::default();
    for step in 0..(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        if step < 60 {
            continue;
        }
        for body in 0..2 {
            let Some(slid) = world.shoulders_slid(body) else {
                continue;
            };
            let (rig, _) = fighter_of(&world, body);
            let doing = world.fighter_doing(body).expect("a fighter");
            let trunk = (body as u8, world.bones[rig.thoracic].sheet);
            for (side, [far, fast, push]) in slid.into_iter().enumerate() {
                let hand = if side == 0 {
                    PunchKind::Jab
                } else {
                    PunchKind::Cross
                };
                let when = match doing.punch {
                    _ if doing.fallen => 4,
                    None => 0,
                    Some(punch) if punch.kind != hand => 3,
                    Some(punch) if punch.going_out => 1,
                    Some(_) => 2,
                };
                let joint = world.bones[rig.upper_arms[side]].a;
                let out = outside_skin(&world, trunk, joint) * cm;
                for (list, value) in found[when].iter_mut().zip([far * 100.0, fast, push, out]) {
                    list.push(value as f32);
                }
            }
        }
    }
    found
}

#[test]
#[ignore = "prints what the shoulders do; run with --ignored --nocapture"]
fn print_shoulders() {
    let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 16u64), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let world = fighters();
    let mut counts = std::collections::BTreeMap::new();
    for point in world.points.iter().filter(|point| point.body == 0) {
        let count: &mut [usize; 2] = counts.entry(point.sheet).or_default();
        count[usize::from(point.layer == TissueLayer::Muscle)] += 1;
    }
    let all: usize = counts.values().map(|count| count[0] + count[1]).sum();
    println!("points of one fighter's flesh, {all} in all, by sheet (skin, muscle):");
    for (sheet, [skin, muscle]) in &counts {
        println!(
            "  {sheet:>2} {:<16} {skin:>4} {muscle:>4}",
            fighter::sheet_name(*sheet)
        );
    }
    let seeds = (from..=to).collect::<Vec<u64>>();
    let fights = all_in_order(seeds.len(), |at| slid_in(seeds[at], 20.0));
    let mut found: [Slid; 5] = Default::default();
    for fight in fights {
        for (all, more) in found.iter_mut().zip(fight) {
            for (all, more) in all.iter_mut().zip(more) {
                all.extend(more);
            }
        }
    }
    println!("fights {from} to {to}, 20 s each; a hundredth, the middle, a hundredth from the top, and the most:");
    for (when, lists) in WHEN.iter().zip(&found) {
        println!("  {when} ({} steps)", lists[0].len());
        for (name, list) in ["slid, cm", "speed, m/s", "pushed, N", "out of the skin, cm"]
            .iter()
            .zip(lists)
        {
            let far = list.iter().fold(0.0f32, |most, value| {
                if value.abs() > most.abs() {
                    *value
                } else {
                    most
                }
            });
            println!(
                "    {name:<20} {:>8.1} {:>8.1} {:>8.1} {far:>8.1}",
                share_of_list(list, 0.01),
                share_of_list(list, 0.5),
                share_of_list(list, 0.99),
            );
        }
    }
}
