//! Where and when flesh tears in random side-view fights: a printing
//! diagnostic (`print_torn_places`). Tests only.

use super::*;
use crate::inspect::subject_name;
use crate::simulation::on_all_cores::{in_order, say};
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
/// `RP_SET` the settings, as `print_folded_joints` takes them. `RP_EACH=1`
/// prints each tear too: its step, the fiber, how far it was stretched, and
/// how long before it that fighter was last struck.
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
        |index, (torn, told)| {
            if std::env::var("RP_EACH").is_ok() {
                print!("{told}");
            }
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
/// each with how many tore at each time of [`WHEN`], and a line for each tear.
fn torn_in(seed: u64, seconds: f64) -> (BTreeMap<String, [u32; 4]>, String) {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    world.keep_journal();
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut torn: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut went_down = [None; 2];
    let mut struck = [0; 2].map(|step| (step, String::from("nothing")));
    let mut lines = String::new();
    let mut told = 0;
    for step in 1..=(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for punch in world.landed_punches() {
            let hit = format!(
                "{:?} by a {:?} at {:.1} m/s",
                punch.struck, punch.kind, punch.speed
            );
            struck[punch.on] = (step, hit);
        }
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
            let side = usize::from(body);
            say!(
                lines,
                "    fight {seed}, step {step}: {} [{index}], {:?} {:.2} (limit {:.2}), {}; struck {} steps before, on the {}",
                subject_name(&world, event.subject),
                event.measure,
                event.value,
                event.limit,
                WHEN[when],
                step - struck[side].0,
                struck[side].1,
            );
            let place = subject_name(&world, event.subject);
            let place = place
                .replace("the left fighter's ", "")
                .replace("the right fighter's ", "");
            torn.entry(place).or_default()[when] += 1;
        }
    }
    (torn, lines)
}

/// Prints the fibers stretched nearest to tearing in random side-view fights,
/// torn or not: each with its place, the bones its ends are tied to, its
/// length in the body, the share of its tearing stretch it reached at the most
/// in each fight, averaged over the fights, and the steps it spent within a
/// fifth of tearing (`cargo test --release --lib print_strained_fibers --
/// --ignored --nocapture`; the fights and settings as `print_torn_places`
/// takes them). It tells what strains flesh in far fewer fights than counting
/// tears does.
#[test]
#[ignore]
fn print_strained_fibers() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let fights = number("RP_FIGHTS").map_or(8, |fights| fights as usize);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let seconds = number("RP_SECONDS").unwrap_or(10.0);
    // Of each fiber: the sum of its fights' greatest shares, and its steps
    // near tearing.
    let mut strained: Vec<(f64, u32)> = Vec::new();
    // Of each joint: the sums of the least and the greatest it was bent.
    let mut bent: Vec<(f64, f64)> = Vec::new();
    in_order(
        fights,
        |index| strained_in(first + index as u64, seconds),
        |_, (found, bends)| {
            bent.resize(bends.len(), (0.0, 0.0));
            for (sum, (least, most)) in bent.iter_mut().zip(bends) {
                sum.0 += least;
                sum.1 += most;
            }
            strained.resize(found.len().max(strained.len()), (0.0, 0));
            for (sum, (share, steps)) in strained.iter_mut().zip(found) {
                sum.0 += share;
                sum.1 += steps;
            }
        },
    );
    let world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    let mut order: Vec<usize> = (0..strained.len().min(world.springs.len())).collect();
    order.sort_by(|&p, &q| strained[q].0.total_cmp(&strained[p].0));
    let near: u32 = strained.iter().map(|(_, steps)| steps).sum();
    println!("steps of a fiber within a fifth of tearing, over {fights} fights of {seconds:.0} s: {near}");
    for index in order.into_iter().take(24) {
        let spring = &world.springs[index];
        let tied = |point: usize| -> String {
            let bones: Vec<String> = (world.bone_attachments.iter())
                .filter(|tie| tie.point == point)
                .map(|tie| crate::inspect::bone_name(&world, tie.bone))
                .collect();
            if bones.is_empty() {
                format!("{point}")
            } else {
                format!("{point} tied to {}", bones.join(" and "))
            }
        };
        println!(
            "  {:.2} {:>5} steps  [{index}] {}, {:.1} px long, from {} to {}",
            strained[index].0 / fights as f64,
            strained[index].1,
            subject_name(&world, Subject::Spring(index)),
            spring.rest * world.spring_wear[index].prestretch,
            tied(spring.a),
            tied(spring.b),
        );
    }
    println!(
        "the farthest each joint bent either way in a fight, averaged, and its range, in degrees:"
    );
    for (index, (joint, (least, most))) in world.bone_joints.iter().zip(&bent).enumerate() {
        let fights = fights as f64;
        println!(
            "  {:<44} {:>5.0} to {:>4.0}   range {:>5.0} to {:>4.0}",
            crate::inspect::joint_name(&world, index),
            (least / fights).to_degrees(),
            (most / fights).to_degrees(),
            joint.min_angle.to_degrees(),
            joint.max_angle.to_degrees(),
        );
    }
}

/// How near to tearing each fiber came in fight `seed`, `seconds` long: the
/// greatest share of its tearing stretch, and the steps past four fifths of
/// it; and how far each joint bent either way from rest, in radians.
fn strained_in(seed: u64, seconds: f64) -> (Vec<(f64, u32)>, Vec<(f64, f64)>) {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut found = vec![(0.0, 0); world.springs.len()];
    let mut bends = vec![(0.0f64, 0.0f64); world.bone_joints.len()];
    for _ in 0..(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for (joint, (least, most)) in world.bone_joints.iter().zip(&mut bends) {
            let angle = wrap_angle(
                super::soft::JointTurn::of(joint, &world.bones).angle - joint.rest_angle,
            );
            (*least, *most) = (least.min(angle), most.max(angle));
        }
        for (index, most) in found.iter_mut().enumerate() {
            let (spring, wear) = (&world.springs[index], &world.spring_wear[index]);
            let (a, b) = (&world.points[spring.a], &world.points[spring.b]);
            if spring.broken || a.is_ghost() || b.is_ghost() {
                continue;
            }
            let long = hypot(b.position.x - a.position.x, b.position.y - a.position.y);
            let stretch = long / (spring.rest * wear.prestretch).max(EPSILON);
            let share: f64 = stretch / wear.tear_stretch;
            most.0 = share.max(most.0);
            most.1 += u32::from(share > 0.8);
        }
    }
    (found, bends)
}
