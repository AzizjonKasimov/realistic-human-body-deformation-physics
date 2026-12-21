//! When the trunk's turn should come in a punch: the AI's own punches, its two
//! trunk outputs over their first actions taken from a table of tries
//! (`cargo test --release --lib print_punch_timing -- --ignored --nocapture`;
//! `RP_AIS` for a run's AI, `RP_JABS` and `RP_CROSSES` for the tries), thrown
//! from several distances and moments of the stance at a fighter standing still.
//! Each try takes about 10 s.
//!
//! Made on 2026-12-21, the user: "the punches are indeed too weak". The AI's
//! straight punches landed as fast in the game as in the MuJoCo copy, with half
//! the weight behind them: its shoulder, driven forward at 3 m/s by the trunk's
//! turn, had slowed to 1.5 as a cross landed, and was on its way back under a
//! jab (`print_ai_punch_trace`). The engine's arm takes 15 to 20 ms longer to
//! get there than the copy's, where the punches were found.

use super::*;
use std::cell::RefCell;

/// The trunk's two outputs over a punch's first actions: the pelvis's as the AI
/// gives it, 1 the lead hip forward, -1 the rear one; and the chest's, a share
/// of the whole way for the punch, 1 the punching shoulder forward, -1 back.
/// None, the AI's own.
type Turns = Vec<[Option<f64>; 2]>;

thread_local! {
    static TRIED: RefCell<Option<Turns>> = const { RefCell::new(None) };
    /// What is added to the AI's own outputs in each of a punch's first
    /// actions (`print_punch_ceiling`).
    static ADDED: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

/// The AI's outputs with the trunk's turns tried in place of its own, for a
/// punch `punch` (its hand, its age in seconds) under way.
pub(crate) fn tried(punch: Option<(Side, f64)>, chosen: &[f32]) -> Option<Vec<f32>> {
    let (hand, age) = punch?;
    let action = (age * 30.0).round() as usize;
    if let Some(added) = ADDED.with(|added| added.borrow().get(action).cloned()) {
        let sum = chosen.iter().zip(&added);
        return Some(
            sum.map(|(&own, &more)| {
                (f64::from(own).clamp(-1.0, 1.0) + more).clamp(-1.0, 1.0) as f32
            })
            .collect(),
        );
    }
    TRIED.with(|tried| {
        let tried = tried.borrow();
        let turns = tried.as_ref()?;
        let at = (age * 30.0).round() as usize;
        let turn = turns.get(at)?;
        // The lead shoulder comes forward turning out, the rear one turning in.
        let way = if hand == Side::Lead { -1.0 } else { 1.0 };
        let mut out = chosen.to_vec();
        for (place, value) in [(18, turn[0]), (19, turn[1].map(|share| way * share))] {
            if let Some(value) = value {
                out[place] = value as f32;
            }
        }
        Some(out)
    })
}

/// What a punch did: how fast its fist landed, the weight behind it, how hard
/// it turned the head, and how fast the shoulder went forward then.
type Hit = (f64, f64, f64);

/// The left fighter's punch `made`, its key on step `press`, from `spacing`.
fn throw(made: Move, spacing: f64, press: usize, turns: Option<&Turns>) -> Option<Hit> {
    let mut world = fighters_at(spacing);
    for step in 0..press {
        let _ = step;
        step_world(&mut world, &[]);
    }
    TRIED.with(|tried| *tried.borrow_mut() = turns.cloned());
    let before = world.head_blows(1).0;
    let mut hit = None;
    for step in 0..40 {
        let keys: Vec<(usize, Move)> = if step == 0 {
            vec![(0, made)]
        } else {
            Vec::new()
        };
        step_world(&mut world, &keys);
        for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
            hit = hit.or(Some((punch.speed, punch.weight, 0.0)));
        }
        let (count, turn) = world.head_blows(1);
        if count > before {
            if let Some(hit) = hit.as_mut() {
                hit.2 = turn;
            }
            break;
        }
    }
    TRIED.with(|tried| *tried.borrow_mut() = None);
    hit
}

#[test]
#[ignore = "prints what each timing of the trunk's turn is worth; run with --ignored --nocapture"]
fn print_punch_timing() {
    let spacings = [0.46, 0.50, 0.54, 0.58];
    let presses = [90, 95, 100, 105];
    // `RP_JABS`, `RP_CROSSES`: the tries, each the chest's shares over the punch's first actions, the
    // last one held, and after `|` the pelvis's outputs (its own if not).
    let read = |name: &str, usual: &str| -> Vec<(String, Option<Turns>)> {
        let wanted = std::env::var(name).unwrap_or_else(|_| usual.to_string());
        let numbers = |list: &str| -> Vec<f64> {
            list.split_whitespace()
                .map(|value| value.parse().expect("a try's numbers"))
                .collect()
        };
        let mut tries = vec![("its own".to_string(), None)];
        for line in wanted.split(',') {
            let (chest, pelvis) = line.split_once('|').unwrap_or((line, ""));
            let (chest, pelvis) = (numbers(chest), numbers(pelvis));
            let at = |list: &[f64], at: usize| list.get(at).or(list.last()).copied();
            let turns = (0..12).map(|k| [at(&pelvis, k), at(&chest, k)]).collect();
            tries.push((line.trim().to_string(), Some(turns)));
        }
        tries
    };
    for (made, name, tries) in [
        (Move::Jab, "jab", read("RP_JABS", "-0.5 0.5 1|1")),
        (Move::Cross, "cross", read("RP_CROSSES", "0 1|1 -1")),
    ] {
        let jobs = tries.len() * spacings.len() * presses.len();
        let hits = crate::simulation::on_all_cores::all_in_order(jobs, |job| {
            let (rest, press) = (job / presses.len(), presses[job % presses.len()]);
            let (at, spacing) = (rest / spacings.len(), spacings[rest % spacings.len()]);
            throw(made, spacing, press, tries[at].1.as_ref())
        });
        let each = spacings.len() * presses.len();
        let mut rows: Vec<(f64, String)> = Vec::new();
        for (at, (label, _)) in tries.iter().enumerate() {
            let mine: Vec<Hit> = hits[at * each..(at + 1) * each]
                .iter()
                .flatten()
                .copied()
                .collect();
            let n = mine.len().max(1) as f64;
            let mean = |f: fn(&Hit) -> f64| mine.iter().map(f).sum::<f64>() / n;
            let turn = mine.iter().map(|hit| hit.2).sum::<f64>() / each as f64;
            rows.push((
                if at == 0 { f64::INFINITY } else { turn },
                format!(
                    "  {label:44} landed {:2} of {each}, at {:.1} m/s, {:.2} kg, turning the head {:.1} rad/s ({turn:.1} a punch)",
                    mine.len(),
                    mean(|hit| hit.0),
                    mean(|hit| hit.1),
                    mean(|hit| hit.2),
                ),
            ));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("{name}:");
        for (_, row) in &rows {
            println!("{row}");
        }
    }
}

/// A punch's first actions, a thirtieth of a second each, that
/// `print_punch_ceiling` adds to.
const ADDED_ACTIONS: usize = 5;

/// The left fighter's punch `made` from `start`, with `added` to its AI's
/// outputs: how hard it landed on the other's head.
fn added_punch(start: &World, made: Move, added: Vec<Vec<f64>>) -> Option<Hit> {
    let mut world = start.clone();
    ADDED.with(|a| *a.borrow_mut() = added);
    let before = world.head_blows(1).0;
    let mut hit = None;
    for step in 0..22 {
        let keys = if step == 0 {
            vec![(0, made)]
        } else {
            Vec::new()
        };
        step_world(&mut world, &keys);
        for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
            hit = hit.or(Some((punch.speed, punch.weight, 0.0)));
        }
        let (count, turn) = world.head_blows(1);
        if count > before {
            if let Some(hit) = hit.as_mut() {
                hit.2 = turn;
            }
            break;
        }
    }
    ADDED.with(|a| a.borrow_mut().clear());
    hit.filter(|hit| hit.2 > 0.0)
}

/// Where a punch may begin: `standing`, two fighters who have stood still, from
/// a few distances and moments of the stance; or else moments of fights in
/// which both throw and step whenever they can, the left one free to throw and
/// the other within its reach.
fn punch_starts(standing: bool, wanted: usize) -> Vec<World> {
    if standing {
        return crate::simulation::on_all_cores::all_in_order(wanted, |at| {
            let mut world = fighters_at([0.50, 0.55, 0.47, 0.58][at % 4]);
            for _ in 0..90 + 11 * (at / 4 + at % 2) {
                step_world(&mut world, &[]);
            }
            world
        });
    }
    let height = crate::world_frame().height;
    crate::simulation::on_all_cores::all_in_order(wanted, |fight| {
        let mut world = fighters_at(0.60);
        let mut state = (fight as u64 + 71).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut chance = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Not before its moment, each fight's a little later than the last's.
        let after = 90 + 37 * (fight % 7);
        for step in 0..1200 {
            let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
            let apart = (stands(1) - stands(0)).abs() / height;
            let doing = [0, 1].map(|body| world.fighter_doing(body).unwrap_or_default());
            let up = !doing[0].fallen && !doing[1].fallen;
            if step >= after
                && up
                && doing[0].punch.is_none()
                && (0.44..0.60).contains(&apart)
                && chance() < 0.2
            {
                break;
            }
            let mut keys = Vec::new();
            for body in [0, 1] {
                if step < 30 || doing[body].punch.is_some() || !up {
                    continue;
                }
                if apart > 0.60 {
                    if doing[body].step.is_none() {
                        keys.push((body, Move::StepIn));
                    }
                } else if chance() < 0.05 {
                    let made = if chance() < 0.5 {
                        Move::Jab
                    } else {
                        Move::Cross
                    };
                    keys.push((body, made));
                }
            }
            step_world(&mut world, &keys);
        }
        world
    })
}

/// The hardest punch the body itself can throw, whatever its AI makes of it:
/// what to add to the AI's answers for the punching arm, the trunk's turn and
/// the back over the punch's first sixth of a second, searched for by the
/// cross-entropy method in the game itself (`cargo test --release --lib
/// print_punch_ceiling -- --ignored --nocapture`; `RP_AIS`, `RP_SET`;
/// `RP_PUNCH=jab` or `cross` for one; `RP_ROUNDS` of the search; `RP_STANDING=1`
/// at a fighter standing still, in place of moments of fights; `RP_STARTS`;
/// `RP_FROM=FILE` begins from another's and `RP_OUT=FILE` writes what it found,
/// for `lay_moves.py --added` to teach). About 25 s a round of 64 tries from 8
/// moments.
///
/// It tells a body that cannot hit from an AI that does not (2026-12-21, the
/// user: "Even with full power, the AIs cannot deliver good punches"): standing
/// still, the AI's own cross turned the head 21.7 rad/s and its jab 18.0, and
/// the same body and muscles 32.6 and 27.1, its shoulder driven forward first
/// where the AI aimed it just ahead of where it was, so that its muscles, a
/// spring and a damper, braked it.
#[test]
#[ignore = "searches for the hardest punch the body can throw; run with --ignored --nocapture"]
fn print_punch_ceiling() {
    let number = |name: &str, usual: usize| {
        std::env::var(name).map_or(usual, |n| n.parse().expect("a whole number"))
    };
    let (rounds, count) = (number("RP_ROUNDS", 8), number("RP_STARTS", 8));
    let starts = punch_starts(std::env::var("RP_STANDING").is_ok(), count);
    let only = std::env::var("RP_PUNCH").ok();
    let from = std::env::var("RP_FROM")
        .ok()
        .map(|file| std::fs::read_to_string(file).expect("RP_FROM's file"));
    let mut found = String::new();
    for (made, name, arm) in [
        (Move::Jab, "jab", [4, 5, 6]),
        (Move::Cross, "cross", [10, 11, 12]),
    ] {
        if only.as_deref().is_some_and(|only| only != name) {
            continue;
        }
        let places: Vec<(usize, f64)> = arm
            .iter()
            .map(|&place| (place, 0.35))
            .chain([(18, 0.35), (19, 0.35), (0, 0.15), (1, 0.15)])
            .collect();
        let size = ADDED_ACTIONS * places.len();
        let added = |x: &[f64]| -> Vec<Vec<f64>> {
            (0..ADDED_ACTIONS)
                .map(|action| {
                    let mut more = vec![0.0; ACTION_SIZE + one_ai::TRUNK_AIMS];
                    for (k, &(place, _)) in places.iter().enumerate() {
                        more[place] = x[action * places.len() + k];
                    }
                    more
                })
                .collect()
        };
        let said = |hits: &[Option<Hit>]| {
            let n = hits.iter().flatten().count().max(1) as f64;
            let mean = |of: fn(&Hit) -> f64| hits.iter().flatten().map(of).sum::<f64>() / n;
            format!(
                "landed {} of {}, {:.1} m/s, {:.2} kg, {:.1} rad/s ({:.1} a punch)",
                hits.iter().flatten().count(),
                hits.len(),
                mean(|hit| hit.0),
                mean(|hit| hit.1),
                mean(|hit| hit.2),
                hits.iter().flatten().map(|hit| hit.2).sum::<f64>() / hits.len() as f64
            )
        };
        let all_of = |x: &[f64]| {
            crate::simulation::on_all_cores::all_in_order(starts.len(), |from| {
                added_punch(&starts[from], made, added(x))
            })
        };
        println!("{name}: the AI's own {}", said(&all_of(&vec![0.0; size])));
        // Where the search begins: `RP_FROM`'s line for this punch.
        let mut middle: Vec<f64> = from
            .as_deref()
            .and_then(|text| text.lines().find_map(|line| line.strip_prefix(name)))
            .map_or(vec![0.0; size], |line| {
                line.split_whitespace()
                    .map(|value| value.parse().expect("a number"))
                    .collect()
            });
        assert_eq!(middle.len(), size, "{name}'s numbers in RP_FROM");
        let (tries, kept) = (64, 8);
        let mut width: Vec<f64> = (0..size).map(|k| places[k % places.len()].1).collect();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        for round in 0..rounds {
            let mut all: Vec<Vec<f64>> = (0..tries)
                .map(|_| {
                    (0..size)
                        .map(|k| {
                            let bell = libm::sqrt(-2.0 * libm::log(unit()))
                                * libm::cos(std::f64::consts::TAU * unit());
                            middle[k] + width[k] * bell
                        })
                        .collect()
                })
                .collect();
            all[0] = middle.clone();
            let n = starts.len();
            let hits = crate::simulation::on_all_cores::all_in_order(tries * n, |job| {
                added_punch(&starts[job % n], made, added(&all[job / n]))
            });
            // Hard and sure: a punch that misses turned nothing. What it adds costs a little, so
            // that what does nothing stays the AI's own.
            let worth = |at: usize| {
                let turned: f64 = hits[at * n..(at + 1) * n]
                    .iter()
                    .flatten()
                    .map(|hit| hit.2)
                    .sum();
                turned / n as f64 - 0.1 * all[at].iter().map(|x| x * x).sum::<f64>()
            };
            let mut scored: Vec<(f64, usize)> = (0..tries).map(|at| (worth(at), at)).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!(
                "   round {:2}: its middle {}; the best {:.1}",
                round + 1,
                said(&hits[..n]),
                scored[0].0
            );
            let elite: Vec<&Vec<f64>> = scored[..kept].iter().map(|&(_, at)| &all[at]).collect();
            for k in 0..size {
                let mean = elite.iter().map(|x| x[k]).sum::<f64>() / kept as f64;
                let off = elite.iter().map(|x| (x[k] - mean) * (x[k] - mean));
                let spread = libm::sqrt(off.sum::<f64>() / kept as f64);
                middle[k] += 0.8 * (mean - middle[k]);
                width[k] = 0.7 * spread + 0.3 * width[k];
            }
        }
        println!("   at the end: {}", said(&all_of(&middle)));
        let line: Vec<String> = middle.iter().map(|value| format!("{value:.3}")).collect();
        found += &format!("{name} {}\n", line.join(" "));
        for action in 0..ADDED_ACTIONS {
            let each: Vec<String> = [
                "shoulder", "elbow", "wrist", "pelvis", "chest", "back", "mid",
            ]
            .iter()
            .enumerate()
            .map(|(k, joint)| format!("{joint} {:+.2}", middle[action * places.len() + k]))
            .collect();
            println!(
                "     {:3.0} ms: {}",
                action as f64 * 1000.0 / 30.0,
                each.join("  ")
            );
        }
    }
    if let Ok(file) = std::env::var("RP_OUT") {
        std::fs::write(file, found).expect("RP_OUT's file");
    }
}
