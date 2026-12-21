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
}

/// The AI's outputs with the trunk's turns tried in place of its own, for a
/// punch `punch` (its hand, its age in seconds) under way.
pub(crate) fn tried(punch: Option<(Side, f64)>, chosen: &[f32]) -> Option<Vec<f32>> {
    let (hand, age) = punch?;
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
