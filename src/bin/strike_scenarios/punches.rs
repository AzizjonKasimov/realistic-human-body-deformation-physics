//! The sandbox's two punch keys, hammered as players hammer them: again before
//! the last punch is home, his jab, his cross, or both at once.

use super::*;
use random::Dice;
use rp::inspect::{subject_name, Watchdog, Watchdogs};
use rp::scenarios::GestureStep;

/// How long the keys are hammered, in steps: five seconds.
const HAMMERED: i32 = 300;
/// The waits between presses, in steps: from a fast tap, 30 a second, to a
/// pause of 0.4 s.
const WAITS: [i32; 10] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24];

/// Random presses of the two punch keys, each his jab's, his cross's, or both at
/// once, with the tool held clear of him; then time to come back into his
/// stance.
fn hammering(dice: &mut Dice) -> Play {
    let mut steps = vec![
        GestureStep::Move {
            to: (-0.6, 0.9),
            frames: 0,
        },
        GestureStep::Wait(10),
    ];
    let mut frame = 10;
    while frame < HAMMERED {
        let arms = dice.whole(1, 3);
        if arms != 2 {
            steps.push(GestureStep::Act(0, rp::Move::Jab));
        }
        if arms != 1 {
            steps.push(GestureStep::Act(0, rp::Move::Cross));
        }
        let wait = dice.pick(&WAITS);
        steps.push(GestureStep::Wait(wait));
        frame += wait;
    }
    steps.push(GestureStep::Wait(200));
    Play::Gesture(Gesture {
        tool: rp::ToolMode::Heavy,
        power: rp::swing_power(rp::ToolMode::Heavy),
        steps: Vec::leak(steps),
    })
}

/// What `play` did to the body that threw its punches, in words: what must
/// never happen, and what is torn or bruised.
fn done_by(play: Play) -> [Vec<String>; 2] {
    let scenario = Scenario::custom(play);
    let body = scenario.body();
    let mut watchdogs = Watchdogs::new(&body);
    let (world, _) = run_on(body, &scenario, |frame, _, world| {
        watchdogs.check(frame, world)
    });
    let stats = world.stats();
    let told = |counts: &[(&str, i32)]| -> Vec<String> {
        counts
            .iter()
            .filter(|&&(_, count)| count > 0)
            .map(|(what, count)| format!("{what} {count}"))
            .collect()
    };
    let mut never = told(&[
        ("joints torn", stats.broken_bone_joints),
        ("joints slipped", stats.bone_joint_subluxations),
        ("bones broken", stats.fractured_bones),
    ]);
    // A crease in the skin at the armpit or the throat is no hurt.
    for trip in watchdogs.trips() {
        if trip.watchdog != Watchdog::InsideOut {
            never.push(format!(
                "{} at frame {} ({})",
                trip.watchdog.slug(),
                trip.first_frame,
                subject_name(&world, trip.subject)
            ));
        }
    }
    let hurt = told(&[
        ("skin torn", stats.broken_skin),
        ("muscle torn", stats.broken_muscle),
        ("flesh off the bone", stats.broken_bone_attachments),
        ("bruises", stats.contusion_events),
    ]);
    [never, hurt]
}

/// However his punch keys are hammered, he never puts out or tears a joint,
/// breaks a bone, or does what no body can, and he neither tears nor bruises
/// himself. `RP_PUNCHES=300` plays more runs.
#[test]
fn hammering_the_punch_keys_never_hurts_him() {
    let runs = env::var("RP_PUNCHES").map_or(48, |runs| runs.parse().expect("a number of runs"));
    let mut dice = Dice(1);
    let plays: Vec<Play> = (0..runs).map(|_| hammering(&mut dice)).collect();
    let done = on_all_cores(&plays, |&play| done_by(play));
    let listed = |which: usize| -> Vec<String> {
        done.iter()
            .zip(&plays)
            .filter(|(done, _)| !done[which].is_empty())
            .map(|(done, play)| format!("{}\n    --gesture \"{play}\"", done[which].join(", ")))
            .collect()
    };
    let (never, hurt) = (listed(0), listed(1));
    assert!(
        never.is_empty(),
        "{} of {runs} runs did what must never happen:\n{}",
        never.len(),
        never.join("\n")
    );
    assert!(
        hurt.is_empty(),
        "{} of {runs} runs hurt him:\n{}",
        hurt.len(),
        hurt.join("\n")
    );
}
