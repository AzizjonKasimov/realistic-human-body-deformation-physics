//! The sandbox's own punch, its two keys hammered as players hammer them. The
//! scenarios throw one punch each and the random blows none, but a player taps
//! again before the last punch is home, with either arm or both at once.

use super::*;
use random::Dice;
use rp::inspect::{subject_name, Watchdog, Watchdogs};
use rp::scenarios::GestureStep;

/// How long the keys are hammered, in steps: five seconds.
const HAMMERED: i32 = 300;
/// The waits between presses, in steps: from a fast tap, 30 a second, to a
/// pause of 0.4 s.
const WAITS: [i32; 10] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24];

/// Random presses of the two punch keys, each the left arm's, the right's, or
/// both at once, with the tool held clear of the body; then time for it to
/// come back upright, a second and a third, and to stand still in its guard.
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
            steps.push(GestureStep::Punch(0, rp::Limb::LeftArm));
        }
        if arms != 1 {
            steps.push(GestureStep::Punch(0, rp::Limb::RightArm));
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
        fight: None,
    })
}

/// What `play` did to the body that threw its punches, in words; nothing if
/// it is whole. A crease in the skin at the armpit or the elbow
/// (`Watchdog::InsideOut`) is no hurt.
fn hurt_by(play: Play) -> Vec<String> {
    let scenario = Scenario::custom(play);
    let body = settled_body(SCENARIO_WIDTH, SCENARIO_HEIGHT, scenario.materials());
    let mut watchdogs = Watchdogs::new(&body);
    let (world, _) = run_on(
        body,
        &scenario,
        SCENARIO_WIDTH,
        SCENARIO_HEIGHT,
        |frame, _, world| watchdogs.check(frame, world),
    );
    let stats = world.stats();
    let mut hurt: Vec<String> = [
        ("joints torn", stats.broken_bone_joints),
        ("joints slipped", stats.bone_joint_subluxations),
        ("bones broken", stats.fractured_bones),
        ("skin torn", stats.broken_skin),
        ("muscle torn", stats.broken_muscle),
        ("flesh off the bone", stats.broken_bone_attachments),
        ("bruises", stats.contusion_events),
    ]
    .into_iter()
    .filter(|&(_, count)| count > 0)
    .map(|(what, count)| format!("{what} {count}"))
    .collect();
    for trip in watchdogs.trips() {
        if trip.watchdog != Watchdog::InsideOut {
            hurt.push(format!(
                "{} at frame {} ({})",
                trip.watchdog.slug(),
                trip.first_frame,
                subject_name(&world, trip.subject)
            ));
        }
    }
    hurt
}

/// However its punch keys are hammered, a body never hurts itself: nothing
/// tears, slips, breaks, or bruises, and it stands still in its guard again.
/// `RP_PUNCHES=300` plays more runs.
#[test]
fn hammering_the_punch_keys_hurts_nothing() {
    let runs = env::var("RP_PUNCHES").map_or(48, |runs| runs.parse().expect("a number of runs"));
    let mut dice = Dice(1);
    let plays: Vec<Play> = (0..runs).map(|_| hammering(&mut dice)).collect();
    let hurt: Vec<String> = on_all_cores(&plays, |&play| hurt_by(play))
        .into_iter()
        .zip(&plays)
        .filter(|(hurt, _)| !hurt.is_empty())
        .map(|(hurt, play)| format!("{}\n    --gesture \"{play}\"", hurt.join(", ")))
        .collect();
    assert!(
        hurt.is_empty(),
        "{} of {runs} runs hurt the body that punched:\n{}",
        hurt.len(),
        hurt.join("\n")
    );
}
