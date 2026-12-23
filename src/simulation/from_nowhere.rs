//! Nothing inside a body can push it as a whole: what one part of it gives
//! another, the other gives back (Newton's third law). A lone boxer high in
//! the air, where only his weight and the air can, tells whether a phase of
//! the solver breaks that. Tests only.
//!
//! Two kinds did. The skin's hold (`World::pull_outline_round`) pushed skin
//! and nothing back, so a boxer who bent, knelt, or was cut leaned on an
//! invisible hand, by up to 16% of his weight; and the contacts of a broken
//! bone's pieces moved each side by a reckoning of its own (`pieces.rs`), so a
//! limp arm with a broken forearm swung over its owner's head for seconds.

use super::*;
use crate::scenarios::{run_on, Gesture, Play, Scenario, SCENARIO_HEIGHT, SCENARIO_WIDTH};

/// What only the world outside a body can give it: gravity and the air's drag.
const FROM_OUTSIDE: &str = "integrate";

/// Plays `gesture` on a lone boxer, lifts him high off the floor, and tells
/// how hard each phase then pushed him as a whole over a third of a second, in
/// newtons. What moves his bones leaves the flesh on them to follow in a phase
/// of its own, so only together do they balance.
fn pushes_in_the_air(gesture: &str) -> Vec<(&'static str, Vec2)> {
    let play = Play::Gesture(Gesture::parse(gesture).expect("a gesture"));
    let scenario = Scenario::custom(play);
    let body = create_lone_boxer(scenario.materials());
    let (mut world, _) = run_on(
        body,
        &scenario,
        SCENARIO_WIDTH,
        SCENARIO_HEIGHT,
        |_, _, _| {},
    );
    let up = crate::world_frame().height * 3.0;
    let lift = |at: &mut Vec2| at.y -= up;
    for point in &mut world.points {
        lift(&mut point.position);
        lift(&mut point.previous);
    }
    for bone in &mut world.bones {
        for end in [
            &mut bone.a,
            &mut bone.b,
            &mut bone.previous_a,
            &mut bone.previous_b,
        ] {
            lift(end);
        }
    }
    let (dt, steps) = (world.materials.fixed_dt, 20);
    let idle = InputState::default();
    // The floor's holds on his feet let go in the first step.
    world.step(dt, &idle, SCENARIO_WIDTH);
    world.weigh_pushes(true);
    for _ in 0..steps {
        world.step(dt, &idle, SCENARIO_WIDTH);
    }
    let seconds = f64::from(steps) * dt;
    (world.take_pushes().phases.iter())
        .map(|(name, bodies)| (*name, scale(bodies[0], 1.0 / seconds)))
        .collect()
}

/// A lone boxer left alone, stabbed in the belly, and with a forearm smashed.
const PLAYS: [(&str, &str); 3] = [
    ("whole", "fist:0.62,0.30:wait=60"),
    (
        "stabbed in the belly",
        "knife:0.62,0.36:wait=60:down:0.03,0.36/10:wait=20:0.45,0.36/12:up:0.62,0.36/10:wait=40",
    ),
    (
        "with a broken forearm",
        "hammer:0.62,0.26:wait=60:down:0.00,0.26/12:wait=10:up:0.62,0.24/14:wait=40",
    ),
];

/// How hard his own parts pushed him as a whole, of what `pushes_in_the_air`
/// tells: everything but gravity and the air.
fn of_his_own(pushes: &[(&'static str, Vec2)]) -> Vec2 {
    (pushes.iter())
        .filter(|(name, _)| *name != FROM_OUTSIDE)
        .fold(Vec2::default(), |sum, (_, push)| add(sum, *push))
}

/// A whole boxer's parts push him by under 2 N; the skin's hold alone, with
/// nothing pushing back, did by 49, and by 92 once he was stabbed. A hurt one
/// is still pushed by up to 31 N, 4% of his weight, from where a cut or a
/// break runs; what does it is not found yet.
#[test]
fn nothing_inside_a_boxer_pushes_him_as_a_whole() {
    let limits = [5.0, 45.0, 45.0];
    let pushed = on_all_cores::all_in_order(PLAYS.len(), |index| {
        of_his_own(&pushes_in_the_air(PLAYS[index].1))
    });
    for (((what, _), push), limit) in PLAYS.iter().zip(&pushed).zip(limits) {
        let size = hypot(push.x, push.y);
        println!("{what}: his own parts push him by {size:.1} N");
        assert!(
            size < limit,
            "a boxer {what} is pushed by {size:.1} N from nowhere, over {limit} N"
        );
    }
}

#[test]
#[ignore]
fn print_pushes_in_the_air() {
    let told = on_all_cores::all_in_order(PLAYS.len(), |index| {
        let (what, gesture) = PLAYS[index];
        let mut pushes = pushes_in_the_air(gesture);
        pushes.sort_by(|a, b| hypot(b.1.x, b.1.y).total_cmp(&hypot(a.1.x, a.1.y)));
        let within = of_his_own(&pushes);
        let lines: Vec<String> = (pushes.iter())
            .filter(|(_, push)| hypot(push.x, push.y) > 0.2)
            .map(|(name, push)| format!("  {name:<28} {:+8.1} {:+8.1}", push.x, push.y))
            .collect();
        format!(
            "{what}: his own parts push him by ({:+.1}, {:+.1}) N\n{}",
            within.x,
            within.y,
            lines.join("\n")
        )
    });
    println!("{}", told.join("\n"));
}
