//! The inspection reports, printed: the story a run's journal tells
//! (`--journal`), what moved a point, bone, fiber, joint, or triangle
//! (`--why`), and what the watchdogs flagged, with what moved each first
//! thing they flagged (`realistic_physics::inspect` works them out).

use super::*;
use rp::inspect::{story, totals, watchdog_lines, Trip, Why};

/// Prints the story of the run `world`'s journal kept, then its totals.
pub(crate) fn print_journal(world: &rp::World) {
    let Some(journal) = world.journal() else {
        return;
    };
    println!("What happened, frame by frame (left and right as seen on screen):");
    for line in story(world, journal) {
        println!("  {line}");
    }
    println!("In all:");
    for line in totals(world, journal) {
        println!("  {line}");
    }
}

/// Plays `scenario` following what `why` names and prints what moved it.
pub(crate) fn explain(scenario: &Scenario, why: Why) {
    for line in rp::inspect::explain(scenario, why) {
        println!("{line}");
    }
}

/// The phases by which something outside the body pushes it: gravity, the
/// floor and the world's sides, and the tool.
const FROM_OUTSIDE: [&str; 9] = [
    "integrate",
    "world bounds",
    "bones on the ground",
    "foot hold",
    "warm start: foot hold",
    "hip hold",
    "warm start: hip hold",
    "tool contact",
    "tool sweep",
];

/// Prints how hard each phase of the engine pushed the whole body on frames
/// `from` to `to` of `scenario`, in newtons, and what those that only move its
/// parts against each other add up to, which should be nothing. Some move
/// bones and leave their flesh to follow in a phase of its own, and balance
/// only together.
pub(crate) fn report_pushes(scenario: &Scenario, (from, to): (i32, i32)) {
    let mut world = settled_body(SCENARIO_WIDTH, SCENARIO_HEIGHT, scenario.materials());
    let dt = world.materials().fixed_dt;
    let body = rp::body_frame(SCENARIO_WIDTH, SCENARIO_HEIGHT);
    for frame in 0..=to {
        if frame == from {
            world.weigh_pushes(true);
        }
        let input = scenario.input(frame, dt, body);
        world.step(dt, &input, SCENARIO_WIDTH);
    }
    let seconds = f64::from((to - from + 1).max(1)) * dt;
    let mut pushes: Vec<(&str, f64, f64)> = (world.take_pushes().phases.iter())
        .map(|(name, bodies)| {
            let (x, y) = bodies
                .iter()
                .fold((0.0, 0.0), |sum, push| (sum.0 + push.x, sum.1 + push.y));
            (*name, x / seconds, y / seconds)
        })
        .collect();
    let within = (pushes.iter())
        .filter(|(name, ..)| !FROM_OUTSIDE.contains(name))
        .fold((0.0, 0.0), |sum, push| (sum.0 + push.1, sum.1 + push.2));
    println!(
        "{}: on frames {from}-{to} his own parts pushed him by {:+.1} N across and {:+.1} N down",
        scenario.name, within.0, within.1
    );
    pushes.sort_by(|a, b| b.1.hypot(b.2).total_cmp(&a.1.hypot(a.2)));
    for (name, x, y) in pushes.iter().filter(|push| push.1.hypot(push.2) >= 0.5) {
        let outside = if FROM_OUTSIDE.contains(name) {
            "  (from outside)"
        } else {
            ""
        };
        println!("    {name:<28} {x:>+9.1} {y:>+9.1}{outside}");
    }
}

/// How the lone boxer fares in a run: when he goes down and stands again, and
/// when a blow rocks him, knocks him out, or cracks his skull.
#[derive(Default)]
pub(crate) struct Fares {
    down: bool,
    rocked: u32,
    out: bool,
    cracked: bool,
    told: Vec<String>,
}

impl Fares {
    /// Looks at him after `frame`'s step.
    pub(crate) fn look(&mut self, frame: i32, world: &rp::World) {
        let mut tell = |what: &str| self.told.push(format!("{what} at frame {frame}"));
        let (rocked, _) = world.rocked(0);
        if rocked > self.rocked {
            tell("rocked");
        }
        self.rocked = rocked;
        if world.skull_cracked(0) && !self.cracked {
            tell("his skull cracks");
            self.cracked = true;
        }
        if world.knocked_out(0) && !self.out {
            tell("knocked out");
            self.out = true;
        }
        let down = world.fighter_fallen(0);
        if down != self.down {
            tell(if down { "down" } else { "stands again" });
            self.down = down;
        }
    }

    /// Prints what he went through, if anything.
    pub(crate) fn report(&self) {
        if !self.told.is_empty() {
            println!("  how he fares: {}", self.told.join(", "));
        }
    }
}

/// Prints what the watchdogs flagged in a lone run and, for the first thing
/// each flagged, what moved it over the twenty frames before.
pub(crate) fn report_watchdogs(scenario: &Scenario, world: &rp::World, trips: &[Trip]) {
    if trips.is_empty() {
        println!("watchdogs: nothing flagged");
        return;
    }
    println!("watchdogs:");
    for line in watchdog_lines(world, trips) {
        println!("  {line}");
    }
    let mut seen = Vec::new();
    for trip in trips {
        if seen.contains(&trip.watchdog) || trip.watchdog.known_gap() {
            continue;
        }
        seen.push(trip.watchdog);
        let Some(target) = trip.why_target(world) else {
            continue;
        };
        println!("  why, for the first {}:", trip.watchdog.describe());
        explain(
            scenario,
            Why {
                target,
                from: (trip.first_frame - 20).max(0),
                to: trip.first_frame,
            },
        );
    }
}
