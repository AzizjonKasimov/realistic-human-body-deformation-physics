//! The inspection tools only watch: keeping a journal or tracing points and
//! bones must not change what the simulation does, and the journal must tell
//! what a blow did.

use realistic_physics as rp;
use rp::scenarios::{run_on, Play, Scenario, Strike, SCENARIO_WIDTH};

/// A hard bat swing into the forearms he holds up, as
/// `boxer_bat_hard_on_the_guard` swings it, cut short.
fn hard_bat_on_the_forearm() -> Scenario {
    let strike = Strike::parse("bat:0.900,0.220:0.000,0.220:power=2.1:frames=6:windup=6:settle=20")
        .expect("a valid swing");
    Scenario::custom(Play::Swing(strike, None))
}

fn play(scenario: &Scenario, watch: impl FnOnce(&mut rp::World)) -> rp::World {
    let mut world = rp::create_lone_boxer(scenario.materials());
    watch(&mut world);
    run_on(world, scenario, |_, _, _| {}).0
}

/// Every point and bone where it is, bit for bit.
fn places(world: &rp::World) -> Vec<u64> {
    let points = world
        .points()
        .iter()
        .flat_map(|point| [point.position.x, point.position.y]);
    let bones = world
        .bones()
        .iter()
        .flat_map(|bone| [bone.a.x, bone.a.y, bone.b.x, bone.b.y]);
    points.chain(bones).map(f64::to_bits).collect()
}

#[test]
fn keeping_a_journal_or_a_trace_changes_nothing() {
    let scenario = hard_bat_on_the_forearm();
    let plain = places(&play(&scenario, |_| {}));
    let journaled = play(&scenario, rp::World::keep_journal);
    assert!(
        journaled
            .journal()
            .is_some_and(|journal| !journal.events.is_empty()),
        "the blow should leave something in the journal"
    );
    assert!(
        places(&journaled) == plain,
        "keeping a journal moved the body"
    );
    let traced = play(&scenario, |world| {
        world.trace(&[rp::Traced::Point(100), rp::Traced::Bone(5)]);
    });
    assert!(places(&traced) == plain, "tracing moved the body");
}

/// The why splits a motion into each phase's share: they and the motion the
/// thing already had must add up to how far it went, here a point of skin
/// the hard bat throws.
#[test]
fn the_shares_of_a_motion_add_up_to_it() {
    let scenario = hard_bat_on_the_forearm();
    let mut world = rp::create_lone_boxer(scenario.materials());
    // The skin at the front of the forearms, where the bat lands.
    let struck = (0..world.points().len())
        .filter(|&point| world.points()[point].layer == rp::TissueLayer::Skin)
        .max_by(|&p, &q| {
            let across = |point: usize| {
                let at = world.points()[point].position;
                at.x - (at.y - rp::world_frame().point(0.0, 0.25).y).abs()
            };
            across(p).total_cmp(&across(q))
        })
        .expect("he has skin");
    let target = rp::inspect::BlameTarget::Point(struck);
    world.trace(&target.traced(&world));
    let start = world.points()[struck].position;
    let dt = world.materials().fixed_dt;
    let body = rp::world_frame();
    let mut steps = Vec::new();
    for frame in 0..scenario.frames() {
        world.step(dt, &scenario.input(frame, dt, body), SCENARIO_WIDTH);
        steps.push((frame, world.traced_stages().to_vec()));
    }
    let end = world.points()[struck].position;
    let total = rp::inspect::blame(&steps, 0, dt).total();
    let (moved_x, moved_y) = (end.x - start.x, end.y - start.y);
    assert!(
        moved_x.hypot(moved_y) > 5.0,
        "the blow should move the point"
    );
    assert!(
        (total.x - moved_x).abs() < 0.5 && (total.y - moved_y).abs() < 0.5,
        "shares add to ({:.2}, {:.2}), but it moved ({moved_x:.2}, {moved_y:.2})",
        total.x,
        total.y
    );
}

/// A body nothing touches does nothing the watchdogs flag.
#[test]
fn a_body_at_rest_trips_no_watchdog() {
    let mut world = rp::create_lone_boxer(rp::Materials::default());
    let mut watchdogs = rp::inspect::Watchdogs::new(&world);
    let dt = world.materials().fixed_dt;
    for frame in 0..150 {
        world.step(dt, &rp::InputState::default(), SCENARIO_WIDTH);
        watchdogs.check(frame, &world);
    }
    assert!(watchdogs.trips().is_empty(), "{:?}", watchdogs.trips());
}

#[test]
fn the_journal_says_what_broke_the_forearm() {
    let world = play(&hard_bat_on_the_forearm(), rp::World::keep_journal);
    let journal = world.journal().expect("a journal");
    let breaks: Vec<&rp::Event> = journal
        .events
        .iter()
        .filter(|event| {
            matches!(
                event.kind,
                rp::EventKind::BoneBroken | rp::EventKind::BoneBrokenOpen
            )
        })
        .collect();
    let forearm = breaks.iter().find(|event| match event.subject {
        rp::Subject::Bone(index) => world.bones()[index].part == rp::BonePart::Forearm,
        _ => false,
    });
    let forearm = forearm.expect("the hard bat should break the forearm");
    assert_eq!(forearm.by, rp::Actor::Tool, "the bat broke it");
    assert!(forearm.value >= forearm.limit, "{forearm:?}");
    assert_eq!(
        journal.steps.len(),
        hard_bat_on_the_forearm().frames() as usize
    );
    assert!(
        journal
            .events
            .iter()
            .any(|event| event.kind == rp::EventKind::LimbWentLimp),
        "a broken forearm hangs limp"
    );
}
