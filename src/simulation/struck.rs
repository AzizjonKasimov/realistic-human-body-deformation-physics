//! What a tool gives the lone boxer it strikes, beside what it loses by it. The
//! two are one push (Newton's third law), so they are the same. Tests only.

use super::soft::KG_PER_MASS;
use super::tools::tool_mass_kg;
use super::*;
use crate::scenarios::{FleshPlaces, Gesture, Play, Scenario, SCENARIO_WIDTH};

/// How long he stands before the blow comes, in steps: until he stands still,
/// as before every play (`scenarios/plays.rs`).
const STANDS: i32 = 100;

/// The phase of a step in which a tool pushes him.
const TOOL_PHASE: &str = "tool contact";

/// What came of a blow: pushes in newton-seconds, across the window.
#[derive(Clone, Debug, Default)]
struct Told {
    /// How fast the tool went as it touched him, in metres a second.
    speed: f64,
    /// What the hand gave the tool from then on, what the tool lost to him, and
    /// what he got, with nothing else to push him.
    hand: f64,
    lost: f64,
    got: f64,
    /// What the phases of a step gave him that should balance by themselves,
    /// those that gave him more than 1.
    astray: Vec<(&'static str, f64)>,
    torn: i32,
    broken: i32,
    down: bool,
}

/// A blow with `tool`, `down` body heights below his crown, from his front or
/// his back, the hand going all through him in `frames` steps.
fn blow(tool: &str, down: f64, front: bool, frames: i32) -> Scenario {
    let (from, to) = if front { (0.75, -0.25) } else { (-0.65, 0.35) };
    let play = format!(
        "{tool}:{from},{down}:wait={STANDS}:down:{to},{down}/{frames}:wait=6:up:{from},{down}/16:wait=80"
    );
    Scenario::custom(Play::Gesture(Gesture::parse(&play).expect("a gesture")))
}

/// Lifts him, and the tool over him, `up` pixels off the floor, where nothing
/// but the tool pushes him: he weighs nothing, and the air does not hold him.
fn lift(world: &mut World, up: f64) {
    for point in &mut world.points {
        point.position.y -= up;
        point.previous.y -= up;
    }
    for bone in &mut world.bones {
        for end in [
            &mut bone.a,
            &mut bone.b,
            &mut bone.previous_a,
            &mut bone.previous_b,
        ] {
            end.y -= up;
        }
    }
    world.raise_skeletons(up);
    world.tool.position.y -= up;
    if let Some(hand) = &mut world.tool.last_hand {
        hand.y -= up;
    }
    world.materials.gravity = 0.0;
    world.materials.linear_drag = 0.0;
    world.materials.bone_damping = 1.0;
}

/// Plays `scenario` on a lone boxer: what the tool and he give each other with
/// him in the air, and what it does to him where he stands.
fn strike(scenario: &Scenario) -> Told {
    let Play::Gesture(Gesture { tool, .. }) = scenario.play else {
        panic!("a gesture");
    };
    let mut world = create_lone_boxer(scenario.materials());
    let dt = world.materials.fixed_dt;
    let mut frame = crate::world_frame();
    for step in 0..STANDS {
        world.step(dt, &scenario.input(step, dt, frame), SCENARIO_WIDTH);
    }
    // (From his crown where he stands now: his AI may stand lower than he was built, and a blow at his head went over it.)
    let crown = world.points.iter().map(|point| point.position.y);
    frame.origin.y = crown.fold(f64::INFINITY, f64::min);
    let mut stands = world.clone();
    for step in STANDS..scenario.frames() {
        stands.step(dt, &scenario.input(step, dt, frame), SCENARIO_WIDTH);
    }

    let up = 3.0 * frame.height;
    lift(&mut world, up);
    let mut above = frame;
    above.origin.y -= up;
    let mass = tool_mass_kg(tool) / KG_PER_MASS;
    let metre = 1000.0 / world.mm_per_px();
    let momentum = |speed: f64| mass * KG_PER_MASS * speed / metre;
    let mut told = Told {
        torn: stands.stats.broken_skin,
        broken: stands.stats.fractured_bones,
        down: stands.fighter_fallen(0) || stands.knocked_out(0),
        ..Told::default()
    };
    let mut before = 0.0;
    world.weigh_pushes(true);
    for step in STANDS..scenario.frames() {
        let input = scenario.input(step, dt, above);
        if !input.down {
            break;
        }
        let was = world.tool.velocity.x;
        let momentum_before = world.momenta()[0].x;
        world.step(dt, &input, SCENARIO_WIDTH);
        let (swung, after) = (world.debug.striker_velocity.x, world.tool.velocity.x);
        if told.speed == 0.0 {
            if world.debug.tissue_contacts + world.debug.bone_contacts == 0 {
                continue;
            }
            told.speed = swung.abs() / metre;
            before = momentum_before;
        } else {
            told.hand += momentum(swung - was);
        }
        // With nothing of him near it, the hand alone moves it.
        let drawn = match &world.press {
            Some(press) => press.drawn.x * KG_PER_MASS / metre,
            None => momentum(after - swung),
        };
        told.hand += drawn;
        told.lost += momentum(swung - after) + drawn;
    }
    told.got = world.momenta()[0].x - before;
    told.astray = (world.take_pushes().phases.iter())
        .filter(|(name, _)| *name != TOOL_PHASE)
        .map(|(name, given)| (*name, given.first().map_or(0.0, |given| given.x)))
        .filter(|(_, given)| given.abs() > 1.0)
        .collect();
    told
}

/// He gets what a tool loses to him, wherever it strikes him, to within a
/// twentieth: weighed in the air, where nothing else pushes him. Before
/// 2026-12-25 he got 0.35 of what a sledgehammer lost, and 0.63 of what a bat
/// did.
#[test]
fn he_gets_what_a_tool_loses() {
    let blows = [
        ("hammer", 0.10, true),
        ("hammer", 0.24, false),
        ("hammer", 0.42, true),
        ("hammer", 0.60, false),
        ("bat", 0.10, false),
        ("bat", 0.24, true),
        ("bat", 0.60, true),
        ("fist", 0.10, true),
        ("fist", 0.24, false),
        ("fist", 0.42, true),
    ];
    let told = on_all_cores::all_in_order(blows.len(), |index| {
        let (tool, down, front) = blows[index];
        strike(&blow(tool, down, front, 14))
    });
    for ((tool, down, front), told) in blows.iter().zip(&told) {
        let blow = format!("the {tool} {down} down, from the front {front}");
        assert!(told.lost.abs() > 20.0, "{blow}, lost {:.1}", told.lost);
        let share = told.got / told.lost;
        println!("{blow}: lost {:.1} N s, he got {share:.3} of it; besides the tool gave him, in N s: {:.1?}", told.lost, told.astray);
        assert!(
            (share - 1.0).abs() < 0.05,
            "{blow}: he got {share:.2} of it"
        );
    }
}

/// The sledgehammer driven into his belly as hard as it goes leaves the skin
/// closed, or with a tiny tear or two, whether it breaks a rib or not. With a
/// broken rib held at its joint by its share of the cage's flesh, it spun round
/// the joint and burst his side open: 20 and 27 torn stretches of skin at two of
/// these three heights.
#[test]
fn the_hardest_swing_at_his_belly_leaves_it_closed() {
    let torn = on_all_cores::all_in_order(3, |index| {
        let swing = blow("hammer", 0.41 + 0.01 * index as f64, true, 8);
        let (world, _) = crate::scenarios::run(&swing, |_, _, _| {});
        world.stats.broken_skin
    });
    assert!(torn.iter().all(|&torn| torn <= 3), "skin torn: {torn:?}");
}

/// A firm blow of the sledgehammer on his guard breaks a forearm, and leaves
/// the joints at its ends whole. Held there by its light bone alone, while the
/// hammer pushed it with all its flesh, the broken forearm's upper piece went
/// 3 cm off its elbow, which tore in 45 of 45 runs.
#[test]
fn a_forearm_broken_in_the_guard_keeps_its_joints() {
    let mut plays = crate::scenarios::scenarios().into_iter();
    let play = plays.find(|play| play.name == "boxer_hammer_on_the_guard");
    let (world, _) = crate::scenarios::run(&play.expect("the play"), |_, _, _| {});
    assert!(world.stats.fractured_bones > 0);
    assert_eq!(world.stats.broken_bone_joints, 0);
    assert_eq!(world.stats.bone_joint_subluxations, 0);
}

/// Flesh counts as thrown by how fast it goes past the bones it hangs on: not
/// that of a body that goes with its bones, however fast, as the skin of a hand
/// he throws out to catch himself, and all of it where a point leaves its
/// place.
#[test]
fn flesh_is_thrown_past_its_bones() {
    let mut world = create_lone_boxer(Materials::default());
    let dt = world.materials.fixed_dt;
    let before = FleshPlaces::of(&world);
    let fastest = |world: &World| {
        (0..world.points.len())
            .map(|point| before.thrown(world, point) * dt)
            .fold(0.0, f64::max)
    };
    world.move_across(100.0);
    assert!(fastest(&world) < 1.0e-6, "{}", fastest(&world));
    world.move_across(-100.0);
    world.points[0].position.y -= 100.0;
    assert!((fastest(&world) - 100.0).abs() < 1.0e-6);
    assert!((before.thrown(&world, 0) * dt - 100.0).abs() < 1.0e-6);
}

/// The places struck, from the crown down in body heights.
const PLACES: [(&str, f64); 6] = [
    ("head", 0.10),
    ("chest", 0.24),
    ("belly", 0.42),
    ("thigh", 0.60),
    ("shin", 0.82),
    ("foot", 0.93),
];

/// Prints what each tool gives him wherever it strikes him, beside what it
/// loses: `cargo test --release --lib print_struck -- --ignored --nocapture`.
#[test]
#[ignore = "a read-out"]
fn print_struck() {
    let mut blows = Vec::new();
    for tool in ["hammer", "bat", "fist"] {
        for (place, down) in PLACES {
            for front in [true, false] {
                for frames in [14, 8] {
                    blows.push((tool, place, down, front, frames));
                }
            }
        }
    }
    println!(
        "{:<26} {:>6} {:>9} {:>9} {:>9} {:>7}   where he stands:",
        "newton-seconds", "m/s", "hand gave", "tool lost", "he got", "times"
    );
    let told = on_all_cores::all_in_order(blows.len(), |index| {
        let (tool, _, down, front, frames) = blows[index];
        strike(&blow(tool, down, front, frames))
    });
    let mut sums: std::collections::BTreeMap<&str, (f64, f64, i32, i32)> = Default::default();
    for (&(tool, place, _, front, frames), told) in blows.iter().zip(&told) {
        let side = if front { "front" } else { "back" };
        println!(
            "{:<26} {:>6.1} {:>9.1} {:>9.1} {:>9.1} {:>7.2}   {:>3} skin torn, {} broken{} {}",
            format!("{tool} {place} {side} /{frames}"),
            told.speed,
            told.hand,
            told.lost,
            told.got,
            told.got / told.lost,
            told.torn,
            told.broken,
            if told.down { ", down" } else { "" },
            (told.astray.iter())
                .map(|(name, given)| format!("[{name} {given:+.1}]"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let sum = sums.entry(tool).or_default();
        *sum = (
            sum.0 + told.lost.abs(),
            sum.1 + told.got * told.lost.signum(),
            sum.2 + i32::from(told.down),
            sum.3 + i32::from(told.torn > 0),
        );
    }
    for (tool, (lost, got, down, torn)) in sums {
        println!(
            "{tool}: he got {:.2} times what it lost; down {down} of 24, skin torn in {torn}",
            got / lost
        );
    }
}

/// Prints one blow step by step where he stands, `RP_BLOW` as
/// `hammer,0.60,front,14`: how fast the tool and each part of him go, and what
/// the floor gives him.
#[test]
#[ignore = "a read-out"]
fn print_struck_steps() {
    let told = std::env::var("RP_BLOW").unwrap_or("hammer,0.60,front,14".into());
    let parts: Vec<&str> = told.split(',').collect();
    let scenario = blow(
        parts[0],
        parts[1].parse().expect("a height"),
        parts[2] == "front",
        parts[3].parse().expect("steps"),
    );
    let mut world = create_lone_boxer(scenario.materials());
    let dt = world.materials.fixed_dt;
    let metre = 1000.0 / world.mm_per_px();
    let frame = crate::world_frame();
    let named: Vec<(usize, String)> = (0..world.bones.len())
        .filter(|&index| {
            let bone = &world.bones[index];
            matches!(
                bone.part,
                BonePart::Skull
                    | BonePart::Pelvis
                    | BonePart::Thigh
                    | BonePart::Shin
                    | BonePart::Foot
                    | BonePart::Forearm
            )
        })
        .map(|index| (index, format!("{} {index}", world.bones[index].part.name())))
        .collect();
    println!("speeds in m/s, pushes in newton-seconds");
    print!("step   tool  given  floor   moves");
    named.iter().for_each(|(_, name)| print!("{name:>12}"));
    println!();
    for step in 0..STANDS + 40 {
        let input = scenario.input(step, dt, frame);
        if step == STANDS {
            world.weigh_pushes(true);
        }
        let was = world.momenta()[0].x;
        world.step(dt, &input, SCENARIO_WIDTH);
        if step < STANDS {
            continue;
        }
        let pushes = world.take_pushes();
        let given = pushes.of(0, &["tool contact"]).x;
        let on_his_feet: f64 = pushes.holds.iter().map(|push| push.x).sum();
        let floor = pushes.of(0, &["world bounds"]).x + on_his_feet;
        let now = world.momenta()[0].x;
        print!(
            "{step:>4} {:>6.1} {given:>6.1} {floor:>6.1} {:>7.1}",
            world.tool.velocity.x / metre,
            now - was
        );
        for (index, _) in &named {
            let bone = &world.bones[*index];
            let travel = subtract(
                midpoint(bone.a, bone.b),
                midpoint(bone.previous_a, bone.previous_b),
            );
            print!("{:>12.2}", travel.x / dt / metre);
        }
        println!();
    }
}
