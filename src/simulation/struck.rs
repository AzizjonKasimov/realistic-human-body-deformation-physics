//! What a tool gives the lone boxer it strikes, beside what it loses by it. The
//! two are one push (Newton's third law), so they are the same. Tests only.

use super::soft::KG_PER_MASS;
use super::tools::tool_mass_kg;
use super::*;
use crate::scenarios::{Gesture, Play, Scenario, SCENARIO_WIDTH};

/// How long he stands before the blow comes, in steps.
const STANDS: i32 = 60;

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
    let frame = crate::world_frame();
    for step in 0..STANDS {
        world.step(dt, &scenario.input(step, dt, frame), SCENARIO_WIDTH);
    }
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
        let drawn = world.press.as_ref().map_or(0.0, |press| press.drawn.x) * KG_PER_MASS / metre;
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
        let floor = pushes
            .of(0, &["foot hold", "world bounds", "bones on the ground"])
            .x;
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
