//! Tests that judge many falls at once. A fall is chaotic: any change to a
//! fighter's body, however small, sends each fall another way. So a test that
//! follows one fall fails by chance after such a change, with nothing wrong,
//! and may pass by chance with something wrong. The tests listed in [`TESTS`]
//! followed one, two and three falls until 2026-12-23: on each of 13 bodies
//! built slightly another way, all sound, at least one of them failed.
//!
//! Now each plays many falls and judges them together: what held in every fall
//! of every sound body is asked of each fall, and the rest on average. The
//! limits were set from two measurements, as FASER sets those of tests of
//! random programs ("Balancing Effectiveness and Flakiness of Non-Deterministic
//! Machine Learning Tests", ICSE 2023): how far each number wanders on sound
//! bodies ([`BODIES`]), and what it reads with the fault the test is for put
//! back. `print_judged_falls` measures both again. Tests only.

use super::ai_fighters::{built_in_body, trained_ai};
use super::*;

/// Settings laid over the body the game's fighters have, as `NAME=VALUE`
/// pairs.
pub(super) type Changed = [(String, String)];

/// What a test over many falls found.
#[derive(Default)]
pub(super) struct Judged {
    /// What came of each fall, a line each.
    falls: Vec<String>,
    /// The numbers it judges the falls by, a line each.
    numbers: Vec<String>,
    /// What it asks of them that does not hold.
    broken: Vec<String>,
}

impl Judged {
    /// Notes what came of a fall.
    pub(super) fn fall(&mut self, came: String) {
        self.falls.push(came);
    }

    /// Notes a number the falls are judged by, as it `reads`, and asks that
    /// it `holds`.
    pub(super) fn number(&mut self, holds: bool, reads: String) {
        self.ask(holds, || reads.clone());
        self.numbers.push(reads);
    }

    /// Asks that `holds`; `else_` says what does not.
    pub(super) fn ask(&mut self, holds: bool, else_: impl FnOnce() -> String) {
        if !holds {
            self.broken.push(else_());
        }
    }

    /// Fails the test unless all it asked holds, telling each fall.
    pub(super) fn settle(self) {
        for line in self.falls.iter().chain(&self.numbers) {
            println!("{line}");
        }
        assert!(self.broken.is_empty(), "{}", self.broken.join("\n"));
    }
}

/// The game's two fighters, `spacing` body heights apart, on the body they
/// have in the game with `changed` laid over it.
pub(super) fn fighters_on(changed: &Changed, spacing: f64) -> World {
    let mut settings = built_in_body();
    settings.extend_from_slice(changed);
    let materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    let mut world = create_side_fighters_with(materials, spacing, &settings);
    world.hand_fighters_to(trained_ai());
    world
}

/// `world` with the scenarios' width of floor more on each side of it, and how wide the
/// world is then. The sides of the scenarios' own are a metre and a half behind two
/// fighters as they begin, and as often as not hold up one that is shoved back.
pub(super) fn with_room(mut world: World) -> (World, f64) {
    world.move_across(crate::scenarios::SCENARIO_WIDTH);
    (world, 3.0 * crate::scenarios::SCENARIO_WIDTH)
}

/// A test that judges many falls, on the game's body with settings laid over.
type Test = fn(&Changed) -> Judged;

/// Each such test, by the name of its `#[test]`.
const TESTS: [(&str, Test); 6] = [
    (
        "a_fighter_knocked_out_lies_limp_then_gets_up",
        super::knockout::tests::judge_knockouts_by_a_jab,
    ),
    (
        "a_fighter_knocked_out_onto_a_hand_or_a_foot_keeps_its_joint_near_its_range",
        super::falls_onto_ends::judge_falls_onto_ends,
    ),
    (
        "a_fighter_shoved_over_gets_up",
        super::rise::tests::judge_shoved_over,
    ),
    (
        "a_fighter_lying_on_its_arm_keeps_its_shoulder",
        super::self_harm::judge_lying_on_an_arm,
    ),
    (
        "a_fist_stays_on_the_head_it_lands_on",
        super::ai_fighters::tests::through::judge_fists_on_heads,
    ),
    (
        "a_hit_turns_the_head_as_its_blow_alone_does",
        super::landed_fists::tests::judge_hits_by_their_blows,
    ),
];

/// The game's body, and bodies built slightly another way: as sound, with
/// every fall of theirs going otherwise. They differ in their flesh and in how strong
/// their ankles are: how a fighter's bones weigh and turn, and what his feet grip with,
/// is in his skeleton's file (`one_skeleton.rs`), whatever the settings say.
pub(super) const BODIES: [&str; 13] = [
    "",
    "neck_flesh_give=0.2",
    "back_flesh_give=0.5",
    "skin_shear_modulus=220000",
    "muscle_posture_hertz=1.8",
    "fat_shear_modulus=9000",
    "muscle_fiber_shear_modulus=4800",
    "bone_tie_hertz=33",
    "linear_drag=0.45",
    "skin_thickness=0.0022",
    "subcutaneous_fat_thickness=0.009",
    // Every point of its flesh somewhere else.
    "fighter_point_spacing=11.2",
    "ankle_push_strength=120,ankle_lift_strength=120",
];

/// Plays the tests that judge many falls ([`TESTS`]) on the game's body and
/// on bodies built slightly another way ([`BODIES`]), and prints what each
/// judges and whether what it asks holds (`cargo test --release --lib
/// print_judged_falls -- --ignored --nocapture`). For setting a limit, and for
/// telling, when such a test fails after a change to the body, whether the
/// falls got worse or only went another way: a number past its limit on one
/// body of the fourteen is chance, and on most of them a fault.
///
/// `RP_ONLY=NAME` plays the tests whose names hold NAME, `RP_SET=NAME=VALUE`
/// lays settings over every body (a fault put back, or the change being
/// made), `RP_PART=K/N` plays every Nth body from the Kth, to share them out
/// among GitHub's computers (`tools\cloud_readout.ps1`), and `RP_TELL=1`
/// prints each fall.
#[test]
#[ignore = "plays the tests that judge many falls on many bodies; run with --ignored --nocapture"]
fn print_judged_falls() {
    let said = |name: &str| std::env::var(name).ok();
    let laid = said("RP_SET").map_or(Vec::new(), |set| {
        crate::parse_settings(&[set]).expect("RP_SET takes NAME=VALUE")
    });
    let (part, parts) = said("RP_PART").map_or((1, 1), |part| {
        let (part, parts) = part.split_once('/').expect("RP_PART takes K/N");
        let number = |text: &str| text.parse::<usize>().expect("RP_PART takes K/N");
        (number(part), number(parts))
    });
    let only = said("RP_ONLY").unwrap_or_default();
    let tell = said("RP_TELL").is_some();
    for (name, judge) in TESTS.iter().filter(|(name, _)| name.contains(&only)) {
        println!("{name}:");
        for body in BODIES.into_iter().skip(part - 1).step_by(parts) {
            let mut changed =
                crate::parse_settings(&[body.to_string()]).expect("a body's settings");
            changed.extend_from_slice(&laid);
            let judged = judge(&changed);
            let holds = if judged.broken.is_empty() {
                "holds"
            } else {
                "FAILS"
            };
            let body = if body.is_empty() { "the game's" } else { body };
            println!("  {holds} on {body}: {}", judged.numbers.join("; "));
            let told = judged.falls.iter().filter(|_| tell);
            for line in judged.broken.iter().chain(told) {
                println!("      {line}");
            }
        }
    }
}

/// Each of [`BODIES`] falls another way than the game's: one whose setting nothing reads
/// any more is the game's again, and tells nothing of how far a number wanders. Four of
/// the thirteen were, from when the fighters' joints were read from their skeleton's file
/// (engine v0.35) until v0.42.
#[test]
fn every_body_built_another_way_falls_another_way() {
    let fallen = super::on_all_cores::all_in_order(BODIES.len(), |index| {
        let changed = crate::parse_settings(&[BODIES[index].to_string()]).expect("its settings");
        let mut world = fighters_on(&changed, 1.0);
        let dt = world.materials.fixed_dt;
        for step in 0..40 {
            if step == 10 {
                world.drop_fighter(0, 1.0, -40.0);
            }
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        crate::inspect::digest(&world)
    });
    for (body, digest) in BODIES.iter().zip(&fallen).skip(1) {
        assert_ne!(*digest, fallen[0], "{body} falls as the game's body does");
    }
}
