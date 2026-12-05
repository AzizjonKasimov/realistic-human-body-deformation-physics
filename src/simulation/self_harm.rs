//! Whether a side-view fighter's body can hurt itself: the movement AI's
//! fighters (`Materials::fighters_by_ai`), each moved by random aims at full
//! strength in place of an AI, alone and in pairs near enough to push each
//! other, falls and the hand-written get-up included, with every injury the
//! rules decide counted (`print_self_harm`). A real person cannot break a
//! joint open by their own moves on a flat floor, so a body the AI moves
//! should come out of this whole, whatever the AI does: the user's
//! direction of 2026-12-05 to make the body withstand its own muscles and
//! weight rather than teach the AI to be careful (`AGENTS.md`, Simulation
//! Rules). Tests only.

use std::collections::BTreeMap;

use super::journal::{EventKind, Subject};
use super::side_fights::JOINT_FOLDS_DEG;
use super::training::ACTION_SIZE;
use super::*;
use crate::inspect::{bare_bones, bent_joints, bone_name, joint_name, shown, Shown};
use crate::simulation::on_all_cores::{in_order, say};

/// Steps the fighters stand in their stances before the random aims begin,
/// their hips held, as the game's do before the AI takes them.
const SETTLE_STEPS: usize = 60;

/// The most actions one random aim is held for: from a thirtieth of a
/// second, a joint flung from end to end, to half a second, long enough
/// for a limb to get to where it is aimed.
const LONGEST_HOLD: u64 = 15;

/// How the fighters stand as a try starts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Company {
    /// One fighter in the middle of the world, two metres from its sides.
    Alone,
    /// Two fighters this many body heights apart, hip to hip: 0.55, the
    /// nearest the pairs' practice starts at (about 0.96 m), where their
    /// flailing limbs reach each other.
    Pair(f64),
}

/// What the tries of one company came to.
#[derive(Default)]
struct Tally {
    tries: u32,
    /// Fighter-seconds in each [`Phase`]: on its feet, moved by the random
    /// aims; lying down; and getting up on its legs, moved by the
    /// hand-written moves.
    seconds: [f64; 3],
    falls: u32,
    /// Each injury by its kind and what it happened to, without its
    /// fighter ("lead ankle"): how often in each phase.
    injuries: BTreeMap<(String, String), [u32; 3]>,
    /// Fighter-steps any bone showed through whole skin, and in a wound,
    /// and each bone that did so through whole skin, by its steps.
    bare_whole: u32,
    bare_wound: u32,
    bare_bones: BTreeMap<String, u32>,
    /// Each joint's farthest past its range not by its own muscles, in
    /// degrees, and the steps it stood [`JOINT_FOLDS_DEG`] or more past it,
    /// in each phase.
    folds: BTreeMap<String, [(f64, u32); 3]>,
}

/// What moves a fighter on a step: the random aims while it is on its feet,
/// the hand-written moves while it lies down and while it gets up on its
/// legs (`World::legs_carry`).
fn phase(world: &World, body: usize) -> usize {
    if !world.fighter_fallen(body) {
        0
    } else if world.legs_carry(body) == Some(true) {
        2
    } else {
        1
    }
}

/// The phases' names, for the report.
const PHASES: [&str; 3] = ["up", "lying", "getting up"];

impl Tally {
    fn add(&mut self, other: Tally) {
        self.tries += other.tries;
        for (into, seconds) in self.seconds.iter_mut().zip(other.seconds) {
            *into += seconds;
        }
        self.falls += other.falls;
        for (key, counts) in other.injuries {
            let entry = self.injuries.entry(key).or_default();
            for (into, count) in entry.iter_mut().zip(counts) {
                *into += count;
            }
        }
        self.bare_whole += other.bare_whole;
        self.bare_wound += other.bare_wound;
        for (bone, steps) in other.bare_bones {
            *self.bare_bones.entry(bone).or_default() += steps;
        }
        for (joint, folds) in other.folds {
            let entry = self.folds.entry(joint).or_default();
            for (into, (most, steps)) in entry.iter_mut().zip(folds) {
                into.0 = into.0.max(most);
                into.1 += steps;
            }
        }
    }

    /// The injuries a body that cannot hurt itself must never get: joints
    /// slipped or torn and bones broken, its fighter up or down.
    fn self_inflicted(&self) -> u32 {
        self.injuries
            .iter()
            .filter(|((kind, _), _)| SERIOUS.contains(&kind.as_str()))
            .map(|(_, counts)| counts.iter().sum::<u32>())
            .sum()
    }
}

/// The injuries counted against the body, by the journal's names for them.
const SERIOUS: [&str; 6] = [
    "JointSlipped",
    "JointTorn",
    "BoneBroken",
    "BoneBrokenOpen",
    "SkinPiercedByBone",
    "LimbWentLimp",
];

/// The injuries listed, the serious ones and the tears and bruises of
/// flesh, which falls and the other fighter's limbs may give a real body.
fn listed(kind: EventKind) -> bool {
    use EventKind::*;
    matches!(
        kind,
        JointSlipped
            | JointTorn
            | BoneBroken
            | BoneBrokenOpen
            | SkinPiercedByBone
            | FleshTornByBone
            | LimbWentLimp
            | MuscleOffBone
            | SkinTorn
            | MuscleTorn
    )
}

/// A name without its fighter's: "lead ankle", not "the left fighter's lead
/// ankle".
fn without_fighter(name: String) -> String {
    let name = name
        .replace("the left fighter's ", "")
        .replace("the right fighter's ", "");
    name.strip_prefix("the ")
        .map_or(name.clone(), str::to_string)
}

/// Random aims for one fighter: each of its joints' numbers at an end of
/// the AI's range (-1 or 1) half the time and anywhere between otherwise,
/// held for 1 to [`LONGEST_HOLD`] actions.
struct Aims {
    random: u64,
    action: [f32; ACTION_SIZE],
    left: u64,
}

impl Aims {
    fn new(seed: u64) -> Aims {
        let mut random = 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if random == 0 {
            random = 1;
        }
        Aims {
            random,
            action: [0.0; ACTION_SIZE],
            left: 0,
        }
    }

    fn next_random(&mut self) -> u64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        self.random
    }

    /// The action for the fighter's next action.
    fn next(&mut self) -> [f32; ACTION_SIZE] {
        if self.left == 0 {
            for place in 0..ACTION_SIZE {
                let draw = self.next_random();
                self.action[place] = match draw % 4 {
                    0 => -1.0,
                    1 => 1.0,
                    _ => ((draw >> 8) % 20_001) as f32 / 10_000.0 - 1.0,
                };
            }
            self.left = 1 + self.next_random() % LONGEST_HOLD;
        }
        self.left -= 1;
        self.action
    }
}

/// The world a try starts from: the AI's fighters as the game builds them
/// (`training::as_the_ais_learned`), then `settings`, which may change any
/// of that, settled in their stances and handed to training, whose actions
/// the random aims choose.
fn start(company: Company, settings: &[(String, String)]) -> World {
    let mut materials = super::training::as_the_ais_learned(Materials {
        fighters_by_ai: true,
        reuse_soft_work: true,
        ..Materials::default()
    });
    crate::apply_settings(&mut materials, settings).expect("RP_SET's settings");
    // Built as `create_side_fighters_at` builds them, but from these
    // settings as they stand: it would lay the AI's own over them again.
    let fighter = create_side_fighter_in(crate::world_frame(), materials);
    let mut world = match company {
        Company::Alone => fighter,
        Company::Pair(spacing) => side_fighters_from(&fighter, spacing),
    };
    world.hand_fighters_to_the_ais();
    let dt = world.materials.fixed_dt;
    let trace = std::env::var("RP_TRACE").is_ok();
    for step in 0..SETTLE_STEPS {
        if trace && step % 10 == 0 {
            let rig = world.bodies[0].fighter.as_ref().expect("a fighter");
            println!(
                "  settling step {step}: hips at {:.1}, fallen {}, joints past 5 degrees: {:?}",
                world.bones[rig.pelvis].b.y,
                world.fighter_fallen(0),
                bent_joints(&world)
                    .iter()
                    .filter(|bent| bent.past.abs().to_degrees() >= 5.0)
                    .map(|bent| format!(
                        "{} {:+.0}",
                        joint_name(&world, bent.joint),
                        bent.past.to_degrees()
                    ))
                    .collect::<Vec<_>>()
            );
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
    }
    world.hand_the_ais_to_training(None, true, None);
    world
}

/// The fighter a place in the world belongs to: the one whose hips are
/// nearest it across the screen.
fn nearest_fighter(world: &World, fighters: usize, x: f64) -> usize {
    (0..fighters)
        .min_by(|&a, &b| {
            let hips = |body: usize| {
                world.bodies[body]
                    .fighter
                    .as_ref()
                    .map_or(f64::INFINITY, |rig| (world.bones[rig.pelvis].b.x - x).abs())
            };
            hips(a).total_cmp(&hips(b))
        })
        .unwrap_or(0)
}

/// One try: `seconds` of the fighters moved by random aims from seed
/// `seed`, and what came of it (with `tell`, each injury as it came).
fn try_once(
    company: Company,
    settings: &[(String, String)],
    seed: u64,
    seconds: f64,
    tell: bool,
) -> (String, Tally) {
    let mut told = String::new();
    let mut world = start(company, settings);
    let fighters = match company {
        Company::Alone => 1,
        Company::Pair(_) => 2,
    };
    let mut aims: Vec<Aims> = (0..fighters)
        .map(|body| Aims::new(seed * 2 + body as u64 + 1))
        .collect();
    let size = if super::follow::has_toes(&world, 0) {
        ACTION_SIZE
    } else {
        super::training::POSE_JOINTS
    };
    let dt = world.materials.fixed_dt;
    let steps = (seconds / dt) as usize;
    let mut tally = Tally {
        tries: 1,
        ..Tally::default()
    };
    let mut was_down = vec![false; fighters];
    let mut phase_on: Vec<Vec<usize>> = Vec::with_capacity(steps + 1);
    world.keep_journal();
    let mut noted = 0;
    // A bone out in a wound stays the wound's for as long as it shows.
    let mut wounded: Vec<bool> = Vec::new();
    let trace: usize = std::env::var("RP_TRACE")
        .ok()
        .and_then(|steps| steps.parse().ok())
        .unwrap_or(0);
    for step in 0..steps {
        world.practise_ais();
        for (body, aim) in aims.iter_mut().enumerate() {
            if world.ai_due(body).is_some() {
                let action = aim.next();
                world.act_for_ai(body, &action[..size]);
            }
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        for body in 0..fighters {
            world.take_judged(body);
        }
        let phases: Vec<usize> = (0..fighters).map(|body| phase(&world, body)).collect();
        for body in 0..fighters {
            let down = phases[body] > 0;
            tally.seconds[phases[body]] += dt;
            if down && !was_down[body] {
                tally.falls += 1;
            }
            was_down[body] = down;
        }
        phase_on.push(phases.clone());
        // The injuries the rules decided on this step.
        let events: Vec<_> = world
            .journal()
            .map_or(&[][..], |journal| &journal.events[noted..])
            .to_vec();
        noted += events.len();
        for event in events.into_iter().filter(|event| listed(event.kind)) {
            let (what, body) = match event.subject {
                Subject::Joint(joint) => (
                    without_fighter(joint_name(&world, joint)),
                    world.bones[world.bone_joints[joint].a].body as usize,
                ),
                Subject::Bone(bone) => (
                    without_fighter(bone_name(&world, bone)),
                    world.bones[bone].body as usize,
                ),
                _ => (
                    "fibres".to_string(),
                    nearest_fighter(&world, fighters, event.at.x),
                ),
            };
            let kind = format!("{:?}", event.kind);
            let was = phase_on
                .get(event.step as usize)
                .and_then(|phases| phases.get(body))
                .copied()
                .unwrap_or(0);
            if tell && SERIOUS.contains(&kind.as_str()) {
                say!(
                    told,
                    "  seed {seed}, {:.2} s: {kind} {what}, fighter {body} {}",
                    step as f64 * dt,
                    PHASES[was]
                );
            }
            tally.injuries.entry((kind, what)).or_default()[was] += 1;
        }
        // Bone through the skin, as the random fights count it.
        wounded.resize(world.bones.len(), false);
        let mut showing = vec![false; world.bones.len()];
        let mut whole = vec![false; fighters];
        let mut in_wound = vec![false; fighters];
        for bare in bare_bones(&world) {
            let body = world.bones[bare.bone].body as usize;
            if body >= fighters {
                continue;
            }
            let kind = shown(&world, &bare);
            if kind.is_some() {
                showing[bare.bone] = true;
            }
            if kind == Some(Shown::InWound) {
                wounded[bare.bone] = true;
            }
            match kind {
                Some(Shown::InWound) => in_wound[body] = true,
                Some(Shown::Whole) if wounded[bare.bone] => in_wound[body] = true,
                Some(Shown::Whole) => {
                    whole[body] = true;
                    *tally
                        .bare_bones
                        .entry(without_fighter(bone_name(&world, bare.bone)))
                        .or_default() += 1;
                }
                _ => {}
            }
        }
        for (wound, shows) in wounded.iter_mut().zip(showing) {
            *wound &= shows;
        }
        tally.bare_whole += whole.iter().filter(|&&shown| shown).count() as u32;
        tally.bare_wound += in_wound
            .iter()
            .zip(&whole)
            .filter(|&(&wound, &whole)| wound && !whole)
            .count() as u32;
        // `RP_TRACE=STEPS` prints each of the first STEPS steps: each
        // fighter's phase and the joints standing 5 degrees or more past
        // their ranges.
        if trace > step {
            let mut line = format!("  seed {seed} step {step}: phases {phases:?}");
            for bent in bent_joints(&world) {
                if bent.past.abs().to_degrees() >= 5.0 {
                    line += &format!(
                        ", {} {:+.0}{}",
                        joint_name(&world, bent.joint),
                        bent.past.to_degrees(),
                        if bent.driven { " driven" } else { "" }
                    );
                }
            }
            say!(told, "{line}");
        }
        // Joints folded past their ranges by a load, not by their muscles.
        for bent in bent_joints(&world) {
            if bent.driven {
                continue;
            }
            let body = world.bones[world.bone_joints[bent.joint].a].body as usize;
            if body >= fighters {
                continue;
            }
            let degrees = bent.past.abs().to_degrees();
            let entry = &mut tally
                .folds
                .entry(without_fighter(joint_name(&world, bent.joint)))
                .or_default()[phases[body]];
            entry.0 = entry.0.max(degrees);
            entry.1 += u32::from(degrees >= JOINT_FOLDS_DEG);
        }
    }
    (told, tally)
}

/// Prints whether the AI's fighters can hurt themselves (`cargo test
/// --release --lib print_self_harm -- --ignored --nocapture`): fighters
/// built as the game builds the AI's, each moved by random aims at full
/// strength (`Aims`), alone and in pairs 0.55 body heights apart, falling
/// and got up by the hand-written moves as the game does; then, for each,
/// the falls, every injury the rules decided by what it happened to (while
/// its fighter was up, and down), the steps a bone showed through whole
/// skin, and how far each joint was folded past its range by a load. A body
/// that cannot hurt itself gets no joint slipped or torn and no bone broken.
/// `RP_TRIES` (default 32 a company), `RP_SECONDS` (default 10 a try),
/// `RP_FIRST` (the first seed, default 1), `RP_ONLY=alone|pair`, `RP_SET`
/// (settings, as the other tools take them), `RP_TELL=1` to print each
/// serious injury as it came, and `RP_TRACE=STEPS` to print the settling
/// and each of the first STEPS steps of every try: each fighter's phase and
/// the joints standing 5 degrees or more past their ranges.
#[test]
#[ignore]
fn print_self_harm() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let tries = number("RP_TRIES").map_or(32, |tries| tries as u64);
    let seconds = number("RP_SECONDS").unwrap_or(10.0);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let tell = std::env::var("RP_TELL").is_ok();
    let only = std::env::var("RP_ONLY").ok();
    let settings: Vec<(String, String)> = std::env::var("RP_SET")
        .ok()
        .map(|items| crate::parse_settings(&[items]).expect("RP_SET takes name=value"))
        .unwrap_or_default();
    let companies = [("alone", Company::Alone), ("pair", Company::Pair(0.55))];
    for (name, company) in companies {
        if only.as_deref().is_some_and(|only| only != name) {
            continue;
        }
        let mut total = Tally::default();
        in_order(
            tries as usize,
            |index| try_once(company, &settings, first + index as u64, seconds, tell),
            |_, (told, tally)| {
                print!("{told}");
                total.add(tally);
            },
        );
        let minutes = total.seconds.iter().sum::<f64>() / 60.0;
        println!(
            "\n{name}: {} tries of {seconds:.0} s, {minutes:.1} fighter-minutes ({:.1} up, {:.1} lying, {:.1} getting up), {} falls ({:.1} a fighter-minute up)",
            total.tries,
            total.seconds[0] / 60.0,
            total.seconds[1] / 60.0,
            total.seconds[2] / 60.0,
            total.falls,
            f64::from(total.falls) / (total.seconds[0] / 60.0).max(1e-9),
        );
        println!(
            "  hurt itself: {} (joints slipped or torn, bones broken), bone through whole skin on {} fighter-steps, in a wound on {}",
            total.self_inflicted(),
            total.bare_whole,
            total.bare_wound
        );
        println!("  injuries (up, lying, getting up):");
        for ((kind, what), [up, lying, rising]) in &total.injuries {
            println!("    {kind:<18} {what:<34} {up:>5} {lying:>5} {rising:>5}");
        }
        if !total.bare_bones.is_empty() {
            println!("  bone through whole skin, fighter-steps:");
            for (bone, steps) in &total.bare_bones {
                println!("    {bone:<34} {steps:>5}");
            }
        }
        println!(
            "  joints folded past their ranges by a load: the most in degrees, and steps {JOINT_FOLDS_DEG:.0} or more past (up; lying; getting up):"
        );
        for (joint, [up, lying, rising]) in &total.folds {
            println!(
                "    {joint:<34} {:>4.0} {:>5}   {:>4.0} {:>5}   {:>4.0} {:>5}",
                up.0, up.1, lying.0, lying.1, rising.0, rising.1
            );
        }
    }
}
