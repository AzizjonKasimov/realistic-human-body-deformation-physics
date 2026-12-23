//! Whether a side-view fighter's body can hurt itself: the game's fighters,
//! each moved by random aims at full strength in place of its AI, alone and in
//! pairs near enough to push each other, on their feet and down, with every
//! injury the rules decide counted (`print_self_harm`). A real person cannot
//! break a joint open by their own moves on a flat floor, so a body the AI
//! moves should come out of this whole, whatever the AI does: the user's
//! direction of 2026-12-05 to make the body withstand its own muscles and
//! weight rather than teach the AI to be careful (`AGENTS.md`, Simulation
//! Rules). Tests only.

use std::collections::BTreeMap;

use super::journal::{EventKind, Subject};
use super::many_falls::{Changed, Judged};
use super::one_ai::TRUNK_AIMS;
use super::side_fights::JOINT_FOLDS_DEG;
use super::training::ACTION_SIZE;
use super::*;
use crate::inspect::{bare_bones, bent_joints, bone_name, joint_name, shown, Shown};
use crate::simulation::on_all_cores::{all_in_order, in_order, say};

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
    /// Fighter-seconds in each phase (`PHASES`).
    seconds: [f64; 2],
    falls: u32,
    /// Each injury by its kind and what it happened to, without its
    /// fighter ("lead ankle"): how often in each phase.
    injuries: BTreeMap<(String, String), [u32; 2]>,
    /// Fighter-steps any bone showed through whole skin, and in a wound,
    /// and each bone that did so through whole skin, by its steps.
    bare_whole: u32,
    bare_wound: u32,
    bare_bones: BTreeMap<String, u32>,
    /// Each joint's farthest past its range not by its own muscles, in
    /// degrees, and the steps it stood [`JOINT_FOLDS_DEG`] or more past it,
    /// in each phase.
    folds: BTreeMap<String, [(f64, u32); 2]>,
    /// Each whole joint's farthest pull past its rest gap, as a share of
    /// it (`BoneJoint::stress`, what slips and tears a joint), and the
    /// steps it was pulled [`NEAR_SLIPPING`] or more, in each phase, until
    /// it slipped: how near the body came to hurting itself, where the
    /// injuries are too few to tell two bodies apart.
    stretches: BTreeMap<String, [(f64, u32); 2]>,
}

/// How far past its rest gap a joint is pulled near to slipping out of
/// place, as a share of the gap: it slips at 0.46 under a load and at 0.805
/// without (`judge_bone_joints`).
const NEAR_SLIPPING: f64 = 0.3;

/// Whether joint `joint` is a foot's toes' (`toes.rs`): a foot's bone to
/// its toes'.
fn toe_joint(world: &World, joint: usize) -> bool {
    let joint = &world.bone_joints[joint];
    world.bones[joint.a].part == BonePart::Foot && world.bones[joint.b].part == BonePart::Foot
}

/// Whether a toe joint of fighter `body` turned `past` past its range, as
/// `inspect::bent_joints` signs it, is bent up past it rather than curled
/// under: up is the figure's counterclockwise, the window's clockwise for a
/// fighter facing right and the other way for its mirror image.
fn toes_bent_up(world: &World, body: usize, past: f64) -> bool {
    let facing = world.fighter_frame(body).map_or(1.0, |frame| frame.facing);
    -facing * past > 0.0
}

/// Whether a fighter is on its feet or down on a step, as `PHASES` lists
/// them.
fn phase(world: &World, body: usize) -> usize {
    usize::from(world.fighter_fallen(body))
}

/// The phases' names, for the report.
const PHASES: [&str; 2] = ["up", "down"];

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
        for (joint, stretches) in other.stretches {
            let entry = self.stretches.entry(joint).or_default();
            for (into, (most, steps)) in entry.iter_mut().zip(stretches) {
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

    /// The steps its whole joints were pulled near to slipping
    /// ([`NEAR_SLIPPING`]), each joint's own counted, its fighter up or down.
    fn near_slipping(&self) -> u32 {
        self.stretches
            .values()
            .flatten()
            .map(|(_, steps)| steps)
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
/// held for 1 to [`LONGEST_HOLD`] actions; and, for a fighter whose trunk
/// turns, its trunk's numbers (`one_ai::trunk_turns`) the same way, drawn
/// apart, so that its joints are aimed as a fighter's whose trunk does not
/// turn.
struct Aims {
    random: u64,
    action: [f32; ACTION_SIZE],
    trunk_random: u64,
    trunk: [f32; TRUNK_AIMS],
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
            trunk_random: random ^ 0xD1B5_4A32_D192_ED03,
            trunk: [0.0; TRUNK_AIMS],
            left: 0,
        }
    }

    fn step(random: &mut u64) -> u64 {
        *random ^= *random << 13;
        *random ^= *random >> 7;
        *random ^= *random << 17;
        *random
    }

    fn next_random(&mut self) -> u64 {
        Aims::step(&mut self.random)
    }

    /// An aim at an end of the AI's range half the time, anywhere between
    /// otherwise.
    fn aim(draw: u64) -> f32 {
        match draw % 4 {
            0 => -1.0,
            1 => 1.0,
            _ => ((draw >> 8) % 20_001) as f32 / 10_000.0 - 1.0,
        }
    }

    /// The action for the fighter's next action: its joints' numbers, then
    /// its trunk's.
    fn next(&mut self) -> [f32; ACTION_SIZE + TRUNK_AIMS] {
        if self.left == 0 {
            for place in 0..ACTION_SIZE {
                let draw = self.next_random();
                self.action[place] = Aims::aim(draw);
            }
            for place in 0..TRUNK_AIMS {
                let draw = Aims::step(&mut self.trunk_random);
                self.trunk[place] = Aims::aim(draw);
            }
            self.left = 1 + self.next_random() % LONGEST_HOLD;
        }
        self.left -= 1;
        let mut action = [0.0; ACTION_SIZE + TRUNK_AIMS];
        action[..ACTION_SIZE].copy_from_slice(&self.action);
        action[ACTION_SIZE..].copy_from_slice(&self.trunk);
        action
    }
}

/// The world a try starts from: the fighters as the game builds them, with
/// `settings` laid over their body, settled in their stances and handed to
/// training, whose actions the random aims choose.
fn start(company: Company, settings: &[(String, String)]) -> World {
    let fighter = create_side_fighter_in(crate::world_frame(), body(settings));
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
    world.hand_the_ais_to_training(false);
    world
}

/// What the game builds its fighters from, with `settings` laid over it.
fn body(settings: &[(String, String)]) -> Materials {
    let mut materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    for laid in [&super::ai_fighters::built_in_body()[..], settings] {
        crate::apply_settings(&mut materials, laid).expect("RP_SET's settings");
    }
    materials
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

/// One try: `seconds` of the fighters of `world` ([`start`]) moved by random
/// aims from seed `seed`, and what came of it (with `tell`, each injury as it
/// came).
fn try_once(mut world: World, seed: u64, seconds: f64, tell: bool) -> (String, Tally) {
    let mut told = String::new();
    let fighters = world.bodies.len();
    let mut aims: Vec<Aims> = (0..fighters)
        .map(|body| Aims::new(seed * 2 + body as u64 + 1))
        .collect();
    let joints = if super::reading::has_toes(&world, 0) {
        ACTION_SIZE
    } else {
        super::training::POSE_JOINTS
    };
    // `RP_TRUNK=0` leaves a turning trunk as its stance holds it.
    let trunk = super::one_ai::turns_trunk(&world, 0)
        && std::env::var("RP_TRUNK").map_or(true, |value| value != "0");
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
    // Each bone that showed through whole skin on the step before, for
    // `RP_TELL` to tell only as one begins to.
    let mut bare_before: Vec<bool> = Vec::new();
    let trace: usize = std::env::var("RP_TRACE")
        .ok()
        .and_then(|steps| steps.parse().ok())
        .unwrap_or(0);
    // `RP_JOINT=J` with `RP_JOINT_STEPS=FROM-TO` follows joint J's two
    // anchors through each phase of those steps (`inspect::followed_joint`).
    let follow_joint = std::env::var("RP_JOINT")
        .ok()
        .and_then(|joint| joint.parse::<usize>().ok());
    let follow_steps = std::env::var("RP_JOINT_STEPS").ok().and_then(|value| {
        let (from, to) = value.split_once('-')?;
        Some(from.parse::<usize>().ok()?..=to.parse::<usize>().ok()?)
    });
    // `RP_BONE=N` with the same steps follows bone N and the flesh tied to
    // it through each phase instead (`inspect::followed_phases`): what moved
    // a bone a joint lost.
    let follow_bone = std::env::var("RP_BONE")
        .ok()
        .and_then(|bone| bone.parse::<usize>().ok());
    for step in 0..steps {
        let in_steps = follow_steps
            .as_ref()
            .is_some_and(|steps| steps.contains(&step));
        let following = follow_joint.filter(|_| in_steps && follow_bone.is_none());
        if let Some(joint) = following {
            crate::inspect::follow_joint(&mut world, joint);
        }
        let flesh = follow_bone
            .filter(|_| in_steps)
            .map(|bone| (bone, crate::inspect::follow_bone(&mut world, bone)));
        world.practise_ais();
        for (body, aim) in aims.iter_mut().enumerate() {
            if world.ai_due(body).is_some() {
                let mut action = aim.next().to_vec();
                // The joints' numbers, then, for a turning trunk, the toes'
                // places and the trunk's, as the one AI's action holds them
                // (`one_ai::free_action_size`).
                if !trunk {
                    action.truncate(joints);
                }
                world.act_for_ai(body, &action);
            }
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        if let Some((bone, flesh)) = &flesh {
            say!(told, "  seed {seed} step {step}, bone {bone}:");
            for line in crate::inspect::followed_phases(&world, *bone, flesh, 0.05, false) {
                say!(told, "    {line}");
            }
        }
        if let Some(joint) = following {
            let held = world.bone_joints[joint];
            say!(
                told,
                "  seed {seed} step {step}, joint {joint} (bones {} and {}):",
                held.a,
                held.b
            );
            for line in crate::inspect::followed_joint(&world, joint, 0.05, false) {
                say!(told, "    {line}");
            }
            // What its fighter is doing, down.
            let body = world.bones[world.bone_joints[joint].a].body as usize;
            if let Some(down) = world.bodies[body]
                .mover
                .as_ref()
                .and_then(|mover| mover.down.as_ref())
            {
                say!(told, "    {}", down.describe());
            }
            // The joint against its range, with what its muscles and its
            // stop gave and where its muscles aim it.
            let name = joint_name(&world, joint);
            for line in crate::inspect::joint_lines(&world, world.bone_joints[joint].b) {
                if line.starts_with(&name) {
                    say!(told, "    {line}");
                }
            }
            // `RP_DRAW=FILE` writes those steps for `tools/draw_moment.py`,
            // the joint's second bone followed.
            if let Ok(path) = std::env::var("RP_DRAW") {
                use std::io::Write as _;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("RP_DRAW names a file to write");
                writeln!(
                    file,
                    "{}",
                    super::folded_joints::moment_json(&world, step, world.bone_joints[joint].b)
                )
                .expect("write the moment");
            }
        }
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
                    without_fighter(joint_name(&world, joint))
                        + &if tell {
                            format!(" (joint {joint})")
                        } else {
                            String::new()
                        },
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
                // A toe joint's way of folding, as it stands now.
                let way = match event.subject {
                    Subject::Joint(joint) if toe_joint(&world, joint) => bent_joints(&world)
                        .iter()
                        .find(|bent| bent.joint == joint)
                        .map_or("", |bent| {
                            if toes_bent_up(&world, body, bent.past) {
                                ", toes bent up"
                            } else {
                                ", toes curled under"
                            }
                        }),
                    _ => "",
                };
                say!(
                    told,
                    "  seed {seed}, {:.2} s: {kind} {what}, fighter {body} {}, by {:?} in {}: {:?} {:.2} against {:.2}{way}",
                    step as f64 * dt,
                    PHASES[was],
                    event.by,
                    event.phase,
                    event.measure,
                    event.value,
                    event.limit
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
                    // With `RP_TELL`, each time a bone begins to show
                    // through whole skin: when, which, and how far out.
                    if tell && !bare_before.get(bare.bone).copied().unwrap_or(false) {
                        say!(
                            told,
                            "  seed {seed}, {:.2} s (step {step}): bone through whole skin, {} (bone {}), fighter {body} {}, {:.1} px out",
                            step as f64 * dt,
                            without_fighter(bone_name(&world, bare.bone)),
                            bare.bone,
                            PHASES[phases[body]],
                            bare.out
                        );
                    }
                }
                _ => {}
            }
        }
        bare_before.clear();
        bare_before.extend(
            showing
                .iter()
                .zip(&wounded)
                .map(|(&shows, &wound)| shows && !wound),
        );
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
        // Joints folded past their ranges by a load, not by their muscles;
        // the toes' by the way they fold, bent up as a foot tipped onto
        // them bends them, or curled under it.
        for bent in bent_joints(&world) {
            if bent.driven {
                continue;
            }
            let body = world.bones[world.bone_joints[bent.joint].a].body as usize;
            if body >= fighters {
                continue;
            }
            let degrees = bent.past.abs().to_degrees();
            let mut name = without_fighter(joint_name(&world, bent.joint));
            if toe_joint(&world, bent.joint) {
                name += if toes_bent_up(&world, body, bent.past) {
                    ", bent up"
                } else {
                    ", curled under"
                };
            }
            let entry = &mut tally.folds.entry(name).or_default()[phases[body]];
            entry.0 = entry.0.max(degrees);
            entry.1 += u32::from(degrees >= JOINT_FOLDS_DEG);
        }
        // Whole joints pulled past their rest gaps: not one slipped or torn,
        // already counted as an injury.
        for (index, joint) in world.bone_joints.iter().enumerate() {
            let body = world.bones[joint.a].body as usize;
            let whole = !(joint.broken
                || joint.subluxated
                || joint.post_fracture_limited
                || joint.fracture_link);
            if body >= fighters || !whole {
                continue;
            }
            let name = without_fighter(joint_name(&world, index));
            let entry = &mut tally.stretches.entry(name).or_default()[phases[body]];
            entry.0 = entry.0.max(joint.stress);
            entry.1 += u32::from(joint.stress >= NEAR_SLIPPING);
        }
    }
    (told, tally)
}

/// Prints whether the game's fighters can hurt themselves (`cargo test --release
/// --lib print_self_harm -- --ignored --nocapture`): fighters built as the
/// game builds them, each moved by random aims at full strength (`Aims`),
/// alone and in pairs 0.55 body heights apart, on their feet and down; then,
/// for each, the falls, every injury the rules decided by what it happened to
/// (while its fighter was up, and down), the steps a bone showed through whole
/// skin, and how far each joint was folded past its range by a load. A body
/// that cannot hurt itself gets no joint slipped or torn and no bone broken.
/// `RP_TRIES` (default 32 a company), `RP_SECONDS` (default 10 a try),
/// `RP_FIRST` (the first seed, default 1), `RP_ONLY=alone|pair`, `RP_SET`
/// (settings, as the other tools take them), `RP_TELL=1` to print each serious
/// injury as it came, and `RP_TRACE=STEPS` to print the settling and each of
/// the first STEPS steps of every try: each fighter's phase and the joints
/// standing 5 degrees or more past their ranges. `RP_TELL` also says what
/// parted each joint and the joint's number, and each time a bone begins to
/// show through whole skin, when, which (and its number), and how far;
/// `RP_JOINT=J` with `RP_JOINT_STEPS=FROM-TO` follows joint J through each
/// phase of those steps (`inspect::followed_joint`), with what its fighter is
/// doing down and the joint against its range, its muscles' aim and its stop's
/// torque (`inspect::joint_lines`), and `RP_DRAW=FILE` writes them for
/// `tools/draw_moment.py`; `RP_BONE=N` follows bone N and the flesh tied to it
/// through each phase of those steps instead (`inspect::followed_phases`;
/// `RP_JOINT` names a joint's two bones); `RP_TRUNK=0` leaves the trunk of a
/// fighter whose trunk turns (`one_ai::trunk_turns`) as its stance holds it.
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
        let started = start(company, &settings);
        in_order(
            tries as usize,
            |index| try_once(started.clone(), first + index as u64, seconds, tell),
            |_, (told, tally)| {
                print!("{told}");
                total.add(tally);
            },
        );
        let minutes = total.seconds.iter().sum::<f64>() / 60.0;
        println!(
            "\n{name}: {} tries of {seconds:.0} s, {minutes:.1} fighter-minutes ({:.1} up, {:.1} down), {} falls ({:.1} a fighter-minute up)",
            total.tries,
            total.seconds[0] / 60.0,
            total.seconds[1] / 60.0,
            total.falls,
            f64::from(total.falls) / (total.seconds[0] / 60.0).max(1e-9),
        );
        println!(
            "  hurt itself: {} (joints slipped or torn, bones broken), bone through whole skin on {} fighter-steps, in a wound on {}",
            total.self_inflicted(),
            total.bare_whole,
            total.bare_wound
        );
        println!("  injuries (up, down):");
        for ((kind, what), [up, down]) in &total.injuries {
            println!("    {kind:<18} {what:<34} {up:>5} {down:>5}");
        }
        if !total.bare_bones.is_empty() {
            println!("  bone through whole skin, fighter-steps:");
            for (bone, steps) in &total.bare_bones {
                println!("    {bone:<34} {steps:>5}");
            }
        }
        println!(
            "  joints folded past their ranges by a load: the most in degrees, and steps {JOINT_FOLDS_DEG:.0} or more past (up; down):"
        );
        for (joint, [up, down]) in &total.folds {
            println!(
                "    {joint:<34} {:>4.0} {:>5}   {:>4.0} {:>5}",
                up.0, up.1, down.0, down.1
            );
        }
        println!(
            "  joints pulled past their rest gaps: the most, in percent of the gap, and steps {:.0}% or more past (up; down); a joint slips at 46% under a load, 80% without:",
            NEAR_SLIPPING * 100.0
        );
        let near: [u32; 2] = std::array::from_fn(|phase| {
            total.stretches.values().map(|phases| phases[phase].1).sum()
        });
        for (joint, [up, down]) in &total.stretches {
            if up.1 + down.1 == 0 && up.0.max(down.0) < 0.2 {
                continue;
            }
            println!(
                "    {joint:<34} {:>4.0} {:>5}   {:>4.0} {:>5}",
                up.0 * 100.0,
                up.1,
                down.0 * 100.0,
                down.1
            );
        }
        println!(
            "    {:<34} {:>10}   {:>10}",
            "all joints, steps", near[0], near[1]
        );
    }
}

/// How many tries `a_fighter_lying_on_its_arm_keeps_its_shoulder` judges, and
/// how long each lasts, in seconds.
const ARM_TRIES: usize = 16;
const ARM_SECONDS: f64 = 3.0;

/// A fighter lying on the floor keeps its joints
/// (`Materials::joint_floor_passes`): moved by random aims, alone, it comes
/// down on its arms again and again, and the floor, putting an arm back after
/// the shoulder's hold in each pass, passes only a part of its push on to the
/// trunk behind it, so that the shoulder is squeezed open and may slip (and
/// the whole fighter fly apart a moment later). Held again against where the
/// floor has put the arm, it stays shut, and so does every other joint.
#[test]
fn a_fighter_lying_on_its_arm_keeps_its_shoulder() {
    judge_lying_on_an_arm(&[]).settle();
}

/// Which try slips a joint changes with any change to the body, and only one
/// in seven does, so the tries are judged together, by how many steps their
/// joints were pulled near to slipping: on 17 sound bodies 0 to 2, and 10 to
/// 25 held once a pass.
pub(super) fn judge_lying_on_an_arm(changed: &Changed) -> Judged {
    let mut judged = Judged::default();
    let mut thrashed = |how: &str, passes: Option<&str>| -> Tally {
        let mut settings = changed.to_vec();
        settings.extend(passes.map(|passes| ("joint_floor_passes".into(), passes.into())));
        let started = start(Company::Alone, &settings);
        let mut all = Tally::default();
        for (index, (_, tally)) in all_in_order(ARM_TRIES, |index| {
            try_once(started.clone(), 1 + index as u64, ARM_SECONDS, false)
        })
        .into_iter()
        .enumerate()
        {
            judged.fall(format!(
                "try {} {how}: joints near slipping on {} steps, {} hurt",
                index + 1,
                tally.near_slipping(),
                tally.self_inflicted()
            ));
            all.add(tally);
        }
        all
    };
    let held = thrashed("as built", None);
    let once = thrashed("held once a pass", Some("0"));
    let (near, near_once) = (held.near_slipping(), once.near_slipping());
    judged.number(
        held.self_inflicted() == 0 && 3 * near <= near_once,
        format!(
            "in {ARM_TRIES} tries {} joints or bones gave way and joints were near slipping on {near} steps; held once a pass, {} and {near_once}",
            held.self_inflicted(),
            once.self_inflicted()
        ),
    );
    judged.ask(near_once >= 6, || {
        format!("held once a pass the joints were near slipping on only {near_once} steps: these tries show nothing")
    });
    judged
}

/// A fighter's back of vertebrae (`Materials::fighter_spine`) stays whole on
/// the floor with another: in the first builds of it a pair's back flew apart
/// within a step, every joint of both fighters torn, while the flesh's hold on
/// its bones, the push of its arms on its chest or the neck's flesh moved a
/// light bone by itself rather than with its slice of the body (2026-12-19
/// and 12-20).
#[test]
fn a_back_of_vertebrae_holds_together_on_the_floor() {
    for (seed, seconds) in [(2, 10.0), (13, 5.5), (216, 3.5)] {
        let (_, tally) = try_once(start(Company::Pair(0.55), &[]), seed, seconds, false);
        assert_eq!(
            tally.self_inflicted(),
            0,
            "try {seed}: joints slipped or torn, or bones broken"
        );
    }
}

/// A fighter's ribs and its breastbone stay inside its skin with another's head
/// or knee pressed into its chest (`World::cover_rib_cage`). With the skin
/// kept off only the part of the cage on the vertebrae it hangs on itself, the
/// skin over the ends of the ribs, which slope down from higher ones, was
/// pressed in past them: ribs 5 to 7 and the breastbone showed through it in
/// try 9, up to 22 mm out, and the breastbone in try 14.
#[test]
fn a_heap_of_fighters_bares_no_rib() {
    for (seed, seconds) in [(9, 2.6), (14, 1.3)] {
        let (_, tally) = try_once(start(Company::Pair(0.55), &[]), seed, seconds, false);
        for bone in ["rib", "breastbone"] {
            assert_eq!(
                tally.bare_bones.get(bone),
                None,
                "try {seed}: a {bone} showed through whole skin on that many steps"
            );
        }
    }
}

/// Prints how a movement AI's fighter stands in each stance
/// (`profile::Stance`, `Materials::boxer_stance`), built and settled as the
/// game builds its fighters, then left two seconds held in it (`cargo test
/// --release --lib print_stances -- --ignored --nocapture`): each leg joint's
/// turn from upright, as `fighter::hinge_range` counts it (bending forward or
/// toes up positive, the knee bending negative), against the ends of its
/// range, as built and two seconds on; the hips' height, the feet's balls
/// forward of the hips, and how far forward of the hips the body's weight
/// lies. `RP_DRAW=PREFIX` writes `PREFIX_square.jsonl` and
/// `PREFIX_boxer.jsonl`, each the moment as built and two seconds on, for
/// `tools/draw_moment.py` (one above the other with `--below`); `RP_SET`
/// changes settings for both.
#[test]
#[ignore]
fn print_stances() {
    use crate::profile::{Hinge, Joints, Stance};
    let settings: Vec<(String, String)> = std::env::var("RP_SET")
        .ok()
        .map(|items| crate::parse_settings(&[items]).expect("RP_SET takes name=value"))
        .unwrap_or_default();
    let draw = std::env::var("RP_DRAW").ok();
    let upright = Joints::of(&crate::profile::upright()).directions();
    for stance in [Stance::Square, Stance::Boxer] {
        let mut materials = body(&settings);
        materials.boxer_stance = stance == Stance::Boxer;
        let mut world = create_side_fighter_in(crate::world_frame(), materials);
        let built = Joints::of(&stance.pose()).directions();
        let dt = world.materials.fixed_dt;
        let name = format!("{stance:?}").to_lowercase();
        let mut moments = Vec::new();
        println!("{stance:?} stance:");
        for (when, steps) in [("as built", 0usize), ("2 s on", 120)] {
            for _ in 0..steps {
                world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
            }
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            let frame = world.fighter_frame(0).expect("a fighter's frame");
            moments.push(super::folded_joints::moment_json(&world, steps, rig.pelvis));
            let hips = frame.own(world.bones[rig.pelvis].b);
            let ball = |side: usize| frame.own(world.bones[rig.feet[side]].b).0 - hips.0;
            // The weight: every bone and point of the body by its mass.
            let (mut mass, mut x) = (0.0, 0.0);
            for point in world.points.iter().filter(|point| !point.is_ghost()) {
                mass += point.mass;
                x += point.mass * frame.own(point.position).0;
            }
            for bone in &world.bones {
                mass += bone.mass;
                x += bone.mass * 0.5 * (frame.own(bone.a).0 + frame.own(bone.b).0);
            }
            println!(
                "  {when}: hips {:.3} high; balls of the feet {:+.3} (lead) and {:+.3} (rear) from the hips; the weight {:+.3} from the hips; fallen {}",
                hips.1,
                ball(0),
                ball(1),
                x / mass - hips.0,
                world.fighter_fallen(0)
            );
            for (place, &hinge) in Hinge::ALL.iter().enumerate() {
                if !matches!(hinge, Hinge::Hip(_) | Hinge::Knee(_) | Hinge::Ankle(_)) {
                    continue;
                }
                let index = rig.hinges[place];
                let joint = &world.bone_joints[index];
                let from_stance = -frame.facing
                    * wrap_angle(world.joint_turn(index).unwrap_or(0.0) - joint.drive.aim);
                let turn = built.turn(hinge) - upright.turn(hinge) + from_stance;
                let (low, high) = super::fighter::hinge_range(hinge);
                println!(
                    "    {:<12} {:+5.0} deg, {:>4.0} from its low end and {:>4.0} from its high end ({:+.0} to {:+.0})",
                    format!("{hinge:?}"),
                    turn.to_degrees(),
                    (turn - low).to_degrees(),
                    (high - turn).to_degrees(),
                    low.to_degrees(),
                    high.to_degrees()
                );
            }
        }
        if let Some(prefix) = &draw {
            std::fs::write(format!("{prefix}_{name}.jsonl"), moments.join("\n") + "\n")
                .expect("RP_DRAW names a place to write");
        }
    }
}
