//! What a boxer does to himself as his punch keys are hammered (`cargo test
//! --release --lib print_hammered_punches -- --ignored --nocapture`).
//!
//! The sandbox's boxer alone, his two punch keys pressed again before the last
//! punch is home, his jab's, his cross's, or both at once, for five seconds:
//! the plays of `hammering_the_punch_keys_puts_out_no_joint_and_hurts_little`,
//! which only counts how many hurt him. This says where he gives way, and how
//! near he comes to it. As he tucks his chin to punch, the corner between it
//! and his chest closes, and the flesh in the corner drags the chest's muscle
//! along: the farthest that muscle was pulled off its place on the ribs, the
//! breastbone and the back's bones while he stood tells two builds apart long
//! before enough of its ties let go to count (each does at 40 mm, or at 15
//! under a load).
//!
//! `RP_TRIES` (48) plays from `RP_FIRST` (1); `RP_SET` and `RP_TRY` as the other
//! read-outs take them.

use super::*;
use crate::simulation::journal::{EventKind, Subject};
use crate::simulation::on_all_cores::all_in_order;

/// How long the keys are hammered and then left, in steps, and the waits
/// between presses: from a fast tap, 30 a second, to a pause of 0.4 s.
const HAMMERED: usize = 300;
const LEFT: usize = 200;
const WAITS: [usize; 10] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24];

pub(crate) struct Hammering {
    /// The step he went down on.
    fell: Option<usize>,
    /// What gave way: on which step, whether he was down, and what, where.
    pub(crate) gave: Vec<(usize, bool, String)>,
    /// The farthest a tie of the trunk's muscle slipped off its place while he
    /// stood, in millimetres, and which.
    slipped: (f64, String),
}

/// Where the flesh at `home` lies, in millimetres in front of the base of
/// `body`'s skull and above it, as it was built.
fn from_the_skull(world: &World, body: u8, home: Vec2) -> (i32, i32) {
    let skull = (world.bones.iter())
        .find(|bone| bone.body == body && bone.part == BonePart::Skull)
        .expect("a skull");
    let mm = world.mm_per_px();
    let ahead = if world.bodies[usize::from(body)].mirrored {
        -mm
    } else {
        mm
    };
    (
        ((home.x - skull.home_a.x) * ahead).round() as i32,
        ((skull.home_a.y - home.y) * mm).round() as i32,
    )
}

fn tie_name(world: &World, tie: usize) -> String {
    let tie = &world.bone_attachments[tie];
    let point = &world.points[tie.point];
    let bone =
        (world.vertebra_name(tie.bone)).map_or(world.bones[tie.bone].part.name(), |(name, _)| name);
    let (ahead, up) = from_the_skull(world, point.body, point.home);
    format!("a tie to the {bone} at ({ahead}, {up})")
}

/// The first body of `world` with its punch keys hammered as the dice of `seed`
/// fall.
pub(crate) fn hammered(mut world: World, seed: u64) -> Hammering {
    world.keep_journal();
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut pick = |count: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % count
    };
    let mm = world.mm_per_px();
    let mut wait = 10;
    let mut told = 0;
    let mut done = Hammering {
        fell: None,
        gave: Vec::new(),
        slipped: (0.0, String::new()),
    };
    for step in 0..HAMMERED + LEFT {
        let mut keys = Vec::new();
        if wait > 0 {
            wait -= 1;
        } else if step < HAMMERED {
            let arms = pick(3);
            keys.extend((arms != 1).then_some((0, Move::Jab)));
            keys.extend((arms != 0).then_some((0, Move::Cross)));
            wait = WAITS[pick(WAITS.len())];
        }
        step_world(&mut world, &keys);
        let down = world.fighter_fallen(0);
        if down && done.fell.is_none() {
            done.fell = Some(step);
        }
        if !down {
            for (index, tie) in world.bone_attachments.iter().enumerate() {
                let part = world.bones[tie.bone].part;
                let body = world.points[tie.point].body;
                if body != 0
                    || tie.broken
                    || !matches!(part, BonePart::Rib | BonePart::Breastbone | BonePart::Spine)
                {
                    continue;
                }
                let slip = world.bone_tie_slip(tie) * mm;
                if slip > done.slipped.0 {
                    done.slipped = (slip, tie_name(&world, index));
                }
            }
        }
        let events = &world.journal().expect("a journal is kept").events;
        for event in &events[told..] {
            let of_other = match event.subject {
                Subject::BoneTie(tie) => world.points[world.bone_attachments[tie].point].body != 0,
                Subject::Spring(spring) => world.points[world.springs[spring].a].body != 0,
                Subject::Joint(joint) => world.bones[world.bone_joints[joint].a].body != 0,
                Subject::Bone(bone) => world.bones[bone].body != 0,
                _ => false,
            };
            if of_other {
                continue;
            }
            let what = match (event.kind, event.subject) {
                (EventKind::MuscleOffBone, Subject::BoneTie(tie)) => tie_name(&world, tie),
                (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(spring)) => {
                    let spring = &world.springs[spring];
                    let point = &world.points[spring.a];
                    let (ahead, up) = from_the_skull(&world, point.body, point.home);
                    let arm = crate::simulation::fighter::arm_of_sheet(point.sheet).is_some();
                    format!(
                        "{:?} fibre {} at ({ahead}, {up})",
                        spring.layer,
                        if arm { "of an arm" } else { "" }
                    )
                }
                (EventKind::JointSlipped | EventKind::JointTorn | EventKind::BoneBroken, _) => {
                    event.kind.describe().to_string()
                }
                _ => continue,
            };
            done.gave.push((step, down, what));
        }
        told = events.len();
    }
    done
}

#[test]
#[ignore = "prints what hammered punches do to their puncher; run with --ignored --nocapture"]
fn print_hammered_punches() {
    let number = |name: &str, usual: usize| {
        std::env::var(name).map_or(usual, |value| value.parse().expect("a number"))
    };
    let (tries, first) = (number("RP_TRIES", 48), number("RP_FIRST", 1));
    // The lone boxer is built on the settings the scenarios play with.
    if let Ok(set) = std::env::var("RP_SET") {
        crate::scenarios::use_settings(crate::parse_settings(&[set]).expect("RP_SET's settings"));
    }
    let done = all_in_order(tries, |at| {
        let boxer = crate::create_lone_boxer(Materials::default());
        hammered(boxer, (first + at) as u64)
    });
    let (mut standing, mut fallen) = (0, 0);
    for (at, one) in done.iter().enumerate() {
        let stood = one.gave.iter().filter(|(_, down, _)| !down).count();
        standing += usize::from(stood > 0);
        fallen += usize::from(stood < one.gave.len());
        if one.gave.is_empty() && one.fell.is_none() {
            continue;
        }
        let gave: Vec<String> = (one.gave.iter().take(4))
            .map(|(step, down, what)| {
                format!("step {step}{} {what}", if *down { " (down)" } else { "" })
            })
            .collect();
        println!(
            "try {}: {}{} gave way: {}{}",
            first + at,
            one.fell
                .map_or(String::new(), |step| format!("fell on step {step}; ")),
            one.gave.len(),
            gave.join("; "),
            if one.gave.len() > 4 { "; ..." } else { "" }
        );
    }
    let mut slips: Vec<f64> = done.iter().map(|one| one.slipped.0).collect();
    slips.sort_by(f64::total_cmp);
    let mean = slips.iter().sum::<f64>() / slips.len() as f64;
    let farthest = (done.iter().map(|one| &one.slipped))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("a try");
    println!(
        "{tries} tries: something gave way as he stood in {standing}, once he was down in {fallen}; he fell in {}; standing, the trunk's muscle was pulled off its place by {mean:.1} mm at the most on average, {:.1} at the 90th percentile, {:.1} ever ({})",
        done.iter().filter(|one| one.fell.is_some()).count(),
        slips[slips.len() * 9 / 10],
        farthest.0,
        farthest.1
    );
}
