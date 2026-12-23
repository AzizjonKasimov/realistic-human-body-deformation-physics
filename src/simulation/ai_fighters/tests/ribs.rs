//! Whether a fighter's rib cage holds together while it fights
//! (`cargo test --release --lib print_rib_cage -- --ignored --nocapture`).
//!
//! The user's request (2026-12-23), after hearing several times of trouble at
//! the ribs: "Maybe it's because it is not properly modeled. Let's try to
//! model it properly then?" What had been seen until then: the top rib's
//! joint slipping in the self-harm check, and muscle inside a fighter's own
//! chest tearing as it punches at the air. This plays random fights
//! (`RP_FIGHTS`, 12 of 20 seconds if not; `RP_SEED` one alone) and prints:
//!
//! - how far each rib strays from where it was built on the bone of the back
//!   it sits on, at its root and at its tip, standing before the fight and
//!   in it, and how far its joint stretches: the ribs of a real chest keep
//!   their places to a few millimetres;
//! - how far the muscle tied to the ribs has been pulled off its place on
//!   them, beside the muscle tied to the back's bones and to the limbs', and
//!   how much of each tore off;
//! - how much the chest's depth changes, from the skin of the back to the
//!   skin in front of it;
//! - how near the breastbone and the front ends of the ribs come to the skin
//!   over them, and past it;
//! - each fibre torn inside the trunk: whether it runs from flesh tied to a
//!   rib, where in the chest it lies, and what its fighter was doing.
//!
//! With `RP_SEED`, `RP_STEPS=FROM-TO` and `RP_POINTS=N,M` follow those points
//! of flesh through every phase of those steps, against the place they keep
//! on the skeleton, and `RP_DUMP=FILE` writes both fighters' trunks on those
//! steps for `tools/draw_trunk.py`.

use super::*;
use crate::simulation::journal::{EventKind, Subject};
use crate::simulation::on_all_cores::{all_in_order, say};
use crate::simulation::side_fights::RandomMoves;
use crate::simulation::Traced;

/// How long before the first key the fighters are read as standing: the
/// AI's fighters take their first key after 60 steps.
const STANDS_FOR: usize = 60;

/// The most, the average and the 99th percentile of a list of readings.
#[derive(Clone, Default)]
struct Spread(Vec<f32>);

impl Spread {
    fn take(&mut self, value: f64) {
        self.0.push(value as f32);
    }

    fn join(&mut self, other: &Spread) {
        self.0.extend_from_slice(&other.0);
    }

    /// `average / 99% / most`, in the readings' own unit.
    fn told(&self) -> String {
        if self.0.is_empty() {
            return "none".to_string();
        }
        let mut sorted = self.0.clone();
        sorted.sort_by(f32::total_cmp);
        let mean = sorted.iter().map(|&value| f64::from(value)).sum::<f64>() / sorted.len() as f64;
        let high = sorted[(sorted.len() - 1) * 99 / 100];
        let most = sorted[sorted.len() - 1];
        format!("{mean:5.1} / {high:5.1} / {most:5.1}")
    }
}

/// Where a bone's end lies from where it was built on another bone, in
/// millimetres.
fn strays(world: &World, on: usize, built: Vec2, now: Vec2) -> f64 {
    let bone = &world.bones[on];
    let along = subtract(bone.home_b, bone.home_a);
    let off = subtract(built, bone.home_a);
    let length_sq = dot(along, along).max(EPSILON);
    let (tau, sigma) = (
        dot(off, along) / length_sq,
        (along.x * off.y - along.y * off.x) / length_sq,
    );
    let way = subtract(bone.b, bone.a);
    let place = add(
        lerp(bone.a, bone.b, tau),
        scale(
            Vec2 {
                x: -way.y,
                y: way.x,
            },
            sigma,
        ),
    );
    distance(place, now) * world.mm_per_px()
}

/// The ribs of each fighter: the rib, the bone it sits on, and its joint, the
/// lowest first.
fn ribs_of(world: &World, body: usize) -> Vec<(usize, usize, usize)> {
    world
        .bone_joints
        .iter()
        .enumerate()
        .filter(|(_, joint)| {
            world.bones[joint.b].part == BonePart::Rib
                && usize::from(world.bones[joint.b].body) == body
                && world.bones[joint.a].part != BonePart::Rib
        })
        .map(|(index, joint)| (joint.b, joint.a, index))
        .collect()
}

/// What kind of bone a tie of muscle holds to: a rib, the back, or a limb.
fn kind_of(part: BonePart) -> usize {
    match part {
        BonePart::Rib | BonePart::Breastbone => 0,
        BonePart::Spine | BonePart::Pelvis | BonePart::Skull => 1,
        _ => 2,
    }
}

const KINDS: [&str; 3] = ["the ribs", "the back, hips and head", "the arms and legs"];

/// What one fight showed.
#[derive(Default)]
struct Seen {
    /// Each rib's root's and tip's strays standing and fighting, and its
    /// joint's stretch in percent, the lowest rib first.
    root: Vec<[Spread; 2]>,
    tip: Vec<[Spread; 2]>,
    stretch: Vec<[Spread; 2]>,
    /// How far muscle has slipped off its place on each kind of bone, the
    /// farthest of each step; and how many ties of each kind there are and
    /// tore.
    slip: [[Spread; 2]; 3],
    ties: [usize; 3],
    torn_ties: [usize; 3],
    /// The chest's depth at its middle, as a share of how it stood, in
    /// percent.
    depth: [Spread; 2],
    /// How deep the nearest end of a fighter's breastbone and ribs lies under
    /// its skin, in millimetres, negative outside it, each fighter's own.
    under: [[Spread; 2]; 2],
    /// Fibres torn in the trunk, at a rib's flesh and elsewhere, and those
    /// torn in the limbs.
    at_ribs: usize,
    in_trunk: usize,
    in_limbs: usize,
    joints: usize,
    /// Punches that counted on the head, and those of them that left a bruise
    /// within half a second.
    hits: usize,
    bruising: usize,
    told: String,
}

/// Where a point of the trunk was built: how far forward of the foot of the
/// chest's spine and how far up from it, along the chest as it was built, in
/// centimetres.
fn place_in_chest(world: &World, point: usize) -> (f64, f64) {
    let point = &world.points[point];
    let (rig, frame) = fighter_of(world, usize::from(point.body));
    let [low, high] = match rig.spine {
        Some(spine) => [
            world.bones[spine.bones[5]].home_a,
            world.bones[spine.bones[7]].home_b,
        ],
        None => [
            world.bones[rig.thoracic].home_a,
            world.bones[rig.thoracic].home_b,
        ],
    };
    let up = subtract(high, low);
    let length = hypot(up.x, up.y).max(EPSILON);
    let up = scale(up, 1.0 / length);
    let off = subtract(point.home, low);
    let cm = world.mm_per_px() * 0.1;
    (
        (off.x * -up.y + off.y * up.x) * frame.facing * cm,
        dot(off, up) * cm,
    )
}

/// What `RP_STEPS` and `RP_POINTS` ask to follow, and `RP_DUMP` to write.
struct Followed {
    steps: std::ops::RangeInclusive<usize>,
    points: Vec<usize>,
    dump: Option<String>,
}

fn followed() -> Option<Followed> {
    let steps = std::env::var("RP_STEPS").ok()?;
    let (from, to) = steps.split_once('-').unwrap_or((&steps, &steps));
    Some(Followed {
        steps: from.trim().parse().ok()?..=to.trim().parse().ok()?,
        points: std::env::var("RP_POINTS").map_or(Vec::new(), |list| {
            list.split(',')
                .filter_map(|value| value.trim().parse().ok())
                .collect()
        }),
        dump: std::env::var("RP_DUMP").ok(),
    })
}

/// What each phase of the step just taken did to `points`, against the bone
/// that holds each most: how far it moved the point and how far the place the
/// point keeps on that bone, in millimetres, the phases that parted them by
/// half a millimetre or more.
fn phases_told(world: &World, points: &[usize], step: usize) -> String {
    let mut out = String::new();
    let mm = world.mm_per_px();
    for (order, &point) in points.iter().enumerate() {
        let hold = world.point_holds[point].posture;
        let bone = hold.bones[0];
        let off = world.posture_target(point).map_or(0.0, |target| {
            distance(target, world.points[point].position) * mm
        });
        say!(
            out,
            "    step {step}: point {point} ({:?}) stands {off:.1} mm off its place on {} ({:.2} of it) and {} ({:.2})",
            world.points[point].layer,
            crate::inspect::bone_name(world, bone),
            hold.weights[0],
            crate::inspect::bone_name(world, hold.bones[1]),
            hold.weights[1],
        );
        // Each phase's moves over the step, the point's and its bone's middle.
        let mut phases: Vec<(&str, Vec2, Vec2)> = Vec::new();
        for stage in world.traced_stages() {
            let own = stage.target == order * 2;
            if !own && stage.target != order * 2 + 1 {
                continue;
            }
            let slot = match phases.iter().position(|(name, _, _)| *name == stage.phase) {
                Some(slot) => slot,
                None => {
                    phases.push((stage.phase, Vec2::default(), Vec2::default()));
                    phases.len() - 1
                }
            };
            if own {
                phases[slot].1 = add(phases[slot].1, stage.moved);
            } else {
                phases[slot].2 = add(phases[slot].2, stage.moved);
            }
        }
        for (by, along, skin, out_way, inside, kept, push) in world.skin_holds_pushing(point) {
            say!(
                out,
                "        held off {} ({along:.2} along it), {:.0} mm inside the skin of points {skin:?} ({:.0} kept), pushed ({:+.2}, {:+.2}) with {push:.3} N s in the last substep",
                crate::inspect::bone_name(world, by),
                inside * mm,
                kept * mm,
                out_way.x,
                out_way.y,
            );
        }
        for (name, point, bone) in phases {
            let apart = subtract(point, bone);
            if hypot(apart.x, apart.y) * mm >= 0.5 {
                say!(
                    out,
                    "        {name:>22}: moved it ({:+6.1}, {:+6.1}) mm, its bone ({:+6.1}, {:+6.1})",
                    point.x * mm,
                    point.y * mm,
                    bone.x * mm,
                    bone.y * mm
                );
            }
        }
    }
    out
}

/// Both fighters' trunks as they stand, a line of JSON for
/// `tools/draw_trunk.py`: each bone of the trunk and the arms, each point of
/// the trunk's flesh with how far it stands off its place on the skeleton,
/// and the trunk's fibres, whole and torn.
fn trunk_json(world: &World, step: usize) -> String {
    let mm = world.mm_per_px();
    let trunk: Vec<u8> = (0..2)
        .map(|body| world.bones[fighter_of(world, body).0.pelvis].sheet)
        .collect();
    let mine = |body: u8, sheet: u8| trunk.get(usize::from(body)) == Some(&sheet);
    let bones: Vec<String> = world
        .bones
        .iter()
        .map(|bone| {
            format!(
                "[\"{}\",{},{},{:.2},{:.2},{:.2},{:.2},{:.2}]",
                bone.part.name(),
                bone.body,
                i32::from(mine(bone.body, bone.sheet)),
                bone.a.x,
                bone.a.y,
                bone.b.x,
                bone.b.y,
                bone.radius
            )
        })
        .collect();
    let mut place = vec![usize::MAX; world.points.len()];
    let mut points = Vec::new();
    for (index, point) in world.points.iter().enumerate() {
        if !mine(point.body, point.sheet) || point.is_ghost() {
            continue;
        }
        place[index] = points.len();
        let off = world
            .posture_target(index)
            .map_or(0.0, |target| distance(target, point.position) * mm);
        points.push(format!(
            "[{:.2},{:.2},{},{off:.1},{}]",
            point.position.x,
            point.position.y,
            i32::from(point.layer == TissueLayer::Skin),
            point.body
        ));
    }
    let springs: Vec<String> = world
        .springs
        .iter()
        .filter(|spring| place[spring.a] != usize::MAX && place[spring.b] != usize::MAX)
        .map(|spring| {
            format!(
                "[{},{},{}]",
                place[spring.a],
                place[spring.b],
                i32::from(spring.broken)
            )
        })
        .collect();
    format!(
        "{{\"step\":{step},\"mm_per_px\":{mm:.5},\"floor\":{:.1},\"bones\":[{}],\"points\":[{}],\"springs\":[{}]}}",
        world.floor_y(),
        bones.join(","),
        points.join(","),
        springs.join(",")
    )
}

/// How deep fighter `body`'s chest is, from the skin of its back to the skin
/// in front, straight across the middle of its chest's spine, in pixels.
fn chest_depth(world: &World, body: usize) -> Option<f64> {
    let (rig, _) = fighter_of(world, body);
    let bone = world.bones[rig.spine.map_or(rig.thoracic, |spine| spine.bones[6])];
    let (from, way) = (lerp(bone.a, bone.b, 0.5), subtract(bone.b, bone.a));
    let length = hypot(way.x, way.y).max(EPSILON);
    let up = scale(way, 1.0 / length);
    let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
    for outline in &world.outlines {
        let points = outline.points();
        for at in 0..points.len() {
            let [p, q] = [at, (at + 1) % points.len()].map(|at| world.points[points[at]]);
            if (p.body, p.sheet) != (bone.body, bone.sheet) {
                break;
            }
            let [p, q] = [p, q].map(|point| {
                let off = subtract(point.position, from);
                (dot(off, up), off.x * up.y - off.y * up.x)
            });
            if (p.0 > 0.0) == (q.0 > 0.0) {
                continue;
            }
            let across = p.1 + (q.1 - p.1) * (0.0 - p.0) / (q.0 - p.0);
            ends = [ends[0].min(across), ends[1].max(across)];
        }
    }
    (ends[0].is_finite() && ends[1].is_finite()).then_some(ends[1] - ends[0])
}

/// How deep `at` lies inside the skin of `body`'s trunk, in pixels: how far
/// from its nearest stretch, negative outside it.
fn under_the_skin(world: &World, body: usize, at: Vec2) -> f64 {
    let sheet = world.bones[fighter_of(world, body).0.pelvis].sheet;
    let (mut nearest, mut inside) = (f64::INFINITY, false);
    for outline in &world.outlines {
        let points = outline.points();
        for index in 0..points.len() {
            let [p, q] =
                [index, (index + 1) % points.len()].map(|index| world.points[points[index]]);
            if (usize::from(p.body), p.sheet) != (body, sheet) || p.layer != TissueLayer::Skin {
                break;
            }
            let (p, q) = (p.position, q.position);
            nearest = nearest.min(distance_to_segment(at, p, q));
            if (p.y > at.y) != (q.y > at.y) && at.x < p.x + (q.x - p.x) * (at.y - p.y) / (q.y - p.y)
            {
                inside = !inside;
            }
        }
    }
    if inside {
        nearest
    } else {
        -nearest
    }
}

/// How deep the breastbone of `body` and the ends of its ribs lie under its
/// skin, in millimetres: the breastbone's nearest end, and the ribs'.
fn cage_under_the_skin(world: &World, body: usize) -> Option<[f64; 2]> {
    let cage = fighter_of(world, body).0.rib_cage?;
    let depth = |at: Vec2| under_the_skin(world, body, at) * world.mm_per_px();
    let front = world.bones[cage.breastbone];
    Some([
        depth(front.a).min(depth(front.b)),
        cage.ribs
            .iter()
            .map(|&rib| depth(world.bones[rib].b))
            .fold(f64::INFINITY, f64::min),
    ])
}

fn watched(seed: u64, seconds: f64) -> Seen {
    let mut world = fighters_at(SIDE_FIGHTER_SPACING);
    world.keep_journal();
    let ribs: Vec<Vec<(usize, usize, usize)>> = (0..2).map(|body| ribs_of(&world, body)).collect();
    let count = ribs[0].len();
    let mut seen = Seen {
        root: vec![Default::default(); count],
        tip: vec![Default::default(); count],
        stretch: vec![Default::default(); count],
        ..Seen::default()
    };
    for tie in &world.bone_attachments {
        seen.ties[kind_of(world.bones[tie.bone].part)] += 1;
    }
    let stood = [chest_depth(&world, 0), chest_depth(&world, 1)];
    let mut random = RandomMoves::new(seed);
    let dt = world.materials.fixed_dt;
    let mut last = [
        (0usize, "standing".to_string()),
        (0, "standing".to_string()),
    ];
    let mut told = 0;
    let mut landed: Vec<(usize, i32)> = Vec::new();
    let followed = followed();
    let mut dumped = Vec::new();
    for step in 0..(seconds / dt) as usize {
        if let Some(followed) = &followed {
            if step > *followed.steps.end() {
                break;
            }
        }
        let following = followed
            .as_ref()
            .filter(|followed| followed.steps.contains(&step));
        if let Some(followed) = following {
            let traced: Vec<Traced> = followed
                .points
                .iter()
                .flat_map(|&point| {
                    [
                        Traced::Point(point),
                        Traced::Bone(world.point_holds[point].posture.bones[0]),
                    ]
                })
                .collect();
            world.trace(&traced);
        }
        let mut moves = Vec::new();
        for (body, made) in random.next_step().into_iter().enumerate() {
            if let Some(made) = made {
                moves.push((body, made));
                if step >= STANDS_FOR {
                    last[body] = (step, format!("{made:?}"));
                }
            }
        }
        step_world(&mut world, &moves);
        if let Some(followed) = following {
            seen.told += &phases_told(&world, &followed.points, step);
            world.trace(&[]);
            if followed.dump.is_some() {
                dumped.push(trunk_json(&world, step));
            }
        }
        let fighting = usize::from(step >= STANDS_FOR);
        for ribs in &ribs {
            for (order, &(rib, on, joint)) in ribs.iter().enumerate() {
                let bone = world.bones[rib];
                seen.root[order][fighting].take(strays(&world, on, bone.home_a, bone.a));
                seen.tip[order][fighting].take(strays(&world, on, bone.home_b, bone.b));
                let joint = &world.bone_joints[joint];
                seen.stretch[order][fighting].take(joint.stress * 100.0);
            }
        }
        let mut most = [0.0_f64; 3];
        for tie in &world.bone_attachments {
            if !tie.broken {
                let kind = kind_of(world.bones[tie.bone].part);
                most[kind] = most[kind].max(world.bone_tie_slip(tie) * world.mm_per_px());
            }
        }
        for (slip, most) in seen.slip.iter_mut().zip(most) {
            slip[fighting].take(most);
        }
        for body in 0..2 {
            if let (Some(now), Some(stood)) = (chest_depth(&world, body), stood[body]) {
                seen.depth[fighting].take((now / stood - 1.0).abs() * 100.0);
            }
            if let Some(under) = cage_under_the_skin(&world, body) {
                for (spread, under) in seen.under.iter_mut().zip(under) {
                    // Its least is what matters: the spread tells the most.
                    spread[fighting].take(-under);
                }
            }
        }
        for punch in world.landed_punches() {
            if punch.struck == Struck::Head {
                seen.hits += 1;
                landed.push((step, world.stats.contusion_events));
            }
        }
        landed.retain(|&(on, before)| {
            let bruised = world.stats.contusion_events > before;
            seen.bruising += usize::from(bruised);
            !bruised && step < on + 30
        });
        // What tore on this step.
        let events: Vec<_> = world.journal().map_or(Vec::new(), |journal| {
            let new = journal.events[told..].to_vec();
            told = journal.events.len();
            new
        });
        for event in events {
            if matches!(event.kind, EventKind::JointSlipped | EventKind::JointTorn) {
                seen.joints += 1;
                say!(
                    seen.told,
                    "    fight {seed}, step {step}: {}: {}",
                    event.kind.describe(),
                    crate::inspect::subject_name(&world, event.subject)
                );
                continue;
            }
            let ends: Vec<usize> = match (event.kind, event.subject) {
                (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(index)) => {
                    let spring = &world.springs[index];
                    vec![spring.a, spring.b]
                }
                (EventKind::MuscleOffBone, Subject::BoneTie(index)) => {
                    let tie = world.bone_attachments[index];
                    seen.torn_ties[kind_of(world.bones[tie.bone].part)] += 1;
                    vec![tie.point]
                }
                _ => continue,
            };
            let on: Vec<BonePart> = ends
                .iter()
                .filter_map(|&point| {
                    world
                        .bone_attachments
                        .iter()
                        .find(|tie| tie.point == point)
                        .map(|tie| world.bones[tie.bone].part)
                })
                .collect();
            let body = usize::from(world.points[ends[0]].body);
            let trunk = {
                let (rig, _) = fighter_of(&world, body);
                world.points[ends[0]].sheet == world.bones[rig.pelvis].sheet
            };
            if !trunk {
                seen.in_limbs += 1;
                continue;
            }
            let at_a_rib = on.contains(&BonePart::Rib);
            if at_a_rib {
                seen.at_ribs += 1;
            } else {
                seen.in_trunk += 1;
            }
            let down = world.fighter_fallen(body);
            let places: Vec<String> = ends
                .iter()
                .map(|&point| {
                    let (forward, up) = place_in_chest(&world, point);
                    format!("point {point} {forward:.0} cm forward {up:.0} up")
                })
                .collect();
            say!(
                seen.told,
                "    fight {seed}, step {step}: {} in {}'s trunk, {} ({}; {} {:.2} against {:.2}); it is {}, {} steps after {}",
                event.kind.describe(),
                ["the left fighter", "the right fighter"][body],
                if at_a_rib {
                    "at a rib's flesh".to_string()
                } else {
                    format!("away from the ribs (tied to {on:?})")
                },
                places.join(", "),
                format!("{:?}", event.measure).to_lowercase(),
                event.value,
                event.limit,
                if down { "down" } else { "on its feet" },
                step.saturating_sub(last[body].0),
                last[body].1,
            );
        }
    }
    if let Some(path) = followed.and_then(|followed| followed.dump) {
        std::fs::write(path, dumped.join("\n") + "\n").expect("RP_DUMP's file");
    }
    seen
}

#[test]
#[ignore = "prints whether a fighter's rib cage holds together in random fights; run with --ignored --nocapture"]
fn print_rib_cage() {
    let number = |name: &str, usual: f64| -> f64 {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(usual)
    };
    let only = std::env::var("RP_SEED")
        .ok()
        .map(|_| number("RP_SEED", 1.0) as u64);
    let fights = only.map_or(number("RP_FIGHTS", 12.0) as usize, |_| 1);
    let seconds = number("RP_SECONDS", 20.0);
    let played = all_in_order(fights, |index| {
        watched(only.unwrap_or(index as u64 + 1), seconds)
    });
    let mut all = Seen {
        root: vec![Default::default(); played[0].root.len()],
        tip: vec![Default::default(); played[0].tip.len()],
        stretch: vec![Default::default(); played[0].stretch.len()],
        ties: played[0].ties,
        ..Seen::default()
    };
    let mut torn = [0; 2];
    for seen in &played {
        print!("{}", seen.told);
        for order in 0..all.root.len() {
            for at in 0..2 {
                all.root[order][at].join(&seen.root[order][at]);
                all.tip[order][at].join(&seen.tip[order][at]);
                all.stretch[order][at].join(&seen.stretch[order][at]);
            }
        }
        for kind in 0..3 {
            all.torn_ties[kind] += seen.torn_ties[kind];
            for at in 0..2 {
                all.slip[kind][at].join(&seen.slip[kind][at]);
            }
        }
        for at in 0..2 {
            for (sum, under) in all.under.iter_mut().zip(&seen.under) {
                sum[at].join(&under[at]);
            }
            all.depth[at].join(&seen.depth[at]);
        }
        all.at_ribs += seen.at_ribs;
        all.in_trunk += seen.in_trunk;
        all.in_limbs += seen.in_limbs;
        all.joints += seen.joints;
        all.hits += seen.hits;
        all.bruising += seen.bruising;
        torn[0] += usize::from(seen.at_ribs > 0);
        torn[1] += usize::from(seen.at_ribs + seen.in_trunk + seen.in_limbs > 0);
    }
    println!("{fights} fights of {seconds:.0} s. Each reading: average / 99% / most.");
    for order in 0..all.root.len() {
        println!(
            "  rib {} (1 the lowest), mm off its place: root standing {} fighting {}; tip standing {} fighting {}; its joint stretched, %: standing {} fighting {}",
            order + 1,
            all.root[order][0].told(),
            all.root[order][1].told(),
            all.tip[order][0].told(),
            all.tip[order][1].told(),
            all.stretch[order][0].told(),
            all.stretch[order][1].told(),
        );
    }
    for kind in 0..3 {
        println!(
            "  muscle on {}: {} ties; the farthest pulled off its place, mm: standing {} fighting {}; torn off {}",
            KINDS[kind],
            all.ties[kind],
            all.slip[kind][0].told(),
            all.slip[kind][1].told(),
            all.torn_ties[kind],
        );
    }
    println!(
        "  the chest's depth off how it stood, %: standing {} fighting {}",
        all.depth[0].told(),
        all.depth[1].told()
    );
    for (name, under) in ["the breastbone", "the ribs' front ends"]
        .iter()
        .zip(&all.under)
    {
        let near = |mm: f32| under[1].0.iter().filter(|&&out| out > -mm).count();
        println!(
            "  {name} under the skin, mm, negative: standing {} fighting {}; fighter-steps within 10 mm of it {}, within 5 {}, outside it {}",
            under[0].told(),
            under[1].told(),
            near(10.0),
            near(5.0),
            near(0.0),
        );
    }
    println!(
        "  torn: {} at a rib's flesh, {} elsewhere in the trunk, {} in the limbs; {} joints slipped or torn; fights with something torn at a rib {}, anywhere {} of {fights}",
        all.at_ribs, all.in_trunk, all.in_limbs, all.joints, torn[0], torn[1]
    );
    println!(
        "  punches that counted on the head: {}, of which left a bruise {}",
        all.hits, all.bruising
    );
}

/// Each fibre and tie the world's journal says tore, a line each: the step it
/// tore on, where its flesh lies in its body, by the bones it keeps its place
/// on, and what stretched it.
fn torn_places(world: &World) -> String {
    let mut out = String::new();
    let Some(journal) = world.journal() else {
        return out;
    };
    for event in &journal.events {
        let ends = match (event.kind, event.subject) {
            (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(index)) => {
                vec![world.springs[index].a, world.springs[index].b]
            }
            (EventKind::MuscleOffBone, Subject::BoneTie(index)) => {
                vec![world.bone_attachments[index].point]
            }
            _ => continue,
        };
        let places: Vec<String> = ends
            .iter()
            .map(|&point| {
                let (forward, up) = place_in_chest(world, point);
                let on = world.point_holds[point].posture.bones[0];
                format!(
                    "point {point} on {} ({forward:.0} cm forward, {up:.0} up)",
                    crate::inspect::bone_name(world, on)
                )
            })
            .collect();
        say!(
            out,
            "      step {}: {} between {} ({:.2} against {:.2})",
            event.step,
            event.kind.describe(),
            places.join(" and "),
            event.value,
            event.limit
        );
    }
    out
}

/// How limp fighters lie after they fall, with a whole rib cage and with the
/// four loose ribs before it (`cargo test --release --lib print_limp_falls --
/// --ignored --nocapture`): the right fighter, told to move or standing, is let
/// go limp and shoved over from the front or from behind, and lies as it falls.
/// For each fall: how high its head, its chest and its hips lie two and a half
/// seconds later, what tore or slipped, and how far the lowest bone of its
/// chest sank into the floor. `RP_TELL=1` lists what tore in the falls with a
/// whole cage, when and where, and `RP_DRAW=FILE` writes where each lies for
/// `tools/draw_moment.py`, the falls one after another, whole cage first.
#[test]
#[ignore = "prints how limp fighters lie with and without a whole rib cage; run with --ignored --nocapture"]
fn print_limp_falls() {
    let mut falls: Vec<(Option<Move>, usize, f64)> = Vec::new();
    for made in [
        None,
        Some(Move::Jab),
        Some(Move::Cross),
        Some(Move::StepOut),
    ] {
        for delay in [6, 14] {
            for shove in [-90.0, -40.0, 40.0, 90.0] {
                falls.push((made, delay, shove));
            }
        }
    }
    let lies = |caged: bool, (made, delay, shove): (Option<Move>, usize, f64)| {
        let mut settings = ai_settings();
        settings.push(("fighter_rib_cage".to_string(), caged.to_string()));
        let mut world = with_ais(create_side_fighters_with(
            Materials::default(),
            1.3,
            &settings,
        ));
        world.keep_journal();
        let cm = world.mm_per_px() * 0.1;
        let (rig, _) = fighter_of(&world, 1);
        let mut sank = 0.0_f64;
        for step in 0..245 {
            if step == 80 + delay {
                world.drop_fighter(1, 10.0, shove);
            }
            let moves: Vec<(usize, Move)> = match made {
                Some(made) if step == 80 => vec![(1, made)],
                _ => Vec::new(),
            };
            step_world(&mut world, &moves);
            for bone in &world.bones {
                if bone.body == 1 && matches!(bone.part, BonePart::Rib | BonePart::Breastbone) {
                    sank = sank.max((bone.a.y.max(bone.b.y) - world.floor_y()) * cm);
                }
            }
        }
        let up = |bone: usize| {
            let bone = world.bones[bone];
            (world.floor_y() - (bone.a.y + bone.b.y) * 0.5) * cm
        };
        let stats = &world.stats;
        (
            [up(rig.skull), up(rig.thoracic), up(rig.pelvis)],
            stats.broken_muscle + stats.broken_skin,
            stats.broken_bone_joints + stats.bone_joint_subluxations,
            sank,
            crate::simulation::folded_joints::moment_json(&world, 0, rig.thoracic),
            torn_places(&world),
        )
    };
    let played = all_in_order(falls.len() * 2, |index| {
        lies(index % 2 == 0, falls[index / 2])
    });
    let tell = std::env::var("RP_TELL").is_ok();
    let mut drawn = Vec::new();
    let mut all = [([0.0; 3], 0, 0, 0usize, 0.0_f64); 2];
    println!("each: head / chest / hips up, cm; fibres torn; joints hurt; how far a rib sank into the floor, cm");
    for (index, (made, delay, shove)) in falls.iter().enumerate() {
        let mut told = String::new();
        let mut line = format!(
            "  {:>8} {delay:>2} steps, {shove:+4.0} N s:",
            made.map_or("standing".to_string(), |made| format!("{made:?}")),
        );
        for (side, name) in [(0, "whole cage"), (1, "loose ribs")] {
            let (up, torn, hurt, sank, moment, places) = &played[index * 2 + side];
            if tell && side == 0 {
                told += places;
            }
            line += &format!(
                "  {name} {:3.0} / {:3.0} / {:3.0}; {torn:>2}; {hurt}; {sank:4.1}",
                up[0], up[1], up[2]
            );
            for (sum, value) in all[side].0.iter_mut().zip(up) {
                *sum += value / falls.len() as f64;
            }
            all[side].1 += torn;
            all[side].2 += hurt;
            all[side].3 += usize::from(up[0] > 30.0);
            all[side].4 = all[side].4.max(*sank);
            drawn.push(moment.clone());
        }
        println!("{line}");
        print!("{told}");
    }
    for (side, name) in [(0, "whole cage"), (1, "loose ribs")] {
        let (up, torn, hurt, propped, sank) = all[side];
        println!(
            "{name}: on average head {:.0}, chest {:.0}, hips {:.0} cm up; head over 30 cm up in {propped} of {} falls; {torn} fibres torn, {hurt} joints hurt; a rib sank {sank:.1} cm at the most",
            up[0], up[1], up[2], falls.len()
        );
    }
    if let Ok(path) = std::env::var("RP_DRAW") {
        std::fs::write(path, drawn.join("\n") + "\n").expect("RP_DRAW's file");
    }
}
