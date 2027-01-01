//! How surely, how fast and how safely the movement AI gets its fighter up off
//! the floor by itself (`cargo test --release --lib print_ai_rises --
//! --ignored --nocapture`): the engine's own `tools/motion/mujoco/rising.py`,
//! which counts the same in practice, so that the two can be set side by side.
//!
//! `RP_RISES` times (120 if not) a fighter standing in its guard is let go
//! limp for a moment and shoved back or forward as it goes, so that it lies on
//! its back or its front in as many ways; the other fighter stands out of
//! reach and no key is pressed. Its AI (`RP_AIS`, `RP_SET`) has `SECONDS` from
//! when its muscles come back. It prints, by the side it lay on, how many
//! stood again and how soon, how many still stood one and three seconds on,
//! and every injury it came by from then until a second after it stood: a
//! person gets up off a floor without a scratch. With `RP_SHOVED=N` he is not let go limp
//! but shoved over as he stands, with N newton seconds, as `rise::a_fighter_shoved_over_gets_up`
//! does, back and forward by turns. `RP_TELL=1` prints each try,
//! `RP_WHERE=1` where the flesh gave way, by which rule and how long after its
//! muscles came back, summed up over the tries, and `RP_TRACE=N` follows try N
//! every tenth of a second (with `RP_DRAW=FILE` written as moments for
//! `tools/draw_moment.py` too).

use std::collections::BTreeMap;

use super::*;
use crate::inspect::{bare_bones, bone_name, shown, Shown};
use crate::simulation::journal::{Event, EventKind, Subject};
use crate::simulation::many_falls::{fighters_on, with_room};
use crate::simulation::on_all_cores::in_order;

/// How far apart the fighters stand, hip to hip, in body heights: the one
/// shoved forward does not reach the other.
const APART: f64 = 1.3;
/// The step it is let go on, its AI having moved it for a while, and how long
/// it has to get up once its muscles come back, in seconds.
const LET_GO: usize = 120;
const SECONDS: f64 = 8.0;

/// How a fighter lies, by its chest's lean: on its back past 45 degrees back,
/// on its front past 45 forward, and between the two folded up, sitting or on
/// its knees.
const LAY: [&str; 3] = ["on its back", "on its front", "folded up"];

/// What came of one try.
struct Rise {
    /// How it lay as its muscles came back (`LAY`).
    lay: usize,
    /// Seconds from when its muscles came back until it stood; none if it
    /// did not.
    up_after: Option<f64>,
    /// Whether it still stood one and three seconds after standing up.
    stayed: [bool; 2],
    /// The steps on which a bone of it showed through whole skin, and its
    /// other injuries by kind, after its muscles came back.
    bare: u32,
    hurt: BTreeMap<String, u32>,
    /// Where and by which rule its flesh gave way: how often, the sums of
    /// how far past the rule's limit it was and of when, in seconds after its
    /// muscles came back.
    places: BTreeMap<String, (u32, f64, f64)>,
    fell_again: u32,
}

/// Where `event` hurt a fighter, by the bone nearest it, what it did and the
/// rule and phase that decided it.
fn place_of(world: &World, event: &Event) -> String {
    let held = |point: usize| world.point_holds[point].posture.bones[0];
    let bone = match event.subject {
        Subject::BoneTie(tie) => Some(world.bone_attachments[tie].bone),
        Subject::Spring(spring) => Some(held(world.springs[spring].a)),
        Subject::Point(point) => Some(held(point)),
        Subject::Bone(bone) => Some(bone),
        Subject::Joint(joint) => Some(world.bone_joints[joint].a),
        _ => None,
    };
    let name = bone
        .filter(|&bone| bone < world.bones.len())
        .map_or("somewhere".to_string(), |bone| bone_name(world, bone));
    format!(
        "{:?} at {}, by {:?} in {}",
        event.kind,
        name.trim_start_matches("the left fighter's "),
        event.measure,
        event.phase
    )
}

/// A number from 0 up to 1 for try `seed`, the `n`th.
fn drawn(seed: u64, n: u64) -> f64 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(n.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn rise(seed: u64) -> Rise {
    let shoved: Option<f64> = (std::env::var("RP_SHOVED").ok())
        .map(|size| size.parse().expect("RP_SHOVED gives newton seconds"));
    let (mut world, width) = match shoved {
        Some(_) => with_room(fighters_at(APART)),
        None => (fighters_at(APART), crate::scenarios::SCENARIO_WIDTH),
    };
    let dt = world.materials.fixed_dt;
    let let_go = LET_GO
        + if shoved.is_some() {
            (60.0 * drawn(seed, 2)) as usize
        } else {
            0
        };
    let limp_for = 0.7 + 0.6 * drawn(seed, 0);
    let back = seed.is_multiple_of(2);
    // (Let go in its guard a fighter folds forward: it takes a harder shove
    // to lay it on its back.)
    let size = if back { 90.0 } else { 15.0 } + 45.0 * drawn(seed, 1);
    // (One shoved over is never limp: he gets up from when he goes down.)
    let mut wakes = let_go + (limp_for / dt) as usize + 1;
    let last = wakes + ((SECONDS + 3.2) / dt) as usize;
    let mut out = Rise {
        lay: 2,
        up_after: None,
        stayed: [false; 2],
        bare: 0,
        hurt: BTreeMap::new(),
        places: BTreeMap::new(),
        fell_again: 0,
    };
    world.keep_journal();
    let mut noted = 0;
    let mut was_down = false;
    let mut up_at = None;
    let trace = std::env::var("RP_TRACE").is_ok_and(|only| only.parse() == Ok(seed));
    let tells = trace || std::env::var("RP_TELL").is_ok();
    for step in 0..last {
        let mut input = InputState::default();
        match shoved {
            Some(size) if step == let_go => {
                let size = if back { -size } else { size } as i32;
                input.moves[0] = Some((0, Move::Shoved(size)));
                wakes = usize::MAX;
            }
            None if step == let_go => {
                world.drop_fighter(0, limp_for, if back { size } else { -size });
            }
            _ => {}
        }
        world.step(dt, &input, width);
        let down = world.fighter_fallen(0);
        if shoved.is_some() && down && wakes == usize::MAX {
            wakes = step;
        }
        if trace && step + 3 >= let_go && step % 6 == 0 {
            let (rig, frame) = crate::simulation::reading::fighter_of(&world, 0);
            let at = |place: Vec2| frame.own(place);
            println!(
                "  {:5.2} s after it was let go: {}, chest {:+4.0} degrees, hips {:.2} high {:+.2} on, neck {:.2}, head {:.2}, strength {:.2}",
                (step as f64 - let_go as f64) * dt,
                if down { "down" } else { "up  " },
                chest_lean(&world, 0).to_degrees(),
                at(world.bones[rig.pelvis].b).1,
                at(world.bones[rig.pelvis].b).0,
                at(world.chest_ends(&rig).1).1,
                at(world.bones[rig.skull].b).1,
                world.muscle_strength(0)
            );
            if let Ok(path) = std::env::var("RP_DRAW") {
                use std::io::Write as _;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("RP_DRAW names a file to write");
                let moment =
                    crate::simulation::folded_joints::moment_json(&world, step, rig.pelvis);
                writeln!(file, "{moment}").expect("write the moment");
            }
        }
        if step == wakes {
            let lean = chest_lean(&world, 0).to_degrees();
            out.lay = if lean.abs() < 45.0 {
                2
            } else {
                usize::from(lean > 0.0)
            };
            noted = world.journal().map_or(0, |journal| journal.events.len());
        }
        if step > wakes {
            let now = (step - wakes) as f64 * dt;
            if !down && was_down && up_at.is_none() && now <= SECONDS {
                up_at = Some(now);
                out.up_after = up_at;
            }
            if let Some(up) = up_at {
                out.fell_again += u32::from(down && !was_down);
                for (at, stayed) in [1.0, 3.0].into_iter().zip(&mut out.stayed) {
                    if (now - up - at).abs() < dt / 2.0 {
                        *stayed = out.fell_again == 0;
                    }
                }
            }
            if up_at.is_none_or(|up| now < up + 1.0) {
                let bare: Vec<_> = (bare_bones(&world).into_iter())
                    .filter(|bare| {
                        world.bones[bare.bone].body == 0
                            && shown(&world, bare) == Some(Shown::Whole)
                    })
                    .collect();
                out.bare += u32::from(!bare.is_empty());
                if tells {
                    for bare in bare {
                        println!(
                            "  {now:.2} s after it came to: {} shows, {bare:?}",
                            bone_name(&world, bare.bone)
                        );
                    }
                }
                let events: Vec<Event> = world.journal().map_or(Vec::new(), |journal| {
                    journal.events[noted..]
                        .iter()
                        .filter(|event| hurts(event.kind))
                        .filter(|event| match event.subject {
                            Subject::Joint(joint) => {
                                world.bones[world.bone_joints[joint].a].body == 0
                            }
                            Subject::Bone(bone) => world.bones[bone].body == 0,
                            // (The other fighter stands by itself, out of reach.)
                            _ => true,
                        })
                        .copied()
                        .collect()
                });
                for event in events {
                    *out.hurt.entry(format!("{:?}", event.kind)).or_default() += 1;
                    let place = out.places.entry(place_of(&world, &event)).or_default();
                    place.0 += 1;
                    place.1 += event.value / event.limit.abs().max(1.0e-9);
                    place.2 += now;
                }
            }
            noted = world.journal().map_or(0, |journal| journal.events.len());
        }
        was_down = down;
    }
    out
}

fn hurts(kind: EventKind) -> bool {
    use EventKind::*;
    matches!(
        kind,
        JointSlipped
            | JointTorn
            | BoneBroken
            | BoneBrokenOpen
            | SkinPiercedByBone
            | MuscleOffBone
            | SkinTorn
            | MuscleTorn
    )
}

#[test]
#[ignore = "lays the AI's fighter down again and again and counts how it gets up; run with --ignored --nocapture"]
fn print_ai_rises() {
    let count: usize =
        std::env::var("RP_RISES").map_or(120, |count| count.parse().expect("a count"));
    let first: usize =
        std::env::var("RP_FIRST").map_or(0, |first| first.parse().expect("a try's number"));
    let tell = std::env::var("RP_TELL").is_ok();
    let mut tries = Vec::new();
    in_order(
        count,
        |index| rise((first + index) as u64),
        |index, came| {
            if tell {
                println!(
                    "try {}: lay {}, {}, fell again {}, bone through whole skin on {} steps, {:?}",
                    first + index,
                    LAY[came.lay],
                    came.up_after
                        .map_or("never up".to_string(), |up| format!("up after {up:.2} s")),
                    came.fell_again,
                    came.bare,
                    came.hurt
                );
            }
            tries.push(came);
        },
    );
    for (name, which) in [
        (LAY[0], Some(0)),
        (LAY[1], Some(1)),
        (LAY[2], Some(2)),
        ("all", None),
    ] {
        let these: Vec<&Rise> = tries
            .iter()
            .filter(|came| which.is_none_or(|lay| came.lay == lay))
            .collect();
        let mut times: Vec<f64> = these.iter().filter_map(|came| came.up_after).collect();
        times.sort_by(f64::total_cmp);
        let share = |count: usize, of: usize| 100.0 * count as f64 / of.max(1) as f64;
        let stayed = |at: usize| {
            let kept = these
                .iter()
                .filter(|came| came.up_after.is_some() && came.stayed[at])
                .count();
            share(kept, times.len())
        };
        println!(
            "{name:15} {:4} tries: {:3.0}% up within 3 s, {:3.0}% within {SECONDS:.0}; {}still standing 1 s on {:.0}%, 3 s on {:.0}%",
            these.len(),
            share(times.iter().filter(|&&up| up <= 3.0).count(), these.len()),
            share(times.len(), these.len()),
            times.get(times.len() / 2).map_or(String::new(), |middle| format!(
                "{middle:.1} s at the middle, {:.1} the slowest tenth; ",
                times[(times.len() * 9 / 10).min(times.len() - 1)]
            )),
            stayed(0),
            stayed(1)
        );
    }
    let mut hurt: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for came in &tries {
        for (kind, count) in &came.hurt {
            let entry = hurt.entry(kind.clone()).or_default();
            entry.0 += 1;
            entry.1 += count;
        }
    }
    if std::env::var("RP_WHERE").is_ok() {
        let mut places: BTreeMap<&String, (u32, u32, f64, f64)> = BTreeMap::new();
        for came in &tries {
            for (place, &(times, past, when)) in &came.places {
                let entry = places.entry(place).or_default();
                entry.0 += 1;
                entry.1 += times;
                entry.2 += past;
                entry.3 += when;
            }
        }
        let mut places: Vec<_> = places.into_iter().collect();
        places.sort_by_key(|(_, (_, times, _, _))| std::cmp::Reverse(*times));
        for (place, (tries, times, past, when)) in places.into_iter().take(40) {
            println!(
                "  {place}: {times} times in {tries} tries, at {:.2} of the limit, {:.2} s in",
                past / f64::from(times),
                when / f64::from(times)
            );
        }
    }
    println!(
        "hurt by getting up, in {count} tries: bone through whole skin in {} (on {} steps){}",
        tries.iter().filter(|came| came.bare > 0).count(),
        tries.iter().map(|came| came.bare).sum::<u32>(),
        hurt.iter()
            .map(|(kind, (tries, count))| format!("; {kind} in {tries} ({count})"))
            .collect::<String>()
    );
}

/// A fighter that goes down stays its AI's to move, with no key answered, and
/// lies limp only while knocked out.
#[test]
fn a_fighter_down_stays_with_its_ai() {
    let mut world = fighters_at(APART);
    for _ in 0..LET_GO {
        step_world(&mut world, &[]);
    }
    assert!(world.ai_moving(0) && !world.fighter_fallen(0));
    world.drop_fighter(0, 0.5, -30.0);
    for _ in 0..20 {
        step_world(&mut world, &[]);
    }
    assert!(world.fighter_fallen(0), "let go limp, it is down");
    assert!(!world.ai_moving(0), "limp, nothing moves it");
    assert!(world.muscle_strength(0) < 1.0e-9, "its muscles have let go");
    // Come to, and its muscles back.
    for _ in 0..60 {
        step_world(&mut world, &[(0, Move::Jab)]);
    }
    assert!(world.fighter_fallen(0), "a second later it is down still");
    assert!(!world.knocked_out(0), "but no longer knocked out");
    assert!(world.ai_moving(0), "its AI moves it, come to");
    assert!(!world.hips_held(0), "and nothing holds its hips");
    assert!(world.muscle_strength(0) > 0.99, "its muscles are back");
    let ai = world.bodies[0].ai.as_ref().expect("its AI");
    assert!(
        !ai.punching(),
        "a key pressed while it is down does nothing"
    );
    for (body, told) in [(0, 1.0), (1, 0.0)] {
        let ai = world.bodies[body].ai.as_ref().expect("its AI");
        let (seen, base) = world.ai_senses(body, ai);
        assert_eq!(seen[base + POSE_JOINTS], told, "who is told it is down");
    }
}

/// Let go limp onto its knees and its front, a fighter never has a knee's
/// joint sink to the floor, as its flesh alone would let it, however hard it tips
/// over: it bears on a knee 53 mm round and as firm as bone, where with that taken
/// from the floor nothing but flesh is under the joint.
#[test]
fn a_knee_on_the_floor_bears_on_bone() {
    let lowest = |bears: bool, tipped: f64| {
        let mut world = fighters_on(&[], APART);
        if !bears {
            world.lift_knees_off_the_floor();
        }
        for _ in 0..LET_GO {
            step_world(&mut world, &[]);
        }
        world.drop_fighter(0, 10.0, tipped);
        let (rig, _) = crate::simulation::reading::fighter_of(&world, 0);
        let mut lowest = f64::INFINITY;
        for _ in 0..150 {
            step_world(&mut world, &[]);
            for shin in rig.shins {
                let up = (world.floor_y() - world.bones[shin].a.y) * world.mm_per_px();
                lowest = lowest.min(up);
            }
        }
        lowest
    };
    for (kind, bears, wanted) in [
        ("borne by its bone", true, 48.0..54.0),
        ("borne by flesh alone", false, 0.0..40.0),
    ] {
        let falls = crate::simulation::on_all_cores::all_in_order(4, |at| {
            lowest(bears, [-10.0, -20.0, -30.0, -40.0][at])
        });
        println!("{kind}: a knee's joint over the floor at the lowest, mm: {falls:.0?}");
        for up in falls {
            assert!(
                wanted.contains(&up),
                "{kind}: a knee's joint came down to {up:.0} mm over the floor"
            );
        }
    }
}
