//! Where and when flesh tears in random side-view fights: a printing
//! diagnostic (`print_torn_places`). Tests only.

use super::*;
use crate::inspect::subject_name;
use crate::simulation::on_all_cores::{in_order, say};
use std::collections::BTreeMap;

/// How long after a fighter went down its tears still count as its fall's, in
/// seconds.
const FALLING: f64 = 1.0;

/// How near, in pixels, a tear lies to the other fighter's flesh to count as
/// made against it.
const AT_THE_OTHER: f64 = 12.0;

/// When a fiber tore: standing against the other fighter, standing clear of
/// it, in the first second of a fall, and lying or rising after it.
const WHEN: [&str; 4] = ["against the other", "standing clear", "falling", "down"];

/// Prints how many fibers of skin and muscle tore at each place of the body in
/// random side-view fights, and when ([`WHEN`]), the places that tear most
/// first, then the fights that tore most (`cargo test --release --lib
/// print_torn_places -- --ignored --nocapture`). `RP_FIGHTS` (default 16),
/// `RP_FIRST`, `RP_SEED`, and `RP_SECONDS` (default 20) choose the fights, and
/// `RP_SET` the settings, as `print_folded_joints` takes them. `RP_EACH=1`
/// prints each tear too: its step, the fiber, how far it was stretched, how
/// long before it that fighter was last struck, and what stretched it: how far
/// its bones alone would have, how far off them its ends lay, and how the
/// joints between them were bent ([`on_its_bones`]). `RP_DRAW=FILE` with
/// `RP_SEED=N RP_FIBER=N RP_FROM=STEP RP_EVERY=N` writes twelve moments of
/// that fight round that fiber, both fighters', for `tools/draw_flesh.py`.
#[test]
#[ignore]
fn print_torn_places() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let fights = number("RP_FIGHTS").map_or(16, |fights| fights as u64);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let seconds = number("RP_SECONDS").unwrap_or(20.0);
    let seeds: Vec<u64> = match number("RP_SEED") {
        Some(seed) => vec![seed as u64],
        None => (first..first + fights).collect(),
    };
    let mut places: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut by_fight: Vec<(u32, u64)> = Vec::new();
    in_order(
        seeds.len(),
        |index| torn_in(seeds[index], seconds),
        |index, (torn, told)| {
            if std::env::var("RP_EACH").is_ok() {
                print!("{told}");
            }
            by_fight.push((torn.values().flatten().sum(), seeds[index]));
            for (place, when) in torn {
                let entry = places.entry(place).or_default();
                for (sum, count) in entry.iter_mut().zip(when) {
                    *sum += count;
                }
            }
        },
    );
    let mut places: Vec<(String, [u32; 4])> = places.into_iter().collect();
    places.sort_by_key(|(_, when)| std::cmp::Reverse(when.iter().sum::<u32>()));
    println!(
        "fibers torn in {} fights of {seconds:.0} s, by place and when:",
        seeds.len()
    );
    println!(
        "  {:<34} {:>18} {:>15} {:>8} {:>6}",
        "", WHEN[0], WHEN[1], WHEN[2], WHEN[3]
    );
    let mut all = [0; 4];
    for (place, when) in &places {
        println!(
            "  {place:<34} {:>18} {:>15} {:>8} {:>6}",
            when[0], when[1], when[2], when[3]
        );
        for (sum, count) in all.iter_mut().zip(when) {
            *sum += count;
        }
    }
    println!(
        "  {:<34} {:>18} {:>15} {:>8} {:>6}",
        "in all", all[0], all[1], all[2], all[3]
    );
    by_fight.sort_by_key(|&(torn, seed)| (std::cmp::Reverse(torn), seed));
    let most: Vec<String> = (by_fight.iter().take(8))
        .map(|(torn, seed)| format!("fight {seed}: {torn}"))
        .collect();
    println!("  the most: {}", most.join(", "));
}

/// Where the bones alone would have the flesh at point `index` now: at its
/// tie to one, midway between its ties to several, or where its place on the
/// skeleton is; and the bones that have it there.
fn on_its_bones(world: &World, index: usize) -> Option<(Vec2, Vec<usize>)> {
    let ties: Vec<(Vec2, usize)> = (world.bone_attachments.iter())
        .filter(|tie| tie.point == index && !tie.broken)
        .map(|tie| {
            let bone = &world.bones[tie.bone];
            let length = bone.rest_length.max(EPSILON);
            let (tau, sigma) = (tie.t + tie.along / length, tie.across / length);
            (shaped_bones::on_bone(bone.a, bone.b, tau, sigma), tie.bone)
        })
        .collect();
    if ties.is_empty() {
        let posture = world.point_holds[index].posture;
        let bones = (0..2).filter(|&slot| posture.weights[slot] > 0.05);
        return Some((
            world.posture_target(index)?,
            bones.map(|slot| posture.bones[slot]).collect(),
        ));
    }
    let share = 1.0 / ties.len() as f64;
    let middle = (ties.iter()).fold(Vec2::default(), |sum, tie| add(sum, scale(tie.0, share)));
    Some((middle, ties.into_iter().map(|(_, bone)| bone).collect()))
}

/// The joints between the bones `from` and the bones `to`, on the shortest way.
fn joints_between(world: &World, from: &[usize], to: &[usize]) -> Vec<usize> {
    let mut ways: Vec<(usize, Vec<usize>)> = from.iter().map(|&bone| (bone, Vec::new())).collect();
    let mut at = 0;
    while at < ways.len() {
        let (bone, way) = ways[at].clone();
        if to.contains(&bone) && !way.is_empty() {
            return way;
        }
        for (index, joint) in world.bone_joints.iter().enumerate() {
            let next = match bone {
                _ if joint.muscle_only || joint.broken => continue,
                bone if bone == joint.a => joint.b,
                bone if bone == joint.b => joint.a,
                _ => continue,
            };
            if !ways.iter().any(|(seen, _)| *seen == next) {
                ways.push((next, way.iter().copied().chain([index]).collect()));
            }
        }
        at += 1;
    }
    Vec::new()
}

/// What the punch of the arm that point `index` is of does, if it is throwing
/// one.
fn how_its_punch_goes(world: &World, index: usize) -> &'static str {
    let point = &world.points[index];
    let body = usize::from(point.body);
    let Some(side) = fighter::arm_of_sheet(point.sheet) else {
        return "";
    };
    let Some(rig) = (world.bodies.get(body)).and_then(|state| state.fighter.as_ref()) else {
        return "";
    };
    let limb = world.bones[rig.hands[side.index()]].limb;
    if world.fist_in_flight(body, limb) {
        "its punch on its way, "
    } else if world.punch_landed(body, limb) {
        "its punch landed, "
    } else if world.striking(body, limb) {
        "its punch coming back unlanded, "
    } else {
        "no punch of it, "
    }
}

/// Which flesh of the other fighter the skin at point `index` lies in, or has in
/// it, and how deep: the bone each hangs on, and which way it pushes this skin,
/// as the share of that push along the bone this skin hangs on.
fn pressed_by(world: &World, index: usize) -> String {
    let hangs_on = |point: usize| world.point_holds[point].posture.bones[0];
    let own = &world.bones[hangs_on(index)];
    let along = normalized(subtract(own.b, own.a), Vec2 { x: 1.0, y: 0.0 });
    let mut found = Vec::new();
    for outline in &world.outlines {
        let points = outline.points();
        for (edge, &a) in points.iter().enumerate() {
            let b = points[(edge + 1) % points.len()];
            if world.points[a].layer != TissueLayer::Skin {
                continue;
            }
            let mut lies_in = |point: usize, sign: f64, other: usize| {
                let (p, q) = (world.points[a].position, world.points[b].position);
                let line = subtract(q, p);
                let Some(out) = outline::outward_normal(p, q, outline.outward()) else {
                    return;
                };
                let off = subtract(world.points[point].position, p);
                let share = dot(off, line) / dot(line, line).max(EPSILON);
                let deep = -dot(off, out);
                if (0.0..=1.0).contains(&share) && deep > 0.5 && deep < 32.0 {
                    found.push(format!(
                        "{} {deep:.0} deep, {:+.1} along",
                        crate::inspect::bone_name(world, hangs_on(other)),
                        sign * dot(out, along)
                    ));
                }
            };
            let part = |point: usize| (world.points[point].body, world.points[point].sheet);
            if part(a).0 != part(index).0 && world.parts_meet(part(index), part(a)) {
                lies_in(index, 1.0, a);
            }
            if a == index || b == index {
                for (point, flesh) in world.points.iter().enumerate() {
                    if flesh.body != part(index).0
                        && flesh.layer == TissueLayer::Skin
                        && flesh.surface_depth < 0.5
                        && world.parts_meet(part(index), part(point))
                    {
                        lies_in(point, -1.0, point);
                    }
                }
            }
        }
    }
    found.dedup();
    if found.is_empty() {
        String::from("nothing")
    } else {
        found.join(" and ")
    }
}

/// What stretches fiber `index` now, as a line ([`on_its_bones`]).
fn what_stretches(world: &World, index: usize) -> String {
    let (spring, wear) = (&world.springs[index], &world.spring_wear[index]);
    let ends = [spring.a, spring.b].map(|end| on_its_bones(world, end).map(|on| (end, on)));
    let [Some((a, (at_a, bones_a))), Some((b, (at_b, bones_b)))] = ends else {
        return String::from("no bone has it");
    };
    // How far an end lies off its bones, along the first of them from its `a`
    // end to its `b`, and across it.
    let off = |end: usize, at: Vec2, bones: &[usize]| {
        let bone = &world.bones[bones[0]];
        let along = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
        let gone = subtract(world.points[end].position, at);
        format!("{:+.1} {:+.1}", dot(gone, along), cross(along, gone))
    };
    let mut between = joints_between(world, &bones_a, &bones_b);
    for bones in [&bones_a, &bones_b] {
        // An end that two bones share lies over the joint between them.
        if let [p, q] = bones[..] {
            between.extend(joints_between(world, &[p], &[q]));
        }
    }
    between.sort_unstable();
    between.dedup();
    let bent: Vec<String> = (between.into_iter())
        .filter(|&joint| !world.bone_joints[joint].fixed)
        .map(|index| {
            let joint = &world.bone_joints[index];
            let turn = soft::JointTurn::of(joint, &world.bones);
            format!(
                "{} {:+.0} of {:.0} to {:.0}",
                crate::inspect::joint_name(world, index),
                wrap_angle(turn.angle - joint.rest_angle).to_degrees(),
                joint.min_angle.to_degrees(),
                joint.max_angle.to_degrees(),
            )
        })
        .collect();
    format!(
        "its bones alone {:.2}, ends off them {} and {} px; {}; {}pressed by {}",
        distance(at_a, at_b) / (spring.rest * wear.prestretch).max(EPSILON),
        off(a, at_a, &bones_a),
        off(b, at_b, &bones_b),
        bent.join(", "),
        how_its_punch_goes(world, a),
        [a, b].map(|end| pressed_by(world, end)).join(" / "),
    )
}

/// How each part of the other fighter near `at` stands to `part`, a body and
/// a sheet of its flesh: how near their bones come against the flesh both
/// carry, what each is doing, and whether they meet or pass each other.
fn who_meets_it(world: &World, part: (u8, u8), at: Vec2) -> String {
    let mut lines = Vec::new();
    let mut seen: Vec<(u8, u8)> = Vec::new();
    for other in &world.bones {
        let theirs = (other.body, other.sheet);
        if other.body == part.0 || seen.contains(&theirs) {
            continue;
        }
        seen.push(theirs);
        let of = |wanted: (u8, u8)| {
            (0..world.bones.len())
                .filter(move |&bone| (world.bones[bone].body, world.bones[bone].sheet) == wanted)
        };
        let nearest = of(part)
            .flat_map(|p| of(theirs).map(move |q| (p, q)))
            .map(|(p, q)| {
                let (first, second) = (&world.bones[p], &world.bones[q]);
                let apart = closest_segment_points(first.a, first.b, second.a, second.b);
                let flesh = first.flesh + second.flesh;
                (apart.distance / flesh.max(EPSILON), p, q, flesh)
            })
            .min_by(|p, q| p.0.total_cmp(&q.0));
        let near = of(theirs).any(|bone| {
            let bone = &world.bones[bone];
            distance_to_segment(at, bone.a, bone.b) < 45.0
        });
        let Some((share, p, q, flesh)) = nearest.filter(|_| near) else {
            continue;
        };
        lines.push(format!(
            "      {} and {}: {:.1} px, {share:.2} of their flesh; {:?} and {:?}; {}",
            crate::inspect::bone_name(world, p),
            crate::inspect::bone_name(world, q),
            share * flesh,
            world.stands(part.0, part.1),
            world.stands(theirs.0, theirs.1),
            if world.parts_meet(part, theirs) {
                "MEET"
            } else {
                "pass"
            },
        ));
    }
    lines.join("\n")
}

/// The moments of the one fight `RP_SEED` names round one fiber, as
/// `print_torn_places` writes them for `tools/draw_flesh.py`.
struct Moments {
    fiber: usize,
    from: usize,
    every: usize,
    file: String,
    drawn: Vec<String>,
}

impl Moments {
    /// What `RP_DRAW`, `RP_FIBER`, `RP_FROM` and `RP_EVERY` ask for, if
    /// anything.
    fn asked() -> Option<Self> {
        let number = |name: &str| -> Option<usize> { std::env::var(name).ok()?.parse().ok() };
        std::env::var("RP_SEED").ok()?;
        Some(Self {
            fiber: number("RP_FIBER")?,
            from: number("RP_FROM")?,
            every: number("RP_EVERY").unwrap_or(1).max(1),
            file: std::env::var("RP_DRAW").ok()?,
            drawn: Vec::new(),
        })
    }

    /// Notes step `step`, if it is one of the twelve.
    fn note(&mut self, world: &World, step: usize) {
        if step < self.from || (step - self.from) % self.every != 0 || self.drawn.len() >= 12 {
            return;
        }
        let spring = &world.springs[self.fiber];
        let (a, b) = (&world.points[spring.a], &world.points[spring.b]);
        let middle = midpoint(a.position, b.position);
        println!(
            "step {step}: fiber {:.2} of its length; {}",
            distance(a.position, b.position)
                / (spring.rest * world.spring_wear[self.fiber].prestretch).max(EPSILON),
            what_stretches(world, self.fiber),
        );
        println!("{}", who_meets_it(world, (a.body, a.sheet), middle));
        let flesh = |body: u8| folded_flesh::flesh_json(world, step, body, middle, 45.0);
        let own = flesh(a.body);
        self.drawn.push(format!(
            "{},\"fiber\":[[{:.2},{:.2}],[{:.2},{:.2}]],\"other\":{}}}",
            own.trim_end_matches('}'),
            a.position.x,
            a.position.y,
            b.position.x,
            b.position.y,
            flesh(1 - a.body)
        ));
        std::fs::write(&self.file, self.drawn.join("\n")).expect("RP_DRAW names a file to write");
    }
}

/// The fibers torn in fight `seed`, `seconds` long: "skin, hips" and so on,
/// each with how many tore at each time of [`WHEN`], and a line for each tear.
fn torn_in(seed: u64, seconds: f64) -> (BTreeMap<String, [u32; 4]>, String) {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    world.keep_journal();
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut torn: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut went_down = [None; 2];
    let mut struck = [0; 2].map(|step| (step, String::from("nothing")));
    let mut lines = String::new();
    let mut told = 0;
    let mut moments = Moments::asked();
    for step in 1..=(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        if let Some(moments) = &mut moments {
            moments.note(&world, step);
        }
        for punch in world.landed_punches() {
            let hit = format!(
                "{:?} by a {:?} at {:.1} m/s",
                punch.struck, punch.kind, punch.speed
            );
            struck[punch.on] = (step, hit);
        }
        for (body, since) in went_down.iter_mut().enumerate() {
            *since = world.fighter_fallen(body).then(|| since.unwrap_or(step));
        }
        let events: Vec<_> = world.journal().map_or(Vec::new(), |journal| {
            let new = journal.events[told..].to_vec();
            told = journal.events.len();
            new
        });
        for event in events {
            let (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(index)) =
                (event.kind, event.subject)
            else {
                continue;
            };
            let body = world.points[world.springs[index].a].body;
            let near = |point: &Point| {
                point.body != body
                    && hypot(point.position.x - event.at.x, point.position.y - event.at.y)
                        < AT_THE_OTHER
            };
            let when = match went_down[usize::from(body)] {
                Some(since) if (step - since) as f64 * dt < FALLING => 2,
                Some(_) => 3,
                None if world.points.iter().any(near) => 0,
                None => 1,
            };
            let side = usize::from(body);
            say!(
                lines,
                "    fight {seed}, step {step}: {} [{index}], {:?} {:.2} (limit {:.2}), {}; struck {} steps before, on the {}; {}",
                subject_name(&world, event.subject),
                event.measure,
                event.value,
                event.limit,
                WHEN[when],
                step - struck[side].0,
                struck[side].1,
                what_stretches(&world, index),
            );
            let place = subject_name(&world, event.subject);
            let place = place
                .replace("the left fighter's ", "")
                .replace("the right fighter's ", "");
            torn.entry(place).or_default()[when] += 1;
        }
    }
    (torn, lines)
}

/// Prints the fibers stretched nearest to tearing in random side-view fights,
/// torn or not: each with its place, the bones its ends are tied to, its
/// length in the body, the share of its tearing stretch it reached at the most
/// in each fight, averaged over the fights, and the steps it spent within a
/// fifth of tearing (`cargo test --release --lib print_strained_fibers --
/// --ignored --nocapture`; the fights and settings as `print_torn_places`
/// takes them). It tells what strains flesh in far fewer fights than counting
/// tears does.
#[test]
#[ignore]
fn print_strained_fibers() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let fights = number("RP_FIGHTS").map_or(8, |fights| fights as usize);
    let first = number("RP_FIRST").map_or(1, |first| first as u64);
    let seconds = number("RP_SECONDS").unwrap_or(10.0);
    // Of each fiber: the sum of its fights' greatest shares, and its steps
    // near tearing.
    let mut strained: Vec<(f64, u32)> = Vec::new();
    // Of each joint: the sums of the least and the greatest it was bent.
    let mut bent: Vec<(f64, f64)> = Vec::new();
    in_order(
        fights,
        |index| strained_in(first + index as u64, seconds),
        |_, (found, bends)| {
            bent.resize(bends.len(), (0.0, 0.0));
            for (sum, (least, most)) in bent.iter_mut().zip(bends) {
                sum.0 += least;
                sum.1 += most;
            }
            strained.resize(found.len().max(strained.len()), (0.0, 0));
            for (sum, (share, steps)) in strained.iter_mut().zip(found) {
                sum.0 += share;
                sum.1 += steps;
            }
        },
    );
    let world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    let mut order: Vec<usize> = (0..strained.len().min(world.springs.len())).collect();
    order.sort_by(|&p, &q| strained[q].0.total_cmp(&strained[p].0));
    let near: u32 = strained.iter().map(|(_, steps)| steps).sum();
    println!("steps of a fiber within a fifth of tearing, over {fights} fights of {seconds:.0} s: {near}");
    for index in order.into_iter().take(24) {
        let spring = &world.springs[index];
        let tied = |point: usize| -> String {
            let bones: Vec<String> = (world.bone_attachments.iter())
                .filter(|tie| tie.point == point)
                .map(|tie| crate::inspect::bone_name(&world, tie.bone))
                .collect();
            if bones.is_empty() {
                format!("{point}")
            } else {
                format!("{point} tied to {}", bones.join(" and "))
            }
        };
        println!(
            "  {:.2} {:>5} steps  [{index}] {}, {:.1} px long, from {} to {}",
            strained[index].0 / fights as f64,
            strained[index].1,
            subject_name(&world, Subject::Spring(index)),
            spring.rest * world.spring_wear[index].prestretch,
            tied(spring.a),
            tied(spring.b),
        );
    }
    println!(
        "the farthest each joint bent either way in a fight, averaged, and its range, in degrees:"
    );
    for (index, (joint, (least, most))) in world.bone_joints.iter().zip(&bent).enumerate() {
        let fights = fights as f64;
        println!(
            "  {:<44} {:>5.0} to {:>4.0}   range {:>5.0} to {:>4.0}",
            crate::inspect::joint_name(&world, index),
            (least / fights).to_degrees(),
            (most / fights).to_degrees(),
            joint.min_angle.to_degrees(),
            joint.max_angle.to_degrees(),
        );
    }
}

/// How near to tearing each fiber came in fight `seed`, `seconds` long: the
/// greatest share of its tearing stretch, and the steps past four fifths of
/// it; and how far each joint bent either way from rest, in radians.
fn strained_in(seed: u64, seconds: f64) -> (Vec<(f64, u32)>, Vec<(f64, f64)>) {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut found = vec![(0.0, 0); world.springs.len()];
    let mut bends = vec![(0.0f64, 0.0f64); world.bone_joints.len()];
    for _ in 0..(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for (joint, (least, most)) in world.bone_joints.iter().zip(&mut bends) {
            let angle = wrap_angle(
                super::soft::JointTurn::of(joint, &world.bones).angle - joint.rest_angle,
            );
            (*least, *most) = (least.min(angle), most.max(angle));
        }
        for (index, most) in found.iter_mut().enumerate() {
            let (spring, wear) = (&world.springs[index], &world.spring_wear[index]);
            let (a, b) = (&world.points[spring.a], &world.points[spring.b]);
            if spring.broken || a.is_ghost() || b.is_ghost() {
                continue;
            }
            let long = hypot(b.position.x - a.position.x, b.position.y - a.position.y);
            let stretch = long / (spring.rest * wear.prestretch).max(EPSILON);
            let share: f64 = stretch / wear.tear_stretch;
            most.0 = share.max(most.0);
            most.1 += u32::from(share > 0.8);
        }
    }
    (found, bends)
}
