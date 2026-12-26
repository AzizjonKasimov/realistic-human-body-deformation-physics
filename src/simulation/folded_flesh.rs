//! Where and when flesh folds over on itself in random side-view fights, and
//! whether that is what tears it: a printing diagnostic
//! (`print_folded_flesh`). Tests only.

use super::*;
use crate::inspect::subject_name;
use crate::simulation::on_all_cores::in_order;
use std::collections::BTreeMap;

/// A triangle this much of its built area or less, but not yet turned over,
/// is squeezed flat.
const FLAT: f64 = 0.1;

/// A triangle turned over by this share of its built area counts as flesh
/// turned inside out rather than creased, as the watchdog counts it.
const INSIDE_OUT: f64 = -0.25;

/// A fiber torn within so many steps of a triangle on either of its ends
/// folding over is torn beside a fold.
const BESIDE_STEPS: usize = 3;

/// How a triangle of flesh lies against how it was built: its area now as a
/// share of its built area, less than nothing where it has turned over;
/// `None` for one no longer flesh, or of no size to tell by.
pub(crate) fn share_of_built(world: &World, triangle: &Triangle) -> Option<f64> {
    if !world.triangle_alive(triangle) {
        return None;
    }
    let corners = [triangle.a, triangle.b, triangle.c];
    let [a, b, c] = corners.map(|corner| world.points[corner].home);
    let built = signed_area(a, b, c);
    if built.abs() < 1.0 {
        return None;
    }
    let [a, b, c] = corners.map(|corner| world.points[corner].position);
    Some(signed_area(a, b, c) / built)
}

/// The flesh of body `body` round `middle`, within `reach` pixels, as a line
/// of JSON for `tools/draw_flesh.py`: every living triangle (its layer, its
/// share of its built area, its corners), every bone, the outline of each with
/// a shape of its own, and every fiber torn.
pub(super) fn flesh_json(world: &World, step: usize, body: u8, middle: Vec2, reach: f64) -> String {
    let near = |at: Vec2| (at.x - middle.x).abs() < reach && (at.y - middle.y).abs() < reach;
    let place = |at: Vec2| format!("[{:.2},{:.2}]", at.x, at.y);
    let triangles: Vec<String> = (world.triangles.iter().enumerate())
        .filter(|(_, triangle)| {
            let point = &world.points[triangle.a];
            point.body == body && near(point.position)
        })
        .filter_map(|(index, triangle)| {
            let share = share_of_built(world, triangle)?;
            let corners = [triangle.a, triangle.b, triangle.c]
                .map(|corner| place(world.points[corner].position));
            Some(format!(
                "[{index},{},{share:.3},{}]",
                usize::from(triangle.layer == TissueLayer::Muscle),
                corners.join(",")
            ))
        })
        .collect();
    let bones: Vec<String> = (world.bones.iter())
        .filter(|bone| bone.body == body && (near(bone.a) || near(bone.b)))
        .map(|bone| format!("[{},{},{:.1}]", place(bone.a), place(bone.b), bone.radius))
        .collect();
    let shapes: Vec<String> = (world.bones.iter())
        .filter(|bone| bone.body == body && world.bone_shape(bone).is_some())
        .map(|bone| world.bone_outline(bone))
        .filter(|outline| outline.iter().any(|&at| near(at)))
        .map(|outline| {
            let places: Vec<String> = outline.into_iter().map(place).collect();
            format!("[{}]", places.join(","))
        })
        .collect();
    let torn: Vec<String> = (world.springs.iter())
        .filter(|spring| spring.broken)
        .map(|spring| (&world.points[spring.a], &world.points[spring.b]))
        .filter(|(a, _)| a.body == body && near(a.position))
        .map(|(a, b)| format!("[{},{}]", place(a.position), place(b.position)))
        .collect();
    format!(
        "{{\"step\":{step},\"body\":{body},\"middle\":{},\"reach\":{reach},\"triangles\":[{}],\"bones\":[{}],\"shapes\":[{}],\"torn\":[{}]}}",
        place(middle),
        triangles.join(","),
        bones.join(","),
        shapes.join(","),
        torn.join(",")
    )
}

/// What one fight's flesh did.
#[derive(Default)]
struct Folded {
    /// With `RP_DRAW`, the step its flesh was folded over the most, how much
    /// of it, in square pixels, and that moment (`flesh_json`).
    worst: (f64, usize, String),
    /// Every triangle inside out, by its place in the world's list: its steps.
    each: BTreeMap<usize, u64>,
    /// Steps of a triangle turned over, squeezed flat, and inside out, of the
    /// skin and of the muscle.
    turned: [u64; 2],
    flat: [u64; 2],
    inside_out: [u64; 2],
    /// How many triangles were ever turned over, of the skin and the muscle.
    ever: [usize; 2],
    /// Steps with any triangle inside out.
    steps_inside_out: usize,
    /// Of each place, the steps of its triangles inside out.
    places: BTreeMap<String, u64>,
    /// Fibers torn, of the skin and the muscle: all, those beside a fold,
    /// and how many would be beside one by chance.
    torn: [u32; 2],
    beside: [u32; 2],
    by_chance: [f64; 2],
    /// Of the fibers torn: how many times as long as a step before, summed.
    pulled: Vec<f64>,
    /// How many triangles were put right as a substep ended, and how many
    /// stayed folded (`squeeze.rs`).
    kept: [i64; 2],
}

/// Plays random fight `seed` for `seconds` and watches its flesh.
fn folded_in(seed: u64, seconds: f64) -> Folded {
    let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    world.keep_journal();
    let dt = world.materials.fixed_dt;
    let mut moves = side_fights::RandomMoves::new(seed);
    let mut found = Folded::default();
    let mut ever = vec![false; world.triangles.len()];
    // The last step each point had a triangle turned over or flat on it.
    let mut last = vec![0usize; world.points.len()];
    let mut told = 0;
    let draws = std::env::var("RP_DRAW").is_ok();
    let at: Option<usize> = std::env::var("RP_DRAW_AT")
        .ok()
        .and_then(|step| step.parse().ok());
    let layer = |layer: TissueLayer| usize::from(layer == TissueLayer::Muscle);
    for step in BESIDE_STEPS + 1..=(seconds / dt) as usize + BESIDE_STEPS {
        let before: Vec<Vec2> = world.points.iter().map(|point| point.position).collect();
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let debug = world.debug();
        for (sum, count) in
            (found.kept.iter_mut()).zip([debug.flesh_unfolded, debug.flesh_left_folded])
        {
            *sum += i64::from(count);
        }
        ever.resize(world.triangles.len(), false);
        last.resize(world.points.len(), 0);
        let mut any = false;
        // How much flesh is folded over now, and where the most of it is.
        let (mut over, mut most) = (0.0, (0.0, 0));
        for (index, triangle) in world.triangles.iter().enumerate() {
            let Some(share) = share_of_built(&world, triangle) else {
                continue;
            };
            if share > FLAT {
                continue;
            }
            let kind = layer(triangle.layer);
            for corner in [triangle.a, triangle.b, triangle.c] {
                last[corner] = step;
            }
            if share > 0.0 {
                found.flat[kind] += 1;
                continue;
            }
            found.turned[kind] += 1;
            if !ever[index] {
                ever[index] = true;
                found.ever[kind] += 1;
            }
            let [a, b, c] =
                [triangle.a, triangle.b, triangle.c].map(|corner| world.points[corner].home);
            let turned = -share * signed_area(a, b, c).abs();
            over += turned;
            if turned > most.0 {
                most = (turned, triangle.a);
            }
            if share <= INSIDE_OUT {
                *found.each.entry(index).or_default() += 1;
                any = true;
                found.inside_out[kind] += 1;
                let place = subject_name(&world, Subject::Triangle(index))
                    .replace("the left fighter's ", "")
                    .replace("the right fighter's ", "");
                *found.places.entry(place).or_default() += 1;
            }
        }
        found.steps_inside_out += usize::from(any);
        if draws && (over > found.worst.0 && at.is_none() || at == Some(step - BESIDE_STEPS)) {
            let point = &world.points[most.1];
            found.worst = (
                over,
                step - BESIDE_STEPS,
                flesh_json(
                    &world,
                    step - BESIDE_STEPS,
                    point.body,
                    point.position,
                    60.0,
                ),
            );
        }
        let torn: Vec<usize> = world.journal().map_or(Vec::new(), |journal| {
            let new = journal.events[told..]
                .iter()
                .filter_map(|event| match (event.kind, event.subject) {
                    (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(index)) => {
                        Some(index)
                    }
                    _ => None,
                })
                .collect();
            told = journal.events.len();
            new
        });
        let beside = |spring: &Spring| last[spring.a].max(last[spring.b]) + BESIDE_STEPS >= step;
        for index in torn {
            let spring = world.springs[index];
            let kind = layer(spring.layer);
            found.torn[kind] += 1;
            found.beside[kind] += u32::from(beside(&spring));
            let body = world.points[spring.a].body;
            let (mut all, mut near) = (0u32, 0u32);
            for other in &world.springs {
                if other.layer == spring.layer && world.points[other.a].body == body {
                    all += 1;
                    near += u32::from(beside(other));
                }
            }
            found.by_chance[kind] += f64::from(near) / f64::from(all.max(1));
            if spring.a < before.len() && spring.b < before.len() {
                let was = distance(before[spring.a], before[spring.b]);
                let is = distance(
                    world.points[spring.a].position,
                    world.points[spring.b].position,
                );
                found.pulled.push(is / was.max(EPSILON));
            }
        }
    }
    found
}

/// Prints how much flesh folds over on itself in random side-view fights,
/// where, and how many of the fibers torn lay beside a fold against how many
/// would by chance (`cargo test --release --lib print_folded_flesh --
/// --ignored --nocapture`). `RP_FIGHTS` (default 16), `RP_FIRST`, `RP_SEED`,
/// `RP_SECONDS` (default 20) and `RP_SET` choose the fights and the settings,
/// as `print_torn_places` takes them. `RP_DRAW=FILE` writes, for each fight,
/// the moment most flesh was folded over (or its step `RP_DRAW_AT`), which
/// `python tools/draw_flesh.py FILE OUT.png` draws.
#[test]
#[ignore]
fn print_folded_flesh() {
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
    let mut all = Folded::default();
    let mut drawn = Vec::new();
    in_order(
        seeds.len(),
        |index| folded_in(seeds[index], seconds),
        |_, one| {
            for kind in 0..2 {
                all.turned[kind] += one.turned[kind];
                all.flat[kind] += one.flat[kind];
                all.inside_out[kind] += one.inside_out[kind];
                all.ever[kind] += one.ever[kind];
                all.torn[kind] += one.torn[kind];
                all.beside[kind] += one.beside[kind];
                all.by_chance[kind] += one.by_chance[kind];
            }
            all.steps_inside_out += one.steps_inside_out;
            for (sum, count) in all.kept.iter_mut().zip(one.kept) {
                *sum += count;
            }
            all.pulled.extend(one.pulled);
            for (index, steps) in one.each {
                *all.each.entry(index).or_default() += steps;
            }
            if !one.worst.2.is_empty() {
                drawn.push(one.worst.2);
            }
            for (place, steps) in one.places {
                *all.places.entry(place).or_default() += steps;
            }
        },
    );
    let steps = seeds.len() as f64 * seconds * 60.0;
    println!("flesh in {} fights of {seconds:.0} s:", seeds.len());
    for (kind, name) in ["skin", "muscle"].into_iter().enumerate() {
        println!(
            "  {name:<7} triangles, at each step on average: turned over {:.2}, a quarter or more inside out {:.2}, squeezed flat {:.2}; ever turned over, a fight: {:.1}",
            all.turned[kind] as f64 / steps,
            all.inside_out[kind] as f64 / steps,
            all.flat[kind] as f64 / steps,
            all.ever[kind] as f64 / seeds.len() as f64,
        );
    }
    println!(
        "  some flesh inside out on {} of {steps:.0} steps ({:.1}%); triangles turned over, step by step: {}",
        all.steps_inside_out,
        100.0 * all.steps_inside_out as f64 / steps,
        all.turned.iter().sum::<u64>(),
    );
    println!(
        "  put right as a substep ended: {} ({:.3} a step), left folded: {}",
        all.kept[0],
        all.kept[0] as f64 / steps,
        all.kept[1],
    );
    for (kind, name) in ["skin", "muscle"].into_iter().enumerate() {
        println!(
            "  {name} fibers torn: {}, beside a fold {} ({:.0}%), by chance {:.1} ({:.0}%)",
            all.torn[kind],
            all.beside[kind],
            100.0 * f64::from(all.beside[kind]) / f64::from(all.torn[kind].max(1)),
            all.by_chance[kind],
            100.0 * all.by_chance[kind] / f64::from(all.torn[kind].max(1)),
        );
    }
    all.pulled.sort_by(f64::total_cmp);
    if let Some(&most) = all.pulled.last() {
        let at = |share: f64| all.pulled[((all.pulled.len() - 1) as f64 * share) as usize];
        println!(
            "  a torn fiber was so many times as long as a step before: middle {:.2}, one in four {:.2}, one in ten {:.2}, most {most:.2}",
            at(0.5),
            at(0.75),
            at(0.9),
        );
    }
    if let Ok(path) = std::env::var("RP_DRAW") {
        std::fs::write(&path, drawn.join("\n")).expect("RP_DRAW names a file to write");
    }
    let mut each: Vec<(usize, u64)> = all.each.into_iter().collect();
    each.sort_by_key(|&(_, steps)| std::cmp::Reverse(steps));
    let each: Vec<String> = (each.iter().take(12))
        .map(|(index, steps)| format!("{index}: {steps}"))
        .collect();
    println!(
        "  the triangles longest inside out, and their steps: {}",
        each.join(", ")
    );
    let mut places: Vec<(String, u64)> = all.places.into_iter().collect();
    places.sort_by_key(|(_, steps)| std::cmp::Reverse(*steps));
    println!("  where it is inside out, in steps of a triangle:");
    for (place, steps) in places.into_iter().take(14) {
        println!("    {steps:>7}  {place}");
    }
}

/// How point `index` is held: which bones carry it, how firmly, and what it
/// weighs, as a line.
fn held(world: &World, index: usize) -> String {
    let (point, hold) = (&world.points[index], &world.point_holds[index]);
    let bones: Vec<String> = (0..2)
        .filter(|&slot| hold.posture.weights[slot] > 0.0)
        .map(|slot| {
            let bone = hold.posture.bones[slot];
            let name = crate::inspect::bone_name(world, bone);
            format!("{:.2} {name} (bone {bone})", hold.posture.weights[slot])
        })
        .collect();
    let ties: Vec<String> = (world.bone_attachments.iter())
        .filter(|tie| tie.point == index)
        .map(|tie| {
            format!(
                "{} (bone {})",
                crate::inspect::bone_name(world, tie.bone),
                tie.bone
            )
        })
        .collect();
    format!(
        "point {index} at {:.0},{:.0}: {:?}, {:.0} g, {:.0} px deep, held {}{}{}",
        point.home.x,
        point.home.y,
        point.layer,
        point.mass * 100.0,
        point.surface_depth,
        bones.join(" and "),
        if hold.bony { ", part of the bone" } else { "" },
        if ties.is_empty() {
            String::new()
        } else {
            format!(", tied to {}", ties.join(" and "))
        },
    )
}

/// Prints how the corners of the triangles `RP_TRIANGLES` and the ends of the
/// fibers `RP_FIBERS` (their numbers, by commas) are held as a fight begins,
/// and all flesh within `RP_NEAR` pixels of point `RP_POINT`
/// (`cargo test --release --lib print_flesh_holds -- --ignored --nocapture`).
#[test]
#[ignore]
fn print_flesh_holds() {
    let world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
    let asked = |name: &str| -> Vec<usize> {
        let list = std::env::var(name).unwrap_or_default();
        list.split(',')
            .filter_map(|index| index.parse().ok())
            .collect()
    };
    for index in asked("RP_FIBERS") {
        let Some(spring) = world.springs.get(index) else {
            continue;
        };
        println!(
            "fiber {index}, {}: {:.1} px, {:?}, {:.0} N/m, tears at {:.2}",
            subject_name(&world, Subject::Spring(index)),
            spring.rest * world.spring_wear[index].prestretch,
            spring.kind,
            spring.stiffness,
            world.spring_wear[index].tear_stretch,
        );
        for end in [spring.a, spring.b] {
            println!("  {}", held(&world, end));
        }
    }
    for index in asked("RP_TRIANGLES") {
        let Some(triangle) = world.triangles.get(index) else {
            continue;
        };
        let corners = [triangle.a, triangle.b, triangle.c];
        let [a, b, c] = corners.map(|corner| world.points[corner].home);
        println!(
            "triangle {index}, {}: {:.0} square px as built",
            subject_name(&world, Subject::Triangle(index)),
            signed_area(a, b, c).abs(),
        );
        for corner in corners {
            println!("  {}", held(&world, corner));
        }
    }
    let near = asked("RP_NEAR").first().copied().unwrap_or(40) as f64;
    for index in asked("RP_POINT") {
        let middle = world.points[index];
        let mut round: Vec<usize> = (0..world.points.len())
            .filter(|&other| {
                let point = &world.points[other];
                point.part() == middle.part() && distance(point.home, middle.home) < near
            })
            .collect();
        round.sort_by(|&p, &q| world.points[p].home.y.total_cmp(&world.points[q].home.y));
        println!("flesh within {near:.0} px of point {index}, from the top down:");
        for other in round {
            println!("  {}", held(&world, other));
        }
    }
}
