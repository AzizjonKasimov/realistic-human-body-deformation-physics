//! Whether the punches that land on a head look as if they landed (`cargo
//! test --release --lib print_landings_seen -- --ignored --nocapture`, the
//! AI's fighters by `RP_AIS` or the built-in AI, the game's own with
//! `RP_CLASSIC=1`; `RP_SEEDS` as `print_ai_fight_punches`). The user, 2026-12-15:
//! "a lot of punches look like they genuinely didn't land, yet they were
//! registered and the damage got made", in both modes. For each punch that
//! lands on a head, over the step it lands on and the two after (the frames
//! that would show it), as the game draws them: how far the punching hand's
//! skin stood from the struck head's skin at the nearest (a gap the eye
//! sees), and whether the puncher was drawn over the other fighter
//! (`World::striking_body`, which `draw::sheet_passes` puts on top): a fist
//! that lands behind the other's guard arm, drawn under it, seems to stop
//! at the guard while the head is knocked back. `RP_LANDING=SEED:STEP` tells
//! what one landing met (`tell_landing`).

use super::*;

/// What the eye would see of one landing on a head.
struct Seen {
    seed: u64,
    step: usize,
    by: usize,
    /// The nearest the punching hand's skin came to the struck head's skin
    /// over the three frames, in centimetres.
    gap_cm: f64,
    /// On how many of the three frames the puncher was drawn on top.
    on_top: u32,
    speed: f64,
    /// How far the knuckles' front stood from the skin of the bone the blow
    /// went to, as the blow was given, in centimetres (`LandingTrace`).
    blow_gap_cm: Option<f64>,
}

/// The skin's edges (its unbroken skin springs) between points of body
/// `body`'s sheet `sheet` within `reach` pixels of the bone from `a` to `b`:
/// the skin's points stand a fighter's point spacing apart (11.5 px, 3.6
/// cm), so two outlines that touch can have no two points nearer than a
/// couple of centimetres, while their edges meet.
fn skin_edges_near(
    world: &World,
    body: usize,
    sheet: u8,
    a: Vec2,
    b: Vec2,
    reach: f64,
) -> Vec<(Vec2, Vec2)> {
    let near = |index: usize| {
        let point = &world.points[index];
        point.body as usize == body
            && point.sheet == sheet
            && point.layer == TissueLayer::Skin
            && !point.is_ghost()
            && distance_to_segment(point.position, a, b) <= reach
    };
    world
        .springs
        .iter()
        .filter(|spring| {
            spring.layer == TissueLayer::Skin && !spring.broken && near(spring.a) && near(spring.b)
        })
        .map(|spring| {
            (
                world.points[spring.a].position,
                world.points[spring.b].position,
            )
        })
        .collect()
}

/// The distance between two segments: none where they cross.
fn segments_apart((p, q): (Vec2, Vec2), (r, s): (Vec2, Vec2)) -> f64 {
    let side = |a: Vec2, b: Vec2, c: Vec2| cross(subtract(b, a), subtract(c, a));
    let crosses = side(p, q, r) * side(p, q, s) < 0.0 && side(r, s, p) * side(r, s, q) < 0.0;
    if crosses {
        return 0.0;
    }
    distance_to_segment(p, r, s)
        .min(distance_to_segment(q, r, s))
        .min(distance_to_segment(r, p, q))
        .min(distance_to_segment(s, p, q))
}

/// How far the punching hand's skin stands from the struck head's skin, in
/// pixels, at the nearest: 0 where they touch or overlap.
fn hand_to_head(world: &World, by: usize, hand: usize, on: usize) -> f64 {
    let (Some(rig_by), Some(rig_on)) = (
        world.bodies[by].fighter.as_ref(),
        world.bodies[on].fighter.as_ref(),
    ) else {
        return f64::INFINITY;
    };
    let fist = world.bones[rig_by.hands[hand]];
    let skull = world.bones[rig_on.skull];
    let spacing = world.materials.fighter_point_spacing;
    let hand_skin = skin_edges_near(
        world,
        by,
        fist.sheet,
        fist.a,
        fist.b,
        fist.flesh + 3.0 * spacing,
    );
    let head_reach = 0.5 * distance(skull.a, skull.b) + skull.flesh + 3.0 * spacing;
    let head_skin = skin_edges_near(world, on, skull.sheet, skull.a, skull.b, head_reach);
    let mut nearest = f64::INFINITY;
    for &p in &hand_skin {
        for &q in &head_skin {
            nearest = nearest.min(segments_apart(p, q));
        }
    }
    nearest
}

/// What the landings of the step just played met (`World::landings_traced`):
/// for each fist, its knuckles' sweep through the step and where they
/// stopped; the bone its blow went to and how far that bone's skin lay from
/// the knuckles; and the nearest skin of the other fighter's arms, and of
/// the rest of it, to where the knuckles stopped, in centimetres.
fn tell_landing(world: &World) {
    let cm = world.mm_per_px() / 10.0;
    for punch in world.landed_punches() {
        println!(
            "  counted: by {} on {} ({:?}) at {:.1} m/s",
            punch.by, punch.on, punch.struck, punch.speed
        );
    }
    for trace in &world.landings_traced {
        println!(
            "  fist of {}: swept {:.1} cm this step at {:.1} m/s; stopped {:.1} cm short of its sweep's end",
            trace.body,
            distance(trace.from, trace.to) * cm,
            trace.speed,
            distance(trace.met, trace.to) * cm
        );
        match trace.blow {
            Some((bone, gap)) => {
                let struck = world.bones[bone];
                println!(
                    "    its blow went to bone {bone} of body {} (sheet {}), whose skin lay {:.1} cm from the knuckles",
                    struck.body,
                    struck.sheet,
                    gap * cm
                );
            }
            None => println!("    its blow went to nothing"),
        }
        let other = 1 - trace.body.min(1);
        let nearest_skin = |want_arm: bool, at: Vec2| {
            world
                .points
                .iter()
                .filter(|point| {
                    point.body as usize == other
                        && point.layer == TissueLayer::Skin
                        && !point.is_ghost()
                        && crate::simulation::fighter::arm_of_sheet(point.sheet).is_some()
                            == want_arm
                })
                .map(|point| distance(point.position, at))
                .fold(f64::INFINITY, f64::min)
        };
        println!(
            "    at the step's end, the other fighter's nearest skin point to where the knuckles stopped: its arms' {:.1} cm, the rest's {:.1} cm",
            nearest_skin(true, trace.met) * cm,
            nearest_skin(false, trace.met) * cm
        );
    }
}

#[test]
#[ignore = "prints whether landed punches look landed; run with --ignored --nocapture"]
fn print_landings_seen() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let classic = std::env::var("RP_CLASSIC").is_ok();
    let seen = std::sync::Mutex::new(Vec::<Seen>::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let px_cm = std::sync::Mutex::new(0.0f64);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let mut world = if classic {
                    crate::simulation::fighter::create_side_fighters(Materials {
                        reuse_soft_work: true,
                        ..Materials::default()
                    })
                } else {
                    fighters()
                };
                *px_cm.lock().expect("scale") = world.mm_per_px() / 10.0;
                let dt = world.materials.fixed_dt;
                let mut moves = RandomMoves::new(seed);
                // Landings still being watched: what is known so far, the
                // hand, the struck body, and the frames left.
                let mut watching: Vec<(Seen, usize, usize, usize)> = Vec::new();
                let mut mine = Vec::new();
                for step in 0..(20.0 / dt) as usize {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        if let Some(made) = made {
                            input.moves[body] = Some((body, made));
                        }
                    }
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    if std::env::var("RP_LANDING")
                        .is_ok_and(|at| at == format!("{seed}:{}", step + 1))
                    {
                        tell_landing(&world);
                    }
                    for punch in world.landed_punches() {
                        if punch.struck != Struck::Head || punch.on > 1 {
                            continue;
                        }
                        let hand = usize::from(punch.kind == PunchKind::Cross);
                        let radius = tool_geometry(ToolMode::Fist).contact_radius;
                        let blow_gap_cm = world
                            .landings_traced
                            .iter()
                            .find(|trace| trace.body == punch.by)
                            .and_then(|trace| trace.blow)
                            .map(|(_, gap)| (gap - radius) * world.mm_per_px() / 10.0);
                        watching.push((
                            Seen {
                                seed,
                                step: step + 1,
                                by: punch.by,
                                gap_cm: f64::INFINITY,
                                on_top: 0,
                                speed: punch.speed,
                                blow_gap_cm,
                            },
                            hand,
                            punch.on,
                            3,
                        ));
                    }
                    let on_top = world.striking_body();
                    let mut still = Vec::new();
                    for (mut look, hand, on, left) in watching {
                        look.gap_cm = look.gap_cm.min(hand_to_head(&world, look.by, hand, on));
                        look.on_top += u32::from(on_top == Some(look.by));
                        if left > 1 {
                            still.push((look, hand, on, left - 1));
                        } else {
                            mine.push(look);
                        }
                    }
                    watching = still;
                }
                seen.lock().expect("seen").extend(mine);
            });
        }
    });
    let px_cm = px_cm.into_inner().expect("scale");
    let mut seen = seen.into_inner().expect("seen");
    seen.sort_by(|a, b| a.seed.cmp(&b.seed).then(a.step.cmp(&b.step)));
    for look in &mut seen {
        look.gap_cm *= px_cm;
    }
    let n = seen.len().max(1) as f64;
    let share =
        |f: &dyn Fn(&Seen) -> bool| 100.0 * seen.iter().filter(|look| f(look)).count() as f64 / n;
    println!(
        "{} fights of the {}: {} punches landed on a head",
        seeds.len(),
        if classic {
            "game's own fighters"
        } else {
            "AI's fighters"
        },
        seen.len()
    );
    println!(
        "  the puncher drawn on top: on all 3 frames {:.0}%, on none {:.0}% (drawn under the other fighter, its guard arm over the fist)",
        share(&|look| look.on_top == 3),
        share(&|look| look.on_top == 0)
    );
    println!(
        "  the nearest the hand's skin came to the head's skin over the 3 frames: touching (under 0.5 cm) {:.0}%, 0.5-2 cm {:.0}%, 2-4 cm {:.0}%, over 4 cm {:.0}%",
        share(&|look| look.gap_cm < 0.5),
        share(&|look| (0.5..2.0).contains(&look.gap_cm)),
        share(&|look| (2.0..4.0).contains(&look.gap_cm)),
        share(&|look| look.gap_cm >= 4.0)
    );
    let gaps: Vec<f64> = seen.iter().filter_map(|look| look.blow_gap_cm).collect();
    let gap_share = |lo: f64, hi: f64| {
        100.0 * gaps.iter().filter(|&&g| g >= lo && g < hi).count() as f64
            / gaps.len().max(1) as f64
    };
    println!(
        "  as the blow was given ({} measured), the knuckles' front against the struck bone's skin: in it or touching (under 0.5 cm) {:.0}%, 0.5-2 cm off {:.0}%, 2-4 cm {:.0}%, over 4 cm {:.0}%",
        gaps.len(),
        gap_share(f64::NEG_INFINITY, 0.5),
        gap_share(0.5, 2.0),
        gap_share(2.0, 4.0),
        gap_share(4.0, f64::INFINITY)
    );
    println!(
        "  looking landed (touching, the puncher on top on a frame): {:.0}%",
        share(&|look| look.gap_cm < 0.5 && look.on_top > 0)
    );
    let mut worst: Vec<&Seen> = seen.iter().collect();
    worst.sort_by(|a, b| b.gap_cm.total_cmp(&a.gap_cm));
    for look in worst.iter().take(8) {
        println!(
            "  fight {} step {}: the {} fighter's punch at {:.1} m/s, nearest {:.1} cm, on top on {} of 3 frames; the knuckles {} from the skin as the blow was given",
            look.seed,
            look.step,
            if look.by == 0 { "left" } else { "right" },
            look.speed,
            look.gap_cm,
            look.on_top,
            look.blow_gap_cm.map_or("?".to_string(), |gap| format!("{gap:.1} cm"))
        );
    }
}
