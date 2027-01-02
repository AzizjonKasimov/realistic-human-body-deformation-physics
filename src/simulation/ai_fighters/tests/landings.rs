//! Whether the punches that land on a head look as if they landed (`cargo
//! test --release --lib print_landings_seen -- --ignored --nocapture`, with
//! `RP_AIS`, `RP_SET` and `RP_SEEDS` as `print_ai_fight_punches`). The user,
//! 2026-12-15: "a lot of punches look like they genuinely didn't land, yet
//! they were registered and the damage got made". For each punch that lands,
//! over the step it lands on and the two after (the frames that would show
//! it), as the game draws them: how far the punching hand's skin stood from
//! the struck part's skin at the nearest (a gap the eye sees), and whether
//! the puncher was drawn over the other fighter (`World::striking_body`,
//! which `draw::sheet_passes` puts on top): a fist that lands behind the
//! other's guard arm, drawn under it, seems to stop at the guard while the
//! head is knocked back. And whether every blow went to the bone under the
//! skin the fist touched, and every fist that touched fast enough to land
//! counted. The release check holds what it prints to the user's rule that a
//! punch counts only where the fist touches (`tools/landings_seen.ps1`).
//! `RP_LANDING=SEED:STEP` tells what one landing met (`tell_landing`).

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
    /// What the punch was counted on, and, for the head, whether the
    /// nearest skin of it was the skull's rather than the neck's.
    struck: Struck,
    skull: Option<bool>,
    speed: f64,
    /// Its blow passed momentum on to what it touched (`World::blows_met`).
    passed: bool,
}

/// The distance between two segments: none where they cross.
pub(super) fn segments_apart((p, q): (Vec2, Vec2), (r, s): (Vec2, Vec2)) -> f64 {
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

/// The part of fighter `on` a skin point is held by, as the game counts a
/// punch's target (`World::part_of_fighter`), none for an arm, which punches
/// go past; and whether it is the skull itself.
fn part_holding(world: &World, on: usize, point: usize) -> Option<(Struck, bool)> {
    let rig = world.bodies[on].fighter.as_ref()?;
    let bone = world.point_holds[point].posture.bones[0];
    let arm = crate::simulation::fighter::arm_of_sheet(world.points[point].sheet).is_some();
    if bone == MISSING_BONE || arm {
        return None;
    }
    Some((world.part_of_fighter(on, bone), bone == rig.skull))
}

/// How far the punching hand's skin stands from the skin of the part of
/// fighter `on` the punch was counted on (`struck`), in pixels, at the
/// nearest (0 where they touch or overlap), and, for the head, whether the
/// nearest skin was the skull's (the face, the jaw) or the neck's. Each half
/// of a skin edge is the skin of the point at its end, as the engine counts
/// a touch (`World::fist_touch`): an edge from the neck to the shoulder is
/// neck skin to its middle.
fn hand_to_struck(
    world: &World,
    by: usize,
    hand: usize,
    on: usize,
    struck: Struck,
) -> (f64, Option<bool>) {
    let Some(rig_by) = world.bodies[by].fighter.as_ref() else {
        return (f64::INFINITY, None);
    };
    let fist = world.bones[rig_by.hands[hand]];
    let spacing = world.materials.fighter_point_spacing;
    let hand_skin: Vec<(Vec2, Vec2)> = world
        .fist_skin(rig_by.hands[hand])
        .iter()
        .map(|&(a, b)| (world.points[a].position, world.points[b].position))
        .collect();
    let near_fist = |index: usize| {
        distance_to_segment(world.points[index].position, fist.a, fist.b) < 12.0 * spacing
    };
    let skin_of = |index: usize| {
        world.points[index].body as usize == on
            && world.points[index].layer == TissueLayer::Skin
            && !world.points[index].is_ghost()
            && near_fist(index)
    };
    let of_part =
        |index: usize| part_holding(world, on, index).is_some_and(|(part, _)| part == struck);
    let mut nearest = (f64::INFINITY, None);
    for spring in &world.springs {
        if spring.layer != TissueLayer::Skin
            || spring.broken
            || !skin_of(spring.a)
            || !skin_of(spring.b)
        {
            continue;
        }
        let (a, b) = (
            world.points[spring.a].position,
            world.points[spring.b].position,
        );
        let middle = lerp(a, b, 0.5);
        for (end, at) in [(spring.a, a), (spring.b, b)] {
            if !of_part(end) {
                continue;
            }
            for &h in &hand_skin {
                let apart = segments_apart(h, (at, middle));
                if apart < nearest.0 {
                    nearest = (apart, part_holding(world, on, end).map(|(_, skull)| skull));
                }
            }
        }
    }
    nearest
}

/// What the landings of the step just played met (`World::landings_traced`),
/// with which fighter is drawn on top and what each is doing: for each fist,
/// its knuckles' sweep through the substep from where they touched the skin,
/// and where they stopped; what its dent pressed; the bones the blows that
/// began to pass went to; and the nearest skin of the other fighter's arms,
/// and of the rest of it, to where the knuckles stopped, in centimetres.
fn tell_landing(world: &World) {
    let cm = world.mm_per_px() / 10.0;
    println!(
        "  drawn on top: {:?}, and over everything the forearms {:?}",
        world.striking_body(),
        world.fists_drawn_over()
    );
    for body in 0..2 {
        println!("  {body}: {}", world.mover_line(body));
    }
    for punch in world.landed_punches() {
        println!(
            "  counted: by {} on {} ({:?}) at {:.1} m/s",
            punch.by, punch.on, punch.struck, punch.speed
        );
    }
    for trace in &world.landings_traced {
        let stopped = trace.pressed.stopped;
        println!(
            "  fist of {}: swept {:.1} cm on from where it touched, at {:.1} m/s; stopped {:.1} cm short of its sweep's end",
            trace.body,
            distance(trace.from, trace.to) * cm,
            trace.speed,
            distance(stopped, trace.to) * cm
        );
        let on = world.points[trace.touch].body as usize;
        let rig = world.bodies[trace.body]
            .fighter
            .as_ref()
            .expect("a fighter");
        let hand = usize::from(trace.hand != rig.hands[0]);
        let gaps: Vec<String> = [Struck::Head, Struck::Body]
            .iter()
            .map(|&part| {
                let (gap, _) = hand_to_struck(world, trace.body, hand, on, part);
                format!("{part:?} {:.1} cm", gap * cm)
            })
            .collect();
        println!(
            "    its knuckles touched point {} of body {on} (sheet {}, {:?}); on this frame the hand's skin from that fighter's skin: {}",
            trace.touch,
            world.points[trace.touch].sheet,
            part_holding(world, on, trace.touch),
            gaps.join(", ")
        );
        let sheets: std::collections::BTreeSet<(u8, u8)> = trace
            .pressed
            .points
            .iter()
            .map(|&i| (world.points[i].body, world.points[i].sheet))
            .collect();
        println!(
            "    its dent pressed {} points (body, sheet: {:?}) and met the bones: {}",
            trace.pressed.points.len(),
            sheets,
            trace
                .pressed
                .bones
                .iter()
                .map(|&(bone, gap)| format!(
                    "{bone} (body {}, sheet {}, rod {:.1} cm past the fist's outline)",
                    world.bones[bone].body,
                    world.bones[bone].sheet,
                    gap * cm
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
        for &i in &trace.pressed.points {
            let point = &world.points[i];
            let bone = world.point_holds[i].posture.bones[0];
            let held = world.bones.get(bone).map_or("none".to_string(), |b| {
                format!("bone {bone} ({:?})", b.part)
            });
            println!(
                "      point {i}: {:?}, held by {held}, {:.1} cm from where the knuckles stopped",
                point.layer,
                distance(point.position, stopped) * cm
            );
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
            nearest_skin(true, stopped) * cm,
            nearest_skin(false, stopped) * cm
        );
    }
    // A fist that lands in a step's last substep passes its blow on in the
    // step after.
    for (by, met) in &world.blows_met {
        let struck = world.bones[met.struck];
        println!(
            "    fighter {by}'s blow went to bone {} of body {} (sheet {}), {:.3} of momentum",
            met.struck, struck.body, struck.sheet, met.impulse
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
    let seen = std::sync::Mutex::new(Vec::<Seen>::new());
    // Every blow fists passed on: how many, how many from a fist that
    // touched the skin, and of those, how many went to the bone under the
    // skin it touched.
    let blows = std::sync::Mutex::new([0usize; 3]);
    // Each strike whose fist touched the other fighter's skin fast enough to
    // land (`World::touches_traced`): the part it touched first, its fastest
    // speed while touching, and whether it counted. A strike that touches
    // and never counts is the other side of the rule: a punch seen to hit
    // and doing nothing.
    let touching = std::sync::Mutex::new(Vec::<(Struck, f64, bool, u64, usize, usize)>::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let mut world = fighters();
                let dt = world.materials.fixed_dt;
                let mut moves = RandomMoves::new(seed);
                let mut punches = 0;
                // Landings still being watched: what is known so far, the
                // hand, the struck body, and the frames left.
                let mut watching: Vec<(Seen, usize, usize, usize)> = Vec::new();
                let mut mine = Vec::new();
                let mut my_blows = [0usize; 3];
                // The bone under the skin each fighter's last fist touched.
                let mut touched = [None; 2];
                // Each fighter's strikes that touched: the fighter, the
                // steps it touched from and to, its fastest, the part, and
                // whether it counted.
                let mut episodes: Vec<(usize, usize, usize, f64, Struck, bool)> = Vec::new();
                for step in 0..(20.0 / dt) as usize {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        if let Some(made) = made {
                            // (Every third punch is at the body, which the random keys do not know.)
                            let punch = matches!(made, Move::Jab | Move::Cross);
                            punches += usize::from(punch);
                            let low = punch && punches % 3 == 0;
                            let made = if low { Move::BodyPunch } else { made };
                            input.moves[body] = Some((body, made));
                        }
                    }
                    let mut earlier = MotionSnapshot::default();
                    world.capture_motion(&mut earlier);
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    // The frame the game draws for this step: the moment a
                    // fist touched, if one landed (`World::blend_motion`).
                    let mut actual = MotionSnapshot::default();
                    let impact = world.shows_impact();
                    if impact {
                        world.blend_motion(&earlier, 1.0, &mut actual);
                    }
                    if std::env::var("RP_LANDING").is_ok_and(|at| {
                        at.split(',')
                            .any(|one| one.trim() == format!("{seed}:{}", step + 1))
                    }) {
                        println!("landing at fight {seed} step {}:", step + 1);
                        tell_landing(&world);
                    }
                    for &(body, point, speed) in &world.touches_traced {
                        let on = world.points[point].body as usize;
                        let part =
                            part_holding(&world, on, point).map_or(Struck::Body, |(part, _)| part);
                        // Touches a few steps apart are one strike's.
                        let open = episodes
                            .iter_mut()
                            .rev()
                            .find(|episode| episode.0 == body && episode.2 + 3 >= step);
                        match open {
                            Some(episode) => {
                                episode.2 = step;
                                episode.3 = episode.3.max(speed);
                            }
                            None => episodes.push((body, step, step, speed, part, false)),
                        }
                    }
                    for punch in world.landed_punches() {
                        if let Some(episode) = episodes
                            .iter_mut()
                            .rev()
                            .find(|episode| episode.0 == punch.by && episode.2 + 1 >= step)
                        {
                            episode.5 = true;
                        }
                    }
                    for trace in &world.landings_traced {
                        touched[trace.body] = Some(world.point_holds[trace.touch].posture.bones[0]);
                    }
                    for (by, met) in &world.blows_met {
                        my_blows[0] += 1;
                        my_blows[1] += usize::from(touched[*by].is_some());
                        my_blows[2] += usize::from(touched[*by] == Some(met.struck));
                    }
                    for punch in world.landed_punches() {
                        if !matches!(punch.struck, Struck::Head | Struck::Body) || punch.on > 1 {
                            continue;
                        }
                        let hand = usize::from(punch.kind == PunchKind::Cross);
                        watching.push((
                            Seen {
                                seed,
                                step: step + 1,
                                by: punch.by,
                                gap_cm: f64::INFINITY,
                                on_top: 0,
                                struck: punch.struck,
                                skull: None,
                                speed: punch.speed,
                                passed: false,
                            },
                            hand,
                            punch.on,
                            3,
                        ));
                    }
                    // Whether the puncher's fist is drawn over the other
                    // fighter: its body on top, or its landed forearm drawn
                    // over both (`draw::sheet_passes`).
                    let on_top = world.striking_body();
                    let over = world.fists_drawn_over();
                    let drawn_over = |by: usize| {
                        on_top == Some(by) || over.iter().any(|&(body, _)| body as usize == by)
                    };
                    let mut still = Vec::new();
                    for (mut look, hand, on, left) in watching {
                        let (gap, skull) = hand_to_struck(&world, look.by, hand, on, look.struck);
                        if gap * world.mm_per_px() / 10.0 < look.gap_cm {
                            look.skull = skull;
                        }
                        look.gap_cm = look.gap_cm.min(gap * world.mm_per_px() / 10.0);
                        look.on_top += u32::from(drawn_over(look.by));
                        look.passed |= world.blows_met.iter().any(|(by, _)| *by == look.by);
                        if left > 1 {
                            still.push((look, hand, on, left - 1));
                        } else {
                            mine.push(look);
                        }
                    }
                    watching = still;
                    if impact {
                        world.restore_motion(&actual);
                    }
                }
                seen.lock().expect("seen").extend(mine);
                touching
                    .lock()
                    .expect("touching")
                    .extend(
                        episodes
                            .iter()
                            .map(|&(body, first, _, fastest, part, counted)| {
                                (part, fastest, counted, seed, first + 1, body)
                            }),
                    );
                let mut all = blows.lock().expect("blows");
                for (total, mine) in all.iter_mut().zip(my_blows) {
                    *total += mine;
                }
            });
        }
    });
    let mut seen = seen.into_inner().expect("seen");
    seen.sort_by(|a, b| a.seed.cmp(&b.seed).then(a.step.cmp(&b.step)));
    let n = seen.len().max(1) as f64;
    let share =
        |f: &dyn Fn(&Seen) -> bool| 100.0 * seen.iter().filter(|look| f(look)).count() as f64 / n;
    let heads = seen
        .iter()
        .filter(|look| look.struck == Struck::Head)
        .count();
    println!(
        "{} fights of the AI's fighters: {} punches counted on a head and {} on the body",
        seeds.len(),
        heads,
        seen.len() - heads
    );
    for (name, part) in [("head", Struck::Head), ("body", Struck::Body)] {
        let mine: Vec<&Seen> = seen.iter().filter(|look| look.struck == part).collect();
        let m = mine.len().max(1) as f64;
        let of = |f: &dyn Fn(&Seen) -> bool| {
            100.0 * mine.iter().filter(|look| f(look)).count() as f64 / m
        };
        println!(
            "  on the {name}: the hand's skin touched it (under 0.5 cm) on a frame in {:.0}%, came 0.5-2 cm {:.0}%, 2-4 cm {:.0}%, stayed over 4 cm off {:.0}%; the puncher drawn on top on no frame {:.0}%",
            of(&|look| look.gap_cm < 0.5),
            of(&|look| (0.5..2.0).contains(&look.gap_cm)),
            of(&|look| (2.0..4.0).contains(&look.gap_cm)),
            of(&|look| look.gap_cm >= 4.0),
            of(&|look| look.on_top == 0)
        );
        if part == Struck::Head {
            println!(
                "    the head's skin nearest the fist: the face or jaw (skull) {:.0}%, the neck {:.0}%",
                of(&|look| look.skull == Some(true)),
                of(&|look| look.skull == Some(false))
            );
        }
    }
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
    let touching = touching.into_inner().expect("touching");
    let missed: Vec<_> = touching.iter().filter(|look| !look.2).collect();
    let speeds = |lo: f64, hi: f64| {
        missed
            .iter()
            .filter(|look| (lo..hi).contains(&look.1))
            .count()
    };
    println!(
        "  strikes whose fist touched the other's skin: {}, of which counted {}; touched and never counted {} (on the head {}, the body {}), at their fastest under 2 m/s {}, 2-4 m/s {}, 4 m/s or faster {}",
        touching.len(),
        touching.len() - missed.len(),
        missed.len(),
        missed.iter().filter(|look| look.0 == Struck::Head).count(),
        missed.iter().filter(|look| look.0 == Struck::Body).count(),
        speeds(0.0, 2.0),
        speeds(2.0, 4.0),
        speeds(4.0, f64::INFINITY)
    );
    // The ones fast enough to count as a punch (`LANDING_SPEED`).
    for look in missed.iter().filter(|look| look.1 >= 2.0) {
        println!(
            "    touched and not counted: fight {} step {}, the {} fighter's fist on the {:?} at {:.1} m/s",
            look.3,
            look.4,
            if look.5 == 0 { "left" } else { "right" },
            look.0,
            look.1
        );
    }
    let [given, from_touch, to_touched] = blows.into_inner().expect("blows");
    println!(
        "  blows passed on: {given}; from a fist that touched the skin {from_touch}, of which to the bone under the skin it touched {to_touched}, to another bone {}",
        from_touch - to_touched
    );
    println!(
        "  landings whose blow passed nothing on: {} (what they hit already went the fist's way as fast)",
        seen.iter().filter(|look| !look.passed).count()
    );
    println!(
        "  looking landed (touching, the puncher on top on a frame): {:.0}%",
        share(&|look| look.gap_cm < 0.5 && look.on_top > 0)
    );
    let mut worst: Vec<&Seen> = seen.iter().collect();
    worst.sort_by(|a, b| b.gap_cm.total_cmp(&a.gap_cm));
    // The widest gaps, and every landing drawn under the other fighter.
    let listed: Vec<&&Seen> = worst
        .iter()
        .enumerate()
        .filter(|&(rank, look)| rank < 8 || look.on_top == 0)
        .map(|(_, look)| look)
        .collect();
    for look in listed {
        println!(
            "  fight {} step {}: the {} fighter's punch at {:.1} m/s, nearest {:.2} cm, on top on {} of 3 frames",
            look.seed,
            look.step,
            if look.by == 0 { "left" } else { "right" },
            look.speed,
            look.gap_cm,
            look.on_top
        );
    }
}
