//! How well an AI's fighter does what a move list asks (`Materials::
//! ai_targets`, the user's decision of 2026-12-12): its fists, hips and chest
//! against where a ghost of the hand-written moves, told the same keys,
//! wants them, for the moves training presses and for three it never does
//! (`cargo test --release --lib print_target_following -- --ignored
//! --nocapture` with `RP_AIS=RUN\ais`). The ghost is the read-out's own, so
//! that an AI trained without a move list is measured the same way.
//!
//! The test agreed with the user, 2026-12-12: it works if, with both random
//! starts, most punches come within 6 cm of what they aim at (the distance
//! at which a punch counts as reaching the jaw, `training::HIT_DISTANCE`),
//! the steps go as far as the list asks, and the fighters fall no more than
//! without it (`check_one_ai.ps1`); block, duck and lean back, which training
//! never presses, are the extra check.

use super::*;

/// The moments the left fighter is told a move, in steps of the world from
/// the start, as `print_ai_reaction` presses its keys: eight, each its own
/// fight, after the fighters have settled and stood a while.
fn presses() -> Vec<usize> {
    (0..8).map(|k| 90 + 7 * k).collect()
}

/// A fight's left fighter with the read-out's move list beside it.
struct Listed {
    world: World,
    ghost: Option<Mover>,
}

impl Listed {
    fn new(spacing: f64) -> Listed {
        Listed {
            world: fighters_at(spacing),
            ghost: None,
        }
    }

    /// A step of the world, `made` told the left fighter if given, and its
    /// move list on by the step: made from its mover the first time a key
    /// comes, told the key, taken on, and stood where the fighter's feet
    /// are unless it is stepping, as the AI's own is (`World::ai_turn`).
    fn step(&mut self, made: Option<Move>) {
        if let Some(made) = made {
            let ghost = self.ghost.get_or_insert_with(|| {
                let mut ghost = self.world.bodies[0]
                    .mover
                    .as_ref()
                    .expect("a mover")
                    .ghost_of();
                if let Some(feet) = self.world.fighter_feet(0) {
                    ghost.anchor_ghost(feet);
                }
                ghost
            });
            let (aims, room, free, paces) = self.world.move_list_aims(0);
            ghost.take_move(made, aims, room, free, paces);
        }
        let moves = made.map_or(Vec::new(), |made| vec![(0, made)]);
        step_world(&mut self.world, &moves);
        let dt = self.world.materials.fixed_dt;
        let duck_most = self.world.duck_most(0);
        let feet = self.world.fighter_feet(0);
        if let Some(ghost) = self.ghost.as_mut() {
            ghost.advance_ghost(dt, duck_most);
            if let Some(feet) = feet {
                ghost.anchor_ghost(feet);
            }
        }
    }

    /// How far the left fighter is from where its move list wants it now:
    /// each fist (the lead's first) and the hips in centimetres, the chest's
    /// lean in degrees, and the share a move list's pay would give it
    /// (`one_ai::target_share`, 0 to 1).
    fn off_target(&self) -> Option<([f64; 2], f64, f64, f64)> {
        let wanted = one_ai::targets_of(self.ghost.as_ref()?);
        let fighter = read_fighter(&self.world, 0);
        let chest = chest_lean(&self.world, 0);
        let cm = |a: Place, b: Place| libm::hypot(a.0 - b.0, a.1 - b.1) * METRES * 100.0;
        Some((
            [0, 1].map(|k| cm(fighter.fists[k], wanted.fists[k])),
            cm(fighter.hips, wanted.hips),
            ((chest - wanted.chest) * 180.0 / std::f64::consts::PI).abs(),
            one_ai::target_share(&fighter, chest, &wanted, 0.0, 1.0),
        ))
    }
}

/// The least, the middle and the most of `values`, and how many there are.
fn spread(values: &[f64], unit: &str) -> String {
    if values.is_empty() {
        return "none".to_string();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    format!(
        "{:.1} / {:.1} / {:.1} {unit} ({})",
        sorted[0],
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1],
        sorted.len()
    )
}

/// What came of a punch pressed once (`punch_reached`): how near its fist
/// came to what the punch aims at (`Mover::punch_aim`), in centimetres, and
/// how long after the key, in milliseconds; and the fastest it landed on the
/// other's head, in metres a second, if it did.
struct Reached {
    nearest: f64,
    at_ms: f64,
    landed: Option<f64>,
    /// How fast the move list's own fist went as it came nearest what the
    /// punch aims at, and its fastest on the way, in metres a second: what
    /// a fist following it exactly would land at.
    list_at_aim: f64,
    list_fastest: f64,
}

/// The left fighter's punch `made` pressed at step `press` of a fight
/// `spacing` body heights apart, followed for 0.6 s.
fn punch_reached(made: Move, press: usize, spacing: f64) -> Option<Reached> {
    let mut fight = Listed::new(spacing);
    let dt = fight.world.materials.fixed_dt;
    let mut aim: Option<(usize, Place)> = None;
    let (mut nearest, mut at_ms, mut landed) = (f64::INFINITY, 0.0, None::<f64>);
    let mut list_was: Option<Place> = None;
    let (mut list_nearest, mut list_at_aim, mut list_fastest) = (f64::INFINITY, 0.0, 0.0f64);
    for step in 0..press + 36 {
        fight.step(Some(made).filter(|_| step == press));
        if step < press {
            continue;
        }
        // What the punch aims at, as its move list threw it.
        if aim.is_none() {
            aim = fight.ghost.as_ref().and_then(Mover::punch_aim);
        }
        let Some((side, at)) = aim else {
            continue;
        };
        // The list's own fist, its speed over the step, and how near it came.
        if let Some(ghost) = fight
            .ghost
            .as_ref()
            .filter(|ghost| ghost.punch_aim().is_some())
        {
            let listed = one_ai::targets_of(ghost).fists[side];
            if let Some(was) = list_was {
                let speed = libm::hypot(listed.0 - was.0, listed.1 - was.1) * METRES / dt;
                list_fastest = list_fastest.max(speed);
                let off = libm::hypot(listed.0 - at.0, listed.1 - at.1);
                if off < list_nearest {
                    list_nearest = off;
                    list_at_aim = speed;
                }
            }
            list_was = Some(listed);
        }
        let fist = read_fighter(&fight.world, 0).fists[side];
        let off = libm::hypot(fist.0 - at.0, fist.1 - at.1) * METRES * 100.0;
        if off < nearest {
            nearest = off;
            at_ms = (step + 1 - press) as f64 * dt * 1000.0;
        }
        for punch in fight
            .world
            .landed_punches
            .iter()
            .filter(|punch| punch.by == 0)
        {
            landed = Some(landed.map_or(punch.speed, |fastest| fastest.max(punch.speed)));
        }
    }
    aim.map(|_| Reached {
        nearest,
        at_ms,
        landed,
        list_at_aim,
        list_fastest,
    })
}

/// How far the left fighter's hips went over 1.2 s after a step `made` was
/// pressed at step `press`, and how far its move list's step is to take it
/// (`Mover::step_length`: a step's length, or the room ahead), in
/// centimetres, forward positive; and how far its hips were from the list's
/// 0.3 s into the step. Over 0.8 s, before a fighter that stepped had come
/// back, the first move-list AI's steps in read 9.6 cm where over 1.2 s
/// they read 1.1.
fn step_went(made: Move, press: usize, spacing: f64) -> Option<(f64, f64, f64)> {
    let mut fight = Listed::new(spacing);
    let mut from: Option<(f64, f64)> = None;
    let mut middle_off = 0.0;
    for step in 0..press + 72 {
        fight.step(Some(made).filter(|_| step == press));
        if step < press {
            continue;
        }
        if from.is_none() {
            let length = fight.ghost.as_ref()?.step_length()?;
            from = Some((read_fighter(&fight.world, 0).hips.0, length));
        }
        if step + 1 - press == 18 {
            middle_off = fight.off_target()?.1;
        }
    }
    let (hips_from, length) = from?;
    let hips_to = read_fighter(&fight.world, 0).hips.0;
    Some((
        (hips_to - hips_from) * METRES * 100.0,
        length * METRES * 100.0,
        middle_off,
    ))
}

/// How far the left fighter stood from its move list's targets over the
/// second half of a second's hold of `made` pressed at step `press` (the
/// guard if `made` is a stand: the list told nothing but made afresh),
/// averaged: each fist, the hips, the chest, the share.
fn held_off(made: Move, press: usize, spacing: f64) -> Option<[f64; 5]> {
    let mut fight = Listed::new(spacing);
    let (mut sums, mut count) = ([0.0; 5], 0.0f64);
    for step in 0..press + 60 {
        fight.step(Some(made).filter(|_| step == press));
        if step < press + 30 {
            continue;
        }
        let (fists, hips, chest, share) = fight.off_target()?;
        for (sum, value) in sums
            .iter_mut()
            .zip([fists[0], fists[1], hips, chest, share])
        {
            *sum += value;
        }
        count += 1.0;
    }
    Some(sums.map(|sum| sum / count.max(1.0)))
}

/// Prints how well the AI of the run `RP_AIS` names (the one built in if
/// none) does what a move list asks, for the test of a body AI under a move
/// list (the module's notes): the jab's and the cross's fists against what
/// they aim at, the steps' hips against the list's, and the guard, a block, a
/// duck and a lean back held, the last three never pressed in training.
#[test]
#[ignore = "prints how well an AI does what a move list asks; run with --ignored --nocapture"]
fn print_target_following() {
    let spacing = std::env::var("RP_SPACING")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.55);
    let presses = presses();
    let follows = fighters_at(spacing).materials.ai_targets;
    println!(
        "The AI {} (the read-out's own move list measures either way).",
        if follows {
            "follows a move list"
        } else {
            "follows no move list"
        }
    );
    let reach_cm = HIT_DISTANCE * 100.0;
    println!(
        "Punches (each pressed at {} moments, followed 0.6 s):",
        presses.len()
    );
    for (made, name) in [(Move::Jab, "jab"), (Move::Cross, "cross")] {
        let results = crate::simulation::on_all_cores::all_in_order(presses.len(), |index| {
            punch_reached(made, presses[index], spacing)
        });
        let reached: Vec<&Reached> = results.iter().flatten().collect();
        let nearest: Vec<f64> = reached.iter().map(|r| r.nearest).collect();
        let at: Vec<f64> = reached.iter().map(|r| r.at_ms).collect();
        let landed: Vec<f64> = reached.iter().filter_map(|r| r.landed).collect();
        let list_at_aim: Vec<f64> = reached.iter().map(|r| r.list_at_aim).collect();
        let list_fastest: Vec<f64> = reached.iter().map(|r| r.list_fastest).collect();
        println!(
            "  {name}: nearest its aim {}; within {reach_cm:.0} cm in {} of {}; nearest at {}; landed {} times, at {}; the list's own fist at its aim {}, at its fastest {}",
            spread(&nearest, "cm"),
            nearest.iter().filter(|&&cm| cm <= reach_cm).count(),
            presses.len(),
            spread(&at, "ms"),
            landed.len(),
            spread(&landed, "m/s"),
            spread(&list_at_aim, "m/s"),
            spread(&list_fastest, "m/s")
        );
    }
    println!("Steps (hips over 1.2 s after the key, against the move list's step):");
    for (made, name) in [(Move::StepIn, "step in"), (Move::StepOut, "step out")] {
        let results = crate::simulation::on_all_cores::all_in_order(presses.len(), |index| {
            step_went(made, presses[index], spacing)
        });
        let went: Vec<f64> = results.iter().flatten().map(|r| r.0).collect();
        let asked: Vec<f64> = results.iter().flatten().map(|r| r.1).collect();
        let off: Vec<f64> = results.iter().flatten().map(|r| r.2).collect();
        let share: Vec<f64> = results
            .iter()
            .flatten()
            .filter(|r| r.1.abs() > 1e-6)
            .map(|r| r.0 / r.1)
            .collect();
        println!(
            "  {name}: hips went {}, the list asked {}; as a share of what it asked {}; hips off the list's 0.3 s into the step {}",
            spread(&went, "cm"),
            spread(&asked, "cm"),
            spread(&share, ""),
            spread(&off, "cm")
        );
    }
    println!("Held for a second (its second half, averaged): lead fist, rear fist and hips off their targets, chest off its lean, the pay's share:");
    for (made, name, practised) in [
        (Move::Block(false), "guard (nothing held)", true),
        (Move::Block(true), "block", false),
        (Move::Duck(true), "duck", false),
        (Move::LeanBack(true), "lean back", false),
    ] {
        let results = crate::simulation::on_all_cores::all_in_order(presses.len(), |index| {
            held_off(made, presses[index], spacing)
        });
        let rows: Vec<[f64; 5]> = results.into_iter().flatten().collect();
        let column = |k: usize| rows.iter().map(|row| row[k]).collect::<Vec<_>>();
        println!(
            "  {name}{}: lead {}, rear {}, hips {}, chest {}, share {}",
            if practised {
                ""
            } else {
                " (practised only with --hold-keys)"
            },
            spread(&column(0), "cm"),
            spread(&column(1), "cm"),
            spread(&column(2), "cm"),
            spread(&column(3), "deg"),
            spread(&column(4), "")
        );
    }
}

/// The move list stands where its fighter stands and takes the keys as a
/// hand-written fighter does: standing, it wants the stance's fists, hips
/// and chest over the fighter's feet; a jab sends the lead fist out to what
/// it aims at and back; a step takes its hips the step's length back.
#[test]
fn a_move_list_wants_what_the_hand_written_moves_would_do() {
    let materials = Materials {
        fighters_by_ai: true,
        ai_targets: true,
        ..Materials::default()
    };
    // On the AI's own body, which its inputs were made for.
    let world = create_side_fighters_with(materials, 0.55, &ai_settings());
    let mut world = with_ais(world);
    // Settled and handed to the AI, its list made afresh.
    for _ in 0..SETTLE_STEPS + 2 * STEPS_PER_ACTION as u32 {
        step_world(&mut world, &[]);
    }
    let ghost = |world: &World| {
        world.bodies[0]
            .ai
            .as_ref()
            .and_then(|ai| ai.ghost.clone())
            .expect("a move list once the AI moves the fighter")
    };
    let standing = one_ai::targets_of(&ghost(&world));
    let stance = one_ai::targets_of(&world.bodies[0].mover.as_ref().expect("a mover").ghost_of());
    for k in 0..2 {
        let off = libm::hypot(
            standing.fists[k].0 - stance.fists[k].0,
            standing.fists[k].1 - stance.fists[k].1,
        );
        assert!(
            off < 0.05,
            "standing, fist {k} wanted {off:.3} body heights from the stance's"
        );
    }
    // A jab: the lead fist goes out toward the other's jaw, and comes back.
    step_world(&mut world, &[(0, Move::Jab)]);
    let aim = ghost(&world).punch_aim().expect("a jab's aim");
    assert_eq!(aim.0, 0, "a jab is the lead hand's");
    let guard = one_ai::targets_of(&ghost(&world)).fists[0];
    let mut farthest = 0.0f64;
    for _ in 0..12 {
        step_world(&mut world, &[]);
        let fist = one_ai::targets_of(&ghost(&world)).fists[0];
        farthest = farthest.max(fist.0 - guard.0);
    }
    assert!(
        farthest > 0.15,
        "the jab's fist wanted only {farthest:.3} body heights out"
    );
    for _ in 0..30 {
        step_world(&mut world, &[]);
    }
    assert!(
        ghost(&world).punch_aim().is_none(),
        "the jab is over in half a second"
    );
    // A step back: the list's hips go back the step's length.
    let before = one_ai::targets_of(&ghost(&world)).hips.0;
    step_world(&mut world, &[(0, Move::StepOut)]);
    let mut least = before;
    for _ in 0..30 {
        step_world(&mut world, &[]);
        least = least.min(one_ai::targets_of(&ghost(&world)).hips.0);
    }
    assert!(
        before - least > 0.10,
        "a step out took the list's hips back only {:.3} body heights",
        before - least
    );
}

/// Writes, for one punch pressed after the fighters have stood a while,
/// where the left fighter's move list wants its body and where its body is,
/// step by step for 0.6 s from the key, into `RP_SERIES=FILE`: a first line
/// naming the joints, then one JSON object a step, the time after the key in
/// ms, the list's joints in the fighter's own frame (`Joints::of`), the
/// body's bones' ends, and the fists and hips the pay measures, for a picture of what the move list is
/// (`tools/motion/plot_list_frames.py`). `RP_PUNCH=cross` for a cross;
/// `RP_SPACING` as `print_target_following` takes it.
#[test]
#[ignore = "writes a move list's and a body's joints; run with --ignored --nocapture"]
fn print_list_frames() {
    let path = std::env::var("RP_SERIES").expect("RP_SERIES names a file to write");
    let made = if std::env::var("RP_PUNCH").as_deref() == Ok("cross") {
        Move::Cross
    } else {
        Move::Jab
    };
    let spacing = std::env::var("RP_SPACING")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SIDE_FIGHTER_SPACING);
    let mut listed = Listed::new(spacing);
    for _ in 0..90 {
        listed.step(None);
    }
    let names = [
        "hips",
        "sacrum",
        "waist",
        "neck",
        "skull_base",
        "skull_top",
        "hip0",
        "knee0",
        "ankle0",
        "heel0",
        "ball0",
        "hip1",
        "knee1",
        "ankle1",
        "heel1",
        "ball1",
        "shoulder0",
        "elbow0",
        "wrist0",
        "knuckles0",
        "shoulder1",
        "elbow1",
        "wrist1",
        "knuckles1",
    ];
    let points = |j: &Joints| -> Vec<Place> {
        let mut out = vec![j.hips, j.sacrum, j.waist, j.neck, j.skull_base, j.skull_top];
        for side in 0..2 {
            out.extend([
                j.hip[side],
                j.knee[side],
                j.ankle[side],
                j.heel[side],
                j.ball[side],
            ]);
        }
        for side in 0..2 {
            out.extend([
                j.shoulder[side],
                j.elbow[side],
                j.wrist[side],
                j.knuckles[side],
            ]);
        }
        out
    };
    let json = |places: &[Place]| -> String {
        places
            .iter()
            .map(|p| format!("[{:.4},{:.4}]", p.0, p.1))
            .collect::<Vec<_>>()
            .join(",")
    };
    let quoted: Vec<String> = names.iter().map(|name| format!("\"{name}\"")).collect();
    let mut lines = vec![format!("{{\"names\":[{}]}}", quoted.join(","))];
    let dt = listed.world.materials.fixed_dt;
    for n in 0..36 {
        listed.step((n == 0).then_some(made));
        let ghost = listed.ghost.as_ref().expect("a move list");
        let wanted = Joints::of(&ghost.pose());
        // The body as it is: each bone's two ends, and the fists and hips
        // the pay measures (`read_fighter`).
        let rig = listed.world.bodies[0].fighter.clone().expect("a fighter");
        let frame = listed.world.fighter_frame(0).expect("a frame");
        let mut bones = vec![
            rig.pelvis,
            rig.lumbar,
            rig.thoracic,
            rig.cervical,
            rig.skull,
        ];
        for side in 0..2 {
            bones.extend([
                rig.upper_arms[side],
                rig.forearms[side],
                rig.hands[side],
                rig.thighs[side],
                rig.shins[side],
                rig.feet[side],
            ]);
        }
        let ends: Vec<Place> = bones
            .iter()
            .flat_map(|&bone| {
                let bone = listed.world.bones[bone];
                [frame.own(bone.a), frame.own(bone.b)]
            })
            .collect();
        let reading = super::super::super::follow::read_fighter(&listed.world, 0);
        lines.push(format!(
            "{{\"ms\":{:.1},\"list\":[{}],\"bones\":[{}],\"paid\":[{}]}}",
            (n as f64 + 1.0) * dt * 1000.0,
            json(&points(&wanted)),
            json(&ends),
            json(&[reading.fists[0], reading.fists[1], reading.hips])
        ));
    }
    std::fs::write(&path, lines.join("\n") + "\n").expect("RP_SERIES names a file to write");
    println!("wrote {path}");
}
