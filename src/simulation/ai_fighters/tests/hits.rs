//! What a punch landing on the head does to it, and which of the engine's
//! phases did it (`print_hit_anatomy`).

use super::*;
use crate::profile::Hinge;
use crate::simulation::Traced;

/// The AI's jab and cross thrown at the other fighter standing still, from
/// a few distances (`RP_SPACINGS=0.52,0.56`, 0.52, 0.56 and 0.60 body
/// heights if not; `RP_AIS`, `RP_SET` and `RP_TRY` as the other read-outs
/// take them), and for each that lands on the head, what the struck head
/// did, as a punched dummy's head is measured (Walilko, Viano and Bir 2005):
/// the head's speed along the punch and its turning, substep by substep from
/// the landing's step; its speed's change over the 25 ms from the landing's
/// step; its hardest throw (g) and turning (rad/s and rad/s²); the change of
/// its turning within a blow's 17 ms, as a knockout reads it
/// (`knockout.rs`); and how much each phase of the engine's steps changed
/// the skull's speed along the punch and its turning over those 25 ms, the
/// largest first, so that each way a punch moves the head shows apart
/// (`cargo test --release --lib print_hit_anatomy -- --ignored --nocapture`).
#[test]
#[ignore = "prints what a punch's landing does to the struck head, phase by phase; run with --ignored --nocapture"]
fn print_hit_anatomy() {
    let spacings: Vec<f64> = std::env::var("RP_SPACINGS").map_or(vec![0.52, 0.56, 0.60], |list| {
        list.split(',')
            .map(|value| value.trim().parse().expect("a spacing"))
            .collect()
    });
    let mut runs = Vec::new();
    for &spacing in &spacings {
        for made in [Move::Jab, Move::Cross] {
            runs.push((spacing, made));
        }
    }
    let lines = crate::simulation::on_all_cores::all_in_order(runs.len(), |index| {
        let (spacing, made) = runs[index];
        hit_anatomy(spacing, made)
    });
    for line in lines {
        println!("{line}");
    }
}

/// `print_hit_anatomy`'s lines for one punch.
fn hit_anatomy(spacing: f64, made: Move) -> String {
    let mut world = fighters_at(spacing);
    let rig = world.bodies[1].fighter.clone().expect("a fighter");
    let skull = rig.skull;
    let m_per_px = world.mm_per_px() * 0.001;
    let dt = world.materials.fixed_dt;
    let substeps = world.materials.substeps.max(1);
    let h = dt / substeps as f64;
    // Each step watched: the skull's stages (`World::trace`), and a landing
    // on the struck head on it, its speed and the weight behind it.
    let mut stages: Vec<(usize, crate::simulation::TracedStage)> = Vec::new();
    let mut landing: Option<(usize, f64, f64)> = None;
    // The blow the landing passed on (`World::blows_met`), in newton seconds.
    let mut blow: Option<(f64, usize)> = None;
    let newton_seconds = crate::simulation::soft::KG_PER_MASS * m_per_px;
    for step in 0..170 {
        let moves = if step == 90 {
            vec![(0, made)]
        } else {
            Vec::new()
        };
        let watching = step >= 90;
        if watching {
            world.trace(&[Traced::Bone(skull)]);
        }
        step_world(&mut world, &moves);
        if watching {
            stages.extend(world.traced_stages().iter().map(|stage| (step, *stage)));
            world.trace(&[]);
        }
        if blow.is_none() {
            blow = world
                .blows_met
                .iter()
                .find(|(by, _)| *by == 0)
                .map(|(_, met)| (met.impulse * newton_seconds, met.struck));
        }
        if landing.is_none() {
            if let Some(punch) = world
                .landed_punches()
                .iter()
                .find(|punch| punch.by == 0 && punch.on == 1 && punch.struck == Struck::Head)
            {
                landing = Some((step, punch.speed, punch.weight));
            }
        }
    }
    let name = format!("{made:?} from {spacing:.2} body heights");
    let Some((landed_on, speed, weight)) = landing else {
        return format!("{name}: did not land on the head");
    };
    let mut out = vec![format!(
        "{name}: landed at {speed:.2} m/s with {weight:.2} kg behind the fist; its blow {}",
        blow.map_or("none".to_string(), |(blow, bone)| format!(
            "{blow:.1} N s to its {}",
            if bone == skull {
                "skull".to_string()
            } else if bone == rig.cervical {
                "neck".to_string()
            } else {
                format!("bone {bone}")
            }
        ))
    )];
    out.extend(skull_response(&stages, landed_on, m_per_px, h));
    out.join("\n")
}

/// What the traced skull (`stages`, each with the step it ran in) did from
/// the step `from` on, for the hit read-outs: its speed along the punch and
/// its turning substep by substep, how they changed over 25 ms, its hardest
/// throw and turning, the change of its turning within a blow's 17 ms, and
/// each phase's part in those changes.
fn skull_response(
    stages: &[(usize, crate::simulation::TracedStage)],
    from: usize,
    m_per_px: f64,
    h: f64,
) -> Vec<String> {
    let landed_on = from;
    // The skull as each substep began (its "integrate" stage), from the
    // landing's step on: its speed along the punch (forward, m/s), up, and
    // its turning (rad/s).
    let begun: Vec<(f64, f64, f64)> = stages
        .iter()
        .filter(|(step, stage)| *step >= landed_on && stage.phase == "integrate")
        .map(|(_, stage)| {
            (
                stage.velocity_before.x * m_per_px,
                -stage.velocity_before.y * m_per_px,
                stage.spin_before,
            )
        })
        .collect();
    let window = 6.min(begun.len().saturating_sub(1));
    let mut out = Vec::new();
    if window == 0 {
        out.push("  (no substeps traced after the landing)".to_string());
        return out;
    }
    out.push(format!(
        "  the skull, substep by substep ({:.1} ms) from the landing's step: forward m/s {}; turning rad/s {}",
        h * 1000.0,
        begun[..=window.min(begun.len() - 1)]
            .iter()
            .map(|(forward, _, _)| format!("{forward:+.2}"))
            .collect::<Vec<_>>()
            .join(" "),
        begun[..=window.min(begun.len() - 1)]
            .iter()
            .map(|(_, _, spin)| format!("{spin:+.1}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let (mut thrown, mut spun, mut fastest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for pair in begun[..=window].windows(2) {
        let ((f0, u0, s0), (f1, u1, s1)) = (pair[0], pair[1]);
        thrown = thrown.max(hypot(f1 - f0, u1 - u0) / h / STANDARD_GRAVITY);
        spun = spun.max(((s1 - s0) / h).abs());
        fastest = fastest.max(s1.abs());
    }
    let knockout = begun[..=window]
        .windows(crate::simulation::knockout::BLOW_SUBSTEPS.min(window + 1))
        .map(|part| {
            let spins = part.iter().map(|(_, _, spin)| *spin);
            spins.clone().fold(f64::MIN, f64::max) - spins.fold(f64::MAX, f64::min)
        })
        .fold(0.0_f64, f64::max);
    out.push(format!(
        "  over {:.0} ms: speed along the punch changed {:+.2} m/s, up {:+.2}; hardest throw {:.0} g, turning {:.0} rad/s² and {:.1} rad/s; {:.1} rad/s within a blow (a knockout at {:.0})",
        window as f64 * h * 1000.0,
        begun[window].0 - begun[0].0,
        begun[window].1 - begun[0].1,
        thrown,
        spun,
        fastest,
        knockout,
        crate::simulation::knockout::KNOCKOUT_TURN
    ));
    // Each phase's change of the skull's speed along the punch and of its
    // turning, over the same substeps.
    let first_time = stages
        .iter()
        .position(|(step, stage)| *step >= landed_on && stage.phase == "integrate")
        .expect("the landing's step was traced");
    let integrates: Vec<usize> = stages
        .iter()
        .enumerate()
        .filter(|(_, (step, stage))| *step >= landed_on && stage.phase == "integrate")
        .map(|(at, _)| at)
        .collect();
    let last = integrates.get(window).copied().unwrap_or(stages.len());
    let mut by_phase: Vec<(&'static str, f64, f64)> = Vec::new();
    for (_, stage) in &stages[first_time..last] {
        let forward = (stage.velocity_after.x - stage.velocity_before.x) * m_per_px;
        let turning = stage.spin_after - stage.spin_before;
        match by_phase.iter_mut().find(|entry| entry.0 == stage.phase) {
            Some(entry) => {
                entry.1 += forward;
                entry.2 += turning;
            }
            None => by_phase.push((stage.phase, forward, turning)),
        }
    }
    by_phase
        .sort_by(|p, q| (q.1.abs() + q.2.abs() * 0.1).total_cmp(&(p.1.abs() + p.2.abs() * 0.1)));
    out.push(format!(
        "  by phase (m/s along the punch, rad/s of turning): {}",
        by_phase
            .iter()
            .filter(|entry| entry.1.abs() >= 0.005 || entry.2.abs() >= 0.05)
            .map(|(phase, forward, turning)| format!("{phase} {forward:+.2}, {turning:+.1}"))
            .collect::<Vec<_>>()
            .join("; ")
    ));
    out
}

/// A blow with no fist behind it, `RP_IMPULSES` newton seconds (8 and 16 if
/// not: 16 is what an Olympic boxer's straight punch gives a free head, 9.1
/// m/s with 2.9 kg behind it, Walilko, Viano and Bir 2005), passed to a
/// fighter standing still at the front of its face at the jaw's height, back
/// along its facing, as `land_fist_blows` passes a fist's (`World::give_test_blow`);
/// `RP_SET` and `RP_TRY` as `print_hit_anatomy` takes them. It
/// prints what the head would do if it were free over the blow's 8 ms (its
/// piece's speed and turning changed by the blow alone, and the hardest
/// throw and turning a half-sine blow gives), against what the struck skull
/// did, as `print_hit_anatomy` reads it: whether the neck holds the head
/// harder than a real one does while a punch lands (`cargo test --release
/// --lib print_head_impulse -- --ignored --nocapture`).
#[test]
#[ignore = "gives a standing fighter's head a known blow and prints how it moved; run with --ignored --nocapture"]
fn print_head_impulse() {
    let impulses: Vec<f64> = std::env::var("RP_IMPULSES").map_or(vec![8.0, 16.0], |list| {
        list.split(',')
            .map(|value| value.trim().parse().expect("an impulse in newton seconds"))
            .collect()
    });
    for impulse in impulses {
        let mut world = fighters_at(1.2);
        for _ in 0..90 {
            step_world(&mut world, &[]);
        }
        let rig = world.bodies[1].fighter.clone().expect("a fighter");
        let skull = rig.skull;
        let m_per_px = world.mm_per_px() * 0.001;
        let dt = world.materials.fixed_dt;
        let h = dt / world.materials.substeps.max(1) as f64;
        // Back along the struck fighter's facing: away from the other.
        let hips = |body: usize| {
            let rig = world.bodies[body].fighter.clone().expect("a fighter");
            world.bones[rig.pelvis].b.x
        };
        let heading = Vec2 {
            x: if hips(1) > hips(0) { 1.0 } else { -1.0 },
            y: 0.0,
        };
        // The front of the face at the jaw's height: of the points the skull
        // carries within 1.5 cm of the jaw's height, the one furthest toward
        // the other fighter.
        let jaw = lerp(
            world.bones[skull].a,
            world.bones[skull].b,
            crate::simulation::mover::AIM_UP_THE_SKULL,
        );
        let near = 0.015 / m_per_px;
        let at = world
            .points
            .iter()
            .zip(&world.point_holds)
            .filter(|(point, hold)| {
                point.body == 1
                    && hold.posture.bones[0] == skull
                    && (point.position.y - jaw.y).abs() <= near
            })
            .map(|(point, _)| point.position)
            .min_by(|p, q| (p.x * heading.x).total_cmp(&(q.x * heading.x)))
            .expect("the face's points at the jaw's height");
        // What the blow alone gives the head's piece if nothing else held it.
        world.measure_bone_pieces();
        let head = world.bone_pieces[skull].clone().expect("the head's piece");
        let momentum = impulse / (crate::simulation::soft::KG_PER_MASS * m_per_px);
        let free_speed = momentum / head.mass * m_per_px;
        let free_turn = cross(subtract(at, head.centre), heading) * momentum / head.inertia;
        let blow = 0.008;
        let free_throw = std::f64::consts::FRAC_PI_2 * free_speed / blow / STANDARD_GRAVITY;
        let free_spun = std::f64::consts::FRAC_PI_2 * free_turn.abs() / blow;
        world.give_test_blow(skull, at, heading, momentum);
        let mut stages = Vec::new();
        // The neck's and the chest's bones as well (targets 1 and 2), to tell a
        // neck that turns with the head from one that holds it.
        let mut below: Vec<(usize, crate::simulation::TracedStage)> = Vec::new();
        let start = 0;
        // The head's and the neck's joints, step by step: the angle from their
        // rest, their range, how far they gave, and what their stops and their
        // muscles turned them with.
        let joints_now = |world: &World| {
            [(Hinge::Head, "head"), (Hinge::Neck, "neck")]
                .map(|(hinge, name)| {
                    let index = rig.hinge(hinge);
                    let joint = world.bone_joints[index];
                    let turn = crate::simulation::soft::JointTurn::angle(&joint, &world.bones);
                    let angle = wrap_angle(turn - joint.rest_angle);
                    format!(
                        "{name} {:+.1} deg in {:+.0}..{:+.0}, gave {:.1} mm, stop {:+.0} N m, muscles {:+.0}",
                        angle.to_degrees(),
                        joint.min_angle.to_degrees(),
                        joint.max_angle.to_degrees(),
                        world.joint_slip(index).unwrap_or(0.0) * world.mm_per_px(),
                        world.joint_stop(index).unwrap_or(0.0),
                        world.joint_torque(index)
                    )
                })
                .join("; ")
        };
        println!("  before: {}", joints_now(&world));
        // `RP_NECK_STEPS=30` follows the neck that many steps, not only four.
        let shown: usize = std::env::var("RP_NECK_STEPS")
            .ok()
            .and_then(|steps| steps.parse().ok())
            .unwrap_or(4);
        for step in 0..shown.max(12) {
            world.trace(&[
                Traced::Bone(skull),
                Traced::Bone(rig.cervical),
                Traced::Bone(rig.thoracic),
            ]);
            step_world(&mut world, &[]);
            if step < shown {
                println!("  step {step}: {}", joints_now(&world));
            }
            for stage in world.traced_stages() {
                if stage.target == 0 {
                    stages.push((step, *stage));
                } else {
                    below.push((step, *stage));
                }
            }
            world.trace(&[]);
        }
        // `RP_NECK_SPINS=1`: how fast the head, the neck and the chest turn as
        // each substep begins, and which phases turned the head in it.
        if std::env::var("RP_NECK_SPINS").is_ok() {
            let starts = |target: usize| -> Vec<f64> {
                let of = if target == 0 { &stages } else { &below };
                (of.iter())
                    .filter(|(_, stage)| stage.target == target && stage.phase == "integrate")
                    .map(|(_, stage)| stage.spin_before)
                    .collect()
            };
            let mut by: Vec<Vec<(&'static str, f64)>> = Vec::new();
            for (_, stage) in &stages {
                if stage.phase == "integrate" && by.last().is_none_or(|told| !told.is_empty()) {
                    by.push(Vec::new());
                }
                let turned = stage.spin_after - stage.spin_before;
                if let Some(told) = by.last_mut() {
                    match told.iter_mut().find(|entry| entry.0 == stage.phase) {
                        Some(entry) => entry.1 += turned,
                        None => told.push((stage.phase, turned)),
                    }
                }
            }
            let spins = [0, 1, 2].map(starts);
            for (substep, told) in by.iter().enumerate().take(26) {
                let told: Vec<String> = (told.iter())
                    .filter(|(_, turned)| turned.abs() >= 0.4)
                    .map(|(phase, turned)| format!("{phase} {turned:+.1}"))
                    .collect();
                let at = |part: usize| spins[part].get(substep).copied().unwrap_or(0.0);
                println!(
                    "    {substep:>2}: head {:+6.1} neck {:+6.1} chest {:+5.1}   {}",
                    at(0),
                    at(1),
                    at(2),
                    told.join(", ")
                );
            }
        }
        for (target, name) in [(1, "neck"), (2, "chest")] {
            let begun: Vec<(f64, f64)> = below
                .iter()
                .filter(|(_, stage)| stage.target == target && stage.phase == "integrate")
                .map(|(_, stage)| {
                    (
                        stage.velocity_before.x * m_per_px * heading.x,
                        stage.spin_before,
                    )
                })
                .take(7)
                .collect();
            println!(
                "  the {name}'s bone, substep by substep: back m/s {}; turning rad/s {}",
                begun
                    .iter()
                    .map(|(back, _)| format!("{back:+.2}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                begun
                    .iter()
                    .map(|(_, spin)| format!("{spin:+.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            // Which phases moved it, over the first six substeps.
            let mut seen = 0;
            let mut by_phase: Vec<(&'static str, f64, f64)> = Vec::new();
            for (_, stage) in below.iter().filter(|(_, stage)| stage.target == target) {
                if stage.phase == "integrate" {
                    seen += 1;
                }
                if seen == 0 || seen > 6 {
                    continue;
                }
                let back =
                    (stage.velocity_after.x - stage.velocity_before.x) * m_per_px * heading.x;
                let turn = stage.spin_after - stage.spin_before;
                match by_phase.iter_mut().find(|entry| entry.0 == stage.phase) {
                    Some(entry) => {
                        entry.1 += back;
                        entry.2 += turn;
                    }
                    None => by_phase.push((stage.phase, back, turn)),
                }
            }
            by_phase.sort_by(|p, q| {
                (q.1.abs() + 0.05 * q.2.abs()).total_cmp(&(p.1.abs() + 0.05 * p.2.abs()))
            });
            println!(
                "    by phase (m/s back, rad/s): {}",
                by_phase
                    .iter()
                    .filter(|entry| entry.1.abs() >= 0.02 || entry.2.abs() >= 0.3)
                    .map(|(phase, back, turn)| format!("{phase} {back:+.2}, {turn:+.1}"))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
        }
        println!(
            "{impulse:.1} N s at the jaw, {:.1} cm in front of the head's middle and {:.1} cm below it ({:.2} kg, the piece it moves): \
             a free head would go {free_speed:.2} m/s and turn {:.1} rad/s, the hardest throw {free_throw:.0} g and turning {free_spun:.0} rad/s²",
            (at.x - head.centre.x).abs() * m_per_px * 100.0,
            (at.y - head.centre.y) * m_per_px * 100.0,
            head.mass * crate::simulation::soft::KG_PER_MASS,
            free_turn.abs()
        );
        for line in skull_response(&stages, start, m_per_px, h) {
            println!("{line}");
        }
        let torn_springs = world.springs.iter().filter(|spring| spring.broken).count();
        let torn_ties = world.attachments.iter().filter(|tie| tie.broken).count();
        println!(
            "  torn: {torn_springs} fibres, {torn_ties} fat ties, skin {} times, joints {}",
            world.stats.broken_skin,
            world.stats.broken_bone_joints + world.stats.bone_joint_subluxations
        );
    }
}

/// The struck fighter's head, neck and chest as built, for a rigid-chain
/// estimate of the head's answer to a blow (`print_head_chain`): each bone
/// piece's mass (kg), centre and turning mass (kg m²), and the head's and
/// the neck's joints, in metres in the fighter's own frame, forward and up
/// (`cargo test --release --lib print_head_chain -- --ignored --nocapture`).
#[test]
#[ignore = "prints the head, neck and chest pieces and joints as built; run with --ignored --nocapture"]
fn print_head_chain() {
    let mut world = fighters_at(1.2);
    for _ in 0..90 {
        step_world(&mut world, &[]);
    }
    world.measure_bone_pieces();
    let rig = world.bodies[1].fighter.clone().expect("a fighter");
    let m_per_px = world.mm_per_px() * 0.001;
    let kg = crate::simulation::soft::KG_PER_MASS;
    // From the struck fighter's hips, toward the other fighter and up, in metres.
    let hips = world.bones[rig.pelvis].b;
    let toward = if world.bones[world.bodies[0].fighter.clone().expect("a fighter").pelvis]
        .b
        .x
        < hips.x
    {
        -1.0
    } else {
        1.0
    };
    let own = |at: Vec2| {
        (
            (at.x - hips.x) * toward * m_per_px,
            -(at.y - hips.y) * m_per_px,
        )
    };
    for (name, bone) in [
        ("head", rig.skull),
        ("neck", rig.cervical),
        ("chest", rig.thoracic),
    ] {
        let piece = world.bone_pieces[bone].clone().expect("a piece");
        let at = own(piece.centre);
        println!(
            "{name}: {:.3} kg at ({:+.4}, {:+.4}) m, turning mass {:.5} kg m^2",
            piece.mass * kg,
            at.0,
            at.1,
            piece.inertia * kg * m_per_px * m_per_px
        );
    }
    for (name, hinge) in [("head joint", Hinge::Head), ("neck joint", Hinge::Neck)] {
        let joint = world.bone_joints[rig.hinge(hinge)];
        let at = own(lerp(
            world.bones[joint.b].a,
            world.bones[joint.b].b,
            joint.t_b,
        ));
        println!("{name}: ({:+.4}, {:+.4}) m", at.0, at.1);
    }
}

/// Where a blow's momentum goes: a standing fighter's head takes
/// `print_head_impulse`'s blow (`RP_IMPULSES`, its first, 16 N s if not),
/// and after each step the momentum back along the blow of its head (the
/// skull and the flesh it carries, `PointHold::posture`), neck, chest, arms,
/// the rest of it and the other fighter is set against the same steps with
/// no blow, in newton seconds: how much of the blow the head keeps, and how
/// much the neck passes on to the trunk while it lands (`cargo test
/// --release --lib print_head_momentum -- --ignored --nocapture`;
/// `RP_AIS` and `RP_SET` as the other read-outs take them).
#[test]
#[ignore = "prints where a blow's momentum goes, phase by phase; run with --ignored --nocapture"]
fn print_head_momentum() {
    let impulse: f64 = std::env::var("RP_IMPULSES")
        .ok()
        .and_then(|list| {
            list.split(',')
                .next()
                .and_then(|first| first.trim().parse().ok())
        })
        .unwrap_or(16.0);
    let mut world = fighters_at(1.2);
    for _ in 0..90 {
        step_world(&mut world, &[]);
    }
    let rig = world.bodies[1].fighter.clone().expect("a fighter");
    let (skull, neck) = (rig.skull, rig.cervical);
    let m_per_px = world.mm_per_px() * 0.001;
    let kg = crate::simulation::soft::KG_PER_MASS;
    let hips = |body: usize| {
        let rig = world.bodies[body].fighter.clone().expect("a fighter");
        world.bones[rig.pelvis].b.x
    };
    let heading = Vec2 {
        x: if hips(1) > hips(0) { 1.0 } else { -1.0 },
        y: 0.0,
    };
    let jaw = lerp(
        world.bones[skull].a,
        world.bones[skull].b,
        crate::simulation::mover::AIM_UP_THE_SKULL,
    );
    let near = 0.015 / m_per_px;
    let at = world
        .points
        .iter()
        .zip(&world.point_holds)
        .filter(|(point, hold)| {
            point.body == 1
                && hold.posture.bones[0] == skull
                && (point.position.y - jaw.y).abs() <= near
        })
        .map(|(point, _)| point.position)
        .min_by(|p, q| (p.x * heading.x).total_cmp(&(q.x * heading.x)))
        .expect("the face's points at the jaw's height");
    // Each region's mass: its bone and the flesh it carries.
    let mass_of = |region: usize| {
        let bone = [skull, neck][region];
        (world.bones[bone].mass
            + world
                .points
                .iter()
                .zip(&world.point_holds)
                .filter(|(point, hold)| point.body == 1 && hold.posture.bones[0] == bone)
                .map(|(point, _)| point.mass)
                .sum::<f64>())
            * kg
    };
    // The world before the blow, for the regions' momenta below.
    let unhit = world.clone();
    println!(
        "{impulse:.1} N s at the jaw; the head {:.2} kg, the neck {:.2} kg (bones and the flesh each carries)",
        mass_of(0),
        mass_of(1)
    );
    // Each region's momentum back along the blow at the end of each step (its
    // last substep's velocity), in N s: where the blow's momentum went.
    let region_of = |world: &World, body: usize, bone: usize| -> usize {
        if body != 1 {
            return 5;
        }
        match bone {
            b if b == skull => 0,
            b if b == neck => 1,
            b if b == rig.thoracic => 2,
            b if [
                rig.upper_arms[0],
                rig.upper_arms[1],
                rig.forearms[0],
                rig.forearms[1],
                rig.hands[0],
                rig.hands[1],
            ]
            .contains(&b) =>
            {
                3
            }
            _ => {
                let _ = world;
                4
            }
        }
    };
    let momenta = |world: &World| {
        let dt = world.materials.fixed_dt;
        let mut sums = [0.0_f64; 6];
        for (point, hold) in world.points.iter().zip(&world.point_holds) {
            let region = region_of(world, point.body as usize, hold.posture.bones[0]);
            sums[region] += point.mass * (point.position.x - point.previous.x) / dt;
        }
        for (index, bone) in world.bones.iter().enumerate() {
            let region = region_of(world, bone.body as usize, index);
            let middle =
                0.5 * ((bone.a.x - bone.previous_a.x) + (bone.b.x - bone.previous_b.x)) / dt;
            sums[region] += bone.mass * middle;
        }
        sums.map(|sum| sum * kg * m_per_px * heading.x)
    };
    let mut probe = unhit.clone();
    let mut after_steps = Vec::new();
    for _ in 0..4 {
        step_world(&mut probe, &[]);
        let now = momenta(&probe);
        after_steps.push(now);
    }
    // The same steps with the blow, against those without it.
    let mut hit = unhit;
    hit.give_test_blow(skull, at, heading, impulse / (kg * m_per_px));
    let mut with_blow = Vec::new();
    for _ in 0..4 {
        step_world(&mut hit, &[]);
        with_blow.push(momenta(&hit));
    }
    let names = [
        "head",
        "neck",
        "chest",
        "arms",
        "rest of it",
        "the other fighter",
    ];
    for (step, (with, without)) in with_blow.iter().zip(&after_steps).enumerate() {
        println!(
            "  after {:.0} ms, the blow's momentum back, by region (N s): {}",
            (step + 1) as f64 * world.materials.fixed_dt * 1000.0,
            names
                .iter()
                .zip(with.iter().zip(without))
                .map(|(name, (w, o))| format!("{name} {:+.2}", w - o))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

/// How still a fighter's head stands, for the hit read-outs: the right
/// fighter of two standing for 4 s with no keys, each half second its
/// head's turn from its neck's and its neck's from its chest's (degrees),
/// how fast its skull's middle moves (m/s) and turns (rad/s), and anything
/// torn (`cargo test --release --lib print_head_still -- --ignored
/// --nocapture`; `RP_AIS`, `RP_SET` as the other read-outs take them).
#[test]
#[ignore = "prints how still a standing fighter's head is; run with --ignored --nocapture"]
fn print_head_still() {
    let mut world = fighters_at(1.2);
    let rig = world.bodies[1].fighter.clone().expect("a fighter");
    let m_per_px = world.mm_per_px() * 0.001;
    let dt = world.materials.fixed_dt;
    let turn = |world: &World, hinge: Hinge| {
        let joint = world.bone_joints[rig.hinge(hinge)];
        let angle = crate::simulation::soft::JointTurn::angle(&joint, &world.bones);
        wrap_angle(angle - joint.rest_angle).to_degrees()
    };
    for step in 0..=240 {
        if step % 30 == 0 {
            let skull = world.bones[rig.skull];
            let speed = hypot(
                0.5 * (skull.a.x - skull.previous_a.x + skull.b.x - skull.previous_b.x),
                0.5 * (skull.a.y - skull.previous_a.y + skull.b.y - skull.previous_b.y),
            ) / dt
                * m_per_px;
            let angle = |a: Vec2, b: Vec2| libm::atan2(b.y - a.y, b.x - a.x);
            let spin =
                wrap_angle(angle(skull.a, skull.b) - angle(skull.previous_a, skull.previous_b))
                    / dt;
            println!(
                "{:.1} s: head {:+.1} deg on the neck, neck {:+.1} on the chest; skull {:.2} m/s, {:+.1} rad/s; torn skin {}",
                step as f64 * dt,
                turn(&world, Hinge::Head),
                turn(&world, Hinge::Neck),
                speed,
                spin,
                world.stats.broken_skin
            );
        }
        step_world(&mut world, &[]);
    }
}

/// One punch on a head, for `print_blow_ledger`: the momentum the arm brought
/// and the head was given, in newton seconds; how far the blow's line passed
/// under the head's middle, in centimetres; how fast a head held by nothing
/// would have turned from it, and how fast the engine's turned, in radians a
/// second; and the fist's speed, the weight behind it and how far the punch
/// went downward, in degrees.
#[derive(Clone, Copy, Debug)]
struct HeadBlow {
    brought: f64,
    given: f64,
    lever: f64,
    free: f64,
    turned: f64,
    speed: f64,
    weight: f64,
    down: f64,
}

/// A fight of `seconds` in which both throw whenever they can, stepping in
/// when out of reach: every punch on a head.
fn head_blows_of(seed: u64, seconds: usize) -> Vec<HeadBlow> {
    let mut world = fighters_at(0.60);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut chance = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let height = crate::world_frame().height;
    let m_per_px = world.mm_per_px() * 0.001;
    let newton_seconds = crate::simulation::soft::KG_PER_MASS * m_per_px;
    let mut blows = Vec::new();
    let mut waiting: [Option<HeadBlow>; 2] = [None; 2];
    let mut measured = [0, 1].map(|body| world.head_blows(body).0);
    for step in 0..seconds * 60 {
        let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
        let apart = (stands(1) - stands(0)).abs() / height;
        let doing = [0, 1].map(|body| world.fighter_doing(body).unwrap_or_default());
        let mut keys = Vec::new();
        for body in [0, 1] {
            let me = &doing[body];
            if step < 30 || me.punch.is_some() || me.fallen || doing[1 - body].fallen {
                continue;
            }
            if apart > 0.60 {
                if me.step.is_none() {
                    keys.push((body, Move::StepIn));
                }
            } else if chance() < 1.0 / 20.0 {
                let made = if chance() < 0.5 {
                    Move::Jab
                } else {
                    Move::Cross
                };
                keys.push((body, made));
            }
        }
        step_world(&mut world, &keys);
        for (_, blow) in world.blows_met.clone() {
            let on = world.bones[blow.struck].body as usize;
            let rig = world.bodies[on].fighter.clone().expect("a fighter");
            if blow.struck != rig.skull {
                continue;
            }
            let given = blow.impulse.max(0.0) * newton_seconds;
            waiting[on] = Some(HeadBlow {
                brought: blow.weight * blow.closing * newton_seconds,
                given,
                // Under the middle turns the face up, whichever way it looks.
                lever: blow.lever
                    * m_per_px
                    * 100.0
                    * if blow.heading.x > 0.0 { -1.0 } else { 1.0 },
                free: (blow.lever * blow.impulse.max(0.0) / blow.inertia).abs(),
                turned: 0.0,
                speed: blow.closing * m_per_px,
                weight: blow.weight * crate::simulation::soft::KG_PER_MASS,
                down: libm::atan2(blow.heading.y, blow.heading.x.abs()).to_degrees(),
            });
        }
        for body in [0, 1] {
            let (count, turn) = world.head_blows(body);
            if count != measured[body] {
                measured[body] = count;
                if let Some(blow) = waiting[body].take() {
                    blows.push(HeadBlow {
                        turned: turn,
                        ..blow
                    });
                }
            }
        }
    }
    blows
}

/// Where a punch's push goes on its way to the head's turning, over the
/// punches two fighters land on each other's heads (2026-12-21, the user:
/// "maybe the way we calculate head damage is incorrect ... the programming
/// behind how it is calculated"): what the arm brought, what the head was
/// given, how far under the head's middle it struck, how fast a free head
/// would have turned from it and how fast this one did (`RP_AIS`, `RP_SET`,
/// `RP_SEEDS`; `cargo test --release --lib print_blow_ledger -- --ignored
/// --nocapture`, about 40 s). Beside it, measured: top boxers' crosses into a
/// free target as heavy as a head gave it 18.6 N s, the arm losing 19.5
/// (Nakano et al. 2008), and Olympic boxers' punches ran 65 mm from the
/// dummy's head's middle (Viano et al. 2005).
#[test]
#[ignore = "prints where a punch's push goes on its way to the head; run with --ignored --nocapture"]
fn print_blow_ledger() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=12).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let blows: Vec<HeadBlow> = crate::simulation::on_all_cores::all_in_order(seeds.len(), |at| {
        head_blows_of(seeds[at], 30)
    })
    .into_iter()
    .flatten()
    .collect();
    let n = blows.len().max(1) as f64;
    let mean = |of: fn(&HeadBlow) -> f64| blows.iter().map(of).sum::<f64>() / n;
    println!(
        "{} punches on heads: at {:.2} m/s with {:.2} kg behind them; the arm brought {:.1} N s, the head was given {:.1} ({:.0}% of it)",
        blows.len(),
        mean(|blow| blow.speed),
        mean(|blow| blow.weight),
        mean(|blow| blow.brought),
        mean(|blow| blow.given),
        100.0 * mean(|blow| blow.given) / mean(|blow| blow.brought),
    );
    println!(
        "  the blow's line {:.1} cm under the head's middle on average ({:.1} either way), {:.0} degrees downward; a free head would turn {:.1} rad/s, this one turned {:.1}",
        mean(|blow| blow.lever),
        mean(|blow| blow.lever.abs()),
        mean(|blow| blow.down),
        mean(|blow| blow.free),
        mean(|blow| blow.turned),
    );
    for (low, high) in [
        (-20.0, -2.0),
        (-2.0, 0.0),
        (0.0, 2.0),
        (2.0, 4.0),
        (4.0, 6.0),
        (6.0, 20.0),
    ] {
        let mine: Vec<&HeadBlow> = blows
            .iter()
            .filter(|blow| blow.lever >= low && blow.lever < high)
            .collect();
        let m = mine.len().max(1) as f64;
        println!(
            "  {low:+.0} to {high:+.0} cm under: {:3.0}% of them, brought {:.1}, given {:.1} N s, free {:.1}, turned {:.1} rad/s",
            100.0 * mine.len() as f64 / n,
            mine.iter().map(|blow| blow.brought).sum::<f64>() / m,
            mine.iter().map(|blow| blow.given).sum::<f64>() / m,
            mine.iter().map(|blow| blow.free).sum::<f64>() / m,
            mine.iter().map(|blow| blow.turned).sum::<f64>() / m,
        );
    }
    let past =
        |line: f64| 100.0 * blows.iter().filter(|blow| blow.turned > line).count() as f64 / n;
    println!(
        "  turned past 20: {:.0}%, past 28 (a rock at even odds): {:.1}%, past 34 (a knockout): {:.1}%",
        past(20.0),
        past(28.0),
        past(34.0)
    );
}
