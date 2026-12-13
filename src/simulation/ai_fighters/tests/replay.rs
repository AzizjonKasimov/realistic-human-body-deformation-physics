//! The same actions played by the engine's fighter and by its MuJoCo copy,
//! to see where the copy moves differently (`cargo test --release --lib
//! print_replay -- --ignored --nocapture`, with `RP_REPLAY_ACTIONS=FILE` and
//! `RP_REPLAY_OUT=FILE`; `tools/motion/mujoco/replay.py` writes the actions,
//! plays them in the copy and sets the two side by side). The user's
//! decision of 2026-12-13 made MuJoCo the movement AI's main training place,
//! its problems to be fixed in the copy: this is how a difference between
//! the two is found and measured.
//!
//! Two fighters the AI moves, `RP_SPACING` body heights apart (0.9 if not,
//! where neither reaches the other), settled a second, then handed to
//! training as practice hands them; the left fighter is given the file's
//! actions one after another, each as its action begins (20 numbers a line,
//! as the one AI's: the joints' 16, the toes' 2, the pelvis's and chest's
//! turns), the right one the action that holds its stance. After every step
//! of the world (1/60 s) the left fighter is written as the copy reads its
//! own: its hips, its pelvis's and chest's lean, each joint's turn, each
//! fist's knuckles and middle, each foot's middle, its trunk's turn, and
//! whether it is down.

use super::*;

#[test]
#[ignore = "plays a file of actions on the left fighter and writes how it moved; run with --ignored --nocapture"]
fn print_replay() {
    let actions_path =
        std::env::var("RP_REPLAY_ACTIONS").expect("RP_REPLAY_ACTIONS names a file of actions");
    let out_path = std::env::var("RP_REPLAY_OUT").expect("RP_REPLAY_OUT names the file to write");
    let spacing = std::env::var("RP_SPACING")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.9);
    let text = std::fs::read_to_string(&actions_path).expect("the actions file");
    let actions: Vec<Vec<f32>> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            line.split(',')
                .map(|value| value.trim().parse::<f32>().expect("an action is numbers"))
                .collect()
        })
        .collect();
    let mut world = fighters_at(spacing);
    for _ in 0..60 {
        step_world(&mut world, &[]);
    }
    world.hand_the_ais_to_training(None, true, None, false);
    world.practise_ais();
    let still: Vec<f32> = {
        let mut action = one_ai::free_action(&world, 1, &[0.0; ACTION_SIZE]);
        action.resize(one_ai::free_action_size(&world, 1), 0.0);
        action
    };
    let dt = world.materials.fixed_dt;
    let mut lines = vec![replay_header()];
    let mut next = 0;
    let mut played = 0;
    'steps: loop {
        for body in 0..2 {
            if world.ai_due(body).is_none() {
                continue;
            }
            if body == 0 {
                let Some(action) = actions.get(next) else {
                    break 'steps;
                };
                world.act_for_ai(0, action);
                next += 1;
            } else {
                world.act_for_ai(1, &still);
            }
        }
        step_world(&mut world, &[]);
        world.practise_ais();
        for body in 0..2 {
            let _ = world.take_judged(body);
        }
        played += 1;
        lines.push(replay_line(&world, played as f64 * dt, next));
    }
    std::fs::write(&out_path, lines.join("\n") + "\n").expect("the replay file");
    println!(
        "{} actions played over {} steps of the world ({:.2} s) -> {out_path}",
        next,
        played,
        played as f64 * dt
    );
}

fn replay_header() -> String {
    let mut names = vec![
        "time".to_string(),
        "action".to_string(),
        "hips_x".to_string(),
        "hips_y".to_string(),
        "pelvis_lean".to_string(),
        "chest_lean".to_string(),
    ];
    names.extend((0..POSE_JOINTS).map(|j| format!("turn{j}")));
    for side in ["lead", "rear"] {
        names.push(format!("{side}_knuckles_x"));
        names.push(format!("{side}_knuckles_y"));
        names.push(format!("{side}_fist_x"));
        names.push(format!("{side}_fist_y"));
    }
    for side in ["lead", "rear"] {
        names.push(format!("{side}_foot_x"));
        names.push(format!("{side}_foot_y"));
    }
    names.extend((0..one_ai::TRUNK_SEEN).map(|k| format!("trunk{k}")));
    names.push("down".to_string());
    names.join(",")
}

fn replay_line(world: &World, time: f64, action: usize) -> String {
    let reading = read_fighter(world, 0);
    let (rig, frame) = fighter_of(world, 0);
    let pelvis = &world.bones[rig.pelvis];
    let pelvis_lean = crate::simulation::follow::lean_up(frame.own(pelvis.b), frame.own(pelvis.a));
    let mut values = vec![
        time,
        action as f64,
        reading.hips.0,
        reading.hips.1,
        pelvis_lean,
        chest_lean(world, 0),
    ];
    values.extend(reading.turns[..POSE_JOINTS].iter().copied());
    for side in 0..2 {
        let knuckles = frame.own(world.bones[rig.hands[side]].b);
        values.extend([
            knuckles.0,
            knuckles.1,
            reading.fists[side].0,
            reading.fists[side].1,
        ]);
    }
    for foot in reading.feet {
        values.extend([foot.0, foot.1]);
    }
    values.extend(one_ai::trunk_now(world, 0).unwrap_or([0.0; one_ai::TRUNK_SEEN]));
    values.push(if world.fighter_fallen(0) { 1.0 } else { 0.0 });
    values
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// How hard each foot of a fighter the AI moves grips the floor while it
/// holds its stance, against how hard the floor bears it (`cargo test
/// --release --lib print_foot_grip -- --ignored --nocapture`): the copy's
/// soles grip by Coulomb's rule, `Materials::floor_grip` of the floor's push,
/// and this says whether the engine's do the same.
#[test]
#[ignore = "prints the feet's grip against their load; run with --ignored --nocapture"]
fn print_foot_grip() {
    let mut world = fighters_at(0.9);
    for _ in 0..60 {
        step_world(&mut world, &[]);
    }
    world.hand_the_ais_to_training(None, true, None, false);
    world.practise_ais();
    let still: Vec<Vec<f32>> = (0..2)
        .map(|body| {
            let mut action = one_ai::free_action(&world, body, &[0.0; ACTION_SIZE]);
            action.resize(one_ai::free_action_size(&world, body), 0.0);
            action
        })
        .collect();
    for step in 0..120 {
        for body in 0..2 {
            if world.ai_due(body).is_some() {
                world.act_for_ai(body, &still[body]);
            }
        }
        step_world(&mut world, &[]);
        world.practise_ais();
        for body in 0..2 {
            let _ = world.take_judged(body);
        }
        if step % 30 == 29 {
            // The body's weight as an impulse over one substep, the units
            // the holds' impulses are in.
            let h = world.materials.fixed_dt / world.materials.substeps as f64;
            let weight = crate::simulation::tissue::BODY_MASS_KG
                * world.materials.gravity
                * world.newtons()
                * h;
            let borne: f64 = world
                .foot_holds
                .iter()
                .filter(|hold| world.bones[hold.bone].body == 0)
                .map(|hold| -(hold.impulse[0].y + hold.impulse[1].y))
                .sum();
            println!(
                "{:.2} s the feet's holds bear {:.2} of the body's weight; a pixel is {:.2} mm",
                (step + 1) as f64 / 60.0,
                borne / weight,
                world.mm_per_px()
            );
            for hold in &world.foot_holds {
                if world.bones[hold.bone].body != 0 {
                    continue;
                }
                let bearing: f64 = -(hold.impulse[0].y + hold.impulse[1].y);
                let grip = hold.grip[0] + hold.grip[1];
                let across = hold.impulse[0].x + hold.impulse[1].x;
                let bone = &world.bones[hold.bone];
                println!(
                    "{:.2} s foot bone {}: grip {:.4} against the floor's push {:.4} (grip / push {:.2}), pushed across {:+.4}; \
                     push on the heel {:.4} and the ball {:.4}; heel {:.2} px and ball {:.2} px above the floor; heel rest {:.2}",
                    (step + 1) as f64 / 60.0,
                    hold.bone,
                    grip,
                    bearing,
                    grip / bearing.max(1e-12),
                    across,
                    -hold.impulse[0].y,
                    -hold.impulse[1].y,
                    world.floor_y - bone.sole - bone.a.y,
                    world.floor_y - bone.sole - hold.ball(bone.a, bone.b).y,
                    hold.heel_rest
                );
            }
        }
    }
}
