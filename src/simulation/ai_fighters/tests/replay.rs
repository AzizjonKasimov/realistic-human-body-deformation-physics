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
//! whether it is down. `RP_REPLAY_FEET=FILE` also writes how hard the floor
//! bears each of its feet after every step, through their holds and through
//! the flesh lying on the floor, heel and ball, and how high each heel and
//! ball stand (`feet_line`), to see which foot carries the weight as it
//! steps. `RP_REPLAY_CENTRE=FILE` writes where its whole centre of mass
//! stands after every step, flesh and bones together and its bones' alone,
//! beside its feet's heels and balls (`centre_line`), to set its balance over
//! its feet beside the copy's.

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
    let feet_path = std::env::var("RP_REPLAY_FEET").ok();
    let mut feet_lines = vec![FEET_HEADER.to_string()];
    let centre_path = std::env::var("RP_REPLAY_CENTRE").ok();
    let mut centre_lines = vec![CENTRE_HEADER.to_string()];
    if feet_path.is_some() {
        world.measure_floor_push();
    }
    let mut next = 0;
    let mut played = 0;
    // A fighter that falls stops asking for moves, and the replay waited on
    // it for good (2026-12-17, the AI on the real neck stepping in): it stops
    // after twice the steps its actions take standing, and 2 s more.
    let most = actions.len() * 2 * STEPS_PER_ACTION + 120;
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
        if played >= most {
            println!(
                "the left fighter stopped asking for moves after {next} of {} actions (fallen?); stopped",
                actions.len()
            );
            break 'steps;
        }
        if feet_path.is_some() {
            let push = world.take_floor_push();
            feet_lines.push(feet_line(&world, played as f64 * dt, &push));
        }
        if centre_path.is_some() {
            centre_lines.push(centre_line(&world, played as f64 * dt));
        }
    }
    std::fs::write(&out_path, lines.join("\n") + "\n").expect("the replay file");
    if let Some(path) = &feet_path {
        std::fs::write(path, feet_lines.join("\n") + "\n").expect("the feet file");
    }
    if let Some(path) = &centre_path {
        std::fs::write(path, centre_lines.join("\n") + "\n").expect("the centre file");
    }
    println!(
        "{} actions played over {} steps of the world ({:.2} s) -> {out_path}",
        next,
        played,
        played as f64 * dt
    );
}

/// The centre file's columns (`centre_line`), `RP_REPLAY_CENTRE=FILE`.
const CENTRE_HEADER: &str =
    "time,centre_x,centre_y,bones_x,bones_y,rear_ball_x,rear_heel_x,lead_heel_x,lead_ball_x";

/// Where the left fighter's whole centre of mass stands, its flesh's points
/// and its bones together, and its bones' own, in its own frame (body heights
/// forward and up, as `read_fighter` gives its hips), with how far forward its
/// rear foot's ball and heel and its lead foot's heel and ball stand: to set
/// the body's balance over its feet beside the MuJoCo copy's, whose rigid
/// pieces carry their flesh at fixed places (2026-12-18, the AI's fighters
/// tipping back over the rear foot where the copy's sprang forward).
fn centre_line(world: &World, time: f64) -> String {
    let (rig, frame) = fighter_of(world, 0);
    let mut all = (0.0, Vec2::default());
    for point in world.points.iter().filter(|point| point.body == 0) {
        all.0 += point.mass;
        all.1 = add(all.1, scale(point.position, point.mass));
    }
    let mut bones = (0.0, Vec2::default());
    for bone in world.bones.iter().filter(|bone| bone.body == 0) {
        bones.0 += bone.mass;
        bones.1 = add(bones.1, scale(midpoint(bone.a, bone.b), bone.mass));
    }
    let whole = scale(add(all.1, bones.1), 1.0 / (all.0 + bones.0).max(1e-9));
    let bones_only = scale(bones.1, 1.0 / bones.0.max(1e-9));
    let mut values = vec![time];
    for at in [whole, bones_only] {
        let own = frame.own(at);
        values.extend([own.0, own.1]);
    }
    for (foot, end_b) in [
        (rig.feet[1], true),
        (rig.feet[1], false),
        (rig.feet[0], false),
        (rig.feet[0], true),
    ] {
        let bone = world.bones[foot];
        let hold = world.foot_holds.iter().find(|hold| hold.bone == foot);
        let at = if end_b {
            hold.map_or(bone.b, |hold| hold.ball(bone.a, bone.b))
        } else {
            bone.a
        };
        values.push(frame.own(at).0);
    }
    values
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The feet file's columns (`feet_line`).
const FEET_HEADER: &str = "time,lead_heel,lead_ball,rear_heel,rear_ball,\
lead_heel_flesh,lead_ball_flesh,rear_heel_flesh,rear_ball_flesh,flesh_elsewhere,\
lead_heel_mm,lead_ball_mm,rear_heel_mm,rear_ball_mm,\
lead_shin_sheet,lead_foot_sheet,rear_shin_sheet,rear_foot_sheet";

/// How hard the floor bore each of the left fighter's feet, in the body's
/// weights, lead foot first: through its holds over the last substep, heel
/// then ball (`print_foot_grip`'s measure; 0 for a foot not held); then
/// through the flesh lying on the floor, over the step on average (`push`,
/// `World::take_floor_push`), the flesh near each foot's bone by the half of
/// it nearer the heel or the ball, and the rest of the fighter's flesh; then
/// how high each foot's heel and ball stand above the floor, in mm; then the
/// flesh's push again by the sheet of flesh each point is part of, each
/// shin's and foot's (`Point::sheet`): the shin's flesh round the ankle, or
/// the foot's own.
fn feet_line(world: &World, time: f64, push: &[f64]) -> String {
    let (rig, _) = fighter_of(world, 0);
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let weight =
        crate::simulation::tissue::BODY_MASS_KG * world.materials.gravity * world.newtons() * h;
    let mut values = vec![time];
    let mut ends = Vec::new();
    for &foot in &rig.feet {
        let hold = world.foot_holds.iter().find(|hold| hold.bone == foot);
        for end in 0..2 {
            values.push(hold.map_or(0.0, |hold| -hold.impulse[end].y / weight));
        }
        let bone = world.bones[foot];
        let ball = hold.map_or(bone.b, |hold| hold.ball(bone.a, bone.b));
        ends.push((bone.a, ball));
    }
    // Mass times lift, summed over the step's substeps, is the impulse times
    // the substep's length: over h, and over the substeps for the average.
    let flesh_unit = weight * h * world.materials.substeps.max(1) as f64;
    let mut flesh = [0.0; 5];
    let mut sheets = [0.0; 4];
    for (index, &pushed) in push.iter().enumerate() {
        let Some(point) = world.points.get(index) else {
            continue;
        };
        if pushed <= 0.0 || point.body != 0 {
            continue;
        }
        use crate::profile::{Part, Side};
        let sheet = match Part::FAR_TO_NEAR.get(point.sheet as usize) {
            Some(Part::Shin(Side::Lead)) => Some(0),
            Some(Part::Foot(Side::Lead)) => Some(1),
            Some(Part::Shin(Side::Rear)) => Some(2),
            Some(Part::Foot(Side::Rear)) => Some(3),
            _ => None,
        };
        if let Some(sheet) = sheet {
            sheets[sheet] += pushed / (weight * h * world.materials.substeps.max(1) as f64);
        }
        // The nearer foot, if the point lies within the foot's own length of
        // its bone, heel to ball; else elsewhere.
        let mut part = 4;
        let mut nearest = f64::INFINITY;
        for (foot, &(heel, ball)) in ends.iter().enumerate() {
            let t = crate::simulation::segment_t(point.position, heel, ball);
            let on = add(heel, scale(subtract(ball, heel), t));
            let off = distance(point.position, on);
            if off < distance(heel, ball) && off < nearest {
                nearest = off;
                part = foot * 2 + usize::from(t > 0.5);
            }
        }
        flesh[part] += pushed / flesh_unit;
    }
    values.extend(flesh);
    let mm = world.mm_per_px();
    for &(heel, ball) in &ends {
        values.push((world.floor_y - heel.y) * mm);
        values.push((world.floor_y - ball.y) * mm);
    }
    values.extend(sheets);
    values
        .iter()
        .map(|v| format!("{v:.4}"))
        .collect::<Vec<_>>()
        .join(",")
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

/// A punch thrown from a file of actions at the other fighter standing still,
/// the struck head's turning read as a knockout reads it (`cargo test
/// --release --lib print_blow -- --ignored --nocapture`, with
/// `RP_REPLAY_ACTIONS`, `RP_REPLAY_OUT`, `RP_SPACING` and `RP_REPLAY_KEY=K:jab`
/// or `K:cross`, the punch's key pressed so that action K begins it): set
/// beside the MuJoCo copy throwing the same actions (`replay.py --blows`), so
/// that a punch paid by the damage it does (the user's decision, 2026-12-14)
/// does the same damage in both. The left fighter plays the actions, the
/// right holds its stance; each step of the world (1/60 s) is written as the
/// left's knuckles (forward and up, body heights, its own frame), the right
/// head's turning over each substep of the step (rad/s, `HeadSpin`), and the
/// speed of a punch landing on the right's head on the step (0 for none).
#[test]
#[ignore = "throws a punch from a file of actions and writes the struck head's turning; run with --ignored --nocapture"]
fn print_blow() {
    let actions_path =
        std::env::var("RP_REPLAY_ACTIONS").expect("RP_REPLAY_ACTIONS names a file of actions");
    let out_path = std::env::var("RP_REPLAY_OUT").expect("RP_REPLAY_OUT names the file to write");
    let spacing = std::env::var("RP_SPACING")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.52);
    let key = std::env::var("RP_REPLAY_KEY").expect("RP_REPLAY_KEY is K:jab or K:cross");
    let (at, made) = key.split_once(':').expect("K:jab or K:cross");
    let at: usize = at.parse().expect("the action the punch begins at");
    let made = if made == "jab" {
        Move::Jab
    } else {
        Move::Cross
    };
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
    let substeps = world.materials.substeps;
    let kept = crate::simulation::knockout::BLOW_SUBSTEPS;
    assert!(
        substeps <= kept,
        "a step of more substeps than a blow is read over"
    );
    let mut lines = vec![format!(
        "time,action,lead_knuckles_x,lead_knuckles_y,rear_knuckles_x,rear_knuckles_y,{},landed_speed",
        (0..substeps).map(|k| format!("spin{k}")).collect::<Vec<_>>().join(",")
    )];
    let mut next = 0;
    let mut played = 0;
    let mut pressed_yet = false;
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
        // The key on the step the action before the punch's own begins: the
        // engine takes a key as the next action begins (`World::choose_move`),
        // here the action numbered `at` (counted from 0).
        let pressed = if next == at && !pressed_yet {
            pressed_yet = true;
            vec![(0, made)]
        } else {
            Vec::new()
        };
        step_world(&mut world, &pressed);
        world.practise_ais();
        for body in 0..2 {
            let _ = world.take_judged(body);
        }
        played += 1;
        let landed = world
            .landed_punches()
            .iter()
            .find(|punch| punch.by == 0 && punch.on == 1 && punch.struck == Struck::Head)
            .map_or(0.0, |punch| punch.speed);
        let (rig, frame) = fighter_of(&world, 0);
        let knuckles = |side: usize| frame.own(world.bones[rig.hands[side]].b);
        let spins = world.bodies[1]
            .head
            .recent_spins()
            .map_or(vec![0.0; substeps], |recent| {
                recent[kept - substeps..].to_vec()
            });
        let mut values = vec![
            played as f64 * dt,
            next as f64,
            knuckles(0).0,
            knuckles(0).1,
            knuckles(1).0,
            knuckles(1).1,
        ];
        values.extend(spins);
        values.push(landed);
        lines.push(
            values
                .iter()
                .map(|v| format!("{v:.6}"))
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    std::fs::write(&out_path, lines.join("\n") + "\n").expect("the blow file");
    println!("{played} steps of the world -> {out_path}");
}
