//! How the AI's fighters stand on their feet (`print_feet`): in the random
//! fights `print_ai_falls` plays, how often the floor bears each foot, where
//! along it, how often on its front alone with the heel up, how far it is
//! tipped then, and, on whole feet (`feet.rs`), how far the toes bend and
//! whether they lie flat; and what a foot does as its heel is raised
//! (`print_raised_heels`), drawn with `RP_DRAW`.

use super::falls::{fight_input, fight_play};
use super::*;
use crate::profile::{Hinge, Side};
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::fighter_of;

/// How long each fight is, in seconds.
const SECONDS: f64 = 20.0;
/// How far over its rest a foot's heel counts as up, and the end it stands on
/// or its toes' tip as down, in centimetres.
const UP_CM: f64 = 2.0;
const DOWN_CM: f64 = 1.0;

/// What one side's feet did, both fighters' together.
#[derive(Clone, Default)]
struct Foot {
    /// The fighter-steps the floor bore it, those with its heel up on its
    /// front alone, and of those the ones its toes lay flat on the floor and
    /// the ones it stood on the tip of its toes, bent as far as they go.
    borne: u32,
    raised: u32,
    toes_flat: u32,
    on_tip: u32,
    /// What it bore on its heel, its ball and its toes, in newtons, summed
    /// over all its steps and over those with the heel up.
    newtons: [f64; 3],
    raised_newtons: [f64; 3],
    /// How far it was tipped with the heel up, and how far its toes were
    /// bent, in degrees.
    tipped: Vec<f64>,
    bent: Vec<f64>,
    /// The steps its ankle stood within 3 degrees of its toes-up end.
    ankle_up: u32,
    /// How far its toes' muscles that press and that lift were switched on, as
    /// shares of their strength, on each step the floor bore it.
    pressing: Vec<f64>,
    lifting: Vec<f64>,
}

impl Foot {
    fn add(&mut self, other: &Foot) {
        self.borne += other.borne;
        self.raised += other.raised;
        self.toes_flat += other.toes_flat;
        self.on_tip += other.on_tip;
        self.ankle_up += other.ankle_up;
        for part in 0..3 {
            self.newtons[part] += other.newtons[part];
            self.raised_newtons[part] += other.raised_newtons[part];
        }
        self.tipped.extend(&other.tipped);
        self.bent.extend(&other.bent);
        self.pressing.extend(&other.pressing);
        self.lifting.extend(&other.lifting);
    }
}

/// Reads fighter `body`'s foot on `side` after a step into `foot`.
fn read(world: &World, body: usize, side: usize, foot: &mut Foot) {
    let (rig, frame) = fighter_of(world, body);
    let Some(hold) = world
        .foot_holds
        .iter()
        .find(|hold| hold.bone == rig.feet[side])
    else {
        return;
    };
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let newtons = world.newtons() * h;
    let cm = world.mm_per_px() * 0.1;
    let toes = hold.sprung;
    let push = [
        -hold.impulse[0].y / newtons,
        -hold.impulse[1].y / newtons,
        toes.map_or(0.0, |toes| -toes.impulse.y / newtons),
    ];
    if push.iter().sum::<f64>() < 20.0 {
        return;
    }
    foot.borne += 1;
    if let Some(toes) = toes {
        foot.pressing.push(100.0 * toes.pull[0]);
        foot.lifting.push(100.0 * toes.pull[1]);
    }
    for part in 0..3 {
        foot.newtons[part] += push[part];
    }
    let bone = world.bones[hold.bone];
    let ball = hold.ball(bone.a, bone.b);
    let up = |place: Vec2, rest: f64| (world.floor_y - place.y - rest) * cm;
    let ankle = rig.hinge(Hinge::Ankle(Side::BOTH[side]));
    let joint = &world.bone_joints[ankle];
    if let Some(turn) = world.joint_turn(ankle) {
        let near = 3.0_f64.to_radians();
        let at_its_end = if frame.facing > 0.0 {
            turn <= joint.min_angle + near
        } else {
            turn >= joint.max_angle - near
        };
        foot.ankle_up += u32::from(at_its_end);
    }
    let heel_up = up(bone.a, bone.sole + hold.heel_rest);
    if heel_up <= UP_CM || up(ball, bone.sole) >= 4.0 * DOWN_CM || push[0] >= 1.0 {
        return;
    }
    foot.raised += 1;
    for part in 0..3 {
        foot.raised_newtons[part] += push[part];
    }
    // Tipped from how it lies with the foot flat.
    let length = distance(bone.a, ball) * cm;
    let flat = libm::asin((hold.heel_rest * cm / length).clamp(-1.0, 1.0));
    let now = libm::asin(((ball.y - bone.a.y) * cm / length).clamp(-1.0, 1.0));
    foot.tipped.push((now - flat).to_degrees());
    if let Some(toes) = toes {
        let tip = world.bones[toes.bone];
        let at_the_end = toes.bent > crate::simulation::feet::TOES_UP - 0.02;
        foot.on_tip += u32::from(at_the_end);
        foot.toes_flat += u32::from(!at_the_end && up(tip.b, tip.sole) < DOWN_CM);
        foot.bent.push(toes.bent.to_degrees());
    }
}

/// Plays fight `seed` and reads both fighters' feet on each step they are on
/// them, from a second in: the lead feet's, then the rear feet's.
fn play(seed: u64) -> [Foot; 2] {
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    let steps = (SECONDS / dt) as usize;
    let (_, _, play) = fight_play(seed, steps);
    let mut feet = [Foot::default(), Foot::default()];
    for index in 0..steps {
        let input = fight_input(&play, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        if index < 60 {
            continue;
        }
        for body in (0..2).filter(|&body| !world.fighter_fallen(body)) {
            for (side, foot) in feet.iter_mut().enumerate() {
                read(&world, body, side, foot);
            }
        }
    }
    feet
}

/// The average of `values`, their middle, the tenth over, and the most.
fn told(values: &[f64]) -> String {
    if values.is_empty() {
        return "never".to_string();
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |share: f64| sorted[((sorted.len() - 1) as f64 * share) as usize];
    format!(
        "{:.0} on average (half {:.0}, a tenth over {:.0}, most {:.0})",
        sorted.iter().sum::<f64>() / sorted.len() as f64,
        at(0.5),
        at(0.9),
        at(1.0)
    )
}

/// Prints how the AI's fighters stand on their feet in the random fights
/// `RP_SEEDS` names (`FROM-TO`, 1 to 12 if not), 20 s each (`cargo test
/// --release --lib print_feet -- --ignored --nocapture`; `RP_AIS` for a run's
/// AI, `RP_SET` for settings, `fighter_whole_feet=false` for the feet before
/// `feet.rs`).
#[test]
#[ignore = "prints how the fighters stand on their feet; run with --ignored --nocapture"]
fn print_feet() {
    let (from, to) = std::env::var("RP_SEEDS").map_or((1, 12), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (
            from.parse::<u64>().expect("a seed"),
            to.parse::<u64>().expect("a seed"),
        )
    });
    let played = all_in_order((to - from + 1) as usize, |index| play(from + index as u64));
    let mut feet = [Foot::default(), Foot::default()];
    for fight in &played {
        for side in 0..2 {
            feet[side].add(&fight[side]);
        }
    }
    println!("fights {from} to {to}, {SECONDS:.0} s each:");
    let share = |count: u32, of: u32| 100.0 * f64::from(count) / f64::from(of.max(1));
    for (name, foot) in ["lead", "rear"].iter().zip(&feet) {
        let mean = |sums: [f64; 3], steps: u32| {
            let each = sums.map(|sum| sum / f64::from(steps.max(1)));
            format!(
                "{:.0} N (heel {:.0}, ball {:.0}, toes {:.0})",
                each.iter().sum::<f64>(),
                each[0],
                each[1],
                each[2]
            )
        };
        println!(
            "  {name} foot: borne on {} steps with {}; its ankle at its toes-up end on {:.0}%",
            foot.borne,
            mean(foot.newtons, foot.borne),
            share(foot.ankle_up, foot.borne),
        );
        println!(
            "    on its front alone, the heel up, on {:.0}% of them, with {}, tipped {} degrees",
            share(foot.raised, foot.borne),
            mean(foot.raised_newtons, foot.raised),
            told(&foot.tipped),
        );
        if !foot.pressing.is_empty() {
            println!(
                "    its toes' muscles pressing with {} percent of their strength, lifting with {}",
                told(&foot.pressing),
                told(&foot.lifting),
            );
        }
        if !foot.bent.is_empty() {
            println!(
                "    its toes then bent up {} degrees, flat on the floor on {:.0}%, bent as far as they go on {:.0}%",
                told(&foot.bent),
                share(foot.toes_flat, foot.raised),
                share(foot.on_tip, foot.raised),
            );
        }
    }
}

/// Raises the heels of a fighter standing alone onto the balls of its feet
/// over a second and holds them there for half a second, its pose pitching
/// both feet by up to `pitch` radians and lifting its hips with its ankles;
/// `watch` sees every step.
fn raise_heels(world: &mut World, pitch: f64, mut watch: impl FnMut(&World, usize)) {
    let dt = world.materials.fixed_dt;
    let stance = world.bodies[0].fighter.as_ref().expect("a fighter").stance;
    for step in 0..90 {
        let raised = (step as f64 / 60.0).min(1.0);
        let pitch = pitch * raised * raised * (3.0 - 2.0 * raised);
        let mut pose = stance.pose();
        let whole = stance == crate::profile::Stance::WholeFeet;
        for foot in &mut pose.feet {
            foot.pitch += pitch;
            if whole {
                foot.ball.1 = 0.0;
                *foot = crate::profile::on_its_ball(*foot);
            }
        }
        pose.hips.1 += 0.066 * libm::sin(pitch);
        if let Some(mover) = world.bodies[0].mover.as_mut() {
            mover.driven = Some(crate::simulation::mover::Driven {
                pose,
                turns: [0.0; 16],
                toes: [0.0; 2],
                trunk: None,
            });
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        watch(world, step);
    }
}

/// Prints how a fighter's feet stand, and how they rise onto their balls as
/// its pose raises its heels (`cargo test --release --lib print_raised_heels
/// -- --ignored --nocapture`), on the feet before `feet.rs` and on whole ones;
/// `RP_DRAW=FILE` writes the moments for `tools/draw_moment.py`, the first
/// feet's steps numbered from 0 and the whole ones' from 1000.
#[test]
#[ignore = "prints how the feet stand and rise; run with --ignored --nocapture"]
fn print_raised_heels() {
    let draw = std::env::var("RP_DRAW").ok();
    if let Some(path) = &draw {
        std::fs::write(path, "").expect("RP_DRAW names a file to write");
    }
    for (kind, whole) in [(0, false), (1, true)] {
        let mut settings = ai_settings();
        settings.push(("fighter_whole_feet".to_string(), whole.to_string()));
        let mut world = create_side_fighters_with(Materials::default(), 1.2, &settings);
        for body in 0..2 {
            world.bodies[body].ai = None;
        }
        println!("{}:", ["one stiff rod", "whole feet"][kind]);
        raise_heels(&mut world, 0.6, |world, step| {
            let (rig, _) = fighter_of(world, 0);
            if step % 30 == 0 || step == 89 {
                for side in 0..2 {
                    println!("  step {step}, {}", foot_line(world, side));
                }
            }
            if let Some(path) = &draw {
                use std::io::Write as _;
                let mut file = std::fs::OpenOptions::new()
                    .append(true)
                    .open(path)
                    .expect("RP_DRAW names a file to write");
                let json = crate::simulation::folded_joints::moment_json(
                    world,
                    step + 1000 * kind,
                    rig.feet[1],
                );
                writeln!(file, "{json}").expect("write the moment");
            }
        });
    }
}

/// Where the left fighter's foot on `side` stands and what the floor bears it
/// with, on a line.
fn foot_line(world: &World, side: usize) -> String {
    let (rig, _) = fighter_of(world, 0);
    let bone = world.bones[rig.feet[side]];
    let hold = world
        .foot_holds
        .iter()
        .find(|hold| hold.bone == rig.feet[side])
        .expect("the foot's hold");
    let h = world.materials.fixed_dt / world.materials.substeps as f64;
    let newtons = world.newtons() * h;
    let cm = world.mm_per_px() * 0.1;
    let up = |place: Vec2| (world.floor_y - place.y) * cm;
    let mut line = format!(
        "{} foot: heel {:.1} cm up, ball {:.1}; the floor bears the heel with {:.0} N, the ball {:.0}",
        ["lead", "rear"][side],
        up(bone.a),
        up(bone.b),
        -hold.impulse[0].y / newtons,
        -hold.impulse[1].y / newtons,
    );
    if let Some(toes) = hold.sprung {
        line.push_str(&format!(
            ", the toes {:.0}, bent {:.0} deg up, their tip {:.1} cm up",
            -toes.impulse.y / newtons,
            toes.bent.to_degrees(),
            up(world.bones[toes.bone].b),
        ));
    }
    line
}
