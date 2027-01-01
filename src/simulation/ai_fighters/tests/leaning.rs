//! Whether the fighters the AI moves stand on their own feet or lean on each
//! other, and which of their falls come of it (`cargo test --release --lib
//! print_leaning -- --ignored --nocapture`). Built on what the films of the
//! falls showed (2026-12-20, the user: "there are too many falls"): the
//! fighter that falls first lies against the other like a plank against a
//! wall, its feet far behind it, until the other gives way; then it drops
//! flat, and the one it fell on soon sits down over it.
//!
//! The fights are `print_ai_falls`'s (seeds 1 to 40, `RP_SEEDS` others,
//! `RP_AIS` a run's AI, `RP_SET` settings changed). On every step it reads
//! where each fighter's centre of mass is, its flesh and bones together, over
//! its feet on the floor, and how hard the other fighter pushes it. A body at
//! rest whose centre of mass is past its feet is held up by something else:
//! past the ball of its front-most foot by `PAST_CM` it leans forward, on the
//! other fighter if that one pushes it back. It prints how much of their time
//! they lean, for how long at a stretch and how hard, and for each fall
//! whether the fighter that fell leaned before it and whether the other was
//! down already.
//!
//! `RP_LEANING=FILE` also writes every step of both fighters as a row of a
//! table (`HEADER`), for any other question about their balance, and
//! `RP_MOVES=FILE` how every joint stood on each step and what the AI asked of
//! it (`moves_header`), from which `tools/motion/mujoco/same_start.py` sets
//! the MuJoCo copy going from the same posture with the same commands, to
//! find where the two bodies part.

use std::fmt::Write as _;
use std::sync::Mutex;

use super::falls::{fight_input, fight_play};
use super::*;
use crate::simulation::reading::fighter_of;
use crate::simulation::shoulders::SHOULDER_MUSCLES;

const FIGHT_SECONDS: f64 = 20.0;
/// How far past its front-most foot's ball (or behind its rear-most foot's
/// heel) a body's centre of mass must be for it to lean, in centimetres.
const PAST_CM: f64 = 5.0;
/// A foot whose lower end is this near the floor stands on it, in
/// centimetres.
const ON_FLOOR_CM: f64 = 3.0;
/// The push from the other, as a share of the body's weight, that counts as
/// being held up by it.
const HELD_UP: f64 = 0.05;
/// How long before a fall the fighter's leaning is read, in steps: the last
/// second but its last tenth, in which it is falling already.
const BEFORE: usize = 60;
const FALLING: usize = 6;
/// The joints the AI turns, and the numbers of one of its actions.
const HINGES: usize = 16;
const ACTION: usize = ACTION_SIZE + one_ai::TRUNK_AIMS + one_ai::BLADE_AIMS;

/// The table's columns: the fight, the step and the fighter; whether it is
/// up; its move (0 standing, 1 stepping in, 2 stepping back, 3 the jab, 4 the
/// cross, -1 none); where its centre of mass is, forward and up, in
/// centimetres the way it faces; its hips, forward and up; its feet's heels
/// and balls, forward, and how high each foot's lower end is off the floor
/// (the lead foot's first); how far its chest and its pelvis lean forward, in
/// degrees; the other fighter's push on it, forward and up, and the floor's on
/// each foot, up and forward, in newtons.
const HEADER: &str = "seed,step,body,up,move,com_x,com_y,hips_x,hips_y,lead_heel,lead_ball,rear_heel,rear_ball,lead_off,rear_off,chest,pelvis,push_x,push_y,lead_up,rear_up,lead_x,rear_x";

/// What one fighter did on one step (`HEADER`).
#[derive(Clone, Copy, Default)]
struct Row {
    up: bool,
    made: i32,
    com: (f64, f64),
    hips: (f64, f64),
    heels: [f64; 2],
    balls: [f64; 2],
    off: [f64; 2],
    chest_deg: f64,
    pelvis_deg: f64,
    push: (f64, f64),
    borne: [f64; 2],
    across: [f64; 2],
}

impl Row {
    /// How far its centre of mass is past the ball of the front-most foot it
    /// stands on, in centimetres (below 0 behind it), and how far behind the
    /// heel of the rear-most; none with both feet off the floor.
    fn past_feet(&self) -> Option<(f64, f64)> {
        let standing = || (0..2).filter(|&side| self.off[side] < ON_FLOOR_CM);
        let front = standing()
            .map(|side| self.balls[side])
            .fold(f64::NEG_INFINITY, f64::max);
        let back = standing()
            .map(|side| self.heels[side])
            .fold(f64::INFINITY, f64::min);
        front
            .is_finite()
            .then(|| (self.com.0 - front, back - self.com.0))
    }

    fn leans_forward(&self) -> bool {
        self.up
            && self
                .past_feet()
                .is_some_and(|(forward, _)| forward >= PAST_CM)
    }

    fn leans_back(&self) -> bool {
        self.up && self.past_feet().is_some_and(|(_, back)| back >= PAST_CM)
    }

    /// Whether the other fighter pushes it back by `HELD_UP` of its weight.
    fn held_up(&self, weight: f64) -> bool {
        -self.push.0 >= HELD_UP * weight
    }

    fn line(&self, seed: u64, step: usize, body: usize) -> String {
        let mut out = format!("{seed},{step},{body},{},{}", u8::from(self.up), self.made);
        let cm = [
            self.com.0,
            self.com.1,
            self.hips.0,
            self.hips.1,
            self.heels[0],
            self.balls[0],
            self.heels[1],
            self.balls[1],
            self.off[0],
            self.off[1],
            self.chest_deg,
            self.pelvis_deg,
        ];
        for value in cm {
            let _ = write!(out, ",{value:.1}");
        }
        let newtons = [
            self.push.0,
            self.push.1,
            self.borne[0],
            self.borne[1],
            self.across[0],
            self.across[1],
        ];
        for value in newtons {
            let _ = write!(out, ",{value:.0}");
        }
        out
    }
}

/// Fighter `body` now, with what the other pushed it by over the step just
/// played (`push`, newtons, forward and up).
fn read(world: &World, body: usize, push: (f64, f64)) -> Row {
    let (rig, frame) = fighter_of(world, body);
    let cm = world.mm_per_px() * 0.1;
    let h = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
    let newtons = world.newtons() * h;
    let mut mass = 0.0;
    let mut sum = Vec2::default();
    for point in world
        .points
        .iter()
        .filter(|point| point.body as usize == body)
    {
        mass += point.mass;
        sum = add(sum, scale(point.position, point.mass));
    }
    for bone in world.bones.iter().filter(|bone| bone.body as usize == body) {
        mass += bone.mass;
        sum = add(sum, scale(midpoint(bone.a, bone.b), bone.mass));
    }
    let middle = scale(sum, 1.0 / mass.max(1e-9));
    // Forward the way it faces, and up from the floor, in centimetres.
    let own = |at: Vec2| (at.x * frame.facing * cm, (world.floor_y - at.y) * cm);
    let lean = |low: Vec2, high: Vec2| {
        let (low, high) = (own(low), own(high));
        libm::atan2(high.0 - low.0, high.1 - low.1) * 180.0 / std::f64::consts::PI
    };
    let mut row = Row {
        up: !world.fighter_fallen(body),
        made: world.ai_clip(body).map_or(-1, |clip| match clip {
            Clip::Stand => 0,
            Clip::Advance => 1,
            Clip::Retreat => 2,
            Clip::Jab => 3,
            Clip::Cross => 4,
            Clip::Kick => 5,
            Clip::Block => 6,
        }),
        com: own(middle),
        hips: own(world.bones[rig.pelvis].b),
        chest_deg: chest_lean(world, body) * 180.0 / std::f64::consts::PI,
        pelvis_deg: lean(world.bones[rig.pelvis].b, world.bones[rig.pelvis].a),
        push,
        ..Row::default()
    };
    for side in 0..2 {
        let hold = world
            .foot_holds
            .iter()
            .find(|hold| hold.bone == rig.feet[side]);
        let bone = world.bones[rig.feet[side]];
        let ball = bone.b;
        let rest = hold.map_or(0.0, |hold| hold.heel_rest);
        let floor = world.floor_y - bone.sole;
        row.heels[side] = own(bone.a).0;
        row.balls[side] = own(ball).0;
        row.off[side] = (floor - rest - bone.a.y).min(floor - ball.y) * cm;
        if let Some(hold) = hold {
            row.borne[side] = -(hold.impulse[0].y + hold.impulse[1].y) / newtons;
            row.across[side] = (hold.impulse[0].x + hold.impulse[1].x) * frame.facing / newtons;
        }
    }
    row
}

/// The columns of `RP_MOVES`'s table: the fight, the step, the fighter,
/// whether it is up, its move (as `HEADER`'s); how many steps of the world the
/// action in force has been played; its hips, forward and up, in body heights;
/// its pelvis's lean, forward, and each joint's turn as the AI sees them, in
/// radians; its trunk's turn (`one_ai::trunk_now`); the action's numbers; how
/// hard each joint's muscles pulled over the last substep, as a share of their
/// whole fresh strength, up its turn; the share of their tone a blow to
/// its head has left them (`World::rock_tone`); and what its shoulders' muscles
/// are doing (`World::shoulder_muscles_of`).
fn moves_header() -> String {
    let mut names = String::from("seed,step,body,up,move,played,hips_x,hips_y,pelvis");
    for joint in 0..HINGES {
        let _ = write!(names, ",turn{joint}");
    }
    for place in 0..one_ai::TRUNK_SEEN {
        let _ = write!(names, ",trunk{place}");
    }
    for place in 0..ACTION {
        let _ = write!(names, ",action{place}");
    }
    for joint in 0..HINGES {
        let _ = write!(names, ",pull{joint}");
    }
    names.push_str(",tone");
    for place in 0..SHOULDER_MUSCLES {
        let _ = write!(names, ",shoulder{place}");
    }
    names
}

/// Fighter `body`'s row of that table, after `step` steps of fight `seed`.
fn moves_line(world: &World, seed: u64, step: usize, body: usize, row: &Row) -> String {
    let fighter = read_fighter(world, body);
    let ai = world.bodies[body].ai.as_ref();
    let played = ai.and_then(|ai| ai.action).unwrap_or(0);
    let mut out = format!(
        "{seed},{step},{body},{},{},{played}",
        u8::from(row.up),
        row.made
    );
    let pelvis = row.pelvis_deg * std::f64::consts::PI / 180.0;
    let trunk = one_ai::trunk_now(world, body);
    for value in [fighter.hips.0, fighter.hips.1, pelvis]
        .iter()
        .chain(&fighter.turns[..HINGES])
        .chain(&trunk)
    {
        let _ = write!(out, ",{value:.5}");
    }
    for place in 0..ACTION {
        let asked = ai
            .and_then(|ai| ai.last_action.get(place))
            .copied()
            .unwrap_or(0.0);
        let _ = write!(out, ",{asked:.5}");
    }
    let (rig, frame) = fighter_of(world, body);
    let h = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
    for &hinge in rig.hinges.iter().take(HINGES) {
        let joint = &world.bone_joints[hinge];
        // A pose's turns are `-facing` times the window's (`read_body`).
        let whole = world.drive_limit(joint) * h;
        let pull = -frame.facing * joint.drive_impulse / whole.max(1e-12);
        let _ = write!(out, ",{:.3}", if whole > 0.0 { pull } else { 0.0 });
    }
    let _ = write!(out, ",{:.3}", world.rock_tone(body));
    for value in world.shoulder_muscles_of(body) {
        let _ = write!(out, ",{value:.5}");
    }
    out
}

/// Check fight `seed`, every step of both fighters, and the lines of
/// `RP_MOVES`'s table if it is asked for.
fn play(seed: u64, moves: bool) -> ([Vec<Row>; 2], Vec<String>) {
    let mut world = fighters();
    world.weigh_contacts();
    let dt = world.materials.fixed_dt;
    let steps = (FIGHT_SECONDS / dt) as usize;
    let (_, _, gesture) = fight_play(seed, steps);
    let mut rows: [Vec<Row>; 2] = Default::default();
    let mut lines = Vec::new();
    for index in 0..steps {
        let input = fight_input(&gesture, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let pushes = world.take_pushes();
        let mut on = [Vec2::default(); 2];
        let mut give = |first: usize, second: usize, push: Vec2| {
            on[first] = add(on[first], push);
            on[second] = add(on[second], scale(push, -1.0));
        };
        for &(first, second, push) in &pushes.met {
            give(
                world.bones[first].body as usize,
                world.bones[second].body as usize,
                push,
            );
        }
        for &(first, second, push) in &pushes.skins {
            give(first.0 as usize, second.0 as usize, push);
        }
        for body in 0..2 {
            let facing = fighter_of(&world, body).1.facing;
            let push = (on[body].x * facing / dt, -on[body].y / dt);
            let row = read(&world, body, push);
            if moves {
                lines.push(moves_line(&world, seed, index, body, &row));
            }
            rows[body].push(row);
        }
    }
    (rows, lines)
}

fn middle(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
}

/// How much the fighters lean on each other over the check fights, and which
/// falls come of it.
#[test]
#[ignore = "prints how the AI fighters lean on each other; run with --ignored --nocapture"]
fn print_leaning() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let moves_to = std::env::var("RP_MOVES").ok();
    let played = Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let (rows, lines) = play(seed, moves_to.is_some());
                played.lock().expect("the fights").push((seed, rows, lines));
            });
        }
    });
    let mut played = played.into_inner().expect("the fights");
    played.sort_by_key(|(seed, _, _)| *seed);
    if let Some(path) = &moves_to {
        let mut table = moves_header();
        for line in played.iter().flat_map(|(_, _, lines)| lines) {
            table.push('\n');
            table.push_str(line);
        }
        table.push('\n');
        std::fs::write(path, table).expect("RP_MOVES names a file to write");
        println!("wrote every step's joints and commands to {path}");
    }
    let played: Vec<(u64, [Vec<Row>; 2])> = played
        .into_iter()
        .map(|(seed, rows, _)| (seed, rows))
        .collect();

    let world = fighters();
    let dt = world.materials.fixed_dt;
    let weight = crate::simulation::tissue::BODY_MASS_KG * world.materials.gravity;
    let up: Vec<&Row> = played
        .iter()
        .flat_map(|(_, rows)| rows.iter().flatten())
        .filter(|row| row.up)
        .collect();
    let minutes = up.len() as f64 * dt / 60.0;
    let share = |count: usize, of: usize| 100.0 * count as f64 / of.max(1) as f64;
    println!(
        "{} fights, {minutes:.1} fighter-minutes standing; the body weighs {weight:.0} N",
        played.len()
    );
    for (name, leans) in [
        (
            "leaning forward past its feet",
            Row::leans_forward as fn(&Row) -> bool,
        ),
        ("leaning back behind its feet", Row::leans_back),
    ] {
        let now: Vec<&&Row> = up.iter().filter(|row| leans(row)).collect();
        let held = now.iter().filter(|row| row.held_up(weight)).count();
        // The stretches of it, half a tenth of a second or longer.
        let mut stretches = Vec::new();
        for (_, rows) in &played {
            for own in rows {
                let mut from = None;
                for (step, row) in own.iter().enumerate() {
                    match (leans(row), from) {
                        (true, None) => from = Some(step),
                        (false, Some(began)) => {
                            stretches.push((step - began) as f64 * dt);
                            from = None;
                        }
                        _ => {}
                    }
                }
            }
        }
        stretches.retain(|&seconds| seconds >= 0.05);
        println!(
            "{name} ({PAST_CM:.0}+ cm): {:.1}% of the time, {:.0}% of it pushed back by the other with {:.0}% of its weight or more ({:.0} N at the middle); {:.1} stretches a fighter-minute, {:.2} s at the middle, {} of 1 s or longer",
            share(now.len(), up.len()),
            share(held, now.len()),
            100.0 * HELD_UP,
            middle(now.iter().map(|row| -row.push.0).collect()),
            stretches.len() as f64 / minutes,
            middle(stretches.clone()),
            stretches.iter().filter(|&&seconds| seconds >= 1.0).count(),
        );
    }

    // The falls, each with what its fighter did before it.
    let mut falls = [[0usize; 2]; 3];
    for (seed, rows) in &played {
        for body in 0..2 {
            for step in 1..rows[body].len() {
                if rows[body][step].up || !rows[body][step - 1].up {
                    continue;
                }
                let before =
                    &rows[body][step.saturating_sub(BEFORE)..step.saturating_sub(FALLING).max(1)];
                let forward = before.iter().filter(|row| row.leans_forward()).count();
                let held = before
                    .iter()
                    .filter(|row| row.leans_forward() && row.held_up(weight))
                    .count();
                let back = before.iter().filter(|row| row.leans_back()).count();
                let others = !rows[1 - body][step].up;
                let kind = if 2 * forward >= before.len() {
                    0
                } else if 2 * back >= before.len() {
                    1
                } else {
                    2
                };
                falls[kind][usize::from(others)] += 1;
                println!(
                    "seed {seed}, {} fighter, {:.2} s{}: leaning forward on {:.0}% of the second before (held up by the other on {:.0}%), back on {:.0}%; its centre of mass {:+.0} cm past its front foot half a second before",
                    ["left", "right"][body],
                    step as f64 * dt,
                    if others { ", the other down already" } else { "" },
                    share(forward, before.len()),
                    share(held, before.len()),
                    share(back, before.len()),
                    rows[body][step.saturating_sub(30)]
                        .past_feet()
                        .map_or(f64::NAN, |(forward, _)| forward),
                );
            }
        }
    }
    for (kind, name) in [
        "leaning forward past its feet for half of the second before or more",
        "leaning back behind its feet as long",
        "neither",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "falls {name}: {} with the other up, {} with the other down already",
            falls[kind][0], falls[kind][1]
        );
    }
    if let Ok(path) = std::env::var("RP_LEANING") {
        let mut table = String::from(HEADER);
        table.push('\n');
        for (seed, rows) in &played {
            for step in 0..rows[0].len() {
                for (body, own) in rows.iter().enumerate() {
                    table.push_str(&own[step].line(*seed, step, body));
                    table.push('\n');
                }
            }
        }
        std::fs::write(&path, table).expect("RP_LEANING names a file to write");
        println!("wrote every step to {path}");
    }
}
