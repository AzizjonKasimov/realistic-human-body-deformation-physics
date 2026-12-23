//! For filming only: plays scripted fights with no window and says of each
//! fight's first punch on a head how it would look in slow motion, to choose
//! one for a close-up. The left fighter throws it.
//!
//!     punch_look FILE STEPS THREADS real|blend [NAME=VALUE ...]
//!     punch_look --pictures FROM TO FILE STEPS THREADS real|blend [NAME=VALUE ...]
//!
//! FILE has a fight a line: `ID SPACING SCRIPT`, SPACING in body heights
//! (0.78 in the game), SCRIPT a gesture as the app's `--side --gesture` takes
//! it, or `ai:SEED` for the engine's random fight (every punch on a head
//! then). `real` looks at what happened inside each step, as the app's
//! `--substeps` films it, `blend` at a straight line across it, as without.
//! `fighters_by_ai=true` has the AI move both. A line for each punch, with
//! tabs: id, spacing, step, by, punch, speed (m/s), gap as the step it lands
//! in begins (cm), gap as the head starts to move, ms from the step's start
//! until it does and until skin meets skin, nearest gap (under 0: how deep the
//! fist's skin lies in the head's flesh), ms the fist stays on the head, cm it
//! drives on after the touch, cm the head is pushed within 3 and 8 steps,
//! degrees it turns, cm it is pushed while the fist is on it, face or neck,
//! the elbow's bend at the touch and at its straightest, the way the fist
//! flies (degrees below level), cm it slides across the face, how high on the
//! head it lands (0 the chin, 1 the crown), cm the head has moved before the
//! touch, and the script. With `--pictures` it prints twelve pictures a step
//! of steps FROM to TO instead.
use realistic_physics as rp;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

const PICTURES: usize = 12;
const BEFORE: usize = 3;
const AFTER: usize = 14;

#[derive(Clone)]
enum Moves {
    Gesture(rp::scenarios::Gesture),
    Random(rp::RandomMoves),
}

fn input_of(moves: &mut Moves, frame: i32, frames: rp::BodyFrame) -> rp::InputState {
    match moves {
        Moves::Gesture(gesture) => {
            let input = gesture.input(frame, frames);
            // Side-view fighters get their moves and no tool, as the new
            // app's captures play them; the old app's tool is parked far off.
            rp::InputState { moves: input.moves, ..rp::InputState::default() }
        }
        Moves::Random(moves) => {
            let mut input = rp::InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                if let Some(made) = made {
                    let word = format!("{made:?}");
                    if !(word.starts_with("Lean") || word.starts_with("Duck") || word.starts_with("Block")) {
                        input.moves[body] = Some((body, made));
                    }
                }
            }
            input
        }
    }
}

#[derive(Clone, Copy)]
struct Seen {
    step: usize,
    picture: usize,
    look: rp::FistLook,
}

fn minus(a: rp::Vec2, b: rp::Vec2) -> rp::Vec2 {
    rp::Vec2 { x: a.x - b.x, y: a.y - b.y }
}
fn dot(a: rp::Vec2, b: rp::Vec2) -> f64 {
    a.x * b.x + a.y * b.y
}
fn length(a: rp::Vec2) -> f64 {
    dot(a, a).sqrt()
}
fn middle(p: (rp::Vec2, rp::Vec2)) -> rp::Vec2 {
    rp::Vec2 { x: (p.0.x + p.1.x) * 0.5, y: (p.0.y + p.1.y) * 0.5 }
}
fn angle(p: (rp::Vec2, rp::Vec2)) -> f64 {
    let d = minus(p.1, p.0);
    d.y.atan2(d.x)
}
fn turned(from: f64, to: f64) -> f64 {
    let mut d = to - from;
    while d > std::f64::consts::PI { d -= 2.0 * std::f64::consts::PI; }
    while d < -std::f64::consts::PI { d += 2.0 * std::f64::consts::PI; }
    d.to_degrees()
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let pictures = if args[0] == "--pictures" {
        let of = (args[1].parse::<usize>().unwrap(), args[2].parse::<usize>().unwrap());
        args.drain(..3);
        Some(of)
    } else {
        None
    };
    let fights: Vec<(String, f64, String)> = std::fs::read_to_string(&args[0])
        .expect("a file of fights")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut parts = line.splitn(3, ' ');
            let id = parts.next().unwrap().to_string();
            let spacing = parts.next().unwrap().parse().expect("a spacing");
            (id, spacing, parts.next().unwrap().to_string())
        })
        .collect();
    let steps: usize = args[1].parse().unwrap();
    let threads: usize = args[2].parse().unwrap();
    let real = args[3] == "real";
    let settings: Vec<String> = args[4..].to_vec();
    let parsed = rp::parse_settings(&settings).expect("settings");
    rp::scenarios::use_settings(parsed.clone());
    let mut materials = rp::Materials::default();
    rp::apply_settings(&mut materials, &parsed).expect("settings");
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some((id, spacing, script)) = fights.get(at) else { break };
                print!("{}", play(id, *spacing, script, steps, real, materials, pictures));
            });
        }
    });
}

fn play(
    id: &str,
    spacing: f64,
    script: &str,
    steps: usize,
    real: bool,
    materials: rp::Materials,
    pictures: Option<(usize, usize)>,
) -> String {
    let mut told = String::new();
    let mut world = rp::create_side_fighters_at(materials, spacing);
    if real {
        world.film_substeps();
    }
    let dt = world.materials().fixed_dt;
    let frame = rp::world_frame();
    let mut moves = match script.strip_prefix("ai:") {
        Some(seed) => Moves::Random(rp::RandomMoves::new(seed.parse().unwrap())),
        None => Moves::Gesture(rp::scenarios::Gesture::parse(script).expect("a gesture")),
    };
    let mut kept: VecDeque<(rp::World, Moves, usize)> = VecDeque::new();
    let random = script.starts_with("ai:");
    let mut pressed: Option<usize> = None;
    for step in 1..=steps {
        let before = moves.clone();
        let input = input_of(&mut moves, step as i32 - 1, frame);
        let told_to = |input: &rp::InputState| {
            input.moves.iter().flatten().any(|(body, made)| {
                *body == 0 && matches!(made, rp::Move::Jab | rp::Move::Cross)
            })
        };
        if told_to(&input) && pressed.is_none() {
            pressed = Some(step);
        }
        if random || pressed.is_some_and(|at| step >= at + 2) {
            kept.push_back((world.clone(), before, step));
            if kept.len() > BEFORE + 1 {
                kept.pop_front();
            }
        }
        if !random && pressed.is_some_and(|at| step > at + 60) {
            break;
        }
        world.step(dt, &input, rp::scenarios::SCENARIO_WIDTH);
        let landed: Vec<rp::LandedPunch> = world.landed_punches().to_vec();
        for punch in landed {
            if punch.struck != rp::Struck::Head || kept.len() < 2 {
                continue;
            }
            let hand = usize::from(format!("{:?}", punch.kind) == "Cross");
            // Which of the rig's hands threw it: the one nearer the head.
            let near = |h: usize| world.fist_look(punch.by, h, punch.on).map_or(f64::INFINITY, |l| l.gap);
            let hand = if near(0) <= near(1) { 0 } else { hand.max(1) };
            let seen = replay(&kept, step, punch.by, hand, punch.on, dt, frame);
            if let Some((from, to)) = pictures {
                tell_pictures(&mut told, &seen, step, from, to, world.mm_per_px() * 0.1);
                writeln!(told, "landing: {:?} by {} at {:.2} m/s on step {step}", punch.kind, punch.by, punch.speed).unwrap();
                return told;
            }
            tell_landing(&mut told, id, spacing, script, step, &punch, &seen, world.mm_per_px() * 0.1);
            if !random && punch.by == 0 {
                return told;
            }
        }
    }
    told
}

/// Plays the steps round a landing again and looks at every picture of them.
fn replay(
    kept: &VecDeque<(rp::World, Moves, usize)>,
    landing: usize,
    by: usize,
    hand: usize,
    on: usize,
    dt: f64,
    frame: rp::BodyFrame,
) -> Vec<Seen> {
    let (mut world, mut moves, first) = kept.front().cloned().unwrap();
    let mut seen = Vec::new();
    let mut earlier = rp::MotionSnapshot::default();
    let mut actual = rp::MotionSnapshot::default();
    for step in first..=landing + AFTER {
        world.capture_motion(&mut earlier);
        let input = input_of(&mut moves, step as i32 - 1, frame);
        world.step(dt, &input, rp::scenarios::SCENARIO_WIDTH);
        for picture in 1..=PICTURES {
            world.blend_motion(&earlier, picture as f64 / PICTURES as f64, &mut actual);
            if let Some(look) = world.fist_look(by, hand, on) {
                seen.push(Seen { step, picture, look });
            }
            world.restore_motion(&actual);
        }
    }
    seen
}

struct Told {
    zero: usize,
    starts: Option<usize>,
    touch: Option<usize>,
    /// How far the head has strayed from its own way as skin meets skin, in
    /// centimetres at its chin or its crown.
    stray: f64,
}

/// The picture that ends the step before the landing, the picture in which the
/// head has left its own way by 0.15 cm, and the one in which skin meets skin.
fn moments(seen: &[Seen], landing: usize, cm: f64) -> Option<Told> {
    let zero = seen.iter().position(|s| s.step == landing)?.checked_sub(1)?;
    let back = zero.checked_sub(PICTURES)?;
    let strays = |n: usize| {
        let share = (n as f64 - zero as f64) / PICTURES as f64;
        let ends = |s: &Seen| [s.look.ends.0, s.look.ends.1];
        let (was, is, now) = (ends(&seen[back]), ends(&seen[zero]), ends(&seen[n]));
        (0..2)
            .map(|k| {
                let each = minus(is[k], was[k]);
                let own = rp::Vec2 { x: is[k].x + each.x * share, y: is[k].y + each.y * share };
                length(minus(now[k], own)) * cm
            })
            .fold(0.0, f64::max)
    };
    let starts = (zero + 1..seen.len()).find(|&n| strays(n) > 0.2);
    let touch = (back..seen.len()).find(|&n| seen[n].look.gap <= 0.1);
    let stray = touch.map_or(f64::NAN, |n| if n > zero { strays(n) } else { 0.0 });
    Some(Told { zero, starts, touch, stray })
}

#[allow(clippy::too_many_arguments)]
fn tell_landing(
    told: &mut String,
    id: &str,
    spacing: f64,
    script: &str,
    landing: usize,
    punch: &rp::LandedPunch,
    seen: &[Seen],
    cm: f64,
) {
    let Some(Told { zero, starts, touch, stray }) = moments(seen, landing, cm) else { return };
    let ms = |pictures: f64| pictures / PICTURES as f64 * 1000.0 / 60.0;
    let nearest = seen[zero..].iter().map(|s| s.look.gap).fold(f64::INFINITY, f64::min);
    let at_start = starts.map_or(f64::NAN, |n| seen[n].look.gap);
    let from = touch.unwrap_or(zero + 1);
    let way = {
        let d = minus(seen[zero].look.hand.1, seen[zero - PICTURES].look.hand.1);
        let l = length(d).max(1e-9);
        rp::Vec2 { x: d.x / l, y: d.y / l }
    };
    let along = |a: rp::Vec2, b: rp::Vec2| dot(minus(b, a), way) * cm;
    let last = seen.len();
    let drive = (from..last).map(|n| along(seen[from].look.hand.1, seen[n].look.hand.1)).fold(0.0, f64::max);
    let within = |steps: usize| last.min(from + steps * PICTURES + 1);
    let push = |steps: usize| (from..within(steps)).map(|n| along(middle(seen[from].look.skull), middle(seen[n].look.skull))).fold(0.0, f64::max);
    let turn = (from..within(12)).map(|n| turned(angle(seen[from].look.skull), angle(seen[n].look.skull)).abs()).fold(0.0, f64::max);
    let parted = (from..last).find(|&n| seen[n].look.gap > 0.3 && n > from).unwrap_or(last);
    let held = if touch.is_some() { ms((parted - from) as f64) } else { 0.0 };
    let bones = if touch.is_some() {
        along(middle(seen[from].look.skull), middle(seen[parted.min(last - 1)].look.skull))
    } else {
        0.0
    };
    let parted_at = parted.min(last - 1);
    let up = rp::Vec2 { x: -way.y, y: way.x };
    let aside = |a: rp::Vec2, b: rp::Vec2| dot(minus(b, a), up) * cm;
    let slide = aside(seen[from].look.hand.1, seen[parted_at].look.hand.1)
        - aside(middle(seen[from].look.skull), middle(seen[parted_at].look.skull));
    let straight = seen[from..within(4)].iter().map(|s| s.look.elbow).fold(f64::INFINITY, f64::min);
    writeln!(
        told,
        "{id}\t{spacing}\t{landing}\t{}\t{:?}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{:.2}\t{:.1}\t{:.2}\t{:.2}\t{:.2}\t{:.1}\t{:.2}\t{}\t{:.0}\t{:.0}\t{:.0}\t{:.2}\t{:.2}\t{:.2}\t{script}",
        punch.by,
        punch.kind,
        punch.speed,
        seen[zero].look.gap,
        at_start,
        starts.map_or("never".into(), |n| format!("{:.1}", ms(n as f64 - zero as f64))),
        touch.map_or("never".into(), |n| format!("{:.1}", ms(n as f64 - zero as f64))),
        nearest,
        held,
        drive,
        push(3),
        push(8),
        turn,
        bones,
        if touch.map_or(false, |n| seen[n].look.neck) { "neck" } else { "face" },
        seen[from].look.elbow,
        straight,
        way.y.atan2(way.x.abs()).to_degrees(),
        slide,
        seen[from].look.high,
        stray,
    )
    .unwrap();
}

fn tell_pictures(told: &mut String, seen: &[Seen], landing: usize, from: usize, to: usize, cm: f64) {
    let Some(Told { zero, starts, touch, .. }) = moments(seen, landing, cm) else { return };
    let base = seen[zero];
    writeln!(told, "step.picture\tms from the landing step's start\tgap cm\tbones apart cm\tfist moved cm\thead moved cm\thead turned deg").unwrap();
    for (n, s) in seen.iter().enumerate().filter(|(_, s)| s.step >= from && s.step <= to) {
        writeln!(
            told,
            "{}.{:02}\t{:.1}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}{}{}",
            s.step,
            s.picture,
            (n as f64 - zero as f64) / PICTURES as f64 * 1000.0 / 60.0,
            s.look.gap,
            s.look.bones_apart,
            length(minus(s.look.hand.1, base.look.hand.1)) * cm * if n < zero { -1.0 } else { 1.0 },
            length(minus(middle(s.look.skull), middle(base.look.skull))) * cm,
            turned(angle(base.look.skull), angle(s.look.skull)),
            if Some(n) == starts { "\t<- the head leaves its own way" } else { "" },
            if Some(n) == touch { "\t<- skin meets skin" } else { "" },
        )
        .unwrap();
    }
}
