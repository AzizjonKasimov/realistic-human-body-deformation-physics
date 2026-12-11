//! Every fall of the fighters the AI moves, in the random fights its
//! check-up plays, with what each fighter was doing and what its body did
//! over the second before it fell (`cargo test --release --lib
//! print_ai_falls -- --ignored --nocapture`). Built as the first step of
//! teaching the AI to keep its balance and to get up by itself (the user's
//! go-ahead, 2026-12-11): look at the falls, and at whether the body limits
//! the AI in them, before anything is changed.
//!
//! The fights are `print_ai_fight_punches`'s, which `check_one_ai.ps1`
//! counts falls in: seeds 1 to 40 (`RP_SEEDS` others), 20 s each, a key
//! about four times a second for each fighter, the built-in AI on the body
//! it learned on (`RP_AIS` a training run's; `RP_SET` settings changed, and
//! `RP_SET_LATER` with `RP_SET_AT` settings changed from a step on,
//! `settings_later`). For each fall it prints when
//! and who, what kind of fall it was (after a blow landed on the fighter in
//! the half second before, or else the move it made over most of that half
//! second), the keys pressed for it in the second before, which way it fell,
//! and what its body did over that second: how far each foot slid while it
//! stood on it and on how many steps the floor's grip held it where a dry
//! floor would have let it slide (`feet_on_floor.rs`), the joints that stood
//! `FAR_PAST_DEG` or more past their ranges, and those that pulled with all
//! their muscles' strength over the last half second, counted as training
//! counts them (`training::Env::log_strength`). Then it sums the falls up by
//! kind, beside the same measures over every step the fighters stood, so
//! that what comes before a fall can be told from what they do all the
//! time.
//!
//! With `RP_FALLS=FOLDER` it also writes `falls.csv`, a row a fall, and
//! `gestures.txt`, each fight with a fall as the key presses the app's
//! capture mode plays (`--side --gesture`, as `RP_GESTURE` writes a Classic
//! fight), and gives each fall the world's fingerprint `AFTER` steps on
//! (`inspect::digest`), which `tools/motion/film_falls.ps1` checks its film
//! against: the film shows the very fight the read-out saw.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::Mutex;

use super::*;
use crate::scenarios::Gesture;
use crate::simulation::feet_on_floor::{FeetOnFloor, FeetWatch};
use crate::simulation::follow::fighter_of;
use crate::simulation::training::{place_name, place_ways, METRES};

/// How long before a fall the read-out looks, in steps of the world: a
/// second.
const LOOK_BACK: usize = 60;
/// How recent a blow or a move must be to be what a fall came after: half a
/// second.
const RECENT: usize = 30;
/// Steps a film runs on past a fall, and the world's fingerprint is taken
/// after, so that the film can be checked to show the same fight.
const AFTER: usize = 45;
/// How far past its range a joint must stand, in degrees, to be named.
const FAR_PAST_DEG: f64 = 10.0;
/// The share of the last half second a joint must pull with all its
/// strength to be named.
const OFTEN_FULL: f64 = 0.3;
/// How long each fight lasts, as `print_ai_fight_punches` plays it.
const FIGHT_SECONDS: f64 = 20.0;
/// The joints the AI turns (`Hinge::ALL`).
const HINGES: usize = 16;
/// The rear ankle's place among them.
const REAR_ANKLE: usize = 15;
/// How much room beyond where two fighters stand (`World::hips_room`, in
/// body heights) ends each band the falls are counted in: within reach of a
/// punch (0.12, about 1.09 m between the hips, as the pairs' pressing player
/// takes it, `pairs::IN_REACH`), near, and far. An AI whose fighters keep
/// apart falls less and lands nothing (run push150k: 1 fall in the 40
/// fights, 0 of 2,276 punches on the head, 0.64 body heights of room on
/// average), so falls are set against the time spent at each distance.
const BANDS: [f64; 2] = [0.12, 0.35];
const BAND_NAMES: [&str; 3] = ["within reach", "near", "far"];
/// How low a fallen fighter's hips must come, in body heights, for it to
/// have been on the floor (where its hips count as sunk, `mover::
/// FALLEN_HIPS`): a fighter that only leaned past where it counts as down
/// can straighten up again in a moment, which is no getting up.
const ON_THE_FLOOR: f64 = 0.25;

/// The band room `room` falls in.
fn band(room: f64) -> usize {
    BANDS.iter().take_while(|&&end| room > end).count()
}

/// What one fighter did on one step, kept for the second before a fall.
#[derive(Clone, Copy)]
struct Moment {
    clip: Option<Clip>,
    /// A punch landed on it on this step.
    hit: bool,
    /// How far each foot (the lead's first) slid along the floor while it
    /// stood on it, in centimetres, and whether the floor's grip held it
    /// harder than a dry floor grips under the floor's push on it.
    slid_cm: [f64; 2],
    past_grip: [bool; 2],
    /// How far each joint stood past its range, in degrees, signed as a
    /// pose turns it (`place_ways`: negative the first way).
    past_deg: [f64; HINGES],
    /// Whether each joint pulled with all its strength, and which way: -1
    /// the first way, 1 the second, 0 not.
    full: [i8; HINGES],
    /// The hips' place forward in the fighter's own frame, in body heights,
    /// and the room beyond where two fighters stand (`World::hips_room`).
    hips: f64,
    room: f64,
}

/// What a fighter's feet did over one step: how far each slid standing and
/// whether its grip held it past a dry floor's, from the fight's running
/// counts before the step and after it.
fn feet_over_step(before: &FeetOnFloor, after: &FeetOnFloor) -> ([f64; 2], [bool; 2]) {
    let slid = [0, 1].map(|side| after.slid_cm[side] - before.slid_cm[side]);
    let past = [0, 1].map(|side| after.past_friction[side] > before.past_friction[side]);
    (slid, past)
}

/// What fighter `body` is doing now, with what its feet did over the step
/// just played and whether a punch landed on it.
fn moment(world: &World, body: usize, hit: bool, feet: ([f64; 2], [bool; 2])) -> Moment {
    let (rig, frame) = fighter_of(world, body);
    let h = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
    let mut past_deg = [0.0; HINGES];
    let mut full = [0i8; HINGES];
    for (place, &index) in rig.hinges.iter().enumerate() {
        let joint = world.bone_joints[index];
        if joint.broken {
            continue;
        }
        if let Some(turn) = world.joint_turn(index) {
            let past = turn - turn.clamp(joint.min_angle, joint.max_angle);
            // A pose's turns are `-facing` times the window's (`read_body`).
            past_deg[place] = -frame.facing * past * 180.0 / std::f64::consts::PI;
        }
        // As training counts it (`Env::log_strength`).
        let limit = world.drive_limit(&joint) * h * world.muscle_strength(world.joint_body(&joint));
        if limit <= 0.0 {
            continue;
        }
        let (least, most) = joint.drive.bounds(limit);
        let window_way = if joint.drive_impulse >= 0.99 * most && most > 0.0 {
            1.0
        } else if joint.drive_impulse <= 0.99 * least && least < 0.0 {
            -1.0
        } else {
            0.0
        };
        full[place] = (-frame.facing * window_way) as i8;
    }
    Moment {
        clip: world.bodies[body].ai.as_ref().map(|ai| ai.follow.clip),
        hit,
        slid_cm: feet.0,
        past_grip: feet.1,
        past_deg,
        full,
        hips: frame.own(world.bones[rig.pelvis].b).0,
        room: world.hips_room(body),
    }
}

/// A move's name in a fall's story.
fn move_name(clip: Option<Clip>) -> &'static str {
    match clip {
        Some(Clip::Retreat) => "stepping back",
        Some(Clip::Advance) => "stepping in",
        Some(Clip::Jab | Clip::Cross) => "punching",
        Some(Clip::Stand | Clip::Bounce) => "standing",
        None => "no move",
    }
}

/// A key's name.
fn key_name(made: Move) -> String {
    let held = |on: bool| if on { "held" } else { "let go" };
    match made {
        Move::Jab => "jab".to_string(),
        Move::Cross => "cross".to_string(),
        Move::StepIn => "step in".to_string(),
        Move::StepOut => "step out".to_string(),
        Move::LeanBack(on) => format!("lean back {} (no AI move)", held(on)),
        Move::Duck(on) => format!("duck {} (no AI move)", held(on)),
        Move::Block(on) => format!("block {} (no AI move)", held(on)),
        Move::Shoved(newton_seconds) => format!("shoved {newton_seconds} N s"),
    }
}

/// A joint and the way it turns, in plain words: "rear ankle toes up".
fn joint_way(place: usize, way: usize) -> String {
    format!("{} {}", place_name(place), place_ways(place)[way])
}

/// One fall of a fighter the AI moves.
struct Fall {
    seed: u64,
    body: usize,
    /// Steps played when it was first down.
    step: usize,
    knocked_out: bool,
    kind: &'static str,
    /// The moves it made over the second before, in order, with how long.
    moves: String,
    /// The keys pressed for it over the second before, with how long ago.
    keys: String,
    since_up: f64,
    /// Which way it fell: its chest leaning forward as it was first down;
    /// how far, in degrees; and how high its hips were then, in body
    /// heights (a fighter is down once its chest leans past `FALLEN_LEAN`
    /// or its hips sink to `FALLEN_HIPS`).
    forward: bool,
    lean_deg: f64,
    hips_height: f64,
    crowded: bool,
    /// The band of room it stood in as it last stood (`BANDS`).
    band: usize,
    /// How fast its hips moved forward over the tenth of a second before,
    /// in metres a second (back below 0).
    hips_speed: f64,
    slid_cm: [f64; 2],
    past_grip: [u32; 2],
    /// The joints that stood `FAR_PAST_DEG` or more past their ranges at
    /// some step of the second before, the farthest each, signed as a pose
    /// turns it.
    folds: Vec<(usize, f64)>,
    /// The joints that pulled with all their strength over `OFTEN_FULL` or
    /// more of the last half second, which way, and how much of it.
    full: Vec<(usize, usize, f64)>,
    /// The world's fingerprint `AFTER` steps on, if the fight lasted so.
    digest: Option<u64>,
    /// How long it was down, in seconds, if it stood up again before the
    /// fight ended (getting up by the hand-written moves, `rise.rs`, or by
    /// its AI, `Materials::ai_gets_up`), and how low its hips came while it
    /// was down, in body heights: below `ON_THE_FLOOR` it was on the floor,
    /// above it only leaning past where a fighter counts as down.
    up_after: Option<f64>,
    lowest_hips: f64,
    /// The moments of the second before, for the sums by kind.
    moments: Vec<Moment>,
}

impl Fall {
    fn who(&self) -> &'static str {
        ["left", "right"][self.body.min(1)]
    }

    fn folds_text(&self) -> String {
        let listed: Vec<String> = self
            .folds
            .iter()
            .map(|&(place, deg)| {
                format!(
                    "{} {:.0}",
                    joint_way(place, usize::from(deg > 0.0)),
                    deg.abs()
                )
            })
            .collect();
        listed.join("; ")
    }

    fn full_text(&self) -> String {
        let listed: Vec<String> = self
            .full
            .iter()
            .map(|&(place, way, share)| format!("{} {:.0}%", joint_way(place, way), 100.0 * share))
            .collect();
        listed.join("; ")
    }
}

/// What the fighters did over every step they stood, to set the falls
/// against.
#[derive(Clone, Copy, Default)]
struct Sums {
    steps: u32,
    /// The steps stood in each band of room (`BANDS`).
    in_band: [u32; 3],
    rear_ankle_past: u32,
    past_grip: u32,
    slid_cm: [f64; 2],
    full: [[u32; 2]; HINGES],
}

impl Sums {
    fn add_moment(&mut self, moment: &Moment) {
        self.steps += 1;
        if moment.room.is_finite() {
            self.in_band[band(moment.room)] += 1;
        }
        self.rear_ankle_past += u32::from(moment.past_deg[REAR_ANKLE].abs() >= FAR_PAST_DEG);
        self.past_grip += u32::from(moment.past_grip.iter().any(|&past| past));
        for side in 0..2 {
            self.slid_cm[side] += moment.slid_cm[side];
        }
        for (place, &way) in moment.full.iter().enumerate() {
            if way != 0 {
                self.full[place][usize::from(way > 0)] += 1;
            }
        }
    }

    fn add(&mut self, other: &Sums) {
        self.steps += other.steps;
        for at in 0..3 {
            self.in_band[at] += other.in_band[at];
        }
        self.rear_ankle_past += other.rear_ankle_past;
        self.past_grip += other.past_grip;
        for side in 0..2 {
            self.slid_cm[side] += other.slid_cm[side];
        }
        for place in 0..HINGES {
            for way in 0..2 {
                self.full[place][way] += other.full[place][way];
            }
        }
    }

    fn share(&self, count: u32) -> f64 {
        100.0 * f64::from(count) / f64::from(self.steps.max(1))
    }

    /// The joints that pulled with all their strength on 5% or more of the
    /// steps, the most often first.
    fn strained(&self) -> String {
        let mut listed: Vec<(f64, String)> = (0..HINGES)
            .flat_map(|place| (0..2).map(move |way| (place, way)))
            .map(|(place, way)| (self.share(self.full[place][way]), place, way))
            .filter(|(share, _, _)| *share >= 5.0)
            .map(|(share, place, way)| (share, format!("{} {share:.0}%", joint_way(place, way))))
            .collect();
        listed.sort_by(|a, b| b.0.total_cmp(&a.0));
        if listed.is_empty() {
            return "none on 5% of the steps".to_string();
        }
        listed
            .into_iter()
            .take(5)
            .map(|(_, text)| text)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// One line: the rear ankle past its range, a foot held past a dry
    /// floor's grip, the feet's slide a second, and the joints at full
    /// strength, each as a share of the steps.
    fn line(&self) -> String {
        let seconds = f64::from(self.steps.max(1)) / 60.0;
        format!(
            "rear ankle {FAR_PAST_DEG:.0}+ degrees past its range on {:.0}% of the steps; a foot held past a dry floor's grip on {:.0}%; feet slid {:.1} and {:.1} cm a second (lead, rear); at full strength: {}",
            self.share(self.rear_ankle_past),
            self.share(self.past_grip),
            self.slid_cm[0] / seconds,
            self.slid_cm[1] / seconds,
            self.strained()
        )
    }
}

/// The fight `moves` made as a gesture the app's capture mode plays
/// (`--side --gesture`), as `RP_GESTURE` writes a Classic fight: the moves,
/// each after the steps waited since the last (`made` at the step index it
/// was given on), then waits to `steps`.
fn gesture(moves: &[(usize, usize, Move)], steps: usize) -> String {
    let on = |held: bool| if held { "on" } else { "off" };
    let mut gesture = String::from("hammer:-1.6,0.95");
    let mut at = 0;
    for &(step, body, made) in moves {
        if step > at {
            let _ = write!(gesture, ":wait={}", step - at);
            at = step;
        }
        let who = if body == 0 { "" } else { "2" };
        let _ = match made {
            Move::Jab => write!(gesture, ":jab{who}"),
            Move::Cross => write!(gesture, ":cross{who}"),
            Move::StepIn => write!(gesture, ":step{who}=in"),
            Move::StepOut => write!(gesture, ":step{who}=out"),
            Move::LeanBack(held) => write!(gesture, ":back{who}={}", on(held)),
            Move::Duck(held) => write!(gesture, ":duck{who}={}", on(held)),
            Move::Block(held) => write!(gesture, ":block{who}={}", on(held)),
            Move::Shoved(newton_seconds) => write!(gesture, ":shove{who}={newton_seconds}"),
        };
    }
    let _ = write!(gesture, ":wait={}", steps.saturating_sub(at));
    gesture
}

/// The fall fighter `body` just had, from the second before it.
#[allow(clippy::too_many_arguments)]
fn fall_of(
    world: &World,
    seed: u64,
    body: usize,
    step: usize,
    history: &VecDeque<Moment>,
    keys: &[(usize, usize, Move)],
    since_up: f64,
) -> Fall {
    let dt = world.materials.fixed_dt;
    let moments: Vec<Moment> = history.iter().copied().collect();
    let recent = &moments[moments.len().saturating_sub(RECENT)..];
    let knocked_out = world.knocked_out(body);
    let kind = if knocked_out {
        "knocked out"
    } else if recent.iter().any(|moment| moment.hit) {
        "after a blow"
    } else {
        // The move it made over most of the half second before.
        let mut counts: Vec<(&'static str, usize)> = Vec::new();
        for moment in recent {
            let name = move_name(moment.clip);
            match counts.iter_mut().find(|(seen, _)| *seen == name) {
                Some((_, count)) => *count += 1,
                None => counts.push((name, 1)),
            }
        }
        counts
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map_or("no move", |(name, _)| name)
    };
    // The moves in order, run by run.
    let mut runs: Vec<(&'static str, usize)> = Vec::new();
    for moment in &moments {
        let name = move_name(moment.clip);
        match runs.last_mut() {
            Some((last, count)) if *last == name => *count += 1,
            _ => runs.push((name, 1)),
        }
    }
    let moves = runs
        .iter()
        .map(|(name, count)| format!("{name} {:.2} s", *count as f64 * dt))
        .collect::<Vec<_>>()
        .join(", ");
    let keys = keys
        .iter()
        .filter(|&&(at, who, _)| who == body && at + LOOK_BACK >= step && at < step)
        .map(|&(at, _, made)| format!("{} {:.2} s before", key_name(made), (step - at) as f64 * dt))
        .collect::<Vec<_>>()
        .join(", ");
    let last = moments.last().copied().expect("a moment before the fall");
    let back = moments.len().min(6);
    let earlier = moments[moments.len() - back];
    let hips_speed = (last.hips - earlier.hips) * METRES / (back.max(1) as f64 * dt);
    let mut slid_cm = [0.0; 2];
    let mut past_grip = [0u32; 2];
    let mut farthest = [0.0f64; HINGES];
    let mut full_steps = [[0u32; 2]; HINGES];
    for moment in &moments {
        for side in 0..2 {
            slid_cm[side] += moment.slid_cm[side];
            past_grip[side] += u32::from(moment.past_grip[side]);
        }
        for place in 0..HINGES {
            if moment.past_deg[place].abs() > farthest[place].abs() {
                farthest[place] = moment.past_deg[place];
            }
        }
    }
    for moment in recent {
        for (place, &way) in moment.full.iter().enumerate() {
            if way != 0 {
                full_steps[place][usize::from(way > 0)] += 1;
            }
        }
    }
    let folds = (0..HINGES)
        .filter(|&place| farthest[place].abs() >= FAR_PAST_DEG)
        .map(|place| (place, farthest[place]))
        .collect();
    let mut full: Vec<(usize, usize, f64)> = (0..HINGES)
        .flat_map(|place| (0..2).map(move |way| (place, way)))
        .map(|(place, way)| {
            (
                place,
                way,
                f64::from(full_steps[place][way]) / recent.len().max(1) as f64,
            )
        })
        .filter(|&(_, _, share)| share >= OFTEN_FULL)
        .collect();
    full.sort_by(|a, b| b.2.total_cmp(&a.2));
    let lean = chest_lean(world, body);
    let (rig, frame) = fighter_of(world, body);
    Fall {
        seed,
        body,
        step,
        knocked_out,
        kind,
        moves,
        keys,
        since_up,
        forward: lean > 0.0,
        lean_deg: lean * 180.0 / std::f64::consts::PI,
        hips_height: frame.own(world.bones[rig.pelvis].b).1,
        crowded: world.hips_room(body) < 0.0,
        band: band(last.room.min(f64::MAX)),
        hips_speed,
        slid_cm,
        past_grip,
        folds,
        full,
        digest: None,
        up_after: None,
        lowest_hips: frame.own(world.bones[rig.pelvis].b).1,
        moments,
    }
}

/// What one random fight came to: its falls, what the fighters did on every
/// step they stood and on every step they were getting up (down and not
/// knocked out), and the fight as a gesture.
struct Fight {
    falls: Vec<Fall>,
    standing: Sums,
    getting_up: Sums,
    gesture: String,
    /// With `RP_UNAIDED_STAND`, each time a fighter began standing up out
    /// of its crouch with no hold on its hips: whether it stood, and how
    /// long it took or had taken when it sank back; and what it did
    /// meanwhile.
    unaided: Vec<(bool, f64)>,
    unaided_sums: Sums,
    /// Punches that landed on a head.
    head_hits: u32,
}

/// Whether side-view fighter `body` is standing up out of the crouch or off
/// the knee the hand-written get-up brought it to (`rise::Down::standing_up`).
fn standing_up(world: &World, body: usize) -> bool {
    world.bodies[body]
        .mover
        .as_ref()
        .and_then(|mover| mover.down.as_ref())
        .is_some_and(|down| down.standing_up())
}

/// The settings `RP_SET_LATER` names (`NAME=VALUE`, several separated by
/// commas) and the step `RP_SET_AT` gives them from (60 if not: once the
/// game has handed the fighters to their AIs), for a change that must not
/// touch the second the fighters first stand in their stances, their hips
/// held: `RP_SET_LATER=carry_strength=0` takes the hold on the hips away from
/// the hand-written get-up alone, where `RP_SET` would also let the fighters
/// fall back before their AIs took them.
fn settings_later() -> Option<(usize, Vec<(String, String)>)> {
    let later = std::env::var("RP_SET_LATER").ok()?;
    let at = std::env::var("RP_SET_AT")
        .ok()
        .map_or(60, |at| at.parse().expect("RP_SET_AT is a step"));
    let settings = crate::parse_settings(&[later]).expect("RP_SET_LATER's settings");
    Some((at, settings))
}

/// Random fight `seed`'s key presses over `steps` steps of the world (each
/// with the step index it was given on, as `RandomMoves` gives them), and the
/// gesture that plays them. The read-outs step their worlds by the gesture's
/// own moves (`fight_input`), as the capture mode replays it
/// (`film_falls.ps1`), so that the film is the same fight to the last bit and
/// the world's fingerprint (`inspect::digest`) shows it.
fn fight_play(seed: u64, steps: usize) -> (Vec<(usize, usize, Move)>, String, Gesture) {
    let mut random = RandomMoves::new(seed);
    let mut keys = Vec::new();
    for index in 0..steps {
        for (body, made) in random.next_step().into_iter().enumerate() {
            if let Some(made) = made {
                keys.push((index, body, made));
            }
        }
    }
    let spec = gesture(&keys, steps);
    let play = Gesture::parse(&spec).expect("the fight's gesture");
    (keys, spec, play)
}

/// What gesture `play` gives the world at step `index`: its moves alone and no
/// tool, as the Fight page gives its fighters' world and the capture mode a
/// side-view play. The tool every gesture holds (a hammer off to the side,
/// where the sandbox's body stands) is a body in the world: in fight 40 it
/// touched a fighter stepping back three times in its first 3 s, and the
/// fight went on a step apart from the one played without it.
fn fight_input(play: &Gesture, index: usize) -> InputState {
    InputState {
        moves: play.input(index as i32, crate::world_frame()).moves,
        ..InputState::default()
    }
}

/// Plays random fight `seed` as `print_ai_fight_punches` does, through its
/// gesture (`fight_play`).
fn falls_in(seed: u64) -> Fight {
    let mut world = fighters();
    let later = settings_later();
    let dt = world.materials.fixed_dt;
    let steps = (FIGHT_SECONDS / dt) as usize;
    let (keys, spec, play) = fight_play(seed, steps);
    let mut watch = FeetWatch::default();
    let mut history: [VecDeque<Moment>; 2] = Default::default();
    let mut was_down = [false; 2];
    let mut stood_at = [0.0f64; 2];
    let mut falls: Vec<Fall> = Vec::new();
    let mut sums = Sums::default();
    let mut getting_up = Sums::default();
    // `RP_UNAIDED_STAND=1`: the hold on the hips taken away while a fighter
    // stands up out of its crouch, the last stage of the hand-written get-up
    // (`Mover::stand_up_from`), so that its legs alone must lift it.
    let unaided_stand = std::env::var("RP_UNAIDED_STAND").is_ok();
    let carry = world.materials.carry_strength;
    let mut unaided = Vec::new();
    let mut unaided_sums = Sums::default();
    let mut standing_since: [Option<usize>; 2] = [None; 2];
    let mut head_hits = 0;
    for index in 0..steps {
        if unaided_stand {
            let rising = (0..2).any(|body| standing_up(&world, body));
            world.materials.carry_strength = if rising { 0.0 } else { carry };
        }
        if let Some((at, settings)) = &later {
            if index == *at {
                crate::apply_settings(&mut world.materials, settings)
                    .expect("RP_SET_LATER's settings");
            }
        }
        let input = fight_input(&play, index);
        watch.before_step(&world);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let feet_before = watch.fighters;
        watch.after_step(&world);
        let played = index + 1;
        let clock = played as f64 * dt;
        let mut hit = [false; 2];
        for punch in world.landed_punches() {
            if let Some(slot) = hit.get_mut(punch.on) {
                *slot = true;
            }
            head_hits += u32::from(punch.struck == Struck::Head);
        }
        for body in 0..2 {
            let down = world.fighter_fallen(body);
            if !down {
                let feet = feet_over_step(&feet_before[body], &watch.fighters[body]);
                let now = moment(&world, body, hit[body], feet);
                sums.add_moment(&now);
                history[body].push_back(now);
                while history[body].len() > LOOK_BACK {
                    history[body].pop_front();
                }
            }
            if down && !was_down[body] && !history[body].is_empty() {
                falls.push(fall_of(
                    &world,
                    seed,
                    body,
                    played,
                    &history[body],
                    &keys,
                    clock - stood_at[body],
                ));
            }
            if down && !world.knocked_out(body) {
                getting_up.add_moment(&moment(&world, body, hit[body], ([0.0; 2], [false; 2])));
            }
            if down {
                let (rig, frame) = fighter_of(&world, body);
                let hips = frame.own(world.bones[rig.pelvis].b).1;
                if let Some(fall) = falls
                    .iter_mut()
                    .rev()
                    .find(|fall| fall.body == body && fall.up_after.is_none())
                {
                    fall.lowest_hips = fall.lowest_hips.min(hips);
                }
            }
            if unaided_stand {
                let rising = standing_up(&world, body);
                match (standing_since[body], rising) {
                    (None, true) => standing_since[body] = Some(played),
                    (Some(_), true) => {
                        unaided_sums.add_moment(&moment(
                            &world,
                            body,
                            hit[body],
                            ([0.0; 2], [false; 2]),
                        ));
                    }
                    (Some(from), false) => {
                        // Up: down no more; else it sank back to the floor.
                        unaided.push((!down, (played - from) as f64 * dt));
                        standing_since[body] = None;
                    }
                    (None, false) => {}
                }
            }
            if !down && was_down[body] {
                stood_at[body] = clock;
                history[body].clear();
                if let Some(fall) = falls
                    .iter_mut()
                    .rev()
                    .find(|fall| fall.body == body && fall.up_after.is_none())
                {
                    fall.up_after = Some((played - fall.step) as f64 * dt);
                }
            }
            was_down[body] = down;
        }
        for fall in falls.iter_mut() {
            if fall.step + AFTER == played {
                fall.digest = Some(crate::inspect::digest(&world));
            }
        }
    }
    Fight {
        falls,
        standing: sums,
        getting_up,
        gesture: spec,
        unaided,
        unaided_sums,
        head_hits,
    }
}

/// Prints the world's fingerprint (`inspect::digest`) after each number of
/// steps `RP_DIGEST_STEPS` lists (1, 60, 61, 120 and 300 if not) of random
/// fight `RP_SEED` (1 if not), played as `print_ai_falls` plays it, to set
/// against the capture mode's replay of its gesture (`--frames N` prints
/// `world digest ... after N steps`) and find the step where they part.
#[test]
#[ignore = "prints a random AI fight's fingerprints; run with --ignored --nocapture"]
fn print_ai_fight_digests() {
    let seed: u64 = std::env::var("RP_SEED").map_or(1, |seed| seed.parse().expect("a seed"));
    let mut wanted: Vec<usize> =
        std::env::var("RP_DIGEST_STEPS").map_or(vec![1, 60, 61, 120, 300], |steps| {
            steps
                .split(',')
                .map(|step| step.trim().parse().expect("a step"))
                .collect()
        });
    wanted.sort_unstable();
    let mut world = fighters();
    let later = settings_later();
    let dt = world.materials.fixed_dt;
    let last = wanted.last().copied().unwrap_or(0);
    let (_, _, play) = fight_play(seed, (FIGHT_SECONDS / dt) as usize);
    for index in 0..last {
        if let Some((at, settings)) = &later {
            if index == *at {
                crate::apply_settings(&mut world.materials, settings)
                    .expect("RP_SET_LATER's settings");
            }
        }
        let input = fight_input(&play, index);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let played = index + 1;
        if wanted.contains(&played) {
            println!(
                "seed {seed}: world digest {:016x} after {played} steps",
                crate::inspect::digest(&world)
            );
        }
    }
}

/// Prints every fall of the fighters the AI moves in the random fights
/// `RP_SEEDS` names (1 to 40 if not; `RP_AIS` for a run's AIs), played on
/// all cores, and the falls summed up by kind; with `RP_FALLS=FOLDER` writes
/// `falls.csv` and `gestures.txt` there for `tools/motion/film_falls.ps1`.
#[test]
#[ignore = "prints every fall of the AI fighters in random fights; run with --ignored --nocapture"]
fn print_ai_falls() {
    let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
        seeds
            .split(',')
            .map(|seed| seed.trim().parse().expect("a seed"))
            .collect()
    });
    let played = Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let fight = falls_in(seed);
                played
                    .lock()
                    .expect("the fights played")
                    .push((seed, fight));
            });
        }
    });
    let mut played = played.into_inner().expect("the fights played");
    played.sort_by_key(|(seed, _)| *seed);
    let mut standing = Sums::default();
    let mut getting_up = Sums::default();
    let mut unaided: Vec<(bool, f64)> = Vec::new();
    let mut unaided_sums = Sums::default();
    let mut head_hits = 0;
    let mut falls: Vec<Fall> = Vec::new();
    let mut gestures = Vec::new();
    for (seed, fight) in played {
        standing.add(&fight.standing);
        getting_up.add(&fight.getting_up);
        unaided.extend(fight.unaided);
        unaided_sums.add(&fight.unaided_sums);
        head_hits += fight.head_hits;
        if !fight.falls.is_empty() {
            gestures.push(format!("seed {seed}: {}", fight.gesture));
        }
        falls.extend(fight.falls);
    }
    let minutes = seeds.len() as f64 * FIGHT_SECONDS / 60.0 * 2.0;
    for fall in &falls {
        println!(
            "seed {}, {} fighter, {:.2} s (step {}): {}, fell {} (chest {:+.0} degrees, hips {:.2} high){}, hips {:+.2} m/s, {:.1} s since it stood up",
            fall.seed,
            fall.who(),
            fall.step as f64 / 60.0,
            fall.step,
            fall.kind,
            if fall.forward { "forward" } else { "back" },
            fall.lean_deg,
            fall.hips_height,
            if fall.crowded { ", crowded" } else { "" },
            fall.hips_speed,
            fall.since_up
        );
        println!("  moves: {}", fall.moves);
        println!(
            "  keys: {}",
            if fall.keys.is_empty() {
                "none in the second before"
            } else {
                &fall.keys
            }
        );
        println!(
            "  feet: lead slid {:.1} cm, rear {:.1} cm standing; held past a dry floor's grip on {} and {} steps",
            fall.slid_cm[0], fall.slid_cm[1], fall.past_grip[0], fall.past_grip[1]
        );
        if !fall.folds.is_empty() {
            println!(
                "  past their ranges ({FAR_PAST_DEG:.0}+ degrees): {}",
                fall.folds_text()
            );
        }
        if !fall.full.is_empty() {
            println!(
                "  at full strength ({:.0}%+ of the last half second): {}",
                100.0 * OFTEN_FULL,
                fall.full_text()
            );
        }
    }
    let own: Vec<&Fall> = falls.iter().filter(|fall| !fall.knocked_out).collect();
    println!();
    println!(
        "{} falls with no knockout in {} fights ({:.1} a fighter-minute), {} knocked out",
        own.len(),
        seeds.len(),
        own.len() as f64 / minutes.max(1e-9),
        falls.len() - own.len()
    );
    let mut kinds: Vec<&'static str> = Vec::new();
    for fall in &own {
        if !kinds.contains(&fall.kind) {
            kinds.push(fall.kind);
        }
    }
    kinds.sort_by_key(|kind| {
        std::cmp::Reverse(own.iter().filter(|fall| fall.kind == *kind).count())
    });
    for kind in kinds {
        let of_kind: Vec<&&Fall> = own.iter().filter(|fall| fall.kind == kind).collect();
        let back = of_kind.iter().filter(|fall| !fall.forward).count();
        let crowded = of_kind.iter().filter(|fall| fall.crowded).count();
        let mut before = Sums::default();
        for fall in &of_kind {
            for moment in &fall.moments {
                before.add_moment(moment);
            }
        }
        println!(
            "  {kind}: {} ({} fell back, {} forward; {} crowded)",
            of_kind.len(),
            back,
            of_kind.len() - back,
            crowded
        );
        println!("    the second before: {}", before.line());
    }
    println!("  every step the fighters stood: {}", standing.line());
    let by_band: Vec<String> = (0..3)
        .map(|at| {
            let minutes = f64::from(standing.in_band[at]) / 3600.0;
            let count = own.iter().filter(|fall| fall.band == at).count();
            format!(
                "{} {count} falls in {minutes:.1} fighter-minutes ({:.1} a minute)",
                BAND_NAMES[at],
                count as f64 / minutes.max(1e-9)
            )
        })
        .collect();
    println!(
        "  by how far apart they stood (room beyond where two fighters stand: within reach up to {}, near up to {} body heights, far beyond): {}",
        BANDS[0],
        BANDS[1],
        by_band.join("; ")
    );
    // Getting up again, by the hand-written moves (`rise.rs`) or the AI.
    let mut times: Vec<f64> = own.iter().filter_map(|fall| fall.up_after).collect();
    times.sort_by(f64::total_cmp);
    let still_down = own.iter().filter(|fall| fall.up_after.is_none()).count();
    if times.is_empty() {
        println!("getting up: none of the {} stood up again", own.len());
    } else {
        println!(
            "getting up: {} of the {} falls with no knockout stood up again before their fight ended, down {:.1} s at the middle (fastest {:.1}, slowest {:.1}); {still_down} still down as their fight ended",
            times.len(),
            own.len(),
            times[times.len() / 2],
            times[0],
            times[times.len() - 1]
        );
    }
    // Off the floor itself, given time to: the falls whose hips came down
    // to the floor with 10 s or more of their fight left.
    let fight_steps = (FIGHT_SECONDS * 60.0) as usize;
    let floor: Vec<&&Fall> = own
        .iter()
        .filter(|fall| fall.lowest_hips < ON_THE_FLOOR && fall.step + 600 <= fight_steps)
        .collect();
    let mut floor_times: Vec<f64> = floor.iter().filter_map(|fall| fall.up_after).collect();
    floor_times.sort_by(f64::total_cmp);
    println!(
        "  off the floor (hips down below {ON_THE_FLOOR} body heights, 10 s or more of the fight left): {} of {} stood up again{}; {} of the falls only leaned past where a fighter counts as down, its hips never on the floor",
        floor_times.len(),
        floor.len(),
        if floor_times.is_empty() {
            String::new()
        } else {
            format!(
                ", down {:.1} s at the middle (fastest {:.1}, slowest {:.1})",
                floor_times[floor_times.len() / 2],
                floor_times[0],
                floor_times[floor_times.len() - 1]
            )
        },
        own.iter().filter(|fall| fall.lowest_hips >= ON_THE_FLOOR).count()
    );
    // The same falls by which way the fighter fell: getting up from the
    // back is a different task from getting up from the front.
    let by_way: Vec<String> = [(false, "on its back"), (true, "on its front")]
        .iter()
        .map(|&(forward, way)| {
            let these: Vec<&&&Fall> = floor
                .iter()
                .filter(|fall| fall.forward == forward)
                .collect();
            let up = these.iter().filter(|fall| fall.up_after.is_some()).count();
            let soon = these
                .iter()
                .filter(|fall| fall.up_after.is_some_and(|seconds| seconds <= 3.0))
                .count();
            format!(
                "{way} {up} of {} stood up again ({:.0}%), {soon} within 3 s ({:.0}%)",
                these.len(),
                100.0 * up as f64 / these.len().max(1) as f64,
                100.0 * soon as f64 / these.len().max(1) as f64
            )
        })
        .collect();
    println!("  of those, by the way it fell: {}", by_way.join("; "));
    // How early the fighters first fell, and how soon after standing up
    // again they fell again: a get-up that ends in a stance the fighter
    // cannot hold is no getting up.
    let mut first: Vec<f64> = Vec::new();
    let mut again = [0usize; 3];
    for &seed in &seeds {
        for body in 0..2 {
            let mut its: Vec<&&Fall> = own
                .iter()
                .filter(|fall| fall.seed == seed && fall.body == body)
                .collect();
            its.sort_by_key(|fall| fall.step);
            if let Some(fall) = its.first() {
                first.push(fall.step as f64 / 60.0);
            }
            for pair in its.windows(2) {
                let stood_at = pair[0].step as f64 / 60.0 + pair[0].up_after.unwrap_or(0.0);
                let after = pair[1].step as f64 / 60.0 - stood_at;
                again[usize::from(after >= 1.0) + usize::from(after >= 3.0)] += 1;
            }
        }
    }
    first.sort_by(f64::total_cmp);
    println!(
        "  fighters that fell with no knockout: {} of {}, the first fall {} into the fight at the middle; falls again after standing up: {} within 1 s, {} within 1 to 3 s, {} later",
        first.len(),
        seeds.len() * 2,
        first
            .get(first.len() / 2)
            .map_or_else(|| "-".to_string(), |seconds| format!("{seconds:.1} s")),
        again[0],
        again[1],
        again[2]
    );
    println!(
        "  at full strength while getting up: {} (over {:.1} fighter-minutes down)",
        getting_up.strained(),
        f64::from(getting_up.steps) / 3600.0
    );
    // How much of the fight they spent down, and whether they still fought.
    println!(
        "down, not knocked out, {:.1} of the {:.1} fighter-minutes ({:.0}%); punches landed on a head {} ({:.1} a fighter-minute up)",
        f64::from(getting_up.steps) / 3600.0,
        minutes,
        100.0 * f64::from(getting_up.steps) / 3600.0 / minutes.max(1e-9),
        head_hits,
        f64::from(head_hits) / (f64::from(standing.steps) / 3600.0).max(1e-9)
    );
    if std::env::var("RP_UNAIDED_STAND").is_ok() {
        let mut stood: Vec<f64> = unaided
            .iter()
            .filter(|(up, _)| *up)
            .map(|(_, seconds)| *seconds)
            .collect();
        stood.sort_by(f64::total_cmp);
        println!(
            "standing up out of the crouch with no hold on the hips: {} tries, {} stood up{}, {} sank back to the floor; at full strength meanwhile: {}",
            unaided.len(),
            stood.len(),
            if stood.is_empty() {
                String::new()
            } else {
                format!(" ({:.2} s at the middle)", stood[stood.len() / 2])
            },
            unaided.len() - stood.len(),
            unaided_sums.strained()
        );
    }
    if let Ok(folder) = std::env::var("RP_FALLS") {
        let folder = std::path::Path::new(&folder);
        std::fs::create_dir_all(folder).expect("RP_FALLS names a folder to write");
        let mut csv = String::from(
            "seed,fighter,step,seconds,knocked_out,kind,fell,lean_deg,hips_height,crowded,hips_speed,since_up,up_after,lead_slid_cm,rear_slid_cm,lead_past_grip,rear_past_grip,folds,full_strength,moves,keys,digest_step,digest\n",
        );
        for fall in &falls {
            let _ = writeln!(
                csv,
                "{},{},{},{:.2},{},{},{},{:.0},{:.3},{},{:.2},{:.2},{},{:.1},{:.1},{},{},\"{}\",\"{}\",\"{}\",\"{}\",{},{}",
                fall.seed,
                fall.who(),
                fall.step,
                fall.step as f64 / 60.0,
                fall.knocked_out,
                fall.kind,
                if fall.forward { "forward" } else { "back" },
                fall.lean_deg,
                fall.hips_height,
                fall.crowded,
                fall.hips_speed,
                fall.since_up,
                fall.up_after.map_or(String::new(), |seconds| format!("{seconds:.2}")),
                fall.slid_cm[0],
                fall.slid_cm[1],
                fall.past_grip[0],
                fall.past_grip[1],
                fall.folds_text(),
                fall.full_text(),
                fall.moves,
                fall.keys,
                fall.step + AFTER,
                fall.digest.map_or(String::new(), |digest| format!("{digest:016x}"))
            );
        }
        std::fs::write(folder.join("falls.csv"), csv).expect("falls.csv written");
        std::fs::write(folder.join("gestures.txt"), gestures.join("\n") + "\n")
            .expect("gestures.txt written");
        println!("wrote falls.csv and gestures.txt to {}", folder.display());
    }
}
