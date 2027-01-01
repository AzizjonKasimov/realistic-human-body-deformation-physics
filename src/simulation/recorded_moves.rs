//! The fighters' moves as a person made them, for the checks to set the
//! movement AI beside: how much it shakes, how straight it punches, how fast
//! it steps. Each move has a recording (`src/recorded`), laid on a fighter's
//! stance within its joints' ranges and read as a fighter is read
//! (`Clip::readings`). Only the checks read them: the AI practises, is paid
//! and plays without them (the user's rules, 2026-12-04 and 2026-12-06).

use super::one_ai::{FIST_SET_OFF, MOVES, STEP_IN_SPEED, STEP_OUT_SPEED};
use super::reading::Reading;
use super::training::{hinge_name, place_name, place_ways, Clip, ACTION_SIZE, METRES, POSE_JOINTS};
use super::wrap_angle;
use crate::profile::{self, Hinge, Joints, Side, Stance};
use crate::recorded::Recording;

impl Clip {
    /// The move's recording, read once and shared by every fighter.
    pub(crate) fn recording(self) -> &'static Recording {
        static RECORDINGS: std::sync::OnceLock<[Recording; MOVES.len()]> =
            std::sync::OnceLock::new();
        &RECORDINGS.get_or_init(|| {
            [
                Recording::parse(include_str!("../recorded/stand.csv")),
                Recording::parse(include_str!("../recorded/advance.csv")),
                Recording::parse(include_str!("../recorded/retreat.csv")),
                Recording::parse(include_str!("../recorded/jab.csv")),
                Recording::parse(include_str!("../recorded/cross.csv")),
            ]
        })[self.index()]
    }

    /// The part of the take in which the person keeps doing the move, in
    /// seconds: each take begins with them standing still in the stance and
    /// ends with them stopping (read from the takes: hips height and speed,
    /// trunk lean, knees, feet apart, the guard). Stepping forward and back
    /// were cut and played 1.5 times as fast on 2026-12-05
    /// (`tools/motion/edit_timing.py`, the user's direction: leave out where
    /// the person stops and stands up, and step as fast as trained boxers): the
    /// advance stops at 3.2 s, and so does the retreat.
    pub(crate) fn held(self) -> (f64, f64) {
        match self {
            Clip::Advance => (0.5, 3.167),
            Clip::Retreat => (0.267, 2.533),
            // The stance held: every moment alike.
            Clip::Stand => (0.5, 3.5),
            // A punch, guard to guard: the whole take.
            Clip::Jab | Clip::Cross => (0.0, self.recording().duration()),
            Clip::Kick | Clip::Block => unreachable!("no recording shows a kick or a block"),
        }
    }

    /// The recording laid on `stance` within the fighter's joints' ranges
    /// (`laid_within_ranges`) and read as a fighter built in it is read
    /// (`read_pose`) at each thirtieth of a second from its start, worked
    /// out once: what the checks set an AI's shake, its punches and its steps
    /// beside.
    pub(crate) fn readings(self, stance: Stance) -> &'static [Reading] {
        static READINGS: [std::sync::OnceLock<[Vec<Reading>; MOVES.len()]>; 2] =
            [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
        &READINGS[stance.index()].get_or_init(|| {
            MOVES.map(|clip| {
                let recording = clip.recording();
                moments_between(0.0, recording.duration())
                    .into_iter()
                    .map(|seconds| {
                        read_pose(&laid_within_ranges(recording, seconds, stance), stance)
                    })
                    .collect()
            })
        })[self.index()]
    }
}

/// `recording`'s pose at `seconds` laid on `stance` (`Recording::pose_at`)
/// and brought within every joint's range (`fighter::hinge_range`): the
/// part of the pose that sets a joint past its range moved just far enough.
/// A recording laid on the boxer's stance asked the rear hip to swing the
/// thigh back past its range on 21% of stepping forward, by up to 12 degrees,
/// the rear ankle down by up to 13 in the jab, and the head back by up to 14
/// in the cross (`print_recording_ranges`): poses the fighter cannot make,
/// partly from flattening a turned-out rear leg into a side view, where the
/// recorded person's rear knee even bent backward, up to 17 degrees in the
/// jab. The parts moved: the lower back's, the chest's, the neck's and the
/// head's leans for their joints, each turning what it carries with it, and a
/// foot's pitch for the ankle, each turned the least either way that does; a
/// fist toward the stance's guard for the shoulder, elbow and wrist; and a
/// foot's ball toward where the stance stands it from the hips for the hip
/// and the knee.
pub(crate) fn laid_within_ranges(
    recording: &Recording,
    seconds: f64,
    stance: Stance,
) -> profile::Pose {
    let stood = stance.pose();
    within_ranges(recording.pose_at(seconds, &stood), &stood)
}

/// `pose` with every joint brought within its range, as
/// `laid_within_ranges` says, toward `stood`.
fn within_ranges(pose: profile::Pose, stood: &profile::Pose) -> profile::Pose {
    use profile::Pose;
    let straight = Joints::of(&profile::upright()).directions();
    let past = |pose: &Pose, hinge: Hinge| {
        let turn = wrap_angle(Joints::of(pose).directions().turn(hinge) - straight.turn(hinge));
        let (low, high) = super::fighter::hinge_range(hinge);
        (low - turn).max(turn - high).max(0.0)
    };
    let guard = |side: usize| {
        let held = Joints::of(stood).shoulder[side];
        (stood.fists[side].0 - held.0, stood.fists[side].1 - held.1)
    };
    // `pose` with the part that turns `hinge` turned `by` radians, for a
    // joint a single angle turns: a trunk's or neck's lean, which carries
    // what lies beyond it, and a foot's pitch.
    let turned = |pose: &Pose, hinge: Hinge, by: f64| {
        let mut out = *pose;
        let field = match hinge {
            Hinge::Back => 0,
            Hinge::Mid => 1,
            Hinge::Neck => 2,
            Hinge::Head => 3,
            Hinge::Ankle(side) => {
                out.feet[side.index()].pitch += by;
                return out;
            }
            _ => return out,
        };
        for (at, value) in [
            &mut out.lumbar,
            &mut out.thorax,
            &mut out.neck,
            &mut out.head,
        ]
        .into_iter()
        .enumerate()
        {
            if at >= field {
                *value += by;
            }
        }
        out
    };
    // `pose` with `hinge`'s part moved `share` of the way to where the
    // stance holds it, for a joint its fist or its foot's place turns.
    let moved = |pose: &Pose, hinge: Hinge, share: f64| {
        let mut out = *pose;
        match hinge {
            Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head | Hinge::Ankle(_) => {}
            Hinge::Shoulder(side) | Hinge::Elbow(side) | Hinge::Wrist(side) => {
                let s = side.index();
                let shoulder = Joints::of(pose).shoulder[s];
                let (along, up) = guard(s);
                let wanted = (shoulder.0 + along, shoulder.1 + up);
                out.fists[s] = (
                    pose.fists[s].0 + share * (wanted.0 - pose.fists[s].0),
                    pose.fists[s].1 + share * (wanted.1 - pose.fists[s].1),
                );
            }
            Hinge::Hip(side) | Hinge::Knee(side) => {
                let s = side.index();
                let ball = stood.feet[s].ball;
                let wanted = (
                    pose.hips.0 + ball.0 - stood.hips.0,
                    pose.hips.1 + ball.1 - stood.hips.1,
                );
                let now = pose.feet[s].ball;
                out.feet[s].ball = (
                    now.0 + share * (wanted.0 - now.0),
                    now.1 + share * (wanted.1 - now.1),
                );
            }
        }
        out
    };
    let mut pose = pose;
    // A joint brought in may push one before it out again (a foot moved in
    // for the hip turns the ankle): three passes.
    for _ in 0..3 {
        for &hinge in &Hinge::ALL {
            if past(&pose, hinge) <= 0.0 {
                continue;
            }
            if matches!(
                hinge,
                Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head | Hinge::Ankle(_)
            ) {
                // Turned the least either way that brings it within its
                // range: outward a half degree at a time, then finer.
                let step = 0.5f64.to_radians();
                let found = (1..=180).find_map(|k| {
                    [1.0, -1.0].into_iter().find_map(|way| {
                        let by = way * step * f64::from(k);
                        (past(&turned(&pose, hinge, by), hinge) <= 0.0).then_some(by)
                    })
                });
                if let Some(by) = found {
                    let (mut within, mut beyond) = (by, by - by.signum() * step);
                    for _ in 0..16 {
                        let middle = 0.5 * (within + beyond);
                        if past(&turned(&pose, hinge, middle), hinge) > 0.0 {
                            beyond = middle;
                        } else {
                            within = middle;
                        }
                    }
                    pose = turned(&pose, hinge, within);
                }
                continue;
            }
            if past(&moved(&pose, hinge, 1.0), hinge) > 0.0 {
                pose = moved(&pose, hinge, 1.0);
                continue;
            }
            let (mut within, mut beyond) = (1.0, 0.0);
            for _ in 0..24 {
                let share = 0.5 * (within + beyond);
                if past(&moved(&pose, hinge, share), hinge) > 0.0 {
                    beyond = share;
                } else {
                    within = share;
                }
            }
            pose = moved(&pose, hinge, within);
        }
    }
    pose
}

/// Each thirtieth of a second from `from` to `to`, in seconds.
pub(crate) fn moments_between(from: f64, to: f64) -> Vec<f64> {
    let first = libm::ceil(from * 30.0 - 1e-9).max(0.0) as u32;
    (first..)
        .map(|frame| f64::from(frame) / 30.0)
        .take_while(|&seconds| seconds <= to + 1e-9)
        .collect()
}

/// Which thirtieth of a second `seconds` is (`Clip::readings`).
pub(crate) fn frame_of(seconds: f64) -> usize {
    libm::round(seconds * 30.0).max(0.0) as usize
}

/// A pose read as a fighter built in `stance` is read: each joint's turn
/// from the stance, as `World::aim_joints` asks it, and where its hips,
/// fists, and feet are.
pub(crate) fn read_pose(pose: &profile::Pose, stance: Stance) -> Reading {
    let joints = Joints::of(pose);
    let asked = joints.directions();
    let stood = Joints::of(&stance.pose()).directions();
    let mut turns = [0.0; ACTION_SIZE];
    for (place, &hinge) in Hinge::ALL.iter().enumerate() {
        turns[place] = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
    }
    Reading {
        turns,
        hips: joints.hips,
        fists: joints.knuckles,
        feet: joints.ball,
    }
}

/// When the fist of punch `clip`'s recording, laid on `stance`, has moved
/// `FIST_SET_OFF` forward of where it stood at the take's start, from the
/// hips, in seconds into the take, at a thirtieth of a second; 0 for a move
/// that is no punch.
pub(crate) fn punch_sets_off(clip: Clip, stance: Stance) -> f64 {
    if !clip.is_strike() {
        return 0.0;
    }
    let side = usize::from(clip == Clip::Cross);
    let readings = clip.readings(stance);
    let reach = |reading: &Reading| reading.fists[side].0 - reading.hips.0;
    let guard = readings.first().map_or(0.0, reach);
    readings
        .iter()
        .position(|reading| reach(reading) - guard > FIST_SET_OFF)
        .map_or(0.0, |frame| frame as f64 / 30.0)
}

/// How fast the hips go along the floor over move `clip`'s held part as
/// recorded, in metres a second, forward positive (`Clip::held`).
pub(crate) fn recorded_speed(clip: Clip) -> f64 {
    // The hips move alike laid on either stance.
    let readings = clip.readings(Stance::Square);
    let (from, to) = clip.held();
    let first = frame_of(from).min(readings.len() - 1);
    let last = frame_of(to).min(readings.len() - 1);
    if last <= first {
        return 0.0;
    }
    (readings[last].hips.0 - readings[first].hips.0) * METRES / ((last - first) as f64 / 30.0)
}

/// How far from the fighter's guard a move may hold its back, neck, or
/// head over half of it, in radians
/// (`no_move_holds_the_spine_far_from_the_guard`): the moves hold them
/// within 0.05.
const MOST_HELD_LEAN: f64 = 0.15;

/// A move leans the trunk and the neck as the person's leaned since its
/// first frame (`Recording::pose_at`), so that frame must stand for the
/// person's guard: over half of each move the back, the neck, and the
/// head stay near the fighter's guard. The stepping-back take's first
/// 0.04 s held a neck marker that jumped 8 cm in a frame, and from there
/// the whole move asked the fighter's neck 0.28 rad back. (The limbs move
/// by where the feet and fists go, and the moves hold the knees and the
/// shoulders up to 0.34 rad from the guard over half of them.) A punch,
/// cut since 2026-12-05 to begin where the punch begins, is mostly the
/// punch, and the recorded cross tilts the head back about 0.25 rad
/// through most of it: a punch is held to it at its first and last
/// moments instead, which stand in the guard.
#[test]
fn no_move_holds_the_spine_far_from_the_guard() {
    for clip in MOVES {
        let recording = clip.recording();
        let stance = profile::square_stance();
        let poses: Vec<Reading> = (0..)
            .map(|frame| f64::from(frame) / 30.0)
            .take_while(|&seconds| seconds <= recording.duration())
            .map(|seconds| read_pose(&recording.pose_at(seconds, &stance), Stance::Square))
            .collect();
        for (place, hinge) in Hinge::ALL.iter().enumerate() {
            if !matches!(hinge, Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head) {
                continue;
            }
            if clip.is_strike() {
                for (moment, pose) in [("first", &poses[0]), ("last", &poses[poses.len() - 1])] {
                    let turn = pose.turns[place];
                    assert!(
                        turn.abs() < MOST_HELD_LEAN,
                        "{clip:?}: the {} is turned {turn:+.3} rad from the guard at its {moment} moment",
                        hinge_name(*hinge)
                    );
                }
                continue;
            }
            let mut turns: Vec<f64> = poses.iter().map(|pose| pose.turns[place]).collect();
            turns.sort_by(f64::total_cmp);
            let middle = turns[turns.len() / 2];
            assert!(
                middle.abs() < MOST_HELD_LEAN,
                "{clip:?}: the {} is turned {middle:+.3} rad from the guard over half the move",
                hinge_name(*hinge)
            );
        }
    }
}

/// Prints, for each move, how often its recording
/// asks a joint for more than the fighter's joint turns
/// (`fighter::hinge_range`), over its held part, and by how much at the
/// most: where the body's ranges, not the AI, stop the fighter from
/// doing what the recorded person did (`cargo test --release --lib
/// print_recording_ranges -- --ignored --nocapture`).
#[test]
#[ignore = "prints where the recordings ask more than the joints turn; run with --ignored --nocapture"]
fn print_recording_ranges() {
    for stance in stances_to_print() {
        println!("Laid on the {stance:?} stance:");
        print_recording_ranges_on(stance);
    }
}

/// The stances a print names in `RP_STANCE` (`square`, `boxer`), both
/// if it names none.
fn stances_to_print() -> Vec<Stance> {
    match std::env::var("RP_STANCE").ok().as_deref() {
        Some("square") => vec![Stance::Square],
        Some("boxer") => vec![Stance::Boxer],
        _ => Stance::ALL.to_vec(),
    }
}

fn print_recording_ranges_on(stance: Stance) {
    let straight = Joints::of(&profile::upright()).directions();
    let laid_on = stance.pose();
    for clip in MOVES {
        let (from, to) = clip.held();
        let recording = clip.recording();
        let mut past = [[0u32; 2]; POSE_JOINTS];
        let mut most = [[0.0f64; 2]; POSE_JOINTS];
        // The same of the poses brought within the ranges, as the checks
        // read them (`laid_within_ranges`).
        let mut fitted_past = 0u32;
        let mut fitted_most = 0.0f64;
        let mut moments = 0u32;
        let mut seconds = from;
        while seconds <= to {
            let asked = Joints::of(&recording.pose_at(seconds, &laid_on)).directions();
            let fitted = Joints::of(&laid_within_ranges(recording, seconds, stance)).directions();
            for (place, &hinge) in Hinge::ALL.iter().enumerate() {
                let turn = wrap_angle(asked.turn(hinge) - straight.turn(hinge));
                let (low, high) = super::fighter::hinge_range(hinge);
                for (way, over) in [low - turn, turn - high].into_iter().enumerate() {
                    if over > 0.0 {
                        past[place][way] += 1;
                        most[place][way] = most[place][way].max(over);
                    }
                }
                let turn = wrap_angle(fitted.turn(hinge) - straight.turn(hinge));
                let over = (low - turn).max(turn - high);
                if over > 1e-6 {
                    fitted_past += 1;
                    fitted_most = fitted_most.max(over);
                }
            }
            moments += 1;
            seconds += 1.0 / 30.0;
        }
        println!("{}, its held part {from:.2}-{to:.2} s:", clip.name());
        let mut any = false;
        for place in 0..POSE_JOINTS {
            for way in 0..2 {
                if past[place][way] == 0 {
                    continue;
                }
                any = true;
                println!(
                    "  {} asked {} past its range on {:.0}% of the moments, by up to {:.0} deg",
                    place_name(place),
                    place_ways(place)[way],
                    100.0 * f64::from(past[place][way]) / f64::from(moments),
                    most[place][way].to_degrees()
                );
            }
        }
        if !any {
            println!("  every joint asked within its range");
        }
        if fitted_past == 0 {
            println!("  as the checks read it, every joint within its range");
        } else {
            println!(
                "  as the checks read it, still past a range {fitted_past} times, by up to {:.1} deg",
                fitted_most.to_degrees()
            );
        }
        // The ankles, which are asked the most: how far up the stance
        // already turns each, how far the move's poses turn it, and how
        // far the recorded person's own ankle was turned, by the angle
        // between their shin and the line from heel to ball (a right
        // angle with the foot flat under an upright shin, give or take
        // how the markers sit on the foot).
        let stood = Joints::of(&laid_on).directions();
        for side in Side::BOTH {
            let s = side.index();
            let hinge = Hinge::Ankle(side);
            let stance_turn = wrap_angle(stood.turn(hinge) - straight.turn(hinge));
            let (mut least, mut most_up) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut person_least, mut person_most) = (f64::INFINITY, f64::NEG_INFINITY);
            let mut seconds = from;
            while seconds <= to {
                let asked = Joints::of(&recording.pose_at(seconds, &laid_on)).directions();
                let turn = wrap_angle(asked.turn(hinge) - straight.turn(hinge));
                least = least.min(turn);
                most_up = most_up.max(turn);
                let frame = recording.frame_at(seconds);
                let shin = (
                    frame.knee[s].0 - frame.ankle[s].0,
                    frame.knee[s].1 - frame.ankle[s].1,
                );
                let foot = (
                    frame.ball[s].0 - frame.heel[s].0,
                    frame.ball[s].1 - frame.heel[s].1,
                );
                let between = libm::acos(
                    (shin.0 * foot.0 + shin.1 * foot.1)
                        / (libm::hypot(shin.0, shin.1) * libm::hypot(foot.0, foot.1)).max(1e-9),
                );
                let up = std::f64::consts::FRAC_PI_2 - between;
                person_least = person_least.min(up);
                person_most = person_most.max(up);
                seconds += 1.0 / 30.0;
            }
            println!(
                "  {}: the stance turns it {:+.0} deg up; the move's poses {:+.0} to {:+.0}; \
                 the recorded person's own {:+.0} to {:+.0} (the fighter's turns up {:.0} at the most)",
                hinge_name(hinge),
                stance_turn.to_degrees(),
                least.to_degrees(),
                most_up.to_degrees(),
                person_least.to_degrees(),
                person_most.to_degrees(),
                super::fighter::hinge_range(hinge).1.to_degrees(),
            );
        }
    }
}

/// The speeds a step is paid for going at are the recorded person's.
#[test]
fn the_steps_speeds_are_the_recordings() {
    assert_eq!(
        (STEP_IN_SPEED, STEP_OUT_SPEED),
        (recorded_speed(Clip::Advance), recorded_speed(Clip::Retreat))
    );
}

/// The recorded punches begin where the punch begins: the fist sets off
/// within a quarter of a second of the recording's start, after the
/// legs and hips have begun it, not after the recorded boxer has stood
/// in his guard.
#[test]
fn each_recorded_punch_begins_where_the_punch_begins() {
    for stance in Stance::ALL {
        for clip in [Clip::Jab, Clip::Cross] {
            let set_off = punch_sets_off(clip, stance);
            assert!(
                (0.05..0.25).contains(&set_off),
                "{clip:?} sets off at {set_off:.2} s"
            );
        }
    }
    assert_eq!(punch_sets_off(Clip::Stand, Stance::Square), 0.0);
}

/// Every move has a recording the checks can set an AI beside: read as a
/// fighter is read on either stance (`Clip::readings`), most of a second
/// long, every number finite. Stepping forward goes forward, back goes
/// back.
#[test]
fn every_move_has_a_recording_that_reads_as_a_fighter() {
    for clip in MOVES {
        for stance in Stance::ALL {
            let readings = clip.readings(stance);
            assert!(readings.len() > 21, "{clip:?} on the {stance:?} stance");
            let places = |reading: &Reading| {
                let [lead, rear] = reading.fists;
                let [front, back] = reading.feet;
                [reading.hips, lead, rear, front, back]
            };
            assert!(
                readings.iter().all(|reading| {
                    reading.turns.iter().all(|turn| turn.is_finite())
                        && places(reading)
                            .iter()
                            .all(|place| place.0.is_finite() && place.1.is_finite())
                }),
                "{clip:?} on the {stance:?} stance"
            );
        }
    }
    assert!(recorded_speed(Clip::Advance) > 0.1);
    assert!(recorded_speed(Clip::Retreat) < -0.1);
}
