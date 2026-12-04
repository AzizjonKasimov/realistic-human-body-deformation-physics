//! Moves recorded from real people, as poses for a fighter's muscles to
//! follow.
//!
//! A recording is a person's joints seen from the side over time: the tracks
//! `tools/motion/clean.py` writes from a video or a motion capture, in body
//! heights, the person facing +x, each limb named lead or rear. A fighter
//! cannot take the recorded joints as they are, since the person's body and
//! stance are not the fighter's; `Recording::pose_at` lays the recording's
//! changes since its first frame over a pose the fighter already holds: the
//! hips moved as the person's moved, the trunk and the neck leaned as theirs
//! leaned, the shoulders slid across the chest as theirs turned, each fist
//! moved from the fighter's own guard as theirs moved from theirs (the arm's
//! length scaled to the fighter's), and each foot moved and rose as theirs
//! did. So a fighter in its guard goes into the move from where it stands,
//! in the order and at the speed the person moved.

#![cfg_attr(not(test), allow(dead_code))]

use crate::profile::{Joints, Place, Pose, FOREARM, HAND, UPPER_ARM};

/// How a change in the trunk's lean is shared among its bones: the pelvis,
/// the lower back, and the chest, as a person's spine bends most up high.
const TRUNK_SHARES: [f64; 3] = [0.2, 0.3, 0.5];
/// How far back across the chest a recording slides a shoulder at most, in
/// body heights from where the fighter's stance has it (`Pose::shoulders`).
/// The cross's take turns the trunk through until the person's lead
/// shoulder lies 0.187 body heights (33 cm) further back along the chest,
/// where the hand-written cross slides it 0.055: the fighter's shoulder,
/// sliding there at up to 1.5 m/s, could not follow, and its joint slipped
/// out of place in each cross a movement AI threw, alone or before another
/// fighter, and tore in one of seven (`ai_fighters::print_ai_punch_joints`).
/// Held to 0.09 back, none slipped in 30 s of crosses; held to 0.12, they
/// still did. Forward the takes slide a shoulder 0.14 at most, as far as
/// the hand-written cross does, which the shoulder follows.
const SHOULDER_BACK_MOST: f64 = 0.09;

/// One moment of a recording: each joint seen from the side, in body
/// heights, the lead side's first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Frame {
    pub(crate) time: f64,
    pub(crate) head: Place,
    pub(crate) neck: Place,
    pub(crate) shoulder: [Place; 2],
    pub(crate) elbow: [Place; 2],
    pub(crate) wrist: [Place; 2],
    pub(crate) knuckles: [Place; 2],
    pub(crate) hip: [Place; 2],
    pub(crate) knee: [Place; 2],
    pub(crate) ankle: [Place; 2],
    pub(crate) heel: [Place; 2],
    pub(crate) ball: [Place; 2],
}

/// A recorded move.
#[derive(Clone, Debug)]
pub(crate) struct Recording {
    pub(crate) frames: Vec<Frame>,
    /// How long the recorded arm is, shoulder to knuckles, each side's.
    arm: [f64; 2],
}

fn mid(a: Place, b: Place) -> Place {
    ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0)
}

fn minus(a: Place, b: Place) -> Place {
    (a.0 - b.0, a.1 - b.1)
}

fn distance(a: Place, b: Place) -> f64 {
    libm::hypot(a.0 - b.0, a.1 - b.1)
}

/// How far the line from `low` up to `high` leans forward (+x) from upright.
fn lean(low: Place, high: Place) -> f64 {
    libm::atan2(high.0 - low.0, high.1 - low.1)
}

/// How far a foot's heel stands above its ball, as an angle.
fn pitch(heel: Place, ball: Place) -> f64 {
    libm::atan2(heel.1 - ball.1, (ball.0 - heel.0).abs())
}

fn lerp(a: Place, b: Place, t: f64) -> Place {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

impl Frame {
    fn hips(&self) -> Place {
        mid(self.hip[0], self.hip[1])
    }

    fn trunk_lean(&self) -> f64 {
        lean(self.hips(), self.neck)
    }

    /// How far a shoulder lies forward of the neck along the chest, the way
    /// the trunk leans: what turning the trunk slides it by.
    fn shoulder_slide(&self, side: usize) -> f64 {
        let lean = self.trunk_lean();
        let forward = (libm::cos(lean), -libm::sin(lean));
        let from_neck = minus(self.shoulder[side], self.neck);
        from_neck.0 * forward.0 + from_neck.1 * forward.1
    }

    fn between(&self, other: &Frame, t: f64) -> Frame {
        let pair = |a: [Place; 2], b: [Place; 2]| [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
        Frame {
            time: self.time + (other.time - self.time) * t,
            head: lerp(self.head, other.head, t),
            neck: lerp(self.neck, other.neck, t),
            shoulder: pair(self.shoulder, other.shoulder),
            elbow: pair(self.elbow, other.elbow),
            wrist: pair(self.wrist, other.wrist),
            knuckles: pair(self.knuckles, other.knuckles),
            hip: pair(self.hip, other.hip),
            knee: pair(self.knee, other.knee),
            ankle: pair(self.ankle, other.ankle),
            heel: pair(self.heel, other.heel),
            ball: pair(self.ball, other.ball),
        }
    }
}

impl Recording {
    /// Reads the tracks `tools/motion/clean.py` writes: lines starting with
    /// `#` are notes, the first other line names the columns (`time`, then
    /// `head_x`, `head_y`, `lead_shoulder_x`, ...). A joint not seen in a
    /// frame (`nan`) keeps the place it had in the frame before.
    pub(crate) fn parse(text: &str) -> Recording {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'));
        let header: Vec<&str> = lines.next().expect("a header line").split(',').collect();
        let column = |name: &str| {
            header
                .iter()
                .position(|h| *h == name)
                .unwrap_or_else(|| panic!("no column {name}"))
        };
        let joint = |name: &str| (column(&format!("{name}_x")), column(&format!("{name}_y")));
        let sides = |part: &str| {
            [
                joint(&format!("lead_{part}")),
                joint(&format!("rear_{part}")),
            ]
        };
        let (time, head, neck) = (column("time"), joint("head"), joint("neck"));
        let parts = [
            sides("shoulder"),
            sides("elbow"),
            sides("wrist"),
            sides("knuckles"),
            sides("hip"),
            sides("knee"),
            sides("ankle"),
            sides("heel"),
            sides("ball"),
        ];
        let mut frames: Vec<Frame> = Vec::new();
        for line in lines {
            let values: Vec<f64> = line
                .split(',')
                .map(|v| v.trim().parse::<f64>().unwrap_or(f64::NAN))
                .collect();
            let last = frames.last().copied();
            let place = |(x, y): (usize, usize), before: Option<Place>| {
                let found = (values[x], values[y]);
                if found.0.is_finite() && found.1.is_finite() {
                    found
                } else {
                    before.unwrap_or((f64::NAN, f64::NAN))
                }
            };
            let pair = |which: usize, before: Option<[Place; 2]>| {
                [
                    place(parts[which][0], before.map(|b| b[0])),
                    place(parts[which][1], before.map(|b| b[1])),
                ]
            };
            frames.push(Frame {
                time: values[time],
                head: place(head, last.map(|f| f.head)),
                neck: place(neck, last.map(|f| f.neck)),
                shoulder: pair(0, last.map(|f| f.shoulder)),
                elbow: pair(1, last.map(|f| f.elbow)),
                wrist: pair(2, last.map(|f| f.wrist)),
                knuckles: pair(3, last.map(|f| f.knuckles)),
                hip: pair(4, last.map(|f| f.hip)),
                knee: pair(5, last.map(|f| f.knee)),
                ankle: pair(6, last.map(|f| f.ankle)),
                heel: pair(7, last.map(|f| f.heel)),
                ball: pair(8, last.map(|f| f.ball)),
            });
        }
        assert!(frames.len() >= 2, "a recording needs two frames or more");
        // A point missing from the first frames, as a marker hidden as the
        // capture began, takes its first value seen: carried forward alone,
        // it stayed missing, and every pose laid over the first frame with it
        // (ACCAD's retreat and bounce began with a knuckle or an ankle
        // missing).
        let fill = |place: &mut Place, later: Place| {
            if !(place.0.is_finite() && place.1.is_finite()) {
                *place = later;
            }
        };
        for index in (0..frames.len() - 1).rev() {
            let later = frames[index + 1];
            let frame = &mut frames[index];
            fill(&mut frame.head, later.head);
            fill(&mut frame.neck, later.neck);
            for side in 0..2 {
                fill(&mut frame.shoulder[side], later.shoulder[side]);
                fill(&mut frame.elbow[side], later.elbow[side]);
                fill(&mut frame.wrist[side], later.wrist[side]);
                fill(&mut frame.knuckles[side], later.knuckles[side]);
                fill(&mut frame.hip[side], later.hip[side]);
                fill(&mut frame.knee[side], later.knee[side]);
                fill(&mut frame.ankle[side], later.ankle[side]);
                fill(&mut frame.heel[side], later.heel[side]);
                fill(&mut frame.ball[side], later.ball[side]);
            }
        }
        let start = frames[0].time;
        for frame in &mut frames {
            frame.time -= start;
        }
        // The arm's length: its middle over the recording, since a tracker's
        // points wander a little from frame to frame.
        let arm = [0, 1].map(|side| {
            let mut lengths: Vec<f64> = frames
                .iter()
                .map(|f| {
                    distance(f.shoulder[side], f.elbow[side])
                        + distance(f.elbow[side], f.wrist[side])
                        + distance(f.wrist[side], f.knuckles[side])
                })
                .filter(|l| l.is_finite())
                .collect();
            lengths.sort_by(f64::total_cmp);
            lengths.get(lengths.len() / 2).copied().unwrap_or(f64::NAN)
        });
        Recording { frames, arm }
    }

    pub(crate) fn duration(&self) -> f64 {
        self.frames.last().map_or(0.0, |f| f.time)
    }

    /// The recording at `seconds` from its start, between its frames.
    pub(crate) fn frame_at(&self, seconds: f64) -> Frame {
        let t = seconds.clamp(0.0, self.duration());
        let next = self
            .frames
            .partition_point(|f| f.time <= t)
            .min(self.frames.len() - 1);
        let before = next.saturating_sub(1);
        let (a, b) = (&self.frames[before], &self.frames[next]);
        let span = b.time - a.time;
        if span <= 0.0 {
            return *a;
        }
        a.between(b, (t - a.time) / span)
    }

    /// The pose `base` changed as the recording changed from its first frame
    /// to `seconds` into it.
    pub(crate) fn pose_at(&self, seconds: f64, base: &Pose) -> Pose {
        let first = &self.frames[0];
        let now = self.frame_at(seconds);
        let mut pose = *base;
        let hips = minus(now.hips(), first.hips());
        pose.hips = (pose.hips.0 + hips.0, pose.hips.1 + hips.1);
        let trunk = now.trunk_lean() - first.trunk_lean();
        pose.pelvis += TRUNK_SHARES[0] * trunk;
        pose.lumbar += TRUNK_SHARES[1] * trunk;
        pose.thorax += TRUNK_SHARES[2] * trunk;
        pose.neck += lean(now.neck, now.head) - lean(first.neck, first.head);
        for side in 0..2 {
            // A shoulder slides back across the chest no further than the
            // fighter's shoulder follows (`SHOULDER_BACK_MOST`).
            let slide = now.shoulder_slide(side) - first.shoulder_slide(side);
            pose.shoulders[side] += slide.max(-SHOULDER_BACK_MOST);
            let foot = &mut pose.feet[side];
            let moved = minus(now.ball[side], first.ball[side]);
            foot.ball = (foot.ball.0 + moved.0, foot.ball.1 + moved.1);
            foot.pitch +=
                pitch(now.heel[side], now.ball[side]) - pitch(first.heel[side], first.ball[side]);
        }
        // The fists move from the fighter's own guard, about its shoulders
        // wherever the trunk has now taken them, as the person's moved about
        // theirs, scaled from their arm's length to the fighter's.
        let held = Joints::of(base);
        let moved = Joints::of(&pose);
        let arm = UPPER_ARM + FOREARM + HAND;
        for side in 0..2 {
            let scale = arm / self.arm[side];
            let guard = minus(base.fists[side], held.shoulder[side]);
            let change = minus(
                minus(now.knuckles[side], now.shoulder[side]),
                minus(first.knuckles[side], first.shoulder[side]),
            );
            pose.fists[side] = (
                moved.shoulder[side].0 + guard.0 + change.0 * scale,
                moved.shoulder[side].1 + guard.1 + change.1 * scale,
            );
        }
        pose
    }
}

/// The cross, measured from a side-on video of a boxer hitting a heavy bag
/// (`src/recorded/cross_youtube.csv` says which).
pub(crate) fn cross() -> Recording {
    Recording::parse(include_str!("recorded/cross_youtube.csv"))
}

/// Stepping forward in a fighting stance, from a motion capture
/// (`src/recorded/advance.csv` says which).
pub(crate) fn advance() -> Recording {
    Recording::parse(include_str!("recorded/advance.csv"))
}

/// How a recording fits the fighter's body when laid on `base`
/// (`Recording::pose_at`), with nothing simulated: whether each leg is asked
/// to reach past its own length (a foot out of reach is pulled in toward the
/// hip, `profile::reach`, so it floats off where the person's stood); while
/// the person's foot stood still on the floor, how far the pose's foot
/// floats off the floor or sinks into it and how far it slides, beside how
/// far the person's own foot moved; and how far the person's foot moved
/// while low on the floor but not still, as a boxer's foot drags in a
/// shuffle.
pub(crate) fn fit_lines(recording: &Recording, base: &Pose) -> Vec<String> {
    use crate::profile::{SHIN, THIGH};
    let leg = THIGH + SHIN;
    let floor = Joints::of(base).ball.map(|ball| ball.1);
    // Body heights to centimetres, the figure 1.75 m tall.
    let cm = 175.0;
    // The person's foot is low on the floor while its ball is within 1.5 cm
    // of the lowest it went, and stands still there while it moves under
    // half a centimetre a thirtieth of a second (15 cm a second).
    let lowest = [0, 1].map(|side| {
        recording
            .frames
            .iter()
            .map(|frame| frame.ball[side].1)
            .fold(f64::INFINITY, f64::min)
    });
    let low_at = |frame: &Frame, side: usize| (frame.ball[side].1 - lowest[side]) * cm < 1.5;
    let steps = (recording.duration() * 30.0) as usize;
    let (mut over, mut farthest, mut theirs_farthest) = ([0usize; 2], [0.0f64; 2], [0.0f64; 2]);
    let (mut planted, mut floating) = ([0usize; 2], [0usize; 2]);
    let (mut highest, mut deepest) = ([0.0f64; 2], [0.0f64; 2]);
    let (mut slid, mut theirs_slid) = ([0.0f64; 2], [0.0f64; 2]);
    let (mut dragged, mut dragged_cm) = ([0usize; 2], [0.0f64; 2]);
    let mut last: Option<(Joints, Frame)> = None;
    for step in 0..=steps {
        let seconds = step as f64 / 30.0;
        let pose = recording.pose_at(seconds, base);
        let joints = Joints::of(&pose);
        let frame = recording.frame_at(seconds);
        for side in 0..2 {
            let reach = distance(pose.feet[side].ankle(), joints.hip[side]) / leg;
            if reach > 1.0 {
                over[side] += 1;
            }
            farthest[side] = farthest[side].max(reach);
            theirs_farthest[side] =
                theirs_farthest[side].max(distance(frame.ankle[side], frame.hip[side]) / leg);
            let Some((before, before_frame)) = &last else {
                continue;
            };
            if !(low_at(&frame, side) && low_at(before_frame, side)) {
                continue;
            }
            let theirs = (frame.ball[side].0 - before_frame.ball[side].0).abs() * cm;
            if theirs >= 0.5 {
                dragged[side] += 1;
                dragged_cm[side] += theirs;
                continue;
            }
            planted[side] += 1;
            let height = (joints.ball[side].1 - floor[side]) * cm;
            if height > 1.0 {
                floating[side] += 1;
            }
            highest[side] = highest[side].max(height);
            deepest[side] = deepest[side].min(height);
            slid[side] += (joints.ball[side].0 - before.ball[side].0).abs() * cm;
            theirs_slid[side] += theirs;
        }
        last = Some((joints, frame));
    }
    let frames = steps + 1;
    let mut lines = Vec::new();
    for (side, name) in ["lead", "rear"].iter().enumerate() {
        lines.push(format!(
            "{name} leg: asked to reach past its length on {} of {frames} frames ({:.0}%), \
             at most {:.0}% of its length (the person's own leg at most {:.0}%)",
            over[side],
            100.0 * over[side] as f64 / frames as f64,
            100.0 * farthest[side],
            100.0 * theirs_farthest[side],
        ));
        lines.push(format!(
            "  the person's foot low on the floor and moving (dragged) on {} frames, {:.1} cm",
            dragged[side], dragged_cm[side],
        ));
        lines.push(format!(
            "  while the person's foot stood still ({} frames): the pose's foot floated over 1 cm on {} \
             ({:.0}%), up to {:.1} cm, sank up to {:.1} cm; slid {:.1} cm, the person's {:.1} cm",
            planted[side],
            floating[side],
            100.0 * floating[side] as f64 / planted[side].max(1) as f64,
            highest[side],
            -deepest[side],
            slid[side],
            theirs_slid[side],
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile;

    #[test]
    fn a_recording_starts_from_the_pose_it_is_laid_on() {
        let recording = cross();
        let stance = profile::stance();
        let start = recording.pose_at(0.0, &stance);
        assert!(libm::hypot(start.hips.0 - stance.hips.0, start.hips.1 - stance.hips.1) < 1e-12);
        for side in 0..2 {
            assert!(
                libm::hypot(
                    start.fists[side].0 - stance.fists[side].0,
                    start.fists[side].1 - stance.fists[side].1
                ) < 1e-9
            );
        }
    }

    /// Prints how each recording fits the fighter's body laid on its stance
    /// (`fit_lines`) (`cargo test --release --lib print_recording_fit --
    /// --ignored --nocapture`).
    #[test]
    #[ignore = "prints how the recordings fit the fighter; run with --ignored --nocapture"]
    fn print_recording_fit() {
        for (name, recording) in [("advance", advance()), ("cross", cross())] {
            println!("{name}:");
            for line in fit_lines(&recording, &profile::stance()) {
                println!("  {line}");
            }
        }
    }

    /// Prints the fighter's guard as `tools/motion/edit_punch.py` lays a
    /// punch over it: each side's shoulder and fist in the stance, the arm's
    /// length, and the skull's ends, in body heights (`cargo test --release
    /// --lib print_fighter_guard -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints the fighter's guard; run with --ignored --nocapture"]
    fn print_fighter_guard() {
        let joints = Joints::of(&profile::stance());
        for side in 0..2 {
            println!(
                "side {side}: shoulder {:.4} {:.4} fist {:.4} {:.4}",
                joints.shoulder[side].0,
                joints.shoulder[side].1,
                joints.knuckles[side].0,
                joints.knuckles[side].1
            );
        }
        println!(
            "arm {:.4} skull_base {:.4} {:.4} skull_top {:.4} {:.4} hips {:.4} {:.4}",
            UPPER_ARM + FOREARM + HAND,
            joints.skull_base.0,
            joints.skull_base.1,
            joints.skull_top.0,
            joints.skull_top.1,
            joints.hips.0,
            joints.hips.1
        );
    }

    #[test]
    fn the_recorded_cross_reaches_out_with_the_rear_fist() {
        let recording = cross();
        let stance = profile::stance();
        let guard = Joints::of(&stance).knuckles[1].0;
        let farthest = (0..=100)
            .map(|i| recording.duration() * i as f64 / 100.0)
            .map(|t| Joints::of(&recording.pose_at(t, &stance)).knuckles[1].0)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            farthest - guard > 0.15,
            "the rear fist went out {:.3} body heights",
            farthest - guard
        );
    }
}
