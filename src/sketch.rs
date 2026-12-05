//! Draws side-view fighters in poses set by hand, from the figure's own
//! shapes (`profile::part_distance`), with nothing simulated: a sketch of how
//! a move is meant to look, to agree it with the user before it is built and
//! to set its key poses by eye. Native tests only; the frames go to
//! `output/sketch/NAME/`, and `print_*` tests below say which sketches there
//! are.

use crate::profile::{Joints, Part, Pose, Side};
use macroquad::prelude::Image;
use std::fs;
use std::path::{Path, PathBuf};

type Rgb = [f64; 3];

// The game's colours (`draw::Palette`).
const BACKGROUND: Rgb = [15.0, 15.0, 17.0];
const FLOOR: Rgb = [35.0, 29.0, 26.0];
const FLOOR_EDGE: Rgb = [92.0, 64.0, 55.0];
const SKIN_LIGHT: Rgb = [201.0, 146.0, 119.0];
const SKIN_MID: Rgb = [184.0, 130.0, 105.0];
const SKIN_BASE: Rgb = [152.0, 101.0, 83.0];
const OUTLINE: Rgb = [69.0, 40.0, 36.0];

/// A fighter in a pose, standing on the canvas.
#[derive(Clone, Copy)]
pub(crate) struct Figure {
    pub(crate) pose: Pose,
    /// Where the fighter's own zero stands across the canvas, in pixels.
    pub(crate) stand: f64,
    /// 1 facing the canvas's right, -1 its left.
    pub(crate) facing: f64,
}

/// A picture being drawn.
pub(crate) struct Canvas {
    width: usize,
    height: usize,
    /// How many pixels a body height is, and how far down the floor is.
    body: f64,
    floor: f64,
    pixels: Vec<Rgb>,
}

impl Canvas {
    /// An empty floor `width` by `height` pixels, a body height `body`
    /// pixels tall standing on the floor `floor` pixels down.
    pub(crate) fn new(width: usize, height: usize, body: f64, floor: f64) -> Self {
        let mut pixels = vec![BACKGROUND; width * height];
        for (row, line) in pixels.chunks_mut(width).enumerate() {
            let y = row as f64 + 0.5;
            let colour = if (y - floor).abs() < 1.5 {
                FLOOR_EDGE
            } else if y > floor {
                FLOOR
            } else {
                BACKGROUND
            };
            line.fill(colour);
        }
        Self {
            width,
            height,
            body,
            floor,
            pixels,
        }
    }

    /// Draws `figure`, its parts far to near, each filled and outlined: the
    /// far limbs darker, as they lie in shadow.
    pub(crate) fn draw(&mut self, figure: &Figure) {
        let joints = Joints::of(&figure.pose);
        let places = [
            joints.hips,
            joints.skull_top,
            joints.neck,
            joints.knuckles[0],
            joints.knuckles[1],
            joints.ball[0],
            joints.ball[1],
            joints.heel[0],
            joints.heel[1],
            joints.knee[0],
            joints.knee[1],
            joints.elbow[0],
            joints.elbow[1],
        ];
        let margin = 0.14;
        let (mut low, mut high) = (
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        );
        for place in places {
            low = (low.0.min(place.0 - margin), low.1.min(place.1 - margin));
            high = (high.0.max(place.0 + margin), high.1.max(place.1 + margin));
        }
        let column = |x: f64| figure.stand + figure.facing * x * self.body;
        let (left, right) = {
            let (a, b) = (column(low.0), column(high.0));
            (
                a.min(b).floor().max(0.0) as usize,
                (a.max(b).ceil() as usize).min(self.width),
            )
        };
        let top = (self.floor - high.1 * self.body).floor().max(0.0) as usize;
        let bottom = ((self.floor - low.1 * self.body).ceil().max(0.0) as usize).min(self.height);
        for part in Part::FAR_TO_NEAR {
            let colour = match part {
                Part::Trunk => SKIN_MID,
                Part::UpperArm(Side::Lead)
                | Part::Forearm(Side::Lead)
                | Part::Thigh(Side::Lead)
                | Part::Shin(Side::Lead)
                | Part::Foot(Side::Lead) => SKIN_BASE,
                _ => SKIN_LIGHT,
            };
            for row in top..bottom {
                for col in left..right {
                    let own = (
                        (col as f64 + 0.5 - figure.stand) * figure.facing / self.body,
                        (self.floor - (row as f64 + 0.5)) / self.body,
                    );
                    // How far inside the outline, in pixels.
                    let inside = -crate::profile::part_distance(part, &joints, own) * self.body;
                    let cover = (inside + 0.5).clamp(0.0, 1.0);
                    if cover <= 0.0 {
                        continue;
                    }
                    let edge = (2.0 - inside).clamp(0.0, 1.0);
                    let paint = mix(colour, OUTLINE, edge);
                    let pixel = &mut self.pixels[row * self.width + col];
                    *pixel = mix(*pixel, paint, cover);
                }
            }
        }
    }

    /// Saves the picture as a PNG at `path`.
    pub(crate) fn save(&self, path: &Path) {
        // Image rows run bottom up, the way `export_png` expects screen
        // grabs.
        let mut bytes = Vec::with_capacity(self.width * self.height * 4);
        for row in (0..self.height).rev() {
            for pixel in &self.pixels[row * self.width..(row + 1) * self.width] {
                bytes.extend(pixel.map(|c| c.round().clamp(0.0, 255.0) as u8));
                bytes.push(255);
            }
        }
        let image = Image {
            bytes,
            width: self.width as u16,
            height: self.height as u16,
        };
        image.export_png(&path.to_string_lossy());
    }
}

fn mix(a: Rgb, b: Rgb, t: f64) -> Rgb {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

/// How high off the floor the lowest point of each of `pose`'s parts is, in
/// body heights, far to near: below zero, it sinks into the floor.
pub(crate) fn lowest_points(pose: &Pose) -> Vec<(Part, f64)> {
    let joints = Joints::of(pose);
    Part::FAR_TO_NEAR
        .iter()
        .map(|&part| {
            let mut lowest = f64::INFINITY;
            for i in 0..=400 {
                let x = -1.2 + i as f64 * 0.006;
                for j in 0..=300 {
                    let y = -0.2 + j as f64 * 0.004;
                    if y < lowest && crate::profile::part_distance(part, &joints, (x, y)) < 0.0 {
                        lowest = y;
                        break;
                    }
                }
            }
            (part, lowest)
        })
        .collect()
}

/// The folder a sketch's frames go to, emptied of any frames before.
pub(crate) fn frames_folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("output")
        .join("sketch")
        .join(name);
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).expect("make the sketch's folder");
    folder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{self, Foot};

    /// A fighter lying on its back, knees up, as a knockout leaves one: not
    /// a pose the fighters are driven to, only where getting up begins.
    fn lying() -> Pose {
        let mut pose = Pose {
            hips: (0.0, 0.078),
            pelvis: -1.50,
            lumbar: -1.72,
            thorax: -1.62,
            neck: -1.45,
            head: -1.30,
            hip_turn: profile::HIP_TURN,
            shoulders: [0.0, 0.0],
            fists: [(0.0, 0.0); 2],
            feet: [
                Foot {
                    ball: (0.40, 0.0),
                    pitch: 0.0,
                },
                Foot {
                    ball: (0.32, 0.0),
                    pitch: 0.0,
                },
            ],
        };
        // The arms lie along the floor beside the body, nearly straight.
        let shoulders = Joints::of(&pose).shoulder;
        pose.fists = shoulders.map(|shoulder| (shoulder.0 + 0.36, shoulder.1 + 0.01));
        pose
    }

    /// The key poses fighters get up through (`profile::sitting_up` and
    /// the rest, `simulation::rise`), by name, from the back and then from
    /// the front.
    fn key_poses() -> Vec<(&'static str, Pose)> {
        vec![
            ("lying", lying()),
            ("sitting up", profile::sitting_up()),
            ("bridging", profile::bridging()),
            ("crouching", profile::crouching()),
            ("on all fours", profile::on_all_fours()),
            ("kneeling up", profile::kneeling_up()),
            ("kneeling", profile::kneeling()),
            ("stance", profile::stance()),
        ]
    }

    /// From 0 to 1 as `x` goes from 0 to 1, smoothly at both ends.
    fn ease(x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
    }

    /// From 0 to 1 as `x` goes from 0 to 1, as a fist is thrown: fastest
    /// four fifths of the way out, where it means to land, and braked over
    /// the last fifth.
    fn snap(x: f64) -> f64 {
        let rise = |u: f64| 2.0 * u * u * u - u * u * u * u;
        let x = x.clamp(0.0, 1.0);
        if x < 0.8 {
            0.8 * rise(x / 0.8)
        } else {
            1.0 - 0.2 * rise((1.0 - x) / 0.2)
        }
    }

    /// A boxer's guard, drawn by hand: the chin down, the rear hand at the
    /// chin with its elbow in front of the ribs, the lead hand in front of
    /// the cheek.
    fn ready() -> Pose {
        let mut pose = profile::stance();
        pose.thorax += 0.06;
        pose.neck += 0.04;
        pose.head += 0.10;
        pose.fists = homes(&pose);
        pose
    }

    /// Where the guard holds the fists for `pose`'s head.
    fn homes(pose: &Pose) -> [(f64, f64); 2] {
        let head = Joints::of(pose).head();
        [
            (head.0 + 0.150, head.1 - 0.030),
            (head.0 + 0.066, head.1 - 0.062),
        ]
    }

    /// A jab (`hand` 0) or a cross (1) drawn by hand, `ms` milliseconds
    /// after it sets off, at a fighter `apart` body heights away: a sketch
    /// of the order a boxer's body moves in, for agreeing how a punch should
    /// look before it is built. The legs push first and the hips go forward
    /// over the lead leg, the rear heel rising; the trunk and shoulders turn
    /// into it next; the arm goes last, straight from the guard, fastest as
    /// it lands; the other hand stays at the chin; and it all comes back the
    /// way it went.
    fn mock_punch(hand: usize, ms: f64, apart: f64) -> Pose {
        // When each part sets off and arrives, and when it starts back and
        // is home again, in milliseconds.
        let (legs, turn, arm) = if hand == 1 {
            (
                (0.0, 150.0, 250.0, 520.0),
                (30.0, 180.0, 240.0, 480.0),
                (80.0, 200.0, 230.0, 450.0),
            )
        } else {
            (
                (0.0, 90.0, 150.0, 350.0),
                (10.0, 100.0, 140.0, 330.0),
                (25.0, 115.0, 135.0, 315.0),
            )
        };
        let amount = |(from, to, back, home): (f64, f64, f64, f64), out: fn(f64) -> f64| {
            out((ms - from) / (to - from)) - ease((ms - back) / (home - back))
        };
        let (legs, turn, arm) = (amount(legs, ease), amount(turn, ease), amount(arm, snap));
        let mut pose = ready();
        if hand == 1 {
            pose.hips.0 += 0.055 * legs;
            pose.hips.1 -= 0.018 * legs;
            pose.pelvis += 0.05 * legs;
            pose.feet[1].pitch += 0.62 * legs;
            pose.lumbar += 0.07 * turn;
            pose.thorax += 0.10 * turn;
            pose.head += 0.04 * turn;
            pose.shoulders[1] += 0.165 * turn;
            pose.shoulders[0] -= 0.085 * turn;
        } else {
            pose.hips.0 += 0.030 * legs;
            pose.hips.1 -= 0.006 * legs;
            pose.feet[1].pitch += 0.18 * legs;
            pose.lumbar += 0.02 * turn;
            pose.thorax += 0.05 * turn;
            pose.head += 0.03 * turn;
            pose.shoulders[0] += 0.075 * turn;
            pose.shoulders[1] -= 0.045 * turn;
        }
        // The fists ride on the trunk in their guard; the punching one is
        // carried forward by its shoulder as the trunk turns, then thrown
        // along the line from its shoulder to the other fighter's jaw.
        let mut fists = homes(&pose);
        let carried = if hand == 1 { 0.110 } else { 0.050 };
        fists[hand].0 += carried * turn;
        let joints = Joints::of(&pose);
        let shoulder = joints.shoulder[hand];
        let other = Joints::of(&ready());
        let jaw = (apart - other.skull_base.0, other.skull_base.1);
        let line = (jaw.0 - shoulder.0, jaw.1 - shoulder.1);
        let far = (line.0 * line.0 + line.1 * line.1).sqrt();
        let length = 0.955 * (profile::UPPER_ARM + profile::FOREARM + profile::HAND);
        let end = (
            shoulder.0 + line.0 * length / far,
            shoulder.1 + line.1 * length / far,
        );
        let home = fists[hand];
        let mut fist = (
            home.0 + (end.0 - home.0) * arm,
            home.1 + (end.1 - home.1) * arm,
        );
        // It stops on the other fighter's face.
        let face = apart - other.head().0 - 0.066;
        if fist.0 > face {
            let stopped = (face - home.0) / (fist.0 - home.0);
            fist = (face, home.1 + (fist.1 - home.1) * stopped);
        }
        fists[hand] = fist;
        // The other hand closes on the chin while the punch is out.
        let head = joints.head();
        let chin = (head.0 + 0.066, head.1 - 0.058);
        let rest = 1 - hand;
        fists[rest].0 += (chin.0 - fists[rest].0) * turn;
        fists[rest].1 += (chin.1 - fists[rest].1) * turn;
        pose.fists = fists;
        pose
    }

    /// A jab and a cross as boxers throw them, drawn by hand frame by frame
    /// (`output/sketch/punches/jab-NNNN.png` and `cross-NNNN.png`, a frame a
    /// step), with a sheet of their key moments: a sketch to agree how the
    /// punches should look, not the engine (`cargo test --release --lib
    /// print_punch_sketch -- --ignored --nocapture`). The frames have the
    /// size and place of the app's captures of two fighters 0.65 body
    /// heights apart, cropped to 300,60,800,580 and drawn at 0.8 of their
    /// size, so `tools/film.py --below` plays them under such a film.
    #[test]
    #[ignore = "draws the punches by hand; run with --ignored --nocapture"]
    fn print_punch_sketch() {
        let folder = frames_folder("punches");
        let apart = 0.65;
        let (body, floor, stand) = (449.3, 454.0, 126.0);
        let draw = |canvas: &mut Canvas, pose: &Pose, at: f64| {
            canvas.draw(&Figure {
                pose: ready(),
                stand: at + apart * body,
                facing: -1.0,
            });
            canvas.draw(&Figure {
                pose: *pose,
                stand: at,
                facing: 1.0,
            });
        };
        for (name, hand, frames) in [("jab", 0, 36), ("cross", 1, 46)] {
            for frame in 0..frames {
                // Six steps in the guard before it sets off.
                let ms = (frame as f64 - 6.0) * 1000.0 / 60.0;
                let mut canvas = Canvas::new(640, 464, body, floor);
                draw(&mut canvas, &mock_punch(hand, ms, apart), stand);
                canvas.save(&folder.join(format!("{name}-{frame:04}.png")));
            }
        }
        // Key moments: the guard; the jab landing; the cross with the legs
        // and hips gone and the arm still home, and landing.
        let moments = [
            mock_punch(0, -100.0, apart),
            mock_punch(0, 110.0, apart),
            mock_punch(1, 110.0, apart),
            mock_punch(1, 200.0, apart),
        ];
        let width = 560.0;
        let mut canvas = Canvas::new((width * moments.len() as f64) as usize, 464, body, floor);
        for (index, pose) in moments.iter().enumerate() {
            draw(&mut canvas, pose, stand - 30.0 + width * index as f64);
        }
        canvas.save(&folder.join("key_moments.png"));
    }

    /// The recorded cross (`crate::recorded::cross`) laid over the stance and
    /// drawn on the fighter with nothing simulated, frame by frame at 60 a
    /// second, the other fighter standing 0.62 body heights away
    /// (`output/sketch/recorded_cross`): how the recorded move looks on the
    /// fighter's body, to set beside the video it was measured from with
    /// `tools/film.py --below` (`cargo test --release --lib
    /// print_recorded_sketch -- --ignored --nocapture`).
    #[test]
    #[ignore = "draws the recorded cross; run with --ignored --nocapture"]
    fn print_recorded_sketch() {
        let folder = frames_folder("recorded_cross");
        let recording = crate::recorded::cross();
        let apart = 0.62;
        let (body, floor, stand) = (449.3, 454.0, 126.0);
        let stance = profile::stance();
        let frames = (recording.duration() * 60.0).floor() as usize + 1;
        for frame in 0..frames {
            let pose = recording.pose_at(frame as f64 / 60.0, &stance);
            let mut canvas = Canvas::new(640, 464, body, floor);
            canvas.draw(&Figure {
                pose: ready(),
                stand: stand + apart * body,
                facing: -1.0,
            });
            canvas.draw(&Figure {
                pose,
                stand,
                facing: 1.0,
            });
            canvas.save(&folder.join(format!("cross-{frame:04}.png")));
        }
        println!(
            "{frames} frames over {:.2} s -> {}",
            recording.duration(),
            folder.display()
        );
    }

    /// Draws the jab and the cross as recorded (`src/recorded/*_accad.csv`)
    /// and as edited to punch as a trained boxer does
    /// (`tools/motion/edit_punch.py`), each on the fighter with nothing
    /// simulated, six moments of each punch side by side: before, mid-way
    /// out, at full reach, and on the way back (`output/sketch/punches`;
    /// `cargo test --release --lib print_edited_punches -- --ignored
    /// --nocapture`).
    #[test]
    #[ignore = "draws the punches before and after editing; run with --ignored --nocapture"]
    fn print_edited_punches() {
        use crate::recorded::Recording;
        let folder = frames_folder("punches");
        let (body, floor) = (300.0, 310.0);
        let stance = profile::stance();
        let rows = [
            (
                "jab_before",
                Recording::parse(include_str!("recorded/jab_accad.csv")),
                [0.35, 0.44, 0.47, 0.50, 0.56, 0.66],
            ),
            (
                "jab_after",
                Recording::parse(include_str!("recorded/jab.csv")),
                [0.35, 0.44, 0.47, 0.50, 0.56, 0.66],
            ),
            (
                "cross_before",
                Recording::parse(include_str!("recorded/cross_accad.csv")),
                [0.40, 0.52, 0.55, 0.583, 0.65, 0.75],
            ),
            (
                "cross_after",
                Recording::parse(include_str!("recorded/cross.csv")),
                [0.40, 0.52, 0.55, 0.583, 0.65, 0.75],
            ),
        ];
        for (name, recording, moments) in rows {
            let mut canvas = Canvas::new(1500, 330, body, floor);
            for (index, &seconds) in moments.iter().enumerate() {
                canvas.draw(&Figure {
                    pose: recording.pose_at(seconds, &stance),
                    stand: 60.0 + 240.0 * index as f64,
                    facing: 1.0,
                });
            }
            canvas.save(&folder.join(format!("{name}.png")));
        }
        println!("-> {}", folder.display());
    }

    /// How low each key pose's parts reach, to set them on the floor, and a
    /// sheet of them side by side (`output/sketch/key_poses`), for setting
    /// key poses by eye (`cargo test --release --lib print_key_poses --
    /// --ignored --nocapture`).
    #[test]
    #[ignore = "prints and draws the key poses; run with --ignored --nocapture"]
    fn print_key_poses() {
        let poses = key_poses();
        let folder = frames_folder("key_poses");
        let (body, gap) = (220.0, 1.05);
        let width = (body * gap * poses.len() as f64 + body * 0.6) as usize;
        let mut canvas = Canvas::new(width, 330, body, 300.0);
        for (index, (name, pose)) in poses.iter().enumerate() {
            let parts: Vec<String> = lowest_points(pose)
                .iter()
                .map(|(part, low)| format!("{part:?} {low:.3}"))
                .collect();
            println!("{name}: {}", parts.join(", "));
            canvas.draw(&Figure {
                pose: *pose,
                stand: body * (0.75 + gap * index as f64),
                facing: 1.0,
            });
        }
        canvas.save(&folder.join("key_poses.png"));
    }
}
