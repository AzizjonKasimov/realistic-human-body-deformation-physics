//! Draws side-view fighters in the poses of a recorded move, from the figure's
//! own shapes (`profile::part_distance`), with nothing simulated: how a
//! recording that an AI is to follow looks on the fighter's body. Native tests
//! only; the frames go to `output/sketch/NAME/`, and `print_*` tests below say
//! which sketches there are.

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
        for part in Part::BY_SHEET.into_iter().take(Part::WITHOUT_SHOULDERS) {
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
    use crate::profile;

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
        let stance = profile::square_stance();
        let frames = (recording.duration() * 60.0).floor() as usize + 1;
        for frame in 0..frames {
            let pose = recording.pose_at(frame as f64 / 60.0, &stance);
            let mut canvas = Canvas::new(640, 464, body, floor);
            canvas.draw(&Figure {
                pose: stance,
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
        let stance = profile::square_stance();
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
}
