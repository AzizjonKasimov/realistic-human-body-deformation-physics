//! The boxer standing in his stance as shapes rather than as a simulated body,
//! for a picture of him outside the simulation: the browser version's app icon
//! (`src/bin/make_icons.rs`).

use std::sync::OnceLock;

use super::clothes::{BAND_BEGINS, BOOT, BOOT_BAND_ENDS, HEM, WAIST, WRAP};
use super::face::painted_at;
use super::kit::{Kit, Shades};
use crate::face::MM;
use crate::profile::{part_distance, place_on_the_head, Joints, Part, Stance, THIGH};

/// A place in the figure's own frame: forward of his hips, and above the floor.
type Place = (f64, f64);

/// One shape of the picture at one place, in body heights.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// How far outside the shape the place lies; negative inside.
    pub distance: f64,
    /// How far outside the part of him the shape lies on, which shades it.
    pub part: f64,
    /// Its darkest shade and its lightest, or none for skin.
    pub cloth: Option<Shades>,
    /// What is painted on the skin there, as on his face: red, green, and blue,
    /// each from 0 to 1, and how thickly.
    pub paint: Option<[f64; 4]>,
}

/// What is painted on his head round `place`, on average over a square `wide`
/// across: none off his head.
fn painted_round(place: Place, wide: f64, joints: &Joints) -> Option<[f64; 4]> {
    const ACROSS: usize = 3;
    let middle = place_on_the_head(place, joints);
    // Lower than that his neck has no paint on it.
    if middle.1 < -90.0 * MM {
        return None;
    }
    let mut sum = [0.0; 4];
    for k in 0..ACROSS * ACROSS {
        let off = |at: usize| ((at as f64 + 0.5) / ACROSS as f64 - 0.5) * wide;
        let at = (middle.0 + off(k % ACROSS), middle.1 + off(k / ACROSS));
        let paint = painted_at((at.0 / MM, at.1 / MM));
        let thick = f64::from(paint.a);
        for (sum, channel) in sum.iter_mut().zip([paint.r, paint.g, paint.b]) {
            *sum += f64::from(channel) * thick;
        }
        sum[3] += thick;
    }
    (sum[3] > 0.0).then(|| {
        let [r, g, b, thick] = sum;
        let count = (ACROSS * ACROSS) as f64;
        [r / thick, g / thick, b / thick, thick / count]
    })
}

/// The shapes of the picture at `u` forward of his hips and `v` down from the
/// top of his head, the farthest from the viewer first, each over those before
/// it. What is painted on him is taken over a square `wide` across, as wide as
/// one of the picture's pixels.
pub fn picture_of_the_boxer(u: f64, v: f64, wide: f64) -> Vec<Shape> {
    static JOINTS: OnceLock<Joints> = OnceLock::new();
    let joints = JOINTS.get_or_init(|| Joints::of(&Stance::Boxer.pose()));
    let place = (u, 1.0 - v);
    let mut shapes = Vec::with_capacity(20);
    for part in Part::BY_SHEET.into_iter().take(Part::WITHOUT_SHOULDERS) {
        let distance = part_distance(part, joints, place);
        shapes.push(Shape {
            distance,
            part: distance,
            cloth: None,
            paint: (part == Part::Trunk && distance < wide)
                .then(|| painted_round(place, wide, joints))
                .flatten(),
        });
        shapes.extend(
            worn(part, joints)
                .into_iter()
                .map(|(cloth, stretch)| Shape {
                    distance: distance.max(stretch.beyond(place)),
                    part: distance,
                    cloth: Some(cloth),
                    paint: None,
                }),
        );
    }
    shapes
}

/// A stretch along a line, from `begins` to `ends` in lengths of the line.
struct Stretch {
    from: Place,
    to: Place,
    begins: f64,
    ends: f64,
}

impl Stretch {
    /// How far past the stretch's nearer end `place` lies along the line;
    /// negative between them.
    fn beyond(&self, place: Place) -> f64 {
        let way = (self.to.0 - self.from.0, self.to.1 - self.from.1);
        let long = libm::hypot(way.0, way.1);
        let off = (place.0 - self.from.0, place.1 - self.from.1);
        let along = (off.0 * way.0 + off.1 * way.1) / long;
        (self.begins * long - along).max(along - self.ends * long)
    }
}

/// What `part` wears, as the fighters' clothes are cut (`clothes.rs`).
fn worn(part: Part, joints: &Joints) -> Vec<(Shades, Stretch)> {
    let Kit { cloth, band, .. } = Kit::LEFT;
    let all = f64::INFINITY;
    let stretch = |from: Place, to: Place, begins: f64, ends: f64| Stretch {
        from,
        to,
        begins,
        ends,
    };
    match part {
        Part::UpperArm(_) | Part::Shoulder(_) => Vec::new(),
        Part::Thigh(side) => {
            let (hip, knee) = (joints.hip[side.index()], joints.knee[side.index()]);
            vec![(cloth, stretch(hip, knee, -all, HEM))]
        }
        Part::Forearm(side) => {
            let (elbow, wrist) = (joints.elbow[side.index()], joints.wrist[side.index()]);
            vec![(cloth, stretch(elbow, wrist, WRAP, all))]
        }
        Part::Shin(side) => {
            let (knee, ankle) = (joints.knee[side.index()], joints.ankle[side.index()]);
            vec![
                (cloth, stretch(knee, ankle, BOOT, all)),
                (band, stretch(knee, ankle, BOOT, BOOT_BAND_ENDS)),
            ]
        }
        Part::Foot(side) => {
            let (heel, ball) = (joints.heel[side.index()], joints.ball[side.index()]);
            vec![(cloth, stretch(heel, ball, -all, all))]
        }
        Part::Trunk => {
            // Up from the hips along the lower back, in lengths of the thigh.
            let back = (
                joints.waist.0 - joints.sacrum.0,
                joints.waist.1 - joints.sacrum.1,
            );
            let long = THIGH / libm::hypot(back.0, back.1);
            let up = (joints.hips.0 + back.0 * long, joints.hips.1 + back.1 * long);
            vec![
                (cloth, stretch(joints.hips, up, -all, WAIST)),
                (band, stretch(joints.hips, up, BAND_BEGINS, WAIST)),
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nearest shape a place lies in.
    fn on(u: f64, v: f64) -> Option<Shape> {
        picture_of_the_boxer(u, v, 0.002)
            .into_iter()
            .rfind(|shape| shape.distance < 0.0)
    }

    /// He stands with skin on his face, hair on his head, cloth on his hips and
    /// his boots, and nothing above his head.
    #[test]
    fn the_picture_is_of_a_dressed_boxer() {
        let face = on(0.07, 0.08).expect("his face");
        assert!(face.cloth.is_none());
        // Nine centimetres over the middle of his head.
        let head = Joints::of(&Stance::Boxer.pose()).head();
        let hair = (on(head.0, 1.0 - head.1 - 0.05).expect("his crown").paint).expect("his hair");
        assert!(hair[3] > 0.9 && hair[0] < 0.3, "his hair is {hair:?}");
        assert!(on(0.0, 0.50).expect("his hips").cloth.is_some());
        assert!(on(0.12, 0.97).expect("his front foot").cloth.is_some());
        assert!(on(0.07, -0.05).is_none());
    }
}
