//! The shape of a boxer's head seen from the side: the crown, the face with
//! its brow, nose, lips, and chin, and the skull under them. `crate::profile`
//! builds the figure with it, `draw::face` draws the face on it.
//!
//! The figure is 1.75 m tall, the average of the 2,543 men a survey measured
//! (1754 mm; Zhuang and Bradtmiller 2005, doi:10.1080/15459620500324727), so
//! its face has their averages: the root of the nose 122.7 mm above the
//! underside of the chin, the nose 52.0 mm long and 21.1 deep, on a head
//! 197.3 mm long. 3D scans of 545 more men gave a nose 56.6 mm long and 21.0
//! deep (doi:10.1089/fpsam.2021.0301). How far the brow, the lips, and the
//! chin stand out beside the foot of the nose is drawn by eye, within a few
//! millimetres of a man's in anatomy texts.
//!
//! Places are in millimetres from the base of the skull with the head
//! upright: how far forward, and how far up. What the rest of the crate gets
//! is in body heights, as the figure's own places are.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::profile::Place;

/// A millimetre, in body heights.
pub(crate) const MM: f64 = 1.0 / 1750.0;

/// The round of the crown and of the back of the jaw: centre and radius.
const CROWN: (Place, f64) = ((28.0, 73.5), 98.0);
const JAW: (Place, f64) = ((63.0, -8.75), 63.0);
/// Where the crown's round ends: at the hairline, and at the back, where a
/// line down to the jaw's touches both.
const HAIRLINE: f64 = 28.0 * PI / 180.0;
const NAPE: f64 = 226.1 * PI / 180.0;

/// The face from the hairline down to under the chin, where it slopes down to
/// the throat. Drawn level there, the chin met the throat square, and the skin
/// in that corner, a light point held between two hard pulls, tore as a punch
/// threw the head back (8 of the 27 tears of 100 random fights).
const FACE: [Place; 41] = [
    (114.5, 119.5),
    (119.2, 104.0),
    (121.8, 90.0),
    (123.0, 78.0),
    // The brow, and the root of the nose under it.
    BROW,
    (123.0, 62.0),
    (120.4, 56.0),
    (118.2, 51.6),
    SELLION,
    (119.4, 43.0),
    (123.6, 36.5),
    (128.8, 29.0),
    (133.8, 21.6),
    (138.2, 15.6),
    (141.8, 11.2),
    NOSE_TIP,
    (142.8, 2.6),
    (139.8, -0.4),
    (135.4, -1.6),
    (130.6, -1.4),
    SUBNASALE,
    // The lips, with the mouth between them.
    (126.6, -6.4),
    (127.6, -10.8),
    (129.8, -14.6),
    (130.6, -18.4),
    (129.2, -22.0),
    MOUTH,
    (127.6, -27.0),
    (128.8, -30.6),
    (127.4, -35.0),
    (123.8, -39.4),
    (122.0, -44.0),
    // The chin.
    (122.8, -49.0),
    (124.6, -54.0),
    CHIN,
    (121.4, -65.0),
    (116.4, -69.0),
    MENTON,
    // Under the chin, down to the throat.
    (99.0, -74.6),
    (87.0, -79.6),
    (75.0, -86.0),
];
const BROW: Place = (123.8, 69.0);
const SELLION: Place = (117.6, 48.0);
const NOSE_TIP: Place = (143.8, 6.4);
const SUBNASALE: Place = (127.4, -2.6);
const MOUTH: Place = (126.0, -24.5);
const CHIN: Place = (124.0, -60.4);
const MENTON: Place = (109.0, -71.6);

/// Where the mesh of the head's skin has a point whatever its spacing: the
/// turns of the face's outline, which lie about as far apart as the mesh's
/// points do. Spaced evenly, those would miss the nose or cut it off; and
/// without one on the brow, the straight edge past it ran 3 mm in front of the
/// bone, which a fist pressing there bared.
const TURNS: [Place; 6] = [BROW, SELLION, NOSE_TIP, SUBNASALE, MOUTH, CHIN];

/// How many straight pieces each stretch of `FACE` between two of its places
/// is drawn with.
const FINE: usize = 4;

/// A ball that holds the whole head: past `FAR` outside it, how far off the
/// head lies changes nothing the figure is built from.
const BALL: (Place, f64) = ((40.0, 45.0), 138.0);
const FAR: f64 = 70.0;

/// The middle of the head: between the middles of its two rounds.
pub(crate) fn middle() -> Place {
    let ((crown, _), (jaw, _)) = (CROWN, JAW);
    in_heights(((crown.0 + jaw.0) * 0.5, (crown.1 + jaw.1) * 0.5))
}

fn in_heights(place: Place) -> Place {
    (place.0 * MM, place.1 * MM)
}

fn round((centre, radius): (Place, f64), angle: f64) -> Place {
    (
        centre.0 + radius * libm::cos(angle),
        centre.1 + radius * libm::sin(angle),
    )
}

/// The outline of the head, closed, counterclockwise from the hairline over
/// the crown: a smooth line through `FACE` (Catmull and Rom's spline) and the
/// two rounds.
pub(crate) fn outline() -> &'static [Place] {
    static OUTLINE: OnceLock<Vec<Place>> = OnceLock::new();
    OUTLINE.get_or_init(|| {
        let arc = |ball, from: f64, to: f64, count: usize| {
            (0..count).map(move |k| round(ball, from + (to - from) * k as f64 / count as f64))
        };
        let mut places: Vec<Place> = arc(CROWN, HAIRLINE, NAPE, 60).collect();
        places.extend(arc(JAW, NAPE, 250.0 * PI / 180.0, 8));
        // Up the face, from under the chin.
        let mut face: Vec<Place> = Vec::with_capacity(FACE.len() * FINE);
        let last = FACE.len() - 1;
        for k in 0..last {
            let ends = [k.saturating_sub(1), k, k + 1, (k + 2).min(last)].map(|at| FACE[at]);
            face.extend((0..FINE).map(|step| between(ends, step as f64 / FINE as f64)));
        }
        places.extend(face.iter().skip(1).rev());
        places.into_iter().map(in_heights).collect()
    })
}

/// The place `t` of the way from the second of `ends` to the third on a smooth
/// line through all four.
pub(crate) fn between(ends: [Place; 4], t: f64) -> Place {
    let along = |[a, b, c, d]: [f64; 4]| {
        0.5 * (2.0 * b
            + (c - a) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
            + (3.0 * b - a - 3.0 * c + d) * t * t * t)
    };
    (along(ends.map(|end| end.0)), along(ends.map(|end| end.1)))
}

/// The turns of the face's outline the skin's mesh has a point at (`TURNS`),
/// down the face.
pub(crate) fn turns() -> [Place; 6] {
    TURNS.map(in_heights)
}

/// How far `p` lies outside the head; negative inside (Inigo Quilez's
/// distance to a polygon).
pub(crate) fn distance(p: Place) -> f64 {
    let (centre, radius) = (in_heights(BALL.0), BALL.1 * MM);
    let off = libm::hypot(p.0 - centre.0, p.1 - centre.1) - radius;
    if off > FAR * MM {
        return off;
    }
    let outline = outline();
    let mut nearest = f64::INFINITY;
    let mut inside = false;
    let mut from = outline[outline.len() - 1];
    for &to in outline {
        let (edge, off) = ((to.0 - from.0, to.1 - from.1), (p.0 - from.0, p.1 - from.1));
        let long = edge.0 * edge.0 + edge.1 * edge.1;
        let t = ((off.0 * edge.0 + off.1 * edge.1) / long.max(1.0e-18)).clamp(0.0, 1.0);
        let gap = (off.0 - edge.0 * t, off.1 - edge.1 * t);
        nearest = nearest.min(gap.0 * gap.0 + gap.1 * gap.1);
        if (from.1 > p.1) != (to.1 > p.1)
            && p.0 < from.0 + (p.1 - from.1) / (to.1 - from.1) * edge.0
        {
            inside = !inside;
        }
        from = to;
    }
    let gap = nearest.sqrt();
    if inside {
        -gap
    } else {
        gap
    }
}

/// How thick the flesh over the skull is (living men measured by ultrasound,
/// De Greef et al. 2006, doi:10.1016/j.forsciint.2006.02.034; Stephan and
/// Simpson 2008): the scalp and the forehead about 6 mm, the root of the nose
/// 7, the upper lip 12, the chin 11, under the chin 7.5, and over the angle of
/// the jaw about 14.
const SCALP: f64 = 6.0;
const UNDER_CHIN: f64 = 7.5;
const JAW_ANGLE: f64 = 14.0;
/// Where the jaw's joint sits: just in front of the ear, a centimetre or so
/// in front of the ear's opening (anatomy texts), which lies a little behind
/// the middle of the head's length.
const JAW_JOINT: Place = (14.0, 15.75);

/// The skull seen from the side under the head's flesh: the cranium, the
/// face, and the jaw held clenched to it, as a boxer's is behind a
/// mouthguard, as places round its outline, counterclockwise. It follows the
/// head in, as deep as the flesh over each part of a real skull lies. Only
/// the upper half of the nose is bone: under its end the skull falls back
/// round the opening of the nose, and what stands out there is gristle.
pub(crate) fn skull() -> Vec<Place> {
    let mut places: Vec<Place> = Vec::new();
    // Over the forehead and the crown to the back of the head.
    let (front, back) = (0.50, 3.85);
    let arcs = 16;
    for k in 0..=arcs {
        let angle = front + (back - front) * k as f64 / arcs as f64;
        places.push(round((CROWN.0, CROWN.1 - SCALP), angle));
    }
    // Under the back of the skull to the bone behind the ear, up in front of
    // it to the jaw's joint, and down the back of the jaw to its angle.
    places.extend([
        (-21.0, -1.75),
        (-7.0, -7.0),
        (7.0, 7.0),
        JAW_JOINT,
        (17.5, -3.5),
    ]);
    // Along the jaw's lower edge from its angle, the flesh thinning.
    let (angle, under) = (-2.60, -PI / 2.0);
    let jaw_arcs = 5;
    for k in 0..=jaw_arcs {
        let share = k as f64 / jaw_arcs as f64;
        let flesh = JAW_ANGLE + (UNDER_CHIN - JAW_ANGLE) * share;
        places.push(round(
            (JAW.0, JAW.1 - flesh),
            angle + (under - angle) * share,
        ));
    }
    places.extend([
        (84.0, -64.6),
        (100.0, -64.4),
        // The chin, and the teeth behind the lips.
        (108.4, -62.0),
        (113.4, -55.6),
        (111.4, -47.0),
        (111.0, -41.0),
        (115.0, -32.0),
        (116.4, -24.5),
        (115.6, -15.0),
        (114.4, -7.0),
        // The spine of bone under the nose, its opening, and its bones.
        (116.4, 0.6),
        (111.0, 7.0),
        (111.0, 16.0),
        (115.0, 27.0),
        (121.8, 32.6),
        (116.8, 40.4),
        // Its root and the brow.
        (111.0, 50.2),
        (116.4, 61.0),
        (117.2, 71.0),
        (116.2, 84.0),
        (114.2, 97.0),
        (111.8, 108.0),
    ]);
    places.into_iter().map(in_heights).collect()
}

/// What a drawing shows on the skull besides its outline, so it reads as a
/// skull seen from the side: its hollows, the eye socket and the ear's
/// opening; and its lines, the edge of the jaw against the skull from the
/// front teeth back along them and up to its joint in front of the ear, the
/// teeth, and the cheekbone's arch. The simulation does nothing with them.
pub(crate) fn skull_marks() -> (Vec<Vec<Place>>, Vec<Vec<Place>>) {
    let ring = |centre: Place, radii: Place, count: usize| -> Vec<Place> {
        (0..=count)
            .map(|k| {
                let angle = 2.0 * PI * k as f64 / count as f64;
                (
                    centre.0 + radii.0 * libm::cos(angle),
                    centre.1 + radii.1 * libm::sin(angle),
                )
            })
            .collect()
    };
    let hollows = vec![
        ring((97.0, 48.0), (11.5, 14.5), 12),
        ring((6.0, 22.0), (3.7, 3.7), 8),
    ];
    // The jaw's upper edge: along the teeth, up the front of its branch to
    // the tip the chewing muscle pulls on, and through the notch behind it to
    // the head that sits in the joint.
    let mut lines = vec![vec![
        (115.6, -24.5),
        (94.0, -26.4),
        (70.0, -24.5),
        (56.0, -4.0),
        (46.0, 16.0),
        (34.0, 12.0),
        (22.0, 16.8),
        JAW_JOINT,
    ]];
    // The teeth, upper and lower, each a short stroke across the line where
    // they meet.
    for k in 0..6 {
        let x = 113.0 - 7.4 * k as f64;
        lines.push(vec![(x, -20.0), (x, -29.0)]);
    }
    // The cheekbone's arch, from under the socket back to the ear.
    lines.push(vec![(88.0, 32.0), (60.0, 28.0), (24.5, 27.0)]);
    let placed = |marks: Vec<Vec<Place>>| -> Vec<Vec<Place>> {
        marks
            .into_iter()
            .map(|mark| mark.into_iter().map(in_heights).collect())
            .collect()
    };
    (placed(hollows), placed(lines))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The face has the measurements of the men it is drawn from: the root of
    /// the nose 122.7 mm above the chin's underside, the nose 52.0 long and
    /// 21.1 deep, the head 197.3 long from the brow to the back.
    #[test]
    fn the_face_measures_as_mens_do() {
        let face = SELLION.1 - MENTON.1;
        let nose = SELLION.1 - SUBNASALE.1;
        let deep = libm::hypot(NOSE_TIP.0 - SUBNASALE.0, NOSE_TIP.1 - SUBNASALE.1);
        let head = BROW.0 - (CROWN.0 .0 - CROWN.1);
        for (name, drawn, measured) in [
            ("the face", face, 122.7),
            ("the nose's length", nose, 52.0),
            ("the nose's depth", deep, 21.1),
            ("the head", head, 197.3),
        ] {
            assert!(
                (drawn - measured).abs() < 4.5,
                "{name} is {drawn:.1} mm, men's {measured}"
            );
        }
    }

    /// The outline is one line that never crosses itself, and the distance
    /// tells its inside from its outside.
    #[test]
    fn the_head_is_one_simple_shape() {
        let outline = outline();
        let count = outline.len();
        let cross =
            |a: Place, b: Place, c: Place| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        for i in 0..count {
            for j in i + 2..count {
                if (j + 1) % count == i {
                    continue;
                }
                let (a, b) = (outline[i], outline[i + 1]);
                let (c, d) = (outline[j], outline[(j + 1) % count]);
                let apart = cross(a, b, c) * cross(a, b, d) >= 0.0
                    || cross(c, d, a) * cross(c, d, b) >= 0.0;
                assert!(apart, "the outline crosses itself at {i} and {j}");
            }
        }
        let at = |x: f64, y: f64| distance(in_heights((x, y))) / MM;
        assert!(at(60.0, 40.0) < -40.0, "the middle of the head is inside");
        assert!(at(140.0, 5.0) < 0.0, "the nose is part of it");
        assert!(at(140.0, -12.0) > 5.0, "under the nose is outside");
        assert!(at(300.0, 40.0) > 100.0, "far in front of it is outside");
        for turn in turns() {
            assert!(distance(turn).abs() < 0.1 * MM, "{turn:?} lies on it");
        }
    }

    /// The skull lies inside the head, as deep under it as the flesh over a
    /// real one is thick: nowhere less than 3 mm, over the forehead and the
    /// crown 5 to 8, and over the chin and the lips 8 to 15.
    #[test]
    fn the_skull_lies_under_flesh_as_thick_as_mens() {
        for place in skull() {
            let deep = -distance(place) / MM;
            let (x, y) = (place.0 / MM, place.1 / MM);
            assert!(deep > 3.0, "{deep:.1} mm of flesh at ({x:.0}, {y:.0})");
            if y > 60.0 {
                assert!((5.0..8.0).contains(&deep), "{deep:.1} at ({x:.0}, {y:.0})");
            }
            if x > 105.0 && (-58.0..-5.0).contains(&y) {
                assert!((8.0..15.0).contains(&deep), "{deep:.1} at ({x:.0}, {y:.0})");
            }
        }
    }
}
