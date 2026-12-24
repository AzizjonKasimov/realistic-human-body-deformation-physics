//! The boxers' faces: the eye, the brow, the ear, the lips, the hair, and the
//! beard, painted on the skin of the head, and the head's smooth outline.
//!
//! The head has its real shape in the simulation (`crate::face`): its skin has
//! points at the root and the tip of the nose, at the mouth, and at the chin,
//! about 3 cm apart as everywhere on a body, and a fist meets them there. The
//! face drawn on it is finer than that. Between two of those points the
//! outline is drawn along the head's own curve, which bulges past the straight
//! edge of the mesh by the lips, the ball of the nose, or the round of the
//! crown, 5 mm at the most; and what is painted is cut out of the skin's
//! triangles once for each mesh, as the clothes are (`clothes.rs`), so that it
//! moves, stretches, and is squashed with the skin under it, and is gone where
//! the skin is torn. Such a fine drawing on a coarse body is how films and
//! games draw soft bodies (Mueller and Gross 2004, "Interactive virtual
//! materials"). It weighs nothing and changes nothing in a fight.
//!
//! Places on the head are in millimetres, as `crate::face`'s.

use super::clothes::clip;
use super::*;
use crate::face::{self, MM};

type Place = (f64, f64);

/// How a boxer wears his hair and his beard.
#[derive(Clone, Copy)]
struct Look {
    /// The colour of his hair, his brows, and his beard.
    hair: (u8, u8, u8),
    /// Whether he has hair on his head, and how far it stands off, in
    /// millimetres.
    head: Option<f64>,
    /// How thick his beard is, from 0 to 1.
    beard: f32,
}

/// The two boxers' looks, by body: one with short dark hair and one with a
/// shaved head and a beard, told apart at a glance, small on a phone too.
fn look_of(body: u8) -> Look {
    if body == 0 {
        Look {
            hair: (40, 28, 24),
            head: Some(4.5),
            beard: 0.0,
        }
    } else {
        Look {
            hair: (62, 40, 31),
            head: None,
            beard: 0.74,
        }
    }
}

/// How near the head's outline, in millimetres, an edge of its skin must end to
/// be drawn along it: past that the skin is the neck's.
const ON_THE_OUTLINE: f64 = 4.0;
/// The lowest place of the skin the face is painted on, under the chin.
const LOWEST: f64 = -125.0;

/// A triangle of paint: its corners on the head and the colour at each.
#[derive(Clone, Copy)]
struct Paint {
    at: [Place; 3],
    colour: [Color; 3],
}

/// Paint in layers, each over those before it.
#[derive(Default)]
struct Painter(Vec<Paint>);

impl Painter {
    /// The inside of `outline`.
    fn fill(&mut self, outline: &[Place], colour: Color) {
        let places: Vec<rp::Vec2> = outline.iter().map(|&(x, y)| rp::Vec2 { x, y }).collect();
        for corners in crate::simulation::fill_outline(&places) {
            self.0.push(Paint {
                at: corners.map(|corner| outline[corner as usize]),
                colour: [colour; 3],
            });
        }
    }

    /// A soft patch round `centre`, `radii` long and high and turned by `turn`,
    /// fading from `colour` to nothing at its rim.
    fn soft(&mut self, centre: Place, radii: Place, turn: f64, colour: Color) {
        const ROUND: usize = 10;
        let rim = |k: usize| {
            let angle = std::f64::consts::TAU * k as f64 / ROUND as f64;
            let (x, y) = (radii.0 * angle.cos(), radii.1 * angle.sin());
            (
                centre.0 + x * turn.cos() - y * turn.sin(),
                centre.1 + x * turn.sin() + y * turn.cos(),
            )
        };
        let clear = with_alpha(colour, 0.0);
        for k in 0..ROUND {
            self.0.push(Paint {
                at: [centre, rim(k), rim(k + 1)],
                colour: [colour, clear, clear],
            });
        }
    }

    /// A band beside `line`, reaching `off` from it, fading from `colour` at the
    /// line to nothing, and to nothing at the line's beginning.
    fn band(&mut self, line: &[Place], off: Place, colour: Color) {
        let clear = with_alpha(colour, 0.0);
        let last = (line.len() - 1) as f32;
        let at_line = |k: usize| with_alpha(colour, colour.a * (3.0 * k as f32 / last).min(1.0));
        for (k, ends) in line.windows(2).enumerate() {
            let (a, b) = (ends[0], ends[1]);
            let (from, to) = (at_line(k), at_line(k + 1));
            let (c, d) = ((a.0 + off.0, a.1 + off.1), (b.0 + off.0, b.1 + off.1));
            self.0.push(Paint {
                at: [a, b, d],
                colour: [from, to, clear],
            });
            self.0.push(Paint {
                at: [a, d, c],
                colour: [from, clear, clear],
            });
        }
    }

    /// A line through `line`, thinning toward its ends when `tapered`.
    fn stroke(&mut self, line: &[Place], wide: f64, colour: Color, tapered: bool) {
        let last = line.len() - 1;
        let sides: Vec<[Place; 2]> = (0..=last)
            .map(|k| {
                let (from, to) = (line[k.saturating_sub(1)], line[(k + 1).min(last)]);
                let way = (to.0 - from.0, to.1 - from.1);
                let long = way.0.hypot(way.1).max(1.0e-9);
                let at = k as f64 / last as f64;
                let share = if tapered {
                    0.35 + 0.65 * (4.0 * at * (1.0 - at)).sqrt()
                } else {
                    1.0
                };
                let half = wide * 0.5 * share / long;
                let (x, y) = line[k];
                [
                    (x - way.1 * half, y + way.0 * half),
                    (x + way.1 * half, y - way.0 * half),
                ]
            })
            .collect();
        for ends in sides.windows(2) {
            let ([a, b], [c, d]) = (ends[0], ends[1]);
            for at in [[a, b, d], [a, d, c]] {
                self.0.push(Paint {
                    at,
                    colour: [colour; 3],
                });
            }
        }
    }
}

/// A smooth line through `places` (Catmull and Rom's spline).
fn curve(places: &[Place]) -> Vec<Place> {
    const FINE: usize = 3;
    let last = places.len() - 1;
    let mut line = Vec::with_capacity(last * FINE + 1);
    for k in 0..last {
        let ends = [k.saturating_sub(1), k, k + 1, (k + 2).min(last)].map(|at| places[at]);
        line.extend((0..FINE).map(|step| face::between(ends, step as f64 / FINE as f64)));
    }
    line.push(places[last]);
    line
}

/// Where the hair ends on the head: from the hairline over the temple, down in
/// front of the ear, round it, and back to the nape.
const HAIR_ENDS: [Place; 20] = [
    (118.0, 119.5),
    (105.0, 115.5),
    (95.0, 106.0),
    (89.0, 93.0),
    (82.0, 81.0),
    (68.0, 75.5),
    (56.0, 70.0),
    (47.5, 58.0),
    (44.0, 42.0),
    (41.5, 27.0),
    (35.0, 30.0),
    (32.0, 48.0),
    (26.0, 61.0),
    (12.0, 65.0),
    (-3.0, 57.0),
    (-9.0, 41.0),
    (-12.0, 21.0),
    (-20.0, 3.0),
    (-36.0, -10.0),
    (-66.0, -16.0),
];

/// What is painted on the left boxer's head at `at`, a place on it, with his eye
/// open: the colour, as thick as its alpha. For a picture of him outside the
/// simulation (`picture.rs`).
pub(super) fn painted_at(at: Place) -> Color {
    static PAINT: std::sync::OnceLock<Vec<Paint>> = std::sync::OnceLock::new();
    let paint = PAINT.get_or_init(|| {
        let mut paint = drawing(look_of(0), &Palette::default());
        paint.always.0.append(&mut paint.open.0);
        paint.always.0
    });
    let mut laid = Color::new(0.0, 0.0, 0.0, 0.0);
    for piece in paint {
        let [a, b, c] = piece.at;
        let cross =
            |p: Place, q: Place, r: Place| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
        let whole = cross(a, b, c);
        if whole.abs() < 1.0e-9 {
            continue;
        }
        let weights = [
            cross(b, c, at) / whole,
            cross(c, a, at) / whole,
            cross(a, b, at) / whole,
        ];
        if weights.iter().any(|&weight| weight < 0.0) {
            continue;
        }
        let of = |channel: fn(&Color) -> f32| -> f32 {
            (weights.iter().zip(&piece.colour))
                .map(|(&weight, colour)| weight as f32 * channel(colour))
                .sum()
        };
        let over = Color::new(of(|c| c.r), of(|c| c.g), of(|c| c.b), of(|c| c.a));
        let under = laid.a * (1.0 - over.a);
        let thick = over.a + under;
        if thick > 0.0 {
            let mixed =
                |over_one: f32, laid_one: f32| (over_one * over.a + laid_one * under) / thick;
            laid = Color::new(
                mixed(over.r, laid.r),
                mixed(over.g, laid.g),
                mixed(over.b, laid.b),
                thick,
            );
        }
    }
    laid
}

/// Everything painted on the head: what is always there, and the eye open, with
/// a heavy lid, and shut.
struct Drawing {
    always: Painter,
    open: Painter,
    heavy: Painter,
    shut: Painter,
}

fn drawing(look: Look, palette: &Palette) -> Drawing {
    let mut face = Painter::default();
    let tint = |(r, g, b): (u8, u8, u8), alpha: f32| with_alpha(rgba(r, g, b, 255), alpha);
    let shade = |alpha: f32| with_alpha(palette.skin_shade, alpha);
    let line = |alpha: f32| with_alpha(palette.skin_outline, alpha);
    let hair = |alpha: f32| tint(look.hair, alpha);

    // The hollow of the eye, the cheek over the cheekbone and under it, and
    // the shadow the jaw throws on the neck.
    face.soft((97.0, 51.0), (30.0, 21.0), 0.0, shade(0.55));
    face.soft((80.0, 8.0), (32.0, 18.0), 0.5, tint((226, 174, 146), 0.30));
    face.soft((80.0, -12.0), (36.0, 14.0), 0.32, shade(0.15));
    let under_jaw = curve(&[
        (16.0, -30.0),
        (26.0, -52.0),
        (44.0, -67.0),
        (66.0, -72.4),
        (110.0, -72.0),
    ]);
    face.band(&under_jaw, (-8.0, -30.0), shade(0.50));

    if look.beard > 0.0 {
        // From in front of the ear along the cheek and round the mouth, and
        // down past the jaw's edge; a little of it past its edge on the cheek.
        let edge = curve(&[
            (40.0, 30.0),
            (45.0, 9.0),
            (52.0, -9.0),
            (66.0, -19.0),
            (86.0, -21.0),
            (99.0, -22.0),
            (104.0, -13.0),
            (113.0, -6.4),
            (134.0, -4.0),
        ]);
        let mut beard = edge.clone();
        beard.extend([
            (142.0, -24.0),
            (136.0, -62.0),
            (112.0, -78.0),
            (64.0, -76.0),
            (40.0, -66.0),
            (26.0, -48.0),
            (27.0, -10.0),
            (33.0, 28.0),
        ]);
        face.fill(&beard, hair(look.beard));
        face.band(&edge, (3.0, 6.0), hair(look.beard * 0.45));
    }

    if look.head.is_some() {
        let mut cut = curve(&HAIR_ENDS);
        // Round outside the crown, which the skin's own edge cuts off.
        cut.extend((0..=16).map(|k| {
            let angle = (218.0 - (218.0 - 24.0) * k as f64 / 16.0).to_radians();
            (28.0 + 112.0 * angle.cos(), 73.5 + 112.0 * angle.sin())
        }));
        face.fill(&cut, hair(0.96));
        face.soft(
            (46.0, 142.0),
            (80.0, 30.0),
            -0.16,
            tint((126, 104, 94), 0.34),
        );
    }

    // The ear.
    let ear = curve(&[
        (30.0, 44.0),
        (28.0, 56.0),
        (18.0, 62.0),
        (6.0, 59.5),
        (-1.0, 49.0),
        (0.0, 35.0),
        (5.0, 22.0),
        (9.0, 9.0),
        (16.0, 0.0),
        (24.0, 1.0),
        (28.0, 10.0),
        (28.5, 26.0),
        (30.0, 44.0),
    ]);
    face.fill(&ear[1..], with_alpha(palette.skin_light, 1.0));
    face.soft((19.0, 27.0), (10.0, 14.0), 0.0, shade(0.95));
    let fold = curve(&[
        (24.0, 48.0),
        (16.0, 53.5),
        (7.5, 48.0),
        (7.0, 36.0),
        (12.0, 24.0),
    ]);
    face.stroke(&fold, 2.8, shade(0.62), true);
    face.stroke(&ear, 2.2, line(0.80), false);

    // The wing of the nose and its opening.
    let wing = curve(&[(118.0, 15.0), (113.4, 8.0), (114.6, 1.0), (120.4, -1.8)]);
    face.stroke(&wing, 2.6, shade(0.78), true);
    face.fill(
        &curve(&[
            (124.6, 0.6),
            (128.0, 3.8),
            (133.6, 4.2),
            (134.6, 2.4),
            (129.6, 0.4),
            (124.6, 0.6),
        ])[1..],
        tint((58, 28, 25), 0.88),
    );

    // The lips, and the mouth between them.
    let lip = curve(&[
        (103.0, -25.6),
        (114.0, -19.6),
        (123.0, -13.6),
        (134.0, -14.6),
    ]);
    let mut upper = lip;
    upper.extend([(134.0, -24.5), (126.0, -24.6), (114.0, -25.2)]);
    face.fill(&upper, tint((150, 80, 70), 0.46));
    let lip = curve(&[
        (103.0, -25.6),
        (112.0, -31.6),
        (121.0, -35.4),
        (133.0, -35.0),
    ]);
    let mut lower = lip;
    lower.extend([(134.0, -24.5), (126.0, -24.4), (114.0, -25.0)]);
    face.fill(&lower, tint((164, 92, 80), 0.46));
    let mouth = curve(&[
        (132.0, -24.4),
        (115.0, -25.0),
        (105.0, -26.4),
        (100.4, -28.8),
    ]);
    face.stroke(&mouth, 2.8, tint((70, 31, 29), 0.95), true);

    let brow = curve(&[
        (122.4, 60.6),
        (113.0, 67.0),
        (99.0, 69.6),
        (84.0, 67.6),
        (75.0, 61.4),
        (86.0, 61.0),
        (99.0, 62.0),
        (111.0, 59.0),
        (119.6, 54.6),
        (122.4, 60.6),
    ]);
    face.fill(&brow[1..], hair(0.95));

    let dark = tint((33, 20, 18), 1.0);
    // The eye with its lids `wide` of the way open: the white, the iris and the
    // pupil, which seen from the side stand narrow at its front, and the lids.
    let eye = |wide: f64| -> Painter {
        let mut eye = Painter::default();
        let (top, bottom) = (8.6 * wide, 5.0 * (0.4 + 0.6 * wide));
        let upper = curve(&[
            (85.0, 44.6),
            (91.0, 44.6 + top * 0.62),
            (99.0, 44.6 + top),
            (106.0, 44.6 + top * 0.92),
            (109.4, 44.6 + top * 0.42),
        ]);
        let lower = curve(&[
            (109.4, 44.6 + top * 0.42),
            (108.6, 44.6 - bottom * 0.5),
            (104.0, 44.6 - bottom),
            (95.0, 44.6 - bottom * 0.92),
            (85.0, 44.6),
        ]);
        let mut white = upper.clone();
        white.extend_from_slice(&lower[1..lower.len() - 1]);
        eye.fill(&white, tint((234, 228, 218), 1.0));
        let ball = |centre: Place, radii: Place| -> Vec<Place> {
            (0..12)
                .map(|k| {
                    let angle = std::f64::consts::TAU * k as f64 / 12.0;
                    let (x, y) = (radii.0 * angle.cos(), radii.1 * angle.sin());
                    // Cut off by the lids.
                    let y = (centre.1 + y).clamp(44.6 - bottom * 0.95, 44.6 + top * 0.95);
                    (centre.0 + x, y)
                })
                .collect()
        };
        eye.fill(&ball((104.8, 46.0), (4.4, 6.0)), tint((74, 48, 32), 1.0));
        eye.fill(&ball((106.2, 46.0), (2.3, 3.5)), tint((14, 10, 10), 1.0));
        let mut lid = vec![(81.6, 43.2)];
        lid.extend(upper.iter().map(|at| (at.0, at.1 + 0.8)));
        eye.stroke(&lid, 3.6, dark, true);
        eye.stroke(&lower, 1.6, line(0.62), true);
        eye
    };
    let open = eye(1.0);
    let heavy = eye(0.42);
    let mut shut = Painter::default();
    let closed = curve(&[(83.0, 45.6), (91.0, 42.0), (100.0, 41.0), (109.0, 43.2)]);
    shut.stroke(&closed, 3.6, dark, true);
    let crease = curve(&[(86.0, 50.0), (96.0, 52.4), (106.0, 50.6)]);
    shut.stroke(&crease, 1.8, shade(0.7), true);

    Drawing {
        always: face,
        open,
        heavy,
        shut,
    }
}

/// A corner of paint on the skin: weights on three of its points, which may
/// reach a little past their triangle where the outline bulges past it.
struct Corner {
    on: [usize; 3],
    weights: [f32; 3],
    colour: Color,
}

impl Corner {
    fn place(&self, points: &[rp::Point]) -> Vec2 {
        let at = |k: usize| to_mq(points[self.on[k]].position) * self.weights[k];
        at(0) + at(1) + at(2)
    }
}

/// Paint cut to the skin: each piece's corners, and the skin's triangle it lies
/// on (`World::triangles`), with the outline's spring it reaches past, if one.
#[derive(Default)]
struct Coat {
    corners: Vec<Corner>,
    pieces: Vec<([u16; 3], usize, usize)>,
}

/// The most pieces drawn at once: macroquad takes 5,000 indices in one call and
/// leaves out the rest.
const PIECES_AT_ONCE: usize = 1600;

/// A stretch of skin that takes paint: one triangle of it, or a strip between
/// one's edge and the head's outline past it.
struct Stretch {
    on: [usize; 3],
    /// Where the triangle's corners lie on the head.
    home: [Place; 3],
    /// Its corners, as weights on the triangle's.
    corners: Vec<[f64; 3]>,
    triangle: usize,
    spring: usize,
}

impl Stretch {
    fn at(&self, weights: &[f64; 3]) -> Place {
        (0..3).fold((0.0, 0.0), |sum, k| {
            (
                sum.0 + weights[k] * self.home[k].0,
                sum.1 + weights[k] * self.home[k].1,
            )
        })
    }
}

impl Coat {
    /// Lays `paint` on `skin`, each triangle of paint cut along the edges of
    /// the skin's.
    fn lay(&mut self, paint: &Painter, skin: &[Stretch]) {
        let boxes: Vec<[f64; 4]> = skin
            .iter()
            .map(|stretch| around(stretch.corners.iter().map(|corner| stretch.at(corner))))
            .collect();
        for paint in &paint.0 {
            let [a, b, c] = paint.at;
            let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if area.abs() < 1.0e-6 {
                continue;
            }
            // How much of each corner's colour a place has: its weights on the
            // paint's own triangle.
            let share = |at: Place, from: Place, to: Place| {
                ((to.0 - from.0) * (at.1 - from.1) - (to.1 - from.1) * (at.0 - from.0)) / area
            };
            let shares = |at: Place| [share(at, b, c), share(at, c, a), share(at, a, b)];
            let own = around([a, b, c].into_iter());
            for (stretch, near) in skin.iter().zip(&boxes) {
                if own[0] > near[1] || near[0] > own[1] || own[2] > near[3] || near[2] > own[3] {
                    continue;
                }
                let mut held = stretch.corners.clone();
                for edge in 0..3 {
                    held = clip(&held, |weights| shares(stretch.at(weights))[edge]);
                }
                if held.len() < 3 || self.corners.len() + held.len() > u16::MAX as usize {
                    continue;
                }
                let first = self.corners.len();
                for weights in &held {
                    let part = shares(stretch.at(weights)).map(|part| part.clamp(0.0, 1.0) as f32);
                    let blend = |of: fn(&Color) -> f32| -> f32 {
                        (0..3).map(|k| part[k] * of(&paint.colour[k])).sum()
                    };
                    self.corners.push(Corner {
                        on: stretch.on,
                        weights: weights.map(|weight| weight as f32),
                        colour: Color::new(
                            blend(|c| c.r),
                            blend(|c| c.g),
                            blend(|c| c.b),
                            blend(|c| c.a),
                        ),
                    });
                }
                for k in 2..held.len() {
                    let piece = [first, first + k - 1, first + k].map(|corner| corner as u16);
                    self.pieces.push((piece, stretch.triangle, stretch.spring));
                }
            }
        }
    }

    fn draw(&self, world: &rp::World) {
        let points = world.points();
        for pieces in self.pieces.chunks(PIECES_AT_ONCE) {
            // A piece's corners follow the last one's, so a run of pieces has a
            // run of corners.
            let corners = || pieces.iter().flat_map(|&(piece, ..)| piece);
            let (Some(first), Some(last)) = (corners().min(), corners().max()) else {
                continue;
            };
            let vertices = (self.corners[first as usize..=last as usize].iter())
                .map(|corner| {
                    let at = corner.place(points);
                    Vertex::new(at.x, at.y, 0.0, 0.0, 0.0, corner.colour)
                })
                .collect();
            let indices = (pieces.iter())
                .filter(|&&(_, triangle, spring)| whole(world, triangle, spring))
                .flat_map(|&(piece, ..)| piece.map(|corner| corner - first))
                .collect();
            draw_mesh(&Mesh {
                vertices,
                indices,
                texture: None,
            });
        }
    }
}

/// Whether the skin a piece of paint lies on is whole: its triangle, and the
/// outline's spring it reaches past, if it does.
fn whole(world: &rp::World, triangle: usize, spring: usize) -> bool {
    world.triangle_alive(&world.triangles()[triangle])
        && world
            .springs()
            .get(spring)
            .is_none_or(|spring| !spring.broken)
}

/// The least and the most across and up of `places`.
fn around(places: impl Iterator<Item = Place>) -> [f64; 4] {
    places.fold(
        [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ],
        |[a, b, c, d], (x, y)| [a.min(x), b.max(x), c.min(y), d.max(y)],
    )
}

/// How the head's outline runs past one edge of its skin: places along it, each
/// how far along the edge, and as weights on the edge's two ends and the third
/// corner of its triangle.
pub(super) struct Bend {
    pub(super) on: [usize; 3],
    pub(super) places: Vec<(f32, [f32; 3])>,
}

impl Bend {
    /// Where its place `k` lies now.
    pub(super) fn place(&self, k: usize, points: &[rp::Point]) -> rp::Vec2 {
        let (_, weights) = self.places[k];
        (0..3).fold(rp::Vec2 { x: 0.0, y: 0.0 }, |sum, corner| {
            let at = points[self.on[corner]].position;
            add(sum, scale(at, weights[corner] as f64))
        })
    }
}

/// The face on the skin of one fighter's head, for one mesh.
pub(super) struct Face {
    /// The sheet the head is in.
    pub(super) of: (u8, u8),
    /// By the outline's edges (`SkinRim::edges`): how the head runs past each
    /// that is its own.
    bends: HashMap<usize, Bend>,
    /// The skin past the edges: each strip's corners as `Bend::places` of the
    /// edge, and its triangle and spring.
    past: Vec<(usize, usize, usize)>,
    always: Coat,
    open: Coat,
    heavy: Coat,
    shut: Coat,
}

use std::collections::HashMap;

/// How much each point of the skin is the head's rather than the body's, from 1
/// on the head to 0 down the neck. The head's shading is painted on, so its
/// skin is lit as evenly as the middle of a body and shaded less in from its
/// outline. Shaded as a body's is, by how deep each point lies, the points at
/// the turns of the face drew dark streaks from the nose and the chin across the
/// cheek.
pub(super) fn heads(world: &rp::World, sheets: &[(u8, u8)]) -> Vec<f32> {
    let points = world.points();
    let mut heads = vec![0.0; points.len()];
    for &(body, sheet) in sheets {
        let Some([base, _, up]) = world.head_as_built(body, sheet) else {
            continue;
        };
        let square = (up.x * up.x + up.y * up.y) * MM;
        for (point, head) in points.iter().zip(&mut heads) {
            if (point.body, point.sheet) == (body, sheet) {
                let off = sub(point.home, base);
                let high = (off.x * up.x + off.y * up.y) / square;
                *head = ((high + 130.0) / 60.0).clamp(0.0, 1.0) as f32;
            }
        }
    }
    heads
}

/// The faces of the fighters in `world`, whose sheets of flesh are `sheets`, on
/// the skin's outline `edges`.
pub(super) fn paint_faces(
    world: &rp::World,
    sheets: &[(u8, u8)],
    edges: &[OutlineEdge],
    edge_triangles: &[[usize; 2]],
) -> Vec<Face> {
    (sheets.iter())
        .filter_map(|&(body, sheet)| {
            let axes = world.head_as_built(body, sheet)?;
            Some(paint_face(
                world,
                (body, sheet),
                axes,
                edges,
                edge_triangles,
            ))
        })
        .collect()
}

fn paint_face(
    world: &rp::World,
    of: (u8, u8),
    [base, forward, up]: [rp::Vec2; 3],
    edges: &[OutlineEdge],
    edge_triangles: &[[usize; 2]],
) -> Face {
    let points = world.points();
    let springs = world.springs();
    let look = look_of(of.0);
    let dot = |a: rp::Vec2, b: rp::Vec2| a.x * b.x + a.y * b.y;
    let height = dot(up, up) * MM;
    let on_head = |point: usize| -> Place {
        let off = sub(points[point].home, base);
        (dot(off, forward) / height, dot(off, up) / height)
    };
    let mine = |point: usize| (points[point].body, points[point].sheet) == of;

    let mut skin: Vec<Stretch> = Vec::new();
    for (index, triangle) in world.triangles().iter().enumerate() {
        let on = [triangle.a, triangle.b, triangle.c];
        if triangle.layer != rp::TissueLayer::Skin || !mine(triangle.a) {
            continue;
        }
        let home = on.map(on_head);
        if home.iter().all(|at| at.1 < LOWEST) {
            continue;
        }
        skin.push(Stretch {
            on,
            home,
            corners: triangle.piece().corners().to_vec(),
            triangle: index,
            spring: usize::MAX,
        });
    }

    let outline: Vec<Place> = face::outline()
        .iter()
        .map(|&(x, y)| (x / MM, y / MM))
        .collect();
    let mut bends = HashMap::new();
    let mut past = Vec::new();
    for (index, edge) in edges.iter().enumerate() {
        let spring = springs[edge.spring];
        if !mine(spring.a) {
            continue;
        }
        let on = [spring.a, spring.b, edge.inner_point];
        let home = on.map(on_head);
        let Some(places) = run_past(&outline, home, look) else {
            continue;
        };
        let triangle = edge_triangles[edge.spring][0];
        for k in 1..places.len() {
            let (from, to) = (&places[k - 1], &places[k]);
            let along = |t: f64| [1.0 - t, t, 0.0];
            skin.push(Stretch {
                on,
                home,
                corners: vec![along(from.0), along(to.0), to.1, from.1],
                triangle,
                spring: edge.spring,
            });
            past.push((index, triangle, edge.spring));
        }
        let places = places
            .into_iter()
            .map(|(t, weights)| (t as f32, weights.map(|weight| weight as f32)))
            .collect();
        bends.insert(index, Bend { on, places });
    }
    past.dedup();

    let paint = drawing(look, &Palette::default());
    let coat = |paint: &Painter| {
        let mut coat = Coat::default();
        coat.lay(paint, &skin);
        coat
    };
    Face {
        of,
        bends,
        past,
        always: coat(&paint.always),
        open: coat(&paint.open),
        heavy: coat(&paint.heavy),
        shut: coat(&paint.shut),
    }
}

/// How the head's outline, with the hair on it, runs past an edge of the skin
/// whose ends and whose triangle's third corner lie at `home` on the head: each
/// place how far along the edge and as weights on the three; none where the
/// edge is not the head's.
fn run_past(outline: &[Place], home: [Place; 3], look: Look) -> Option<Vec<(f64, [f64; 3])>> {
    let count = outline.len();
    // The nearest place of the outline: which of its edges, and how far along.
    let nearest = |at: Place| -> (f64, f64) {
        (0..count)
            .map(|k| {
                let (a, b) = (outline[k], outline[(k + 1) % count]);
                let edge = (b.0 - a.0, b.1 - a.1);
                let long = edge.0 * edge.0 + edge.1 * edge.1;
                let off = (at.0 - a.0) * edge.0 + (at.1 - a.1) * edge.1;
                let t = (off / long.max(1.0e-12)).clamp(0.0, 1.0);
                let gap = (at.0 - a.0 - edge.0 * t).hypot(at.1 - a.1 - edge.1 * t);
                (gap, k as f64 + t)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((f64::INFINITY, 0.0))
    };
    let ((gap_a, from), (gap_b, to)) = (nearest(home[0]), nearest(home[1]));
    if gap_a.max(gap_b) > ON_THE_OUTLINE {
        return None;
    }
    // The shorter way round from the one to the other.
    let round = count as f64;
    let way = (to - from + 1.5 * round) % round - 0.5 * round;
    let steps = (way.abs().ceil() as usize).max(1);
    let place = |at: f64| -> Place {
        let at = at.rem_euclid(round);
        let k = (at as usize).min(count - 1);
        let t = at - k as f64;
        let (a, b) = (outline[k], outline[(k + 1) % count]);
        let edge = (b.0 - a.0, b.1 - a.1);
        let long = edge.0.hypot(edge.1).max(1.0e-9);
        let thick = hair_on(look, (a.0 + edge.0 * t, a.1 + edge.1 * t)) / long;
        // The outline runs counterclockwise: outside is to its right.
        (
            a.0 + edge.0 * t + edge.1 * thick,
            a.1 + edge.1 * t - edge.0 * thick,
        )
    };
    let [a, b, c] = home;
    let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    let long = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
    if area.abs() < 1.0 || long < 1.0e-6 {
        return None;
    }
    let places = (0..=steps).map(|k| {
        let at = place(from + way * k as f64 / steps as f64);
        let along = ((at.0 - a.0) * (b.0 - a.0) + (at.1 - a.1) * (b.1 - a.1)) / long;
        // Not past an end of the edge, where the next edge's begins.
        let along = match k {
            0 => 0.0,
            _ if k == steps => 1.0,
            _ => along.clamp(0.0, 1.0),
        };
        let inside = ((b.0 - a.0) * (at.1 - a.1) - (b.1 - a.1) * (at.0 - a.0)) / area;
        if inside >= 0.0 {
            // The outline runs inside the skin's edge there: the edge stays.
            return (along, [1.0 - along, along, 0.0]);
        }
        let second = ((c.0 - a.0) * (at.1 - a.1) - (c.1 - a.1) * (at.0 - a.0)) / -area;
        (along, [1.0 - second - inside, second, inside])
    });
    Some(places.collect())
}

/// How far the hair stands off the head at `at` on its outline, in millimetres.
fn hair_on(look: Look, at: Place) -> f64 {
    let Some(thick) = look.head else {
        return 0.0;
    };
    // Nothing at the hairline and at the nape, whole a few centimetres on.
    let front = if at.0 > 28.0 {
        ((at.1 - 119.0) / 14.0).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let back = ((at.1 + 12.0) / 40.0).clamp(0.0, 1.0);
    thick * front * back
}

impl Face {
    /// How the head runs past the outline's edge `index`, if it is its own.
    pub(super) fn bend(&self, index: usize) -> Option<&Bend> {
        self.bends.get(&index)
    }

    /// The skin between the mesh's straight edges and the head's outline, in the
    /// colours of its edges' ends.
    pub(super) fn draw_skin_past_edges(&self, ctx: &Scene) {
        let points = ctx.world.points();
        let mut mesh = Mesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            texture: None,
        };
        for &(index, triangle, spring) in &self.past {
            if !whole(ctx.world, triangle, spring) {
                continue;
            }
            let Some(bend) = self.bend(index) else {
                continue;
            };
            let [a, b, _] = bend.on;
            let colours = [a, b].map(|point| super::body::skin_colour_at(ctx, point));
            let first = mesh.vertices.len() as u16;
            for (k, &(along, _)) in bend.places.iter().enumerate() {
                let colour = mix(colours[0], colours[1], along);
                let edge = to_mq(points[a].position).lerp(to_mq(points[b].position), along);
                let out = to_mq(bend.place(k, points));
                for at in [edge, out] {
                    mesh.vertices
                        .push(Vertex::new(at.x, at.y, 0.0, 0.0, 0.0, colour));
                }
                if k > 0 {
                    let at = first + 2 * k as u16;
                    mesh.indices
                        .extend([at - 2, at - 1, at + 1, at - 2, at + 1, at]);
                }
            }
        }
        draw_mesh(&mesh);
    }

    /// What is painted on it, the eye as its fighter's is now.
    pub(super) fn draw(&self, ctx: &Scene) {
        self.always.draw(ctx.world);
        let eye = match eye_of(ctx.world, self.of.0 as usize) {
            Eye::Open => &self.open,
            Eye::Heavy => &self.heavy,
            Eye::Shut => &self.shut,
        };
        eye.draw(ctx.world);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Eye {
    Open,
    Heavy,
    Shut,
}

/// How fighter `body` holds its eyes: as what its body goes through has it.
/// Shut while it is out cold, and for a moment after anything strikes its head,
/// as people screw their eyes up; heavy-lidded for a while after a blow that
/// rocked it; and open else.
fn eye_of(world: &rp::World, body: usize) -> Eye {
    if world.knocked_out(body) || world.head_struck_ago(body) < FLINCH {
        Eye::Shut
    } else if world.rocked(body).1.is_some_and(|since| since < DAZED) {
        Eye::Heavy
    } else {
        Eye::Open
    }
}

/// How long, in seconds, a rocked fighter's lids hang.
const DAZED: f64 = 2.5;
/// How long, in seconds, a fighter's eye stays shut after its head is struck:
/// about as long as a blink.
const FLINCH: f64 = 0.25;

#[cfg(test)]
mod tests {
    use super::*;

    fn painted() -> (rp::World, SkinRim) {
        let world = rp::create_side_fighters(rp::Materials::default());
        let rim = SkinRim::of(&world);
        (world, rim)
    }

    /// Both fighters have a face, on the head's skin alone: brows, lips, an ear,
    /// and an eye that opens and shuts, each as light to draw as a few clothes.
    #[test]
    fn both_fighters_have_a_face() {
        let (_, rim) = painted();
        assert_eq!(rim.faces().len(), 2, "one face each");
        for face in rim.faces() {
            assert!(
                face.bends.len() > 12,
                "{} edges of a head",
                face.bends.len()
            );
            for (name, coat) in [
                ("always", &face.always),
                ("open", &face.open),
                ("heavy", &face.heavy),
                ("shut", &face.shut),
            ] {
                assert!(!coat.pieces.is_empty(), "nothing painted: {name}");
            }
            let pieces = face.always.pieces.len() + face.open.pieces.len();
            println!("{pieces} pieces, {} corners", face.always.corners.len());
            assert!(pieces < 3000, "{pieces} pieces a frame");
        }
    }

    /// The head is drawn where its skin is, so that a punch is seen to touch
    /// where it does: past the mesh's straight edges the drawn head bulges less
    /// than the half centimetre a landing may be seen to miss by
    /// (`print_landings_seen`), leaving out the hair standing off it.
    #[test]
    fn the_head_is_drawn_where_its_skin_is() {
        let (world, rim) = painted();
        let points = world.points();
        let mm = 1750.0 / rp::world_frame().height;
        for face in rim.faces() {
            let hair = look_of(face.of.0).head.unwrap_or(0.0);
            for bend in face.bends.values() {
                let [a, b, _] = bend.on.map(|point| points[point].position);
                let way = normalized(sub(b, a), rp::Vec2 { x: 1.0, y: 0.0 });
                for k in 0..bend.places.len() {
                    let off = sub(bend.place(k, points), a);
                    let past = (off.x * way.y - off.y * way.x).abs() * mm;
                    assert!(past < 5.0 + hair, "drawn {past:.1} mm past the skin");
                }
            }
        }
    }

    /// A boxer's eye is open as he stands. A tap on the head shuts it for a
    /// moment, and it opens again; a sledgehammer swung at his head puts him out
    /// cold, his eye shut for good.
    #[test]
    fn the_eye_shuts_as_its_owner_is_struck() {
        use rp::scenarios::{Gesture, Play, Scenario, SCENARIO_WIDTH};
        // The eye on each step of `play`, a gesture, and for a second after it.
        let seen = |play: &str| -> (Vec<Eye>, bool) {
            let gesture = Gesture::parse(play).expect("a gesture");
            let scenario = Scenario::custom(Play::Gesture(gesture));
            let mut world = rp::create_lone_boxer(rp::Materials::default());
            let dt = world.materials().fixed_dt;
            let steps = scenario.frames() + 60;
            let eyes = (0..steps).map(|frame| {
                let input = if frame < scenario.frames() {
                    scenario.input(frame, dt, rp::world_frame())
                } else {
                    rp::InputState::default()
                };
                world.step(dt, &input, SCENARIO_WIDTH);
                eye_of(&world, 0)
            });
            (eyes.collect(), world.knocked_out(0))
        };
        let (tapped, out) = seen("hammer:0.62,0.07:wait=90:down:0.02,0.07/16:up:0.62,0.05/30");
        assert!(!out, "a tap knocked him out");
        assert!(
            tapped[60..90].iter().all(|&eye| eye == Eye::Open),
            "{tapped:?}"
        );
        let shut = tapped.iter().filter(|&&eye| eye == Eye::Shut).count();
        assert!((8..60).contains(&shut), "shut on {shut} steps of a tap");
        assert_ne!(tapped.last(), Some(&Eye::Shut), "it stays shut");
        let (swung, out) =
            seen("hammer:0.62,0.07:wait=90:down:0.02,0.07/12:wait=10:up:0.62,0.05/14");
        assert!(out, "the hammer did not knock him out");
        assert_eq!(swung.last(), Some(&Eye::Shut));
    }
}
