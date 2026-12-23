//! What the fighters wear: shorts, hand wraps, and boots, in a colour for
//! each, so that two of them tell apart at a glance.
//!
//! Only drawn: they lie on the skin as paint would, weigh nothing, and stop
//! no blow. Where they reach is read off where each point of the skin lay on
//! its bones as the fighter was built (`rp::Point::home`), so they move and
//! stretch with the skin. None of that changes as a fighter moves, so they
//! are cut out of the skin once for each mesh, with its outline
//! ([`SkinRim`]), and a frame only puts their corners where the skin is now.

use std::collections::HashMap;

use super::*;
use rp::BonePart;

/// A cloth's darkest shade, at the body's outline, and its lightest, inside.
type Shades = [(u8, u8, u8); 2];

/// The fighters' cloth, by body: the left fighter's blue, the right one's
/// red.
const CLOTH: [Shades; 2] = [
    [(24, 62, 128), (62, 128, 222)],
    [(124, 26, 30), (218, 58, 58)],
];
/// The shorts' waistband and the boots' tops.
const BAND: Shades = [(176, 172, 164), (240, 236, 228)];

/// How far down the thigh the shorts reach, as a share of the way from the
/// hip to the knee.
const HEM: f64 = 0.60;
/// How far up from the hips the shorts reach, along the back and in lengths
/// of the thigh, and where their waistband begins.
const WAIST: f64 = 0.40;
const BAND_BEGINS: f64 = 0.29;
/// Where along the forearm the wraps begin, from the elbow to the wrist:
/// over the wrist, as a boxer's do, and on over the hand.
const WRAP: f64 = 0.80;
/// Where along the shin the boots begin, from the knee to the ankle, and
/// where their top band ends.
const BOOT: f64 = 0.62;
const BOOT_BAND_ENDS: f64 = 0.70;

/// A stretch of a sheet of skin, measured along a line: from `begins` to
/// `ends`, in lengths of the line.
struct Along {
    from: rp::Vec2,
    /// The line's direction, over its length.
    way: rp::Vec2,
    begins: f64,
    ends: f64,
}

impl Along {
    fn new((from, to): (rp::Vec2, rp::Vec2), long: f64, begins: f64, ends: f64) -> Along {
        let way = normalized(sub(to, from), rp::Vec2 { x: 0.0, y: 1.0 });
        Along {
            from,
            way: scale(way, 1.0 / long.max(1.0e-9)),
            begins,
            ends,
        }
    }

    /// Along a bone, from its one end (0) to its other (1).
    fn bone(bone: (rp::Vec2, rp::Vec2), begins: f64, ends: f64) -> Along {
        Along::new(bone, length(sub(bone.1, bone.0)), begins, ends)
    }

    fn at(&self, home: rp::Vec2) -> f64 {
        let to = sub(home, self.from);
        to.x * self.way.x + to.y * self.way.y
    }

    fn holds(&self, at: f64) -> bool {
        self.begins <= at && at <= self.ends
    }
}

/// What sheet `sheet` of fighter `body` wears, each stretch over the ones
/// before it.
fn worn(world: &rp::World, body: u8, sheet: u8) -> Vec<(Along, Shades)> {
    let Some(&cloth) = CLOTH.get(body as usize) else {
        return Vec::new();
    };
    let bone = |part: BonePart| world.bone_as_built(body, sheet, part);
    let all = f64::INFINITY;
    if let Some(thigh) = bone(BonePart::Thigh) {
        return vec![(Along::bone(thigh, -all, HEM), cloth)];
    }
    if let Some(forearm) = bone(BonePart::Forearm) {
        return vec![(Along::bone(forearm, WRAP, all), cloth)];
    }
    if let Some(shin) = bone(BonePart::Shin) {
        return vec![
            (Along::bone(shin, BOOT, all), cloth),
            (Along::bone(shin, BOOT, BOOT_BAND_ENDS), BAND),
        ];
    }
    if let Some(foot) = bone(BonePart::Foot) {
        return vec![(Along::bone(foot, -all, all), cloth)];
    }
    // The trunk: up from the hips along the lower back, whichever way its
    // lowest bone leans, in lengths of the thigh.
    let thigh = world
        .bones()
        .iter()
        .find(|bone| bone.body == body && bone.part == BonePart::Thigh)
        .and_then(|bone| world.bone_as_built(body, bone.sheet, BonePart::Thigh));
    if let (Some((_, hips)), Some((low, high)), Some((hip, knee))) =
        (bone(BonePart::Pelvis), bone(BonePart::Spine), thigh)
    {
        let up = (hips, add(hips, sub(high, low)));
        let long = length(sub(knee, hip));
        return vec![
            (Along::new(up, long, -all, WAIST), cloth),
            (Along::new(up, long, BAND_BEGINS, WAIST), BAND),
        ];
    }
    Vec::new()
}

/// A corner of a piece of cloth: on the skin mesh's edge from point `a` to
/// `b`, `part` of the way along it, both the same point where it lies on
/// one; and its colour.
struct Corner {
    a: usize,
    b: usize,
    part: f32,
    colour: Color,
}

/// The cloth on one sheet of a fighter's flesh, cut out of its skin.
#[derive(Default)]
pub(super) struct Cloth {
    corners: Vec<Corner>,
    /// The skin triangle each piece lies on (`World::triangles`), and its
    /// three `corners`.
    pieces: Vec<(usize, [u16; 3])>,
}

/// What each of `sheets`, all the world's sheets of flesh, wears, in their
/// order. The front-view figure, one sheet of skin, wears nothing.
pub(super) fn cut_out(world: &rp::World, sheets: &[(u8, u8)]) -> Vec<Cloth> {
    let mut clothes: Vec<Cloth> = sheets.iter().map(|_| Cloth::default()).collect();
    if sheets.iter().all(|&(_, sheet)| sheet == 0) {
        return clothes;
    }
    let points = world.points();
    let mut skin: Vec<Vec<usize>> = vec![Vec::new(); sheets.len()];
    for (index, triangle) in world.triangles().iter().enumerate() {
        if triangle.layer != rp::TissueLayer::Skin {
            continue;
        }
        let point = &points[triangle.a];
        if let Ok(of) = sheets.binary_search(&(point.body, point.sheet)) {
            skin[of].push(index);
        }
    }
    for ((cloth, skin), &(body, sheet)) in clothes.iter_mut().zip(&skin).zip(sheets) {
        for (along, shades) in worn(world, body, sheet) {
            cloth.lay(world, skin, &along, shades);
        }
    }
    clothes
}

impl Cloth {
    /// Lays cloth on the stretch `along` of the skin triangles `skin`,
    /// darker toward the body's outline as the skin is, and cut where it
    /// ends, so that its hems are clean lines.
    fn lay(&mut self, world: &rp::World, skin: &[usize], along: &Along, [dark, light]: Shades) {
        let points = world.points();
        let shade = |(r, g, b): (u8, u8, u8)| rgba(r, g, b, 250);
        let (dark, light) = (shade(dark), shade(light));
        let colour = |index: usize| {
            let depth = smoothstep(0.0, 22.0, points[index].surface_depth as f32);
            mix(dark, light, depth)
        };
        // The corners of this stretch, each once however many triangles meet
        // at it: by the edge it lies on, and which end of the stretch cuts
        // that edge there.
        let mut known: HashMap<(usize, usize, usize), u16> = HashMap::new();
        for &at in skin {
            let triangle = &world.triangles()[at];
            let mut piece = Vec::with_capacity(5);
            let mut corner = |a: usize, b: usize, part: f64, end: usize| {
                let next = self.corners.len() as u16;
                let index = *known.entry((a, b, end)).or_insert(next);
                if index == next {
                    self.corners.push(Corner {
                        a,
                        b,
                        part: part as f32,
                        colour: mix(colour(a), colour(b), part as f32),
                    });
                }
                piece.push(index);
            };
            // Round the triangle: each of its corners inside the stretch,
            // and each place where an edge crosses one of its ends.
            for (from, to) in [
                (triangle.a, triangle.b),
                (triangle.b, triangle.c),
                (triangle.c, triangle.a),
            ] {
                let (begins, ends) = (along.at(points[from].home), along.at(points[to].home));
                if along.holds(begins) {
                    corner(from, from, 0.0, 0);
                }
                // Measured from the lower point whichever triangle asks, so
                // that both beside an edge meet at the same place.
                let (a, b) = (from.min(to), from.max(to));
                let (at_a, at_b) = if a == from {
                    (begins, ends)
                } else {
                    (ends, begins)
                };
                let mut crossed = [(1, along.begins), (2, along.ends)];
                if ends < begins {
                    crossed.reverse();
                }
                for (end, line) in crossed {
                    let part = (line - at_a) / (at_b - at_a);
                    if part > 0.0 && part < 1.0 {
                        corner(a, b, part, end);
                    }
                }
            }
            for k in 2..piece.len() {
                self.pieces.push((at, [piece[0], piece[k - 1], piece[k]]));
            }
        }
    }

    /// Where a corner lies as the skin is now.
    fn place(points: &[rp::Point], corner: &Corner) -> Vec2 {
        let a = to_mq(points[corner.a].position);
        let b = to_mq(points[corner.b].position);
        a.lerp(b, corner.part)
    }
}

/// The cloth on the skin one pass draws, over the skin and under its
/// outline.
pub(super) fn draw_clothes(ctx: &Scene, pass: &PassParts) {
    let Only::Sheet { body, sheet } = pass.only else {
        return;
    };
    let Some(cloth) = ctx.rim.cloth_on(body, sheet) else {
        return;
    };
    let world = ctx.world;
    let triangles = world.triangles();
    let vertices = cloth
        .corners
        .iter()
        .map(|corner| {
            let at = Cloth::place(world.points(), corner);
            Vertex::new(at.x, at.y, 0.0, 0.0, 0.0, corner.colour)
        })
        .collect();
    let mut indices = Vec::with_capacity(cloth.pieces.len() * 3);
    for &(at, corners) in &cloth.pieces {
        // Torn or cut skin shows its wound: the cloth over it is gone.
        let triangle = &triangles[at];
        if world.triangle_alive(triangle) && triangle.cut.is_none() {
            indices.extend_from_slice(&corners);
        }
    }
    draw_mesh(&Mesh {
        vertices,
        indices,
        texture: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How much of each sheet's skin lies under its cloth as `world`'s
    /// bodies are built, by its share of the skin's area, each stretch of
    /// cloth once however many lie over each other.
    fn covered(world: &rp::World) -> Vec<((u8, u8), f64)> {
        let rim = SkinRim::of(world);
        let points = world.points();
        let area = |[a, b, c]: [rp::Vec2; 3]| {
            let (ab, ac) = (sub(b, a), sub(c, a));
            (ab.x * ac.y - ab.y * ac.x).abs() * 0.5
        };
        rim.sheets
            .iter()
            .zip(&rim.clothes)
            .map(|(&(body, sheet), cloth)| {
                let skin: f64 = world
                    .triangles()
                    .iter()
                    .filter(|triangle| triangle.layer == rp::TissueLayer::Skin)
                    .filter(|triangle| {
                        let point = &points[triangle.a];
                        (point.body, point.sheet) == (body, sheet)
                    })
                    .map(|triangle| {
                        area([triangle.a, triangle.b, triangle.c].map(|p| points[p].home))
                    })
                    .sum();
                // The band lies over the cloth it is part of.
                let band = BAND.map(|(r, g, b)| rgba(r, g, b, 250));
                let grey = |corner: u16| {
                    let colour = cloth.corners[corner as usize].colour;
                    colour.r >= band[0].r && colour.g >= band[0].g && colour.b >= band[0].b
                };
                let under: f64 = cloth
                    .pieces
                    .iter()
                    .filter(|(_, corners)| !corners.iter().all(|&corner| grey(corner)))
                    .map(|(_, corners)| {
                        area(corners.map(|corner| {
                            let corner = &cloth.corners[corner as usize];
                            let (a, b) = (points[corner.a].home, points[corner.b].home);
                            add(a, scale(sub(b, a), corner.part as f64))
                        }))
                    })
                    .sum();
                ((body, sheet), under / skin)
            })
            .collect()
    }

    fn fighters(fighters_by_ai: bool) -> rp::World {
        rp::create_side_fighters(rp::Materials {
            fighters_by_ai,
            ..rp::Materials::default()
        })
    }

    /// Whoever moves them, the two fighters wear the same, the right one as
    /// the left one's mirror image: shorts on the trunk and both thighs,
    /// wraps on both hands, boots on both feet and shins, and nothing on
    /// either upper arm.
    #[test]
    fn both_fighters_are_dressed_alike() {
        for by_ai in [false, true] {
            let world = fighters(by_ai);
            let covered = covered(&world);
            let (left, right) = covered.split_at(covered.len() / 2);
            assert_eq!(left.len(), right.len());
            for (&((body, sheet), share), &((other, twin), twins)) in left.iter().zip(right) {
                assert_eq!((body, other, sheet), (0, 1, twin));
                assert!(
                    (share - twins).abs() < 1.0e-6,
                    "sheet {sheet} by the AI {by_ai}: {share} of the left one's, {twins} of the right one's"
                );
                let has = |part: BonePart| world.bone_as_built(body, sheet, part).is_some();
                let expected = if has(BonePart::Thigh) {
                    0.5..0.8
                } else if has(BonePart::Shin) {
                    0.2..0.5
                } else if has(BonePart::Foot) {
                    0.999..1.001
                } else if has(BonePart::Forearm) {
                    0.3..0.6
                } else if has(BonePart::Pelvis) {
                    0.15..0.4
                } else {
                    -0.001..0.001
                };
                assert!(
                    expected.contains(&share),
                    "sheet {sheet} by the AI {by_ai}: cloth on {share:.3} of its skin, not {expected:?}"
                );
            }
        }
    }

    /// The front-view figure, which the sandbox shows, wears nothing, nor do
    /// two of them.
    #[test]
    fn the_front_view_figure_wears_nothing() {
        for world in [
            rp::create_layered_body_in(rp::world_frame(), rp::Materials::default()),
            rp::create_fighters(rp::Materials::default()),
        ] {
            let rim = SkinRim::of(&world);
            assert!(!rim.sheets.is_empty());
            assert!(rim.clothes.iter().all(|cloth| cloth.pieces.is_empty()));
        }
    }
}
