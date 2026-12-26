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

/// How far down the thigh the shorts reach, as a share of the way from the
/// hip to the knee.
pub(super) const HEM: f64 = 0.60;
/// How far up from the hips the shorts reach, along the back and in lengths
/// of the thigh, and where their waistband begins.
pub(super) const WAIST: f64 = 0.40;
pub(super) const BAND_BEGINS: f64 = 0.29;
/// Where along the forearm the wraps begin, from the elbow to the wrist:
/// over the wrist, as a boxer's do, and on over the hand.
pub(super) const WRAP: f64 = 0.80;
/// Where along the shin the boots begin, from the knee to the ankle, and
/// where their top band ends.
pub(super) const BOOT: f64 = 0.62;
pub(super) const BOOT_BAND_ENDS: f64 = 0.70;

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

/// What sheet `sheet` of fighter `body` wears of its kit in `kits`, each
/// stretch over the ones before it.
fn worn(world: &rp::World, kits: &[Kit], body: u8, sheet: u8) -> Vec<(Along, Shades)> {
    let Some(&Kit { cloth, band, .. }) = kits.get(body as usize) else {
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
            (Along::bone(shin, BOOT, BOOT_BAND_ENDS), band),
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
            (Along::new(up, long, BAND_BEGINS, WAIST), band),
        ];
    }
    Vec::new()
}

/// A corner of a piece of cloth, on the skin between three of its points:
/// the first `part` of the way from the first point to the second, and from
/// there the second part of the way to the third. On an edge of the skin's
/// mesh the last two points are the same, on a point all three.
struct Corner {
    on: [usize; 3],
    part: [f32; 2],
    colour: Color,
}

impl Corner {
    /// On the edge from point `a` to `b`, `part` of the way along it.
    fn on_edge([a, b]: [usize; 2], part: f64, colour: impl Fn(usize) -> Color) -> Corner {
        Corner::new([a, b, b], [part as f32, 0.0], colour)
    }

    /// On the triangle of points `on`, at `weights` on them.
    fn within(on: [usize; 3], weights: [f64; 3], colour: impl Fn(usize) -> Color) -> Corner {
        if let Some(at) = weights.iter().position(|&weight| weight >= 1.0) {
            return Corner::new([on[at]; 3], [0.0; 2], colour);
        }
        let along = weights[1] / (weights[0] + weights[1]).max(1.0e-9);
        Corner::new(on, [along as f32, weights[2] as f32], colour)
    }

    fn new([a, b, c]: [usize; 3], part: [f32; 2], colour: impl Fn(usize) -> Color) -> Corner {
        Corner {
            on: [a, b, c],
            part,
            colour: mix(mix(colour(a), colour(b), part[0]), colour(c), part[1]),
        }
    }

    /// Where it lies, by where the skin's points are.
    fn place(&self, at: impl Fn(usize) -> Vec2) -> Vec2 {
        let [a, b, c] = self.on.map(at);
        a.lerp(b, self.part[0]).lerp(c, self.part[1])
    }
}

/// The part of `polygon`, its corners as weights on a triangle's, where
/// `value`, which changes evenly over the triangle, is not negative
/// (Sutherland and Hodgman, "Reentrant polygon clipping", 1974).
pub(super) fn clip(polygon: &[[f64; 3]], value: impl Fn(&[f64; 3]) -> f64) -> Vec<[f64; 3]> {
    let mut kept = Vec::with_capacity(polygon.len() + 1);
    for (index, from) in polygon.iter().enumerate() {
        let to = &polygon[(index + 1) % polygon.len()];
        let (here, there) = (value(from), value(to));
        if here >= 0.0 {
            kept.push(*from);
        }
        if (here >= 0.0) != (there >= 0.0) {
            let part = here / (here - there);
            kept.push([0, 1, 2].map(|k| from[k] + (to[k] - from[k]) * part));
        }
    }
    kept
}

/// The cloth on one sheet of a fighter's flesh, cut out of its skin.
#[derive(Default)]
pub(super) struct Cloth {
    corners: Vec<Corner>,
    /// The skin triangle each piece lies on (`World::triangles`), and its
    /// three `corners`.
    pieces: Vec<(usize, [u16; 3])>,
}

/// What each of `sheets`, all the world's sheets of flesh, wears of its body's
/// kit in `kits`, in their order.
pub(super) fn cut_out(world: &rp::World, kits: &[Kit], sheets: &[(u8, u8)]) -> Vec<Cloth> {
    let mut clothes: Vec<Cloth> = sheets.iter().map(|_| Cloth::default()).collect();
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
        for (along, shades) in worn(world, kits, body, sheet) {
            cloth.lay(world, skin, &along, shades);
        }
    }
    clothes
}

impl Cloth {
    /// The corners of each piece to draw: torn skin shows its wound, the
    /// cloth over it gone.
    fn shown<'a>(&'a self, world: &'a rp::World) -> impl Iterator<Item = [u16; 3]> + 'a {
        let triangles = world.triangles();
        (self.pieces.iter())
            .filter(|&&(at, _)| world.triangle_alive(&triangles[at]))
            .map(|&(_, corners)| corners)
    }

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
            if triangle.cut.is_some() {
                self.lay_on_cut_skin(at, triangle, along, |point| points[point].home, colour);
                continue;
            }
            let mut piece = Vec::with_capacity(5);
            let mut corner = |a: usize, b: usize, part: f64, end: usize| {
                let next = self.corners.len() as u16;
                let index = *known.entry((a, b, end)).or_insert(next);
                if index == next {
                    self.corners.push(Corner::on_edge([a, b], part, colour));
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

    /// Lays cloth on the stretch `along` of skin triangle `at`, one side of a
    /// cut: what cuts the skin cuts the cloth over it along the same line, so
    /// each side keeps the cloth on the skin it holds (`rp::Triangle::piece`).
    fn lay_on_cut_skin(
        &mut self,
        at: usize,
        triangle: &rp::Triangle,
        along: &Along,
        home: impl Fn(usize) -> rp::Vec2,
        colour: impl Fn(usize) -> Color,
    ) {
        let on = [triangle.a, triangle.b, triangle.c];
        let far = on.map(|point| along.at(home(point)));
        let value = |weights: &[f64; 3]| (0..3).map(|k| weights[k] * far[k]).sum::<f64>();
        let held = clip(triangle.piece().corners(), |weights| {
            value(weights) - along.begins
        });
        let held = clip(&held, |weights| along.ends - value(weights));
        let first = self.corners.len();
        for &weights in &held {
            self.corners.push(Corner::within(on, weights, &colour));
        }
        for k in 2..held.len() {
            let piece = [first, first + k - 1, first + k].map(|corner| corner as u16);
            self.pieces.push((at, piece));
        }
    }
}

/// The cloth on the skin one pass draws, over the skin and under its
/// outline.
pub(super) fn draw_clothes(ctx: &Scene, pass: &PassParts) {
    let Only { body, sheet } = pass.only;
    let Some(cloth) = ctx.rim.cloth_on(body, sheet) else {
        return;
    };
    let world = ctx.world;
    let vertices = cloth
        .corners
        .iter()
        .map(|corner| {
            let at = corner.place(|point| to_mq(world.points()[point].position));
            Vertex::new(at.x, at.y, 0.0, 0.0, 0.0, corner.colour)
        })
        .collect();
    let indices = cloth.shown(world).flatten().collect();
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
        let home = |point: usize| to_mq(points[point].home);
        let area = |corners: &[Vec2]| -> f64 {
            (2..corners.len())
                .map(|k| {
                    let (ab, ac) = (corners[k - 1] - corners[0], corners[k] - corners[0]);
                    (ab.perp_dot(ac) * 0.5).abs() as f64
                })
                .sum()
        };
        rim.sheets
            .iter()
            .zip(&rim.clothes)
            .map(|(&(body, sheet), cloth)| {
                let skin: f64 = world
                    .triangles()
                    .iter()
                    .filter(|triangle| triangle.layer == rp::TissueLayer::Skin)
                    .filter(|triangle| world.triangle_alive(triangle))
                    .filter(|triangle| {
                        let point = &points[triangle.a];
                        (point.body, point.sheet) == (body, sheet)
                    })
                    .map(|triangle| {
                        let corners = [triangle.a, triangle.b, triangle.c].map(home);
                        let held: Vec<Vec2> = triangle
                            .piece()
                            .corners()
                            .iter()
                            .map(|weights| (0..3).map(|k| corners[k] * weights[k] as f32).sum())
                            .collect();
                        area(&held)
                    })
                    .sum();
                // The band lies over the cloth it is part of.
                let band = Kit::LEFT.band.map(|(r, g, b)| rgba(r, g, b, 250));
                let grey = |corner: u16| {
                    let colour = cloth.corners[corner as usize].colour;
                    colour.r >= band[0].r && colour.g >= band[0].g && colour.b >= band[0].b
                };
                let under: f64 = cloth
                    .shown(world)
                    .filter(|corners| !corners.iter().all(|&corner| grey(corner)))
                    .map(|corners| {
                        area(&corners.map(|corner| cloth.corners[corner as usize].place(home)))
                    })
                    .sum();
                ((body, sheet), under / skin)
            })
            .collect()
    }

    /// The two fighters wear the same, the right one as the left one's mirror
    /// image: shorts on the trunk and both thighs, wraps on both hands, boots
    /// on both feet and shins, and nothing on either upper arm.
    #[test]
    fn both_fighters_are_dressed_alike() {
        let world = rp::create_side_fighters(rp::Materials::default());
        let covered = covered(&world);
        let (left, right) = covered.split_at(covered.len() / 2);
        assert_eq!(left.len(), right.len());
        for (&((body, sheet), share), &((other, twin), twins)) in left.iter().zip(right) {
            assert_eq!((body, other, sheet), (0, 1, twin));
            assert!(
                (share - twins).abs() < 1.0e-6,
                "sheet {sheet}: {share} of the left one's, {twins} of the right one's"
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
                "sheet {sheet}: cloth on {share:.3} of its skin, not {expected:?}"
            );
        }
    }

    /// A kit with no blue in it, where the left fighter's own is all blue and
    /// white.
    const GREEN: Kit = Kit {
        cloth: [(0, 90, 0), (0, 200, 0)],
        band: [(200, 200, 0), (250, 250, 0)],
        ..Kit::RIGHT
    };

    /// Whether all that body `body` wears is `GREEN`'s.
    fn in_green(rim: &SkinRim, body: u8) -> bool {
        let worn: Vec<Color> = (rim.sheets.iter())
            .zip(&rim.clothes)
            .filter(|((of, _), _)| *of == body)
            .flat_map(|(_, cloth)| cloth.corners.iter().map(|corner| corner.colour))
            .collect();
        assert!(!worn.is_empty(), "fighter {body} wears nothing");
        let blue = worn.iter().filter(|colour| colour.b > 0.02).count();
        assert!(
            blue == 0 || blue == worn.len(),
            "fighter {body} wears both kits' colours"
        );
        blue == 0
    }

    /// Each fighter wears the kit he is given, and only that.
    #[test]
    fn each_fighter_wears_his_own_kit() {
        let world = rp::create_side_fighters(rp::Materials::default());
        for (kits, green) in [
            ([Kit::LEFT, GREEN], [false, true]),
            ([GREEN, Kit::LEFT], [true, false]),
        ] {
            let rim = SkinRim::wearing(&world, &kits);
            assert_eq!([in_green(&rim, 0), in_green(&rim, 1)], green);
        }
    }

    /// A knife drawn through the shorts cuts them and leaves them on: as much
    /// of his skin lies under cloth as before. Every bit of the skin's mesh
    /// the blade had crossed was bare, a patch far wider than the cut. And he
    /// goes on wearing the kit he was given, cut out of the new mesh.
    #[test]
    fn a_cut_leaves_the_cloth_on_both_its_sides() {
        use rp::scenarios::{Gesture, Play, Scenario, SCENARIO_WIDTH};
        let mut world = rp::create_lone_boxer(rp::Materials::default());
        let before = covered(&world);
        let mut given = SkinRim::wearing(&world, &[GREEN]);
        let play = "knife:0.42,0.36:wait=5:0.24,0.47/6:down:-0.14,0.52/14:up:-0.42,0.40/10";
        let scenario = Scenario::custom(Play::Gesture(Gesture::parse(play).expect("a gesture")));
        let dt = world.materials().fixed_dt;
        for frame in 0..scenario.frames() {
            let input = scenario.input(frame, dt, rp::world_frame());
            world.step(dt, &input, SCENARIO_WIDTH);
        }
        let mut cut_cloth = 0;
        for (((body, sheet), share), (_, whole)) in covered(&world).into_iter().zip(before) {
            assert!(
                (share - whole).abs() < 0.01,
                "sheet {sheet}: cloth on {share:.3} of its skin once cut, {whole:.3} before"
            );
            let rim = SkinRim::of(&world);
            let cloth = rim.cloth_on(body, sheet).expect("a sheet");
            cut_cloth += (cloth.pieces.iter())
                .filter(|&&(at, _)| world.triangles()[at].cut.is_some())
                .count();
        }
        assert!(cut_cloth > 10, "the knife cut {cut_cloth} pieces of cloth");
        given.refresh(&world);
        assert!(in_green(&given, 0), "the cut gave him another kit");
    }
}
