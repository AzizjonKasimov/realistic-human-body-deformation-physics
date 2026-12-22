//! What the fighters wear: shorts, hand wraps, and boots, in a colour for
//! each, so that two of them tell apart at a glance.
//!
//! Only drawn: they lie on the skin as paint would, weigh nothing, and stop
//! no blow. Where they reach is read off where each point of the skin lay on
//! its bones as the fighter was built (`rp::Point::home`), so they move and
//! stretch with the skin and need no working out as it bends.

use super::*;
use rp::BonePart;

type Shades = [(u8, u8, u8); 2];

/// The fighters' cloth, by body: the left fighter's blue, the right one's
/// red, each from its darkest at the outline to its lightest inside.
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
/// `ends`, in lengths of `way`.
struct Along {
    from: rp::Vec2,
    way: rp::Vec2,
    begins: f64,
    ends: f64,
}

impl Along {
    fn new(from: rp::Vec2, to: rp::Vec2, long: f64, begins: f64, ends: f64) -> Along {
        let way = sub(to, from);
        let length = way.x.hypot(way.y).max(1.0e-9);
        Along {
            from,
            way: scale(way, 1.0 / (length * long.max(1.0e-9))),
            begins,
            ends,
        }
    }

    /// Along a bone, from its `a` end (0) to its `b` end (1).
    fn bone(bone: &rp::BoneSegment, begins: f64, ends: f64) -> Along {
        let way = sub(bone.home_b, bone.home_a);
        Along::new(bone.home_a, bone.home_b, way.x.hypot(way.y), begins, ends)
    }

    fn at(&self, home: rp::Vec2) -> f64 {
        let to = sub(home, self.from);
        to.x * self.way.x + to.y * self.way.y
    }
}

/// The cloth on the skin one pass draws, over the skin and under its
/// outline. The front-view figure, one sheet of skin, wears none.
pub(super) fn draw_clothes(ctx: &Scene, layers: &Layers, pass: &PassParts) {
    let Only::Sheet { body, sheet } = pass.only else {
        return;
    };
    let Some(&cloth) = CLOTH.get(body as usize) else {
        return;
    };
    let bones = ctx.world.bones();
    let of_this = |part: BonePart| {
        bones
            .iter()
            .find(move |bone| bone.body == body && bone.sheet == sheet && bone.part == part)
    };
    let all = f64::INFINITY;
    let wear = |along: &Along, shades: Shades| paint(ctx, layers, pass, along, shades);
    if let Some(thigh) = of_this(BonePart::Thigh) {
        wear(&Along::bone(thigh, -all, HEM), cloth);
    }
    if let Some(forearm) = of_this(BonePart::Forearm) {
        wear(&Along::bone(forearm, WRAP, all), cloth);
    }
    if let Some(shin) = of_this(BonePart::Shin) {
        wear(&Along::bone(shin, BOOT, all), cloth);
        wear(&Along::bone(shin, BOOT, BOOT_BAND_ENDS), BAND);
    }
    if of_this(BonePart::Foot).is_some() {
        let whole = Along::new(
            rp::Vec2 { x: 0.0, y: 0.0 },
            rp::Vec2 { x: 1.0, y: 0.0 },
            1.0,
            -all,
            all,
        );
        wear(&whole, cloth);
    }
    // The trunk: up from the hips along the lower back, in thighs' lengths.
    let thigh = bones
        .iter()
        .find(|bone| bone.body == body && bone.part == BonePart::Thigh);
    if let (Some(pelvis), Some(back), Some(thigh)) =
        (of_this(BonePart::Pelvis), of_this(BonePart::Spine), thigh)
    {
        let long = sub(thigh.home_b, thigh.home_a);
        let long = long.x.hypot(long.y);
        // Up the back from its lowest bone, whichever way that one leans.
        let up = add(pelvis.home_b, sub(back.home_b, back.home_a));
        wear(&Along::new(pelvis.home_b, up, long, -all, WAIST), cloth);
        wear(
            &Along::new(pelvis.home_b, up, long, BAND_BEGINS, WAIST),
            BAND,
        );
    }
}

/// A corner of a piece of cloth: where it is now, how far along its stretch
/// it lay, and its colour.
type Corner = (rp::Vec2, f64, Color);

/// What of a piece lies where `inside` is not below 0, its new corners set on
/// the edges that cross the line between.
fn clipped(piece: &[Corner], inside: impl Fn(f64) -> f64) -> Vec<Corner> {
    let mut kept = Vec::with_capacity(piece.len() + 1);
    for (k, &(here, along, shade)) in piece.iter().enumerate() {
        let (there, along_there, shade_there) = piece[(k + 1) % piece.len()];
        let (a, b) = (inside(along), inside(along_there));
        if a >= 0.0 {
            kept.push((here, along, shade));
        }
        if (a >= 0.0) != (b >= 0.0) {
            let t = a / (a - b);
            kept.push((
                add(here, scale(sub(there, here), t)),
                along + (along_there - along) * t,
                mix(shade, shade_there, t as f32),
            ));
        }
    }
    kept
}

/// Paints the skin of `pass` that lies in the stretch `along`, darker toward
/// the outline as the skin is, cutting each triangle where the cloth ends so
/// that its hems are clean lines.
fn paint(ctx: &Scene, layers: &Layers, pass: &PassParts, along: &Along, [dark, light]: Shades) {
    let world = ctx.world;
    let points = world.points();
    let triangles = world.triangles();
    let colour = |(r, g, b): (u8, u8, u8)| rgba(r, g, b, 250);
    let mut mesh = Mesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        texture: None,
    };
    for &at in &pass.triangles {
        let triangle = &triangles[at];
        // Torn or cut skin shows its wound, and the cloth over it is gone.
        if triangle.layer != rp::TissueLayer::Skin
            || !world.triangle_alive(triangle)
            || triangle.cut.is_some()
            || layers.opening[at] > 0.0
        {
            continue;
        }
        let corners = [triangle.a, triangle.b, triangle.c].map(|index| {
            let point = &points[index];
            let depth = smoothstep(0.0, 22.0, point.surface_depth as f32);
            let shade = mix(colour(dark), colour(light), depth);
            (point.position, along.at(point.home), shade)
        });
        let mut piece = corners.to_vec();
        if along.begins.is_finite() {
            piece = clipped(&piece, |at| at - along.begins);
        }
        if along.ends.is_finite() {
            piece = clipped(&piece, |at| along.ends - at);
        }
        if piece.len() < 3 {
            continue;
        }
        let base = mesh.vertices.len() as u16;
        mesh.vertices.extend(
            piece
                .iter()
                .map(|&(at, _, shade)| Vertex::new(at.x as f32, at.y as f32, 0.0, 0.0, 0.0, shade)),
        );
        for k in 1..piece.len() as u16 - 1 {
            mesh.indices
                .extend_from_slice(&[base, base + k, base + k + 1]);
        }
        if mesh.vertices.len() > 4000 {
            draw_mesh(&mesh);
            mesh.vertices.clear();
            mesh.indices.clear();
        }
    }
    draw_mesh(&mesh);
}
