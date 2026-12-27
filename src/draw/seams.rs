//! Where one part of a fighter's flesh runs on into another
//! (`rp::World::shoulder_seams`): the chest into the shoulders and those into the
//! arms (`simulation::shoulders`). Each part is a sheet of its own, shaded toward
//! its edge and drawn round along it. Where that edge lies inside a part it runs on
//! into it is no edge of the body: the line round it goes out there, and both parts
//! are shaded as the one body they are, by how deep a place lies inside the two of
//! them together, so that skin goes on into skin.

use super::*;

/// How far inside the other part the line round a part begins to go out, and by
/// where it has gone, in pixels of the world: from a little outside it, so that two
/// edges that run side by side are drawn once.
const GOES_FROM: f32 = -2.0;
const GONE_BY: f32 = 4.5;
/// How many stretches of an edge are shaded by themselves.
pub(super) const STRETCHES: usize = 4;

/// How deep inside the parts it runs on into each place of a part lies, in pixels:
/// far below 0 where it lies outside them.
#[derive(Default)]
pub(super) struct Seams {
    /// Of each of the outline's edges (`SkinRim::edges`) of a part that runs on into
    /// another, from its first end to its second.
    edges: Vec<Option<[f32; STRETCHES + 1]>>,
    /// Of each point of the skin near its part's edge.
    points: Vec<f32>,
}

/// How strongly the line round a part is drawn where its edge lies `deep` inside
/// another it runs on into.
pub(super) fn line_left(deep: f32) -> f32 {
    1.0 - smoothstep(GOES_FROM, GONE_BY, deep)
}

/// How strongly a strip of shade `wide` along a part's edge begins there: as strong
/// as the other part's own strip is that deep inside it.
pub(super) fn strip_left(deep: f32, wide: f32) -> f32 {
    (1.0 - deep.max(0.0) / wide).max(0.0)
}

/// The outline of one part as it is drawn now: each edge's two ends.
struct Part {
    of: (u8, u8),
    edges: Vec<(rp::Vec2, rp::Vec2)>,
    low: rp::Vec2,
    high: rp::Vec2,
}

impl Part {
    fn new(of: (u8, u8)) -> Part {
        let (least, most) = (f64::INFINITY, f64::NEG_INFINITY);
        Part {
            of,
            edges: Vec::new(),
            low: rp::Vec2 { x: least, y: least },
            high: rp::Vec2 { x: most, y: most },
        }
    }

    fn hold(&mut self, a: rp::Vec2, b: rp::Vec2) {
        self.edges.push((a, b));
        for at in [a, b] {
            self.low.x = self.low.x.min(at.x);
            self.low.y = self.low.y.min(at.y);
            self.high.x = self.high.x.max(at.x);
            self.high.y = self.high.y.max(at.y);
        }
    }

    /// How far `at` lies inside the part, in pixels; below 0 outside it, or far
    /// below where it is not near.
    fn depth(&self, at: rp::Vec2) -> f32 {
        let room = -f64::from(GOES_FROM);
        if at.x < self.low.x - room
            || at.x > self.high.x + room
            || at.y < self.low.y - room
            || at.y > self.high.y + room
        {
            return f32::NEG_INFINITY;
        }
        let mut nearest = f64::INFINITY;
        let mut inside = false;
        for &(a, b) in &self.edges {
            let edge = sub(b, a);
            let off = sub(at, a);
            let long = (edge.x * edge.x + edge.y * edge.y).max(1.0e-9);
            let t = ((off.x * edge.x + off.y * edge.y) / long).clamp(0.0, 1.0);
            let gap = sub(off, scale(edge, t));
            nearest = nearest.min(gap.x * gap.x + gap.y * gap.y);
            if (a.y > at.y) != (b.y > at.y) && at.x < a.x + edge.x * (at.y - a.y) / edge.y {
                inside = !inside;
            }
        }
        let nearest = nearest.sqrt() as f32;
        if inside {
            nearest
        } else {
            -nearest
        }
    }
}

impl Seams {
    pub(super) fn of(ctx: &Scene) -> Seams {
        let world = ctx.world;
        let seams = world.shoulder_seams();
        if seams.is_empty() {
            return Seams::default();
        }
        let points = world.points();
        let springs = world.springs();
        let sheet_of = |point: usize| (points[point].body, points[point].sheet);
        let mut parts: Vec<Part> = Vec::new();
        for seam in &seams {
            for of in [seam.chest, seam.shoulder, seam.arm] {
                if parts.iter().all(|part| part.of != of) {
                    parts.push(Part::new(of));
                }
            }
        }
        for edge in &ctx.rim.edges {
            let spring = springs[edge.spring];
            let of = sheet_of(spring.a);
            if let Some(part) = parts.iter_mut().find(|part| part.of == of) {
                part.hold(points[spring.a].position, points[spring.b].position);
            }
        }
        let part = |of: (u8, u8)| parts.iter().find(|part| part.of == of);
        // How deep `at` of part `of` lies in what that part runs on into. An arm runs
        // on into the chest too, but only its top does: further down it lies on it.
        let deep = |of: (u8, u8), at: rp::Vec2| -> f32 {
            let into = |other: (u8, u8)| part(other).map_or(f32::NEG_INFINITY, |p| p.depth(at));
            (seams.iter())
                .map(|seam| {
                    if of == seam.chest {
                        into(seam.shoulder)
                    } else if of == seam.shoulder {
                        into(seam.chest).max(into(seam.arm))
                    } else if of == seam.arm {
                        let off = sub(at, seam.joint);
                        let top = seam.arm_top - (off.x * off.x + off.y * off.y).sqrt();
                        if top > f64::from(GOES_FROM) {
                            into(seam.shoulder).max(into(seam.chest).min(top as f32))
                        } else {
                            into(seam.shoulder)
                        }
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let edges = (ctx.rim.edges.iter())
            .map(|edge| {
                let spring = springs[edge.spring];
                let of = sheet_of(spring.a);
                part(of)?;
                let (a, b) = (points[spring.a].position, points[spring.b].position);
                Some(std::array::from_fn(|at| {
                    let t = at as f64 / STRETCHES as f64;
                    deep(of, add(a, scale(sub(b, a), t)))
                }))
            })
            .collect();
        let points = (points.iter())
            .map(|point| {
                let of = (point.body, point.sheet);
                let shaded = point.layer == rp::TissueLayer::Skin
                    && point.surface_depth < super::body::SHADED_TO;
                if shaded && part(of).is_some() {
                    deep(of, point.position)
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        Seams { edges, points }
    }

    /// How deep outline edge `edge` lies in what its part runs on into, from its
    /// first end to its second; `None` for an edge of a part that runs on into none.
    pub(super) fn along(&self, edge: usize) -> Option<&[f32; STRETCHES + 1]> {
        self.edges.get(edge)?.as_ref()
    }

    /// How deep point `index` lies in what its part runs on into.
    pub(super) fn at(&self, index: usize) -> f32 {
        self.points.get(index).copied().unwrap_or(f32::NEG_INFINITY)
    }
}
