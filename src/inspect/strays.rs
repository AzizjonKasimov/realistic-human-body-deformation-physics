//! Flesh that has strayed: how far the flesh a body is drawn with stands off
//! its place on the bones, and how far a side of it is stretched. Whole flesh
//! keeps within a hand's breadth of its place however its body is thrown
//! about; a flap or a piece that stands a body's height off, or a sheet of
//! skin drawn across the picture, is the simulation throwing it.

use crate::*;

/// How far the living flesh of one body has strayed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stray {
    /// The farthest any corner of its living triangles stands off its place on
    /// the bones ([`World::posture_target`]), in pixels, and which point.
    pub off: f64,
    pub point: usize,
    /// The most a side of a living triangle is longer than it was built, in
    /// pixels, and which triangle.
    pub stretched: f64,
    pub triangle: usize,
}

/// How far each body's living flesh has strayed, body by body. A place that is
/// no number is as far off as can be.
pub fn strays(world: &World) -> Vec<Stray> {
    let points = world.points();
    let mut bodies = vec![Stray::default(); world.body_count()];
    let gap = |a: Vec2, b: Vec2| {
        let gap = libm::hypot(a.x - b.x, a.y - b.y);
        if gap.is_finite() {
            gap
        } else {
            f64::INFINITY
        }
    };
    for (index, triangle) in world.triangles().iter().enumerate() {
        if !world.triangle_alive(triangle) {
            continue;
        }
        let Some(stray) = bodies.get_mut(points[triangle.a].body as usize) else {
            continue;
        };
        let corners = [triangle.a, triangle.b, triangle.c];
        for (k, &corner) in corners.iter().enumerate() {
            let next = corners[(k + 1) % 3];
            let stretched = gap(points[corner].position, points[next].position)
                - gap(points[corner].home, points[next].home);
            if stretched > stray.stretched {
                stray.stretched = stretched;
                stray.triangle = index;
            }
            let Some(place) = world.posture_target(corner) else {
                continue;
            };
            let off = gap(points[corner].position, place);
            if off > stray.off {
                stray.off = off;
                stray.point = corner;
            }
        }
    }
    bodies
}
