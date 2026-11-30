//! How far the skin over a bone gives under a blow: a punch landing on a
//! head presses the face's skin in toward the skull, and the fist's own
//! knuckles are pressed in toward the hand's bones. Real flesh over those
//! bones is a few millimetres thick (the scalp about 6, the cheek and jaw
//! about 10, the skin over the knuckles about 3), so neither gives more than
//! that before bone meets bone. This measures where each point of skin
//! held to a bone sits on it, in the bone's own frame, so the bone's own
//! motion does not count, and how far the farthest moved since.

use crate::*;

/// The skin over bone `bone`: each point on the outline of a sheet of skin
/// whose place is held mostly to `bone`, and where it sits on the bone, along
/// it from its `a` end and across it, in pixels.
pub fn skin_on_bone(world: &World, bone: usize) -> Vec<(usize, Vec2)> {
    let Some(segment) = world.bones().get(bone) else {
        return Vec::new();
    };
    world
        .points()
        .iter()
        .zip(world.point_holds())
        .enumerate()
        .filter(|(_, (point, hold))| {
            point.layer == TissueLayer::Skin
                && point.surface_depth < 0.5
                && hold.posture.bones[0] == bone
                && hold.posture.weights[0] >= 0.5
        })
        .map(|(index, (point, _))| (index, on_bone(segment, point.position)))
        .collect()
}

/// The farthest any point of `rest`, the skin over `bone` as
/// [`skin_on_bone`] found it, has moved on the bone since, in millimetres.
pub fn skin_give(world: &World, bone: usize, rest: &[(usize, Vec2)]) -> f64 {
    let Some(segment) = world.bones().get(bone) else {
        return 0.0;
    };
    rest.iter()
        .filter_map(|&(index, then)| {
            let now = on_bone(segment, world.points().get(index)?.position);
            Some(((now.x - then.x).powi(2) + (now.y - then.y).powi(2)).sqrt())
        })
        .fold(0.0, f64::max)
        * world.mm_per_px()
}

/// The farthest any point of `rest`, the skin over `bone` as
/// [`skin_on_bone`] found it, has been pressed in toward the bone since, in
/// millimetres: how much nearer the bone's outline it lies (its line, for a
/// bone that is a rod), which leaves out skin sliding round it.
pub fn skin_pressed_in(world: &World, bone: usize, rest: &[(usize, Vec2)]) -> f64 {
    let Some(segment) = world.bones().get(bone) else {
        return 0.0;
    };
    let length = ((segment.b.x - segment.a.x).powi(2) + (segment.b.y - segment.a.y).powi(2)).sqrt();
    // The outline in the bone's own frame, as `on_bone` places points.
    let outline: Vec<Vec2> = world
        .bone_shape(segment)
        .map(|shape| {
            shape
                .outline
                .iter()
                .map(|&(tau, sigma)| Vec2 {
                    x: tau * length,
                    y: sigma * length,
                })
                .collect()
        })
        .unwrap_or_else(|| vec![Vec2 { x: 0.0, y: 0.0 }, Vec2 { x: length, y: 0.0 }]);
    let gap = |at: Vec2| -> f64 {
        let count = outline.len();
        let edges = if count == 2 { 1 } else { count };
        (0..edges)
            .map(|k| {
                let (p, q) = (outline[k], outline[(k + 1) % count]);
                let (dx, dy) = (q.x - p.x, q.y - p.y);
                let t = (((at.x - p.x) * dx + (at.y - p.y) * dy)
                    / (dx * dx + dy * dy).max(1.0e-12))
                .clamp(0.0, 1.0);
                ((at.x - p.x - t * dx).powi(2) + (at.y - p.y - t * dy).powi(2)).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    };
    rest.iter()
        .filter_map(|&(index, then)| {
            let now = on_bone(segment, world.points().get(index)?.position);
            Some(gap(then) - gap(now))
        })
        .fold(0.0, f64::max)
        * world.mm_per_px()
}

/// Where `p` sits on `bone`: along it from its `a` end, and across it a
/// quarter turn counterclockwise, in pixels.
fn on_bone(bone: &BoneSegment, p: Vec2) -> Vec2 {
    let (dx, dy) = (bone.b.x - bone.a.x, bone.b.y - bone.a.y);
    let length = (dx * dx + dy * dy).sqrt().max(1.0e-9);
    let (ux, uy) = (dx / length, dy / length);
    let (ox, oy) = (p.x - bone.a.x, p.y - bone.a.y);
    Vec2 {
        x: ox * ux + oy * uy,
        y: ux * oy - uy * ox,
    }
}
