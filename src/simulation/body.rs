//! What a body is built of: sheets of skin and muscle meshed to follow an
//! outline, how strong each bone is, and where the body stands in its world.
//! `fighter.rs` puts them together.
//!
//! Body coordinates are fractions of the body height: `u` runs from under the
//! hips toward the viewer's right and `v` down from the top of the head.

use std::collections::HashMap;

use super::*;
use crate::mesh::{delaunay, hex_lattice, resample_loop_through, P2};
use crate::silhouette::SilhouetteField;

/// Outline points are spaced this many point spacings apart.
const BOUNDARY_SPACING_SCALE: f64 = 0.92;
/// Interior lattice edge length, in point spacings.
const LATTICE_EDGE_SCALE: f64 = 1.12;
/// Interior points stay this many lattice edges inside their layer outline.
const LATTICE_CLEARANCE_SCALE: f64 = 0.55;
/// The muscle sheet's outline sits this many point spacings inside the skin outline.
pub(super) const MUSCLE_INSET_SCALE: f64 = 0.35;
/// Muscle edges within this angle of the local bone direction act as fibers.
const FIBER_ALIGNMENT: f64 = 0.80;
/// Muscle edges further than this from the bone direction act as cross fibers.
const CROSS_ALIGNMENT: f64 = 0.45;
/// Distances closer than this, in pixels, count as the same when the body is
/// built: the mesh's points lie on one lattice, so many are as near as each
/// other but for rounding.
pub(super) const TIE_DISTANCE: f64 = 1.0e-6;
/// Alignments closer than this count as the same, for the same reason.
const TIE_ALIGNMENT: f64 = 1.0e-9;

/// Placement of the body in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyFrame {
    /// World position of the top of the head on the body midline.
    pub origin: Vec2,
    /// Body height in world pixels.
    pub height: f64,
}

impl BodyFrame {
    /// World position of body coordinates (`u`, `v`).
    pub fn point(&self, u: f64, v: f64) -> Vec2 {
        Vec2 {
            x: self.origin.x + u * self.height,
            y: self.origin.y + v * self.height,
        }
    }

    /// Body coordinates (`u`, `v`) of a world position.
    pub fn body_coords(&self, point: Vec2) -> (f64, f64) {
        (
            (point.x - self.origin.x) / self.height,
            (point.y - self.origin.y) / self.height,
        )
    }
}

/// Where a body stands in a window of this size.
pub fn body_frame(width: f64, height: f64) -> BodyFrame {
    BodyFrame {
        origin: Vec2 {
            x: width * 0.52,
            y: height * 0.09,
        },
        height: (height * 0.78).min(width * 1.45).min(720.0),
    }
}

/// The body with its crown at `top`, as large as fits above `bottom` and in the
/// window's width; the app uses it to keep the body clear of its controls.
pub fn body_frame_between(width: f64, top: f64, bottom: f64) -> BodyFrame {
    BodyFrame {
        origin: Vec2 {
            x: width * 0.52,
            y: top,
        },
        height: (bottom - top).min(width * 1.45).min(720.0).max(1.0),
    }
}

/// How strong a forearm is, against `Materials::bone_fracture_impulse`.
pub(super) const FOREARM_STRENGTH: f64 = 0.72;

/// How strong each part of the skeleton is, against
/// `Materials::bone_fracture_impulse`. In fracture tests the upper arm, shin,
/// and thigh take about 2.1, 2.25, and 2.5 times the force that breaks a
/// forearm (`docs/INJURY_REFERENCE.md`);
/// parts the research does not cover keep their earlier tuned strength. The
/// forearm is set 30% stronger than its share, within the spread of the
/// forearm studies, so a 10 J bat swing rarely breaks it. How hard a blow
/// presses on a bone is in `cover.rs`.
pub(super) fn bone_strength(part: BonePart) -> f64 {
    const FOREARM: f64 = FOREARM_STRENGTH;
    match part {
        BonePart::Forearm => FOREARM * 1.3,
        BonePart::UpperArm => FOREARM * 2.14,
        BonePart::Shin => FOREARM * 2.25,
        BonePart::Thigh => FOREARM * 2.5,
        // The side of the skull breaks at about 5 kN under a small face
        // (Allsop et al. 1991, 5.0 kN on average for 31 heads struck at the
        // temple) and 5.2 kN under bats and other implements (AAFS 2018),
        // against the forearm's 1.37 kN.
        BonePart::Skull => FOREARM * 3.65,
        BonePart::Spine => FOREARM * 1.39,
        BonePart::Pelvis => FOREARM * 1.25,
        BonePart::Hand => FOREARM * 0.83,
        // Half of ten feet that bore a body's weight broke under 3.56 kN dropped on
        // them (Kalra et al. 2023), against the forearm's 1.37 kN.
        BonePart::Foot => FOREARM * 2.6,
        BonePart::Breastbone => super::rib_cage::BREASTBONE_STRONG,
        // A collarbone breaks under about as much as a forearm's two bones; the
        // blade lies deep in muscle and hardly ever does.
        BonePart::Collarbone => FOREARM * 1.1,
        BonePart::ShoulderBlade => FOREARM * 1.5,
        // Ribs have their own strengths, in `RIBS`.
        BonePart::Rib | BonePart::Other => 1.0,
    }
}

/// How long, in seconds, the muscles' damping is for each newton metre per
/// radian of their stiffness: 0.03-0.09 s at the arm (Gomi and Osu 1998),
/// and taken the same where it was not measured.
pub(super) const DRIVE_DAMPING_TIME: f64 = 0.05;

pub(super) struct LayerMesh {
    pub(super) points: Vec<usize>,
    pub(super) triangles: Vec<[usize; 3]>,
    /// The sheet's outline loops, as world point indices in order.
    pub(super) outlines: Vec<Vec<usize>>,
}

/// Meshes one tissue sheet: evenly spaced points along its outline plus a
/// hexagonal interior lattice, Delaunay-triangulated and trimmed to the shape.
/// The lattice is laid over `lattice`, the body coordinates (`u`, then `v`)
/// the sheet lies within. The outline has a point at each of `turns`, places on
/// it in the world.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_sheet_mesh(
    world: &mut World,
    frame: BodyFrame,
    field: &SilhouetteField,
    layer: TissueLayer,
    inset: f64,
    lattice: ((f64, f64), (f64, f64)),
    turns: &[Vec2],
) -> LayerMesh {
    let spacing = world.materials.point_spacing;
    let lattice_edge = spacing * LATTICE_EDGE_SCALE;
    let clearance = lattice_edge * LATTICE_CLEARANCE_SCALE;
    // Depth below the skin outline in pixels (positive inside the body).
    let depth = |p: P2| -> f64 {
        let (u, v) = frame.body_coords(Vec2 { x: p.0, y: p.1 });
        -field.distance(u, v) * frame.height
    };

    let turns: Vec<P2> = turns.iter().map(|turn| (turn.x, turn.y)).collect();
    let mut candidates: Vec<P2> = Vec::new();
    // For each outline point, the next point along its outline loop.
    let mut next_on_outline: Vec<usize> = Vec::new();
    let mut outline_ranges = Vec::new();
    for outline in field.contours(-inset / frame.height) {
        let world_outline: Vec<P2> = outline
            .iter()
            .map(|&(u, v)| {
                let p = frame.point(u, v);
                (p.x, p.y)
            })
            .collect();
        let first = candidates.len();
        let resampled =
            resample_loop_through(&world_outline, spacing * BOUNDARY_SPACING_SCALE, &turns);
        let count = resampled.len();
        candidates.extend(resampled);
        next_on_outline.extend((0..count).map(|k| first + (k + 1) % count));
        outline_ranges.push(first..first + count);
    }
    let follows_outline = |a: usize, b: usize| {
        (a < next_on_outline.len() && next_on_outline[a] == b)
            || (b < next_on_outline.len() && next_on_outline[b] == a)
    };
    let ((u_min, u_max), (v_min, v_max)) = lattice;
    let min = frame.point(u_min, v_min);
    let max = frame.point(u_max, v_max);
    candidates.extend(
        hex_lattice((min.x, min.y), (max.x, max.y), lattice_edge)
            .into_iter()
            .filter(|&p| depth(p) > inset + clearance),
    );

    let midpoint = |a: P2, b: P2| ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
    let kept: Vec<[usize; 3]> = delaunay(&candidates)
        .into_iter()
        .filter(|t| {
            let (a, b, c) = (candidates[t[0]], candidates[t[1]], candidates[t[2]]);
            let doubled_area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            let centroid = ((a.0 + b.0 + c.0) / 3.0, (a.1 + b.1 + c.1) / 3.0);
            // A triangle bridging a gap, as under the chin, has its centroid
            // or an edge in the gap. An edge between neighboring outline points
            // follows the outline, so it may dip outside where the outline
            // turns inward; trimming it there would leave a notch in the skin
            // that bares the muscle. Other edges get a little slack for gently
            // curved outline.
            doubled_area > spacing * spacing * 0.02
                && depth(centroid) > inset
                && [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                    .iter()
                    .all(|&(i, j)| {
                        follows_outline(i, j)
                            || depth(midpoint(candidates[i], candidates[j])) > inset - 1.5
                    })
        })
        .collect();

    let mut index_of = vec![usize::MAX; candidates.len()];
    let mut points = Vec::new();
    for triangle in &kept {
        for &candidate in triangle {
            if index_of[candidate] != usize::MAX {
                continue;
            }
            let position = Vec2 {
                x: candidates[candidate].0,
                y: candidates[candidate].1,
            };
            let index = world.add_point(position, layer, false);
            world.points[index].surface_depth = depth(candidates[candidate]).max(0.0);
            index_of[candidate] = index;
            points.push(index);
        }
    }
    LayerMesh {
        points,
        triangles: kept
            .iter()
            .map(|t| [index_of[t[0]], index_of[t[1]], index_of[t[2]]])
            .collect(),
        outlines: outline_ranges
            .into_iter()
            .map(|range| {
                range
                    .map(|candidate| index_of[candidate])
                    .filter(|&index| index != usize::MAX)
                    .collect()
            })
            .collect(),
    }
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Unit direction of the bone guide nearest to `point`.
pub(super) fn fiber_direction(point: Vec2, guides: &[(Vec2, Vec2)]) -> Vec2 {
    let mut best = (f64::INFINITY, 0);
    for (index, &(a, b)) in guides.iter().enumerate() {
        let d = distance_to_segment(point, a, b);
        if d < best.0 {
            best = (d, index);
        }
    }
    let (a, b) = guides[best.1];
    normalized(subtract(b, a), Vec2 { x: 0.0, y: 1.0 })
}

/// A spring of `kind` between `a` and `b`; how stiff it is comes from the
/// tissue it is in (`tissue.rs`).
fn push_spring(
    world: &mut World,
    a: usize,
    b: usize,
    layer: TissueLayer,
    (kind, tear_stretch, tear_impulse): (SpringKind, f64, f64),
) -> usize {
    let rest = distance(world.points[a].position, world.points[b].position);
    world.push_spring(
        Spring {
            a,
            b,
            rest,
            kind,
            layer,
            ..Spring::default()
        },
        SpringWear {
            rest_reference: rest,
            tear_stretch,
            tear_impulse,
            fiber: matches!(kind, SpringKind::Fiber | SpringKind::LongFiber),
            ..SpringWear::default()
        },
    )
}

/// One spring per triangle edge. Muscle edges are fibers, cross fibers, or
/// between, by their angle to the nearest bone.
pub(super) fn add_layer_springs(
    world: &mut World,
    mesh: &LayerMesh,
    layer: TissueLayer,
    guides: &[(Vec2, Vec2)],
) -> HashMap<(usize, usize), usize> {
    let m = world.materials;
    let mut edges = HashMap::new();
    for triangle in &mesh.triangles {
        for (a, b) in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ] {
            let key = edge_key(a, b);
            if edges.contains_key(&key) {
                continue;
            }
            let properties = if layer == TissueLayer::Skin {
                (SpringKind::Skin, m.skin_tear_stretch, m.skin_tear_impulse)
            } else {
                let pa = world.points[a].position;
                let pb = world.points[b].position;
                let along = normalized(subtract(pb, pa), Vec2 { x: 1.0, y: 0.0 });
                let alignment = dot(along, fiber_direction(midpoint(pa, pb), guides)).abs();
                if alignment >= FIBER_ALIGNMENT {
                    (
                        SpringKind::Fiber,
                        m.muscle_tear_stretch,
                        m.muscle_tear_impulse,
                    )
                } else if alignment <= CROSS_ALIGNMENT {
                    (
                        SpringKind::Cross,
                        m.muscle_tear_stretch,
                        m.muscle_tear_impulse,
                    )
                } else {
                    (
                        SpringKind::Shear,
                        m.muscle_tear_stretch * 1.12,
                        m.muscle_tear_impulse,
                    )
                }
            };
            edges.insert(key, push_spring(world, a, b, layer, properties));
        }
    }
    edges
}

/// Softer two-edge springs along the fiber direction, giving muscle the same
/// lengthwise bending resistance the old grid's skip-one fibers provided.
pub(super) fn add_long_fiber_springs(
    world: &mut World,
    mesh: &LayerMesh,
    edges: &HashMap<(usize, usize), usize>,
    guides: &[(Vec2, Vec2)],
    through_flesh: &dyn Fn(Vec2, Vec2) -> bool,
) {
    let lattice_edge = world.materials.point_spacing * LATTICE_EDGE_SCALE;
    let mut neighbors: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut sorted_edges: Vec<(usize, usize)> = edges.keys().copied().collect();
    sorted_edges.sort_unstable();
    for &(a, b) in &sorted_edges {
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    let mut added: HashMap<(usize, usize), ()> = HashMap::new();
    for &p in &mesh.points {
        let position = world.points[p].position;
        // Each point reaches on along its bone's direction, and the point
        // before reaches it, so the fibers chain.
        add_long_fiber(
            world,
            p,
            fiber_direction(position, guides),
            &neighbors,
            edges,
            lattice_edge,
            through_flesh,
            &mut added,
        );
    }
}

/// Joins `p` by a long fiber to the point two edges away round the mesh that
/// lines up best with `fiber`, if one does.
#[allow(clippy::too_many_arguments)]
fn add_long_fiber(
    world: &mut World,
    p: usize,
    fiber: Vec2,
    neighbors: &HashMap<usize, Vec<usize>>,
    edges: &HashMap<(usize, usize), usize>,
    lattice_edge: f64,
    through_flesh: &dyn Fn(Vec2, Vec2) -> bool,
    added: &mut HashMap<(usize, usize), ()>,
) {
    let m = world.materials;
    let position = world.points[p].position;
    let mut lined_up: Vec<(f64, usize)> = Vec::new();
    for &q in neighbors.get(&p).map(Vec::as_slice).unwrap_or(&[]) {
        for &r in neighbors.get(&q).map(Vec::as_slice).unwrap_or(&[]) {
            if r == p || edges.contains_key(&edge_key(p, r)) {
                continue;
            }
            let delta = subtract(world.points[r].position, position);
            let length = hypot(delta.x, delta.y);
            if !(1.5 * lattice_edge..=2.6 * lattice_edge).contains(&length) {
                continue;
            }
            let alignment = dot(delta, fiber) / length;
            if alignment >= 0.9 && through_flesh(position, world.points[r].position) {
                lined_up.push((alignment, r));
            }
        }
    }
    // The best lined up, and any as well lined up but for rounding.
    let best = lined_up
        .iter()
        .map(|&(alignment, _)| alignment)
        .fold(f64::NEG_INFINITY, f64::max);
    for (_, r) in lined_up
        .into_iter()
        .filter(|&(alignment, _)| alignment >= best - TIE_ALIGNMENT)
    {
        if added.insert(edge_key(p, r), ()).is_none() {
            push_spring(
                world,
                p,
                r,
                TissueLayer::Muscle,
                (
                    SpringKind::LongFiber,
                    m.muscle_tear_stretch * 1.05,
                    m.muscle_tear_impulse,
                ),
            );
        }
    }
}

pub(super) fn add_layer_triangles(
    world: &mut World,
    mesh: &LayerMesh,
    edges: &HashMap<(usize, usize), usize>,
    layer: TissueLayer,
) {
    for &[a, b, c] in &mesh.triangles {
        let edge_ab = edges[&edge_key(a, b)];
        let edge_bc = edges[&edge_key(b, c)];
        let edge_ca = edges[&edge_key(c, a)];
        world.triangles.push(Triangle {
            a,
            b,
            c,
            edge_ab,
            edge_bc,
            edge_ca,
            layer,
            ..Triangle::default()
        });
        world.areas.push(AreaConstraint {
            a,
            b,
            c,
            edge_ab,
            edge_bc,
            edge_ca,
            rest_area: signed_area(
                world.points[a].position,
                world.points[b].position,
                world.points[c].position,
            ),
            layer,
            ..AreaConstraint::default()
        });
    }
}

/// Ties each skin point to its nearest muscle points underneath.
pub(super) fn attach_skin_to_muscle(
    world: &mut World,
    skin_points: &[usize],
    muscle_points: &[usize],
    through_flesh: &dyn Fn(Vec2, Vec2) -> bool,
) {
    let spacing = world.materials.point_spacing;
    let max_distance = spacing * 3.15;
    for &skin_point in skin_points {
        let skin_position = world.points[skin_point].position;
        let mut near: Vec<(usize, f64)> = muscle_points
            .iter()
            .map(|&muscle_point| {
                (
                    muscle_point,
                    distance(skin_position, world.points[muscle_point].position),
                )
            })
            .filter(|&(muscle_point, d)| {
                d <= max_distance
                    && through_flesh(skin_position, world.points[muscle_point].position)
            })
            .collect();
        near.sort_by(|p, q| p.1.total_cmp(&q.1).then(p.0.cmp(&q.0)));
        // The nearest few, and every one as near as the last of them: the
        // mesh's points lie on one lattice, so a skin point is often as near
        // several muscle points as the last it takes, and the order they were
        // built in must not pick among them.
        let enough = near
            .get(SKIN_ATTACHMENT_CANDIDATES.saturating_sub(1))
            .map_or(f64::INFINITY, |&(_, d)| d + TIE_DISTANCE);
        for (muscle_point, d) in near {
            if d <= enough {
                world.attachments.push(Attachment {
                    skin_point,
                    muscle_point,
                    rest: d.max(spacing * 0.34),
                    broken: false,
                    stress: 0.0,
                    stiffness: 0.0,
                    impulse: 0.0,
                });
            }
        }
    }
}

/// Whether the straight way from `from` to `to` runs through the body's
/// flesh, within a pixel of its outline: flesh is tied to a bone or to other
/// flesh through flesh, not across a gap such as the one under the chin.
pub(super) fn reaches_through_flesh(
    field: &SilhouetteField,
    frame: BodyFrame,
    from: Vec2,
    to: Vec2,
) -> bool {
    let steps = (distance(from, to) / 2.0).ceil().max(1.0) as usize;
    (1..steps).all(|step| {
        let (u, v) = frame.body_coords(lerp(from, to, step as f64 / steps as f64));
        field.distance(u, v) * frame.height < 1.0
    })
}
