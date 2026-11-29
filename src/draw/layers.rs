//! What a frame's drawing passes need, worked out once a frame rather than
//! once a pass. Two side-view fighters are 22 sheets of flesh, each drawn in
//! a pass of its own (`passes`). Each pass used to look through both
//! fighters' whole meshes for its own sheet's triangles and edges, list the
//! open cuts afresh three times, and work out every skin triangle's opening:
//! 4 ms of a 14 ms frame on a phone (2026-11-29); and late in a bout each
//! pass looked through every trail and drop of blood on the skin too, which
//! took drawing from 1 ms back up to nearly 3. Each pass now visits only its
//! own triangles, edges, cuts, and blood, in the order it met them before,
//! so it draws exactly what it did.

use std::cell::RefCell;

use super::body::skin_opening;
use super::*;

/// One pass's share of the world, each a list of indices in the order the
/// world lists them.
pub(super) struct PassParts {
    pub(super) only: Only,
    /// Its tissue triangles (`World::triangles`), by the sheet of their first
    /// corner.
    pub(super) triangles: Vec<usize>,
    /// Its skin outline edges (`SkinRim::edges`), by the sheet of their
    /// spring's first end.
    pub(super) rim_edges: Vec<usize>,
    /// Its skin springs with a skin triangle on either side
    /// (`SkinRim::edge_triangles`), likewise.
    pub(super) seams: Vec<usize>,
    /// Its open cuts ([`Layers::cuts`]), by the sheet each is in.
    pub(super) cuts: Vec<usize>,
    /// Its trails of blood (`World::blood_trails`) and drops on the skin
    /// (`World::fluids`), by the sheet of the skin triangle each lies on.
    pub(super) trails: Vec<usize>,
    pub(super) drops: Vec<usize>,
}

/// A frame's drawing passes, in order, and what they share.
pub(super) struct Layers {
    pub(super) passes: Vec<PassParts>,
    /// The open cuts, as `World::opened_cuts` lists them.
    pub(super) cuts: Vec<rp::OpenedCut>,
    /// How open each triangle is: a skin triangle's own opening
    /// (`skin_opening`), 1 for any other.
    pub(super) opening: Vec<f32>,
    /// Room a pass works in, a slot for each point, which each pass leaves
    /// as it found it: the mesh vertex each point became, and the inward
    /// direction of the skin's outline at it.
    pub(super) vertex_of: RefCell<Vec<u16>>,
    pub(super) inward: RefCell<Vec<rp::Vec2>>,
}

impl Layers {
    pub(super) fn of(ctx: &Scene) -> Layers {
        let world = ctx.world;
        let points = world.points();
        let springs = world.springs();
        let rim = ctx.rim;
        let mut passes: Vec<PassParts> = passes(world, rim)
            .into_iter()
            .map(|only| PassParts {
                only,
                triangles: Vec::new(),
                rim_edges: Vec::new(),
                seams: Vec::new(),
                cuts: Vec::new(),
                trails: Vec::new(),
                drops: Vec::new(),
            })
            .collect();
        // The pass that draws each sheet of each body: the one pass of a
        // world drawn whole, or the sheet's own.
        let mut pass_of: Vec<[Option<usize>; 256]> = Vec::new();
        let mut whole = None;
        for (index, pass) in passes.iter().enumerate() {
            match pass.only {
                Only::All => whole = Some(index),
                Only::Sheet { body, sheet } => {
                    let body = body as usize;
                    if pass_of.len() <= body {
                        pass_of.resize(body + 1, [None; 256]);
                    }
                    pass_of[body][sheet as usize] = Some(index);
                }
            }
        }
        let pass_at =
            |body: u8, sheet: u8| whole.or_else(|| pass_of.get(body as usize)?[sheet as usize]);
        let pass_of_point = |index: usize| {
            let point = &points[index];
            pass_at(point.body, point.sheet)
        };
        for (index, triangle) in world.triangles().iter().enumerate() {
            if let Some(pass) = pass_of_point(triangle.a) {
                passes[pass].triangles.push(index);
            }
        }
        for (index, edge) in rim.edges.iter().enumerate() {
            if let Some(pass) = springs
                .get(edge.spring)
                .and_then(|spring| pass_of_point(spring.a))
            {
                passes[pass].rim_edges.push(index);
            }
        }
        for (index, sides) in rim.edge_triangles.iter().enumerate() {
            if sides[1] == NO_TRIANGLE {
                continue;
            }
            if let Some(pass) = springs
                .get(index)
                .and_then(|spring| pass_of_point(spring.a))
            {
                passes[pass].seams.push(index);
            }
        }
        let cuts = world.opened_cuts();
        for (index, cut) in cuts.iter().enumerate() {
            if let Some(pass) = pass_at(cut.sheet.0, cut.sheet.1) {
                passes[pass].cuts.push(index);
            }
        }
        // A place on the skin belongs to its triangle's sheet; drawn whole, to
        // the one pass, whatever triangle it names.
        let pass_of_spot = |spot: rp::SkinSpot| {
            whole.or_else(|| {
                world
                    .triangles()
                    .get(spot.triangle)
                    .and_then(|triangle| pass_of_point(triangle.a))
            })
        };
        for (index, trail) in world.blood_trails().iter().enumerate() {
            if let Some(pass) = pass_of_spot(trail.from) {
                passes[pass].trails.push(index);
            }
        }
        for (index, fluid) in world.fluids().iter().enumerate() {
            if let Some(pass) = fluid.on_skin.and_then(pass_of_spot) {
                passes[pass].drops.push(index);
            }
        }
        let opening = world
            .triangles()
            .iter()
            .map(|triangle| {
                if triangle.layer == rp::TissueLayer::Skin {
                    skin_opening(world, triangle)
                } else {
                    1.0
                }
            })
            .collect();
        Layers {
            passes,
            cuts,
            opening,
            vertex_of: RefCell::new(vec![u16::MAX; points.len()]),
            inward: RefCell::new(vec![rp::Vec2 { x: 0.0, y: 0.0 }; points.len()]),
        }
    }
}
