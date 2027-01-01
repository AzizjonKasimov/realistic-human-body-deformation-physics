//! A fighter's belly, which gives as far as a real one does
//! (`Materials::firm_belly`).
//!
//! A real belly is a bag. Its insides are mostly water: they flow, so he bends
//! easily, but cannot be squeezed smaller, so a blow in one place presses on
//! all of them at once. And a wall of muscle and tendon holds them in, from the
//! breastbone to the pubic bone, which a blow pulls taut from end to end. The
//! flesh he is built of is neither: one block of loose muscle, made three times
//! softer still so that his back can bend (`Materials::back_flesh_give`), and a
//! blow ploughed through it. A sledgehammer let go at 2.5 m/s went 99 mm in,
//! and a bar of 32 kg at 6.1 m/s straight through him, where a real belly stops
//! it with 2 to 3 kN.
//!
//! So the flesh between his backbone and his front, under the ribs
//! (`PointHold::belly`), gets what it lacked. Each triangle of it resists being
//! squeezed smaller as hard as [`INSIDES`] says, and changing its shape as
//! little as before. And a strip of links runs down the front of the muscle
//! ([`FrontWall`]), held on the chest at one end and on the pelvis at the other.
//! How firm both are is set so that the bar and lighter weights go as far in as
//! into the dead bodies measured (Cavanaugh et al. 1986; Hardy, Schneider, and
//! Rouhana 2001; `docs/INJURY_REFERENCE.md`, How far a belly gives), which
//! `a_belly_gives_as_far_as_a_real_one` holds them to.
//!
//! Neither holds up his bending or pulls him out of his stance. The insides
//! rest as they lie while he stands, and each link of the wall is as long as his
//! pose makes it, the distance between the places its two ends have on his
//! bones, so the wall pulls only where it is dented.
//!
//! The strip is solved as one in each pass, as his back is (`spine.rs`), and
//! with the tool that presses it (`press.rs`). Link by link, as the fibers are
//! solved, the pull took several steps to run from the dent to the bones and
//! back, and a blow is over in one or two.

use super::press::Press;
use super::sides::BonePiece;
use super::soft::{bone_place, perpendicular, Softness, KG_PER_MASS};
use super::stance::bone_frame;
use super::tissue::SOFT_TISSUE_DENSITY;
use super::*;

/// How hard the belly's insides are to squeeze smaller, in pascals: 10 times
/// as hard as the loose muscle they were. Water hardly gives at all; what gives
/// in a real belly is its wall at the sides, which this flat figure has not got,
/// and which bulges out as the front goes in.
///
/// Flesh that keeps its shape (`Materials::flesh_keeps_shape`) and stands closer
/// (`Materials::fighter_point_spacing`) is firmer by itself: as hard to squeeze as
/// before it did (88 kPa, and a wall twice as stiff), the belly pushed back 1.7
/// times as hard as it should.
const INSIDES: f64 = 15_000.0;

/// How hard the front wall pulls for being stretched, in newtons for each part
/// of its length: 15 N at 1%. Whole pieces cut from the wall stretch 11 to 32%
/// at 16 N (Junge et al. 2001, doi:10.1007/s100290100019), the sheath of its
/// straight muscles is 14 cm wide and 22 cm long (DeGeorge et al. 2017,
/// doi:10.1097/SAP.0000000000001029), and a boxer's muscles tense it more.
const WALL_STIFFNESS: f64 = 1_500.0;
const WALL_DAMPING_RATIO: f64 = 0.3;

/// How hard a blow presses the belly's flesh, as a share of how hard it presses
/// flesh over bone: a blow's force goes with the root of the stiffness it meets
/// (`World::blow_on_bone`), about 24 kN/m here against bare bone's 600.
pub(super) const BELLY_PRESSED: f64 = 0.2;

/// The most points a wall is made of: his has eleven.
const MOST_NODES: usize = 16;
/// The most pulls and pushes a wall is solved with: its links, and the tool on
/// each of its points.
const MOST_ROWS: usize = 2 * MOST_NODES + 1;

/// The front wall of a belly: a strip of muscle and tendon from the breastbone
/// to the pubic bone.
#[derive(Clone, Debug)]
pub(super) struct FrontWall {
    /// The points of muscle along it, from the chest down.
    nodes: Vec<usize>,
    /// The bones its two ends hold on to, the chest's and the pelvis, and where
    /// on each (`stance::bone_frame`).
    ends: [(usize, (f64, f64)); 2],
    /// From the chest to the first point, from each point to the next, and from
    /// the last to the pelvis.
    links: Vec<WallLink>,
}

/// A stretch of a belly's front wall.
#[derive(Clone, Copy, Debug)]
struct WallLink {
    /// The fiber of muscle that runs along it: cut or torn, the wall is parted
    /// there.
    fiber: usize,
    /// How long it is at rest, as a share of the distance between the places
    /// its two ends have on his bones.
    rest: f64,
    /// The impulse it pulled with last substep, which warm starts the next;
    /// never more than nothing, as it only pulls.
    impulse: f64,
}

impl FrontWall {
    /// Which of the wall's points `point` is, if it is one of them.
    pub(super) fn node(&self, point: usize) -> Option<usize> {
        self.nodes.iter().position(|&node| node == point)
    }

    /// The wall in a world its body joins, whose lists hold `points` points,
    /// `springs` springs, and `bones` bones already (`World::add_body`).
    pub(super) fn moved(mut self, points: usize, springs: usize, bones: usize) -> Self {
        for node in &mut self.nodes {
            *node += points;
        }
        for link in &mut self.links {
            link.fiber += springs;
        }
        for end in &mut self.ends {
            end.0 += bones;
        }
        self
    }

    /// The wall in the mirror (`World::mirrored`): what lies across a bone lies
    /// the other way across it.
    pub(super) fn mirror(&mut self) {
        for end in &mut self.ends {
            end.1 .1 = -end.1 .1;
        }
    }

    /// The bone its upper end holds on to, which says whose belly it is.
    pub(super) fn bone(&self) -> usize {
        self.ends[0].0
    }

    /// Makes the pull each link carries from substep to substep `share` as
    /// large (`World::scale_soft_impulses`).
    pub(super) fn scale_impulses(&mut self, share: f64) {
        for link in &mut self.links {
            link.impulse *= share;
        }
    }
}

/// What the rows of a wall move: its two ends, on their bones with the flesh
/// those carry, its points, or the tool that presses it.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    velocity: Vec2,
    inverse_mass: f64,
    lever: Vec2,
    inverse_inertia: f64,
}

impl Held {
    /// How fast it goes along `way` for a unit of impulse along `push`.
    fn gives(&self, push: Vec2, way: Vec2) -> f64 {
        self.inverse_mass * dot(push, way)
            + self.inverse_inertia * cross(self.lever, push) * cross(self.lever, way)
    }
}

/// A pull of the wall's or a push of the tool's, between two of what they move.
#[derive(Clone, Copy, Debug, Default)]
struct Row {
    ends: [usize; 2],
    /// From the first toward the second.
    normal: Vec2,
    /// The speed it closes its error at, and how softly it gives for each unit
    /// of impulse it has given.
    bias: f64,
    give: f64,
    /// The impulse it has given so far, and what gives it.
    given: f64,
    of: RowOf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowOf {
    Link(usize),
    Touch(usize),
}

impl Default for RowOf {
    fn default() -> Self {
        RowOf::Link(0)
    }
}

impl Row {
    /// Whether `impulse` is one it can give: a link only pulls its ends
    /// together, and a tool only pushes.
    fn can_give(&self, impulse: f64) -> bool {
        match self.of {
            RowOf::Link(_) => impulse <= 0.0,
            RowOf::Touch(_) => impulse >= 0.0,
        }
    }
}

/// `place` along and across the line from `a` to `b` (`stance::bone_frame`),
/// for its place, or for its speed given the speeds of the line's ends.
fn on_line(a: Vec2, b: Vec2, place: (f64, f64)) -> Vec2 {
    add(
        lerp(a, b, place.0),
        scale(perpendicular(subtract(b, a)), place.1),
    )
}

impl World {
    /// Makes the belly of the one side-view fighter of this world, standing as
    /// it has settled, as firm as a real one.
    pub(super) fn firm_belly(&mut self) {
        let Some(rig) = self.bodies[0].fighter.clone() else {
            return;
        };
        let (spine, cage) = (rig.spine, &rig.rib_cage);
        let trunk = self.bones[rig.pelvis].sheet;
        let (breastbone, pelvis) = (self.bones[cage.breastbone], self.bones[rig.pelvis]);
        // Below the breastbone's lower end, above the lower end of the pelvis,
        // and before the vertebra at the same height.
        let (top, bottom) = (breastbone.home_b.y, pelvis.home_b.y);
        let backbone: Vec<Vec2> = (spine.bones.iter().chain([&rig.pelvis]))
            .map(|&bone| midpoint(self.bones[bone].home_a, self.bones[bone].home_b))
            .collect();
        let before = |at: Vec2| {
            let level = (backbone.iter())
                .min_by(|a, b| (a.y - at.y).abs().total_cmp(&(b.y - at.y).abs()))
                .map_or(at.x, |level| level.x);
            (at.x - level) * (breastbone.home_b.x - backbone[0].x)
        };
        for (point, hold) in self.points.iter().zip(&mut self.point_holds) {
            let at = point.home;
            hold.belly = point.sheet == trunk && at.y > top && at.y < bottom && before(at) > 0.0;
        }
        let chest = self.carrier(cage.breastbone);
        let wall = self.wall_between(trunk, chest, rig.pelvis);
        debug_assert!(wall.is_some(), "a belly with no front to it");
        match wall {
            Some(wall) => {
                self.front_walls.push(wall);
                self.firm_insides();
            }
            None => self
                .point_holds
                .iter_mut()
                .for_each(|hold| hold.belly = false),
        }
    }

    /// Makes the belly's triangles as hard to squeeze as `INSIDES`, each at
    /// rest where it bears what it bore, so that nothing moves.
    fn firm_insides(&mut self) {
        let square_metres = (self.mm_per_px() * 0.001).powi(2);
        let area_of = |points: &[Point], corners: [usize; 3]| {
            let [a, b, c] = corners.map(|corner| points[corner].position);
            signed_area(a, b, c)
        };
        // Each point's share of the sheet, for how deep the body is there by
        // what the point weighs.
        let mut share = vec![0.0; self.points.len()];
        for triangle in &self.triangles {
            for corner in [triangle.a, triangle.b, triangle.c] {
                share[corner] += signed_area(
                    self.points[triangle.a].home,
                    self.points[triangle.b].home,
                    self.points[triangle.c].home,
                )
                .abs()
                    / 3.0;
            }
        }
        let deep = |index: usize| {
            self.points[index].mass * KG_PER_MASS
                / (SOFT_TISSUE_DENSITY * share[index] * square_metres).max(1.0e-9)
        };
        let firm: Vec<Option<f64>> = (self.areas.iter())
            .map(|area| {
                let corners = [area.a, area.b, area.c];
                let inside = area.layer == TissueLayer::Muscle
                    && corners.iter().any(|&at| self.point_holds[at].belly);
                inside.then(|| INSIDES * corners.map(deep).iter().sum::<f64>() / 3.0)
            })
            .collect();
        for (area, firm) in self.areas.iter_mut().zip(firm) {
            let Some(firm) = firm.filter(|&firm| firm > area.stiffness) else {
                continue;
            };
            let now = area_of(&self.points, [area.a, area.b, area.c]);
            let swollen = (now / area.rest_area - 1.0) * area.stiffness / firm;
            area.rest_area = now / (1.0 + swollen);
            area.stiffness = firm;
        }
    }

    /// The front wall of the belly on sheet `trunk`: down the outline of its
    /// muscle, from bone `chest` to bone `pelvis`.
    fn wall_between(&self, trunk: u8, chest: usize, pelvis: usize) -> Option<FrontWall> {
        let in_belly = |point: usize| {
            self.points[point].layer == TissueLayer::Muscle
                && self.points[point].sheet == trunk
                && self.point_holds[point].belly
        };
        let outline = (self.outlines.iter())
            .max_by_key(|outline| outline.points().iter().filter(|&&p| in_belly(p)).count())?;
        let points = outline.points();
        let count = points.len();
        // The stretch of it that is the belly's front.
        let first = (0..count)
            .find(|&i| in_belly(points[i]) && !in_belly(points[(i + count - 1) % count]))?;
        let long = (0..count)
            .take_while(|&step| in_belly(points[(first + step) % count]))
            .count();
        if !(2..=MOST_NODES).contains(&long) {
            return None;
        }
        // With the points it goes on to at either end, whose places the bones
        // hold; and the fibers between them all.
        let around: Vec<usize> = (0..long + 2)
            .map(|step| points[(first + count - 1 + step) % count])
            .collect();
        let fibers: Option<Vec<usize>> = (0..=long)
            .map(|step| outline.edge_spring((first + count - 1 + step) % count))
            .collect();
        let (mut around, mut fibers) = (around, fibers?);
        if self.points[around[0]].home.y > self.points[around[long + 1]].home.y {
            around.reverse();
            fibers.reverse();
        }
        let on = |bone: usize, point: usize| {
            let held = &self.bones[bone];
            (
                bone,
                bone_frame(held.home_a, held.home_b, self.points[point].home),
            )
        };
        let ends = [on(chest, around[0]), on(pelvis, around[long + 1])];
        let nodes = around[1..=long].to_vec();
        let mut wall = FrontWall {
            nodes,
            ends,
            links: Vec::new(),
        };
        // As long at rest as it is while he stands.
        wall.links = (fibers.into_iter().enumerate())
            .map(|(link, fiber)| {
                let place = |end: usize| self.wall_place(&wall, end);
                let lies = |end: usize| match wall_node(&wall, end) {
                    Some(point) => self.points[point].position,
                    None => place(end),
                };
                let belongs = distance(place(link), place(link + 1)).max(EPSILON);
                WallLink {
                    fiber,
                    rest: distance(lies(link), lies(link + 1)) / belongs,
                    impulse: 0.0,
                }
            })
            .collect();
        Some(wall)
    }

    /// Where along his bones `end` of `wall` belongs as the substep began: its
    /// end on the chest first, then each of its points, then its end on the
    /// pelvis.
    fn wall_place(&self, wall: &FrontWall, end: usize) -> Vec2 {
        let on_bone = |bone: usize, place: (f64, f64)| {
            let (a, b) = bone_place(&self.bones[bone]);
            on_line(a, b, place)
        };
        let Some(point) = wall_node(wall, end) else {
            let (bone, place) = wall.ends[usize::from(end > 0)];
            return on_bone(bone, place);
        };
        let binding = &self.point_holds[point].posture;
        let (mut place, mut held) = (Vec2::default(), 0.0);
        for slot in 0..2 {
            if binding.bones[slot] < self.bones.len() {
                let at = on_bone(
                    binding.bones[slot],
                    (binding.tau[slot], binding.sigma[slot]),
                );
                place = add(place, scale(at, binding.weights[slot]));
                held += binding.weights[slot];
            }
        }
        if held > EPSILON {
            scale(place, 1.0 / held)
        } else {
            self.points[point].previous
        }
    }

    /// What `wall` moves, as this pass finds it: its end on the chest, its
    /// points, its end on the pelvis, and then the tool that presses it.
    fn held_by_wall(
        &self,
        wall: &FrontWall,
        press: Option<&Press>,
        h: f64,
    ) -> ([Held; MOST_NODES + 3], [Option<BonePiece>; 2]) {
        let mut held = [Held::default(); MOST_NODES + 3];
        let mut pieces = [None, None];
        for (side, &(bone, place)) in wall.ends.iter().enumerate() {
            let line = &self.bones[bone];
            let (va, vb) = (
                scale(subtract(line.a, line.previous_a), 1.0 / h),
                scale(subtract(line.b, line.previous_b), 1.0 / h),
            );
            let at = if side == 0 { 0 } else { wall.nodes.len() + 1 };
            held[at].velocity = on_line(va, vb, place);
            if let Some(piece) = self.bone_pieces.get(bone).cloned().flatten() {
                let (a, b) = bone_place(line);
                held[at].inverse_mass = 1.0 / piece.mass;
                held[at].inverse_inertia = 1.0 / piece.inertia;
                held[at].lever = subtract(on_line(a, b, place), piece.centre);
                pieces[side] = Some(piece);
            }
        }
        for (at, &node) in wall.nodes.iter().enumerate() {
            let point = &self.points[node];
            held[at + 1].velocity = scale(subtract(point.position, point.previous), 1.0 / h);
            held[at + 1].inverse_mass = self.inverse_masses[node];
        }
        if let Some(press) = press {
            held[wall.nodes.len() + 2].velocity = press.velocity;
            held[wall.nodes.len() + 2].inverse_mass = 1.0 / press.inertia;
        }
        (held, pieces)
    }

    /// The links of `wall` that hold, as this substep finds them.
    fn wall_rows(&self, wall: &FrontWall, held: &[Held], h: f64) -> Vec<Row> {
        let lies = |end: usize| match wall_node(wall, end) {
            Some(point) => self.points[point].previous,
            None => self.wall_place(wall, end),
        };
        let metre = 1000.0 / self.mm_per_px();
        let mut rows = Vec::with_capacity(MOST_ROWS);
        for (index, link) in wall.links.iter().enumerate() {
            let parted = self.springs[link.fiber].broken
                || [index, index + 1]
                    .iter()
                    .filter_map(|&end| wall_node(wall, end))
                    .any(|point| self.cut_off.get(point) == Some(&true));
            let along = subtract(lies(index + 1), lies(index));
            let length = hypot(along.x, along.y);
            if parted || length < EPSILON {
                continue;
            }
            let normal = scale(along, 1.0 / length);
            let belongs = distance(
                self.wall_place(wall, index),
                self.wall_place(wall, index + 1),
            );
            let rest = (belongs * link.rest).max(1.0);
            let moves = held[index].gives(normal, normal) + held[index + 1].gives(normal, normal);
            if moves <= EPSILON {
                continue;
            }
            // Slack, it only keeps from stretching past its rest within the
            // substep, as Box2D v3's distance joint keeps to its upper limit.
            let error = length - rest;
            let (bias, give) = if error < 0.0 {
                (error / h, 0.0)
            } else {
                let stiffness = WALL_STIFFNESS * metre / rest;
                let softness = Softness::of_spring(stiffness, 1.0 / moves, WALL_DAMPING_RATIO, h);
                let (rate, give) = softness.as_give();
                (rate * error, give * moves)
            };
            rows.push(Row {
                ends: [index, index + 1],
                normal,
                bias,
                give,
                given: link.impulse,
                of: RowOf::Link(index),
            });
        }
        rows
    }

    /// Gives each front wall the pull it ended the last substep with. A link
    /// parted since, or gone slack in the way it lies now, gives none.
    pub(super) fn warm_start_front_walls(&mut self, h: f64) {
        for index in 0..self.front_walls.len() {
            let mut wall = self.front_walls[index].clone();
            let (held, pieces) = self.held_by_wall(&wall, None, h);
            let rows = self.wall_rows(&wall, &held, h);
            let mut kept = [0.0; MOST_NODES + 1];
            for row in &rows {
                self.push_wall_row(&wall, &pieces, row, row.given, h);
                if let RowOf::Link(link) = row.of {
                    kept[link] = row.given;
                }
            }
            for (link, kept) in wall.links.iter_mut().zip(kept) {
                link.impulse = kept;
            }
            self.front_walls[index] = wall;
        }
    }

    /// Solves each front wall's links as one, with the tool that presses its
    /// points, for the impulses that leave every link stretched no faster than
    /// it should be and the points out of the tool.
    pub(super) fn solve_front_walls(&mut self, h: f64) {
        if self.front_walls.is_empty() {
            return;
        }
        let mut walls = std::mem::take(&mut self.front_walls);
        let mut press = self.press.take();
        for wall in &mut walls {
            self.solve_front_wall(wall, press.as_mut(), h);
        }
        self.press = press;
        self.front_walls = walls;
        self.move_flesh_with_sides();
    }

    fn solve_front_wall(&mut self, wall: &mut FrontWall, mut press: Option<&mut Press>, h: f64) {
        let (held, pieces) = self.held_by_wall(wall, press.as_deref(), h);
        let mut rows = self.wall_rows(wall, &held, h);
        if let Some(press) = press.as_deref() {
            let max_push = press::PUSH_SPEED * 1000.0 / self.mm_per_px();
            for (index, touch) in press.touches.iter().enumerate() {
                let Some(node) = touch.node.filter(|_| touch.near) else {
                    continue;
                };
                rows.push(Row {
                    ends: [wall.nodes.len() + 2, node + 1],
                    normal: touch.normal,
                    bias: touch.bias(max_push, h),
                    give: 0.0,
                    given: touch.impulse,
                    of: RowOf::Touch(index),
                });
            }
        }
        for link in &mut wall.links {
            link.impulse = 0.0;
        }
        let total = solve_rows(&rows, &held);
        for (row, total) in rows.iter().zip(total) {
            let push = total - row.given;
            self.push_wall_row(wall, &pieces, row, push, h);
            match (row.of, press.as_deref_mut()) {
                (RowOf::Link(link), _) => wall.links[link].impulse = total,
                (RowOf::Touch(touch), Some(press)) => {
                    press.touches[touch].impulse = total;
                    press.lose(scale(row.normal, push));
                }
                (RowOf::Touch(_), None) => {}
            }
        }
    }

    /// Gives what `row` lies between `impulse` along it, the flesh and the
    /// bones each its side; the tool's the caller sees to.
    fn push_wall_row(
        &mut self,
        wall: &FrontWall,
        pieces: &[Option<BonePiece>; 2],
        row: &Row,
        impulse: f64,
        h: f64,
    ) {
        if impulse == 0.0 {
            return;
        }
        for (end, way) in row.ends.into_iter().zip([-1.0, 1.0]) {
            let push = scale(row.normal, impulse * way);
            if let Some(point) = wall_node(wall, end) {
                let moved = scale(push, self.inverse_masses[point] * h);
                self.points[point].position = add(self.points[point].position, moved);
            } else if end <= wall.nodes.len() + 1 {
                let side = usize::from(end > 0);
                let (bone, place) = wall.ends[side];
                let (a, b) = bone_place(&self.bones[bone]);
                if let Some(piece) = &pieces[side] {
                    let lever = subtract(on_line(a, b, place), piece.centre);
                    self.push_piece(piece, lever, push, h);
                }
            }
        }
    }
}

/// The point `end` of `wall` is, its ends on the bones and the tool none.
fn wall_node(wall: &FrontWall, end: usize) -> Option<usize> {
    end.checked_sub(1)
        .and_then(|node| wall.nodes.get(node).copied())
}

/// The impulse each of `rows` is to have given in all, so that together they
/// leave what they move, `held`, going as each asks: a direct solve of them all
/// at once, of which those that would pull where they can only push, or push
/// where they can only pull, are left out and the rest solved again.
fn solve_rows(rows: &[Row], held: &[Held]) -> Vec<f64> {
    let count = rows.len();
    let mut moves = [[0.0; MOST_ROWS + 1]; MOST_ROWS];
    for (i, row) in rows.iter().enumerate() {
        for (j, other) in rows.iter().enumerate().take(i + 1) {
            let mut sum = 0.0;
            for (p, way_p) in row.ends.into_iter().zip([-1.0, 1.0]) {
                for (q, way_q) in other.ends.into_iter().zip([-1.0, 1.0]) {
                    if p == q {
                        sum += way_p * way_q * held[p].gives(other.normal, row.normal);
                    }
                }
            }
            moves[i][j] = sum;
            moves[j][i] = sum;
        }
    }
    let mut wanted = [0.0; MOST_ROWS];
    for (i, row) in rows.iter().enumerate() {
        let [a, b] = row.ends.map(|end| held[end].velocity);
        let carried: f64 = (0..count).map(|j| moves[i][j] * rows[j].given).sum();
        wanted[i] = carried - dot(row.normal, subtract(b, a)) - row.bias;
    }
    let mut acts = [true; MOST_ROWS];
    let mut total = vec![0.0; count];
    for _ in 0..MOST_ROWS {
        let acting: Vec<usize> = (0..count).filter(|&i| acts[i]).collect();
        let mut lines = [[0.0; MOST_ROWS + 1]; MOST_ROWS];
        let size = acting.len();
        for (k, &i) in acting.iter().enumerate() {
            for (l, &j) in acting.iter().enumerate() {
                lines[k][l] = moves[i][j];
            }
            // A hair softer than asked, so that rows which ask the same thing
            // twice still have an answer.
            lines[k][k] += rows[i].give + 1.0e-9 * moves[i][i];
            lines[k][size] = wanted[i];
        }
        total.fill(0.0);
        for (answer, &i) in eliminate(&mut lines, size).into_iter().zip(&acting) {
            total[i] = answer;
        }
        let mut settled = true;
        for &i in &acting {
            if !rows[i].can_give(total[i]) {
                acts[i] = false;
                total[i] = 0.0;
                settled = false;
            }
        }
        if settled {
            break;
        }
    }
    total
}

/// Solves the first `size` of `lines`, each its row of the matrix and then its
/// right side, by Gaussian elimination. Each stands largest on its diagonal, as
/// what is moved by a push where it is pushed does, so none is swapped.
fn eliminate(lines: &mut [[f64; MOST_ROWS + 1]; MOST_ROWS], size: usize) -> Vec<f64> {
    for k in 0..size {
        let line = lines[k];
        for lower in lines.iter_mut().take(size).skip(k + 1) {
            let share = lower[k] / line[k].max(1.0e-12);
            if share != 0.0 {
                for column in k..=size {
                    lower[column] -= share * line[column];
                }
            }
        }
    }
    let mut answers = vec![0.0; size];
    for k in (0..size).rev() {
        let known: f64 = (k + 1..size).map(|l| lines[k][l] * answers[l]).sum();
        answers[k] = (lines[k][size] - known) / lines[k][k].max(1.0e-12);
    }
    answers
}

/// A weight let go at the belly with nothing behind it, as the bars and discs
/// were that measured dead bodies: a rod across him, as deep as he is wide.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(super) struct Ram {
    at: Vec2,
    velocity: Vec2,
    inertia: f64,
    radius: f64,
    /// Where its middle was as it first touched him, and the back then: the bone
    /// behind what it presses.
    from: f64,
    back: f64,
    behind: Option<usize>,
    /// How long it has pressed him, in seconds; how far it has gone into him,
    /// in millimetres, his back's own way back left out; and how hard he pushed
    /// it, in newtons: substep by substep.
    pub(super) pushed: Vec<(f64, f64, f64)>,
}

#[cfg(test)]
impl World {
    /// Where his backbone, or bone `behind`, is at the height of `y`, across the
    /// world.
    fn back_at(&self, y: f64, behind: Option<usize>) -> f64 {
        if let Some(bone) = behind.map(|bone| &self.bones[bone]) {
            return lerp(
                bone.a,
                bone.b,
                segment_t(Vec2 { x: bone.a.x, y }, bone.a, bone.b),
            )
            .x;
        }
        let near = |bone: &&BoneSegment| {
            bone.part == BonePart::Spine && (midpoint(bone.a, bone.b).y - y).abs() < 40.0
        };
        let level: Vec<f64> = (self.bones.iter().filter(near))
            .map(|bone| midpoint(bone.a, bone.b).x)
            .collect();
        level.iter().sum::<f64>() / level.len().max(1) as f64
    }

    /// Lets a rod of `kg`, `radius_mm` thick from its middle, go at his front
    /// `down` body heights below his crown, at `speed` metres a second.
    fn let_ram_go(&mut self, kg: f64, speed: f64, radius_mm: f64, down: f64) {
        self.let_ram_go_at(None, (kg, speed, radius_mm), down);
    }

    /// The same at the front of what lies over his bone `behind`, or of his belly.
    pub(super) fn let_ram_go_at(
        &mut self,
        behind: Option<usize>,
        (kg, speed, radius_mm): (f64, f64, f64),
        down: f64,
    ) {
        let px = 1.0 / self.mm_per_px();
        let frame = crate::world_frame();
        let y = frame.origin.y + down * frame.height;
        let radius = radius_mm * px;
        let trunk = self.bodies[0].fighter.as_ref().expect("a fighter").pelvis;
        let trunk = self.bones[behind.unwrap_or(trunk)].sheet;
        // Where its middle is as it first touches his skin.
        let mut from = f64::MIN;
        for spring in &self.springs {
            let ends = [spring.a, spring.b].map(|end| &self.points[end]);
            if spring.layer != TissueLayer::Skin
                || (ends.iter()).any(|end| end.sheet != trunk || end.body != 0)
            {
                continue;
            }
            for step in 0..=10 {
                let at = lerp(ends[0].position, ends[1].position, f64::from(step) / 10.0);
                let off = at.y - y;
                if off.abs() < radius {
                    from = from.max(at.x + (radius * radius - off * off).sqrt());
                }
            }
        }
        self.ram = Some(Ram {
            at: Vec2 { x: from, y },
            velocity: Vec2 {
                x: -speed * 1000.0 * px,
                y: 0.0,
            },
            inertia: kg / KG_PER_MASS,
            radius,
            from,
            back: self.back_at(y, behind),
            behind,
            pushed: Vec::new(),
        });
    }

    /// Presses the belly with a rod let go at it, in place of a tool.
    pub(super) fn fly_ram(&mut self, dt: f64) {
        let Some(ram) = self.ram.clone() else {
            return;
        };
        let to = add(ram.at, scale(ram.velocity, dt));
        let shape = |at: Vec2| ToolContactShape {
            axis_start: at,
            axis_end: at,
            blade_normal: Vec2 { x: 1.0, y: 0.0 },
            radius: ram.radius - 1.0,
            influence: ram.radius,
            ..ToolContactShape::default()
        };
        let sweep = press::Sweep {
            shapes: [shape(ram.at), shape(to)],
            way: [ram.at, to],
            stiffness: f64::INFINITY,
        };
        let before = self.press.take();
        self.press = self.meet_tool(sweep, ram.velocity, ram.inertia, None, before);
    }

    /// Moves a rod let go at the belly on to where the step took it.
    pub(super) fn land_ram(&mut self, dt: f64) {
        let Some(mut ram) = self.ram.take() else {
            return;
        };
        let (at, velocity) = self
            .end_press()
            .unwrap_or((add(ram.at, scale(ram.velocity, dt)), ram.velocity));
        let mut trace = self
            .press
            .as_ref()
            .map_or(Vec::new(), |press| press.trace.clone());
        trace.push((at, velocity));
        let mm = self.mm_per_px();
        let h = dt / (trace.len() - 1).max(1) as f64;
        let before = ram.pushed.last().map_or(0.0, |last| last.0);
        let back = ram.back - self.back_at(ram.at.y, ram.behind);
        for (step, pair) in trace.windows(2).enumerate() {
            let force = (pair[1].1.x - pair[0].1.x) / h * ram.inertia * KG_PER_MASS * mm * 0.001;
            ram.pushed.push((
                before + (step + 1) as f64 * h,
                (ram.from - pair[1].0.x - back) * mm,
                force,
            ));
        }
        (ram.at, ram.velocity) = (at, velocity);
        self.ram = Some(ram);
    }
}

#[cfg(test)]
mod tests {
    use super::super::press::FINEST;
    use super::*;
    use crate::scenarios::{Gesture, Play, Scenario, SCENARIO_WIDTH};

    /// How a rod let go at a lone boxer's belly goes in (`Ram::pushed`), with
    /// `settings` changed.
    fn pushed(
        kg: f64,
        speed: f64,
        radius_mm: f64,
        settings: &[(&str, &str)],
    ) -> (World, Vec<(f64, f64, f64)>) {
        let mut materials = Materials::default();
        for (name, value) in settings {
            materials.set(name, value).expect("a setting");
        }
        let mut world = create_lone_boxer(materials);
        let dt = world.materials.fixed_dt;
        let idle = InputState::default();
        for _ in 0..60 {
            world.step(dt, &idle, SCENARIO_WIDTH);
        }
        world.let_ram_go(kg, speed, radius_mm, 0.42);
        for _ in 0..12 {
            world.step(dt, &idle, SCENARIO_WIDTH);
        }
        let pushed = world.ram.as_ref().expect("a rod").pushed.clone();
        (world, pushed)
    }

    /// How hard he pushed as the rod was first `deep` millimetres in.
    fn force_at(pushed: &[(f64, f64, f64)], deep: f64) -> Option<f64> {
        let mut last = (0.0, 0.0);
        for &(_, depth, force) in pushed {
            if depth >= deep {
                let share = (deep - last.0) / (depth - last.0).max(1.0e-9);
                return Some(last.1 + (force - last.1) * share);
            }
            last = (depth, force);
        }
        None
    }

    fn deepest(pushed: &[(f64, f64, f64)]) -> f64 {
        pushed.iter().map(|push| push.1).fold(0.0, f64::max)
    }

    /// The weights let go at him, with what a real belly would do: how many
    /// kilograms, how fast, and how thick from the middle, in millimetres.
    const WEIGHTS: [(&str, f64, f64, f64); 7] = [
        ("a sledgehammer, 2.5 m/s", 5.6, 2.5, 50.0),
        ("a sledgehammer, 5 m/s", 5.6, 5.0, 50.0),
        ("a sledgehammer, 10 m/s", 5.6, 10.0, 50.0),
        ("a fist, 8.5 m/s", 2.9, 8.5, 30.0),
        ("a bar of 32 kg, 3 m/s", 32.0, 3.0, 50.0),
        ("Cavanaugh's bar, 6.1 m/s", 32.0, 6.1, 50.0),
        ("Cavanaugh's bar, 9 m/s", 32.0, 9.0, 50.0),
    ];

    /// A weight let go at his belly goes about as far in as into a real one.
    /// Pushed by a bar of 32 kg at 6.1 m/s, as Cavanaugh et al. (1986) pushed
    /// dead bodies, it pushes back about as 21 to 27 kN/m do, a fifth less to
    /// a third more, over the 8 cm before the bar nears his backbone. Weights
    /// with less behind them stop as far in as that stiffness stops them, the
    /// slowest up to half as far again, since a real belly gives more easily at
    /// first. Nothing tears.
    #[test]
    fn a_belly_gives_as_far_as_a_real_one() {
        let torn = |world: &World| world.stats.broken_skin + world.stats.broken_muscle;
        let (world, bar) = pushed(32.0, 6.1, 50.0, &[]);
        for deep in [40.0, 60.0, 80.0] {
            let force = force_at(&bar, deep).expect("a bar so far in");
            assert!(
                force > 0.8 * 21.0 * deep && force < 1.33 * 27.0 * deep,
                "{force:.0} N at {deep} mm"
            );
        }
        assert_eq!(torn(&world), 0);
        for (kg, speed, radius, least, most) in [
            (5.6, 2.5, 50.0, 36.0, 62.0),
            (5.6, 5.0, 50.0, 65.0, 90.0),
            (2.9, 8.5, 30.0, 80.0, 110.0),
        ] {
            let (world, weight) = pushed(kg, speed, radius, &[]);
            let deep = deepest(&weight);
            assert!(
                deep > least && deep < most,
                "{kg} kg at {speed} m/s went {deep:.0} mm in"
            );
            assert_eq!(torn(&world), 0, "{kg} kg at {speed} m/s");
        }
    }

    /// Nobody touching him, the wall of his belly hardly pulls: it leaves his
    /// stance and his punches as they were without it.
    #[test]
    fn a_wall_pulls_little_while_nobody_strikes_it() {
        let play = "fist:0.95,0.05:wait=90:jab:wait=40:cross:wait=40:jab:cross:wait=60";
        let mut hardest: f64 = 0.0;
        watch(play, |world| {
            assert_eq!(world.front_walls.len(), 1);
            hardest = hardest.max(hardest_pull(world));
        });
        assert!(hardest < 160.0, "{hardest:.0} N");
    }

    /// A weight pressed slowly into him, wherever, is pushed out no faster than it
    /// came in. One that slid down into the crease of his hip met his thigh, whose top
    /// it had passed as part of the hip, as if pressed flat already, and was flung out
    /// at 2.5 m/s with 190 J from nowhere.
    #[test]
    fn a_weight_pressed_into_him_is_not_flung_out() {
        let downs: Vec<f64> = (0..12).map(|k| 0.30 + 0.03 * f64::from(k)).collect();
        let out = on_all_cores::all_in_order(downs.len(), |index| {
            let mut world = create_lone_boxer(Materials::default());
            let (dt, idle) = (world.materials.fixed_dt, InputState::default());
            world.let_ram_go(60.0, 0.4, 30.0, downs[index]);
            let mut fastest = 0.0f64;
            for _ in 0..40 {
                world.step(dt, &idle, SCENARIO_WIDTH);
                let speed = world.ram.as_ref().expect("a weight").velocity.x;
                fastest = fastest.max(speed * world.mm_per_px() * 0.001);
            }
            fastest
        });
        println!("flung out at {out:.2?} m/s");
        for (down, out) in downs.iter().zip(out) {
            assert!(out < 0.4, "pressed {down:.2} down: out at {out:.2} m/s");
        }
    }

    /// Where the wall is cut through it holds nothing any more, and the rest of
    /// it holds on.
    #[test]
    fn a_wall_cut_through_pulls_no_more_there() {
        let pulls = |cut: bool| {
            let mut world = create_lone_boxer(Materials::default());
            let (dt, idle) = (world.materials.fixed_dt, InputState::default());
            let middle = world.front_walls[0].links.len() / 2;
            if cut {
                let fiber = world.front_walls[0].links[middle].fiber;
                world.break_spring(fiber);
            }
            world.let_ram_go(5.6, 5.0, 50.0, 0.42);
            let mut most = vec![0.0_f64; world.front_walls[0].links.len()];
            for _ in 0..6 {
                world.step(dt, &idle, SCENARIO_WIDTH);
                for (most, link) in most.iter_mut().zip(&world.front_walls[0].links) {
                    *most = most.max(-link.impulse);
                }
            }
            (most[middle], most.iter().sum::<f64>())
        };
        let ((whole, _), (cut, rest)) = (pulls(false), pulls(true));
        assert!(whole > 0.0, "a whole wall does not pull");
        assert_eq!(cut, 0.0);
        assert!(rest > 0.0, "the rest of a cut wall does not pull");
    }

    /// A step of more substeps moves him as one of the usual number does: what
    /// every joint, muscle and fiber of him pulls with goes on, as hard. Steps
    /// of four times the substeps, asked for by a weight of a hundredth of a
    /// gram that moves nothing itself, settle him up to 1.4 px elsewhere on
    /// their own account, solving his feet on the floor more exactly; so over a
    /// dozen steps, every second one of them such a step, his bones must stay
    /// near the way between where the usual steps have them and where such steps
    /// alone do. With each pull carried on as the same impulse over a substep
    /// four times shorter or longer they strayed far from it.
    #[test]
    fn a_step_of_more_substeps_moves_him_alike() {
        let mut usual = create_lone_boxer(Materials::default());
        let (dt, idle) = (usual.materials.fixed_dt, InputState::default());
        for _ in 0..30 {
            usual.step(dt, &idle, SCENARIO_WIDTH);
        }
        let (mut mixed, mut fine) = (usual.clone(), usual.clone());
        let mut astray: f64 = 0.0;
        for step in 0..12 {
            usual.step(dt, &idle, SCENARIO_WIDTH);
            for (world, finer) in [(&mut mixed, step % 2 == 0), (&mut fine, true)] {
                world.ram = None;
                if finer {
                    world.let_ram_go(1.0e-5, 12.0, 50.0, 0.42);
                }
                world.step(dt, &idle, SCENARIO_WIDTH);
                if finer {
                    let press = world.press.as_ref().expect("a weight that touches him");
                    assert_eq!(press.trace.len(), 4 * FINEST, "substeps");
                }
                assert_eq!(world.materials.substeps, usual.materials.substeps);
            }
            for ((from, at), to) in usual.bones.iter().zip(&mixed.bones).zip(&fine.bones) {
                for (from, at, to) in [(from.a, at.a, to.a), (from.b, at.b, to.b)] {
                    astray = astray.max(distance_to_segment(at, from, to));
                }
            }
        }
        assert!(astray < 1.0, "a bone of his strays {astray:.2} px");
    }

    /// Mirrored, he has the mirror image of his wall.
    #[test]
    fn a_mirrored_belly_has_the_mirror_image_of_its_wall() {
        let world = create_lone_boxer(Materials::default());
        let middle = SCENARIO_WIDTH * 0.5;
        let mirrored = world.mirrored(middle);
        let (wall, image) = (&world.front_walls[0], &mirrored.front_walls[0]);
        for end in 0..wall.nodes.len() + 2 {
            let (at, there) = (world.wall_place(wall, end), mirrored.wall_place(image, end));
            let gap = hypot(2.0 * middle - at.x - there.x, at.y - there.y);
            assert!(gap < 1.0e-6, "end {end} is {gap} px off");
        }
    }

    /// Prints how hard the belly pushes back as weights go into it, beside
    /// what a real one does (`docs/INJURY_REFERENCE.md`, How far a belly
    /// gives): `cargo test --release --lib print_pressed_belly -- --ignored
    /// --nocapture`, `RP_SET` for settings.
    #[test]
    #[ignore = "a read-out"]
    fn print_pressed_belly() {
        let given = crate::scenarios::settings_given();
        let settings: Vec<(&str, &str)> = (given.iter())
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let depths = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0];
        let head: String = depths.iter().map(|deep| format!("{deep:>7.0}")).collect();
        println!(
            "{:<28}{head}   deepest, mm   by 21 to 27 kN/m   torn",
            "newtons at, mm"
        );
        for (what, stiffness) in [("real, Cavanaugh 1986", 21.0), ("real, Hardy 2001", 27.0)] {
            let line: String = depths
                .iter()
                .map(|deep| format!("{:>7.0}", deep * stiffness))
                .collect();
            println!("{what:<28}{line}");
        }
        for (what, kg, speed, radius) in WEIGHTS {
            let (world, pushed) = pushed(kg, speed, radius, &settings);
            let line: String = (depths.iter())
                .map(|&deep| {
                    force_at(&pushed, deep).map_or("      -".into(), |n| format!("{n:>7.0}"))
                })
                .collect();
            let real = |stiffness: f64| (kg * speed * speed / stiffness).sqrt() * 1000.0;
            println!(
                "{what:<28}{line}   {:>7.0}       {:>4.0} to {:>3.0}       {}",
                deepest(&pushed),
                real(27_000.0),
                real(21_000.0),
                world.stats.broken_skin + world.stats.broken_muscle,
            );
        }
    }

    /// Plays `play` on a lone boxer, looking at him after each step.
    fn watch(play: &str, mut look: impl FnMut(&World)) {
        let scenario = Scenario::custom(Play::Gesture(Gesture::parse(play).expect("a gesture")));
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        for frame in 0..scenario.frames() {
            let input = scenario.input(frame, dt, crate::world_frame());
            world.step(dt, &input, SCENARIO_WIDTH);
            look(&world);
        }
    }

    /// The hardest any link of his front wall pulls now, in newtons.
    fn hardest_pull(world: &World) -> f64 {
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        (world.front_walls.iter())
            .flat_map(|wall| &wall.links)
            .map(|link| -link.impulse / (h * world.newtons()))
            .fold(0.0, f64::max)
    }
}
