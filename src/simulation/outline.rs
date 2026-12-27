//! Contact between parts of the body's own outline. The skin and muscle sheets
//! are flat meshes, each bounded by one outline loop that runs down the outside
//! of an arm, round the hand, up its inside, and down the side of the chest, so
//! the inside of the arm and the side of the chest are stretches of the same
//! outline facing each other across a gap. Nothing else keeps them apart: an
//! arm driven inward would slide over the chest and stretch the skin at the
//! armpit until it tore. Here an outline point that passes behind a stretch of
//! outline far from it along the loop is pushed back out, and pushes that
//! stretch in, as an arm pressed against the chest, a hand against a thigh, or
//! one leg against the other do.

use super::soft::KG_PER_MASS;
use super::*;

/// Outline points this close along the loop are neighbors, which the
/// outline's own springs keep in place.
const OUTLINE_NEIGHBORS: usize = 6;
/// How deep behind a stretch of outline, in point spacings, a point can be
/// pushed back out from: about as far as a limb moves in one step.
const OUTLINE_CONTACT_DEPTH: f64 = 2.5;
/// How far apart, in point spacings, a point and a stretch of outline may be
/// at the start of a step to be checked during it.
const OUTLINE_CONTACT_REACH: f64 = 1.6;
/// Share of an overlap each solver pass removes.
const OUTLINE_CONTACT_STIFFNESS: f64 = 0.8;
/// The fastest an overlap is pushed apart, in metres a second: Box2D's
/// `contactSpeed` (3 m/s), which keeps a deep overlap from throwing what it
/// pushes out.
const OUTLINE_PUSH_SPEED: f64 = 3.0;
/// How far inside the skin, in pixels, a closed break's piece that reached
/// it is held: a sliver of the skin's own thickness.
const SKIN_HOLDS_PIECE_MARGIN: f64 = 0.5;
/// How far outside the skin, in point spacings, a closed break's piece is
/// still drawn back in: past that it is out, through skin that let it go.
const SKIN_HOLDS_PIECE_REACH: f64 = 1.5;

/// One closed outline of a tissue sheet, in order along the loop.
#[derive(Clone, Debug)]
pub(super) struct OutlineLoop {
    points: Vec<usize>,
    /// The spring along each outline edge, from each point to the next; a
    /// torn edge is no longer a surface anything can press against.
    edge_springs: Vec<Option<usize>>,
    /// Turns an edge's left-hand perpendicular into its outward normal.
    outward: f64,
}

/// A point that may touch a stretch of outline this step: the edge from loop
/// position `edge` to the next.
#[derive(Clone, Copy, Debug)]
pub(super) struct OutlinePair {
    pub(super) outline: usize,
    pub(super) point: usize,
    pub(super) edge: usize,
}

impl OutlineLoop {
    /// The loop's points, in order along it.
    pub(super) fn points(&self) -> &[usize] {
        &self.points
    }

    /// Which way out of the sheet an edge's left-hand perpendicular points:
    /// 1 or -1.
    pub(super) fn outward(&self) -> f64 {
        self.outward
    }

    /// The spring along edge `edge`, from its point to the next, if any.
    pub(super) fn edge_spring(&self, edge: usize) -> Option<usize> {
        self.edge_springs.get(edge).copied().flatten()
    }

    /// The loop moved to follow `points` points and `springs` springs
    /// already in a world it joins (`World::add_body`).
    pub(super) fn move_indices(&mut self, points: usize, springs: usize) {
        for point in &mut self.points {
            *point += points;
        }
        for spring in self.edge_springs.iter_mut().flatten() {
            *spring += springs;
        }
    }

    /// The loop of the body mirrored left to right: the same points in the
    /// same order run round the other way, so its outward side turns
    /// (`World::mirrored`).
    pub(super) fn mirror(&mut self) {
        self.outward = -self.outward;
    }
}

impl World {
    /// Adds a closed outline of a tissue sheet, given in order along it.
    pub(super) fn add_outline_loop(&mut self, points: Vec<usize>) {
        if points.len() < 3 {
            return;
        }
        let mut doubled_area = 0.0;
        for (index, &a) in points.iter().enumerate() {
            let b = points[(index + 1) % points.len()];
            let (pa, pb) = (self.points[a].home, self.points[b].home);
            doubled_area += pa.x * pb.y - pb.x * pa.y;
        }
        let spring_between: HashMap<(usize, usize), usize> = self
            .springs
            .iter()
            .enumerate()
            .map(|(index, spring)| ((spring.a.min(spring.b), spring.a.max(spring.b)), index))
            .collect();
        let edge_springs = (0..points.len())
            .map(|index| {
                let (a, b) = (points[index], points[(index + 1) % points.len()]);
                spring_between.get(&(a.min(b), a.max(b))).copied()
            })
            .collect();
        self.outlines.push(OutlineLoop {
            points,
            edge_springs,
            outward: if doubled_area > 0.0 { -1.0 } else { 1.0 },
        });
    }

    /// Keeps the outline loops on the copies of `point` after a cut split it
    /// into `copies` (the point among them): each stretch of outline follows
    /// the copy its spring went to, and where the two stretches meeting at
    /// the point went to different copies, the loop crosses the cut's mouth
    /// between them, which is no surface to press against.
    pub(super) fn follow_split_outline(&mut self, point: usize, copies: &[usize]) {
        let springs = &self.springs;
        let holder = |spring: Option<usize>| {
            spring.and_then(|index| {
                let spring = springs[index];
                copies
                    .iter()
                    .copied()
                    .find(|&copy| spring.a == copy || spring.b == copy)
            })
        };
        for outline in &mut self.outlines {
            let count = outline.points.len();
            let Some(position) = outline.points.iter().position(|&p| p == point) else {
                continue;
            };
            let previous = (position + count - 1) % count;
            let before = holder(outline.edge_springs[previous]).unwrap_or(point);
            let after = holder(outline.edge_springs[position]).unwrap_or(point);
            outline.points[position] = before;
            if after != before {
                outline.points.insert(position + 1, after);
                let onward = outline.edge_springs[position];
                outline.edge_springs[position] = None;
                outline.edge_springs.insert(position + 1, onward);
            }
        }
    }

    /// The skin rests stretched (`tissue.rs`), so it pulls each point of its
    /// outline inward, and in a hollow such as the armpit outward; in a body
    /// the skin runs on round the back there and the flesh inside holds it.
    /// Measures that pull at rest, from the skin that still holds together
    /// there, which `pull_outline_round` then holds against: where the skin
    /// is cut or torn, the pull it carried is gone, and the edge draws back.
    /// Skin cut free of the body's skin has no body behind it, and is held by
    /// nothing.
    ///
    /// Measured for the whole body as it is `built`. Once skin breaks
    /// (`outline_wrap_stale`), only a point beside the break is held anew:
    /// where all the skin round a point is whole, its hold is what it was.
    /// Measured again everywhere, it jumped wherever the flesh had been given
    /// another stiffness since it was first measured, as at the neck and the
    /// back, and tore whole skin there.
    pub(super) fn measure_outline_wrap(&mut self, built: bool) {
        let homes: Vec<Vec2> = self.points.iter().map(|point| point.home).collect();
        // A shoulder's skin rests as the shoulder has slid. Measured so from where it was
        // built, a slit in it was held against 1,300 times its weight, and flew off.
        let (force, broken) = self.with_shoulders_as_built(|world| world.skin_pull(&homes));
        let joined = self.skin_joined_to_body();
        let before: Vec<Vec2> = self.point_holds.iter().map(|hold| hold.wrap).collect();
        for hold in &mut self.point_holds {
            hold.wrap = Vec2::default();
        }
        for outline in &self.outlines {
            for &point in &outline.points {
                // Where a tear or a cut runs through the outline, the skin
                // round the back is open there too, and holds nothing: a
                // light scrap of torn skin held as if whole was thrown.
                let skin = &self.points[point];
                if skin.layer == TissueLayer::Skin && joined[point] && !skin.on_cut {
                    self.point_holds[point].wrap = if built || broken[point] {
                        scale(force[point], -1.0)
                    } else {
                        before[point]
                    };
                }
            }
        }
        self.outline_wrap_stale = false;
    }

    /// Which skin points their body's skin still holds: the largest piece of
    /// skin the intact springs of each sheet of each body join together
    /// (a side-view fighter's limbs are sheets of their own, `fighter.rs`).
    /// A flap cut free is a piece of its own. Taking the largest piece in
    /// the whole world, a second fighter's skin counted as cut free of the
    /// first's.
    fn skin_joined_to_body(&self) -> Vec<bool> {
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); self.points.len()];
        for spring in &self.springs {
            if spring.broken || spring.layer != TissueLayer::Skin {
                continue;
            }
            if self.points[spring.a].is_ghost() || self.points[spring.b].is_ghost() {
                continue;
            }
            neighbours[spring.a].push(spring.b);
            neighbours[spring.b].push(spring.a);
        }
        // Each skin point's piece, numbered in the order the pieces are met.
        let mut piece = vec![usize::MAX; self.points.len()];
        // Each piece's size and the body and sheet it is of.
        let mut sizes: Vec<(usize, (u8, u8))> = Vec::new();
        for start in 0..self.points.len() {
            if piece[start] != usize::MAX || self.points[start].layer != TissueLayer::Skin {
                continue;
            }
            let number = sizes.len();
            let mut size = 0usize;
            let mut stack = vec![start];
            piece[start] = number;
            while let Some(index) = stack.pop() {
                size += 1;
                for &next in &neighbours[index] {
                    if piece[next] == usize::MAX {
                        piece[next] = number;
                        stack.push(next);
                    }
                }
            }
            sizes.push((size, (self.points[start].body, self.points[start].sheet)));
        }
        // The first of the largest pieces of each sheet, so the choice is
        // the same in every build.
        let mut whole = vec![false; sizes.len()];
        for number in 0..sizes.len() {
            let (size, sheet) = sizes[number];
            let largest = (0..sizes.len()).all(|other| {
                let (other_size, other_sheet) = sizes[other];
                other_sheet != sheet || other_size < size || (other_size == size && other >= number)
            });
            whole[number] = largest;
        }
        piece
            .iter()
            .map(|&number| whole.get(number).copied().unwrap_or(false))
            .collect()
    }

    /// The net pull the skin's springs and triangles that still hold real
    /// flesh put on each point lying at `places`, and
    /// whether any of the skin at the point is broken. A piece of a cut
    /// reaching a ghost holds no flesh across the cut, and pulls nothing
    /// there.
    fn skin_pull(&self, places: &[Vec2]) -> (Vec<Vec2>, Vec<bool>) {
        let mut force = vec![Vec2::default(); self.points.len()];
        let mut broken = vec![false; self.points.len()];
        let real = |index: usize| !self.points[index].is_ghost();
        for spring in &self.springs {
            if spring.layer != TissueLayer::Skin {
                continue;
            }
            if spring.broken || !real(spring.a) || !real(spring.b) {
                broken[spring.a] = true;
                broken[spring.b] = true;
                continue;
            }
            let (a, b) = (places[spring.a], places[spring.b]);
            let along = subtract(b, a);
            let length = hypot(along.x, along.y);
            if length < EPSILON {
                continue;
            }
            let (stiffness, rest) = self.spring_stiffness_at(spring, length);
            let pull = scale(along, stiffness / KG_PER_MASS * (length - rest) / length);
            force[spring.a] = add(force[spring.a], pull);
            force[spring.b] = subtract(force[spring.b], pull);
        }
        for area in &self.areas {
            if area.layer != TissueLayer::Skin || area.rest_area.abs() <= EPSILON {
                continue;
            }
            let corners = [area.a, area.b, area.c];
            if !self.area_alive(area) || !corners.into_iter().all(real) {
                for corner in corners {
                    broken[corner] = true;
                }
                continue;
            }
            let [a, b, c] = corners.map(|corner| places[corner]);
            let rest_area = area.rest_area;
            let stiffness = area.stiffness / KG_PER_MASS / rest_area.abs();
            let squeeze = stiffness * (signed_area(a, b, c) - rest_area);
            let gradients = [
                Vec2 {
                    x: (b.y - c.y) * 0.5,
                    y: (c.x - b.x) * 0.5,
                },
                Vec2 {
                    x: (c.y - a.y) * 0.5,
                    y: (a.x - c.x) * 0.5,
                },
                Vec2 {
                    x: (a.y - b.y) * 0.5,
                    y: (b.x - a.x) * 0.5,
                },
            ];
            for (corner, gradient) in corners.into_iter().zip(gradients) {
                force[corner] = subtract(force[corner], scale(gradient, squeeze));
            }
        }
        (force, broken)
    }

    /// Holds each point of the skin's outline against the pull its skin
    /// carried at rest (`measure_outline_wrap`), as a steady load that turns
    /// with the bones the point keeps its place on, so it holds a raised or
    /// lowered limb's skin as it held it in the guard: one that turned with
    /// the outline itself would drive it round in a flutter.
    ///
    /// All round a straight limb these loads balance. They do not where a
    /// back bends or a bone is in two, since they turn with either part, nor
    /// where the skin is cut: a bent or a stabbed fighter was pushed by up to
    /// 16% of his weight from nowhere, and a limp arm with a broken forearm
    /// swung over his head. So what they give a side-view fighter's skin, the
    /// bones under it take back, as the flesh it lies on would: all of the
    /// lone boxer's (`Materials::skin_hold_answered`), and of the game's
    /// fighters those in a sheet of flesh that holds a broken one, and all of
    /// one that is knocked out. Standing, its AI has learned to bear them; limp,
    /// it hung by them: they pull its head up with 70 to 80 N, where the head
    /// weighs 42. With faces, whose noses and chins make them stronger, 34 of 47
    /// heads were still over 45 cm up a second and a half after a knockout in 400
    /// random fights, and 22 of 45 since it takes them back (2026-12-25).
    pub(super) fn pull_outline_round(&mut self, h: f64) {
        if self.outline_wrap_stale {
            self.measure_outline_wrap(false);
        }
        let turns = self.bone_turns();
        // Which sheets of each body's flesh have their hold given back.
        let mut answer: Vec<Vec<bool>> = (0..self.bodies.len())
            .map(|body| {
                let all = self.materials.skin_hold_answered || self.knocked_out(body);
                vec![all; crate::profile::Part::BY_SHEET.len()]
            })
            .collect();
        for bone in self.bones.iter().filter(|bone| bone.fractured) {
            let sheets = answer.get_mut(usize::from(bone.body));
            if let Some(given) = sheets.and_then(|of| of.get_mut(usize::from(bone.sheet))) {
                *given = true;
            }
        }
        let given_back = |point: &Point| -> bool {
            let sheets = answer.get(usize::from(point.body));
            sheets.is_some_and(|of| of.get(usize::from(point.sheet)) == Some(&true))
        };
        self.outline_back.clear();
        if answer.iter().flatten().any(|&given| given) {
            self.outline_back
                .resize(self.bones.len(), (Vec2::default(), 0.0));
        }
        for index in 0..self.points.len() {
            let point = self.points[index];
            let hold = self.point_holds[index];
            if hold.wrap == Vec2::default()
                || point.pinned
                || !is_flesh(&self.flesh, index)
                || self.has_come_off(index)
            {
                continue;
            }
            let binding = hold.posture;
            let gives_back = given_back(&point);
            let mut wrap = Vec2::default();
            let mut held = 0.0;
            for slot in 0..2 {
                let bone = binding.bones[slot];
                let Some(&(cos, sin)) = turns.get(bone) else {
                    continue;
                };
                let weight = binding.weights[slot];
                let load = Vec2 {
                    x: weight * (hold.wrap.x * cos - hold.wrap.y * sin),
                    y: weight * (hold.wrap.x * sin + hold.wrap.y * cos),
                };
                wrap = add(wrap, load);
                held += weight;
                if gives_back {
                    let held = &self.bones[bone];
                    let lever =
                        subtract(point.previous, midpoint(held.previous_a, held.previous_b));
                    let (push, turn) = &mut self.outline_back[bone];
                    *push = subtract(*push, load);
                    *turn -= cross(lever, load);
                }
            }
            if held <= 0.0 {
                wrap = hold.wrap;
            }
            let shift = scale(wrap, h * h / point.mass.max(EPSILON));
            self.points[index].position = add(point.position, shift);
        }
    }

    /// Gives the bones back what the outline's hold gave the skin over them
    /// this substep (`pull_outline_round`), once it is known which carry
    /// their flesh with them: those are pushed with it (`sides.rs`). Pushed
    /// bare, a tenth of a kilogram of vertebra under two of flesh, a back flew
    /// apart in a step.
    pub(super) fn give_outline_back(&mut self, h: f64) {
        let owed = std::mem::take(&mut self.outline_back);
        for (bone, &(push, turn)) in owed.iter().enumerate() {
            if push == Vec2::default() && turn == 0.0 {
                continue;
            }
            let (push, turn) = (scale(push, h), turn * h);
            if let Some(piece) = self.side_piece(bone).or_else(|| self.shaped_piece(bone)) {
                let held = &self.bones[piece.bone];
                let middle = midpoint(held.previous_a, held.previous_b);
                self.push_piece(&piece, subtract(middle, piece.centre), push, h);
                self.turn_piece(&piece, turn, h);
            } else {
                self.push_bare_bone(bone, push, turn, h);
            }
        }
        self.outline_back = owed;
        self.outline_back.clear();
        self.move_flesh_with_sides();
    }

    /// How far each bone has turned since the body was built, as the cosine
    /// and sine of the angle.
    fn bone_turns(&self) -> Vec<(f64, f64)> {
        self.bones
            .iter()
            .map(|bone| {
                let now = subtract(bone.b, bone.a);
                let built = subtract(bone.home_b, bone.home_a);
                let lengths = (dot(now, now) * dot(built, built)).sqrt().max(EPSILON);
                (dot(built, now) / lengths, cross(built, now) / lengths)
            })
            .collect()
    }

    /// Finds the points and stretches of outline close enough to touch on
    /// this step, so each solver pass checks only those.
    pub(super) fn gather_outline_pairs(&mut self) {
        self.outline_pairs.clear();
        if self.outlines.is_empty() {
            return;
        }
        let spacing = self.materials.point_spacing.max(1.0);
        let reach = spacing * OUTLINE_CONTACT_REACH;
        let cell = spacing * 2.0;
        let mut grid = std::mem::take(&mut self.grid);
        for (outline_index, outline) in self.outlines.iter().enumerate() {
            let count = outline.points.len();
            // Each edge goes in every cell within reach of it. A torn edge, or
            // one of flesh torn away, is no longer a surface anything can
            // press against.
            grid.build_boxes(
                cell,
                (0..count)
                    .filter(|&edge| {
                        outline.edge_springs[edge].is_some_and(|spring| {
                            !self.springs[spring].broken
                                && self.spring_in_flesh(self.springs[spring])
                        })
                    })
                    .map(|edge| {
                        let a = self.points[outline.points[edge]].position;
                        let b = self.points[outline.points[(edge + 1) % count]].position;
                        (edge, segment_aabb(a, b, reach))
                    }),
            );
            for (position, &point) in outline.points.iter().enumerate() {
                // Flesh torn away is not surface.
                if !is_flesh(&self.flesh, point) {
                    continue;
                }
                let p = self.points[point].position;
                for &edge in grid.at(p) {
                    let edge = edge as usize;
                    let next = (edge + 1) % count;
                    if loop_distance(position, edge, count) <= OUTLINE_NEIGHBORS
                        || loop_distance(position, next, count) <= OUTLINE_NEIGHBORS
                    {
                        continue;
                    }
                    let a = self.points[outline.points[edge]].position;
                    let b = self.points[outline.points[next]].position;
                    // Only surfaces that face each other across a gap in the
                    // body's rest shape can press together; the far side of
                    // the same limb lies behind its outline even at rest.
                    let (home_a, home_b) = (
                        self.points[outline.points[edge]].home,
                        self.points[outline.points[next]].home,
                    );
                    let faces_across_gap = outward_normal(home_a, home_b, outline.outward)
                        .is_some_and(|normal| {
                            dot(subtract(self.points[point].home, home_a), normal) > 0.0
                        });
                    if faces_across_gap && distance_to_segment(p, a, b) <= reach {
                        self.outline_pairs.push(OutlinePair {
                            outline: outline_index,
                            point,
                            edge,
                        });
                    }
                }
            }
            // Another body's skin presses on this one's, as two fighters'
            // arms meet: any of its outline points in front of a stretch of
            // this outline that faced it where the bodies stood. Only skin
            // meets skin; the muscle sheet's outline lies under it.
            let first =
                |outline: &OutlineLoop| outline.points.first().map(|&point| self.points[point]);
            let Some(this) = first(outline).filter(|point| point.layer == TissueLayer::Skin) else {
                continue;
            };
            for other in &self.outlines {
                // Only parts in each other's way: a side-view fighter's arm
                // held beside it meets nothing of the other fighter
                // (`World::parts_meet`).
                if !first(other).is_some_and(|point| {
                    point.layer == TissueLayer::Skin
                        && point.body != this.body
                        && self.parts_meet((this.body, this.sheet), (point.body, point.sheet))
                }) {
                    continue;
                }
                for &point in &other.points {
                    if !is_flesh(&self.flesh, point) {
                        continue;
                    }
                    let p = self.points[point].position;
                    for &edge in grid.at(p) {
                        let edge = edge as usize;
                        let next = (edge + 1) % count;
                        let (home_a, home_b) = (
                            self.points[outline.points[edge]].home,
                            self.points[outline.points[next]].home,
                        );
                        let faces =
                            outward_normal(home_a, home_b, outline.outward).is_some_and(|normal| {
                                dot(subtract(self.points[point].home, home_a), normal) > 0.0
                            });
                        let a = self.points[outline.points[edge]].position;
                        let b = self.points[outline.points[next]].position;
                        if faces && distance_to_segment(p, a, b) <= reach {
                            self.outline_pairs.push(OutlinePair {
                                outline: outline_index,
                                point,
                                edge,
                            });
                        }
                    }
                }
            }
        }
        self.grid = grid;
        self.find_flesh_under_skin();
    }

    /// The muscle the fat ties under each skin point a pair between two
    /// bodies touches, which that pair presses with it, and how many of
    /// those skin points each such muscle point is tied to.
    fn find_flesh_under_skin(&mut self) {
        self.flesh_under_skin.clear();
        self.flesh_ties.clear();
        let mut touched = Vec::new();
        for pair in &self.outline_pairs {
            let outline = &self.outlines[pair.outline];
            let count = outline.points.len();
            let (a, b) = (
                outline.points[pair.edge],
                outline.points[(pair.edge + 1) % count],
            );
            if self.points[pair.point].body != self.points[a].body {
                touched.extend([pair.point, a, b]);
            }
        }
        if touched.is_empty() {
            return;
        }
        touched.sort_unstable();
        touched.dedup();
        for attachment in &self.attachments {
            if !attachment.broken && touched.binary_search(&attachment.skin_point).is_ok() {
                self.flesh_under_skin
                    .push((attachment.skin_point, attachment.muscle_point));
            }
        }
        self.flesh_under_skin.sort_unstable();
        let mut muscles: Vec<usize> = self
            .flesh_under_skin
            .iter()
            .map(|&(_, muscle)| muscle)
            .collect();
        muscles.sort_unstable();
        for muscle in muscles {
            match self.flesh_ties.last_mut() {
                Some((last, count)) if *last == muscle => *count += 1,
                _ => self.flesh_ties.push((muscle, 1)),
            }
        }
    }

    /// The muscle points the fat ties under skin point `skin`, which a pair
    /// between two bodies presses with it, each with how many such skin
    /// points it is tied to.
    fn flesh_under(&self, skin: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let from = self
            .flesh_under_skin
            .partition_point(|&(point, _)| point < skin);
        self.flesh_under_skin[from..]
            .iter()
            .take_while(move |&&(point, _)| point == skin)
            .map(|&(_, muscle)| {
                let ties = self
                    .flesh_ties
                    .binary_search_by_key(&muscle, |&(muscle, _)| muscle)
                    .map_or(1, |index| self.flesh_ties[index].1);
                (muscle, ties)
            })
    }

    /// The skin holds a closed break's pieces in: a piece's end or middle
    /// found outside the skin's outline, beside a stretch of whole skin, is
    /// pushed back in and the skin out over it, split by mass, as skin tents
    /// over a broken bone it is not pierced by. Only an open break's pieces
    /// cut their way out (`cuts_skin`); where the skin is torn or cut, or the
    /// flesh at it torn away, nothing holds them. Without it a closed break's
    /// piece slid out past the skin below the elbow, or was left in the gap
    /// of the elbow's crease as the elbow opened round it.
    pub(super) fn hold_closed_pieces_in_the_skin(&mut self) {
        let max_push = OUTLINE_PUSH_SPEED * 1000.0 / self.mm_per_px() * self.solver_dt;
        let reach = SKIN_HOLDS_PIECE_REACH * self.materials.point_spacing;
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            if !(bone.fractured || bone.splinter) || bone.open_break || bone.pinned {
                continue;
            }
            // The skin holds every other bone in (`skin_hold.rs`).
            if self.skin_holds(&bone) {
                continue;
            }
            // Each end and the middle, and how much of what moves it each end
            // takes.
            for (share_a, share_b) in [(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)] {
                let bone = self.bones[index];
                let at = add(scale(bone.a, share_a), scale(bone.b, share_b));
                let Some((pa, pb, t, normal, depth)) = self.skin_left_behind(at, reach, &bone)
                else {
                    continue;
                };
                let depth = depth + SKIN_HOLDS_PIECE_MARGIN;
                // The sample moves its two ends by their shares; the skin's
                // edge moves its two points by theirs.
                let w_end = bone.inverse_end_mass();
                let w_bone = w_end * (share_a * share_a + share_b * share_b);
                let (wa, wb) = (self.inverse_masses[pa], self.inverse_masses[pb]);
                let w_skin = (1.0 - t) * (1.0 - t) * wa + t * t * wb;
                let total = w_bone + w_skin;
                if total <= EPSILON {
                    continue;
                }
                let lambda = depth.min(max_push) / total;
                let bone_move = scale(normal, -lambda * w_end);
                let bone = &mut self.bones[index];
                bone.a = add(bone.a, scale(bone_move, share_a));
                bone.b = add(bone.b, scale(bone_move, share_b));
                self.points[pa].position = add(
                    self.points[pa].position,
                    scale(normal, lambda * (1.0 - t) * wa),
                );
                self.points[pb].position =
                    add(self.points[pb].position, scale(normal, lambda * t * wb));
                self.debug.skin_held_pieces += 1;
            }
        }
    }

    /// Whether `at`, on broken bone `piece`, lies outside the skin's outline
    /// with a stretch of the skin round `piece` whole within `reach`, the
    /// nearest such stretch: its two points, where along it `at` lies, its
    /// outward normal, and how far outside it `at` is. Skin round another
    /// part of the body does not hold it: held by the nearest skin, a smashed
    /// arm's pieces were held against the head, and the arm with them.
    fn skin_left_behind(
        &self,
        at: Vec2,
        reach: f64,
        piece: &BoneSegment,
    ) -> Option<(usize, usize, f64, Vec2, f64)> {
        for outline in &self.outlines {
            let count = outline.points.len();
            if count < 3 || self.points[outline.points[0]].layer != TissueLayer::Skin {
                continue;
            }
            // Inside the loop, by how many of its edges a line from `at`
            // running right crosses; and the nearest stretch of whole skin
            // round the piece.
            let mut inside = false;
            let mut nearest: Option<(f64, usize)> = None;
            for edge in 0..count {
                let (pa, pb) = (outline.points[edge], outline.points[(edge + 1) % count]);
                let (qa, qb) = (self.points[pa].position, self.points[pb].position);
                if (qa.y > at.y) != (qb.y > at.y)
                    && at.x < qa.x + (at.y - qa.y) / (qb.y - qa.y) * (qb.x - qa.x)
                {
                    inside = !inside;
                }
                let gap = distance(at, lerp(qa, qb, segment_t(at, qa, qb)));
                if gap >= reach || nearest.is_some_and(|(closest, _)| gap >= closest) {
                    continue;
                }
                let whole = outline.edge_springs[edge]
                    .is_some_and(|spring| !self.springs[spring].broken)
                    && is_flesh(&self.flesh, pa)
                    && is_flesh(&self.flesh, pb);
                if whole && self.skin_round(pa, piece) && self.skin_round(pb, piece) {
                    nearest = Some((gap, edge));
                }
            }
            if inside {
                return None;
            }
            let (_, edge) = nearest?;
            let (pa, pb) = (outline.points[edge], outline.points[(edge + 1) % count]);
            let (qa, qb) = (self.points[pa].position, self.points[pb].position);
            let side = subtract(qb, qa);
            let normal = normalized(
                scale(
                    Vec2 {
                        x: -side.y,
                        y: side.x,
                    },
                    outline.outward,
                ),
                Vec2::default(),
            );
            let t = segment_t(at, qa, qb);
            let depth = dot(subtract(at, lerp(qa, qb, t)), normal);
            return (depth > 0.0).then_some((pa, pb, t, normal, depth));
        }
        None
    }

    /// The limb whose bones mostly keep point `point` in its place, or the
    /// head and trunk's (`Limb::None`).
    fn body_part_of(&self, point: usize) -> Limb {
        let binding = self.point_holds[point].posture;
        let main = if binding.weights[1] > binding.weights[0] {
            binding.bones[1]
        } else {
            binding.bones[0]
        };
        self.bones.get(main).map_or(Limb::None, |bone| bone.limb)
    }

    /// Whether point `point` is flesh round broken bone `piece`: kept in its
    /// place by a bone of the same limb, or for the head and trunk, of the
    /// same part.
    pub(super) fn skin_round(&self, point: usize, piece: &BoneSegment) -> bool {
        let Some(hold) = self.point_holds.get(point) else {
            return false;
        };
        let binding = hold.posture;
        binding
            .bones
            .iter()
            .zip(binding.weights)
            .any(|(&index, weight)| {
                weight > 0.0
                    && self.bones.get(index).is_some_and(|bone| {
                        bone.limb == piece.limb
                            && (piece.limb != Limb::None || bone.part == piece.part)
                    })
            })
    }

    /// Pushes outline points out from behind the stretches of outline they
    /// pressed into, and those stretches back, split by mass.
    pub(super) fn solve_outline_contacts(&mut self) {
        let max_depth = self.materials.point_spacing * OUTLINE_CONTACT_DEPTH;
        // An overlap closes no faster than Box2D's contact speed: the moves
        // are speeds the step keeps, so a cut flap of skin that fell deep
        // into other skin was thrown out at 2,400 px/s in one substep.
        let max_push = OUTLINE_PUSH_SPEED * 1000.0 / self.mm_per_px() * self.solver_dt;
        // Each body's own outline first, one pair after another; then
        // between bodies, every push found from where both stood once their
        // own were done, and only then applied, so neither body is solved
        // first: one after the other, two fighters touching at rest drifted
        // off each other's mirror image.
        let mut between = Vec::new();
        let mut between_pieces: Vec<(usize, Vec2)> = Vec::new();
        for crossing in [false, true] {
            // Between bodies every push is found before any is applied, so a
            // skull or a fist pressing into the other body at several points
            // meets each push with its mass split among them, as a rigid
            // body solved by Jacobi passes does (Tonge, Benevolenski and
            // Voroshilov 2012): with all of its mass behind each, the pushes
            // added up to throw a landing fist back as many times too far as
            // it had points in the face it hit.
            let split = if crossing {
                self.piece_contacts_between_bodies(max_depth)
            } else {
                Vec::new()
            };
            let split = |bone: usize| split.get(bone).map_or(1.0, |&n| n.max(1) as f64);
            for pair_index in 0..self.outline_pairs.len() {
                let pair = self.outline_pairs[pair_index];
                let outline = &self.outlines[pair.outline];
                let count = outline.points.len();
                let ia = outline.points[pair.edge];
                let ib = outline.points[(pair.edge + 1) % count];
                if (self.points[pair.point].body != self.points[ia].body) != crossing
                    || (crossing && self.slid_past(&self.points[pair.point], &self.points[ia]))
                {
                    continue;
                }
                let Some((normal, t, separation)) = self.outline_overlap(pair, max_depth) else {
                    continue;
                };
                let (p, a, b) = (self.points[pair.point], self.points[ia], self.points[ib]);
                // Between two bodies a skin point presses with the muscle the
                // fat ties under it, as one column of flesh: pressing the skin
                // alone, two fighters' arms driven into each other dragged the
                // skin off the muscle until it tore. A point that moves as
                // part of a skull or a fist gives as its whole piece does at
                // it, and the push moves the piece (`shaped_bones.rs`), as a
                // rigid body takes a contact on its surface (Shinar, Schroeder
                // and Fedkiw 2008): pushed as a point alone, a landing fist's
                // skin was pushed off its knuckles' bone.
                let inverse = |index: usize, point: &Point| {
                    if point.pinned {
                        return 0.0;
                    }
                    if let Some((bone, mass, middle, inertia)) = self.pressed_piece(index) {
                        let arm = cross(subtract(point.previous, middle), normal);
                        return split(bone) * (1.0 / mass + arm * arm / inertia);
                    }
                    let column = if crossing {
                        self.flesh_under(index)
                            .map(|(muscle, ties)| self.points[muscle].mass / ties as f64)
                            .sum::<f64>()
                    } else {
                        0.0
                    };
                    1.0 / (point.mass + column).max(EPSILON)
                };
                let (wp, wa, wb) = (inverse(pair.point, &p), inverse(ia, &a), inverse(ib, &b));
                // A stretch both ends of which move with one skull or fist
                // gives as that piece does at the place pressed, not as two
                // points apart, which pushed it up to twice as hard.
                let one_piece = match (self.pressed_piece(ia), self.pressed_piece(ib)) {
                    (Some((bone, mass, middle, inertia)), Some((other, ..))) if bone == other => {
                        let at = add(a.previous, scale(subtract(b.previous, a.previous), t));
                        let arm = cross(subtract(at, middle), normal);
                        Some(split(bone) * (1.0 / mass + arm * arm / inertia))
                    }
                    _ => None,
                };
                let weight = match one_piece {
                    Some(edge) => wp + edge,
                    None => wp + wa * (1.0 - t) * (1.0 - t) + wb * t * t,
                };
                if weight <= EPSILON {
                    continue;
                }
                let push = (-separation * OUTLINE_CONTACT_STIFFNESS).min(max_push) / weight;
                // How far the push moves each point, and its share of the
                // push, which moves a skull or a fist the point is part of.
                let moves = [
                    (pair.point, scale(normal, push * wp), push),
                    (ia, scale(normal, -push * wa * (1.0 - t)), -push * (1.0 - t)),
                    (ib, scale(normal, -push * wb * t), -push * t),
                ];
                self.debug.outline_contacts += 1;
                if crossing {
                    let newton_seconds = 1.0 / (self.solver_dt.max(1.0e-9) * self.newtons());
                    if let Some(pushes) = self.pushes.as_mut() {
                        pushes.note_skin(
                            (p.body, p.sheet),
                            (a.body, a.sheet),
                            scale(normal, push * newton_seconds),
                        );
                    }
                    for (point, shift, share) in moves {
                        if self.moves_as_bone(point) {
                            between_pieces.push((point, scale(normal, share)));
                        } else {
                            between.push((point, shift));
                        }
                    }
                    self.debug.max_overlap_between_bodies =
                        self.debug.max_overlap_between_bodies.max(-separation);
                } else {
                    for (point, shift, share) in moves {
                        if let Some(piece) = self.bony_piece(point) {
                            self.push_piece_at(&piece, point, scale(normal, share));
                            self.move_flesh_with_sides();
                        } else {
                            self.points[point].position = add(self.points[point].position, shift);
                        }
                    }
                    if self.body_part_of(pair.point) != self.body_part_of(ia) {
                        self.debug.max_overlap_between_parts =
                            self.debug.max_overlap_between_parts.max(-separation);
                    }
                }
                self.debug.max_outline_overlap = self.debug.max_outline_overlap.max(-separation);
            }
        }
        // Each skin point moves as far as all its pushes take it, and each
        // muscle point under them as far as the skin points tied to it moved
        // on average.
        between.sort_unstable_by_key(|&(point, _)| point);
        let mut skin_moves: Vec<(usize, Vec2)> = Vec::new();
        for (point, shift) in between {
            match skin_moves.last_mut() {
                Some((last, total)) if *last == point => *total = add(*total, shift),
                _ => skin_moves.push((point, shift)),
            }
        }
        let mut muscle_moves: Vec<(usize, Vec2)> = Vec::new();
        for &(skin, shift) in &skin_moves {
            for (muscle, ties) in self.flesh_under(skin) {
                muscle_moves.push((muscle, scale(shift, 1.0 / ties as f64)));
            }
        }
        for (point, shift) in skin_moves.into_iter().chain(muscle_moves) {
            if !self.points[point].pinned {
                self.points[point].position = add(self.points[point].position, shift);
            }
        }
        // And each skull or fist as far as the pushes on its points take it.
        if !between_pieces.is_empty() {
            between_pieces.sort_by_key(|&(point, _)| point);
            for (point, push) in between_pieces {
                if let Some(piece) = self.bony_piece(point) {
                    self.push_piece_at(&piece, point, push);
                }
            }
            self.move_flesh_with_sides();
        }
    }

    /// The piece that point `point` moves with as part of a whole shaped
    /// bone: that bone's index, and the mass, middle, and turning inertia it
    /// gives with.
    fn pressed_piece(&self, point: usize) -> Option<(usize, f64, Vec2, f64)> {
        let piece = self.bony_piece(point)?;
        Some((piece.bone, piece.mass, piece.centre, piece.inertia))
    }

    /// Whether outline point `pair.point` lies behind its stretch of
    /// outline, pressed in no deeper than `max_depth`: the stretch's outward
    /// normal, how far along the stretch the point lies, and how far out in
    /// front of it, less than nought.
    fn outline_overlap(&self, pair: OutlinePair, max_depth: f64) -> Option<(Vec2, f64, f64)> {
        let outline = &self.outlines[pair.outline];
        let count = outline.points.len();
        let ia = outline.points[pair.edge];
        let ib = outline.points[(pair.edge + 1) % count];
        let (p, a, b) = (&self.points[pair.point], &self.points[ia], &self.points[ib]);
        let normal = outward_normal(a.position, b.position, outline.outward)?;
        let along = subtract(b.position, a.position);
        // A stretch of outline turned over in a crease, as the skin of the
        // armpit folds under an arm pressed to the chest, faces into the
        // body: it is no surface to press against, and a point in front of it
        // would read as deep behind it.
        if dot(along, subtract(b.home, a.home)) <= 0.0 {
            return None;
        }
        let t = dot(subtract(p.position, a.position), along) / dot(along, along);
        if !(0.0..=1.0).contains(&t) {
            return None;
        }
        let separation = dot(subtract(p.position, a.position), normal);
        if separation >= 0.0 || separation < -max_depth {
            return None;
        }
        Some((normal, t, separation))
    }

    /// How many of the outline contacts between two bodies each skull or
    /// fist takes part in, by its bone, with a point or a stretch of its own;
    /// empty where no bone has a shape of its own.
    fn piece_contacts_between_bodies(&self, max_depth: f64) -> Vec<u32> {
        if self.bony_flesh.is_empty() {
            return Vec::new();
        }
        let mut contacts = vec![0; self.bones.len()];
        for &pair in &self.outline_pairs {
            let outline = &self.outlines[pair.outline];
            let ia = outline.points[pair.edge];
            let ib = outline.points[(pair.edge + 1) % outline.points.len()];
            let (point, other) = (&self.points[pair.point], &self.points[ia]);
            if point.body == other.body || self.slid_past(point, other) {
                continue;
            }
            let pieces =
                [pair.point, ia, ib].map(|point| self.bony_piece(point).map(|piece| piece.bone));
            if pieces.iter().all(Option::is_none) || self.outline_overlap(pair, max_depth).is_none()
            {
                continue;
            }
            for (k, piece) in pieces.iter().enumerate() {
                if let Some(bone) = *piece {
                    if !pieces[..k].contains(&Some(bone)) {
                        contacts[bone] += 1;
                    }
                }
            }
        }
        contacts
    }
}

/// The outward normal of the outline edge from `a` to `b`.
pub(super) fn outward_normal(a: Vec2, b: Vec2, outward: f64) -> Option<Vec2> {
    let along = subtract(b, a);
    let length = hypot(along.x, along.y);
    (length > EPSILON).then(|| Vec2 {
        x: -along.y / length * outward,
        y: along.x / length * outward,
    })
}

/// Steps between two positions on a loop of `count`, the short way round.
fn loop_distance(a: usize, b: usize, count: usize) -> usize {
    let forward = a.abs_diff(b);
    forward.min(count - forward)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sheet shaped like a C, opening to the right: two arms 20 px apart
    /// whose inner faces look at each other across the gap, as an arm's
    /// inside does the chest's side. Its outline points lie 10 px apart,
    /// each joined to the next by a spring.
    fn c_shaped_sheet() -> World {
        let mut world = World::new(Materials::default());
        world.body_height = 561.6;
        let corners = [
            (0.0, 0.0),
            (100.0, 0.0),
            (100.0, 20.0),
            (20.0, 20.0),
            (20.0, 40.0),
            (100.0, 40.0),
            (100.0, 60.0),
            (0.0, 60.0),
        ];
        let mut loop_points = Vec::new();
        for (index, &(x0, y0)) in corners.iter().enumerate() {
            let (x1, y1) = corners[(index + 1) % corners.len()];
            let steps = (libm::hypot(x1 - x0, y1 - y0) / 10.0).round() as usize;
            for step in 0..steps {
                let t = step as f64 / steps as f64;
                let at = Vec2 {
                    x: x0 + (x1 - x0) * t,
                    y: y0 + (y1 - y0) * t,
                };
                let point = world.add_point(at, TissueLayer::Skin, false);
                world.points[point].mass = 1.0;
                loop_points.push(point);
            }
        }
        for index in 0..loop_points.len() {
            let (a, b) = (
                loop_points[index],
                loop_points[(index + 1) % loop_points.len()],
            );
            world.add_spring(a, b, TissueLayer::Skin, 1.0, 2.0, 1.0e9, false);
        }
        world.add_outline_loop(loop_points);
        world
    }

    /// The fiber of skin nearest the middle of body 0's first bone of `part`.
    fn skin_fiber_at(world: &World, part: BonePart) -> usize {
        let bone = world
            .bones
            .iter()
            .find(|bone| bone.body == 0 && bone.part == part)
            .expect("a body has every part");
        let middle = midpoint(bone.a, bone.b);
        let gap = |spring: &Spring| {
            distance(
                middle,
                midpoint(
                    world.points[spring.a].position,
                    world.points[spring.b].position,
                ),
            )
        };
        (0..world.springs.len())
            .filter(|&index| {
                let spring = &world.springs[index];
                spring.layer == TissueLayer::Skin && world.points[spring.a].body == 0
            })
            .min_by(|&p, &q| gap(&world.springs[p]).total_cmp(&gap(&world.springs[q])))
            .expect("a body has skin")
    }

    /// Skin breaking somewhere changes the hold on the outline there and
    /// nowhere else: measured again everywhere, the hold at the neck and the
    /// back, whose flesh is softened once it was first measured, came out a
    /// fraction of what it was.
    #[test]
    fn skin_breaking_somewhere_leaves_the_outline_held_elsewhere() {
        let mut world = create_side_fighters_at(Materials::default(), 1.2);
        {
            let before: Vec<Vec2> = world.point_holds.iter().map(|hold| hold.wrap).collect();
            let broken = skin_fiber_at(&world, BonePart::Shin);
            let (a, b) = (world.springs[broken].a, world.springs[broken].b);
            world.break_spring(broken);
            assert!(
                world.outline_wrap_stale,
                "the hold should be measured again"
            );
            world.pull_outline_round(0.0);
            let reach = 3.0 * world.materials.point_spacing;
            let changed: Vec<usize> = (0..before.len())
                .filter(|&index| world.point_holds[index].wrap != before[index])
                .filter(|&index| {
                    let at = world.points[index].home;
                    distance(at, world.points[a].home).min(distance(at, world.points[b].home))
                        > reach
                })
                .collect();
            assert!(
                changed.is_empty(),
                "{} points of the outline away from the break are held anew, the first by a hold gone from {:?} to {:?}",
                changed.len(),
                before[changed[0]],
                world.point_holds[changed[0]].wrap
            );
        }
    }

    /// Skin breaking at a shin leaves all the other skin on its muscle: the
    /// hold measured anew elsewhere ripped skin off flesh nothing had touched.
    #[test]
    fn skin_breaking_at_a_shin_loosens_no_skin_elsewhere() {
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        let broken = skin_fiber_at(&world, BonePart::Shin);
        world.break_spring(broken);
        for _ in 0..60 {
            world.step(dt, &InputState::default(), 1280.0);
        }
        let loose = world.attachments.iter().filter(|tie| tie.broken).count();
        assert_eq!(
            loose, 0,
            "ties of skin to muscle broke with nothing near them"
        );
    }

    #[test]
    fn a_deep_overlap_is_pushed_apart_no_faster_than_the_contact_speed() {
        let mut world = c_shaped_sheet();
        // A point of the upper arm's inner face, driven 15 px into the
        // lower arm, as a falling flap of cut skin can be within a step.
        let point = world
            .points
            .iter()
            .position(|p| p.home.x == 60.0 && p.home.y == 20.0)
            .unwrap();
        world.points[point].position.y = 55.0;
        world.points[point].previous = world.points[point].position;
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        world.solver_dt = h;
        world.gather_outline_pairs();
        world.solve_outline_contacts();
        let pushed = 55.0 - world.points[point].position.y;
        let most = OUTLINE_PUSH_SPEED * 1000.0 / world.mm_per_px() * h;
        assert!(pushed > 0.0, "the overlap should be pushed apart");
        assert!(
            pushed <= most + 1.0e-9,
            "pushed {pushed:.2} px in one pass, more than {most:.2} px at the contact speed"
        );
    }
}
