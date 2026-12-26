//! Flesh squeezed together. A triangle of flesh used to push back in
//! proportion to how much smaller than its rest it was: squeezed to nothing it
//! pushed no harder than one squeezed by half twice over, and whatever closed
//! on it, a chin bowed onto the chest, went on through and turned it inside
//! out. In 32 random fights some flesh lay inside out on a fifth of the
//! steps, nearly all of it at the throat, and 47% of the skin's fibers torn
//! and 69% of the muscle's lay beside such a fold, where 1 to 2% would by
//! chance (`print_folded_flesh`, 2026-12-26).
//!
//! Two things keep it the right way round:
//! - It pushes back as flesh that keeps its volume does (`squeezed`). Such a
//!   sheet, free to bulge out of the picture, grows thicker as its area
//!   shrinks to a share `J` of its rest, and pushes with `mu t (1 - 1 / J^3)`:
//!   an incompressible neo-Hookean membrane (Sauer, Duong and Corbett 2014,
//!   "A computational formulation for constrained solid and liquid membranes",
//!   section 4). At a slight squeeze that is what it pushed with before; at
//!   half its area nearly five times as much, at a third eighteen times. Mass
//!   and spring models had their "altitude springs" for the same fault
//!   (Cooper and Maddock 1997, "Preventing collapse within mass-spring-damper
//!   models of deformable objects").
//! - What the solver's passes still leave turned over as the substep ends is put
//!   right (`keep_flesh_unfolded`): pushed open again and, what pushing cannot
//!   open, moved as one piece, as cloth caught in more collisions than can be
//!   solved one by one is (rigid impact zones: Provot 1997, "Collision and
//!   self-collision handling in cloth model dedicated to design garments";
//!   Bridson, Fedkiw and Anderson 2002).

use super::soft::area_gradients_at;
use super::*;

/// Below this share of its rest area a triangle's push goes on growing as
/// steeply as it did there, in a straight line, through nothing and on where
/// it lies inside out, so that one that does is pushed back the right way.
pub(super) const LAW_HOLDS_TO: f64 = 0.2;
/// The fastest flesh squeezed further than that springs back, in metres a
/// second: Box2D's `contactSpeed`, as the skin's own contacts push.
const SPRINGS_BACK_AT: f64 = 3.0;
/// The share of its rest area below which a triangle is pushed back open as
/// the substep ends, and the share it is pushed to; or one that began the
/// substep smaller, if it shrank still more, to that much more than it had.
const LEFT_SHARE: f64 = 0.04;
const KEPT_SHARE: f64 = 0.05;
/// How often the triangles are gone through as the substep ends, each push on
/// one moving corners its neighbours share.
const UNFOLDING_SWEEPS: usize = 8;
/// How often the flesh that is moved as one piece takes in what folds next to
/// it, at the most.
const ROUNDS_AS_ONE: usize = 12;
/// How much smaller than it began a triangle must be to have shrunk rather than
/// have been rounded.
const ROUNDING: f64 = 1.0e-9;

/// How stiff a triangle of rest area `rest` (less than nothing for one built
/// the other way round) is at area `now`, and how far off its rest it then
/// stands, both for the line through its push there, which is `stiffness`
/// times that far for a triangle at rest or larger: as flesh that keeps its
/// volume pushes back as it is squeezed.
pub(super) fn squeezed(stiffness: f64, now: f64, rest: f64) -> (f64, f64) {
    let share = now / rest;
    if share.is_nan() || share >= 1.0 {
        return (stiffness, now - rest);
    }
    let held = share.max(LAW_HOLDS_TO);
    let cube = held * held * held;
    // The push, (1 - 1 / J^3) / 3 of the stiffness, and how fast it grows.
    let (push, slope) = ((1.0 - 1.0 / cube) / 3.0, 1.0 / (cube * held));
    (stiffness * slope, rest * (push / slope + (share - held)))
}

impl World {
    /// The fastest a triangle whose area grows with its corners by
    /// `gradients` springs back, in square pixels a second.
    pub(super) fn springs_back_at(&self, gradients: &[Vec2; 3]) -> f64 {
        let longest = (gradients.iter())
            .map(|gradient| dot(*gradient, *gradient))
            .fold(0.0, f64::max)
            .sqrt();
        SPRINGS_BACK_AT * 1000.0 / self.mm_per_px() * longest
    }

    /// Whether triangle `area` is flesh all over, no piece of one a knife cut,
    /// whose corners across the cut hold none (`Point::ghost_of`).
    pub(super) fn all_flesh(&self, area: &AreaConstraint) -> bool {
        !tuning::trying("whole_triangles_only")
            || [area.a, area.b, area.c]
                .into_iter()
                .all(|corner| !self.points[corner].is_ghost())
    }

    /// Triangle `index`'s share of its rest area as this substep began and as it
    /// ends, if it ends it folded: under `LEFT_SHARE`, and smaller than it began.
    /// A triangle torn apart is no flesh that could fold.
    fn folded(&self, index: usize) -> Option<(f64, f64)> {
        let area = &self.areas[index];
        let corners = [area.a, area.b, area.c];
        let [a, b, c] = corners.map(|corner| self.points[corner].position);
        let now = signed_area(a, b, c) / area.rest_area;
        if now.is_nan() || now >= LEFT_SHARE {
            return None;
        }
        let [a, b, c] = corners.map(|corner| self.points[corner].previous);
        let was = signed_area(a, b, c) / area.rest_area;
        (now < was.min(LEFT_SHARE) - ROUNDING && self.area_alive(area) && self.all_flesh(area))
            .then_some((was, now))
    }

    /// Leaves no triangle of flesh folded as the substep ends (`folded`): pushes
    /// each open again, its corners apart along its heights by their weights,
    /// which moves none of its weight as a whole and turns none of it, and moves
    /// as one piece what `UNFOLDING_SWEEPS` rounds of that do not open. Flesh
    /// inside a skull or a fist stays where that is.
    pub(super) fn keep_flesh_unfolded(&mut self) {
        for sweep in 0..UNFOLDING_SWEEPS {
            let mut left = 0;
            for index in 0..self.areas.len() {
                let Some((was, now)) = self.folded(index) else {
                    continue;
                };
                left += 1;
                let area = self.areas[index];
                let corners = [area.a, area.b, area.c];
                let [a, b, c] = corners.map(|corner| self.points[corner].position);
                let gradients = area_gradients_at(a, b, c);
                let weights = corners.map(|corner| self.gives_as_flesh(corner));
                let give: f64 = (0..3)
                    .map(|slot| weights[slot] * dot(gradients[slot], gradients[slot]))
                    .sum();
                if give <= EPSILON {
                    continue;
                }
                let kept = (was + (KEPT_SHARE - LEFT_SHARE)).min(KEPT_SHARE);
                let push = (kept - now) * area.rest_area / give;
                for slot in 0..3 {
                    let point = &mut self.points[corners[slot]];
                    point.position =
                        add(point.position, scale(gradients[slot], push * weights[slot]));
                }
            }
            if sweep == 0 {
                self.debug.flesh_unfolded += left;
            }
            if left == 0 {
                return;
            }
        }
        self.move_folded_flesh_as_one();
    }

    /// One over the weight point `index` gives with as flesh; nothing for one
    /// that is pinned or part of a bone.
    fn gives_as_flesh(&self, index: usize) -> f64 {
        if self.moves_as_bone(index) {
            0.0
        } else {
            self.inverse_masses[index]
        }
    }

    /// Moves the corners of the triangles still folded, and of those that folds
    /// in turn, as one piece over the substep, as far as all of them went on
    /// average by their weights, or as far as the bone they are part of did: so
    /// each keeps the shape it began the substep with.
    fn move_folded_flesh_as_one(&mut self) {
        // Which piece each point goes with, by one of the piece's points, and
        // the points that go with any.
        let mut piece: Vec<usize> = (0..self.points.len()).collect();
        let mut taken: Vec<usize> = Vec::new();
        let first = |piece: &[usize], mut point: usize| {
            while piece[point] != point {
                point = piece[point];
            }
            point
        };
        for _ in 0..ROUNDS_AS_ONE {
            let before = taken.len();
            for index in 0..self.areas.len() {
                if self.folded(index).is_none() {
                    continue;
                }
                let area = self.areas[index];
                let corners = [area.a, area.b, area.c];
                taken.extend(corners);
                let ones = corners.map(|corner| first(&piece, corner));
                let one = ones.into_iter().min().unwrap_or(area.a);
                for other in ones {
                    piece[other] = one;
                }
            }
            if taken.len() == before {
                return;
            }
            taken.sort_unstable();
            taken.dedup();
            // How far each piece goes: the sum over its points and their
            // weight, of those that are part of a bone alone where it holds any.
            let mut goes: Vec<(usize, Vec2, f64, bool)> = Vec::new();
            for &point in &taken {
                let of = first(&piece, point);
                let slot = goes.iter().position(|goes| goes.0 == of);
                let slot = slot.unwrap_or_else(|| {
                    goes.push((of, Vec2::default(), 0.0, false));
                    goes.len() - 1
                });
                let bone = self.gives_as_flesh(point) == 0.0;
                let (_, sum, weight, on_bone) = &mut goes[slot];
                if bone && !*on_bone {
                    (*sum, *weight, *on_bone) = (Vec2::default(), 0.0, true);
                }
                if bone == *on_bone {
                    let point = &self.points[point];
                    let went = subtract(point.position, point.previous);
                    *sum = add(*sum, scale(went, point.mass));
                    *weight += point.mass;
                }
            }
            for &index in &taken {
                if self.gives_as_flesh(index) == 0.0 {
                    continue;
                }
                let of = first(&piece, index);
                let Some(&(_, sum, weight, _)) = goes.iter().find(|goes| goes.0 == of) else {
                    continue;
                };
                let point = &mut self.points[index];
                point.position = add(point.previous, scale(sum, 1.0 / weight.max(EPSILON)));
            }
        }
        let left = (0..self.areas.len()).filter(|&index| self.folded(index).is_some());
        self.debug.flesh_left_folded += left.count() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Squeezed flesh pushes back as the law says, and at a slight squeeze, or
    /// stretched, as it did in proportion.
    #[test]
    fn squeezed_flesh_pushes_back_as_flesh_that_keeps_its_volume() {
        for rest in [60.0, -60.0] {
            let push = |share: f64| {
                let (stiffness, off) = squeezed(2.0, share * rest, rest);
                stiffness * off / (2.0 * rest)
            };
            assert_eq!(push(1.2), 0.2_f64.max(1.2 - 1.0));
            assert!((push(0.999) + 0.001).abs() < 1.0e-5);
            assert!((push(0.5) + 7.0 / 3.0).abs() < 1.0e-12);
            assert!((push(0.25) + 21.0).abs() < 1.0e-12);
            // Turned over, it is pushed harder still, back the right way.
            assert!(push(-0.5) < push(0.0) && push(0.0) < push(0.2));
        }
    }
}
