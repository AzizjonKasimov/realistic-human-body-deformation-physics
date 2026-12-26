//! Flesh squeezed together. A triangle of flesh used to push back in
//! proportion to how much smaller than its rest it was: squeezed to nothing it
//! pushed no harder than one squeezed by half twice over, and whatever closed
//! on it, a chin bowed onto the chest, went on through and turned it inside
//! out. In 32 random fights some flesh lay inside out on a fifth of the
//! steps, nearly all of it at the throat, and 47% of the skin's fibers torn
//! and 69% of the muscle's lay beside such a fold, where 1 to 2% would by
//! chance (`print_folded_flesh`, 2026-12-26).
//!
//! Three things keep it the right way round:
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
//! - A motion that would squeeze it past `LEAST_SHARE` within the substep is
//!   stopped there in the solver's passes (`hold_area_off`), as Box2D v3
//!   stops a fast contact before it overlaps (Erin Catto, MIT: speculative
//!   contacts), each corner giving by its weight, one inside a skull or a fist
//!   as heavily as that whole piece.
//! - What the passes still left turned over as the substep ended is put right
//!   (`keep_flesh_unfolded`).

use super::sides::BonePiece;
use super::soft::area_gradients_at;
use super::*;

/// Below this share of its rest area a triangle's push goes on growing as
/// steeply as it did there, in a straight line, through nothing and on where
/// it lies inside out, so that one that does is pushed back the right way.
const LAW_HOLDS_TO: f64 = 0.2;
/// The fastest squeezed flesh springs back, in metres a second: Box2D's
/// `contactSpeed`, as the skin's own contacts push.
const SPRINGS_BACK_AT: f64 = 3.0;
/// The share of its rest area a triangle found smaller as the substep ends is
/// pushed back to, or to what it was as the substep began, if that was less.
const KEPT_SHARE: f64 = 0.05;
/// How often the triangles are gone through as the substep ends, each push on
/// one moving corners its neighbours share.
const UNFOLDING_SWEEPS: usize = 8;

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

    /// Begins a substep with no triangle's wall having pushed yet.
    pub(super) fn begin_area_walls(&mut self) {
        for index in self.areas_held_off.drain(..) {
            self.area_walls[index] = 0.0;
        }
        self.area_walls.resize(self.areas.len(), 0.0);
    }

    /// Stops triangle `index` from shrinking faster than `room`, in square
    /// pixels a second, its area growing with its corners by `gradients`: a
    /// push that only pushes it open, given in all since the substep began.
    pub(super) fn hold_area_off(&mut self, index: usize, gradients: &[Vec2; 3], room: f64, h: f64) {
        let area = self.areas[index];
        let way = area.rest_area.signum();
        let corners = [area.a, area.b, area.c];
        let pieces: [Option<BonePiece>; 3] = corners.map(|corner| self.bony_piece(corner));
        let mut speed = 0.0;
        let mut weight = 0.0;
        for slot in 0..3 {
            let (point, gradient) = (&self.points[corners[slot]], gradients[slot]);
            speed += dot(gradient, subtract(point.position, point.previous)) / h;
            let Some(piece) = &pieces[slot] else {
                weight += self.inverse_masses[corners[slot]] * dot(gradient, gradient);
                continue;
            };
            // Corners inside one skull or fist push it as one.
            let same = |other: usize| {
                (pieces[other].as_ref()).is_some_and(|other| other.bone == piece.bone)
            };
            if (0..slot).any(same) {
                continue;
            }
            let (mut push, mut turn) = (Vec2::default(), 0.0);
            for other in (slot..3).filter(|&other| same(other)) {
                let lever = subtract(self.points[corners[other]].previous, piece.centre);
                push = add(push, gradients[other]);
                turn += cross(lever, gradients[other]);
            }
            weight += dot(push, push) / piece.mass + turn * turn / piece.inertia;
        }
        if weight <= EPSILON {
            return;
        }
        let given = self.area_walls[index];
        let impulse = (-(way * speed + room) / weight).max(-given);
        if impulse == 0.0 {
            return;
        }
        if given == 0.0 {
            self.areas_held_off.push(index);
        }
        self.area_walls[index] = given + impulse;
        for slot in 0..3 {
            let push = scale(gradients[slot], way * impulse * h);
            match &pieces[slot] {
                Some(piece) => self.push_piece_at(piece, corners[slot], push),
                None => {
                    let w = self.inverse_masses[corners[slot]];
                    let point = &mut self.points[corners[slot]];
                    point.position = add(point.position, scale(push, w));
                }
            }
        }
        self.debug.flesh_held_off += 1;
    }

    /// Pushes every triangle of flesh the substep leaves smaller than
    /// `KEPT_SHARE` of its rest, and smaller than it began, back open: its
    /// corners apart along their heights by their weights, which moves none of
    /// its weight as a whole and turns none of it. Flesh inside a skull or a
    /// fist stays where that is.
    pub(super) fn keep_flesh_unfolded(&mut self) {
        for sweep in 0..UNFOLDING_SWEEPS {
            let mut left = 0;
            for index in 0..self.areas.len() {
                let area = self.areas[index];
                let corners = [area.a, area.b, area.c];
                let [a, b, c] = corners.map(|corner| self.points[corner].position);
                let now = signed_area(a, b, c) / area.rest_area;
                if now.is_nan() || now >= KEPT_SHARE {
                    continue;
                }
                let [a0, b0, c0] = corners.map(|corner| self.points[corner].previous);
                let kept = (signed_area(a0, b0, c0) / area.rest_area).min(KEPT_SHARE);
                if now >= kept - 1.0e-9 || !self.area_alive(&area) {
                    continue;
                }
                let gradients = area_gradients_at(a, b, c);
                let weights = corners.map(|corner| {
                    if self.moves_as_bone(corner) {
                        0.0
                    } else {
                        self.inverse_masses[corner]
                    }
                });
                let give: f64 = (0..3)
                    .map(|slot| weights[slot] * dot(gradients[slot], gradients[slot]))
                    .sum();
                if give <= EPSILON {
                    continue;
                }
                left += 1;
                if sweep == 0 {
                    self.debug.flesh_unfolded += 1;
                }
                let push = (kept - now) * area.rest_area / give;
                for slot in 0..3 {
                    let point = &mut self.points[corners[slot]];
                    point.position =
                        add(point.position, scale(gradients[slot], push * weights[slot]));
                }
            }
            if left == 0 {
                return;
            }
            if sweep + 1 == UNFOLDING_SWEEPS {
                self.debug.flesh_left_folded += left;
            }
        }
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
