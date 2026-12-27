//! Flesh squeezed together. A triangle of flesh used to push back in
//! proportion to how much smaller than its rest it was: squeezed to nothing it
//! pushed only twice as hard as squeezed to half, and whatever closed on it, a
//! chin bowed onto the chest, went on through and turned it inside out. In 32
//! random fights some flesh lay inside out on a fifth of the steps, nearly all
//! of it at the throat, and 47% of the skin's fibers torn and 69% of the
//! muscle's lay beside such a fold, where 1 to 2% would by chance
//! (`print_folded_flesh`, 2026-12-26). In 100 random fights it then tore 85
//! fibers of muscle where it had torn 363, and 83 of skin where it had torn 171.
//!
//! Two things keep it the right way round:
//! - It pushes back as flesh that keeps its volume does (`squeezed`). Such a
//!   sheet, free to bulge out of the picture, grows thicker as its area
//!   shrinks to a share `J` of its rest, and pushes with `mu t (1 - 1 / J^3)`:
//!   an incompressible neo-Hookean membrane (Sauer, Duong and Corbett 2014,
//!   "A computational formulation for constrained solid and liquid membranes",
//!   equation 31). At a slight squeeze that is what it pushed with before; at
//!   half its area nearly five times as much, at a third thirteen times. Mass
//!   and spring models had their "altitude springs" for the same fault
//!   (Cooper and Maddock 1997, "Preventing collapse within mass-spring-damper
//!   models of deformable objects").
//! - What the solver's passes still leave turned over as the substep ends is put
//!   right (`keep_flesh_unfolded`): pushed open again and, what pushing cannot
//!   open, moved as one piece, as cloth caught in more collisions than can be
//!   solved one by one is (rigid impact zones: Provot 1997, "Collision and
//!   self-collision handling in cloth model dedicated to design garments";
//!   Bridson, Fedkiw and Anderson 2002).

use super::rib_cage::carried;
use super::soft::area_gradients_at;
use super::stance::bone_frame;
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

/// How a piece of folded flesh goes over a substep (`World::move_folded_flesh_as_one`).
struct Goes {
    /// One of its points, which it is known by.
    piece: usize,
    /// How far its points went, each times its weight, and their weight.
    sum: Vec2,
    weight: f64,
    /// The bone some of it is part of, and what the heaviest such point weighs.
    bone: Option<(usize, f64)>,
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
        (now < was.min(LEFT_SHARE) - ROUNDING && self.area_alive(area)).then_some((was, now))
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
    /// average by their weights, or as the bone went that some of them are part of,
    /// turned with it: so each keeps the shape it began the substep with.
    ///
    /// Moved as far as the bone's points went on average and not turned, flesh at the
    /// throat was left folded as a jab turned the skull it lies on, in some ten
    /// substeps of 48 fights (2026-12-27).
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
            // How far each piece goes: the sum over its points and their weight; and
            // the bone it goes with, where some of it is part of one: the heaviest
            // such point's.
            let mut goes: Vec<Goes> = Vec::new();
            for &index in &taken {
                let of = first(&piece, index);
                let slot = goes.iter().position(|goes| goes.piece == of);
                let slot = slot.unwrap_or_else(|| {
                    goes.push(Goes {
                        piece: of,
                        sum: Vec2::default(),
                        weight: 0.0,
                        bone: None,
                    });
                    goes.len() - 1
                });
                let (goes, point) = (&mut goes[slot], &self.points[index]);
                let went = subtract(point.position, point.previous);
                goes.sum = add(goes.sum, scale(went, point.mass));
                goes.weight += point.mass;
                if self.moves_as_bone(index)
                    && goes.bone.is_none_or(|(_, heaviest)| point.mass > heaviest)
                {
                    let bone = self.point_holds[index].posture.bones[0];
                    goes.bone = Some((bone, point.mass));
                }
            }
            for &index in &taken {
                if self.gives_as_flesh(index) == 0.0 {
                    continue;
                }
                let of = first(&piece, index);
                let Some(goes) = goes.iter().find(|goes| goes.piece == of) else {
                    continue;
                };
                let point = &mut self.points[index];
                point.position = if let Some((bone, _)) = goes.bone {
                    let bone = &self.bones[bone];
                    let lay = bone_frame(bone.previous_a, bone.previous_b, point.previous);
                    carried(bone.a, bone.b, lay)
                } else {
                    let far = scale(goes.sum, 1.0 / goes.weight.max(EPSILON));
                    add(point.previous, far)
                };
            }
        }
        let left = (0..self.areas.len()).filter(|&index| self.folded(index).is_some());
        self.debug.flesh_left_folded += left.count() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::folded_flesh::share_of_built;
    use crate::simulation::many_falls::fighters_on;
    use crate::simulation::on_all_cores::all_in_order;
    use proptest::prelude::*;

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

    /// Four by four squares of flesh, two triangles each, ten pixels wide.
    const SIDE: usize = 5;

    fn sheet() -> World {
        let mut world = World::new(Materials::default());
        let muscle = TissueLayer::Muscle;
        for index in 0..SIDE * SIDE {
            let (x, y) = ((index % SIDE) as f64, (index / SIDE) as f64);
            let at = Vec2 {
                x: 300.0 + 10.0 * x,
                y: 300.0 + 10.0 * y,
            };
            world.add_point(at, muscle, false);
        }
        for square in 0..(SIDE - 1) * (SIDE - 1) {
            let a = square % (SIDE - 1) + square / (SIDE - 1) * SIDE;
            for [a, b, c] in [[a, a + 1, a + SIDE], [a + 1, a + SIDE + 1, a + SIDE]] {
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    world.add_spring(from, to, muscle, 1.0, 99.0, 9999.0, false);
                }
                world.add_area(a, b, c, muscle, 1.0);
            }
        }
        world
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// However the points of a sheet of flesh are thrown about within a
        /// substep, up to two and a half times as far as they lie apart, none of
        /// it is left folded, and it goes on as a whole as fast as before.
        #[test]
        fn flesh_thrown_about_is_never_left_folded(
            thrown in prop::collection::vec((-25.0..25.0f64, -25.0..25.0f64, 0.05..4.0f64), SIDE * SIDE)
        ) {
            let mut world = sheet();
            for (point, &(x, y, mass)) in world.points.iter_mut().zip(&thrown) {
                point.mass = mass;
                point.position = add(point.previous, Vec2 { x, y });
            }
            world.inverse_masses = world.points.iter().map(Point::inverse_mass).collect();
            let goes = |world: &World| {
                (world.points.iter()).fold(Vec2::default(), |sum, point| {
                    add(sum, scale(subtract(point.position, point.previous), point.mass))
                })
            };
            let before = goes(&world);
            world.keep_flesh_unfolded();
            for index in 0..world.areas.len() {
                prop_assert!(world.folded(index).is_none(), "triangle {index} is left folded");
            }
            prop_assert_eq!(world.debug.flesh_left_folded, 0);
            let after = goes(&world);
            prop_assert!(distance(before, after) < 1.0e-6, "pushed from {before:?} to {after:?}");
        }
    }

    /// No flesh of two fighters is ever turned over at the end of a step, in the
    /// random fights whose falls tore the most before flesh kept its shape;
    /// without that some is, on hundreds of steps.
    #[test]
    fn no_flesh_lies_inside_out_in_a_fight() {
        const FIGHTS: [u64; 4] = [13, 41, 53, 65];
        let turned_over = |changed: &[(String, String)]| -> usize {
            let steps = all_in_order(FIGHTS.len(), |index| {
                let mut world = fighters_on(changed, SIDE_FIGHTER_SPACING);
                let mut moves = side_fights::RandomMoves::new(FIGHTS[index]);
                let dt = world.materials.fixed_dt;
                let mut steps = 0;
                for _ in 0..720 {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        input.moves[body] = made.map(|made| (body, made));
                    }
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    let over =
                        |triangle| share_of_built(&world, triangle).is_some_and(|s| s <= 0.0);
                    steps += usize::from(world.triangles.iter().any(over));
                }
                steps
            });
            steps.into_iter().sum()
        };
        assert_eq!(turned_over(&[]), 0);
        let without = turned_over(&[("flesh_keeps_shape".into(), "false".into())]);
        assert!(without > 200, "without it, on {without} steps");
    }
}
