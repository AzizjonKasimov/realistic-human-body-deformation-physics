//! How the pieces of a side-view fighter's broken bone share a push with what
//! they touch: by their masses, so that what the one gets, the other loses.
//!
//! The contacts of broken pieces once moved each side by a reckoning of its
//! own: by its size and not its weight, a piece twice as easily as the bone it
//! lay on. Between them they pushed the limb they are inside of with up to
//! 13 N from nowhere, a third of an arm's weight, and a limp arm with a broken
//! forearm swung over its owner's head for as long as anyone watched
//! (`a_limp_arm_hangs_whatever_is_hurt_in_it`). Box2D shares every push so
//! (`b2SolveContact`), and by it its own bodies never lift themselves.

use super::*;

impl World {
    /// How far the ends of each of `bones` move for each pixel the two part by
    /// where they touch, `at` along the one and the other, when they share the
    /// push by their masses.
    pub(super) fn push_shares(&self, bones: [usize; 2], at: [f64; 2]) -> [f64; 2] {
        let moves = bones.map(|bone| self.bones[bone].inverse_end_mass());
        let gives = |side: usize| {
            let t = at[side].clamp(0.0, 1.0);
            moves[side] * ((1.0 - t) * (1.0 - t) + t * t)
        };
        let give = (gives(0) + gives(1)).max(EPSILON);
        moves.map(|moved| moved / give)
    }

    /// Slows how fast the first of `bones` moves against the second, `at`
    /// along each: `into` of their closing along `normal`, which points from
    /// the second to the first, and `along` of their sliding past each other.
    /// `moving` is how the first moves against the second there, in pixels a
    /// substep.
    pub(super) fn brake_past_each_other(
        &mut self,
        bones: [usize; 2],
        at: [f64; 2],
        normal: Vec2,
        moving: Vec2,
        (into, along): (f64, f64),
    ) {
        let parting = dot(moving, normal);
        let sliding = subtract(moving, scale(normal, parting));
        let braked = add(
            scale(normal, parting.min(0.0) * into),
            scale(sliding, along),
        );
        let [first, second] = self.push_shares(bones, at);
        let (back, on) = (scale(braked, -first), scale(braked, second));
        self.apply_bone_anchor_delta_idx(bones[0], at[0], back.x, back.y);
        self.apply_bone_anchor_delta_idx(bones[1], at[1], on.x, on.y);
    }

    /// The flesh round each end of each piece of a broken bone as a step begins,
    /// which holds it through the step's substeps (`hold_pieces_in_flesh`).
    pub(super) fn flesh_round_pieces(&self) -> Vec<Embedded> {
        let reach = self.materials.fragment_contact_radius;
        let mut round = Vec::new();
        for (index, bone) in self.bones.iter().enumerate() {
            if !(bone.fractured || bone.splinter) || bone.pinned || bone.sleeping {
                continue;
            }
            for (end, at) in [bone.a, bone.b].into_iter().enumerate() {
                let flesh: Vec<usize> = (self.points.iter().enumerate())
                    .filter(|(point, flesh)| {
                        distance_sq(flesh.position, at) < reach * reach
                            && bone.lies_in_flesh_of(flesh)
                            && !flesh.pinned
                            && is_flesh(&self.flesh, *point)
                    })
                    .map(|(point, _)| point)
                    .collect();
                let mass: f64 = flesh.iter().map(|&point| self.points[point].mass).sum();
                if mass > EPSILON {
                    round.push(Embedded {
                        bone: index,
                        end,
                        flesh,
                        mass,
                    });
                }
            }
        }
        round
    }

    /// Holds each piece of a broken bone in the flesh `round` it, over a substep
    /// `h` long: it takes up how that flesh moves within a few milliseconds, and
    /// the flesh what the piece loses, each end for itself. A piece lies in
    /// muscle as in thick mud: it takes some 200 N to draw a finger's length of
    /// bone through it at any speed, which stops 50 grams within a millimetre.
    /// Held by nothing but the ties the break had left it, the pieces of an arm a
    /// hammer had flung back rattled in it at 1 to 3 m/s for half a second, and
    /// cut it open from inside.
    pub(super) fn hold_pieces_in_flesh(&mut self, round: &[Embedded], h: f64) {
        let share = 1.0 - libm::exp(-h / press::tried("RP_MUD", 0.002));
        for held in round {
            let bone = &self.bones[held.bone];
            let (now, was) = if held.end == 0 {
                (bone.a, bone.previous_a)
            } else {
                (bone.b, bone.previous_b)
            };
            let half = bone.mass * 0.5;
            let flesh = (held.flesh.iter()).fold(Vec2::default(), |sum, &point| {
                let point = &self.points[point];
                let moved = subtract(point.position, point.previous);
                add(sum, scale(moved, point.mass / held.mass))
            });
            let past = subtract(flesh, subtract(now, was));
            let given = scale(past, share * half * held.mass / (half + held.mass));
            let bone = &mut self.bones[held.bone];
            let end = if held.end == 0 {
                &mut bone.a
            } else {
                &mut bone.b
            };
            *end = add(*end, scale(given, 1.0 / half));
            for &point in &held.flesh {
                let point = &mut self.points[point];
                point.position = subtract(point.position, scale(given, 1.0 / held.mass));
            }
        }
    }
}

/// An end of a piece of a broken bone and the flesh round it, which holds it
/// (`World::hold_pieces_in_flesh`).
#[derive(Clone, Debug)]
pub(super) struct Embedded {
    bone: usize,
    /// Its `a` end, 0, or its `b` end, 1.
    end: usize,
    /// The points of flesh round it, and what they weigh together.
    flesh: Vec<usize>,
    mass: f64,
}
