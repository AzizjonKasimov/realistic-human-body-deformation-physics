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
}
