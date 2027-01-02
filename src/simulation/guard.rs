//! Blocking (the user, 2027-01-01: "use the arms to defend against the punches", "I actually
//! meant to have a button for blocking"; before, 2026-11-13: "while it is not pressed, the other
//! player can punch through the hands"). While a fighter is told to (`Move::Block`), and throws
//! nothing himself, his arms stop what comes at him: the other's fist lands on the arm it comes
//! to before his head, as on any skin (`World::land_strikes`), and the legs of a kick press on
//! his arms, skeleton on skeleton, as they do on his trunk (`kicks.rs`). At all other times
//! they are held beside the line of a punch and stop nothing (`mover::Stands`).
//!
//! A fist or a part of a leg that lies across an arm as he begins goes on past it until the two
//! are clear of each other (`World::note_passing_parts`, `Kick`). Where his hands go he found
//! by himself: nobody showed him a guard, every hit costs him in practice what it does to him
//! (`pair_env.BLOCKS`, `HIT_COST`). He holds his ground meanwhile.
//!
//! What his arms stop hurts them: the more energy a blow drives into one, the less strength it
//! has left, which comes back within seconds. So arms that are hit again and again sink, and
//! nobody can stand behind them for a whole fight. That blocking hurts hands and arms is known
//! (Gesslein et al. 2021, doi:10.1177/2325967120973996: most hand injuries of taekwondo's
//! fighters come of it); how much strength a blow costs an arm is not, so the numbers are the
//! game's, the same as the practice's.
//!
//! And a kick is felt through them (the user, 2027-01-02: "I want kicks to have some effect even with
//! a block, but block still should help to some extent"): a part of what they stop of it goes on into the
//! belly they lie on ([`KICK_THROUGH`]), and hurts him as a kick there does (`winded.rs`). Seen from the
//! side an arm and its own trunk lie over each other and never touch, so that a forearm driven back
//! went through his belly, and of 40 hard kicks at one whose arms were fresh none did anything to him.

use super::mover::side_of;
use super::*;
use crate::profile::Side;

/// The energy in joules that leaves an arm a share of 1/e of what it could give beyond the least
/// it always can, how long that takes to come back by as much, in seconds, and that least
/// (`pair_env.ARM_FULL`, `ARM_RECOVERS`, `ARM_LEAST`).
const FULL_JOULES: f64 = 200.0;
const RECOVERS: f64 = 6.0;
const LEAST: f64 = 0.15;

/// The share of the energy a kick drives into arms that block it which goes on into the trunk behind
/// them (`Materials::kick_through_arms`, `pair_env.KICK_THROUGH`). An estimate, for nobody has measured
/// how much of a kick gets through a guard (searched on 2027-01-02). The AI's hard kick comes at 14.6 m/s
/// with 4.6 kg behind it and drives about 200 J into a belly with no arms before it, and 230 into arms that
/// stop it, as a foot does that takes 4 kg along; the two go on at 7.8 m/s, and by the same reckoning
/// drive 70 J into the belly behind: a third of what the arms took.
pub(super) const KICK_THROUGH: f64 = 1.0 / 3.0;

/// What a fighter's arms have left of their strength after what they stopped, the lead one's
/// first: 1, all of it, down toward 0, the least.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HurtArms {
    left: [f64; 2],
}

impl Default for HurtArms {
    fn default() -> Self {
        Self { left: [1.0; 2] }
    }
}

impl World {
    /// Whether fighter `body`'s arms stop what meets them.
    pub(super) fn guards(&self, body: usize) -> bool {
        (self.bodies.get(body))
            .and_then(|state| state.mover.as_ref())
            .is_some_and(|mover| mover.guards && mover.down.is_none())
    }

    /// Fighter `body` begins to block, or has done with it.
    pub(super) fn set_guard(&mut self, body: usize, guards: bool) {
        if let Some(mover) = self.bodies[body].mover.as_mut() {
            mover.guards = guards;
        }
    }

    /// Whether `bone` is of an arm that stops what meets it.
    pub(super) fn of_a_guard(&self, bone: &BoneSegment) -> bool {
        side_of(bone.limb).is_some() && self.guards(bone.body as usize)
    }

    /// A blow that fighter `body`'s arm on `side` stopped has driven `joules` more into it.
    pub(super) fn strike_arm(&mut self, body: usize, side: Side, joules: f64) {
        if let Some(state) = self.bodies.get_mut(body).filter(|_| joules > 0.0) {
            state.arms.left[side.index()] *= libm::exp(-joules / FULL_JOULES);
        }
    }

    /// The share of its strength that what fighter `body`'s `limb` has stopped leaves it: all, but
    /// for an arm.
    pub(super) fn arm_tone(&self, body: usize, limb: Limb) -> f64 {
        let (Some(side), Some(state)) = (side_of(limb), self.bodies.get(body)) else {
            return 1.0;
        };
        LEAST + (1.0 - LEAST) * state.arms.left[side.index()]
    }

    /// What fighter `body`'s arms have left of their strength after what they stopped, both
    /// together, from 0 to 1, for a game to show.
    pub fn arms_left(&self, body: usize) -> f64 {
        (self.bodies.get(body)).map_or(1.0, |state| 0.5 * (state.arms.left[0] + state.arms.left[1]))
    }

    /// The fighters' arms come back to their strength over a step `dt` long.
    pub(super) fn rest_hurt_arms(&mut self, dt: f64) {
        let keeps = libm::exp(-dt / RECOVERS);
        for left in self
            .bodies
            .iter_mut()
            .flat_map(|state| &mut state.arms.left)
        {
            if *left < 1.0 {
                *left = 1.0 - (1.0 - *left) * keeps;
            }
        }
    }
}
