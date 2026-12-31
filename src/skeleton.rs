//! A fighter's skeleton solved all at once, the way MuJoCo solves it.
//!
//! A skeleton is counted by its joints' turns, not by where each bone lies, so its
//! joints cannot part, and every step solves the bones' weight, the muscles, the
//! joints' ends and the contacts together, so a push on a toe is borne by the whole
//! body. It is the skeleton the movement AI practises in (`tools/motion/mujoco`),
//! moved in the game as it is there.
//!
//! What MuJoCo does is rebuilt from its source (4.1.0, Copyright DeepMind
//! Technologies Limited, Apache License 2.0, `LICENSES/MuJoCo-Apache-2.0.txt`),
//! changed: flat (a body moves forward and up and turns, nothing leaves the
//! picture's plane), for hinges and slides, spheres and capsules and a floor,
//! with the one solver (Newton's, elliptic friction cones) and the one way of
//! stepping (`implicitfast`) the practice uses. Each function names the one it
//! follows. `tools/motion/mujoco/export_skeleton.py` writes a skeleton as
//! MuJoCo compiled it and steps of the real MuJoCo, which this must match
//! (`tests::steps_as_mujoco_does`).
//!
//! Units: metres, kilograms, seconds, radians, in 64 bits as MuJoCo's. Each
//! fighter is worked out in its own frame, forward (the way it faces) and up,
//! turning counterclockwise from forward to up; only two fighters touching
//! are set in the world's frame. Only arithmetic, square roots and `libm`, so
//! it comes out the same natively and in the browser.

use std::sync::Arc;

mod contacts;
mod model;
mod motion;
mod muscles;
mod parting;
mod solver;

#[cfg(test)]
mod tests;

pub use contacts::Contact;
pub use model::{Grip, Joint, Link, LongMuscle, Model, Muscle, Pulls, Shape, Softness, Way};
pub use motion::{Answer, Fighter};
pub use parting::{Moved, Room, Weight};

/// A place, a way, a speed or a push: forward and up in a fighter's own frame,
/// right and up in the world's.
pub type Vec2 = [f64; 2];

/// Below this a number counts as nothing (MuJoCo's `mjMINVAL`).
const TINY: f64 = 1e-15;

fn add(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: Vec2, by: f64) -> Vec2 {
    [a[0] * by, a[1] * by]
}

fn dot(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// A quarter turn counterclockwise: the speed of a place at `a` from what
/// turns by 1.
fn quarter(a: Vec2) -> Vec2 {
    [-a[1], a[0]]
}

/// `a` turned by the angle whose cosine and sine are `by`.
fn turned(by: Vec2, a: Vec2) -> Vec2 {
    [by[0] * a[0] - by[1] * a[1], by[1] * a[0] + by[0] * a[1]]
}

/// Skeletons standing on one floor in one world: one fighter alone, or two.
#[derive(Clone, Debug)]
pub struct Skeletons {
    pub fighters: Vec<Fighter>,
    /// What touched what in the last step, and how hard.
    pub contacts: Vec<Contact>,
    solver: solver::Solver,
}

impl Skeletons {
    /// Fighters built alike, each standing with its hips at `(place, facing)`:
    /// its place across the world and 1 facing right or -1 facing left.
    pub fn new(model: Model, places: &[(f64, f64)]) -> Self {
        let model = Arc::new(model);
        let fighters = places
            .iter()
            .map(|&(place, facing)| Fighter::new(Arc::clone(&model), place, facing))
            .collect();
        Self {
            fighters,
            contacts: Vec::new(),
            solver: solver::Solver::default(),
        }
    }

    /// One step (`mj_step`): what the muscles, springs, weight, joint ends and
    /// contacts do to every joint now, and the joints moved by it.
    pub fn step(&mut self) {
        self.begin();
        self.solve();
        self.finish();
    }

    /// The first part of a step: everything that follows from how the
    /// fighters stand and move as it begins, whatever pushes on them.
    pub fn begin(&mut self) {
        for fighter in &mut self.fighters {
            fighter.settle_places();
            fighter.weigh();
            fighter.work_muscles();
            fighter.split_mass();
            fighter.brace();
        }
        contacts::find(&self.fighters, &mut self.contacts);
    }

    /// Where the step takes the fighters with what pushes on them now
    /// (`Fighter::pushed`): solved again, from the step's beginning, each time
    /// that changes.
    pub fn solve(&mut self) {
        for fighter in &mut self.fighters {
            fighter.free_fall();
        }
        self.solver.solve(&mut self.fighters, &mut self.contacts);
        for fighter in &mut self.fighters {
            fighter.look_ahead();
        }
    }

    /// The step made as it was solved last.
    pub fn finish(&mut self) {
        for fighter in &mut self.fighters {
            fighter.go_on();
        }
    }

    /// Whether shape `s` of fighter `f` and shape `t` of fighter `g` lie clear of each
    /// other, as they stood when the step under way began.
    pub fn clear(&self, (f, s): (usize, usize), (g, t): (usize, usize)) -> bool {
        contacts::clear(&self.fighters[f], s, &self.fighters[g], t)
    }

    /// Works out where every bone is after its joints were set by hand.
    pub fn place(&mut self) {
        for fighter in &mut self.fighters {
            fighter.settle_places();
        }
    }
}
