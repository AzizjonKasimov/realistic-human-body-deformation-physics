//! Fighters who walk past each other and turn round (the user, 2027-01-01, of his fighter over an
//! opponent who is down: "my character can't step in wherever it wants to, it feels like there is an
//! invisible wall that precvents it from going in ... We can just make it so that the characters
//! will be mirrrored to faced another direction").
//!
//! - While one of two fighters is down, every part of the one passes every part of the other, but for
//!   what strikes, and goes on passing it until they are clear of each other, so that he may get up
//!   under one who stands over him (`World::stand_in_the_way`, `World::note_passing_parts`; the
//!   practice's `PairPractice.bodies_pass`).
//! - A fighter on his feet faces the other: once the middle of the other lies behind him, he is
//!   mirrored about his own hips ([`World::turn_round`]), as games seen from the side turn their
//!   fighters. One who strikes does so once his blow is over and both his feet are down, and one who is
//!   down once he is up. He never comes to stand across the world's side: his leg, which had reached far
//!   behind him, was thrown back from there at 60 m/s, and its flesh tore (2027-01-02).
//! - One who is down with the other behind his back sees him as far before him: he gets up first, and
//!   then turns (`World::down_past_him`). His AI, which had hardly met it in practice, otherwise stayed on
//!   its knees for 13 seconds after a dive past the other (`rise::a_fighter_shoved_over_gets_up`,
//!   2027-01-02).
//! - One told to strike a man who lies on the floor first goes where that blow reaches him, and stands
//!   there for a moment, before he strikes (`World::goes_there_first`): over him or beside him, mid-step
//!   or not, he would else stamp on the floor and punch the air.
//! - Two who stand in one another, both on their feet, as when one has got up under the other, each
//!   take a step back (`World::in_one_another`), unless one of them walks, who then goes on through the other: left to
//!   keep their places alone, they stood 0.05 to 0.35 body heights apart for as long as no key was pressed (2027-01-02).
//!   Two who were clear of each other do not pass: who walks on into the other pushes him (`World::pushed`).
//! - In his own frame he stands as he stood, so his AI, which has practised both sides, goes on as it
//!   was. A step he was taking goes on the same way across the world: in was past the other, and is now
//!   away from him.

use super::one_ai;
use super::*;

/// How far behind his hips the other's middle must lie for a fighter to turn round, in body heights: enough
/// that one who stands right over him does not turn to and fro.
const PAST: f64 = 0.05;
/// How near each other, hip to hip, two on their feet who pass each other stand in one another, in body heights.
const IN_ONE_ANOTHER: f64 = 0.30;

impl World {
    /// How far ahead of side-view fighter `body`'s hips the middle of fighter `other` lies, half way from
    /// his hips to his jaw, along the floor, in body heights (`PairPractice.to_his_middle`).
    pub(super) fn to_his_middle(&self, body: usize, other: usize) -> Option<f64> {
        let (frame, rig) = (
            self.fighter_frame(body)?,
            self.bodies[body].fighter.as_ref()?,
        );
        let his = self.bodies.get(other)?.fighter.as_ref()?;
        let skull = self.bones.get(his.skull)?;
        let middle = 0.5 * (self.bones.get(his.pelvis)?.b.x + skull.a.x);
        Some(frame.facing * (middle - self.bones.get(rig.pelvis)?.b.x) / frame.height)
    }

    /// How far ahead of side-view fighter `body`'s hips the middle of the other lies, half way from
    /// his hips to his jaw, along the floor, in body heights: below 0 behind him. Where to go to one
    /// who is down.
    pub fn other_ahead(&self, body: usize) -> Option<f64> {
        self.to_his_middle(body, self.opponent_of(body)?)
    }

    /// Whether fighter `body` is down, with the middle of fighter `other` behind his hips.
    pub(super) fn down_past_him(&self, body: usize, other: usize) -> bool {
        self.fighter_fallen(body)
            && self
                .to_his_middle(body, other)
                .is_some_and(|ahead| ahead < 0.0)
    }

    /// Whether fighter `body` and the other stand in one another, both on their feet and passing each other still.
    pub(super) fn in_one_another(&self, body: usize) -> bool {
        let Some(other) = self.opponent_of(body) else {
            return false;
        };
        let hips = |fighter: usize| {
            let rig = self.bodies.get(fighter)?.fighter.as_ref()?;
            Some(self.bones.get(rig.pelvis)?.b.x)
        };
        let (Some(frame), Some(own), Some(his)) =
            (self.fighter_frame(body), hips(body), hips(other))
        else {
            return false;
        };
        let up = ![body, other]
            .map(|one| self.fighter_fallen(one))
            .contains(&true);
        up && self.passing_through && (his - own).abs() < IN_ONE_ANOTHER * frame.height
    }

    /// Which way side-view fighter `body` faces: 1 to the window's right, -1 to its left.
    pub fn fighter_faces(&self, body: usize) -> Option<f64> {
        Some(self.fighter_frame(body)?.facing)
    }

    /// Turns each fighter round that the other now stands or lies behind, as a step begins, in a world
    /// `width` wide.
    pub(super) fn turn_fighters_round(&mut self, width: f64) {
        for body in 0..self.bodies.len() {
            if self.turns_now(body) {
                self.turn_round(body, width);
                self.turn_his_ai(body);
            }
        }
    }

    /// Whether fighter `body`, on both his feet, moved by his AI and striking nothing, has the other behind him.
    fn turns_now(&self, body: usize) -> bool {
        let Some(mover) = self.bodies[body].mover.as_ref() else {
            return false;
        };
        let busy = mover.down.is_some() || mover.kick.is_some() || self.ai_punching(body);
        if busy || !self.ai_moving(body) {
            return false;
        }
        (self.opponent_of(body))
            .and_then(|other| self.to_his_middle(body, other))
            .is_some_and(|ahead| ahead < -PAST)
            && self.feet_up(body) < kicks::SET_OFF
    }
}

/// What a fighter's AI saw of the other, `seen` in its own frame with its hips at `hips`, as it sees it
/// turned round.
pub(super) fn turned(seen: one_ai::BodyPlaces, hips: f64) -> one_ai::BodyPlaces {
    seen.map(|(x, y)| (2.0 * hips - x, y))
}

#[cfg(test)]
mod tests {
    use super::super::reading::read_fighter;
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// Two fighters who have stood for two seconds.
    fn standing() -> World {
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        for _ in 0..120 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world
    }

    /// Turned round, a fighter stands as he stood, in his own eyes, his feet where they were under him and
    /// nothing of him moving, and the other is as he was; turned twice, all of him lies where it lay.
    #[test]
    fn one_who_turns_round_stands_as_he_stood() {
        let before = standing();
        let mut world = before.clone();
        world.turn_round(1, SCENARIO_WIDTH);
        assert_eq!(
            (world.fighter_faces(0), world.fighter_faces(1)),
            (Some(1.0), Some(1.0))
        );
        let (was, now) = (read_fighter(&before, 1), read_fighter(&world, 1));
        for (was, now) in was.turns.iter().zip(&now.turns) {
            assert!((was - now).abs() < 1e-9, "a joint turned {was} now {now}");
        }
        assert!((was.hips.0 - now.hips.0).abs() < 1e-9 && (was.hips.1 - now.hips.1).abs() < 1e-9);
        let middle = before.bones[before.bodies[1].fighter.as_ref().expect("a fighter").pelvis]
            .b
            .x;
        for (was, now) in before.points.iter().zip(&world.points) {
            let mirrored = was.body == 1;
            let at = if mirrored {
                2.0 * middle - was.position.x
            } else {
                was.position.x
            };
            assert!((now.position.x - at).abs() < 1e-9 && now.position.y == was.position.y);
            assert!(!mirrored || now.previous == now.position, "it moves");
        }
        world.turn_round(1, SCENARIO_WIDTH);
        let off = (before.points.iter().zip(&world.points))
            .map(|(was, now)| distance(was.position, now.position))
            .fold(0.0, f64::max);
        assert!(off < 1e-6, "{off} px off where he stood");
    }

    /// A fighter who has the other behind him turns to him within a step, and then stands as quietly as
    /// one who never turned: nothing tears, no joint comes out, and he does not fall.
    #[test]
    fn one_with_the_other_behind_him_faces_him_again() {
        let mut world = standing();
        let dt = world.materials.fixed_dt;
        let quiet = |world: &World| {
            let torn = world.springs.iter().filter(|spring| spring.broken).count();
            (torn, world.fighter_fallen(0), world.fighter_fallen(1))
        };
        let was = quiet(&world);
        // (He is turned away by hand, as if he had walked past.)
        world.turn_round(1, SCENARIO_WIDTH);
        let mut fastest: f64 = 0.0;
        for step in 0..120 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            assert_eq!(world.fighter_faces(1), Some(-1.0), "step {step}");
            let hips = world.bones[world.bodies[1].fighter.as_ref().expect("a fighter").pelvis];
            fastest =
                fastest.max(distance(hips.b, hips.previous_b) / dt * world.mm_per_px() * 1e-3);
        }
        assert_eq!(quiet(&world), was, "torn, fallen");
        assert!(fastest < 1.5, "his hips went {fastest:.1} m/s");
    }

    /// One who has gone past the other up to the world's side turns round within it: his rear leg, as far
    /// behind him as it was, would reach across it, and the side threw it back.
    #[test]
    fn one_who_turns_round_at_the_worlds_side_stays_within_it() {
        let mut world = standing();
        let dt = world.materials.fixed_dt;
        let his = |world: &World| -> Vec<Vec2> {
            (world.points.iter())
                .filter(|point| point.body == 1)
                .map(|point| point.position)
                .collect()
        };
        let most = |world: &World| his(world).iter().map(|at| at.x).fold(0.0, f64::max);
        // (Turned away by hand, and moved up to the side: mirrored about one line and then another.)
        world.turn_round(1, SCENARIO_WIDTH);
        let to_the_side = SCENARIO_WIDTH - 1.0 - most(&world);
        world.mirror(Some(1), 0.0);
        world.mirror(Some(1), 0.5 * to_the_side);
        assert!((most(&world) - (SCENARIO_WIDTH - 1.0)).abs() < 1e-6);
        let torn = |world: &World| world.springs.iter().filter(|spring| spring.broken).count();
        let was = torn(&world);
        let mut fastest: f64 = 0.0;
        for step in 0..60 {
            let before = his(&world);
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            assert_eq!(world.fighter_faces(1), Some(-1.0), "step {step}");
            assert!(most(&world) < SCENARIO_WIDTH + 1.0, "step {step}");
            let went = (before.iter().zip(&his(&world)))
                .map(|(&was, &now)| distance(was, now))
                .fold(0.0, f64::max);
            // (In the first he turns, and a sixth of a second on he moves by himself.)
            fastest = fastest.max(if (1..10).contains(&step) { went } else { 0.0 });
        }
        let fastest = fastest / dt * world.mm_per_px() * 1e-3;
        assert!(fastest < 10.0, "a part of him went {fastest:.1} m/s");
        assert_eq!(torn(&world), was, "torn");
        assert!(!world.fighter_fallen(1), "he fell");
    }
}
