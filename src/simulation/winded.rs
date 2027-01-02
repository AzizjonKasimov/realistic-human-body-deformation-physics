//! A side-view fighter hurt by a blow to the body: he folds over his belly, his breath is
//! gone, and a moment later his legs are weak under him, awake all along, as after a boxer's
//! liver shot (the user, 2027-01-01, of a hard kick that only pushed him: "there obviously
//! should be some damage happening").
//!
//! What real blows and the research say (`docs/INJURY_REFERENCE.md`, Kicks to the body, has
//! every source):
//!
//! - What hurts the organs in a belly or a chest is the energy it takes up, not how hard it
//!   is pushed (the viscous and the blunt criterion). Taekwondo kicks of 200 to 256 J come to
//!   about the limit at which one in four is severely hurt inside (Serina and Lieu 1991; Lau
//!   and Viano 1986): so one of 250 J hurts as much here as a blow can.
//! - A blow near the nerves behind the stomach, the solar plexus, has the diaphragm cramp: he
//!   is winded, and folds over.
//! - After a hard one to the liver a fighter who is wide awake goes down a moment later and
//!   cannot get up for a while, his blood pressure and his legs failing by a nerve's reflex.
//!   No study tells how hard such a blow must be, how long he takes to go down, or how long he
//!   stays there (searched on 2026-12-24 and 2027-01-01): the times below are the game's,
//!   chosen on films.
//! - Characters moved by simulated muscles fold over a shot in the belly in the same way:
//!   their back, neck, hips and knees are bent by their own muscles for about two seconds
//!   (NaturalMotion's Euphoria, `ShotInGuts`, as ScriptHookVDotNet's pages list it).
//!
//! So the muscles of his belly cramp: for a moment his joints are turned further than his AI
//! asks, by his own muscles ([`folds`]), his legs' and his arms' give less, and his arms do not
//! recover while his breath is gone. Nothing is scripted past that: whether he only stoops,
//! staggers, or goes down is the physics's and the AI's, who has to stand, and get up, with
//! what he is left. The harder the blow, the more of it all, with no chance in it.

use super::*;
use crate::profile::Hinge;

/// The least energy a blow drives into a belly or a chest for it to hurt, in joules, and the
/// energy that hurts as much as a blow can, as `Materials::body_blow_felt` and
/// `body_blow_full` are built. A boxer's jab carries 23 J (1.5 kg at 5.5 m/s), his hard cross 93
/// (2.9 kg at 8 m/s). Only kicks are counted so far (`kicks.rs`).
pub(super) const FELT_JOULES: f64 = 60.0;
pub(super) const FULL_JOULES: f64 = 250.0;

/// What a blow to the body does over time, in seconds since it landed: when it begins and when it
/// is there in full, how long it stays so after one that is only just felt and after the
/// hardest, and how long it takes to go.
struct Course {
    begins: f64,
    full: f64,
    stays: [f64; 2],
    goes: f64,
}

/// He folds over it at once, as a cramp takes hold.
const FOLDED: Course = Course {
    begins: 0.05,
    full: 0.2,
    stays: [0.3, 1.3],
    goes: 1.2,
};
/// His legs go a moment after it, as after a liver shot.
const LEGS_GONE: Course = Course {
    begins: 0.35,
    full: 0.55,
    stays: [0.2, 1.6],
    goes: 1.5,
};
/// His breath is gone at once, and comes back slowly.
const WINDED: Course = Course {
    begins: 0.0,
    full: 0.1,
    stays: [2.0, 10.0],
    goes: 5.0,
};
/// How long after it a blow is over and done with.
const OVER: f64 = 20.0;

impl Course {
    /// How much of it there is `since` seconds after a blow that hurts `hurts` as much as the
    /// hardest does, from 0 to 1.
    fn at(&self, since: f64, hurts: f64) -> f64 {
        let stays = self.stays[0] + (self.stays[1] - self.stays[0]) * hurts;
        let share = if since < self.full {
            (since - self.begins) / (self.full - self.begins)
        } else {
            1.0 - (since - self.full - stays) / self.goes
        };
        let share = share.clamp(0.0, 1.0);
        share * share * (3.0 - 2.0 * share)
    }
}

/// How much further than his AI asks the cramp turns each joint of a fighter hurt as much as
/// one can be, in radians, the figure's way round (`profile::Directions::turn`): the back and the neck
/// bent forward over the belly, the hips, the knees and the ankles bent under it, and the
/// elbows drawn in before it.
fn folds(hinge: Hinge) -> f64 {
    match hinge {
        Hinge::Back => -0.35,
        Hinge::Mid => -0.5,
        Hinge::Neck | Hinge::Head => -0.2,
        Hinge::Shoulder(_) => -0.5,
        Hinge::Elbow(_) => 0.2,
        Hinge::Wrist(_) => 0.0,
        Hinge::Hip(_) => 0.6,
        Hinge::Knee(_) => -0.7,
        Hinge::Ankle(_) => 0.2,
    }
}

/// How much of their strength his legs' muscles lose, and his arms', hurt as much as one can be.
const LEGS_LOSE: f64 = 1.0;
const ARMS_LOSE: f64 = 0.5;

/// The blows to the body that still hurt a fighter, oldest first, each with how long ago it
/// landed, in seconds, and the energy it drove in, in joules.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Winded {
    blows: Vec<(f64, f64)>,
}

impl World {
    /// How much a blow of `joules` hurts, as a share of what the hardest does.
    fn hurts(&self, joules: f64) -> f64 {
        let (felt, full) = (self.materials.body_blow_felt, self.materials.body_blow_full);
        ((joules - felt) / (full - felt).max(EPSILON)).clamp(0.0, 1.0)
    }

    /// A blow to fighter `body`'s belly or chest, which `begins` now or is under way, has driven
    /// `joules` into it by now. One that touched him long ago and did nothing that hurts begins as it
    /// does (`pair_env.KICK_SPAN`).
    pub(super) fn strike_body(&mut self, body: usize, joules: f64, begins: bool) {
        let hurts = self.materials.body_blow_felt;
        let long =
            kicks::SPAN as f64 * self.materials.fixed_dt / self.materials.substeps.max(1) as f64;
        let Some(state) = self.bodies.get_mut(body) else {
            return;
        };
        let blows = &mut state.winded.blows;
        if begins {
            blows.push((0.0, joules));
        } else if let Some((since, driven)) = blows.last_mut() {
            if *driven < hurts && joules >= hurts && *since > long {
                *since = 0.0;
            }
            *driven = driven.max(joules);
        }
    }

    /// How much of `course` the blows that hurt fighter `body` leave him with, all together,
    /// from 0 to 1.
    fn hurt_now(&self, body: usize, course: &Course) -> f64 {
        let Some(state) = self.bodies.get(body) else {
            return 0.0;
        };
        let each = state.winded.blows.iter().map(|&(since, joules)| {
            let hurts = self.hurts(joules);
            hurts * course.at(since, hurts)
        });
        each.sum::<f64>().min(1.0)
    }

    /// How much further than his AI asks the cramp in his belly turns each of fighter `body`'s
    /// joints now, in radians, in the order of [`Hinge::ALL`]; none if nothing hurts him.
    pub(super) fn folds_over(&self, body: usize) -> Option<[f64; 16]> {
        let folded = self.hurt_now(body, &FOLDED);
        (folded > 0.0).then(|| Hinge::ALL.map(|hinge| folded * folds(hinge)))
    }

    /// The share of their strength the muscles of fighter `body`'s `limb` have, hurt by blows
    /// to his body, and an arm's by what it stopped (`World::arm_tone`); those of his trunk have
    /// all of it.
    pub(super) fn winded_tone(&self, body: usize, limb: Limb) -> f64 {
        match limb {
            Limb::LeftLeg | Limb::RightLeg => 1.0 - LEGS_LOSE * self.hurt_now(body, &LEGS_GONE),
            Limb::LeftArm | Limb::RightArm => {
                (1.0 - ARMS_LOSE * self.hurt_now(body, &FOLDED)) * self.arm_tone(body, limb)
            }
            Limb::None => 1.0,
        }
    }

    /// How much of his breath fighter `body` has, from 0 to 1: what his tired muscles recover by.
    pub(super) fn breath(&self, body: usize) -> f64 {
        1.0 - self.hurt_now(body, &WINDED)
    }

    /// The clocks of the blows that hurt the fighters go on by a step `dt` long.
    pub(super) fn run_winded(&mut self, dt: f64) {
        for state in &mut self.bodies {
            for (since, _) in &mut state.winded.blows {
                *since += dt;
            }
            state.winded.blows.retain(|&(since, _)| since < OVER);
        }
    }

    /// The last blow to the body that hurt fighter `body`, if one still does: how long ago it landed,
    /// in seconds, and how much it hurt, as a share of what the hardest does.
    pub fn winded(&self, body: usize) -> Option<(f64, f64)> {
        let blows = self.bodies.get(body)?.winded.blows.iter().rev();
        blows
            .map(|&(since, joules)| (since, self.hurts(joules)))
            .find(|&(_, hurts)| hurts > 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::super::reading::chest_lean;
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// What a blow of `joules` to the body did to a fighter who stood there, over `seconds`.
    #[derive(Clone, Copy, Debug)]
    struct Seen {
        /// How far his chest leaned forward at the most, in degrees, and as it ended.
        bent: f64,
        ended: f64,
        /// The least his arms and his legs had of their strength, and when his legs had least.
        arms: f64,
        legs: (f64, f64),
        /// The least he had of his breath.
        breath: f64,
    }

    fn struck(joules: f64, seconds: f64) -> Seen {
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        for _ in 0..60 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world.strike_body(1, joules, true);
        let mut seen = Seen {
            bent: 0.0,
            ended: 0.0,
            arms: 1.0,
            legs: (1.0, 0.0),
            breath: 1.0,
        };
        for step in 1..=(seconds / dt) as usize {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            seen.ended = chest_lean(&world, 1).to_degrees();
            seen.bent = seen.bent.max(seen.ended);
            seen.arms = seen.arms.min(world.winded_tone(1, Limb::LeftArm));
            let legs = world.winded_tone(1, Limb::RightLeg);
            if legs < seen.legs.0 {
                seen.legs = (legs, step as f64 * dt);
            }
            seen.breath = seen.breath.min(world.breath(1));
            assert_eq!(world.winded_tone(0, Limb::LeftLeg), 1.0, "the other one");
        }
        seen
    }

    /// The harder a blow to the body, the further he folds over it, the weaker his legs and the
    /// less his breath; a light one, as a jab's, does nothing at all. His legs go a moment after
    /// it, and within a few seconds he stands upright again.
    #[test]
    fn a_hard_blow_to_the_body_folds_him_over_it() {
        let blows = [23.0, 120.0, 180.0];
        let seen = on_all_cores::all_in_order(blows.len(), |index| struck(blows[index], 5.0));
        let [jab, middling, hard] = [seen[0], seen[1], seen[2]];
        println!("{jab:?}\n{middling:?}\n{hard:?}");
        assert_eq!((jab.arms, jab.legs.0, jab.breath), (1.0, 1.0, 1.0));
        assert!(
            middling.bent > jab.bent + 8.0 && hard.bent > middling.bent + 8.0,
            "bent {:.0}, {:.0} and {:.0} degrees",
            jab.bent,
            middling.bent,
            hard.bent
        );
        for (seen, hurts) in [(middling, 60.0 / 190.0), (hard, 120.0 / 190.0)] {
            assert!((seen.legs.0 - (1.0 - LEGS_LOSE * hurts)).abs() < 1e-6);
            assert!((seen.arms - (1.0 - ARMS_LOSE * hurts)).abs() < 1e-6);
            assert!((seen.breath - (1.0 - hurts)).abs() < 1e-6);
            assert!(
                seen.legs.1 > 0.5,
                "his legs went {:.2} s after it",
                seen.legs.1
            );
            assert!(
                (seen.ended - jab.ended).abs() < 10.0,
                "5 s on he leans {:.0} degrees",
                seen.ended
            );
        }
    }

    /// A kick still pressing counts once, by the most it has driven in, and a second blow while the
    /// first still hurts adds to it.
    #[test]
    fn a_second_blow_adds_to_the_first() {
        let mut world = create_side_fighters(Materials::default());
        for (joules, begins) in [(40.0, true), (150.0, false), (150.0, false)] {
            world.strike_body(0, joules, begins);
        }
        world.run_winded(0.3);
        let once = world.hurt_now(0, &FOLDED);
        assert!((once - 90.0 / 190.0).abs() < 1e-9, "{once}");
        world.strike_body(0, 150.0, true);
        world.run_winded(0.3);
        let twice = world.hurt_now(0, &FOLDED);
        assert!(twice > 1.8 * once, "{once} after one, {twice} after two");
        world.run_winded(OVER);
        assert_eq!(world.winded(0), None, "over and done with");
        assert_eq!(world.folds_over(0), None);
    }
}
