//! What can be seen of side-view fighters, for a game's computer opponent and
//! its rules: what each fighter is doing (a punch on its way, a step, down or
//! getting up), as a person watching the screen would read it, what each
//! punch that landed this step struck, the head, the body, or a leg, and how
//! much strength each fighter's arms have left as they tire (`fatigue.rs`).
//! None of it feeds the simulation: it is read after a step, and reading it
//! changes nothing.

use super::*;

/// A blow of a fighter's: the lead hand's straight jab, the rear hand's cross, or
/// the lead leg's push kick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PunchKind {
    Jab,
    Cross,
    Kick,
}

/// A punch a fighter is throwing ([`Doing::punch`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Punching {
    pub kind: PunchKind,
    /// Seconds since it set off.
    pub age: f64,
    /// Still on its way out: it has neither landed, been stopped, nor begun
    /// to come back.
    pub going_out: bool,
    /// Its fist has landed on the other fighter.
    pub landed: bool,
}

/// A kick a fighter is making ([`Doing::kick`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kicking {
    /// Seconds since its key.
    pub age: f64,
    /// Still on its way out: it has not landed, and every other key waits for it.
    pub going_out: bool,
    /// Its foot has landed on the other fighter.
    pub landed: bool,
    /// What it has pushed the other away with since, in newton seconds.
    pub pushed: f64,
    /// How hard it hit his belly and his chest: the energy it drove into them, the most
    /// within a blow's 17 ms, in joules. Kicks of 200 to 256 J press a man's chest as hard as
    /// one chance in four of a severe injury (`docs/INJURY_REFERENCE.md`, Kicks to the body).
    pub hit: f64,
    /// And into him below the belt: a foul, which hurts nothing here.
    pub low: f64,
    /// And into his arms, if he blocks it (`guard.rs`).
    pub into_arms: f64,
    /// What of it all his belly and chest feel, and are hurt by: the hit, and the share of what his arms
    /// stopped that goes on into them (`Materials::kick_through_arms`).
    pub felt: f64,
}

/// A step a fighter is taking ([`Doing::step`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stepping {
    /// Toward the other fighter, or away from it.
    pub forward: bool,
    /// How far through the step it is, from 0 as it sets off to 1.
    pub progress: f64,
}

/// What a side-view fighter is doing ([`World::fighter_doing`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Doing {
    pub punch: Option<Punching>,
    pub kick: Option<Kicking>,
    /// Its arms stop what comes at it (`guard.rs`).
    pub blocking: bool,
    pub step: Option<Stepping>,
    /// It is down, fallen or knocked out ([`World::fighter_fallen`]), from
    /// the moment it goes down until it stands on its feet again.
    pub fallen: bool,
    /// It is getting up: its muscles have come back and it is on its way
    /// from the floor to its feet (`rise.rs`).
    pub getting_up: bool,
}

/// What a landed punch struck ([`LandedPunch::struck`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Struck {
    /// The head or the neck.
    Head,
    /// The chest or the belly, or for a punch the hips.
    Body,
    /// By a kick, his hips and the belly's lowest part, below the belt: a foul.
    Low,
    Leg,
    /// An arm that stopped it (`guard.rs`). Seen from the side, a punch goes past arms that do not
    /// guard (`mover::Stands`).
    Arm,
}

/// A punch whose fist landed on another body this step, or a kick whose foot did
/// ([`World::landed_punches`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandedPunch {
    /// The fighter that threw it, and the punch.
    pub by: usize,
    pub kind: PunchKind,
    /// The body it landed on, and what of it the knuckles met first.
    pub on: usize,
    pub struck: Struck,
    /// How fast the fist was going as it landed, in metres a second.
    pub speed: f64,
    /// The weight behind the fist as it landed, in kilograms
    /// (`World::weight_behind_fist`); behind a kick's foot, what the foot weighs with all
    /// that it is jointed to, pushed at where it landed.
    pub weight: f64,
    /// How far through the step its fist touched the skin, from 0 to 1: the
    /// moment to draw the touch at (`World::blend_motion_along`).
    pub at: f64,
}

/// How much strength a side-view fighter's arms have left
/// ([`World::fighter_stamina`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamina {
    /// Each arm's, the viewer's left one first, from 1 fresh down toward 0:
    /// the share of its muscles' fresh strength they can give now, each
    /// joint's muscles counting by their strength (`fatigue.rs`).
    pub arms: [f64; 2],
}

impl Stamina {
    /// Both arms' together.
    pub fn both(&self) -> f64 {
        0.5 * (self.arms[0] + self.arms[1])
    }
}

impl World {
    /// How much strength side-view fighter `body`'s arms have left as their
    /// muscles tire and recover; `None` for a body that is not a side-view
    /// fighter.
    pub fn fighter_stamina(&self, body: usize) -> Option<Stamina> {
        self.bodies.get(body)?.mover.as_ref()?;
        // Each arm's muscles' strength left, and fresh.
        let mut sums = [(0.0, 0.0); 2];
        for joint in &self.bone_joints {
            let arm = match joint.drive.limb {
                Limb::LeftArm => 0,
                Limb::RightArm => 1,
                _ => continue,
            };
            if self.joint_body(joint) != body {
                continue;
            }
            for muscles in joint.drive.muscles.iter().filter(|muscles| muscles.tires()) {
                sums[arm].0 += joint.drive.max_torque * muscles.capacity();
                sums[arm].1 += joint.drive.max_torque;
            }
        }
        Some(Stamina {
            arms: sums.map(|(left, fresh)| if fresh > 0.0 { left / fresh } else { 1.0 }),
        })
    }

    /// What side-view fighter `body` is doing now, as someone watching it
    /// would see it; `None` for a body that is not a side-view fighter.
    pub fn fighter_doing(&self, body: usize) -> Option<Doing> {
        let mover = self.bodies.get(body)?.mover.as_ref()?;
        Some(Doing {
            step: self.ai_stepping(body),
            ..mover.doing()
        })
    }

    /// The punches whose fists landed on another body during the last step:
    /// each lands once, on the step its knuckles first meet something
    /// (`land_strikes`), whether it then drives on or is stopped.
    pub fn landed_punches(&self) -> &[LandedPunch] {
        &self.landed_punches
    }

    /// How far down the window side-view fighter `body`'s lowest part
    /// reaches, its shins and feet left out, since they stand on the floor:
    /// the lowest end of its trunk, head, thighs, and arms, in pixels, each
    /// bone's radius below it. The sound hears a falling fighter's body
    /// reach the floor by it (`sound.rs`); `None` for a body that is not a
    /// side-view fighter.
    pub fn fighter_low_point(&self, body: usize) -> Option<f64> {
        let rig = self.bodies.get(body)?.fighter.as_ref()?;
        [rig.pelvis, rig.cervical, rig.skull]
            .into_iter()
            .chain(rig.spine.bones)
            .chain(rig.thighs)
            .chain(rig.upper_arms)
            .chain(rig.forearms)
            .chain(rig.hands)
            .filter_map(|bone| self.bones.get(bone))
            .map(|bone| bone.a.y.max(bone.b.y) + bone.radius)
            .reduce(f64::max)
    }

    /// What part of side-view fighter `body` a fist that touched the skin
    /// over bone `bone` struck: its skull and neck the head, its legs' bones
    /// a leg, its arms' an arm, and the rest (the spine, the ribs, the hips) the body. A body
    /// that is not a fighter is all body.
    pub(super) fn part_of_fighter(&self, body: usize, bone: usize) -> Struck {
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
        else {
            return Struck::Body;
        };
        let in_pairs = |pairs: &[[usize; 2]]| pairs.iter().any(|pair| pair.contains(&bone));
        if bone == rig.skull || bone == rig.cervical {
            Struck::Head
        } else if in_pairs(&[rig.thighs, rig.shins, rig.feet]) {
            Struck::Leg
        } else if in_pairs(&[rig.upper_arms, rig.forearms, rig.hands]) {
            Struck::Arm
        } else {
            Struck::Body
        }
    }
}
