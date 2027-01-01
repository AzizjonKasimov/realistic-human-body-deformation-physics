//! Strikes with the legs (the user, 2026-12-31: "we need to start teaching our fighters
//! how to do some ... leg strikes"): at a kick's key a fighter strikes with whichever leg,
//! and however, his AI found to do the most damage. It found that by itself, shown none
//! (the user, 2027-01-01: "just allow AI to find the good strikes by itself").
//!
//! From the key until both feet are down again his legs meet the other fighter's trunk
//! bone on bone, and once one has landed there his thighs too, through which a foot slid
//! down off the belly. On their way up they pass them, as legs do
//! (`mover::Stands::Leg`): his front leg stands beside their way, not in it. Each part of
//! a leg meets them only once it is clear of them, as an arm does that begins to punch
//! while it lies across the other (`World::note_passing_parts`): met while it lay in his
//! thigh, that threw the leg out the way it had come from.
//!
//! What meets are the skeletons' own shapes (`skeleton::contacts`), by the rule by
//! which the AI's practice has them meet (MuJoCo's contacts; `pair_env.KICKS`,
//! `build_model.PAIR_BITS`), solved with the standing foot's hold on the floor, the
//! joints and the muscles, all at once: the kicker is pushed back as hard as he pushes,
//! and what he learned there holds here. The flesh of the two meets as it always does
//! (`outline.rs`), a leg's with a trunk's and never with a leg's: the skins of a landed
//! foot and of the thigh under it, pushed apart while the one still lay over the other,
//! tore 45 fibres of the kicker's foot in 60 kicks where 4 tear without (2026-12-31).
//!
//! When it is over, and what waits for it, is the practice's too
//! (`PairPractice._follow_kick`, `_next_move`).

use super::fighter;
use super::mover::LANDING_SPEED;
use super::reading::{action_seconds, read_fighter};
use super::*;
use crate::profile::Side;
use crate::skeleton::{Contact, Fighter, Model};

/// How long a kick goes out undisturbed, in seconds from its key: every other key waits
/// so long for it, a step's too, since the fighter stands on one leg meanwhile
/// (`pair_env.KICK_GOES_OUT`).
const GOES_OUT: f64 = 0.4;
/// How far over where it is in the stance, in body heights, the middle of a foot goes for
/// the kick to have set off, and back within, both of them, for it to be over
/// (`KICK_SET_OFF`, `KICK_BACK`); how long a kick waits for a foot to set off, and
/// lasts at most, in seconds (`KICK_WAITS`, `KICK_MOST`).
const SET_OFF: f64 = 0.08;
pub(super) const BACK: f64 = 0.03;
const WAITS: f64 = 0.6;
pub(super) const MOST: f64 = 1.2;

/// What of a kick's skeletons touches what, as MuJoCo's bits (`Shape::bits`): each
/// fighter's trunk, and his legs once his kick has landed. Neither is the floor's (1),
/// nor asked for by anything but the other's kicking legs, and his thighs.
const TRUNK: [u32; 2] = [2, 16];
const LANDED: [u32; 2] = [128, 256];
const FLOOR: u32 = 1;

/// A kick under way (`Mover::kick`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Kick {
    /// Seconds since its key, counted by the AI's actions as in its practice.
    age: f64,
    set_off: bool,
    /// How old it was as it landed, if it has.
    landed: Option<f64>,
    /// What it has pushed the other fighter away with since, in newton seconds.
    pushed: f64,
    /// How fast the faster foot went over the last substep, in metres a second.
    foot_speed: f64,
    /// What each part of the legs meets by now, in the order of `KickShapes::legs`.
    meets: [Meets; PARTS],
}

/// How many parts of a leg touch things: the thigh, the shin, the heel, the ball and the
/// toes; and of both.
const LEG_PARTS: usize = 5;
const PARTS: usize = 2 * LEG_PARTS;

/// What a part of a kicking leg meets of the other fighter (`pair_env.Kick.meets`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Meets {
    /// Nothing, as a leg that it stands on: it lies in him still.
    #[default]
    Nothing,
    Trunk,
    /// And his thighs, the kick having landed.
    Thighs,
}

impl Kick {
    /// What part `part` of the legs meets.
    fn meets(&self, part: usize) -> Meets {
        self.meets.get(part).copied().unwrap_or_default()
    }

    /// The kick as someone watching it would see it (`World::fighter_doing`).
    pub(super) fn seen(&self) -> Kicking {
        Kicking {
            age: self.age,
            going_out: self.landed.is_none() && self.age < GOES_OUT,
            landed: self.landed.is_some(),
            pushed: self.pushed,
        }
    }
}

/// The shapes of a fighter's skeleton that a kick is made with and at, by their numbers
/// (`Model::shapes`).
#[derive(Clone, Debug, Default)]
pub(super) struct KickShapes {
    /// The lead leg's thigh, its shin and what is under its foot, then the rear leg's.
    legs: Vec<usize>,
    /// The trunk's front, from the pelvis to the neck. (The head meets a leg as it
    /// meets every limb, `clash.rs`.)
    trunk: Vec<usize>,
    thighs: Vec<usize>,
}

impl KickShapes {
    /// Those of a fighter built by `rig` from bone `first` on, on `model`.
    pub(super) fn of(model: &Model, rig: &fighter::Rig, first: usize) -> Self {
        let named = |wanted: &dyn Fn(&str) -> bool| -> Vec<usize> {
            (model.shapes.iter().enumerate())
                .filter(|(_, shape)| wanted(&shape.name))
                .map(|(index, _)| index)
                .collect()
        };
        let bone = |index: usize| format!("bone{}", index - first);
        let mut legs = Vec::with_capacity(PARTS);
        for side in [Side::Lead, Side::Rear].map(Side::index) {
            legs.extend(named(&|name| name == bone(rig.thighs[side])));
            legs.extend(named(&|name| name == bone(rig.shins[side])));
            let sole = format!("sole{}_", rig.feet[side] - first);
            legs.extend(named(&|name| name.starts_with(&sole)));
        }
        let spine = [&[rig.pelvis, rig.cervical][..], &rig.spine.bones[..]].concat();
        let trunk = spine.into_iter().map(bone).collect::<Vec<_>>();
        let thighs = rig.thighs.map(bone);
        Self {
            legs,
            trunk: named(&|name| trunk.iter().any(|bone| bone == name)),
            thighs: named(&|name| thighs.iter().any(|bone| bone == name)),
        }
    }

    /// Has the skeleton `fighter`, the world's `f`th, touch the other as his kick
    /// `kick` has it; none, and his legs pass the other. What of him touches the floor
    /// is not a kick's to say, and stays as it is.
    pub(super) fn let_touch(&self, fighter: &mut Fighter, f: usize, kick: Option<&Kick>) {
        if f >= TRUNK.len() {
            return;
        }
        let other = 1 - f;
        let mut touch = |shape: usize, is: u32, meets: u32| {
            let [floor_is, floor_meets] = fighter.bits[shape].map(|bits| bits & FLOOR);
            fighter.bits[shape] = [floor_is | is, floor_meets | meets];
        };
        for &shape in &self.trunk {
            touch(shape, TRUNK[f], 0);
        }
        for (part, &shape) in self.legs.iter().enumerate() {
            match kick.map_or(Meets::Nothing, |kick| kick.meets(part)) {
                Meets::Nothing => touch(shape, 0, 0),
                Meets::Trunk => touch(shape, 0, TRUNK[other]),
                Meets::Thighs => touch(shape, LANDED[f], TRUNK[other]),
            }
        }
        // Every thigh meets the other's leg that has landed.
        for &shape in &self.thighs {
            fighter.bits[shape][1] |= LANDED[other];
        }
    }

    /// Which part of the legs `shape` is, if it is of a shin or a foot, whose touch on a
    /// trunk is a landing.
    fn strikes(&self, shape: usize) -> Option<usize> {
        (self.legs.iter().position(|&of| of == shape)).filter(|part| part % LEG_PARTS != 0)
    }
}

/// What a kick does to the other fighter over a substep, in newtons: its push along the
/// way the kicker faces, and which shape of his trunk a foot or a shin touches, where, and
/// which part of the legs that is.
#[derive(Clone, Copy, Debug, Default)]
struct Push {
    away: f64,
    touches: Option<(usize, [f64; 2], usize)>,
}

/// What `contacts` say of the kick of fighter `f`, facing `facing`, with `mine` against
/// the other's `theirs`.
fn push_of(
    contacts: &[Contact],
    f: usize,
    facing: f64,
    mine: &KickShapes,
    theirs: &KickShapes,
) -> Push {
    let mut push = Push::default();
    for contact in contacts {
        let Some(from) = contact.from else {
            continue;
        };
        // The one pushed is `on`; the push on the trunk is that, or against it.
        let (leg, trunk, way) = if from.0 == f {
            (from.1, contact.on.1, 1.0)
        } else {
            (contact.on.1, from.1, -1.0)
        };
        // (All that the legs do to all of him: a foot between his trunk and his thigh
        // pushes the one as hard as it holds the other back.)
        if !mine.legs.contains(&leg) {
            continue;
        }
        let [along, across, _] = contact.push;
        push.away += way * facing * (contact.way[0] * along + contact.across()[0] * across);
        if let (Some(part), true, None) = (
            mine.strikes(leg).filter(|_| along > 0.0),
            theirs.trunk.contains(&trunk),
            push.touches,
        ) {
            push.touches = Some((trunk, contact.place, part));
        }
    }
    push
}

impl World {
    /// Whether side-view fighter `body` is kicking.
    pub(super) fn kicking(&self, body: usize) -> Option<&Kick> {
        self.bodies.get(body)?.mover.as_ref()?.kick.as_ref()
    }

    /// Whether fighter `body`'s kick is on its way out, and every other key waits for it.
    pub(super) fn kick_goes_out(&self, body: usize) -> bool {
        self.kicking(body)
            .is_some_and(|kick| kick.age < GOES_OUT - 1e-6)
    }

    /// Fighter `body` begins to kick, or its kick is over.
    pub(super) fn set_kick(&mut self, body: usize, kick: Option<Kick>) {
        if let Some(mover) = self.bodies[body].mover.as_mut() {
            mover.kick = kick;
        }
    }

    /// Follows fighter `body`'s kick, at the start of an action of its AI: over once a
    /// foot having set off is back down and both stand, or once it has waited, or lasted,
    /// too long.
    pub(super) fn follow_kick(&mut self, body: usize) {
        let Some(mut kick) = self.kicking(body).copied() else {
            return;
        };
        kick.age += action_seconds(self);
        let feet = read_fighter(self, body).feet;
        let up = (0..2)
            .map(|side| feet[side].1 - STANCE_FEET[side])
            .fold(f64::MIN, f64::max);
        let over = if kick.set_off {
            up < BACK
        } else {
            kick.set_off = up > SET_OFF;
            !kick.set_off && kick.age > WAITS
        };
        self.set_kick(body, Some(kick).filter(|_| !over && kick.age <= MOST));
    }

    /// Notes what each kick did over the substep `h` long just solved, `share` of the
    /// step: its push, and its landing, counted as a punch's is
    /// (`World::landed_punches`), when a foot or a shin first touches the other's trunk, a
    /// foot having come fast enough to land.
    pub(super) fn note_kicks(&mut self, h: f64, share: f64) {
        if (0..self.bodies.len()).all(|body| self.kicking(body).is_none()) {
            return;
        }
        let Some(one) = self.one_skeleton.take() else {
            return;
        };
        for f in 0..one.fighters.len() {
            let (body, facing) = (one.fighters[f].body, one.fighters[f].facing);
            let Some(mut kick) = self.kicking(body).copied() else {
                continue;
            };
            let other = (0..one.fighters.len()).find(|&other| other != f);
            if let Some(g) = other {
                let theirs = &one.fighters[g];
                let push = push_of(
                    &one.solved.contacts,
                    f,
                    facing,
                    &one.fighters[f].kick,
                    &theirs.kick,
                );
                if let (Some((shape, place, part)), None, true) =
                    (push.touches, kick.landed, kick.foot_speed > LANDING_SPEED)
                {
                    kick.landed = Some(kick.age);
                    let link = one.solved.fighters[g].model.shapes[shape].link;
                    let struck = (theirs.bone_on(link))
                        .map_or(Struck::Body, |bone| self.part_of_fighter(theirs.body, bone));
                    let foot = &one.solved.fighters[f];
                    // (Of the leg that touches: its heel.)
                    let heel = one.fighters[f].kick.legs[part - part % LEG_PARTS + 2];
                    let sole = foot.model.shapes[heel].link;
                    let landed = LandedPunch {
                        by: body,
                        kind: PunchKind::Kick,
                        on: theirs.body,
                        struck,
                        speed: kick.foot_speed,
                        weight: 1.0 / foot.gives(sole, place, [facing, 0.0]).max(EPSILON),
                        at: self.solver_progress - share,
                    };
                    self.landed_punches.push(landed);
                    if struck == Struck::Head {
                        self.watch_blow(theirs.body);
                    }
                }
                if kick.landed.is_some() {
                    kick.pushed += push.away * h;
                }
                // Each part of the legs meets his trunk once it is clear of it, and his
                // thighs, once the kick has landed and it is clear of them.
                for (part, &shape) in one.fighters[f].kick.legs.iter().enumerate() {
                    let clear = |of: &[usize]| {
                        (of.iter()).all(|&theirs| one.solved.clear((f, shape), (g, theirs)))
                    };
                    let Some(meets) = kick.meets.get_mut(part) else {
                        break;
                    };
                    if *meets == Meets::Nothing && clear(&theirs.kick.trunk) {
                        *meets = Meets::Trunk;
                    }
                    if *meets == Meets::Trunk && kick.landed.is_some() && clear(&theirs.kick.thighs)
                    {
                        *meets = Meets::Thighs;
                    }
                }
            }
            let foot = (self.bodies[body].fighter.as_ref()).map_or(0.0, |rig| {
                rig.feet
                    .map(|foot| one.fighters[f].went(foot))
                    .into_iter()
                    .fold(0.0, f64::max)
            });
            kick.foot_speed = foot / h * self.mm_per_px() * 0.001;
            self.set_kick(body, Some(kick));
        }
        self.one_skeleton = Some(one);
    }
}

/// How high the middle of each foot's bone stands in the stance, the lead one's and the
/// rear one's, in body heights, as the practice reads them (`PairPractice.stance_feet`).
pub(super) const STANCE_FEET: [f64; 2] = [0.0217, 0.0390];
