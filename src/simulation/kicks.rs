//! Strikes with the legs (the user, 2026-12-31: "we need to start teaching our fighters
//! how to do some ... leg strikes"): at a kick's key a fighter strikes with whichever leg,
//! and however, his AI found to do the most damage. It found that by itself, shown none
//! (the user, 2027-01-01: "just allow AI to find the good strikes by itself").
//!
//! From the key until both feet are down again his legs meet the other fighter's trunk and
//! head bone on bone, and once one has landed there his thighs too, through which a foot slid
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
//! (`PairPractice._follow_kick`, `_next_move`), and so is the damage it does ([`Kicking::hit`]):
//! the energy it drives into his belly and his chest within a blow's time, which is what hurts
//! what lies in there (`docs/INJURY_REFERENCE.md`, Kicks to the body). By that it hurts him
//! (`winded.rs`) and reddens his skin. What it does to him below the belt counts for nothing: it
//! is a foul, and nothing there is hurt.
//!
//! That is the worst it does at any time until it is over. Until 2027-01-02 only the first quarter of
//! a second from its landing on counted: but the leg of a fighter who stands over one on the floor lies
//! in him as it sets off, touches him at once, and comes down on him half a second later, which hurt
//! nobody. Where it first hurts him so late, or comes to his head, it lands anew (`World::kick_lands`).
//!
//! His arms, while he blocks, are met in the same way (`guard.rs`), each part of a leg once it is clear
//! of both of them, and what it drives into them hurts them, and in part the body behind them.

use super::fighter;
use super::mover::LANDING_SPEED;
use super::reading::{action_seconds, read_fighter};
use super::*;
use crate::profile::Side;
use crate::skeleton::{Fighter, Model, Skeletons};

/// How long a kick goes out undisturbed, in seconds from its key: every other key waits
/// so long for it, a step's too, since the fighter stands on one leg meanwhile
/// (`pair_env.KICK_GOES_OUT`).
const GOES_OUT: f64 = 0.4;
/// How far over where it is in the stance, in body heights, the middle of a foot goes for
/// the kick to have set off, and back within, both of them, for it to be over
/// (`KICK_SET_OFF`, `KICK_BACK`); how long a kick waits for a foot to set off, and
/// lasts at most, in seconds (`KICK_WAITS`, `KICK_MOST`).
pub(super) const SET_OFF: f64 = 0.08;
pub(super) const BACK: f64 = 0.03;
const WAITS: f64 = 0.6;
pub(super) const MOST: f64 = 1.2;

/// How long a blow lasts, in substeps (17 ms, `pair_env.BLOW_SUBSTEPS`), and for how many from
/// its landing on a kick is one blow (0.25 s, `KICK_SPAN`): what hurts him first after that is another.
const BLOW: usize = 4;
pub(super) const SPAN: usize = 60;
/// When in those a kick has done its worst, and his skin shows it (50 ms: nearly all of what it
/// drives in comes in the first two blows' time).
const SHOWS: usize = 12;
/// How many of the trunk's bones lie below the belt, from the lowest up: the pelvis and the
/// lowest vertebra, over which the top of the shorts lies (`draw::clothes::WAIST`) as a belt
/// lies over the top of the hips (`pair_env.BELOW_THE_BELT`).
const BELOW_THE_BELT: usize = 2;

/// What of a kick's skeletons touches what, as MuJoCo's bits (`Shape::bits`): each
/// fighter's trunk, and his legs once his kick has landed. Neither is the floor's (1),
/// nor asked for by anything but the other's kicking legs, and his thighs.
const TRUNK: [u32; 2] = [2, 16];
const LANDED: [u32; 2] = [128, 256];
/// And his arms while he blocks (`build_model.PAIR_BITS`, "guard").
const GUARD: [u32; 2] = [512, 1024];
const FLOOR: u32 = 1;

/// A kick under way (`Mover::kick`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Kick {
    /// Seconds since its key, counted by the AI's actions as in its practice.
    age: f64,
    set_off: bool,
    /// How old it was as it landed, if it has, and where: on which of the world's bones, and how
    /// far along it and beside it.
    landed: Option<f64>,
    place: Option<(usize, Vec2)>,
    /// At which of its substeps it last came to the other's head, if it has.
    headed: usize,
    /// Whether it has landed anew, long after it first did.
    again: bool,
    /// What it has pushed the other fighter away with since, in newton seconds.
    pushed: f64,
    /// The energy it has driven into his belly and chest since, and into him below the belt,
    /// in joules ([`Driven`]); what that was at each of the last substeps of a blow's time, the
    /// most within one, and over how many substeps it has been counted.
    driven: Driven,
    past: [Driven; BLOW],
    most: Driven,
    counted: usize,
    /// Over how many substeps it will have been counted when his skin shows it.
    shows: usize,
    /// How fast the faster foot went over the last substep, in metres a second, and over each of the
    /// last few.
    foot_speed: f64,
    lately: [f64; SHOWS],
    /// What each part of the legs meets by now, in the order of `KickShapes::legs`, and whether it
    /// meets his arms, should he block.
    meets: [Meets; PARTS],
    meets_arms: [bool; PARTS],
    /// The energy it has driven into each of his arms that block since its key, the lead one's first, as
    /// `driven` is into his body, and how much of that they have felt; and whether it has touched one.
    into_arms: Driven,
    arms_past: [Driven; BLOW],
    arms_most: Driven,
    arms_felt: Driven,
    substeps: usize,
    blocked: bool,
    /// What of it all his belly and chest have felt, in joules: what it drove in there, and the share
    /// of what his arms stopped that went on into them.
    felt: f64,
}

/// Joules into the belly and the chest, and into what lies below the belt.
type Driven = [f64; 2];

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
            hit: self.most[0],
            low: self.most[1],
            into_arms: self.arms_most[0] + self.arms_most[1],
            felt: self.felt,
        }
    }

    /// Whether it has done anything to him yet: landed on his body, or pressed on his arms.
    fn touched(&self) -> bool {
        self.landed.is_some() || self.arms_most[0] + self.arms_most[1] > TOUCHES
    }

    /// Counts what it drove into his arms over one more substep, and gives what each feels of it
    /// beyond what it has felt (`PairPractice._follow_push`).
    fn drives_into_arms(&mut self, driven: Driven) -> Driven {
        let at = self.substeps % BLOW;
        self.substeps += 1;
        let mut feels = [0.0; 2];
        for (arm, now) in driven.into_iter().enumerate() {
            self.into_arms[arm] += now;
            let within = self.into_arms[arm] - self.arms_past[at][arm];
            self.arms_past[at][arm] = self.into_arms[arm];
            self.arms_most[arm] = self.arms_most[arm].max(within);
            feels[arm] = self.arms_most[arm] - self.arms_felt[arm];
            self.arms_felt[arm] = self.arms_most[arm];
        }
        feels
    }

    /// Counts what it drove into him over one more substep.
    fn drives(&mut self, driven: Driven) {
        if self.landed.is_none() {
            return;
        }
        let at = self.counted % BLOW;
        self.counted += 1;
        for (place, now) in driven.into_iter().enumerate() {
            self.driven[place] += now;
            let within = self.driven[place] - self.past[at][place];
            self.past[at][place] = self.driven[place];
            self.most[place] = self.most[place].max(within);
        }
    }
}

/// The shapes of a fighter's skeleton that a kick is made with and at, by their numbers
/// (`Model::shapes`).
#[derive(Clone, Debug, Default)]
pub(super) struct KickShapes {
    /// The lead leg's thigh, its shin and what is under its foot, then the rear leg's.
    legs: Vec<usize>,
    /// The trunk's front, from the pelvis to the neck, and the head; and that alone.
    trunk: Vec<usize>,
    head: Vec<usize>,
    /// Of that, what a blow hurts, the belly and the chest, and what lies below the belt.
    hurt: Vec<usize>,
    low: Vec<usize>,
    thighs: Vec<usize>,
    /// Both his arms whole, the lead one's upper arm, forearm and hand, then the rear one's.
    arms: Vec<usize>,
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
        let back = [&[rig.pelvis][..], &rig.spine.bones[..]].concat();
        let (low, hurt) = back.split_at(BELOW_THE_BELT);
        let of = |bones: &[usize]| {
            let names: Vec<String> = bones.iter().map(|&index| bone(index)).collect();
            named(&|name| names.iter().any(|bone| bone == name))
        };
        Self {
            legs,
            trunk: of(&[&back[..], &[rig.cervical, rig.skull]].concat()),
            head: of(&[rig.skull]),
            hurt: of(hurt),
            low: of(low),
            thighs: of(&rig.thighs),
            arms: [0, 1]
                .map(|side| of(&[rig.upper_arms[side], rig.forearms[side], rig.hands[side]]))
                .concat(),
        }
    }

    /// Which of his arms `shape` is of, the lead one 0.
    fn arm(&self, shape: usize) -> Option<usize> {
        let at = self.arms.iter().position(|&of| of == shape)?;
        Some(at / (self.arms.len() / 2))
    }

    /// Has the skeleton `fighter`, the world's `f`th, touch the other as his kick
    /// `kick` has it; none, and his legs pass the other; and his arms stop the other's legs while he
    /// `guards`. What of him touches the floor is not a kick's to say, and stays as it is.
    pub(super) fn let_touch(
        &self,
        fighter: &mut Fighter,
        f: usize,
        kick: Option<&Kick>,
        guards: bool,
    ) {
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
        for &shape in &self.arms {
            touch(shape, if guards { GUARD[f] } else { 0 }, 0);
        }
        for (part, &shape) in self.legs.iter().enumerate() {
            let arms = kick.is_some_and(|kick| kick.meets_arms.get(part) == Some(&true));
            let arms = if arms { GUARD[other] } else { 0 };
            match kick.map_or(Meets::Nothing, |kick| kick.meets(part)) {
                Meets::Nothing => touch(shape, 0, arms),
                Meets::Trunk => touch(shape, 0, TRUNK[other] | arms),
                Meets::Thighs => touch(shape, LANDED[f], TRUNK[other] | arms),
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

/// More than this, in joules, driven into his arms and a kick has touched him (`pair_env.KICK_TOUCHES`).
const TOUCHES: f64 = 1.0;

/// What a kick does to the other fighter over a substep: its push along the way the kicker
/// faces, in newtons, the power it drives into him, in watts, and which shape of his trunk a
/// foot or a shin touches, where, and which part of the legs that is, and the same where one touches
/// his head; and of his arms that block: the power into each, and what touches which.
#[derive(Clone, Copy, Debug, Default)]
struct Push {
    away: f64,
    drives: Driven,
    touches: Option<Touch>,
    head: Option<Touch>,
    into_arms: Driven,
    arm: Option<Touch>,
}

/// A shape of the one kicked, where it is touched, and by which part of the legs.
type Touch = (usize, [f64; 2], usize);

/// What the contacts of the step that `solved` just made say of the kick of fighter `f`,
/// facing `facing`, with `mine` against the other's `theirs`.
fn push_of(
    solved: &Skeletons,
    f: usize,
    facing: f64,
    mine: &KickShapes,
    theirs: &KickShapes,
) -> Push {
    let mut push = Push::default();
    for contact in &solved.contacts {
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
        let hurts = [&theirs.hurt, &theirs.low].map(|shapes| shapes.contains(&trunk));
        let (body, arm) = (hurts.iter().position(|&is| is), theirs.arm(trunk));
        if body.is_some() || arm.is_some() {
            // How fast the two came together over the step (`PairPractice.closing`).
            let went = |(of, shape): (usize, usize)| {
                let fighter = &solved.fighters[of];
                fighter.went_over_step(fighter.model.shapes[shape].link, contact.place)
            };
            let (pushes, pushed) = (went(from), went(contact.on));
            let closing = [0, 1].map(|at| (pushes[at] - pushed[at]) * contact.way[at]);
            let power = along * (closing[0] + closing[1]);
            if let Some(place) = body {
                push.drives[place] += power;
            }
            if let Some(arm) = arm {
                push.into_arms[arm] += power;
            }
        }
        let part = mine.strikes(leg).filter(|_| along > 0.0);
        if let (Some(part), true) = (part, theirs.trunk.contains(&trunk)) {
            let touch = Some((trunk, contact.place, part));
            push.touches = push.touches.or(touch);
            if theirs.head.contains(&trunk) {
                push.head = push.head.or(touch);
            }
        }
        if let (Some(part), true) = (part, arm.is_some()) {
            push.arm = push.arm.or(Some((trunk, contact.place, part)));
        }
    }
    push
}

impl World {
    /// Where `place`, in metres to the right and up from the floor, is in the picture, in pixels.
    fn in_the_picture(&self, place: [f64; 2]) -> Vec2 {
        let px = 1000.0 / self.mm_per_px();
        Vec2 {
            x: place[0] * px,
            y: self.floor_y - place[1] * px,
        }
    }

    /// Where `at` lies on bone `bone`: how far along it from its first end, and beside it.
    fn place_on(&self, bone: usize, at: Vec2) -> Vec2 {
        let bone = self.bones[bone];
        let along = normalized(subtract(bone.b, bone.a), Vec2 { x: 0.0, y: 1.0 });
        let from = subtract(at, bone.a);
        Vec2 {
            x: dot(from, along),
            y: cross(along, from),
        }
    }

    /// Where `place` on bone `bone` is now ([`World::place_on`]).
    fn place_of(&self, bone: usize, place: Vec2) -> Vec2 {
        let bone = self.bones[bone];
        let along = normalized(subtract(bone.b, bone.a), Vec2 { x: 0.0, y: 1.0 });
        let beside = soft::perpendicular(along);
        add(bone.a, add(scale(along, place.x), scale(beside, place.y)))
    }

    /// Whether side-view fighter `body` is kicking.
    pub(super) fn kicking(&self, body: usize) -> Option<&Kick> {
        self.bodies.get(body)?.mover.as_ref()?.kick.as_ref()
    }

    /// Whether `leg`, a bone of a leg that kicks, and `met`, the other fighter's skull or an arm of his
    /// that blocks, meet as the kick has them, skeleton on skeleton, and not as two limbs
    /// (`clash.rs`).
    pub(super) fn kick_meets(&self, leg: &BoneSegment, met: &BoneSegment) -> bool {
        let is_leg = matches!(leg.part, BonePart::Thigh | BonePart::Shin | BonePart::Foot);
        let meets = met.part == BonePart::Skull || self.of_a_guard(met);
        is_leg && meets && self.kicking(leg.body as usize).is_some()
    }

    /// Whether bone `bone` of fighter `body`'s trunk lies below his belt ([`BELOW_THE_BELT`]).
    pub(super) fn below_the_belt(&self, body: usize, bone: usize) -> bool {
        let rig = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref());
        rig.is_some_and(|rig| {
            let back = std::iter::once(&rig.pelvis).chain(&rig.spine.bones);
            back.take(BELOW_THE_BELT).any(|&low| low == bone)
        })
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

    /// How far over where it stands in the stance the higher foot of side-view fighter `body` is, in body
    /// heights (`PairPractice.feet_up`).
    pub(super) fn feet_up(&self, body: usize) -> f64 {
        let feet = read_fighter(self, body).feet;
        (0..2)
            .map(|side| feet[side].1 - STANCE_FEET[side])
            .fold(f64::MIN, f64::max)
    }

    /// Follows fighter `body`'s kick, at the start of an action of its AI: over once a
    /// foot having set off is back down and both stand, or once it has waited, or lasted,
    /// too long.
    pub(super) fn follow_kick(&mut self, body: usize) {
        let Some(mut kick) = self.kicking(body).copied() else {
            return;
        };
        kick.age += action_seconds(self);
        let up = self.feet_up(body);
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
                let touched = kick.touched();
                let push = push_of(&one.solved, f, facing, &one.fighters[f].kick, &theirs.kick);
                let fast = kick.foot_speed > LANDING_SPEED;
                // (How hard it turns a head is measured from its first touch of it on, one
                // that came up off his chest too, and from one that comes long after it.)
                let now = kick.substeps + 1;
                let comes = kick.headed == 0 || now >= kick.headed + SPAN;
                if push.head.is_some() && fast && comes {
                    kick.headed = now;
                    self.watch_blow(theirs.body);
                }
                let lands = push.touches.filter(|_| kick.landed.is_none() && fast);
                // (An arm that stops it is a landing of its own, told once: it may yet get past.)
                let stopped = (push.arm)
                    .filter(|_| lands.is_none() && kick.landed.is_none() && !kick.blocked && fast);
                kick.blocked |= stopped.is_some();
                if let Some(touch) = lands.or(stopped) {
                    let bone = self.kick_lands(&one, [f, g], touch, kick.foot_speed, share);
                    if lands.is_some() {
                        kick.landed = Some(kick.age);
                        kick.shows = SHOWS;
                        kick.place = bone;
                    }
                }
                if kick.landed.is_some() {
                    kick.pushed += push.away * h;
                }
                kick.drives(push.drives.map(|power| power * h));
                let feels = kick.drives_into_arms(push.into_arms.map(|power| power * h));
                for (side, joules) in [Side::Lead, Side::Rear].into_iter().zip(feels) {
                    self.strike_arm(theirs.body, side, joules);
                }
                // What his arms stop of it goes on into the body behind them in part (`guard.rs`).
                let by_his_arms = kick.arms_most[0] + kick.arms_most[1];
                let through = self.materials.kick_through_arms * by_his_arms;
                let (hurts, had_felt) = (self.materials.body_blow_felt, kick.felt);
                kick.felt = kick.most[0] + through.min(self.materials.kick_through_most);
                if kick.touched() {
                    self.strike_body(theirs.body, kick.felt, !touched);
                }
                // Long after it first touched him it comes down on him, and lands anew, once.
                kick.lately[kick.substeps % SHOWS] = kick.foot_speed;
                let stamps = had_felt < hurts && kick.felt >= hurts;
                let anew = (push.touches.filter(|_| stamps)).or(push.head.filter(|_| fast));
                if let Some(touch) = anew.filter(|_| kick.counted > SPAN && !kick.again) {
                    let came = kick.lately.into_iter().fold(0.0, f64::max);
                    kick.again = true;
                    kick.shows = kick.counted + SHOWS;
                    kick.place = self.kick_lands(&one, [f, g], touch, came, share);
                }
                if let (Some((bone, place)), true) = (kick.place, kick.counted == kick.shows) {
                    self.bruise_by_kick(theirs.body, self.place_of(bone, place), kick.most[0]);
                }
                // Each part of the legs meets his trunk once it is clear of it, and his
                // thighs, once the kick has landed and it is clear of them; and his arms while he
                // blocks, once it is clear of both.
                let guards = self.guards(theirs.body);
                for (part, &shape) in one.fighters[f].kick.legs.iter().enumerate() {
                    let clear = |of: &[usize]| {
                        (of.iter()).all(|&theirs| one.solved.clear((f, shape), (g, theirs)))
                    };
                    if let Some(meets) = kick.meets_arms.get_mut(part) {
                        *meets = guards && (*meets || clear(&theirs.kick.arms));
                    }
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

impl World {
    /// The kick of fighter `f` of `one`, his foot coming at `speed`, lands on fighter `g`'s `touch` at the end of
    /// the substep just solved, `share` of the step long: told as a punch's landing is
    /// (`World::landed_punches`). Gives the bone that he has there, and where on it.
    fn kick_lands(
        &mut self,
        one: &one_skeleton::OneSkeleton,
        [f, g]: [usize; 2],
        (shape, place, part): Touch,
        speed: f64,
        share: f64,
    ) -> Option<(usize, Vec2)> {
        let theirs = &one.fighters[g];
        let bone = theirs.bone_on(one.solved.fighters[g].model.shapes[shape].link);
        let struck = if theirs.kick.low.contains(&shape) {
            Struck::Low
        } else {
            bone.map_or(Struck::Body, |bone| self.part_of_fighter(theirs.body, bone))
        };
        let foot = &one.solved.fighters[f];
        // (Of the leg that touches: its heel.)
        let heel = one.fighters[f].kick.legs[part - part % LEG_PARTS + 2];
        let sole = foot.model.shapes[heel].link;
        let landed = LandedPunch {
            by: one.fighters[f].body,
            kind: PunchKind::Kick,
            on: theirs.body,
            struck,
            speed,
            weight: 1.0 / (foot.gives(sole, place, [one.fighters[f].facing, 0.0])).max(EPSILON),
            // (A hair into the step, if it is the first substep's: on the very line between two, a game showed it slowly in one and
            // had it heard in the other.)
            at: (self.solver_progress - share).max(1.0e-3),
        };
        self.landed_punches.push(landed);
        // The step's frame shows the foot as it touches him, as it does a fist
        // (`World::land_strikes`): what the substep began with.
        let mut moment = super::motion::MotionSnapshot::default();
        self.capture_motion_within_substep(0.0, &mut moment);
        self.show_touch(moment);
        bone.map(|bone| (bone, self.place_on(bone, self.in_the_picture(place))))
    }
}

/// How high the middle of each foot's bone stands in the stance, the lead one's and the
/// rear one's, in body heights, as the practice reads them (`PairPractice.stance_feet`).
pub(super) const STANCE_FEET: [f64; 2] = [0.0217, 0.0390];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::create_side_fighters;

    /// What a kick's damage counts at is his belly and his chest: nothing from the belt
    /// down, where the shorts are, nor his throat (the user, 2027-01-01: "sometimes the
    /// fighters kick in genital areas, which is, kind of illegal").
    #[test]
    fn a_kick_hurts_from_the_belt_to_the_neck() {
        let world = create_side_fighters(Materials::default());
        let one = world.one_skeleton.as_ref().expect("on their skeletons");
        for (f, fighter) in one.fighters.iter().enumerate() {
            let shapes = &one.solved.fighters[f].model.shapes;
            let named = |of: &[usize]| -> Vec<&str> {
                of.iter()
                    .map(|&shape| shapes[shape].name.as_str())
                    .collect()
            };
            let (low, hurt) = (named(&fighter.kick.low), named(&fighter.kick.hurt));
            assert_eq!(
                low,
                ["bone0", "bone1"],
                "the pelvis and the lowest vertebra"
            );
            let back: Vec<String> = (2..=8).map(|bone| format!("bone{bone}")).collect();
            assert_eq!(hurt, back, "the back from there to the top of the chest");
            let rig = (world.bodies[fighter.body].fighter.as_ref()).expect("a fighter");
            for bone in [rig.cervical, rig.skull] {
                let name = format!("bone{}", bone - rig.pelvis);
                let struck = named(&fighter.kick.trunk);
                assert!(struck.contains(&name.as_str()), "a kick lands on {name}");
                assert!(
                    !hurt.contains(&name.as_str()),
                    "{name} is no belly or chest"
                );
            }
        }
    }

    /// A kick's hit is the most energy it drives in within a blow's time, counted from its
    /// landing on and for as long as it lasts: a leg that stood in one on the floor touches him as it
    /// sets off, and comes down on him long after.
    #[test]
    fn a_kicks_hit_is_the_most_within_a_blows_time() {
        let mut kick = Kick::default();
        kick.drives([500.0, 0.0]);
        assert_eq!(kick.seen().hit, 0.0, "before it lands it drives nothing in");
        kick.landed = Some(0.3);
        for driven in [60.0, 90.0, 30.0, 10.0, 40.0, 0.0, 0.0, 0.0, 25.0] {
            kick.drives([driven, 0.1 * driven]);
        }
        let seen = kick.seen();
        // (60 + 90 + 30 + 10; the 40 after them is of the next blow.)
        assert!((seen.hit - 190.0).abs() < 1e-9, "{} J", seen.hit);
        assert!(
            (seen.low - 19.0).abs() < 1e-9,
            "{} J below the belt",
            seen.low
        );
        for _ in 0..SPAN {
            kick.drives([0.0; 2]);
        }
        kick.drives([150.0, 0.0]);
        assert!(
            (kick.seen().hit - 190.0).abs() < 1e-9,
            "a softer one long after"
        );
        kick.drives([150.0, 0.0]);
        assert!((kick.seen().hit - 300.0).abs() < 1e-9, "a harder one");
    }
}
