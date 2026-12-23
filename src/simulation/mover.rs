//! How a side-view fighter moves. A move is not code in the solver: it is a
//! pose the body is asked to take, a handful of numbers that change from step
//! to step (`profile::Pose`: where the hips are, how the trunk leans, where
//! the feet and the fists are). From the pose, [`World::drive_movers`] works
//! out where every joint should be turned (`profile::Joints`), and the body's
//! own muscles turn them there (`JointDrive`), as strongly as a person's and
//! no more; the hold on the hips carries them where the pose puts them
//! (`Carry`), and a stepping foot is swung through the air by its leg and set
//! down. So a new move is a few lines that change the pose, and what the
//! body does on the way, how fast a fist gets, what a blow in the middle of
//! a move does to it, is still the simulation's.
//!
//! The poses here are set by hand from how boxers move: the stance bounces
//! and sways; a step moves the leading foot first and the other after it; a
//! jab drives the lead fist straight at where the other fighter's head is as
//! it sets off, the lead shoulder going forward with it; a cross turns the
//! hips and shoulders through, the rear shoulder coming forward and the rear
//! heel off the floor; leaning back takes the head out of reach over the
//! back leg; a duck bends the knees and folds the trunk under a punch. The
//! hand's way out and back is the smoothest there is (Flash and Hogan 1985),
//! as `punch.rs`'s is.

use super::punch::{smooth, FIST_FRONT, LANDING_SPEED};
use super::rise::Down;
use super::sides::BonePiece;
use super::soft::{perpendicular, KG_PER_MASS};
use super::tools::{FistContact, FistLanding, Spared};
use super::*;
use crate::profile::{self, Hinge, Joints, Place, Pose, Side};

/// A move a side-view fighter can be told to make ([`World::command`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// A straight punch with the lead hand, the one nearer the other
    /// fighter.
    Jab,
    /// A straight punch with the rear hand, the hips and shoulders turning
    /// through.
    Cross,
    /// A step toward the other fighter, and one away.
    StepIn,
    StepOut,
    /// Leaning back out of reach, for as long as it is held (`true`) until
    /// let go (`false`).
    LeanBack(bool),
    /// Ducking under a punch, for as long as it is held. A jab or a cross
    /// thrown while ducking, and not leaning back, goes to the body.
    Duck(bool),
    /// Blocking, for as long as it is held: the forearms close in front of
    /// the face and stop a punch at the head, which otherwise goes through
    /// the hands ([`World::stands`]), and a punch to the body passes under
    /// them. Held while ducking, they come down over the body instead (a low
    /// block): they stop a punch to the body and leave the head open.
    Block(bool),
    /// Not a move the fighter makes but a shove it takes: a push on its
    /// trunk over a tenth of a second from outside, of so many newton
    /// seconds, back toward its rear foot (negative, forward), as a person
    /// is pushed in balance experiments (12 to 56 N s; McGreavy et al. 2020).
    /// For films and tests of how a fighter holds, steps, or falls.
    Shoved(i32),
}

/// How often the stance bounces, in hertz: a boxer on the balls of the feet
/// bounces about twice a second.
const BOUNCE_HERTZ: f64 = 2.1;
/// How far the hips rise and fall with the bounce, and sway forward and
/// back with every other bounce, in body heights.
const BOUNCE_RISE: f64 = 0.004;
const BOUNCE_SWAY: f64 = 0.004;

/// How far a step carries the fighter, in body heights (about 23 cm), and
/// how long its hips take to get there, in seconds: about two thirds of the
/// way by the time the lead foot comes down, 0.37 s on, since the lead leg
/// reaches only about 11 cm past where the stance has it. Moved a fifth of
/// the way by then, the hips left the lead foot out of reach of the floor.
const STEP_LENGTH: f64 = 0.13;
const STEP_SECONDS: f64 = 0.6;
/// How high a stepping foot lifts, in body heights: a boxer's feet skim the
/// floor.
const STEP_LIFT: f64 = 0.020;
/// The nearest two fighters stand to each other, hips to hips, in body
/// heights (89 cm): a step toward the other carries a fighter only as far as
/// that. A straight punch still has its room there, a cross landing at 8 m/s.
/// Boxers do fight nearer, with hooks and uppercuts, which the fighters do
/// not have yet; walked in on each other with only straight punches, their
/// arms and trunks stood in each other's space, with their hips as near as
/// 36 cm, and of the 116 things one random fight tore or put out, 110 went
/// with the hips nearer than 90 cm.
pub(super) const NEAREST_STAND: f64 = 0.50;
/// The shortest step a fighter takes, in body heights (5 cm): with less room
/// than that left before the other fighter, it stays where it stands.
const SHORTEST_STEP: f64 = 0.03;

/// How far in front of its head a fighter's guard reaches, in body heights:
/// to its lead fist (`profile::guard_fists`). Two fighters' guards do not
/// reach past each other (`Mover::crowded`).
const GUARD_REACH: f64 = 0.168;

/// How near two parts' bones come, as a share of the flesh both carry,
/// before the parts count as lying across each other
/// (`World::note_passing_parts`): three quarters of it, a quarter of their
/// flesh inside each other, where meeting all at once throws them apart.
const PASSING_DEPTH: f64 = 0.75;

/// A punch's timing, in seconds: how long the fist takes out, how long it
/// stays there, and how long it takes back. Trained boxers' fists went from
/// setting off to landing in about 0.10 to 0.22 s (a professional's cross
/// 0.10 s, Atha et al. 1985; crosses within combinations 0.13 s, Whiting et
/// al. 1988; single hardest crosses 0.22 +/- 0.10 s, Piorkowski et al.
/// 2011), and these times bring the fists in at trained boxers' speeds: a
/// cross at about 9 m/s (Olympic boxers 9.1 +/- 2.1, Walilko et al. 2005;
/// 8.2 +/- 1.1, Piorkowski et al. 2011; 8.9 for a professional, Atha et al.
/// 1985) and a jab a little under it (boxers' jabs were about as fast as
/// their crosses, Kimm and Thiel 2015). `docs/INJURY_REFERENCE.md`, Punches.
const JAB_SECONDS: (f64, f64, f64) = (0.11, 0.02, 0.20);
const CROSS_SECONDS: (f64, f64, f64) = (0.15, 0.03, 0.28);
/// How much of the arm's full length a punch reaches at most: the elbow
/// stays a little bent, as a boxer keeps it.
const STRIKE_REACH: f64 = 0.975;
/// How long a fist that has landed goes on driving into what it hit before
/// it is pulled back, in seconds: bare fists stayed in contact with a pad
/// for 27 ms (17-41; Adamec et al. 2021). Pulled back on the step it landed,
/// a cross arriving at 9.6 m/s left the head moving at 0.2 to 1.2 m/s, where
/// 2.9 kg at 9.1 m/s (Walilko et al. 2005) shared with a head of about 4.6 kg
/// leaves it at about 3.5.
const FOLLOW_THROUGH_SECONDS: f64 = 0.03;

/// How long a fist's push on what it struck lasts, in seconds, rising and
/// falling as half a sine wave (`World::land_fist_blows`): a punch's force
/// on a head spikes over about 8 to 10 ms (80 g blows over about 8 ms; 10 ms
/// in models of punch force), though the fist stays against it longer.
/// Passed on evenly over the 30 ms the fist stays in contact, a cross gave
/// the head the speed Walilko, Viano and Bir (2005) measured (2.9 m/s) but
/// spun it at 768 rad/s^2 and threw it at 10 g, where Olympic boxers'
/// straight punches spun a dummy's head at 6,343 and threw it at 58.
const BLOW_SECONDS: f64 = 0.008;

/// How firmly a fighter's hips are carried across and upward, in hertz on
/// the body's weight, and the hardest the hold pushes each end of the pelvis
/// each way, in body weights: half of what feet gripping a dry floor can
/// push sideways with (a friction coefficient near 1 on the whole body's
/// weight), and half of the two and a half body weights legs bear.
const CARRY_HERTZ: Vec2 = Vec2 { x: 2.0, y: 6.0 };
const CARRY_LIMIT: Vec2 = Vec2 { x: 0.5, y: 1.25 };

/// How firmly a fighter's hips are kept tilted as its moves have them, in
/// hertz on the whole body's turning about its hips: an estimate, between
/// how firmly the hips are carried across and upward, firm enough that a
/// deep duck's weight tips the body a degree or two and soft enough that a
/// hard cross on the head rocks it back a few. And the hardest the legs turn
/// the hips, in newton metres: with the strength of both hips' muscles
/// (`fighter.rs`, `hinge_drive`), which are what turns a standing person's
/// pelvis on its legs.
const CARRY_TILT_HERTZ: f64 = 3.0;
const CARRY_TILT_LIMIT: f64 = 2.0 * fighter::HIP_STRENGTH;

/// How deep a fighter's knuckles sink into what they hit, at the most, in
/// metres: as far as the flesh over bone gives, an estimate, the trunk's
/// being a centimetre or two thick. A face's flesh is 6 to 12 mm thick, and
/// the skull under it stops the fist sooner (`shaped_bones.rs`): let sink
/// only 8 mm, a cross pressed the face in 0.8 mm rather than 1.1 and turned
/// the head as hard. The bare fist of the sandbox is carried through its
/// whole step, 15 cm at a cross's speed, as a tool in the hand is, and
/// shoves and drags the skin all that way: a cross that happened to reach
/// the face as a step began split its skin (5 of 42 crosses).
const FIST_SINKS_METRES: f64 = 0.02;

/// How quickly the arms close into a block and open again, in hertz: they
/// are most of the way in a tenth of a second.
const BLOCK_HERTZ: f64 = 5.0;
/// How far closed a block is, from 0 to 1, once its arms stand in a punch's
/// way.
const BLOCK_CLOSED: f64 = 0.5;

/// How much of a duck's fold of the trunk a body punch takes out as it goes,
/// at its full reach: a boxer punching to the body drops level by bending
/// the knees and keeps from pitching forward over them, chin and shoulder
/// in line with the target (coaches' advice on body jabs and crosses). Left
/// folded, a fighter punching from a duck reached down past its own knees,
/// and its fist stopped on a blocking fighter's elbows or fell short.
const BODY_UPRIGHT: f64 = 0.6;
/// Where a body punch aims on the other fighter, from the top of its lower
/// back toward its hips: the solar plexus and the liver, under the ribs,
/// where boxers aim body shots.
const BODY_TARGET: f64 = 0.1;

/// How much of the bare fist's weight is behind a jab (`World::land_fist`).
/// Elite boxers' lead hand lands with 0.59 of their rear hand's force, 2,847
/// against 4,800 N (Smith et al. 2000), at about the same hand speed (Kimm
/// and Thiel 2015); a blow's force goes with its speed and the square root
/// of the weight behind it (`cover.rs`), so a jab at eight ninths of a
/// cross's speed has 0.45 of its weight behind it.
const JAB_WEIGHT: f64 = 0.45;

/// A move held or let go, and how far into it the body is, eased in and
/// out: from 0 in the stance to 1 in the move's pose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Held {
    held: bool,
    amount: f64,
    speed: f64,
}

impl Held {
    /// Moves `amount` toward 1 while held and 0 once let go, as a critically
    /// damped spring settles, `quickness` hertz fast.
    fn ease(&mut self, quickness: f64, dt: f64) {
        self.ease_at_most(quickness, f64::INFINITY, dt);
    }

    /// As [`Held::ease`], but speeding `amount` up toward 1 by no more than
    /// `most` a second each second.
    fn ease_at_most(&mut self, quickness: f64, most: f64, dt: f64) {
        let omega = 2.0 * PI * quickness;
        let target = if self.held { 1.0 } else { 0.0 };
        let pull = (omega * omega * (target - self.amount) - 2.0 * omega * self.speed).min(most);
        self.speed += pull * dt;
        self.amount += self.speed * dt;
        if !self.held && self.amount.abs() < 1.0e-4 && self.speed.abs() < 1.0e-3 {
            self.amount = 0.0;
            self.speed = 0.0;
        }
    }
}

/// A step being taken: how far it carries the fighter, in body heights
/// (forward positive), how long ago it began, and when each foot came down
/// on the floor, the one that went first first.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Step {
    /// How far each foot goes: as far as the step is told to go until the
    /// first foot is down, then as far as that foot really went, so that the
    /// other foot keeps the stance's length behind it and the hips go to
    /// where the stance has them over both. Which way it goes stays
    /// `forward`'s.
    by: f64,
    forward: bool,
    /// Taken to catch the body as its weight runs past its feet: the first
    /// foot hands its weight over at once, the body already falling the way
    /// the step goes.
    catching: bool,
    /// Where the hips' way begins, in body heights on from where the stance
    /// has them: where they already are for a step that catches the body.
    /// Begun from where the stance had them, a step catching a fighter shoved
    /// forward pulled its hips back 17 cm against their run, and it rebounded
    /// into a second step 41 cm back.
    hips_from: f64,
    age: f64,
    /// A foot's swing ends as it strikes the floor, as in SIMBICON (Yin,
    /// Loken and van de Panne 2007) and Coros, Beaudoin and van de Panne
    /// (2010), or a moment after its time runs out; the other foot hands its
    /// weight over and lifts only once the first is down, so that a foot
    /// always stands. Lifted together for a tenth of the step, both feet were
    /// off the floor at once, and nothing held the fighter up.
    down: [Option<f64>; 2],
}

/// How long the first foot takes to hand its weight to the other foot
/// before it lifts, while the body begins to fall the way the step goes, in
/// seconds: a person's first step begins so, the pressure under the feet
/// moving back to push the body forward before the stepping foot lifts (the
/// postural phase of gait initiation). Lifted after 0.05 s, the lead foot
/// swung forward while the body stood still, and swinging it pushed the
/// hips back. How long the second foot takes, and how long a foot takes its
/// share back once it is down: its push on the floor is brought to nothing
/// before it lets go (`balance.rs`).
const LEAN_SECONDS: f64 = 0.12;
const UNLOAD_SECONDS: f64 = 0.05;
/// How long the first foot and then the second swing, in seconds, and how
/// much longer a foot still in the air is carried down before it is set
/// down regardless.
const SWING_SECONDS: [f64; 2] = [0.25, 0.20];
const LANDING_GRACE_SECONDS: f64 = 0.08;
/// How near where the step sets it down a swinging foot must be, in body
/// heights (1 cm), to be set down as it touches the floor: a short step of
/// 9 cm, set down 3 cm short, went a third less far.
const LANDING_NEAR: f64 = 0.006;

/// How far past where a fighter's weight is running a step that catches it
/// puts the foot, in body heights (5 cm), and the farthest such a step
/// goes, in body heights (52 cm): about the 0.6 leg lengths Coros, Beaudoin
/// and van de Panne (2010) take as a step's longest, short of the 78% of
/// their height a young adult steps out on purpose.
const CATCH_PAST: f64 = 0.03;
const FARTHEST_STEP: f64 = 0.30;

/// Where along the other fighter's skull a punch aims, from its base (0) to
/// its crown (1): at the height of the jaw, as boxers aim. Strikes to the
/// jaw ended 54% of UFC knockouts (Hutchison et al. 2014), and on a dummy's
/// head a blow off its centre turned it about twice as hard as one through
/// it (McIntosh and Patton 2015). Aimed at the middle of the head (0.45), a
/// cross landed well turned it at about 2,300 rad/s^2, its turning changing
/// by 15 rad/s within the blow; at the jaw, at about 3,100 and by 20. Aimed
/// lower still, at the chin's point, it turned the head no harder and met
/// the hands of the guard more often.
pub(super) const AIM_UP_THE_SKULL: f64 = 0.0;

/// How far a duck lowers the hips, in body heights (18 cm).
const DUCK_DROP: f64 = 0.100;

/// How fast a duck sets the hips falling, at the most, as a share of how
/// fast things fall: a body drops by its legs giving way under it, the floor
/// pushing back less than its weight, and in a countermovement jump's
/// unweighting the floor's push falls to about a fifth of the body's weight
/// (McMahon, Suchomel, Lake and Comfort 2018). Eased in as a spring that
/// pulls hardest at once, a duck asked the hips to fall at 4 g, and the legs,
/// folding faster than the body could drop, pulled both feet off the floor
/// for a tenth of a second; stepping back so, a fighter fell.
const DUCK_FALL: f64 = 0.8;

/// How quickly a fighter stands up out of a crouch after getting up off the
/// floor, in hertz (`Mover::crouch`): most of the way in about a second; and
/// how far down it may still be, from 1 crouched to 0, once it stands.
const CROUCH_HERTZ: f64 = 0.7;
const STOOD_UP: f64 = 0.05;

/// How long a shove from outside pushes (`Move::Shoved`), in seconds.
const SHOVE_SECONDS: f64 = 0.1;

/// How high above the floor a fighter's hips are, at the least, while its
/// legs still bear it, in body heights (44 cm): a duck takes them down to
/// about 0.40, and below this it has fallen.
const FALLEN_HIPS: f64 = 0.25;

impl Step {
    fn new(by: f64) -> Self {
        Self {
            by,
            forward: by > 0.0,
            catching: false,
            hips_from: 0.0,
            age: 0.0,
            down: [None; 2],
        }
    }

    /// A step `by` body heights long taken to catch the body (`catching`),
    /// its hips `hips_from` body heights on from where the stance has them.
    fn catching(by: f64, hips_from: f64) -> Self {
        Self {
            catching: true,
            hips_from,
            ..Self::new(by)
        }
    }

    /// The foot that goes first, the lead's 0: the one on the side the step
    /// goes to.
    fn first(&self) -> usize {
        if self.forward {
            0
        } else {
            1
        }
    }

    /// The first foot is down, `went` body heights on from where it stood:
    /// the step goes as far, no farther than it was told and never back.
    fn went(&mut self, went: f64) {
        self.by = if self.forward {
            went.clamp(0.0, self.by)
        } else {
            went.clamp(self.by, 0.0)
        };
    }

    /// The side of the foot that goes `order`-th, 0 first.
    fn side(&self, order: usize) -> usize {
        if order == 0 {
            self.first()
        } else {
            1 - self.first()
        }
    }

    /// When the foot that goes `order`-th begins to hand its weight over:
    /// the first at once, the second once the first is down.
    fn starts(&self, order: usize) -> Option<f64> {
        if order == 0 {
            Some(0.0)
        } else {
            self.down[0]
        }
    }

    /// How long the foot that goes `order`-th takes to hand its weight over.
    fn handing(&self, order: usize) -> f64 {
        if order == 0 && !self.catching {
            LEAN_SECONDS
        } else {
            UNLOAD_SECONDS
        }
    }

    /// When the foot that goes `order`-th lifts, if it has begun to hand
    /// its weight over.
    fn lifts(&self, order: usize) -> Option<f64> {
        self.starts(order).map(|start| start + self.handing(order))
    }

    /// Whether the foot that goes `order`-th is in the air: its weight
    /// handed over and not yet down.
    fn swinging(&self, order: usize) -> bool {
        self.down[order].is_none() && self.lifts(order).is_some_and(|lifts| self.age >= lifts)
    }

    /// How far through its swing the foot that goes `order`-th is, from 0
    /// on the floor where it stood to 1 over where it lands.
    fn swung(&self, order: usize) -> f64 {
        match (self.down[order], self.lifts(order)) {
            (Some(_), _) => 1.0,
            (None, Some(lifts)) => smooth((self.age - lifts) / SWING_SECONDS[order]),
            (None, None) => 0.0,
        }
    }

    /// Whether the foot that goes `order`-th, in the air, is to be set down
    /// now: on the floor at its swing's end, `near` where it lands, or its
    /// time and a moment more gone. Set down as soon as it grazed the floor,
    /// still moving at 1.4 m/s, a foot slid on 10 cm past where it was meant
    /// to land; carried on instead, it is slowed there.
    fn lands(&self, order: usize, on_floor: bool, near: bool) -> bool {
        let Some(lifts) = self.lifts(order).filter(|_| self.swinging(order)) else {
            return false;
        };
        let late = self.age >= lifts + SWING_SECONDS[order] + LANDING_GRACE_SECONDS;
        late || (on_floor && near && self.swung(order) >= 0.9)
    }

    /// How far through its swing each foot is, the lead foot's first, and
    /// how far the hips have gone.
    fn progress(&self) -> ([f64; 2], f64) {
        let mut feet = [0.0; 2];
        for order in 0..2 {
            feet[self.side(order)] = self.swung(order);
        }
        (feet, smooth(self.age / STEP_SECONDS))
    }

    /// Which feet are in the air, the lead foot's first.
    fn lifted(&self) -> [bool; 2] {
        let mut lifted = [false; 2];
        for order in 0..2 {
            lifted[self.side(order)] = self.swinging(order);
        }
        lifted
    }

    /// How much of its share each foot bears, the lead's first: all of it
    /// standing, handed to the other foot before it lifts, and taken back
    /// once it is down.
    fn loads(&self) -> [f64; 2] {
        let mut loads = [1.0; 2];
        for order in 0..2 {
            loads[self.side(order)] = match (self.down[order], self.starts(order)) {
                (Some(down), _) => smooth((self.age - down) / UNLOAD_SECONDS),
                (None, Some(start)) => 1.0 - smooth((self.age - start) / self.handing(order)),
                (None, None) => 1.0,
            };
        }
        loads
    }

    fn done(&self) -> bool {
        self.age >= STEP_SECONDS
            && self.down[1].is_some_and(|down| self.age >= down + UNLOAD_SECONDS)
    }
}

/// A punch being thrown.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Strike {
    hand: Side,
    age: f64,
    /// Where the knuckles aim, in the fighter's own frame: where the other
    /// fighter's head was as the punch set off, or its body.
    target: Place,
    /// Thrown while ducking, at the other fighter's body: the knees stay
    /// bent and the trunk comes up out of the duck as it goes.
    body: bool,
    /// When its fist first landed on something, if it has.
    landed: Option<f64>,
    /// When it turned back before reaching its full length, its fist having
    /// landed or its arm having been stopped, how far out the punch aimed
    /// then, and how far out the fist had really got: the body comes back
    /// from where the punch had taken it, and the fist from where it is.
    turned: Option<(f64, f64, f64)>,
    /// How fast it goes against a fresh arm's punch, from 1 down: the
    /// square root of the strength the arm had left as it set off
    /// (`fatigue.rs`). A punch is thrown as hard as the arm can; pulling
    /// with a share of the strength, the arm covers the same way in the
    /// time a share's square root longer, at that much less speed.
    pace: f64,
    /// How long its fist takes out, stays, and takes back, for a punch the
    /// movement AI throws (`Mover::strike_driven`), whose fist goes as its
    /// recording has it: the hand-written punches' times otherwise.
    given: Option<(f64, f64, f64)>,
}

impl Strike {
    fn seconds(&self) -> (f64, f64, f64) {
        if let Some(given) = self.given {
            return given;
        }
        let (out, stay, back) = match self.hand {
            Side::Lead => JAB_SECONDS,
            Side::Rear => CROSS_SECONDS,
        };
        // A tired arm goes out and comes back slower; its fist stays as long.
        (out / self.pace, stay, back / self.pace)
    }

    /// How far into the punch the body is, from 0 in the stance to 1 with
    /// the fist at the end of its way: the trunk's turn, the shoulders, the
    /// hips. Turned back, it comes back smoothly from as far as it had gone.
    fn reach(&self) -> f64 {
        let (out, stay, back) = self.seconds();
        match self.turned {
            Some((age, reach, _)) => reach * (1.0 - smooth((self.age - age) / back)),
            None => smooth(self.age / out) - smooth((self.age - out - stay) / back),
        }
    }

    /// How far out the fist aims, from 0 in the guard to 1 at the end of its
    /// way: as far as the body is into the punch, or, turned back, coming
    /// back from where the fist had really got. A fist held up by what it
    /// hit comes back from where it is, not from where it would have been;
    /// the body, brought back from there too, was jerked back as far in one
    /// step, the shoulder a cross carries forward with it, and the shoulder
    /// tore (10 of 46 blocked crosses).
    fn fist_reach(&self) -> f64 {
        let (_, _, back) = self.seconds();
        match self.turned {
            Some((age, _, fist)) => fist * (1.0 - smooth((self.age - age) / back)),
            None => self.reach(),
        }
    }

    /// Still on its way out, not yet coming back.
    fn going_out(&self) -> bool {
        self.turned.is_none() && self.age < self.seconds().0
    }

    fn done(&self) -> bool {
        let (out, stay, back) = self.seconds();
        match self.turned {
            Some((age, ..)) => self.age >= age + back,
            None => self.age >= out + stay + back,
        }
    }

    /// The punch turns back from `reached` of its way out, where its fist
    /// has got to, or from as far as it aims if that is nearer: a fist held
    /// up by what it hit comes back from where it is, not from where it
    /// would have been.
    fn turn_back(&mut self, reached: f64) {
        if self.going_out() {
            let aimed = self.reach();
            self.turned = Some((self.age, aimed, reached.clamp(0.0, aimed)));
        }
    }

    /// The fist has landed: it drives on for as long as a fist stays in
    /// contact (`FOLLOW_THROUGH_SECONDS`) and then turns back.
    fn land(&mut self) {
        if self.going_out() && self.landed.is_none() {
            self.landed = Some(self.age);
        }
    }

    /// Whether a fist that landed has driven on for as long as it stays in
    /// contact, and should now come back.
    fn followed_through(&self) -> bool {
        self.going_out()
            && self.landed.is_some_and(|landed| {
                // A punch to the body turns back as it lands: the trunk
                // does not give way as a struck head does, and driven on
                // into it the fist pinned its own skin there, which tore
                // (21 of 92 body punches into an open fighter, 6 so).
                let through = if self.body {
                    0.0
                } else {
                    FOLLOW_THROUGH_SECONDS
                };
                self.age >= landed + through
            })
    }
}

/// What moves a side-view fighter: where it stands, what it is doing, and
/// what its joints were last asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Mover {
    /// The stance it was built in and stands in (`fighter::Rig::stance`),
    /// which every move begins from and its joints' turns are counted from.
    pub(super) stance: Pose,
    /// Seconds since it was built, which its bounce keeps time by.
    clock: f64,
    /// How far forward of where it was built it stands, in body heights.
    place: f64,
    /// Where the ball of each foot stands, forward of where the fighter was
    /// built, in body heights, the lead foot's first.
    feet: [f64; 2],
    step: Option<Step>,
    /// Off its feet: its weight ran past where any step could catch it, its
    /// hips sank to the floor, or a blow knocked it out (`knockout.rs`). It
    /// takes no moves until it has got up again (`rise.rs`).
    pub(super) down: Option<Down>,
    /// A shove it is taking (`Move::Shoved`): how hard, in newton seconds,
    /// and how long ago it began.
    shoved: Option<(f64, f64)>,
    strike: Option<Strike>,
    lean: Held,
    duck: Held,
    block: Held,
    /// How far down it is crouched, standing up after getting up off the
    /// floor (`rise.rs`): from 1 in a deep crouch to 0 in its stance; and
    /// how far forward of where its stance has them over its feet its hips
    /// were as it began, in body heights, which they come back from as it
    /// stands.
    crouch: Held,
    crouch_place: f64,
    /// How far it sits back on its hips, in body heights, to keep its guard
    /// from reaching past the other fighter's (`World::drive_movers`): a
    /// fighter that leans or ducks toward one standing close goes down
    /// where it stands instead of into the other. Leaning in regardless,
    /// two fighters ducking at the nearest they stand had their heads 30 cm
    /// apart and their guards a forearm's length into each other, and the
    /// muscles holding those poses ground arm on arm until skin split.
    crowded: f64,
    /// How far each joint was turned from the stance on the last step, in
    /// the order of [`Hinge::ALL`], and where each end of the hips was put,
    /// from which the aims' speeds follow.
    last_turns: Option<[f64; 16]>,
    last_toes: Option<[f64; 2]>,
    last_hips: Option<[Vec2; 2]>,
    /// A pose set from outside on every step, in place of the moves, with
    /// how much further to turn each joint than it asks: a trained
    /// controller's (`training.rs`). While it is set, the fighter takes no
    /// catching step of its own, so what keeps it up is the controller's.
    pub(super) driven: Option<Driven>,
}

/// A pose and joint turns set from outside (`Mover::driven`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Driven {
    pub(crate) pose: Pose,
    /// Radians, in the order of [`Hinge::ALL`], the figure's way round.
    pub(crate) turns: [f64; 16],
    /// How far to turn each foot's toes from straight, up positive, the
    /// lead foot's first, in radians: for a fighter whose feet bend at them
    /// (`toes.rs`), which no pose turns.
    pub(crate) toes: [f64; 2],
    /// How far to turn the pelvis and slide the shoulders, set apart from
    /// the pose (`one_ai::trunk_turns`): turned through the pose, the hips
    /// and shoulders would move the legs and arms the pose reaches with, and
    /// with them every joint's turn, which a movement AI aims on its own.
    /// None turns them as the pose does.
    pub(crate) trunk: Option<Trunk>,
}

/// How fast a shoulder's seat slides across the chest, and a hip's along the
/// pelvis, at most, in metres a second, as a trunk turned apart from a pose
/// turns (`Driven::trunk`): about as fast as the hand-written cross slides its
/// rear shoulder, which the shoulder follows (0.135 body heights in 0.15 s
/// on a least-jerk path, up to 3 m/s); a hip, nearer the spine and on the
/// slower-turning pelvis, a third of that. Moved to its aim within a step,
/// a shoulder whose chest the random aims turned from end to end slid 27
/// cm in a sixtieth of a second, where 1.5 m/s back across the chest slipped
/// it out of place (`recorded::SHOULDER_BACK_MOST`).
const TRUNK_SHOULDER_SPEED: f64 = 3.0;
const TRUNK_HIP_SPEED: f64 = 1.0;
/// How fast that speed changes at most, in metres a second squared: as
/// fast as the hand-written cross speeds its rear shoulder up and slows it
/// down (5.8 times its 0.236 m over its 0.15 s squared on a least-jerk
/// path, about 60), which the shoulder follows; a hip a third of that.
/// Turned by random aims from one end to the other at once, a seat sliding
/// at full speed one way reversed within a step, the arm could not follow
/// it, and the shoulder was pulled out of place, 11 times in 48 tries alone.
const TRUNK_SHOULDER_PICKUP: f64 = 60.0;
const TRUNK_HIP_PICKUP: f64 = 20.0;

/// How far a fighter's trunk is turned: how far its lead hip lies forward of
/// the hips' middle along the pelvis (`Pose::hip_turn`), and how far each
/// shoulder has slid forward across the chest (`Pose::shoulders`), in body
/// heights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Trunk {
    pub(crate) hip_turn: f64,
    pub(crate) shoulders: [f64; 2],
}

impl Mover {
    pub(super) fn new(stance: Pose) -> Self {
        Self {
            stance,
            clock: 0.0,
            place: 0.0,
            feet: [stance.feet[0].ball.0, stance.feet[1].ball.0],
            step: None,
            down: None,
            shoved: None,
            strike: None,
            lean: Held::default(),
            duck: Held::default(),
            block: Held::default(),
            crouch: Held::default(),
            crouch_place: 0.0,
            crowded: 0.0,
            last_turns: None,
            last_toes: None,
            last_hips: None,
            driven: None,
        }
    }

    /// What it is doing, as someone watching it would see it (`sight.rs`).
    pub(super) fn doing(&self) -> Doing {
        Doing {
            punch: self.strike.map(|strike| Punching {
                kind: punch_kind(strike.hand),
                to_body: strike.body,
                age: strike.age,
                out_seconds: strike.seconds().0,
                going_out: strike.going_out() && strike.landed.is_none(),
                landed: strike.landed.is_some(),
                reach: strike.fist_reach(),
            }),
            step: self.step.map(|step| Stepping {
                forward: step.forward,
                progress: (step.age / STEP_SECONDS).min(1.0),
                catching: step.catching,
            }),
            lean: self.lean.amount.clamp(0.0, 1.0),
            duck: self.duck.amount.clamp(0.0, 1.0),
            block: self.block.amount.clamp(0.0, 1.0),
            leaning: self.lean.held,
            ducking: self.duck.held,
            blocking: self.block.held,
            guarded: self.block.amount >= BLOCK_CLOSED,
            guard_low: self.block.amount >= BLOCK_CLOSED && self.duck.held,
            fallen: self.down.is_some(),
            getting_up: self.down.as_ref().is_some_and(Down::getting_up),
        }
    }

    /// Down, as `down` has it: the step and the punch it was making stop,
    /// and it lets go of what it held. Getting up, it stands with its hands
    /// in its guard; a move held before it went down is held again only when
    /// told again.
    pub(super) fn go_down(&mut self, down: Down) {
        self.down = Some(down);
        self.step = None;
        self.strike = None;
        self.shoved = None;
        for held in [&mut self.lean, &mut self.duck, &mut self.block] {
            *held = Held::default();
        }
        self.last_turns = None;
        self.last_hips = None;
    }

    /// A punch with its `hand` that the movement AI throws, its fist setting
    /// off now (`ai_fighters.rs`): its arm goes as the AI moves it, out in
    /// `out` seconds and back in `back`, and the punch is marked as one so
    /// that its fist lands as a hand-written punch's does (`land_strikes`)
    /// and the game reads it as a punch (`doing`). `target`, where the other
    /// fighter's head is in its own frame, or straight ahead.
    pub(super) fn strike_driven(&mut self, hand: Side, out: f64, back: f64, target: Option<Place>) {
        let target = target.unwrap_or_else(|| {
            let own = Joints::of(&self.pose()).head();
            (own.0 + 0.45, own.1 - 0.02)
        });
        self.strike = Some(Strike {
            hand,
            age: 0.0,
            target,
            body: false,
            landed: None,
            turned: None,
            pace: 1.0,
            given: Some((out, 0.0, back)),
        });
    }

    /// The movement AI's punch is over, its fist back at its guard
    /// (`ai_fighters.rs`, `World::follow_punch`): its strike ends.
    pub(super) fn end_driven_strike(&mut self) {
        if self.strike.is_some_and(|strike| strike.given.is_some()) {
            self.strike = None;
        }
    }

    /// Its feet's balls stand at `feet`, in body heights forward of where it
    /// was built, the lead foot's first, moved there by the movement AI
    /// (`ai_fighters.rs`): it stands where its stance would have its feet
    /// about the same middle (`World::fighter_stands`). Stood by its lead
    /// foot, as getting up stands it (`stand_up_from`), it stood a step
    /// ahead whenever that foot swung forward, and two fighters walking in
    /// on each other judged their room a step late; stood by its hips, it
    /// stood ahead as it leaned into a step, stopped there, and stood 28 cm
    /// back again once its hips came back over its feet.
    pub(super) fn stands_on(&mut self, feet: [f64; 2]) {
        let stance = self.stance;
        self.feet = feet;
        self.place =
            0.5 * (feet[0] + feet[1]) - 0.5 * (stance.feet[0].ball.0 + stance.feet[1].ball.0);
    }

    /// Move `made` taken ([`World::command`]): a punch at `aims`, the other
    /// fighter's head and body in its own frame (the head's, then the
    /// body's; straight ahead if none), with the lead hand and the rear if
    /// each is `free` to throw and as fast as `paces` says (`Strike::pace`);
    /// a step toward the other fighter of at most `room` body heights, or
    /// away; a hold begun or let go; a shove.
    pub(super) fn take_move(
        &mut self,
        made: Move,
        aims: [Option<Place>; 2],
        room: f64,
        free: [bool; 2],
        paces: [f64; 2],
    ) {
        let [head, belly] = aims;
        let strike = |mover: &Mover, hand: Side| {
            // A punch thrown while ducking goes to the body: a boxer's level
            // change. Leaning back too, it goes to the head as ever: a lean
            // takes the weight back as a body punch carries it up out of the
            // duck, and a fighter ducking, leaning, and punching to the body
            // at once fell (random side-view fight 12).
            let body = mover.duck.held && !mover.lean.held;
            // At the other fighter's head or body, or straight ahead at the
            // height of its own.
            let aimed = if body { belly } else { head };
            let target = aimed.unwrap_or_else(|| {
                let own = Joints::of(&mover.pose()).head();
                (own.0 + 0.45, own.1 - if body { 0.30 } else { 0.02 })
            });
            Strike {
                hand,
                age: 0.0,
                target,
                body,
                landed: None,
                turned: None,
                pace: paces[hand.index()],
                given: None,
            }
        };
        match made {
            Move::Jab if free[0] => self.strike = Some(strike(self, Side::Lead)),
            Move::Cross if free[1] => self.strike = Some(strike(self, Side::Rear)),
            Move::StepIn if self.step.is_none() => {
                let by = STEP_LENGTH.min(room);
                if by >= SHORTEST_STEP {
                    self.step = Some(Step::new(by));
                }
            }
            Move::StepOut if self.step.is_none() => {
                self.step = Some(Step::new(-STEP_LENGTH));
            }
            Move::LeanBack(held) => self.lean.held = held,
            Move::Block(held) => self.block.held = held,
            Move::Duck(held) => self.duck.held = held,
            Move::Shoved(newton_seconds) => self.shoved = Some((f64::from(newton_seconds), 0.0)),
            _ => {}
        }
    }

    /// A copy of it that takes the keys and moves no body: the move list of
    /// a fighter the AI moves to targets (`Materials::ai_targets`, the user's
    /// decision of 2026-12-12), whose pose (`pose`) says where the AI's
    /// fists, hips and chest should be. It stands where this one stands,
    /// doing nothing, its clock stopped so that its stance does not bounce
    /// (the user chose standing still over bouncing for the AI, 2026-12-03).
    pub(super) fn ghost_of(&self) -> Mover {
        Mover {
            clock: 0.0,
            step: None,
            down: None,
            shoved: None,
            strike: None,
            lean: Held::default(),
            duck: Held::default(),
            block: Held::default(),
            crouch: Held::default(),
            crouch_place: 0.0,
            crowded: 0.0,
            last_turns: None,
            last_toes: None,
            last_hips: None,
            driven: None,
            ..self.clone()
        }
    }

    /// Whether one of its holds is held now: a block, a duck, or a lean
    /// back (`Move::Block`, `Move::Duck`, `Move::LeanBack`).
    pub(super) fn holding(&self) -> bool {
        self.block.held || self.duck.held || self.lean.held
    }

    /// A ghost (`ghost_of`) on by a step `dt` long, its moves going on as
    /// `World::drive_movers` takes a fighter's on, but by time alone: its
    /// holds ease (a duck no faster than `duck_most`, `World::duck_most`), a
    /// step's feet come down as their swings end, and a punch goes out and
    /// back over its whole way, as no fist of its own lands.
    pub(super) fn advance_ghost(&mut self, dt: f64, duck_most: f64) {
        self.lean.ease(2.4, dt);
        self.duck.ease_at_most(2.4, duck_most, dt);
        self.block.ease(BLOCK_HERTZ, dt);
        if let Some(step) = &mut self.step {
            step.age += dt;
            for order in 0..2 {
                if step.lands(order, true, true) {
                    step.down[order] = Some(step.age);
                }
            }
            if step.done() {
                let by = step.by;
                self.place += by;
                for foot in &mut self.feet {
                    *foot += by;
                }
                self.step = None;
            }
        }
        if let Some(strike) = &mut self.strike {
            strike.age += dt;
            if strike.done() {
                self.strike = None;
            }
        }
    }

    /// How far a ghost's step under way is to take it, in body heights,
    /// forward positive: as far as a step goes, or as far as the room ahead
    /// let it (`take_move`).
    #[cfg(test)]
    pub(super) fn step_length(&self) -> Option<f64> {
        self.step.map(|step| step.by)
    }

    /// A ghost stands where its fighter's feet are, `feet` as `stands_on`
    /// takes them, unless it is stepping: a step's hips go on from where it
    /// began.
    pub(super) fn anchor_ghost(&mut self, feet: [f64; 2]) {
        if self.step.is_none() {
            self.stands_on(feet);
        }
    }

    /// The punch it is throwing, if any: the hand's side (the lead's 0) and
    /// where its fist is to reach, in its own frame: what the punch aims at
    /// within the arm's reach, or as far toward it as the arm reaches
    /// (`STRIKE_REACH`), the end of the line it is thrown along.
    #[cfg(test)]
    pub(super) fn punch_aim(&self) -> Option<(usize, Place)> {
        let strike = self.strike?;
        let (pose, line) = self.pose_and_strike_line();
        let (_, end) = line?;
        let side = strike.hand.index();
        let shoulder = Joints::of(&pose).shoulder[side];
        let from = |at: Place| libm::hypot(at.0 - shoulder.0, at.1 - shoulder.1);
        Some((
            side,
            if from(strike.target) <= from(end) {
                strike.target
            } else {
                end
            },
        ))
    }

    /// Up on its feet after getting up off the floor (`rise.rs`), `crouch`
    /// of the way down into a deep crouch, its feet's balls at `feet`, and
    /// its hips at `hips`, in body heights forward of where it was built: it
    /// stands up out of the crouch into its stance over its feet, its hips
    /// coming from where they are to where the stance has them as it rises.
    /// Its stance set by its hips alone, a fighter getting up off a knee, its
    /// hips over its lead foot, had its stance's lead foot 30 cm ahead of
    /// its own, and stood bobbing from foot to foot.
    pub(super) fn stand_up_from(&mut self, hips: f64, feet: [f64; 2], crouch: f64) {
        self.feet = feet;
        self.crowded = 0.0;
        self.crouch = Held {
            held: false,
            amount: crouch,
            speed: 0.0,
        };
        self.last_turns = None;
        self.last_hips = None;
        // Where the stance has its hips over its lead foot, and where the
        // crouch puts them from there.
        self.place = feet[0] - self.stance.feet[0].ball.0;
        self.crouch_place = 0.0;
        let crouched = self.pose().hips.0;
        self.crouch_place = if crouch > EPSILON {
            (hips - crouched) / crouch
        } else {
            0.0
        };
    }

    /// The pose the fighter is asked to take now.
    pub(super) fn pose(&self) -> Pose {
        self.pose_and_strike_line().0
    }

    /// How far forward of where it was built the front of its guard would
    /// stand, in body heights, by where it stands and how it leans, ducks,
    /// and blocks alone: without the punch it may be throwing, which is
    /// meant to reach the other fighter, and before it sits back for the
    /// other fighter (`crowded`).
    fn guard_front(&self) -> f64 {
        let still = Mover {
            strike: None,
            crowded: 0.0,
            ..self.clone()
        };
        Joints::of(&still.pose()).head().0 + GUARD_REACH
    }

    /// The pose the fighter is asked to take now, and the line its punching
    /// fist is thrown along, if it is throwing a punch: from where the fist
    /// stood in its guard to where the punch ends.
    fn pose_and_strike_line(&self) -> (Pose, Option<(Place, Place)>) {
        let mut pose = self.stance;
        let turn = 2.0 * PI * BOUNCE_HERTZ * self.clock;
        let (bounce, sway) = (libm::sin(turn), libm::sin(turn * 0.5));
        // The stance, alive: a small bounce and a slower sway; sat back on
        // its hips as far as the other fighter crowds it.
        pose.hips.0 += self.place + BOUNCE_SWAY * sway - self.crowded;
        pose.hips.1 += BOUNCE_RISE * bounce;
        pose.lumbar += 0.004 * sway;
        pose.thorax += 0.008 * sway;
        pose.feet[1].pitch += 0.04 * bounce;
        for side in 0..2 {
            pose.feet[side].ball.0 = self.feet[side];
        }
        // A step: each foot swings to where it lands, and the hips go with
        // them.
        if let Some(step) = &self.step {
            let (feet, hips) = step.progress();
            for side in 0..2 {
                pose.feet[side].ball.0 += step.by * feet[side];
                pose.feet[side].ball.1 += STEP_LIFT * libm::sin(PI * feet[side]);
            }
            pose.hips.0 += step.hips_from + (step.by - step.hips_from) * hips;
        }
        // Leaning back: the weight goes over the back leg, whose heel comes
        // down to bear it, and the trunk away from the punch, the chin
        // tucked. On the ball of the rear foot alone, its heel still raised
        // as the stance has it, the weight had only that ball's width behind
        // it, and a fighter carried by its own legs tipped over backward.
        let lean = self.lean.amount;
        pose.feet[1].pitch *= 1.0 - lean;
        pose.hips.0 -= 0.070 * lean;
        pose.hips.1 -= 0.010 * lean;
        pose.pelvis -= 0.10 * lean;
        pose.lumbar -= 0.20 * lean;
        pose.thorax -= 0.30 * lean;
        pose.neck -= 0.26 * lean;
        pose.head -= 0.10 * lean;
        // Ducking: the knees bend and the trunk folds forward under the
        // punch, the eyes still on the other fighter.
        let duck = self.duck.amount;
        // A body punch keeps the knees bent and brings the trunk up out of
        // the fold as it goes.
        let body_reach = self
            .strike
            .filter(|strike| strike.body)
            .map_or(0.0, |strike| strike.reach());
        let fold = duck * (1.0 - BODY_UPRIGHT * body_reach);
        pose.hips.0 += 0.010 * duck;
        pose.hips.1 -= DUCK_DROP * duck;
        pose.pelvis += 0.16 * fold;
        pose.lumbar += 0.28 * fold;
        pose.thorax += 0.40 * fold;
        pose.neck += 0.26 * fold;
        pose.head += 0.02 * fold;
        // Standing up after getting up off the floor, it comes up out of a
        // deep crouch.
        if self.crouch.amount > 0.0 {
            pose = profile::crouched(&pose, self.crouch.amount);
            pose.hips.0 += self.crouch_place * self.crouch.amount;
        }
        // Blocking: the chin tucks behind the forearms and the back rounds.
        let block = self.block.amount;
        pose.hips.1 -= 0.006 * block;
        pose.thorax += 0.05 * block;
        pose.neck += 0.06 * block;
        pose.head += 0.08 * block;
        // The weight stays where the stance and the steps put the hips,
        // however a duck, a lean, or a block bends the trunk; a punch, below,
        // carries it on into the blow, as a cross does.
        profile::keep_the_weight(&mut pose, &self.stance);
        // A punch turns the trunk into it before the fists are placed, so
        // the guard rides on the trunk as it turns.
        let reach = self.strike.map_or(0.0, |strike| strike.reach());
        if let Some(strike) = &self.strike {
            match strike.hand {
                Side::Lead => {
                    pose.shoulders[0] += 0.045 * reach;
                    pose.shoulders[1] -= 0.020 * reach;
                    pose.thorax += 0.05 * reach;
                    pose.hips.0 += 0.015 * reach;
                }
                Side::Rear => {
                    pose.shoulders[1] += 0.135 * reach;
                    pose.shoulders[0] -= 0.055 * reach;
                    pose.lumbar += 0.03 * reach;
                    pose.thorax += 0.08 * reach;
                    pose.hips.0 += 0.045 * reach;
                    pose.hips.1 -= 0.010 * reach;
                    pose.feet[1].pitch += 0.38 * reach;
                }
            }
        }
        // The fists stand by the head, wherever the trunk has taken it, and
        // close in front of the face in a block.
        let joints = Joints::of(&pose);
        let head = joints.head();
        pose.fists = profile::guard_fists(head);
        // Held while ducking, the block comes down over the body: the low
        // block, which leaves the head open.
        let low = if self.duck.held { duck } else { 0.0 };
        let (high, under) = (profile::block_fists(head), profile::low_block_fists(head));
        for (side, fist) in pose.fists.iter_mut().enumerate() {
            let closed = (
                high[side].0 + (under[side].0 - high[side].0) * low,
                high[side].1 + (under[side].1 - high[side].1) * low,
            );
            fist.0 += (closed.0 - fist.0) * block;
            fist.1 += (closed.1 - fist.1) * block;
        }
        let mut line_thrown = None;
        if let Some(strike) = &self.strike {
            let side = strike.hand.index();
            // A punch is thrown through what it aims at, to the arm's reach
            // with the elbow a little bent, so the fist meets it on the way,
            // still fast: aimed to stop at the head, it would arrive as it
            // came to rest.
            let shoulder = joints.shoulder[side];
            let line = (strike.target.0 - shoulder.0, strike.target.1 - shoulder.1);
            let far = libm::hypot(line.0, line.1).max(1.0e-9);
            let most = STRIKE_REACH * (profile::UPPER_ARM + profile::FOREARM + profile::HAND);
            let target = (
                shoulder.0 + line.0 * most / far,
                shoulder.1 + line.1 * most / far,
            );
            let guard = pose.fists[side];
            line_thrown = Some((guard, target));
            let out = strike.fist_reach();
            pose.fists[side] = (
                guard.0 + (target.0 - guard.0) * out,
                guard.1 + (target.1 - guard.1) * out,
            );
            if strike.hand == Side::Rear {
                // The lead hand comes back to the chin as the rear goes out.
                pose.fists[0].0 -= 0.050 * reach;
                pose.fists[0].1 -= 0.008 * reach;
            }
        }
        (pose, line_thrown)
    }
}

/// The punch thrown with the hand on `side`: the lead's jab, the rear's
/// cross.
fn punch_kind(side: Side) -> PunchKind {
    match side {
        Side::Lead => PunchKind::Jab,
        Side::Rear => PunchKind::Cross,
    }
}

/// A fighter's own frame in the world: where on the floor it was built to
/// stand, how tall it is, and which way it faces (1 the window's right, -1
/// its left).
#[derive(Clone, Copy)]
pub(super) struct Frame {
    pub(super) stand: Vec2,
    pub(super) height: f64,
    pub(super) facing: f64,
}

impl Frame {
    pub(super) fn world(&self, place: Place) -> Vec2 {
        Vec2 {
            x: self.stand.x + self.facing * place.0 * self.height,
            y: self.stand.y - place.1 * self.height,
        }
    }

    pub(super) fn own(&self, at: Vec2) -> Place {
        (
            (at.x - self.stand.x) * self.facing / self.height,
            (self.stand.y - at.y) / self.height,
        )
    }
}

/// A fist a fighter has landed, sharing its momentum with what it landed on
/// over the time a fist stays in contact (`World::land_fist_blows`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FistBlow {
    /// The fighter that threw it, the side of its punching arm, and that
    /// arm's hand, whose knuckles the push acts at.
    body: usize,
    side: Side,
    hand: usize,
    /// Where its knuckles landed, the way the fist was going, and how fast,
    /// in pixels a second.
    at: Vec2,
    heading: Vec2,
    speed: f64,
    /// The weight behind the fist, in the engine's unit of mass.
    mass: f64,
    /// The momentum its landing already gave what it struck, along its way
    /// (`FistLanding::given`).
    given: f64,
    /// What the fist passes without touching.
    spares: Spared,
    /// Once the pieces it landed on are measured: the bone struck, the
    /// momentum the fist passes on, and how long it has been passing it.
    passing: Option<(usize, f64, f64)>,
    /// With `Materials::fist_lands_solved`, the bone under the skin the fist
    /// touched (`World::fist_touch`), which its blow goes to.
    touched: Option<usize>,
}

/// How a landed fist met what it struck (`World::measure_fist_blow`), in the
/// engine's units: the bone struck and the momentum passed on to the pieces it
/// moves; and for the read-outs (`print_blow_ledger`), the weight behind the
/// fist, how fast the two closed, how far the blow's line passes from those
/// pieces' middle, the fist's way, and how hard the pieces are to turn.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BlowMet {
    pub(super) struck: usize,
    pub(super) impulse: f64,
    pub(super) weight: f64,
    pub(super) closing: f64,
    pub(super) lever: f64,
    pub(super) heading: Vec2,
    pub(super) inertia: f64,
}

/// What a landed fist met, for the read-outs (`print_landings_seen`): the
/// fighter that threw it; its knuckles' sweep through the step, from and
/// to, where they stopped in what they met, and how fast, in metres a
/// second; and, once its blow is measured, the bone it goes to and how far
/// that bone's skin lay from the knuckles, in pixels.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LandingTrace {
    pub(super) body: usize,
    pub(super) from: Vec2,
    pub(super) to: Vec2,
    pub(super) met: Vec2,
    pub(super) speed: f64,
    pub(super) blow: Option<(usize, f64)>,
    /// Why its blow passed nothing on, if it did not
    /// (`World::why_no_blow`): the nearest bone's skin from the knuckles and
    /// the reach allowed, in pixels, and the impulse left to pass.
    pub(super) no_blow: Option<(f64, f64, f64)>,
    /// What its sweep pushed (`FistLanding::traced`).
    pub(super) pushed: (Vec2, Vec2, Vec<usize>, Vec<(usize, f64)>),
    /// The skin point the fist touched (`World::fist_touch`), if it did, and
    /// its hand bone.
    pub(super) touch: Option<usize>,
    pub(super) hand: usize,
}

/// Where the flesh and bones of a blocking arm lay before a fist landed on
/// it (`World::brace_arm`): each point's place, and each bone's two ends.
struct ArmBefore {
    points: Vec<(usize, Vec2)>,
    bones: Vec<(usize, Vec2, Vec2)>,
}

/// How a part of a body stands to another body's punches and limbs. Seen
/// from the side, two fighters' arms cross the same space on the screen
/// without meeting: a fighter's hands in its stance are held one each side
/// of the line a straight punch comes down, so the punch goes between them,
/// through the hands as the side view shows it, and only arms closed in
/// front of the face in a block are in its way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stands {
    /// In the way: a head, a trunk, a leg, or any part of a body that is
    /// not a side-view fighter.
    Body,
    /// A fighter's arm held beside it, out of the other's way.
    Beside,
    /// A fighter's arm throwing a punch, out or back.
    Striking,
    /// A fighter's arm closed in front of it in a block.
    Guarding,
    /// A fighter's leg: in the way of the other fighter's trunk and arms,
    /// but not of its legs, which stand to one side of it. A boxer stands
    /// with its feet about shoulder-width apart across, so two facing each
    /// other, each leading with the same foot, have their lead feet either
    /// side of the line between them; met leg to leg in the side view, two
    /// fighters stepping in to the nearest they stand stubbed their lead
    /// feet on each other's and stood 5 cm short.
    Leg,
}

/// How much of the bare fist's weight is behind a punch thrown with the arm
/// on `side`: all of it behind the rear hand's cross, less behind a jab.
fn punch_weight(side: Side) -> f64 {
    match side {
        Side::Lead => JAB_WEIGHT,
        Side::Rear => 1.0,
    }
}

/// The side whose arm `limb` is, for a fighter's arms.
fn side_of(limb: Limb) -> Option<Side> {
    match limb {
        Limb::LeftArm => Some(Side::Lead),
        Limb::RightArm => Some(Side::Rear),
        _ => None,
    }
}

/// How far `joint` of a side-view fighter facing `facing` can be turned, as
/// a pose's turns count it (`World::aim_joints`: from the joint's aim in the
/// stance, the figure's way round), the low end first: its muscles aim
/// `-facing` times a turn past the joint's own aim, within the joint's range
/// from its rest.
pub(super) fn turn_range(joint: &BoneJoint, facing: f64) -> (f64, f64) {
    let one = -facing * (joint.min_angle - joint.drive.aim);
    let other = -facing * (joint.max_angle - joint.drive.aim);
    (one.min(other), one.max(other))
}

/// The turn `turn` asks of a joint, brought into the joint's range `(low,
/// high)` as `turn_range` gives it: the same way round a whole number of
/// turns away, where that lies in the range, and else the range's end nearer
/// it round the circle, as a muscle can pull its joint to its end and no
/// further (Unreal Engine projects a drive's target onto its joint's limits
/// so, `FConstraintInstance::ClampDriveTargetToLimits`). Counted within a
/// half turn either way of the stance's, as `aim_joints` counts it, a turn
/// of about half a turn flips from one side to the other: getting up off its
/// front with its rear leg folded up behind it, a fighter's rear foot, up in
/// the air and set on the floor as it lay, was asked to fold 194 degrees
/// from its stance;
/// blended from where it lay, the ankle's aim went 37 degrees past one end
/// of its range, then, as the asked turn passed half a turn, jumped in one
/// step to past the other end and on to 74 degrees past it, and its muscles
/// swung the foot through the whole range and on until the ankle slipped,
/// 53 degrees past (`self_harm::print_self_harm`, pairs, seed 9).
pub(super) fn into_range(turn: f64, (low, high): (f64, f64)) -> f64 {
    round_to_range(turn, (low, high)).clamp(low, high)
}

/// `angle` taken the same way round a whole number of turns away so that it
/// lies in the range `(low, high)`, or, where no such angle does, so that it
/// lies past the range's end nearer it round the circle; not brought into the
/// range. The way a joint with ends to its range counts its turns, rather
/// than within a half turn either way: a shoulder turns through about 230
/// degrees, and counted within a half turn, an arm aimed from one end of it
/// toward the other, 211 degrees away, was pushed the shorter way round, out
/// past the end it stood near and into its stop, until it slipped
/// (`World::solve_joint_drives`).
pub(super) fn round_to_range(angle: f64, (low, high): (f64, f64)) -> f64 {
    let full = 2.0 * PI;
    // The same way round, at or above the low end and less than a turn on.
    let mut up = tame_angle(angle);
    while up < low {
        up += full;
    }
    while up >= low + full {
        up -= full;
    }
    if up - high <= low + full - up {
        up
    } else {
        up - full
    }
}

impl World {
    /// Has the hold on side-view fighter `body`'s hips carry them as its
    /// moves will (`Carry`), from where they stand: set before the body
    /// settles, so that it learns its weight on the hold that will carry
    /// it.
    pub(super) fn carry_fighter_hips(&mut self, body: usize) {
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.clone())
        else {
            return;
        };
        // How hard the whole body is to turn about its hips, as it stands.
        let Some(hips) = self.bones.get(rig.pelvis).map(|pelvis| pelvis.b) else {
            return;
        };
        let about_hips = |at: Vec2| {
            let from = subtract(at, hips);
            dot(from, from)
        };
        let flesh: f64 = self
            .points
            .iter()
            .filter(|point| point.body as usize == body && !point.pinned && !point.is_ghost())
            .map(|point| point.mass * about_hips(point.position))
            .sum();
        let bones: f64 = self
            .bones
            .iter()
            .filter(|bone| bone.body as usize == body)
            .map(|bone| bone.mass * 0.5 * (about_hips(bone.a) + about_hips(bone.b)))
            .sum();
        // Where the stance as built puts each end of the hips from the
        // ankles, which legs that carry the hips hold them over as it
        // settles, before any move does.
        let from_ankles = self.fighter_frame(body).map(|frame| {
            let joints = Joints::of(&rig.stance.pose());
            let ends = self.pelvis_ends(&frame, &joints);
            let ankles = joints.ankle.map(|ankle| frame.world(ankle));
            ends.map(|end| ankles.map(|ankle| subtract(end, ankle)))
        });
        for hold in &mut self.hip_holds {
            if hold.bone == rig.pelvis {
                hold.carry = Some(Carry {
                    offset: Vec2::default(),
                    speed: Vec2::default(),
                    from_ankles: from_ankles
                        .map_or([Vec2::default(); 2], |from| from[usize::from(hold.end_b)]),
                    hertz: CARRY_HERTZ,
                    limit: scale(CARRY_LIMIT, tissue::BODY_MASS_KG * STANDARD_GRAVITY),
                    tilt_hertz: CARRY_TILT_HERTZ,
                    tilt_inertia: flesh + bones,
                    tilt_limit: CARRY_TILT_LIMIT,
                    tilt_impulse: 0.0,
                });
            }
        }
    }

    /// Gives body `body` what moves a side-view fighter, standing in its
    /// stance.
    pub(super) fn give_mover(&mut self, body: usize) {
        if self
            .bodies
            .get(body)
            .is_some_and(|state| state.fighter.is_some())
        {
            let stance = self.bodies[body]
                .fighter
                .as_ref()
                .map_or(profile::stance(), |rig| rig.stance.pose());
            self.bodies[body].mover = Some(Mover::new(stance));
        }
    }

    /// How sheet `sheet` of body `body`'s flesh stands to another body
    /// ([`Stands`]).
    pub(super) fn stands(&self, body: u8, sheet: u8) -> Stands {
        let Some(state) = self.bodies.get(body as usize) else {
            return Stands::Body;
        };
        let (Some(_), Some(mover)) = (&state.fighter, &state.mover) else {
            return Stands::Body;
        };
        if fighter::leg_sheet(sheet) {
            return Stands::Leg;
        }
        let Some(side) = fighter::arm_of_sheet(sheet) else {
            return Stands::Body;
        };
        if mover.strike.is_some_and(|strike| strike.hand == side) {
            Stands::Striking
        } else if mover.block.amount >= BLOCK_CLOSED {
            Stands::Guarding
        } else {
            Stands::Beside
        }
    }

    /// Whether two parts of two different bodies, each a body and a sheet
    /// of its flesh, would be in each other's way by what each is doing:
    /// neither is an arm held beside its fighter, and they are not two
    /// punching arms, which pass each other as two straight punches thrown
    /// together do.
    fn stand_in_the_way(&self, a: (u8, u8), b: (u8, u8)) -> bool {
        let (stands_a, stands_b) = (self.stands(a.0, a.1), self.stands(b.0, b.1));
        stands_a != Stands::Beside
            && stands_b != Stands::Beside
            && !(stands_a == Stands::Striking && stands_b == Stands::Striking)
            && !(stands_a == Stands::Leg && stands_b == Stands::Leg)
            && !self.strike_passes_guard(a, b)
    }

    /// Whether, of two parts of two different bodies, one is an arm
    /// throwing a punch and the other an arm closed in a block that does not
    /// cover where the punch goes, so they pass: a high block covers the
    /// head, and a punch to the body goes under it; a low block covers the
    /// body, and a punch to the head goes over it. Met regardless, a body
    /// punch thrown under a high block grazed the blocker's low elbows and
    /// tore the skin of its own forearm (29 of 46 body crosses).
    fn strike_passes_guard(&self, a: (u8, u8), b: (u8, u8)) -> bool {
        let mover = |body: u8| {
            self.bodies
                .get(body as usize)
                .and_then(|state| state.mover.as_ref())
        };
        let passes = |striker: (u8, u8), guard: (u8, u8)| {
            self.stands(striker.0, striker.1) == Stands::Striking
                && self.stands(guard.0, guard.1) == Stands::Guarding
                && mover(striker.0)
                    .and_then(|mover| mover.strike)
                    .map(|strike| strike.body)
                    != mover(guard.0).map(|mover| mover.duck.held)
        };
        passes(a, b) || passes(b, a)
    }

    /// Whether two parts of two different bodies, each a body and a sheet
    /// of its flesh, are in each other's way: they would be by what each is
    /// doing (`stand_in_the_way`), and they are not passing each other
    /// already (`note_passing_parts`).
    pub(super) fn parts_meet(&self, a: (u8, u8), b: (u8, u8)) -> bool {
        self.stand_in_the_way(a, b) && !self.passing(a, b)
    }

    /// Whether the parts `a` and `b` of two bodies are passing each other
    /// (`note_passing_parts`).
    fn passing(&self, a: (u8, u8), b: (u8, u8)) -> bool {
        !self.passing_parts.is_empty()
            && self
                .passing_parts
                .contains(&if a <= b { [a, b] } else { [b, a] })
    }

    /// Notes, as a step begins, which parts of two side-view fighters are
    /// passing each other: an arm that lies across a part of the other
    /// fighter while it is not in that part's way (held beside its fighter,
    /// or one of two punching arms) goes on passing it until the two have
    /// come clear of each other, whatever either does meanwhile. Seen from
    /// the side, arms out of each other's way cross the same space on the
    /// screen; an arm that began to punch, or closed into a block, while it
    /// lay across the other fighter's arm was all at once deep inside what
    /// it now met, and was thrown out of it: two fighters ducking toward
    /// each other at the nearest they stand, one's jab set off with its arm
    /// across the other's block, and the block's forearm was pressed with a
    /// thousand newtons within a step, its flesh pulled 10 cm off the bone,
    /// and its skin split.
    ///
    /// Two parts lie across each other once a bone of one comes nearer a
    /// bone of the other than three quarters of the flesh both carry
    /// (`PASSING_DEPTH`), and are clear of each other again once none is
    /// nearer than all of it. Counted as across each other from where their
    /// skins only touch, a jab thrown from the nearest two fighters stand,
    /// its fist a hand's breadth from the block in front of it, passed the
    /// block and landed on the head behind (4 of 46 blocked jabs).
    pub(super) fn note_passing_parts(&mut self) {
        if !self.bodies.iter().any(|state| state.fighter.is_some()) {
            return;
        }
        // Each fighter's bones by the sheet of flesh they lie in.
        let mut parts: Vec<((u8, u8), Vec<usize>)> = Vec::new();
        for (index, bone) in self.bones.iter().enumerate() {
            let fighter = self
                .bodies
                .get(bone.body as usize)
                .is_some_and(|state| state.fighter.is_some());
            if !fighter || bone.splinter || bone.pinned {
                continue;
            }
            let part = (bone.body, bone.sheet);
            match parts.iter_mut().find(|(known, _)| *known == part) {
                Some((_, bones)) => bones.push(index),
                None => parts.push((part, vec![index])),
            }
        }
        parts.sort_by_key(|(part, _)| *part);
        let mut passing = std::mem::take(&mut self.passing_parts);
        for (slot, (a, a_bones)) in parts.iter().enumerate() {
            for (b, b_bones) in &parts[slot + 1..] {
                let arms =
                    fighter::arm_of_sheet(a.1).is_some() || fighter::arm_of_sheet(b.1).is_some();
                if a.0 == b.0 || !arms {
                    continue;
                }
                // How near their bones come, as a share of the flesh both
                // carry.
                let nearest = a_bones
                    .iter()
                    .flat_map(|&first| b_bones.iter().map(move |&second| (first, second)))
                    .map(|(first, second)| {
                        let (p, q) = (self.bones[first], self.bones[second]);
                        closest_segment_points(p.a, p.b, q.a, q.b).distance
                            / (p.flesh + q.flesh).max(EPSILON)
                    })
                    .fold(f64::INFINITY, f64::min);
                let pair = [*a, *b];
                let known = passing.iter().position(|other| *other == pair);
                match known {
                    Some(at) if nearest >= 1.0 => {
                        passing.remove(at);
                    }
                    None if nearest < PASSING_DEPTH && !self.stand_in_the_way(*a, *b) => {
                        passing.push(pair)
                    }
                    _ => {}
                }
            }
        }
        self.passing_parts = passing;
    }

    /// What a fist fighter `body` throws with the arm on `side` leaves
    /// alone as it lands: its own body, the other bodies' arms that are not
    /// closed in a block, and whatever that arm's forearm and hand are
    /// passing already (`note_passing_parts`).
    fn fist_spares(&self, body: usize, side: Side) -> Spared {
        let mut spared = Spared::body(body as u8);
        let fist = (body as u8, fighter::forearm_sheet(side));
        for other in (0..self.bodies.len()).filter(|&other| other != body) {
            for sheet in 0..fighter::SHEETS as u8 {
                if matches!(
                    self.stands(other as u8, sheet),
                    Stands::Beside | Stands::Striking
                ) || self.passing(fist, (other as u8, sheet))
                    || self.strike_passes_guard(fist, (other as u8, sheet))
                {
                    spared = spared.and_sheet(other as u8, sheet);
                }
            }
        }
        spared
    }

    /// What side-view fighter `body` is doing, in a line, for the tools:
    /// where it stands, its punch and where that aims in the world, and how
    /// far into leaning, ducking, and blocking it is.
    #[cfg(test)]
    pub(super) fn mover_line(&self, body: usize) -> String {
        let (Some(frame), Some(mover)) = (
            self.fighter_frame(body),
            self.bodies.get(body).and_then(|state| state.mover.as_ref()),
        ) else {
            return String::from("no fighter");
        };
        let strike = mover.strike.map_or(String::from("no punch"), |strike| {
            let target = frame.world(strike.target);
            format!(
                "{:?} hand's punch {:.3} s old, aimed at ({:.0}, {:.0}), reach {:.2}, landed {:?}, turned {:?}",
                strike.hand,
                strike.age,
                target.x,
                target.y,
                strike.reach(),
                strike.landed,
                strike.turned.map(|turned| turned.0),
            )
        });
        // Where its pose puts its head and its hips.
        let pose = mover.pose();
        let (head, hips) = (
            frame.world(Joints::of(&pose).head()),
            frame.world(pose.hips),
        );
        let step = mover.step.map_or(String::from("none"), |step| {
            format!(
                "{:+.3}{} {:.2} s old, down {:?}",
                step.by,
                if step.catching { " catching" } else { "" },
                step.age,
                step.down,
            )
        });
        // Where its hips really are, and how far past its feet its weight
        // runs (`World::capture_beyond`), in body heights.
        let really = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
            .and_then(|rig| self.bones.get(rig.pelvis))
            .map_or(Vec2::default(), |pelvis| pelvis.b);
        let (beyond, travel) = self.capture_beyond(body, frame.facing, frame.height);
        // How each foot stands: swung by a step, lifted off the floor at
        // both ends, or touching it, and the share of the weight it bears.
        let feet: Vec<String> = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
            .map_or(Vec::new(), |rig| {
                rig.feet
                    .iter()
                    .map(|&foot| {
                        self.foot_holds
                            .iter()
                            .find(|hold| hold.bone == foot)
                            .map_or(String::from("no hold"), |hold| {
                                format!(
                                    "{}{}load {:.2}",
                                    if hold.swinging { "swinging, " } else { "" },
                                    if self.foot_on_floor(foot) {
                                        "on the floor, "
                                    } else {
                                        "off the floor, "
                                    },
                                    hold.load
                                )
                            })
                    })
                    .collect()
            });
        format!(
            "pose puts the head at ({:.0}, {:.0}) and the hips at ({:.0}, {:.0}), the hips really at ({:.0}, {:.0}), {:.2} body heights up, the weight {beyond:+.3} past the feet and going {travel:+.3}; feet {feet:?}; place {:+.3}, step {step}{}, lean {:.2}, duck {:.2}, block {:.2}; {strike}",
            head.x,
            head.y,
            hips.x,
            hips.y,
            really.x,
            really.y,
            frame.own(really).1,
            mover.place,
            match (self.knocked_out(body), &mover.down) {
                (true, _) => String::from(", knocked out"),
                (false, Some(down)) => format!(", {}", down.describe()),
                (false, None) => String::new(),
            },
            mover.lean.amount,
            mover.duck.amount,
            mover.block.amount,
        )
    }

    /// How far side-view fighter `body`'s head is from where its pose puts
    /// it, in metres, for the tools and the tests: a body that follows its
    /// moves keeps its head within a few centimetres of it.
    pub(super) fn head_off_pose(&self, body: usize) -> Option<f64> {
        let frame = self.fighter_frame(body)?;
        let state = self.bodies.get(body)?;
        let (rig, mover) = (state.fighter.as_ref()?, state.mover.as_ref()?);
        let skull = self.bones.get(rig.skull)?;
        // Down, it follows no move until it gets up, and getting up, the
        // pose it is getting up through.
        let pose = match &mover.down {
            Some(down) if !down.standing_up() => down.rising_pose()?,
            _ => mover.pose(),
        };
        let aimed = frame.world(Joints::of(&pose).head());
        // The pose's head is the joint under the skull.
        Some(distance(skull.a, aimed) * self.mm_per_px() * 0.001)
    }

    /// Whether body `body` is a side-view fighter that moves.
    pub fn is_fighter(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .is_some_and(|state| state.fighter.is_some() && state.mover.is_some())
    }

    /// Body `body`'s own frame, if it is a side-view fighter.
    pub(super) fn fighter_frame(&self, body: usize) -> Option<Frame> {
        let state = self.bodies.get(body)?;
        let rig = state.fighter.as_ref()?;
        Some(Frame {
            stand: rig.stand,
            height: rig.height,
            facing: if state.mirrored { -1.0 } else { 1.0 },
        })
    }

    /// Where a body punch at the body nearest body `body` aims: under its
    /// ribs, the solar plexus and the liver, `BODY_TARGET` of the way down
    /// its lower back's bone from the chest.
    pub(super) fn opponents_body(&self, body: usize) -> Option<Vec2> {
        let own = self.midline_of(body)?;
        (0..self.bodies.len())
            .filter(|&other| other != body)
            .filter_map(|other| {
                let rig = self.bodies[other].fighter.as_ref()?;
                self.bones.get(rig.lumbar)?;
                let (low, high) = self.lower_back_ends(rig);
                // The world's y runs down: the chest's end is the higher.
                let (top, bottom) = if low.y < high.y {
                    (low, high)
                } else {
                    (high, low)
                };
                Some(lerp(top, bottom, BODY_TARGET))
            })
            .min_by(|p, q| (p.x - own).abs().total_cmp(&(q.x - own).abs()))
    }

    /// The skull of the body nearest body `body`, by where punches aim at it.
    fn opponents_skull(&self, body: usize) -> Option<&BoneSegment> {
        let own = self.midline_of(body)?;
        let skull = |bone: &BoneSegment| {
            bone.part == BonePart::Skull && bone.body as usize != body && !bone.splinter
        };
        let away = |bone: &BoneSegment| (lerp(bone.a, bone.b, AIM_UP_THE_SKULL).x - own).abs();
        self.bones
            .iter()
            .filter(|bone| skull(bone))
            .min_by(|p, q| away(p).total_cmp(&away(q)))
    }

    /// Where a punch at the head of the body nearest body `body` aims, its
    /// jaw.
    pub(super) fn opponents_head(&self, body: usize) -> Option<Vec2> {
        self.opponents_skull(body)
            .map(|skull| lerp(skull.a, skull.b, AIM_UP_THE_SKULL))
    }

    /// The side-view fighter nearest body `body`, whose head its punches aim
    /// at (`opponents_head`) and whose body its AI sees
    /// (`Materials::ai_sees_body`).
    pub(super) fn opponent_of(&self, body: usize) -> Option<usize> {
        let other = self.opponents_skull(body)?.body as usize;
        self.bodies[other].fighter.is_some().then_some(other)
    }

    /// How far side-view fighter `body` can still step toward the fighter
    /// in front of it, in body heights, before they stand as near as two
    /// fighters do (`NEAREST_STAND`), counting the steps both are in the
    /// middle of as taken; without limit if no fighter stands in front.
    pub(super) fn room_ahead(&self, body: usize) -> f64 {
        let (Some(frame), Some(own)) = (self.fighter_frame(body), self.fighter_stands(body)) else {
            return 0.0;
        };
        (0..self.bodies.len())
            .filter(|&other| other != body)
            .filter_map(|other| self.fighter_stands(other))
            .map(|other| frame.facing * (other - own) / frame.height)
            .filter(|&gap| gap > 0.0)
            .map(|gap| gap - NEAREST_STAND)
            .fold(f64::INFINITY, f64::min)
    }

    /// Where side-view fighter `body` stands across the world, in pixels:
    /// where its steps have carried its hips from where it was built, the
    /// step it is in the middle of counted as taken. A lean, a duck, or a
    /// blow moves its hips about that place without moving the place. For a
    /// game's own rules about where fighters may stand, such as a ring's
    /// edge, and for how far apart two fighters stand.
    pub fn fighter_stands(&self, body: usize) -> Option<f64> {
        let frame = self.fighter_frame(body)?;
        let mover = self.bodies.get(body)?.mover.as_ref()?;
        let ahead = mover.place + mover.step.map_or(0.0, |step| step.by);
        Some(frame.stand.x + frame.facing * ahead * frame.height)
    }

    /// Where each foot side-view fighter `body`'s step is swinging will come
    /// down, across the world: its heel and its ball where the step sets it.
    pub(super) fn step_landing(&self, body: usize) -> Vec<f64> {
        let (Some(frame), Some(mover)) = (
            self.fighter_frame(body),
            self.bodies.get(body).and_then(|state| state.mover.as_ref()),
        ) else {
            return Vec::new();
        };
        let Some(step) = mover.step else {
            return Vec::new();
        };
        let lifted = step.lifted();
        let mut pose = mover.pose();
        let mut ends = Vec::new();
        for side in (0..2).filter(|&side| lifted[side]) {
            pose.feet[side].ball = (mover.feet[side] + step.by, 0.0);
            let joints = Joints::of(&pose);
            ends.push(frame.world(joints.heel[side]).x);
            ends.push(frame.world(joints.ball[side]).x);
        }
        ends
    }

    /// Lets a fallen fighter's joints stay as they lie: each joint's muscles
    /// aim it where it is and only slow it, and the shoulders' seats stop
    /// sliding. Aimed at its stance still, a fighter shoved off its feet
    /// pushed itself back up from sitting on the floor to standing, which
    /// getting up, a movement of its own, should do. A joint the fall forced
    /// past its range they aim at the range's end, as a real joint's
    /// muscles cannot hold it beyond: aimed where it lay, a fighter that sank
    /// onto its folded rear leg had its ankle's muscles hold the foot against
    /// the joint's own limit, the ankle went from 16 to 51 degrees past its
    /// range in 11 frames and tore (random fight 52); aimed at its range's
    /// end, it went no more than 22 past and came back.
    pub(super) fn let_fallen_joints_be(&mut self, rig: &fighter::Rig) {
        for &index in &rig.hinges {
            let Some(turn) = self.joint_turn(index) else {
                continue;
            };
            if let Some(joint) = self.bone_joints.get_mut(index) {
                joint.drive.swing = turn.clamp(
                    joint.min_angle - joint.drive.aim,
                    joint.max_angle - joint.drive.aim,
                );
                joint.drive.swing_speed = 0.0;
                joint.seat_speed = Vec2::default();
            }
        }
    }

    /// Pushes side-view fighter `body`'s trunk, its spine, head, and ribs
    /// with the flesh held to them, across by `newton_seconds` (positive to
    /// the window's right) over the coming step `dt` long: as much farther as
    /// it then travels, since a step begins moving each thing as far as the
    /// last moved it (`split_step_into_substeps`).
    fn shove_trunk(&mut self, body: usize, rig: &fighter::Rig, newton_seconds: f64, dt: f64) {
        let mut spine = vec![rig.pelvis, rig.cervical, rig.skull];
        spine.extend(rig.back_bones());
        let trunk: Vec<usize> = (0..self.bones.len())
            .filter(|&bone| {
                spine.contains(&bone)
                    || (self.bones[bone].body as usize == body
                        && self.bones[bone].part == BonePart::Rib)
            })
            .collect();
        let points: Vec<usize> = (0..self.points.len())
            .filter(|&point| {
                let held = &self.point_holds[point];
                self.points[point].body as usize == body
                    && !self.points[point].pinned
                    && !self.points[point].is_ghost()
                    && trunk.contains(&held.posture.bones[0])
            })
            .collect();
        let kilograms = (trunk.iter().map(|&bone| self.bones[bone].mass).sum::<f64>()
            + points
                .iter()
                .map(|&point| self.points[point].mass)
                .sum::<f64>())
            * KG_PER_MASS;
        if kilograms <= 0.0 {
            return;
        }
        // Metres a second gained, as pixels moved over the step.
        let shift = newton_seconds / kilograms * 1000.0 / self.mm_per_px() * dt;
        for bone in trunk {
            self.bones[bone].a.x += shift;
            self.bones[bone].b.x += shift;
        }
        for point in points {
            self.points[point].position.x += shift;
        }
    }

    /// Knocks side-view fighter `body` out for `limp_for` seconds without a
    /// blow, shoved back by `newton_seconds` as it goes (forward below 0), so
    /// that it lies on its back or its front, for the tests of getting up
    /// (`ai_fighters/tests/rises.rs`).
    #[cfg(test)]
    pub(crate) fn drop_fighter(&mut self, body: usize, limp_for: f64, newton_seconds: f64) {
        if let Some(mover) = self
            .bodies
            .get_mut(body)
            .and_then(|state| state.mover.as_mut())
        {
            mover.go_down(Down::knocked_out(limp_for));
            mover.driven = None;
            mover.shoved = Some((newton_seconds, 0.0));
            self.bodies[body].head.knocked_out = true;
        }
    }

    /// Whether side-view fighter `body` is down: fallen, its weight run past
    /// where any step could catch it, or knocked out ([`World::knocked_out`]),
    /// from the moment it goes down until it stands on its feet again
    /// (`Mover::down`, `rise.rs`). A fighter down makes no moves and the
    /// other throws no punch at it, for a game's own rules about a knockdown
    /// and its count.
    pub fn fighter_fallen(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .is_some_and(|mover| mover.down.is_some())
    }

    /// Whether side-view fighter `body` would take a step if told to: it is
    /// not in the middle of one.
    fn free_to_step(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .is_some_and(|mover| mover.step.is_none())
    }

    /// Tells each fighter the move it makes this step, `moves` as a list of
    /// bodies and their moves, all as one: fighters stepping toward each
    /// other on the same step share the room left between them, so that
    /// neither is told first and takes it all.
    pub(super) fn command_all(&mut self, moves: &[(usize, Move)]) {
        let stepping_in = moves
            .iter()
            .filter(|&&(body, made)| made == Move::StepIn && self.free_to_step(body))
            .count()
            .max(1) as f64;
        let rooms: Vec<f64> = moves
            .iter()
            .map(|&(body, _)| self.room_ahead(body) / stepping_in)
            .collect();
        for (&(body, made), room) in moves.iter().zip(rooms) {
            self.command_with_room(body, made, room);
        }
    }

    /// Tells body `body`, a side-view fighter, to make a move: it throws a
    /// punch unless one is still on its way, the arm hangs limp, or the
    /// other fighter is down, takes a
    /// step unless it is in the middle of one, toward the other fighter only
    /// as far as there is room (`NEAREST_STAND`), and leans back, ducks, or
    /// blocks for as long as told to. Other bodies take no notice.
    pub fn command(&mut self, body: usize, made: Move) {
        let room = self.room_ahead(body);
        self.command_with_room(body, made, room);
    }

    /// [`World::command`], with `room` body heights for a step toward the
    /// other fighter.
    fn command_with_room(&mut self, body: usize, made: Move, room: f64) {
        // A fighter the movement AI moves takes its moves through the AI.
        if self.command_ai(body, made) {
            return;
        }
        let Some(frame) = self.fighter_frame(body) else {
            return;
        };
        let head = self.opponents_head(body).map(|head| frame.own(head));
        let belly = self.opponents_body(body).map(|belly| frame.own(belly));
        let limp = |world: &World, side: Side| {
            world.limp(
                body,
                match side {
                    Side::Lead => Limb::LeftArm,
                    Side::Rear => Limb::RightArm,
                },
            )
        };
        let throws = |world: &World, side: Side| {
            !limp(world, side)
                && world.bodies[body]
                    .mover
                    .as_ref()
                    .is_some_and(|mover| mover.strike.is_none())
        };
        // No punch at a fighter who is down, as boxing's rules have had it
        // since the Marquess of Queensberry's (1867): a man down may not be
        // struck. A punch already on its way goes on.
        let others: Vec<usize> = (0..self.bodies.len())
            .filter(|&other| other != body && self.bodies[other].fighter.is_some())
            .collect();
        let others_down =
            !others.is_empty() && others.iter().all(|&other| self.fighter_fallen(other));
        let lead_free = throws(self, Side::Lead) && !others_down;
        let rear_free = throws(self, Side::Rear) && !others_down;
        // How fast each arm punches for the strength it has left: the lead
        // arm's, then the rear's (`Strike::pace`).
        let paces = self
            .fighter_stamina(body)
            .map_or([1.0; 2], |stamina| stamina.arms.map(f64::sqrt));
        let Some(mover) = self.bodies[body]
            .mover
            .as_mut()
            .filter(|mover| mover.down.is_none())
        else {
            return;
        };
        mover.take_move(made, [head, belly], room, [lead_free, rear_free], paces);
    }

    /// How fast a duck may set side-view fighter `body`'s hips falling, at
    /// the most, as a share of how fast things fall a second (`DUCK_FALL`):
    /// what `drive_movers` eases a duck by.
    pub(super) fn duck_most(&self, body: usize) -> f64 {
        let Some(frame) = self.fighter_frame(body) else {
            return f64::INFINITY;
        };
        let metres = frame.height * self.mm_per_px() * 0.001;
        DUCK_FALL * self.materials.gravity / (DUCK_DROP * metres)
    }

    /// Moves every side-view fighter on by a step `dt` long: its moves go
    /// on, the pose they ask for is worked out, and its joints, hips, and
    /// feet are aimed there.
    pub(super) fn drive_movers(&mut self, dt: f64) {
        // Where the front of each fighter's guard would stand across the
        // window, as all of them stood when the step began, so that two
        // fighters crowding each other sit back alike.
        let fronts: Vec<Option<f64>> = (0..self.bodies.len())
            .map(|body| {
                let frame = self.fighter_frame(body)?;
                let mover = self.bodies[body]
                    .mover
                    .as_ref()
                    .filter(|mover| mover.down.is_none())?;
                Some(frame.stand.x + frame.facing * mover.guard_front() * frame.height)
            })
            .collect();
        // How far each fighter could step toward the other, as all stood.
        let rooms: Vec<f64> = (0..self.bodies.len())
            .map(|body| self.room_ahead(body))
            .collect();
        for body in 0..self.bodies.len() {
            let (Some(frame), Some(rig)) =
                (self.fighter_frame(body), self.bodies[body].fighter.clone())
            else {
                continue;
            };
            let Some(mut mover) = self.bodies[body].mover.take() else {
                continue;
            };
            // Each of two fighters whose guards would reach past each other
            // sits back by half of how far.
            if let Some(front) = fronts[body] {
                mover.crowded = fronts
                    .iter()
                    .enumerate()
                    .filter(|&(other, _)| other != body)
                    .filter_map(|(_, other)| *other)
                    .map(|other| frame.facing * (front - other) / frame.height * 0.5)
                    .fold(0.0, f64::max);
            }
            mover.clock += dt;
            mover.lean.ease(2.4, dt);
            // A duck drops the hips no faster than legs giving way let the
            // body fall (`DUCK_FALL`).
            mover.duck.ease_at_most(2.4, self.duck_most(body), dt);
            mover.block.ease(BLOCK_HERTZ, dt);
            mover.crouch.ease(CROUCH_HERTZ, dt);
            // A shove from outside pushes the trunk, a share each step.
            if let Some((newton_seconds, age)) = mover.shoved {
                let share = newton_seconds * dt.min(SHOVE_SECONDS - age).max(0.0) / SHOVE_SECONDS;
                self.shove_trunk(body, &rig, -frame.facing * share, dt);
                mover.shoved =
                    Some((newton_seconds, age + dt)).filter(|_| age + dt < SHOVE_SECONDS);
            }
            // A foot swings while its part of a step lasts, and is set down
            // as it ends: the first as it strikes the floor on its way down,
            // or as its time runs out.
            let mut swinging = [false; 2];
            let mut loads = [1.0; 2];
            if let Some(step) = &mut mover.step {
                step.age += dt;
                for order in 0..2 {
                    let side = step.side(order);
                    // Near where the step sets it down: within a few
                    // centimetres of the end of its way.
                    let near = self
                        .foot_holds
                        .iter()
                        .find(|hold| hold.bone == rig.feet[side])
                        .zip(self.bones.get(rig.feet[side]))
                        .is_some_and(|(hold, foot)| {
                            let middle = lerp(foot.a, foot.b, 0.5);
                            let off = subtract(middle, hold.swing_to);
                            hypot(off.x, off.y) < LANDING_NEAR * frame.height
                        });
                    if !step.lands(order, self.foot_on_floor(rig.feet[side]), near) {
                        continue;
                    }
                    step.down[order] = Some(step.age);
                    if order == 0 {
                        if let Some(foot) = self.bones.get(rig.feet[side]) {
                            step.went(frame.own(foot.b).0 - mover.feet[side]);
                        }
                    }
                }
                swinging = step.lifted();
                loads = step.loads();
                if step.done() {
                    let by = step.by;
                    mover.place += by;
                    for foot in &mut mover.feet {
                        *foot += by;
                    }
                    mover.step = None;
                    swinging = [false; 2];
                    loads = [1.0; 2];
                }
            }
            // Its hips down near the floor, a fighter has fallen, whether or
            // not a step was still trying to catch it: sat down by a shove
            // in the middle of its step, a fighter not counted as fallen
            // was pushed back up to standing by its legs.
            let hips_up = self
                .bones
                .get(rig.pelvis)
                .map_or(f64::INFINITY, |pelvis| frame.own(pelvis.b).1);
            if mover.down.is_none() && hips_up < FALLEN_HIPS {
                mover.go_down(Down::fell());
            }
            // Its weight run past its feet, a fighter steps to catch itself,
            // toward where its weight is going and past it, no farther than
            // a step goes (Hof, Gazendam and Sinke 2005; Pratt, Carff,
            // Drakunov and Goswami 2006); past that, no step can catch it, and
            // it falls (and gets up again, `rise.rs`). Toward the other
            // fighter, it steps no nearer than two fighters stand.
            if mover.step.is_none() && mover.down.is_none() && mover.driven.is_none() {
                let (beyond, travel) = self.capture_beyond(body, frame.facing, frame.height);
                if beyond != 0.0 {
                    // The whole stance moves under where the body comes to
                    // rest. Moved only far enough to put the capture point
                    // inside the feet, a step catching a shove of 100 N s went
                    // 11 cm while the hips ran on 28.
                    let needed = travel + travel.signum() * CATCH_PAST;
                    if needed.abs() > FARTHEST_STEP {
                        mover.go_down(Down::fell());
                    } else {
                        let by = if needed > 0.0 {
                            needed.min(rooms[body].max(0.0))
                        } else {
                            needed
                        };
                        if by.abs() >= SHORTEST_STEP {
                            let hips_from = self
                                .bones
                                .get(rig.pelvis)
                                .map_or(0.0, |pelvis| frame.own(pelvis.b).0 - mover.pose().hips.0);
                            mover.step = Some(Step::catching(by, hips_from));
                        }
                    }
                }
            }
            if let Some(strike) = &mut mover.strike {
                strike.age += dt;
                let arm = match strike.hand {
                    Side::Lead => Limb::LeftArm,
                    Side::Rear => Limb::RightArm,
                };
                if strike.done() || self.limp(body, arm) {
                    mover.strike = None;
                }
            }
            if mover.strike.is_some_and(|strike| strike.followed_through()) {
                let reached = self.strike_reached(&rig, &frame, &mover);
                if let Some(strike) = &mut mover.strike {
                    strike.turn_back(reached);
                }
            }

            // A swinging foot goes where the step puts it over the floor,
            // reached from where the hips really are, as Coros, Beaudoin and
            // van de Panne (2010) aim a swinging foot along a path over the
            // ground and work out its hip and knee from there. Reached from
            // where the move puts the hips, it went wherever they went: as
            // the hips lagged behind a step in, the lead foot came down 8 cm
            // short of where the step meant it to land.
            let mut planned = mover
                .driven
                .map_or_else(|| mover.pose(), |driven| driven.pose);
            // A swinging foot stays up until it has got as far along its way
            // as its time says: lowered by the clock while it lagged 2.5 cm
            // behind, a short step's lead foot came down short, and the
            // floor held it there.
            if let Some(step) = mover.step {
                for order in 0..2 {
                    let side = step.side(order);
                    let (Some(foot), true) = (self.bones.get(rig.feet[side]), swinging[side])
                    else {
                        continue;
                    };
                    let along = if step.by.abs() > EPSILON {
                        ((frame.own(foot.b).0 - mover.feet[side]) / step.by).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let swung = step.swung(order).min(along);
                    planned.feet[side].ball.1 = STEP_LIFT * libm::sin(PI * swung);
                }
            }
            // A foot handing its weight over or taking it back is reached
            // from where the hips really are as far as it has no weight to
            // bear: switched at once as it came down, the leg's aims jumped,
            // the ankle turned half a radian in a step, and it kicked the foot,
            // gripping by almost nothing yet, 7 cm on along the floor.
            let mut pose = planned;
            if let Some(pelvis) = self.bones.get(rig.pelvis).filter(|_| mover.step.is_some()) {
                let hips = frame.own(pelvis.b);
                for side in 0..2 {
                    let free = if swinging[side] {
                        1.0
                    } else {
                        1.0 - loads[side]
                    };
                    pose.feet[side].ball.0 += (pose.hips.0 - hips.0) * free;
                    pose.feet[side].ball.1 += (pose.hips.1 - hips.1) * free;
                }
            }
            let joints = Joints::of(&pose);
            // Down and getting up by its AI (`Materials::ai_gets_up`): down
            // for the fight's rules until it stands, its AI's aims moving it
            // as they do standing, with no hold on its hips; limp only while
            // knocked out, and its joints let be until its AI first acts.
            let by_ai = self.materials.ai_gets_up && self.bodies[body].ai.is_some();
            if let Some(down) = mover.down.as_mut().filter(|_| by_ai) {
                down.ai_wakes(dt);
                let limp = down.limp_now();
                if !limp {
                    // Come to, if it was knocked out: its muscles are its own
                    // again (`World::knocked_out`).
                    self.bodies[body].head.knocked_out = false;
                }
                if limp || mover.driven.is_none() {
                    self.let_fallen_joints_be(&rig);
                    self.bodies[body].mover = Some(mover);
                    continue;
                }
                let (low, high) = self.chest_ends(&rig);
                let chest = super::follow::lean_up(frame.own(low), frame.own(high));
                let clear = self
                    .fighter_low_point(body)
                    .map_or(0.0, |low| (self.floor_y - low) / frame.height);
                if down.ai_up(mover.stance.hips.1 - hips_up, chest.abs(), clear, dt) {
                    mover.down = None;
                }
            } else if mover.down.as_ref().is_some_and(|down| !down.standing_up()) {
                // Down: it lies, comes to, or gets up (`rise.rs`).
                self.drive_down(body, &rig, &frame, &mut mover, dt);
                self.bodies[body].mover = Some(mover);
                continue;
            }
            // Standing up out of a crouch, it is down until it stands in
            // its stance, and down again should it sink to the floor.
            if let Some(down) = mover.down.as_mut().filter(|_| !by_ai) {
                down.age_by(dt);
                if hips_up < FALLEN_HIPS * 0.7 {
                    mover.go_down(Down::fell());
                    mover.crouch = Held::default();
                    self.bodies[body].mover = Some(mover);
                    continue;
                }
                if mover.crouch.amount < STOOD_UP && hips_up > mover.stance.hips.1 - 0.06 {
                    mover.down = None;
                }
            }
            self.aim_joints(body, &rig, &frame, &mut mover, &joints, None, dt);
            self.carry_hips(&rig, &frame, &mut mover, &joints, dt);
            if mover.driven.is_some() && self.materials.feet_stand_where_put {
                self.stand_feet_where_put(&rig);
            } else {
                self.place_feet(&rig, &frame, &Joints::of(&planned), swinging, loads, dt);
            }
            self.bodies[body].mover = Some(mover);
        }
    }

    /// How far along its way out the punching fist of the fighter `mover`
    /// moves really is, from 0 where it stood in its guard to 1 where the
    /// punch ends; 1 for a fighter throwing none.
    fn strike_reached(&self, rig: &fighter::Rig, frame: &Frame, mover: &Mover) -> f64 {
        let (Some(strike), (_, Some((from, to)))) = (&mover.strike, mover.pose_and_strike_line())
        else {
            return 1.0;
        };
        let Some(hand) = self.bones.get(rig.hands[strike.hand.index()]) else {
            return 1.0;
        };
        let at = frame.own(hand.b);
        let line = (to.0 - from.0, to.1 - from.1);
        let length_sq = (line.0 * line.0 + line.1 * line.1).max(1.0e-12);
        ((at.0 - from.0) * line.0 + (at.1 - from.1) * line.1) / length_sq
    }

    /// Aims each of the fighter's joints where `joints` has it turned, and
    /// slides its shoulders across its chest; with `from`, each joint's turn
    /// as a move began and how far from it toward `joints` the joint has
    /// come (`rise.rs`), so that a body getting up is asked first for where
    /// its joints already are. A fighter whose muscles keep within its
    /// joints' ranges (`Rig::aims_within_ranges`) has each joint aimed within
    /// its range (`into_range`) wherever `joints` puts it.
    pub(super) fn aim_joints(
        &mut self,
        body: usize,
        rig: &fighter::Rig,
        frame: &Frame,
        mover: &mut Mover,
        joints: &Joints,
        from: Option<(&[f64; 16], f64)>,
        dt: f64,
    ) {
        let asked = joints.directions();
        let built = Joints::of(&mover.stance);
        let stood = built.directions();
        let within = rig.aims_within_ranges();
        let mut turns = [0.0; 16];
        for (place, &hinge) in Hinge::ALL.iter().enumerate() {
            // The window's angles run the other way from the figure's for
            // a fighter facing right, and the same way for its mirror image.
            let mut turn = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
            // A fighter whose muscles keep within its joints' ranges is asked
            // for the turn within the range, or for the range's nearer end
            // (`into_range`), before it is blended from where the joint was.
            let range = within
                .then(|| self.bone_joints.get(rig.hinges[place]))
                .flatten()
                .map(|joint| turn_range(joint, frame.facing));
            if let Some(range) = range {
                turn = into_range(turn, range);
            }
            // Both within the joint's range, which for a shoulder spans more
            // than half a turn: taken the shorter way round, an arm lying
            // over a knocked-out fighter's head swung on up past it, away
            // from the floor its hand was reaching for.
            if let Some((started, come)) = from {
                turn = started[place] + (turn - started[place]) * come;
            }
            if let Some(driven) = &mover.driven {
                turn += driven.turns[place];
            }
            if let Some((low, high)) = range {
                turn = turn.clamp(low, high);
            }
            // While the AI moves the fighter, its muscles follow what it asks
            // a moment late (`Materials::muscle_lag`): each step the aim moves
            // that share of the way from where it was toward the turn asked,
            // the way round inside the range, and the muscles' damping holds
            // the joint to the aim's speed as it moves so.
            let lag = self.materials.muscle_lag;
            if let (true, Some(last)) = (lag > 0.0 && mover.driven.is_some(), mover.last_turns) {
                let toward = if range.is_some() {
                    turn - last[place]
                } else {
                    wrap_angle(turn - last[place])
                };
                turn = last[place] + toward * (1.0 - libm::exp(-dt / lag));
            }
            turns[place] = turn;
            let was = mover.last_turns.map_or(turn, |last| last[place]);
            let limb = match hinge {
                Hinge::Shoulder(side) | Hinge::Elbow(side) | Hinge::Wrist(side) => match side {
                    Side::Lead => Limb::LeftArm,
                    Side::Rear => Limb::RightArm,
                },
                Hinge::Hip(side) | Hinge::Knee(side) | Hinge::Ankle(side) => match side {
                    Side::Lead => Limb::LeftLeg,
                    Side::Rear => Limb::RightLeg,
                },
                _ => Limb::None,
            };
            if self.limp(body, limb) {
                continue;
            }
            // Within the range, the aim moved by all it moved, the way round
            // inside the range: taken within a half turn, a shoulder's aim
            // swung 211 degrees from one end of its range toward the other
            // read as swinging 149 the other way, out past the end the arm
            // stood near, and the muscles' damping, which holds the joint to
            // its aim's speed, threw the arm that way.
            let moved = if range.is_some() {
                turn - was
            } else {
                wrap_angle(turn - was)
            };
            if let Some(joint) = self.bone_joints.get_mut(rig.hinges[place]) {
                joint.drive.swing = -frame.facing * turn;
                joint.drive.swing_speed = -frame.facing * moved / dt.max(EPSILON);
            }
        }
        mover.last_turns = Some(turns);
        // The toes of a foot that bends at them hang straight on their
        // spring, turned only as far as a pose set from outside says
        // (`Driven::toes`, `toes.rs`).
        if let Some(toes) = rig.toes {
            let asked = mover.driven.map_or([0.0; 2], |driven| driven.toes);
            let was = mover.last_toes.unwrap_or(asked);
            for side in Side::BOTH {
                let s = side.index();
                let limb = match side {
                    Side::Lead => Limb::LeftLeg,
                    Side::Rear => Limb::RightLeg,
                };
                if self.limp(body, limb) {
                    continue;
                }
                if let Some(joint) = self.bone_joints.get_mut(toes.joints[s]) {
                    joint.drive.swing = -frame.facing * asked[s];
                    joint.drive.swing_speed = -frame.facing * (asked[s] - was[s]) / dt.max(EPSILON);
                }
            }
            mover.last_toes = Some(asked);
        }
        // A shoulder slides across the chest from where it was built.
        let stance = mover.stance;
        let trunk = mover.driven.and_then(|driven| driven.trunk);
        // Turned apart from the pose (`Driven::trunk`), a seat slides no
        // faster than a trunk turns, as far in a step as `TRUNK_SHOULDER_SPEED`
        // or `TRUNK_HIP_SPEED` take it, and its speed changes no faster than
        // `TRUNK_SHOULDER_PICKUP` or `TRUNK_HIP_PICKUP` change it from the
        // step before (`was`, pixels a second): a trunk turns as its muscles
        // turn it and its arms' weight with it. A pose's own slides go where
        // it puts them.
        let px_per_m = 1000.0 / self.mm_per_px();
        let at_most = |(speed, pickup): (f64, f64), step: Vec2, was: Vec2| {
            if trunk.is_none() {
                return step;
            }
            let most = speed * px_per_m * dt;
            let far = distance(step, Vec2::default());
            let step = if far > most {
                scale(step, most / far)
            } else {
                step
            };
            // The step's speed against the last, its change held to what
            // the trunk can pick up in a step.
            let wanted = scale(step, 1.0 / dt.max(EPSILON));
            let change = subtract(wanted, was);
            let most_change = pickup * px_per_m * dt;
            let changed = distance(change, Vec2::default());
            if changed > most_change {
                scale(add(was, scale(change, most_change / changed)), dt)
            } else {
                step
            }
        };
        for side in Side::BOTH {
            let s = side.index();
            let slid = trunk.map_or_else(
                || {
                    (joints.shoulder[s].0 - joints.square_shoulder().0) * joints.chest_forward().0
                        + (joints.shoulder[s].1 - joints.square_shoulder().1)
                            * joints.chest_forward().1
                },
                |trunk| trunk.shoulders[s],
            );
            let by = (slid - stance.shoulders[s]) * frame.height;
            if let Some(joint) = self.bone_joints.get_mut(rig.hinge(Hinge::Shoulder(side))) {
                // It slides there over the step, substep by substep.
                let seat = add(rig.shoulder_seats[s], scale(rig.shoulder_slide, by));
                let step = at_most(
                    (TRUNK_SHOULDER_SPEED, TRUNK_SHOULDER_PICKUP),
                    subtract(seat, joint.seat),
                    joint.seat_speed,
                );
                joint.seat_speed = scale(step, 1.0 / dt.max(EPSILON));
            }
        }
        // A hip slides along the pelvis from where it was built, as the
        // pelvis turns, for a fighter whose hips turn.
        if let Some(slide) = rig.hip_slide {
            let turned = joints.leans[0];
            let forward = (libm::cos(turned), -libm::sin(turned));
            for side in Side::BOTH {
                let s = side.index();
                let from_middle = (
                    joints.hip[s].0 - joints.hips.0,
                    joints.hip[s].1 - joints.hips.1,
                );
                let side_way = if s == 0 { 1.0 } else { -1.0 };
                let slid = trunk.map_or(
                    from_middle.0 * forward.0 + from_middle.1 * forward.1,
                    |trunk| side_way * trunk.hip_turn,
                );
                let built = if s == 0 {
                    stance.hip_turn
                } else {
                    -stance.hip_turn
                };
                let by = (slid - built) * frame.height;
                if let Some(joint) = self.bone_joints.get_mut(rig.hinge(Hinge::Hip(side))) {
                    let seat = add(rig.hip_seats[s], scale(slide, by));
                    let step = at_most(
                        (TRUNK_HIP_SPEED, TRUNK_HIP_PICKUP),
                        subtract(seat, joint.seat),
                        joint.seat_speed,
                    );
                    joint.seat_speed = scale(step, 1.0 / dt.max(EPSILON));
                }
            }
        }
    }

    /// Has the hold on the fighter's hips carry each end of its pelvis to
    /// where `joints` puts it.
    pub(super) fn carry_hips(
        &mut self,
        rig: &fighter::Rig,
        frame: &Frame,
        mover: &mut Mover,
        joints: &Joints,
        dt: f64,
    ) {
        let ends = self.pelvis_ends(frame, joints);
        let ankles = joints.ankle.map(|ankle| frame.world(ankle));
        let was = mover.last_hips.unwrap_or(ends);
        for hold in &mut self.hip_holds {
            if hold.bone != rig.pelvis {
                continue;
            }
            let end = usize::from(hold.end_b);
            if let Some(carry) = &mut hold.carry {
                carry.offset = subtract(ends[end], hold.home);
                carry.speed = scale(subtract(ends[end], was[end]), 1.0 / dt.max(EPSILON));
                carry.from_ankles = ankles.map(|ankle| subtract(ends[end], ankle));
            }
        }
        mover.last_hips = Some(ends);
    }

    /// Where `joints` puts each end of a fighter's pelvis standing in
    /// `frame`, its `a` end first: the pelvis's bone runs from a joint's rest
    /// gap short of the foot of the spine down to the hips (`fighter.rs`).
    fn pelvis_ends(&self, frame: &Frame, joints: &Joints) -> [Vec2; 2] {
        let gap = self.materials.point_spacing * 0.70;
        let (hips, sacrum) = (frame.world(joints.hips), frame.world(joints.sacrum));
        let up = normalized(subtract(sacrum, hips), Vec2 { x: 0.0, y: -1.0 });
        [subtract(sacrum, scale(up, gap)), hips]
    }

    /// Stands each of the fighter's feet where `joints` puts it, bearing
    /// `loads` of its share: a foot a step is swinging is carried along its
    /// way by its leg alone (`World::carry_swinging_foot`), and one on the
    /// floor stands with its ball where it stood and its heel as high as the
    /// pose lifts it.
    pub(super) fn place_feet(
        &mut self,
        rig: &fighter::Rig,
        frame: &Frame,
        joints: &Joints,
        swinging: [bool; 2],
        loads: [f64; 2],
        dt: f64,
    ) {
        for side in 0..2 {
            let (heel, ball) = (
                frame.world(joints.heel[side]),
                frame.world(joints.ball[side]),
            );
            for hold in &mut self.foot_holds {
                if hold.bone != rig.feet[side] {
                    continue;
                }
                hold.load = loads[side];
                if swinging[side] {
                    let to = lerp(heel, ball, 0.5);
                    hold.swing_speed = if hold.swinging {
                        scale(subtract(to, hold.swing_to), 1.0 / dt.max(EPSILON))
                    } else {
                        Vec2::default()
                    };
                    hold.swing_to = to;
                    hold.swinging = true;
                    continue;
                }
                hold.swing_impulse = Vec2::default();
                if hold.swinging {
                    // Set down where it came down, its heel as high as the
                    // pose lifts it: held toward where the step meant it to
                    // land instead, a foot that came down a little off it
                    // was dragged over the floor.
                    hold.swinging = false;
                    let foot = self.bones[hold.bone];
                    hold.planted = [
                        Vec2 {
                            x: foot.a.x,
                            y: heel.y,
                        },
                        Vec2 {
                            x: foot.b.x,
                            y: ball.y,
                        },
                    ];
                    hold.lifted = [false; 2];
                    continue;
                }
                if hold.toes.is_some() {
                    // The ball of a foot that bends at its toes rests as
                    // high as it was planted, the toes flat before it, and
                    // its heel rises about it as the pose pitches the foot,
                    // over the foot's own length to its ball (`toes.rs`).
                    let foot = self.bones[hold.bone];
                    let length = distance(foot.a, hold.ball(foot.a, foot.b));
                    let posed = distance(heel, ball).max(EPSILON);
                    hold.planted[0] =
                        add(hold.planted[1], scale(subtract(heel, ball), length / posed));
                    continue;
                }
                // The ball stays where the floor holds it; the heel rises
                // and falls about it as the pose pitches the foot.
                hold.planted[1].y = ball.y;
                hold.planted[0] = add(hold.planted[1], subtract(heel, ball));
            }
        }
    }

    /// Has each end of the feet of a fighter moved from outside stand where
    /// it came down (`Materials::feet_stand_where_put`): only the height at
    /// which the floor bears it is kept, its sole's, and where it stands
    /// along the floor is the floor's hold's alone to change, as it lifts or
    /// slips (`World::solve_foot_holds`).
    fn stand_feet_where_put(&mut self, rig: &fighter::Rig) {
        for hold in &mut self.foot_holds {
            if !rig.feet.contains(&hold.bone) {
                continue;
            }
            let sole = self.floor_y - self.bones[hold.bone].sole;
            hold.load = 1.0;
            hold.swinging = false;
            hold.swing_impulse = Vec2::default();
            hold.planted[0].y = sole - hold.heel_rest;
            // The ball of a foot that bends at its toes rests as high as it
            // was planted (`toes.rs`).
            if hold.toes.is_none() {
                hold.planted[1].y = sole;
            }
        }
    }

    /// Whether body `body`'s arm `limb` is throwing a fighter's punch still
    /// on its way out.
    pub(super) fn striking_out(&self, body: usize, limb: Limb) -> bool {
        let Some(side) = side_of(limb) else {
            return false;
        };
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike.as_ref())
            .is_some_and(|strike| strike.hand == side && strike.going_out())
    }

    /// Whether body `body`'s arm `limb` is throwing a fighter's punch whose
    /// fist is still on its way and has landed on nothing yet: until it
    /// lands, the fist meets the other body only with its knuckles
    /// (`land_strikes`), unless it goes too slowly to land
    /// (`Materials::slow_fists_press`); once it has, it is a limb in the
    /// other's way like any other (`clash.rs`), so it cannot sink into what
    /// it hit. Left to its knuckles alone while it followed through, a fist
    /// drove on into the head it had struck and dragged the skin of the face
    /// until it split.
    pub(super) fn fist_in_flight(&self, body: usize, limb: Limb) -> bool {
        let Some(side) = side_of(limb) else {
            return false;
        };
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike.as_ref())
            .is_some_and(|strike| {
                strike.hand == side && strike.going_out() && strike.landed.is_none()
            })
    }

    /// Where the front of a fist's knuckles, ahead of the end of its hand's
    /// bone `hand`, stood as the step or substep began and stands now, and
    /// the way the hand points now; `facing`, for a hand of no length.
    fn knuckles_swept(&self, hand: &BoneSegment, facing: Vec2) -> (Vec2, Vec2, Vec2) {
        let ahead = FIST_FRONT * self.body_height - tool_geometry(ToolMode::Fist).contact_radius;
        let heading = normalized(subtract(hand.b, hand.a), facing);
        let heading_then = normalized(subtract(hand.previous_b, hand.previous_a), heading);
        (
            add(hand.previous_b, scale(heading_then, ahead)),
            add(hand.b, scale(heading, ahead)),
            heading,
        )
    }

    /// How fast, in metres a second, what went `sweep` in `h` seconds went.
    fn swept_speed(&self, sweep: Vec2, h: f64) -> f64 {
        hypot(sweep.x, sweep.y) / h.max(EPSILON) * self.mm_per_px() * 0.001
    }

    /// Whether the fist on `hand` goes too slowly, over the substep `h` long,
    /// to land on what it meets (`LANDING_SPEED`).
    pub(super) fn too_slow_to_land(&self, hand: &BoneSegment, h: f64) -> bool {
        let (from, to, _) = self.knuckles_swept(hand, Vec2 { x: 1.0, y: 0.0 });
        self.swept_speed(subtract(to, from), h) <= LANDING_SPEED
    }

    /// Gives `pieces` the momentum `push` at `at` as one rigid piece, over a
    /// substep `h` long: they move and turn together about their middle.
    pub(super) fn push_together(&mut self, pieces: &[BonePiece], at: Vec2, push: Vec2, h: f64) {
        let Some((mass, middle, inertia)) = Self::pieces_together(pieces) else {
            return;
        };
        let shift = scale(push, h / mass);
        let turn = cross(subtract(at, middle), push) * h / inertia;
        for piece in pieces {
            let swing = scale(perpendicular(subtract(piece.centre, middle)), turn);
            self.move_piece(piece, add(shift, swing), turn);
        }
    }

    /// Whether body `body`'s arm `limb` threw a fighter's punch that has
    /// landed and is not yet over (`Materials::punch_hits_once`).
    pub(super) fn punch_landed(&self, body: usize, limb: Limb) -> bool {
        let Some(side) = side_of(limb) else {
            return false;
        };
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike.as_ref())
            .is_some_and(|strike| strike.hand == side && strike.landed.is_some())
    }

    /// Whether body `body`'s arm `limb` is throwing a fighter's punch, out
    /// or back.
    pub(super) fn striking(&self, body: usize, limb: Limb) -> bool {
        let Some(side) = side_of(limb) else {
            return false;
        };
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike.as_ref())
            .is_some_and(|strike| strike.hand == side)
    }

    /// Body `body`'s punch with `limb`, a fighter's, turns back from where
    /// it got: its fist landed, or its arm was pressed too hard to go on
    /// (`clash.rs`).
    pub(super) fn turn_strike_back(&mut self, body: usize, limb: Limb) {
        let Some(side) = side_of(limb) else {
            return;
        };
        let (Some(frame), Some(rig)) = (
            self.fighter_frame(body),
            self.bodies
                .get(body)
                .and_then(|state| state.fighter.clone()),
        ) else {
            return;
        };
        let Some(reached) = self.bodies[body]
            .mover
            .as_ref()
            .map(|mover| self.strike_reached(&rig, &frame, mover))
        else {
            return;
        };
        if let Some(strike) = self.bodies[body]
            .mover
            .as_mut()
            .and_then(|mover| mover.strike.as_mut())
            .filter(|strike| strike.hand == side)
        {
            strike.turn_back(reached);
        }
    }

    /// The body whose punch to draw on top, if a fighter is throwing one: the
    /// one whose fist landed last, while its punch lasts, over the body it
    /// struck; else the one nearest landing, the youngest. Drawn by the
    /// youngest punch alone, a fist that landed went under the guard arm of
    /// a fighter that had just thrown a punch of its own, and seemed to stop
    /// there while the head it struck was knocked back (2026-12-15, the
    /// puncher drawn under the other fighter on every frame of 15% of the AI
    /// fighters' landings on a head, `print_landings_seen`). Of two fists
    /// landing together, the lead one's: the other, a rear fist, is the
    /// nearest sheet of its own body, and is drawn over the first body as
    /// well (`World::fists_drawn_over`) without coming over its own.
    pub fn striking_body(&self) -> Option<usize> {
        (0..self.bodies.len())
            .filter_map(|body| {
                let strike = self.bodies[body].mover.as_ref()?.strike.as_ref()?;
                let since_landing = strike.landed.map(|at| strike.age - at);
                Some((since_landing, strike.hand == Side::Rear, strike.age, body))
            })
            .min_by(|p, q| match (p.0, q.0) {
                (Some(p_since), Some(q_since)) => p_since.total_cmp(&q_since).then(p.1.cmp(&q.1)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => p.2.total_cmp(&q.2),
            })
            .map(|(_, _, _, body)| body)
    }

    /// The forearms, each a body and its sheet, drawn over everything else:
    /// those of fists that landed, while their punches last, of bodies other
    /// than the one drawn on top ([`World::striking_body`]). Where both
    /// fighters land, each fist is seen on what it struck.
    pub fn fists_drawn_over(&self) -> Vec<(u8, u8)> {
        let on_top = self.striking_body();
        (0..self.bodies.len())
            .filter(|&body| Some(body) != on_top)
            .filter_map(|body| {
                let strike = self.bodies[body].mover.as_ref()?.strike.as_ref()?;
                strike.landed?;
                Some((body as u8, fighter::forearm_sheet(strike.hand)))
            })
            .collect()
    }

    /// Each fighter's fist on its way out lands on any other body in its
    /// way as the bare fist does (`World::land_fist`), as a front-view
    /// body's punch does (`World::land_punches`): what it gives that body
    /// its arm loses, the force it lands with presses its own hand, and it
    /// turns back. Every fist's sweep is worked out before any lands, so
    /// that no fist lands first. Over a step `dt` long (`push_scale` 1), or
    /// over a substep with `push_scale` its share of the step
    /// (`Materials::fist_lands_solved`, `ToolStrike::push_scale`).
    pub(super) fn land_strikes(&mut self, dt: f64, push_scale: f64) {
        if self.bodies.len() < 2 {
            return;
        }
        let sweeps: Vec<(usize, Side, usize, Vec2, Vec2, Vec2)> = (0..self.bodies.len())
            .filter_map(|body| {
                let state = &self.bodies[body];
                let (rig, mover) = (state.fighter.as_ref()?, state.mover.as_ref()?);
                // Its knuckles land once: after that the fist is a limb
                // pressed against what it hit (`fist_in_flight`). Landing
                // again on every step it followed through, the knuckles
                // dragged the skin of the face until it split (15 of 42
                // crosses).
                let strike = mover
                    .strike
                    .as_ref()
                    .filter(|strike| strike.going_out() && strike.landed.is_none())?;
                let index = rig.hands[strike.hand.index()];
                let hand = self.bones.get(index).filter(|hand| !hand.splinter)?;
                let facing = Vec2 {
                    x: if state.mirrored { -1.0 } else { 1.0 },
                    y: 0.0,
                };
                let (from, to, heading) = self.knuckles_swept(hand, facing);
                // A fist pushed backward lands on nothing (`fist_sweep`), nor
                // does one going too slowly, which presses as any limb does
                // (`Materials::slow_fists_press`).
                let sweep = subtract(to, from);
                let presses =
                    self.materials.slow_fists_press && self.swept_speed(sweep, dt) <= LANDING_SPEED;
                (dot(sweep, heading) > 0.0 && !presses).then_some((
                    body,
                    strike.hand,
                    index,
                    from,
                    to,
                    heading,
                ))
            })
            .collect();
        let sink = FIST_SINKS_METRES * 1000.0 / self.mm_per_px();
        // A blocking arm is braced, and takes what a fist gives it as one
        // piece (`brace_arm`).
        let blocking: Vec<ArmBefore> = (0..self.bodies.len())
            .flat_map(|body| Side::BOTH.map(|side| (body, side)))
            .filter(|&(body, side)| self.blocking_arm(body, side))
            .map(|(body, side)| self.arm_before(body, side))
            .collect();
        // With `Materials::fist_lands_solved`, a fist lands only once it
        // touches the skin (`World::fist_touch`), and its landing begins
        // there: nothing it passes before is pushed. Each sweep keeps its
        // whole length, for its speed.
        type Sweep = (
            usize,
            Side,
            usize,
            Vec2,
            Vec2,
            Vec2,
            Vec2,
            Option<(usize, Vec2, usize)>,
        );
        let mut touches: Vec<f64> = Vec::new();
        let sweeps: Vec<Sweep> = sweeps
            .into_iter()
            .filter_map(|(body, side, hand, from, to, heading)| {
                let sweep = subtract(to, from);
                if !self.materials.fist_lands_solved {
                    return Some((body, side, hand, from, to, heading, sweep, None));
                }
                let (share, point, at) =
                    self.fist_touch(hand, self.fist_spares(body, side), from, to, heading)?;
                let bone = self.point_holds[point].posture.bones[0];
                let touched = (bone != MISSING_BONE).then_some((bone, at, point));
                touches.extend(touched.map(|_| share));
                Some((
                    body,
                    side,
                    hand,
                    lerp(from, to, share),
                    to,
                    heading,
                    sweep,
                    touched,
                ))
            })
            .collect();
        // Where everything stood as a fist touched the skin, before its
        // landing pushed anything, is what the step's frame shows
        // (`World::blend_motion`). When both fighters' fists land in one step,
        // the later touch is the next step's frame: shown the first alone, 2
        // punches in 219 were drawn no nearer than 0.8 cm from the face they
        // hit (2026-12-21, `print_landings_seen`).
        touches.sort_by(f64::total_cmp);
        for share in touches {
            let mut moment = super::motion::MotionSnapshot::default();
            self.capture_motion_within_substep(share, &mut moment);
            self.film_touch(share, &moment);
            if self.impact.is_none() {
                self.impact = Some(moment);
            } else {
                self.impact_next = Some(moment);
            }
        }
        let landings: Vec<FistLanding> = sweeps
            .iter()
            .map(|&(body, side, _, from, to, heading, _, _)| {
                let spares = self.fist_spares(body, side);
                self.land_fist(
                    spares,
                    punch_weight(side),
                    sink,
                    from,
                    to,
                    heading,
                    dt,
                    push_scale,
                )
            })
            .collect();
        for arm in &blocking {
            self.brace_arm(arm);
        }
        for ((body, side, hand, from, to, heading, sweep, touched), landing) in
            sweeps.into_iter().zip(landings)
        {
            // Where it touched is for the read-outs (`LandingTrace`).
            #[cfg(not(test))]
            let _ = from;
            let length = hypot(sweep.x, sweep.y);
            // Where the knuckles stopped, in what they met: the sweep's end
            // lies as far on as the fist would have gone through the step.
            let met = landing.contact.as_ref().map_or(to, |contact| {
                scale(add(contact.shape.axis_start, contact.shape.axis_end), 0.5)
            });
            let given = hypot(landing.given.x, landing.given.y) > EPSILON;
            let speed = self.swept_speed(sweep, dt);
            // A fist that touched the skin (`Materials::fist_lands_solved`)
            // lands on the touch: its sweep's push on the flesh, by the
            // points within its reach, can be nothing where it touches an
            // edge between two points, or at the very end of its substep, and
            // then a punch that turned back next was drawn on the face at
            // 4.9 m/s and never counted (2026-12-15, `print_landings_seen`).
            let landed = (given || touched.is_some()) && speed > LANDING_SPEED;
            #[cfg(test)]
            if let Some((_, _, point)) = touched {
                let share = if length > EPSILON {
                    1.0 - distance(from, to) / length
                } else {
                    0.0
                };
                let gave = hypot(landing.given.x, landing.given.y);
                self.touches_traced
                    .push((body, point, share, gave, speed, landed));
            }
            // With `Materials::punch_hits_once` the dent gave nothing to take
            // back: the arm gives the struck head its blow alone.
            if given && !self.materials.punch_hits_once {
                self.push_fighter_arm(body, side, scale(landing.given, -1.0), to, dt);
            }
            if landing.blow > 0.0 {
                self.load_puncher_hand(hand, landing.blow, landing.blow_normal);
            }
            let first = self.bodies[body]
                .mover
                .as_ref()
                .and_then(|mover| mover.strike.as_ref())
                .is_some_and(|strike| strike.landed.is_none());
            if landed && first {
                // The fist and what it struck go on together, as far as the
                // weight behind the fist carries them (`land_fist_blows`).
                // Along its whole sweep: what is left of it from where it touched the skin is
                // nothing at the very end of a substep, and the way was then the way the hand
                // points, 28 degrees off its flight on average in 4 landings of 10 and 50 and more
                // in some, with half the arm's momentum lost to it (2026-12-21).
                let way = normalized(sweep, heading);
                let fist_speed = length / dt.max(EPSILON);
                let mass = self
                    .materials
                    .fist_weight_from_arm
                    .then(|| self.weight_behind_fist(body, side, hand, way, fist_speed, dt))
                    .flatten()
                    .unwrap_or_else(|| {
                        tools::tool_mass_kg(ToolMode::Fist) * punch_weight(side) / KG_PER_MASS
                    });
                self.fist_blows.push(FistBlow {
                    body,
                    side,
                    hand,
                    passing: None,
                    touched: touched.map(|(bone, _, _)| bone),
                    at: touched.map_or(to, |(_, at, _)| at),
                    heading: way,
                    speed: fist_speed,
                    mass,
                    given: if self.materials.punch_hits_once {
                        0.0
                    } else {
                        dot(landing.given, way)
                    },
                    spares: self.fist_spares(body, side),
                });
                self.note(
                    EventKind::PunchTurnedBack,
                    Subject::Bone(hand),
                    to,
                    Some(Actor::Tissue),
                    Measure::Speed,
                    speed,
                    LANDING_SPEED,
                );
                if let Some(strike) = self.bodies[body]
                    .mover
                    .as_mut()
                    .and_then(|mover| mover.strike.as_mut())
                {
                    strike.land();
                }
                #[cfg(test)]
                self.landings_traced.push(LandingTrace {
                    body,
                    from,
                    to,
                    met,
                    speed,
                    blow: None,
                    no_blow: None,
                    pushed: landing.traced.clone(),
                    touch: touched.map(|(_, _, point)| point),
                    hand,
                });
                // A fist that touched the skin (`Materials::fist_lands_solved`)
                // struck the part under it; otherwise the part nearest where
                // its knuckles stopped.
                let struck = match touched {
                    Some((bone, _, _)) => {
                        let on = self.bones[bone].body as usize;
                        Some((on, self.part_of_fighter(on, bone)))
                    }
                    None => self.struck_by_fist(body, met, self.fist_spares(body, side)),
                };
                if let Some((on, struck)) = struck {
                    self.landed_punches.push(LandedPunch {
                        by: body,
                        kind: punch_kind(side),
                        on,
                        struck,
                        speed,
                        weight: mass * KG_PER_MASS,
                    });
                    // How hard it turns the head decides whether it rocks
                    // the fighter (`rocked.rs`).
                    if struck == Struck::Head {
                        self.watch_blow(on);
                    }
                }
            }
            // With `Materials::punch_hits_once` the fist's tool contact is not
            // left pressing in the solver: placed by the whole step's progress,
            // it stayed near where the fist landed and pushed the face again
            // through the rest of the step, the arm taking back a quarter of it.
            if let Some(contact) = landing.contact.filter(|_| !self.materials.punch_hits_once) {
                self.fist_contacts.push(FistContact {
                    contact,
                    shift: Vec2::default(),
                    body,
                    arm: side.index(),
                });
            }
        }
    }

    /// Whether the arm on `side` of body `body` is a fighter's, closed in a
    /// block.
    fn blocking_arm(&self, body: usize, side: Side) -> bool {
        (0..fighter::SHEETS as u8).any(|sheet| {
            fighter::arm_of_sheet(sheet) == Some(side)
                && self.stands(body as u8, sheet) == Stands::Guarding
        })
    }

    /// The bones of the arm on `side` of fighter `body`, from the shoulder
    /// out.
    fn arm_bones(&self, body: usize, side: Side) -> Vec<usize> {
        self.bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
            .map_or(Vec::new(), |rig| {
                let s = side.index();
                vec![rig.upper_arms[s], rig.forearms[s], rig.hands[s]]
            })
    }

    /// The weight behind the fist of the arm on `side` of fighter `body`,
    /// whose hand is `hand`, landing at `speed` pixels a second along `way`
    /// as a substep `h` long ends, in the engine's unit of mass
    /// (`Materials::fist_weight_from_arm`): the momentum the upper arm, the
    /// forearm and the hand carry along `way`, each bone with its flesh
    /// (`bone_pieces`) at the speed its middle went through the substep, over
    /// the fist's speed. A top boxer's cross gave a free target as heavy as
    /// a head 18.6 N s and the arm alone lost it, 19.5 N s (Nakano et al.
    /// 2008), the upper arm 40% of it, the forearm 35% and the fist 20%
    /// (Nakano et al. 2014); a palm strike lands with half
    /// a fist's weight behind it, at a faster hand (Adamec et al. 2020). No
    /// less than the hand's own weight, which lands with the knuckles, and
    /// no more than the whole arm's.
    fn weight_behind_fist(
        &self,
        body: usize,
        side: Side,
        hand: usize,
        way: Vec2,
        speed: f64,
        h: f64,
    ) -> Option<f64> {
        let (mut carried, mut whole, mut least) = (0.0, 0.0, 0.0);
        for index in self.arm_bones(body, side) {
            let piece = self.bone_pieces.get(index).cloned().flatten()?;
            let bone = self.bones[index];
            let (speed_a, speed_b) = (
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            );
            let along = subtract(bone.previous_b, bone.previous_a);
            let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
            let middle_speed = add(
                speed_a,
                scale(perpendicular(subtract(piece.centre, bone.previous_a)), spin),
            );
            carried += piece.mass * dot(middle_speed, way);
            whole += piece.mass;
            if index == hand {
                least = piece.mass;
            }
        }
        (speed > EPSILON && whole > EPSILON).then(|| (carried / speed).clamp(least, whole))
    }

    /// Where the flesh and bones of the arm on `side` of fighter `body` lie.
    fn arm_before(&self, body: usize, side: Side) -> ArmBefore {
        ArmBefore {
            points: self
                .points
                .iter()
                .enumerate()
                .filter(|(_, point)| {
                    point.body as usize == body
                        && fighter::arm_of_sheet(point.sheet) == Some(side)
                        && !point.pinned
                        && !point.is_ghost()
                })
                .map(|(index, point)| (index, point.position))
                .collect(),
            bones: self
                .arm_bones(body, side)
                .into_iter()
                .filter_map(|index| {
                    let bone = self.bones.get(index).filter(|bone| !bone.pinned)?;
                    Some((index, bone.a, bone.b))
                })
                .collect(),
        }
    }

    /// A blocking arm takes what a fist's landing gave it as one piece. An
    /// arm closed in a block is braced, its wrist and elbow locked by the
    /// muscles both sides of them, and behind the fist a punch lands on
    /// stands the whole arm: from where `before` has it, however the
    /// landing moved its flesh and bones, the arm moves and turns as one
    /// rigid piece carrying the same momentum. Taken on the hand alone, a
    /// piece of half a kilogram, a cross knocked the hand off the forearm
    /// and tore the wrist (4 of 8 blocked punches slipped or tore it).
    fn brace_arm(&mut self, before: &ArmBefore) {
        // The arm's mass, the middle of it, and the momentum the landing
        // gave it, each place counted from the arm's first so two fighters
        // standing as mirror images sum the same small numbers.
        let Some(&(_, origin)) = before.points.first() else {
            return;
        };
        let mut items: Vec<(f64, Vec2, Vec2)> = Vec::new();
        for &(index, was) in &before.points {
            let point = &self.points[index];
            items.push((
                point.mass,
                subtract(was, origin),
                subtract(point.position, was),
            ));
        }
        for &(index, was_a, was_b) in &before.bones {
            let bone = &self.bones[index];
            let half = bone.mass * 0.5;
            items.push((half, subtract(was_a, origin), subtract(bone.a, was_a)));
            items.push((half, subtract(was_b, origin), subtract(bone.b, was_b)));
        }
        let mass: f64 = items.iter().map(|item| item.0).sum();
        let moved = items
            .iter()
            .fold(Vec2::default(), |sum, item| add(sum, scale(item.2, item.0)));
        if mass <= EPSILON || moved == Vec2::default() {
            return;
        }
        let middle = scale(
            items
                .iter()
                .fold(Vec2::default(), |sum, item| add(sum, scale(item.1, item.0))),
            1.0 / mass,
        );
        let (mut turning, mut inertia) = (0.0, 0.0);
        for &(weight, at, by) in &items {
            let from_middle = subtract(at, middle);
            turning += weight * cross(from_middle, by);
            inertia += weight * dot(from_middle, from_middle);
        }
        let shift = scale(moved, 1.0 / mass);
        let turn = if inertia > EPSILON {
            turning / inertia
        } else {
            0.0
        };
        let braced = |was: Vec2| {
            let from_middle = subtract(subtract(was, origin), middle);
            add(was, add(shift, scale(perpendicular(from_middle), turn)))
        };
        for &(index, was) in &before.points {
            self.points[index].position = braced(was);
        }
        for &(index, was_a, was_b) in &before.bones {
            self.bones[index].a = braced(was_a);
            self.bones[index].b = braced(was_b);
        }
    }

    /// The pieces that move with bone `index` when a fist lands on it or
    /// another body's limb presses on it: that bone with its flesh
    /// (`sides.rs`), or, for a bone of an arm closed in a block, that whole
    /// braced arm. A punching arm is not braced so: met as one rigid piece,
    /// a cross stopped by a block stopped all at once, while the trunk
    /// turning into it carried its shoulder on, and the shoulder tore.
    pub(super) fn struck_pieces(&self, index: usize) -> Vec<BonePiece> {
        let Some(bone) = self.bones.get(index) else {
            return Vec::new();
        };
        let bones = match fighter::arm_of_sheet(bone.sheet) {
            Some(side) if self.stands(bone.body, bone.sheet) == Stands::Guarding => {
                self.arm_bones(bone.body as usize, side)
            }
            _ => vec![index],
        };
        bones
            .into_iter()
            .filter_map(|bone| self.bone_pieces.get(bone).cloned().flatten())
            .collect()
    }

    /// The mass of `pieces` together, their middle, and how hard they are
    /// to turn about it as one piece.
    pub(super) fn pieces_together(pieces: &[BonePiece]) -> Option<(f64, Vec2, f64)> {
        let first = pieces.first()?.centre;
        let mass: f64 = pieces.iter().map(|piece| piece.mass).sum();
        if mass <= EPSILON {
            return None;
        }
        let middle = add(
            first,
            scale(
                pieces.iter().fold(Vec2::default(), |sum, piece| {
                    add(sum, scale(subtract(piece.centre, first), piece.mass))
                }),
                1.0 / mass,
            ),
        );
        let inertia: f64 = pieces
            .iter()
            .map(|piece| {
                let off = subtract(piece.centre, middle);
                piece.inertia + piece.mass * dot(off, off)
            })
            .sum();
        (inertia > EPSILON).then_some((mass, middle, inertia))
    }

    /// What the blow `blow` lands on and how much momentum it has to pass
    /// on, as the substep `h` long begins: the bone of another body whose
    /// flesh its knuckles are deepest in, and the momentum that leaves the
    /// fist and the pieces that bone moves (`struck_pieces`) going on
    /// together along the fist's way, less what the landing itself already
    /// gave, and how much of it passes each second.
    fn measure_fist_blow(&self, blow: &FistBlow, h: f64) -> Option<BlowMet> {
        let reach = tool_geometry(ToolMode::Fist).contact_radius + self.materials.point_spacing;
        let eligible = |index: usize| {
            let bone = &self.bones[index];
            bone.body as usize != blow.body
                && !blow.spares.holds(bone.body, bone.sheet)
                && !bone.pinned
                && !bone.splinter
                && bone.flesh > 0.0
                && self.bone_pieces.get(index).is_some_and(Option::is_some)
        };
        // A fist that touched the skin (`Materials::fist_lands_solved`) gives
        // its blow to the bone under it, from the place it touched, and to
        // no other: the bone nearest its knuckles can lie under skin it
        // never touched.
        let touched = match blow.touched {
            Some(bone) => Some(eligible(bone).then_some((0.0, bone))?),
            None => None,
        };
        let nearest = || {
            (0..self.bones.len())
                .filter(|&index| eligible(index))
                .map(|index| {
                    let bone = &self.bones[index];
                    // A skull or a fist is reached at the skin over its outline
                    // (`shaped_bones.rs`). Reached round its rod, at the middle
                    // distance of its flesh, a skull lay out of reach of
                    // knuckles landing on its face, which no longer gives under
                    // them: a cross that met the face at 7.8 m/s passed nothing
                    // on and did not turn the head (the Fight page's knockdown
                    // test, `knockout_turn` 10).
                    let gap = self
                        .out_from_shaped_skin(bone, bone.previous_a, bone.previous_b, blow.at)
                        .unwrap_or_else(|| {
                            distance_to_segment(blow.at, bone.previous_a, bone.previous_b)
                                - bone.flesh
                        });
                    (gap, index)
                })
                .min_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)))
        };
        let (gap, index) = touched.or_else(nearest)?;
        if gap > reach {
            return None;
        }
        let (mass, middle, inertia) = Self::pieces_together(&self.struck_pieces(index))?;
        // How fast the struck place is already moving the fist's way.
        let bone = self.bones[index];
        let (speed_a, speed_b) = (
            scale(subtract(bone.a, bone.previous_a), 1.0 / h),
            scale(subtract(bone.b, bone.previous_b), 1.0 / h),
        );
        let along = subtract(bone.previous_b, bone.previous_a);
        let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
        let place_speed = add(
            speed_a,
            scale(perpendicular(subtract(blow.at, bone.previous_a)), spin),
        );
        let closing = blow.speed - dot(place_speed, blow.heading);
        // How hard the pieces are to move at that place, that way.
        let arm = cross(subtract(blow.at, middle), blow.heading);
        let struck_inverse = 1.0 / mass + arm * arm / inertia;
        let impulse = closing.max(0.0) / (1.0 / blow.mass + struck_inverse) - blow.given;
        (impulse > 0.0).then_some(BlowMet {
            struck: index,
            weight: blow.mass,
            closing,
            impulse,
            lever: arm,
            heading: blow.heading,
            inertia,
        })
    }

    /// Each fist a fighter has landed shares its momentum with what it
    /// landed on: the bone of the other body whose flesh its knuckles
    /// struck, with that flesh, as one piece (`sides.rs`). The two go on
    /// together along the fist's way, as two bodies that meet and do not
    /// bounce do, the fist counting as the weight behind a punch, 2.9 kg
    /// for a boxer's rear hand (Walilko et al. 2005, who weighed it this
    /// way, from how fast a struck head moved off). The fist's own landing
    /// (`land_fist`) bruises, splits, and breaks what it strikes and shoves
    /// the flesh under the knuckles, but passes on only what that shove
    /// carries, and a head struck at 9.6 m/s moved off at 1 m/s; this gives
    /// the rest, and takes it from the arm that threw the fist. It passes as
    /// a punch's force does, rising and falling as half a sine wave over
    /// `BLOW_SECONDS`: given all at once, in one substep, it moved the head
    /// off faster than the flesh between head and neck could follow, and
    /// split the skin there; given evenly over the 30 ms the fist stays in
    /// contact, it jolted the head eight times more gently than a punch
    /// does. `h` is the substep it happens in.
    pub(super) fn land_fist_blows(&mut self, h: f64) {
        if self.fist_blows.is_empty() {
            return;
        }
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            #[cfg(test)]
            let measured_now = blow.passing.is_none();
            let Some((index, total, age)) = blow.passing.or_else(|| {
                self.measure_fist_blow(blow, h)
                    .map(|met| (met.struck, met.impulse, 0.0))
            }) else {
                #[cfg(test)]
                {
                    let why = self.why_no_blow(blow, h);
                    if let Some(trace) = self
                        .landings_traced
                        .iter_mut()
                        .rev()
                        .find(|trace| trace.body == blow.body)
                    {
                        trace.no_blow = Some(why);
                    }
                }
                continue;
            };
            #[cfg(test)]
            if measured_now {
                let met = self.measure_fist_blow(blow, h);
                self.blows_met.extend(met);
                let bone = self.bones[index];
                let gap = self
                    .out_from_shaped_skin(&bone, bone.previous_a, bone.previous_b, blow.at)
                    .unwrap_or_else(|| {
                        distance_to_segment(blow.at, bone.previous_a, bone.previous_b) - bone.flesh
                    });
                self.blows_traced
                    .push((blow.body, index, blow.touched, gap, total));
                if let Some(trace) = self
                    .landings_traced
                    .iter_mut()
                    .rev()
                    .find(|trace| trace.body == blow.body)
                {
                    trace.blow = Some((index, gap));
                }
            }
            // The share of the push that falls in this substep.
            let passed = |t: f64| 0.5 * (1.0 - libm::cos(PI * (t / BLOW_SECONDS).clamp(0.0, 1.0)));
            let impulse = total * (passed(age + h) - passed(age));
            blow.passing = Some((index, total, age + h));
            // Where the knuckles are now.
            let at = self
                .bones
                .get(blow.hand)
                .map_or(blow.at, |hand| hand.previous_b);
            let push = scale(blow.heading, impulse);
            let pieces = self.struck_pieces(index);
            self.push_together(&pieces, at, push, h);
            self.push_fighter_arm(blow.body, blow.side, scale(push, -1.0), at, h);
        }
        blows.retain(|blow| blow.passing.is_some_and(|(_, _, age)| age < BLOW_SECONDS));
        self.fist_blows = blows;
    }

    /// A blow with no fist behind it, for the read-outs (`print_head_impulse`):
    /// `momentum`, in the engine's units, passed to the pieces bone `bone`
    /// moves (`struck_pieces`) at `at` along `heading`, as `land_fist_blows`
    /// passes a fist's, from the next substep on, and taken from no arm.
    #[cfg(test)]
    pub(super) fn give_test_blow(&mut self, bone: usize, at: Vec2, heading: Vec2, momentum: f64) {
        self.fist_blows.push(FistBlow {
            body: usize::MAX,
            side: Side::Rear,
            hand: usize::MAX,
            at,
            heading,
            speed: 0.0,
            mass: 0.0,
            given: 0.0,
            spares: Spared::default(),
            passing: Some((bone, momentum, 0.0)),
            touched: None,
        });
    }

    /// Why `measure_fist_blow` passes nothing on for `blow` (`LandingTrace`):
    /// the skin of the bone it would go to (the one under the skin the fist
    /// touched, at 0, or else the nearest) from its knuckles and the reach
    /// allowed, in pixels, infinite where there is none, and the impulse that
    /// bone would take, less what the landing gave already.
    #[cfg(test)]
    fn why_no_blow(&self, blow: &FistBlow, h: f64) -> (f64, f64, f64) {
        let reach = tool_geometry(ToolMode::Fist).contact_radius + self.materials.point_spacing;
        let eligible = |index: usize| {
            let bone = &self.bones[index];
            bone.body as usize != blow.body
                && !blow.spares.holds(bone.body, bone.sheet)
                && !bone.pinned
                && !bone.splinter
                && bone.flesh > 0.0
                && self.bone_pieces.get(index).is_some_and(Option::is_some)
        };
        let touched = blow
            .touched
            .map(|bone| eligible(bone).then_some((0.0, bone)));
        let nearest = touched.unwrap_or_else(|| {
            (0..self.bones.len())
                .filter(|&index| eligible(index))
                .map(|index| {
                    let bone = &self.bones[index];
                    let gap = self
                        .out_from_shaped_skin(bone, bone.previous_a, bone.previous_b, blow.at)
                        .unwrap_or_else(|| {
                            distance_to_segment(blow.at, bone.previous_a, bone.previous_b)
                                - bone.flesh
                        });
                    (gap, index)
                })
                .min_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)))
        });
        let Some((gap, index)) = nearest else {
            return (f64::INFINITY, reach, 0.0);
        };
        let impulse = Self::pieces_together(&self.struck_pieces(index)).map_or(
            0.0,
            |(mass, middle, inertia)| {
                let bone = self.bones[index];
                let (speed_a, speed_b) = (
                    scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                    scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                );
                let along = subtract(bone.previous_b, bone.previous_a);
                let spin =
                    cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
                let place_speed = add(
                    speed_a,
                    scale(perpendicular(subtract(blow.at, bone.previous_a)), spin),
                );
                let closing = blow.speed - dot(place_speed, blow.heading);
                let arm = cross(subtract(blow.at, middle), blow.heading);
                let struck_inverse = 1.0 / mass + arm * arm / inertia;
                closing.max(0.0) / (1.0 / blow.mass + struck_inverse) - blow.given
            },
        );
        (gap, reach, impulse)
    }

    /// The arm on `side` of fighter `body`, beyond its shoulder, takes the
    /// momentum `impulse` at `at` as one piece over the step or substep `dt`: its
    /// bones and the flesh of its sheets move and turn about their centre
    /// of mass, and the shoulder's hold keeps the arm on the body, as a
    /// front-view body's punching arm takes it (`push_arm_back`).
    pub(super) fn push_fighter_arm(
        &mut self,
        body: usize,
        side: Side,
        impulse: Vec2,
        at: Vec2,
        dt: f64,
    ) {
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
        else {
            return;
        };
        let s = side.index();
        let arm = [rig.upper_arms[s], rig.forearms[s], rig.hands[s]];
        let sheets: Vec<u8> = arm
            .iter()
            .filter_map(|&bone| self.bones.get(bone).map(|bone| bone.sheet))
            .collect();
        let in_arm = |point: &Point| {
            point.body as usize == body
                && sheets.contains(&point.sheet)
                && !point.pinned
                && !point.is_ghost()
        };
        let mut sums = (0.0, Vec2::default(), 0.0);
        let mut add_to = |mass: f64, at: Vec2| {
            sums.0 += mass;
            sums.1 = add(sums.1, scale(at, mass));
            sums.2 += mass * dot(at, at);
        };
        // Measured from where the push lands rather than the window's
        // origin, so two fighters standing as mirror images sum the same
        // small numbers.
        for &index in &arm {
            if let Some(bone) = self.bones.get(index).filter(|bone| !bone.pinned) {
                add_to(bone.mass * 0.5, subtract(bone.a, at));
                add_to(bone.mass * 0.5, subtract(bone.b, at));
            }
        }
        for point in self.points.iter().filter(|point| in_arm(point)) {
            add_to(point.mass, subtract(point.position, at));
        }
        let (mass, moment, second) = sums;
        if mass <= EPSILON {
            return;
        }
        let centre = scale(moment, 1.0 / mass);
        let inertia = second - mass * dot(centre, centre);
        if inertia <= EPSILON {
            return;
        }
        let speed = scale(impulse, 1.0 / mass);
        // The push lands at the origin these are measured from.
        let spin = cross(scale(centre, -1.0), impulse) / inertia;
        let moved = |place: Vec2| {
            let from_centre = subtract(subtract(place, at), centre);
            scale(
                add(
                    speed,
                    scale(
                        Vec2 {
                            x: -from_centre.y,
                            y: from_centre.x,
                        },
                        spin,
                    ),
                ),
                dt,
            )
        };
        for &index in &arm {
            let Some(bone) = self.bones.get(index).copied().filter(|bone| !bone.pinned) else {
                continue;
            };
            self.bones[index].a = add(bone.a, moved(bone.a));
            self.bones[index].b = add(bone.b, moved(bone.b));
        }
        for index in 0..self.points.len() {
            let point = self.points[index];
            if in_arm(&point) {
                self.points[index].position = add(point.position, moved(point.position));
            }
        }
    }
}

#[cfg(test)]
mod holding_tests {
    use super::*;

    /// A move list holds while a block, a duck or a lean back is held, and
    /// not once it is let go (`Mover::holding`, the move list's helper pay).
    #[test]
    fn a_move_list_holds_only_while_a_hold_is_held() {
        let mut list = Mover::new(crate::profile::stance()).ghost_of();
        assert!(!list.holding());
        for (held, let_go) in [
            (Move::Block(true), Move::Block(false)),
            (Move::Duck(true), Move::Duck(false)),
            (Move::LeanBack(true), Move::LeanBack(false)),
        ] {
            list.take_move(held, [None, None], 0.0, [true, true], [1.0, 1.0]);
            assert!(list.holding());
            list.take_move(let_go, [None, None], 0.0, [true, true], [1.0, 1.0]);
            assert!(!list.holding());
        }
    }
}

#[cfg(test)]
mod fist_weight_tests {
    use super::*;

    /// The weight behind a landing fist is its arm's momentum along the
    /// punch over the fist's speed (`World::weight_behind_fist`): the whole
    /// arm's when the arm moves as one; the hand's and part of the
    /// forearm's when the forearm whips round an elbow that stands still,
    /// as a slap does; and no less than the hand's own when the rest of
    /// the arm draws back.
    #[test]
    fn a_whip_of_the_forearm_lands_lighter_than_the_whole_arm() {
        let mut world = crate::simulation::create_side_fighters(Materials::default());
        world.measure_bone_pieces();
        let side = Side::Rear;
        let [upper, fore, hand] = world.arm_bones(0, side)[..] else {
            panic!("the fighter has no rear arm");
        };
        let piece = |world: &World, index: usize| {
            world.bone_pieces[index]
                .clone()
                .expect("an arm bone's piece")
        };
        let mass = |world: &World, index: usize| piece(world, index).mass;
        let whole = mass(&world, upper) + mass(&world, fore) + mass(&world, hand);
        let h = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
        let still = world.clone();
        // Each end of the arm's bones moved by `moved` through the substep.
        let moved_by = |world: &mut World, moved: &dyn Fn(Vec2) -> Vec2| {
            for index in [upper, fore, hand] {
                let bone = &mut world.bones[index];
                bone.a = add(bone.previous_a, moved(bone.previous_a));
                bone.b = add(bone.previous_b, moved(bone.previous_b));
            }
        };
        let way = Vec2 { x: 1.0, y: 0.0 };
        let speed = 2_000.0;

        // The whole arm going on as one: all its weight is behind the fist.
        let mut as_one = still.clone();
        moved_by(&mut as_one, &|_| scale(way, speed * h));
        let weight = as_one
            .weight_behind_fist(0, side, hand, way, speed, h)
            .expect("a weight");
        assert!(
            (weight - whole).abs() <= 1e-9 * whole,
            "the arm going on as one had {weight} behind its fist, not its {whole}"
        );

        // Drawing back, all but the fist: no less than the hand's weight.
        let mut back = still.clone();
        moved_by(&mut back, &|_| scale(way, -speed * h));
        let weight = back
            .weight_behind_fist(0, side, hand, way, speed, h)
            .expect("a weight");
        assert!((weight - mass(&still, hand)).abs() <= 1e-12);

        // The upper arm still, the forearm and hand turning round the elbow.
        let (fore_bone, upper_bone) = (still.bones[fore], still.bones[upper]);
        let elbow = if distance(fore_bone.previous_a, upper_bone.previous_b)
            < distance(fore_bone.previous_b, upper_bone.previous_b)
        {
            fore_bone.previous_a
        } else {
            fore_bone.previous_b
        };
        let fist_out = subtract(piece(&still, hand).centre, elbow);
        let spin = speed / hypot(fist_out.x, fist_out.y);
        let whip_way = normalized(perpendicular(fist_out), way);
        let mut whip = still.clone();
        moved_by(&mut whip, &|_| Vec2::default());
        for index in [fore, hand] {
            let bone = &mut whip.bones[index];
            for (now, before) in [
                (&mut bone.a, bone.previous_a),
                (&mut bone.b, bone.previous_b),
            ] {
                *now = add(
                    before,
                    scale(perpendicular(subtract(before, elbow)), spin * h),
                );
            }
        }
        let weight = whip
            .weight_behind_fist(0, side, hand, whip_way, speed, h)
            .expect("a weight");
        // Each piece's middle goes round the elbow: its share of the fist's
        // speed along the way is how far out along it it lies.
        let share = |index: usize| {
            dot(
                perpendicular(subtract(piece(&still, index).centre, elbow)),
                whip_way,
            ) * spin
                / speed
        };
        let expected = mass(&still, hand) * share(hand) + mass(&still, fore) * share(fore);
        assert!(
            (weight - expected).abs() <= 1e-6 * expected,
            "the whip had {weight} behind its fist, not {expected}"
        );
        assert!(
            weight < 0.5 * whole,
            "the whip had {:.2} kg behind its fist, the whole arm {:.2} kg",
            weight * KG_PER_MASS,
            whole * KG_PER_MASS
        );
        println!(
            "behind the fist: the arm as one {:.2} kg, a whip of the forearm {:.2} kg, the hand alone {:.2} kg",
            whole * KG_PER_MASS,
            weight * KG_PER_MASS,
            mass(&still, hand) * KG_PER_MASS
        );
    }
}
