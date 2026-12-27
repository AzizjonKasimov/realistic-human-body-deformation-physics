//! What moves a side-view fighter's body. The movement AI (`ai_fighters.rs`)
//! says how each joint should be turned (`Driven`), and from that
//! [`World::drive_movers`] aims the body's own muscles, which turn the joints
//! there as strongly as a person's and no more (`JointDrive`). How fast a
//! fist gets, where a foot comes down, and what a blow in the middle of a
//! move does to the body are the simulation's.
//!
//! A punch is marked as one from its key until its fist is back (`Strike`), so
//! that the fist lands on what it meets ([`World::land_strikes`]) and passes
//! on the momentum its arm carries ([`World::land_fist_blows`]), and so that
//! the game reads it as a punch (`sight.rs`).
//!
//! Until the AI takes it, as a fight begins, a fighter stands in its stance
//! (`Mover::pose`), its hips held (`Carry`).

use super::rise::Down;
use super::sides::BonePiece;
use super::soft::{perpendicular, KG_PER_MASS};
use super::tools::{Dent, FistLanding, Spared, ThrownFist};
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
    /// Not a move the fighter makes but a shove it takes: a push on its
    /// trunk over a tenth of a second from outside, of so many newton
    /// seconds, back toward its rear foot (negative, forward), as a person
    /// is pushed in balance experiments (12 to 56 N s; McGreavy et al. 2020).
    /// For films and tests of how a fighter holds, steps, or falls.
    Shoved(i32),
}

/// How often a fighter standing in its stance bounces, in hertz: a boxer on
/// the balls of the feet bounces about twice a second.
const BOUNCE_HERTZ: f64 = 2.1;
/// How far its hips rise and fall with the bounce, and sway forward and
/// back with every other bounce, in body heights.
const BOUNCE_RISE: f64 = 0.004;
const BOUNCE_SWAY: f64 = 0.004;

/// The nearest two fighters stand to each other and still have room for a
/// straight punch, hips to hips, in body heights (89 cm): what the AI's
/// practice counts the room between them from (`World::hips_room`). Boxers do
/// fight nearer, with hooks and uppercuts, which the fighters do not have
/// yet; walked in on each other with only straight punches, their arms and
/// trunks stood in each other's space, with their hips as near as 36 cm, and
/// of the 116 things one random fight tore or put out, 110 went with the
/// hips nearer than 90 cm.
pub(super) const NEAREST_STAND: f64 = 0.50;

/// How near two parts' bones come, as a share of the flesh both carry,
/// before the parts count as lying across each other
/// (`World::note_passing_parts`): three quarters of it, a quarter of their
/// flesh inside each other, where meeting all at once throws them apart.
const PASSING_DEPTH: f64 = 0.75;

/// How long a fist that has landed goes on driving into what it hit before
/// its punch counts as coming back, in seconds: bare fists stayed in contact
/// with a pad for 27 ms (17-41; Adamec et al. 2021). Pulled back on the step
/// it landed, a cross arriving at 9.6 m/s left the head moving at 0.2 to 1.2
/// m/s, where 2.9 kg at 9.1 m/s (Walilko et al. 2005) shared with a head of
/// about 4.6 kg leaves it at about 3.5.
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

/// How far past its touch a fist that lands goes on into the skin, in metres: as
/// far as the flesh over a face gives before bone meets bone, 60% of its 6 to
/// 14 mm (`shaped_bones::FLESH_GIVES`).
const FACE_GIVES_METRES: f64 = 0.006;
/// How many times the skeleton is solved again to stop a fist at the skin.
const AT_THE_SKIN_PASSES: usize = 3;

/// How fast a fist must be going, in metres a second, to land on what it
/// meets and turn its punch back: slower, it presses on what it touches as
/// any limb does.
const LANDING_SPEED: f64 = 2.0;

/// How far ahead of the end of the hand's bone the front of the fist lies,
/// in body heights: the fist's flesh round the knuckles
/// (`silhouette::FIST_TOP`).
const FIST_FRONT: f64 = 0.023;

/// How much of the bare fist's weight is behind a jab (`World::land_fist`).
/// Elite boxers' lead hand lands with 0.59 of their rear hand's force, 2,847
/// against 4,800 N (Smith et al. 2000), at about the same hand speed (Kimm
/// and Thiel 2015); a blow's force goes with its speed and the square root
/// of the weight behind it (`cover.rs`), so a jab at eight ninths of a
/// cross's speed has 0.45 of its weight behind it.
const JAB_WEIGHT: f64 = 0.45;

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

/// How long a shove from outside pushes (`Move::Shoved`), in seconds.
const SHOVE_SECONDS: f64 = 0.1;

/// How high above the floor a fighter's hips are, at the least, while its
/// legs still bear it, in body heights (44 cm): below this it has fallen.
const FALLEN_HIPS: f64 = 0.25;

/// A punch being thrown, from its key until its fist is back at its guard.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Strike {
    hand: Side,
    age: f64,
    /// How long after its key its fist may land, at most, and how long it
    /// may then take back, in seconds.
    lands_for: f64,
    back_for: f64,
    /// When its fist first landed on something, if it has.
    landed: Option<f64>,
    /// When it turned back, its fist having landed or its arm having been
    /// stopped.
    turned: Option<f64>,
}

impl Strike {
    /// Still on its way out, not yet coming back.
    fn going_out(&self) -> bool {
        self.turned.is_none() && self.age < self.lands_for
    }

    fn done(&self) -> bool {
        self.age >= self.turned.unwrap_or(self.lands_for) + self.back_for
    }

    /// The punch turns back, if it was still going out.
    fn turn_back(&mut self) {
        if self.going_out() {
            self.turned = Some(self.age);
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
    /// contact, and now comes back.
    fn followed_through(&self) -> bool {
        self.going_out()
            && self
                .landed
                .is_some_and(|landed| self.age >= landed + FOLLOW_THROUGH_SECONDS)
    }
}

/// What moves a side-view fighter: where it stands, the punch it is
/// throwing, and what its joints were last asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Mover {
    /// The stance it was built in and stands in (`fighter::Rig::stance`),
    /// which its joints' turns are counted from.
    pub(super) stance: Pose,
    /// Seconds since it was built, which its bounce keeps time by.
    clock: f64,
    /// How far forward of where it was built it stands, in body heights.
    place: f64,
    /// Where the ball of each foot stands, forward of where the fighter was
    /// built, in body heights, the lead foot's first.
    feet: [f64; 2],
    /// Off its feet: its hips sank to the floor, it leaned past where it
    /// could catch itself (`World::ai_turn`), or a blow knocked it out
    /// (`knockout.rs`). It takes no moves until it has got up again
    /// (`rise.rs`).
    pub(super) down: Option<Down>,
    /// A shove it is taking (`Move::Shoved`): how hard, in newton seconds,
    /// and how long ago it began.
    shoved: Option<(f64, f64)>,
    strike: Option<Strike>,
    /// How far each joint was turned from the stance on the last step, in
    /// the order of [`Hinge::ALL`], and where each end of the hips was put,
    /// from which the aims' speeds follow.
    pub(super) last_turns: Option<[f64; 16]>,
    /// The same as asked, before the muscles' lag (`one_skeleton.rs`, whose
    /// muscles have their own).
    pub(super) asked_turns: Option<[f64; 16]>,
    pub(super) last_hips: Option<[Vec2; 2]>,
    /// How the movement AI, or training, has its joints turned now
    /// (`ai_fighters.rs`, `training.rs`); none while it stands in its stance
    /// or lies limp.
    pub(super) driven: Option<Driven>,
}

/// A pose and joint turns set from outside (`Mover::driven`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Driven {
    pub(crate) pose: Pose,
    /// How much further than the pose each joint is turned, in radians, in
    /// the order of [`Hinge::ALL`], the figure's way round.
    pub(crate) turns: [f64; 16],
    /// What is asked of each foot's toes' muscles, the lead foot's first,
    /// from -1, pressing them down their hardest, to 1, lifting them
    /// (`one_ai::toes_asked`); a fighter without whole feet has none.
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
/// turns (`Driven::trunk`): about as fast as a boxer's cross slides the rear
/// shoulder, which the shoulder follows (0.135 body heights in 0.15 s on a
/// least-jerk path, up to 3 m/s); a hip, nearer the spine and on the
/// slower-turning pelvis, a third of that. Moved to its aim within a step,
/// a shoulder whose chest the random aims turned from end to end slid 27
/// cm in a sixtieth of a second, where 1.5 m/s back across the chest slipped
/// it out of place (`recorded::SHOULDER_BACK_MOST`).
const TRUNK_SHOULDER_SPEED: f64 = 3.0;
const TRUNK_HIP_SPEED: f64 = 1.0;
/// How fast that speed changes at most, in metres a second squared: as
/// fast as that cross speeds the rear shoulder up and slows it down (5.8
/// times its 0.236 m over its 0.15 s squared on a least-jerk path, about
/// 60), which the shoulder follows; a hip a third of that. Turned by random
/// aims from one end to the other at once, a seat sliding at full speed one
/// way reversed within a step, the arm could not follow it, and the shoulder
/// was pulled out of place, 11 times in 48 tries alone.
const TRUNK_SHOULDER_PICKUP: f64 = 60.0;
const TRUNK_HIP_PICKUP: f64 = 20.0;

/// How far a fighter's trunk is turned: how far its lead hip lies forward of
/// the hips' middle along the pelvis (`Pose::hip_turn`), and how far each
/// shoulder has slid forward across the chest (`Pose::shoulders`), in body
/// heights; and how far of that each shoulder blade goes forward by itself from
/// where the stance has it, for a fighter that has them (`shoulders.rs`): the
/// trunk's turn brings one shoulder forward by as much as it takes the other back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Trunk {
    pub(crate) hip_turn: f64,
    pub(crate) shoulders: [f64; 2],
    pub(crate) blades: [f64; 2],
}

impl Mover {
    pub(super) fn new(stance: Pose) -> Self {
        Self {
            stance,
            clock: 0.0,
            place: 0.0,
            feet: [stance.feet[0].ball.0, stance.feet[1].ball.0],
            down: None,
            shoved: None,
            strike: None,
            last_turns: None,
            asked_turns: None,
            last_hips: None,
            driven: None,
        }
    }

    /// The punch it is throwing and whether it is down, as someone watching
    /// it would see it (`World::fighter_doing`, which adds its step).
    pub(super) fn doing(&self) -> Doing {
        Doing {
            punch: self.strike.map(|strike| Punching {
                kind: punch_kind(strike.hand),
                age: strike.age,
                going_out: strike.going_out() && strike.landed.is_none(),
                landed: strike.landed.is_some(),
            }),
            step: None,
            fallen: self.down.is_some(),
            getting_up: self.down.as_ref().is_some_and(Down::getting_up),
        }
    }

    /// Down, as `down` has it: the punch it was throwing stops, and a shove
    /// it was taking with it.
    pub(super) fn go_down(&mut self, down: Down) {
        self.down = Some(down);
        self.strike = None;
        self.shoved = None;
        self.last_turns = None;
        self.last_hips = None;
    }

    /// A punch with its `hand` begins now (`World::choose_move`): marked as
    /// one, its fist lands on what it meets ([`World::land_strikes`]) and the
    /// game reads it as a punch (`doing`). Its fist may land for `lands_for`
    /// seconds, and the punch is over `back_for` seconds after it turned
    /// back.
    pub(super) fn throw(&mut self, hand: Side, lands_for: f64, back_for: f64) {
        self.strike = Some(Strike {
            hand,
            age: 0.0,
            lands_for,
            back_for,
            landed: None,
            turned: None,
        });
    }

    /// The punch is over, its fist back at its guard (`World::follow_punch`).
    pub(super) fn end_punch(&mut self) {
        self.strike = None;
    }

    /// Its feet's balls stand at `feet`, in body heights forward of where it
    /// was built, the lead foot's first, moved there by the movement AI
    /// (`ai_fighters.rs`): it stands where its stance would have its feet
    /// about the same middle (`World::fighter_stands`). Stood by its lead
    /// foot, it stood a step ahead whenever that foot swung forward, and two
    /// fighters walking in on each other judged their room a step late; stood
    /// by its hips, it stood ahead as it leaned into a step, stopped there,
    /// and stood 28 cm back again once its hips came back over its feet.
    pub(super) fn stands_on(&mut self, feet: [f64; 2]) {
        let stance = self.stance;
        self.feet = feet;
        self.place =
            0.5 * (feet[0] + feet[1]) - 0.5 * (stance.feet[0].ball.0 + stance.feet[1].ball.0);
    }

    /// The pose a fighter stands in until the AI takes it: its stance over
    /// its feet, alive with a small bounce and a slower sway, its fists by
    /// its head.
    pub(super) fn pose(&self) -> Pose {
        let mut pose = self.stance;
        let turn = 2.0 * PI * BOUNCE_HERTZ * self.clock;
        let (bounce, sway) = (libm::sin(turn), libm::sin(turn * 0.5));
        pose.hips.0 += self.place + BOUNCE_SWAY * sway;
        pose.hips.1 += BOUNCE_RISE * bounce;
        pose.lumbar += 0.004 * sway;
        pose.thorax += 0.008 * sway;
        pose.feet[1].pitch += 0.04 * bounce;
        for side in 0..2 {
            pose.feet[side].ball.0 = self.feet[side];
        }
        // The weight stays where the stance has it, however the sway bends
        // the trunk.
        profile::keep_the_weight(&mut pose, &self.stance);
        pose.fists = profile::guard_fists(Joints::of(&pose).head());
        pose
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
    /// The bones of its arm, each with how fast its piece went along that way
    /// as it landed, in pixels a second, and how fast it turned.
    arm: [(usize, f64, f64); 3],
    /// What the fist passes without touching.
    spares: Spared,
    /// The bone under the skin the fist touched (`World::fist_touch`), which
    /// its blow goes to and to no other.
    touched: usize,
    /// Once the pieces that bone moves are measured: the momentum the fist
    /// passes on, and how long it has been passing it.
    passing: Option<(f64, f64)>,
    /// How much of it the head has had so far, along the blow's way, by the blow
    /// and by the arm pressing on it (`count_contact_in_blows`).
    given: f64,
    /// What held the fist on what it struck (`hold_landed_fists`): over the
    /// substep under way, how fast it closed as the last pass began with what
    /// that pass took, and over the substeps before.
    held: f64,
    last: Option<(f64, f64)>,
    passes: u8,
    taken: f64,
}

/// A fighter's fist over the substep in which it touches the other's skin
/// (`World::sweep_to_a_touch`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Sweep {
    /// The fighter throwing it, the side of its punching arm, and that arm's
    /// hand.
    body: usize,
    side: Side,
    hand: usize,
    /// Its knuckles' way from where they touch to where they would go, and
    /// the way the hand points; and their whole way through the substep, for
    /// their speed.
    from: Vec2,
    to: Vec2,
    heading: Vec2,
    whole: Vec2,
    /// How far through the substep they touch, the place on the fist where
    /// they do, the bone under the skin there, and that skin's point, for the
    /// read-outs.
    touched_at: f64,
    at: Vec2,
    bone: usize,
    /// The weight behind it as it came, in the engine's unit of mass, and what
    /// has stopped it at the skin so far (`stop_fists_at_the_skin`).
    weight: Option<f64>,
    taken: f64,
    #[cfg(test)]
    point: usize,
}

/// How a landed fist met what it struck (`World::measure_fist_blow`), in the
/// engine's units: the momentum passed on to the pieces the struck bone
/// moves; and for the read-outs (`print_blow_ledger`), that bone, the weight
/// behind the fist, how fast the two closed, how far the blow's line passes
/// from those pieces' middle, the fist's way, and how hard the pieces are to
/// turn.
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
/// fighter that threw it; its knuckles' sweep through the substep from where
/// they touched the skin, from and to, and how fast, in metres a second; the
/// skin point it touched and its hand bone; and what its dent pressed
/// (`FistLanding::pressed`).
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LandingTrace {
    pub(super) body: usize,
    pub(super) from: Vec2,
    pub(super) to: Vec2,
    pub(super) speed: f64,
    pub(super) touch: usize,
    pub(super) hand: usize,
    pub(super) pressed: super::tools::Pressed,
    /// Its knuckles' whole way over the substep, and the way it points.
    pub(super) flew: Vec2,
    pub(super) heading: Vec2,
}

/// How a part of a body stands to another body's punches and limbs. Seen
/// from the side, two fighters' arms cross the same space on the screen
/// without meeting: a fighter's hands in its stance are held one each side
/// of the line a straight punch comes down, so the punch goes between them,
/// through the hands as the side view shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stands {
    /// In the way: a head, a trunk, a leg, or any part of a body that is
    /// not a side-view fighter.
    Body,
    /// A fighter's arm held beside it, out of the other's way.
    Beside,
    /// A fighter's arm throwing a punch, out or back.
    Striking,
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
/// of about half a turn flips from one side to the other: an ankle asked to
/// fold 194 degrees from its stance was aimed in one step from past one end
/// of its range to past the other, and its muscles swung the foot through
/// the whole range and on until the ankle slipped, 53 degrees past
/// (`self_harm::print_self_harm`, pairs, seed 9).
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
    /// Gives body `body` what moves a side-view fighter, standing in its
    /// stance.
    pub(super) fn give_mover(&mut self, body: usize) {
        if let Some(state) = self.bodies.get_mut(body) {
            let stance = state.fighter.as_ref().map(|rig| rig.stance.pose());
            state.mover = stance.map(Mover::new);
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
        match fighter::arm_of_sheet(sheet) {
            None => Stands::Body,
            Some(side) if mover.strike.is_some_and(|strike| strike.hand == side) => {
                Stands::Striking
            }
            Some(_) => Stands::Beside,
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
    /// screen; an arm that began to punch while it lay across a part of the
    /// other fighter was all at once deep inside what it now met, and was
    /// thrown out of it: a jab set off with its arm across a forearm held up
    /// in its way pressed that forearm with a thousand newtons within a step,
    /// its flesh pulled 10 cm off the bone, and its skin split.
    ///
    /// Two parts lie across each other once a bone of one comes nearer a
    /// bone of the other than three quarters of the flesh both carry
    /// (`PASSING_DEPTH`), and are clear of each other again once none is
    /// nearer than all of it. Counted as across each other from where their
    /// skins only touch, a jab thrown from the nearest two fighters stand,
    /// its fist a hand's breadth from what was in front of it, passed that
    /// and landed behind it (4 of 46 jabs).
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

    /// Notes, as a substep has moved them, which arms have slid past the other
    /// fighter's head or neck (`Materials::arms_slide_past`): a forearm and fist
    /// whose punch has landed and whose wrist lies inside the outline of the
    /// other's skin, above the foot of the neck. A head is no wider than two
    /// fists, and an arm seen from the side inside it is beside it; the two go
    /// on passing each other until they are clear (`note_passing_parts`). Held
    /// to be in it, an arm that a head came forward over had its skin pushed
    /// back out through the face, 3 to 4 cm up the arm within a step, while the
    /// fist went on: it tore behind the fist 79 times in 128 random fights, 64
    /// of them at the skull (2026-12-26). The blow itself is the fist's to give,
    /// and is given (`land_fist_blows`).
    pub(super) fn note_arms_slid_past(&mut self) {
        if !self.materials.arms_slide_past {
            return;
        }
        // Each fighter's arms whose punches have landed, by the wrist; and each
        // one's neck, and the part of it that its head and neck are of.
        let mut landed: Vec<((u8, u8), Vec2)> = Vec::new();
        let mut heads: Vec<((u8, u8), Vec2, Vec2)> = Vec::new();
        for (body, state) in self.bodies.iter().enumerate() {
            let Some(rig) = &state.fighter else {
                continue;
            };
            let neck = self.bones[rig.cervical];
            heads.push(((body as u8, neck.sheet), neck.a, neck.b));
            for side in Side::BOTH {
                let hand = self.bones[rig.hands[side.index()]];
                if self.punch_landed(body, hand.limb) {
                    landed.push(((body as u8, hand.sheet), hand.a));
                }
            }
        }
        for (arm, wrist) in landed {
            for &(head, foot, top) in &heads {
                let above = dot(subtract(wrist, foot), subtract(top, foot)) > 0.0;
                if head.0 == arm.0 || !above || self.passing(arm, head) {
                    continue;
                }
                let within = self.outlines.iter().any(|outline| {
                    let first = &self.points[outline.points()[0]];
                    let skin = first.layer == TissueLayer::Skin;
                    let places = outline.points().iter();
                    skin && first.part() == head
                        && shaped_bones::inside(
                            &places
                                .map(|&point| self.points[point].position)
                                .collect::<Vec<Vec2>>(),
                            wrist,
                        )
                });
                if within {
                    let pair = if arm <= head {
                        [arm, head]
                    } else {
                        [head, arm]
                    };
                    self.passing_parts.push(pair);
                }
            }
        }
    }

    /// Whether two parts of two fighters that met as the step began have slid
    /// past each other since (`note_arms_slid_past`).
    pub(super) fn slid_past(&self, a: &Point, b: &Point) -> bool {
        self.materials.arms_slide_past && self.passing(a.part(), b.part())
    }

    /// What a fist fighter `body` throws with the arm on `side` leaves
    /// alone as it lands: its own body, the other bodies' arms, and whatever
    /// that arm's forearm and hand are passing already
    /// (`note_passing_parts`).
    fn fist_spares(&self, body: usize, side: Side) -> Spared {
        let mut spared = Spared::body(body as u8);
        let fist = (body as u8, fighter::forearm_sheet(side));
        for other in (0..self.bodies.len()).filter(|&other| other != body) {
            for sheet in 0..fighter::SHEETS as u8 {
                if matches!(
                    self.stands(other as u8, sheet),
                    Stands::Beside | Stands::Striking
                ) || self.passing(fist, (other as u8, sheet))
                {
                    spared = spared.and_sheet(other as u8, sheet);
                }
            }
        }
        spared
    }

    /// What side-view fighter `body` is doing, in a line, for the tools:
    /// where its hips are, how its feet stand, whether it is down, and its
    /// punch.
    #[cfg(test)]
    pub(super) fn mover_line(&self, body: usize) -> String {
        let Some((frame, state)) = self.fighter_frame(body).zip(self.bodies.get(body)) else {
            return String::from("no fighter");
        };
        let (Some(rig), Some(mover)) = (&state.fighter, &state.mover) else {
            return String::from("no fighter");
        };
        let hips = self.bones[rig.pelvis].b;
        let feet = rig.feet.map(|foot| {
            if self.foot_on_floor(foot) {
                "on the floor"
            } else {
                "off the floor"
            }
        });
        let strike = mover.strike.map_or(String::from("no punch"), |strike| {
            format!(
                "{:?} hand's punch {:.3} s old, landed {:?}, turned {:?}",
                strike.hand, strike.age, strike.landed, strike.turned,
            )
        });
        format!(
            "hips at ({:.0}, {:.0}), {:.2} body heights up; lead foot {}, rear foot {}; place {:+.3}{}; {strike}",
            hips.x,
            hips.y,
            frame.own(hips).1,
            feet[0],
            feet[1],
            mover.place,
            mover
                .down
                .as_ref()
                .map_or(String::new(), |down| format!(", {}", down.describe())),
        )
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

    /// Where side-view fighter `body` stands across the world, in pixels: by
    /// where its feet stand (`Mover::stands_on`), so that a lean or a blow
    /// moves its hips about that place without moving the place. For a
    /// game's own rules about where fighters may stand, such as a ring's
    /// edge, and for how far apart two fighters stand.
    pub fn fighter_stands(&self, body: usize) -> Option<f64> {
        let frame = self.fighter_frame(body)?;
        let mover = self.bodies.get(body)?.mover.as_ref()?;
        Some(frame.stand.x + frame.facing * mover.place * frame.height)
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
                        && matches!(self.bones[bone].part, BonePart::Rib | BonePart::Breastbone))
            })
            .collect();
        if self.shove_on_skeleton(&trunk, newton_seconds, dt) {
            return;
        }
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

    /// Whether side-view fighter `body` is down: fallen, or knocked out
    /// ([`World::knocked_out`]), from the moment it goes down until it stands
    /// on its feet again (`Mover::down`, `rise.rs`). A fighter down makes no
    /// moves and the other throws no punch at it, for a game's own rules
    /// about a knockdown and its count.
    pub fn fighter_fallen(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .is_some_and(|mover| mover.down.is_some())
    }

    /// Tells body `body`, a side-view fighter, to make a move: a jab, a
    /// cross, or a step, which its AI then makes (`World::command_ai`); or
    /// shoves it, unless it is down. Other bodies take no notice.
    pub fn command(&mut self, body: usize, made: Move) {
        let Move::Shoved(newton_seconds) = made else {
            self.command_ai(body, made);
            return;
        };
        if let Some(mover) = self
            .bodies
            .get_mut(body)
            .and_then(|state| state.mover.as_mut())
            .filter(|mover| mover.down.is_none())
        {
            mover.shoved = Some((f64::from(newton_seconds), 0.0));
        }
    }

    /// Moves every side-view fighter on by a step `dt` long: a shove pushes
    /// it, its punch goes on, it goes down once its hips sink to the floor
    /// and is up again once it stands, and its joints, hips, and feet are
    /// aimed as its AI has them, or in its stance until the AI takes it.
    pub(super) fn drive_movers(&mut self, dt: f64) {
        for body in 0..self.bodies.len() {
            let (Some(frame), Some(rig)) =
                (self.fighter_frame(body), self.bodies[body].fighter.clone())
            else {
                continue;
            };
            let Some(mut mover) = self.bodies[body].mover.take() else {
                continue;
            };
            mover.clock += dt;
            // A shove from outside pushes the trunk, a share each step.
            if let Some((newton_seconds, age)) = mover.shoved {
                let share = newton_seconds * dt.min(SHOVE_SECONDS - age).max(0.0) / SHOVE_SECONDS;
                self.shove_trunk(body, &rig, -frame.facing * share, dt);
                mover.shoved =
                    Some((newton_seconds, age + dt)).filter(|_| age + dt < SHOVE_SECONDS);
            }
            let hips_up = self
                .bones
                .get(rig.pelvis)
                .map_or(f64::INFINITY, |pelvis| frame.own(pelvis.b).1);
            if mover.down.is_none() && hips_up < FALLEN_HIPS {
                mover.go_down(Down::fell());
            }
            if let Some(strike) = &mut mover.strike {
                strike.age += dt;
                let arm = match strike.hand {
                    Side::Lead => Limb::LeftArm,
                    Side::Rear => Limb::RightArm,
                };
                if strike.done() || self.limp(body, arm) {
                    mover.strike = None;
                } else if strike.followed_through() {
                    strike.turn_back();
                }
            }
            if let Some(down) = &mut mover.down {
                // Down for the fight's rules until it stands, its AI goes on
                // moving it, with no hold on its hips; limp only while
                // knocked out, and its joints let be until its AI first acts.
                down.wakes(dt);
                let limp = down.limp_now();
                if !limp {
                    // Come to, if it was knocked out: its muscles are its own
                    // again (`World::knocked_out`).
                    self.bodies[body].head.knocked_out = false;
                }
                if limp || mover.driven.is_none() {
                    self.let_fallen_joints_be(&rig);
                    self.let_shoulders_be(body);
                    self.bodies[body].mover = Some(mover);
                    continue;
                }
                let (low, high) = self.chest_ends(&rig);
                let chest = super::reading::lean_up(frame.own(low), frame.own(high));
                let clear = self
                    .fighter_low_point(body)
                    .map_or(0.0, |low| (self.floor_y - low) / frame.height);
                if down.is_up(mover.stance.hips.1 - hips_up, chest.abs(), clear, dt) {
                    mover.down = None;
                }
            }
            let pose = mover
                .driven
                .map_or_else(|| mover.pose(), |driven| driven.pose);
            let joints = Joints::of(&pose);
            self.aim_joints(body, &rig, &frame, &mut mover, &joints, dt);
            if mover.driven.is_some() {
                self.stand_feet_where_put(&rig);
            } else {
                self.carry_hips(&rig, &frame, &mut mover, &joints, dt);
                self.stand_feet_in_the_stance(&rig, &frame, &joints);
            }
            self.bodies[body].mover = Some(mover);
        }
    }

    /// Aims each of the fighter's joints where `joints` has it turned, and as
    /// much further as its AI turns it, and slides its shoulders across its
    /// chest. A fighter whose muscles keep within its joints' ranges
    /// (`Rig::aims_within_ranges`) has each joint aimed within its range
    /// (`into_range`) wherever `joints` puts it.
    fn aim_joints(
        &mut self,
        body: usize,
        rig: &fighter::Rig,
        frame: &Frame,
        mover: &mut Mover,
        joints: &Joints,
        dt: f64,
    ) {
        let asked = joints.directions();
        let built = Joints::of(&mover.stance);
        let stood = built.directions();
        let within = rig.aims_within_ranges();
        let mut turns = [0.0; 16];
        let mut before_lag = [0.0; 16];
        for (place, &hinge) in Hinge::ALL.iter().enumerate() {
            // The window's angles run the other way from the figure's for
            // a fighter facing right, and the same way for its mirror image.
            let mut turn = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
            // A fighter whose muscles keep within its joints' ranges is asked
            // for the turn within the range, or for the range's nearer end
            // (`into_range`).
            let range = within
                .then(|| self.bone_joints.get(rig.hinges[place]))
                .flatten()
                .map(|joint| turn_range(joint, frame.facing));
            if let Some(range) = range {
                turn = into_range(turn, range);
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
            before_lag[place] = turn;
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
        mover.asked_turns = Some(before_lag);
        // The toes of a whole foot pressed or lifted by their own muscles
        // (`feet.rs`).
        for side in Side::BOTH {
            let limb = match side {
                Side::Lead => Limb::LeftLeg,
                Side::Rear => Limb::RightLeg,
            };
            let asked = match &mover.driven {
                Some(driven) if !self.limp(body, limb) => driven.toes[side.index()],
                _ => 0.0,
            };
            for hold in &mut self.foot_holds {
                if let (true, Some(toes)) =
                    (hold.bone == rig.feet[side.index()], hold.toes.as_mut())
                {
                    toes.asked = asked;
                }
            }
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
        let slides = Side::BOTH.map(|side| {
            let s = side.index();
            let slid = trunk.map_or_else(
                || {
                    (joints.shoulder[s].0 - joints.square_shoulder().0) * joints.chest_forward().0
                        + (joints.shoulder[s].1 - joints.square_shoulder().1)
                            * joints.chest_forward().1
                },
                |trunk| trunk.shoulders[s],
            );
            slid - stance.shoulders[s]
        });
        // Those with muscles go there as these push them (`shoulders.rs`).
        let [lead, rear] = slides;
        let blades = trunk.map_or([0.5 * (lead + rear); 2], |trunk| trunk.blades);
        let turned = 0.5 * ((lead - blades[0]) - (rear - blades[1]));
        let aimed = self.aim_shoulders(body, turned, blades);
        for side in Side::BOTH.into_iter().filter(|_| !aimed) {
            let s = side.index();
            let by = slides[s] * frame.height;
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

    /// Stands each of a fighter's feet as its stance has it: the ball stays
    /// where the floor holds it, and the heel rises and falls about it as the
    /// pose pitches the foot.
    fn stand_feet_in_the_stance(&mut self, rig: &fighter::Rig, frame: &Frame, joints: &Joints) {
        for side in 0..2 {
            let (heel, ball) = (
                frame.world(joints.heel[side]),
                frame.world(joints.ball[side]),
            );
            for hold in &mut self.foot_holds {
                if hold.bone != rig.feet[side] {
                    continue;
                }
                if hold.toes.is_some() {
                    // The ball of a whole foot rests as high as its pressed
                    // pad holds it, whatever the pose pitches the foot by, its
                    // toes flat before it (`feet.rs`).
                    let [heel, ball, _] = profile::whole_foot(joints, profile::Side::BOTH[side])
                        .map(|place| frame.world(place));
                    hold.planted[1].y = self.floor_y - self.bones[hold.bone].sole;
                    hold.planted[0] = add(hold.planted[1], subtract(heel, ball));
                    continue;
                }
                hold.planted[1].y = ball.y;
                hold.planted[0] = add(hold.planted[1], subtract(heel, ball));
            }
        }
    }

    /// Has each end of the feet of a fighter its AI moves stand where it
    /// came down: only the height at which the floor bears it is kept, its
    /// sole's, and where it stands along the floor is the floor's hold's
    /// alone to change, as it lifts or slips (`World::solve_foot_holds`).
    /// Set down again every step where a pose would have its heel, the heel
    /// of a foot standing on it alone was set a couple of centimetres ahead
    /// of itself each time, so the floor pulled the foot on like a moving
    /// walkway: a fighter on its rear foot slid up to 84 cm forward in 1.5 s
    /// (2026-12-20).
    fn stand_feet_where_put(&mut self, rig: &fighter::Rig) {
        for hold in &mut self.foot_holds {
            if !rig.feet.contains(&hold.bone) {
                continue;
            }
            let sole = self.floor_y - self.bones[hold.bone].sole;
            hold.planted[0].y = sole - hold.heel_rest;
            hold.planted[1].y = sole;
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
    /// (`World::cannot_land`); once it has, it is a limb in the other's
    /// way like any other (`clash.rs`), so it cannot sink into what it hit.
    /// Left to its knuckles alone while it followed through, a fist drove on
    /// into the head it had struck and dragged the skin of the face until it
    /// split.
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

    /// Whether the fist on `hand` cannot land on what it meets over the substep
    /// `h` long, going too slowly (`LANDING_SPEED`) or not the way it points,
    /// and so presses on it as any limb does: a contact that is no hit is still
    /// a contact. Left to its knuckles, which then never landed, a cross
    /// setting off against a forehead that came forward into it pressed the
    /// skin in 3 px, down past the skull's outline, and bone showed through
    /// whole skin (2026-12-22). So did a cross bent up at the wrist that came
    /// forward and down over the top of a head at 2.3 m/s, its flesh pressed off
    /// the hand's bone by the skull (2026-12-24).
    pub(super) fn cannot_land(&self, hand: &BoneSegment, h: f64) -> bool {
        let (from, to, heading) = self.knuckles_swept(hand, Vec2 { x: 1.0, y: 0.0 });
        self.no_landing(subtract(to, from), heading, h)
    }

    /// Whether knuckles that went `sweep` in `h` seconds, the hand pointing
    /// `heading`, land on nothing.
    fn no_landing(&self, sweep: Vec2, heading: Vec2, h: f64) -> bool {
        dot(sweep, heading) <= 0.0 || self.swept_speed(sweep, h) <= LANDING_SPEED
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
    /// landed and is not yet over.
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

    /// A fighter's punch, its arm pressed hard by the other fighter's limb
    /// (`clash.rs`), turns back from where it got: its bone `bone` was met by
    /// the other's bone `by`, as `measure`'s `value` crossed its `limit`,
    /// which the journal keeps.
    pub(super) fn block_punch(
        &mut self,
        bone: usize,
        by: usize,
        measure: Measure,
        value: f64,
        limit: f64,
    ) {
        let segment = self.bones[bone];
        let (body, limb) = (segment.body as usize, segment.limb);
        if !self.striking(body, limb) {
            return;
        }
        self.turn_strike_back(body, limb);
        self.note(
            EventKind::PunchTurnedBack,
            Subject::Bone(bone),
            lerp(segment.a, segment.b, 0.5),
            Some(Actor::Bone(by)),
            measure,
            value,
            limit,
        );
    }

    /// A blow of `blow`, in the units of a bone's strength, landed by the
    /// fist whose hand's bone is `hand` the way `toward` presses back on that
    /// hand as hard: it bends the hand's bone as far as it presses across
    /// it, and breaks it past its strength, as a punch on a skull can break
    /// a bare-knuckle fighter's hand.
    fn load_puncher_hand(&mut self, hand: usize, blow: f64, toward: Vec2) {
        let back = scale(toward, -1.0);
        let (share, at) = self.break_share(hand, 0.8, 1.0, back);
        let load = blow * share;
        let mut bone = self.bones[hand];
        bone.bear_break_load(load, at, back, Actor::Tool);
        self.debug.max_bone_load = self.debug.max_bone_load.max(load);
        let breaks = self.can_fracture_bone(bone) && bone.break_load > bone.fracture_impulse;
        self.bones[hand] = bone;
        if breaks {
            self.fracture_bone(hand, bone.break_t, back, load);
        }
    }

    /// Body `body`'s punch with `limb`, a fighter's, turns back
    /// (`World::block_punch`).
    fn turn_strike_back(&mut self, body: usize, limb: Limb) {
        let Some(side) = side_of(limb) else {
            return;
        };
        if let Some(strike) = self
            .bodies
            .get_mut(body)
            .and_then(|state| state.mover.as_mut())
            .and_then(|mover| mover.strike.as_mut())
            .filter(|strike| strike.hand == side)
        {
            strike.turn_back();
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

    /// Each fighter's fist on its way out lands on the other fighter once it
    /// touches its skin, over a substep `h` long, `share` of the step: its
    /// knuckles dent and hurt what they meet as the bare fist's do
    /// (`World::land_fist`), the force they land with presses its own hand,
    /// and its blow goes to the bone under the skin it touched, over the
    /// substeps after (`land_fist_blows`), taken from its arm. A punch counts,
    /// and moves or hurts what it meets, only where the fist is seen to touch
    /// (the user's rule of 2026-12-15), and the step's frame shows the moment
    /// it does (`World::blend_motion`). Every fist's sweep is worked out
    /// before any lands, so that no fist lands first.
    pub(super) fn land_strikes(&mut self, h: f64, share: f64) {
        if self.bodies.len() < 2 {
            return;
        }
        let sweeps: Vec<Sweep> = if trying("at_skin") {
            std::mem::take(&mut self.fist_sweeps)
        } else {
            (0..self.bodies.len())
                .filter_map(|body| self.sweep_to_a_touch(body, h))
                .collect()
        };
        #[cfg(test)]
        for sweep in &sweeps {
            let speed = self.swept_speed(sweep.whole, h);
            self.touches_traced.push((sweep.body, sweep.point, speed));
        }
        // Where everything stood as a fist touched the skin, before its
        // landing pushed anything, is what the step's frame shows. When both
        // fighters' fists land in one step, the later touch is the next
        // step's frame: shown the first alone, 2 punches in 219 were drawn no
        // nearer than 0.8 cm from the face they hit (2026-12-21,
        // `print_landings_seen`).
        let mut touches: Vec<f64> = sweeps.iter().map(|sweep| sweep.touched_at).collect();
        touches.sort_by(f64::total_cmp);
        for touched_at in touches {
            let mut moment = super::motion::MotionSnapshot::default();
            self.capture_motion_within_substep(touched_at, &mut moment);
            self.add_moment_to_path(self.through_step(touched_at, share), &moment);
            if self.impact.is_none() {
                self.impact = Some(moment);
            } else {
                self.impact_next = Some(moment);
            }
        }
        let dent = Dent {
            sink: FIST_SINKS_METRES * 1000.0 / self.mm_per_px(),
            share,
        };
        let landings: Vec<FistLanding> = sweeps
            .iter()
            .map(|sweep| {
                self.land_fist(
                    ThrownFist {
                        spares: self.fist_spares(sweep.body, sweep.side),
                        weight: punch_weight(sweep.side),
                        from: sweep.from,
                        to: sweep.to,
                        heading: sweep.heading,
                        dent,
                    },
                    h,
                )
            })
            .collect();
        for (sweep, landing) in sweeps.into_iter().zip(landings) {
            let Sweep {
                body,
                side,
                touched_at,
                ..
            } = sweep;
            if landing.blow > 0.0 {
                self.load_puncher_hand(sweep.hand, landing.blow, landing.blow_normal);
            }
            // The fist and what it struck go on together, as far as the
            // weight behind the fist carries them (`land_fist_blows`), along
            // its whole sweep: what is left of it from where it touched the
            // skin is nothing at the very end of a substep, and the way was
            // then the way the hand points, 28 degrees off its flight on
            // average in 4 landings of 10 and 50 and more in some, with half
            // the arm's momentum lost to it (2026-12-21).
            let way = normalized(sweep.whole, sweep.heading);
            let fist_speed = hypot(sweep.whole.x, sweep.whole.y) / h.max(EPSILON);
            let mass = sweep
                .weight
                .or_else(|| self.weight_behind_fist(body, side, sweep.hand, way, fist_speed, h))
                .unwrap_or_else(|| {
                    tools::tool_mass_kg(ToolMode::Fist) * punch_weight(side) / KG_PER_MASS
                });
            self.fist_blows.push(FistBlow {
                body,
                side,
                hand: sweep.hand,
                at: sweep.at,
                heading: way,
                speed: fist_speed,
                mass,
                arm: self.arm_goes(body, side, way, h),
                spares: self.fist_spares(body, side),
                touched: sweep.bone,
                passing: None,
                given: 0.0,
                held: 0.0,
                last: None,
                passes: 0,
                taken: sweep.taken,
            });
            let speed = self.swept_speed(sweep.whole, h);
            self.note(
                EventKind::PunchTurnedBack,
                Subject::Bone(sweep.hand),
                sweep.to,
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
                from: sweep.from,
                to: sweep.to,
                speed,
                touch: sweep.point,
                hand: sweep.hand,
                pressed: landing.pressed,
                flew: sweep.whole,
                heading: sweep.heading,
            });
            let on = self.bones[sweep.bone].body as usize;
            let struck = self.part_of_fighter(on, sweep.bone);
            self.landed_punches.push(LandedPunch {
                by: body,
                kind: punch_kind(side),
                on,
                struck,
                speed,
                weight: mass * KG_PER_MASS,
                at: self.through_step(touched_at, share),
            });
            // How hard it turns the head decides whether it rocks the fighter
            // (`rocked.rs`).
            if struck == Struck::Head {
                self.watch_blow(on);
            }
        }
    }

    /// Each fighter's fist on its way out that touches the other's skin within the
    /// substep `h` long just solved is stopped there, before the substep ends: it
    /// goes on past the touch only as far as the flesh gives (`FACE_GIVES_METRES`),
    /// and the arm behind it is stopped through its joints. How it came is kept
    /// for its landing (`land_strikes`).
    pub(super) fn stop_fists_at_the_skin(&mut self, h: f64) {
        self.fist_sweeps.clear();
        if self.bodies.len() < 2 || !trying("at_skin") {
            return;
        }
        let mut sweeps: Vec<Sweep> = (0..self.bodies.len())
            .filter_map(|body| self.sweep_to_a_touch(body, h))
            .collect();
        for sweep in &mut sweeps {
            let way = normalized(sweep.whole, sweep.heading);
            let speed = hypot(sweep.whole.x, sweep.whole.y) / h.max(EPSILON);
            sweep.weight =
                self.weight_behind_fist(sweep.body, sweep.side, sweep.hand, way, speed, h);
        }
        // How fast each closes on what it touches, and may still.
        let give = FACE_GIVES_METRES * 1000.0 / self.mm_per_px();
        let mut going: Vec<Option<(BonePiece, Vec2, f64, f64, Option<(f64, f64)>)>> = sweeps
            .iter()
            .map(|sweep| {
                if !self.on_skeleton(sweep.hand) {
                    return None;
                }
                let hand = self.bone_pieces.get(sweep.hand).cloned().flatten()?;
                let way = normalized(sweep.whole, sweep.heading);
                let closing = self.fist_closes(sweep.hand, sweep.bone, way, h);
                let may = closing * sweep.touched_at + give / h;
                (closing > may).then_some((hand, way, closing, may, None))
            })
            .collect();
        if going.iter().all(Option::is_none) {
            self.fist_sweeps = sweeps;
            return;
        }
        for _ in 0..AT_THE_SKIN_PASSES {
            for (sweep, stopped) in sweeps.iter_mut().zip(&mut going) {
                let Some((hand, way, _, may, last)) = stopped else {
                    continue;
                };
                let closing = self.fist_closes(sweep.hand, sweep.bone, *way, h);
                let lever = subtract(self.bones[sweep.hand].previous_b, hand.centre);
                let arm = cross(lever, *way);
                let own = 1.0 / hand.mass + arm * arm / hand.inertia;
                let gives = match *last {
                    Some((was, took)) if took > EPSILON => {
                        ((was - closing) / took).clamp(0.1 * own, own)
                    }
                    _ => own,
                };
                let taken = (sweep.taken + (closing - *may) / gives).max(0.0);
                let takes = taken - sweep.taken;
                sweep.taken = taken;
                *last = Some((closing, takes));
                self.push_piece(hand, lever, scale(*way, -takes), h);
            }
            self.solve_skeletons(h);
        }
        // Slowed, each touches later in the substep.
        for (sweep, stopped) in sweeps.iter_mut().zip(&going) {
            if let Some((_, way, came, _, _)) = stopped {
                let closing = self.fist_closes(sweep.hand, sweep.bone, *way, h);
                if closing > EPSILON {
                    sweep.touched_at = (sweep.touched_at * came / closing).min(1.0);
                }
            }
        }
        self.fist_sweeps = sweeps;
    }

    /// How fast the knuckles of hand `hand` close along `way` on the place of bone
    /// `struck` they are at, in pixels a second, over the substep `h` long.
    fn fist_closes(&self, hand: usize, struck: usize, way: Vec2, h: f64) -> f64 {
        let at = self.bones[hand].previous_b;
        dot(
            subtract(self.speed_at(hand, at, h), self.speed_at(struck, at, h)),
            way,
        )
    }

    /// How far through the step a fist touched that did so `touched_at` of the
    /// way through this substep, itself `share` of the step: a hair before the
    /// substep's end at the latest, since by its end the landing has pressed
    /// what the fist met.
    fn through_step(&self, touched_at: f64, share: f64) -> f64 {
        self.solver_progress - (1.0 - touched_at).max(1.0e-3) * share
    }

    /// The sweep of side-view fighter `body`'s fist on its way out over the
    /// substep `h` long, if it first touches the other fighter's skin in it
    /// (`World::fist_touch`). A fist lands once: after that it is a limb
    /// pressed against what it hit (`fist_in_flight`). Landing again on every
    /// step it followed through, the knuckles dragged the skin of the face
    /// until it split (15 of 42 crosses). A fist pushed backward lands on
    /// nothing, nor does one going too slowly (`cannot_land`).
    fn sweep_to_a_touch(&self, body: usize, h: f64) -> Option<Sweep> {
        let state = &self.bodies[body];
        let (rig, mover) = (state.fighter.as_ref()?, state.mover.as_ref()?);
        let side = mover
            .strike
            .as_ref()
            .filter(|strike| strike.going_out() && strike.landed.is_none())?
            .hand;
        let hand = rig.hands[side.index()];
        let bone = self.bones.get(hand).filter(|bone| !bone.splinter)?;
        let facing = Vec2 {
            x: if state.mirrored { -1.0 } else { 1.0 },
            y: 0.0,
        };
        let (from, to, heading) = self.knuckles_swept(bone, facing);
        let whole = subtract(to, from);
        if self.no_landing(whole, heading, h) {
            return None;
        }
        let (touched_at, point, at) =
            self.fist_touch(hand, self.fist_spares(body, side), from, to, heading)?;
        let bone = self.point_holds[point].posture.bones[0];
        (bone != MISSING_BONE).then(|| Sweep {
            body,
            side,
            hand,
            from: lerp(from, to, touched_at),
            to,
            heading,
            whole,
            touched_at,
            at,
            bone,
            weight: None,
            taken: 0.0,
            #[cfg(test)]
            point,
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
    /// whose hand is `hand`, landing at `speed` pixels a second along `way` as
    /// a substep `h` long ends, in the engine's unit of mass: the momentum the
    /// upper arm, the forearm and the hand carry along `way`, each bone with
    /// its flesh (`bone_pieces`) at the speed its middle went through the
    /// substep, over the fist's speed. A top boxer's cross gave a free target
    /// as heavy as a head 18.6 N s and the arm alone lost it, 19.5 N s (Nakano
    /// et al. 2008), the upper arm 40% of it, the forearm 35% and the fist 20%
    /// (Nakano et al. 2014); a palm strike lands with half a fist's weight
    /// behind it, at a faster hand (Adamec et al. 2020). No less than the
    /// hand's own weight, which lands with the knuckles, and no more than the
    /// whole arm's.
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

    /// Each bone of the arm on `side` of fighter `body`, how fast the middle of
    /// its piece went along `way` over the substep `h` long, in pixels a second,
    /// and how fast it turned.
    fn arm_goes(&self, body: usize, side: Side, way: Vec2, h: f64) -> [(usize, f64, f64); 3] {
        let mut goes = [(usize::MAX, 0.0, 0.0); 3];
        for (slot, index) in goes.iter_mut().zip(self.arm_bones(body, side)) {
            let Some(piece) = self.bone_pieces.get(index).cloned().flatten() else {
                continue;
            };
            let bone = self.bones[index];
            let (speed_a, speed_b) = (
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            );
            let along = subtract(bone.previous_b, bone.previous_a);
            let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
            let middle = add(
                speed_a,
                scale(perpendicular(subtract(piece.centre, bone.previous_a)), spin),
            );
            *slot = (index, dot(middle, way), spin);
        }
        goes
    }

    /// Whether a blow of the fighter's punching arm `limb` is still passing to
    /// what it hit (`land_fist_blows`).
    pub(super) fn blow_passing(&self, body: usize, limb: Limb) -> bool {
        side_of(limb).is_some_and(|side| {
            (self.fist_blows.iter()).any(|blow| blow.body == body && blow.side == side)
        })
    }

    /// The arm that threw the blow `blow` gives up `impulse` of what it
    /// carried along the punch, over the substep `h` long: each part of it
    /// the same share of its own. False, and nothing done, for an arm that
    /// carried less.
    fn slow_fighter_arm(&mut self, blow: &FistBlow, impulse: f64, h: f64) -> bool {
        let pieces: Vec<(BonePiece, f64, f64)> = (blow.arm.iter())
            .filter_map(|&(bone, along, spin)| {
                Some((self.bone_pieces.get(bone)?.clone()?, along, spin))
            })
            .collect();
        let carried: f64 = pieces
            .iter()
            .map(|(piece, along, _)| piece.mass * along)
            .sum();
        let (total, _) = blow.passing.unwrap_or_default();
        if pieces.len() < 3 || total > carried || !self.on_skeleton(blow.hand) {
            return false;
        }
        let share = impulse / carried;
        for (piece, along, spin) in &pieces {
            let push = scale(blow.heading, -share * piece.mass * along);
            self.push_piece(piece, Vec2::default(), push, h);
            self.turn_piece(piece, -share * piece.inertia * spin, h);
        }
        true
    }

    /// The arm that threw the blow `blow` gives up `impulse` along the punch over
    /// the substep `h` long: the hand what stops it on what it struck, which has
    /// just been given as much, and the forearm and the upper arm behind it, which
    /// go on toward it, the rest, each its share of what it still carries there.
    /// False, and nothing done, where they carry nothing.
    fn stop_fist_first(&mut self, blow: &FistBlow, impulse: f64, h: f64) -> bool {
        if !self.on_skeleton(blow.hand) {
            return false;
        }
        let Some(struck) = self.bone_pieces.get(blow.touched).cloned().flatten() else {
            return false;
        };
        let at = self.bones[blow.hand].previous_b;
        // How fast the place struck goes along the punch now.
        let going = |world: &World, bone: usize, place: Vec2| {
            let bone = world.bones[bone];
            let (speed_a, speed_b) = (
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            );
            let along = subtract(bone.previous_b, bone.previous_a);
            let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
            let speed = add(
                speed_a,
                scale(perpendicular(subtract(place, bone.previous_a)), spin),
            );
            dot(speed, blow.heading)
        };
        let gone = going(self, struck.bone, at);
        // What each part of the arm carries toward it, the hand's first.
        let parts: Vec<(BonePiece, f64)> = (self.arm_bones(blow.body, blow.side).into_iter().rev())
            .filter_map(|bone| {
                let piece = self.bone_pieces.get(bone)?.clone()?;
                let place = if bone == blow.hand { at } else { piece.centre };
                let carried = piece.mass * (going(self, bone, place) - gone).max(0.0);
                Some((piece, carried))
            })
            .collect();
        let behind: f64 = parts.iter().skip(1).map(|(_, carried)| carried).sum();
        if parts.len() < 3 || behind <= EPSILON {
            return false;
        }
        let by_hand = impulse.min(parts[0].1);
        let rest = impulse - by_hand;
        for (place, (piece, carried)) in parts.iter().enumerate() {
            let (gives, lever) = if place == 0 {
                (by_hand, subtract(at, piece.centre))
            } else {
                (rest * carried / behind, Vec2::default())
            };
            if gives > 0.0 {
                self.push_piece(piece, lever, scale(blow.heading, -gives), h);
            }
        }
        true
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

    /// How much momentum the blow `blow` has to pass on, as the substep `h`
    /// long begins: what leaves the fist and the bone under the skin it
    /// touched, with that bone's flesh as one piece (`sides.rs`), going on
    /// together along the fist's way. None if that bone cannot take it, or
    /// already goes that way as fast.
    fn measure_fist_blow(&self, blow: &FistBlow, h: f64) -> Option<BlowMet> {
        let bone = self.bones[blow.touched];
        if bone.body as usize == blow.body
            || blow.spares.holds(bone.body, bone.sheet)
            || bone.pinned
            || bone.splinter
            || bone.flesh <= 0.0
        {
            return None;
        }
        let piece = self.bone_pieces.get(blow.touched)?.as_ref()?;
        // How fast the struck place is already moving the fist's way.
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
        // How hard the piece is to move at that place, that way.
        let arm = cross(subtract(blow.at, piece.centre), blow.heading);
        let struck_inverse = 1.0 / piece.mass + arm * arm / piece.inertia;
        let impulse = closing.max(0.0) / (1.0 / blow.mass + struck_inverse);
        (impulse > 0.0).then_some(BlowMet {
            struck: blow.touched,
            weight: blow.mass,
            closing,
            impulse,
            lever: arm,
            heading: blow.heading,
            inertia: piece.inertia,
        })
    }

    /// Each fist a fighter has landed shares its momentum with what it
    /// landed on: the bone under the skin it touched, with its flesh, as one
    /// piece (`sides.rs`). The two go on together along the fist's way, as
    /// two bodies that meet and do not bounce do, the fist counting as the
    /// weight its arm puts behind it (`weight_behind_fist`). The fist's own
    /// landing (`land_fist`) bruises, splits, and breaks what it strikes and
    /// dents the flesh under the knuckles; this moves it, and takes what it
    /// gives from the arm that threw the fist. It passes as a punch's force
    /// does, rising and falling as half a sine wave over `BLOW_SECONDS`:
    /// given all at once, in one substep, it moved the head off faster than
    /// the flesh between head and neck could follow, and split the skin
    /// there; given evenly over the 30 ms the fist stays in contact, it
    /// jolted the head eight times more gently than a punch does. `h` is the
    /// substep it happens in.
    pub(super) fn land_fist_blows(&mut self, h: f64) {
        if self.fist_blows.is_empty() {
            return;
        }
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            if blow.passing.is_none() {
                let Some(met) = self.measure_fist_blow(blow, h) else {
                    continue;
                };
                blow.passing = Some((met.impulse, 0.0));
                #[cfg(test)]
                self.blows_met.push((blow.body, met));
            }
            let Some((total, age)) = blow.passing else {
                continue;
            };
            blow.taken += std::mem::take(&mut blow.held);
            blow.last = None;
            blow.passes = 0;
            if age >= BLOW_SECONDS {
                self.settle_blow(blow, total, h);
                blow.passing = Some((total, f64::INFINITY));
                continue;
            }
            // The share of the push that falls in this substep.
            let passed = |t: f64| 0.5 * (1.0 - libm::cos(PI * (t / BLOW_SECONDS).clamp(0.0, 1.0)));
            let impulse = if trying("one_budget") {
                (total * passed(age + h) - blow.given).max(0.0)
            } else {
                total * (passed(age + h) - passed(age))
            };
            blow.given += impulse;
            blow.passing = Some((total, age + h));
            // Where the knuckles are now.
            let at = self
                .bones
                .get(blow.hand)
                .map_or(blow.at, |hand| hand.previous_b);
            let push = scale(blow.heading, impulse);
            if let Some(piece) = self.bone_pieces.get(blow.touched).cloned().flatten() {
                self.push_piece(&piece, subtract(at, piece.centre), push, h);
            }
            if trying("held") && blow.body != usize::MAX {
                continue;
            }
            if trying("arm_bears") && self.slow_fighter_arm(blow, impulse, h) {
                continue;
            }
            if trying("hand_first") && self.stop_fist_first(blow, impulse, h) {
                continue;
            }
            self.push_fighter_arm(blow.body, blow.side, scale(push, -1.0), at, h);
        }
        let kept = |age: f64| {
            if trying("held") {
                age.is_finite()
            } else {
                age < BLOW_SECONDS
            }
        };
        blows.retain(|blow| blow.passing.is_some_and(|(_, age)| kept(age)));
        self.fist_blows = blows;
    }

    /// How fast `place` goes as part of bone `bone`, in pixels a second, over the
    /// substep `h` long under way.
    fn speed_at(&self, bone: usize, place: Vec2, h: f64) -> Vec2 {
        let bone = self.bones[bone];
        let (speed_a, speed_b) = (
            scale(subtract(bone.a, bone.previous_a), 1.0 / h),
            scale(subtract(bone.b, bone.previous_b), 1.0 / h),
        );
        let along = subtract(bone.previous_b, bone.previous_a);
        let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
        add(
            speed_a,
            scale(perpendicular(subtract(place, bone.previous_a)), spin),
        )
    }

    /// Holds each fist whose blow is passing on the place it struck: it goes on
    /// with it along the punch and no faster, and the arm behind it is stopped
    /// through its joints.
    pub(super) fn hold_landed_fists(&mut self, h: f64) {
        if self.fist_blows.is_empty() || !trying("held") {
            return;
        }
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            if blow.passing.is_none() || blow.body == usize::MAX {
                continue;
            }
            let Some(hand) = self.bone_pieces.get(blow.hand).cloned().flatten() else {
                continue;
            };
            let at = self.bones[blow.hand].previous_b;
            let closing = dot(
                subtract(
                    self.speed_at(blow.hand, at, h),
                    self.speed_at(blow.touched, at, h),
                ),
                blow.heading,
            );
            // How readily the fist gives: as light as the hand alone at first, then
            // as the arm behind it answered the last pass, once a pass has seen
            // the whole skeleton move.
            let lever = subtract(at, hand.centre);
            let arm = cross(lever, blow.heading);
            let own = 1.0 / hand.mass + arm * arm / hand.inertia;
            let gives = match blow.last {
                Some((was, took)) if took > EPSILON && blow.passes >= 2 => {
                    ((was - closing) / took).clamp(0.1 * own, own)
                }
                _ => own,
            };
            let mut held = (blow.held + closing / gives).max(0.0);
            // It gives up no more than its blow gives.
            if let (true, Some((total, _))) = (trying("capped"), blow.passing) {
                held = held.min((total - blow.taken).max(0.0));
            }
            let takes = held - blow.held;
            blow.held = held;
            blow.last = Some((closing, takes));
            blow.passes += 1;
            self.push_piece(&hand, lever, scale(blow.heading, -takes), h);
        }
        self.fist_blows = blows;
    }

    /// The blow `blow`, `total` in all, has passed: what it gave beyond what
    /// stopped the fist was the body's behind the arm, and what stopped the fist
    /// beyond the blow goes to what it struck.
    fn settle_blow(&mut self, blow: &FistBlow, total: f64, h: f64) {
        let left = total - blow.taken;
        #[cfg(test)]
        self.blows_settled.push((total, blow.taken));
        if left > 0.0 {
            let chest = (self.bodies.get(blow.body))
                .and_then(|state| state.fighter.as_ref())
                .map(|rig| rig.thoracic);
            if let Some(piece) =
                chest.and_then(|bone| self.bone_pieces.get(bone).cloned().flatten())
            {
                self.push_piece(&piece, Vec2::default(), scale(blow.heading, -left), h);
            }
        } else if trying("excess") {
            if let Some(piece) = self.bone_pieces.get(blow.touched).cloned().flatten() {
                let at = self.bones[blow.hand].previous_b;
                let push = scale(blow.heading, -left);
                self.push_piece(&piece, subtract(at, piece.centre), push, h);
            }
        }
    }

    /// Counts what each arm whose blow is still passing gave the head by pressing
    /// on it over the substep just solved, as part of that blow.
    pub(super) fn count_contact_in_blows(&mut self) {
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            for (first, second, push) in self.clash_impulses() {
                // What pressed the arm alone stopped it.
                if trying("one_sided") {
                    let on_arm = if self.of_arm(first, blow) {
                        push
                    } else if self.of_arm(second, blow) {
                        scale(push, -1.0)
                    } else {
                        continue;
                    };
                    blow.taken -= dot(on_arm, blow.heading);
                    continue;
                }
                // The push the first took from the second.
                let on_struck = if second == blow.touched && self.of_arm(first, blow) {
                    scale(push, -1.0)
                } else if first == blow.touched && self.of_arm(second, blow) {
                    push
                } else {
                    continue;
                };
                blow.given += dot(on_struck, blow.heading).max(0.0);
            }
        }
        self.fist_blows = blows;
    }

    /// Whether bone `index` is of the arm that threw `blow`.
    fn of_arm(&self, index: usize, blow: &FistBlow) -> bool {
        self.bones.get(index).is_some_and(|bone| {
            bone.body as usize == blow.body && side_of(bone.limb) == Some(blow.side)
        })
    }

    /// A blow with no fist behind it, for the read-outs (`print_head_impulse`):
    /// `momentum`, in the engine's units, passed to the piece bone `bone`
    /// moves at `at` along `heading`, as `land_fist_blows` passes a fist's,
    /// from the next substep on, and taken from no arm.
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
            arm: [(usize::MAX, 0.0, 0.0); 3],
            spares: Spared::default(),
            touched: bone,
            passing: Some((momentum, 0.0)),
            given: 0.0,
            held: 0.0,
            last: None,
            passes: 0,
            taken: 0.0,
        });
    }

    /// The arm on `side` of fighter `body`, beyond its shoulder, takes the
    /// momentum `impulse` at `at` as one piece over the substep `dt`: its
    /// bones and the flesh of its sheets move and turn about their centre
    /// of mass, and the shoulder's hold keeps the arm on the body.
    fn push_fighter_arm(&mut self, body: usize, side: Side, impulse: Vec2, at: Vec2, dt: f64) {
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
        else {
            return;
        };
        let s = side.index();
        let arm = [rig.upper_arms[s], rig.forearms[s], rig.hands[s]];
        // On a skeleton solved whole the hand takes it, and the arm and all
        // behind it bear it through their joints.
        if self.on_skeleton(arm[2]) {
            if let Some(hand) = self.bone_pieces.get(arm[2]).cloned().flatten() {
                self.push_piece(&hand, subtract(at, hand.centre), impulse, dt);
            }
            return;
        }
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

    /// Plays random fight `seed` until skin on an arm tears, or for `most` steps, with
    /// arms that slide past a head (`Materials::arms_slide_past`) or not: the step it
    /// stopped at and how many fibers of the arms' skin are torn.
    fn arm_skin_torn(slides: bool, seed: u64, most: usize) -> (usize, usize) {
        let changed = [("arms_slide_past".to_string(), slides.to_string())];
        let mut world = many_falls::fighters_on(&changed, SIDE_FIGHTER_SPACING);
        let mut moves = side_fights::RandomMoves::new(seed);
        let dt = world.materials.fixed_dt;
        for step in 1..=most {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            let of_an_arm = |spring: &&Spring| {
                let sheet = world.points[spring.a].sheet;
                spring.layer == TissueLayer::Skin && fighter::arm_of_sheet(sheet).is_some()
            };
            let torn = (world.springs.iter().filter(of_an_arm))
                .filter(|spring| spring.broken)
                .count();
            if torn > 0 {
                return (step, torn);
            }
        }
        (most, 0)
    }

    /// Prints the random fights, of `RP_SEEDS=FROM-TO` (1 to 120 if not), whose arms' skin
    /// tears soonest with an arm held to be in the head it slides past, and whether it
    /// does with it let past: `an_arm_that_slides_past_a_head_keeps_its_skin` plays the
    /// first five.
    #[test]
    #[ignore = "finds that test's fights; run with --ignored --nocapture"]
    fn print_arms_that_slid_past() {
        const MOST: usize = 260;
        let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 120u64), |text| {
            let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
            (from.parse().expect("a seed"), to.parse().expect("a seed"))
        });
        let seeds: Vec<u64> = (from..=to).collect();
        let mut found: Vec<(usize, usize, u64)> =
            on_all_cores::all_in_order(seeds.len(), |at| arm_skin_torn(false, seeds[at], MOST))
                .into_iter()
                .zip(&seeds)
                .filter(|((_, torn), _)| *torn > 0)
                .map(|((step, torn), &seed)| (step, torn, seed))
                .collect();
        found.sort_unstable();
        found.truncate(10);
        let let_past = on_all_cores::all_in_order(found.len(), |index| {
            let (step, _, seed) = found[index];
            arm_skin_torn(true, seed, step + 6)
        });
        for ((step, torn, seed), (at, still)) in found.into_iter().zip(let_past) {
            let with = if still > 0 {
                format!("{still} at step {at}")
            } else {
                "none".into()
            };
            println!(
                "fight {seed}: {torn} fibers torn at step {step}; let past, {with}: ({seed}, {})",
                step + 4
            );
        }
    }

    /// A punch that has landed and slides on past a head takes its skin with it:
    /// in the random fights whose arms the other's head came forward over soonest,
    /// no skin tears behind a fist, where some tears in each with the arm held to
    /// be in the head.
    ///
    /// Which fights those are hangs on the body: after a change to it,
    /// `print_arms_that_slid_past` finds them anew.
    #[test]
    fn an_arm_that_slides_past_a_head_keeps_its_skin() {
        const FIGHTS: [(u64, usize); 5] =
            [(40, 116), (292, 128), (456, 137), (182, 145), (461, 145)];
        let torn = |slides: bool| -> Vec<usize> {
            on_all_cores::all_in_order(FIGHTS.len(), |index| {
                let (seed, steps) = FIGHTS[index];
                arm_skin_torn(slides, seed, steps).1
            })
        };
        assert_eq!(torn(true), [0; FIGHTS.len()]);
        let without = torn(false);
        assert!(
            without.iter().all(|&torn| torn > 0),
            "without it, {without:?} torn"
        );
    }
}
