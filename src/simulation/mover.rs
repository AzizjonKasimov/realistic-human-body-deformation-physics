//! What moves a side-view fighter's body. The movement AI (`ai_fighters.rs`)
//! says how each joint should be turned (`Driven`), and from that
//! [`World::drive_movers`] aims the body's own muscles, which turn the joints
//! there as strongly as a person's and no more (`JointDrive`). How fast a
//! fist gets, where a foot comes down, and what a blow in the middle of a
//! move does to the body are the simulation's.
//!
//! A punch is marked as one from its key until its fist is back (`Strike`), so
//! that the fist lands on what it meets ([`World::land_strikes`]) and passes
//! on the momentum its arm carries (`landed_fists.rs`), and so that the game
//! reads it as a punch (`sight.rs`).
//!
//! Until the AI takes it, as a fight begins, a fighter stands in its stance
//! (`Mover::pose`), its hips held (`Carry`).

use super::landed_fists::FistBlow;
use super::rise::Down;
use super::soft::KG_PER_MASS;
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
    /// A punch at his head with whichever hand its AI would take now (`one_ai::ARM_CHOICE`), and one at his body.
    Punch,
    BodyPunch,
    /// A strike with the legs (`kicks.rs`).
    Kick,
    /// Arms that stop what comes at it, from `true` until `false` (`guard.rs`).
    Block(bool),
    /// A step toward the other fighter, and one away.
    StepIn,
    StepOut,
    /// Walk on to the window's right (1) or to its left (-1), whichever way it faces, until told to
    /// stop (0): a step's key held (`World::walks_on`).
    Walk(i8),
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

/// How far off what it is aimed at a fist's knuckles are once it is outside that, in metres: a fist's reach past them
/// (`World::fist_outside`; `pair_env.FIST_REACH`).
const FIST_CLEAR_METRES: f64 = 0.022;
/// And how much deeper than a head's flesh is thick on average its skin may lie where a fist comes at it, in metres.
const SKIN_DEEPER_METRES: f64 = 0.03;

/// What a punch is aimed at. It goes through all else of him, past it as one sees it from the side, but for the arms of one who
/// blocks (the user, 2027-01-02: "if they're aiming for the head, then they can go through other body parts and then just like hit
/// the head. If they want to punch the body, then they can just go through other body parts, unless it's, the other fighter is using
/// block"). Until then a punch landed on whatever came first: from near him the arm met his chest and the punch was over, and chest to
/// chest, where every arm lies across him, none landed on anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    Head,
    /// His trunk, from his hips to his shoulders.
    Body,
}

/// What of a fighter his bone `bone` is, and the flesh on it, for a punch aimed at it; of his neck, none. (Flesh that hangs on no bone is his
/// trunk's.)
pub(super) fn aimed_part(
    bone: usize,
    bones: &[BoneSegment],
    bodies: &[BodyState],
) -> Option<Target> {
    let Some(of) = bones.get(bone) else {
        return Some(Target::Body);
    };
    let rig = bodies.get(of.body as usize)?.fighter.as_ref()?;
    if bone == rig.skull {
        Some(Target::Head)
    } else {
        (bone != rig.cervical).then_some(Target::Body)
    }
}
/// How far apart the bones of two who passed each other must be to meet again, as a share of the flesh
/// both carry, whose skin lies farther out here and there than that (`World::fighters_clear`): at 1.0 they
/// pressed on each other with 280 N at once.
const CLEAR_BY: f64 = 1.25;

/// How long a fist that has landed goes on driving into what it hit before
/// its punch counts as coming back, in seconds: bare fists stayed in contact
/// with a pad for 27 ms (17-41; Adamec et al. 2021). Pulled back on the step
/// it landed, a cross arriving at 9.6 m/s left the head moving at 0.2 to 1.2
/// m/s, where 2.9 kg at 9.1 m/s (Walilko et al. 2005) shared with a head of
/// about 4.6 kg leaves it at about 3.5.
const FOLLOW_THROUGH_SECONDS: f64 = 0.03;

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

/// How fast a fist must be going, in metres a second, to land on what it
/// meets and turn its punch back: slower, it presses on what it touches as
/// any limb does.
pub(super) const LANDING_SPEED: f64 = 2.0;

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
    /// Whether its fist is left to its knuckles over the substep under way, to land on
    /// what it touches (`World::decide_which_fists_can_land`).
    can_land: bool,
    /// What it is aimed at, and whether its fist is outside that, or was as it landed there (`World::decide_which_fists_can_land`).
    at: Target,
    outside: bool,
    /// How fast its fist went as the substep under way began, in metres a second.
    came: f64,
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
    /// The kick it is making (`kicks.rs`).
    pub(super) kick: Option<super::kicks::Kick>,
    /// Its arms stop what meets them (`guard.rs`).
    pub(super) guards: bool,
    /// For each of its arms, the lead one first, the punch it landed, while that arm
    /// has not come back clear of the other fighter (`World::note_arms_coming_back`).
    coming_back: [Option<Strike>; 2],
    /// How far each joint is asked to turn from the stance, in the order of
    /// [`Hinge::ALL`]: its muscles follow a moment later (`one_skeleton.rs`).
    pub(super) asked_turns: Option<[f64; 16]>,
    /// Where each end of the hips was put on the last step.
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

/// How fast a hip's seat slides along the pelvis at most, in metres a second, as a
/// trunk turned apart from a pose turns (`Driven::trunk`): a third as fast as a
/// boxer's cross slides the rear shoulder across the chest (0.135 body heights in
/// 0.15 s on a least-jerk path, up to 3 m/s), being nearer the spine and on the
/// slower-turning pelvis.
const TRUNK_HIP_SPEED: f64 = 1.0;
/// How fast that speed changes at most, in metres a second squared: a third as
/// fast as that cross speeds the rear shoulder up and slows it down (5.8
/// times its 0.236 m over its 0.15 s squared on a least-jerk path, about 60).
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
            kick: None,
            guards: false,
            coming_back: [None; 2],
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
            kick: self.kick.map(|kick| kick.seen()),
            blocking: self.guards && self.down.is_none(),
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
        self.kick = None;
        self.shoved = None;
        self.last_hips = None;
    }

    /// A punch with its `hand` at `at` begins now (`World::choose_move`): marked as
    /// one, its fist lands on what it meets ([`World::land_strikes`]) and the
    /// game reads it as a punch (`doing`). Its fist may land for `lands_for`
    /// seconds, and the punch is over `back_for` seconds after it turned
    /// back.
    pub(super) fn throw(&mut self, hand: Side, at: Target, lands_for: f64, back_for: f64) {
        self.strike = Some(Strike {
            hand,
            at,
            age: 0.0,
            lands_for,
            back_for,
            landed: None,
            turned: None,
            can_land: false,
            outside: false,
            came: 0.0,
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

/// A fighter's fist over the substep in which it touches the other's skin
/// (`World::sweep_to_a_touch`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Sweep {
    /// The fighter throwing it, the side of its punching arm, and that arm's
    /// hand.
    pub(super) body: usize,
    pub(super) side: Side,
    pub(super) hand: usize,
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
    pub(super) touched_at: f64,
    pub(super) at: Vec2,
    pub(super) bone: usize,
    #[cfg(test)]
    point: usize,
    /// The weight behind the fist as it came, in the engine's unit of mass
    /// (`World::weight_behind_fist`), and what stopped it at the skin, in the
    /// engine's unit of momentum (`World::stop_fists_at_the_skin`).
    pub(super) weight: f64,
    pub(super) stopped: f64,
}

impl Sweep {
    /// The way the fist went as it came: along its whole sweep. What is left of
    /// it from where it touched the skin is nothing at the very end of a substep,
    /// and the way was then the way the hand points, 28 degrees off its flight on
    /// average in 4 landings of 10 and 50 and more in some, with half the arm's
    /// momentum lost to it (2026-12-21).
    pub(super) fn way(&self) -> Vec2 {
        normalized(self.whole, self.heading)
    }

    /// How fast it came, in pixels a second, over a substep `h` long.
    pub(super) fn speed(&self, h: f64) -> f64 {
        hypot(self.whole.x, self.whole.y) / h.max(EPSILON)
    }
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
    /// A fighter's arm that stops what comes at him (`guard.rs`): in the way of the other's
    /// punching arms and of his legs while they kick, and of nothing else of him.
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
pub(super) fn side_of(limb: Limb) -> Option<Side> {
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
/// past the end it stood near and into its stop, until it slipped.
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
            Some(side)
                if mover.strike.is_some_and(|strike| strike.hand == side)
                    || mover.coming_back[side.index()].is_some() =>
            {
                Stands::Striking
            }
            Some(_) if self.guards(body as usize) => Stands::Guarding,
            Some(_) => Stands::Beside,
        }
    }

    /// Whether two parts of two different bodies, each a body and a sheet
    /// of its flesh, would be in each other's way by what each is doing:
    /// an arm held beside its fighter is in nobody's, and a punching one only, once it has landed, in that of the other's
    /// head and trunk; an arm that guards stops a punching arm and a kicking leg; and two legs pass each other.
    fn stand_in_the_way(&self, a: (u8, u8), b: (u8, u8)) -> bool {
        let (stands_a, stands_b) = (self.stands(a.0, a.1), self.stands(b.0, b.1));
        let strikes = |of: u8, stands: Stands| {
            let kicks = stands == Stands::Leg && self.kicking(of as usize).is_some();
            stands == Stands::Striking || kicks
        };
        if self.passing_through && !strikes(a.0, stands_a) && !strikes(b.0, stands_b) {
            // Over one who is down the other walks, and out of one who got up under him (`turning.rs`).
            return false;
        }
        for (guards, (of, stands)) in [(stands_a, (b.0, stands_b)), (stands_b, (a.0, stands_a))] {
            if guards == Stands::Guarding {
                return strikes(of, stands);
            }
        }
        // A punch goes through him on its way out (`Target`), and its arm is in the way of his head and trunk from its landing on.
        let passes = |arm: (u8, u8), stands: Stands, on: Stands| match stands {
            Stands::Beside => true,
            Stands::Striking => on != Stands::Body || !self.arm_landed(arm),
            Stands::Leg => on == Stands::Leg,
            _ => false,
        };
        !passes(a, stands_a, stands_b) && !passes(b, stands_b, stands_a)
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
        let pair = if a <= b { [a, b] } else { [b, a] };
        self.passing_parts.contains(&pair)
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
        self.note_arms_coming_back();
        let down = (0..self.bodies.len()).any(|body| self.fighter_fallen(body));
        self.passing_through = down || self.passing_through && !self.fighters_clear();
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
        // (An arm passes as it is held beside its fighter; any part, while the two pass each other.)
        for (slot, (a, a_bones)) in parts.iter().enumerate() {
            for (b, b_bones) in &parts[slot + 1..] {
                let arms =
                    fighter::arm_of_sheet(a.1).is_some() || fighter::arm_of_sheet(b.1).is_some();
                if a.0 == b.0 || !(arms || self.passing_through || passing.contains(&[*a, *b])) {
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

    /// Whether the fist of fighter `body`'s punch `strike` on its way out is outside what it is aimed at, its knuckles at `knuckles`:
    /// once they are a fist's reach ([`FIST_CLEAR_METRES`]) clear of it, and until they lie in it and can land on nothing. (One that can
    /// land does so where the two skins are seen to touch, a little deeper than the flesh is thick on average; one that is
    /// more than [`SKIN_DEEPER_METRES`] deeper in the head came in through the neck, and would touch the face from inside.)
    fn fist_outside(&self, body: usize, strike: &Strike, knuckles: Vec2) -> bool {
        let off = (self.bones.iter().enumerate())
            .filter(|(index, bone)| bone.body as usize != body && self.hits(strike.at, *index))
            .map(|(_, bone)| {
                let near = closest_segment_points(knuckles, knuckles, bone.a, bone.b);
                let out = subtract(knuckles, near.point_b);
                near.distance - clash::flesh_toward(bone, out)
            })
            .fold(f64::INFINITY, f64::min);
        let px = |metres: f64| metres * 1000.0 / self.mm_per_px();
        let least = match strike.at {
            _ if !strike.can_land => 0.0,
            Target::Head => -px(SKIN_DEEPER_METRES),
            // (A belly's flesh is as thick as it is wide, and nothing leads into it but his skin.)
            Target::Body => f64::NEG_INFINITY,
        };
        off > px(FIST_CLEAR_METRES) || strike.outside && off >= least
    }

    /// Whether bone `index` is a whole bone of a fighter's skull, or of his back, as a punch at `at` hits it.
    fn hits(&self, at: Target, index: usize) -> bool {
        let bone = &self.bones[index];
        matches!(
            bone.part,
            BonePart::Skull | BonePart::Spine | BonePart::Pelvis
        ) && !bone.splinter
            && !bone.pinned
            && aimed_part(index, &self.bones, &self.bodies) == Some(at)
    }

    /// Fighter `body`'s punch with the arm on `side`, on its way out or on its way back.
    fn punch_of(&self, body: usize, side: Side) -> Option<Strike> {
        let mover = self.bodies.get(body)?.mover.as_ref()?;
        let strike = mover.strike.filter(|strike| strike.hand == side);
        strike.or(mover.coming_back[side.index()])
    }

    /// Whether part `arm` of a body, and its sheet of flesh, is of the arm of a punch that has landed.
    fn arm_landed(&self, arm: (u8, u8)) -> bool {
        fighter::arm_of_sheet(arm.1)
            .and_then(|side| self.punch_of(arm.0 as usize, side))
            .is_some_and(|strike| strike.landed.is_some())
    }

    /// Whether bone `fist` is the fist of a punch that landed on bone `met`'s part of the other, which it was aimed at.
    pub(super) fn fist_at_its_target(&self, fist: usize, met: usize) -> bool {
        let Some(bone) = (self.bones.get(fist)).filter(|bone| bone.part == BonePart::Hand) else {
            return false;
        };
        side_of(bone.limb)
            .and_then(|side| self.punch_of(bone.body as usize, side))
            .is_some_and(|strike| strike.landed.is_some() && self.hits(strike.at, met))
    }

    /// Whether no fighter's trunk, head or leg lies in another's trunk or head, or near enough to press
    /// on it ([`CLEAR_BY`]; the practice's `PairPractice.bodies_clear`).
    fn fighters_clear(&self) -> bool {
        let trunk = |bone: &BoneSegment| {
            matches!(
                bone.part,
                BonePart::Skull | BonePart::Spine | BonePart::Pelvis
            )
        };
        let leg = |bone: &BoneSegment| {
            matches!(bone.part, BonePart::Thigh | BonePart::Shin | BonePart::Foot)
        };
        let whole = |bone: &&BoneSegment| !bone.splinter && !bone.pinned;
        (self.bones.iter().filter(whole))
            .filter(|bone| trunk(bone) || leg(bone))
            .all(|a| {
                (self.bones.iter().filter(whole))
                    .filter(|bone| bone.body != a.body && trunk(bone))
                    .all(|b| {
                        closest_segment_points(a.a, a.b, b.a, b.b).distance
                            >= CLEAR_BY * (a.flesh + b.flesh)
                    })
            })
    }

    /// Notes, as a step begins, which of each side-view fighter's arms landed a punch and
    /// are still on the other fighter: until the arm is clear of its head and trunk, and
    /// for no longer than a punch has to come back (`Strike::done`), it is in the other's
    /// way as it was while the punch lasted. Another punch thrown ends the one before at
    /// once, and its arm was out of the other's way from then on (`Stands::Beside`): the
    /// fist of a jab still on a chin was pulled back through the head as the cross set
    /// off, up to 5 cm deep (2026-12-27). Left in the way with no end, and arms that had
    /// landed on nothing too, an arm gone round the other's back in a clinch was held
    /// there until its own pull tore its shoulder open.
    fn note_arms_coming_back(&mut self) {
        let dt = self.materials.fixed_dt;
        for body in 0..self.bodies.len() {
            for side in [Side::Lead, Side::Rear] {
                let Some(mover) = self.bodies[body].mover.as_ref() else {
                    continue;
                };
                let coming_back = match mover.strike.filter(|strike| strike.hand == side) {
                    Some(strike) => strike.landed.is_some().then_some(strike),
                    None => mover.coming_back[side.index()].and_then(|mut strike| {
                        strike.age += dt;
                        strike.turn_back();
                        (!strike.done() && !self.arm_is_clear(body, side)).then_some(strike)
                    }),
                };
                if let Some(mover) = self.bodies[body].mover.as_mut() {
                    mover.coming_back[side.index()] = coming_back;
                }
            }
        }
    }

    /// Whether nothing of the arm on `side` of side-view fighter `body` touches another
    /// fighter's head or trunk.
    pub(super) fn arm_is_clear(&self, body: usize, side: Side) -> bool {
        let Some(rig) = self.bodies[body].fighter.as_ref() else {
            return true;
        };
        let at = side.index();
        let arm = [rig.upper_arms[at], rig.forearms[at], rig.hands[at]];
        (self.bones.iter())
            .filter(|bone| bone.body as usize != body && !bone.splinter && !bone.pinned)
            .filter(|bone| matches!(bone.part, BonePart::Skull | BonePart::Spine))
            .all(|bone| {
                arm.iter().all(|&part| {
                    let part = &self.bones[part];
                    let near = closest_segment_points(part.a, part.b, bone.a, bone.b);
                    let back = subtract(near.point_a, near.point_b);
                    near.distance >= part.flesh + clash::flesh_toward(bone, back)
                })
            })
    }

    /// Whether body `body`'s arm `limb` threw a fighter's punch that has landed and is
    /// not yet back clear of the other fighter, whether that punch lasts still or another
    /// has taken its place (`note_arms_coming_back`).
    pub(super) fn landed_arm(&self, body: usize, limb: Limb) -> bool {
        self.punch_landed(body, limb)
            || side_of(limb).is_some_and(|side| {
                (self.bodies.get(body).and_then(|state| state.mover.as_ref()))
                    .is_some_and(|mover| mover.coming_back[side.index()].is_some())
            })
    }

    /// What a fist fighter `body` throws with the arm on `side` leaves alone as it lands: its own body, and of another fighter all
    /// but what it is aimed at, which it comes at from outside (`Target`), and the arms of one who blocks, but those it is passing
    /// already (`note_passing_parts`).
    fn fist_spares(&self, body: usize, side: Side) -> Spared {
        let mut spared = Spared::body(body as u8);
        let fist = (body as u8, fighter::forearm_sheet(side));
        let strike = self.punch_of(body, side).filter(|strike| strike.outside);
        let others = (self.bodies.iter().enumerate())
            .filter(|(other, state)| *other != body && state.fighter.is_some());
        for (other, _) in others {
            for sheet in 0..fighter::SHEETS as u8 {
                let part = (other as u8, sheet);
                spared = match (self.stands(part.0, sheet), strike) {
                    (Stands::Guarding, _) if !self.passing(fist, part) => spared,
                    (Stands::Body, Some(strike)) => spared.and_all_but(part.0, sheet, strike.at),
                    _ => spared.and_sheet(part.0, sheet),
                };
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
                "{:?} hand's punch at the {:?} {:.3} s old, {} it, {}, landed {:?}, turned {:?}",
                strike.hand,
                strike.at,
                strike.age,
                if strike.outside { "outside" } else { "inside" },
                if strike.can_land {
                    "can land"
                } else {
                    "cannot land"
                },
                strike.landed,
                strike.turned,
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

    /// Has the seats of a fallen fighter's joints stop sliding: its hips and its
    /// shoulders lie where they are. Its muscles have let go (`World::muscles_let_go`).
    pub(super) fn let_fallen_joints_be(&mut self, rig: &fighter::Rig) {
        for &index in &rig.hinges {
            self.bone_joints[index].seat_speed = Vec2::default();
        }
    }

    /// Pushes side-view fighter `body`'s trunk, its spine, head, and ribs
    /// with the flesh held to them, across by `newton_seconds` (positive to
    /// the window's right) over the coming step `dt` long: as much farther as
    /// it then travels, since a step begins moving each thing as far as the
    /// last moved it (`split_step_into_substeps`).
    fn shove_trunk(&mut self, rig: &fighter::Rig, newton_seconds: f64, dt: f64) {
        let mut trunk = vec![rig.pelvis, rig.cervical, rig.skull];
        trunk.extend(rig.spine.bones);
        trunk.sort_unstable();
        self.shove_bones(trunk, newton_seconds, dt);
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
    /// moves its player asks for; the other may go on punching it.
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
                self.shove_trunk(&rig, -frame.facing * share, dt);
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
            if mover.driven.is_none() {
                self.carry_hips(&rig, &frame, &mut mover, &joints, dt);
            }
            self.bodies[body].mover = Some(mover);
        }
    }

    /// Aims each of the fighter's joints where `joints` has it turned, and as
    /// much further as its AI turns it, and slides its shoulders across its
    /// chest. Each joint is aimed within its range, as a muscle can pull its joint to
    /// the end of its range and no further (`into_range`), wherever `joints` puts it.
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
        // Hurt by a blow to the body, he is folded over it by his own muscles (`winded.rs`).
        let folds = self.folds_over(body);
        let mut turns = [0.0; 16];
        for (place, &hinge) in Hinge::ALL.iter().enumerate() {
            // The window's angles run the other way from the figure's for
            // a fighter facing right, and the same way for its mirror image.
            let mut turn = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
            let (low, high) = turn_range(&self.bone_joints[rig.hinges[place]], frame.facing);
            turn = into_range(turn, (low, high));
            if let Some(driven) = &mover.driven {
                turn += driven.turns[place];
            }
            if let Some(folds) = &folds {
                turn += folds[place];
            }
            turns[place] = turn.clamp(low, high);
        }
        mover.asked_turns = Some(turns);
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
        // Turned apart from the pose (`Driven::trunk`), a hip's seat slides no
        // faster than a trunk turns, as far in a step as `TRUNK_HIP_SPEED` takes it,
        // and its speed changes no faster than `TRUNK_HIP_PICKUP` changes it from
        // the step before (`was`, pixels a second): a trunk turns as its muscles
        // turn it and its arms' weight with it. A pose's own slides go where it puts
        // them.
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
        // They go there as their muscles push them (`shoulders.rs`).
        let [lead, rear] = slides;
        let blades = trunk.map_or([0.5 * (lead + rear); 2], |trunk| trunk.blades);
        let turned = 0.5 * ((lead - blades[0]) - (rear - blades[1]));
        self.aim_shoulders(body, turned, blades);
        // A hip slides along the pelvis from where it was built, as the
        // pelvis turns.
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
                let seat = add(rig.hip_seats[s], scale(rig.hip_slide, by));
                let step = at_most(
                    (TRUNK_HIP_SPEED, TRUNK_HIP_PICKUP),
                    subtract(seat, joint.seat),
                    joint.seat_speed,
                );
                joint.seat_speed = scale(step, 1.0 / dt.max(EPSILON));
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
    fn cannot_land(&self, hand: &BoneSegment, h: f64) -> bool {
        let (from, to, heading) = self.knuckles_swept(hand, Vec2 { x: 1.0, y: 0.0 });
        let sweep = subtract(to, from);
        dot(sweep, heading) <= 0.0 || self.swept_speed(sweep, h) <= LANDING_SPEED
    }

    /// Decides, as the substep `h` long begins, for each fist on its way out whether
    /// it is outside what it is aimed at (`fist_outside`), and whether it can land (`cannot_land`).
    /// One that is, and can, lands on that as it touches it (`sweep_to_a_touch`), and any other passes it, beside it as one sees it
    /// from the side, until it is outside again. (Stopped by the head like a limb, a fist drawn back for a short punch, chest to chest,
    /// caught on it and was sent back, 2027-01-02; and landing from inside it, punches hit that nobody saw come.) On the arms of one who
    /// blocks it lands too, and presses on them as a limb does where it cannot (`clash.rs`). Asked again as the substep ended, a fist that
    /// came in with its side first, square to the way it pointed, was left to its
    /// knuckles at 89 degrees and landed on nothing at 91: neither rule stopped it, and
    /// at 8 m/s it was 5 or 6 cm inside the head two substeps on (2026-12-27).
    pub(super) fn decide_which_fists_can_land(&mut self, h: f64) {
        for body in 0..self.bodies.len() {
            let Some(hand) = self.bodies[body].fighter.as_ref().and_then(|rig| {
                let strike = self.bodies[body].mover.as_ref()?.strike?;
                let in_flight = strike.going_out() && strike.landed.is_none();
                Some((rig.hands[strike.hand.index()], in_flight))
            }) else {
                continue;
            };
            let (hand, in_flight) = hand;
            let lands = |hand: &BoneSegment| in_flight && !self.cannot_land(hand, h);
            let can_land = self.bones.get(hand).is_some_and(lands);
            let Some(mut strike) =
                (self.bodies[body].mover.as_ref()).and_then(|mover| mover.strike)
            else {
                continue;
            };
            strike.can_land = can_land;
            if in_flight {
                let (from, to, _) = self.knuckles_swept(&self.bones[hand], Vec2 { x: 1.0, y: 0.0 });
                strike.came = self.swept_speed(subtract(to, from), h);
                let knuckles = self.bones[hand].b;
                strike.outside = self.fist_outside(body, &strike, knuckles);
            }
            if let Some(mover) = self.bodies[body].mover.as_mut() {
                mover.strike = Some(strike);
            }
        }
    }

    /// Whether the fist of body `body`'s arm `limb` is left to its knuckles over the
    /// substep under way (`decide_which_fists_can_land`).
    pub(super) fn can_land(&self, body: usize, limb: Limb) -> bool {
        let strike = (self.bodies.get(body))
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike);
        strike.is_some_and(|strike| strike.can_land && side_of(limb) == Some(strike.hand))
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
    #[cfg(test)]
    pub(super) fn striking(&self, body: usize, limb: Limb) -> bool {
        let strike = (self.bodies.get(body))
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.strike);
        strike.is_some_and(|strike| side_of(limb) == Some(strike.hand))
    }

    /// A fighter's punch, its bone `bone` pressed hard by the other fighter's bone `by`
    /// (`clash.rs`), is over if that stopped its fist (`land_on_a_guard`), as `measure`'s `value`
    /// crossed its `limit`, which the journal keeps. Pressed on elsewhere, its arm goes on past as far as it can, and its
    /// fist lands on what it comes to: marked as over at the first touch of an elbow, as until 2027-01-02, its AI drove it on all
    /// the same, past the guard and into the belly, and it hit nothing there.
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
        if !self.land_on_a_guard(bone, by) {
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

    /// A fist on its way out, its hand's bone `hand`, that an arm of one who blocks, its bone `by`, stopped before it pointed the way
    /// it went, and so could land on that arm by its knuckles (`cannot_land`), has hit it all the same, if it came as fast as one that lands:
    /// it is told as a landed punch, and the arm feels it. Whether it did.
    fn land_on_a_guard(&mut self, hand: usize, by: usize) -> bool {
        let (fist, met) = (self.bones[hand], self.bones[by]);
        let (body, on) = (fist.body as usize, met.body as usize);
        let strike = (self.bodies[body].mover.as_ref()).and_then(|mover| mover.strike);
        let on_its_way = |strike: &Strike| {
            strike.going_out() && strike.landed.is_none() && strike.came > LANDING_SPEED
        };
        let (Some(strike), Some(side)) = (strike.filter(on_its_way), side_of(met.limb)) else {
            return false;
        };
        if fist.part != BonePart::Hand || !self.of_a_guard(&met) {
            return false;
        }
        let weight = tools::tool_mass_kg(ToolMode::Fist) * punch_weight(strike.hand);
        // (What the two lose as they go on together, as `hurt_by_a_fist` has it.)
        let arm = (self.bone_pieces.get(by).and_then(Option::as_ref))
            .map_or(0.0, |piece| piece.mass * KG_PER_MASS);
        let both = weight * arm / (weight + arm).max(EPSILON);
        self.strike_arm(on, side, 0.5 * both * strike.came * strike.came);
        self.landed_punches.push(LandedPunch {
            by: body,
            kind: punch_kind(strike.hand),
            on,
            struck: Struck::Arm,
            speed: strike.came,
            weight,
            at: self.solver_progress.clamp(0.0, 1.0),
        });
        if let Some(mover) = self.bodies[body].mover.as_mut() {
            if let Some(strike) = &mut mover.strike {
                strike.land();
            }
            mover.coming_back[strike.hand.index()] = mover.strike;
        }
        true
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
    /// it does (`World::blend_motion`). Every fist's sweep was worked out before
    /// any lands (`stop_fists_at_the_skin`), so that no fist lands first.
    pub(super) fn land_strikes(&mut self, h: f64, share: f64) {
        if self.bodies.len() < 2 {
            return;
        }
        let mut sweeps = std::mem::take(&mut self.fist_sweeps);
        // The fists have been stopped at the skin since: when each touched it on
        // the way it really went.
        for sweep in &mut sweeps {
            let (from, to, _) = self.knuckles_swept(&self.bones[sweep.hand], sweep.heading);
            let spares = self.fist_spares(sweep.body, sweep.side);
            sweep.touched_at = self.touches_when(sweep.hand, spares, from, to, sweep.bone);
        }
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
            self.show_touch(moment);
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
            // weight behind the fist carries them (`land_fist_blows`).
            let spares = self.fist_spares(body, side);
            self.fist_blows.push(FistBlow::of(&sweep, spares, h));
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
            if let Some(mover) = self.bodies[body].mover.as_mut() {
                if let Some(strike) = &mut mover.strike {
                    strike.land();
                }
                // From here on, though another punch takes its place on the next step.
                mover.coming_back[side.index()] = mover.strike;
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
                weight: sweep.weight * KG_PER_MASS,
                at: self.through_step(touched_at, share),
            });
            // How hard it turns the head decides whether it rocks the fighter
            // (`rocked.rs`).
            if struck == Struck::Head {
                self.watch_blow(on);
            }
        }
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
    /// nothing, nor does one going too slowly (`decide_which_fists_can_land`).
    pub(super) fn sweep_to_a_touch(&self, body: usize, h: f64) -> Option<Sweep> {
        let state = &self.bodies[body];
        let (rig, mover) = (state.fighter.as_ref()?, state.mover.as_ref()?);
        let side = mover
            .strike
            .as_ref()
            .filter(|strike| strike.going_out() && strike.landed.is_none() && strike.can_land)?
            .hand;
        let hand = rig.hands[side.index()];
        let bone = self.bones.get(hand).filter(|bone| !bone.splinter)?;
        let facing = Vec2 {
            x: if state.mirrored { -1.0 } else { 1.0 },
            y: 0.0,
        };
        let (from, to, heading) = self.knuckles_swept(bone, facing);
        let whole = subtract(to, from);
        if self.swept_speed(whole, h) <= LANDING_SPEED {
            return None;
        }
        let (touched_at, point, at) =
            self.fist_touch(hand, self.fist_spares(body, side), from, to, heading)?;
        let bone = self.point_holds[point].posture.bones[0];
        if bone == MISSING_BONE {
            return None;
        }
        let mut sweep = Sweep {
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
            #[cfg(test)]
            point,
            weight: tools::tool_mass_kg(ToolMode::Fist) * punch_weight(side) / KG_PER_MASS,
            stopped: 0.0,
        };
        let behind = self.weight_behind_fist(body, side, hand, sweep.way(), sweep.speed(h), h);
        sweep.weight = behind.unwrap_or(sweep.weight);
        Some(sweep)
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
            let piece = self.bone_pieces.get(index)?.as_ref()?;
            carried += piece.mass * dot(self.speed_at(index, piece.centre, h), way);
            whole += piece.mass;
            if index == hand {
                least = piece.mass;
            }
        }
        (speed > EPSILON && whole > EPSILON).then(|| (carried / speed).clamp(least, whole))
    }
}

#[cfg(test)]
mod fist_weight_tests {
    use super::*;
    use crate::simulation::soft::perpendicular;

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
