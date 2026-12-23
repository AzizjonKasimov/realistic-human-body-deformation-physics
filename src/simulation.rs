use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

mod ai_fighters;
mod balance;
mod bending;
mod blood;
mod bodies;
mod body;
mod bony_ends;
mod bruises;
mod clash;
mod cover;
mod cuts;
mod fatigue;
mod feet_on_floor;
mod fighter;
mod film;
#[cfg(test)]
mod folded_joints;
mod follow;
mod grid;
mod journal;
pub(crate) mod kept;
mod knockout;
mod lean;
mod motion;
mod mover;
#[cfg(test)]
mod on_all_cores;
mod one_ai;
mod outline;
mod pairs;
mod phases;
pub mod play;
mod practice_pool;
#[cfg(test)]
mod properties;
mod punch;
#[cfg(test)]
mod punch_form;
mod rise;
mod rocked;
#[cfg(test)]
mod self_harm;
mod shaped_bones;
mod side_fights;
mod sides;
mod sight;
#[cfg(test)]
mod skeleton_export;
mod skin_hold;
mod soft;
mod spine;
mod stance;
mod stopped_ends;
mod tendons;
mod tissue;
mod toes;
mod tools;
pub mod training;
mod tuning;

#[cfg(not(target_arch = "wasm32"))]
pub use ai_fighters::use_ais_from;
pub use blood::{BloodTrail, SkinSpot};
pub use bodies::{create_fighters, create_fighters_at, fighters_from, BodyState};
pub use body::{
    body_frame, body_frame_between, create_layered_body, create_layered_body_in, BodyFrame,
};
pub use clash::FLESH_WAYS;
pub use cover::Cover;
pub use cuts::{OpenedCut, Piece, TriangleCut};
pub use fatigue::{FatigueRates, MuscleGroup};
pub use feet_on_floor::{FeetOnFloor, FeetWatch};
pub use fighter::{
    create_side_fighter_in, create_side_fighters, create_side_fighters_at,
    create_side_fighters_with, side_fighter_frames_at, side_fighters_from, Rig,
    SIDE_FIGHTER_SPACING,
};
pub use journal::{Actor, Event, EventKind, Journal, Measure, StepNote, Subject};
pub use film::FistLook;
pub use motion::MotionSnapshot;
pub use mover::{Move, Mover};
pub use phases::{PhaseClock, PhaseTime, PhaseTimes, Pushes, Traced, TracedStage};
pub use punch::Punch;
pub use shaped_bones::BoneShape;
pub use side_fights::{
    bone_in_a_wound, play_side_fight, play_side_fight_timed, race_side_fight, GetUp, RandomMoves,
    SideFight, BONE_SHOWS_PX, JOINT_FOLDS_DEG, LIES_AFTER_SECONDS,
};
pub use sight::{Doing, LandedPunch, PunchKind, Punching, Stamina, Stepping, Struck};
pub use stance::{Carry, FootHold, HipHold, JointDrive, Limb, PostureBinding};
pub use tendons::{Muscle, Tendon, TendonEnd};
pub use tissue::SpringKind;
pub use toes::{ToeHold, Toes};
pub use tools::{swing_power, tool_geometry, tool_pose, ToolGeometry, ToolPose, ToolReach};
pub use tuning::{apply_settings, parse_settings, trying};

const EPSILON: f64 = 0.0001;
/// How far inside the world's left and right edges every point and bone is
/// kept, in pixels (`World::constrain_to_world`).
const WORLD_SIDE_MARGIN: f64 = 8.0;
/// Share of a blunt blow's knock on a point that bears on a scab there.
const BLOW_REOPEN_SHARE: f64 = 0.25;
/// How close to broken skin, in point spacings, blood has to be to get out.
const OPEN_SKIN_REACH: f64 = 1.5;
/// How far around blood trapped under the skin bruises it, in point spacings,
/// how much each trapped particle darkens it, and the most one bleed adds.
const INTERNAL_BLEED_REACH: f64 = 2.0;
const INTERNAL_BLEED_BRUISE: f64 = 0.02;
const INTERNAL_BLEED_MAX_BRUISE: f64 = 0.25;
/// Fastest blood leaves a wound, in pixels per second.
const MAX_BLOOD_SPEED: f64 = 560.0;
const FRAGMENT_TISSUE_POINT_RADIUS_SCALE: f64 = 0.36;
const FRAGMENT_TISSUE_RESISTANCE: f64 = 0.72;
const FRAGMENT_TISSUE_NORMAL_DAMPING: f64 = 0.58;
const FRAGMENT_TISSUE_TANGENTIAL_FRICTION: f64 = 0.34;
const FRAGMENT_TISSUE_ANGULAR_FRICTION: f64 = 0.18;
const SKIN_ATTACHMENT_CANDIDATES: usize = 4;
/// A wound can reopen once it is this old (seconds) and its clot has reached the
/// level below: a still-bleeding wound needs a firmer clot to count as healing.
const WOUND_REOPEN_MIN_AGE: f64 = 0.24;
const WOUND_REOPEN_ACTIVE_CLOT: f64 = 0.42;
const WOUND_REOPEN_INACTIVE_CLOT: f64 = 0.18;
pub const MISSING_ANCHOR: usize = usize::MAX;
pub const MISSING_SPRING: usize = usize::MAX;
pub const MISSING_POINT: usize = usize::MAX;
pub const MISSING_COVER: usize = usize::MAX;
pub const MISSING_BONE: usize = usize::MAX;
/// How hard a bone must be loaded to break, before `bone_strength` scales it
/// for each part.
const BONE_FRACTURE_IMPULSE: f64 = 2400.0;
/// How hard a skin point added on its own is held to a muscle point, in
/// newtons per metre; the body's come from the fat under its skin
/// (`tissue.rs`).
const DEFAULT_ATTACHMENT_STIFFNESS: f64 = 60.0;
/// The stiffness, in newtons per metre, that `World::add_spring` scales: about
/// a side of the body's muscle sheet.
pub const STANDARD_SPRING_STIFFNESS: f64 = 2000.0;
/// What `World::add_area` scales, as the newtons per metre a sheet resists
/// growing or shrinking with.
pub const STANDARD_AREA_STIFFNESS: f64 = 1000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TissueLayer {
    Skin,
    Muscle,
}

impl Default for TissueLayer {
    fn default() -> Self {
        Self::Skin
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolMode {
    Blunt,
    Sharp,
    Heavy,
    /// A bare fist, as another fighter's punch lands: its knuckles lead, the
    /// arm behind it (`tools.rs`).
    Fist,
}

impl Default for ToolMode {
    fn default() -> Self {
        Self::Blunt
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrganKind {
    LeftLung,
    RightLung,
    Liver,
    Spleen,
}

impl Default for OrganKind {
    fn default() -> Self {
        Self::Liver
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoneKind {
    Generic,
    Rib,
    /// Runs down the back of the trunk, behind the chest and belly; the
    /// front view draws it down the middle.
    Spine,
}

impl Default for BoneKind {
    fn default() -> Self {
        Self::Generic
    }
}

/// Which bone a segment is, as injury research names it, so a test can check
/// which bones a blow breaks. Pieces of a broken bone keep its part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BonePart {
    #[default]
    Other,
    Skull,
    Spine,
    Collarbone,
    Rib,
    Pelvis,
    UpperArm,
    Forearm,
    Hand,
    Thigh,
    Shin,
    Foot,
}

/// How many [`BonePart`]s there are.
pub const BONE_PARTS: usize = 12;

/// How exposed skin counts once the muscle under it has come away: below the
/// 0.35 a gently moving piece of bone needs to cut it.
const DETACHED_SKIN_EXPOSURE: f64 = 0.3;

/// How far skin under a heavy load stretches before it tears.
const SKIN_LOAD_TEAR_STRETCH: f64 = 1.35;

/// The most a blade loads a long bone, as a share of what breaks it. A blade
/// notches a long bone but does not break it; that takes a heavy chopping
/// blade (Lynn and Fairgrieve 2009).
const BLADE_LONG_BONE_LOAD: f64 = 0.9;

impl BonePart {
    pub const ALL: [BonePart; BONE_PARTS] = [
        BonePart::Other,
        BonePart::Skull,
        BonePart::Spine,
        BonePart::Collarbone,
        BonePart::Rib,
        BonePart::Pelvis,
        BonePart::UpperArm,
        BonePart::Forearm,
        BonePart::Hand,
        BonePart::Thigh,
        BonePart::Shin,
        BonePart::Foot,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            BonePart::Other => "other bone",
            BonePart::Skull => "skull",
            BonePart::Spine => "spine",
            BonePart::Collarbone => "collarbone",
            BonePart::Rib => "rib",
            BonePart::Pelvis => "pelvis",
            BonePart::UpperArm => "upper arm",
            BonePart::Forearm => "forearm",
            BonePart::Hand => "hand",
            BonePart::Thigh => "thigh bone",
            BonePart::Shin => "shin",
            BonePart::Foot => "foot",
        }
    }

    /// A long bone of a limb, the kind a knife can notch but not break.
    pub fn is_long_bone(self) -> bool {
        matches!(
            self,
            BonePart::Collarbone
                | BonePart::UpperArm
                | BonePart::Forearm
                | BonePart::Thigh
                | BonePart::Shin
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InputState {
    pub active: bool,
    pub down: bool,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub power: f64,
    pub tool: ToolMode,
    /// The punches thrown on this step (`punch.rs`), each by a body with an
    /// arm, as players pressed their keys or buttons: the body is its index
    /// in the world, 0 for the only one. Two fighters may punch on the same
    /// step, with either arm or both; holding one punch a step, a second
    /// pressed on the same step was lost.
    pub punches: [Option<(usize, Limb)>; 4],
    /// The bodies that start holding a lean back (`true`) or let it go on
    /// this step (`lean.rs`, `World::hold_lean`), as their keys or buttons
    /// do.
    pub leans: [Option<(usize, bool)>; 2],
    /// The moves side-view fighters are told to make on this step
    /// (`mover.rs`, `World::command`), each by a body, as players' keys or
    /// buttons tell them. A game passes every move here, the holds' starts
    /// and ends too, rather than calling `World::command` between steps: the
    /// step notes which arms already lie across the other fighter before any
    /// move changes what they do (`World::note_passing_parts`).
    pub moves: [Option<(usize, Move)>; MOVES_A_STEP],
}

/// How many moves side-view fighters can be told on one step
/// ([`InputState::moves`]): each of two fighters a step, a punch, and a
/// block, a duck, and a lean back each started or let go, as a player
/// pressing several keys at once, or letting go of one and pressing
/// another, can tell its fighter.
pub const MOVES_A_STEP: usize = 10;

impl Default for InputState {
    fn default() -> Self {
        Self {
            active: false,
            down: false,
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            power: 2.0,
            tool: ToolMode::Blunt,
            punches: [None; 4],
            leans: [None; 2],
            moves: [None; MOVES_A_STEP],
        }
    }
}

/// The Earth's standard gravity, in metres per second squared (CGPM 1901).
pub const STANDARD_GRAVITY: f64 = 9.80665;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Materials {
    pub fixed_dt: f64,
    /// Substeps each step is solved in (`soft.rs`), and passes of the body's
    /// contacts and joints in each.
    pub substeps: usize,
    pub contact_passes: usize,
    /// Whether each substep starts the soft constraints from the impulses they
    /// ended the last one with, as Box2D does.
    pub warm_starting: bool,
    /// Whether the solver keeps each fiber's, fat tie's, and triangle's work
    /// from a substep's first pass for its other passes (`soft::SoftReuse`):
    /// the same motion to the last bit, in less time.
    pub reuse_soft_work: bool,
    /// How fast things fall, in metres per second squared; the world turns
    /// it into pixels at the body's scale (`World::gravity_px`), so the body
    /// and its blood fall as a 1.75 m person's do however large it is drawn.
    pub gravity: f64,
    /// How fast moving tissue and bone slow by themselves, per second, apart
    /// from what the tissue's own springs damp.
    pub linear_drag: f64,
    pub point_spacing: f64,
    /// How far apart a side-view fighter's flesh is meshed, in pixels, in
    /// place of `point_spacing` (`fighter.rs`). The sandbox's spacing for
    /// now. Meshed at 15 px two fighters have 37% fewer points and a fight's
    /// step takes two thirds of the time, which phones would welcome, and at
    /// a phone's size they look the same; but bone then showed through
    /// unbroken skin in 3-4 of 100 random fights at 13-15 px, a landed
    /// fist's flesh sliding off its hand bone and shins and feet in falls,
    /// against none at 11.5 (2026-11-29, `notes/solver-and-performance.md`).
    pub fighter_point_spacing: f64,
    pub floor_friction: f64,
    pub striker_radius: f64,
    pub striker_mass: f64,
    /// Momentum-carrying mass of a swung tool, as a multiple of `striker_mass`:
    /// the arm behind the tool shoves tissue along with it.
    pub tool_inertia_scale: f64,
    /// Mass of bone a tool shoves, per unit of bone length times radius squared.
    pub tool_bone_mass_scale: f64,
    /// Most force a hand presses a tool into the body with, in tool inertia
    /// times pixels per second squared.
    pub hand_press_force: f64,
    /// How far past its strength a bone must be loaded for the break to tear
    /// out through the flesh; below it a fracture stays closed and bruised.
    pub open_fracture_overload: f64,
    pub direct_muscle_contact: f64,
    /// How firmly tissue keeps its place on the skeleton, as the frequency at
    /// which a point moved off it springs back, in hertz, and how fast that
    /// motion dies away, as a damping ratio: the tissue holding its shape
    /// round the bones, which the flat body's sheets need where no bone is
    /// near (`stance.rs`).
    pub skin_posture_hertz: f64,
    pub muscle_posture_hertz: f64,
    pub posture_damping_ratio: f64,
    /// How firmly the hips are held where the body stands, as the frequency
    /// at which the whole body would spring back on them, in hertz, and how
    /// fast that dies away: legs hold a body up about this firmly, and the
    /// body does not keep its own balance yet.
    pub hip_hold_hertz: f64,
    pub hip_hold_damping_ratio: f64,
    /// How much of its full strength the hold that carries a side-view
    /// fighter's hips may use (`Carry`), across, up, and in tilt: 1 as
    /// built, 0 leaves the fighter to stand on its own legs.
    pub carry_strength: f64,
    /// Whether a side-view fighter's legs make that hold's push, giving it
    /// back on the feet standing on the floor (`balance.rs`), rather than it
    /// pushing the hips from nowhere.
    pub legs_carry: bool,
    /// Whether a side-view fighter's foot standing on the floor grips it by
    /// how hard the floor bears it now (Coulomb's friction: `FOOT_FRICTION`
    /// times the floor's push up, as Box2D grips a contact by its normal
    /// impulse) rather than by the weight the hold on its hips gives it back
    /// (`solve_foot_holds`). That weight stands in for the floor's push while
    /// the hold carries the body, as in the game; with the hold off, as a
    /// movement AI learns (`training.rs`), it gave none, and a foot bearing
    /// the body gripped by its own leg's weight alone, 85 N, and slid: 1.9 m
    /// in a 6.4 s recording of stepping forward. Off as built, so that the
    /// fights play as before.
    pub feet_grip_by_floor: bool,
    /// How hard a foot gripping by the floor's push (`feet_grip_by_floor`)
    /// grips, as a share of that push: the shoe's coefficient of friction on
    /// the floor. 0.6 as built (`stance::FOOT_FRICTION`, the least OSHA asks
    /// of a walking surface); DeepMimic's ground has 0.9, MuJoCo's default
    /// is 1, and about 0.8 is said to grip enough for the most powerful
    /// athletic moves.
    pub floor_grip: f64,
    /// Whether a foot gripping by the floor's push (`feet_grip_by_floor`)
    /// grips by all the weight the floor bears of it, the push on its flesh
    /// lying on the floor by each end, heel and ball, as well as its hold's,
    /// and stays where it stands while that flesh bears it, though its bone
    /// has risen off its hold (`World::solve_foot_holds`). A real foot grips
    /// by all the weight on it; held by its hold's push alone, the AI's
    /// fighter standing on its lead heel's soft flesh, which bore about 0.2
    /// of its weight to the hold's 0.06 to 0.1, gripped with a third to a
    /// fifth of that, and its lead foot slid as it stepped out, its rear
    /// foot staying down (`print_replay`'s `RP_REPLAY_FEET`, 2026-12-14).
    /// Off as built, so that the fights play as before.
    pub feet_grip_by_flesh: bool,
    /// Whether the feet of a fighter moved from outside (a movement AI's,
    /// `Mover::driven`) stand where they came down, each end of a foot by
    /// itself, until it lifts or is pushed past its grip
    /// (`World::place_feet`). The hand-written moves plan where each foot
    /// stands and how its heel rises, and every step they set the heel's
    /// place on the floor off the ball's as their pose has the foot. The AI
    /// keeps no such pose: standing on a heel, its ball bearing next to
    /// nothing, it had the heel's place set down a couple of centimetres
    /// ahead of the heel again every step, so the floor pulled the foot on
    /// like a moving walkway, its grip never used up: a fighter on its rear
    /// foot alone slid up to 84 cm forward in 1.5 s with its whole weight on
    /// it (the user, 2026-12-20: "very often the AI stands on one leg and
    /// somehow slides forward and pushes the opponent"). Off as built, so
    /// that the fights play as before.
    pub feet_stand_where_put: bool,
    /// Whether a side-view fighter's skin holds every bone of it in
    /// (`skin_hold.rs`), as it does; false leaves only its closed breaks'
    /// pieces held in, near the skin, as the sandbox's body has them with
    /// `skin_holds_front` false (`hold_closed_pieces_in_the_skin`), to set
    /// the two beside each other.
    pub skin_holds_bones: bool,
    /// Whether a front-view body's skin holds every bone of it in
    /// (`skin_hold.rs`), by its own rules; false leaves only its closed
    /// breaks' pieces held in (`hold_closed_pieces_in_the_skin`), to set
    /// the two beside each other.
    pub skin_holds_front: bool,
    /// Whether the floor lifts a side-view fighter's bone that sank below
    /// it back onto it with the flesh held to it (`constrain_to_world`), as
    /// every other push moves a fighter's bone; false lifts the bone alone,
    /// to set the two beside each other.
    pub floor_lifts_flesh: bool,
    /// How far a side-view fighter's joint that has slipped out of place
    /// lets its second bone's anchor wander from where the whole joint held
    /// it, in the joint's own rest gaps when it has slipped all the way
    /// (`BoneJoint::subluxation`), and in proportion before (`sides.rs`,
    /// `solve_side_play`); 0 holds it as the sandbox's body's is held, by
    /// the gap between its anchors alone and up to
    /// `bone_joint_subluxation_slack` further apart, to set the two beside
    /// each other.
    pub fighter_slip_play: f64,
    /// How much of the floor's push on a side-view fighter's hand or foot
    /// whose joint stands at its stop the piece before the joint takes with
    /// it, as one piece (`stopped_ends.rs`): 1 all of it once the joint is
    /// well past its range, 0 none, the floor pushing the hand or foot
    /// alone, to set the two beside each other.
    pub stops_bear_floor: f64,
    /// The most a side-view fighter's calf muscles push its toes down with
    /// at the ankle, and the most the muscles in front of the shin pull
    /// them up with, in newton metres. Both are 110 as built, the ankle's
    /// one strength (`fighter::ANKLE_STRENGTH`); a person's calf is much
    /// stronger than the muscles that lift the toes, and a movement AI
    /// walking the fighter pushed its rear ankle at full strength on 23% of
    /// its steps (`training.rs`), so these test what a stronger push does.
    /// Read as the fighter is built.
    pub ankle_push_strength: f64,
    pub ankle_lift_strength: f64,
    /// How far a side-view fighter's ankle pulls its toes up from standing
    /// upright, in radians: 0.40 as built (`fighter::ANKLE_LIFT_RANGE`),
    /// about 23 degrees, the clinical figure for a foot hanging free. Under
    /// the body's weight a healthy ankle bends further: under 30 to 36
    /// degrees counts as restricted, and people measure from 8 to 52
    /// (`docs/INJURY_REFERENCE.md`, the ankle under load). The
    /// fighter's stance alone turns its rear ankle 22 degrees up, a degree
    /// from that end, and the recorded steps a movement AI follows ask it up
    /// to 14 degrees past it (`training::print_recording_ranges`). A
    /// movement AI trained on a fighter built with 0.70, 40 degrees, learned
    /// its steps no better than one built with 0.40 (the README's Recorded
    /// Motion And The Movement AI), so its fighter keeps 0.40 too. Read as
    /// the fighter is built.
    pub ankle_lift_range: f64,
    /// Whether a side-view fighter's feet bend at the toes (`toes.rs`): a
    /// bone for the toes on a joint at the ball of each foot, in the foot's
    /// own flesh, the floor bearing the ball and the toes' tip. False as
    /// built, so that the fights play as before, their feet one stiff piece
    /// each; a movement AI's fighter has them (`training.rs`), since its rear
    /// ankle stood at its toes-up stop on a third of its steps forward,
    /// rolling over a foot that could not bend. Read as the fighter is
    /// built.
    pub fighter_toes: bool,
    /// Whether a side-view fighter is built in a boxer's stance and stands
    /// in it (`profile::boxer_stance`): the hips between the feet and
    /// turned side-on, the rear leg reaching back nearly straight to a foot
    /// on its ball. False as built, so that the fights play as before, in
    /// the game's own stance (`profile::stance`), whose rear leg folds
    /// forward under the hips with its ankle 2 degrees from the end of its
    /// range; a movement AI's fighter stands in a boxer's, the stance the
    /// recordings it learns from were made in. Read as the fighter is built.
    pub boxer_stance: bool,
    /// Whether a side-view fighter's muscles take time to pull and to let
    /// go (`JointDrive::activation`): each way's muscles across a joint are
    /// switched on toward what the joint asks of them over about 15 ms and
    /// off over about 50 ms (Thelen 2003's activation and deactivation
    /// times, OpenSim's defaults), and give no more than they have switched
    /// on. Muscles that answer at once let the movement AI reverse every
    /// joint 30 times a second at full strength, and it shook its way
    /// forward (run free15, the user's report, 2026-12-06). False as built,
    /// so that the fights play as before; a movement AI's fighter can have
    /// them (`--set muscle_activation=true`). Read as each substep solves
    /// the joints.
    pub muscle_activation: bool,
    /// Whether the muscles switch on as far as their joint asks of them, its
    /// spring and its damping as it turns now (`JointDrive::wanted`), rather
    /// than as far as one more round of the solver would bring them. A round
    /// judges a joint by the two pieces it joins, and adds to what the
    /// muscles give only the little those two, loose, would let them: about a
    /// ninth of what is missing at a hip and a twentieth at an ankle. Taken
    /// for what was asked, it left them switched on hardly past what they
    /// gave already, so whatever their speed cost them they did not make up,
    /// and that loss came back 9 to 17 times over: standing or stepping, the
    /// hips gave 72 to 80% of what their aims asked, the ankles 51 to 62, the
    /// arms about 60 and the neck 48, where the knees, between two heavy
    /// pieces, gave 95 and the MuJoCo copy's legs 95 to 102. The AI's fighters
    /// stepped 14 cm with the lead foot where the copy's, begun from the same
    /// posture with the same commands, stepped 26, and fell forward over it
    /// (2026-12-20, the user: "there are too many falls"). False as built; on
    /// for every fighter the AI moves (`training::as_the_ais_learned`). Read
    /// as each substep solves the joints.
    pub muscles_asked_whole: bool,
    /// Whether a side-view fighter's muscles pull weaker the faster they
    /// shorten and harder while they are stretched, in what the joint gives
    /// and not only in how they tire (`JointDrive::fastest`,
    /// `stance::speed_strength`): Hill's hyperbola shortening (Hill 1938),
    /// to nothing at the joint's fastest, and up to 1.4 times their held
    /// strength stretched. False as built; a movement AI's fighter can have
    /// it (`--set muscle_speed_strength=true`). Read as each substep solves
    /// the joints.
    pub muscle_speed_strength: bool,
    /// How many more times, after each of a substep's passes, a side-view
    /// fighter's joints hold its bones together against where the floor
    /// has just put them, the floor last (`soft.rs`): as PhysX and Unity
    /// give a jointed character more solver iterations of its own (PhysX's
    /// `setSolverIterationCounts`, Unity's `Rigidbody.solverIterations`).
    /// A joint's hold is a soft constraint, as stiff as
    /// its two pieces' mass allows, about the light arm's or shin's, and the
    /// floor puts a sunken bone back after it in each pass: landing on an
    /// arm or a shin, the floor stopped the light piece and only about a
    /// tenth of its push reached the heavy trunk through the joint each
    /// pass, so the joint was squeezed 1 to 2.5 cm open and slipped or tore
    /// while still inside its range (`self_harm::print_self_harm`, 2026-12-07:
    /// 7 to 9 joints hurt in 48 tries, the muscles' settings on or off).
    /// With 2, none, at no cost the check can see. 0 as built, so that the
    /// fights play as before; a movement AI's fighter can have them
    /// (`--set joint_floor_passes=2`).
    pub joint_floor_passes: usize,
    /// How many of its actions late a movement AI senses its fighter's body
    /// and the other fighter (`World::sensed_late`), where its move, the
    /// move's age and its own last action reach it at once, as a person's
    /// intentions do: a person feels their own body late, spinal reflexes
    /// answering a stretch 20 to 50 ms after it and long-latency responses
    /// 50 to 100 ms (Pruszynski and Scott 2012), and sees later still. An AI
    /// sensing the present at every action can correct its joints 30 times
    /// a second, and the one AI's aims shook its trunk 70 times as much as
    /// the recorded person's where the body held still shook it once
    /// (`print_punch_reach_and_shake`, `print_still_shake`, 2026-12-07). 0
    /// as built; an action is a thirtieth of a second. The user's direction,
    /// 2026-12-07: give the body a person's limits and let the AI find a
    /// person's ways (`--set ai_sense_delay=1`). Read as the AI senses.
    pub ai_sense_delay: usize,
    /// Whether the one AI sees its hips' and joints' speeds as the solver
    /// carries them on, over the world's last step (`previous` a step
    /// behind, `soft.rs`), and how fast its pelvis and chest lean, where it
    /// saw the change over its last action, 33 ms, and no lean's speed
    /// (`one_ai::free_observation`, `present_motion`): speed feedback damps
    /// a wobble, and one averaged over 33 ms lags a wobble of 5 to 10 Hz by
    /// 30 to 60 degrees (the 2026-12-08 review); DeepMimic, AMP and
    /// legged_gym give the simulator's present velocities, the body's own
    /// turning speed among them. Off as built, so that the AIs trained
    /// before see what they learned on; the AI's fighter's setting.
    pub ai_present_speeds: bool,
    /// Whether the one AI follows targets, a body AI under a move list (the
    /// user's decision, 2026-12-12): a copy of the hand-written moves
    /// (`mover::Mover`), fed the same keys and moving no body, works out
    /// where its fists, hips and chest should be (`Mover::pose`), and the AI
    /// sees those targets now and a moment ahead in place of its move and
    /// the move's age (`one_ai::TARGETS_SEEN`), which it sees as zeros in
    /// play; training pays it for being near them (`training::Practice::
    /// target_pay`). Off as built, so that the AIs trained before see what
    /// they learned on; the AI's fighter's setting.
    pub ai_targets: bool,
    /// With `ai_targets`, the AI still sees its move and the move's age in
    /// play, as an AI that learned with them showing does (one helped by a
    /// move list, `training::Practice::target_help`); off, they are zeros
    /// in play, as an AI under a move list learned them hidden.
    pub ai_targets_keep_moves: bool,
    /// Whether the one AI sees the other fighter's whole body: where each
    /// part of it is from the AI's own hips and how fast it moves
    /// (`one_ai::BODY_PARTS`, `body_seen`), after its own last action, and
    /// last of all how far off its place it stands (`ai_keeps_place`). Until
    /// 2026-12-21 it saw only where the other's jaw is, so it could not see
    /// a punch coming or where a fallen fighter lies; the user's decision of
    /// that day, for what the AI is to learn next. Off as built, so that the
    /// AIs trained before see what they learned on; the AI's fighter's
    /// setting, in the `settings.txt` of every AI exported since
    /// (`export_to_engine.py`).
    pub ai_sees_body: bool,
    /// Whether the one AI's fighter has a place of its own, where its steps'
    /// keys send it and each step lasts until it stands (`one_ai::
    /// place_kept`), for an AI that sees how far off it is (`ai_sees_body`):
    /// practice pays it for standing there (`pair_env.PLACES`), so that a
    /// step's key takes it as far back as in and it comes back after a punch.
    /// The user, 2026-12-21: "the AI would not want to step back almost never
    /// when I would press the button"; paid by its hips' speed, it leaned
    /// back instead. Off as built, for the AIs that did not learn with it; in
    /// the `settings.txt` of those that did (`export_to_engine.py`).
    pub ai_keeps_place: bool,
    /// How stiffly and how calmly the muscles of a side-view fighter the AI
    /// moves hold each joint toward its aim, as a share of how they are
    /// built (`JointDrive::stiffness` and `damping` both; their strength
    /// unchanged): a probe of whether how tight the AI's joints are moves
    /// its shake and its punches (2026-12-13, the user's idea that a person
    /// standing still keeps their muscles squeezed, which the AI cannot).
    /// The hand-written moves that get a fighter up keep the muscles they
    /// were made for, as they keep `muscle_rise`'s. 1 as built, so that the
    /// fights play as before. Read as each substep solves the joints.
    pub ai_joint_stiffness: f64,
    /// How long each muscle of a side-view fighter the AI moves takes to
    /// change how hard it pulls by its whole strength, building up or
    /// letting go, in seconds (`JointDrive::rise`, as the neck's and head's
    /// take `NECK_RISE_SECONDS`, which they keep if it is longer; the
    /// hand-written moves that get a fighter up keep the muscles they were
    /// made for, `World::muscle_rise_of`). A person's
    /// muscles build force over tens of milliseconds and let it go as
    /// slowly. With muscles whose pull follows what is asked of it at once
    /// (`muscle_activation` caps it but lets it drop at once and rise within
    /// 15 ms), the movement AI's hip aims jumping from one action to the
    /// next jolted the light pelvis between the hips and the lower back,
    /// and the trunk shook 21 to 25 times the recorded person's
    /// (`print_still_shake` with `RP_JOLTS`, 2026-12-07: the muscles carried
    /// the pelvis's jolts, the flesh and the feet next to nothing). 0 as
    /// built, so that the fights play as before; the user's direction,
    /// 2026-12-07: give the body a person's limits and let the AI find a
    /// person's ways (`--set muscle_rise=0.1`). Read as each substep solves
    /// the joints.
    pub muscle_rise: f64,
    /// How long, in seconds, the muscles of a side-view fighter the AI moves
    /// take to follow what it asks of them (`World::aim_joints`): each step
    /// each joint's aim moves `1 - exp(-step / muscle_lag)` of the way from
    /// where it was toward the turn the AI asks, where at 0 it is there at
    /// once, while the muscles' stiffness and damping still answer a push at
    /// once. A person's muscle switches on some tens of milliseconds after
    /// it is told to, and its pull builds after that (Thelen 2003's
    /// activation times, 15 ms on and 50 off; the twitch's rise), so what
    /// it is asked reaches the joint smoothed. The one AI's hip aims jumped
    /// by a fresh random 17 degrees every action (a thirtieth of a second),
    /// each jump reaching the joint whole within a step, its aim's speed
    /// with it (the muscles' damping holding the joint to it), and the
    /// pelvis between the hips and the lower back took each as a kick: the
    /// trunk shook 21 to 26 times the recorded person's, and capping how
    /// fast the muscles' pull changes (`muscle_rise`) took out only the
    /// sharpest part (2026-12-07). The hand-written moves that get a fighter
    /// up follow at once, as before. 0 as built, so that the fights play
    /// as before (`--set muscle_lag=0.05`). Read as each step aims the
    /// fighter's joints.
    pub muscle_lag: f64,
    /// Whether a side-view fighter's muscles whose strength goes with their
    /// speed (`muscle_speed_strength`) are, in each pass, as strong as the
    /// speed the joint turns at once they have pulled lets them
    /// (`JointDrive::give_at_own_speed`), each substep starting from the
    /// last one's impulse as the muscles had it, rather than as strong as
    /// the speed it turned at before they pulled. A muscle's strength falls
    /// steeply with its speed, a brake far harder than a fighter's light
    /// pieces take in one pass, and read from the speed before, the cap
    /// overshot and swung back, pass after pass: the one AI's trunk shook
    /// 24.4 times the recorded person's at 4 substeps, 15.5 at 8 and 10.1 at
    /// 32 in the same fights, 27.7 and 13.8 with only this feature of the
    /// muscles on, where with only their switching on the substeps
    /// mattered little (2026-12-07). Two tries that failed: holding the
    /// strength read as the substep began through its passes shook more
    /// (27.9 at 4 substeps); and capping the warm start too, judged from
    /// the joint's two pieces alone, left the muscles a fraction of their
    /// strength each substep and the fighters fell where they stood. False
    /// as built, so that the fights play as before (`--set
    /// muscle_speed_implicit=true`). Read as each substep solves the joints.
    pub muscle_speed_implicit: bool,
    /// Whether a side-view fighter's foot standing flat on the floor rests
    /// on its heel as well as its ball. The floor bears both ends of a
    /// foot's bone at one height, the pressed sole under its ball
    /// (`BoneSegment::sole`), and the bone is built sloping, its heel end
    /// 1.7 to 2.1 cm higher than its ball: so a foot flat on the floor
    /// stands on its ball alone, and its heel bears nothing until the foot
    /// has tipped back about 7 degrees (`toes::tests::print_toes`: the
    /// floor bore a standing fighter's heels with 0 N). With this, the heel
    /// rests as far above the ball as it is built (`FootHold::heel_rest`),
    /// and a flat foot bears on both. False as built, so that the fights
    /// play as before, and for a movement AI's fighter too: trained on feet
    /// resting flat, it tracked its moves worse and fell twice as often,
    /// above all standing (the README's Recorded Motion And The Movement
    /// AI); why is not found. Read as the fighter is built.
    pub feet_rest_flat: bool,
    /// Whether a side-view fighter's foot without toes rests on pads as
    /// thick as a real foot's: its bone's heel end on a heel pad of 18 mm,
    /// its ball end on 11 mm of flesh, each pressed to `HEEL_PAD_LOADED` of
    /// its thickness under the body's weight (`fighter.rs`), the flesh
    /// further under the bone bearing as the bone it stands for does. The
    /// figure's foot bone runs high through the foot, from beside the ankle
    /// to above the ball: taken all for pad, the 3.7 cm of flesh under its
    /// ball and the 5.8 cm under its heel let the AI's fighter's lead heel
    /// sink about 4 cm under a third of its weight, where a real heel, its
    /// bone on a pad about 18 mm thick, sinks about 1 cm under all of it
    /// (the user's direction of 2026-12-14: an engine realistic in grip,
    /// friction and weight). False as built, so that the fights play as
    /// before. Read as the fighter is built.
    pub firm_feet: bool,
    /// Whether a side-view fighter's knees and elbows bear on the floor on
    /// bone, as high as a real knee's and elbow's joints stand over it
    /// (`bony_ends.rs`), rather than on their flesh alone, which the body's
    /// weight squashes until the joint meets the floor. On for the AI's
    /// fighters (`training::as_the_ais_learned`), which get up off their
    /// knees by themselves. False as built, so that the fights play as
    /// before. Read as the fighter is built.
    pub firm_joints: bool,
    /// Whether the side-view fighters the engine builds
    /// (`create_side_fighters`) are moved by the movement AI rather than by
    /// the hand-written moves (`ai_fighters.rs`): each stands, steps toward
    /// the other fighter or away, and throws a jab or a cross, each move
    /// followed by the AI trained on it, on the body it learned on (feet
    /// that bend at the toes, gripping by the floor's push as it learned,
    /// `training::as_the_ais_learned`). False as built, so that the fights
    /// play as before. Read as the fighters are built.
    pub fighters_by_ai: bool,
    /// Whether a fighter the movement AI moves gets up by its AI when it
    /// goes down, rather than by the hand-written get-up (`rise.rs`): it is
    /// down for the fight's rules as before (`World::fighter_fallen`), but
    /// its AI goes on moving it, asked to stand, with no hold on its hips or
    /// chest, until it stands on its feet (`rise::Down::ai_up`); knocked out,
    /// it lies limp for its time first, its muscles then coming back as they
    /// do. For an AI that has practised it (`riser.py`, `merge_riser.py`; the
    /// user's go of 2026-12-20, after the first try in the engine's own
    /// practice on 2026-12-11), by its run's settings. False as built, so
    /// that the fights play as before.
    pub ai_gets_up: bool,
    /// How firmly legs that carry a fighter's hips push them across toward
    /// where its pose puts them over its feet, and keep its pelvis tilted
    /// as the pose has it, in hertz on the body's weight and on its turning
    /// about its hips (`balance.rs`).
    pub legs_across_hertz: f64,
    pub legs_tilt_hertz: f64,
    /// How firmly those legs hold the hips up at the height the pose puts
    /// them over the feet, on top of the weight they bear, in hertz on the
    /// body's weight; 0 bears the weight alone.
    pub legs_up_hertz: f64,
    /// How much a blow must change how fast a side-view fighter's head
    /// turns, within the blow, to knock it out, in radians a second; and how
    /// fast, from one substep to the next, in radians a second squared
    /// (`knockout.rs`).
    pub knockout_turn: f64,
    pub knockout_spin: f64,
    /// How long a side-view fighter knocked out by a blow just past either
    /// limit lies limp before it comes to and gets up, in seconds, and how
    /// much longer for each whole limit past it (`rise.rs`).
    pub knockout_seconds: f64,
    pub knockout_more_seconds: f64,
    /// Whether a punch to the head of a side-view fighter the movement AI
    /// moves can rock it, concussed but on its feet, with the chance a blow
    /// that turns the head as hard has of concussing a person (`rocked.rs`).
    /// False as built, so that the game's own fighters play as before; on
    /// for the AI's (`training::as_the_ais_learned`).
    pub rocked_by_blows: bool,
    /// How much a blow must change how fast the head turns, in radians a
    /// second, to rock a fighter at even odds (Rowson et al. 2012's 28.3);
    /// how long a rocked fighter's muscles lose their tone, in seconds; and
    /// how long it stays dazed (`rocked.rs`).
    pub rock_even_odds: f64,
    pub rock_lapse_seconds: f64,
    pub rock_dazed_seconds: f64,
    /// Whether a side-view fighter's punch counts, and moves or hurts what it
    /// meets, only where its fist is seen to touch (the user's rule of
    /// 2026-12-15: "this is unacceptable for me. I don't want this to happen
    /// again", after about half the punches counted on a head never showed
    /// the fist on it). Its fist lands in each substep, over the motion the
    /// solve gave it (`World::land_strikes`), not once a step over the path
    /// before the solver, which ran up to 12 cm past where the arm held it;
    /// only once its own skin touches other skin (`World::fist_touch`); its
    /// blow goes to the bone under the skin it touched and to no other
    /// (`measure_fist_blow`), and the punch counts on that bone's part; and
    /// the step is drawn at the moment it touched (`World::blend_motion`).
    /// False as built, so that the game's own fighters play as before; on
    /// for the AI's (`training::as_the_ais_learned`).
    pub fist_lands_solved: bool,
    /// Whether the weight behind a side-view fighter's landed fist is the
    /// momentum its arm carries along the punch, over the fist's speed
    /// (`World::weight_behind_fist`), rather than a boxer's 2.9 kg behind
    /// every cross and 0.45 of it behind every jab: a whip of the forearm
    /// whose upper arm has stopped lands with about the hand's and half the
    /// forearm's weight, as a slap does, and a punch the shoulder still
    /// drives with nearly the whole arm's (the user's request of 2026-12-16,
    /// after the fastest AI's punches "felt more like slaps"). False as
    /// built, so that the game's own fighters play as before; on for the
    /// AI's (`training::as_the_ais_learned`).
    pub fist_weight_from_arm: bool,
    /// Whether a side-view fighter's landed punch moves the struck head by
    /// its blow alone (`World::land_fist_blows`): from the fist's landing
    /// until its punch is over, its arm does not also meet the struck
    /// fighter's skull bone on bone (`clash.rs`), the fist's tool contact is
    /// not left pressing in the solver over the rest of the step
    /// (`World::press_out_of`), and the dent its knuckles press in the face
    /// carries no momentum of its own, so the blow is not cut by it
    /// (`shove_tissue`; the dent took 26 to 40% off a blow and hardly moved
    /// the head). Each of those pushed the head again for the one hit: with the blow and the arm meeting the skull both on, a
    /// cross's landing turned the head 15 to 22 rad/s within a blow, with
    /// either alone 9 to 15 (2026-12-16, `print_hit_anatomy`), where a real
    /// punch is one hit, the arm's momentum shared with the head (Nakano et
    /// al. 2008). False as built, so that the game's own fighters play as
    /// before; on for the AI's (`training::as_the_ais_learned`).
    pub punch_hits_once: bool,
    /// Whether a side-view fighter's fist on its way out, but going too
    /// slowly to land (`punch::LANDING_SPEED`), presses on the other fighter
    /// as any limb does: bone on bone through the flesh between them
    /// (`World::measure_clashes`), and with no dent of its own
    /// (`World::land_strikes`). Treated as a fist in flight it fell between
    /// the two: its bones passed the other's, for its knuckles to land
    /// instead, and as it never landed, its landing's dent was pressed in
    /// again on every substep. A cross setting off against a forehead that
    /// came forward into it pressed the skin in 3 px that way, down past the
    /// skull's outline, and bone showed through whole skin (2026-12-22,
    /// `inspect::followed_skin`). A contact too slow to count as a hit is
    /// still a contact, as Box2D solves it. False as built, so that the
    /// game's own fighters play as before; on for the AI's
    /// (`training::as_the_ais_learned`).
    pub slow_fists_press: bool,
    /// Whether the world's sides hold a side-view fighter's limbs off by the
    /// flesh round their bones, each bone pushed back with its flesh as one
    /// piece (`World::hold_limbs_off_the_sides`), as `floor_lifts_flesh` has
    /// the floor lift one with its flesh. Each point of flesh and each end of
    /// a bone stopped at the side by itself, a heel against it was pressed
    /// flat and its bone came out of the foot, up to 12 px for a frame or
    /// two: at the edge of the picture, where the ring of the game's
    /// hand-written fighters keeps them from going and the AI's, whose steps
    /// are longer, does not (2026-12-22). False as built, so that the game's
    /// own fighters play as before; on for the AI's
    /// (`training::as_the_ais_learned`).
    pub sides_hold_flesh: bool,
    /// Whether the flesh round a side-view fighter's head and neck joints
    /// moves with its nearer bone alone (`World::unshare_neck_flesh`), not
    /// shared between the skull and the neck's bone, or the neck's and the
    /// chest's, and moved with both (`sides::share_of`). Shared, that flesh
    /// held the head to the neck and the neck to the chest almost rigidly
    /// while a blow landed: given an Olympic boxer's straight punch with no
    /// fist (16 N s at the jaw), the head kept a third of it after 17 ms, the
    /// chest and arms 70%, and it was thrown 29 g and turned 1,800 rad/s²,
    /// where the head, neck and chest as a jointed chain keep 60 to 75% in the
    /// head and a crash-test dummy's head was thrown 58 g and turned 6,343
    /// rad/s² (Walilko, Viano and Bir 2005); cutting the flesh's links, its
    /// ties and the neck's muscles changed little (2026-12-16,
    /// `print_head_momentum`). False as built, so that the game's own
    /// fighters play as before; on for the AI's
    /// (`training::as_the_ais_learned`).
    pub neck_flesh_unshared: bool,
    /// How stiffly, in hertz, and how damped a side-view fighter's head and
    /// neck joints hold their bones together (0: as every joint,
    /// `bone_joint_hertz` and `bone_joint_damping_ratio`). A real neck is a
    /// column of small joints and soft tissue, through which the head moves
    /// almost freely for the 10 ms of a punch (a crash-test dummy's head
    /// thrown 58 g and turned 6,343 rad/s² by Olympic boxers' straight
    /// punches, about a free head's, Walilko, Viano and Bir 2005); held at
    /// every joint's 60 Hz, twice critically damped, the engine's head took
    /// 35 g and 3,705 rad/s² of a 16 N s blow at the jaw, where free it would
    /// take 76 g and 9,765, the pins carrying most of the blow into the neck
    /// and the chest (2026-12-17, `print_head_impulse`). Held softer than
    /// every joint, they slip out of place and tear by the load they carry,
    /// not by how far they give under it (`World::stretch_under_load`).
    pub neck_pin_hertz: f64,
    pub neck_pin_damping_ratio: f64,
    /// `neck_pin_hertz` and `neck_pin_damping_ratio` for the head's joint
    /// alone, the skull on the neck (0: as `neck_pin_*`). Both neck joints at
    /// 17 Hz let the struck head move almost as if free, but a fighter the AI
    /// moved fell twice as often in its fights (95 against 49 in 40, run
    /// long17, 2026-12-17): its whole neck wobbled on the chest as it moved,
    /// where a real neck's braced muscles hold it.
    pub head_pin_hertz: f64,
    pub head_pin_damping_ratio: f64,
    /// How far up the skull's bone from its base a side-view fighter's head
    /// turns on its neck, in millimetres (0: at the base, as built). The
    /// skull's base stands at the jaw's height, where punches aim
    /// (`mover::AIM_UP_THE_SKULL`), so a punch at the jaw ran through the
    /// head's pivot and could hardly turn it; a real head turns on the
    /// occipital condyles, 27 mm behind and 43 mm below its centre of mass
    /// (van der Horst 2002, after de Jager 1996), where the engine's head
    /// joint stood 62 mm below it, so a jaw punch, about 65 mm below the
    /// centre (Viano et al. 2005), passes about 2 cm under the pivot.
    pub skull_pivot_raise_mm: f64,
    /// How many times as stiff as built the flesh a side-view fighter's neck
    /// bone carries is (0: as built): its springs, the ties of its skin to
    /// the flesh under it, and its triangles' hold on their area. The 2D
    /// neck's flesh, light points on stiff springs, held the struck head
    /// with the chest's weight behind it while a punch landed: it took back
    /// most of the head's turning through the skull's bony flesh
    /// (`carry_bony_flesh`; 2026-12-16 and 12-17, `print_head_impulse`),
    /// where a real neck's tissue lets the head move almost as if free for
    /// the 10 ms of a punch, the neck carrying about 29% of it (the dummy's
    /// 994 N of a 3,427 N punch, Walilko, Viano and Bir 2005).
    pub neck_flesh_give: f64,
    /// How many times as stiff as built the flesh a side-view fighter's
    /// lower back and chest bones carry is (0: as built), as
    /// `neck_flesh_give` softens the neck's. For the same aims the engine's
    /// back bent about a tenth less far than the MuJoCo copy's rigid one,
    /// and in the AI's standing moves its middle back bent forward 0.12 rad
    /// where the copy's bent 0.19, the copy's fighter keeping its weight
    /// over its feet in a boxer's crouch where the engine's tipped back over
    /// its rear foot (the user's eye, 2026-12-18; `stand_check.py`).
    pub back_flesh_give: f64,
    /// Whether a side-view fighter's back is built of vertebrae (`spine.rs`):
    /// five in the lower back and the chest's twelve in three blocks, each
    /// turning on the next within a real level's range, bent by
    /// one long muscle across the lower back and one across the chest's. Off
    /// as built, so that the game's fighters and the AIs trained before it
    /// keep the two rods they had (2026-12-19).
    pub fighter_spine: bool,
    /// How many times as stiff as a real level's the discs and ligaments of
    /// such a back are (`spine::LEVELS`), for trials.
    pub spine_stiffness: f64,
    /// How many times as fast as holding still the side-view fighters' arm
    /// muscles tire shortening at their fastest, as they do throwing a punch
    /// (`fatigue.rs`): 1 at the rates measured on muscles holding still, and
    /// 0 never tiring at all. Half the hand-written fighters' for the AI's
    /// (`training::as_the_ais_learned`).
    pub muscle_fatigue: f64,
    /// The dermis's shear modulus at small strain, in pascals, and its
    /// thickness, in metres; it stiffens `skin_stiffening_ratio` times once
    /// stretched past `skin_stiffening_stretch` of its length (`tissue.rs`).
    pub skin_shear_modulus: f64,
    pub skin_thickness: f64,
    pub skin_stiffening_stretch: f64,
    pub skin_stiffening_ratio: f64,
    /// How far living skin is stretched past the length it would shrink to
    /// cut free, along the body and limbs and around them.
    pub skin_prestretch_along: f64,
    pub skin_prestretch_across: f64,
    pub skin_damping_ratio: f64,
    /// How thick the fat under the skin is, in metres: it moves with the skin
    /// and shears over the muscle with `fat_shear_modulus`, in pascals.
    pub subcutaneous_fat_thickness: f64,
    pub fat_shear_modulus: f64,
    pub fat_damping_ratio: f64,
    pub skin_tear_stretch: f64,
    pub skin_tear_impulse: f64,
    /// Relaxed muscle's shear modulus along its fibers and across them, in
    /// pascals, and where and how much each stiffens as it stretches.
    pub muscle_fiber_shear_modulus: f64,
    pub muscle_cross_shear_modulus: f64,
    pub muscle_fiber_stiffening_stretch: f64,
    pub muscle_fiber_stiffening_ratio: f64,
    pub muscle_cross_stiffening_stretch: f64,
    pub muscle_cross_stiffening_ratio: f64,
    pub muscle_damping_ratio: f64,
    /// How fast muscle on a bone springs back to where it sits on it, in
    /// hertz, and how fast that dies away: soft tissue on the limbs rings at
    /// 10 to 55 Hz after a jolt and settles within a cycle or two, the
    /// faster the more the muscle is braced, as the guard's is. At 20 Hz,
    /// against the pinned joints of real gravity, a blow that turned the
    /// forearm about the elbow dragged its flesh off its bone, leaving the
    /// bone outside the skin (`shoulder_blunt`, 21 of 45 sweep runs; none
    /// at 30). The sole's skin and fat are bound to the foot's bones by
    /// fascia over little muscle, and hold them at the top of that range
    /// (`foot_tie_hertz`): tied as loosely, a bat's barrel catching the foot
    /// dragged its bone out from under its light flesh.
    pub bone_tie_hertz: f64,
    pub foot_tie_hertz: f64,
    pub bone_tie_damping_ratio: f64,
    /// How far past the guard the flesh round the elbow rests, in radians: a
    /// relaxed elbow rests part way open (`rest_flesh_round_joints`); none
    /// rests it in the guard, as the body is built.
    pub elbow_rest_opening: f64,
    /// How near a punch's pose, in radians, an arm throwing it goes on
    /// pulling with all its strength (`punch.rs`): the muscles of a punch
    /// are fully active, not braced as the guard's.
    pub punch_full_pull: f64,
    /// How long a punch takes to reach its pose, and to come back to the
    /// guard, in seconds (`punch.rs`).
    pub punch_out_seconds: f64,
    pub punch_back_seconds: f64,
    /// How far short of straight a punch leaves the elbow, and how far above
    /// level the line from the shoulder to the fist rises, in radians
    /// (`punch.rs`).
    pub punch_elbow_bend: f64,
    pub punch_rise: f64,
    /// How far the trunk leans into a punch at the lower back, in radians,
    /// and how long it takes to lean that far (`punch.rs`): seen from the
    /// front, the body's turn into a straight punch, which carries the
    /// shoulder toward what it hits, shows as a lean toward it.
    pub punch_lean: f64,
    pub punch_lean_seconds: f64,
    /// How far a punch shifts the body's weight toward what it hits, in
    /// metres (`punch.rs`): the hips go with it as the legs push.
    pub punch_hip_shift: f64,
    /// How long the body takes to come back upright and over its feet
    /// after a punch, in seconds (`punch.rs`).
    pub punch_recover_seconds: f64,
    /// How far a fighter leans back, away from the other, at the lower
    /// back, in radians, how long it takes to lean that far, and how long
    /// to come back upright once let go, in seconds (`lean.rs`): seen from
    /// the front, pulling the head back out of a punch's way shows as a
    /// lean away from it.
    pub lean_back: f64,
    pub lean_back_seconds: f64,
    pub lean_recover_seconds: f64,
    /// How far a lean back shifts the body's weight away from the other
    /// fighter, in metres (`lean.rs`): the hips go back as the head does.
    pub lean_hip_shift: f64,
    pub muscle_fiber_rupture_damage_floor: f64,
    pub muscle_tear_stretch: f64,
    pub muscle_tear_impulse: f64,
    pub muscle_exposed_tear_impulse: f64,
    pub contusion_load_threshold: f64,
    pub contusion_decay: f64,
    pub contusion_tear_weakening: f64,
    pub tissue_fatigue_stretch_threshold: f64,
    pub tissue_fatigue_load_threshold: f64,
    pub tissue_fatigue_rate: f64,
    pub tissue_fatigue_decay: f64,
    pub tissue_fatigue_tear_weakening: f64,
    pub tissue_plastic_stretch_threshold: f64,
    pub tissue_plastic_compression_threshold: f64,
    pub tissue_plastic_rate: f64,
    pub tissue_plastic_limit: f64,
    pub tear_propagation_stress_threshold: f64,
    pub tear_propagation_fatigue_threshold: f64,
    pub tear_propagation_load_threshold: f64,
    pub max_tear_propagations_per_step: usize,
    pub muscle_crush_rupture_load_threshold: f64,
    pub muscle_crush_rupture_damage_threshold: f64,
    pub max_muscle_crush_ruptures_per_step: usize,
    pub cavity_load_threshold: f64,
    pub cavity_pressure_stiffness: f64,
    pub cavity_pressure_load_scale: f64,
    pub cavity_non_heavy_pressure_load_cap: f64,
    pub cavity_pressure_decay: f64,
    pub cavity_min_area_fraction: f64,
    pub cavity_tissue_push: f64,
    pub cavity_contusion_pressure: f64,
    pub cavity_rupture_pressure: f64,
    pub cavity_rupture_load_scale: f64,
    pub cavity_non_heavy_rupture_load_scale: f64,
    pub cavity_rupture_min_collapse: f64,
    pub max_cavity_ruptures_per_step: usize,
    pub organ_pressure_damage_threshold: f64,
    pub organ_load_damage_threshold: f64,
    pub organ_fragment_damage_threshold: f64,
    pub organ_penetration_impulse: f64,
    pub organ_penetration_cut_radius: f64,
    pub organ_penetration_damage: f64,
    pub organ_damage_rate: f64,
    pub organ_rupture_damage: f64,
    pub organ_bleed_pressure: f64,
    pub rib_organ_puncture_impulse: f64,
    pub rib_organ_puncture_radius: f64,
    pub rib_organ_puncture_damage: f64,
    pub max_rib_organ_punctures_per_step: usize,
    pub max_organ_penetrations_per_step: usize,
    pub max_organ_ruptures_per_step: usize,
    pub max_total_organ_ruptures: usize,
    pub skin_flap_load_threshold: f64,
    pub skin_flap_stress_threshold: f64,
    pub skin_flap_cut_radius: f64,
    pub max_skin_flap_detachments_per_step: usize,
    /// How far, in thicknesses of the fat under the skin, the skin can slide
    /// over the muscle before the fat tears, and before it tears under a
    /// crushing load (`attachment_break_impulse`).
    pub fat_tear_shear: f64,
    pub fat_loaded_tear_shear: f64,
    pub attachment_break_impulse: f64,
    pub bone_fracture_impulse: f64,
    pub max_bone_fracture_depth: i32,
    pub min_bone_fragment_length: f64,
    pub min_rib_fragment_length: f64,
    pub secondary_bone_fracture_impulse_scale: f64,
    pub bone_damping: f64,
    pub bone_angular_damping: f64,
    pub bone_torque_scale: f64,
    pub fracture_spin_scale: f64,
    pub bone_attachment_break_impulse: f64,
    /// How far muscle can be pulled off its place on a bone before it tears
    /// away from it, in millimetres, and how far under a crushing load
    /// (`bone_attachment_break_impulse`).
    pub bone_tie_tear_mm: f64,
    pub bone_tie_loaded_tear_mm: f64,
    /// How stiffly a joint holds its bones together and within their range
    /// of motion, as frequencies in hertz (Box2D's joints, 60 Hz at most a
    /// quarter of the substep rate), and how heavily that is damped.
    pub bone_joint_hertz: f64,
    pub bone_joint_angle_hertz: f64,
    pub bone_joint_damping_ratio: f64,
    pub bone_joint_subluxation_stretch: f64,
    pub bone_joint_subluxation_impulse: f64,
    pub bone_joint_subluxation_angular: f64,
    pub bone_joint_subluxation_slack: f64,
    pub bone_joint_subluxation_stiffness_scale: f64,
    pub joint_ligament_damage_radius: f64,
    pub joint_ligament_damage_load_scale: f64,
    pub joint_ligament_damage_contusion_scale: f64,
    pub bone_joint_break_stretch: f64,
    pub bone_joint_break_impulse: f64,
    pub bone_joint_angular_break: f64,
    pub post_fracture_joint_max_stretch: f64,
    /// How far past its rest gap a torn or loosened joint lets its bones
    /// part, in pixels (at least `post_fracture_joint_max_stretch` times the
    /// gap): a dislocated joint's ends lie about a joint's width apart, 2-3
    /// cm, held there by its capsule and the muscles across it. At 34 px
    /// (11 cm), from the first port, a smashed arm whose shoulder and elbow
    /// tore hung its bones below its flesh, out of the body.
    pub post_fracture_joint_slack: f64,
    pub post_fracture_joint_angle_slack: f64,
    /// How far a broken bone's pieces may shift apart at the break, in
    /// pixels, and bend there past `FRACTURE_LINK_ANGLE`, in radians: the
    /// periosteum and the muscle round a break hold its pieces together,
    /// displaced and angled but not apart (`fracture_bone`).
    pub fracture_link_slack: f64,
    pub fracture_link_angle_slack: f64,
    pub bone_impact_transfer: f64,
    pub bone_direct_contact: f64,
    pub max_active_bone_fragments: usize,
    pub max_fragment_bone_checks: usize,
    pub max_fragment_pair_checks: usize,
    pub max_fragment_tissue_checks: usize,
    pub fragment_sleep_speed: f64,
    pub fragment_sleep_angular_speed: f64,
    pub fragment_sleep_load: f64,
    pub fragment_sleep_frames: i32,
    pub fragment_wake_load: f64,
    pub max_fluid_particles: usize,
    /// Most blood particles fresh tears, breaks, and ruptures may throw out on
    /// one step; open wounds keep bleeding afterwards. A fresh injury wells up
    /// and spatters a little rather than bursting into a cloud.
    pub max_fresh_blood_per_step: i32,
    /// Most blood particles all open wounds together leak on one step, so a
    /// torn limb bleeds steadily instead of gushing.
    pub max_wound_leak_per_step: i32,
    pub fluid_damping: f64,
    pub fluid_gravity_scale: f64,
    pub fluid_lifetime: f64,
    /// How much of its speed a drop keeps bouncing off a side of the world.
    pub fluid_wall_bounce: f64,
    pub blood_volume_capacity: f64,
    pub blood_pressure_min_scale: f64,
    pub blood_turgor_min_scale: f64,
    pub max_blood_stains: usize,
    /// Most stretches of blood trail the skin keeps; the oldest go first.
    pub max_blood_trails: usize,
    pub max_wound_sources: usize,
    /// How fast wounds bleed against the real rates in `WoundKind`; 1 is real.
    pub wound_leak_rate: f64,
    pub wound_pressure_decay: f64,
    pub wound_clot_rate: f64,
    pub wound_spray_pressure: f64,
    pub wound_merge_radius: f64,
    pub wound_reopen_load_threshold: f64,
    pub wound_reopen_radius: f64,
    pub wound_reopen_pressure_scale: f64,
    pub wound_reopen_clot_loss: f64,
    /// Reopening load per unit of stretch in the tissue around a clot.
    pub wound_reopen_strain_load: f64,
    pub max_wound_reopens_per_step: usize,
    pub major_vessel_cut_radius: f64,
    pub major_vessel_laceration_impulse: f64,
    pub major_vessel_blunt_impulse_scale: f64,
    pub major_vessel_pressure_scale: f64,
    pub max_vessel_lacerations_per_step: usize,
    pub fragment_vessel_laceration_impulse: f64,
    pub fragment_vessel_laceration_radius: f64,
    pub max_fragment_vessel_lacerations_per_step: usize,
    pub sharp_tool_tear_pressure: f64,
    pub fragment_contact_radius: f64,
    pub fragment_damage_impulse: f64,
    pub fragment_skin_puncture_impulse: f64,
    pub max_fragment_skin_punctures_per_step: usize,
    pub fragment_push: f64,
    pub fragment_repulsion_stiffness: f64,
    pub fragment_pair_normal_damping: f64,
    pub fragment_pair_tangential_friction: f64,
    pub fragment_pair_angular_friction: f64,
    pub fragment_pair_rest_speed: f64,
    pub fragment_pair_rest_stiffness: f64,
    pub fragment_pair_rest_friction: f64,
    pub fragment_bone_normal_damping: f64,
    pub fragment_bone_tangential_friction: f64,
    pub fragment_bone_angular_friction: f64,
    pub fragment_bone_rest_speed: f64,
    pub fragment_bone_rest_stiffness: f64,
    pub fragment_bone_rest_friction: f64,
    pub fragment_floor_normal_damping: f64,
    pub fragment_floor_friction: f64,
    pub fragment_floor_angular_friction: f64,
    pub fragment_floor_rest_speed: f64,
    pub fragment_repulsion_slop: f64,
}

impl Default for Materials {
    fn default() -> Self {
        Self {
            fixed_dt: 1.0 / 60.0,
            // Box2D's default.
            substeps: 4,
            contact_passes: 3,
            warm_starting: true,
            reuse_soft_work: false,
            gravity: STANDARD_GRAVITY,
            linear_drag: 0.4,
            point_spacing: 11.5,
            fighter_point_spacing: 11.5,
            floor_friction: 0.78,
            striker_radius: 34.0,
            striker_mass: 2.9,
            tool_inertia_scale: 4.0,
            tool_bone_mass_scale: 0.01,
            hand_press_force: 160_000.0,
            open_fracture_overload: 1.3,
            direct_muscle_contact: 0.18,
            skin_posture_hertz: 1.05,
            muscle_posture_hertz: 1.65,
            posture_damping_ratio: 0.2,
            hip_hold_hertz: 6.0,
            carry_strength: 1.0,
            legs_carry: true,
            feet_grip_by_floor: false,
            floor_grip: stance::FOOT_FRICTION,
            feet_grip_by_flesh: false,
            feet_stand_where_put: false,
            skin_holds_bones: true,
            skin_holds_front: true,
            floor_lifts_flesh: true,
            fighter_slip_play: 0.6,
            stops_bear_floor: 1.0,
            ankle_push_strength: fighter::ANKLE_STRENGTH,
            ankle_lift_strength: fighter::ANKLE_STRENGTH,
            ankle_lift_range: fighter::ANKLE_LIFT_RANGE,
            fighter_toes: false,
            boxer_stance: false,
            muscle_activation: false,
            muscles_asked_whole: false,
            muscle_speed_strength: false,
            joint_floor_passes: 0,
            ai_sense_delay: 0,
            ai_present_speeds: false,
            ai_targets: false,
            ai_targets_keep_moves: false,
            ai_sees_body: false,
            ai_keeps_place: false,
            ai_joint_stiffness: 1.0,
            muscle_rise: 0.0,
            muscle_lag: 0.0,
            muscle_speed_implicit: false,
            feet_rest_flat: false,
            firm_feet: false,
            firm_joints: false,
            fighters_by_ai: false,
            ai_gets_up: false,
            legs_across_hertz: 2.0,
            legs_tilt_hertz: 3.0,
            legs_up_hertz: 0.0,
            knockout_turn: knockout::KNOCKOUT_TURN,
            knockout_spin: knockout::KNOCKOUT_SPIN,
            knockout_seconds: rise::KNOCKOUT_SECONDS,
            knockout_more_seconds: rise::KNOCKOUT_MORE_SECONDS,
            rocked_by_blows: false,
            rock_even_odds: rocked::ROCK_EVEN_ODDS,
            rock_lapse_seconds: rocked::ROCK_LAPSE_SECONDS,
            rock_dazed_seconds: rocked::ROCK_DAZED_SECONDS,
            fist_lands_solved: false,
            fist_weight_from_arm: false,
            punch_hits_once: false,
            slow_fists_press: false,
            sides_hold_flesh: false,
            neck_flesh_unshared: false,
            neck_pin_hertz: 0.0,
            neck_pin_damping_ratio: 0.0,
            head_pin_hertz: 0.0,
            head_pin_damping_ratio: 0.0,
            skull_pivot_raise_mm: 0.0,
            neck_flesh_give: 0.0,
            back_flesh_give: 0.0,
            fighter_spine: false,
            spine_stiffness: 1.0,
            muscle_fatigue: fatigue::FAST_FATIGUE,
            hip_hold_damping_ratio: 1.0,
            // Living skin's Young's modulus is about 0.5-0.6 MPa at small
            // strain (Lakhani et al. 2021), and tissue that keeps its volume
            // shears at a third of that; 70 times stiffer once stretched
            // about a quarter (Ni Annaidh et al. 2012: 1.18 and 83.3 MPa); 2
            // mm thick (Laurent et al. 2007).
            skin_shear_modulus: 200_000.0,
            skin_thickness: 0.002,
            skin_stiffening_stretch: 1.25,
            skin_stiffening_ratio: 70.0,
            // Living skin is stretched about a fifth along the lines it is
            // tensed in, which run round the trunk and limbs, and a twelfth
            // across them (Deroy et al. 2017, dog skin; no human
            // measurement), short of where it stiffens (Rausch and Kuhl
            // 2013). The flat body takes the smaller stretch both ways: its
            // sheet has no back to wrap round, and pulled harder round the
            // limbs than along them it did not balance, and slid over the
            // muscle.
            skin_prestretch_along: 1.08,
            skin_prestretch_across: 1.08,
            skin_damping_ratio: 0.3,
            subcutaneous_fat_thickness: 0.010,
            // Fat is 1.6 kPa at first and several times that by 30% strain
            // (Alkhouli et al. 2013), 7.5 kPa when shaken (Geerligs et al.
            // 2008); the loose tissue under it shears at about 1-1.6 kPa
            // (Iatridis et al. 2003).
            fat_shear_modulus: 7500.0,
            fat_damping_ratio: 0.5,
            skin_tear_stretch: 1.68,
            skin_tear_impulse: 820.0,
            // Relaxed muscle shears at 3-4.5 kPa (Lacourpaille et al. 2012)
            // and is several times stiffer stretched (Eby et al. 2015);
            // across its fibers about 20 kPa in tension (Morrow et al. 2010).
            muscle_fiber_shear_modulus: 4000.0,
            muscle_cross_shear_modulus: 6000.0,
            muscle_fiber_stiffening_stretch: 1.15,
            muscle_fiber_stiffening_ratio: 12.0,
            muscle_cross_stiffening_stretch: 1.10,
            muscle_cross_stiffening_ratio: 4.0,
            muscle_damping_ratio: 0.3,
            bone_tie_hertz: 30.0,
            foot_tie_hertz: 55.0,
            bone_tie_damping_ratio: 0.4,
            // A relaxed elbow rests at 107 degrees, 10 either way (Wiegner and
            // Watts 1986), 61 degrees more open than the guard's 46.
            elbow_rest_opening: 1.06,
            // Set so the fist reaches an untrained man's hardest straight
            // punch, 8.0 +/- 1.2 m/s (Adamec et al. 2021).
            punch_full_pull: 0.25,
            // A straight punch lands about a tenth of a second after it
            // starts (Atha et al. 1985: a fist travelled 0.49 m in 0.1 s);
            // the guard leaves the fist about 0.33 m from where it lands, so
            // it gets there sooner, at about the 8 m/s of an untrained man's
            // hardest punch (Adamec et al. 2021). A whole punch takes 0.4 s
            // or less (VencesBrito et al. 2011).
            punch_out_seconds: 0.08,
            punch_back_seconds: 0.2,
            // A punch lands before the elbow locks, and at the head of a
            // fighter as tall standing beside.
            punch_elbow_bend: 0.17,
            punch_rise: 0.38,
            // A straight punch carries the shoulder well toward what it
            // hits, by the body's weight going forward and its turn; seen
            // from the front, the hips shift and the trunk leans. Set so the
            // fist reaches the head of a fighter standing `FIGHTER_SPACING`
            // away, at the trunk's own strength (`Joint::Back`), which takes
            // a third of a second to lean it in. The lower back holds the
            // trunk upright as the hips go in: before the feet were planted
            // (`FootHold`), the hips and legs took the lower back's push of a
            // 0.21 lean and swung, the trunk never leaning at all, and leaned
            // on planted feet it carried the fist 12 px further than the
            // punch was tuned to, driving through the guard.
            punch_lean: 0.0,
            punch_lean_seconds: 0.3,
            punch_hip_shift: 0.15,
            punch_recover_seconds: 1.0,
            // A punch reaches past the guard of an upright fighter by about
            // as far as its lean in carries it, and the guard's fist stands
            // beside the chin, so a lean back must carry the head and the
            // guard further than a punch's lean in to make it fall short:
            // 25 degrees at the lower back, inside the 35 degrees a trunk
            // bends sideways (docs/INJURY_REFERENCE.md, Leaning back), and
            // the weight 25 cm over toward the back foot. As far as a punch
            // leans in (0.21 rad, 15 cm), the fist still met the guard or
            // grazed the head. Aimed at 20 degrees, the trunk on its light
            // bones swung on to 25; holding its bones with their flesh
            // (`sides.rs`), it stops where it is aimed, and at 20 degrees the
            // fist grazed the head. It comes back as slowly as a punch's
            // lean: brought back in half a second, the head swung 16 cm past
            // upright toward the other fighter.
            lean_back: 0.44,
            lean_back_seconds: 0.25,
            lean_recover_seconds: 1.0,
            lean_hip_shift: 0.25,
            muscle_fiber_rupture_damage_floor: 0.0,
            muscle_tear_stretch: 1.92,
            muscle_tear_impulse: 1180.0,
            muscle_exposed_tear_impulse: 620.0,
            contusion_load_threshold: 420.0,
            contusion_decay: 0.014,
            contusion_tear_weakening: 0.10,
            tissue_fatigue_stretch_threshold: 1.18,
            tissue_fatigue_load_threshold: 520.0,
            // Per step: tissue tires and sets once a step, from where the
            // step left it.
            tissue_fatigue_rate: 0.0096,
            tissue_fatigue_decay: 0.0143,
            tissue_fatigue_tear_weakening: 0.10,
            tissue_plastic_stretch_threshold: 1.08,
            tissue_plastic_compression_threshold: 0.72,
            tissue_plastic_rate: 0.00192,
            tissue_plastic_limit: 0.12,
            tear_propagation_stress_threshold: 0.22,
            tear_propagation_fatigue_threshold: 0.22,
            tear_propagation_load_threshold: 620.0,
            max_tear_propagations_per_step: 4,
            muscle_crush_rupture_load_threshold: 820.0,
            muscle_crush_rupture_damage_threshold: 1.0,
            max_muscle_crush_ruptures_per_step: 5,
            cavity_load_threshold: 560.0,
            cavity_pressure_stiffness: 0.72,
            cavity_pressure_load_scale: 0.34,
            cavity_non_heavy_pressure_load_cap: 1.85,
            cavity_pressure_decay: 2.8,
            cavity_min_area_fraction: 0.70,
            cavity_tissue_push: 0.34,
            cavity_contusion_pressure: 0.46,
            cavity_rupture_pressure: 0.80,
            cavity_rupture_load_scale: 3.2,
            cavity_non_heavy_rupture_load_scale: 2.05,
            cavity_rupture_min_collapse: 0.05,
            max_cavity_ruptures_per_step: 1,
            organ_pressure_damage_threshold: 0.58,
            organ_load_damage_threshold: 1450.0,
            organ_fragment_damage_threshold: 760.0,
            organ_penetration_impulse: 980.0,
            organ_penetration_cut_radius: 4.5,
            organ_penetration_damage: 0.82,
            organ_damage_rate: 0.18,
            organ_rupture_damage: 1.0,
            organ_bleed_pressure: 1.12,
            rib_organ_puncture_impulse: 1500.0,
            rib_organ_puncture_radius: 8.5,
            rib_organ_puncture_damage: 0.52,
            max_rib_organ_punctures_per_step: 2,
            max_organ_penetrations_per_step: 2,
            max_organ_ruptures_per_step: 2,
            max_total_organ_ruptures: 2,
            skin_flap_load_threshold: 760.0,
            // The fat sheared most of its thickness: further than a cut's lips
            // draw back.
            skin_flap_stress_threshold: 0.8,
            skin_flap_cut_radius: 20.0,
            max_skin_flap_detachments_per_step: 5,
            fat_tear_shear: 6.0,
            fat_loaded_tear_shear: 1.5,
            attachment_break_impulse: 980.0,
            bone_fracture_impulse: BONE_FRACTURE_IMPULSE,
            max_bone_fracture_depth: 4,
            min_bone_fragment_length: 24.0,
            min_rib_fragment_length: 12.0,
            secondary_bone_fracture_impulse_scale: 0.76,
            bone_damping: 0.984,
            bone_angular_damping: 0.955,
            bone_torque_scale: 0.35,
            fracture_spin_scale: 1.10,
            bone_attachment_break_impulse: 2100.0,
            bone_tie_tear_mm: 40.0,
            bone_tie_loaded_tear_mm: 15.0,
            // Box2D's joint defaults.
            bone_joint_hertz: 60.0,
            bone_joint_angle_hertz: 30.0,
            bone_joint_damping_ratio: 2.0,
            bone_joint_subluxation_stretch: 1.46,
            bone_joint_subluxation_impulse: 1650.0,
            bone_joint_subluxation_angular: 0.62,
            bone_joint_subluxation_slack: 18.0,
            bone_joint_subluxation_stiffness_scale: 0.56,
            joint_ligament_damage_radius: 24.0,
            joint_ligament_damage_load_scale: 0.34,
            joint_ligament_damage_contusion_scale: 0.65,
            bone_joint_break_stretch: 2.15,
            bone_joint_break_impulse: 2600.0,
            bone_joint_angular_break: 1.20,
            post_fracture_joint_max_stretch: 2.6,
            post_fracture_joint_slack: 10.0,
            post_fracture_joint_angle_slack: 0.78,
            fracture_link_slack: 6.0,
            fracture_link_angle_slack: 0.45,
            bone_impact_transfer: 0.62,
            bone_direct_contact: 0.86,
            max_active_bone_fragments: 48,
            max_fragment_bone_checks: 16_384,
            max_fragment_pair_checks: 8192,
            max_fragment_tissue_checks: 500_000,
            fragment_sleep_speed: 18.0,
            fragment_sleep_angular_speed: 0.08,
            fragment_sleep_load: 90.0,
            fragment_sleep_frames: 36,
            fragment_wake_load: 260.0,
            max_fluid_particles: 900,
            // A fresh cut or split wells up a little blood rather than
            // spattering it; a cut artery's wound spurts on its own.
            max_fresh_blood_per_step: 4,
            max_wound_leak_per_step: 4,
            fluid_damping: 0.982,
            fluid_gravity_scale: 1.0,
            fluid_lifetime: 4.8,
            fluid_wall_bounce: 0.48,
            blood_volume_capacity: 1.0,
            blood_pressure_min_scale: 0.34,
            blood_turgor_min_scale: 0.55,
            max_blood_stains: 320,
            max_blood_trails: 2400,
            max_wound_sources: 160,
            wound_leak_rate: 1.0,
            wound_pressure_decay: 0.20,
            wound_clot_rate: 0.13,
            wound_spray_pressure: 1.25,
            wound_merge_radius: 16.0,
            wound_reopen_load_threshold: 540.0,
            wound_reopen_radius: 24.0,
            wound_reopen_pressure_scale: 0.52,
            wound_reopen_clot_loss: 0.22,
            wound_reopen_strain_load: 3200.0,
            max_wound_reopens_per_step: 6,
            major_vessel_cut_radius: 10.5,
            major_vessel_laceration_impulse: 1450.0,
            major_vessel_blunt_impulse_scale: 2.45,
            major_vessel_pressure_scale: 1.38,
            max_vessel_lacerations_per_step: 3,
            fragment_vessel_laceration_impulse: 2200.0,
            fragment_vessel_laceration_radius: 7.5,
            max_fragment_vessel_lacerations_per_step: 2,
            sharp_tool_tear_pressure: 0.66,
            fragment_contact_radius: 15.0,
            fragment_damage_impulse: 520.0,
            fragment_skin_puncture_impulse: 1080.0,
            max_fragment_skin_punctures_per_step: 8,
            fragment_push: 0.34,
            fragment_repulsion_stiffness: 0.56,
            fragment_pair_normal_damping: 0.32,
            fragment_pair_tangential_friction: 0.16,
            fragment_pair_angular_friction: 0.10,
            fragment_pair_rest_speed: 95.0,
            fragment_pair_rest_stiffness: 0.24,
            fragment_pair_rest_friction: 0.22,
            fragment_bone_normal_damping: 0.28,
            fragment_bone_tangential_friction: 0.14,
            fragment_bone_angular_friction: 0.08,
            fragment_bone_rest_speed: 112.0,
            fragment_bone_rest_stiffness: 0.20,
            fragment_bone_rest_friction: 0.18,
            fragment_floor_normal_damping: 0.78,
            fragment_floor_friction: 0.42,
            fragment_floor_angular_friction: 0.18,
            fragment_floor_rest_speed: 70.0,
            fragment_repulsion_slop: 0.85,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub position: Vec2,
    pub previous: Vec2,
    pub home: Vec2,
    pub layer: TissueLayer,
    pub pinned: bool,
    pub load: f64,
    pub exposure: f64,
    pub contusion: f64,
    /// How red the skin here is from a blow, how much bruise the blood let
    /// into the flesh under it will make, and how much of that shows yet.
    /// They only colour the skin (see `bruises.rs`).
    pub flush: f64,
    pub bruise: f64,
    pub bruise_shown: f64,
    /// What the point weighs, in the engine's unit of mass (`soft.rs`).
    pub mass: f64,
    /// Rest distance below the body outline in pixels, used for shading.
    pub surface_depth: f64,
    /// A tear runs through this point: it was split to open the tear (see
    /// `cuts.rs`).
    pub on_cut: bool,
    /// For a ghost, the point it was copied from; `MISSING_POINT` for a point
    /// of flesh. A knife's cut splits each triangle it crosses into two
    /// pieces that each hold the flesh on one side of the cut, and a piece's
    /// corners on the far side are ghosts: they carry the piece's shape
    /// across the cut but hold no flesh, so nothing touches them, nothing is
    /// attached to them, and only the flesh of their pieces is drawn (see
    /// `cuts.rs`).
    pub ghost_of: usize,
    /// Which body in the world it belongs to (`bodies.rs`).
    pub body: u8,
    /// Which of its body's sheets of flesh it belongs to: a side-view
    /// fighter's trunk and each part of its limbs are sheets of their own,
    /// lying over one another, the farthest from the viewer numbered first
    /// (`fighter.rs`); the front-view figure is one sheet, 0.
    pub sheet: u8,
}

impl Point {
    /// A cut's ghost of a point rather than flesh (see `ghost_of`).
    pub fn is_ghost(&self) -> bool {
        self.ghost_of != MISSING_POINT
    }
}

impl Default for Point {
    fn default() -> Self {
        Self {
            position: Vec2::default(),
            previous: Vec2::default(),
            home: Vec2::default(),
            layer: TissueLayer::Skin,
            pinned: false,
            load: 0.0,
            exposure: 0.0,
            contusion: 0.0,
            flush: 0.0,
            bruise: 0.0,
            bruise_shown: 0.0,
            mass: 1.0,
            surface_depth: 0.0,
            on_cut: false,
            ghost_of: MISSING_POINT,
            body: 0,
            sheet: 0,
        }
    }
}

/// How a point of tissue is held in the body's shape besides by its fibers:
/// its place on the skeleton and the impulse that held it there last
/// substep, and the outline's hold on it. Each point's lies beside it at the
/// same index of `World::point_holds`, apart from the [`Point`], which the
/// solver's passes read many times a step: the posture is taken once a
/// substep, the outline's hold on the outline alone.
#[derive(Clone, Copy, Debug, Default)]
pub struct PointHold {
    /// Where the point keeps its place on the skeleton (`stance.rs`), and the
    /// impulse that held it there last substep.
    pub posture: PostureBinding,
    pub posture_impulse: Vec2,
    /// How hard the skin that runs on round the back, and the flesh inside,
    /// hold this point of the outline against the stretch the skin rests at
    /// (`outline.rs`).
    pub wrap: Vec2,
    /// Whether the point lies inside a bone with a shape of its own, a
    /// fighter's skull or clenched fist, and moves with it as part of it
    /// (`shaped_bones.rs`): its posture binds it to that bone alone.
    pub bony: bool,
}

/// A fiber of tissue as the solver reads it on every pass of every substep:
/// its ends, the length it pulls toward, how stiff it is, and the impulse it
/// gave last. What it has been through, and how it wears, tears, and was
/// cut, lies apart in its [`SpringWear`], which the passes never read: the
/// tissue's fibers are what the passes stream through most, and the checks
/// play many bodies at once, each pass as fast as its memory comes in.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub a: usize,
    pub b: usize,
    /// The length it pulls toward, at which it carries no load.
    pub rest: f64,
    /// How hard it pulls per metre it is stretched at small strain, in
    /// newtons per metre (`tissue.rs`).
    pub stiffness: f64,
    pub kind: SpringKind,
    pub layer: TissueLayer,
    pub broken: bool,
    /// The impulse it gave last substep, which warm starts the next.
    pub impulse: f64,
}

impl Default for Spring {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            rest: 0.0,
            stiffness: 0.0,
            kind: SpringKind::Skin,
            layer: TissueLayer::Skin,
            broken: false,
            impulse: 0.0,
        }
    }
}

/// What a fiber has been through, and how it wears and tears: the rest of
/// it beside its [`Spring`], at the same index of `World::spring_wear`.
#[derive(Clone, Copy, Debug)]
pub struct SpringWear {
    /// The length it rested at before it set (`World::judge_springs`).
    pub rest_reference: f64,
    /// How far the body holds it stretched at rest past `rest`, as living
    /// skin is (`tissue.rs`); it tires and sets only past that.
    pub prestretch: f64,
    pub tear_stretch: f64,
    pub tear_impulse: f64,
    pub fiber: bool,
    pub stress: f64,
    pub fatigue: f64,
    pub plastic_strain: f64,
    /// A blade cut through this fiber. A fiber of a tissue sheet stays
    /// whole: the cut opens through the triangles the blade crossed instead
    /// (see `cuts.rs`). A lone fiber breaks.
    pub cut: bool,
    /// Where along the fiber, as a share of the way from `a` to `b`, the
    /// blade crossed it.
    pub cut_at: f64,
    /// This edge is a lip of an opened tear, and `twin` is the edge across
    /// the opening from it; `MISSING_SPRING` otherwise.
    pub twin: usize,
}

impl Default for SpringWear {
    fn default() -> Self {
        Self {
            rest_reference: 0.0,
            prestretch: 1.0,
            tear_stretch: 0.0,
            tear_impulse: 0.0,
            fiber: false,
            stress: 0.0,
            fatigue: 0.0,
            plastic_strain: 0.0,
            cut: false,
            cut_at: 0.5,
            twin: MISSING_SPRING,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AreaConstraint {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub edge_ab: usize,
    pub edge_bc: usize,
    pub edge_ca: usize,
    pub rest_area: f64,
    /// How hard the triangle resists growing or shrinking, as the newtons
    /// per metre a sheet of its tissue adds to that (`tissue.rs`).
    pub stiffness: f64,
    pub layer: TissueLayer,
    /// The impulse it gave last substep, which warm starts the next.
    pub impulse: f64,
}

impl Default for AreaConstraint {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            c: 0,
            edge_ab: MISSING_SPRING,
            edge_bc: MISSING_SPRING,
            edge_ca: MISSING_SPRING,
            rest_area: 0.0,
            stiffness: 0.0,
            layer: TissueLayer::Skin,
            impulse: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Attachment {
    pub skin_point: usize,
    pub muscle_point: usize,
    pub rest: f64,
    pub broken: bool,
    pub stress: f64,
    /// How hard the fat holds the skin point to the muscle point, in newtons
    /// per metre (`tissue.rs`), and the impulse it gave last substep.
    pub stiffness: f64,
    pub impulse: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub edge_ab: usize,
    pub edge_bc: usize,
    pub edge_ca: usize,
    pub layer: TissueLayer,
    pub failed: bool,
    pub damage: f64,
    /// The knife's cut through this triangle, once it has split it into two
    /// pieces; this piece holds only the flesh on its side (see `cuts.rs`).
    pub cut: Option<TriangleCut>,
}

impl Default for Triangle {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            c: 0,
            edge_ab: MISSING_SPRING,
            edge_bc: MISSING_SPRING,
            edge_ca: MISSING_SPRING,
            layer: TissueLayer::Skin,
            failed: false,
            damage: 0.0,
            cut: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CavityRegion {
    pub area_indices: Vec<usize>,
    pub rest_area: f64,
    pub pressure: f64,
    pub collapse: f64,
    pub centroid: Vec2,
    pub ruptured: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct OrganRegion {
    pub kind: OrganKind,
    pub center: Vec2,
    pub radius: Vec2,
    pub anchor_point: usize,
    pub anchor_offset: Vec2,
    pub damage: f64,
    pub pressure_damage: f64,
    pub load_damage: f64,
    pub penetration_damage: f64,
    pub penetrated: bool,
    pub rib_punctured: bool,
    pub ruptured: bool,
}

impl Default for OrganRegion {
    fn default() -> Self {
        Self {
            kind: OrganKind::default(),
            center: Vec2::default(),
            radius: Vec2 { x: 1.0, y: 1.0 },
            anchor_point: MISSING_ANCHOR,
            anchor_offset: Vec2::default(),
            damage: 0.0,
            pressure_damage: 0.0,
            load_damage: 0.0,
            penetration_damage: 0.0,
            penetrated: false,
            rib_punctured: false,
            ruptured: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BoneSegment {
    pub kind: BoneKind,
    pub part: BonePart,
    pub a: Vec2,
    pub b: Vec2,
    pub previous_a: Vec2,
    pub previous_b: Vec2,
    pub home_a: Vec2,
    pub home_b: Vec2,
    pub radius: f64,
    pub rest_length: f64,
    pub fracture_impulse: f64,
    /// What the bone carries from blows, fragments, joints, and the flesh
    /// on it, which strains its joints and muscle anchors.
    pub load: f64,
    /// What bears toward breaking the bone: blows, by their force through
    /// the flesh over it (`cover.rs`), pieces of bone striking it, and flesh
    /// pressed onto it. What a joint passes on strains the joint but breaks
    /// no bone. Each counts by how hard it bends or crushes the bone where it
    /// lands (`bending.rs`).
    pub break_load: f64,
    /// Where along the bone, from `a` to `b`, the load behind `break_load`
    /// bent it: where it breaks; and which way that load pushed it, zero
    /// when no one way.
    pub break_t: f64,
    pub break_normal: Vec2,
    /// What put that load on it, for the journal (journal.rs).
    pub break_by: Actor,
    pub angular_velocity: f64,
    pub fractured: bool,
    pub broken_start: bool,
    pub broken_end: bool,
    pub broken_start_normal: Vec2,
    pub broken_end_normal: Vec2,
    pub fracture_generation: i32,
    pub splinter: bool,
    /// A piece of a break that came out open: its ends can cut through the
    /// skin from inside. A closed break's pieces leave the skin whole.
    pub open_break: bool,
    pub pinned: bool,
    pub sleeping: bool,
    pub sleep_frames: i32,
    /// Which of the world's measures of the flesh over its bones holds this
    /// bone's (`cover.rs`), and the stretch of the bone it was measured on,
    /// from `cover_from` to `cover_to`, that this piece spans.
    pub cover: usize,
    pub cover_from: f64,
    pub cover_to: f64,
    /// What the bone weighs, in the engine's unit of mass, half at each end
    /// (`tissue.rs`).
    pub mass: f64,
    /// The limb the bone is part of, if any; its pieces keep it.
    pub limb: Limb,
    /// Which body in the world it belongs to (`bodies.rs`); its pieces keep
    /// it.
    pub body: u8,
    /// How far the skin round it lies from it, in pixels, as built: the
    /// flesh another body's limb meets before it reaches this bone
    /// (`clash.rs`). None round a broken piece, or a bone no skin keeps its
    /// place on.
    pub flesh: f64,
    /// For a side-view fighter's skull, which lies nearer the back of the
    /// head than the face, how far the head's skin lies from it each way
    /// round it, in pixels, as built (`clash.rs`, `FLESH_WAYS`); nothing
    /// for any other bone, nor a way none of the skin lies, where `flesh`
    /// holds.
    pub flesh_round: [f64; FLESH_WAYS],
    /// Which of its body's sheets of flesh it lies in (`Point::sheet`); its
    /// pieces keep it.
    pub sheet: u8,
    /// How far above the floor its ends rest bearing a body's weight, in
    /// pixels: the pressed flesh of the sole under a side-view fighter's
    /// foot, which the hold on the foot keeps it on (`fighter.rs`,
    /// `solve_foot_holds`). 0 for every other bone.
    pub sole: f64,
    /// Which of the world's bone shapes is this bone's own
    /// (`World::bone_shapes`, `shaped_bones.rs`), one past its place there,
    /// or 0 for a bone that is a rod round its line: a side-view fighter's
    /// skull and clenched fist fill the head and the fist as real bone does.
    /// A broken bone's pieces are rods.
    pub shape: u16,
}

impl Default for BoneSegment {
    fn default() -> Self {
        Self {
            kind: BoneKind::default(),
            part: BonePart::default(),
            a: Vec2::default(),
            b: Vec2::default(),
            previous_a: Vec2::default(),
            previous_b: Vec2::default(),
            home_a: Vec2::default(),
            home_b: Vec2::default(),
            radius: 5.0,
            rest_length: 1.0,
            fracture_impulse: 2600.0,
            load: 0.0,
            break_load: 0.0,
            break_t: 0.5,
            break_normal: Vec2::default(),
            break_by: Actor::Tissue,
            angular_velocity: 0.0,
            fractured: false,
            broken_start: false,
            broken_end: false,
            broken_start_normal: Vec2::default(),
            broken_end_normal: Vec2::default(),
            fracture_generation: 0,
            splinter: false,
            open_break: false,
            pinned: false,
            sleeping: false,
            sleep_frames: 0,
            cover: MISSING_COVER,
            cover_from: 0.0,
            cover_to: 1.0,
            mass: 2.0,
            limb: Limb::None,
            body: 0,
            flesh: 0.0,
            flesh_round: [0.0; FLESH_WAYS],
            sheet: 0,
            sole: 0.0,
            shape: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BoneAttachment {
    pub point: usize,
    pub bone: usize,
    pub t: f64,
    pub offset: Vec2,
    /// Where the point sits from `t` along the bone, along it and across it
    /// (a quarter turn counterclockwise from `a` to `b`), in pixels at the
    /// bone's rest length, so the tie turns with the bone (`soft.rs`).
    pub along: f64,
    pub across: f64,
    /// The impulse the tie gave last substep, which warm starts the next.
    pub impulse: Vec2,
    pub rest: f64,
    pub stress: f64,
    pub broken: bool,
    /// It holds a small piece broken off a bone in the flesh: the piece
    /// follows the flesh rather than the flesh the piece, and only flesh
    /// torn away lets it go (`hold_piece_in_flesh`).
    pub holds_piece: bool,
    /// The flesh holding the piece was crushed all round it when it took
    /// the piece, so being torn away does not let the piece go.
    pub in_crushed_flesh: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct BoneJoint {
    pub a: usize,
    pub b: usize,
    pub t_a: f64,
    pub t_b: f64,
    /// Where the joint sits off its first bone's line, from `t_a` along it:
    /// along the bone and across it (a quarter turn counterclockwise from its
    /// `a` to its `b`), in pixels at the bone's rest length. A side-view
    /// fighter's shoulder sits on its chest this way, beside the spine, and
    /// slides forward and back across it as the trunk turns (`fighter.rs`,
    /// `mover.rs`); every other joint sits on its bone's line, at zero.
    pub seat: Vec2,
    /// How fast the seat is sliding over its bone, in pixels a second, the
    /// same way round: the seat moves on by it each substep, and the joint
    /// holds its second bone to the moving seat, so a shoulder carried
    /// across the chest is not a shoulder pulled out of place. Set all at
    /// once to where a punch's turn puts it, a step's worth away, the
    /// shoulder read as slipped and its muscles let go.
    pub seat_speed: Vec2,
    pub rest: f64,
    /// Where a whole joint holds its second bone's anchor from its first's,
    /// `rest` from it: along the first bone and across it (a quarter turn
    /// counterclockwise from its `a` to its `b`), in pixels at the first
    /// bone's rest length, as a muscle tie holds its flesh. Held there, the
    /// second bone turns about its anchor and cannot swing round the
    /// first's, as a joint holding only the gap between them lets it
    /// (`soft.rs`).
    pub hold: Vec2,
    pub rest_angle: f64,
    pub min_angle: f64,
    pub max_angle: f64,
    pub stress: f64,
    pub torque_stress: f64,
    pub subluxated: bool,
    pub subluxation: f64,
    pub broken: bool,
    pub post_fracture_limited: bool,
    pub post_fracture_rest: f64,
    pub post_fracture_rest_angle: f64,
    /// The impulses that held the joint together and in its range last
    /// substep (`soft.rs`): `impulse` along the gap while it holds only the
    /// gap, loosened, and `hold_impulse` while it holds its second bone at
    /// `hold`.
    pub impulse: f64,
    pub hold_impulse: Vec2,
    pub angular_impulse: f64,
    /// The muscles across the joint, which hold it at `rest_angle`
    /// (`stance.rs`), and the impulse they gave last substep.
    pub drive: JointDrive,
    pub drive_impulse: f64,
    /// It joins the two pieces of a broken bone at the break: the tissue
    /// round a break keeps its pieces together (`fracture_bone`).
    pub fracture_link: bool,
    /// It holds no bones together: a long muscle across several joints of a
    /// back of vertebrae (`spine.rs`), which turns the bones at its two ends
    /// against each other.
    pub muscle_only: bool,
}

impl Default for BoneJoint {
    fn default() -> Self {
        Self {
            a: 0,
            b: 0,
            t_a: 0.0,
            t_b: 0.0,
            seat: Vec2::default(),
            seat_speed: Vec2::default(),
            rest: 0.0,
            hold: Vec2::default(),
            rest_angle: 0.0,
            min_angle: -0.95,
            max_angle: 0.95,
            stress: 0.0,
            torque_stress: 0.0,
            subluxated: false,
            subluxation: 0.0,
            broken: false,
            post_fracture_limited: false,
            post_fracture_rest: 0.0,
            post_fracture_rest_angle: 0.0,
            impulse: 0.0,
            hold_impulse: Vec2::default(),
            angular_impulse: 0.0,
            drive: JointDrive::default(),
            drive_impulse: 0.0,
            fracture_link: false,
            muscle_only: false,
        }
    }
}

/// A drop of blood out of the body: flying, or on the skin. Its size comes
/// from how much blood it holds (`World::drop_radius`), so it is drawn as
/// large as that blood would be on a person the body's size.
#[derive(Clone, Copy, Debug)]
pub struct FluidParticle {
    pub position: Vec2,
    pub previous: Vec2,
    /// How much blood it holds, in millilitres.
    pub volume: f64,
    pub life: f64,
    pub max_life: f64,
    pub intensity: f64,
    /// Where the drop sits on the skin while it clings to it and runs down
    /// it; `None` while it flies or lies on the floor (see `blood.rs`).
    pub on_skin: Option<SkinSpot>,
    /// Where on the skin the drop's trail last reached.
    pub trail_from: Option<SkinSpot>,
    /// How far sideways a drop on the skin drifts for each pixel it runs
    /// down.
    pub drift: f64,
}

impl Default for FluidParticle {
    fn default() -> Self {
        Self {
            position: Vec2::default(),
            previous: Vec2::default(),
            volume: BLOOD_DROP_ML,
            life: 0.0,
            max_life: 1.0,
            intensity: 1.0,
            on_skin: None,
            trail_from: None,
            drift: 0.0,
        }
    }
}

/// Blood on the floor: the spots where drops landed, run together into one
/// pool as more lands. Seen from in front, it is as wide as the floor it
/// covers (see `blood.rs`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BloodStain {
    /// Its middle, on the floor.
    pub position: Vec2,
    /// How wide it is, in pixels.
    pub width: f64,
    /// How much blood it holds, in millilitres.
    pub volume: f64,
    /// Seconds since blood last landed in it: blood darkens as it dries.
    pub age: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct VesselSegment {
    pub a: Vec2,
    pub b: Vec2,
    pub radius: f64,
    pub pressure: f64,
    pub laceration_impulse: f64,
    pub lacerated: bool,
    /// Where along the vessel (0 at `a`, 1 at `b`) it was severed.
    pub laceration_t: f64,
    pub anchor_a: usize,
    pub anchor_b: usize,
    pub offset_a: Vec2,
    pub offset_b: Vec2,
}

impl Default for VesselSegment {
    fn default() -> Self {
        Self {
            a: Vec2::default(),
            b: Vec2::default(),
            radius: 2.0,
            pressure: 1.0,
            laceration_impulse: 1450.0,
            lacerated: false,
            laceration_t: 0.5,
            anchor_a: MISSING_ANCHOR,
            anchor_b: MISSING_ANCHOR,
            offset_a: Vec2::default(),
            offset_b: Vec2::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WoundSource {
    pub position: Vec2,
    pub direction: Vec2,
    pub layer: TissueLayer,
    /// What it bleeds from, which sets how fast it bleeds.
    pub kind: WoundKind,
    pub pressure: f64,
    pub clot: f64,
    pub age: f64,
    pub radius: f64,
    pub depth: f64,
    pub accumulator: f64,
    pub active: bool,
    pub anchor_point: usize,
    pub anchor_bone: usize,
    pub anchor_t: f64,
    pub anchor_offset: Vec2,
}

/// What a wound bleeds from. Each bleeds at the rate the surgical bleeding
/// scale gives it (Lewis et al. 2017; `docs/INJURY_REFERENCE.md`): skin and
/// muscle ooze from capillaries and small vessels (grades 1-2, up to 10 ml a
/// minute), an open fracture's marrow bleeds steadily (grade 3, 10-50), and a
/// cut artery gushes (grade 4, over 50).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum WoundKind {
    #[default]
    Tissue,
    Marrow,
    Artery,
}

impl WoundKind {
    /// How fast a wound of this kind bleeds, in ml a minute, at the pressure
    /// it opened with, before it clots or the body runs short of blood.
    fn flow_ml_per_min(self, pressure: f64) -> f64 {
        match self {
            WoundKind::Tissue => 6.0 * pressure.clamp(0.2, 1.6),
            WoundKind::Marrow => 25.0 * pressure.clamp(0.4, 2.0),
            WoundKind::Artery => 250.0 * pressure.clamp(0.3, 2.4),
        }
    }
}

/// Blood one particle stands for, in ml: about a drop. Particles show the
/// blood a wound loses; they no longer decide how much it loses.
const BLOOD_DROP_ML: f64 = 0.05;
/// How far from a new piece of bone, in point spacings, the flesh that holds
/// it may lie (the reach the body's own muscle-to-bone anchors have).
const PIECE_HOLD_REACH: f64 = 2.7;
/// How many muscle points hold a new piece of bone.
const PIECE_HOLD_POINTS: usize = 4;
/// How far a broken bone's pieces bend at the break either way before the
/// tissue round it holds them, in radians, short of
/// `Materials::fracture_link_angle_slack` more.
const FRACTURE_LINK_ANGLE: f64 = 0.25;
/// How far a hold stretches, against its length at rest, before it lets the
/// piece go; the flesh holding it lets go sooner only if it is torn away.
const PIECE_HOLD_BREAK_STRETCH: f64 = 12.0;
/// How far, in point spacings, a cut artery's blood finds its way to an
/// opening in the skin: about a knife blade's length.
const ARTERY_OUTLET_REACH: f64 = 3.0;

/// Blood in the 70 kg adult the figure stands for, in ml: about 70 ml per kg
/// (Gutierrez et al. 2004). The world's blood volume is a share of it.
const BODY_BLOOD_ML: f64 = 4900.0;

impl Default for WoundSource {
    fn default() -> Self {
        Self {
            position: Vec2::default(),
            direction: Vec2::default(),
            layer: TissueLayer::Skin,
            kind: WoundKind::Tissue,
            pressure: 0.0,
            clot: 0.0,
            age: 0.0,
            radius: 2.0,
            depth: 0.0,
            accumulator: 0.0,
            active: false,
            anchor_point: MISSING_ANCHOR,
            anchor_bone: MISSING_ANCHOR,
            anchor_t: 0.0,
            anchor_offset: Vec2::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub broken_skin: i32,
    /// Tissue points split to open cuts.
    pub cut_openings: i32,
    pub broken_muscle: i32,
    pub muscle_fiber_tears: i32,
    pub broken_attachments: i32,
    pub broken_bone_attachments: i32,
    pub broken_bone_joints: i32,
    pub bone_joint_subluxations: i32,
    pub joint_ligament_damage_events: i32,
    pub fractured_bones: i32,
    pub fractured_ribs: i32,
    /// Breaks whose ends came out through the skin.
    pub open_fractures: i32,
    /// Bending breaks that broke a butterfly wedge out of the struck side.
    pub butterfly_fragments: i32,
    pub emitted_fluid_particles: i32,
    pub wound_fluid_particles: i32,
    /// Blood that stayed under unbroken skin, in particles: it bruises
    /// instead of leaving the body.
    pub internal_bleeding: i32,
    pub blood_loss: f64,
    pub fracture_marrow_sources: i32,
    pub blood_stain_deposits: i32,
    /// Blood that welled onto the skin, in particles.
    pub skin_blood_drops: i32,
    /// Drops of it that ran off the body's edge and dripped.
    pub blood_drips: i32,
    /// Blood drops that flew out of a wound instead of welling onto the
    /// skin: a cut artery's spurts, and blood with no skin below it.
    pub sprayed_blood_drops: i32,
    /// How far blood on the skin has run, in pixels of trail.
    pub blood_trail_length: f64,
    /// Blood let out of the body as drops, in millilitres: what can be seen
    /// of the blood lost.
    pub blood_shed_ml: f64,
    /// The part of `blood_shed_ml` no longer shown: drops, trails, or pools
    /// that gave way to newer ones when the budgets were full, or that dried
    /// on skin torn away.
    pub blood_unshown_ml: f64,
    pub contusion_events: i32,
    pub tissue_fatigue_events: i32,
    pub tissue_plastic_events: i32,
    pub tear_propagations: i32,
    pub muscle_crush_ruptures: i32,
    pub cavity_pressure_events: i32,
    pub cavity_ruptures: i32,
    pub organ_damage_events: i32,
    pub organ_penetrations: i32,
    pub rib_organ_punctures: i32,
    pub organ_ruptures: i32,
    pub skin_flap_detachments: i32,
    pub vessel_lacerations: i32,
    pub fragment_vessel_lacerations: i32,
    pub wound_reopens: i32,
    pub opened_wounds: i32,
    pub fragment_tissue_hits: i32,
    pub fragment_tissue_tears: i32,
    pub fragment_skin_punctures: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct ContactDebug {
    /// Times the skin held a closed break's piece from passing out through it.
    pub skin_held_pieces: i32,
    /// Pushes the skin gave bones that reached it from inside, holding them
    /// in (`skin_hold.rs`).
    pub skin_held_bones: i32,
    pub active: bool,
    pub down: bool,
    pub striker_position: Vec2,
    pub striker_velocity: Vec2,
    pub strongest_contact: Vec2,
    pub striker_speed: f64,
    pub striker_mass: f64,
    pub striker_radius: f64,
    pub tool: ToolMode,
    pub impact: f64,
    /// How fast the fist of an arm throwing a punch moved this step, in
    /// pixels per second (`punch.rs`).
    pub punch_speed: f64,
    pub max_depth: f64,
    pub max_bone_load: f64,
    pub max_point_load: f64,
    pub max_bone_angular_speed: f64,
    pub max_fragment_depth: f64,
    pub max_fragment_impulse: f64,
    pub max_fragment_overlap: f64,
    pub max_post_fracture_joint_stretch: f64,
    pub max_post_fracture_joint_angle: f64,
    pub max_bone_joint_subluxation: f64,
    pub max_wound_pressure: f64,
    pub max_wound_clot: f64,
    pub max_cavity_pressure: f64,
    pub max_cavity_collapse: f64,
    pub max_organ_damage: f64,
    pub blood_loss: f64,
    pub blood_volume_fraction: f64,
    pub blood_turgor_scale: f64,
    pub max_contusion: f64,
    pub max_tissue_softening: f64,
    pub max_tissue_fatigue: f64,
    pub max_tissue_plasticity: f64,
    pub last_fracture_impulse: f64,
    pub bone_contacts: i32,
    pub tissue_contacts: i32,
    pub fractures: i32,
    /// Fractures this step by [`BonePart`], indexed by [`BonePart::index`].
    pub part_fractures: [i32; BONE_PARTS],
    /// The hardest load, as a share of its strength, a bone of each part
    /// broke under this step: a break drops its pieces' loads, so the end of
    /// the step no longer shows it.
    pub part_break_share: [f64; BONE_PARTS],
    pub rib_fractures: i32,
    pub fluid_emitted: i32,
    pub fragment_contacts: i32,
    pub fragment_tears: i32,
    pub fragment_skin_punctures: i32,
    pub fragment_bone_contacts: i32,
    pub fragment_bone_damping_events: i32,
    pub fragment_bone_resting_contacts: i32,
    pub fragment_pair_contacts: i32,
    pub fragment_pair_damping_events: i32,
    pub fragment_pair_resting_contacts: i32,
    pub fragment_floor_contacts: i32,
    pub fragment_floor_resting_contacts: i32,
    pub post_fracture_joint_corrections: i32,
    pub bone_joint_subluxations: i32,
    pub joint_ligament_damage_events: i32,
    pub active_wounds: i32,
    pub active_fluids: i32,
    pub active_blood_stains: i32,
    pub active_contusions: i32,
    pub active_fragments: i32,
    pub sleeping_fragments: i32,
    pub solver_iterations: i32,
    /// Times this step an outline point was pushed out from behind another
    /// part of the outline, as an arm pressed against the chest is, and the
    /// deepest such overlap in pixels, the deepest between two parts of the
    /// body, a limb and the trunk or two limbs, and the deepest between two
    /// bodies' skins.
    pub outline_contacts: i32,
    pub max_outline_overlap: f64,
    pub max_overlap_between_parts: f64,
    pub max_overlap_between_bodies: f64,
    /// How many places two bodies' limbs pressed on each other's bones this
    /// step, and the hardest any pressed, in newtons (`clash.rs`).
    pub limb_clashes: i32,
    pub max_clash_force: f64,
    pub fragment_sleep_events: i32,
    pub fragment_wake_events: i32,
    pub fragment_budget_skips: i32,
    pub fracture_budget_blocks: i32,
    pub fragment_bone_checks: i32,
    pub fragment_bone_budget_skips: i32,
    pub fragment_pair_checks: i32,
    pub fragment_pair_budget_skips: i32,
    pub fragment_tissue_checks: i32,
    pub fragment_tissue_budget_skips: i32,
    pub fluid_budget_replacements: i32,
    pub blood_stain_deposits: i32,
    pub blood_stain_budget_replacements: i32,
    pub contusion_events: i32,
    pub tissue_fatigue_events: i32,
    pub tissue_plastic_events: i32,
    pub muscle_fiber_tears: i32,
    pub tear_propagations: i32,
    pub muscle_crush_ruptures: i32,
    pub cavity_pressure_events: i32,
    pub cavity_ruptures: i32,
    pub organ_damage_events: i32,
    pub organ_penetrations: i32,
    pub rib_organ_punctures: i32,
    pub organ_ruptures: i32,
    pub skin_flap_detachments: i32,
    pub vessel_lacerations: i32,
    pub fragment_vessel_lacerations: i32,
    pub wound_reopens: i32,
    pub wound_budget_replacements: i32,
    pub wound_leaks: i32,
    pub fracture_marrow_sources: i32,
}

impl Default for ContactDebug {
    fn default() -> Self {
        Self {
            skin_held_pieces: 0,
            skin_held_bones: 0,
            active: false,
            down: false,
            striker_position: Vec2::default(),
            striker_velocity: Vec2::default(),
            strongest_contact: Vec2::default(),
            striker_speed: 0.0,
            striker_mass: 0.0,
            punch_speed: 0.0,
            striker_radius: 0.0,
            tool: ToolMode::Blunt,
            impact: 0.0,
            max_depth: 0.0,
            max_bone_load: 0.0,
            max_point_load: 0.0,
            max_bone_angular_speed: 0.0,
            max_fragment_depth: 0.0,
            max_fragment_impulse: 0.0,
            max_fragment_overlap: 0.0,
            max_post_fracture_joint_stretch: 0.0,
            max_post_fracture_joint_angle: 0.0,
            max_bone_joint_subluxation: 0.0,
            max_wound_pressure: 0.0,
            max_wound_clot: 0.0,
            max_cavity_pressure: 0.0,
            max_cavity_collapse: 0.0,
            max_organ_damage: 0.0,
            blood_loss: 0.0,
            blood_volume_fraction: 1.0,
            blood_turgor_scale: 1.0,
            max_contusion: 0.0,
            max_tissue_softening: 0.0,
            max_tissue_fatigue: 0.0,
            max_tissue_plasticity: 0.0,
            last_fracture_impulse: 0.0,
            bone_contacts: 0,
            tissue_contacts: 0,
            fractures: 0,
            part_fractures: [0; BONE_PARTS],
            part_break_share: [0.0; BONE_PARTS],
            rib_fractures: 0,
            fluid_emitted: 0,
            fragment_contacts: 0,
            fragment_tears: 0,
            fragment_skin_punctures: 0,
            fragment_bone_contacts: 0,
            fragment_bone_damping_events: 0,
            fragment_bone_resting_contacts: 0,
            fragment_pair_contacts: 0,
            fragment_pair_damping_events: 0,
            fragment_pair_resting_contacts: 0,
            fragment_floor_contacts: 0,
            fragment_floor_resting_contacts: 0,
            post_fracture_joint_corrections: 0,
            bone_joint_subluxations: 0,
            joint_ligament_damage_events: 0,
            active_wounds: 0,
            active_fluids: 0,
            active_blood_stains: 0,
            active_contusions: 0,
            active_fragments: 0,
            sleeping_fragments: 0,
            solver_iterations: 0,
            outline_contacts: 0,
            max_outline_overlap: 0.0,
            max_overlap_between_parts: 0.0,
            max_overlap_between_bodies: 0.0,
            limb_clashes: 0,
            max_clash_force: 0.0,
            fragment_sleep_events: 0,
            fragment_wake_events: 0,
            fragment_budget_skips: 0,
            fracture_budget_blocks: 0,
            fragment_bone_checks: 0,
            fragment_bone_budget_skips: 0,
            fragment_pair_checks: 0,
            fragment_pair_budget_skips: 0,
            fragment_tissue_checks: 0,
            fragment_tissue_budget_skips: 0,
            fluid_budget_replacements: 0,
            blood_stain_deposits: 0,
            blood_stain_budget_replacements: 0,
            contusion_events: 0,
            tissue_fatigue_events: 0,
            tissue_plastic_events: 0,
            muscle_fiber_tears: 0,
            tear_propagations: 0,
            muscle_crush_ruptures: 0,
            cavity_pressure_events: 0,
            cavity_ruptures: 0,
            organ_damage_events: 0,
            organ_penetrations: 0,
            rib_organ_punctures: 0,
            organ_ruptures: 0,
            skin_flap_detachments: 0,
            vessel_lacerations: 0,
            fragment_vessel_lacerations: 0,
            wound_reopens: 0,
            wound_budget_replacements: 0,
            wound_leaks: 0,
            fracture_marrow_sources: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AnatomyValidation {
    pub skin_points: i32,
    pub muscle_points: i32,
    pub bone_samples: i32,
    pub bone_samples_outside_skin: i32,
    pub bone_samples_outside_muscle: i32,
    pub bone_segments_outside_skin: i32,
    pub bone_segments_outside_muscle: i32,
}

#[derive(Clone, Copy, Debug)]
struct ToolProfile {
    mass_scale: f64,
    tissue_push_scale: f64,
    tissue_load_scale: f64,
    contusion_scale: f64,
    bone_push_scale: f64,
    bone_load_scale: f64,
    /// Divides the load a tool puts into bone; above 1 the tool struggles to break it.
    fracture_scale: f64,
    /// How readily a blade edge severs the fibers it crosses.
    cut_pressure_scale: f64,
    /// How readily a heavy head splits tissue it crushes.
    crush_tear_scale: f64,
    /// How far past a bone's strength a blow of this tool must go to drive
    /// the broken ends out through the skin, against
    /// `Materials::open_fracture_overload`.
    open_fracture_scale: f64,
    fluid_scale: f64,
    drag_scale: f64,
    rebound_scale: f64,
}

impl Default for ToolProfile {
    fn default() -> Self {
        Self {
            mass_scale: 1.0,
            tissue_push_scale: 1.0,
            tissue_load_scale: 1.0,
            contusion_scale: 1.0,
            bone_push_scale: 1.0,
            bone_load_scale: 1.0,
            fracture_scale: 1.0,
            cut_pressure_scale: 0.0,
            crush_tear_scale: 0.0,
            open_fracture_scale: 1.0,
            fluid_scale: 1.0,
            drag_scale: 1.0,
            rebound_scale: 1.0,
        }
    }
}

/// A tool's striking part as a segment with a radius.
#[derive(Clone, Copy, Debug, Default)]
struct ToolContactShape {
    axis_start: Vec2,
    axis_end: Vec2,
    direction: Vec2,
    blade_normal: Vec2,
    radius: f64,
    influence: f64,
    cutting_edge: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct ToolPointContact {
    normal: Vec2,
    distance: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct OrganToolContact {
    tool_point: Vec2,
    contact: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SegmentClosestPoints {
    t_a: f64,
    t_b: f64,
    point_a: Vec2,
    point_b: Vec2,
    distance: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Aabb {
    min: Vec2,
    max: Vec2,
}

#[derive(Clone, Copy, Debug)]
struct WoundAnchorCandidate {
    point: usize,
    bone: usize,
    t: f64,
    offset: Vec2,
    distance_sq: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CavityMetrics {
    current_area: f64,
    average_load: f64,
    peak_load: f64,
    centroid: Vec2,
    samples: usize,
}

#[derive(Clone, Debug)]
pub struct World {
    /// For filming only (`film.rs`).
    film: Option<Vec<(f64, MotionSnapshot)>>,
    materials: Materials,
    points: Vec<Point>,
    /// How each point is held besides by its fibers, index for index
    /// (`PointHold`).
    point_holds: Vec<PointHold>,
    springs: Vec<Spring>,
    /// Each spring's wear, index for index (`SpringWear`).
    spring_wear: Vec<SpringWear>,
    areas: Vec<AreaConstraint>,
    attachments: Vec<Attachment>,
    triangles: Vec<Triangle>,
    bones: Vec<BoneSegment>,
    /// The flesh over each bone of the body as built (`BoneSegment::cover`).
    bone_covers: Vec<cover::BoneCover>,
    bone_attachments: Vec<BoneAttachment>,
    bone_joints: Vec<BoneJoint>,
    /// The muscles and tendons across the joints (`tendons.rs`).
    tendons: Vec<Tendon>,
    vessels: Vec<VesselSegment>,
    cavities: Vec<CavityRegion>,
    organs: Vec<OrganRegion>,
    fluids: Vec<FluidParticle>,
    blood_stains: Vec<BloodStain>,
    /// The trails blood on the skin left running down it (see `blood.rs`).
    blood_trails: Vec<BloodTrail>,
    blood_trail_write_cursor: usize,
    wounds: Vec<WoundSource>,
    stats: Stats,
    debug: ContactDebug,
    /// What each body in the world has of its own besides its flesh and
    /// bones: its blood, limbs, punches, and broken bones (`bodies.rs`).
    bodies: Vec<bodies::BodyState>,
    fluid_write_cursor: usize,
    /// Broken skin springs, where blood can leave the body.
    open_skin: Vec<usize>,
    /// Blood fresh injuries have thrown out this step.
    fresh_blood_used: i32,
    blood_stain_write_cursor: usize,
    fluid_seed: u32,
    tool: tools::ToolBody,
    /// Skin springs a blade severed this step; cuts deepen into the muscle
    /// right under them.
    fresh_skin_cuts: Vec<usize>,
    /// The tissue sheets' outlines, and the points and stretches of them that
    /// may touch this step.
    outlines: Vec<outline::OutlineLoop>,
    outline_pairs: Vec<outline::OutlinePair>,
    /// Each skin point a pair between two bodies touches this step, with a
    /// muscle point the fat ties it to, and how many such skin points each
    /// of those muscle points is tied to (`outline.rs`).
    flesh_under_skin: Vec<(usize, usize)>,
    flesh_ties: Vec<(usize, usize)>,
    /// What the skin holds of each bone as the body was built, and the mesh
    /// it was worked out for; the places along bones that meet the skin
    /// round them this substep, and the muscle under the skin they press
    /// (`skin_hold.rs`).
    bones_in_skin: Vec<skin_hold::BoneInSkin>,
    /// The shapes of the bones that are more than rods (`BoneSegment::shape`,
    /// `shaped_bones.rs`).
    bone_shapes: Vec<shaped_bones::BoneShape>,
    /// The points of flesh that lie inside a shaped bone and move as part of
    /// it (`PointHold::bony`), and the skin over shaped bones, which flesh
    /// as thick as a body's keeps off them (`shaped_bones.rs`).
    bony_flesh: Vec<usize>,
    skin_on_bone: Vec<shaped_bones::SkinOnBone>,
    /// The places round shaped bones that the floor or a side of the world
    /// pushed this substep, and how hard (`shaped_bones.rs`).
    bones_on_the_ground: Vec<shaped_bones::OnTheGround>,
    bones_in_skin_key: Option<(u64, usize, usize, usize)>,
    /// Each fat tie by the skin point it holds, in order (`skin_hold.rs`).
    fat_ties_by_skin: Vec<(usize, usize)>,
    skin_holds: Vec<skin_hold::SkinHold>,
    skin_columns: Vec<(usize, usize)>,
    skin_column_ties: Vec<(usize, usize)>,
    /// How hard a bat or hammer knocked each point this step, before the
    /// broad face spreads it; a blow that lands on a scab knocks it open.
    blunt_knock: Vec<f64>,
    /// The fists figures threw pressing on another body this step
    /// (`punch.rs`, `tools.rs`).
    fist_contacts: Vec<tools::FistContact>,
    /// The fists side-view fighters landed this step, each waiting to share
    /// its momentum with the piece it landed on (`mover.rs`).
    fist_blows: Vec<mover::FistBlow>,
    /// Where the tissue and bones were as the first fist to land this step
    /// touched the skin, and the tool (`Materials::fist_lands_solved`),
    /// drawn for the step in place of where it left them
    /// (`World::blend_motion`).
    impact: Option<motion::MotionSnapshot>,
    /// The same as another fist touched, when one step has two: drawn for the
    /// next step, or that fist would never be seen to touch.
    impact_next: Option<motion::MotionSnapshot>,
    /// For the read-outs (`print_landings_seen`): each fist that landed this
    /// step, where its sweep ran and stopped, and the bone its blow went to
    /// with how far that bone's skin lay from the knuckles (`mover.rs`).
    #[cfg(test)]
    pub(super) landings_traced: Vec<mover::LandingTrace>,
    /// For the read-outs: each blow passed this step, by the fighter that
    /// threw it, the bone it went to, and how far that bone's skin lay from
    /// the knuckles' middle as it was measured, in pixels.
    #[cfg(test)]
    pub(super) blows_traced: Vec<(usize, usize, Option<usize>, f64, f64)>,
    /// For the read-outs: how each fist that landed this step met what it
    /// struck (`mover::BlowMet`).
    #[cfg(test)]
    pub(super) blows_met: Vec<mover::BlowMet>,
    /// For the read-outs: each fist that touched the skin this step
    /// (`World::fist_touch`), landed or not: the fighter, the skin point,
    /// how far through its substep it touched, the momentum its landing's
    /// sweep gave, its speed in metres a second, and whether it landed.
    #[cfg(test)]
    pub(super) touches_traced: Vec<(usize, usize, f64, f64, f64, bool)>,
    /// The punches side-view fighters landed on another body this step, and
    /// what each struck, for a game to read (`sight.rs`).
    landed_punches: Vec<LandedPunch>,
    /// The parts of two side-view fighters that are passing each other, each
    /// a body and a sheet of its flesh, the lower body's first
    /// (`World::note_passing_parts`).
    passing_parts: Vec<[(u8, u8); 2]>,
    /// Which points belonged to flesh at the start of this step (see
    /// [`World::flesh_points`]); flesh torn away is not there to touch.
    flesh: Vec<bool>,
    /// How tall the body is drawn, in pixels; blood is drawn to the same
    /// scale (see `blood.rs`).
    body_height: f64,
    /// Fibers a blade cut this step, whose cut opens when the knife's step
    /// ends.
    pending_cuts: Vec<usize>,
    /// Fibers stretching tore this step, which split open across themselves
    /// once the solver is done (see `cuts.rs`).
    pending_tears: Vec<usize>,
    /// Counts changes to which points the springs and triangles join, so
    /// anything built from the mesh knows to rebuild.
    topology_version: u64,
    /// The clock that times each phase of a step, when one is set
    /// ([`World::time_phases`]), and what it measured.
    phase_clock: Option<PhaseClock>,
    phase_times: PhaseTimes,
    /// What `strike_scenarios --trace` and `--why` follow through each
    /// phase, what each phase of the last step did to them, and how far
    /// through the step the phase being run is (`phases.rs`).
    traced: Vec<Traced>,
    traced_stages: Vec<TracedStage>,
    /// While something is traced, which limbs of two bodies pressed on each
    /// other in each substep of the last step, a line each (`clash.rs`).
    traced_clashes: Vec<String>,
    trace_time: f64,
    trace_call: usize,
    /// What each phase pushed each body by, while that is added up
    /// ([`World::weigh_pushes`]).
    pub(super) pushes: Option<Pushes>,
    /// What has happened to the body, when a journal is kept
    /// ([`World::keep_journal`]).
    journal: Option<Journal>,
    /// The spatial grid the contact passes rebuild for each search, kept so
    /// its arrays are reused.
    grid: grid::SpatialGrid,
    /// Each point's inverse mass, worked out as each substep begins
    /// (`World::refresh_inverse_masses`).
    inverse_masses: Vec<f64>,
    /// The tissue's soft constraints' work for this substep, kept from its
    /// first pass for the others while `Materials::reuse_soft_work` is set
    /// (`soft::SoftReuse`); the substeps begun so far, and how often a pass
    /// has moved where a point began its substep, which say whether that
    /// work still holds.
    soft_reuse: soft::SoftReuse,
    substeps_begun: u64,
    places_moved: u64,
    /// The time a velocity spans in the solver's passes: a substep while the
    /// substeps run (`soft.rs`), a step otherwise; and how far through the
    /// step the substeps have come.
    solver_dt: f64,
    solver_progress: f64,
    /// Skin has torn or been cut since the outline's hold was measured.
    outline_wrap_stale: bool,
    /// Where the floor the body stands on lies, in pixels down the window;
    /// infinitely far down for a world with no floor.
    floor_y: f64,
    /// The ends of the pelvis, held up where the body stands (`stance.rs`).
    hip_holds: Vec<HipHold>,
    /// The feet, held where they stand on the floor (`stance.rs`).
    foot_holds: Vec<FootHold>,
    /// The knees and elbows that bear on the floor on bone
    /// (`bony_ends.rs`).
    bony_ends: Vec<bony_ends::BonyEnd>,
    /// Where two bodies' limbs press on each other this substep
    /// (`clash.rs`).
    clashes: Vec<clash::Clash>,
    /// Each foot hold's foot, bone and flesh, as one piece this substep:
    /// the piece its ankle holds it by (`sides.rs`).
    foot_pieces: Vec<Option<sides::BonePiece>>,
    /// How hard the floor has pushed each point up since a read-out asked
    /// (`World::measure_floor_push`): the point's mass times how far the
    /// floor lifted it, summed over every lift; `None`, and nothing
    /// measured, unless asked.
    floor_push: Option<Vec<f64>>,
    /// The floor's lifts of the flesh over the substep so far, for the
    /// feet's grip by their flesh (`Materials::feet_grip_by_flesh`), and
    /// each foot hold's flesh push by its heel and ball over the last whole
    /// substep, as an impulse (`World::measure_foot_flesh`).
    flesh_on_floor: Option<feet_on_floor::FleshOnFloor>,
    foot_flesh_push: Vec<[f64; 2]>,
    /// Each bone with its share of the flesh held to it, as one piece this
    /// substep (`sides.rs`).
    bone_pieces: Vec<Option<sides::BonePiece>>,
    /// The two pieces each joint that holds its bones with their flesh holds
    /// together this substep (`sides.rs`).
    joint_sides: Vec<Option<sides::JointSides>>,
    /// Each fighter's back of vertebrae as this substep solves it, and
    /// whether each joint is one of theirs (`spine.rs`).
    spines: Vec<spine::Chain>,
    in_spine: Vec<bool>,
    /// Whether each bone is a vertebra, a block of them, or the neck's bone
    /// over them, of a back solved so this substep; empty in a world with
    /// none.
    vertebrae: Vec<bool>,
    /// Each hand or foot whose joint stands at its stop this substep, by
    /// its bone (`stopped_ends.rs`).
    stopped_ends: Vec<Option<stopped_ends::StoppedEnd>>,
    /// How much of the floor's push each foot shares with its shin, by its
    /// bone, as its fighter lies down or stands (`stopped_ends.rs`).
    foot_floor_shares: Vec<f64>,
    /// How those joints moved each bone this phase, as a shift and a turn
    /// about the centre of its piece, which the flesh held to it follows
    /// (`World::move_flesh_with_sides`).
    side_motion: Vec<(Vec2, f64)>,
    /// Each point of skin come away from the muscle under it this substep,
    /// which no bone carries with its flesh (`World::loose_skin`).
    loose_skin: Vec<bool>,
    /// The flesh each bone carries in its piece this substep, each point
    /// with its share (`sides::share_of`).
    side_flesh: Vec<Vec<(usize, f64)>>,
    /// Each bone a joint holds with its flesh this substep (`sides.rs`),
    /// which its muscle's ties pull with that flesh.
    side_bones: Vec<bool>,
    /// Each side-view fighter's feet standing on the floor this substep,
    /// which its legs push its hips from (`balance.rs`); empty while its
    /// legs do not carry its hips (`Materials::legs_carry`).
    stances: Vec<Option<balance::Stance>>,
    /// How hard the legs pushed each foot hold's foot this substep, as an
    /// impulse (`balance.rs`): the weight it bears, which its grip on the
    /// floor follows (`solve_foot_holds`).
    foot_bearing: Vec<Vec2>,
    /// What each body's legs pushed with, and its feet bore, over the last
    /// substep, for the tools that print it (`balance.rs`).
    balance_reports: Vec<balance::BalanceReport>,
    /// Each bone a tool presses this substep, which its joints hold on its
    /// light bone alone (`World::measure_tool_pressed`).
    tool_pressed: Vec<bool>,
}

impl Default for World {
    fn default() -> Self {
        Self::new(Materials::default())
    }
}

impl World {
    pub fn new(materials: Materials) -> Self {
        Self {
            film: None,
            materials,
            points: Vec::new(),
            point_holds: Vec::new(),
            springs: Vec::new(),
            spring_wear: Vec::new(),
            areas: Vec::new(),
            attachments: Vec::new(),
            triangles: Vec::new(),
            bones: Vec::new(),
            bone_covers: Vec::new(),
            bone_attachments: Vec::new(),
            bone_joints: Vec::new(),
            tendons: Vec::new(),
            vessels: Vec::new(),
            cavities: Vec::new(),
            organs: Vec::new(),
            fluids: Vec::new(),
            blood_stains: Vec::new(),
            blood_trails: Vec::new(),
            blood_trail_write_cursor: 0,
            wounds: Vec::new(),
            stats: Stats::default(),
            debug: ContactDebug::default(),
            bodies: vec![bodies::BodyState::new(&materials)],
            fluid_write_cursor: 0,
            open_skin: Vec::new(),
            fresh_blood_used: 0,
            blood_stain_write_cursor: 0,
            fluid_seed: 0x9e3779b9,
            tool: tools::ToolBody::default(),
            fresh_skin_cuts: Vec::new(),
            outlines: Vec::new(),
            outline_pairs: Vec::new(),
            flesh_under_skin: Vec::new(),
            flesh_ties: Vec::new(),
            bones_in_skin: Vec::new(),
            bone_shapes: Vec::new(),
            bony_flesh: Vec::new(),
            skin_on_bone: Vec::new(),
            bones_on_the_ground: Vec::new(),
            bones_in_skin_key: None,
            fat_ties_by_skin: Vec::new(),
            skin_holds: Vec::new(),
            skin_columns: Vec::new(),
            skin_column_ties: Vec::new(),
            blunt_knock: Vec::new(),
            fist_contacts: Vec::new(),
            fist_blows: Vec::new(),
            impact: None,
            impact_next: None,
            #[cfg(test)]
            landings_traced: Vec::new(),
            #[cfg(test)]
            blows_traced: Vec::new(),
            #[cfg(test)]
            blows_met: Vec::new(),
            #[cfg(test)]
            touches_traced: Vec::new(),
            landed_punches: Vec::new(),
            passing_parts: Vec::new(),
            flesh: Vec::new(),
            body_height: blood::STANDARD_BODY_HEIGHT,
            pending_cuts: Vec::new(),
            pending_tears: Vec::new(),
            topology_version: 0,
            phase_clock: None,
            phase_times: PhaseTimes::default(),
            traced: Vec::new(),
            traced_stages: Vec::new(),
            traced_clashes: Vec::new(),
            trace_time: 0.0,
            trace_call: 0,
            pushes: None,
            journal: None,
            grid: grid::SpatialGrid::default(),
            inverse_masses: Vec::new(),
            soft_reuse: soft::SoftReuse::default(),
            substeps_begun: 0,
            places_moved: 0,
            solver_dt: materials.fixed_dt,
            solver_progress: 1.0,
            outline_wrap_stale: false,
            floor_y: f64::INFINITY,
            hip_holds: Vec::new(),
            foot_holds: Vec::new(),
            bony_ends: Vec::new(),
            clashes: Vec::new(),
            foot_pieces: Vec::new(),
            floor_push: None,
            flesh_on_floor: None,
            foot_flesh_push: Vec::new(),
            bone_pieces: Vec::new(),
            joint_sides: Vec::new(),
            spines: Vec::new(),
            in_spine: Vec::new(),
            vertebrae: Vec::new(),
            stopped_ends: Vec::new(),
            foot_floor_shares: Vec::new(),
            side_motion: Vec::new(),
            loose_skin: Vec::new(),
            side_flesh: Vec::new(),
            side_bones: Vec::new(),
            stances: Vec::new(),
            foot_bearing: Vec::new(),
            balance_reports: Vec::new(),
            tool_pressed: Vec::new(),
        }
    }

    /// Where the floor the body stands on lies, in pixels down the window.
    pub fn floor_y(&self) -> f64 {
        self.floor_y
    }

    /// Lays the floor at `floor_y` pixels down the window.
    pub fn set_floor_y(&mut self, floor_y: f64) {
        self.floor_y = floor_y;
    }

    /// Moves everything in the world `dx` pixels across, as built and as it
    /// is now: a body built in one place and moved is the same body, fiber
    /// for fiber, wherever it is put. Built where it is to stand, a body
    /// came out a little different: which flesh its fat ties joined was
    /// settled by rounding where nearby points lay the same distance off,
    /// and rounding differs from place to place (`strike_scenarios --twin
    /// across`).
    pub fn move_across(&mut self, dx: f64) {
        let moved = |at: &mut Vec2| at.x += dx;
        for state in &mut self.bodies {
            if let Some(rig) = &mut state.fighter {
                moved(&mut rig.stand);
            }
        }
        for point in &mut self.points {
            moved(&mut point.position);
            moved(&mut point.previous);
            moved(&mut point.home);
        }
        for bone in &mut self.bones {
            for at in [
                &mut bone.a,
                &mut bone.b,
                &mut bone.previous_a,
                &mut bone.previous_b,
                &mut bone.home_a,
                &mut bone.home_b,
            ] {
                moved(at);
            }
        }
        for vessel in &mut self.vessels {
            moved(&mut vessel.a);
            moved(&mut vessel.b);
        }
        for organ in &mut self.organs {
            moved(&mut organ.center);
        }
        for cavity in &mut self.cavities {
            moved(&mut cavity.centroid);
        }
        for hold in &mut self.hip_holds {
            moved(&mut hold.home);
        }
        for hold in &mut self.foot_holds {
            for planted in &mut hold.planted {
                moved(planted);
            }
            if let Some(toes) = &mut hold.toes {
                let mut tip = Vec2 {
                    x: toes.planted,
                    y: 0.0,
                };
                moved(&mut tip);
                toes.planted = tip.x;
            }
        }
        for wound in &mut self.wounds {
            moved(&mut wound.position);
        }
        for fluid in &mut self.fluids {
            moved(&mut fluid.position);
            moved(&mut fluid.previous);
        }
        for stain in &mut self.blood_stains {
            moved(&mut stain.position);
        }
        self.move_tool_across(dx);
    }

    /// Sets every point and bone moving at `velocity`, in pixels per second,
    /// as though the whole body were thrown.
    pub fn set_body_velocity(&mut self, velocity: Vec2) {
        let travel = scale(velocity, self.materials.fixed_dt);
        for point in &mut self.points {
            if !point.pinned {
                point.previous = subtract(point.position, travel);
            }
        }
        for bone in &mut self.bones {
            if !bone.pinned {
                bone.previous_a = subtract(bone.a, travel);
                bone.previous_b = subtract(bone.b, travel);
            }
        }
    }

    /// The ends of the pelvis held up where the body stands.
    pub fn hip_holds(&self) -> &[HipHold] {
        &self.hip_holds
    }

    /// Holds end `b` (or else `a`) of bone `bone` up where it lies now, as
    /// the hips are held (`stance.rs`).
    pub fn hold_hip(&mut self, bone: usize, end_b: bool) {
        let Some(segment) = self.bones.get(bone) else {
            return;
        };
        self.hip_holds.push(HipHold {
            bone,
            end_b,
            home: if end_b { segment.b } else { segment.a },
            aim: Vec2::default(),
            impulse: Vec2::default(),
            carry: None,
        });
    }

    /// The feet held where they stand on the floor.
    pub fn foot_holds(&self) -> &[FootHold] {
        &self.foot_holds
    }

    /// Holds bone `bone`, a foot, where it stands now, as the friction under
    /// a foot bearing weight holds it (`stance.rs`).
    pub fn plant_foot(&mut self, bone: usize) {
        let Some(segment) = self.bones.get(bone) else {
            return;
        };
        self.foot_holds.push(FootHold {
            bone,
            planted: [segment.a, segment.b],
            impulse: [Vec2::default(); 2],
            grip: [0.0; 2],
            lifted: [false; 2],
            swinging: false,
            load: 1.0,
            swing_to: Vec2::default(),
            swing_speed: Vec2::default(),
            swing_impulse: Vec2::default(),
            ball_reach: 0.0,
            heel_rest: 0.0,
            toes: None,
        });
    }

    /// Gives joint `joint` the muscles `drive`, which hold it at the angle
    /// it was built at.
    pub fn drive_bone_joint(&mut self, joint: usize, drive: JointDrive) {
        if let Some(joint) = self.bone_joints.get_mut(joint) {
            joint.drive = drive;
        }
    }

    pub fn materials(&self) -> &Materials {
        &self.materials
    }

    /// Changes setting `name` of this world's [`Materials`] to `value`, as
    /// `--set` does for a world being built, from the next step on: for the
    /// tools, to play a change from partway into a run. A setting read only
    /// as a body is built keeps what it built.
    pub fn set_setting(&mut self, name: &str, value: &str) -> Result<(), String> {
        self.materials.set(name, value)
    }

    pub fn points(&self) -> &[Point] {
        &self.points
    }

    /// How each point is held besides by its fibers, at the point's own
    /// index.
    pub fn point_holds(&self) -> &[PointHold] {
        &self.point_holds
    }

    /// Adds `point` held as `hold`, and returns its index: the two lists only
    /// ever grow, together.
    fn push_point(&mut self, point: Point, hold: PointHold) -> usize {
        self.points.push(point);
        self.point_holds.push(hold);
        self.points.len() - 1
    }

    pub fn springs(&self) -> &[Spring] {
        &self.springs
    }

    /// Each spring's wear, at the spring's own index.
    pub fn spring_wear(&self) -> &[SpringWear] {
        &self.spring_wear
    }

    /// Adds `spring` with what it has been through, `wear`, and returns its
    /// index: the two lists only ever grow, together.
    fn push_spring(&mut self, spring: Spring, wear: SpringWear) -> usize {
        self.springs.push(spring);
        self.spring_wear.push(wear);
        self.springs.len() - 1
    }

    pub fn areas(&self) -> &[AreaConstraint] {
        &self.areas
    }

    pub fn attachments(&self) -> &[Attachment] {
        &self.attachments
    }

    pub fn triangles(&self) -> &[Triangle] {
        &self.triangles
    }

    pub fn bones(&self) -> &[BoneSegment] {
        &self.bones
    }

    pub fn bone_attachments(&self) -> &[BoneAttachment] {
        &self.bone_attachments
    }

    pub fn bone_joints(&self) -> &[BoneJoint] {
        &self.bone_joints
    }

    pub fn vessels(&self) -> &[VesselSegment] {
        &self.vessels
    }

    pub fn cavities(&self) -> &[CavityRegion] {
        &self.cavities
    }

    pub fn organs(&self) -> &[OrganRegion] {
        &self.organs
    }

    pub fn fluids(&self) -> &[FluidParticle] {
        &self.fluids
    }

    pub fn blood_stains(&self) -> &[BloodStain] {
        &self.blood_stains
    }

    pub fn wounds(&self) -> &[WoundSource] {
        &self.wounds
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Changes whenever a cut rejoins the mesh's points, springs, and
    /// triangles differently; outlines built from the mesh must be rebuilt.
    pub fn topology_version(&self) -> u64 {
        self.topology_version
    }

    pub fn debug(&self) -> &ContactDebug {
        &self.debug
    }

    /// The share of its blood the first body has left.
    pub fn blood_volume_fraction(&self) -> f64 {
        self.blood_volume_fraction_of(0)
    }

    /// How firm the first body's flesh is for the blood it has left.
    pub fn blood_turgor_scale(&self) -> f64 {
        self.blood_turgor_scale_of(0)
    }

    pub fn add_point(&mut self, position: Vec2, layer: TissueLayer, pinned: bool) -> usize {
        self.push_point(
            Point {
                position,
                previous: position,
                home: position,
                layer,
                pinned,
                mass: if layer == TissueLayer::Muscle {
                    1.25
                } else {
                    1.0
                },
                ..Point::default()
            },
            PointHold::default(),
        )
    }

    /// Adds a spring between points `a` and `b` as they lie now, `stiffness`
    /// times as stiff as `STANDARD_SPRING_STIFFNESS`. The body's springs are
    /// as stiff as the tissue they are in (`tissue.rs`).
    pub fn add_spring(
        &mut self,
        a: usize,
        b: usize,
        layer: TissueLayer,
        stiffness: f64,
        tear_stretch: f64,
        tear_impulse: f64,
        fiber: bool,
    ) {
        if a == b || a >= self.points.len() || b >= self.points.len() {
            return;
        }
        if self.springs.iter().any(|spring| {
            spring.layer == layer
                && ((spring.a == a && spring.b == b) || (spring.a == b && spring.b == a))
        }) {
            return;
        }
        let rest = distance(self.points[a].position, self.points[b].position);
        self.push_spring(
            Spring {
                a,
                b,
                rest,
                stiffness: stiffness * STANDARD_SPRING_STIFFNESS,
                kind: match (layer, fiber) {
                    (TissueLayer::Skin, _) => SpringKind::Skin,
                    (TissueLayer::Muscle, true) => SpringKind::Fiber,
                    (TissueLayer::Muscle, false) => SpringKind::Shear,
                },
                layer,
                ..Spring::default()
            },
            SpringWear {
                rest_reference: rest,
                tear_stretch,
                tear_impulse,
                fiber,
                ..SpringWear::default()
            },
        );
    }

    /// Adds a triangle's area constraint over points `a`, `b`, and `c` as
    /// they lie now, `stiffness` times as stiff as `STANDARD_AREA_STIFFNESS`.
    pub fn add_area(&mut self, a: usize, b: usize, c: usize, layer: TissueLayer, stiffness: f64) {
        if a >= self.points.len() || b >= self.points.len() || c >= self.points.len() {
            return;
        }
        self.areas.push(AreaConstraint {
            a,
            b,
            c,
            edge_ab: self.find_spring_index(a, b, layer),
            edge_bc: self.find_spring_index(b, c, layer),
            edge_ca: self.find_spring_index(c, a, layer),
            rest_area: signed_area(
                self.points[a].position,
                self.points[b].position,
                self.points[c].position,
            ),
            stiffness: stiffness * STANDARD_AREA_STIFFNESS,
            layer,
            impulse: 0.0,
        });
    }

    pub fn add_cavity_from_areas(&mut self, area_indices: Vec<usize>) -> usize {
        let mut filtered = Vec::new();
        let mut rest_area = 0.0;
        let mut weighted_centroid = Vec2::default();
        for index in area_indices {
            if index >= self.areas.len() {
                continue;
            }
            let area = self.areas[index];
            if area.layer != TissueLayer::Muscle {
                continue;
            }
            let weight = area.rest_area.abs();
            if weight <= EPSILON {
                continue;
            }
            let centroid = Vec2 {
                x: (self.points[area.a].home.x
                    + self.points[area.b].home.x
                    + self.points[area.c].home.x)
                    / 3.0,
                y: (self.points[area.a].home.y
                    + self.points[area.b].home.y
                    + self.points[area.c].home.y)
                    / 3.0,
            };
            weighted_centroid.x += centroid.x * weight;
            weighted_centroid.y += centroid.y * weight;
            rest_area += weight;
            filtered.push(index);
        }
        if filtered.is_empty() || rest_area <= EPSILON {
            return MISSING_ANCHOR;
        }
        let centroid = scale(weighted_centroid, 1.0 / rest_area);
        let index = self.cavities.len();
        self.cavities.push(CavityRegion {
            area_indices: filtered,
            rest_area,
            pressure: 0.0,
            collapse: 0.0,
            centroid,
            ruptured: false,
        });
        index
    }

    pub fn add_organ_region(&mut self, kind: OrganKind, center: Vec2, radius: Vec2) -> usize {
        let (anchor_point, anchor_offset) = self.nearest_vessel_point_anchor(center);
        let index = self.organs.len();
        self.organs.push(OrganRegion {
            kind,
            center,
            radius: Vec2 {
                x: radius.x.max(2.0),
                y: radius.y.max(2.0),
            },
            anchor_point,
            anchor_offset,
            ..OrganRegion::default()
        });
        index
    }

    pub fn add_attachment(&mut self, skin_point: usize, muscle_point: usize) {
        if skin_point >= self.points.len() || muscle_point >= self.points.len() {
            return;
        }
        if self.attachments.iter().any(|attachment| {
            attachment.skin_point == skin_point && attachment.muscle_point == muscle_point
        }) {
            return;
        }
        self.attachments.push(Attachment {
            skin_point,
            muscle_point,
            rest: distance(
                self.points[skin_point].position,
                self.points[muscle_point].position,
            )
            .max(self.materials.point_spacing * 0.34),
            broken: false,
            stress: 0.0,
            stiffness: DEFAULT_ATTACHMENT_STIFFNESS,
            impulse: 0.0,
        });
    }

    pub fn add_triangle(&mut self, a: usize, b: usize, c: usize, layer: TissueLayer) {
        if a >= self.points.len() || b >= self.points.len() || c >= self.points.len() {
            return;
        }
        self.triangles.push(Triangle {
            a,
            b,
            c,
            edge_ab: self.find_spring_index(a, b, layer),
            edge_bc: self.find_spring_index(b, c, layer),
            edge_ca: self.find_spring_index(c, a, layer),
            layer,
            ..Triangle::default()
        });
    }

    pub fn add_bone_segment(
        &mut self,
        a: Vec2,
        b: Vec2,
        radius: f64,
        fracture_impulse: f64,
        pinned: bool,
    ) -> usize {
        self.add_bone_segment_with_kind(a, b, radius, fracture_impulse, pinned, BoneKind::Generic)
    }

    pub fn add_bone_segment_with_kind(
        &mut self,
        a: Vec2,
        b: Vec2,
        radius: f64,
        fracture_impulse: f64,
        pinned: bool,
        kind: BoneKind,
    ) -> usize {
        let index = self.bones.len();
        self.bones.push(BoneSegment {
            kind,
            a,
            b,
            previous_a: a,
            previous_b: b,
            home_a: a,
            home_b: b,
            radius,
            rest_length: distance(a, b).max(EPSILON),
            fracture_impulse,
            pinned,
            ..BoneSegment::default()
        });
        index
    }

    pub fn add_bone_attachment(&mut self, point: usize, bone: usize, t: f64) {
        if point >= self.points.len() || bone >= self.bones.len() {
            return;
        }
        let t = t.clamp(0.0, 1.0);
        let anchor = bone_point(self.bones[bone], t);
        let point_position = self.points[point].position;
        let (along, across) = bone_tie_frame(&self.bones[bone], t, point_position);
        self.bone_attachments.push(BoneAttachment {
            point,
            bone,
            t,
            offset: subtract(point_position, anchor),
            along,
            across,
            impulse: Vec2::default(),
            rest: distance(point_position, anchor).max(self.materials.point_spacing * 0.42),
            stress: 0.0,
            broken: false,
            holds_piece: false,
            in_crushed_flesh: false,
        });
    }

    /// Joins bone `a` at `t_a` along it to bone `b` at `t_b`, free to turn
    /// from `min_angle` to `max_angle` off the angle between them now; the
    /// new joint's index, or `None` for bones that cannot be joined.
    pub fn add_bone_joint(
        &mut self,
        a: usize,
        t_a: f64,
        b: usize,
        t_b: f64,
        min_angle: f64,
        max_angle: f64,
    ) -> Option<usize> {
        if a >= self.bones.len() || b >= self.bones.len() || a == b {
            return None;
        }
        let t_a = t_a.clamp(0.0, 1.0);
        let t_b = t_b.clamp(0.0, 1.0);
        let anchor_b = bone_point(self.bones[b], t_b);
        let rest = distance(bone_point(self.bones[a], t_a), anchor_b)
            .max(self.materials.point_spacing * 0.70);
        self.bone_joints.push(BoneJoint {
            a,
            b,
            t_a,
            t_b,
            rest,
            hold: joint_hold_offset(&self.bones[a], t_a, anchor_b, rest),
            rest_angle: wrap_angle(bone_angle(self.bones[b]) - bone_angle(self.bones[a])),
            min_angle: min_angle.min(max_angle),
            max_angle: min_angle.max(max_angle),
            ..BoneJoint::default()
        });
        Some(self.bone_joints.len() - 1)
    }

    pub fn add_vessel_segment(&mut self, a: Vec2, b: Vec2, radius: f64, pressure: f64) -> usize {
        let (anchor_a, offset_a) = self.nearest_vessel_point_anchor(a);
        let (anchor_b, offset_b) = self.nearest_vessel_point_anchor(b);
        let index = self.vessels.len();
        self.vessels.push(VesselSegment {
            a,
            b,
            radius: radius.max(0.8),
            pressure: pressure.max(0.1),
            laceration_impulse: self.materials.major_vessel_laceration_impulse,
            anchor_a,
            anchor_b,
            offset_a,
            offset_b,
            ..VesselSegment::default()
        });
        index
    }

    /// One step of `dt` seconds with this input, in a window `width` pixels
    /// wide, whose sides nothing passes; the body stands on its own floor
    /// ([`World::floor_y`]).
    pub fn step(&mut self, dt: f64, input: &InputState, width: f64) {
        self.timed_step(|world| world.run_step(dt, input, width));
    }

    /// One step, phase by phase; [`World::time_phases`] can time each.
    fn run_step(&mut self, dt: f64, input: &InputState, width: f64) {
        // The fighters the movement AI moves choose their moves first, from
        // the world as it stands between two steps, as they learned to.
        self.timed("ai moves", Self::drive_ai_fighters);
        // Where the punching fists stood as the step began, to tell how fast
        // they moved over it.
        let fists = self.punching_fists();
        self.landed_punches.clear();
        self.film_step_begins();
        self.impact = self.impact_next.take();
        #[cfg(test)]
        self.landings_traced.clear();
        #[cfg(test)]
        self.blows_traced.clear();
        #[cfg(test)]
        self.blows_met.clear();
        #[cfg(test)]
        self.touches_traced.clear();
        self.timed("flesh mask", |world| {
            world.refresh_open_skin();
            world.refresh_flesh();
        });
        self.fresh_blood_used = 0;
        let floor_y = self.floor_y;
        let profile = tool_profile(input.tool);
        let striker_radius = tool_geometry(input.tool).contact_radius;
        let striker_mass = self.materials.striker_mass * input.power * profile.mass_scale;
        let striker_speed = hypot(input.vx, input.vy);

        self.debug = ContactDebug {
            active: input.active,
            down: input.down,
            striker_position: Vec2 {
                x: input.x,
                y: input.y,
            },
            striker_velocity: Vec2 {
                x: input.vx,
                y: input.vy,
            },
            striker_speed,
            striker_mass,
            striker_radius,
            tool: input.tool,
            impact: striker_speed * striker_mass,
            solver_iterations: (self.materials.substeps * self.materials.contact_passes) as i32,
            blood_loss: self.stats.blood_loss,
            blood_volume_fraction: self.blood_volume_fraction_of(0),
            blood_turgor_scale: self.blood_turgor_scale_of(0),
            ..ContactDebug::default()
        };
        self.begin_journal_step();

        self.timed("exposure", Self::update_exposure);
        self.timed("predict", |world| world.predict_step(dt, width, floor_y));
        self.timed("anchors", |world| {
            world.update_vessel_anchors();
            world.update_organ_anchors();
            world.update_wound_anchors();
        });
        self.timed("wounds", |world| world.update_wounds(dt));
        self.fresh_skin_cuts.clear();
        self.acting(Actor::Tool);
        self.timed("tool sweep", |world| world.move_tool(input, dt));
        self.acting(Actor::Tissue);
        self.timed("organs", |world| {
            world.update_organ_anchors();
            world.update_cavities(dt);
            world.update_organs(dt);
        });
        self.timed("wounds", Self::disturb_wounds_from_loaded_tissue);
        self.timed("outline pairs", Self::gather_outline_pairs);
        for (body, limb) in input.punches.into_iter().flatten() {
            self.throw_punch(body, limb);
        }
        for (body, held) in input.leans.into_iter().flatten() {
            self.hold_lean(body, held);
        }
        // Before any fighter's move changes what its arms are doing.
        self.note_passing_parts();
        // A rocked fighter takes its keys late (`rocked.rs`).
        self.run_rocks(dt);
        let moves: Vec<(usize, Move)> = input.moves.into_iter().flatten().collect();
        let moves = self.take_keys_late(moves);
        if !moves.is_empty() {
            self.command_all(&moves);
        }
        self.timed("punches", |world| world.drive_punches(dt));
        self.timed("leans", |world| world.drive_leans(dt));
        self.timed("legs", Self::lean_legs_in);
        self.timed("moves", |world| world.drive_movers(dt));
        self.acting(Actor::Tool);
        self.timed("punches land", |world| world.land_punches(dt));
        if !self.materials.fist_lands_solved {
            self.timed("strikes land", |world| world.land_strikes(dt, 1.0));
        }
        self.acting(Actor::Tissue);
        self.solve_motion(dt, width, floor_y);
        self.debug.punch_speed = self.punch_speed(&fists, dt);
        // Tissue tears from how far it is stretched once the step's push has
        // spread through it, not from the instant a tool's push lands on a
        // few points.
        self.timed("springs", Self::judge_springs);
        self.finish_tool_step(dt);
        self.finish_fist_contacts(dt);
        self.timed("tears open", Self::open_tears);

        self.timed("anchors", |world| {
            world.update_vessel_anchors();
            world.update_organ_anchors();
        });
        self.timed("tear propagation", Self::propagate_skin_tears);
        self.timed("skin flaps", Self::delaminate_skin_flaps_from_cut_edges);
        self.timed("fragment tips", Self::collide_bone_fragments);
        self.timed("triangle damage", Self::update_triangle_damage);
        self.timed("loose pieces", Self::hold_loose_pieces);
        self.timed("blood on skin", |world| world.run_blood_on_skin(dt));
        self.timed("bruise colour", |world| world.colour_bruises(dt));
        self.timed("fragment sleep", Self::update_fragment_sleep_states);
        self.timed("metrics", |world| {
            world.debug.active_fluids = world.active_fluid_count() as i32;
            world.debug.active_blood_stains = world.active_blood_stain_count() as i32;
            let (active_contusions, max_contusion) = world.contusion_metrics();
            world.debug.active_contusions = active_contusions as i32;
            world.debug.max_contusion = world.debug.max_contusion.max(max_contusion);
            world.debug.active_fragments = world
                .debug
                .active_fragments
                .max(world.free_fragment_count() as i32);
            world.debug.sleeping_fragments = world.sleeping_fragment_count() as i32;
        });
        self.end_journal_step();
    }

    pub fn triangle_alive(&self, triangle: &Triangle) -> bool {
        !triangle.failed
            && self.live_edge_count(triangle.edge_ab, triangle.edge_bc, triangle.edge_ca) >= 2
    }

    /// Which tissue points still belong to flesh. A point of the tissue
    /// sheets all of whose triangles have failed or torn is part of flesh
    /// torn away, which nothing draws, so tools, loose bone, and the body's
    /// own outline pass through it. A point no triangle ever used, such as
    /// the ends of a lone fiber, stays.
    pub fn flesh_points(&self) -> Vec<bool> {
        let mut flesh = Vec::new();
        self.mark_flesh(&mut flesh);
        flesh
    }

    fn mark_flesh(&self, flesh: &mut Vec<bool>) {
        let mut meshed = vec![false; self.points.len()];
        flesh.clear();
        flesh.resize(self.points.len(), false);
        for triangle in &self.triangles {
            let alive = self.triangle_alive(triangle);
            for index in [triangle.a, triangle.b, triangle.c] {
                meshed[index] = true;
                flesh[index] |= alive;
            }
        }
        for ((flesh, meshed), point) in flesh.iter_mut().zip(meshed).zip(&self.points) {
            // A cut's ghosts hold no flesh.
            *flesh = (*flesh || !meshed) && !point.is_ghost();
        }
    }

    fn refresh_flesh(&mut self) {
        let mut flesh = std::mem::take(&mut self.flesh);
        self.mark_flesh(&mut flesh);
        self.flesh = flesh;
    }

    /// Both ends of a spring belonged to flesh at the start of the step, so
    /// a tool meets it.
    fn spring_in_flesh(&self, spring: Spring) -> bool {
        is_flesh(&self.flesh, spring.a) && is_flesh(&self.flesh, spring.b)
    }

    pub fn has_live_spring(&self, a: usize, b: usize, layer: TissueLayer) -> bool {
        self.spring_alive(self.find_spring_index(a, b, layer))
    }

    fn find_spring_index(&self, a: usize, b: usize, layer: TissueLayer) -> usize {
        self.springs
            .iter()
            .position(|spring| {
                spring.layer == layer
                    && ((spring.a == a && spring.b == b) || (spring.a == b && spring.b == a))
            })
            .unwrap_or(MISSING_SPRING)
    }

    fn spring_alive(&self, index: usize) -> bool {
        index != MISSING_SPRING && index < self.springs.len() && !self.springs[index].broken
    }

    fn live_edge_count(&self, a: usize, b: usize, c: usize) -> usize {
        usize::from(self.spring_alive(a))
            + usize::from(self.spring_alive(b))
            + usize::from(self.spring_alive(c))
    }

    fn can_fracture_bone(&self, bone: BoneSegment) -> bool {
        self.can_fracture_bone_shape(bone) && self.fracture_budget_allows(bone)
    }

    fn can_fracture_bone_shape(&self, bone: BoneSegment) -> bool {
        let min_fragment_length = if bone.kind == BoneKind::Rib {
            self.materials.min_rib_fragment_length
        } else {
            self.materials.min_bone_fragment_length
        };
        !bone.pinned
            && !bone.splinter
            && bone.fracture_generation < self.materials.max_bone_fracture_depth
            && bone.rest_length >= min_fragment_length * 2.0
    }

    fn fracture_budget_allows(&self, bone: BoneSegment) -> bool {
        let budget = self.materials.max_active_bone_fragments;
        if budget == 0 {
            return false;
        }
        let added_fragments = if free_bone_fragment(bone) { 2 } else { 3 };
        self.free_fragment_count() + added_fragments <= budget
    }

    fn free_fragment_count(&self) -> usize {
        self.bones
            .iter()
            .filter(|bone| awake_free_bone_fragment(**bone))
            .count()
    }

    fn sleeping_fragment_count(&self) -> usize {
        self.bones
            .iter()
            .filter(|bone| free_bone_fragment(**bone) && bone.sleeping)
            .count()
    }

    fn active_fluid_count(&self) -> usize {
        self.fluids.iter().filter(|fluid| fluid.life > 0.0).count()
    }

    fn active_blood_stain_count(&self) -> usize {
        self.blood_stains
            .iter()
            .filter(|stain| stain.volume > 0.0)
            .count()
    }

    fn active_wound_count(&self) -> usize {
        self.wounds.iter().filter(|wound| wound.active).count()
    }

    fn contusion_metrics(&self) -> (usize, f64) {
        let mut active = 0;
        let mut max_contusion: f64 = 0.0;
        for point in &self.points {
            max_contusion = max_contusion.max(point.contusion);
            if point.contusion > 0.035 {
                active += 1;
            }
        }
        (active, max_contusion)
    }

    fn fragment_work_priority(&self, index: usize) -> f64 {
        let bone = self.bones[index];
        let endpoint_speed = fragment_endpoint_speed(bone, self.materials.fixed_dt);
        bone.load
            + endpoint_speed * bone.radius.max(1.0) * 0.18
            + bone.angular_velocity.abs() * bone.radius.max(1.0) * 18.0
            + bone.rest_length * if bone.splinter { 0.10 } else { 0.32 }
            + if bone.broken_start || bone.broken_end {
                180.0
            } else {
                0.0
            }
    }

    fn budgeted_fragment_indices(&mut self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .bones
            .iter()
            .enumerate()
            .filter_map(|(index, bone)| awake_free_bone_fragment(*bone).then_some(index))
            .collect();
        self.debug.active_fragments = self.debug.active_fragments.max(indices.len() as i32);

        let budget = self.materials.max_active_bone_fragments;
        if indices.len() <= budget {
            return indices;
        }
        if budget == 0 {
            self.debug.fragment_budget_skips += indices.len() as i32;
            return Vec::new();
        }

        indices.sort_by(|a, b| {
            self.fragment_work_priority(*b)
                .partial_cmp(&self.fragment_work_priority(*a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let skipped = indices.len() - budget;
        self.debug.fragment_budget_skips += skipped as i32;
        indices.truncate(budget);
        indices
    }

    fn consume_fragment_pair_check(&mut self) -> bool {
        if (self.debug.fragment_pair_checks as usize) >= self.materials.max_fragment_pair_checks {
            self.debug.fragment_pair_budget_skips += 1;
            false
        } else {
            self.debug.fragment_pair_checks += 1;
            true
        }
    }

    fn consume_fragment_bone_check(&mut self) -> bool {
        if (self.debug.fragment_bone_checks as usize) >= self.materials.max_fragment_bone_checks {
            self.debug.fragment_bone_budget_skips += 1;
            false
        } else {
            self.debug.fragment_bone_checks += 1;
            true
        }
    }

    fn consume_fragment_tissue_check(&mut self) -> bool {
        if (self.debug.fragment_tissue_checks as usize) >= self.materials.max_fragment_tissue_checks
        {
            self.debug.fragment_tissue_budget_skips += 1;
            false
        } else {
            self.debug.fragment_tissue_checks += 1;
            true
        }
    }

    fn fragment_tissue_cell_size(&self) -> f64 {
        (self
            .materials
            .fragment_contact_radius
            .max(self.materials.point_spacing * 1.6))
        .max(8.0)
    }

    fn fragment_pair_cell_size(&self) -> f64 {
        (self.materials.fragment_contact_radius * 2.6)
            .max(self.materials.point_spacing * 2.0)
            .max(16.0)
    }

    fn fragment_bone_cell_size(&self) -> f64 {
        (self.materials.fragment_contact_radius * 2.8)
            .max(self.materials.point_spacing * 2.0)
            .max(18.0)
    }

    fn wake_fragment(&mut self, bone: &mut BoneSegment) {
        if bone.sleeping {
            bone.sleeping = false;
            bone.sleep_frames = 0;
            self.debug.fragment_wake_events += 1;
        }
    }

    fn update_fragment_sleep_states(&mut self) {
        for bone in &mut self.bones {
            if !free_bone_fragment(*bone) {
                bone.sleeping = false;
                bone.sleep_frames = 0;
                continue;
            }

            if bone.load > self.materials.fragment_wake_load {
                if bone.sleeping {
                    bone.sleeping = false;
                    self.debug.fragment_wake_events += 1;
                }
                bone.sleep_frames = 0;
                continue;
            }

            let speed = fragment_endpoint_speed(*bone, self.materials.fixed_dt);
            let quiet = speed < self.materials.fragment_sleep_speed
                && bone.angular_velocity.abs() < self.materials.fragment_sleep_angular_speed
                && bone.load < self.materials.fragment_sleep_load;
            if quiet {
                bone.sleep_frames += 1;
                if !bone.sleeping && bone.sleep_frames >= self.materials.fragment_sleep_frames {
                    bone.sleeping = true;
                    bone.angular_velocity = 0.0;
                    bone.previous_a = bone.a;
                    bone.previous_b = bone.b;
                    self.debug.fragment_sleep_events += 1;
                }
            } else {
                if bone.sleeping {
                    bone.sleeping = false;
                    self.debug.fragment_wake_events += 1;
                }
                bone.sleep_frames = 0;
            }
        }
    }

    fn next_fluid_random(&mut self) -> f64 {
        self.fluid_seed = self
            .fluid_seed
            .wrapping_mul(1664525)
            .wrapping_add(1013904223);
        f64::from((self.fluid_seed >> 8) & 0x00ff_ffff) / f64::from(0x0100_0000u32)
    }

    /// Breaks a spring, keeping the open skin current so blood finds the
    /// opening on the same step.
    fn break_spring(&mut self, index: usize) {
        let spring = &mut self.springs[index];
        if spring.broken {
            return;
        }
        spring.broken = true;
        if spring.layer == TissueLayer::Skin {
            self.open_skin.push(index);
            self.outline_wrap_stale = true;
        }
        // A triangle it bounded may have come apart (`soft.rs`).
        self.soft_reuse.springs_broken += 1;
    }

    fn refresh_open_skin(&mut self) {
        self.open_skin.clear();
        for (index, (spring, wear)) in self.springs.iter().zip(&self.spring_wear).enumerate() {
            if spring.layer == TissueLayer::Skin && spring_opens_skin(spring, wear) {
                self.open_skin.push(index);
            }
        }
    }

    /// Unbroken skin covers `center`, so blood there cannot get out: there is
    /// skin over it and none of it nearby is broken.
    fn sealed_under_skin(&self, center: Vec2) -> bool {
        let reach = self.materials.point_spacing * OPEN_SKIN_REACH;
        let covered = self.points.iter().any(|point| {
            point.layer == TissueLayer::Skin && distance(point.position, center) <= reach
        });
        covered
            && !self.open_skin.iter().any(|&index| {
                let spring = self.springs[index];
                distance_to_segment(
                    center,
                    self.points[spring.a].position,
                    self.points[spring.b].position,
                ) <= reach
            })
    }

    /// Where blood from a cut artery at `position` comes out. An artery's
    /// pressure drives its blood along any way out, as up a stab's track or
    /// out of an open fracture, so under unbroken skin it comes out of the
    /// nearest opening within `ARTERY_OUTLET_REACH` point spacings; with none
    /// that near it stays where it is and bleeds into the flesh.
    fn artery_outlet(&self, position: Vec2) -> Vec2 {
        if !self.sealed_under_skin(position) {
            return position;
        }
        let reach = self.materials.point_spacing * ARTERY_OUTLET_REACH;
        self.open_skin
            .iter()
            .map(|&index| {
                let spring = self.springs[index];
                midpoint(
                    self.points[spring.a].position,
                    self.points[spring.b].position,
                )
            })
            .map(|opening| (distance(opening, position), opening))
            .filter(|&(gap, _)| gap <= reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(position, |(_, opening)| opening)
    }

    /// Whether something at `position` can be seen from outside the body: no
    /// unbroken skin covers it, so blood there gets out (see
    /// `sealed_under_skin`).
    pub fn open_to_air(&self, position: Vec2) -> bool {
        !self.sealed_under_skin(position)
    }

    /// Blood that cannot get out pools in the tissue around `center` and
    /// shows as a darker bruise in the skin over it.
    fn bleed_under_skin(&mut self, center: Vec2, count: i32, intensity: f64) {
        let reach = self.materials.point_spacing * INTERNAL_BLEED_REACH;
        let amount = (f64::from(count) * INTERNAL_BLEED_BRUISE * intensity.clamp(0.35, 1.35))
            .min(INTERNAL_BLEED_MAX_BRUISE);
        let mut bruised = false;
        let mut max_contusion: f64 = 0.0;
        for point in &mut self.points {
            if point.layer != TissueLayer::Skin || point.pinned {
                continue;
            }
            let d = distance(point.position, center);
            if d > reach {
                continue;
            }
            let before = point.contusion;
            point.contusion = (point.contusion + amount * (1.0 - d / reach)).min(1.35);
            bruised |= point.contusion > before + 0.002;
            max_contusion = max_contusion.max(point.contusion);
        }
        self.stats.internal_bleeding += count;
        self.note(
            EventKind::BledUnderSkin,
            Subject::Nothing,
            center,
            None,
            Measure::Count,
            f64::from(count),
            0.0,
        );
        if bruised {
            self.stats.contusion_events += 1;
            self.debug.contusion_events += 1;
            self.debug.max_contusion = self.debug.max_contusion.max(max_contusion);
        }
    }

    /// The first bleeding of a fresh tear, break, or rupture, up to what fresh
    /// injuries may bleed this step, in drops. Under unbroken skin it bruises
    /// the flesh there. Where the skin is open nothing extra comes out: the
    /// wound the injury opens bleeds at the rate of what was cut
    /// (`update_wounds`), so no more blood shows than the body loses.
    fn bleed_fresh_injury(&mut self, center: Vec2, count: i32, intensity: f64) {
        let count = count.min(self.materials.max_fresh_blood_per_step - self.fresh_blood_used);
        if count <= 0 {
            return;
        }
        self.fresh_blood_used += count;
        if self.sealed_under_skin(center) {
            self.bleed_under_skin(center, count, intensity);
        }
    }

    /// Blood at `center`: out of the body as drops, a drop's worth
    /// (`BLOOD_DROP_ML`) each, flying off along `direction` at about `speed`
    /// pixels a second from up to about `spread` pixels either way along the
    /// wound, where the skin over it is broken; under unbroken skin it goes
    /// into the tissue as a bruise.
    fn release_blood(
        &mut self,
        center: Vec2,
        direction: Vec2,
        count: i32,
        speed: f64,
        spread: f64,
        intensity: f64,
    ) {
        if self.materials.max_fluid_particles == 0 || count <= 0 {
            return;
        }
        if self.sealed_under_skin(center) {
            self.bleed_under_skin(center, count, intensity);
            return;
        }

        let dir = normalized(direction, Vec2 { x: 0.0, y: -1.0 });
        let tangent = Vec2 {
            x: -dir.y,
            y: dir.x,
        };
        // Blood wells out and spatters; only a cut artery spurts far, and even
        // that is far slower than the blow that opened it.
        let clamped_speed = speed.clamp(55.0, MAX_BLOOD_SPEED);
        let clamped_intensity = intensity.clamp(0.35, 1.35);
        let dt = self.materials.fixed_dt;

        for _ in 0..count {
            let sideways = (self.next_fluid_random() - 0.5) * 1.35;
            let launch = clamped_speed * (0.44 + self.next_fluid_random() * 0.74);
            let jitter = spread * (self.next_fluid_random() - 0.5) * 2.4;
            let velocity = add(scale(dir, launch), scale(tangent, sideways * launch));
            let position = add(center, scale(tangent, jitter));
            let max_life = self.materials.fluid_lifetime * (0.62 + self.next_fluid_random() * 0.76);
            let particle = FluidParticle {
                position,
                previous: Vec2 {
                    x: position.x - velocity.x * dt,
                    y: position.y - velocity.y * dt,
                },
                volume: BLOOD_DROP_ML,
                max_life,
                life: max_life,
                intensity: clamped_intensity,
                ..FluidParticle::default()
            };
            self.add_fluid(particle);
            self.stats.sprayed_blood_drops += 1;
        }
    }

    /// Adds a drop of blood just let out of the body, in place of the one
    /// after the last replaced when the budget is full.
    fn add_fluid(&mut self, particle: FluidParticle) {
        if self.fluids.len() < self.materials.max_fluid_particles {
            self.fluids.push(particle);
        } else if !self.fluids.is_empty() {
            let index = self.fluid_write_cursor % self.fluids.len();
            let replaced = self.fluids[index];
            if replaced.life > 0.0 {
                self.stats.blood_unshown_ml += replaced.volume;
            }
            self.fluids[index] = particle;
            self.fluid_write_cursor = (self.fluid_write_cursor + 1) % self.fluids.len();
            self.debug.fluid_budget_replacements += 1;
        }
        self.stats.blood_shed_ml += particle.volume;
        self.stats.emitted_fluid_particles += 1;
        self.debug.fluid_emitted += 1;
    }

    /// Blood on the floor dries where it lies; it does not go away.
    fn update_blood_stains(&mut self, dt: f64) {
        for stain in &mut self.blood_stains {
            if stain.volume > 0.0 {
                stain.age += dt;
            }
        }
    }

    fn open_wound(
        &mut self,
        center: Vec2,
        direction: Vec2,
        layer: TissueLayer,
        pressure: f64,
        radius: f64,
        depth: f64,
    ) -> bool {
        self.open_wound_of_kind(
            center,
            direction,
            layer,
            pressure,
            radius,
            depth,
            WoundKind::Tissue,
        )
    }

    /// A wound like [`World::open_wound`] that bleeds as `kind` does.
    #[allow(clippy::too_many_arguments)]
    fn open_wound_of_kind(
        &mut self,
        center: Vec2,
        direction: Vec2,
        layer: TissueLayer,
        pressure: f64,
        radius: f64,
        depth: f64,
        kind: WoundKind,
    ) -> bool {
        self.open_wound_with_anchor(
            center, direction, layer, pressure, radius, depth, None, true, kind,
        )
    }

    fn open_wound_with_anchor(
        &mut self,
        center: Vec2,
        direction: Vec2,
        layer: TissueLayer,
        pressure: f64,
        radius: f64,
        depth: f64,
        forced_anchor: Option<WoundAnchorCandidate>,
        merge_active_sources: bool,
        kind: WoundKind,
    ) -> bool {
        if self.materials.max_wound_sources == 0 || pressure <= 0.0 {
            return false;
        }

        let dir = normalized(direction, Vec2 { x: 0.0, y: -1.0 });
        let body = self.body_near(center);
        let clamped_pressure = (pressure * self.blood_pressure_scale(body)).clamp(0.12, 4.8);
        let clamped_depth = depth.clamp(0.12, 1.35);
        let clamped_radius = radius.clamp(1.3, 5.2);

        // New damage merges into a bleeding source nearby, and a clotted wound
        // at this spot reopens rather than a fresh source appearing beside it
        // while the old one is recycled elsewhere.
        let mut target_index = None;
        let mut reopening = false;
        if merge_active_sources {
            let mut best_distance = self.materials.wound_merge_radius;
            for (index, wound) in self.wounds.iter().enumerate() {
                if !wound.active && !wound_can_reopen(wound) {
                    continue;
                }
                let d = distance(wound.position, center);
                if d < best_distance {
                    best_distance = d;
                    target_index = Some(index);
                }
            }
            reopening = target_index.is_some_and(|index| wound_can_reopen(&self.wounds[index]));
        }
        // Only a stopped wound that can never reopen gives up its slot; a
        // clotted one stays so later trauma at its site can make it bleed
        // again, until the budget forces the weakest source out below.
        let target_index = target_index.or_else(|| {
            self.wounds
                .iter()
                .position(|wound| !wound.active && !wound_can_reopen(wound))
        });

        let index = if let Some(index) = target_index {
            index
        } else if self.wounds.len() < self.materials.max_wound_sources {
            self.wounds.push(WoundSource::default());
            self.wounds.len() - 1
        } else {
            self.debug.wound_budget_replacements += 1;
            self.wounds
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let av = a.pressure * (1.0 - a.clot);
                    let bv = b.pressure * (1.0 - b.clot);
                    av.partial_cmp(&bv).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(index, _)| index)
                .unwrap_or(0)
        };

        let was_active = self.wounds[index].active;
        // A reopened wound keeps its site like a merge, even if it had stopped.
        let keeps_site = was_active || reopening;
        let previous_position = self.wounds[index].position;
        let previous_layer = self.wounds[index].layer;
        let merged_position = if keeps_site {
            lerp(previous_position, center, 0.35)
        } else {
            center
        };
        let merged_layer = if layer == TissueLayer::Muscle
            || (keeps_site && previous_layer == TissueLayer::Muscle)
        {
            TissueLayer::Muscle
        } else {
            TissueLayer::Skin
        };
        let anchor = forced_anchor
            .unwrap_or_else(|| self.choose_wound_anchor(merged_position, merged_layer));
        let wound_reopen_clot_loss = self.materials.wound_reopen_clot_loss;

        let target = &mut self.wounds[index];
        target.position = merged_position;
        target.direction = normalized(
            add(
                scale(target.direction, if keeps_site { 0.45 } else { 0.0 }),
                dir,
            ),
            dir,
        );
        target.layer = merged_layer;
        // A wound merged into one with a cut artery still bleeds as an artery.
        target.kind = if keeps_site {
            target.kind.max(kind)
        } else {
            kind
        };
        target.pressure = (target.pressure * 0.72).max(clamped_pressure) + clamped_pressure * 0.34;
        target.pressure = target.pressure.min(6.0);
        target.clot = if reopening {
            (target.clot - wound_reopen_clot_loss).clamp(0.0, 0.36)
        } else if was_active {
            (target.clot - clamped_pressure * 0.045).max(0.0)
        } else {
            0.0
        };
        target.age = if keeps_site {
            target.age.min(0.45)
        } else {
            0.0
        };
        target.radius = if keeps_site {
            target.radius.max(clamped_radius)
        } else {
            clamped_radius
        };
        target.depth = if keeps_site {
            target.depth.max(clamped_depth)
        } else {
            clamped_depth
        };
        target.anchor_point = anchor.point;
        target.anchor_bone = anchor.bone;
        target.anchor_t = anchor.t;
        target.anchor_offset = anchor.offset;
        target.active = true;
        if reopening {
            self.stats.wound_reopens += 1;
            self.debug.wound_reopens += 1;
        } else if !was_active {
            self.stats.opened_wounds += 1;
        }
        if reopening || !was_active {
            self.note(
                if reopening {
                    EventKind::WoundReopened
                } else {
                    EventKind::WoundOpened
                },
                Subject::Wound(index),
                merged_position,
                None,
                Measure::Pressure,
                clamped_pressure,
                0.0,
            );
        }
        true
    }

    fn open_bone_marrow_wound(
        &mut self,
        bone_index: usize,
        t: f64,
        direction: Vec2,
        pressure: f64,
        radius: f64,
        depth: f64,
    ) {
        if bone_index >= self.bones.len() {
            return;
        }
        let t = t.clamp(0.0, 1.0);
        let position = bone_point(self.bones[bone_index], t);
        let anchor = WoundAnchorCandidate {
            point: MISSING_ANCHOR,
            bone: bone_index,
            t,
            offset: Vec2::default(),
            distance_sq: 0.0,
        };
        if self.open_wound_with_anchor(
            position,
            direction,
            TissueLayer::Muscle,
            pressure,
            radius,
            depth,
            Some(anchor),
            false,
            WoundKind::Marrow,
        ) {
            self.stats.fracture_marrow_sources += 1;
            self.debug.fracture_marrow_sources += 1;
        }
    }

    fn choose_wound_anchor(&self, center: Vec2, layer: TissueLayer) -> WoundAnchorCandidate {
        let mut best_point = self.nearest_wound_point_anchor(center, layer, true);
        if best_point.is_none() {
            best_point = self.nearest_wound_point_anchor(center, layer, false);
        }
        let best_bone = self.nearest_wound_bone_anchor(center);

        match (best_point, best_bone) {
            (Some(point), Some(bone)) => {
                let point_limit = self.materials.point_spacing * 1.9;
                if bone.distance_sq < point.distance_sq * 0.65
                    || point.distance_sq > point_limit * point_limit
                {
                    bone
                } else {
                    point
                }
            }
            (Some(point), None) => point,
            (None, Some(bone)) => bone,
            (None, None) => WoundAnchorCandidate {
                point: MISSING_ANCHOR,
                bone: MISSING_ANCHOR,
                t: 0.0,
                offset: Vec2::default(),
                distance_sq: f64::INFINITY,
            },
        }
    }

    fn nearest_wound_point_anchor(
        &self,
        center: Vec2,
        layer: TissueLayer,
        same_layer_only: bool,
    ) -> Option<WoundAnchorCandidate> {
        let mut best_index = MISSING_ANCHOR;
        let mut best_distance_sq = f64::INFINITY;
        for (index, point) in self.points.iter().enumerate() {
            if (same_layer_only && point.layer != layer) || point.is_ghost() {
                continue;
            }
            let d = distance_sq(point.position, center);
            if d < best_distance_sq {
                best_distance_sq = d;
                best_index = index;
            }
        }
        if best_index == MISSING_ANCHOR {
            None
        } else {
            Some(WoundAnchorCandidate {
                point: best_index,
                bone: MISSING_ANCHOR,
                t: 0.0,
                offset: subtract(center, self.points[best_index].position),
                distance_sq: best_distance_sq,
            })
        }
    }

    fn nearest_wound_bone_anchor(&self, center: Vec2) -> Option<WoundAnchorCandidate> {
        let mut best = None;
        let mut best_distance_sq = f64::INFINITY;
        for (index, bone) in self.bones.iter().enumerate() {
            let t = segment_t(center, bone.a, bone.b);
            let anchor = bone_point(*bone, t);
            let delta = subtract(center, anchor);
            let d = dot(delta, delta);
            if d >= best_distance_sq {
                continue;
            }
            let tangent = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
            let normal = Vec2 {
                x: -tangent.y,
                y: tangent.x,
            };
            best_distance_sq = d;
            best = Some(WoundAnchorCandidate {
                point: MISSING_ANCHOR,
                bone: index,
                t,
                offset: Vec2 {
                    x: dot(delta, tangent),
                    y: dot(delta, normal),
                },
                distance_sq: d,
            });
        }
        best
    }

    fn nearest_vessel_point_anchor(&self, position: Vec2) -> (usize, Vec2) {
        let mut best_index = MISSING_ANCHOR;
        let mut best_distance_sq = f64::INFINITY;
        for (index, point) in self.points.iter().enumerate() {
            if point.layer != TissueLayer::Muscle {
                continue;
            }
            let d = distance_sq(point.position, position);
            if d < best_distance_sq {
                best_distance_sq = d;
                best_index = index;
            }
        }
        if best_index == MISSING_ANCHOR {
            for (index, point) in self.points.iter().enumerate() {
                let d = distance_sq(point.position, position);
                if d < best_distance_sq {
                    best_distance_sq = d;
                    best_index = index;
                }
            }
        }
        if best_index == MISSING_ANCHOR {
            (MISSING_ANCHOR, Vec2::default())
        } else {
            (
                best_index,
                subtract(position, self.points[best_index].position),
            )
        }
    }

    fn update_vessel_anchors(&mut self) {
        for vessel in &mut self.vessels {
            if vessel.anchor_a != MISSING_ANCHOR && vessel.anchor_a < self.points.len() {
                vessel.a = add(self.points[vessel.anchor_a].position, vessel.offset_a);
            }
            if vessel.anchor_b != MISSING_ANCHOR && vessel.anchor_b < self.points.len() {
                vessel.b = add(self.points[vessel.anchor_b].position, vessel.offset_b);
            }
        }
    }

    fn update_organ_anchors(&mut self) {
        for organ in &mut self.organs {
            if organ.anchor_point != MISSING_ANCHOR && organ.anchor_point < self.points.len() {
                organ.center = add(
                    self.points[organ.anchor_point].position,
                    organ.anchor_offset,
                );
            }
        }
    }

    fn update_wound_anchors(&mut self) {
        for index in 0..self.wounds.len() {
            let point = self.wounds[index].anchor_point;
            let bone = self.wounds[index].anchor_bone;
            let t = self.wounds[index].anchor_t;
            let offset = self.wounds[index].anchor_offset;
            if point != MISSING_ANCHOR && point < self.points.len() {
                self.wounds[index].position = add(self.points[point].position, offset);
            } else if bone != MISSING_ANCHOR && bone < self.bones.len() {
                let segment = self.bones[bone];
                let anchor = bone_point(segment, t);
                let tangent = normalized(subtract(segment.b, segment.a), Vec2 { x: 1.0, y: 0.0 });
                let normal = Vec2 {
                    x: -tangent.y,
                    y: tangent.x,
                };
                self.wounds[index].position = add(
                    anchor,
                    add(scale(tangent, offset.x), scale(normal, offset.y)),
                );
            }
        }
    }

    fn disturb_wounds_from_loaded_tissue(&mut self) {
        let budget = self.materials.max_wound_reopens_per_step;
        let radius = self.materials.wound_reopen_radius.max(0.0);
        let threshold = self.materials.wound_reopen_load_threshold.max(EPSILON);
        if budget == 0 || radius <= EPSILON || self.wounds.is_empty() || self.points.is_empty() {
            return;
        }

        let radius_sq = radius * radius;
        if !self.wounds.iter().any(wound_can_reopen) {
            return;
        }
        // A scab also tears when the skin around it is stretched, as a blow
        // that bends the flesh does without loading it hard enough to tear.
        let mut strain = vec![0.0f64; self.points.len()];
        for (spring, wear) in self.springs.iter().zip(&self.spring_wear) {
            if spring.broken {
                continue;
            }
            strain[spring.a] = strain[spring.a].max(wear.stress);
            strain[spring.b] = strain[spring.b].max(wear.stress);
        }
        let mut events = Vec::new();
        for (wound_index, wound) in self.wounds.iter().enumerate() {
            if events.len() >= budget {
                break;
            }
            if !wound_can_reopen(wound) {
                continue;
            }

            let mut best_load = 0.0;
            let mut best_direction = wound.direction;
            for (point_index, point) in self.points.iter().enumerate() {
                let d2 = distance_sq(point.position, wound.position);
                if d2 > radius_sq {
                    continue;
                }
                let layer_scale = if point.layer == wound.layer {
                    1.0
                } else if wound.layer == TissueLayer::Muscle {
                    0.74
                } else {
                    0.58
                };
                let falloff = 1.0 - (d2.sqrt() / radius).clamp(0.0, 1.0) * 0.45;
                let local_speed =
                    distance(point.position, point.previous) / self.materials.fixed_dt.max(EPSILON);
                let motion_load = local_speed * point.mass * 0.11;
                let contusion_load =
                    point.contusion * self.materials.contusion_load_threshold * 0.30;
                let strain_load = strain[point_index] * self.materials.wound_reopen_strain_load;
                let knock_load =
                    self.blunt_knock.get(point_index).copied().unwrap_or(0.0) * BLOW_REOPEN_SHARE;
                let local_load =
                    (point.load + motion_load + contusion_load + strain_load + knock_load)
                        * layer_scale
                        * falloff;
                if local_load > best_load {
                    best_load = local_load;
                    best_direction =
                        normalized(subtract(wound.position, point.position), wound.direction);
                }
            }

            if best_load <= threshold {
                continue;
            }
            let severity = ((best_load - threshold) / threshold).clamp(0.0, 1.6);
            events.push((wound_index, severity, best_direction));
        }

        for (wound_index, severity, direction) in events {
            let body = self.wound_body(&self.wounds[wound_index]);
            let wound = &mut self.wounds[wound_index];
            let reopened_pressure =
                0.18 + self.materials.wound_reopen_pressure_scale * (1.0 + severity);
            wound.pressure = wound.pressure.max(reopened_pressure).min(6.0);
            wound.clot =
                (wound.clot - self.materials.wound_reopen_clot_loss * (0.8 + severity)).max(0.0);
            wound.clot = wound.clot.min(0.36);
            // The blood gathered in it comes out as it opens again, so its
            // next drop shows sooner: lost blood, as every drop shown stands
            // for (`update_wounds`). Shown before the body had lost it, a
            // reopened wound's drop let out more blood than was lost.
            let gathered = (0.16 + severity * 0.22 - wound.accumulator).max(0.0);
            wound.accumulator += gathered;
            wound.direction = normalized(
                add(scale(wound.direction, 0.58), scale(direction, 0.42)),
                direction,
            );
            wound.age = wound.age.min(0.40);
            wound.active = true;
            let at = wound.position;
            self.stats.wound_reopens += 1;
            self.debug.wound_reopens += 1;
            Journal::note(
                &mut self.journal,
                EventKind::WoundReopened,
                Subject::Wound(wound_index),
                at,
                None,
                Measure::Load,
                threshold * (1.0 + severity),
                threshold,
            );
            self.debug.max_wound_pressure = self.debug.max_wound_pressure.max(wound.pressure);
            self.debug.max_wound_clot = self.debug.max_wound_clot.max(wound.clot);
            self.drain_blood_ml(body, gathered * BLOOD_DROP_ML);
        }

        if self.debug.wound_reopens > 0 {
            self.debug.active_wounds = self.active_wound_count() as i32;
        }
    }

    /// Starts a step: loads and swelling fade, and every point and bone
    /// moves on to where its velocity alone would carry it this step, which is
    /// where the tool meets it; the solver then moves it there for real, under
    /// gravity and the tissue's pull (`soft.rs`).
    fn predict_step(&mut self, dt: f64, width: f64, floor_y: f64) {
        for point in &mut self.points {
            point.load *= 0.84;
            point.exposure *= 0.92;
            point.contusion = (point.contusion - dt * self.materials.contusion_decay).max(0.0);
            if point.pinned {
                point.position = point.home;
                point.previous = point.position;
                continue;
            }
            let travel = subtract(point.position, point.previous);
            point.previous = point.position;
            point.position = add(point.position, travel);
        }

        for index in 0..self.bones.len() {
            let mut bone = self.bones[index];
            bone.load *= 0.88;
            bone.break_load *= 0.88;
            if bone.pinned {
                bone.a = bone.home_a;
                bone.b = bone.home_b;
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[index] = bone;
                continue;
            }
            if bone.sleeping && free_bone_fragment(bone) {
                bone.load *= 0.50;
                bone.break_load *= 0.50;
                bone.angular_velocity = 0.0;
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[index] = bone;
                continue;
            }
            let (travel_a, travel_b) = (
                subtract(bone.a, bone.previous_a),
                subtract(bone.b, bone.previous_b),
            );
            bone.previous_a = bone.a;
            bone.previous_b = bone.b;
            bone.a = add(bone.a, travel_a);
            bone.b = add(bone.b, travel_b);
            self.bones[index] = bone;
        }

        self.update_blood_stains(dt);
        let mm = self.mm_per_px();
        let fall = self.gravity_px() * self.materials.fluid_gravity_scale * dt * dt;
        let mut landings = Vec::new();
        for fluid in &mut self.fluids {
            if fluid.life <= 0.0 {
                continue;
            }
            fluid.life = (fluid.life - dt).max(0.0);
            if fluid.on_skin.is_some() {
                // The skin carries it, and it dries there (see `blood.rs`).
                continue;
            }
            if fluid.life <= 0.0 {
                self.stats.blood_unshown_ml += fluid.volume;
                fluid.volume = 0.0;
                continue;
            }
            let radius = blood::falling_drop_radius_mm(fluid.volume) / mm;
            let vx = (fluid.position.x - fluid.previous.x) * self.materials.fluid_damping;
            let vy = (fluid.position.y - fluid.previous.y) * self.materials.fluid_damping;
            fluid.previous = fluid.position;
            fluid.position.x += vx;
            fluid.position.y += vy + fall;
            if fluid.position.x < radius {
                fluid.position.x = radius;
                fluid.previous.x = fluid.position.x + vx * self.materials.fluid_wall_bounce;
            } else if fluid.position.x > width - radius {
                fluid.position.x = width - radius;
                fluid.previous.x = fluid.position.x + vx * self.materials.fluid_wall_bounce;
            }
            if fluid.position.y > floor_y - radius {
                // Blood that lands spreads where it falls into the pool there;
                // it neither bounces nor slides.
                landings.push((fluid.position.x, fluid.volume, hypot(vx, vy) / dt));
                fluid.life = 0.0;
                fluid.volume = 0.0;
            }
        }
        for (x, volume, speed) in landings {
            self.land_blood(x, floor_y, volume, speed);
        }
    }

    /// The share of its blood body `body` has left.
    pub fn blood_volume_fraction_of(&self, body: usize) -> f64 {
        let capacity = self.materials.blood_volume_capacity.max(EPSILON);
        let blood = self
            .bodies
            .get(body)
            .map_or(0.0, |state| state.blood_volume);
        (blood / capacity).clamp(0.0, 1.0)
    }

    fn blood_pressure_scale(&self, body: usize) -> f64 {
        let min_scale = self.materials.blood_pressure_min_scale.clamp(0.05, 1.0);
        min_scale + (1.0 - min_scale) * self.blood_volume_fraction_of(body)
    }

    /// How firm body `body`'s flesh is for the blood it has left.
    pub fn blood_turgor_scale_of(&self, body: usize) -> f64 {
        let min_scale = self.materials.blood_turgor_min_scale.clamp(0.10, 1.0);
        min_scale + (1.0 - min_scale) * self.blood_volume_fraction_of(body)
    }

    /// How firm each body's flesh is for the blood it has left, in order.
    pub(super) fn turgor_by_body(&self) -> Vec<f64> {
        (0..self.bodies.len())
            .map(|body| self.blood_turgor_scale_of(body))
            .collect()
    }

    /// Takes `ml` of blood out of body `body`.
    fn drain_blood_ml(&mut self, body: usize, ml: f64) {
        if ml <= 0.0 || self.materials.blood_volume_capacity <= 0.0 {
            return;
        }
        let Some(state) = self.bodies.get_mut(body) else {
            return;
        };
        let loss = ml / BODY_BLOOD_ML * self.materials.blood_volume_capacity;
        let drained = loss.min(state.blood_volume.max(0.0));
        state.blood_volume = (state.blood_volume - drained).max(0.0);
        self.stats.blood_loss += drained;
        self.debug.blood_loss = self.stats.blood_loss;
        self.debug.blood_volume_fraction = self.blood_volume_fraction_of(0);
        self.debug.blood_turgor_scale = self.blood_turgor_scale_of(0);
    }

    /// The body a wound bleeds from: the one its flesh or bone belongs to.
    fn wound_body(&self, wound: &WoundSource) -> usize {
        if wound.anchor_point < self.points.len() {
            self.point_body(wound.anchor_point)
        } else if wound.anchor_bone < self.bones.len() {
            self.bone_body(wound.anchor_bone)
        } else {
            0
        }
    }

    fn update_wounds(&mut self, dt: f64) {
        let mut emissions = Vec::new();
        let mut drained_ml = vec![0.0; self.bodies.len()];
        let wound_bodies: Vec<usize> = self
            .wounds
            .iter()
            .map(|wound| self.wound_body(wound))
            .collect();
        let pressures: Vec<f64> = (0..self.bodies.len())
            .map(|body| self.blood_pressure_scale(body))
            .collect();
        self.debug.blood_loss = self.stats.blood_loss;
        self.debug.blood_volume_fraction = self.blood_volume_fraction_of(0);
        self.debug.blood_turgor_scale = self.blood_turgor_scale_of(0);
        for (wound, &body) in self.wounds.iter_mut().zip(&wound_bodies) {
            if !wound.active {
                continue;
            }
            let systemic_pressure = pressures.get(body).copied().unwrap_or(1.0);
            wound.age += dt;
            let layer_scale: f64 = if wound.layer == TissueLayer::Muscle {
                1.35
            } else {
                0.78
            };
            let open_factor = (1.0 - wound.clot).max(0.0);
            self.debug.max_wound_pressure = self.debug.max_wound_pressure.max(wound.pressure);
            self.debug.max_wound_clot = self.debug.max_wound_clot.max(wound.clot);
            // How much it bleeds this step, from what was cut, as the vessel
            // closes and clots and as the body runs short of blood.
            let flow_ml_per_min = wound.kind.flow_ml_per_min(wound.pressure)
                * self.materials.wound_leak_rate
                * systemic_pressure
                * open_factor
                * layer_scale.min(1.0);
            let shed_ml = flow_ml_per_min * dt / 60.0;
            if let Some(drained) = drained_ml.get_mut(body) {
                *drained += shed_ml;
            }
            // Each drop shown stands for blood the wound has lost.
            wound.accumulator += shed_ml / BLOOD_DROP_ML;
            let effective_pressure = wound.pressure * systemic_pressure;
            let count = (wound.accumulator.floor() as i32).min(4);
            if count > 0 {
                wound.accumulator -= f64::from(count);
                // Only a cut artery sprays; flesh and marrow well out.
                let spray = if wound.kind == WoundKind::Artery {
                    ((effective_pressure - self.materials.wound_spray_pressure) / 2.4)
                        .clamp(0.0, 1.0)
                        * (1.0 - wound.age / 0.9).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let leak_direction = normalized(
                    Vec2 {
                        x: wound.direction.x * (0.25 + spray * 0.85),
                        y: wound.direction.y * (0.25 + spray * 0.85) + 0.85 - spray * 0.30,
                    },
                    Vec2 { x: 0.0, y: 1.0 },
                );
                emissions.push((
                    wound.position,
                    leak_direction,
                    count,
                    45.0 + effective_pressure * (38.0 + spray * 92.0),
                    wound.radius * (0.64 + wound.depth * 0.18),
                    0.58 + wound.depth * 0.42 + spray * 0.18,
                    spray,
                    wound.kind,
                ));
            }
            wound.pressure = (wound.pressure
                - dt * self.materials.wound_pressure_decay * (0.36 + wound.clot))
                .max(0.0);
            let clot_layer_scale = if wound.layer == TissueLayer::Skin {
                1.16
            } else {
                0.72
            };
            wound.clot = (wound.clot
                + dt * self.materials.wound_clot_rate
                    * clot_layer_scale
                    * (0.82 + 0.32 / wound.pressure.max(0.35)))
            .min(1.0);
            if wound.pressure < 0.055 || wound.clot > 0.985 {
                wound.active = false;
                wound.accumulator = 0.0;
            } else {
                self.debug.active_wounds += 1;
            }
        }

        // The blood is lost whatever is shown; at most a few drops a step show
        // it.
        for (body, ml) in drained_ml.into_iter().enumerate() {
            self.drain_blood_ml(body, ml);
        }
        let mut leak_left = self.materials.max_wound_leak_per_step;
        for (position, direction, count, speed, radius, intensity, spray, kind) in emissions {
            let count = count.min(leak_left);
            if count <= 0 {
                break;
            }
            leak_left -= count;
            let position = if kind == WoundKind::Artery {
                self.artery_outlet(position)
            } else {
                position
            };
            let before = self.stats.emitted_fluid_particles;
            // A fresh wound under pressure spurts; otherwise blood wells out
            // onto the skin and runs down it.
            if spray > blood::WELLING_SPRAY {
                self.release_blood(position, direction, count, speed, radius, intensity);
            } else {
                self.well_blood(position, direction, count, speed, radius, intensity);
            }
            let emitted = self.stats.emitted_fluid_particles - before;
            self.stats.wound_fluid_particles += emitted;
            self.debug.wound_leaks += emitted;
        }
    }

    fn update_cavities(&mut self, dt: f64) {
        if self.cavities.is_empty() {
            return;
        }

        let mut rupture_events = Vec::new();
        for index in 0..self.cavities.len() {
            let area_indices = self.cavities[index].area_indices.clone();
            let metrics = self.cavity_metrics(&area_indices);
            if metrics.samples == 0 {
                continue;
            }

            let rest_area = self.cavities[index].rest_area.max(EPSILON);
            let area_fraction = (metrics.current_area / rest_area).clamp(0.0, 1.35);
            let min_fraction = self.materials.cavity_min_area_fraction.clamp(0.35, 0.96);
            let collapse =
                ((1.0 - area_fraction) / (1.0 - min_fraction).max(EPSILON)).clamp(0.0, 1.0);
            let load_drive_cap = if self.debug.tool == ToolMode::Heavy {
                2.4
            } else {
                self.materials
                    .cavity_non_heavy_pressure_load_cap
                    .clamp(0.4, 2.4)
            };
            let load_drive = ((metrics.peak_load - self.materials.cavity_load_threshold)
                / self.materials.cavity_load_threshold.max(1.0))
            .clamp(0.0, load_drive_cap)
                * self.materials.cavity_pressure_load_scale.max(0.0);
            let target_pressure = (collapse * self.materials.cavity_pressure_stiffness.max(0.0)
                + load_drive)
                .clamp(0.0, 3.0);
            let decay = (1.0 - dt * self.materials.cavity_pressure_decay.max(0.0)).clamp(0.0, 1.0);
            let pressure = (self.cavities[index].pressure * decay)
                .max(target_pressure)
                .clamp(0.0, 3.0);
            let stored_collapse = (self.cavities[index].collapse * decay)
                .max(collapse)
                .clamp(0.0, 1.0);

            self.cavities[index].pressure = pressure;
            self.cavities[index].collapse = stored_collapse;
            self.cavities[index].centroid = metrics.centroid;
            self.debug.max_cavity_pressure = self.debug.max_cavity_pressure.max(pressure);
            self.debug.max_cavity_collapse = self.debug.max_cavity_collapse.max(stored_collapse);

            if pressure > 0.02 {
                self.apply_cavity_pressure_to_points(
                    &area_indices,
                    metrics.centroid,
                    pressure,
                    stored_collapse,
                    metrics.average_load,
                );
            }

            if pressure >= self.materials.cavity_contusion_pressure {
                self.stats.cavity_pressure_events += 1;
                self.debug.cavity_pressure_events += 1;
            }

            let heavy_impact_drive = self.debug.tool == ToolMode::Heavy
                && self.debug.impact
                    >= self.materials.cavity_load_threshold
                        * self.materials.cavity_rupture_load_scale.max(1.0)
                        * 2.0;
            let rupture_load_scale = if self.debug.tool == ToolMode::Heavy {
                self.materials.cavity_rupture_load_scale.max(0.0)
            } else {
                self.materials.cavity_rupture_load_scale.max(0.0)
                    * self.materials.cavity_non_heavy_rupture_load_scale.max(1.0)
            };
            if !self.cavities[index].ruptured
                && pressure >= self.materials.cavity_rupture_pressure
                && stored_collapse >= self.materials.cavity_rupture_min_collapse
                && (metrics.peak_load >= self.materials.cavity_load_threshold * rupture_load_scale
                    || heavy_impact_drive)
                && rupture_events.len() < self.materials.max_cavity_ruptures_per_step
            {
                self.cavities[index].ruptured = true;
                let (site, normal) = self.cavity_rupture_site(&area_indices, metrics.centroid);
                rupture_events.push((site, normal, pressure, stored_collapse));
            }
        }

        for (position, normal, pressure, collapse) in rupture_events {
            self.bleed_fresh_injury(
                position,
                2 + (pressure * 3.0).clamp(0.0, 6.0) as i32,
                0.82 + pressure.min(1.4) * 0.12,
            );
            self.open_wound(
                position,
                normal,
                TissueLayer::Muscle,
                pressure * (0.82 + collapse * 0.28),
                2.05 + collapse * 0.45,
                0.96 + collapse * 0.22,
            );
            self.stats.cavity_ruptures += 1;
            self.debug.cavity_ruptures += 1;
            self.note(
                EventKind::CavityRuptured,
                Subject::Nothing,
                position,
                Some(Actor::Pressure),
                Measure::Pressure,
                pressure,
                self.materials.cavity_rupture_pressure,
            );
        }
    }

    fn cavity_metrics(&self, area_indices: &[usize]) -> CavityMetrics {
        let mut metrics = CavityMetrics::default();
        let mut weighted_centroid = Vec2::default();
        let mut centroid_weight = 0.0;
        let mut load_sum = 0.0;
        for &area_index in area_indices {
            if area_index >= self.areas.len() {
                continue;
            }
            let area = self.areas[area_index];
            if area.layer != TissueLayer::Muscle
                || area.a >= self.points.len()
                || area.b >= self.points.len()
                || area.c >= self.points.len()
            {
                continue;
            }
            let a = self.points[area.a];
            let b = self.points[area.b];
            let c = self.points[area.c];
            let current_area = signed_area(a.position, b.position, c.position).abs();
            let weight = area.rest_area.abs().max(current_area).max(1.0);
            let centroid = Vec2 {
                x: (a.position.x + b.position.x + c.position.x) / 3.0,
                y: (a.position.y + b.position.y + c.position.y) / 3.0,
            };
            metrics.current_area += current_area;
            weighted_centroid.x += centroid.x * weight;
            weighted_centroid.y += centroid.y * weight;
            centroid_weight += weight;
            let area_load = a.load.max(b.load).max(c.load);
            load_sum += area_load;
            metrics.peak_load = metrics.peak_load.max(area_load);
            metrics.samples += 1;
        }
        if metrics.samples > 0 {
            metrics.centroid = scale(weighted_centroid, 1.0 / centroid_weight.max(EPSILON));
            metrics.average_load = load_sum / metrics.samples as f64;
        }
        metrics
    }

    fn apply_cavity_pressure_to_points(
        &mut self,
        area_indices: &[usize],
        centroid: Vec2,
        pressure: f64,
        collapse: f64,
        _average_load: f64,
    ) {
        let mut point_indices = HashSet::new();
        for &area_index in area_indices {
            if let Some(area) = self.areas.get(area_index) {
                point_indices.insert(area.a);
                point_indices.insert(area.b);
                point_indices.insert(area.c);
            }
        }

        let push = pressure
            * self.materials.cavity_tissue_push.max(0.0)
            * (0.35 + collapse.clamp(0.0, 1.0) * 0.65);
        let pressure_ratio = pressure / self.materials.cavity_contusion_pressure.max(0.1);
        let cavity_load =
            self.materials.cavity_load_threshold * pressure_ratio.clamp(0.0, 2.2) * 0.38;
        for point_index in point_indices {
            if point_index >= self.points.len() || self.points[point_index].pinned {
                continue;
            }
            let fallback = subtract(self.points[point_index].home, centroid);
            let direction = normalized(
                subtract(self.points[point_index].position, centroid),
                fallback,
            );
            self.points[point_index].position.x += direction.x * push;
            self.points[point_index].position.y += direction.y * push;
            self.points[point_index].load = self.points[point_index].load.max(cavity_load);
            if pressure >= self.materials.cavity_contusion_pressure {
                let contusion_load =
                    self.materials.contusion_load_threshold * pressure_ratio.clamp(0.0, 2.2) * 0.74;
                if apply_point_contusion(
                    &mut self.points[point_index],
                    self.materials,
                    contusion_load,
                    0.58,
                ) {
                    self.stats.contusion_events += 1;
                    self.debug.contusion_events += 1;
                    self.note(
                        EventKind::Bruised,
                        Subject::Point(point_index),
                        self.points[point_index].position,
                        Some(Actor::Pressure),
                        Measure::Load,
                        contusion_load,
                        self.materials.contusion_load_threshold,
                    );
                    self.debug.max_contusion = self
                        .debug
                        .max_contusion
                        .max(self.points[point_index].contusion);
                }
            }
        }
    }

    fn cavity_rupture_site(&self, area_indices: &[usize], fallback_centroid: Vec2) -> (Vec2, Vec2) {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_site = fallback_centroid;
        let mut best_normal = Vec2 { x: 0.0, y: -1.0 };
        for &area_index in area_indices {
            if area_index >= self.areas.len() {
                continue;
            }
            let area = self.areas[area_index];
            if area.layer != TissueLayer::Muscle
                || area.a >= self.points.len()
                || area.b >= self.points.len()
                || area.c >= self.points.len()
            {
                continue;
            }
            let a = self.points[area.a];
            let b = self.points[area.b];
            let c = self.points[area.c];
            let load = (a.load + b.load + c.load) / 3.0;
            let contusion = (a.contusion + b.contusion + c.contusion) / 3.0;
            let compression = (1.0
                - signed_area(a.position, b.position, c.position).abs()
                    / area.rest_area.abs().max(EPSILON))
            .max(0.0);
            let score =
                load + contusion * self.materials.cavity_load_threshold + compression * 220.0;
            if score <= best_score {
                continue;
            }
            let site = Vec2 {
                x: (a.position.x + b.position.x + c.position.x) / 3.0,
                y: (a.position.y + b.position.y + c.position.y) / 3.0,
            };
            let ab = subtract(b.position, a.position);
            let ac = subtract(c.position, a.position);
            let normal = normalized(
                Vec2 {
                    x: -(ab.y + ac.y * 0.45),
                    y: ab.x + ac.x * 0.45 - 0.35,
                },
                normalized(subtract(site, fallback_centroid), Vec2 { x: 0.0, y: -1.0 }),
            );
            best_score = score;
            best_site = site;
            best_normal = normal;
        }
        (best_site, best_normal)
    }

    fn update_organs(&mut self, dt: f64) {
        if self.organs.is_empty() {
            return;
        }

        let mut rupture_events = Vec::new();
        for index in 0..self.organs.len() {
            let organ = self.organs[index];
            let pressure = self.organ_cavity_pressure(organ);
            let cavity_collapse = self.organ_cavity_collapse(organ);
            let local_load = self.organ_local_point_load(organ);
            let fragment_load = self.organ_fragment_load(organ);

            let pressure_damage = ((pressure - self.materials.organ_pressure_damage_threshold)
                / self.materials.organ_pressure_damage_threshold.max(EPSILON))
            .clamp(0.0, 2.4);
            let load_damage = ((local_load.max(fragment_load)
                - self.materials.organ_load_damage_threshold)
                / self.materials.organ_load_damage_threshold.max(EPSILON))
            .clamp(0.0, 2.8);
            let fragment_damage = ((fragment_load
                - self.materials.organ_fragment_damage_threshold)
                / self.materials.organ_fragment_damage_threshold.max(EPSILON))
            .clamp(0.0, 2.5);
            let kind_scale = match organ.kind {
                OrganKind::LeftLung | OrganKind::RightLung => 1.10,
                OrganKind::Liver => 1.0,
                OrganKind::Spleen => 1.24,
            };
            let delta = (pressure_damage * 0.46 + load_damage * 0.42 + fragment_damage * 0.72)
                * self.materials.organ_damage_rate.max(0.0)
                * (dt * 60.0).clamp(0.25, 2.0)
                * kind_scale;
            if delta > 0.0005 {
                self.organs[index].damage = (self.organs[index].damage + delta).min(1.8);
                self.organs[index].pressure_damage =
                    self.organs[index].pressure_damage.max(pressure_damage);
                self.organs[index].load_damage = self.organs[index]
                    .load_damage
                    .max(load_damage.max(fragment_damage));
                self.stats.organ_damage_events += 1;
                self.debug.organ_damage_events += 1;
                self.note(
                    EventKind::OrganHurt,
                    Subject::Organ(index),
                    organ.center,
                    Some(if pressure_damage >= load_damage.max(fragment_damage) {
                        Actor::Pressure
                    } else {
                        Actor::Tissue
                    }),
                    Measure::Damage,
                    self.organs[index].damage,
                    self.materials.organ_rupture_damage,
                );
            }
            self.debug.max_organ_damage =
                self.debug.max_organ_damage.max(self.organs[index].damage);

            let heavy_cavity_drive = self.debug.tool == ToolMode::Heavy
                && pressure >= self.materials.organ_pressure_damage_threshold * 1.15
                && cavity_collapse >= self.materials.cavity_rupture_min_collapse;
            let cavity_rupture_drive = self.debug.tool == ToolMode::Heavy
                && self.stats.cavity_ruptures > 0
                && pressure >= self.materials.organ_pressure_damage_threshold * 0.75;
            let fragment_drive = fragment_damage >= 1.0
                && pressure >= self.materials.organ_pressure_damage_threshold
                && cavity_collapse >= self.materials.cavity_rupture_min_collapse;
            if !self.organs[index].ruptured
                && self.organs[index].damage >= self.materials.organ_rupture_damage
                && (heavy_cavity_drive || cavity_rupture_drive || fragment_drive)
                && rupture_events.len() < self.materials.max_organ_ruptures_per_step
                && self.stats.organ_ruptures as usize + rupture_events.len()
                    < self.materials.max_total_organ_ruptures
            {
                self.organs[index].ruptured = true;
                let direction = normalized(
                    subtract(self.organs[index].center, self.nearest_body_center()),
                    Vec2 { x: 0.0, y: -1.0 },
                );
                rupture_events.push((
                    self.organs[index].center,
                    direction,
                    self.organs[index].damage,
                    pressure,
                ));
            }
        }

        for (position, direction, damage, pressure) in rupture_events {
            self.open_organ_rupture(position, direction, damage, pressure);
        }
    }

    fn open_organ_rupture(&mut self, position: Vec2, direction: Vec2, damage: f64, pressure: f64) {
        let bleed_pressure = self.materials.organ_bleed_pressure
            * (0.82 + pressure.max(0.0) * 0.28 + damage.min(1.5) * 0.22);
        self.bleed_fresh_injury(
            position,
            3 + (damage * 3.0).clamp(0.0, 5.0) as i32,
            0.92 + damage.min(1.5) * 0.16,
        );
        self.open_wound(
            position,
            direction,
            TissueLayer::Muscle,
            bleed_pressure,
            2.1 + damage.min(1.5) * 0.36,
            1.05,
        );
        self.stats.organ_ruptures += 1;
        self.debug.organ_ruptures += 1;
        self.note(
            EventKind::OrganRuptured,
            Subject::Nothing,
            position,
            None,
            Measure::Damage,
            damage,
            self.materials.organ_rupture_damage,
        );
    }

    fn organ_cavity_pressure(&self, organ: OrganRegion) -> f64 {
        self.cavities
            .iter()
            .map(|cavity| {
                let dx = (organ.center.x - cavity.centroid.x) / (organ.radius.x * 3.2).max(1.0);
                let dy = (organ.center.y - cavity.centroid.y) / (organ.radius.y * 3.4).max(1.0);
                let influence = (1.0 - (dx * dx + dy * dy).sqrt() * 0.34).clamp(0.0, 1.0);
                cavity.pressure * influence * (0.74 + cavity.collapse * 0.36)
            })
            .fold(0.0, f64::max)
    }

    fn organ_cavity_collapse(&self, organ: OrganRegion) -> f64 {
        self.cavities
            .iter()
            .map(|cavity| {
                let dx = (organ.center.x - cavity.centroid.x) / (organ.radius.x * 3.2).max(1.0);
                let dy = (organ.center.y - cavity.centroid.y) / (organ.radius.y * 3.4).max(1.0);
                let influence = (1.0 - (dx * dx + dy * dy).sqrt() * 0.34).clamp(0.0, 1.0);
                cavity.collapse * influence
            })
            .fold(0.0, f64::max)
    }

    fn organ_local_point_load(&self, organ: OrganRegion) -> f64 {
        self.points
            .iter()
            .filter(|point| point.layer == TissueLayer::Muscle)
            .filter(|point| point_in_organ(point.position, organ))
            .map(|point| point.load)
            .fold(0.0, f64::max)
    }

    fn organ_fragment_load(&self, organ: OrganRegion) -> f64 {
        self.bones
            .iter()
            .filter(|bone| bone.fractured || bone.splinter)
            .filter_map(|bone| {
                let t = segment_t(organ.center, bone.a, bone.b);
                let closest = bone_point(*bone, t);
                if point_in_organ(closest, organ) {
                    let speed = (distance(bone.a, bone.previous_a)
                        + distance(bone.b, bone.previous_b))
                        * 0.5;
                    Some(bone.load.max(speed * bone.radius * 14.0))
                } else {
                    None
                }
            })
            .fold(0.0, f64::max)
    }

    fn puncture_organs_from_rib_tip(
        &mut self,
        bone: BoneSegment,
        tip: Vec2,
        previous_tip: Vec2,
        tip_normal: Vec2,
        impulse: f64,
        radius: f64,
    ) {
        let budget = self.materials.max_rib_organ_punctures_per_step;
        let threshold = self.materials.rib_organ_puncture_impulse.max(EPSILON);
        let severe_body_drive = self.debug.tool == ToolMode::Heavy
            || self.debug.impact >= threshold * 3.0
            || impulse >= threshold * 2.8;
        if budget == 0
            || bone.kind != BoneKind::Rib
            || (!bone.fractured && !bone.splinter)
            || (self.debug.rib_organ_punctures as usize) >= budget
            || impulse < threshold * 0.45
            || !severe_body_drive
            || self.organs.is_empty()
        {
            return;
        }

        let travel = distance(tip, previous_tip);
        let travel_dir = normalized(subtract(tip, previous_tip), tip_normal);
        let reach = self
            .materials
            .rib_organ_puncture_radius
            .max(radius * if bone.splinter { 1.9 } else { 1.45 });
        let mut rupture_events = Vec::new();

        for index in 0..self.organs.len() {
            if (self.debug.rib_organ_punctures as usize) >= budget {
                break;
            }
            let organ = self.organs[index];
            if organ.rib_punctured {
                continue;
            }

            let path_t = if travel > EPSILON {
                segment_t(organ.center, previous_tip, tip)
            } else {
                1.0
            };
            let path_point = lerp(previous_tip, tip, path_t);
            let dx = (path_point.x - organ.center.x) / organ.radius.x.max(EPSILON);
            let dy = (path_point.y - organ.center.y) / organ.radius.y.max(EPSILON);
            let normalized_distance = (dx * dx + dy * dy).sqrt();
            let average_radius = ((organ.radius.x + organ.radius.y) * 0.5).max(1.0);
            let normalized_reach = (reach / average_radius).max(0.06);
            if normalized_distance > 1.0 + normalized_reach {
                continue;
            }

            let contact = if normalized_distance <= 1.0 {
                (1.0 - normalized_distance * 0.12).clamp(0.74, 1.0)
            } else {
                (1.0 - (normalized_distance - 1.0) / normalized_reach).clamp(0.0, 1.0)
            };
            if contact <= EPSILON {
                continue;
            }

            let inward = normalized(subtract(organ.center, path_point), tip_normal);
            let alignment = dot(travel_dir, inward).clamp(0.0, 1.0);
            let drive = impulse
                * contact
                * (0.72 + alignment * 0.34)
                * if bone.splinter { 1.16 } else { 1.0 };
            if drive <= threshold {
                continue;
            }

            let severity = ((drive - threshold) / threshold).clamp(0.0, 2.4);
            let kind_scale = match organ.kind {
                OrganKind::LeftLung | OrganKind::RightLung => 1.18,
                OrganKind::Liver => 0.88,
                OrganKind::Spleen => 0.94,
            };
            let damage = self.materials.rib_organ_puncture_damage.max(0.0)
                * (0.74 + severity * 0.52)
                * kind_scale;
            let new_damage = (self.organs[index].damage + damage).min(1.8);
            self.organs[index].damage = new_damage;
            self.organs[index].penetration_damage = self.organs[index]
                .penetration_damage
                .max((damage / self.materials.organ_rupture_damage.max(EPSILON)).clamp(0.0, 1.8));
            self.organs[index].load_damage = self.organs[index]
                .load_damage
                .max((drive / threshold).clamp(0.0, 2.8));
            self.organs[index].penetrated = true;
            self.organs[index].rib_punctured = true;
            self.stats.organ_damage_events += 1;
            self.debug.organ_damage_events += 1;
            self.stats.rib_organ_punctures += 1;
            self.debug.rib_organ_punctures += 1;
            self.note(
                EventKind::OrganPierced,
                Subject::Organ(index),
                path_point,
                None,
                Measure::Load,
                drive,
                threshold,
            );
            self.debug.max_organ_damage = self.debug.max_organ_damage.max(new_damage);

            if new_damage >= self.materials.organ_rupture_damage
                && rupture_events.len() < self.materials.max_organ_ruptures_per_step
                && self.stats.organ_ruptures as usize + rupture_events.len()
                    < self.materials.max_total_organ_ruptures
            {
                self.organs[index].ruptured = true;
                let direction = normalized(
                    add(scale(travel_dir, 0.72), scale(tip_normal, 0.28)),
                    travel_dir,
                );
                rupture_events.push((path_point, direction, new_damage, 0.0));
            }
        }

        for (position, direction, damage, pressure) in rupture_events {
            self.open_organ_rupture(position, direction, damage, pressure);
        }
    }

    fn nearest_body_center(&self) -> Vec2 {
        if self.cavities.is_empty() {
            if self.points.is_empty() {
                return Vec2::default();
            }
            let sum = self
                .points
                .iter()
                .fold(Vec2::default(), |sum, point| add(sum, point.position));
            return scale(sum, 1.0 / self.points.len() as f64);
        }
        self.cavities[0].centroid
    }

    fn lacerate_major_vessels_from_striker(
        &mut self,
        input: &InputState,
        shape: &ToolContactShape,
        impact: f64,
    ) {
        let budget = self.materials.max_vessel_lacerations_per_step;
        if !input.down || budget == 0 || self.vessels.is_empty() {
            return;
        }

        let mut events = Vec::new();
        for index in 0..self.vessels.len() {
            if events.len() >= budget {
                break;
            }
            let vessel = self.vessels[index];
            if vessel.lacerated {
                continue;
            }

            let closest =
                closest_segment_points(shape.axis_start, shape.axis_end, vessel.a, vessel.b);
            let (tool_point, vessel_point, closest_distance) =
                (closest.point_a, closest.point_b, closest.distance);
            let reach = self.materials.major_vessel_cut_radius + vessel.radius;
            if closest_distance > reach {
                continue;
            }

            let contact = (1.0 - closest_distance / reach.max(EPSILON)).clamp(0.0, 1.0);
            let tool_scale = match input.tool {
                ToolMode::Sharp => 1.48,
                ToolMode::Heavy => 0.54,
                ToolMode::Blunt | ToolMode::Fist => 0.18,
            };
            let threshold = match input.tool {
                ToolMode::Sharp => vessel.laceration_impulse,
                ToolMode::Heavy => {
                    vessel.laceration_impulse * self.materials.major_vessel_blunt_impulse_scale
                }
                ToolMode::Blunt | ToolMode::Fist => {
                    vessel.laceration_impulse
                        * self.materials.major_vessel_blunt_impulse_scale
                        * 1.35
                }
            };
            let drive = impact * contact * tool_scale;
            if drive <= threshold {
                continue;
            }

            let severity = ((drive - threshold) / threshold.max(EPSILON)).clamp(0.0, 2.2);
            let mut direction = normalized(subtract(vessel_point, tool_point), shape.blade_normal);
            if dot(direction, shape.direction) < -0.35 {
                direction = normalized(add(direction, scale(shape.direction, 0.35)), direction);
            }
            let wound_pressure = vessel.pressure
                * self.materials.major_vessel_pressure_scale
                * (1.0 + severity * 0.55);
            let wound_radius = 2.2 + vessel.radius * (0.42 + severity * 0.16);
            events.push((
                index,
                vessel_point,
                direction,
                wound_pressure,
                wound_radius,
                1.10 + severity * 0.12,
                (drive, threshold),
            ));
        }

        for (index, position, direction, pressure, radius, depth, (drive, threshold)) in events {
            if self.open_wound_of_kind(
                position,
                direction,
                TissueLayer::Muscle,
                pressure,
                radius,
                depth,
                WoundKind::Artery,
            ) {
                let vessel = self.vessels[index];
                self.vessels[index].laceration_t = segment_t(position, vessel.a, vessel.b);
                self.vessels[index].lacerated = true;
                self.stats.vessel_lacerations += 1;
                self.debug.vessel_lacerations += 1;
                self.debug.max_wound_pressure = self.debug.max_wound_pressure.max(pressure);
                self.note(
                    EventKind::ArteryCut,
                    Subject::Vessel(index),
                    position,
                    Some(Actor::Tool),
                    Measure::Load,
                    drive,
                    threshold,
                );
            }
        }
    }

    fn lacerate_vessels_from_fragment_tip(
        &mut self,
        bone: BoneSegment,
        tip: Vec2,
        previous_tip: Vec2,
        tip_normal: Vec2,
        impulse: f64,
        _radius: f64,
    ) {
        let budget = self.materials.max_fragment_vessel_lacerations_per_step;
        let threshold = self
            .materials
            .fragment_vessel_laceration_impulse
            .max(EPSILON);
        let severe_body_drive = self.debug.tool == ToolMode::Heavy
            || impulse >= threshold * 2.2
            || (bone.splinter && impulse >= threshold * 1.45);
        // Only an open break's pieces and chips cut a major vessel, as only
        // they cut the skin: arteries are torn by breaks displaced far enough
        // to come out open, and a closed break from a blow rarely injures
        // one. Judged by how fast its pieces move, a closed forearm break
        // under a hard bat cut the artery in every run once flesh no longer
        // held its pieces back by more than it weighs.
        if !bone.open_break
            || budget == 0
            || self.vessels.is_empty()
            || (!bone.fractured && !bone.splinter)
            || (self.debug.fragment_vessel_lacerations as usize) >= budget
            || impulse < threshold * 0.45
            || !severe_body_drive
        {
            return;
        }

        let travel = distance(tip, previous_tip);
        let travel_dir = normalized(subtract(tip, previous_tip), tip_normal);
        let reach = self
            .materials
            .fragment_vessel_laceration_radius
            .max(bone.radius * if bone.splinter { 2.6 } else { 2.0 });
        let mut events = Vec::new();

        for index in 0..self.vessels.len() {
            if (self.debug.fragment_vessel_lacerations as usize) + events.len() >= budget {
                break;
            }
            let vessel = self.vessels[index];
            if vessel.lacerated {
                continue;
            }

            let closest = closest_segment_points(previous_tip, tip, vessel.a, vessel.b);
            let contact_reach = reach + vessel.radius;
            if closest.distance > contact_reach {
                continue;
            }

            let contact = (1.0 - closest.distance / contact_reach.max(EPSILON)).clamp(0.0, 1.0);
            if contact <= EPSILON {
                continue;
            }
            let toward_vessel = normalized(subtract(closest.point_b, closest.point_a), tip_normal);
            let alignment = if travel > EPSILON {
                dot(travel_dir, toward_vessel).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let drive = impulse
                * contact
                * (0.72 + alignment * 0.34)
                * if bone.splinter { 1.14 } else { 1.0 };
            if drive <= threshold {
                continue;
            }

            let severity = ((drive - threshold) / threshold).clamp(0.0, 2.4);
            let direction = normalized(
                add(scale(toward_vessel, 0.72), scale(tip_normal, 0.28)),
                toward_vessel,
            );
            let wound_pressure = vessel.pressure
                * self.materials.major_vessel_pressure_scale
                * (0.92 + severity * 0.52);
            let wound_radius = 2.0 + vessel.radius * (0.36 + severity * 0.18);
            events.push((
                index,
                closest.point_b,
                direction,
                wound_pressure,
                wound_radius,
                1.04 + severity * 0.14,
                drive,
            ));
        }

        for (index, position, direction, pressure, radius, depth, drive) in events {
            if self.open_wound_of_kind(
                position,
                direction,
                TissueLayer::Muscle,
                pressure,
                radius,
                depth,
                WoundKind::Artery,
            ) {
                let vessel = self.vessels[index];
                self.vessels[index].laceration_t = segment_t(position, vessel.a, vessel.b);
                self.vessels[index].lacerated = true;
                self.stats.vessel_lacerations += 1;
                self.stats.fragment_vessel_lacerations += 1;
                self.debug.vessel_lacerations += 1;
                self.debug.fragment_vessel_lacerations += 1;
                self.debug.max_wound_pressure = self.debug.max_wound_pressure.max(pressure);
                self.note(
                    EventKind::ArteryCut,
                    Subject::Vessel(index),
                    position,
                    None,
                    Measure::Load,
                    drive,
                    threshold,
                );
            }
        }
    }

    fn penetrate_organs_from_striker(
        &mut self,
        input: &InputState,
        shape: &ToolContactShape,
        impact: f64,
    ) {
        let budget = self.materials.max_organ_penetrations_per_step;
        if !input.down || input.tool != ToolMode::Sharp || budget == 0 || self.organs.is_empty() {
            return;
        }

        let mut penetrations = 0;
        let mut rupture_events = Vec::new();
        for index in 0..self.organs.len() {
            if penetrations >= budget {
                break;
            }
            let organ = self.organs[index];
            if organ.penetrated || organ.ruptured {
                continue;
            }
            let Some(contact) =
                tool_organ_contact(shape, organ, self.materials.organ_penetration_cut_radius)
            else {
                continue;
            };

            let drive = impact * contact.contact * 1.46;
            let threshold = self.materials.organ_penetration_impulse.max(EPSILON);
            if drive <= threshold {
                continue;
            }

            let severity = ((drive - threshold) / threshold).clamp(0.0, 2.2);
            let kind_scale = match organ.kind {
                OrganKind::LeftLung | OrganKind::RightLung => 0.92,
                OrganKind::Liver => 1.04,
                OrganKind::Spleen => 1.18,
            };
            let damage = self.materials.organ_penetration_damage.max(0.0)
                * (0.68 + severity * 0.58)
                * kind_scale;
            let new_damage = (self.organs[index].damage + damage).min(1.8);
            self.organs[index].damage = new_damage;
            self.organs[index].penetration_damage = self.organs[index]
                .penetration_damage
                .max((damage / self.materials.organ_rupture_damage.max(EPSILON)).clamp(0.0, 1.8));
            self.organs[index].load_damage = self.organs[index]
                .load_damage
                .max((drive / threshold).clamp(0.0, 2.8));
            self.organs[index].penetrated = true;
            self.stats.organ_damage_events += 1;
            self.debug.organ_damage_events += 1;
            self.stats.organ_penetrations += 1;
            self.debug.organ_penetrations += 1;
            self.note(
                EventKind::OrganPierced,
                Subject::Organ(index),
                contact.tool_point,
                Some(Actor::Tool),
                Measure::Load,
                drive,
                threshold,
            );
            self.debug.max_organ_damage = self.debug.max_organ_damage.max(new_damage);

            if new_damage >= self.materials.organ_rupture_damage
                && rupture_events.len() < self.materials.max_organ_ruptures_per_step
                && self.stats.organ_ruptures as usize + rupture_events.len()
                    < self.materials.max_total_organ_ruptures
            {
                self.organs[index].ruptured = true;
                let site = lerp(contact.tool_point, self.organs[index].center, 0.62);
                let mut direction =
                    normalized(subtract(site, contact.tool_point), shape.blade_normal);
                if dot(direction, shape.direction) < -0.25 {
                    direction = normalized(add(direction, scale(shape.direction, 0.30)), direction);
                }
                rupture_events.push((site, direction, new_damage, 0.0));
            }

            penetrations += 1;
        }

        for (position, direction, damage, pressure) in rupture_events {
            self.open_organ_rupture(position, direction, damage, pressure);
        }
    }

    /// Judges every spring once a step, where the step left it: how much it
    /// tires and sets under load, and whether it tears. The solver moves the
    /// tissue (`soft.rs`); this decides what the stretch did to it.
    fn judge_springs(&mut self) {
        let mut events = Vec::new();
        for i in 0..self.springs.len() {
            let spring = self.springs[i];
            if spring.broken {
                continue;
            }
            let wear = self.spring_wear[i];
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let delta = subtract(b.position, a.position);
            let len = hypot(delta.x, delta.y);
            if len < EPSILON {
                continue;
            }
            let mut stretch_ratio = len / spring.rest.max(EPSILON);
            // Tissue tires, sets, and strains past how far the body holds it
            // at rest, and tears past what it can bear.
            let mut body_stretch = stretch_ratio / wear.prestretch.max(EPSILON);
            let endpoint_load = a.load.max(b.load);
            let contusion = a.contusion.max(b.contusion).clamp(0.0, 1.0);
            // A fiber to a cut's ghost only holds a piece of a cut triangle in
            // shape; the flesh it crosses tears, tires, and sets through the
            // real fibers around it.
            let real = !a.is_ghost() && !b.is_ghost();
            let fatigue_delta = if real {
                tissue_fatigue_delta(
                    self.materials,
                    spring,
                    wear,
                    body_stretch,
                    endpoint_load,
                    contusion,
                )
            } else {
                0.0
            };
            let fatigue = if fatigue_delta > 0.0 {
                (self.spring_wear[i].fatigue + fatigue_delta).min(1.35)
            } else {
                (self.spring_wear[i].fatigue
                    * (1.0 - self.materials.tissue_fatigue_decay).clamp(0.476, 1.0))
                .max(0.0)
            };
            self.spring_wear[i].fatigue = fatigue;
            if fatigue_delta > 0.0048 {
                self.stats.tissue_fatigue_events += 1;
                self.debug.tissue_fatigue_events += 1;
                self.note(
                    EventKind::Tired,
                    Subject::Spring(i),
                    midpoint(a.position, b.position),
                    None,
                    Measure::Stretch,
                    body_stretch,
                    self.materials.tissue_fatigue_stretch_threshold,
                );
            }
            self.debug.max_tissue_fatigue = self.debug.max_tissue_fatigue.max(fatigue);

            if self.spring_wear[i].rest_reference <= EPSILON {
                self.spring_wear[i].rest_reference = spring.rest.max(EPSILON);
            }
            let plastic_delta = tissue_plastic_rest_delta(
                self.materials,
                spring,
                wear,
                body_stretch,
                endpoint_load,
                contusion,
                fatigue,
            );
            if real && self.debug.impact <= EPSILON && plastic_delta.abs() > EPSILON {
                let reference = self.spring_wear[i].rest_reference.max(EPSILON);
                let limit = self.materials.tissue_plastic_limit.clamp(0.0, 0.45);
                let min_rest = reference * (1.0 - limit * 0.62);
                let max_rest = reference * (1.0 + limit);
                let old_rest = self.springs[i].rest;
                let new_rest = (old_rest + plastic_delta).clamp(min_rest, max_rest);
                if (new_rest - old_rest).abs() > 0.006 {
                    self.springs[i].rest = new_rest;
                    self.spring_wear[i].plastic_strain =
                        ((new_rest - reference) / reference).abs().clamp(0.0, 1.0);
                    self.stats.tissue_plastic_events += 1;
                    self.debug.tissue_plastic_events += 1;
                    self.note(
                        EventKind::Set,
                        Subject::Spring(i),
                        midpoint(a.position, b.position),
                        None,
                        Measure::Stretch,
                        body_stretch,
                        self.materials.tissue_plastic_stretch_threshold,
                    );
                    stretch_ratio = len / new_rest.max(EPSILON);
                    body_stretch = stretch_ratio / wear.prestretch.max(EPSILON);
                }
            }
            self.debug.max_tissue_plasticity = self
                .debug
                .max_tissue_plasticity
                .max(self.spring_wear[i].plastic_strain);

            let contusion_tear_weakening = tissue_tear_weakening(self.materials, contusion);
            let fatigue_tear_weakening = tissue_fatigue_tear_weakening(self.materials, fatigue);
            let tear_weakening =
                (contusion_tear_weakening + fatigue_tear_weakening).clamp(0.0, 0.58);
            let tear_impulse = if spring.layer == TissueLayer::Muscle {
                wear.tear_impulse * (1.0 - a.exposure.max(b.exposure) * 0.48)
            } else {
                wear.tear_impulse
            } * (1.0 - tear_weakening).clamp(0.48, 1.0);
            let tear_stretch =
                wear.tear_stretch * (1.0 - contusion * 0.06 - fatigue * 0.10).clamp(0.76, 1.0);
            // Loaded tissue tears at less stretch than its limit. Skin
            // stretches 54 +/- 17% before it fails (Ni Annaidh et al. 2012), so
            // even crushed skin must stretch about a third to split; muscle
            // fails across its fibers at about 15% (Takaza et al. 2013). The
            // limits are past how far the body holds the tissue at rest, as
            // they were set against how often blows split skin in life: the
            // flat body's skin strains more under a blow than a real one.
            let load_tear_base = if spring.layer == TissueLayer::Skin {
                SKIN_LOAD_TEAR_STRETCH
            } else {
                1.12
            };
            let load_tear_stretch = (load_tear_base - contusion * 0.055 - fatigue * 0.045)
                .clamp(load_tear_base - 0.08, load_tear_base);
            self.debug.max_tissue_softening = self.debug.max_tissue_softening.max(tear_weakening);
            // How far it was stretched lately, fading over about a step.
            self.spring_wear[i].stress =
                (self.spring_wear[i].stress * 0.28).max((body_stretch - 1.0).max(0.0));
            if real
                && (body_stretch > tear_stretch
                    || (endpoint_load > tear_impulse && body_stretch > load_tear_stretch))
            {
                let midpoint = midpoint(a.position, b.position);
                let tangent = normalized(delta, Vec2 { x: 1.0, y: 0.0 });
                let normal = Vec2 {
                    x: -tangent.y,
                    y: tangent.x - 0.35,
                };
                let (measure, value, limit) = if body_stretch > tear_stretch {
                    (Measure::Stretch, body_stretch, tear_stretch)
                } else {
                    (Measure::Load, endpoint_load, tear_impulse)
                };
                self.note(
                    if spring.layer == TissueLayer::Skin {
                        EventKind::SkinTorn
                    } else {
                        EventKind::MuscleTorn
                    },
                    Subject::Spring(i),
                    midpoint,
                    None,
                    measure,
                    value,
                    limit,
                );
                self.break_spring(i);
                // Tissue a fast blow tears by stretching alone splits open
                // across the fiber once the solver is done, as a laceration
                // runs. A slow overload only parts the fiber, tissue torn
                // under a crushing load is torn away, and so is a fiber at
                // the edge of a cut, whose lips the blade keeps pulling apart.
                if endpoint_load <= tear_impulse
                    && self.debug.striker_speed >= cuts::TEAR_OPENING_SPEED
                    && !a.on_cut
                    && !b.on_cut
                {
                    self.pending_tears.push(i);
                }
                if spring.layer == TissueLayer::Skin {
                    self.count_skin_tear(spring.a);
                    events.push((
                        midpoint,
                        normal,
                        TissueLayer::Skin,
                        endpoint_load,
                        5,
                        900.0,
                        2.3,
                        1.12,
                        1350.0,
                        0.55,
                    ));
                } else {
                    self.stats.broken_muscle += 1;
                    if wear.fiber {
                        self.stats.muscle_fiber_tears += 1;
                        self.debug.muscle_fiber_tears += 1;
                    }
                    events.push((
                        midpoint,
                        normal,
                        TissueLayer::Muscle,
                        endpoint_load,
                        3,
                        1050.0,
                        1.9,
                        0.86,
                        1250.0,
                        0.86,
                    ));
                }
                self.bump_point_exposure_load(spring.a, 1.0, endpoint_load * 0.35);
                self.bump_point_exposure_load(spring.b, 1.0, endpoint_load * 0.35);
            }
        }
        for (
            midpoint,
            normal,
            layer,
            load,
            base_count,
            load_div,
            radius,
            intensity,
            pressure_div,
            depth,
        ) in events
        {
            self.bleed_fresh_injury(
                midpoint,
                base_count + (load / load_div).clamp(0.0, 8.0) as i32,
                intensity,
            );
            self.open_wound(midpoint, normal, layer, load / pressure_div, radius, depth);
        }
    }

    fn propagate_skin_tears(&mut self) {
        let max_propagations = self.materials.max_tear_propagations_per_step;
        if max_propagations == 0
            || self.debug.tool != ToolMode::Sharp
            || self.debug.impact <= EPSILON
            || self.springs.is_empty()
            || self.points.is_empty()
        {
            return;
        }

        let mut broken_skin_endpoint = vec![false; self.points.len()];
        for (spring, wear) in self.springs.iter().zip(&self.spring_wear) {
            if spring.layer == TissueLayer::Skin && spring_opens_skin(spring, wear) {
                if spring.a < broken_skin_endpoint.len() {
                    broken_skin_endpoint[spring.a] = true;
                }
                if spring.b < broken_skin_endpoint.len() {
                    broken_skin_endpoint[spring.b] = true;
                }
            }
        }
        if !broken_skin_endpoint.iter().any(|broken| *broken) {
            return;
        }

        let mut candidates = Vec::new();
        for (index, (spring, wear)) in self.springs.iter().zip(&self.spring_wear).enumerate() {
            if spring.broken
                || wear.cut
                || spring.layer != TissueLayer::Skin
                || spring.a >= self.points.len()
                || spring.b >= self.points.len()
                || self.points[spring.a].is_ghost()
                || self.points[spring.b].is_ghost()
            {
                continue;
            }
            if !broken_skin_endpoint[spring.a] && !broken_skin_endpoint[spring.b] {
                continue;
            }

            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let endpoint_load = a.load.max(b.load);
            let exposure = a.exposure.max(b.exposure);
            let fatigue = wear.fatigue.clamp(0.0, 1.35);
            let stress = wear.stress.max(0.0);
            let load_ratio = endpoint_load / wear.tear_impulse.max(1.0);
            let score = stress + fatigue * 0.72 + exposure * 0.36 + load_ratio * 0.30;
            let stress_threshold = (self.materials.tear_propagation_stress_threshold
                - exposure * 0.08)
                .clamp(0.08, 1.0);
            if stress >= stress_threshold
                || fatigue >= self.materials.tear_propagation_fatigue_threshold
                || endpoint_load >= self.materials.tear_propagation_load_threshold
            {
                candidates.push((score, index));
            }
        }

        if candidates.is_empty() {
            return;
        }
        candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut events = Vec::new();
        for (_, index) in candidates.into_iter().take(max_propagations) {
            let spring = self.springs[index];
            let wear = self.spring_wear[index];
            if spring.broken
                || wear.cut
                || spring.a >= self.points.len()
                || spring.b >= self.points.len()
            {
                continue;
            }
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let delta = subtract(b.position, a.position);
            let len = hypot(delta.x, delta.y);
            if len < EPSILON {
                continue;
            }
            let endpoint_load = a.load.max(b.load).max(wear.tear_impulse * 0.36);
            let tangent = scale(delta, 1.0 / len);
            let normal = Vec2 {
                x: -tangent.y,
                y: tangent.x - 0.24,
            };
            // The tear runs on from the wound's edge across this fiber, and
            // opens as the cut it extends does.
            self.cut_spring(index, 0.5);
            self.spring_wear[index].stress = 1.0;
            self.stats.broken_skin += 1;
            self.stats.tear_propagations += 1;
            self.debug.tear_propagations += 1;
            self.note(
                EventKind::TearRanOn,
                Subject::Spring(index),
                midpoint(a.position, b.position),
                None,
                Measure::Load,
                endpoint_load,
                self.materials.tear_propagation_load_threshold,
            );
            self.bump_point_exposure_load(spring.a, 1.0, endpoint_load * 0.22);
            self.bump_point_exposure_load(spring.b, 1.0, endpoint_load * 0.22);
            events.push((midpoint(a.position, b.position), normal, endpoint_load));
        }
        self.open_blade_cuts();

        for (midpoint, normal, load) in events {
            self.bleed_fresh_injury(midpoint, 2 + (load / 1250.0).clamp(0.0, 4.0) as i32, 0.48);
            self.open_wound(
                midpoint,
                normal,
                TissueLayer::Skin,
                load / 1650.0,
                1.55,
                0.42,
            );
        }
    }

    fn delaminate_skin_flaps_from_cut_edges(&mut self) {
        let max_detachments = self.materials.max_skin_flap_detachments_per_step;
        if max_detachments == 0
            || self.debug.tool != ToolMode::Sharp
            || self.debug.impact <= EPSILON
            || self.attachments.is_empty()
            || self.springs.is_empty()
            || self.points.is_empty()
        {
            return;
        }

        let mut skin_openings = Vec::new();
        for (spring, wear) in self.springs.iter().zip(&self.spring_wear) {
            if !spring_opens_skin(spring, wear)
                || spring.layer != TissueLayer::Skin
                || spring.a >= self.points.len()
                || spring.b >= self.points.len()
            {
                continue;
            }
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            skin_openings.push((
                midpoint(a.position, b.position),
                normalized(subtract(b.position, a.position), Vec2 { x: 1.0, y: 0.0 }),
                a.load.max(b.load),
                a.exposure.max(b.exposure),
            ));
        }
        if skin_openings.is_empty() {
            return;
        }

        let radius = self.materials.skin_flap_cut_radius.max(1.0);
        let load_threshold = self.materials.skin_flap_load_threshold.max(1.0);
        let stress_threshold = self.materials.skin_flap_stress_threshold.max(0.01);
        let mut candidates = Vec::new();
        for (index, attachment) in self.attachments.iter().enumerate() {
            if attachment.broken
                || attachment.skin_point >= self.points.len()
                || attachment.muscle_point >= self.points.len()
            {
                continue;
            }
            let skin = self.points[attachment.skin_point];
            let muscle = self.points[attachment.muscle_point];
            let mut best_score = 0.0;
            let mut best_direction = Vec2 { x: 0.0, y: -1.0 };
            let mut best_load = 0.0;
            let mut best_exposure = 0.0;
            for (opening, direction, opening_load, opening_exposure) in &skin_openings {
                let d = distance(skin.position, *opening);
                if d > radius {
                    continue;
                }
                let proximity = 1.0 - d / radius;
                let cut_load = opening_load * (0.35 + proximity * 0.65);
                let score = proximity * (0.55 + *opening_exposure * 0.30 + cut_load / 2600.0);
                if score > best_score {
                    best_score = score;
                    best_direction = *direction;
                    best_load = cut_load;
                    best_exposure = *opening_exposure * proximity;
                }
            }
            if best_score <= 0.0 {
                continue;
            }

            let attachment_distance = distance(skin.position, muscle.position);
            let attachment_stress = attachment
                .stress
                .max(self.fat_shear(&attachment, attachment_distance));
            let exposure = skin.exposure.max(muscle.exposure).max(best_exposure);
            let local_load = skin.load.max(muscle.load).max(best_load);
            let weakened_load_threshold = load_threshold * (1.0 - exposure * 0.24).clamp(0.66, 1.0);
            let weakened_stress_threshold =
                stress_threshold * (1.0 - exposure * 0.22).clamp(0.70, 1.0);
            if local_load < weakened_load_threshold && attachment_stress < weakened_stress_threshold
            {
                continue;
            }

            let score = best_score
                * (0.54
                    + local_load / load_threshold
                    + attachment_stress / stress_threshold * 0.72
                    + exposure * 0.26);
            candidates.push((score, index, best_direction, local_load));
        }

        if candidates.is_empty() {
            return;
        }
        candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut events = Vec::new();
        for (_, index, direction, load) in candidates.into_iter().take(max_detachments) {
            let attachment = self.attachments[index];
            if attachment.broken
                || attachment.skin_point >= self.points.len()
                || attachment.muscle_point >= self.points.len()
            {
                continue;
            }
            let skin = self.points[attachment.skin_point];
            let muscle = self.points[attachment.muscle_point];
            let normal = normalized(
                Vec2 {
                    x: -direction.y,
                    y: direction.x - 0.38,
                },
                normalized(
                    subtract(skin.position, muscle.position),
                    Vec2 { x: 0.0, y: -1.0 },
                ),
            );
            self.attachments[index].broken = true;
            self.attachments[index].stress = 1.0;
            self.stats.broken_attachments += 1;
            self.stats.skin_flap_detachments += 1;
            self.debug.skin_flap_detachments += 1;
            self.note(
                EventKind::SkinFlap,
                Subject::SkinTie(index),
                midpoint(skin.position, muscle.position),
                None,
                Measure::Load,
                load,
                load_threshold,
            );
            self.bump_point_exposure_load(attachment.skin_point, 1.0, load * 0.18);
            self.bump_point_exposure_load(attachment.muscle_point, 1.0, load * 0.24);
            events.push((midpoint(skin.position, muscle.position), normal, load));
        }

        for (point, normal, load) in events {
            self.bleed_fresh_injury(point, 1 + (load / 1450.0).clamp(0.0, 3.0) as i32, 0.62);
            self.open_wound(point, normal, TissueLayer::Muscle, load / 1750.0, 1.5, 0.62);
        }
    }

    /// Judges the fat under the skin each substep: where it has sheared too
    /// far, it tears and the skin comes loose (`soft.rs` pulls it).
    fn judge_attachments(&mut self) {
        let mut events = Vec::new();
        for i in 0..self.attachments.len() {
            let attachment = self.attachments[i];
            if attachment.broken {
                continue;
            }
            let skin = self.points[attachment.skin_point];
            let muscle = self.points[attachment.muscle_point];
            let delta = subtract(muscle.position, skin.position);
            let len = hypot(delta.x, delta.y);
            if len < EPSILON {
                continue;
            }
            let shear = self.fat_shear(&attachment, len);
            let impulse = skin.load.max(muscle.load);
            self.attachments[i].stress = (self.attachments[i].stress * 0.68).max(shear);
            if shear > self.materials.fat_tear_shear
                || (impulse > self.materials.attachment_break_impulse
                    && shear > self.materials.fat_loaded_tear_shear)
            {
                self.attachments[i].broken = true;
                self.stats.broken_attachments += 1;
                self.note(
                    EventKind::SkinLoosened,
                    Subject::SkinTie(i),
                    midpoint(skin.position, muscle.position),
                    None,
                    Measure::Shear,
                    shear,
                    if shear > self.materials.fat_tear_shear {
                        self.materials.fat_tear_shear
                    } else {
                        self.materials.fat_loaded_tear_shear
                    },
                );
                self.bump_point_exposure_load(attachment.skin_point, 1.0, impulse * 0.2);
                self.bump_point_exposure_load(attachment.muscle_point, 1.0, impulse * 0.2);
                events.push((
                    midpoint(skin.position, muscle.position),
                    Vec2 {
                        x: skin.position.x - muscle.position.x,
                        y: skin.position.y - muscle.position.y - 0.4,
                    },
                    impulse,
                ));
            }
        }
        for (point, normal, impulse) in events {
            self.bleed_fresh_injury(point, 3 + (impulse / 1200.0).clamp(0.0, 5.0) as i32, 0.78);
            self.open_wound(
                point,
                normal,
                TissueLayer::Muscle,
                impulse / 1550.0,
                1.8,
                0.74,
            );
        }
    }

    /// Judges each muscle point's tie to its bone each substep: the load the
    /// flesh carries bears on the bone, and a tie stretched too far tears
    /// (`soft.rs` pulls flesh and bone together).
    fn judge_bone_attachments(&mut self) {
        let mut events = Vec::new();
        for i in 0..self.bone_attachments.len() {
            let attachment = self.bone_attachments[i];
            if attachment.broken
                || attachment.point >= self.points.len()
                || attachment.bone >= self.bones.len()
            {
                continue;
            }
            let point = self.points[attachment.point];
            let mut bone = self.bones[attachment.bone];
            let mut transfer = point.load * self.materials.bone_impact_transfer;
            // A blade cuts flesh with a few hundred newtons at most (Bleetman
            // et al. 2003), far below what breaks a long bone, so its cutting
            // load does not carry through the flesh to break one.
            bone.load = bone.load.max(transfer);
            if self.debug.tool == ToolMode::Sharp && bone.part.is_long_bone() {
                transfer = transfer.min(bone.fracture_impulse * BLADE_LONG_BONE_LOAD);
            }
            let raw_anchor = bone_point(bone, attachment.t);
            if transfer > bone.break_load {
                // Flesh pressed onto a bone pushes it away from the flesh.
                bone.bear_break_load(
                    transfer * self.bending_share(attachment.bone, attachment.t),
                    attachment.t,
                    normalized(subtract(raw_anchor, point.position), Vec2::default()),
                    Actor::Flesh,
                );
            }
            let current_distance = distance(point.position, raw_anchor);
            let stretch_ratio = current_distance / attachment.rest.max(1.0);
            // How far the flesh has been pulled off its place on the bone.
            let slip = self.bone_tie_slip(&attachment) * self.mm_per_px();
            let impulse = point.load.max(bone.load);
            self.bone_attachments[i].stress = (self.bone_attachments[i].stress * 0.73)
                .max(slip / self.materials.bone_tie_tear_mm.max(EPSILON));
            let torn_loose = if attachment.holds_piece {
                // Flesh lets go of a piece only once it is torn away, and
                // crushed flesh only once the piece is pulled far from it.
                (!attachment.in_crushed_flesh && !is_flesh(&self.flesh, attachment.point))
                    || stretch_ratio > PIECE_HOLD_BREAK_STRETCH
            } else {
                // Flesh crushed onto its bone tears off it sooner; a blow
                // landing elsewhere on the bone does not loosen every tie on
                // it, as a bat striking a hanging hand stripped its flesh.
                slip > self.materials.bone_tie_tear_mm
                    || (point.load > self.materials.bone_attachment_break_impulse
                        && slip > self.materials.bone_tie_loaded_tear_mm)
            };
            if torn_loose {
                self.bone_attachments[i].broken = true;
                self.stats.broken_bone_attachments += 1;
                let (measure, value, limit) = if attachment.holds_piece {
                    if stretch_ratio > PIECE_HOLD_BREAK_STRETCH {
                        (Measure::Stretch, stretch_ratio, PIECE_HOLD_BREAK_STRETCH)
                    } else {
                        // The flesh holding the piece was torn away.
                        (Measure::None, 0.0, 0.0)
                    }
                } else if slip > self.materials.bone_tie_tear_mm {
                    (Measure::Slip, slip, self.materials.bone_tie_tear_mm)
                } else {
                    (Measure::Slip, slip, self.materials.bone_tie_loaded_tear_mm)
                };
                self.note(
                    EventKind::MuscleOffBone,
                    Subject::BoneTie(i),
                    midpoint(point.position, raw_anchor),
                    None,
                    measure,
                    value,
                    limit,
                );
                self.bump_point_exposure_load(attachment.point, 0.85, impulse * 0.2);
                events.push((
                    midpoint(point.position, raw_anchor),
                    Vec2 {
                        x: point.position.x - raw_anchor.x,
                        y: point.position.y - raw_anchor.y - 0.35,
                    },
                    impulse,
                ));
                self.bones[attachment.bone] = bone;
                continue;
            }
            self.bones[attachment.bone] = bone;
        }
        for (point, normal, impulse) in events {
            self.bleed_fresh_injury(point, 4 + (impulse / 1050.0).clamp(0.0, 7.0) as i32, 0.94);
            self.open_wound(
                point,
                normal,
                TissueLayer::Muscle,
                impulse / 1250.0,
                2.0,
                0.98,
            );
        }
    }

    /// Judges each joint each substep: how far it is stretched and bent past
    /// its range, whether it slips out of place or tears, and what it passes
    /// on between its bones (`soft.rs` holds it together).
    fn judge_bone_joints(&mut self) {
        let count = self.bone_joints.len();
        let mut ligament_events = Vec::new();
        for i in 0..count {
            let mut joint = self.bone_joints[i];
            if joint.broken
                || joint.post_fracture_limited
                || joint.muscle_only
                || joint.a >= self.bones.len()
                || joint.b >= self.bones.len()
            {
                continue;
            }
            let a = self.bones[joint.a];
            let b = self.bones[joint.b];
            let anchor_a = joint_seat(&joint, &a, a.a, a.b);
            let anchor_b = bone_point(b, joint.t_b);
            let delta = subtract(anchor_b, anchor_a);
            let len = hypot(delta.x, delta.y);
            if len < EPSILON {
                continue;
            }
            // By the load its hold carries, not by how far a softer hold
            // than every joint's gives under it (`stretch_under_load`).
            let stretch_ratio = self.stretch_under_load(i, len / joint.rest.max(1.0));
            let impulse = a.load.max(b.load);
            joint.stress = (joint.stress * 0.73).max((stretch_ratio - 1.0).max(0.0));
            let relative_angle = wrap_angle(bone_angle(b) - bone_angle(a) - joint.rest_angle);
            let clamped_angle = relative_angle.clamp(joint.min_angle, joint.max_angle);
            let angle_violation = relative_angle - clamped_angle;
            let overextension = angle_violation.abs();
            joint.torque_stress = (joint.torque_stress * 0.73).max(overextension);
            if stretch_ratio > self.materials.bone_joint_break_stretch
                || (impulse > self.materials.bone_joint_break_impulse && stretch_ratio > 1.35)
            {
                joint.broken = true;
                self.stats.broken_bone_joints += 1;
                self.bone_joints[i] = joint;
                self.note(
                    EventKind::JointTorn,
                    Subject::Joint(i),
                    midpoint(anchor_a, anchor_b),
                    None,
                    Measure::Stretch,
                    stretch_ratio,
                    if stretch_ratio > self.materials.bone_joint_break_stretch {
                        self.materials.bone_joint_break_stretch
                    } else {
                        1.35
                    },
                );
                continue;
            }
            if overextension > self.materials.bone_joint_angular_break
                || (impulse > self.materials.bone_joint_break_impulse
                    && overextension > self.materials.bone_joint_angular_break * 0.45)
            {
                joint.broken = true;
                self.stats.broken_bone_joints += 1;
                self.bone_joints[i] = joint;
                self.note(
                    EventKind::JointTorn,
                    Subject::Joint(i),
                    midpoint(anchor_a, anchor_b),
                    None,
                    Measure::Overbend,
                    overextension,
                    if overextension > self.materials.bone_joint_angular_break {
                        self.materials.bone_joint_angular_break
                    } else {
                        self.materials.bone_joint_angular_break * 0.45
                    },
                );
                continue;
            }
            let stretch_subluxation = ((stretch_ratio
                - self.materials.bone_joint_subluxation_stretch)
                / (self.materials.bone_joint_break_stretch
                    - self.materials.bone_joint_subluxation_stretch)
                    .max(0.12))
            .clamp(0.0, 1.4);
            let impulse_subluxation = if impulse > self.materials.bone_joint_subluxation_impulse
                && stretch_ratio > 1.12
            {
                ((impulse - self.materials.bone_joint_subluxation_impulse)
                    / self.materials.bone_joint_subluxation_impulse.max(1.0))
                .clamp(0.0, 1.2)
                    * (stretch_ratio - 1.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let angular_subluxation = ((overextension
                - self.materials.bone_joint_subluxation_angular)
                / (self.materials.bone_joint_angular_break
                    - self.materials.bone_joint_subluxation_angular)
                    .max(0.12))
            .clamp(0.0, 1.4);
            let subluxation_drive = stretch_subluxation
                .max(impulse_subluxation)
                .max(angular_subluxation);
            let loaded_subluxation = impulse > self.materials.bone_joint_subluxation_impulse * 0.35
                || stretch_ratio
                    > (self.materials.bone_joint_subluxation_stretch
                        + self.materials.bone_joint_break_stretch)
                        * 0.50
                || overextension
                    > (self.materials.bone_joint_subluxation_angular
                        + self.materials.bone_joint_angular_break)
                        * 0.50;
            if subluxation_drive > 0.020 && loaded_subluxation {
                if !joint.subluxated {
                    self.stats.bone_joint_subluxations += 1;
                    self.debug.bone_joint_subluxations += 1;
                    let center = midpoint(anchor_a, anchor_b);
                    let (measure, value, limit) = if angular_subluxation >= stretch_subluxation
                        && angular_subluxation >= impulse_subluxation
                    {
                        (
                            Measure::Overbend,
                            overextension,
                            self.materials.bone_joint_subluxation_angular,
                        )
                    } else if stretch_subluxation >= impulse_subluxation {
                        (
                            Measure::Stretch,
                            stretch_ratio,
                            self.materials.bone_joint_subluxation_stretch,
                        )
                    } else {
                        (
                            Measure::Load,
                            impulse,
                            self.materials.bone_joint_subluxation_impulse,
                        )
                    };
                    self.note(
                        EventKind::JointSlipped,
                        Subject::Joint(i),
                        center,
                        None,
                        measure,
                        value,
                        limit,
                    );
                    let event_load = impulse
                        .max(self.materials.bone_joint_subluxation_impulse * 0.65)
                        * (0.55 + subluxation_drive.clamp(0.0, 1.0) * 0.65);
                    ligament_events.push((center, event_load));
                }
                joint.subluxated = true;
                joint.subluxation = joint
                    .subluxation
                    .max((0.22 + subluxation_drive * 0.68).clamp(0.0, 1.0));
            }
            self.debug.max_bone_joint_subluxation =
                self.debug.max_bone_joint_subluxation.max(joint.subluxation);
            // A joint passes on part of what each bone carries, straining
            // the joint and the muscle on the bones; only blows, bone pieces,
            // and the flesh pressed onto a bone break it (`break_load`).
            self.bones[joint.a].load = self.bones[joint.a]
                .load
                .max(self.bones[joint.b].load * 0.30);
            self.bones[joint.b].load = self.bones[joint.b]
                .load
                .max(self.bones[joint.a].load * 0.30);
            self.bone_joints[i] = joint;
        }
        for (center, load) in ligament_events {
            self.stats.joint_ligament_damage_events += 1;
            self.debug.joint_ligament_damage_events += 1;
            self.apply_joint_ligament_damage(center, load);
        }
    }

    fn solve_bones(&mut self) {
        let initial_count = self.bones.len();
        let mut fractures = Vec::new();
        for i in 0..initial_count {
            let mut bone = self.bones[i];
            if bone.pinned {
                bone.a = bone.home_a;
                bone.b = bone.home_b;
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[i] = bone;
                continue;
            }
            if bone.sleeping && free_bone_fragment(bone) {
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[i] = bone;
                continue;
            }
            let delta = subtract(bone.b, bone.a);
            let len = hypot(delta.x, delta.y);
            if len < EPSILON {
                self.bones[i] = bone;
                continue;
            }
            let diff = (len - bone.rest_length) / len;
            let correction = scale(delta, diff * 0.5);
            bone.a = add(bone.a, correction);
            bone.b = subtract(bone.b, correction);
            let should_fracture =
                self.can_fracture_bone(bone) && bone.break_load > bone.fracture_impulse;
            self.bones[i] = bone;
            if should_fracture {
                fractures.push(i);
            }
        }
        for i in fractures {
            let (at, toward) = self.bones.get(i).map_or((0.5, Vec2::default()), |bone| {
                (bone.break_t, bone.break_normal)
            });
            self.fracture_bone(
                i,
                at,
                toward,
                self.bones.get(i).map(|b| b.load).unwrap_or(0.0),
            );
        }
    }

    fn solve_bone_fragment_tissue_contacts(&mut self) {
        let fragment_indices = self.budgeted_fragment_indices();
        if fragment_indices.is_empty() {
            return;
        }
        let point_radius_base =
            (self.materials.point_spacing * FRAGMENT_TISSUE_POINT_RADIUS_SCALE).max(4.0);
        // Every pass moves the points, so each pass sorts them afresh.
        let mut point_grid = std::mem::take(&mut self.grid);
        point_grid.build_points(
            self.fragment_tissue_cell_size(),
            self.points
                .iter()
                .enumerate()
                .map(|(index, point)| (index, point.position)),
        );
        let mut candidate_points = Vec::new();

        for bone_index in fragment_indices {
            let mut bone = self.bones[bone_index];
            if !free_bone_fragment(bone) {
                continue;
            }

            let mut contact_count = 0;
            let mut strongest_depth: f64 = 0.0;
            let query_radius = bone.radius
                + point_radius_base * 1.12
                + if bone.splinter {
                    bone.radius * 0.22
                } else {
                    bone.radius * 0.08
                }
                + 1.0;
            point_grid.query(
                segment_aabb(bone.a, bone.b, query_radius),
                &mut candidate_points,
            );
            for &point_index in &candidate_points {
                // A broken piece lies in its own flesh
                // (`BoneSegment::lies_in_flesh_of`).
                if !bone.lies_in_flesh_of(&self.points[point_index]) {
                    continue;
                }
                if !self.consume_fragment_tissue_check() {
                    continue;
                }
                let point = self.points[point_index];
                // A loose piece of bone moves through flesh torn away.
                if point.pinned || !is_flesh(&self.flesh, point_index) {
                    continue;
                }

                let point_radius = point_radius_base
                    * if point.layer == TissueLayer::Skin {
                        0.92
                    } else {
                        1.12
                    };
                let target_distance = bone.radius
                    + point_radius
                    + if bone.splinter {
                        bone.radius * 0.22
                    } else {
                        bone.radius * 0.08
                    };
                let t = segment_t(point.position, bone.a, bone.b);
                let anchor = bone_point(bone, t);
                let delta = subtract(point.position, anchor);
                let distance_to_tissue = hypot(delta.x, delta.y);
                if distance_to_tissue >= target_distance {
                    continue;
                }

                let mut depth = target_distance - distance_to_tissue;
                let mut normal = normalized(
                    delta,
                    fragment_tissue_fallback_normal(bone, point.position, t),
                );
                // Flesh a blow drove across the bone since the substep began
                // still lies on the side it came from, and goes back there,
                // instead of shoving the bone out through the far side of the
                // limb.
                let along = subtract(bone.b, bone.a);
                let across = Vec2 {
                    x: -along.y,
                    y: along.x,
                };
                let before = subtract(point.previous, lerp(bone.previous_a, bone.previous_b, t));
                let before_t = segment_t(point.previous, bone.previous_a, bone.previous_b);
                if t > 0.0
                    && t < 1.0
                    && before_t > 0.0
                    && before_t < 1.0
                    && dot(before, across) * dot(delta, across) < 0.0
                {
                    let side = normalized(across, normal);
                    normal = if dot(before, side) > 0.0 {
                        side
                    } else {
                        scale(side, -1.0)
                    };
                    depth = target_distance + distance_to_tissue;
                }
                let contact = (depth / target_distance.max(1.0)).clamp(0.0, 1.0);
                let layer_resistance = if point.layer == TissueLayer::Skin {
                    1.34 - point.exposure.min(1.0) * 0.22
                } else {
                    0.92 + point.exposure.min(1.0) * 0.20
                };
                let sharp_slip = if bone.splinter { 0.78 } else { 1.0 };
                let correction = depth
                    * self.materials.fragment_repulsion_stiffness.max(0.1)
                    * FRAGMENT_TISSUE_RESISTANCE
                    * layer_resistance
                    * sharp_slip;
                // Bone and flesh part by their masses, as the solver moves
                // the ends of every constraint. Shared out in fixed parts, a
                // heavy piece of bone pushed off light flesh climbed through
                // it, and lifted a smashed arm with it.
                let bone_weight = bone.inverse_end_mass() * ((1.0 - t) * (1.0 - t) + t * t);
                let bone_share = bone_weight / (bone_weight + point.inverse_mass()).max(EPSILON);
                let point_share = 1.0 - bone_share;

                let previous_anchor = lerp(bone.previous_a, bone.previous_b, t);
                let bone_velocity = subtract(anchor, previous_anchor);
                let point_velocity = subtract(point.position, point.previous);
                let relative_velocity = subtract(bone_velocity, point_velocity);
                let tangent_velocity = subtract(
                    relative_velocity,
                    scale(normal, dot(relative_velocity, normal)),
                );
                let tissue_drag = clamp_magnitude(
                    tangent_velocity,
                    self.materials.point_spacing * 0.13 * contact,
                );

                let point_position = add(
                    add(point.position, scale(normal, correction * point_share)),
                    scale(
                        tissue_drag,
                        if point.layer == TissueLayer::Skin {
                            0.10
                        } else {
                            0.22
                        },
                    ),
                );
                self.points[point_index].position = point_position;
                self.points[point_index].previous = add(
                    point.previous,
                    scale(
                        tissue_drag,
                        if point.layer == TissueLayer::Skin {
                            0.04
                        } else {
                            0.10
                        },
                    ),
                );
                // Where the point began the substep moved: the soft
                // constraints' work kept for the substep no longer holds
                // (`soft::SoftReuse`).
                self.places_moved += 1;
                // A piece of bone pressing on the skin from inside tents it
                // but does not load it toward tearing; a sharp chip does.
                if point.layer == TissueLayer::Muscle || bone.splinter {
                    self.points[point_index].load = self.points[point_index].load.max(
                        depth * 68.0 * layer_resistance
                            + contact * self.materials.fragment_damage_impulse * 0.30,
                    );
                }
                if point.layer == TissueLayer::Muscle {
                    self.points[point_index].exposure = self.points[point_index].exposure.max(0.92);
                } else if bone.splinter {
                    // A broken bone pressing on the skin from inside tents it
                    // but leaves it whole; only a sharp chip, thrown off by a
                    // break far past the bone's strength, starts to open it.
                    // Most fractures stay closed: a fifth of those from bat
                    // blows were open (Bryant et al. 1992).
                    self.points[point_index].exposure =
                        self.points[point_index].exposure.max(0.48 + contact * 0.34);
                }

                apply_bone_anchor_delta(
                    &mut bone,
                    t,
                    -normal.x * correction * bone_share,
                    -normal.y * correction * bone_share,
                );
                damp_bone_velocity_against_contact(
                    &mut bone,
                    normal,
                    point_velocity,
                    (contact * FRAGMENT_TISSUE_NORMAL_DAMPING * layer_resistance).min(0.86),
                    (contact * FRAGMENT_TISSUE_TANGENTIAL_FRICTION * layer_resistance).min(0.62),
                );
                bone.angular_velocity *= (1.0
                    - contact * FRAGMENT_TISSUE_ANGULAR_FRICTION * layer_resistance)
                    .clamp(0.58, 1.0);
                bone.load = bone.load.max(self.points[point_index].load * 0.36);

                contact_count += 1;
                strongest_depth = strongest_depth.max(depth);
                self.debug.max_point_load =
                    self.debug.max_point_load.max(self.points[point_index].load);
                self.debug.max_fragment_depth = self.debug.max_fragment_depth.max(depth);
            }

            if contact_count > 0 {
                self.debug.fragment_contacts += contact_count.min(6);
                self.debug.max_fragment_depth = self.debug.max_fragment_depth.max(strongest_depth);
                self.debug.max_bone_angular_speed = self
                    .debug
                    .max_bone_angular_speed
                    .max(bone.angular_velocity.abs());
            }
            self.bones[bone_index] = bone;
        }
        self.grid = point_grid;
    }

    /// The box a bone or fragment fills, with room for the contact slop: what
    /// the fragment contact passes sort into their grids and search with.
    fn bone_contact_box(&self, bone: BoneSegment) -> Aabb {
        segment_aabb(
            bone.a,
            bone.b,
            bone.radius + self.materials.fragment_repulsion_slop + 1.0,
        )
    }

    fn solve_bone_fragment_bone_contacts(&mut self) {
        let fragment_indices = self.budgeted_fragment_indices();
        if fragment_indices.is_empty() {
            return;
        }
        let mut intact_grid = std::mem::take(&mut self.grid);
        intact_grid.build_boxes(
            self.fragment_bone_cell_size(),
            self.bones
                .iter()
                .enumerate()
                .filter(|(_, bone)| !free_bone_fragment(**bone))
                .map(|(index, bone)| (index, self.bone_contact_box(*bone))),
        );
        let mut candidates = Vec::new();
        for fragment_index in fragment_indices {
            let fragment = self.bones[fragment_index];
            if !free_bone_fragment(fragment) {
                continue;
            }
            intact_grid.query(self.bone_contact_box(fragment), &mut candidates);
            for &bone_index in &candidates {
                if bone_index == fragment_index {
                    continue;
                }
                let support = self.bones[bone_index];
                if free_bone_fragment(support) || !fragment.lies_with(&support) {
                    continue;
                }
                // The spine lies behind the trunk, behind whatever a blow to
                // the front breaks loose, as it lies out of the tools' reach.
                if support.kind == BoneKind::Spine || fragment.kind == BoneKind::Spine {
                    continue;
                }
                if !self.consume_fragment_bone_check() {
                    continue;
                }

                let closest = closest_segment_points(fragment.a, fragment.b, support.a, support.b);
                let target_distance =
                    fragment.radius + support.radius + self.materials.fragment_repulsion_slop;
                let normal = normalized(
                    subtract(closest.point_a, closest.point_b),
                    normalized(
                        subtract(
                            midpoint(fragment.a, fragment.b),
                            midpoint(support.a, support.b),
                        ),
                        Vec2 { x: 1.0, y: 0.0 },
                    ),
                );
                let velocity_fragment = bone_anchor_velocity(fragment, closest.t_a);
                let velocity_support = bone_anchor_velocity(support, closest.t_b);
                let relative_velocity = subtract(velocity_fragment, velocity_support);
                let normal_speed = dot(relative_velocity, normal);
                let tangent_velocity = subtract(relative_velocity, scale(normal, normal_speed));
                let dt = self.solver_dt.max(EPSILON);
                let closing_speed = (-normal_speed).max(0.0) / dt;
                let tangential_speed = hypot(tangent_velocity.x, tangent_velocity.y) / dt;
                let rest_speed = self.materials.fragment_bone_rest_speed.max(1.0);
                let resting_contact =
                    closing_speed < rest_speed && tangential_speed < rest_speed * 1.75;
                let penetration = target_distance - closest.distance;
                let contact_skin = self
                    .materials
                    .fragment_repulsion_slop
                    .mul_add(0.85, 0.25)
                    .clamp(0.25, 1.0);
                let use_resting_contact_skin = self.debug.impact <= EPSILON;
                if penetration <= 0.0
                    && (!use_resting_contact_skin
                        || !resting_contact
                        || closest.distance >= target_distance + contact_skin)
                {
                    continue;
                }
                let rest_factor = if resting_contact {
                    (1.0 - closing_speed / rest_speed).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let overlap = if penetration > 0.0 {
                    penetration
                } else {
                    ((target_distance + contact_skin - closest.distance) * 0.10).max(0.0)
                };
                let fragment_mass =
                    bone_contact_mass(fragment, if fragment.splinter { 0.35 } else { 1.0 });
                let support_mass = bone_contact_mass(support, 2.8);
                let inv_fragment = 1.0 / fragment_mass;
                let inv_support = if support.pinned {
                    0.0
                } else {
                    1.0 / support_mass
                };
                let inv_sum = inv_fragment + inv_support;
                if inv_sum <= EPSILON {
                    continue;
                }

                let correction = overlap
                    * (self.materials.fragment_repulsion_stiffness * 0.92
                        + self.materials.fragment_bone_rest_stiffness * rest_factor);
                let fragment_share = inv_fragment / inv_sum;
                let support_share = inv_support / inv_sum;
                self.apply_bone_anchor_delta_idx(
                    fragment_index,
                    closest.t_a,
                    normal.x * correction * fragment_share,
                    normal.y * correction * fragment_share,
                );
                self.apply_bone_anchor_delta_idx(
                    bone_index,
                    closest.t_b,
                    -normal.x * correction * support_share,
                    -normal.y * correction * support_share,
                );

                let contact = (overlap / target_distance.max(1.0)).clamp(0.0, 1.0);
                let normal_damping = (contact
                    * (self.materials.fragment_bone_normal_damping
                        + self.materials.fragment_bone_rest_friction * rest_factor * 0.62))
                    .min(0.78);
                let tangential_friction = (contact
                    * (self.materials.fragment_bone_tangential_friction
                        + self.materials.fragment_bone_rest_friction * rest_factor))
                    .min(0.54);
                if normal_damping > EPSILON || tangential_friction > EPSILON {
                    if let Some(bone) = self.bones.get_mut(fragment_index) {
                        damp_bone_velocity_against_contact(
                            bone,
                            scale(normal, -1.0),
                            velocity_support,
                            normal_damping,
                            tangential_friction,
                        );
                        bone.angular_velocity *= (1.0
                            - contact
                                * (self.materials.fragment_bone_angular_friction
                                    + self.materials.fragment_bone_rest_friction
                                        * rest_factor
                                        * 0.30))
                            .clamp(0.76, 1.0);
                    }
                    if !support.pinned {
                        if let Some(bone) = self.bones.get_mut(bone_index) {
                            damp_bone_velocity_against_contact(
                                bone,
                                normal,
                                velocity_fragment,
                                normal_damping * 0.45,
                                tangential_friction * 0.45,
                            );
                        }
                    }
                    self.debug.fragment_bone_damping_events += 1;
                }
                let contact_load = overlap * 84.0 + closing_speed * fragment.radius.max(1.0) * 0.24;

                self.bones[fragment_index].load =
                    self.bones[fragment_index].load.max(contact_load * 0.72);
                self.bones[bone_index].load = self.bones[bone_index].load.max(contact_load * 0.54);
                let fragment_bending =
                    contact_load * 0.72 * self.bending_share(fragment_index, closest.t_a);
                self.bones[fragment_index].bear_break_load(
                    fragment_bending,
                    closest.t_a,
                    Vec2::default(),
                    Actor::Bone(bone_index),
                );
                let support_bending =
                    contact_load * 0.54 * self.bending_share(bone_index, closest.t_b);
                self.bones[bone_index].bear_break_load(
                    support_bending,
                    closest.t_b,
                    Vec2::default(),
                    Actor::Bone(fragment_index),
                );
                self.debug.fragment_bone_contacts += 1;
                if resting_contact {
                    self.debug.fragment_bone_resting_contacts += 1;
                }
                self.debug.max_fragment_overlap = self.debug.max_fragment_overlap.max(overlap);
                self.debug.max_bone_load = self.debug.max_bone_load.max(
                    self.bones[fragment_index]
                        .load
                        .max(self.bones[bone_index].load),
                );
            }
        }
        self.grid = intact_grid;
    }

    /// Where a break's two pieces are hinged together (its fracture link),
    /// for each pair of pieces, the lower index first: the anchor along each
    /// and the gap the link keeps between them.
    fn breaks_between(&self) -> HashMap<(usize, usize), (f64, f64, f64)> {
        let mut breaks = HashMap::new();
        for joint in &self.bone_joints {
            if !joint.fracture_link || joint.a >= self.bones.len() || joint.b >= self.bones.len() {
                continue;
            }
            let gap = joint.post_fracture_rest.max(joint.rest);
            let at = if joint.a < joint.b {
                (joint.t_a, joint.t_b, gap)
            } else {
                (joint.t_b, joint.t_a, gap)
            };
            breaks.insert((joint.a.min(joint.b), joint.a.max(joint.b)), at);
        }
        breaks
    }

    /// Whether pieces `i` and `j` touch at `closest` (from `i` to `j`) at
    /// the break they were one bone across (`breaks_between`), where they do
    /// not collide: the hinge there holds them, as the periosteum and the
    /// muscle round a break do, and a contact at the break shoved them apart
    /// as hard as the hinge pulled them back, until it threw a piece out of
    /// the arm. Away from the break, folded onto each other, they collide.
    fn touch_at_their_break(
        &self,
        breaks: &HashMap<(usize, usize), (f64, f64, f64)>,
        i: usize,
        j: usize,
        closest: &SegmentClosestPoints,
    ) -> bool {
        let Some(&(t_low, t_high, gap)) = breaks.get(&(i.min(j), i.max(j))) else {
            return false;
        };
        let (bone_i, bone_j) = (self.bones[i], self.bones[j]);
        let (t_i, t_j) = if i < j {
            (t_low, t_high)
        } else {
            (t_high, t_low)
        };
        let reach = bone_i.radius + bone_j.radius + gap;
        distance(closest.point_a, bone_point(bone_i, t_i)) <= reach
            && distance(closest.point_b, bone_point(bone_j, t_j)) <= reach
    }

    fn solve_bone_fragment_repulsion(&mut self) {
        let fragment_indices = self.budgeted_fragment_indices();
        if fragment_indices.is_empty() {
            return;
        }
        let breaks = self.breaks_between();
        let mut fragment_grid = std::mem::take(&mut self.grid);
        fragment_grid.build_boxes(
            self.fragment_pair_cell_size(),
            fragment_indices
                .iter()
                .map(|&index| (index, self.bone_contact_box(self.bones[index]))),
        );
        let mut candidates = Vec::new();
        let mut seen_pairs = HashSet::new();
        for i in fragment_indices.iter().copied() {
            let a = self.bones[i];
            fragment_grid.query(self.bone_contact_box(a), &mut candidates);
            for &j in &candidates {
                if i == j {
                    continue;
                }
                let pair = if i < j { (i, j) } else { (j, i) };
                if !a.lies_with(&self.bones[j]) || !seen_pairs.insert(pair) {
                    continue;
                }
                if !self.consume_fragment_pair_check() {
                    continue;
                }
                let b = self.bones[j];
                let closest = closest_segment_points(a.a, a.b, b.a, b.b);
                let target_distance = a.radius + b.radius + self.materials.fragment_repulsion_slop;
                if closest.distance >= target_distance
                    || self.touch_at_their_break(&breaks, i, j, &closest)
                {
                    continue;
                }
                let normal = normalized(
                    subtract(closest.point_a, closest.point_b),
                    normalized(
                        subtract(midpoint(a.a, a.b), midpoint(b.a, b.b)),
                        normalized(
                            Vec2 {
                                x: -(a.b.y - a.a.y),
                                y: a.b.x - a.a.x,
                            },
                            Vec2 { x: 1.0, y: 0.0 },
                        ),
                    ),
                );
                let overlap = target_distance - closest.distance;
                let mass_a =
                    (a.rest_length * a.radius * a.radius * (if a.splinter { 0.35 } else { 1.0 }))
                        .max(1.0);
                let mass_b =
                    (b.rest_length * b.radius * b.radius * (if b.splinter { 0.35 } else { 1.0 }))
                        .max(1.0);
                let inv_mass_a = 1.0 / mass_a;
                let inv_mass_b = 1.0 / mass_b;
                let inv_sum = inv_mass_a + inv_mass_b;
                if inv_sum <= EPSILON {
                    continue;
                }
                let velocity_a = bone_anchor_velocity(a, closest.t_a);
                let velocity_b = bone_anchor_velocity(b, closest.t_b);
                let relative_velocity = subtract(velocity_a, velocity_b);
                let normal_speed = dot(relative_velocity, normal);
                let tangent_velocity = subtract(relative_velocity, scale(normal, normal_speed));
                let dt = self.solver_dt.max(EPSILON);
                let closing_speed = (-normal_speed).max(0.0) / dt;
                let tangential_speed = hypot(tangent_velocity.x, tangent_velocity.y) / dt;
                let rest_speed = self.materials.fragment_pair_rest_speed.max(1.0);
                let resting_contact =
                    closing_speed < rest_speed && tangential_speed < rest_speed * 1.65;
                let rest_factor = if resting_contact {
                    (1.0 - closing_speed / rest_speed).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let correction = overlap
                    * (self.materials.fragment_repulsion_stiffness
                        + self.materials.fragment_pair_rest_stiffness * rest_factor);
                let share_a = inv_mass_a / inv_sum;
                let share_b = inv_mass_b / inv_sum;
                // Overlapping pieces part without being thrown apart: the
                // push moves them, and as Box2D relaxes its contacts, gives
                // them no speed of its own. Resolved within one short
                // substep, an overlap would throw a chip at its depth over
                // the substep, thousands of px/s; the damping below still
                // takes the speed out of pieces closing on each other.
                if let Some(bone) = self.bones.get_mut(i) {
                    shift_bone_anchor(bone, closest.t_a, scale(normal, correction * share_a));
                }
                if let Some(bone) = self.bones.get_mut(j) {
                    shift_bone_anchor(bone, closest.t_b, scale(normal, -correction * share_b));
                }
                let contact = (overlap / target_distance.max(1.0)).clamp(0.0, 1.0);
                let normal_damping = (contact
                    * (self.materials.fragment_pair_normal_damping
                        + self.materials.fragment_pair_rest_friction * rest_factor * 0.65))
                    .min(0.82);
                let tangential_friction = (contact
                    * (self.materials.fragment_pair_tangential_friction
                        + self.materials.fragment_pair_rest_friction * rest_factor))
                    .min(0.62);
                if normal_damping > EPSILON || tangential_friction > EPSILON {
                    if let Some(bone) = self.bones.get_mut(i) {
                        damp_bone_velocity_against_contact(
                            bone,
                            scale(normal, -1.0),
                            velocity_b,
                            normal_damping,
                            tangential_friction,
                        );
                        bone.angular_velocity *= (1.0
                            - contact
                                * (self.materials.fragment_pair_angular_friction
                                    + self.materials.fragment_pair_rest_friction
                                        * rest_factor
                                        * 0.35))
                            .clamp(0.72, 1.0);
                    }
                    if let Some(bone) = self.bones.get_mut(j) {
                        damp_bone_velocity_against_contact(
                            bone,
                            normal,
                            velocity_a,
                            normal_damping,
                            tangential_friction,
                        );
                        bone.angular_velocity *= (1.0
                            - contact
                                * (self.materials.fragment_pair_angular_friction
                                    + self.materials.fragment_pair_rest_friction
                                        * rest_factor
                                        * 0.35))
                            .clamp(0.72, 1.0);
                    }
                    self.debug.fragment_pair_damping_events += 1;
                }
                if resting_contact {
                    self.debug.fragment_pair_resting_contacts += 1;
                }
                self.debug.fragment_pair_contacts += 1;
                self.debug.max_fragment_overlap = self.debug.max_fragment_overlap.max(overlap);
            }
        }
        self.grid = fragment_grid;
    }

    fn collide_bone_fragments(&mut self) {
        let fragment_indices = self.budgeted_fragment_indices();
        for i in fragment_indices {
            let bone = self.bones[i];
            if bone.pinned || (!bone.fractured && !bone.splinter) {
                continue;
            }
            if bone.broken_start || bone.splinter {
                self.process_fragment_tip(
                    i,
                    bone.a,
                    bone.previous_a,
                    bone.broken_start_normal,
                    bone.broken_start,
                );
            }
            let bone = self.bones[i];
            if bone.broken_end || bone.splinter {
                self.process_fragment_tip(
                    i,
                    bone.b,
                    bone.previous_b,
                    bone.broken_end_normal,
                    bone.broken_end,
                );
            }
        }
    }

    /// How far the flesh `bone` lies in moved this step within `radius` of
    /// `at`, on average, or `None` with none there.
    fn flesh_travel_near(&self, bone: &BoneSegment, at: Vec2, radius: f64) -> Option<Vec2> {
        let mut total = Vec2::default();
        let mut count = 0.0;
        for (index, point) in self.points.iter().enumerate() {
            if point.pinned
                || !bone.lies_in_flesh_of(point)
                || !is_flesh(&self.flesh, index)
                || distance(point.position, at) > radius
            {
                continue;
            }
            total = add(total, subtract(point.position, point.previous));
            count += 1.0;
        }
        (count > 0.0).then(|| scale(total, 1.0 / count))
    }

    fn process_fragment_tip(
        &mut self,
        bone_index: usize,
        tip: Vec2,
        previous_tip: Vec2,
        normal: Vec2,
        strong_tip: bool,
    ) {
        if bone_index >= self.bones.len() {
            return;
        }
        let bone = self.bones[bone_index];
        let radius = self
            .materials
            .fragment_contact_radius
            .max(bone.radius * (if strong_tip { 1.75 } else { 1.25 }));
        // A broken end damages flesh by moving through it: it must move, and
        // move against the flesh round it. A limb hanging limp carries its
        // broken pieces and their flesh alike, and judged by how fast its
        // pieces moved alone, it ground itself to pulp as it swung down;
        // just after a blow the flesh the tool drove still runs on past the
        // bone it left behind, which cuts nothing.
        let travel = subtract(tip, previous_tip);
        let through = self
            .flesh_travel_near(&bone, tip, radius)
            .map_or(travel, |flesh| subtract(travel, flesh));
        let speed = hypot(travel.x, travel.y).min(hypot(through.x, through.y))
            / self.materials.fixed_dt.max(EPSILON);
        let impulse =
            bone.load * 0.22 + speed * bone.radius * (if bone.splinter { 0.75 } else { 1.0 });
        if impulse < self.materials.fragment_damage_impulse * 0.34 {
            return;
        }
        self.debug.max_fragment_impulse = self.debug.max_fragment_impulse.max(impulse);
        let acted = self.acting(Actor::Bone(bone_index));
        let tip_normal = normalized(normal, Vec2 { x: 0.0, y: -1.0 });
        if bone.kind == BoneKind::Rib {
            self.puncture_organs_from_rib_tip(bone, tip, previous_tip, tip_normal, impulse, radius);
        }
        self.lacerate_vessels_from_fragment_tip(
            bone,
            tip,
            previous_tip,
            tip_normal,
            impulse,
            radius,
        );
        let mut torque_impulse = Vec2::default();
        let mut torque_weight = 0.0;
        let mut emissions = Vec::new();

        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned || !bone.lies_in_flesh_of(point) || !is_flesh(&self.flesh, index) {
                continue;
            }
            let delta = subtract(point.position, tip);
            let d = hypot(delta.x, delta.y);
            if d > radius || d <= EPSILON {
                continue;
            }
            let deep_tissue = point.layer == TissueLayer::Muscle
                || point.exposure > 0.20
                || impulse > self.materials.fragment_damage_impulse * 1.35;
            if !deep_tissue {
                continue;
            }
            let contact = 1.0 - d / radius;
            self.debug.max_fragment_depth = self.debug.max_fragment_depth.max(radius - d);
            let away = normalized(delta, tip_normal);
            let push =
                contact * self.materials.fragment_push * (if bone.splinter { 1.25 } else { 1.0 });
            point.position.x += (away.x * radius * 0.42 + tip_normal.x * radius * 0.18) * push;
            point.position.y += (away.y * radius * 0.42 + tip_normal.y * radius * 0.18) * push;
            point.load = point.load.max(impulse * contact * 0.46);
            point.exposure = point.exposure.max(if point.layer == TissueLayer::Muscle {
                1.0
            } else {
                0.86
            });
            self.stats.fragment_tissue_hits += 1;
            self.debug.fragment_contacts += 1;
            self.debug.max_point_load = self.debug.max_point_load.max(point.load);
            torque_impulse = add(
                torque_impulse,
                Vec2 {
                    x: -away.x * impulse * contact * 0.06 - tip_normal.x * impulse * contact * 0.02,
                    y: -away.y * impulse * contact * 0.06 - tip_normal.y * impulse * contact * 0.02,
                },
            );
            torque_weight += 1.0;
            if contact > 0.62 || impulse > self.materials.fragment_damage_impulse {
                emissions.push((
                    point.position,
                    Vec2 {
                        x: away.x + tip_normal.x * 0.45,
                        y: away.y + tip_normal.y * 0.45 - 0.15,
                    },
                    point.layer,
                    impulse,
                    if point.layer == TissueLayer::Muscle {
                        1.7
                    } else {
                        1.9
                    },
                    if point.layer == TissueLayer::Muscle {
                        0.72
                    } else {
                        0.56
                    },
                ));
            }
        }

        let mut spring_events = Vec::new();
        for i in 0..self.springs.len() {
            let spring = self.springs[i];
            if spring.broken {
                continue;
            }
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let mid = midpoint(a.position, b.position);
            let d = distance(mid, tip);
            if d > radius * 1.18 || !bone.lies_in_flesh_of(&a) {
                continue;
            }
            let contact = 1.0 - d / (radius * 1.18);
            // Only the pieces of a break that came out open, its chips
            // included, cut through the skin from inside. A closed break
            // leaves the skin whole, with any wedge it chipped: a piece that
            // pierced the skin would have made it an open one.
            let cuts_skin = bone.open_break;
            if spring.layer == TissueLayer::Skin
                && cuts_skin
                && (self.debug.fragment_skin_punctures as usize)
                    < self.materials.max_fragment_skin_punctures_per_step
            {
                let to_skin = normalized(subtract(mid, tip), tip_normal);
                let travel_dir = normalized(through, tip_normal);
                let tip_alignment = dot(tip_normal, to_skin).clamp(0.0, 1.0);
                let travel_alignment = dot(travel_dir, to_skin).clamp(0.0, 1.0);
                let exposed = a.exposure.max(b.exposure).clamp(0.0, 1.0);
                let puncture_drive = impulse
                    * contact
                    * (0.58 + tip_alignment * 0.24 + travel_alignment * 0.28)
                    * if bone.splinter { 1.14 } else { 1.0 };
                let puncture_threshold =
                    self.materials.fragment_skin_puncture_impulse * (1.0 - exposed * 0.18);
                if puncture_drive > puncture_threshold {
                    self.note(
                        EventKind::SkinPiercedByBone,
                        Subject::Spring(i),
                        mid,
                        None,
                        Measure::Load,
                        puncture_drive,
                        puncture_threshold,
                    );
                    self.break_spring(i);
                    self.spring_wear[i].stress = 1.0;
                    self.bump_point_exposure_load(spring.a, 1.0, puncture_drive * 0.42);
                    self.bump_point_exposure_load(spring.b, 1.0, puncture_drive * 0.42);
                    self.stats.broken_skin += 1;
                    self.stats.fragment_tissue_tears += 1;
                    self.stats.fragment_skin_punctures += 1;
                    self.debug.fragment_tears += 1;
                    self.debug.fragment_skin_punctures += 1;
                    spring_events.push((mid, TissueLayer::Skin, puncture_drive));
                    continue;
                }
            }
            // A piece of bone tears exposed muscle, but rips skin only when it
            // is driven out violently, as in an open fracture; a gently moving
            // piece does not saw a small split into a gaping wound.
            let reachable = spring.layer == TissueLayer::Muscle
                || (cuts_skin && impulse > self.materials.fragment_damage_impulse * 1.75);
            if !reachable {
                continue;
            }
            let threshold = self.spring_wear[i].tear_impulse
                * (if spring.layer == TissueLayer::Muscle {
                    0.46
                } else {
                    0.72
                });
            self.spring_wear[i].stress = self.spring_wear[i]
                .stress
                .max(impulse * contact / threshold.max(1.0));
            if impulse * contact <= threshold {
                continue;
            }
            self.note(
                EventKind::FleshTornByBone,
                Subject::Spring(i),
                mid,
                None,
                Measure::Load,
                impulse * contact,
                threshold,
            );
            self.break_spring(i);
            self.bump_point_exposure_load(spring.a, 1.0, impulse * contact * 0.35);
            self.bump_point_exposure_load(spring.b, 1.0, impulse * contact * 0.35);
            if spring.layer == TissueLayer::Skin {
                self.stats.broken_skin += 1;
            } else {
                self.stats.broken_muscle += 1;
            }
            self.stats.fragment_tissue_tears += 1;
            self.debug.fragment_tears += 1;
            spring_events.push((mid, spring.layer, impulse));
        }

        for i in 0..self.bone_attachments.len() {
            let attachment = self.bone_attachments[i];
            if attachment.broken || attachment.point >= self.points.len() {
                continue;
            }
            let point = self.points[attachment.point];
            let d = distance(point.position, tip);
            if d > radius * 1.12
                || !bone.lies_in_flesh_of(&point)
                || impulse < self.materials.bone_attachment_break_impulse * 0.38
            {
                continue;
            }
            self.bone_attachments[i].broken = true;
            self.bone_attachments[i].stress = self.bone_attachments[i]
                .stress
                .max(impulse / self.materials.bone_attachment_break_impulse.max(1.0));
            self.note(
                EventKind::MuscleOffBone,
                Subject::BoneTie(i),
                point.position,
                None,
                Measure::Load,
                impulse,
                self.materials.bone_attachment_break_impulse * 0.38,
            );
            self.bump_point_exposure_load(attachment.point, 0.95, impulse * 0.32);
            self.stats.broken_bone_attachments += 1;
            self.stats.fragment_tissue_tears += 1;
            self.debug.fragment_tears += 1;
            spring_events.push((point.position, TissueLayer::Muscle, impulse));
        }

        for i in 0..self.triangles.len() {
            let triangle = self.triangles[i];
            if triangle.failed || triangle.layer != TissueLayer::Muscle {
                continue;
            }
            let centroid = Vec2 {
                x: (self.points[triangle.a].position.x
                    + self.points[triangle.b].position.x
                    + self.points[triangle.c].position.x)
                    / 3.0,
                y: (self.points[triangle.a].position.y
                    + self.points[triangle.b].position.y
                    + self.points[triangle.c].position.y)
                    / 3.0,
            };
            let d = distance(centroid, tip);
            if d > radius * 1.28 || !bone.lies_in_flesh_of(&self.points[triangle.a]) {
                continue;
            }
            let contact = 1.0 - d / (radius * 1.28);
            self.triangles[i].damage =
                (self.triangles[i].damage + contact * impulse / 1800.0).min(1.35);
            if self.triangles[i].damage > 1.0 {
                self.triangles[i].failed = true;
                self.note(
                    EventKind::MusclePulped,
                    Subject::Triangle(i),
                    centroid,
                    None,
                    Measure::Damage,
                    self.triangles[i].damage,
                    1.0,
                );
                self.bump_point_exposure_load(triangle.a, 1.0, impulse * 0.12);
                self.bump_point_exposure_load(triangle.b, 1.0, impulse * 0.12);
                self.bump_point_exposure_load(triangle.c, 1.0, impulse * 0.12);
                self.stats.fragment_tissue_tears += 1;
                self.debug.fragment_tears += 1;
            }
        }

        if torque_weight > 0.0 {
            let mut bone = self.bones[bone_index];
            apply_bone_torque(
                &self.materials,
                &mut self.debug,
                &mut bone,
                tip,
                scale(torque_impulse, 1.0 / torque_weight),
            );
            self.bones[bone_index] = bone;
        }

        for (position, direction, layer, impulse, radius, depth) in emissions {
            self.bleed_fresh_injury(
                position,
                1 + (impulse / 1200.0).clamp(0.0, 4.0) as i32,
                if layer == TissueLayer::Muscle {
                    0.72
                } else {
                    0.92
                },
            );
            self.open_wound(
                position,
                direction,
                layer,
                impulse
                    / (if layer == TissueLayer::Muscle {
                        1500.0
                    } else {
                        1750.0
                    }),
                radius,
                depth,
            );
        }
        for (mid, layer, impulse) in spring_events {
            let direction = Vec2 {
                x: mid.x - tip.x + tip_normal.x * 0.5,
                y: mid.y - tip.y + tip_normal.y * 0.5 - 0.18,
            };
            self.bleed_fresh_injury(
                mid,
                if layer == TissueLayer::Skin { 4 } else { 3 },
                if layer == TissueLayer::Skin {
                    1.02
                } else {
                    0.82
                },
            );
            self.open_wound(
                mid,
                direction,
                layer,
                impulse
                    / (if layer == TissueLayer::Skin {
                        1450.0
                    } else {
                        1250.0
                    }),
                if layer == TissueLayer::Skin { 2.1 } else { 1.8 },
                if layer == TissueLayer::Skin {
                    0.62
                } else {
                    0.95
                },
            );
        }
        self.acting(acted);
    }

    /// Keeps every point and bone above the floor and inside the world's
    /// sides, a side-view fighter's sunken bones lifted with their flesh
    /// first (`lift_sunk_bones_with_flesh`).
    fn constrain_to_world(&mut self, width: f64, floor_y: f64) {
        let margin = WORLD_SIDE_MARGIN;
        // A hand or foot whose joint stands at its stop comes up with the
        // piece before the joint (`stopped_ends.rs`).
        self.lift_stopped_ends(floor_y);
        if self.materials.floor_lifts_flesh {
            self.lift_sunk_bones_with_flesh(floor_y);
        }
        if self.materials.sides_hold_flesh {
            self.hold_limbs_off_the_sides(width);
        }
        let mut push = self.floor_push.take();
        let mut flesh = self.flesh_on_floor.take();
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned {
                continue;
            }
            point.position.x = point.position.x.clamp(margin, width - margin);
            if point.position.y > floor_y {
                let lifted = point.mass * (point.position.y - floor_y);
                if let Some(pushed) = push.as_mut().and_then(|push| push.get_mut(index)) {
                    *pushed += lifted;
                }
                if let Some(flesh) = flesh.as_mut() {
                    flesh.add(index, lifted);
                }
            }
            point.position.y = point.position.y.min(floor_y);
        }
        self.floor_push = push;
        self.flesh_on_floor = flesh;
        for index in 0..self.bones.len() {
            let mut bone = self.bones[index];
            if bone.pinned {
                continue;
            }
            bone.a.x = bone.a.x.clamp(margin, width - margin);
            bone.b.x = bone.b.x.clamp(margin, width - margin);
            if free_bone_fragment(bone) {
                let contact_floor_y = floor_y - bone.radius.max(1.0);
                let (a_contact, a_resting) = constrain_fragment_endpoint_to_floor(
                    self.materials,
                    self.solver_dt,
                    &mut bone.a,
                    &mut bone.previous_a,
                    contact_floor_y,
                );
                let (b_contact, b_resting) = constrain_fragment_endpoint_to_floor(
                    self.materials,
                    self.solver_dt,
                    &mut bone.b,
                    &mut bone.previous_b,
                    contact_floor_y,
                );
                let contacts = usize::from(a_contact) + usize::from(b_contact);
                if contacts > 0 {
                    let resting = usize::from(a_resting) + usize::from(b_resting);
                    self.debug.fragment_floor_contacts += contacts as i32;
                    self.debug.fragment_floor_resting_contacts += resting as i32;
                    let angular_friction =
                        (self.materials.fragment_floor_angular_friction * contacts as f64 * 0.5)
                            .clamp(0.0, 0.48);
                    bone.angular_velocity *= 1.0 - angular_friction;
                    self.debug.max_bone_angular_speed = self
                        .debug
                        .max_bone_angular_speed
                        .max(bone.angular_velocity.abs());
                }
            } else {
                bone.a.y = bone.a.y.min(floor_y);
                bone.b.y = bone.b.y.min(floor_y);
            }
            self.bones[index] = bone;
        }
    }

    /// Lifts each side-view fighter's bone that sank below the floor back
    /// onto it with the flesh held to it (`floor_lifts_flesh`): each point
    /// by its share of the bone (`side_flesh`), as far as the bone's place
    /// beside it sank, as the joints and the clash move a fighter's bone
    /// with its flesh (`sides.rs`). Lifted alone, as the floor lifted every
    /// bone, a fighter that fell onto a folded leg, its knee and ankle
    /// forced past their ranges, had its shin turned into the floor each
    /// substep by the joints' held push and lifted back out of its flesh by
    /// the floor: within a fifth of a second all 43 of the shin's muscle
    /// ties tore, the ankle with them, and the bare bone lay on the floor,
    /// showing at the ankle. Each tried and dropped: a foot standing on the
    /// floor left to its own hold on its sole (`solve_foot_holds`), the
    /// ankle of that fall still tore, and a fighter shoved onto its back
    /// took 7.2 s to get up against 5.1; only the flesh above the bone
    /// lifted, the floor holding what lies under it, a shin was dragged out
    /// of its flesh as before.
    fn lift_sunk_bones_with_flesh(&mut self, floor_y: f64) {
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            if bone.pinned || free_bone_fragment(bone) || !self.side_fighter(bone.body as usize) {
                continue;
            }
            let sinks = [(bone.a.y - floor_y).max(0.0), (bone.b.y - floor_y).max(0.0)];
            if sinks == [0.0, 0.0] {
                continue;
            }
            for &(point, share) in self.side_flesh.get(index).map_or(&[][..], Vec::as_slice) {
                let at = self.points[point].position;
                let t = segment_t(at, bone.a, bone.b);
                let lift = sinks[0] * (1.0 - t) + sinks[1] * t;
                let lifted = self.points[point].mass * lift * share;
                if let Some(pushed) = self
                    .floor_push
                    .as_mut()
                    .and_then(|push| push.get_mut(point))
                {
                    *pushed += lifted;
                }
                if let Some(flesh) = self.flesh_on_floor.as_mut() {
                    flesh.add(point, lifted);
                }
                self.points[point].position.y -= lift * share;
            }
            self.bones[index].a.y -= sinks[0];
            self.bones[index].b.y -= sinks[1];
        }
    }

    /// Holds each bone of a side-view fighter's arms and legs off the world's
    /// sides by the flesh round it (`sides_hold_flesh`): an end that came
    /// nearer is pushed back out, the bone and its flesh moving and turning
    /// as one piece as the joints and the clash move them (`sides.rs`). A
    /// skull and a fist meet the sides at their own outlines
    /// (`shaped_bones.rs`); the trunk is stopped point by point.
    fn hold_limbs_off_the_sides(&mut self, width: f64) {
        let mut pushed = false;
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            let limb = matches!(
                bone.part,
                BonePart::UpperArm
                    | BonePart::Forearm
                    | BonePart::Thigh
                    | BonePart::Shin
                    | BonePart::Foot
            );
            if !limb
                || bone.pinned
                || bone.shape > 0
                || free_bone_fragment(bone)
                || !self.side_fighter(bone.body as usize)
            {
                continue;
            }
            let Some(piece) = self.bone_pieces.get(index).cloned().flatten() else {
                continue;
            };
            let keeps = WORLD_SIDE_MARGIN + bone.flesh;
            for (end, was) in [(0, bone.previous_a), (1, bone.previous_b)] {
                let x = [self.bones[index].a.x, self.bones[index].b.x][end];
                let back = x.max(keeps).min(width - keeps) - x;
                if back == 0.0 {
                    continue;
                }
                // How much of the way back is the piece moving, and how much
                // its turning about its middle, pushed at that end.
                let lever = subtract(was, piece.centre);
                let (moves, turns) = (1.0 / piece.mass, lever.y * lever.y / piece.inertia);
                let shift = back * moves / (moves + turns);
                let turn = -lever.y * back / piece.inertia / (moves + turns);
                self.move_piece(&piece, Vec2 { x: shift, y: 0.0 }, turn);
                pushed = true;
            }
        }
        if pushed {
            self.move_flesh_with_sides();
        }
    }

    fn update_exposure(&mut self) {
        for index in 0..self.attachments.len() {
            let attachment = self.attachments[index];
            if attachment.broken {
                // Skin come loose from the muscle under it is still whole, so
                // only a piece of bone driven out violently cuts through it.
                self.bump_point_exposure_load(attachment.skin_point, DETACHED_SKIN_EXPOSURE, 0.0);
                self.bump_point_exposure_load(attachment.muscle_point, 1.0, 0.0);
            }
        }
        for index in 0..self.springs.len() {
            let spring = self.springs[index];
            if spring.broken && spring.layer == TissueLayer::Skin {
                self.bump_point_exposure_load(spring.a, 0.85, 0.0);
                self.bump_point_exposure_load(spring.b, 0.85, 0.0);
            }
        }
    }

    fn update_triangle_damage(&mut self) {
        let mut rupture_events = Vec::new();
        for i in 0..self.triangles.len() {
            let triangle = self.triangles[i];
            if triangle.layer != TissueLayer::Muscle || triangle.failed {
                continue;
            }
            let a = self.points[triangle.a];
            let b = self.points[triangle.b];
            let c = self.points[triangle.c];
            let load = (a.load + b.load + c.load) / 3.0;
            let exposed = (a.exposure + b.exposure + c.exposure) / 3.0;
            let edge_fatigue = spring_fatigue(&self.spring_wear, triangle.edge_ab)
                .max(spring_fatigue(&self.spring_wear, triangle.edge_bc))
                .max(spring_fatigue(&self.spring_wear, triangle.edge_ca));
            let fiber_rupture_floor =
                if muscle_fiber_spring_broken(&self.springs, &self.spring_wear, triangle.edge_ab)
                    || muscle_fiber_spring_broken(
                        &self.springs,
                        &self.spring_wear,
                        triangle.edge_bc,
                    )
                    || muscle_fiber_spring_broken(
                        &self.springs,
                        &self.spring_wear,
                        triangle.edge_ca,
                    )
                {
                    self.materials.muscle_fiber_rupture_damage_floor
                } else {
                    0.0
                };
            let impulse_threshold =
                self.materials.muscle_exposed_tear_impulse + (1.0 - exposed) * 560.0;
            let load_damage = (load - impulse_threshold).max(0.0) / 1500.0;
            let fatigue_floor = edge_fatigue * 0.38;
            let damage = (triangle.damage * 0.996 + load_damage)
                .max(fatigue_floor)
                .max(fiber_rupture_floor)
                .min(1.35);
            self.triangles[i].damage = damage;
            if damage > 1.0 {
                self.triangles[i].failed = true;
                self.note(
                    EventKind::MusclePulped,
                    Subject::Triangle(i),
                    Vec2 {
                        x: (a.position.x + b.position.x + c.position.x) / 3.0,
                        y: (a.position.y + b.position.y + c.position.y) / 3.0,
                    },
                    None,
                    Measure::Damage,
                    damage,
                    1.0,
                );
                let rupture_drive = load
                    .max(edge_fatigue * self.materials.tissue_fatigue_load_threshold * 1.25)
                    .max(damage * self.materials.muscle_crush_rupture_load_threshold);
                let should_bleed = rupture_events.len()
                    < self.materials.max_muscle_crush_ruptures_per_step
                    && rupture_drive >= self.materials.muscle_crush_rupture_load_threshold
                    && damage >= self.materials.muscle_crush_rupture_damage_threshold;
                if should_bleed {
                    let centroid = Vec2 {
                        x: (a.position.x + b.position.x + c.position.x) / 3.0,
                        y: (a.position.y + b.position.y + c.position.y) / 3.0,
                    };
                    let ab = subtract(b.position, a.position);
                    let ac = subtract(c.position, a.position);
                    let raw_normal = normalized(
                        Vec2 {
                            x: -(ab.y + ac.y * 0.45),
                            y: ab.x + ac.x * 0.45 - 0.35,
                        },
                        Vec2 { x: 0.0, y: -1.0 },
                    );
                    rupture_events.push((centroid, raw_normal, rupture_drive, damage));
                }
            }
        }

        for (position, normal, load, damage) in rupture_events {
            self.bleed_fresh_injury(
                position,
                2 + (load / 1200.0).clamp(0.0, 5.0) as i32,
                0.76 + damage.min(1.35) * 0.18,
            );
            self.open_wound(
                position,
                normal,
                TissueLayer::Muscle,
                load / 1450.0,
                1.95,
                0.88,
            );
            self.stats.muscle_crush_ruptures += 1;
            self.debug.muscle_crush_ruptures += 1;
        }
    }

    fn fracture_bone(
        &mut self,
        bone_index: usize,
        fracture_t: f64,
        impulse_normal: Vec2,
        impulse: f64,
    ) {
        if bone_index >= self.bones.len() {
            return;
        }
        let candidate = self.bones[bone_index];
        if !self.can_fracture_bone_shape(candidate) {
            return;
        }
        if !self.fracture_budget_allows(candidate) {
            self.debug.fracture_budget_blocks += 1;
            return;
        }
        let old = self.bones[bone_index];
        let delta = subtract(old.b, old.a);
        let len = hypot(delta.x, delta.y).max(EPSILON);
        let material_min_piece = if old.kind == BoneKind::Rib {
            self.materials.min_rib_fragment_length
        } else {
            self.materials.min_bone_fragment_length
        };
        let minimum_piece_length = material_min_piece.max(old.radius * 3.2);
        let min_break_t = (minimum_piece_length / len).clamp(0.18, 0.46);
        if min_break_t >= 0.5 {
            return;
        }
        let dir = scale(delta, 1.0 / len);
        // Across the bone, on its left as the body was built and tuned, and
        // on its right in a body built as its mirror image, so a fighter's
        // mirror image breaks as its mirror image would: taken always on the
        // bone's left, it broke unlike the fighter it mirrored.
        let side = if self
            .bodies
            .get(old.body as usize)
            .is_some_and(|state| state.mirrored)
        {
            -1.0
        } else {
            1.0
        };
        let base_normal = Vec2 {
            x: -dir.y * side,
            y: dir.x * side,
        };
        let contact_normal = normalized(impulse_normal, base_normal);
        let normal = normalized(
            Vec2 {
                x: base_normal.x * 0.35 + contact_normal.x * 0.65,
                y: base_normal.y * 0.35 + contact_normal.y * 0.65,
            },
            base_normal,
        );
        let break_t = fracture_t.clamp(min_break_t, 1.0 - min_break_t);
        let crack = lerp(old.a, old.b, break_t);
        let previous_crack = lerp(old.previous_a, old.previous_b, break_t);
        let home_crack = lerp(old.home_a, old.home_b, break_t);
        let raw_overload =
            (impulse.max(old.break_load) - old.fracture_impulse) / old.fracture_impulse.max(1.0);
        let overload = raw_overload.clamp(0.0, 1.4);
        let butterfly = self.breaks_out_butterfly(&old, raw_overload, impulse_normal);
        let share = &mut self.debug.part_break_share[old.part.index()];
        *share = share.max(raw_overload + 1.0);
        // An ordinary break barely shifts its ends; only a break far past the
        // bone's strength throws the pieces apart and chips off a splinter.
        let open = raw_overload
            >= self.materials.open_fracture_overload
                * tool_profile(self.debug.tool).open_fracture_scale;
        let violence = if open {
            1.0
        } else {
            0.2 + 0.4 * overload / self.materials.open_fracture_overload.max(EPSILON)
        };
        let gap = (5.0_f64.max(old.radius * (0.75 + overload * 0.25))).min(len * 0.10)
            * violence.max(0.5);
        let snap = (5.5_f64.max(old.radius * (1.05 + overload * 0.42))).min(len * 0.09) * violence;
        let shear = (2.5_f64.max(old.radius * 0.42)).min(len * 0.035);
        let recoil = snap * (2.1 + overload * 0.8);
        // A closed bending break folds the bone away from the blow, both
        // broken ends driven the way it went; one far past the bone's
        // strength throws the pieces apart across the break, one each way.
        let back = if open { -1.0 } else { 1.0 };
        let left_cap = Vec2 {
            x: crack.x - dir.x * gap * 0.5 + normal.x * snap * back - dir.x * shear,
            y: crack.y - dir.y * gap * 0.5 + normal.y * snap * back - dir.y * shear,
        };
        let right_cap = Vec2 {
            x: crack.x + dir.x * gap * 0.5 + normal.x * snap + dir.x * shear,
            y: crack.y + dir.y * gap * 0.5 + normal.y * snap + dir.y * shear,
        };
        let spin_sign = if cross(dir, normal) >= 0.0 { 1.0 } else { -1.0 };
        let fracture_spin = ((impulse.max(old.load) / old.fracture_impulse.max(1.0))
            * self.materials.fracture_spin_scale
            * (0.55 + (break_t - 0.5).abs() * 1.9)
            * violence)
            .clamp(0.0, 16.0);

        let secondary_fracture_impulse = old.fracture_impulse
            * self
                .materials
                .secondary_bone_fracture_impulse_scale
                .clamp(0.45, 1.10);

        let mut first = old;
        first.open_break = old.open_break || open;
        first.a = Vec2 {
            x: old.a.x + normal.x * snap * 0.18 * back,
            y: old.a.y + normal.y * snap * 0.18 * back,
        };
        first.b = left_cap;
        first.previous_a = Vec2 {
            x: old.previous_a.x - normal.x * recoil * 0.20 * back,
            y: old.previous_a.y - normal.y * recoil * 0.20 * back,
        };
        first.previous_b = Vec2 {
            x: previous_crack.x - normal.x * recoil * back + dir.x * shear * 0.7,
            y: previous_crack.y - normal.y * recoil * back + dir.y * shear * 0.7,
        };
        first.home_b = Vec2 {
            x: home_crack.x - dir.x * gap * 0.5 - normal.x * snap * 0.35,
            y: home_crack.y - dir.y * gap * 0.5 - normal.y * snap * 0.35,
        };
        first.rest_length = distance(first.a, first.b).max(EPSILON);
        first.fractured = true;
        first.broken_end = true;
        first.broken_end_normal = if butterfly {
            bending::butterfly_cap(normal, dir, 1.0)
        } else {
            normal
        };
        first.fracture_generation += 1;
        first.fracture_impulse = secondary_fracture_impulse;
        let cover_break = old.cover_from + (old.cover_to - old.cover_from) * break_t;
        first.cover_to = cover_break;
        first.load = old.load * 0.28;
        first.break_load = old.break_load * 0.28;
        first.break_t = 0.5;
        first.angular_velocity = (first.angular_velocity
            - spin_sign * fracture_spin * (1.0 - break_t) * back)
            .clamp(-36.0, 36.0);
        first.mass = old.mass * break_t;
        let kick_share = self.kick_share();
        let travel_a = subtract(old.a, old.previous_a);
        let travel_b = subtract(old.b, old.previous_b);
        let travel_crack = lerp(travel_a, travel_b, break_t);
        scale_kick(&mut first, travel_a, travel_crack, kick_share);
        self.bones[bone_index] = first;

        let mut second = BoneSegment {
            kind: old.kind,
            part: old.part,
            a: right_cap,
            b: Vec2 {
                x: old.b.x + normal.x * snap * 0.18,
                y: old.b.y + normal.y * snap * 0.18,
            },
            previous_a: Vec2 {
                x: previous_crack.x - normal.x * recoil - dir.x * shear * 0.7,
                y: previous_crack.y - normal.y * recoil - dir.y * shear * 0.7,
            },
            previous_b: Vec2 {
                x: old.previous_b.x - normal.x * recoil * 0.20,
                y: old.previous_b.y - normal.y * recoil * 0.20,
            },
            home_a: Vec2 {
                x: home_crack.x + dir.x * gap * 0.5 + normal.x * snap * 0.35,
                y: home_crack.y + dir.y * gap * 0.5 + normal.y * snap * 0.35,
            },
            home_b: old.home_b,
            radius: old.radius,
            rest_length: 1.0,
            fracture_impulse: secondary_fracture_impulse,
            load: old.load * 0.28,
            break_load: old.break_load * 0.28,
            fractured: true,
            broken_start: true,
            broken_start_normal: if butterfly {
                bending::butterfly_cap(normal, dir, -1.0)
            } else {
                normal
            },
            fracture_generation: first.fracture_generation,
            open_break: first.open_break,
            pinned: old.pinned,
            limb: old.limb,
            body: old.body,
            sheet: old.sheet,
            cover: old.cover,
            cover_from: cover_break,
            cover_to: old.cover_to,
            ..BoneSegment::default()
        };
        second.rest_length = distance(second.a, second.b).max(EPSILON);
        second.angular_velocity = (first.angular_velocity
            - spin_sign * fracture_spin * (0.65 + break_t))
            .clamp(-36.0, 36.0);
        second.mass = old.mass * (1.0 - break_t);
        scale_kick(&mut second, travel_crack, travel_b, kick_share);
        let second_index = self.bones.len();
        self.bones.push(second);

        self.note(
            if open {
                EventKind::BoneBrokenOpen
            } else {
                EventKind::BoneBroken
            },
            Subject::Bone(bone_index),
            crack,
            Some(old.break_by),
            Measure::Strength,
            raw_overload + 1.0,
            1.0,
        );
        // What the break does to the flesh and joints around it, it does.
        let acted = self.acting(Actor::Bone(bone_index));
        let fracture_bruise_load = self.materials.contusion_load_threshold * 1.6;
        for (tie, attachment) in self.bone_attachments.iter_mut().enumerate() {
            if attachment.bone != bone_index || attachment.broken {
                continue;
            }
            let original_t = attachment.t;
            // A closed break tears the muscle off the bone right around the
            // crack, about as far as the bone is wide; one driven out through
            // the skin tears it off further.
            let detach_zone = if open {
                (0.11 + overload * 0.05 + old.radius / len.max(1.0) * 1.5).clamp(0.10, 0.22)
            } else {
                (old.radius * 2.0 / len.max(1.0)).clamp(0.04, 0.10)
            };
            if (original_t - break_t).abs() <= detach_zone {
                attachment.broken = true;
                attachment.stress = 1.0 + overload;
                // The flesh around a break is bruised, not torn open: most
                // fractures stay closed unless a fragment cuts its way out.
                if attachment.point < self.points.len() {
                    self.points[attachment.point].exposure =
                        self.points[attachment.point].exposure.max(0.55);
                    self.points[attachment.point].load = self.points[attachment.point]
                        .load
                        .max((old.load * 0.35).min(fracture_bruise_load));
                }
                self.stats.broken_bone_attachments += 1;
                Journal::note(
                    &mut self.journal,
                    EventKind::MuscleOffBone,
                    Subject::BoneTie(tie),
                    self.points
                        .get(attachment.point)
                        .map_or(crack, |point| point.position),
                    None,
                    Measure::None,
                    0.0,
                    0.0,
                );
                continue;
            }
            if original_t < break_t {
                attachment.t = (original_t / break_t.max(0.05)).clamp(0.0, 1.0);
            } else {
                attachment.bone = second_index;
                attachment.t = ((original_t - break_t) / (1.0 - break_t).max(0.05)).clamp(0.0, 1.0);
            }
            if attachment.point < self.points.len() {
                let piece = self.bones[attachment.bone];
                let point = self.points[attachment.point].position;
                let anchor = bone_point(piece, attachment.t);
                attachment.offset = subtract(point, anchor);
                attachment.rest = distance(point, anchor).max(1.0);
                (attachment.along, attachment.across) = bone_tie_frame(&piece, attachment.t, point);
                attachment.impulse = Vec2::default();
            }
        }

        for (index, joint) in self.bone_joints.iter_mut().enumerate() {
            if joint.broken {
                continue;
            }
            let mut affected = false;
            remap_joint_end(
                &mut joint.a,
                &mut joint.t_a,
                bone_index,
                second_index,
                break_t,
                old.radius,
                len,
                overload,
                &mut joint.broken,
                &mut affected,
            );
            remap_joint_end(
                &mut joint.b,
                &mut joint.t_b,
                bone_index,
                second_index,
                break_t,
                old.radius,
                len,
                overload,
                &mut joint.broken,
                &mut affected,
            );
            if joint.broken {
                joint.stress = 1.0 + overload;
                self.stats.broken_bone_joints += 1;
                Journal::note(
                    &mut self.journal,
                    EventKind::JointTorn,
                    Subject::Joint(index),
                    crack,
                    None,
                    Measure::None,
                    0.0,
                    0.0,
                );
            }
            if affected && joint.a < self.bones.len() && joint.b < self.bones.len() {
                joint.torque_stress = 0.0;
                // A broken bone holds nothing up: the muscles across its
                // joints let go, and the limb beyond drops. The pull the
                // joint carried was for the whole bone, not its lighter piece.
                joint.drive_impulse = 0.0;
                joint.impulse = 0.0;
                joint.hold_impulse = Vec2::default();
                joint.angular_impulse = 0.0;
                // A break at the joint tore it apart, and what is left of it
                // holds the pieces loosely. A break along the bone leaves the
                // joint at its end whole, as a broken forearm leaves the
                // elbow: it joins the piece that carries that end, at the
                // same place and angle, so nothing about it changes.
                if joint.broken {
                    joint.post_fracture_limited = true;
                    joint.post_fracture_rest = distance(
                        bone_point(self.bones[joint.a], joint.t_a),
                        bone_point(self.bones[joint.b], joint.t_b),
                    )
                    .max(1.0);
                    joint.post_fracture_rest_angle = wrap_angle(
                        bone_angle(self.bones[joint.b]) - bone_angle(self.bones[joint.a]),
                    );
                }
            }
        }
        self.split_stance_at_break(bone_index, second_index, break_t);
        self.split_tendons_at_break(bone_index, second_index, break_t);
        self.let_go_of_broken_limb(old.body as usize, old.limb, old.part);
        // The periosteum and the muscle round a break hold its pieces
        // together: they bend and shift at the break but do not come apart.
        // Once the body stood free of the pins that held each piece near
        // where it was built, a broken arm hanging limp scattered its pieces
        // through flesh the blow had torn.
        if let Some(link) = self.add_bone_joint(
            bone_index,
            1.0,
            second_index,
            0.0,
            -FRACTURE_LINK_ANGLE,
            FRACTURE_LINK_ANGLE,
        ) {
            let joint = &mut self.bone_joints[link];
            joint.post_fracture_limited = true;
            joint.post_fracture_rest = joint.rest;
            joint.post_fracture_rest_angle = joint.rest_angle;
            joint.fracture_link = true;
        }

        self.debug.max_bone_angular_speed = self.debug.max_bone_angular_speed.max(
            first
                .angular_velocity
                .abs()
                .max(second.angular_velocity.abs()),
        );
        let blood_direction = Vec2 {
            x: normal.x + dir.x * 0.28,
            y: normal.y + dir.y * 0.28 - 0.30,
        };
        let load = impulse.max(old.load);
        if open {
            self.stats.open_fractures += 1;
        }
        // Chips break off once the break has torn the flesh around it, so
        // the flesh left there is what holds them; they come out open or
        // closed as their break did.
        let old = BoneSegment {
            open_break: old.open_break || open,
            ..old
        };
        if !open {
            self.bruise_tissue_around_fracture(&old, crack, old.radius, load);
            self.count_fracture(old.body as usize, old.part, old.kind, load);
            if butterfly {
                self.chip_butterfly(&old, crack, previous_crack, home_crack, dir, normal);
            }
            self.acting(acted);
            return;
        }

        self.bleed_fresh_injury(crack, 10 + (load / 720.0).clamp(0.0, 16.0) as i32, 1.28);
        self.open_wound(
            crack,
            blood_direction,
            TissueLayer::Muscle,
            load / 980.0,
            2.9,
            1.18,
        );
        self.open_bone_marrow_wound(
            bone_index,
            1.0,
            add(blood_direction, scale(dir, -0.35)),
            load / 1780.0,
            2.15,
            1.05,
        );
        self.open_bone_marrow_wound(
            second_index,
            0.0,
            add(blood_direction, scale(dir, 0.35)),
            load / 1780.0,
            2.15,
            1.05,
        );
        // Scaled to the bone, so an open break in a thin shin or forearm tears
        // out around the bone instead of through the whole limb.
        self.damage_tissue_around_fracture(&old, crack, old.radius * 1.6 + overload * 3.0, load);
        self.count_fracture(old.body as usize, old.part, old.kind, load);
        self.chip_splinter(
            &old,
            crack,
            home_crack,
            dir,
            normal,
            snap,
            recoil,
            spin_sign * fracture_spin,
        );
        if butterfly {
            self.chip_butterfly(&old, crack, previous_crack, home_crack, dir, normal);
        }
        self.acting(acted);
    }

    /// A violent break also chips a splinter that flies out from the crack.
    #[allow(clippy::too_many_arguments)]
    fn chip_splinter(
        &mut self,
        old: &BoneSegment,
        crack: Vec2,
        home_crack: Vec2,
        dir: Vec2,
        normal: Vec2,
        snap: f64,
        recoil: f64,
        spin: f64,
    ) {
        let len = distance(old.a, old.b).max(EPSILON);
        let chip_length = (old.radius * 1.8).max(8.0).min(len * 0.13);
        let mut splinter = BoneSegment {
            kind: old.kind,
            part: old.part,
            limb: old.limb,
            body: old.body,
            sheet: old.sheet,
            a: Vec2 {
                x: crack.x - dir.x * chip_length * 0.45 + normal.x * snap * 0.35,
                y: crack.y - dir.y * chip_length * 0.45 + normal.y * snap * 0.35,
            },
            b: Vec2 {
                x: crack.x + dir.x * chip_length * 0.55 + normal.x * snap * 1.35,
                y: crack.y + dir.y * chip_length * 0.55 + normal.y * snap * 1.35,
            },
            radius: (old.radius * 0.42).max(2.5),
            fracture_impulse: old.fracture_impulse,
            load: old.load * 0.5,
            fractured: true,
            broken_start: true,
            broken_end: true,
            broken_start_normal: normal,
            broken_end_normal: normal,
            fracture_generation: self.materials.max_bone_fracture_depth,
            splinter: true,
            open_break: old.open_break,
            angular_velocity: (spin * 1.65).clamp(-42.0, 42.0),
            ..BoneSegment::default()
        };
        splinter.previous_a = Vec2 {
            x: splinter.a.x - normal.x * recoil * 0.55,
            y: splinter.a.y - normal.y * recoil * 0.55,
        };
        splinter.previous_b = Vec2 {
            x: splinter.b.x - normal.x * recoil * 0.55,
            y: splinter.b.y - normal.y * recoil * 0.55,
        };
        splinter.home_a = Vec2 {
            x: home_crack.x - dir.x * chip_length * 0.45 + normal.x * snap * 0.2,
            y: home_crack.y - dir.y * chip_length * 0.45 + normal.y * snap * 0.2,
        };
        splinter.home_b = Vec2 {
            x: home_crack.x + dir.x * chip_length * 0.55 + normal.x * snap * 0.2,
            y: home_crack.y + dir.y * chip_length * 0.55 + normal.y * snap * 0.2,
        };
        splinter.rest_length = distance(splinter.a, splinter.b).max(EPSILON);
        splinter.mass = piece_mass(old, chip_length, splinter.radius);
        scale_kick(
            &mut splinter,
            Vec2::default(),
            Vec2::default(),
            self.kick_share(),
        );
        self.debug.max_bone_angular_speed = self
            .debug
            .max_bone_angular_speed
            .max(splinter.angular_velocity.abs());
        self.bones.push(splinter);
        self.note(
            EventKind::ChipBrokenOff,
            Subject::Bone(self.bones.len() - 1),
            midpoint(splinter.a, splinter.b),
            None,
            Measure::None,
            0.0,
            0.0,
        );
        self.hold_piece_in_flesh(self.bones.len() - 1);
    }

    /// Holds a piece just broken off a bone in the flesh around it, as a real
    /// fragment stays in the limb (a segment thrown clear is rare, from
    /// high-energy crashes; Hu et al. 2024): the muscle points nearest it that
    /// are still flesh are attached to it where they lie along it. Torn far
    /// enough, they let it go as other attachments do.
    /// How much of a step's motion a kick given now makes: within a substep
    /// a velocity spans only the substep.
    pub(super) fn kick_share(&self) -> f64 {
        (self.solver_dt / self.materials.fixed_dt.max(EPSILON)).clamp(0.0, 1.0)
    }

    pub(super) fn hold_piece_in_flesh(&mut self, bone_index: usize) {
        let Some(&bone) = self.bones.get(bone_index) else {
            return;
        };
        let reach = self.materials.point_spacing * PIECE_HOLD_REACH;
        // The flesh as it is now: a break tears what lies round it mid-step.
        let flesh = self.flesh_points();
        // Flesh that keeps its place on a chip's own bone holds it before
        // other flesh about as near, which counts a point spacing farther, so
        // the chip moves with its own limb: held by the nearest flesh
        // whatever bone it lay on, a forearm's chip beside the elbow was left
        // in the gap between forearm and upper arm as the elbow opened. The
        // larger pieces keep the nearest flesh: held by their own bone's
        // flesh, the pieces of a smashed arm were dragged out after it.
        let on_own_bone = |index: usize| {
            let binding = self.point_holds[index].posture;
            let slot = usize::from(binding.weights[1] > binding.weights[0]);
            self.bones
                .get(binding.bones[slot])
                .is_some_and(|own| own.part == bone.part && own.limb == bone.limb)
        };
        let near_flesh = |crushed: bool| {
            let mut near = Vec::new();
            for (index, point) in self.points.iter().enumerate() {
                if point.layer != TissueLayer::Muscle || point.is_ghost() || flesh[index] == crushed
                {
                    continue;
                }
                let t = segment_t(point.position, bone.a, bone.b);
                let gap = distance(point.position, bone_point(bone, t));
                if gap <= reach {
                    let elsewhere = if !bone.splinter || on_own_bone(index) {
                        0.0
                    } else {
                        self.materials.point_spacing
                    };
                    near.push((gap + elsewhere, index, t));
                }
            }
            near.sort_by(|a: &(f64, usize, f64), b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            near
        };
        let mut near = near_flesh(false);
        // A piece lying where all the flesh is crushed is held by the crushed
        // flesh, as pulp still holds the chips of a smashed bone; it would
        // otherwise drop out of a limb raised in the guard.
        let crushed = near.is_empty();
        if crushed {
            near = near_flesh(true);
        }
        // Holds this piece lost before make room for the new ones, so a piece
        // held again and again does not lengthen the list.
        let spent: Vec<usize> = (0..self.bone_attachments.len())
            .filter(|&index| {
                let hold = self.bone_attachments[index];
                hold.bone == bone_index && hold.holds_piece && hold.broken
            })
            .take(PIECE_HOLD_POINTS)
            .collect();
        for (n, &(_, point, t)) in near.iter().take(PIECE_HOLD_POINTS).enumerate() {
            self.add_bone_attachment(point, bone_index, t);
            let Some(mut hold) = self.bone_attachments.pop() else {
                continue;
            };
            hold.holds_piece = true;
            hold.in_crushed_flesh = crushed;
            match spent.get(n) {
                Some(&slot) => self.bone_attachments[slot] = hold,
                None => self.bone_attachments.push(hold),
            }
        }
    }

    /// Every piece of broken bone that nothing holds any more, such as a half
    /// whose muscle anchors all tore at the break, is held by the flesh around
    /// it, as a real fragment stays in the limb (`hold_piece_in_flesh`); one
    /// lying where the flesh is torn away stays loose until flesh is near.
    fn hold_loose_pieces(&mut self) {
        let mut held = vec![false; self.bones.len()];
        for attachment in &self.bone_attachments {
            if !attachment.broken && attachment.bone < held.len() {
                held[attachment.bone] = true;
            }
        }
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            if !held[index] && !bone.pinned && (bone.fractured || bone.splinter) {
                self.hold_piece_in_flesh(index);
            }
        }
    }

    /// A fiber of skin from point `point` has torn or been cut: counted for
    /// the world and for the body it belongs to.
    fn count_skin_tear(&mut self, point: usize) {
        let body = self
            .points
            .get(point)
            .map_or(0, |point| point.body as usize);
        if let Some(state) = self.bodies.get_mut(body) {
            state.skin_tears += 1;
        }
        self.stats.broken_skin += 1;
    }

    fn count_fracture(&mut self, body: usize, part: BonePart, kind: BoneKind, load: f64) {
        if let Some(state) = self.bodies.get_mut(body) {
            state.fractures[part.index()] += 1;
        }
        self.stats.fractured_bones += 1;
        self.debug.fractures += 1;
        self.debug.part_fractures[part.index()] += 1;
        if kind == BoneKind::Rib {
            self.stats.fractured_ribs += 1;
            self.debug.rib_fractures += 1;
        }
        self.debug.last_fracture_impulse = self.debug.last_fracture_impulse.max(load);
    }

    /// A closed fracture of `bone`: the bone ends tear the muscle right at
    /// the break and bruise the flesh around it, the flesh the bone lies in
    /// (`BoneSegment::lies_in_flesh_of`), while the skin and the bleeding
    /// stay inside.
    fn bruise_tissue_around_fracture(
        &mut self,
        bone: &BoneSegment,
        center: Vec2,
        bone_radius: f64,
        load: f64,
    ) {
        let tear_radius = bone_radius * 1.5;
        let bruise_radius = (bone_radius * 3.8).max(24.0);
        let bruise_load = self.materials.contusion_load_threshold * 1.6;
        for i in 0..self.springs.len() {
            let spring = self.springs[i];
            if spring.broken
                || spring.layer != TissueLayer::Muscle
                || !bone.lies_in_flesh_of(&self.points[spring.a])
            {
                continue;
            }
            let a = self.points[spring.a].position;
            let b = self.points[spring.b].position;
            if distance_to_segment(center, a, b) > tear_radius {
                continue;
            }
            self.break_spring(i);
            self.spring_wear[i].stress = 1.0;
            self.stats.broken_muscle += 1;
            if self.spring_wear[i].fiber {
                self.stats.muscle_fiber_tears += 1;
                self.debug.muscle_fiber_tears += 1;
            }
            self.note(
                EventKind::MuscleTorn,
                Subject::Spring(i),
                midpoint(a, b),
                None,
                Measure::None,
                0.0,
                0.0,
            );
        }
        let severity = (load / self.materials.bone_fracture_impulse.max(1.0)).clamp(0.5, 2.0);
        for (index, point) in self.points.iter_mut().enumerate() {
            let d = distance(point.position, center);
            if d > bruise_radius || !bone.lies_in_flesh_of(point) {
                continue;
            }
            let falloff = 1.0 - d / bruise_radius;
            let bruise = bruise_load * falloff * severity;
            // The skin over a closed break bruises but stays whole, so only
            // the muscle around it takes the load that tears tissue.
            if point.layer == TissueLayer::Muscle {
                point.load = point.load.max(bruise.min(bruise_load));
            }
            if apply_point_contusion(point, self.materials, bruise, 1.0) {
                self.stats.contusion_events += 1;
                self.debug.contusion_events += 1;
                self.debug.max_contusion = self.debug.max_contusion.max(point.contusion);
                Journal::note(
                    &mut self.journal,
                    EventKind::Bruised,
                    Subject::Point(index),
                    point.position,
                    None,
                    Measure::Load,
                    bruise,
                    self.materials.contusion_load_threshold,
                );
            }
        }
    }

    /// An open fracture of `bone` tears the flesh the bone lies in
    /// (`BoneSegment::lies_in_flesh_of`) round the break.
    fn damage_tissue_around_fracture(
        &mut self,
        bone: &BoneSegment,
        center: Vec2,
        radius: f64,
        impulse: f64,
    ) {
        let radius_sq = radius * radius;
        let skin_radius = radius * 0.62;
        let mut events = Vec::new();
        for i in 0..self.springs.len() {
            let spring = self.springs[i];
            if spring.broken || !bone.lies_in_flesh_of(&self.points[spring.a]) {
                continue;
            }
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let d = distance_to_segment(center, a.position, b.position);
            if spring.layer == TissueLayer::Muscle && d <= radius {
                let mid = midpoint(a.position, b.position);
                self.note(
                    EventKind::MuscleTorn,
                    Subject::Spring(i),
                    mid,
                    None,
                    Measure::None,
                    0.0,
                    0.0,
                );
                self.break_spring(i);
                self.spring_wear[i].stress = 1.0;
                self.bump_point_exposure_load(spring.a, 1.0, impulse * 0.30);
                self.bump_point_exposure_load(spring.b, 1.0, impulse * 0.30);
                self.stats.broken_muscle += 1;
                events.push((
                    mid,
                    Vec2 {
                        x: mid.x - center.x,
                        y: mid.y - center.y - radius * 0.15,
                    },
                    TissueLayer::Muscle,
                    impulse,
                    3,
                    900.0,
                    2.2,
                    1.05,
                    1050.0,
                    1.0,
                ));
            } else if spring.layer == TissueLayer::Skin
                && d <= skin_radius
                && impulse > self.materials.skin_tear_impulse * 1.18
            {
                let mid = midpoint(a.position, b.position);
                self.note(
                    EventKind::SkinTorn,
                    Subject::Spring(i),
                    mid,
                    None,
                    Measure::Load,
                    impulse,
                    self.materials.skin_tear_impulse * 1.18,
                );
                self.break_spring(i);
                self.spring_wear[i].stress = 1.0;
                self.bump_point_exposure_load(spring.a, 1.0, impulse * 0.18);
                self.bump_point_exposure_load(spring.b, 1.0, impulse * 0.18);
                self.stats.broken_skin += 1;
                events.push((
                    mid,
                    Vec2 {
                        x: mid.x - center.x,
                        y: mid.y - center.y - skin_radius * 0.25,
                    },
                    TissueLayer::Skin,
                    impulse,
                    5,
                    780.0,
                    2.4,
                    1.18,
                    1250.0,
                    0.68,
                ));
            }
        }
        for i in 0..self.attachments.len() {
            let attachment = self.attachments[i];
            if attachment.broken {
                continue;
            }
            let skin = self.points[attachment.skin_point];
            let muscle = self.points[attachment.muscle_point];
            let skin_d = distance_sq(skin.position, center);
            let muscle_d = distance_sq(muscle.position, center);
            if skin_d.min(muscle_d) <= radius_sq && bone.lies_in_flesh_of(&skin) {
                let mid = midpoint(skin.position, muscle.position);
                self.note(
                    EventKind::SkinLoosened,
                    Subject::SkinTie(i),
                    mid,
                    None,
                    Measure::None,
                    0.0,
                    0.0,
                );
                self.attachments[i].broken = true;
                self.bump_point_exposure_load(attachment.skin_point, 1.0, impulse * 0.15);
                self.bump_point_exposure_load(attachment.muscle_point, 1.0, impulse * 0.15);
                self.stats.broken_attachments += 1;
                events.push((
                    mid,
                    Vec2 {
                        x: mid.x - center.x,
                        y: mid.y - center.y - radius * 0.10,
                    },
                    TissueLayer::Muscle,
                    impulse,
                    2,
                    1200.0,
                    1.8,
                    0.78,
                    1500.0,
                    0.74,
                ));
            }
        }
        for i in 0..self.triangles.len() {
            let triangle = self.triangles[i];
            if triangle.failed || triangle.layer != TissueLayer::Muscle {
                continue;
            }
            let centroid = Vec2 {
                x: (self.points[triangle.a].position.x
                    + self.points[triangle.b].position.x
                    + self.points[triangle.c].position.x)
                    / 3.0,
                y: (self.points[triangle.a].position.y
                    + self.points[triangle.b].position.y
                    + self.points[triangle.c].position.y)
                    / 3.0,
            };
            if distance_sq(centroid, center) <= radius_sq
                && bone.lies_in_flesh_of(&self.points[triangle.a])
            {
                self.triangles[i].damage = self.triangles[i].damage.max(1.08);
                self.triangles[i].failed = true;
                self.note(
                    EventKind::MusclePulped,
                    Subject::Triangle(i),
                    centroid,
                    None,
                    Measure::None,
                    0.0,
                    0.0,
                );
                self.bump_point_exposure_load(triangle.a, 1.0, impulse * 0.12);
                self.bump_point_exposure_load(triangle.b, 1.0, impulse * 0.12);
                self.bump_point_exposure_load(triangle.c, 1.0, impulse * 0.12);
                events.push((
                    centroid,
                    Vec2 {
                        x: centroid.x - center.x,
                        y: centroid.y - center.y - radius * 0.08,
                    },
                    TissueLayer::Muscle,
                    impulse,
                    2,
                    1600.0,
                    1.7,
                    0.72,
                    1750.0,
                    0.86,
                ));
            }
        }
        for (pos, dir, layer, impulse, base_count, div, radius, intensity, pressure_div, depth) in
            events
        {
            self.bleed_fresh_injury(
                pos,
                base_count + (impulse / div).clamp(0.0, 9.0) as i32,
                intensity,
            );
            self.open_wound(pos, dir, layer, impulse / pressure_div, radius, depth);
        }
    }

    fn apply_bone_anchor_delta_idx(&mut self, index: usize, t: f64, dx: f64, dy: f64) {
        if let Some(bone) = self.bones.get_mut(index) {
            apply_bone_anchor_delta(bone, t, dx, dy);
        }
    }

    fn bump_point_exposure_load(&mut self, index: usize, exposure: f64, load: f64) {
        let mut contused = false;
        let mut max_contusion = 0.0;
        if let Some(point) = self.points.get_mut(index) {
            point.exposure = point.exposure.max(exposure);
            point.load = point.load.max(load);
            contused = apply_point_contusion(point, self.materials, load, 0.42);
            max_contusion = point.contusion;
        }
        if contused {
            self.stats.contusion_events += 1;
            self.debug.contusion_events += 1;
            self.debug.max_contusion = self.debug.max_contusion.max(max_contusion);
            self.note(
                EventKind::Bruised,
                Subject::Point(index),
                self.points[index].position,
                None,
                Measure::Load,
                load,
                self.materials.contusion_load_threshold,
            );
        }
    }

    fn apply_joint_ligament_damage(&mut self, center: Vec2, load: f64) {
        let radius = self
            .materials
            .joint_ligament_damage_radius
            .max(self.materials.point_spacing);
        if load <= 0.0 || radius <= 0.0 {
            return;
        }

        let materials = self.materials;
        let mut contusion_events = 0;
        let mut max_contusion = self.debug.max_contusion;
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.layer != TissueLayer::Muscle {
                continue;
            }
            let distance_to_joint = distance(point.position, center);
            if distance_to_joint > radius {
                continue;
            }
            let falloff = (1.0 - distance_to_joint / radius).clamp(0.0, 1.0);
            let local_load = load * falloff;
            point.load = point
                .load
                .max(local_load * materials.joint_ligament_damage_load_scale);
            if apply_point_contusion(
                point,
                materials,
                local_load,
                materials.joint_ligament_damage_contusion_scale,
            ) {
                contusion_events += 1;
                max_contusion = max_contusion.max(point.contusion);
                Journal::note(
                    &mut self.journal,
                    EventKind::Bruised,
                    Subject::Point(index),
                    point.position,
                    None,
                    Measure::Load,
                    local_load,
                    materials.contusion_load_threshold,
                );
            }
        }
        if contusion_events > 0 {
            self.stats.contusion_events += contusion_events;
            self.debug.contusion_events += contusion_events;
            self.debug.max_contusion = self.debug.max_contusion.max(max_contusion);
        }
    }
}

fn apply_point_contusion(
    point: &mut Point,
    materials: Materials,
    load: f64,
    scale_factor: f64,
) -> bool {
    if load <= 0.0 || scale_factor <= 0.0 {
        return false;
    }
    let layer_threshold = if point.layer == TissueLayer::Skin {
        1.0
    } else {
        1.22
    };
    let threshold = materials.contusion_load_threshold * layer_threshold;
    if load <= threshold {
        return false;
    }
    let layer_scale = if point.layer == TissueLayer::Skin {
        1.0
    } else {
        0.72
    };
    let amount =
        (((load - threshold) / threshold) * 0.24 * scale_factor * layer_scale).clamp(0.0, 0.46);
    if amount <= 0.0 {
        return false;
    }
    let before = point.contusion;
    point.contusion = (point.contusion + amount).min(1.35);
    point.contusion > before + 0.002
}

fn tissue_tear_weakening(materials: Materials, contusion: f64) -> f64 {
    (contusion.clamp(0.0, 1.0) * materials.contusion_tear_weakening).clamp(0.0, 0.52)
}

fn tissue_fatigue_delta(
    materials: Materials,
    spring: Spring,
    wear: SpringWear,
    stretch_ratio: f64,
    endpoint_load: f64,
    contusion: f64,
) -> f64 {
    if spring.broken || materials.tissue_fatigue_rate <= 0.0 {
        return 0.0;
    }
    let stretch_threshold = materials
        .tissue_fatigue_stretch_threshold
        .min(wear.tear_stretch * 0.86)
        .max(1.0);
    let stretch_window = (wear.tear_stretch - stretch_threshold).max(0.08);
    let stretch_term = ((stretch_ratio - stretch_threshold) / stretch_window).clamp(0.0, 1.35);

    let layer_load_scale = if spring.layer == TissueLayer::Muscle {
        1.18
    } else {
        1.0
    };
    let load_threshold = materials.tissue_fatigue_load_threshold * layer_load_scale;
    let load_window = (wear.tear_impulse - load_threshold).max(140.0);
    let load_term = ((endpoint_load - load_threshold) / load_window).clamp(0.0, 1.45);

    let combined = stretch_term * 0.62 + load_term * 0.38 + stretch_term * load_term * 0.28;
    if combined <= 0.0 {
        return 0.0;
    }
    let layer_scale = if spring.layer == TissueLayer::Muscle {
        0.84
    } else {
        1.0
    };
    let contusion_boost = 1.0 + contusion.clamp(0.0, 1.0) * 0.55;
    (combined * materials.tissue_fatigue_rate * layer_scale * contusion_boost).clamp(0.0, 0.9)
}

fn tissue_fatigue_tear_weakening(materials: Materials, fatigue: f64) -> f64 {
    (fatigue.clamp(0.0, 1.0) * materials.tissue_fatigue_tear_weakening).clamp(0.0, 0.42)
}

fn tissue_plastic_rest_delta(
    materials: Materials,
    spring: Spring,
    wear: SpringWear,
    stretch_ratio: f64,
    endpoint_load: f64,
    contusion: f64,
    fatigue: f64,
) -> f64 {
    if spring.broken || wear.rest_reference <= EPSILON || materials.tissue_plastic_rate <= 0.0 {
        return 0.0;
    }

    let stretch_threshold = materials
        .tissue_plastic_stretch_threshold
        .min(wear.tear_stretch * 0.88)
        .max(1.01);
    let stretch_drive = ((stretch_ratio - stretch_threshold)
        / (wear.tear_stretch - stretch_threshold).max(0.10))
    .clamp(0.0, 1.25);

    let compression_threshold = materials
        .tissue_plastic_compression_threshold
        .clamp(0.42, 0.98);
    let compression_drive = ((compression_threshold - stretch_ratio)
        / (compression_threshold - 0.42).max(0.08))
    .clamp(0.0, 1.0);

    let layer_load_scale = if spring.layer == TissueLayer::Muscle {
        1.12
    } else {
        1.0
    };
    let load_threshold = materials.tissue_fatigue_load_threshold * 0.78 * layer_load_scale;
    let load_drive = ((endpoint_load - load_threshold)
        / (wear.tear_impulse - load_threshold).max(180.0))
    .clamp(0.0, 1.15);

    let damage_memory = (fatigue * 0.62 + contusion.clamp(0.0, 1.0) * 0.32).clamp(0.0, 1.0);
    let memory_boost = 0.55 + damage_memory;
    let load_boost = 0.45 + load_drive * 0.55;
    if stretch_drive >= compression_drive && stretch_drive > 0.0 {
        return wear.rest_reference
            * materials.tissue_plastic_rate
            * stretch_drive
            * memory_boost
            * load_boost;
    }
    if compression_drive > 0.0 && load_drive > 0.0 {
        return -wear.rest_reference
            * materials.tissue_plastic_rate
            * 0.62
            * compression_drive
            * memory_boost
            * load_boost;
    }
    0.0
}

fn spring_fatigue(wear: &[SpringWear], index: usize) -> f64 {
    wear.get(index)
        .map(|wear| wear.fatigue)
        .unwrap_or(0.0)
        .clamp(0.0, 1.35)
}

fn muscle_fiber_spring_broken(springs: &[Spring], wear: &[SpringWear], index: usize) -> bool {
    springs
        .get(index)
        .zip(wear.get(index))
        .map(|(spring, wear)| spring.layer == TissueLayer::Muscle && wear.fiber && spring.broken)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    impl World {
        /// One tool step on its own: a tool coming into play arrives at the
        /// input position moving at the input velocity, so a test can aim a
        /// single strike precisely.
        fn move_tool_for_test(&mut self, dt: f64, input: &InputState) {
            self.move_tool(input, dt);
        }
    }

    /// The wild angle of a body that has blown up is brought within a turn at
    /// once (`tame_angle`): taken off a turn at a time, it never got smaller
    /// and the play hung. An ordinary one is counted round as ever.
    #[test]
    fn a_wild_angle_is_counted_round_at_once() {
        for wild in [1.0e18, -3.0e22, f64::INFINITY, f64::NAN] {
            let wrapped = wrap_angle(wild);
            assert!(wrapped.is_nan() || wrapped.abs() <= PI, "{wild}: {wrapped}");
            let round = mover::round_to_range(wild, (-1.0, 2.0));
            assert!(round.is_nan() || round.abs() <= 3.0 * PI, "{wild}: {round}");
        }
        let turns = 7.0 - PI * 2.0;
        assert_eq!(wrap_angle(7.0).to_bits(), turns.to_bits());
        assert_eq!(
            mover::round_to_range(7.0, (-1.0, 2.0)).to_bits(),
            turns.to_bits()
        );
    }

    /// A side-view fighter of `materials` with the bone `which` names moved
    /// `by` and its flesh with it by its share, then taken back by the floor
    /// and the world's sides: the world, the bone, and how much further, on
    /// average, the ties of the flesh held wholly to it slipped off their
    /// places on it. Flesh shared with the bone beyond its joint follows that
    /// one too, and is left out.
    fn slip_taken_back(
        materials: Materials,
        which: fn(&fighter::Rig) -> usize,
        by: impl Fn(&World, &BoneSegment) -> Vec2,
    ) -> (World, usize, f64) {
        let mut world = fighter::create_side_fighters(materials);
        world.measure_bone_pieces();
        let index = which(world.bodies[0].fighter.as_ref().expect("a fighter"));
        let bone = world.bones[index];
        let by = by(&world, &bone);
        let flesh = world.side_flesh[index].clone();
        let own: Vec<usize> = flesh
            .iter()
            .filter(|&&(_, share)| share >= 1.0)
            .map(|&(point, _)| point)
            .collect();
        let slip = |world: &World| {
            let slips: Vec<f64> = world
                .bone_attachments
                .iter()
                .filter(|tie| tie.bone == index && !tie.broken && own.contains(&tie.point))
                .map(|tie| world.bone_tie_slip(tie))
                .collect();
            slips.iter().sum::<f64>() / slips.len().max(1) as f64
        };
        for &(point, share) in &flesh {
            let at = world.points[point].position;
            world.points[point].position = add(at, scale(by, share));
        }
        world.bones[index].a = add(bone.a, by);
        world.bones[index].b = add(bone.b, by);
        let before = slip(&world);
        world.constrain_to_world(crate::scenarios::SCENARIO_WIDTH, world.floor_y());
        let slipped = slip(&world) - before;
        (world, index, slipped)
    }

    /// The floor lifts a side-view fighter's bone that sank below it with
    /// the flesh held to it (`lift_sunk_bones_with_flesh`): a shin pushed
    /// into the floor with its flesh, as a knee forced past its range turns
    /// it in, comes back up with its flesh where it was on it, its muscle
    /// ties no further off their places; lifted alone (`floor_lifts_flesh`
    /// false), its end came out of its flesh as far as it had sunk.
    #[test]
    fn the_floor_lifts_a_fighter_s_sunken_bone_with_its_flesh() {
        let sink = 10.0;
        let slips = [true, false].map(|floor_lifts_flesh| {
            let materials = Materials {
                floor_lifts_flesh,
                ..Materials::default()
            };
            // Down until its lower end lies `sink` below the floor.
            let (world, shin, slipped) = slip_taken_back(
                materials,
                |rig| rig.shins[1],
                |world, bone| Vec2 {
                    x: 0.0,
                    y: world.floor_y() + sink - bone.a.y.max(bone.b.y),
                },
            );
            let bone = world.bones[shin];
            assert!(bone.a.y.max(bone.b.y) <= world.floor_y());
            slipped
        });
        assert!(
            slips[0] < 0.2 * sink && slips[1] > 2.0 * slips[0],
            "the shin's ties slipped {:.2} px further on average lifted with its flesh, {:.2} lifted alone",
            slips[0],
            slips[1]
        );
    }

    /// The world's sides hold a side-view fighter's foot off by its flesh and
    /// push it back with it (`hold_limbs_off_the_sides`): pushed past the
    /// left side, it comes back as long as it was, its flesh where it was on
    /// it; each stopped at the side alone (`sides_hold_flesh` false), the
    /// foot's bone came out of its flattened heel.
    #[test]
    fn the_sides_hold_a_fighter_s_foot_off_with_its_flesh() {
        let past = 20.0;
        let slips = [true, false].map(|sides_hold_flesh| {
            let materials = Materials {
                sides_hold_flesh,
                ..Materials::default()
            };
            let (world, foot, slipped) = slip_taken_back(
                materials,
                |rig| rig.feet[1],
                |_, bone| Vec2 {
                    x: WORLD_SIDE_MARGIN - past - bone.a.x.min(bone.b.x),
                    y: 0.0,
                },
            );
            let bone = world.bones[foot];
            if sides_hold_flesh {
                let nearest = bone.a.x.min(bone.b.x) - WORLD_SIDE_MARGIN;
                assert!(nearest > bone.flesh - 0.5, "the foot {nearest:.1} px off");
                let shorter = 1.0 - distance(bone.a, bone.b) / distance(bone.home_a, bone.home_b);
                assert!(shorter.abs() < 0.05, "the foot's bone {shorter:.3} shorter");
            }
            slipped
        });
        assert!(
            slips[0] < 0.2 * past && slips[1] > 2.0 * slips[0],
            "the foot's ties slipped {:.2} px further on average moved back with its flesh, {:.2} alone",
            slips[0],
            slips[1]
        );
    }

    fn average_fragment_speed(bone: BoneSegment) -> f64 {
        let a_speed = distance(bone.a, bone.previous_a);
        let b_speed = distance(bone.b, bone.previous_b);
        (a_speed + b_speed) * 0.5
    }

    fn average_fragment_velocity(bone: BoneSegment) -> Vec2 {
        Vec2 {
            x: ((bone.a.x - bone.previous_a.x) + (bone.b.x - bone.previous_b.x)) * 0.5,
            y: ((bone.a.y - bone.previous_a.y) + (bone.b.y - bone.previous_b.y)) * 0.5,
        }
    }

    fn pair_closing_speed(a: BoneSegment, b: BoneSegment, normal_from_b_to_a: Vec2) -> f64 {
        dot(
            average_fragment_velocity(a),
            scale(normal_from_b_to_a, -1.0),
        )
        .max(0.0)
            + dot(average_fragment_velocity(b), normal_from_b_to_a).max(0.0)
    }

    #[test]
    fn skin_attachment_pulls_surface_toward_muscle() {
        let materials = Materials {
            fat_tear_shear: 30.0,
            gravity: 0.0,
            skin_posture_hertz: 0.0,
            muscle_posture_hertz: 0.0,
            ..Materials::default()
        };

        let mut world = World::new(materials);
        let skin = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Skin, false);
        let muscle = world.add_point(Vec2 { x: 140.0, y: 100.0 }, TissueLayer::Muscle, false);
        world.add_attachment(skin, muscle);

        world.points[muscle].position = Vec2 { x: 170.0, y: 100.0 };
        world.points[muscle].previous = world.points[muscle].position;
        for _ in 0..10 {
            world.step(world.materials.fixed_dt, &InputState::default(), 1000.0);
        }

        assert!(
            !world.attachments[0].broken,
            "moderate skin-to-muscle stretch should stay attached"
        );
        assert!(
            world.points[skin].position.x > 106.0,
            "skin should be pulled toward underlying muscle"
        );
        assert!(
            world.points[muscle].position.x < 170.0,
            "muscle should receive some opposing tether reaction"
        );
    }

    #[test]
    fn stretched_bone_joint_subluxates_before_breaking() {
        let mut materials = Materials::default();
        materials.bone_joint_subluxation_stretch = 1.18;
        materials.bone_joint_break_stretch = 2.8;
        materials.bone_joint_subluxation_slack = 16.0;
        materials.bone_joint_subluxation_stiffness_scale = 0.45;
        let mut world = World::new(materials);
        let a = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 40.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        let b = world.add_bone_segment(
            Vec2 { x: 42.0, y: 0.0 },
            Vec2 { x: 82.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        world.add_bone_joint(a, 1.0, b, 0.0, -0.5, 0.5);
        world.bones[b].a.x += 8.5;
        world.bones[b].b.x += 8.5;
        world.bones[b].load = 760.0;

        world.judge_bone_joints();

        assert!(
            world.bone_joints[0].subluxated,
            "moderate joint stretch should enter a subluxated state"
        );
        assert!(
            !world.bone_joints[0].broken,
            "subluxation should happen before total joint break"
        );
        assert!(world.bone_joints[0].subluxation > 0.0);
        assert_eq!(world.stats.bone_joint_subluxations, 1);
        assert_eq!(world.debug.bone_joint_subluxations, 1);
        assert!(world.debug.max_bone_joint_subluxation > 0.0);
    }

    #[test]
    fn subluxated_joint_marks_ligament_tissue_damage() {
        let mut materials = Materials::default();
        materials.bone_joint_subluxation_stretch = 1.18;
        materials.bone_joint_break_stretch = 2.8;
        materials.joint_ligament_damage_radius = 16.0;
        materials.joint_ligament_damage_load_scale = 0.50;
        materials.joint_ligament_damage_contusion_scale = 0.90;
        materials.contusion_load_threshold = 120.0;
        let mut world = World::new(materials);
        let tissue = world.add_point(Vec2 { x: 45.0, y: 0.0 }, TissueLayer::Muscle, false);
        let a = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 40.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        let b = world.add_bone_segment(
            Vec2 { x: 42.0, y: 0.0 },
            Vec2 { x: 82.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        world.add_bone_joint(a, 1.0, b, 0.0, -0.5, 0.5);
        world.bones[b].a.x += 8.5;
        world.bones[b].b.x += 8.5;
        world.bones[b].load = 760.0;

        world.judge_bone_joints();

        assert!(world.bone_joints[0].subluxated);
        assert_eq!(world.stats.joint_ligament_damage_events, 1);
        assert_eq!(world.debug.joint_ligament_damage_events, 1);
        assert!(world.points[tissue].load > 0.0);
        assert!(world.points[tissue].contusion > 0.0);
        assert!(world.stats.contusion_events >= 1);
    }

    #[test]
    fn quiet_bone_joint_does_not_subluxate_below_threshold() {
        let mut materials = Materials::default();
        materials.bone_joint_subluxation_stretch = 1.50;
        materials.bone_joint_break_stretch = 2.8;
        let mut world = World::new(materials);
        let a = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 40.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        let b = world.add_bone_segment(
            Vec2 { x: 42.0, y: 0.0 },
            Vec2 { x: 82.0, y: 0.0 },
            5.0,
            9999.0,
            false,
        );
        world.add_bone_joint(a, 1.0, b, 0.0, -0.5, 0.5);
        world.bones[b].a.x += 0.6;
        world.bones[b].b.x += 0.6;

        world.judge_bone_joints();

        assert!(!world.bone_joints[0].subluxated);
        assert!(!world.bone_joints[0].broken);
        assert_eq!(world.stats.bone_joint_subluxations, 0);
        assert_eq!(world.debug.bone_joint_subluxations, 0);
        assert_eq!(world.stats.joint_ligament_damage_events, 0);
        assert_eq!(world.debug.joint_ligament_damage_events, 0);
    }

    #[test]
    fn embedded_fractured_fragment_resists_and_drags_tissue() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.bone_damping = 1.0;
        materials.bone_angular_damping = 1.0;
        materials.fragment_repulsion_stiffness = 1.0;

        let mut world = World::new(materials);
        let point_index = world.add_point(Vec2 { x: 156.0, y: 107.0 }, TissueLayer::Muscle, false);
        let bone_index = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 200.0, y: 100.0 },
            7.0,
            9999.0,
            false,
        );

        world.bones[bone_index].fractured = true;
        world.bones[bone_index].broken_end = true;
        world.bones[bone_index].broken_end_normal = Vec2 { x: 0.0, y: 1.0 };
        world.bones[bone_index].previous_a = Vec2 { x: 70.0, y: 100.0 };
        world.bones[bone_index].previous_b = Vec2 { x: 170.0, y: 100.0 };
        world.bones[bone_index].angular_velocity = 8.0;

        let before_speed = average_fragment_speed(world.bones[bone_index]);
        world.solve_bone_fragment_tissue_contacts();
        let after_bone = world.bones[bone_index];
        let after_point = world.points[point_index];

        assert!(
            after_point.position.y > 107.4,
            "embedded muscle point should be displaced by fragment contact"
        );
        assert!(
            after_bone.a.y < 100.0 || after_bone.b.y < 100.0,
            "fragment should receive an opposing contact correction"
        );
        assert!(
            average_fragment_speed(after_bone) < before_speed * 0.95,
            "fragment velocity should be damped by tissue friction"
        );
        assert!(
            after_bone.angular_velocity.abs() < 8.0,
            "embedded fragment spin should be damped by tissue friction"
        );
        assert!(
            after_point.load > 0.0 && world.debug.max_fragment_depth > 0.0,
            "fragment contact should report load/depth telemetry"
        );
    }

    #[test]
    fn wound_source_follows_anchored_tissue_point() {
        let mut world = World::new(Materials::default());
        let point = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Muscle, false);

        world.open_wound(
            Vec2 { x: 102.0, y: 103.0 },
            Vec2 { x: 1.0, y: 0.0 },
            TissueLayer::Muscle,
            2.0,
            2.0,
            1.0,
        );

        assert_eq!(
            world.wounds[0].anchor_point, point,
            "wound should anchor to the nearest matching tissue point"
        );
        let before = world.wounds[0].position;
        world.points[point].position.x += 23.0;
        world.points[point].position.y += 7.0;

        world.update_wound_anchors();

        let after = world.wounds[0].position;
        assert!(
            (after.x - (before.x + 23.0)).abs() < 0.001
                && (after.y - (before.y + 7.0)).abs() < 0.001,
            "anchored wound should move with damaged tissue"
        );
    }

    #[test]
    fn wound_source_can_follow_bone_when_no_tissue_anchor_exists() {
        let mut world = World::new(Materials::default());
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 200.0, y: 100.0 },
            5.0,
            9999.0,
            false,
        );

        world.open_wound(
            Vec2 { x: 150.0, y: 110.0 },
            Vec2 { x: 0.0, y: 1.0 },
            TissueLayer::Muscle,
            2.0,
            2.0,
            1.0,
        );

        assert_eq!(
            world.wounds[0].anchor_bone, bone,
            "wound should use a bone anchor when no tissue points exist"
        );
        let before = world.wounds[0].position;
        world.bones[bone].a.x += 31.0;
        world.bones[bone].b.x += 31.0;
        world.bones[bone].a.y -= 9.0;
        world.bones[bone].b.y -= 9.0;

        world.update_wound_anchors();

        let after = world.wounds[0].position;
        assert!(
            (after.x - (before.x + 31.0)).abs() < 0.001
                && (after.y - (before.y - 9.0)).abs() < 0.001,
            "anchored wound should move with the damaged bone feature"
        );
    }

    #[test]
    fn fracture_marrow_source_anchors_to_broken_bone_cap() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 180.0, y: 100.0 },
            6.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].broken_end = true;
        world.bones[bone].broken_end_normal = Vec2 { x: 0.0, y: -1.0 };

        world.open_bone_marrow_wound(bone, 1.0, Vec2 { x: 0.0, y: -1.0 }, 1.6, 2.2, 1.0);

        assert_eq!(world.stats.fracture_marrow_sources, 1);
        assert_eq!(world.debug.fracture_marrow_sources, 1);
        assert_eq!(world.wounds[0].anchor_bone, bone);
        assert_eq!(world.wounds[0].anchor_point, MISSING_ANCHOR);
        assert!((world.wounds[0].anchor_t - 1.0).abs() < 0.001);

        world.bones[bone].b.x += 19.0;
        world.bones[bone].b.y += 8.0;
        world.update_wound_anchors();

        assert!(
            distance(world.wounds[0].position, world.bones[bone].b) < 0.001,
            "marrow source should stay fixed to the moving broken cap"
        );
    }

    #[test]
    fn fracture_marrow_source_leaks_through_wound_update() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.wound_leak_rate = 18.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 180.0, y: 100.0 },
            6.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].broken_end = true;
        world.open_bone_marrow_wound(bone, 1.0, Vec2 { x: 0.0, y: -1.0 }, 2.4, 2.2, 1.0);

        for _ in 0..8 {
            world.update_wounds(world.materials.fixed_dt);
        }

        assert!(
            world.stats.wound_fluid_particles > 0,
            "marrow source should use the persistent wound leak path"
        );
        assert!(world.fluids.iter().any(|fluid| fluid.life > 0.0));
    }

    #[test]
    fn persistent_wound_leak_drains_finite_blood_volume() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.wound_leak_rate = 120.0;
        materials.wound_clot_rate = 0.0;
        materials.blood_volume_capacity = 1.0;
        let mut world = World::new(materials);
        world.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: 1.0 },
            TissueLayer::Muscle,
            4.0,
            2.4,
            1.0,
        );

        world.update_wounds(world.materials.fixed_dt);

        assert!(
            world.stats.blood_loss > 0.0,
            "persistent wound emission should drain finite blood volume"
        );
        assert!(world.blood_volume_fraction() < 1.0);
        assert_eq!(world.debug.blood_loss, world.stats.blood_loss);
        assert!(world.debug.blood_volume_fraction < 1.0);
    }

    #[test]
    fn low_blood_volume_reduces_later_wound_pressure_and_loss() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.wound_leak_rate = 120.0;
        materials.wound_clot_rate = 0.0;
        materials.blood_volume_capacity = 1.0;
        materials.blood_pressure_min_scale = 0.34;

        let mut full = World::new(materials);
        full.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: 1.0 },
            TissueLayer::Muscle,
            4.0,
            2.4,
            1.0,
        );

        let mut depleted = World::new(materials);
        depleted.bodies[0].blood_volume = 0.10;
        depleted.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: 1.0 },
            TissueLayer::Muscle,
            4.0,
            2.4,
            1.0,
        );

        assert!(
            depleted.wounds[0].pressure < full.wounds[0].pressure,
            "new wound pressure should scale down after systemic blood loss"
        );

        full.update_wounds(full.materials.fixed_dt);
        depleted.update_wounds(depleted.materials.fixed_dt);

        assert!(
            full.stats.blood_loss > depleted.stats.blood_loss,
            "the same wound should drain less per frame after severe depletion lowers pressure"
        );
    }

    #[test]
    fn low_blood_volume_reduces_passive_shape_turgor() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.linear_drag = 0.0;
        materials.skin_posture_hertz = 3.0;
        materials.blood_volume_capacity = 1.0;
        materials.blood_turgor_min_scale = 0.25;

        // A point of skin kept in its place on a bone held still, pulled
        // off it.
        let pulled_off = |blood_volume: f64| {
            let mut world = World::new(materials);
            world.bodies[0].blood_volume = blood_volume;
            let point = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Skin, false);
            world.add_bone_segment(
                Vec2 { x: 80.0, y: 60.0 },
                Vec2 { x: 80.0, y: 140.0 },
                4.0,
                1.0e9,
                true,
            );
            world.bind_posture(|_| vec![0]);
            world.points[point].position.x = 200.0;
            world.points[point].previous = world.points[point].position;
            (world, point)
        };
        let (mut full, full_point) = pulled_off(1.0);
        let (mut depleted, depleted_point) = pulled_off(0.0);

        for _ in 0..3 {
            full.step(full.materials.fixed_dt, &InputState::default(), 400.0);
            depleted.step(depleted.materials.fixed_dt, &InputState::default(), 400.0);
        }

        assert!(
            full.points[full_point].position.x < depleted.points[depleted_point].position.x,
            "full blood reserve should preserve stronger passive shape recovery"
        );
        assert!((full.blood_turgor_scale() - 1.0).abs() < 0.001);
        assert!((depleted.blood_turgor_scale() - 0.25).abs() < 0.001);
    }

    #[test]
    fn low_blood_volume_reduces_area_constraint_turgor() {
        fn area_error(world: &World, area_index: usize) -> f64 {
            let area = world.areas[area_index];
            let current = signed_area(
                world.points[area.a].position,
                world.points[area.b].position,
                world.points[area.c].position,
            );
            (current - area.rest_area).abs()
        }

        fn build_area_world(materials: Materials, blood_volume: f64) -> World {
            let mut world = World::new(materials);
            world.bodies[0].blood_volume = blood_volume;
            let a = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Skin, false);
            let b = world.add_point(Vec2 { x: 200.0, y: 100.0 }, TissueLayer::Skin, false);
            let c = world.add_point(Vec2 { x: 100.0, y: 200.0 }, TissueLayer::Skin, false);
            world.add_spring(a, b, TissueLayer::Skin, 1.0, 99.0, 9999.0, false);
            world.add_spring(b, c, TissueLayer::Skin, 1.0, 99.0, 9999.0, false);
            world.add_spring(c, a, TissueLayer::Skin, 1.0, 99.0, 9999.0, false);
            world.add_area(a, b, c, TissueLayer::Skin, 0.80);
            world.points[c].position.y = 250.0;
            world.points[c].previous.y = 250.0;
            world
        }

        let mut materials = Materials::default();
        materials.blood_volume_capacity = 1.0;
        materials.blood_turgor_min_scale = 0.20;
        materials.gravity = 0.0;
        materials.skin_posture_hertz = 0.0;

        let mut full = build_area_world(materials, 1.0);
        let mut depleted = build_area_world(materials, 0.0);
        let initial_error = area_error(&full, 0);

        full.step(full.materials.fixed_dt, &InputState::default(), 1000.0);
        depleted.step(depleted.materials.fixed_dt, &InputState::default(), 1000.0);

        let full_error = area_error(&full, 0);
        let depleted_error = area_error(&depleted, 0);
        assert!(full_error < initial_error);
        assert!(
            full_error < depleted_error,
            "depleted reserve should make triangle area preservation less forceful"
        );
    }

    #[test]
    fn compressed_muscle_cavity_builds_pressure_and_pushes_tissue() {
        let mut materials = Materials::default();
        materials.cavity_pressure_stiffness = 0.90;
        materials.cavity_contusion_pressure = 0.24;
        materials.cavity_rupture_pressure = 2.0;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 200.0, y: 100.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 100.0, y: 200.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(b, c, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(c, a, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_area(a, b, c, TissueLayer::Muscle, 0.6);
        let cavity = world.add_cavity_from_areas(vec![0]);

        world.points[c].position.y = 128.0;
        let compressed_y = world.points[c].position.y;
        world.update_cavities(world.materials.fixed_dt);

        assert_ne!(cavity, MISSING_ANCHOR);
        assert!(
            world.cavities[cavity].pressure > 0.45,
            "compressed internal volume should build bounded pressure"
        );
        assert!(
            world.cavities[cavity].collapse > 0.60,
            "cavity should report a meaningful collapse ratio"
        );
        assert!(
            world.points[c].position.y > compressed_y,
            "cavity pressure should push compressed tissue back outward"
        );
        assert!(world.points[c].load > 0.0);
        assert!(world.stats.cavity_pressure_events > 0);
        assert!(world.debug.max_cavity_pressure >= world.cavities[cavity].pressure);
    }

    #[test]
    fn high_cavity_pressure_opens_capped_internal_rupture_wound() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.cavity_pressure_stiffness = 1.15;
        materials.cavity_rupture_pressure = 0.42;
        materials.cavity_rupture_load_scale = 1.0;
        materials.max_cavity_ruptures_per_step = 1;
        let mut world = World::new(materials);
        world.debug.tool = ToolMode::Heavy;
        world.debug.impact = 5000.0;
        let a = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 200.0, y: 100.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 100.0, y: 200.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(b, c, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(c, a, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_area(a, b, c, TissueLayer::Muscle, 0.6);
        let cavity = world.add_cavity_from_areas(vec![0]);

        world.points[c].position.y = 120.0;
        world.points[a].load = 980.0;
        world.points[b].load = 980.0;
        world.points[c].load = 980.0;
        world.update_cavities(world.materials.fixed_dt);
        world.update_cavities(world.materials.fixed_dt);

        assert_ne!(cavity, MISSING_ANCHOR);
        assert!(world.cavities[cavity].ruptured);
        assert_eq!(world.stats.cavity_ruptures, 1);
        assert_eq!(world.debug.cavity_ruptures, 1);
        assert!(
            world
                .wounds
                .iter()
                .any(|wound| wound.layer == TissueLayer::Muscle),
            "cavity rupture should use the persistent muscle wound path"
        );
        // The wound it opened bleeds at the rate of what tore; with no skin
        // over it, out of the body.
        world.update_wounds(1.0);
        assert!(world.stats.emitted_fluid_particles + world.stats.internal_bleeding > 0);
    }

    #[test]
    fn medium_blunt_cavity_pressure_does_not_open_internal_rupture() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.cavity_pressure_stiffness = 0.72;
        materials.cavity_rupture_pressure = 0.80;
        materials.cavity_rupture_load_scale = 3.2;
        materials.cavity_non_heavy_pressure_load_cap = 1.85;
        materials.cavity_non_heavy_rupture_load_scale = 2.05;
        let mut world = World::new(materials);
        world.debug.tool = ToolMode::Blunt;
        world.debug.impact = 2800.0;
        let a = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 200.0, y: 100.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 100.0, y: 200.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(b, c, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_spring(c, a, TissueLayer::Muscle, 1.0, 99.0, 9999.0, false);
        world.add_area(a, b, c, TissueLayer::Muscle, 0.6);
        let cavity = world.add_cavity_from_areas(vec![0]);

        world.points[c].position.y = 195.0;
        world.points[a].load = 1900.0;
        world.points[b].load = 1900.0;
        world.points[c].load = 1900.0;
        world.update_cavities(world.materials.fixed_dt);
        world.update_cavities(world.materials.fixed_dt);

        assert_ne!(cavity, MISSING_ANCHOR);
        assert!(
            world.cavities[cavity].pressure < world.materials.cavity_rupture_pressure,
            "medium blunt cavity pressure should stay below the internal rupture threshold"
        );
        assert!(!world.cavities[cavity].ruptured);
        assert_eq!(world.stats.cavity_ruptures, 0);
        assert_eq!(world.debug.cavity_ruptures, 0);
        assert!(
            world.stats.cavity_pressure_events > 0,
            "medium blunt compression should still produce internal pressure telemetry"
        );
    }

    #[test]
    fn cavity_pressure_accumulates_organ_damage_without_immediate_rupture() {
        let mut materials = Materials::default();
        materials.organ_pressure_damage_threshold = 0.20;
        materials.organ_rupture_damage = 5.0;
        materials.organ_damage_rate = 0.40;
        let mut world = World::new(materials);
        world.cavities.push(CavityRegion {
            pressure: 0.82,
            collapse: 0.18,
            centroid: Vec2 { x: 100.0, y: 100.0 },
            rest_area: 1.0,
            ..CavityRegion::default()
        });
        let organ = world.add_organ_region(
            OrganKind::Liver,
            Vec2 { x: 106.0, y: 104.0 },
            Vec2 { x: 30.0, y: 24.0 },
        );

        world.update_organs(world.materials.fixed_dt);

        assert!(
            world.organs[organ].damage > 0.0,
            "organ pressure proxy should accumulate internal injury state"
        );
        assert!(!world.organs[organ].ruptured);
        assert!(world.stats.organ_damage_events > 0);
        assert!(world.debug.max_organ_damage >= world.organs[organ].damage);
    }

    #[test]
    fn severe_organ_damage_opens_internal_bleeding_wound() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.organ_pressure_damage_threshold = 0.10;
        materials.organ_rupture_damage = 0.15;
        materials.organ_damage_rate = 1.0;
        materials.max_organ_ruptures_per_step = 1;
        let mut world = World::new(materials);
        world.cavities.push(CavityRegion {
            pressure: 1.2,
            collapse: 0.24,
            centroid: Vec2 { x: 100.0, y: 100.0 },
            rest_area: 1.0,
            ..CavityRegion::default()
        });
        let organ = world.add_organ_region(
            OrganKind::Spleen,
            Vec2 { x: 108.0, y: 104.0 },
            Vec2 { x: 28.0, y: 22.0 },
        );
        world.debug.tool = ToolMode::Heavy;
        world.debug.impact = 6000.0;

        world.update_organs(world.materials.fixed_dt);

        assert!(world.organs[organ].ruptured);
        assert_eq!(world.stats.organ_ruptures, 1);
        assert_eq!(world.debug.organ_ruptures, 1);
        assert!(
            world
                .wounds
                .iter()
                .any(|wound| wound.layer == TissueLayer::Muscle),
            "organ rupture should reuse persistent internal muscle wound sources"
        );
        // The wound it opened bleeds at the rate of what tore; with no skin
        // over it, out of the body.
        world.update_wounds(1.0);
        assert!(world.stats.emitted_fluid_particles + world.stats.internal_bleeding > 0);
    }

    #[test]
    fn sharp_striker_penetrates_organ_and_opens_internal_bleeding_wound() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.organ_penetration_impulse = 80.0;
        materials.organ_penetration_damage = 1.0;
        materials.organ_rupture_damage = 0.65;
        materials.max_organ_penetrations_per_step = 1;
        materials.max_organ_ruptures_per_step = 1;
        materials.max_total_organ_ruptures = 1;
        let mut world = World::new(materials);
        let organ = world.add_organ_region(
            OrganKind::Liver,
            Vec2 { x: 120.0, y: 100.0 },
            Vec2 { x: 28.0, y: 20.0 },
        );

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 104.0,
                y: 100.0,
                vx: 640.0,
                vy: 0.0,
                power: 2.0,
                tool: ToolMode::Sharp,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(world.organs[organ].penetrated);
        assert!(world.organs[organ].ruptured);
        assert_eq!(world.stats.organ_penetrations, 1);
        assert_eq!(world.debug.organ_penetrations, 1);
        assert_eq!(world.stats.organ_ruptures, 1);
        assert_eq!(world.debug.organ_ruptures, 1);
        assert!(
            world
                .wounds
                .iter()
                .any(|wound| wound.layer == TissueLayer::Muscle),
            "direct organ penetration should reuse persistent internal muscle wounds"
        );
    }

    #[test]
    fn blunt_striker_overlap_does_not_count_as_direct_organ_penetration() {
        let mut materials = Materials::default();
        materials.organ_penetration_impulse = 10.0;
        materials.organ_penetration_damage = 1.0;
        let mut world = World::new(materials);
        let organ = world.add_organ_region(
            OrganKind::Spleen,
            Vec2 { x: 120.0, y: 100.0 },
            Vec2 { x: 28.0, y: 20.0 },
        );

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 120.0,
                y: 100.0,
                vx: 1200.0,
                vy: 0.0,
                power: 4.0,
                tool: ToolMode::Blunt,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(!world.organs[organ].penetrated);
        assert_eq!(world.stats.organ_penetrations, 0);
        assert_eq!(world.debug.organ_penetrations, 0);
        assert_eq!(world.stats.organ_ruptures, 0);
    }

    #[test]
    fn fractured_rib_tip_can_puncture_organ_proxy() {
        let mut materials = Materials::default();
        materials.rib_organ_puncture_impulse = 80.0;
        materials.rib_organ_puncture_damage = 1.0;
        materials.organ_rupture_damage = 0.65;
        materials.max_rib_organ_punctures_per_step = 1;
        materials.max_organ_ruptures_per_step = 1;
        materials.max_total_organ_ruptures = 1;
        let mut world = World::new(materials);

        let organ = world.add_organ_region(
            OrganKind::RightLung,
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 22.0, y: 18.0 },
        );
        let rib = world.add_bone_segment_with_kind(
            Vec2 { x: 68.0, y: 100.0 },
            Vec2 { x: 92.0, y: 100.0 },
            3.2,
            100.0,
            false,
            BoneKind::Rib,
        );
        world.bones[rib].fractured = true;
        world.bones[rib].broken_end = true;
        world.bones[rib].load = 420.0;

        world.process_fragment_tip(
            rib,
            Vec2 { x: 101.0, y: 100.0 },
            Vec2 { x: 74.0, y: 100.0 },
            Vec2 { x: 1.0, y: 0.0 },
            true,
        );

        assert!(world.organs[organ].penetrated);
        assert!(world.organs[organ].damage >= materials.organ_rupture_damage);
        assert!(world.organs[organ].ruptured);
        assert_eq!(world.stats.rib_organ_punctures, 1);
        assert_eq!(world.debug.rib_organ_punctures, 1);
        assert_eq!(world.stats.organ_ruptures, 1);
        assert!(
            world
                .wounds
                .iter()
                .any(|wound| wound.active && wound.layer == TissueLayer::Muscle),
            "rib organ puncture should reuse the persistent internal wound path"
        );
    }

    #[test]
    fn generic_fragment_tip_does_not_count_as_rib_organ_puncture() {
        let mut materials = Materials::default();
        materials.rib_organ_puncture_impulse = 80.0;
        materials.rib_organ_puncture_damage = 1.0;
        materials.organ_rupture_damage = 0.65;
        let mut world = World::new(materials);

        let organ = world.add_organ_region(
            OrganKind::RightLung,
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 22.0, y: 18.0 },
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 68.0, y: 100.0 },
            Vec2 { x: 92.0, y: 100.0 },
            3.2,
            100.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].broken_end = true;
        world.bones[fragment].load = 420.0;

        world.process_fragment_tip(
            fragment,
            Vec2 { x: 101.0, y: 100.0 },
            Vec2 { x: 74.0, y: 100.0 },
            Vec2 { x: 1.0, y: 0.0 },
            true,
        );

        assert!(!world.organs[organ].penetrated);
        assert_eq!(world.stats.rib_organ_punctures, 0);
        assert_eq!(world.debug.rib_organ_punctures, 0);
    }

    #[test]
    fn fragment_work_budget_prioritizes_loaded_fragments() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        let mut world = World::new(materials);
        let quiet = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 40.0, y: 0.0 },
            4.0,
            9999.0,
            false,
        );
        let loaded = world.add_bone_segment(
            Vec2 { x: 0.0, y: 20.0 },
            Vec2 { x: 40.0, y: 20.0 },
            4.0,
            9999.0,
            false,
        );
        let splinter = world.add_bone_segment(
            Vec2 { x: 0.0, y: 40.0 },
            Vec2 { x: 16.0, y: 40.0 },
            2.5,
            9999.0,
            false,
        );

        for index in [quiet, loaded, splinter] {
            world.bones[index].fractured = true;
        }
        world.bones[loaded].load = 900.0;
        world.bones[splinter].splinter = true;
        world.bones[splinter].load = 100.0;

        let budgeted = world.budgeted_fragment_indices();

        assert_eq!(budgeted, vec![loaded]);
        assert_eq!(world.debug.active_fragments, 3);
        assert_eq!(world.debug.fragment_budget_skips, 2);
    }

    #[test]
    fn fragment_pair_check_budget_stops_repulsion_work() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 4;
        materials.max_fragment_pair_checks = 1;
        let mut world = World::new(materials);
        for y in [100.0, 101.0, 102.0] {
            let bone = world.add_bone_segment(
                Vec2 { x: 100.0, y },
                Vec2 { x: 160.0, y },
                8.0,
                9999.0,
                false,
            );
            world.bones[bone].fractured = true;
        }

        world.solve_bone_fragment_repulsion();

        assert_eq!(world.debug.fragment_pair_checks, 1);
        assert!(
            world.debug.fragment_pair_budget_skips > 0,
            "pair budget should skip lower-priority checks after the cap"
        );
    }

    #[test]
    fn fragment_tissue_check_budget_stops_contact_work() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_tissue_checks = 1;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.add_point(Vec2 { x: 120.0, y: 105.0 }, TissueLayer::Muscle, false);
        world.add_point(Vec2 { x: 130.0, y: 105.0 }, TissueLayer::Muscle, false);

        world.solve_bone_fragment_tissue_contacts();

        assert_eq!(world.debug.fragment_tissue_checks, 1);
        assert!(
            world.debug.fragment_tissue_budget_skips > 0,
            "tissue budget should skip remaining point checks after the cap"
        );
    }

    #[test]
    fn fragment_tissue_broadphase_excludes_distant_points() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_tissue_checks = 32;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.add_point(Vec2 { x: 120.0, y: 105.0 }, TissueLayer::Muscle, false);
        world.add_point(Vec2 { x: 520.0, y: 520.0 }, TissueLayer::Muscle, false);

        world.solve_bone_fragment_tissue_contacts();

        assert_eq!(
            world.debug.fragment_tissue_checks, 1,
            "broad phase should only spend tissue checks on nearby point candidates"
        );
        assert_eq!(world.debug.fragment_tissue_budget_skips, 0);
    }

    /// A loaded splinter driven at skin, from a break that came out open or
    /// a closed one.
    fn splinter_tip_world(open_break: bool) -> World {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.fragment_skin_puncture_impulse = 420.0;
        materials.max_fragment_skin_punctures_per_step = 2;
        let mut world = World::new(materials);
        let skin_a = world.add_point(Vec2 { x: 8.0, y: 0.0 }, TissueLayer::Skin, false);
        let skin_b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Skin, false);
        world.add_spring(skin_a, skin_b, TissueLayer::Skin, 0.8, 1.7, 900.0, false);
        let bone = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 10.0, y: 0.0 },
            4.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].splinter = true;
        world.bones[bone].open_break = open_break;
        world.bones[bone].broken_end = true;
        world.bones[bone].broken_end_normal = Vec2 { x: 0.0, y: 1.0 };
        world.bones[bone].load = 900.0;
        world.bones[bone].previous_b = Vec2 { x: 10.0, y: -6.0 };

        world.process_fragment_tip(
            bone,
            world.bones[bone].b,
            world.bones[bone].previous_b,
            world.bones[bone].broken_end_normal,
            true,
        );
        world
    }

    #[test]
    fn moving_splinter_tip_punctures_intact_skin_spring() {
        let world = splinter_tip_world(true);
        assert!(
            world.springs[0].broken,
            "a loaded splinter tip of an open break should puncture nearby intact skin"
        );
        assert_eq!(world.stats.broken_skin, 1);
        assert_eq!(world.stats.fragment_tissue_tears, 1);
        assert_eq!(world.stats.fragment_skin_punctures, 1);
        assert_eq!(world.debug.fragment_skin_punctures, 1);
    }

    #[test]
    fn closed_break_chip_leaves_skin_whole() {
        let world = splinter_tip_world(false);
        assert!(
            !world.springs[0].broken,
            "a chip of a closed break stays under the skin"
        );
        assert_eq!(world.stats.broken_skin, 0);
    }

    #[test]
    fn quiet_splinter_tip_does_not_puncture_intact_skin_spring() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.fragment_skin_puncture_impulse = 900.0;
        materials.max_fragment_skin_punctures_per_step = 2;
        let mut world = World::new(materials);
        let skin_a = world.add_point(Vec2 { x: 8.0, y: 0.0 }, TissueLayer::Skin, false);
        let skin_b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Skin, false);
        world.add_spring(skin_a, skin_b, TissueLayer::Skin, 0.8, 1.7, 900.0, false);
        let bone = world.add_bone_segment(
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 10.0, y: 0.0 },
            4.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].splinter = true;
        world.bones[bone].broken_end = true;
        world.bones[bone].broken_end_normal = Vec2 { x: 0.0, y: 1.0 };
        world.bones[bone].load = 80.0;
        world.bones[bone].previous_b = Vec2 { x: 10.0, y: -0.4 };

        world.process_fragment_tip(
            bone,
            world.bones[bone].b,
            world.bones[bone].previous_b,
            world.bones[bone].broken_end_normal,
            true,
        );

        assert!(
            !world.springs[0].broken,
            "a quiet splinter tip should not puncture intact skin by proximity alone"
        );
        assert_eq!(world.stats.fragment_skin_punctures, 0);
        assert_eq!(world.debug.fragment_skin_punctures, 0);
    }

    #[test]
    fn fragment_pair_broadphase_excludes_distant_pairs() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 4;
        materials.max_fragment_pair_checks = 32;
        let mut world = World::new(materials);
        for y in [100.0, 105.0, 320.0] {
            let bone = world.add_bone_segment(
                Vec2 { x: 100.0, y },
                Vec2 { x: 160.0, y },
                8.0,
                9999.0,
                false,
            );
            world.bones[bone].fractured = true;
        }

        world.solve_bone_fragment_repulsion();

        assert_eq!(
            world.debug.fragment_pair_checks, 1,
            "broad phase should only spend pair checks on nearby fragment candidates"
        );
        assert_eq!(world.debug.fragment_pair_budget_skips, 0);
    }

    #[test]
    fn fragment_pair_contact_damps_closing_velocity_and_spin() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 2;
        materials.max_fragment_pair_checks = 8;
        materials.fragment_repulsion_stiffness = 0.35;
        materials.fragment_pair_normal_damping = 0.72;
        materials.fragment_pair_tangential_friction = 0.24;
        materials.fragment_pair_angular_friction = 0.35;
        let mut world = World::new(materials);
        let upper = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        let lower = world.add_bone_segment(
            Vec2 { x: 100.0, y: 106.0 },
            Vec2 { x: 160.0, y: 106.0 },
            8.0,
            9999.0,
            false,
        );
        for index in [upper, lower] {
            world.bones[index].fractured = true;
        }
        world.bones[upper].previous_a = Vec2 { x: 100.0, y: 94.0 };
        world.bones[upper].previous_b = Vec2 { x: 160.0, y: 94.0 };
        world.bones[lower].previous_a = Vec2 { x: 100.0, y: 112.0 };
        world.bones[lower].previous_b = Vec2 { x: 160.0, y: 112.0 };
        world.bones[upper].angular_velocity = 8.0;
        world.bones[lower].angular_velocity = -7.0;
        let normal = Vec2 { x: 0.0, y: -1.0 };
        let before_closing = pair_closing_speed(world.bones[upper], world.bones[lower], normal);
        let before_spin =
            world.bones[upper].angular_velocity.abs() + world.bones[lower].angular_velocity.abs();

        world.solve_bone_fragment_repulsion();

        let after_closing = pair_closing_speed(world.bones[upper], world.bones[lower], normal);
        let after_spin =
            world.bones[upper].angular_velocity.abs() + world.bones[lower].angular_velocity.abs();
        assert_eq!(world.debug.fragment_pair_contacts, 1);
        assert_eq!(world.debug.fragment_pair_damping_events, 1);
        assert!(
            after_closing < before_closing * 0.82,
            "pair damping should reduce closing velocity through an overlap"
        );
        assert!(
            after_spin < before_spin,
            "pair contact should bleed angular jitter while fragments overlap"
        );
    }

    #[test]
    fn fragment_pair_resting_contact_adds_support_for_slow_overlap() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 2;
        materials.max_fragment_pair_checks = 8;
        materials.fragment_repulsion_stiffness = 0.0;
        materials.fragment_pair_normal_damping = 0.0;
        materials.fragment_pair_tangential_friction = 0.0;
        materials.fragment_pair_angular_friction = 0.0;
        materials.fragment_pair_rest_speed = 120.0;
        materials.fragment_pair_rest_stiffness = 0.65;
        materials.fragment_pair_rest_friction = 0.0;
        let mut world = World::new(materials);
        let upper = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        let lower = world.add_bone_segment(
            Vec2 { x: 100.0, y: 106.0 },
            Vec2 { x: 160.0, y: 106.0 },
            8.0,
            9999.0,
            false,
        );
        for index in [upper, lower] {
            world.bones[index].fractured = true;
        }
        world.bones[upper].previous_a = Vec2 { x: 100.0, y: 99.85 };
        world.bones[upper].previous_b = Vec2 { x: 160.0, y: 99.85 };
        world.bones[lower].previous_a = Vec2 {
            x: 100.0,
            y: 106.15,
        };
        world.bones[lower].previous_b = Vec2 {
            x: 160.0,
            y: 106.15,
        };
        let before_gap = distance(
            midpoint(world.bones[upper].a, world.bones[upper].b),
            midpoint(world.bones[lower].a, world.bones[lower].b),
        );

        world.solve_bone_fragment_repulsion();

        let after_gap = distance(
            midpoint(world.bones[upper].a, world.bones[upper].b),
            midpoint(world.bones[lower].a, world.bones[lower].b),
        );
        assert_eq!(world.debug.fragment_pair_contacts, 1);
        assert_eq!(world.debug.fragment_pair_resting_contacts, 1);
        assert!(
            after_gap > before_gap,
            "resting support should separate gently overlapping fragments even without impact repulsion"
        );
    }

    #[test]
    fn fast_fragment_pair_contact_is_not_treated_as_resting() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 2;
        materials.max_fragment_pair_checks = 8;
        materials.fragment_pair_rest_speed = 30.0;
        let mut world = World::new(materials);
        let upper = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        let lower = world.add_bone_segment(
            Vec2 { x: 100.0, y: 106.0 },
            Vec2 { x: 160.0, y: 106.0 },
            8.0,
            9999.0,
            false,
        );
        for index in [upper, lower] {
            world.bones[index].fractured = true;
        }
        world.bones[upper].previous_a = Vec2 { x: 100.0, y: 80.0 };
        world.bones[upper].previous_b = Vec2 { x: 160.0, y: 80.0 };
        world.bones[lower].previous_a = Vec2 { x: 100.0, y: 126.0 };
        world.bones[lower].previous_b = Vec2 { x: 160.0, y: 126.0 };

        world.solve_bone_fragment_repulsion();

        assert_eq!(world.debug.fragment_pair_contacts, 1);
        assert_eq!(
            world.debug.fragment_pair_resting_contacts, 0,
            "high-speed impacts should use impact damping without resting-contact support"
        );
    }

    #[test]
    fn fragment_bone_contact_pushes_fragment_and_loads_intact_bone() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 8;
        materials.fragment_repulsion_stiffness = 1.0;
        let mut world = World::new(materials);
        let support = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 170.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 112.0, y: 105.0 },
            Vec2 { x: 182.0, y: 105.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].previous_a = Vec2 { x: 112.0, y: 97.0 };
        world.bones[fragment].previous_b = Vec2 { x: 182.0, y: 97.0 };

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(world.debug.fragment_bone_checks, 1);
        assert_eq!(world.debug.fragment_bone_contacts, 1);
        assert!(
            world.bones[fragment].a.y > 105.0,
            "fragment should be pushed away from the intact bone"
        );
        assert!(
            world.bones[support].load > 0.0,
            "intact bone should receive contact load from the fragment"
        );
        assert!(world.debug.max_bone_load >= world.bones[support].load);
    }

    #[test]
    fn fragment_bone_resting_contact_supports_slow_jam() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 8;
        materials.fragment_repulsion_stiffness = 0.0;
        materials.fragment_bone_normal_damping = 0.0;
        materials.fragment_bone_tangential_friction = 0.0;
        materials.fragment_bone_angular_friction = 0.0;
        materials.fragment_bone_rest_speed = 120.0;
        materials.fragment_bone_rest_stiffness = 0.70;
        materials.fragment_bone_rest_friction = 0.0;
        let mut world = World::new(materials);
        let support = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 170.0, y: 100.0 },
            8.0,
            9999.0,
            true,
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 112.0, y: 105.0 },
            Vec2 { x: 182.0, y: 105.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].previous_a = Vec2 { x: 112.0, y: 105.1 };
        world.bones[fragment].previous_b = Vec2 { x: 182.0, y: 105.1 };
        let before_y = world.bones[fragment].a.y;

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(world.debug.fragment_bone_contacts, 1);
        assert_eq!(world.debug.fragment_bone_resting_contacts, 1);
        assert!(
            world.bones[fragment].a.y > before_y,
            "resting fragment-bone support should push a slow jammed fragment away from the support bone"
        );
        assert_eq!(
            world.bones[support].a.y, 100.0,
            "pinned support bone should remain fixed while supporting debris"
        );
    }

    #[test]
    fn fragment_bone_resting_contact_skin_supports_slow_near_jam() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 8;
        materials.fragment_repulsion_stiffness = 0.0;
        materials.fragment_bone_normal_damping = 0.0;
        materials.fragment_bone_tangential_friction = 0.0;
        materials.fragment_bone_angular_friction = 0.0;
        materials.fragment_bone_rest_speed = 120.0;
        materials.fragment_bone_rest_stiffness = 0.70;
        materials.fragment_bone_rest_friction = 0.0;
        let mut world = World::new(materials);
        world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 170.0, y: 100.0 },
            8.0,
            9999.0,
            true,
        );
        let fragment = world.add_bone_segment(
            Vec2 {
                x: 112.0,
                y: 116.95,
            },
            Vec2 {
                x: 182.0,
                y: 116.95,
            },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].previous_a = Vec2 {
            x: 112.0,
            y: 116.90,
        };
        world.bones[fragment].previous_b = Vec2 {
            x: 182.0,
            y: 116.90,
        };
        let before_y = world.bones[fragment].a.y;

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(world.debug.fragment_bone_contacts, 1);
        assert_eq!(world.debug.fragment_bone_resting_contacts, 1);
        assert!(
            world.bones[fragment].a.y > before_y,
            "resting fragment-bone contact skin should support a slow near-contact fragment"
        );
    }

    #[test]
    fn fast_fragment_bone_contact_is_not_treated_as_resting() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 8;
        materials.fragment_bone_rest_speed = 30.0;
        let mut world = World::new(materials);
        world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 170.0, y: 100.0 },
            8.0,
            9999.0,
            true,
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 112.0, y: 105.0 },
            Vec2 { x: 182.0, y: 105.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].previous_a = Vec2 { x: 112.0, y: 125.0 };
        world.bones[fragment].previous_b = Vec2 { x: 182.0, y: 125.0 };

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(world.debug.fragment_bone_contacts, 1);
        assert_eq!(
            world.debug.fragment_bone_resting_contacts, 0,
            "high-speed fragment-bone impacts should not get resting-contact support"
        );
    }

    #[test]
    fn fragment_bone_check_budget_stops_contact_work() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 1;
        let mut world = World::new(materials);
        let fragment = world.add_bone_segment(
            Vec2 { x: 100.0, y: 105.0 },
            Vec2 { x: 160.0, y: 105.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        for y in [100.0, 110.0] {
            world.add_bone_segment(
                Vec2 { x: 100.0, y },
                Vec2 { x: 160.0, y },
                8.0,
                9999.0,
                false,
            );
        }

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(world.debug.fragment_bone_checks, 1);
        assert!(
            world.debug.fragment_bone_budget_skips > 0,
            "bone-contact budget should skip remaining intact-bone checks after the cap"
        );
    }

    #[test]
    fn fragment_bone_broadphase_excludes_distant_bones() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        materials.max_fragment_bone_checks = 32;
        let mut world = World::new(materials);
        let fragment = world.add_bone_segment(
            Vec2 { x: 100.0, y: 105.0 },
            Vec2 { x: 160.0, y: 105.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        world.add_bone_segment(
            Vec2 { x: 520.0, y: 520.0 },
            Vec2 { x: 580.0, y: 520.0 },
            8.0,
            9999.0,
            false,
        );

        world.solve_bone_fragment_bone_contacts();

        assert_eq!(
            world.debug.fragment_bone_checks, 1,
            "broad phase should only spend bone checks on nearby intact bones"
        );
        assert_eq!(world.debug.fragment_bone_budget_skips, 0);
    }

    #[test]
    fn fragment_floor_contact_uses_radius_and_damps_slide() {
        let mut materials = Materials::default();
        materials.fragment_floor_friction = 0.60;
        materials.fragment_floor_normal_damping = 0.90;
        materials.fragment_floor_angular_friction = 0.30;
        materials.fragment_floor_rest_speed = 1.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 116.0 },
            Vec2 { x: 160.0, y: 110.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].previous_a = Vec2 { x: 90.0, y: 106.0 };
        world.bones[bone].previous_b = world.bones[bone].b;
        world.bones[bone].angular_velocity = 10.0;

        world.constrain_to_world(300.0, 120.0);

        assert_eq!(world.debug.fragment_floor_contacts, 1);
        assert_eq!(world.debug.fragment_floor_resting_contacts, 0);
        assert!(
            world.bones[bone].a.y <= 112.0,
            "fragment radius should keep the bone center above the floor plane"
        );
        let remaining_x_velocity = world.bones[bone].a.x - world.bones[bone].previous_a.x;
        let remaining_y_velocity = world.bones[bone].a.y - world.bones[bone].previous_a.y;
        assert!(
            remaining_x_velocity < 5.0,
            "floor contact should apply tangential friction to sliding fragments"
        );
        assert!(
            remaining_y_velocity < 2.0,
            "floor contact should damp downward fragment velocity"
        );
        assert!(
            world.bones[bone].angular_velocity.abs() < 10.0,
            "floor contact should bleed angular jitter"
        );
    }

    #[test]
    fn slow_fragment_floor_contact_is_counted_as_resting() {
        let mut materials = Materials::default();
        materials.fragment_floor_rest_speed = 30.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 112.4 },
            Vec2 { x: 160.0, y: 110.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].previous_a = Vec2 { x: 100.0, y: 112.2 };
        world.bones[bone].previous_b = world.bones[bone].b;

        world.constrain_to_world(300.0, 120.0);

        assert_eq!(world.debug.fragment_floor_contacts, 1);
        assert_eq!(world.debug.fragment_floor_resting_contacts, 1);
        assert!(
            (world.bones[bone].a.y - world.bones[bone].previous_a.y).abs() <= EPSILON,
            "resting floor contact should remove tiny downward velocity"
        );
    }

    #[test]
    fn quiet_fragment_sleeps_and_leaves_active_budget() {
        let mut materials = Materials::default();
        materials.fragment_sleep_frames = 2;
        materials.fragment_sleep_speed = 4.0;
        materials.fragment_sleep_angular_speed = 0.04;
        materials.fragment_sleep_load = 10.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            6.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].previous_a = world.bones[bone].a;
        world.bones[bone].previous_b = world.bones[bone].b;

        world.update_fragment_sleep_states();
        assert!(
            !world.bones[bone].sleeping,
            "fragment should wait for the configured quiet frame count"
        );
        world.update_fragment_sleep_states();

        assert!(world.bones[bone].sleeping);
        assert_eq!(world.debug.fragment_sleep_events, 1);
        assert_eq!(world.sleeping_fragment_count(), 1);
        assert!(
            world.budgeted_fragment_indices().is_empty(),
            "sleeping debris should not consume active fragment budget"
        );
    }

    #[test]
    fn direct_striker_contact_wakes_sleeping_fragment() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.fragment_wake_load = 20.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            6.0,
            999_999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].sleeping = true;
        world.bones[bone].previous_a = world.bones[bone].a;
        world.bones[bone].previous_b = world.bones[bone].b;

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 130.0,
                y: 100.0,
                vx: 900.0,
                vy: 0.0,
                power: 2.0,
                tool: ToolMode::Blunt,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(
            !world.bones[bone].sleeping,
            "meaningful direct contact should wake a sleeping fragment"
        );
        assert_eq!(world.debug.fragment_wake_events, 1);
        assert!(world.debug.bone_contacts > 0);
    }

    /// A patch of skin across a tool's path, held by its top and bottom rows;
    /// with `torn_away` every triangle of it has failed, so it is no longer
    /// drawn, though its points and fibers are all still there.
    fn skin_patch_world(torn_away: bool) -> World {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        let mut world = World::new(materials);
        let (columns, rows, spacing) = (7, 9, 10.0);
        for row in 0..rows {
            for column in 0..columns {
                let position = Vec2 {
                    x: 200.0 + column as f64 * spacing,
                    y: 80.0 + row as f64 * spacing,
                };
                world.add_point(position, TissueLayer::Skin, row == 0 || row == rows - 1);
            }
        }
        let at = |column: usize, row: usize| row * columns + column;
        let cells: Vec<(usize, usize, usize, usize)> = (0..rows - 1)
            .flat_map(|row| {
                (0..columns - 1).map(move |column| {
                    (
                        at(column, row),
                        at(column + 1, row),
                        at(column, row + 1),
                        at(column + 1, row + 1),
                    )
                })
            })
            .collect();
        let join = |world: &mut World, a: usize, b: usize| {
            if !world.has_live_spring(a, b, TissueLayer::Skin) {
                world.add_spring(a, b, TissueLayer::Skin, 1.0, 99.0, 9999.0, false);
            }
        };
        for &(here, right, below, across) in &cells {
            for (a, b) in [
                (here, right),
                (here, below),
                (right, below),
                (right, across),
                (below, across),
            ] {
                join(&mut world, a, b);
            }
        }
        for &(here, right, below, across) in &cells {
            world.add_triangle(here, right, below, TissueLayer::Skin);
            world.add_triangle(right, across, below, TissueLayer::Skin);
        }
        assert!(world
            .triangles
            .iter()
            .all(|triangle| world.triangle_alive(triangle)));
        if torn_away {
            for triangle in &mut world.triangles {
                triangle.failed = true;
            }
        }
        world
    }

    /// Drags `tool` from left of the patch through it at 600 px/s with the
    /// button down; returns the tissue contacts and how far the tool trailed
    /// the hand at the end.
    fn drag_through_patch(world: &mut World, tool: ToolMode) -> (i32, f64) {
        let dt = world.materials.fixed_dt;
        let mut contacts = 0;
        let mut hand = 100.0;
        for _ in 0..40 {
            hand += 600.0 * dt;
            let input = InputState {
                active: true,
                down: true,
                x: hand,
                y: 120.0,
                vx: 0.0,
                vy: 0.0,
                power: swing_power(tool),
                tool,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            };
            world.step(dt, &input, 640.0);
            contacts += world.debug.tissue_contacts;
        }
        (contacts, hand - world.tool.position.x)
    }

    #[test]
    fn tools_pass_through_flesh_torn_away() {
        for tool in [ToolMode::Heavy, ToolMode::Blunt, ToolMode::Sharp] {
            let mut intact = skin_patch_world(false);
            let (intact_contacts, intact_lag) = drag_through_patch(&mut intact, tool);
            // A bat or hammer shoves the skin; the knife rests against fibers
            // too tough to cut.
            assert!(
                intact_contacts > 0 || intact.tool_held(),
                "{tool:?} should meet the skin across its path"
            );

            let mut torn = skin_patch_world(true);
            let rest: Vec<Vec2> = torn.points.iter().map(|point| point.position).collect();
            let (torn_contacts, torn_lag) = drag_through_patch(&mut torn, tool);
            assert_eq!(
                torn_contacts, 0,
                "{tool:?} should pass through flesh torn away without touching it"
            );
            assert!(
                torn_lag < 12.0 && torn_lag < intact_lag,
                "{tool:?} should keep up with the hand through flesh torn away: lag {torn_lag:.1} px, {intact_lag:.1} px through skin"
            );
            assert!(!torn.tool_held(), "{tool:?} caught on flesh torn away");
            assert_eq!(torn.stats.broken_skin, 0, "{tool:?} cut flesh torn away");
            let moved = torn
                .points
                .iter()
                .zip(&rest)
                .map(|(point, rest)| distance(point.position, *rest))
                .fold(0.0, f64::max);
            assert!(
                moved < 0.5,
                "{tool:?} shoved flesh torn away by {moved:.1} px"
            );
        }
    }

    #[test]
    fn blunt_tissue_contact_creates_contusion_without_tearing() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.contusion_load_threshold = 120.0;
        let mut world = World::new(materials);
        world.add_point(Vec2 { x: 130.0, y: 100.0 }, TissueLayer::Skin, false);

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 130.0,
                y: 100.0,
                vx: 900.0,
                vy: 0.0,
                power: 2.0,
                tool: ToolMode::Blunt,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(
            world.points[0].contusion > 0.0,
            "blunt load should leave a persistent tissue contusion"
        );
        assert_eq!(world.stats.broken_skin, 0);
        assert_eq!(world.stats.contusion_events, 1);
        assert_eq!(world.debug.contusion_events, 1);
    }

    #[test]
    fn contused_spring_tears_at_lower_load() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.contusion_tear_weakening = 0.50;
        let mut world = World::new(materials);
        world.debug.tool = ToolMode::Sharp;
        world.debug.impact = 1200.0;
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, false);
        let b = world.add_point(Vec2 { x: 100.0, y: 0.0 }, TissueLayer::Skin, false);
        world.add_spring(a, b, TissueLayer::Skin, 0.9, 1.68, 1000.0, false);
        world.points[a].contusion = 1.0;
        world.points[b].contusion = 1.0;
        world.points[a].load = 700.0;
        world.points[b].load = 700.0;
        // Loaded skin tears at 35% stretch, bruised skin a little sooner.
        world.points[b].position.x = 132.0;

        world.judge_springs();

        assert!(
            world.springs[0].broken,
            "contusion should lower the load/stretch needed for a damaged spring to tear"
        );
        assert_eq!(world.stats.broken_skin, 1);
        assert!(
            world.debug.max_tissue_softening > 0.0,
            "the tear judge should report local contusion-driven weakening"
        );
    }

    #[test]
    fn repeated_subcritical_load_fatigues_spring_until_it_tears() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.tissue_fatigue_stretch_threshold = 1.05;
        materials.tissue_fatigue_load_threshold = 500.0;
        materials.tissue_fatigue_rate = 0.08;
        materials.tissue_fatigue_decay = 0.0;
        materials.tissue_fatigue_tear_weakening = 0.45;
        // Each judging is a step of loading; the stretch must not set
        // meanwhile.
        materials.tissue_plastic_rate = 0.0;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, true);
        let b = world.add_point(Vec2 { x: 100.0, y: 0.0 }, TissueLayer::Skin, true);
        world.add_spring(a, b, TissueLayer::Skin, 0.9, 1.36, 1000.0, false);
        world.points[a].load = 760.0;
        world.points[b].load = 760.0;
        world.points[b].position.x = 121.0;
        world.points[b].previous.x = 121.0;

        world.judge_springs();
        assert!(
            !world.springs[0].broken,
            "a single subcritical load should accumulate fatigue without immediately tearing"
        );
        assert!(world.spring_wear[0].fatigue > 0.0);

        for _ in 0..24 {
            if world.springs[0].broken {
                break;
            }
            world.judge_springs();
        }

        assert!(
            world.springs[0].broken,
            "repeated subcritical load should become a tear once local fatigue weakens the spring"
        );
        assert_eq!(world.stats.broken_skin, 1);
        assert!(
            world.stats.tissue_fatigue_events > 0,
            "fatigue accumulation should be visible in cumulative telemetry"
        );
        assert!(
            world.debug.max_tissue_fatigue > 0.5,
            "spring solve should report the local fatigue that drove the tear"
        );
    }

    #[test]
    fn spring_fatigue_contributes_to_muscle_triangle_damage_detail() {
        let mut world = World::new(Materials::default());
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 0.0, y: 12.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 0.8, 1.9, 1100.0, true);
        world.add_spring(b, c, TissueLayer::Muscle, 0.8, 1.9, 1100.0, true);
        world.add_spring(c, a, TissueLayer::Muscle, 0.8, 1.9, 1100.0, true);
        world.add_triangle(a, b, c, TissueLayer::Muscle);
        world.spring_wear[0].fatigue = 0.80;

        world.update_triangle_damage();

        assert!(
            world.triangles[0].damage >= 0.30,
            "muscle detail should expose persistent spring fatigue before catastrophic failure"
        );
        assert!(
            world.triangle_alive(&world.triangles[0]),
            "fatigue detail should not immediately fail the whole muscle triangle"
        );
    }

    #[test]
    fn fiber_aligned_muscle_tear_reports_and_marks_local_detail() {
        let mut materials = Materials::default();
        materials.tissue_fatigue_rate = 0.0;
        materials.muscle_fiber_rupture_damage_floor = 0.62;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 20.0, y: 0.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 0.0, y: 20.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 0.8, 1.18, 9999.0, true);
        world.add_spring(b, c, TissueLayer::Muscle, 0.8, 9.0, 9999.0, false);
        world.add_spring(c, a, TissueLayer::Muscle, 0.8, 9.0, 9999.0, false);
        world.add_triangle(a, b, c, TissueLayer::Muscle);

        world.points[b].position.x = 28.0;
        world.judge_springs();
        world.update_triangle_damage();

        assert!(world.springs[0].broken);
        assert_eq!(world.stats.broken_muscle, 1);
        assert_eq!(world.stats.muscle_fiber_tears, 1);
        assert_eq!(world.debug.muscle_fiber_tears, 1);
        assert!(
            world.triangles[0].damage >= 0.62,
            "broken fiber-aligned muscle springs should feed local muscle detail"
        );
    }

    #[test]
    fn cross_fiber_muscle_tear_does_not_count_as_fiber_rupture() {
        let mut materials = Materials::default();
        materials.tissue_fatigue_rate = 0.0;
        materials.muscle_fiber_rupture_damage_floor = 0.62;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 20.0, y: 0.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 0.0, y: 20.0 }, TissueLayer::Muscle, false);
        world.add_spring(a, b, TissueLayer::Muscle, 0.8, 1.18, 9999.0, false);
        world.add_spring(b, c, TissueLayer::Muscle, 0.8, 9.0, 9999.0, false);
        world.add_spring(c, a, TissueLayer::Muscle, 0.8, 9.0, 9999.0, false);
        world.add_triangle(a, b, c, TissueLayer::Muscle);

        world.points[b].position.x = 28.0;
        world.judge_springs();
        world.update_triangle_damage();

        assert!(world.springs[0].broken);
        assert_eq!(world.stats.broken_muscle, 1);
        assert_eq!(world.stats.muscle_fiber_tears, 0);
        assert_eq!(world.debug.muscle_fiber_tears, 0);
        assert!(
            world.triangles[0].damage < materials.muscle_fiber_rupture_damage_floor,
            "ordinary cross-fiber muscle tears should not get fiber rupture detail"
        );
    }

    #[test]
    fn loaded_muscle_triangle_failure_creates_crush_rupture_bleeding() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.muscle_exposed_tear_impulse = 120.0;
        materials.muscle_crush_rupture_load_threshold = 180.0;
        materials.muscle_crush_rupture_damage_threshold = 0.90;
        materials.max_muscle_crush_ruptures_per_step = 2;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 0.0, y: 12.0 }, TissueLayer::Muscle, false);
        world.add_triangle(a, b, c, TissueLayer::Muscle);
        for point in [a, b, c] {
            world.points[point].load = 1900.0;
            world.points[point].exposure = 1.0;
        }

        world.update_triangle_damage();

        assert!(world.triangles[0].failed);
        assert_eq!(world.stats.muscle_crush_ruptures, 1);
        assert_eq!(world.debug.muscle_crush_ruptures, 1);
        // The wound it opened bleeds at the rate of what tore; with no skin
        // over it, out of the body.
        world.update_wounds(1.0);
        assert!(world.stats.emitted_fluid_particles + world.stats.internal_bleeding > 0);
        assert_eq!(world.stats.opened_wounds, 1);
    }

    #[test]
    fn quiet_muscle_triangle_damage_does_not_create_crush_rupture() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.muscle_exposed_tear_impulse = 900.0;
        materials.muscle_crush_rupture_load_threshold = 600.0;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, false);
        let b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Muscle, false);
        let c = world.add_point(Vec2 { x: 0.0, y: 12.0 }, TissueLayer::Muscle, false);
        world.add_triangle(a, b, c, TissueLayer::Muscle);
        for point in [a, b, c] {
            world.points[point].load = 420.0;
            world.points[point].exposure = 0.10;
        }

        world.update_triangle_damage();

        assert!(!world.triangles[0].failed);
        assert_eq!(world.stats.muscle_crush_ruptures, 0);
        assert_eq!(world.debug.muscle_crush_ruptures, 0);
        assert_eq!(world.stats.emitted_fluid_particles, 0);
        assert_eq!(world.stats.opened_wounds, 0);
    }

    #[test]
    fn sharp_deep_contact_lacerates_major_vessel_and_opens_pressure_wound() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.major_vessel_laceration_impulse = 240.0;
        materials.major_vessel_cut_radius = 8.0;
        let mut world = World::new(materials);
        let anchor_a = world.add_point(Vec2 { x: 48.0, y: -14.0 }, TissueLayer::Muscle, false);
        let anchor_b = world.add_point(Vec2 { x: 48.0, y: 14.0 }, TissueLayer::Muscle, false);
        world.add_vessel_segment(
            Vec2 { x: 48.0, y: -14.0 },
            Vec2 { x: 48.0, y: 14.0 },
            3.0,
            1.55,
        );
        world.points[anchor_a].exposure = 0.75;
        world.points[anchor_b].exposure = 0.75;

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 44.0,
                y: 0.0,
                vx: 900.0,
                vy: 0.0,
                power: 3.0,
                tool: ToolMode::Sharp,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(world.vessels[0].lacerated);
        assert_eq!(world.stats.vessel_lacerations, 1);
        assert_eq!(world.debug.vessel_lacerations, 1);
        assert_eq!(world.stats.opened_wounds, 1);
        assert!(
            world.wounds[0].pressure > 2.0,
            "major vessel damage should open a stronger pressure wound than ordinary tissue tears"
        );
    }

    #[test]
    fn quiet_blunt_contact_does_not_lacerate_major_vessel_by_proximity() {
        let mut materials = Materials::default();
        materials.gravity = 0.0;
        materials.max_fluid_particles = 32;
        materials.max_wound_sources = 8;
        materials.major_vessel_laceration_impulse = 900.0;
        materials.major_vessel_cut_radius = 8.0;
        let mut world = World::new(materials);
        world.add_point(Vec2 { x: 48.0, y: -14.0 }, TissueLayer::Muscle, false);
        world.add_point(Vec2 { x: 48.0, y: 14.0 }, TissueLayer::Muscle, false);
        world.add_vessel_segment(
            Vec2 { x: 48.0, y: -14.0 },
            Vec2 { x: 48.0, y: 14.0 },
            3.0,
            1.55,
        );

        world.move_tool_for_test(
            world.materials.fixed_dt,
            &InputState {
                active: true,
                down: true,
                x: 44.0,
                y: 0.0,
                vx: 180.0,
                vy: 0.0,
                power: 1.0,
                tool: ToolMode::Blunt,
                punches: [None; 4],
                leans: [None; 2],
                moves: [None; MOVES_A_STEP],
            },
        );

        assert!(!world.vessels[0].lacerated);
        assert_eq!(world.stats.vessel_lacerations, 0);
        assert_eq!(world.debug.vessel_lacerations, 0);
        assert_eq!(world.stats.opened_wounds, 0);
    }

    /// A loaded broken end driven across a major vessel, from a break that
    /// came out open or a closed one.
    fn fragment_tip_across_vessel(open_break: bool) -> World {
        let mut materials = Materials::default();
        materials.fragment_vessel_laceration_impulse = 90.0;
        materials.fragment_vessel_laceration_radius = 8.0;
        materials.max_fragment_vessel_lacerations_per_step = 1;
        let mut world = World::new(materials);

        world.add_vessel_segment(
            Vec2 { x: 100.0, y: 82.0 },
            Vec2 { x: 100.0, y: 118.0 },
            3.0,
            1.6,
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 68.0, y: 100.0 },
            Vec2 { x: 92.0, y: 100.0 },
            3.2,
            100.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].open_break = open_break;
        world.bones[fragment].broken_end = true;
        world.bones[fragment].load = 420.0;

        world.process_fragment_tip(
            fragment,
            Vec2 { x: 101.0, y: 100.0 },
            Vec2 { x: 74.0, y: 100.0 },
            Vec2 { x: 1.0, y: 0.0 },
            true,
        );
        world
    }

    #[test]
    fn closed_break_leaves_major_vessel_whole() {
        let world = fragment_tip_across_vessel(false);
        assert!(!world.vessels[0].lacerated);
        assert_eq!(world.stats.vessel_lacerations, 0);
    }

    #[test]
    fn fractured_fragment_tip_can_lacerate_major_vessel() {
        let world = fragment_tip_across_vessel(true);
        assert!(world.vessels[0].lacerated);
        assert_eq!(world.stats.vessel_lacerations, 1);
        assert_eq!(world.stats.fragment_vessel_lacerations, 1);
        assert_eq!(world.debug.fragment_vessel_lacerations, 1);
        assert!(
            world
                .wounds
                .iter()
                .any(|wound| wound.active && wound.pressure > 1.5),
            "fragment-driven vessel laceration should reuse the persistent pressure wound path"
        );
    }

    #[test]
    fn quiet_fragment_tip_does_not_lacerate_major_vessel_by_proximity() {
        let mut materials = Materials::default();
        materials.fragment_vessel_laceration_impulse = 900.0;
        materials.fragment_vessel_laceration_radius = 8.0;
        let mut world = World::new(materials);

        world.add_vessel_segment(
            Vec2 { x: 100.0, y: 82.0 },
            Vec2 { x: 100.0, y: 118.0 },
            3.0,
            1.6,
        );
        let fragment = world.add_bone_segment(
            Vec2 { x: 68.0, y: 100.0 },
            Vec2 { x: 92.0, y: 100.0 },
            3.2,
            100.0,
            false,
        );
        world.bones[fragment].fractured = true;
        world.bones[fragment].broken_end = true;
        world.bones[fragment].load = 20.0;

        world.process_fragment_tip(
            fragment,
            Vec2 { x: 96.0, y: 100.0 },
            Vec2 { x: 95.4, y: 100.0 },
            Vec2 { x: 1.0, y: 0.0 },
            true,
        );

        assert!(!world.vessels[0].lacerated);
        assert_eq!(world.stats.vessel_lacerations, 0);
        assert_eq!(world.stats.fragment_vessel_lacerations, 0);
        assert_eq!(world.debug.fragment_vessel_lacerations, 0);
    }

    #[test]
    fn repeated_subcritical_stretch_plastically_lengthens_spring_rest_shape() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.tissue_fatigue_rate = 0.0;
        materials.tissue_plastic_stretch_threshold = 1.04;
        materials.tissue_plastic_rate = 0.08;
        materials.tissue_plastic_limit = 0.35;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, true);
        let b = world.add_point(Vec2 { x: 100.0, y: 0.0 }, TissueLayer::Skin, true);
        world.add_spring(a, b, TissueLayer::Skin, 0.9, 2.20, 5000.0, false);
        let initial_rest = world.springs[0].rest;
        world.points[a].load = 900.0;
        world.points[b].load = 900.0;
        world.points[b].position.x = 138.0;

        world.judge_springs();

        assert!(
            !world.springs[0].broken,
            "subcritical plastic stretching should not require immediate rupture"
        );
        assert!(
            world.springs[0].rest > initial_rest,
            "loaded overstretch should lengthen the spring rest shape"
        );
        assert!(world.spring_wear[0].plastic_strain > 0.0);
        assert_eq!(world.stats.tissue_plastic_events, 1);
        assert!(world.debug.max_tissue_plasticity > 0.0);
    }

    #[test]
    fn loaded_crush_plastically_shortens_spring_rest_shape() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.tissue_fatigue_rate = 0.0;
        materials.tissue_plastic_compression_threshold = 0.86;
        materials.tissue_plastic_rate = 0.10;
        materials.tissue_plastic_limit = 0.35;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Muscle, true);
        let b = world.add_point(Vec2 { x: 100.0, y: 0.0 }, TissueLayer::Muscle, true);
        world.add_spring(a, b, TissueLayer::Muscle, 0.9, 2.20, 5000.0, true);
        let initial_rest = world.springs[0].rest;
        world.points[a].load = 900.0;
        world.points[b].load = 900.0;
        world.points[b].position.x = 62.0;

        world.judge_springs();

        assert!(
            world.springs[0].rest < initial_rest,
            "loaded compression should shorten the spring rest shape"
        );
        assert!(world.spring_wear[0].plastic_strain > 0.0);
        assert_eq!(world.stats.tissue_plastic_events, 1);
        assert!(world.debug.max_tissue_plasticity > 0.0);
    }

    #[test]
    fn stressed_skin_spring_propagates_from_existing_wound_edge() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.tear_propagation_stress_threshold = 0.20;
        materials.tear_propagation_fatigue_threshold = 0.60;
        materials.tear_propagation_load_threshold = 5000.0;
        materials.max_tear_propagations_per_step = 4;
        let mut world = World::new(materials);
        world.debug.tool = ToolMode::Sharp;
        world.debug.impact = 1200.0;
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, false);
        let b = world.add_point(Vec2 { x: 10.0, y: 0.0 }, TissueLayer::Skin, false);
        let c = world.add_point(Vec2 { x: 20.0, y: 0.0 }, TissueLayer::Skin, false);
        world.add_spring(a, b, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.add_spring(b, c, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.springs[0].broken = true;
        world.spring_wear[1].stress = 0.34;

        world.propagate_skin_tears();

        assert!(
            world.springs[1].broken,
            "a stressed skin edge adjacent to an existing wound should tear by propagation"
        );
        assert_eq!(world.stats.broken_skin, 1);
        assert_eq!(world.stats.tear_propagations, 1);
        assert_eq!(world.debug.tear_propagations, 1);
    }

    #[test]
    fn quiet_skin_spring_does_not_propagate_from_existing_wound_edge() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.tear_propagation_stress_threshold = 0.60;
        materials.tear_propagation_fatigue_threshold = 0.60;
        materials.tear_propagation_load_threshold = 5000.0;
        materials.max_tear_propagations_per_step = 4;
        let mut world = World::new(materials);
        let a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, false);
        let b = world.add_point(Vec2 { x: 10.0, y: 0.0 }, TissueLayer::Skin, false);
        let c = world.add_point(Vec2 { x: 20.0, y: 0.0 }, TissueLayer::Skin, false);
        world.add_spring(a, b, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.add_spring(b, c, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.springs[0].broken = true;
        world.spring_wear[1].stress = 0.12;

        world.propagate_skin_tears();

        assert!(
            !world.springs[1].broken,
            "tear propagation should require local stress, fatigue, or load"
        );
        assert_eq!(world.stats.tear_propagations, 0);
        assert_eq!(world.debug.tear_propagations, 0);
    }

    #[test]
    fn loaded_skin_cut_edge_delaminates_nearby_attachment() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.skin_flap_load_threshold = 120.0;
        materials.skin_flap_stress_threshold = 0.70;
        materials.skin_flap_cut_radius = 18.0;
        materials.max_skin_flap_detachments_per_step = 2;
        let mut world = World::new(materials);
        let skin_a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, false);
        let skin_b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Skin, false);
        let muscle = world.add_point(Vec2 { x: 0.0, y: 7.0 }, TissueLayer::Muscle, false);
        world.debug.tool = ToolMode::Sharp;
        world.debug.impact = 900.0;
        world.add_spring(skin_a, skin_b, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.add_attachment(skin_a, muscle);
        world.springs[0].broken = true;
        world.points[skin_a].load = 180.0;
        world.points[skin_b].load = 180.0;
        world.points[skin_a].exposure = 0.85;
        world.points[skin_b].exposure = 0.85;

        world.delaminate_skin_flaps_from_cut_edges();

        assert!(
            world.attachments[0].broken,
            "a loaded skin cut should peel nearby skin-muscle coupling"
        );
        assert_eq!(world.stats.broken_attachments, 1);
        assert_eq!(world.stats.skin_flap_detachments, 1);
        assert_eq!(world.debug.skin_flap_detachments, 1);
        assert!(world.points[muscle].exposure > 0.9);
    }

    #[test]
    fn quiet_skin_cut_edge_does_not_delaminate_attachment() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.max_wound_sources = 0;
        materials.skin_flap_load_threshold = 400.0;
        materials.skin_flap_stress_threshold = 0.60;
        materials.skin_flap_cut_radius = 18.0;
        materials.max_skin_flap_detachments_per_step = 2;
        let mut world = World::new(materials);
        let skin_a = world.add_point(Vec2 { x: 0.0, y: 0.0 }, TissueLayer::Skin, false);
        let skin_b = world.add_point(Vec2 { x: 12.0, y: 0.0 }, TissueLayer::Skin, false);
        let muscle = world.add_point(Vec2 { x: 0.0, y: 7.0 }, TissueLayer::Muscle, false);
        world.debug.tool = ToolMode::Sharp;
        world.debug.impact = 900.0;
        world.add_spring(skin_a, skin_b, TissueLayer::Skin, 0.8, 1.7, 1000.0, false);
        world.add_attachment(skin_a, muscle);
        world.springs[0].broken = true;
        world.points[skin_a].load = 80.0;
        world.points[skin_b].load = 80.0;
        world.points[skin_a].exposure = 0.20;
        world.points[skin_b].exposure = 0.20;

        world.delaminate_skin_flaps_from_cut_edges();

        assert!(
            !world.attachments[0].broken,
            "a quiet cut edge should not peel attachment by proximity alone"
        );
        assert_eq!(world.stats.skin_flap_detachments, 0);
        assert_eq!(world.debug.skin_flap_detachments, 0);
    }

    #[test]
    fn inactive_wound_source_keeps_following_its_tissue_anchor() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        let mut world = World::new(materials);
        let point = world.add_point(Vec2 { x: 10.0, y: 10.0 }, TissueLayer::Skin, false);
        world.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: -1.0 },
            TissueLayer::Skin,
            1.0,
            2.0,
            0.6,
        );
        world.wounds[0].active = false;
        world.wounds[0].clot = 1.0;
        world.points[point].position = Vec2 { x: 34.0, y: 18.0 };

        world.update_wound_anchors();

        assert_eq!(world.wounds[0].position, world.points[point].position);
    }

    #[test]
    fn loaded_tissue_reopens_clotted_wound_source() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.wound_reopen_load_threshold = 100.0;
        materials.wound_reopen_radius = 14.0;
        materials.wound_reopen_pressure_scale = 0.50;
        materials.wound_reopen_clot_loss = 0.25;
        materials.max_wound_reopens_per_step = 2;
        let mut world = World::new(materials);
        let point = world.add_point(Vec2 { x: 10.0, y: 10.0 }, TissueLayer::Skin, false);
        world.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: -1.0 },
            TissueLayer::Skin,
            1.0,
            2.0,
            0.6,
        );
        world.wounds[0].active = false;
        world.wounds[0].age = 2.0;
        world.wounds[0].pressure = 0.0;
        world.wounds[0].clot = 0.92;
        world.wounds[0].accumulator = 0.0;
        world.points[point].load = 180.0;

        world.disturb_wounds_from_loaded_tissue();

        assert!(
            world.wounds[0].active,
            "a loaded clotted wound source should become active again"
        );
        assert!(world.wounds[0].pressure > 0.0);
        assert!(world.wounds[0].clot < 0.92);
        assert!(world.wounds[0].accumulator > 0.0);
        assert_eq!(world.stats.wound_reopens, 1);
        assert_eq!(world.debug.wound_reopens, 1);
        assert_eq!(world.debug.active_wounds, 1);
    }

    #[test]
    fn quiet_tissue_does_not_reopen_clotted_wound_source() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        materials.wound_reopen_load_threshold = 100.0;
        materials.wound_reopen_radius = 14.0;
        let mut world = World::new(materials);
        let point = world.add_point(Vec2 { x: 10.0, y: 10.0 }, TissueLayer::Skin, false);
        world.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 0.0, y: -1.0 },
            TissueLayer::Skin,
            1.0,
            2.0,
            0.6,
        );
        world.wounds[0].active = false;
        world.wounds[0].age = 2.0;
        world.wounds[0].pressure = 0.0;
        world.wounds[0].clot = 0.92;
        world.points[point].load = 80.0;

        world.disturb_wounds_from_loaded_tissue();

        assert!(!world.wounds[0].active);
        assert_eq!(world.wounds[0].pressure, 0.0);
        assert_eq!(world.wounds[0].clot, 0.92);
        assert_eq!(world.stats.wound_reopens, 0);
        assert_eq!(world.debug.wound_reopens, 0);
    }

    #[test]
    fn fresh_trauma_on_a_clotted_wound_reopens_it_in_place() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 0;
        let mut world = World::new(materials);
        world.add_point(Vec2 { x: 10.0, y: 10.0 }, TissueLayer::Skin, false);
        let open_at = |world: &mut World, x: f64, y: f64| {
            world.open_wound(
                Vec2 { x, y },
                Vec2 { x: 0.0, y: -1.0 },
                TissueLayer::Skin,
                1.0,
                2.0,
                0.6,
            );
        };
        open_at(&mut world, 10.0, 10.0);
        world.wounds[0].active = false;
        world.wounds[0].age = 2.0;
        world.wounds[0].pressure = 0.0;
        world.wounds[0].clot = 0.92;

        // Damage elsewhere takes a new slot instead of recycling the clotted wound.
        open_at(&mut world, 200.0, 200.0);
        assert_eq!(world.wounds.len(), 2);
        assert!(!world.wounds[0].active);
        assert_eq!(world.wounds[0].position, Vec2 { x: 10.0, y: 10.0 });

        open_at(&mut world, 12.0, 11.0);
        assert_eq!(
            world.wounds.len(),
            2,
            "the old wound should reopen, not a new one"
        );
        assert!(world.wounds[0].active);
        assert!(world.wounds[0].clot <= 0.36);
        assert!(world.wounds[0].pressure > 0.0);
        assert_eq!(world.stats.opened_wounds, 2);
        assert_eq!(world.stats.wound_reopens, 1);

        // Fresh damage while it still bleeds merges without counting again.
        open_at(&mut world, 11.0, 10.0);
        assert_eq!(world.wounds.len(), 2);
        assert_eq!(world.stats.wound_reopens, 1);
    }

    #[test]
    fn sleeping_fragment_skips_fragment_contact_work() {
        let mut materials = Materials::default();
        materials.max_active_bone_fragments = 1;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 160.0, y: 100.0 },
            8.0,
            9999.0,
            false,
        );
        world.bones[bone].fractured = true;
        world.bones[bone].sleeping = true;
        world.add_point(Vec2 { x: 120.0, y: 105.0 }, TissueLayer::Muscle, false);

        world.solve_bone_fragment_tissue_contacts();
        world.solve_bone_fragment_repulsion();

        assert_eq!(world.debug.fragment_tissue_checks, 0);
        assert_eq!(world.debug.fragment_pair_checks, 0);
        assert_eq!(world.debug.active_fragments, 0);
    }

    #[test]
    fn landed_blood_lies_on_the_floor() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 4;
        materials.max_blood_stains = 8;
        let mut world = World::new(materials);

        world.release_blood(
            Vec2 { x: 100.0, y: 60.0 },
            Vec2 { x: 0.0, y: 1.0 },
            1,
            90.0,
            3.0,
            1.0,
        );
        for _ in 0..60 {
            world.predict_step(world.materials.fixed_dt, 220.0, 120.0);
        }

        assert_eq!(world.stats.blood_stain_deposits, 1, "the drop should land");
        assert!(
            world.fluids.iter().all(|fluid| fluid.life <= 0.0),
            "a drop that landed is part of the spot it made"
        );
        let pooled: f64 = world.blood_stains.iter().map(|stain| stain.volume).sum();
        assert!(
            (pooled - BLOOD_DROP_ML).abs() < 1.0e-12,
            "the floor holds the drop's blood: {pooled}"
        );
    }

    #[test]
    fn fluid_and_wound_caps_report_budget_replacements() {
        let mut materials = Materials::default();
        materials.max_fluid_particles = 1;
        materials.max_wound_sources = 1;
        materials.max_blood_stains = 1;
        let mut world = World::new(materials);

        world.release_blood(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 0.0, y: -1.0 },
            3,
            120.0,
            2.0,
            1.0,
        );
        assert_eq!(world.fluids.len(), 1);
        assert!(
            world.debug.fluid_budget_replacements > 0,
            "fluid ring buffer replacements should be visible in debug telemetry"
        );
        assert!(
            (world.stats.blood_unshown_ml - 2.0 * BLOOD_DROP_ML).abs() < 1.0e-12,
            "the drops replaced no longer show"
        );

        world.open_wound(
            Vec2 { x: 10.0, y: 10.0 },
            Vec2 { x: 1.0, y: 0.0 },
            TissueLayer::Skin,
            1.0,
            2.0,
            0.6,
        );
        world.open_wound(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: -1.0, y: 0.0 },
            TissueLayer::Muscle,
            1.0,
            2.0,
            0.8,
        );
        assert_eq!(world.wounds.len(), 1);
        assert_eq!(world.debug.wound_budget_replacements, 1);

        world.land_blood(10.0, 120.0, BLOOD_DROP_ML, 300.0);
        world.land_blood(110.0, 120.0, BLOOD_DROP_ML, 300.0);
        assert_eq!(world.blood_stains.len(), 1);
        assert_eq!(world.debug.blood_stain_budget_replacements, 1);
    }
}

pub fn distance(a: Vec2, b: Vec2) -> f64 {
    hypot(b.x - a.x, b.y - a.y)
}

pub fn signed_area(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) * 0.5
}

pub fn point_inside_layer(world: &World, point: Vec2, layer: TissueLayer) -> bool {
    world.triangles.iter().any(|triangle| {
        triangle.layer == layer
            && world.triangle_alive(triangle)
            && point_in_triangle(
                point,
                world.points[triangle.a].position,
                world.points[triangle.b].position,
                world.points[triangle.c].position,
            )
    })
}

pub fn validate_anatomy(world: &World, samples_per_bone: usize) -> AnatomyValidation {
    let mut validation = AnatomyValidation {
        skin_points: world
            .points
            .iter()
            .filter(|point| point.layer == TissueLayer::Skin)
            .count() as i32,
        muscle_points: world
            .points
            .iter()
            .filter(|point| point.layer == TissueLayer::Muscle)
            .count() as i32,
        ..AnatomyValidation::default()
    };
    let sample_count = samples_per_bone.max(2);
    for bone in &world.bones {
        let mut segment_outside_skin = false;
        let mut segment_outside_muscle = false;
        for i in 0..sample_count {
            let t = if sample_count == 1 {
                0.0
            } else {
                i as f64 / (sample_count - 1) as f64
            };
            let sample = bone_point(*bone, t);
            validation.bone_samples += 1;
            if !point_inside_layer(world, sample, TissueLayer::Skin) {
                validation.bone_samples_outside_skin += 1;
                segment_outside_skin = true;
            }
            if !point_inside_layer(world, sample, TissueLayer::Muscle) {
                validation.bone_samples_outside_muscle += 1;
                segment_outside_muscle = true;
            }
        }
        if segment_outside_skin {
            validation.bone_segments_outside_skin += 1;
        }
        if segment_outside_muscle {
            validation.bone_segments_outside_muscle += 1;
        }
    }
    validation
}

/// Whether a wound has healed enough that disturbing it counts as reopening.
fn wound_can_reopen(wound: &WoundSource) -> bool {
    let clot_gate = if wound.active {
        WOUND_REOPEN_ACTIVE_CLOT
    } else {
        WOUND_REOPEN_INACTIVE_CLOT
    };
    wound.age >= WOUND_REOPEN_MIN_AGE && wound.clot >= clot_gate
}

fn tool_profile(tool: ToolMode) -> ToolProfile {
    match tool {
        // A knife cuts what its edge crosses but barely moves or breaks bone.
        ToolMode::Sharp => ToolProfile {
            mass_scale: 0.72,
            tissue_push_scale: 0.38,
            tissue_load_scale: 2.05,
            contusion_scale: 0.42,
            bone_push_scale: 0.25,
            bone_load_scale: 0.30,
            fracture_scale: 3.2,
            cut_pressure_scale: 1.0,
            crush_tear_scale: 0.0,
            open_fracture_scale: 1.0,
            fluid_scale: 1.35,
            drag_scale: 0.72,
            rebound_scale: 0.58,
        },
        ToolMode::Heavy => ToolProfile {
            mass_scale: 1.85,
            tissue_push_scale: 1.24,
            tissue_load_scale: 0.15,
            contusion_scale: 1.55,
            bone_push_scale: 1.46,
            bone_load_scale: 1.0,
            fracture_scale: 1.0,
            cut_pressure_scale: 0.0,
            crush_tear_scale: 0.10,
            // About half its hardest breaks come out open, as from clubs and
            // iron bars (Nolan et al. 2000; Eames et al. 1997); a break it only
            // just makes stays closed.
            open_fracture_scale: 0.8,
            fluid_scale: 0.92,
            drag_scale: 0.82,
            rebound_scale: 1.42,
        },
        // A bat's broad barrel bruises far more than it tears. Swung at a
        // hanging arm, the barrel lies along the bone and spreads its blow
        // over it, which bends the bone about half as hard as a blow across
        // it would (`bending.rs`). Its smooth, rounded barrel rarely drives
        // a broken bone out through the skin: a fifth of fractures from bat
        // blows were open (Bryant et al. 1992), against 44% from clubs and
        // 70% of iron-bar victims (Nolan et al. 2000; Eames et al. 1997).
        ToolMode::Blunt => ToolProfile {
            tissue_load_scale: 0.05,
            open_fracture_scale: 1.5,
            ..ToolProfile::default()
        },
        // A fist's knuckles are padded, so it gives against the flesh it
        // strikes as wood and steel do not, and pushes it aside more softly;
        // it bruises far more than it tears and, rounded as a bat's barrel,
        // rarely drives a broken bone out through the skin. Pushing as hard
        // as the bat, a fist driven into the side of the head split its skin
        // in every run, where bare-knuckle fights show a cut over a whole
        // bout in about a quarter of fighters (Muzzi et al. 2022). How much
        // it gives against bone, which softens its blows there, is
        // `tool_stiffness`; how hard it strikes bone, its 2.9 kg
        // (`tool_mass_kg`).
        ToolMode::Fist => ToolProfile {
            mass_scale: 0.5,
            tissue_push_scale: 0.7,
            tissue_load_scale: 0.025,
            open_fracture_scale: 1.5,
            ..ToolProfile::default()
        },
    }
}

fn sample_point_contact(point: Vec2, shape: &ToolContactShape) -> ToolPointContact {
    let contact_point = lerp(
        shape.axis_start,
        shape.axis_end,
        segment_t(point, shape.axis_start, shape.axis_end),
    );
    let delta = subtract(point, contact_point);
    ToolPointContact {
        normal: normalized(delta, shape.blade_normal),
        distance: distance(point, contact_point),
    }
}

fn tool_organ_contact(
    shape: &ToolContactShape,
    organ: OrganRegion,
    extra_radius: f64,
) -> Option<OrganToolContact> {
    let tool_point = lerp(
        shape.axis_start,
        shape.axis_end,
        segment_t(organ.center, shape.axis_start, shape.axis_end),
    );
    let dx = (tool_point.x - organ.center.x) / organ.radius.x.max(EPSILON);
    let dy = (tool_point.y - organ.center.y) / organ.radius.y.max(EPSILON);
    let normalized_distance = (dx * dx + dy * dy).sqrt();
    let average_radius = ((organ.radius.x + organ.radius.y) * 0.5).max(1.0);
    let reach = if shape.cutting_edge {
        extra_radius.max(0.0) + shape.influence * 0.55
    } else {
        extra_radius.max(0.0) + shape.influence
    };
    let normalized_reach = (reach / average_radius).max(0.04);
    if normalized_distance > 1.0 + normalized_reach {
        return None;
    }
    let contact = if normalized_distance <= 1.0 {
        (1.0 - normalized_distance * 0.18).clamp(0.72, 1.0)
    } else {
        (1.0 - (normalized_distance - 1.0) / normalized_reach).clamp(0.0, 1.0)
    };
    if contact <= EPSILON {
        None
    } else {
        Some(OrganToolContact {
            tool_point,
            contact,
        })
    }
}

fn point_in_organ(point: Vec2, organ: OrganRegion) -> bool {
    let dx = (point.x - organ.center.x) / organ.radius.x.max(EPSILON);
    let dy = (point.y - organ.center.y) / organ.radius.y.max(EPSILON);
    dx * dx + dy * dy <= 1.0
}

fn remap_joint_end(
    joint_bone: &mut usize,
    joint_t: &mut f64,
    bone_index: usize,
    second_index: usize,
    break_t: f64,
    old_radius: f64,
    len: f64,
    overload: f64,
    broken: &mut bool,
    affected: &mut bool,
) {
    if *joint_bone != bone_index {
        return;
    }
    *affected = true;
    let original_t = *joint_t;
    let detach_zone = (0.05 + overload * 0.03 + old_radius / len.max(1.0)).clamp(0.05, 0.14);
    if (original_t - break_t).abs() <= detach_zone {
        *broken = true;
        return;
    }
    if original_t < break_t {
        *joint_t = (original_t / break_t.max(0.05)).clamp(0.0, 1.0);
    } else {
        *joint_bone = second_index;
        *joint_t = ((original_t - break_t) / (1.0 - break_t).max(0.05)).clamp(0.0, 1.0);
    }
}

fn apply_bone_anchor_delta(bone: &mut BoneSegment, t: f64, dx: f64, dy: f64) {
    if bone.pinned {
        return;
    }
    let t = t.clamp(0.0, 1.0);
    bone.a.x += dx * (1.0 - t);
    bone.a.y += dy * (1.0 - t);
    bone.b.x += dx * t;
    bone.b.y += dy * t;
}

/// Moves a bone as `apply_bone_anchor_delta` does, where it is and where it
/// was alike, so the move gives it no speed.
fn shift_bone_anchor(bone: &mut BoneSegment, t: f64, delta: Vec2) {
    if bone.pinned {
        return;
    }
    let t = t.clamp(0.0, 1.0);
    let (shift_a, shift_b) = (scale(delta, 1.0 - t), scale(delta, t));
    bone.a = add(bone.a, shift_a);
    bone.b = add(bone.b, shift_b);
    bone.previous_a = add(bone.previous_a, shift_a);
    bone.previous_b = add(bone.previous_b, shift_b);
}

fn rotate_bone_around_center(bone: &mut BoneSegment, angle: f64) {
    if bone.pinned || angle.abs() <= EPSILON {
        return;
    }
    let center = midpoint(bone.a, bone.b);
    bone.a = rotate_around(bone.a, center, angle);
    bone.b = rotate_around(bone.b, center, angle);
}

fn apply_bone_torque(
    materials: &Materials,
    debug: &mut ContactDebug,
    bone: &mut BoneSegment,
    contact: Vec2,
    impulse: Vec2,
) {
    if bone.pinned {
        return;
    }
    let center = midpoint(bone.a, bone.b);
    let lever = subtract(contact, center);
    let inertia = (bone.rest_length * bone.rest_length * bone.radius.max(1.0)).max(12.0);
    let torque = cross(lever, impulse);
    bone.angular_velocity =
        (bone.angular_velocity + torque / inertia * materials.bone_torque_scale).clamp(-36.0, 36.0);
    if bone.fractured || bone.splinter {
        debug.max_bone_angular_speed = debug
            .max_bone_angular_speed
            .max(bone.angular_velocity.abs());
    }
}

fn fragment_tissue_fallback_normal(bone: BoneSegment, point: Vec2, t: f64) -> Vec2 {
    let tangent = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
    let mut normal = Vec2 {
        x: -tangent.y,
        y: tangent.x,
    };
    let anchor = bone_point(bone, t);
    let center = midpoint(bone.a, bone.b);
    let point_side = dot(subtract(point, center), normal);
    if point_side < 0.0 {
        normal = scale(normal, -1.0);
    }
    if t < 0.18 && (bone.broken_start || bone.splinter) {
        normal = normalized(add(normal, bone.broken_start_normal), normal);
    } else if t > 0.82 && (bone.broken_end || bone.splinter) {
        normal = normalized(add(normal, bone.broken_end_normal), normal);
    } else if distance_sq(anchor, point) <= EPSILON {
        normal = normalized(subtract(point, center), normal);
    }
    normal
}

/// Damps how fast `bone` moves against what it presses on across `normal`,
/// which travels `against` in the same time: into it, and along it. Damped
/// against the world instead, a broken piece lying in a limb stood still in
/// the air, and held the limb up with it once the body stood free.
fn damp_bone_velocity_against_contact(
    bone: &mut BoneSegment,
    normal: Vec2,
    against: Vec2,
    normal_damping: f64,
    tangential_damping: f64,
) {
    if bone.pinned {
        return;
    }
    damp_bone_endpoint_velocity(
        bone.a,
        &mut bone.previous_a,
        normal,
        against,
        normal_damping,
        tangential_damping,
    );
    damp_bone_endpoint_velocity(
        bone.b,
        &mut bone.previous_b,
        normal,
        against,
        normal_damping,
        tangential_damping,
    );
}

fn damp_bone_endpoint_velocity(
    current: Vec2,
    previous: &mut Vec2,
    normal: Vec2,
    against: Vec2,
    normal_damping: f64,
    tangential_damping: f64,
) {
    let velocity = subtract(subtract(current, *previous), against);
    let normal_speed = dot(velocity, normal);
    let normal_velocity = scale(normal, normal_speed);
    let tangent_velocity = subtract(velocity, normal_velocity);
    let kept_normal = if normal_speed > 0.0 {
        scale(normal_velocity, 1.0 - normal_damping.clamp(0.0, 0.94))
    } else {
        normal_velocity
    };
    let kept_tangent = scale(tangent_velocity, 1.0 - tangential_damping.clamp(0.0, 0.84));
    let damped = add(kept_normal, kept_tangent);
    *previous = subtract(current, add(damped, against));
}

fn point_in_triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let d1 = (p.x - b.x) * (a.y - b.y) - (a.x - b.x) * (p.y - b.y);
    let d2 = (p.x - c.x) * (b.y - c.y) - (b.x - c.x) * (p.y - c.y);
    let d3 = (p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y);
    let has_negative = d1 < -EPSILON || d2 < -EPSILON || d3 < -EPSILON;
    let has_positive = d1 > EPSILON || d2 > EPSILON || d3 > EPSILON;
    !(has_negative && has_positive)
}

fn segment_t(point: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = subtract(b, a);
    let len_sq = dot(ab, ab);
    if len_sq <= EPSILON {
        return 0.0;
    }
    (dot(subtract(point, a), ab) / len_sq).clamp(0.0, 1.0)
}

fn closest_segment_points(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> SegmentClosestPoints {
    let d_a = subtract(a1, a0);
    let d_b = subtract(b1, b0);
    let r = subtract(a0, b0);
    let len_a = dot(d_a, d_a);
    let len_b = dot(d_b, d_b);
    let d_bf = dot(d_b, r);
    let mut t_a: f64;
    let t_b: f64;

    if len_a <= EPSILON && len_b <= EPSILON {
        t_a = 0.0;
        t_b = 0.0;
    } else if len_a <= EPSILON {
        t_a = 0.0;
        t_b = (d_bf / len_b).clamp(0.0, 1.0);
    } else {
        let d_ac = dot(d_a, r);
        if len_b <= EPSILON {
            t_b = 0.0;
            t_a = (-d_ac / len_a).clamp(0.0, 1.0);
        } else {
            let d_ab = dot(d_a, d_b);
            let denom = len_a * len_b - d_ab * d_ab;
            t_a = if denom > EPSILON {
                ((d_ab * d_bf - d_ac * len_b) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t_b_numer = d_ab * t_a + d_bf;
            if t_b_numer < 0.0 {
                t_b = 0.0;
                t_a = (-d_ac / len_a).clamp(0.0, 1.0);
            } else if t_b_numer > len_b {
                t_b = 1.0;
                t_a = ((d_ab - d_ac) / len_a).clamp(0.0, 1.0);
            } else {
                t_b = t_b_numer / len_b;
            }
        }
    }
    let point_a = lerp(a0, a1, t_a);
    let point_b = lerp(b0, b1, t_b);
    SegmentClosestPoints {
        t_a,
        t_b,
        point_a,
        point_b,
        distance: distance(point_a, point_b),
    }
}

/// Where `point` sits from `t` along `bone`, along the bone and across it (a
/// quarter turn counterclockwise from `a` to `b`), in pixels.
fn bone_tie_frame(bone: &BoneSegment, t: f64, point: Vec2) -> (f64, f64) {
    let offset = subtract(point, bone_point(*bone, t));
    let along = normalized(subtract(bone.b, bone.a), Vec2 { x: 0.0, y: 1.0 });
    (
        dot(offset, along),
        dot(
            offset,
            Vec2 {
                x: -along.y,
                y: along.x,
            },
        ),
    )
}

/// Where `anchor` lies from the point `t` along `bone`, along the bone and
/// across it, in pixels, as `BoneJoint::hold` keeps it: stretched to
/// `reach` from that point, or as it lies for a `reach` of zero.
fn joint_hold_offset(bone: &BoneSegment, t: f64, anchor: Vec2, reach: f64) -> Vec2 {
    let (along, across) = bone_tie_frame(bone, t, anchor);
    let gap = hypot(along, across);
    let stretch = if reach <= 0.0 {
        1.0
    } else if gap > EPSILON {
        reach / gap
    } else {
        0.0
    };
    Vec2 {
        x: along * stretch,
        y: across * stretch,
    }
}

/// Where joint `joint` sits on its first bone, `bone`, whose ends lie at
/// `a` and `b`: `t_a` along its line, and off it by the joint's seat
/// (`BoneJoint::seat`), which turns and slides with the bone.
pub(crate) fn joint_seat(joint: &BoneJoint, bone: &BoneSegment, a: Vec2, b: Vec2) -> Vec2 {
    if joint.seat == Vec2::default() {
        return lerp(a, b, joint.t_a);
    }
    let length = bone.rest_length.max(EPSILON);
    let along = subtract(b, a);
    add(
        lerp(a, b, joint.t_a + joint.seat.x / length),
        scale(
            Vec2 {
                x: -along.y,
                y: along.x,
            },
            joint.seat.y / length,
        ),
    )
}

/// A break kicks its pieces by moving their ends and where they were, as a
/// step's motion; `share` of that kick is kept, so a break within a substep
/// throws its pieces as fast as one between steps. `travel_a` and
/// `travel_b` are how far the ends were moving already.
fn scale_kick(piece: &mut BoneSegment, travel_a: Vec2, travel_b: Vec2, share: f64) {
    if share >= 1.0 {
        return;
    }
    let kick_a = subtract(subtract(piece.a, piece.previous_a), travel_a);
    let kick_b = subtract(subtract(piece.b, piece.previous_b), travel_b);
    piece.previous_a = subtract(piece.a, add(travel_a, scale(kick_a, share)));
    piece.previous_b = subtract(piece.b, add(travel_b, scale(kick_b, share)));
}

/// What a piece `length` long and `radius` thick broken off `bone` weighs.
pub(super) fn piece_mass(bone: &BoneSegment, length: f64, radius: f64) -> f64 {
    let whole = bone.rest_length.max(EPSILON) * bone.radius * bone.radius;
    (bone.mass * length * radius * radius / whole.max(EPSILON)).max(0.02)
}

fn bone_point(bone: BoneSegment, t: f64) -> Vec2 {
    Vec2 {
        x: bone.a.x + (bone.b.x - bone.a.x) * t,
        y: bone.a.y + (bone.b.y - bone.a.y) * t,
    }
}

fn bone_anchor_velocity(bone: BoneSegment, t: f64) -> Vec2 {
    subtract(
        bone_point(bone, t),
        lerp(bone.previous_a, bone.previous_b, t.clamp(0.0, 1.0)),
    )
}

fn constrain_fragment_endpoint_to_floor(
    materials: Materials,
    dt: f64,
    point: &mut Vec2,
    previous: &mut Vec2,
    floor_y: f64,
) -> (bool, bool) {
    if point.y <= floor_y {
        return (false, false);
    }

    let velocity = subtract(*point, *previous);
    let speed = hypot(velocity.x, velocity.y) / dt.max(EPSILON);
    let resting = speed < materials.fragment_floor_rest_speed.max(1.0);
    point.y = floor_y;

    let tangent_retention = (1.0 - materials.fragment_floor_friction).clamp(0.0, 1.0);
    previous.x = point.x - velocity.x * tangent_retention;
    if velocity.y > 0.0 {
        let normal_retention = if resting {
            0.0
        } else {
            (1.0 - materials.fragment_floor_normal_damping).clamp(0.0, 0.55)
        };
        previous.y = point.y - velocity.y * normal_retention;
    } else {
        previous.y = previous.y.min(point.y);
    }

    (true, resting)
}

fn bone_angle(bone: BoneSegment) -> f64 {
    libm::atan2(bone.b.y - bone.a.y, bone.b.x - bone.a.x)
}

fn free_bone_fragment(bone: BoneSegment) -> bool {
    !bone.pinned && (bone.fractured || bone.splinter)
}

fn awake_free_bone_fragment(bone: BoneSegment) -> bool {
    free_bone_fragment(bone) && !bone.sleeping
}

fn fragment_endpoint_speed(bone: BoneSegment, dt: f64) -> f64 {
    distance(bone.a, bone.previous_a).max(distance(bone.b, bone.previous_b)) / dt.max(EPSILON)
}

fn bone_contact_mass(bone: BoneSegment, scale: f64) -> f64 {
    (bone.rest_length * bone.radius.max(1.0) * bone.radius.max(1.0) * scale.max(0.1)).max(1.0)
}

/// Point `index` belonged to flesh at the start of the step (see
/// [`World::flesh_points`]); a point the mask does not cover yet counts.
/// Skin is open along this spring: it broke, a blade cut across it, or it
/// is a lip of an opened cut.
fn spring_opens_skin(spring: &Spring, wear: &SpringWear) -> bool {
    spring.broken || wear.cut || wear.twin != MISSING_SPRING
}

fn is_flesh(flesh: &[bool], index: usize) -> bool {
    flesh.get(index).copied().unwrap_or(true)
}

fn distance_to_segment(point: Vec2, a: Vec2, b: Vec2) -> f64 {
    distance(point, lerp(a, b, segment_t(point, a, b)))
}

fn segment_aabb(a: Vec2, b: Vec2, margin: f64) -> Aabb {
    let margin = margin.max(0.0);
    Aabb {
        min: Vec2 {
            x: a.x.min(b.x) - margin,
            y: a.y.min(b.y) - margin,
        },
        max: Vec2 {
            x: a.x.max(b.x) + margin,
            y: a.y.max(b.y) + margin,
        },
    }
}

fn distance_sq(a: Vec2, b: Vec2) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    dx * dx + dy * dy
}

/// The index after `index` round a loop of `count`, as `(index + 1) % count`
/// gives it, without the division a remainder costs in the hot loops that
/// go round outlines: an index within the loop is followed by the next, or
/// by the first after the last.
#[inline]
fn next_around(index: usize, count: usize) -> usize {
    let next = index + 1;
    if next < count {
        next
    } else {
        next % count
    }
}

fn lerp(a: Vec2, b: Vec2, t: f64) -> Vec2 {
    Vec2 {
        x: a.x + (b.x - a.x) * t,
        y: a.y + (b.y - a.y) * t,
    }
}

/// Past how many radians an angle is wild: no bone or joint of a body in one
/// piece turns through a thousandth of it in a play.
const WILD_ANGLE: f64 = 1.0e6;

/// `angle`, or for a wild one the same way round within a turn of nothing. A
/// body that has blown up turns by 10^18 radians, from which taking a turn off
/// leaves the same number, so counted round a turn at a time it hung the play
/// (a fighter pulled apart by a bug, `self_harm::print_self_harm`, 2026-12-19).
fn tame_angle(angle: f64) -> f64 {
    if angle.abs() > WILD_ANGLE {
        angle % (2.0 * PI)
    } else {
        angle
    }
}

fn wrap_angle(angle: f64) -> f64 {
    let mut angle = tame_angle(angle);
    while angle > PI {
        angle -= PI * 2.0;
    }
    while angle < -PI {
        angle += PI * 2.0;
    }
    angle
}

fn rotate_around(point: Vec2, pivot: Vec2, angle: f64) -> Vec2 {
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    let dx = point.x - pivot.x;
    let dy = point.y - pivot.y;
    Vec2 {
        x: pivot.x + dx * c - dy * s,
        y: pivot.y + dx * s + dy * c,
    }
}

fn add(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: a.x + b.x,
        y: a.y + b.y,
    }
}

fn subtract(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: a.x - b.x,
        y: a.y - b.y,
    }
}

fn scale(value: Vec2, amount: f64) -> Vec2 {
    Vec2 {
        x: value.x * amount,
        y: value.y * amount,
    }
}

fn clamp_magnitude(value: Vec2, max_length: f64) -> Vec2 {
    let len = hypot(value.x, value.y);
    if len <= max_length.max(0.0) || len <= EPSILON {
        value
    } else {
        scale(value, max_length / len)
    }
}

fn cross(a: Vec2, b: Vec2) -> f64 {
    a.x * b.y - a.y * b.x
}

fn dot(a: Vec2, b: Vec2) -> f64 {
    a.x * b.x + a.y * b.y
}

fn midpoint(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: (a.x + b.x) * 0.5,
        y: (a.y + b.y) * 0.5,
    }
}

fn normalized(value: Vec2, fallback: Vec2) -> Vec2 {
    let len = hypot(value.x, value.y);
    if len <= EPSILON {
        fallback
    } else {
        Vec2 {
            x: value.x / len,
            y: value.y / len,
        }
    }
}

fn hypot(x: f64, y: f64) -> f64 {
    (x * x + y * y).sqrt()
}
