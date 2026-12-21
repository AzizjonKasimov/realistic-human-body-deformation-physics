//! Side-view fighters moved by the movement AI, two in one world, as the
//! game plays them when `Materials::fighters_by_ai` is on: each stands,
//! steps toward the other fighter or away, and throws a jab or a cross. One
//! AI moves every move (`one_ai.rs`, built in as `src/trained/free.bin`):
//! from what it sees of the fighter's own body, the move asked for, how long
//! ago that move began, and where the other's jaw is, it aims each joint
//! anywhere in its range, as it learned to practising in pairs
//! (`pairs.rs`); the mirrored second fighter is moved as the mirror image of
//! the first. A training run's AIs of one move each, which follow their
//! moves' recordings (`follow::Follower`, `training::Env`), still play when
//! a tool chooses them (`use_ais_from`).
//!
//! The game tells a fighter its moves as it tells any side-view fighter
//! (`World::command`), and every key goes straight to the AI, with no rule
//! of the game's around it (the plan's step 2, 2026-12-05): a jab or a cross
//! is asked of the AI at its next action, whatever the fighter is doing, a
//! punch thrown again included, and stays its move until its fist is back
//! at its guard or another key comes; a step asked for walks it on that way
//! for about as long as a step takes, and the game's held step keys keep it
//! walking, a step pressed during a punch at once; nothing steps it back
//! from the other fighter or stops it short of it, which the AI is to learn
//! for itself; and it stands in its guard when asked for nothing. No AI has
//! learned to lean back, duck, or block yet, so a fighter moved by the AI
//! takes no notice of them.
//!
//! What the game reads follows from that: its fist landing on the other
//! fighter lands as the hand-written punches' fists land (`land_strikes`),
//! counted in `World::landed_punches` and knocking a fighter out by the
//! head's turn as any blow does, since its punch is a strike from its key
//! until its fist is back at its guard (`World::choose_move`,
//! `World::follow_punch`), its fist swept for what it meets every step on
//! the way, however fast it goes; `World::fighter_doing` reads its punch
//! and its walking as steps; and `World::fighter_stands` where its feet
//! are.
//!
//! While the AI moves a fighter, the hold on its hips is off, as it was
//! while the AI learned (`World::carry_strength_of`): what keeps it up is
//! the AI's. A fighter that goes down, knocked out, fallen, or leaning past
//! where training called it fallen, is the engine's hand-written moves' to
//! get up (`rise.rs`), with the hold on as they need it, and the AI takes it
//! again from its guard once it stands.

use super::follow::{
    action_seconds, action_turns, chest_lean, driven, fighter_of, has_toes, leg_flung,
    read_fighter, target_inputs, Follower, Reading,
};
use super::mover::{Driven, Move, Mover};
use super::one_ai::{self, FIST_SET_OFF};
use super::play::Policy;
use super::rise::Down;
use super::training::{
    Clip, Practice, ACTION_SIZE, AIM_APART, AIM_SHARE, FALLEN_HIPS, FALLEN_LEAN, HIT_DISTANCE,
    METRES, POSE_JOINTS, STEPS_PER_ACTION,
};
use super::*;
use crate::profile::{self, Place, Side};

/// Steps of the world a fighter stands in its stance, its hips held, before
/// the AI takes it, as the fight begins and once it has got up again: as
/// `training::Env::new` settles the fighter every AI learned to move from.
/// Taken at once as it stood up out of getting up's crouch, still moving,
/// a fighter fell straight back down.
const SETTLE_STEPS: u32 = 60;
/// How long a step asked for (`Move::StepIn`, `Move::StepOut`) walks the
/// fighter on, in seconds, as long as a hand-written step takes
/// (`mover::STEP_SECONDS`): the game asks for the next step once a step is
/// over while its step key is held, as it does of a hand-written fighter.
const WALK_SECONDS: f64 = 0.6;
/// How long past that the fighter goes on walking before it stands, so that
/// the next step the game asks for, on the step after this one is over,
/// carries the walk on without a moment of standing between them.
const WALK_GRACE: f64 = 0.1;
/// The longest a punch's fist is taken to go out once it has set off, and
/// to come back, in seconds: a boxer's cross takes 0.31 s from the fist
/// starting to the impact (Cheraghi et al. 2014).
const PUNCH_OUT_MOST: f64 = 0.35;
const PUNCH_BACK_MOST: f64 = 0.5;
/// How long a punch asked for waits for its fist to set off, in seconds,
/// before the fighter goes back to what is held: an AI that has not thrown
/// it by then is not throwing it.
const PUNCH_WAITS: f64 = 1.0;
/// How long a punch goes out undisturbed, in seconds from its key: the key of
/// the next punch waits so long for it (`pair_env.PUNCH_GOES_OUT`). Every key
/// taken at once, as before 2026-12-21, it cut the punch before it off half
/// way, and of a player's keys in quick succession about half the punches
/// never arrived (the user: "the AI's were looking really hesitant or
/// restricted to punch").
const PUNCH_GOES_OUT: f64 = 0.2;
/// How long after its key a punch's fist may land as a punch's, at most, in
/// seconds (`Mover::strike_driven`'s time out): set off as late as a punch
/// waits and then taking as long as a fist takes out. The punch ends sooner
/// once its fist is back at its guard (`World::follow_punch`).
const PUNCH_LANDS_FOR: f64 = PUNCH_WAITS + PUNCH_OUT_MOST;

/// The AIs built into the engine, one for each move a fighter makes,
/// written by `tools/motion/export_policy.py` into `src/trained/`: those
/// the Moves page plays.
pub(super) struct TrainedAis {
    policies: Vec<(Clip, Policy)>,
    /// One AI for all of a fighter's moves (`one_ai.rs`), moving it in
    /// place of `policies`, if a run made one (`free.bin`).
    free: Option<Policy>,
}

impl std::fmt::Debug for TrainedAis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainedAis")
            .field(
                "moves",
                &self
                    .policies
                    .iter()
                    .map(|(clip, _)| clip.name())
                    .collect::<Vec<_>>(),
            )
            .field("one_for_all", &self.free.is_some())
            .finish()
    }
}

impl TrainedAis {
    /// The AIs in `folder`, a move's in each `<move>.bin`, as a training run
    /// exports them (`train.py`'s `ais/`): for the checks that play a run's
    /// AIs in a world of two fighters before they are built in (`RP_AIS`,
    /// `use_ais_from`).
    /// A folder with `free.bin`, one AI for all moves (`train.py
    /// --one-ai`), has that AI move the fighters; the moves' own AIs in it,
    /// if any, are kept for copying (`one_ai::teacher_action`). Built for
    /// the browser too, where no folder can be read, since training's
    /// `PairVecEnv::new` names it on every target.
    pub(super) fn from_folder(folder: &std::path::Path) -> Result<TrainedAis, String> {
        let read = |name: &str| -> Result<Option<Policy>, String> {
            let path = folder.join(name);
            if !path.exists() {
                return Ok(None);
            }
            let bytes =
                std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            Policy::from_bytes(&bytes).map(Some)
        };
        let free = read("free.bin")?;
        let mut policies = Vec::new();
        for clip in [
            Clip::Advance,
            Clip::Retreat,
            Clip::Stand,
            Clip::Jab,
            Clip::Cross,
        ] {
            match read(&format!("{}.bin", clip.name()))? {
                Some(policy) => policies.push((clip, policy)),
                None if free.is_none() => {
                    return Err(format!(
                        "{}: no {}.bin and no free.bin",
                        folder.display(),
                        clip.name()
                    ))
                }
                None => {}
            }
        }
        Ok(TrainedAis { policies, free })
    }

    /// The one AI for all moves, if there is one.
    #[cfg(test)]
    pub(super) fn one_for_all(&self) -> Option<&Policy> {
        self.free.as_ref()
    }

    pub(super) fn policy(&self, clip: Clip) -> &Policy {
        &self
            .policies
            .iter()
            .find(|(move_, _)| *move_ == clip)
            .expect("an AI for every move a fighter makes")
            .1
    }
}

/// AIs a tool chose in place of those built in (`use_ais_from`), with the
/// body they learned on.
#[cfg(not(target_arch = "wasm32"))]
struct ChosenAis {
    ais: TrainedAis,
    /// Their run's settings (`run_body`), which `built_in_body` gives in
    /// place of the built-in AI's.
    body: Vec<(String, String)>,
}

/// The AIs a tool chose in place of those built in (`use_ais_from`).
#[cfg(not(target_arch = "wasm32"))]
static CHOSEN_AIS: std::sync::OnceLock<ChosenAis> = std::sync::OnceLock::new();

/// Has every fighter the AI moves from now on moved by the AIs in `folder`,
/// as a training run exports them (`train.py`'s `ais/`), in place of those
/// built in, and built on the body they learned on, the folder's
/// `settings.txt` (`run_body`), in place of the built-in AI's: for the tools
/// that play a run's AIs in the game's fights before they are built in
/// (`RP_AIS`: `strike_scenarios --side-fights`, the app's capture mode, and
/// the Fight game and its bout trial; `tools\motion\play_ai.ps1`). Once only,
/// before any fighter the AI moves is made. Until 2026-12-17 chosen AIs
/// brought no body, so the game, which gives no settings of its own, built
/// their fighters without their run's (the boxer's stance, stiff feet, the
/// muscle model), and only the tools that take `--set` could give it back.
#[cfg(not(target_arch = "wasm32"))]
pub fn use_ais_from(folder: &std::path::Path) -> Result<(), String> {
    let chosen = ChosenAis {
        ais: TrainedAis::from_folder(folder)?,
        body: run_body(folder)?,
    };
    CHOSEN_AIS
        .set(chosen)
        .map_err(|_| "the AIs were chosen already".to_string())
}

/// The settings a training run's fighters learned on, from its `ais`
/// folder's `settings.txt` (a `NAME=VALUE` a line, as `train.py` and
/// `export_to_engine.py` write it, Windows line endings or not), each
/// checked as `--set` checks it; none for a folder without one, whose
/// fighters learned on the body as the AIs learn
/// (`training::as_the_ais_learned`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_body(folder: &std::path::Path) -> Result<Vec<(String, String)>, String> {
    let path = folder.join("settings.txt");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text =
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let body = settings_in(&text);
    crate::apply_settings(&mut Materials::default(), &body)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(body)
}

/// The `NAME=VALUE` lines of a settings file, as `(NAME, VALUE)` pairs.
fn settings_in(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| line.trim().split_once('='))
        .map(|(name, value)| (name.trim().to_string(), value.trim().to_string()))
        .collect()
}

/// The body the AI moving the game's fighters learned on, as `NAME=VALUE`
/// settings laid over `training::as_the_ais_learned`, for the fighters the
/// game has it move (`create_side_fighters_at`): the built-in AI's run's
/// `settings.txt` (`src/trained/free_settings.txt`), or, when a tool chose
/// other AIs (`use_ais_from`), theirs. Kept beside the AI so that the two
/// change together: an AI moving a body it did not learn on moves it badly,
/// and one whose inputs differ is refused (`Policy::act`). Training and the
/// read-outs build their fighters with their runs' own settings
/// (`create_side_fighters_with`), and the Moves page its own AIs' body.
pub(crate) fn built_in_body() -> Vec<(String, String)> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(chosen) = CHOSEN_AIS.get() {
        return chosen.body.clone();
    }
    settings_in(include_str!("../trained/free_settings.txt"))
}

/// The AI built into the engine for the game's fighters, read once: the
/// one AI for all moves (`src/trained/free.bin`, `one_ai.rs`; since engine
/// v0.23 run learner15, 2026-12-08: 15 minutes of practice in pairs on the
/// boxer's body, `built_in_body`, its own aims taught to be smooth,
/// punches paid for good form whether or not they land, an unasked punch
/// and a hand off its guard priced), or the AIs a tool chose
/// (`use_ais_from`). Only a world whose fighters it moves reaches it, so a
/// build that never makes one, such as the sandbox's page, leaves it out;
/// the moves' own AIs in `src/trained/` are the Moves page's
/// (`src/bin/moves.rs`).
pub(super) fn trained_ais() -> &'static TrainedAis {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(chosen) = CHOSEN_AIS.get() {
        return &chosen.ais;
    }
    static AIS: std::sync::OnceLock<TrainedAis> = std::sync::OnceLock::new();
    AIS.get_or_init(|| TrainedAis {
        policies: Vec::new(),
        free: Some(
            Policy::from_bytes(include_bytes!("../trained/free.bin")).expect("a trained AI"),
        ),
    })
}

/// The moves' own AIs in `src/trained/`, the Moves page's: for the tests
/// that copy them into the one AI (`pairs.rs`).
#[cfg(test)]
pub(super) fn per_move_ais() -> &'static TrainedAis {
    static AIS: std::sync::OnceLock<TrainedAis> = std::sync::OnceLock::new();
    AIS.get_or_init(|| {
        let load = |bytes: &[u8]| Policy::from_bytes(bytes).expect("a trained AI");
        TrainedAis {
            policies: vec![
                (
                    Clip::Advance,
                    load(include_bytes!("../trained/advance.bin")),
                ),
                (
                    Clip::Retreat,
                    load(include_bytes!("../trained/retreat.bin")),
                ),
                (Clip::Stand, load(include_bytes!("../trained/stand.bin"))),
                (Clip::Jab, load(include_bytes!("../trained/jab.bin"))),
                (Clip::Cross, load(include_bytes!("../trained/cross.bin"))),
            ],
            free: None,
        }
    })
}

/// The hand a punch is thrown with: the jab's the lead, the cross's the
/// rear.
/// How many times their share the hips count in the move list's pay: the
/// practice's `target_hips`, or 1, as before, where it is unset.
fn hips_weight(target_hips: f64) -> f64 {
    if target_hips > 0.0 {
        target_hips
    } else {
        1.0
    }
}

fn punching_side(clip: Clip) -> Side {
    if clip == Clip::Cross {
        Side::Rear
    } else {
        Side::Lead
    }
}

/// A punch under way (`AiMover::punching`), a strike from its key
/// (`Mover::strike_driven`): its hand, where its fist stood forward of the
/// hips as it was asked for (`World::punch_reach`), whether its fist has set
/// off (gone `FIST_SET_OFF` forward of that), and how long ago it was asked
/// for, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Punch {
    hand: Side,
    guard: f64,
    set_off: bool,
    age: f64,
}

/// A walk asked for: toward the other fighter or away, and how long ago,
/// in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Walk {
    forward: bool,
    age: f64,
}

/// An action of the AI under way: the pose it asked for, how far into the
/// recording that is, and how many of its steps of the world have begun.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Action {
    pose: profile::Pose,
    ahead: f64,
    steps: usize,
}

/// How long after a blow lands, by a fighter or on it, what the fighter does
/// is not set before the style judge, in seconds (`Judged::blow`): no
/// recording shows a fist meeting a head or a head taking a fist. A fist
/// that lands is stopped while the arm drives on, and the wrist, aimed
/// straight, was bent 15 to 22 degrees in the jab and 35 in the cross by
/// it, back within 7 degrees about 0.1 s later; the judges scored the
/// actions from the landing on 0.1 to 0.5 where they scored the same
/// punches 0.6 to 0.8 on the way in, at full reach the wrist 5 to 7 of the
/// recordings' spreads from theirs and its speed 6 to 12, and the AIs
/// trained under them came to keep the jab's arm bent and to land fewer
/// and softer crosses (`ai_fighters::tests::print_ai_punch_trace`,
/// `tools/motion/judge_check.py`, run grown0).
pub(crate) const BLOW_HOLD: f64 = 0.3;

/// How far a hand may stand from where its guard holds it, in metres,
/// before its being off its guard costs (`training::Practice::guard_cost`,
/// `World::guard_off`): the user's "it's okay if it's a bit out of place",
/// about a fist's width either way.
pub(crate) const GUARD_ROOM: f64 = 0.10;

/// How straight an arm may stand, as a share of its length from shoulder
/// to knuckles (`World::arm_straightness`), before standing straighter
/// without a key's punch costs (`training::Practice::unasked_punch_cost`):
/// a guard holds the arm at about half, a punch straightens it past 0.9.
pub(crate) const UNASKED_REACH: f64 = 0.8;
/// How far a punching arm bends back, as a share of its length, before
/// straightening again counts as a second punch from one key.
const PUNCH_BENT_BACK: f64 = 0.75;
/// How straight a punching arm stands for its punch to have been thrown.
const PUNCH_THROWN: f64 = 0.9;
/// How straight a punching arm stands for a proper punch to be paid
/// (`training::Practice::proper_punch_pay`): full reach.
const PROPER_REACH: f64 = 0.95;
/// How far above or below the jaw's height a proper punch's fist may come,
/// in metres, for its aim to be paid about a third (exp(-1)); level, all.
const PROPER_AIM: f64 = 0.15;

/// What moves a side-view fighter by the AI (`BodyState::ai`).
#[derive(Clone)]
pub(super) struct AiMover {
    ais: &'static TrainedAis,
    follow: Follower,
    /// Steps of the world left before the AI takes the fighter.
    settling: u32,
    action: Option<Action>,
    walk: Option<Walk>,
    /// A punch asked for and not yet its move: its move from its next
    /// action on.
    punch: Option<Clip>,
    /// The punch under way, from its key until its fist is back at its
    /// guard (`World::follow_punch`).
    punching: Option<Punch>,
    /// It was down at the last action, the hand-written moves getting it up.
    down: bool,
    /// Its move begins afresh at the next action, from its stance standing
    /// still: as the AI first takes it, and once it has settled after
    /// getting up.
    fresh: bool,
    /// Training moves it, choosing each joint's turns in place of its AI
    /// (`World::hand_the_ais_to_training`).
    practice: Option<AiPractice>,
    /// How long ago its move began, in seconds, and how it stood at the
    /// start of the action before (`one_ai::free_observation`): what the
    /// one AI for all moves sees of its move and of how fast it moves.
    move_age: f64,
    previous: Option<Reading>,
    /// Where the other fighter's body was at the start of the action before,
    /// in its own frame, with `Materials::ai_sees_body`: what it sees of how
    /// fast the other moves (`one_ai::body_seen`).
    other_before: Option<one_ai::BodyPlaces>,
    /// Its place along the way it faces, in its own frame, where its steps'
    /// keys send it, with `Materials::ai_keeps_place` (`World::keep_place`);
    /// none before its first action, and while it is down.
    place: Option<f64>,
    /// How it stood at the last step and at the step before, with
    /// `Materials::ai_present_speeds`: the one AI sees its speeds as the
    /// change over the world's last step (`one_ai::present_motion`).
    stood: Option<one_ai::Stood>,
    step_ago: Option<one_ai::Stood>,
    /// The action its AI chose last, empty as its move begins afresh: what
    /// a one AI that learned to see it sees of it (`AiPractice::last_action`,
    /// or the built-in AI's inputs).
    last_action: Vec<f32>,
    /// What its one AI sensed at each of its last actions, as it was then,
    /// oldest first, at most `Materials::ai_sense_delay` of them; empty as
    /// its move begins afresh (`World::sensed_late`).
    sensed: Vec<Vec<f32>>,
    /// Its move list, with `Materials::ai_targets`: a ghost of the
    /// hand-written moves (`Mover::ghost_of`), made as the AI takes the
    /// fighter afresh, told the same keys, and taken on a step at a time,
    /// whose pose says where the AI's fists, hips and chest should be
    /// (`one_ai::targets_of`).
    ghost: Option<Mover>,
}

/// A fighter training moves in a world of two (`pairs.rs`): what its AI is
/// to see for the action it takes next, and what came of the last.
#[derive(Clone, Debug, Default)]
struct AiPractice {
    /// It is the one AI for all moves that learns (`one_ai.rs`), choosing
    /// each joint's turn anywhere in its range, rewarded for its moves'
    /// ends (`one_ai::task_reward`) and judged for how a person moves
    /// (`Judged::amp`); and the moves' own AIs whose actions it copies
    /// first (`label`, `one_ai::teacher_action`), if given.
    free: bool,
    teacher: Option<&'static TrainedAis>,
    /// What its teacher would do for the action it is to take now.
    label: Option<Vec<f32>>,
    /// The one AI learning also sees its own last action
    /// (`training::Practice::last_action`).
    last_action: bool,
    /// What its AI sees for training ends with what only its critics see
    /// (`training::Practice::critic_inputs`, `World::critic_inputs`), added
    /// once every fighter's part of the step has played (`practise_ais`), so
    /// that each sees the other as it is then, not as it was before its own
    /// turn: whether what it saw as its last action ended (`judged`'s
    /// `after`) and what it sees for its next (`due`) still lack them.
    critic_inputs: bool,
    owed_after: bool,
    owed_due: bool,
    /// How it stood as its action began, read as a recorded pose reads
    /// (`one_ai::amp_reading`).
    amp_from: Option<Reading>,
    /// What its AI sees for the action it is to take now, waiting for
    /// training's choice (`World::act_for_ai`).
    due: Option<Vec<f32>>,
    /// What came of its last action, once it has played out.
    judged: Option<Judged>,
    /// The punch under way has hit the other fighter: its fist came within
    /// `HIT_DISTANCE` of the other's jaw, or landed on its head; and the
    /// fastest it landed on the head, in metres a second (0 if it has not).
    hit: bool,
    landed_at: f64,
    /// How long after its key the punch under way first landed on the
    /// other's head, in seconds (`Punch::age`), if it has.
    landed_after: Option<f64>,
    /// How long ago a blow last landed by it or on it, in seconds, if one
    /// has in this try (`BLOW_HOLD`).
    since_blow: Option<f64>,
    /// What each blow taken costs the action it lands in, by its speed over
    /// a hard punch's (`training::Practice::blow_cost`), and what its
    /// muscles' work costs, by how hard they worked over the action
    /// (`training::Practice::effort_cost`, `World::muscle_effort`).
    blow_cost: f64,
    effort_cost: f64,
    /// How long after a punch's key its muscles' work costs nothing, in
    /// seconds (`training::Practice::punch_effort_free`); and what a hard,
    /// early hit is paid once (`training::Practice::hard_hit_pay`), and
    /// whether the punch under way has been.
    punch_effort_free: f64,
    hard_hit_pay: f64,
    hard_hit_paid: bool,
    /// What a punch is paid by what it does, once, as it lands and as its
    /// fist comes back (`training::Practice::landing_pay`; 0 for each
    /// action's pay as before); what the punch under way was paid for its
    /// landing, once it was; and whether its coming back has been paid.
    landing_pay: f64,
    landing_paid: Option<f64>,
    back_paid: bool,
    /// What its muscles switching on and off cost an action, by how far
    /// they switched (`training::Practice::force_rate_cost`), and how far
    /// each of its joints' two ways' muscles were switched on at the last
    /// step (`JointDrive::activation`, its joints in their order).
    force_rate_cost: f64,
    switched_on: Vec<[f64; 2]>,
    /// Whether its other arm and head still pay while a punch's work is
    /// free (`training::Practice::punch_effort_others`), and what a hand
    /// off its guard costs (`training::Practice::guard_cost`); and since its
    /// last action ended, how far its hands stood off their guards beyond
    /// `GUARD_ROOM`, summed over the steps (`World::guard_off`).
    punch_effort_others: bool,
    guard_cost: f64,
    guard_off: f64,
    /// What being where its move list wants it pays an action, in place of
    /// what its move is for (`training::Practice::target_pay`), and the
    /// share of that pay that falls off slowly (`target_tail`).
    target_pay: f64,
    target_tail: f64,
    /// How many times their share the hips count in that pay, 1 if unset
    /// (`training::Practice::target_hips`).
    target_hips: f64,
    /// The move list as a helper beside the move's own pay
    /// (`training::Practice::target_help`).
    target_help: f64,
    /// What a punch no key asked for costs (`training::Practice::
    /// unasked_punch_cost`); since its last action ended, how straight its
    /// arms stood unasked, summed over the steps; and for the punch under
    /// way, its hand and age when last seen (a new punch starts the count
    /// afresh), whether its arm has straightened, and whether it has bent
    /// back since.
    unasked_punch_cost: f64,
    unasked: f64,
    punch_seen: Option<(Side, f64)>,
    punch_thrown: bool,
    punch_bent_back: bool,
    /// What a proper punch is paid, once (`training::Practice::
    /// proper_punch_pay`); for the punch under way, its fist's fastest so
    /// far, in metres a second, and whether it has been paid; and the pay
    /// waiting for the action's end.
    proper_punch_pay: f64,
    punch_fastest: f64,
    proper_done: bool,
    proper_due: f64,
    /// Since its last action ended: the blows taken, each by its speed over
    /// a hard punch's (at most 1); its muscles' work summed over the steps,
    /// and the steps; and how far its muscles switched, summed over the
    /// steps (`World::muscle_force_rate`).
    taken: f64,
    effort: f64,
    effort_steps: u32,
    switching: f64,
    /// How far its hips may stray from its recording's path, in metres,
    /// before its try ends (`training::Practice::stray_limit`).
    stray_limit: Option<f64>,
}

/// What came of an action of a fighter training moves (`World::judge`):
/// its reward, as `training::Env` rewards a move, none if the fighter fell
/// or strayed; whether it fell, whether a blow knocked it out, whether its
/// hips strayed too far from its recording's path, and whether a leg was
/// flung out (`follow::leg_flung`, counted for the log only); and what its
/// AI saw as the action ended, in the move that played it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Judged {
    pub(crate) reward: f64,
    pub(crate) fell: bool,
    pub(crate) knocked_out: bool,
    pub(crate) strayed: bool,
    pub(crate) flung: bool,
    /// A joint of the fighter has slipped out of place or torn apart
    /// (`World::joint_hurt`): it hurt itself.
    pub(crate) injured: bool,
    /// The move that played the action.
    pub(crate) clip: Clip,
    pub(crate) after: Vec<f32>,
    /// What it did over the action, for the judge of how a person moves
    /// (`one_ai::amp_features`): none unless the one AI learns.
    pub(crate) amp: Vec<f32>,
    /// A blow landed by it or on it within `BLOW_HOLD` of the action's end:
    /// what it did is not set before the judge.
    pub(crate) blow: bool,
}

impl std::fmt::Debug for AiMover {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AiMover")
            .field("follow", &self.follow)
            .field("settling", &self.settling)
            .field("action", &self.action)
            .field("walk", &self.walk)
            .field("punch", &self.punch)
            .field("punching", &self.punching)
            .field("down", &self.down)
            .field("fresh", &self.fresh)
            .field("practice", &self.practice)
            .field("move_age", &self.move_age)
            .finish()
    }
}

impl AiMover {
    /// An AI mover for a fighter built in `stance`.
    fn new(stance: profile::Stance) -> AiMover {
        AiMover {
            ais: trained_ais(),
            follow: Follower::new(Clip::Stand, stance),
            settling: SETTLE_STEPS,
            action: None,
            walk: None,
            punch: None,
            punching: None,
            down: false,
            fresh: true,
            practice: None,
            move_age: 0.0,
            previous: None,
            other_before: None,
            place: None,
            stood: None,
            step_ago: None,
            last_action: Vec::new(),
            sensed: Vec::new(),
            ghost: None,
        }
    }

    /// It is moved by the one AI for all moves (`one_ai.rs`): the one
    /// training teaches, or one built in.
    fn free(&self) -> bool {
        self.practice
            .as_ref()
            .map_or(self.ais.free.is_some(), |practice| practice.free)
    }

    /// The step it is taking, as the game reads a step (`Doing::step`): its
    /// walk toward the other fighter or away for as long as the step asked
    /// for lasts.
    fn stepping(&self) -> Option<Stepping> {
        let walk = self.walk.filter(|walk| walk.age < WALK_SECONDS)?;
        let clip = self.follow.clip;
        (!self.down && self.settling == 0 && matches!(clip, Clip::Advance | Clip::Retreat)).then(
            || Stepping {
                forward: walk.forward,
                progress: walk.age / WALK_SECONDS,
                catching: false,
            },
        )
    }

    /// A punch is under way: thrown, and not back at its guard yet.
    fn punching(&self) -> bool {
        self.punching.is_some()
    }
}

impl World {
    /// Hands every side-view fighter in the world to the AI
    /// (`create_side_fighters_at` does, when `Materials::fighters_by_ai` is
    /// on): it stands a second in its stance, its hips held, and the AI
    /// moves it from then on.
    pub(super) fn hand_fighters_to_the_ais(&mut self) {
        for state in &mut self.bodies {
            if let (Some(rig), true) = (&state.fighter, state.mover.is_some()) {
                state.ai = Some(AiMover::new(rig.stance));
            }
        }
    }

    /// Whether side-view fighter `body` is moved by the AI.
    pub fn moved_by_ai(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .is_some_and(|state| state.ai.is_some())
    }

    /// Whether the AI moves body `body` now: a fighter the AI moves, but not
    /// while the hand-written moves get it up.
    pub(super) fn ai_moving(&self, body: usize) -> bool {
        self.bodies.get(body).is_some_and(|state| {
            state.ai.is_some()
                && state
                    .mover
                    .as_ref()
                    .is_some_and(|mover| mover.driven.is_some())
        })
    }

    /// How strongly the hold on body `body`'s hips carries them: not at all
    /// while the AI moves it, as the AI learned to stand (`training::Env`,
    /// whose world sets `carry_strength` to 0), and as the setting says
    /// otherwise, the hand-written moves of a fighter getting up included.
    pub(super) fn carry_strength_of(&self, body: usize) -> f64 {
        if self.ai_moving(body) {
            0.0
        } else {
            self.materials.carry_strength
        }
    }

    /// How long the muscles across `joint` take to change how hard they pull
    /// by their whole strength (`JointDrive::rise`): while the AI moves the
    /// fighter, no less than `Materials::muscle_rise`. The hand-written moves
    /// that get a fighter up were made for muscles that answer at once, and
    /// keep them, as they keep the hold on the hips (`carry_strength_of`):
    /// with 0.1 s on them too, a fighter getting up fell back again and
    /// again, and in practice the fighters were down 96% of the time and
    /// the AI took too few actions to start learning (run rise5,
    /// 2026-12-07).
    pub(super) fn muscle_rise_of(&self, joint: &BoneJoint) -> f64 {
        let rise = joint.drive.rise;
        if self.materials.muscle_rise > rise && self.ai_moving(self.joint_body(joint)) {
            self.materials.muscle_rise
        } else {
            rise
        }
    }

    /// Body `body`'s move `made` for its AI, if the AI moves it: a punch to
    /// throw, a step's walk, or nothing for a move no AI has learned. False
    /// for a body the AI does not move and for a shove, which the fighter
    /// takes as any fighter does.
    pub(super) fn command_ai(&mut self, body: usize, made: Move) -> bool {
        if matches!(made, Move::Shoved(_)) || !self.moved_by_ai(body) {
            return false;
        }
        // No punch at a fighter who is down, as for any fighter
        // (`command_with_room`).
        let others: Vec<usize> = (0..self.bodies.len())
            .filter(|&other| other != body && self.bodies[other].fighter.is_some())
            .collect();
        let others_down =
            !others.is_empty() && others.iter().all(|&other| self.fighter_fallen(other));
        let limp = |side: Side| {
            self.limp(
                body,
                match side {
                    Side::Lead => Limb::LeftArm,
                    Side::Rear => Limb::RightArm,
                },
            )
        };
        let punch = match made {
            Move::Jab => Some(Clip::Jab),
            Move::Cross => Some(Clip::Cross),
            _ => None,
        }
        .filter(|&clip| !others_down && !limp(punching_side(clip)));
        let listed = self.materials.ai_targets.then(|| self.move_list_aims(body));
        let down = self.fighter_fallen(body);
        let Some(ai) = self.bodies[body].ai.as_mut() else {
            return false;
        };
        if down || ai.settling > 0 {
            return true;
        }
        if let (Some(ghost), Some((aims, room, free, paces))) = (ai.ghost.as_mut(), listed) {
            ghost.take_move(made, aims, room, free, paces);
        }
        match made {
            Move::Jab | Move::Cross => {
                if punch.is_some() {
                    ai.punch = punch;
                }
            }
            Move::StepIn | Move::StepOut => {
                ai.walk = Some(Walk {
                    forward: made == Move::StepIn,
                    age: 0.0,
                });
            }
            // No AI has learned these yet.
            Move::LeanBack(_) | Move::Duck(_) | Move::Block(_) | Move::Shoved(_) => {}
        }
        true
    }

    /// How the move list of side-view fighter `body` (`AiMover::ghost`)
    /// takes a key (`Mover::take_move`), as a hand-written fighter takes it
    /// (`command_with_room`), but a punch asked for again while one is under
    /// way thrown at once, as the AI is asked it: where the other fighter's
    /// head and body are in its own frame, the room for a step toward it,
    /// which hands may throw (none at a fighter who is down, none with a
    /// limp arm), and how fast each arm punches for the strength it has left.
    pub(super) fn move_list_aims(
        &self,
        body: usize,
    ) -> ([Option<Place>; 2], f64, [bool; 2], [f64; 2]) {
        let others: Vec<usize> = (0..self.bodies.len())
            .filter(|&other| other != body && self.bodies[other].fighter.is_some())
            .collect();
        let others_down =
            !others.is_empty() && others.iter().all(|&other| self.fighter_fallen(other));
        let frame = self.fighter_frame(body);
        let own = |at: Option<Vec2>| frame.zip(at).map(|(frame, at)| frame.own(at));
        let free = [Limb::LeftArm, Limb::RightArm].map(|arm| !others_down && !self.limp(body, arm));
        (
            [
                own(self.opponents_head(body)),
                own(self.opponents_body(body)),
            ],
            self.room_ahead(body),
            free,
            self.fighter_stamina(body)
                .map_or([1.0; 2], |stamina| stamina.arms.map(f64::sqrt)),
        )
    }

    /// The step side-view fighter `body` is taking, if the AI moves it
    /// (`Doing::step`).
    pub(super) fn ai_stepping(&self, body: usize) -> Option<Option<Stepping>> {
        Some(self.bodies.get(body)?.ai.as_ref()?.stepping())
    }

    /// Each fighter the AI moves goes on a step of the world: at the start
    /// of each of the AI's actions, the action before it ends, the move it
    /// makes is chosen, and the AI chooses how to turn each joint past the
    /// move's pose from what the fighter is then. It runs before anything
    /// else moves the world in the step, so that the AI sees the fighter as
    /// it saw it learning, between two steps. A fighter training moves is
    /// left to `practise_ais`.
    pub(super) fn drive_ai_fighters(&mut self) {
        for body in 0..self.bodies.len() {
            let Some(mut ai) = self.bodies[body].ai.take() else {
                continue;
            };
            if ai.practice.is_none() {
                self.drive_ai(body, &mut ai);
            }
            self.bodies[body].ai = Some(ai);
        }
    }

    fn drive_ai(&mut self, body: usize, ai: &mut AiMover) {
        let Some(seen) = self.ai_turn(body, ai) else {
            return;
        };
        let ais = ai.ais;
        let policy = match &ais.free {
            Some(free) => free,
            None => ais.policy(ai.follow.clip),
        };
        let chosen = policy.act(&seen[..policy.inputs().min(seen.len())]);
        self.ai_act(body, ai, &chosen);
    }

    /// Whether side-view fighter `body` lies limp, knocked out and not yet
    /// come to (`rise::Down::limp_now`).
    fn lying_limp(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.down.as_ref())
            .is_some_and(|down| down.limp_now())
    }

    /// Fighter `body`, getting up by its AI (`Materials::ai_gets_up`), has
    /// just gone down or come to: its move is to stand, from where it lies,
    /// with no step, punch or key under way until it is up.
    fn went_down(&self, body: usize, ai: &mut AiMover) {
        ai.down = true;
        ai.walk = None;
        ai.punch = None;
        ai.punching = None;
        ai.follow.clip = Clip::Stand;
        ai.follow.begin_at(self, body, 0.0);
        ai.move_age = 0.0;
    }

    /// Fighter `body`'s AI's part of a step up to its choice: the step
    /// counted, and at the start of each of its actions, the action before
    /// it ended, the fighter left to the hand-written moves while it is
    /// down, and the move it makes chosen. Gives what the AI sees when it
    /// is to choose how to turn each joint now (`ai_act`).
    fn ai_turn(&mut self, body: usize, ai: &mut AiMover) -> Option<Vec<f32>> {
        if self.materials.ai_present_speeds && ai.free() {
            // How it stands at every step, down or settling too, so that at
            // an action's start the step before is known.
            ai.step_ago = ai.stood.replace(one_ai::stood(self, body));
        }
        if ai.settling > 0 {
            ai.settling -= 1;
            return None;
        }
        let dt = self.materials.fixed_dt;
        if let Some(walk) = &mut ai.walk {
            walk.age += dt;
            let most = if self.materials.ai_keeps_place {
                one_ai::PLACE_WALK_SECONDS
            } else {
                WALK_SECONDS + WALK_GRACE
            };
            if walk.age >= most {
                ai.walk = None;
            }
        }
        if let Some(ghost) = &mut ai.ghost {
            ghost.advance_ghost(dt, self.duck_most(body));
        }
        if ai.practice.is_some() {
            self.note_hits(body, ai);
        }
        let down = self.fighter_fallen(body);
        // Down and getting up by its AI (`Materials::ai_gets_up`), its AI
        // goes on moving it, unless it lies limp, knocked out.
        let ai_rises = down && self.materials.ai_gets_up && !self.lying_limp(body);
        if down && !ai_rises {
            // Down, the hand-written moves get it up, with none of the AI's
            // turns on their aims.
            if let Some(mover) = self.bodies[body].mover.as_mut() {
                mover.driven = None;
            }
        }
        if let Some(action) = &mut ai.action {
            if action.steps < STEPS_PER_ACTION {
                action.steps += 1;
                return None;
            }
        }
        // The action under way has played all its steps: it ends.
        if let Some(action) = ai.action.take() {
            ai.move_age += action_seconds(self);
            let (fighter, wanted) = ai.follow.arrive(self, body, &action.pose, action.ahead);
            let judged = ai
                .practice
                .is_some()
                .then(|| self.judge(body, ai, &fighter, &wanted, down));
            ai.follow.follow_on(fighter, wanted, action_seconds(self));
            let at_end = ai.follow.time + 1e-9 >= ai.follow.clip.held().1;
            if at_end && !ai.follow.clip.is_strike() {
                ai.follow.loop_back();
            }
            if let Some(mut judged) = judged {
                // As its AI will sense it at its next action
                // (`sensed_late`).
                let (fresh, base) = self.ai_senses(body, ai);
                judged.after = self.sensed_late(ai, fresh, base);
                if let Some(practice) = ai.practice.as_mut() {
                    practice.owed_after = practice.critic_inputs;
                    practice.judged = Some(judged);
                }
            }
        }
        if down && !ai_rises {
            // (Getting up by its AI, a fighter knocked out is its AI's again
            // once it comes to: `went_down`.)
            ai.down = !self.materials.ai_gets_up;
            ai.walk = None;
            ai.punch = None;
            ai.punching = None;
            return None;
        }
        if ai_rises && !ai.down {
            // Just gone down, or come to: asked to stand, the keys left
            // alone until it is up.
            self.went_down(body, ai);
        }
        if ai.down && !down {
            ai.down = false;
            if !self.materials.ai_gets_up {
                // Up again: it stands a moment in its stance, its hips held,
                // and the AI takes it from its guard, standing still.
                ai.settling = SETTLE_STEPS;
                ai.fresh = true;
                return None;
            }
            // Up again by itself: the AI goes on from where it stands.
        }
        if ai.fresh {
            // What the AI sees of how the fighter moves is measured from
            // here: begun from nothing, its first action saw the hips moving
            // as fast as the whole way from where its world began.
            ai.fresh = false;
            ai.follow.clip = Clip::Stand;
            ai.follow.begin_at(self, body, 0.0);
            ai.move_age = 0.0;
            ai.previous = None;
            ai.other_before = None;
            ai.place = None;
            ai.last_action.clear();
            ai.sensed.clear();
            // Its move list begins afresh too, doing nothing where it stands.
            ai.ghost = self
                .materials
                .ai_targets
                .then(|| self.bodies[body].mover.as_ref().map(Mover::ghost_of))
                .flatten();
        }
        // Leaning past where training ended a try as a fall, it falls. (A
        // leg flung out, which ends a try of practice too, is left to the AI:
        // made to fall then, the fighters went down 157 times in 100 random
        // fights where they had gone down 93, and bone showed through whole
        // skin in 10 of them.)
        if !down && chest_lean(self, body).abs() > FALLEN_LEAN {
            let by_ai = self.materials.ai_gets_up;
            if let Some(mover) = self.bodies[body].mover.as_mut() {
                mover.go_down(Down::fell());
                if !by_ai {
                    mover.driven = None;
                }
            }
            if by_ai {
                // Down for the fight's rules, its AI going on.
                self.went_down(body, ai);
            } else {
                ai.down = true;
                ai.walk = None;
                ai.punch = None;
                ai.punching = None;
                return None;
            }
        }
        // Its move list stands where its feet are, unless it is stepping.
        if let (Some(ghost), Some(feet)) = (ai.ghost.as_mut(), self.fighter_feet(body)) {
            ghost.anchor_ghost(feet);
        }
        self.keep_place(body, ai);
        if !ai.down {
            self.follow_punch(body, ai);
            self.choose_move(body, ai);
        }
        let (fresh, base) = self.ai_senses(body, ai);
        let delay = self.materials.ai_sense_delay;
        let seen = if delay > 0 && ai.free() {
            let seen = self.sensed_late(ai, fresh.clone(), base);
            ai.sensed.push(fresh);
            let over = ai.sensed.len().saturating_sub(delay);
            ai.sensed.drain(..over);
            seen
        } else {
            fresh
        };
        if ai.free() {
            ai.previous = Some(read_fighter(self, body));
            ai.other_before = self.others_body(body);
        }
        Some(seen)
    }

    /// The place of fighter `body`, moved by its AI, for the action it now
    /// begins, with `Materials::ai_keeps_place` (`one_ai::place_kept`). A step
    /// ends once its fighter stands there, or past it
    /// (`one_ai::PLACE_NEAR`).
    fn keep_place(&self, body: usize, ai: &mut AiMover) {
        if !self.materials.ai_keeps_place || !ai.free() {
            return;
        }
        if ai.down {
            ai.place = None;
            return;
        }
        let stepped = ai.walk.filter(|walk| self.just_pressed(walk));
        let room = self.hips_room(body) + super::mover::NEAREST_STAND - one_ai::PLACE_ROOM;
        let at = one_ai::stands_at(&read_fighter(self, body));
        let place = one_ai::place_kept(ai.place, at, stepped.map(|walk| walk.forward), room);
        ai.place = Some(place);
        let left = |walk: Walk| if walk.forward { place - at } else { at - place };
        if ai.walk.is_some_and(|walk| left(walk) < one_ai::PLACE_NEAR) {
            ai.walk = None;
        }
    }

    /// Whether a step's key came since the AI's last action.
    fn just_pressed(&self, walk: &Walk) -> bool {
        walk.age <= action_seconds(self) + 1e-9
    }

    /// Where each part of the body of the fighter in front of side-view
    /// fighter `body` is, in `body`'s own frame, with
    /// `Materials::ai_sees_body` (`one_ai::body_places`).
    fn others_body(&self, body: usize) -> Option<one_ai::BodyPlaces> {
        if !self.materials.ai_sees_body {
            return None;
        }
        Some(one_ai::body_places(self, body, self.opponent_of(body)?))
    }

    /// What fighter `body`'s one AI senses now, `fresh` as it is now, its
    /// body and the other fighter its first `base` numbers: its body and the
    /// other fighter as they were `Materials::ai_sense_delay` actions ago
    /// (`AiMover::sensed`, as soon as it has sensed that long), its move, the
    /// move's age and its own last action as they are now, as a person's
    /// intentions reach them at once. `fresh` itself with no delay.
    fn sensed_late(&self, ai: &AiMover, fresh: Vec<f32>, base: usize) -> Vec<f32> {
        let delay = self.materials.ai_sense_delay;
        let Some(then) = ai
            .sensed
            .first()
            .filter(|then| delay > 0 && ai.free() && then.len() == fresh.len())
        else {
            return fresh;
        };
        let mut late = then.clone();
        // Where its move list wants it, if it follows one, the move, one
        // number each, and its age (`one_ai::free_observation`, before the
        // other fighter's three numbers), and its own last action after them.
        let targets = if ai.ghost.is_some() {
            one_ai::TARGETS_SEEN
        } else {
            0
        };
        let intended = base - one_ai::MOVES.len() - 4 - targets..base - 3;
        late[intended.clone()].copy_from_slice(&fresh[intended]);
        // The other's body, seen after them, reaches it late as its jaw does;
        // where its own place is, last of all, does not.
        if self.materials.ai_sees_body {
            let place = fresh.len() - 1;
            let body = place - one_ai::BODY_SEEN;
            late[base..body].copy_from_slice(&fresh[base..body]);
            late[place] = fresh[place];
        } else {
            late[base..].copy_from_slice(&fresh[base..]);
        }
        late
    }

    /// Fighter `body`'s action beginning, as its AI chose it (`chosen`,
    /// `ACTION_SIZE` numbers between -1 and 1; `ai_turn` says when): each
    /// joint turned that far past the move's recorded pose for the action's
    /// end (`action_turns`).
    fn ai_act(&mut self, body: usize, ai: &mut AiMover, chosen: &[f32]) {
        #[cfg(test)]
        let tried = tests::timing::tried(ai.punching.map(|punch| (punch.hand, punch.age)), chosen);
        #[cfg(test)]
        let chosen: &[f32] = tried.as_deref().unwrap_or(chosen);
        let toes = has_toes(self, body);
        let free = ai.free();
        // The one AI for all moves turns each joint anywhere in its range,
        // counted from the stance; a move's own AI past its recorded pose.
        let turns = if free {
            one_ai::free_turns(self, body, chosen)
        } else {
            action_turns(chosen, if toes { ACTION_SIZE } else { POSE_JOINTS })
        };
        let (pose, ahead) = ai.follow.pose_ahead(action_seconds(self));
        let aimed_from = if free { ai.follow.stance.pose() } else { pose };
        // A boxer's trunk turns as the one AI aims it, apart from its joints.
        let trunk = if free {
            one_ai::trunk_turns(self, body, chosen)
        } else {
            None
        };
        if let Some(practice) = ai.practice.as_mut() {
            practice.amp_from = practice.free.then(|| one_ai::amp_reading(self, body));
        }
        if free {
            ai.last_action = chosen.to_vec();
        }
        // Where its feet stand now, for where the game and the other
        // fighter take it to stand (`World::fighter_stands`), and for the
        // hand-written moves should it go down.
        let feet = self.fighter_feet(body);
        if let Some(mover) = self.bodies[body].mover.as_mut() {
            mover.driven = Some(Driven {
                trunk,
                ..driven(aimed_from, &turns)
            });
            if let Some(feet) = feet {
                mover.stands_on(feet);
            }
        }
        ai.action = Some(Action {
            pose,
            ahead,
            steps: 1,
        });
    }

    /// What fighter `body`'s AI sees now (`Follower::observation`), with
    /// where the other fighter's jaw is for a punch's AI that learned to aim
    /// and for every fighter training moves (`target_inputs`): the place the
    /// hand-written punches aim at too. A move that is no punch aims at
    /// nothing. And how many of its first numbers are its body and the
    /// other fighter's jaw, before the one AI's own last action and, with
    /// `Materials::ai_sees_body`, the other fighter's whole body, which it
    /// senses late (`World::sensed_late`).
    fn ai_senses(&self, body: usize, ai: &AiMover) -> (Vec<f32>, usize) {
        if ai.free() {
            // Where its move list wants it, with `Materials::ai_targets`; its
            // move and the move's age then zeros in play, as its actor saw
            // them by the end of training (`one_ai.py`'s `--hide-moves-over`).
            let targets = ai.ghost.as_ref().map(|ghost| {
                one_ai::targets_seen(
                    ghost,
                    read_fighter(self, body).hips,
                    self.materials.fixed_dt,
                    self.duck_most(body),
                )
            });
            let mut seen = one_ai::free_observation(
                self,
                body,
                ai.previous.as_ref(),
                ai.follow.clip,
                ai.move_age,
                self.jaw_ahead(body),
                ai.step_ago.as_ref(),
                targets.as_deref(),
                targets.is_some() && ai.practice.is_none() && !self.materials.ai_targets_keep_moves,
            );
            let base = seen.len();
            // Its own last action, for an AI that learned to see it: one
            // training teaches so, or one built in that takes more inputs.
            let sees_last = ai.practice.as_ref().map_or_else(
                || {
                    ai.ais
                        .free
                        .as_ref()
                        .is_some_and(|policy| policy.inputs() > seen.len())
                },
                |practice| practice.last_action,
            );
            if sees_last {
                let size = one_ai::free_action_size(self, body);
                seen.extend(
                    (0..size).map(|place| ai.last_action.get(place).copied().unwrap_or(0.0)),
                );
                // Told that its fighter is down on the floor and its to get
                // up, as it is told its move, where the first of the toes'
                // aims stands among its last action's, which stiff feet
                // leave unused (`ppo.TOLD`, `pair_env.DOWN_SEEN`). An AI
                // that has not practised getting up never reads that place.
                if let Some(told) = seen.get_mut(base + POSE_JOINTS) {
                    if ai.down && self.materials.ai_gets_up {
                        *told = 1.0;
                    }
                }
            }
            if self.materials.ai_sees_body {
                seen.extend(one_ai::body_seen(
                    self.others_body(body).as_ref(),
                    ai.other_before.as_ref(),
                    read_fighter(self, body).hips,
                    action_seconds(self),
                ));
                let at = one_ai::stands_at(&read_fighter(self, body));
                seen.push(ai.place.map_or(0.0, |place| place - at) as f32);
            }
            return (seen, base);
        }
        let mut seen = ai.follow.observation(self, body, false);
        if ai.practice.is_some() || ai.ais.policy(ai.follow.clip).inputs() > seen.len() {
            let target = ai
                .follow
                .clip
                .is_strike()
                .then(|| self.jaw_ahead(body))
                .flatten();
            seen.extend(target_inputs(self, body, target));
        }
        let base = seen.len();
        (seen, base)
    }

    /// Where the jaw of the fighter before side-view fighter `body` is, in
    /// `body`'s own frame (`World::opponents_head`).
    fn jaw_ahead(&self, body: usize) -> Option<Place> {
        let frame = self.fighter_frame(body)?;
        Some(frame.own(self.opponents_head(body)?))
    }

    /// A punch of fighter `body` that landed on the other fighter's head on
    /// the step just played has hit (`AiPractice::hit`).
    fn note_hits(&self, body: usize, ai: &mut AiMover) {
        // A blow landed by the fighter or on it (`BLOW_HOLD`).
        let blow = self
            .landed_punches
            .iter()
            .any(|punch| punch.by == body || punch.on == body);
        // The blows taken, each by its speed over a hard punch's, and how
        // hard its muscles worked, for what they cost
        // (`AiPractice::blow_cost`, `effort_cost`).
        let taken: f64 = self
            .landed_punches
            .iter()
            .filter(|punch| punch.on == body && punch.by != body)
            .map(|punch| (punch.speed / one_ai::HARD_PUNCH).min(1.0))
            .sum();
        // Free for a moment after a punch's key (`punch_effort_free`).
        let punching_free = ai.punching.as_ref().is_some_and(|punch| {
            ai.practice
                .as_ref()
                .is_some_and(|practice| punch.age < practice.punch_effort_free)
        });
        let costed = ai
            .practice
            .as_ref()
            .is_some_and(|practice| practice.effort_cost > 0.0);
        let others_pay = ai
            .practice
            .as_ref()
            .is_some_and(|practice| practice.punch_effort_others);
        let punching_arm = ai.punching.as_ref().map(|punch| punch.hand);
        let effort = match (costed, punching_free) {
            (false, _) => 0.0,
            (true, false) => self.muscle_effort(body),
            // While a punch's work is free, its other arm and head still
            // pay (`AiPractice::punch_effort_others`).
            (true, true) if others_pay => {
                let rig = self.bodies[body].fighter.as_ref().expect("a fighter");
                let other = match punching_arm {
                    Some(Side::Lead) => Side::Rear,
                    _ => Side::Lead,
                };
                let paying = [
                    rig.hinge(profile::Hinge::Shoulder(other)),
                    rig.hinge(profile::Hinge::Elbow(other)),
                    rig.hinge(profile::Hinge::Wrist(other)),
                    rig.hinge(profile::Hinge::Neck),
                    rig.hinge(profile::Hinge::Head),
                ];
                self.muscle_effort_of(body, &paying)
            }
            (true, true) => 0.0,
        };
        // How far its hands stand off their guards beyond `GUARD_ROOM`, the
        // punching hand left out while its punch is under way
        // (`AiPractice::guard_cost`).
        let guard_off = if ai
            .practice
            .as_ref()
            .is_some_and(|practice| practice.guard_cost > 0.0)
        {
            [Side::Lead, Side::Rear]
                .into_iter()
                .filter(|&side| punching_arm != Some(side))
                .map(|side| (self.guard_off(body, side) - GUARD_ROOM).max(0.0))
                .sum()
        } else {
            0.0
        };
        // How far its muscles switched on and off this step, the punching
        // arm's left out while its punch is under way
        // (`AiPractice::force_rate_cost`).
        let punch_now = ai.punching.as_ref().map(|punch| (punch.hand, punch.age));
        // For a proper punch (`AiPractice::proper_punch_pay`): the punch
        // under way's age, its fist's speed, how straight its arm is,
        // whether it landed this step, and how near the jaw's height its
        // fist is, as a share (1 level with it).
        let proper_inputs = punch_now.and_then(|(hand, age)| {
            let wanted = ai
                .practice
                .as_ref()
                .is_some_and(|practice| practice.proper_punch_pay > 0.0 && !practice.proper_done);
            if !wanted {
                return None;
            }
            let rig = self.bodies[body].fighter.as_ref()?;
            let fist = self.bones[rig.hands[hand.index()]];
            let speed = libm::hypot(fist.b.x - fist.previous_b.x, fist.b.y - fist.previous_b.y)
                / self.materials.fixed_dt
                * self.mm_per_px()
                * 0.001;
            let reach = self.arm_straightness(body, hand);
            let landed = self.landed_punches.iter().any(|punch| punch.by == body);
            let aim = match (self.jaw_ahead(body), self.fighter_frame(body)) {
                (Some(jaw), Some(frame)) => {
                    let off = (frame.own(fist.b).1 - jaw.1) * METRES / PROPER_AIM;
                    libm::exp(-off * off)
                }
                _ => 1.0,
            };
            Some((age, speed, reach, landed, aim))
        });
        if let Some(practice) = ai.practice.as_mut() {
            practice.guard_off += guard_off;
            // A proper punch, paid once as its arm comes to full reach or
            // it lands, whichever first: by its fist's fastest so far and
            // how soon after its key (`one_ai::landing_share`), and by how
            // level with the jaw its fist was; whether or not it can land,
            // so that a punch thrown from too far is still worth throwing
            // well, and nothing is paid for closing the distance itself.
            if let Some((age, speed, reach, landed, aim)) = proper_inputs {
                practice.punch_fastest = practice.punch_fastest.max(speed);
                if landed || reach > PROPER_REACH {
                    practice.proper_done = true;
                    practice.proper_due += practice.proper_punch_pay
                        * one_ai::landing_share(practice.punch_fastest, age)
                        * aim;
                }
            }
            // A punch no key asked for (`AiPractice::unasked_punch_cost`):
            // an arm with no punch of its own under way straighter than
            // `UNASKED_REACH`, or the punching arm straightening again
            // after bending back within its punch.
            if practice.unasked_punch_cost > 0.0 {
                let fresh = match (punch_now, practice.punch_seen) {
                    (Some((hand, age)), Some((seen_hand, seen_age))) => {
                        hand != seen_hand || age < seen_age
                    }
                    (Some(_), None) => true,
                    (None, _) => false,
                };
                if fresh {
                    practice.punch_thrown = false;
                    practice.punch_bent_back = false;
                }
                practice.punch_seen = punch_now;
                let past =
                    |reach: f64| ((reach - UNASKED_REACH) / (1.0 - UNASKED_REACH)).clamp(0.0, 1.0);
                for side in [Side::Lead, Side::Rear] {
                    let reach = self.arm_straightness(body, side);
                    if punch_now.map(|(hand, _)| hand) == Some(side) {
                        if !practice.punch_thrown && reach > PUNCH_THROWN {
                            practice.punch_thrown = true;
                        } else if practice.punch_thrown && reach < PUNCH_BENT_BACK {
                            practice.punch_bent_back = true;
                        }
                        if practice.punch_bent_back {
                            practice.unasked += past(reach);
                        }
                    } else {
                        practice.unasked += past(reach);
                    }
                }
            }
            if practice.force_rate_cost > 0.0 {
                practice.switching +=
                    self.muscle_force_rate(body, &mut practice.switched_on, punching_arm);
            }
            practice.since_blow = if blow {
                Some(0.0)
            } else {
                practice
                    .since_blow
                    .map(|since| since + self.materials.fixed_dt)
            };
            practice.taken += taken;
            practice.effort += effort;
            practice.effort_steps += 1;
        }
        let fastest = self
            .landed_punches
            .iter()
            .filter(|punch| {
                ai.follow.clip.is_strike() && punch.by == body && punch.struck == Struck::Head
            })
            .map(|punch| punch.speed)
            .fold(None, |most: Option<f64>, speed| {
                Some(most.map_or(speed, |most| most.max(speed)))
            });
        let after = ai.punching.as_ref().map(|punch| punch.age);
        if let (Some(practice), Some(speed)) = (ai.practice.as_mut(), fastest) {
            practice.hit = true;
            practice.landed_at = practice.landed_at.max(speed);
            if practice.landed_after.is_none() {
                practice.landed_after = after;
            }
        }
    }

    /// What came of the action of fighter `body` that just played out, for
    /// training (`Judged`), the fighter reading as `fighter` and its
    /// recording as `wanted`: the reward `training::Env` gives for
    /// following the recording (`Follower::tracking_reward`), with a
    /// punch's share for its fist coming to the other fighter's jaw, all of
    /// it once it has hit (`AiPractice::hit`), as `training::Env::aimed`
    /// gives it, while the other fighter is within reach (`AIM_APART`) or
    /// once the punch has hit; and none if the fighter is down (`down`),
    /// leans past `FALLEN_LEAN`, sank to `FALLEN_HIPS`, or strayed past the
    /// stray limit.
    fn judge(
        &self,
        body: usize,
        ai: &mut AiMover,
        fighter: &Reading,
        wanted: &Reading,
        down: bool,
    ) -> Judged {
        let follow = &ai.follow;
        let practice = ai.practice.as_mut().expect("a fighter training moves");
        let tracking = follow.tracking_reward(fighter, wanted, action_seconds(self));
        // The other within reach: its hips no farther from the fighter's
        // than practising alone placed them (`AIM_APART`). Paid for bringing
        // its fist nearer a jaw out of reach as well, a punch lunged at it:
        // in pairs, 34 of 36 legs flung out were the jab's and the cross's
        // (`pairs::tests::print_pair_practice`), as a jab aimed out to
        // 1.09 m had reached for what lay beyond in practising alone.
        let in_reach = self.hips_room(body) + super::mover::NEAREST_STAND <= AIM_APART.1;
        // How far a punch's fist is from the other's jaw, in metres.
        let fist_off = self
            .jaw_ahead(body)
            .filter(|_| follow.clip.is_strike())
            .map(|jaw| {
                let (rig, frame) = fighter_of(self, body);
                let side = punching_side(follow.clip).index();
                let fist = frame.own(self.bones[rig.hands[side]].b);
                libm::hypot(fist.0 - jaw.0, fist.1 - jaw.1) * METRES
            });
        if let Some(off) = fist_off {
            practice.hit |= off < HIT_DISTANCE;
        }
        let dt = action_seconds(self);
        let reward = if practice.free {
            // The one AI for all moves: what the move is for, nothing of
            // its recording; how a person moves is judged in training
            // (`amp` below), unless training leaves the judge out; less what
            // the blows it took and its muscles' work cost, if they cost.
            let effort = practice.effort / f64::from(practice.effort_steps.max(1));
            // A hard, early hit on the head, paid once, on the action it
            // lands (`hard_hit_pay`).
            let hard_hit = match practice.landed_after {
                Some(after) if practice.hard_hit_pay > 0.0 && !practice.hard_hit_paid => {
                    practice.hard_hit_paid = true;
                    practice.hard_hit_pay * one_ai::hard_hit_share(practice.landed_at, after)
                }
                _ => 0.0,
            };
            // A punch paid by what it does (`landing_pay`): as it first lands
            // on the head, by how hard and how soon after its key, and as
            // its fist then comes back to the guard, by how soon after the
            // landing. While it goes out, until it lands and for at most
            // `PUNCH_LATE` after its key, each action is paid for its fist
            // coming to the jaw as before, which draws the punch and its
            // fighter to the target: paid each action as standing is from
            // the key, the fighters kept 0.29 body heights more room than
            // two fighters stand at and landed 21% of their punches against
            // 64% (run landpay5). From then on each action is paid as
            // standing in the guard is, so that a fist held out, or one that
            // touched the jaw without landing, earns nothing more.
            // Following a move list (`target_pay`), each action is paid for
            // how near the fighter is to where the list wants it now, in
            // place of what its move is for.
            let listed = ai
                .ghost
                .as_ref()
                .filter(|_| practice.target_pay > 0.0)
                .map(one_ai::targets_of);
            // With the move list as a helper (`target_help`), a hold, which
            // the moves' own pays know nothing of, is paid by the list.
            let helper = ai
                .ghost
                .as_ref()
                .filter(|_| practice.target_help > 0.0 && practice.target_pay <= 0.0);
            let holding = helper.is_some_and(|ghost| ghost.holding());
            let task = if let Some(wanted) = listed {
                practice.target_pay
                    * one_ai::target_share(
                        &read_fighter(self, body),
                        chest_lean(self, body),
                        &wanted,
                        practice.target_tail,
                        hips_weight(practice.target_hips),
                    )
            } else if let Some(ghost) = helper.filter(|_| holding) {
                one_ai::target_share(
                    &read_fighter(self, body),
                    chest_lean(self, body),
                    &one_ai::targets_of(ghost),
                    practice.target_tail,
                    1.0,
                )
            } else if practice.landing_pay > 0.0 && follow.clip.is_strike() {
                let age = ai
                    .punching
                    .as_ref()
                    .map_or(f64::INFINITY, |punch| punch.age + dt);
                let going_out = practice.landed_after.is_none() && age < one_ai::PUNCH_LATE;
                let mut paid = 0.0;
                if let (Some(after), None) = (practice.landed_after, practice.landing_paid) {
                    let landing =
                        practice.landing_pay * one_ai::landing_share(practice.landed_at, after);
                    practice.landing_paid = Some(landing);
                    paid += landing;
                }
                let back = ai.punching.as_ref().filter(|punch| {
                    punch.set_off && self.punch_reach(body, punch.hand) - punch.guard < FIST_SET_OFF
                });
                if let (Some(landing), Some(after), Some(punch)) =
                    (practice.landing_paid, practice.landed_after, back)
                {
                    if !practice.back_paid {
                        practice.back_paid = true;
                        paid +=
                            landing * one_ai::BACK_PAY * one_ai::back_share(punch.age + dt - after);
                    }
                }
                // With the proper punch paid (`proper_punch_pay`), nothing is
                // paid for the fist coming nearer the jaw, which the fighter
                // could earn by stepping or lunging in: each action is paid
                // as standing in the guard is, and the punch once, by how
                // well it was thrown (`note_hits`).
                let each = if going_out && practice.proper_punch_pay <= 0.0 {
                    one_ai::task_reward(
                        follow.clip,
                        &follow.last_body,
                        fighter,
                        dt,
                        None,
                        None,
                        fist_off.filter(|_| in_reach),
                    )
                } else {
                    one_ai::task_reward(
                        Clip::Stand,
                        &follow.last_body,
                        fighter,
                        dt,
                        None,
                        None,
                        None,
                    )
                };
                paid + each
            } else {
                one_ai::task_reward(
                    follow.clip,
                    &follow.last_body,
                    fighter,
                    dt,
                    practice.hit.then_some(practice.landed_at),
                    practice.landed_after,
                    fist_off.filter(|_| in_reach),
                )
            };
            // A hand off its guard, by how far beyond `GUARD_ROOM`, over the
            // action's steps (`guard_cost`).
            let guard_off = practice.guard_off / f64::from(practice.effort_steps.max(1));
            // A punch no key asked for, over the action's steps
            // (`unasked_punch_cost`).
            let unasked = practice.unasked / f64::from(practice.effort_steps.max(1));
            // A proper punch, paid once on the action it came to full
            // reach or landed in (`proper_punch_pay`).
            let proper = std::mem::take(&mut practice.proper_due);
            // And otherwise the list's balance beside the move's own pay.
            let balance = match helper {
                Some(ghost) if !holding => {
                    practice.target_help
                        * one_ai::hips_share(
                            &read_fighter(self, body),
                            &one_ai::targets_of(ghost),
                            practice.target_tail,
                        )
                }
                _ => 0.0,
            };
            let earned = hard_hit + proper + task + balance
                - practice.blow_cost * practice.taken
                - practice.effort_cost * effort
                - practice.guard_cost * guard_off
                - practice.unasked_punch_cost * unasked;
            // Less what its muscles' switching on and off cost
            // (`force_rate_cost`).
            if practice.force_rate_cost > 0.0 {
                earned - practice.force_rate_cost * practice.switching
            } else {
                earned
            }
        } else {
            match fist_off {
                Some(_) if practice.hit => (1.0 - AIM_SHARE) * tracking + AIM_SHARE,
                Some(off) if in_reach => {
                    (1.0 - AIM_SHARE) * tracking + AIM_SHARE * libm::exp(-4.0 * off * off)
                }
                _ => tracking,
            }
        };
        let amp = match (practice.free, practice.amp_from) {
            (true, Some(from)) => {
                one_ai::amp_features(&from, &one_ai::amp_reading(self, body), dt).to_vec()
            }
            _ => Vec::new(),
        };
        let fell =
            down || fighter.hips.1 < FALLEN_HIPS || chest_lean(self, body).abs() > FALLEN_LEAN;
        let (first_body, first_pose) = (follow.first_body, follow.first_pose);
        let strayed = practice.stray_limit.is_some_and(|limit| {
            let across = (fighter.hips.0 - first_body.hips.0) - (wanted.hips.0 - first_pose.hips.0);
            let up = (fighter.hips.1 - first_body.hips.1) - (wanted.hips.1 - first_pose.hips.1);
            libm::hypot(across, up) * METRES > limit
        });
        let judged = Judged {
            reward: if fell || strayed { 0.0 } else { reward },
            fell,
            knocked_out: self.knocked_out(body),
            strayed,
            flung: leg_flung(fighter, wanted),
            injured: self.joint_hurt(body),
            clip: follow.clip,
            after: Vec::new(),
            amp,
            blow: practice.since_blow.is_some_and(|since| since <= BLOW_HOLD),
        };
        // The next action's blows, work and switching count afresh.
        practice.taken = 0.0;
        practice.effort = 0.0;
        practice.effort_steps = 0;
        practice.switching = 0.0;
        practice.guard_off = 0.0;
        practice.unasked = 0.0;
        judged
    }

    /// How far side-view fighter `body`'s muscles changed how hard they are
    /// switched on since `before` (each of its joints' two ways'
    /// `JointDrive::activation`, its joints in their order; empty at first,
    /// which counts nothing), weighed by each joint's strength, as a share of
    /// all its muscles' strength: 1 for every muscle switched fully on or off
    /// once; the arm on side `free` left out; and `before` set to now.
    /// Building force fast is what costs a person energy, where holding it
    /// costs little (`training::Practice::force_rate_cost`).
    pub(crate) fn muscle_force_rate(
        &self,
        body: usize,
        before: &mut Vec<[f64; 2]>,
        free: Option<crate::profile::Side>,
    ) -> f64 {
        use crate::profile::Hinge;
        let free_joints: Vec<usize> = match (
            self.bodies
                .get(body)
                .and_then(|state| state.fighter.as_ref()),
            free,
        ) {
            (Some(rig), Some(side)) => [
                Hinge::Shoulder(side),
                Hinge::Elbow(side),
                Hinge::Wrist(side),
            ]
            .map(|hinge| rig.hinge(hinge))
            .to_vec(),
            _ => Vec::new(),
        };
        let now: Vec<(usize, [f64; 2], f64)> = self
            .bone_joints
            .iter()
            .enumerate()
            .filter(|(_, joint)| self.joint_body(joint) == body)
            .map(|(index, joint)| (index, joint.drive.activation, joint.drive.max_torque))
            .collect();
        let (mut switched, mut all) = (0.0, 0.0);
        if before.len() == now.len() {
            for (&(index, on, strength), was) in now.iter().zip(before.iter()) {
                if free_joints.contains(&index) {
                    continue;
                }
                switched += strength * ((on[0] - was[0]).abs() + (on[1] - was[1]).abs());
                all += 2.0 * strength;
            }
        }
        before.clear();
        before.extend(now.iter().map(|&(_, on, _)| on));
        if all > 0.0 {
            switched / all
        } else {
            0.0
        }
    }

    /// How hard the muscles of side-view fighter `body` work now: each
    /// muscle group's working share squared (`MuscleGroup::active`), weighed
    /// by its joint's strength, as a share of all of them pulling their
    /// hardest, 0 at rest to 1. The square of activation is the usual
    /// measure of muscular effort in optimal control (Anderson and Pandy
    /// 2001), and a bigger muscle's work costs more.
    pub(crate) fn muscle_effort(&self, body: usize) -> f64 {
        self.muscle_effort_where(body, |_| true)
    }

    /// The share of `muscle_effort` that joints `paying` (indices into
    /// `bone_joints`) make, still out of all of side-view fighter `body`'s
    /// muscles' strength, so that it prices their work as the whole body's
    /// effort would (`AiPractice::punch_effort_others`).
    pub(crate) fn muscle_effort_of(&self, body: usize, paying: &[usize]) -> f64 {
        self.muscle_effort_where(body, |index| paying.contains(&index))
    }

    fn muscle_effort_where(&self, body: usize, counted: impl Fn(usize) -> bool) -> f64 {
        let (mut worked, mut all) = (0.0, 0.0);
        for (index, joint) in self.bone_joints.iter().enumerate() {
            if self.joint_body(joint) != body {
                continue;
            }
            for muscles in joint.drive.muscles.iter().filter(|muscles| muscles.tires()) {
                if counted(index) {
                    worked += joint.drive.max_torque * muscles.active() * muscles.active();
                }
                all += joint.drive.max_torque;
            }
        }
        if all > 0.0 {
            worked / all
        } else {
            0.0
        }
    }

    /// How straight side-view fighter `body`'s arm on `side` stands: its
    /// knuckles' distance from its shoulder over the arm's whole length
    /// (upper arm, forearm, hand), 1 straight.
    pub(crate) fn arm_straightness(&self, body: usize, side: Side) -> f64 {
        let rig = self.bodies[body].fighter.as_ref().expect("a fighter");
        let k = side.index();
        let [upper, fore, hand] =
            [rig.upper_arms[k], rig.forearms[k], rig.hands[k]].map(|bone| self.bones[bone]);
        let apart = |a: Vec2, b: Vec2| libm::hypot(a.x - b.x, a.y - b.y);
        apart(upper.a, hand.b)
            / (apart(upper.a, upper.b) + apart(fore.a, fore.b) + apart(hand.a, hand.b)).max(1e-9)
    }

    /// How far side-view fighter `body`'s hand on `side` stands from where
    /// its guard holds it, in metres: from its own shoulder, so that a body
    /// leaning or turning does not count, the place the hand would be in if
    /// its shoulder, elbow and wrist stood at the stance's turns (each arm
    /// bone turned back by its joints' turns from their stance aims), set
    /// against where it is.
    pub(crate) fn guard_off(&self, body: usize, side: Side) -> f64 {
        let rig = self.bodies[body].fighter.as_ref().expect("a fighter");
        let k = side.index();
        let bones = [rig.upper_arms[k], rig.forearms[k], rig.hands[k]];
        let joints = [
            rig.hinge(profile::Hinge::Shoulder(side)),
            rig.hinge(profile::Hinge::Elbow(side)),
            rig.hinge(profile::Hinge::Wrist(side)),
        ];
        let rotate = |v: Vec2, angle: f64| {
            let (sin, cos) = (libm::sin(angle), libm::cos(angle));
            Vec2 {
                x: v.x * cos - v.y * sin,
                y: v.x * sin + v.y * cos,
            }
        };
        let (mut now, mut held) = (Vec2 { x: 0.0, y: 0.0 }, Vec2 { x: 0.0, y: 0.0 });
        let mut off_stance = 0.0;
        for (part, (&bone, &hinge)) in bones.iter().zip(&joints).enumerate() {
            let joint = &self.bone_joints[hinge];
            off_stance += wrap_angle(
                bone_angle(self.bones[joint.b])
                    - bone_angle(self.bones[joint.a])
                    - joint.rest_angle
                    - joint.drive.aim,
            );
            let b = &self.bones[bone];
            // The hand to its middle, where `read_fighter` reads a fist.
            let share = if part == 2 { 0.5 } else { 1.0 };
            let along = Vec2 {
                x: (b.b.x - b.a.x) * share,
                y: (b.b.y - b.a.y) * share,
            };
            let back = rotate(along, -off_stance);
            now = Vec2 {
                x: now.x + along.x,
                y: now.y + along.y,
            };
            held = Vec2 {
                x: held.x + back.x,
                y: held.y + back.y,
            };
        }
        libm::hypot(now.x - held.x, now.y - held.y) * self.mm_per_px() * 0.001
    }

    /// Sets what blows taken and the muscles' work cost each fighter
    /// training moves, for how long after a punch's key the work is free,
    /// what a hard, early hit pays, and whether a punch is paid only by what
    /// it does, as `practice` says (`training::Practice::blow_cost`,
    /// `effort_cost`, `punch_effort_free`, `hard_hit_pay`, `landing_pay`).
    pub(crate) fn price_the_ais(&mut self, practice: &Practice) {
        for state in &mut self.bodies {
            if let Some(own) = state.ai.as_mut().and_then(|ai| ai.practice.as_mut()) {
                own.blow_cost = practice.blow_cost;
                own.effort_cost = practice.effort_cost;
                own.punch_effort_free = practice.punch_effort_free;
                own.hard_hit_pay = practice.hard_hit_pay;
                own.landing_pay = practice.landing_pay;
                own.force_rate_cost = practice.force_rate_cost;
                own.punch_effort_others = practice.punch_effort_others > 0.5;
                own.guard_cost = practice.guard_cost;
                own.target_pay = practice.target_pay;
                own.target_tail = practice.target_tail;
                own.target_hips = practice.target_hips;
                own.target_help = practice.target_help;
                own.unasked_punch_cost = practice.unasked_punch_cost;
                own.proper_punch_pay = practice.proper_punch_pay;
                own.critic_inputs = practice.critic_inputs;
            }
        }
    }

    /// What the one AI's critics see of fighter `body` past what its actor
    /// sees (`training::Practice::critic_inputs`): the floor's push on its
    /// feet and where the other fighter is (`one_ai::critic_body_inputs`),
    /// then the move the other makes and its age, as the AI sees its own
    /// (`one_ai::move_inputs`).
    fn critic_inputs(&self, body: usize) -> Vec<f32> {
        let other = (0..self.bodies.len())
            .find(|&other| other != body && self.bodies[other].fighter.is_some());
        let mut seen = one_ai::critic_body_inputs(self, body, other);
        let made = other
            .and_then(|other| self.bodies[other].ai.as_ref())
            .map(|ai| (ai.follow.clip, ai.move_age));
        seen.extend(one_ai::move_inputs(made));
        seen
    }

    /// Whether a joint of side-view fighter `body` has slipped out of place
    /// or torn apart, a break's own joints left out: in the game's trial,
    /// a fighter the one AI moved bent its ankles 52 and 54 degrees past
    /// their range as it pressed in on a fighter standing still, they
    /// slipped and then tore, and its foot's bones hung out through the skin
    /// for the rest of the bout (hard, idle, seed 1).
    pub(crate) fn joint_hurt(&self, body: usize) -> bool {
        self.bone_joints.iter().any(|joint| {
            !joint.fracture_link
                && (joint.subluxated || joint.broken)
                && self
                    .bones
                    .get(joint.a)
                    .is_some_and(|bone| bone.body as usize == body)
        })
    }

    /// Hands every fighter the AI moves to training (`pairs.rs`): from the
    /// next step on, training chooses each joint's turns in its AI's place
    /// (`act_for_ai`), `practise_ais` playing the AI's part of each step
    /// before the world's step plays the rest, as `drive_ai_fighters` does
    /// for a fighter its AI moves; each try ends once its hips stray
    /// `stray_limit` metres from its recording's path, if given.
    /// With `free`, it is the one AI for all moves that learns
    /// (`one_ai.rs`), copying `teacher`'s moves first if given.
    pub(super) fn hand_the_ais_to_training(
        &mut self,
        stray_limit: Option<f64>,
        free: bool,
        teacher: Option<&'static TrainedAis>,
        last_action: bool,
    ) {
        for state in &mut self.bodies {
            if let Some(ai) = state.ai.as_mut() {
                ai.practice = Some(AiPractice {
                    stray_limit,
                    free,
                    teacher,
                    last_action,
                    ..AiPractice::default()
                });
            }
        }
    }

    /// The AI's part of the step about to be played for every fighter
    /// training moves, as `drive_ai_fighters` plays it for a fighter its AI
    /// moves: call it before each `World::step`. A fighter at the start of
    /// an action then waits for training's choice (`ai_due`, `act_for_ai`).
    pub(crate) fn practise_ais(&mut self) {
        for body in 0..self.bodies.len() {
            let Some(mut ai) = self.bodies[body].ai.take() else {
                continue;
            };
            if ai.practice.is_some() {
                let seen = self.ai_turn(body, &mut ai);
                // What the moves' own AIs would do now, for the one AI to
                // copy.
                let teacher = ai.practice.as_ref().and_then(|practice| practice.teacher);
                let label = match (&seen, teacher) {
                    (Some(_), Some(teacher)) => {
                        let recorded = self.recorded_sees(body, &ai);
                        Some(one_ai::teacher_action(
                            self,
                            body,
                            &ai.follow,
                            teacher.policy(ai.follow.clip),
                            &recorded,
                        ))
                    }
                    _ => None,
                };
                if let Some(practice) = ai.practice.as_mut() {
                    practice.owed_due = practice.critic_inputs && seen.is_some();
                    practice.due = seen;
                    practice.label = label;
                }
            }
            self.bodies[body].ai = Some(ai);
        }
        // What only the critics see, after all the AI sees, now that every
        // fighter's part of the step has played
        // (`training::Practice::critic_inputs`).
        for body in 0..self.bodies.len() {
            let owed = self.bodies[body]
                .ai
                .as_ref()
                .and_then(|ai| ai.practice.as_ref())
                .map_or((false, false), |practice| {
                    (practice.owed_after, practice.owed_due)
                });
            if owed == (false, false) {
                continue;
            }
            let extra = self.critic_inputs(body);
            if let Some(practice) = self.bodies[body]
                .ai
                .as_mut()
                .and_then(|ai| ai.practice.as_mut())
            {
                if let (true, Some(judged)) = (practice.owed_after, practice.judged.as_mut()) {
                    judged.after.extend_from_slice(&extra);
                }
                if let (true, Some(due)) = (practice.owed_due, practice.due.as_mut()) {
                    due.extend_from_slice(&extra);
                }
                practice.owed_after = false;
                practice.owed_due = false;
            }
        }
    }

    /// What a move's own AI sees of fighter `body` (`Follower::observation`,
    /// then where the other's jaw is for a punch, `target_inputs`), whatever
    /// AI moves it: for copying those AIs (`one_ai::teacher_action`).
    fn recorded_sees(&self, body: usize, ai: &AiMover) -> Vec<f32> {
        let mut seen = ai.follow.observation(self, body, false);
        let target = ai
            .follow
            .clip
            .is_strike()
            .then(|| self.jaw_ahead(body))
            .flatten();
        seen.extend(target_inputs(self, body, target));
        seen
    }

    /// What the moves' own AIs would do for fighter `body`'s action now, as
    /// the one AI's action (`one_ai::teacher_action`), if training moves it
    /// with them to copy (`hand_the_ais_to_training`).
    pub(crate) fn ai_label(&self, body: usize) -> Option<&[f32]> {
        self.bodies
            .get(body)?
            .ai
            .as_ref()?
            .practice
            .as_ref()?
            .label
            .as_deref()
    }

    /// What fighter `body`'s AI sees for the action it is to take now, if
    /// training moves it and it is to take one (`practise_ais`).
    pub(crate) fn ai_due(&self, body: usize) -> Option<&[f32]> {
        self.bodies
            .get(body)?
            .ai
            .as_ref()?
            .practice
            .as_ref()?
            .due
            .as_deref()
    }

    /// What came of fighter `body`'s last action, taken, once one has
    /// played out (`Judged`).
    pub(crate) fn take_judged(&mut self, body: usize) -> Option<Judged> {
        self.bodies
            .get_mut(body)?
            .ai
            .as_mut()?
            .practice
            .as_mut()?
            .judged
            .take()
    }

    /// The move side-view fighter `body` follows, if the AI moves it.
    pub(crate) fn ai_clip(&self, body: usize) -> Option<Clip> {
        Some(self.bodies.get(body)?.ai.as_ref()?.follow.clip)
    }

    /// Fighter `body`'s action, as training chose it for its AI (`action`,
    /// as `ai_act` takes it), once `ai_due` says it is to take one.
    pub(crate) fn act_for_ai(&mut self, body: usize, action: &[f32]) {
        let mut ai = self.bodies[body].ai.take().expect("a fighter the AI moves");
        let due = ai
            .practice
            .as_mut()
            .expect("a fighter training moves")
            .due
            .take();
        assert!(
            due.is_some(),
            "an action for a fighter not at an action's start"
        );
        self.ai_act(body, &mut ai, action);
        self.bodies[body].ai = Some(ai);
    }

    /// The move side-view fighter `body` makes from this action on, every key
    /// straight to the AI: a punch asked for, at once, whatever it is doing,
    /// or, while a punch is on its way out, right after (`PUNCH_GOES_OUT`); while a punch is under way and no
    /// key comes, that punch, until its fist is back at its guard
    /// (`follow_punch`); a walk asked for, toward the other fighter or away,
    /// at once, and on for as long as its key is held; and otherwise it
    /// stands. Nothing keeps it from the other fighter: the AI is to learn
    /// its own room (the plan's step 2, 2026-12-05). Before, a punch held
    /// every other key until its recording ended, 1.7 to 1.8 s after its key,
    /// a fighter too near the other stepped back on its own, and a step in
    /// was turned into standing short of the other's feet. A change of move
    /// goes on from the moment of the new move nearest the way it stands
    /// (`Follower::switch_to_nearest`), a punch from its start.
    fn choose_move(&mut self, body: usize, ai: &mut AiMover) {
        // A walk pressed since the last action, which goes before a punch
        // under way.
        let walked = ai.walk.is_some_and(|walk| self.just_pressed(&walk));
        // The next punch waits for the one going out (`PUNCH_GOES_OUT`).
        let going_out = ai
            .punching
            .is_some_and(|punch| punch.age < PUNCH_GOES_OUT - 1e-6);
        let asked = if going_out { None } else { ai.punch.take() };
        let wanted = if let Some(punch) = asked {
            punch
        } else if ai.punching() && !walked {
            return;
        } else if let Some(walk) = ai.walk {
            if walk.forward {
                Clip::Advance
            } else {
                Clip::Retreat
            }
        } else {
            Clip::Stand
        };
        let current = ai.follow.clip;
        if wanted != current || asked.is_some() {
            ai.follow.switch_to_nearest(self, body, wanted, false);
            // A punch's clock starts where the AI's punches set off
            // (`one_ai::PUNCH_CLOCK_START`).
            ai.move_age = one_ai::move_clock_start(wanted);
            if wanted.is_strike() {
                // A strike from its key: its fist is swept for what it meets
                // on every step from now on (`Mover::land_strikes`), so a
                // fist however fast lands on what it meets. Marked once the
                // fist was 5 cm out, as the next action began, a fist that
                // fast reached the head first and went through it uncounted:
                // moved straight out at the muscles' full speed, the arm
                // landed a jab or a cross at 8.3 to 8.7 m/s within 50 ms
                // counted from the key, and not at all counted so
                // (`tests::diagnosis`, runs hardhit and judge_on).
                let hand = punching_side(wanted);
                let target = self.jaw_ahead(body);
                if let Some(mover) = self.bodies[body].mover.as_mut() {
                    mover.strike_driven(hand, PUNCH_LANDS_FOR, PUNCH_BACK_MOST, target);
                }
                ai.punching = Some(Punch {
                    hand,
                    guard: self.punch_reach(body, hand),
                    set_off: false,
                    age: 0.0,
                });
            }
            if let Some(practice) = ai.practice.as_mut() {
                practice.hit = false;
                practice.landed_at = 0.0;
                practice.landed_after = None;
                practice.hard_hit_paid = false;
                practice.landing_paid = None;
                practice.back_paid = false;
                practice.punch_fastest = 0.0;
                practice.proper_done = false;
            }
        } else if walked
            || (self.materials.ai_keeps_place
                && ai.walk.is_some()
                && ai.move_age >= WALK_SECONDS - 1e-6)
        {
            // The step's key again before the last step was done: another
            // step, whose clock starts again, as in practice
            // (`pair_env.PairPractice._next_move`). It ran on instead until
            // 2026-12-21, past any step the AI had practised, and a fighter
            // whose player kept pressing a step came to stand still, leaning
            // over its front foot, for as long as it was pressed. And a walk
            // still short of its place after one stride takes another: sent
            // 44 cm in (`one_ai::STEP_IN_PLACE`), the AI went 30 and stood.
            ai.move_age = 0.0;
        }
    }

    /// How far forward of side-view fighter `body`'s hips the fist on side
    /// `hand` is, in body heights, in its own frame.
    fn punch_reach(&self, body: usize, hand: Side) -> f64 {
        let fighter = read_fighter(self, body);
        fighter.fists[hand.index()].0 - fighter.hips.0
    }

    /// Follows side-view fighter `body`'s punch under way, at the start of an
    /// action: its fist has set off once it has gone `FIST_SET_OFF` forward of
    /// where it stood in its guard as the punch was asked for, and once it is
    /// back within that of the guard the punch is over and its strike ends
    /// (`Mover::end_driven_strike`). A punch whose fist has not set off within
    /// `PUNCH_WAITS`, or whose move another key has taken first, is not
    /// thrown, and its strike ends too. The punch is a strike from its key
    /// (`World::choose_move`); before, it was marked one only here, once its
    /// fist had set off, and a fast fist reached the head first.
    fn follow_punch(&mut self, body: usize, ai: &mut AiMover) {
        let Some(mut punch) = ai.punching else {
            return;
        };
        punch.age += action_seconds(self);
        let out = self.punch_reach(body, punch.hand) - punch.guard;
        let over = if punch.set_off {
            out < FIST_SET_OFF
        } else {
            punch.set_off = out > FIST_SET_OFF;
            !punch.set_off && (punch.age > PUNCH_WAITS || !ai.follow.clip.is_strike())
        };
        if over {
            if let Some(mover) = self.bodies[body].mover.as_mut() {
                mover.end_driven_strike();
            }
            ai.punching = None;
            return;
        }
        ai.punching = Some(punch);
    }

    /// How much farther side-view fighter `body`'s hips are from the nearest
    /// other fighter's ahead of it than two fighters stand
    /// (`NEAREST_STAND`), in body heights: below 0 nearer.
    pub(crate) fn hips_room(&self, body: usize) -> f64 {
        let hips = |fighter: usize| -> Option<f64> {
            let rig = self.bodies.get(fighter)?.fighter.as_ref()?;
            Some(self.bones.get(rig.pelvis)?.b.x)
        };
        let (Some(frame), Some(own)) = (self.fighter_frame(body), hips(body)) else {
            return f64::INFINITY;
        };
        (0..self.bodies.len())
            .filter(|&other| other != body && self.bodies[other].fighter.is_some())
            .filter_map(hips)
            .map(|other| frame.facing * (other - own) / frame.height)
            .filter(|&gap| gap > 0.0)
            .map(|gap| gap - super::mover::NEAREST_STAND)
            .fold(f64::INFINITY, f64::min)
    }

    /// The room between the balls of side-view fighter `body`'s lead foot and
    /// the nearest other fighter's lead foot ahead of it, in body heights.
    #[cfg(test)]
    fn feet_room(&self, body: usize) -> f64 {
        let ball = |fighter: usize| -> Option<f64> {
            let rig = self.bodies.get(fighter)?.fighter.as_ref()?;
            Some(self.bones.get(rig.feet[Side::Lead.index()])?.b.x)
        };
        let (Some(frame), Some(own)) = (self.fighter_frame(body), ball(body)) else {
            return f64::INFINITY;
        };
        (0..self.bodies.len())
            .filter(|&other| other != body && self.bodies[other].fighter.is_some())
            .filter_map(ball)
            .map(|other| frame.facing * (other - own) / frame.height)
            .filter(|&gap| gap > -0.5)
            .fold(f64::INFINITY, f64::min)
    }

    /// Where the balls of side-view fighter `body`'s feet stand, forward of
    /// where it was built, in body heights, the lead foot's first, read as
    /// getting up reads them (`rise.rs`).
    fn fighter_feet(&self, body: usize) -> Option<[f64; 2]> {
        let rig = self.bodies.get(body)?.fighter.clone()?;
        let frame = self.fighter_frame(body)?;
        Some(
            self.measured_pose(&rig, &frame)
                .feet
                .map(|foot| foot.ball.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Joints;

    mod back;
    mod diagnosis;
    mod falls;
    mod hits;
    mod landings;
    mod leaning;
    mod mashing;
    mod muscles;
    mod one_leg;
    mod replay;
    mod rises;
    mod rocked;
    mod sees_body;
    mod targets;
    pub(crate) mod timing;
    mod walk;
    mod wrists;

    /// Two fighters the AI moves, in the game's world, by the AIs built in
    /// or, with `RP_AIS=FOLDER`, a training run's (`with_ais`), on the body
    /// they learned on (`ai_settings`).
    fn fighters() -> World {
        fighters_at(SIDE_FIGHTER_SPACING)
    }

    /// `fighters`, `spacing` body heights apart.
    fn fighters_at(spacing: f64) -> World {
        let settings = ai_settings();
        let mut materials = Materials {
            fighters_by_ai: true,
            reuse_soft_work: true,
            ..Materials::default()
        };
        crate::apply_settings(&mut materials, &settings).expect("the read-outs' settings");
        with_ais(create_side_fighters_with(materials, spacing, &settings))
    }

    /// The settings the read-outs lay over the body the AIs learned on
    /// (`training::as_the_ais_learned`): those of the run `RP_AIS` names,
    /// which its fighters learned on (its `settings.txt`, `run_body`, as
    /// `use_ais_from` reads it for the game), then `RP_SET`'s (`NAME=VALUE`,
    /// several separated by commas).
    fn ai_settings() -> Vec<(String, String)> {
        // With no run named, the built-in AI on the body it learned on.
        let mut settings = match std::env::var("RP_AIS") {
            Ok(folder) => run_body(std::path::Path::new(&folder)).expect("RP_AIS's settings"),
            Err(_) => built_in_body(),
        };
        if let Ok(set) = std::env::var("RP_SET") {
            settings.extend(crate::parse_settings(&[set]).expect("RP_SET's settings"));
        }
        settings
    }

    /// How the run `RP_AIS` names paid and charged its fighters in practice
    /// (its `pay.txt`, a `NAME=VALUE` a line, as `train.py` writes it:
    /// `training::Practice::blow_cost`, `effort_cost`, `punch_effort_free`,
    /// `hard_hit_pay`, `landing_pay`), for the read-outs that pay what the
    /// AIs do as training did (`World::price_the_ais`); as runs were paid
    /// before 2026-12-07 for a run with none.
    fn ai_pay() -> Practice {
        let mut practice = Practice::default();
        let Ok(folder) = std::env::var("RP_AIS") else {
            return practice;
        };
        let file = std::path::Path::new(&folder).join("pay.txt");
        let Ok(text) = std::fs::read_to_string(file) else {
            return practice;
        };
        for line in text.lines() {
            let Some((name, value)) = line.split_once('=') else {
                continue;
            };
            let value: f64 = value.trim().parse().expect("a pay is a number");
            match name.trim() {
                "blow_cost" => practice.blow_cost = value,
                "effort_cost" => practice.effort_cost = value,
                "punch_effort_free" => practice.punch_effort_free = value,
                "hard_hit_pay" => practice.hard_hit_pay = value,
                "landing_pay" => practice.landing_pay = value,
                "force_rate_cost" => practice.force_rate_cost = value,
                "punch_effort_others" => practice.punch_effort_others = value,
                "guard_cost" => practice.guard_cost = value,
                "target_pay" => practice.target_pay = value,
                "target_tail" => practice.target_tail = value,
                "target_hips" => practice.target_hips = value,
                "target_help" => practice.target_help = value,
                "unasked_punch_cost" => practice.unasked_punch_cost = value,
                "proper_punch_pay" => practice.proper_punch_pay = value,
                other => panic!("pay.txt names no pay `{other}`"),
            }
        }
        practice
    }

    /// `world`'s fighters moved by the AIs in the folder `RP_AIS` names, if
    /// it names one: a training run's `ais/`, before they are built in.
    /// With `RP_AIS_RIGHT=FOLDER` as well, the right fighter is moved by that
    /// run's AIs instead, the left by `RP_AIS`'s: one AI set against another
    /// in the same fights (cross-play), to tell an AI that falls more from
    /// one whose opponent, the same AI, got harder to stand against. Both
    /// fighters are built on `RP_AIS`'s body.
    fn with_ais(mut world: World) -> World {
        let load = |name: &str| -> Option<&'static TrainedAis> {
            let folder = std::env::var(name).ok()?;
            Some(Box::leak(Box::new(
                TrainedAis::from_folder(std::path::Path::new(&folder))
                    .unwrap_or_else(|error| panic!("{name}'s AIs: {error}")),
            )))
        };
        let (left, right) = (load("RP_AIS"), load("RP_AIS_RIGHT"));
        for (body, state) in world.bodies.iter_mut().enumerate() {
            let chosen = if body == 1 { right.or(left) } else { left };
            if let (Some(ai), Some(ais)) = (state.ai.as_mut(), chosen) {
                ai.ais = ais;
            }
        }
        world
    }

    fn step_world(world: &mut World, moves: &[(usize, Move)]) {
        let mut input = InputState::default();
        for (slot, &made) in input.moves.iter_mut().zip(moves) {
            *slot = Some(made);
        }
        let dt = world.materials.fixed_dt;
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
    }

    /// How side-view fighter `body` stands, for the read-outs: on its feet
    /// or down, getting up, and the move its AI follows.
    fn fighter_state(world: &World, body: usize) -> String {
        let down = world.bodies[body]
            .mover
            .as_ref()
            .and_then(|mover| mover.down.as_ref());
        let feet = match down {
            None => "on its feet".to_string(),
            Some(down) => format!(
                "down{}{}",
                if down.getting_up() {
                    ", getting up"
                } else {
                    ""
                },
                if down.standing_up() {
                    ", standing up"
                } else {
                    ""
                }
            ),
        };
        let ai = world.bodies[body]
            .ai
            .as_ref()
            .map_or("none".to_string(), |ai| {
                format!(
                    "{}{}",
                    ai.follow.clip.name(),
                    if ai.settling > 0 { ", settling" } else { "" }
                )
            });
        format!("{feet}; its AI's move: {ai}")
    }

    /// What fighter `body`'s legs are doing, for the read-out of bone
    /// showing: each joint turned past its range (and whether by its own
    /// muscles), each foot's toes' turn, and how near each of its feet and
    /// toes comes to the other fighter's shins, feet and toes, in
    /// centimetres.
    fn legs_state(world: &World, body: usize) -> String {
        let mut parts = Vec::new();
        for bent in crate::inspect::bent_joints(world) {
            let joint = &world.bone_joints[bent.joint];
            if world.bones[joint.a].body as usize != body {
                continue;
            }
            parts.push(format!(
                "{} {:.0} deg past its range{}",
                crate::inspect::joint_name(world, bent.joint),
                bent.past.to_degrees(),
                if bent.driven { " by its muscles" } else { "" }
            ));
        }
        if let Some(toes) = world.toe_turns(body) {
            parts.push(format!(
                "toes turned {:.0} and {:.0} deg",
                toes[0].to_degrees(),
                toes[1].to_degrees()
            ));
        }
        if let Some(driven) = world.bodies[body]
            .mover
            .as_ref()
            .and_then(|mover| mover.driven.as_ref())
        {
            parts.push(format!(
                "the AI turning them {:.0} and {:.0} deg",
                driven.toes[0].to_degrees(),
                driven.toes[1].to_degrees()
            ));
        }
        let legs = |fighter: usize| -> Vec<usize> {
            let Some(rig) = world.bodies[fighter].fighter.as_ref() else {
                return Vec::new();
            };
            let mut bones = vec![rig.feet[0], rig.feet[1]];
            if let Some(toes) = rig.toes {
                bones.extend(toes.bones);
            }
            bones
        };
        let other = 1 - body;
        let mut theirs = legs(other);
        if let Some(rig) = world.bodies[other].fighter.as_ref() {
            theirs.extend(rig.shins);
        }
        let cm = world.mm_per_px() * 0.1;
        let nearest = legs(body)
            .iter()
            .flat_map(|&mine| {
                let bone = world.bones[mine];
                theirs.iter().map(move |&their| {
                    let them = world.bones[their];
                    [bone.a, bone.b]
                        .iter()
                        .map(|&end| distance_to_segment(end, them.a, them.b))
                        .chain(
                            [them.a, them.b]
                                .iter()
                                .map(|&end| distance_to_segment(end, bone.a, bone.b)),
                        )
                        .fold(f64::INFINITY, f64::min)
                })
            })
            .fold(f64::INFINITY, f64::min);
        parts.push(format!(
            "its feet {:.0} cm from the other's legs",
            nearest * cm
        ));
        parts.join("; ")
    }

    /// How far side-view fighter `body`, moved by `ai`, strays from its
    /// move's recording now in the ways only a leg flung out does: how much
    /// higher its higher foot is above the floor than the recording's, in
    /// metres, and how far its farther-turned ankle and hip are from the
    /// recording's turns, in degrees.
    fn leg_strays(world: &World, body: usize, ai: &AiMover) -> (f64, [f64; 3]) {
        let follow = &ai.follow;
        let fighter = super::super::follow::read_fighter(world, body);
        let wanted = super::super::follow::read_pose(
            &follow
                .clip
                .recording()
                .pose_at(follow.time, &follow.stance.pose()),
            follow.stance,
        );
        let lifted = (0..2)
            .map(|side| (fighter.feet[side].1 - wanted.feet[side].1) * METRES)
            .fold(f64::MIN, f64::max);
        // Ankles, hips and knees, the lead leg's and the rear's
        // (`Hinge::ALL`).
        let joints = [[9, 15], [7, 13], [8, 14]].map(|pair| {
            pair.iter()
                .map(|&place| {
                    wrap_angle(fighter.turns[place] - wanted.turns[place])
                        .abs()
                        .to_degrees()
                })
                .fold(0.0, f64::max)
        });
        (lifted, joints)
    }

    /// Prints how far the fighters the AI moves stray from their moves'
    /// recordings in the random fights `RP_SEEDS` names (1 to 20 if not;
    /// `RP_AIS` for a run's AIs), at the start of each of the AI's actions
    /// while a fighter is on its feet (`leg_strays`): their spread over all
    /// such moments more than a second from a fall or from bone showing
    /// through whole skin, and the most in the half second before each fall
    /// and each time bone showed (`cargo test --release --lib
    /// print_ai_leg_strays -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints how far legs stray in random fights; run with --ignored --nocapture"]
    fn print_ai_leg_strays() {
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=20).collect(), |seeds| {
            seeds
                .split(',')
                .map(|seed| seed.trim().parse().expect("a seed"))
                .collect()
        });
        // Each moment: the fight, the fighter, when, and its strays.
        type Moment = (u64, usize, f64, f64, [f64; 3]);
        type Happening = (u64, usize, f64, &'static str);
        // The fights on all cores, each its own moments and happenings.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let played: std::sync::Mutex<Vec<(Vec<Moment>, Vec<Happening>)>> =
            std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&seed) = seeds.get(index) else {
                        break;
                    };
                    let mut moments: Vec<Moment> = Vec::new();
                    let mut events: Vec<Happening> = Vec::new();
                    {
                        let mut world = fighters();
                        let dt = world.materials.fixed_dt;
                        let mut moves = RandomMoves::new(seed);
                        let mut was_down = [false; 2];
                        let mut wounded = vec![false; world.bones.len()];
                        for step in 0..(20.0 / dt) as usize {
                            let mut input = InputState::default();
                            for (body, made) in moves.next_step().into_iter().enumerate() {
                                if let Some(made) = made {
                                    input.moves[body] = Some((body, made));
                                }
                            }
                            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                            let seconds = (step + 1) as f64 * dt;
                            for (body, was) in was_down.iter_mut().enumerate() {
                                let down = world.fighter_fallen(body);
                                if down && !*was {
                                    events.push((seed, body, seconds, "fall"));
                                }
                                *was = down;
                                let Some(ai) = world.bodies[body].ai.as_ref() else {
                                    continue;
                                };
                                let starting = ai.action.is_some_and(|action| action.steps == 1);
                                if !down && ai.settling == 0 && starting {
                                    let (foot, joints) = leg_strays(&world, body, ai);
                                    moments.push((seed, body, seconds, foot, joints));
                                }
                            }
                            wounded.resize(world.bones.len(), false);
                            let mut showing = vec![false; world.bones.len()];
                            for bare in crate::inspect::bare_bones(&world) {
                                let body = world.bones[bare.bone].body as usize;
                                if body > 1 {
                                    continue;
                                }
                                let kind = crate::inspect::shown(&world, &bare);
                                if kind.is_some() {
                                    showing[bare.bone] = true;
                                }
                                if kind == Some(crate::inspect::Shown::InWound) {
                                    wounded[bare.bone] = true;
                                }
                                if kind == Some(crate::inspect::Shown::Whole) && !wounded[bare.bone]
                                {
                                    events.push((seed, body, seconds, "bone"));
                                }
                            }
                            for (wound, shows) in wounded.iter_mut().zip(showing) {
                                *wound &= shows;
                            }
                        }
                    }
                    played.lock().expect("fights").push((moments, events));
                });
            }
        });
        let mut moments: Vec<Moment> = Vec::new();
        let mut events: Vec<Happening> = Vec::new();
        for (mine, happened) in played.into_inner().expect("fights") {
            moments.extend(mine);
            events.extend(happened);
        }
        events.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
        let near = |moment: &(u64, usize, f64, f64, [f64; 3]), before: f64, after: f64| {
            events.iter().any(|&(seed, body, at, _)| {
                seed == moment.0
                    && body == moment.1
                    && moment.2 >= at - before
                    && moment.2 <= at + after
            })
        };
        let calm: Vec<_> = moments
            .iter()
            .filter(|moment| !near(moment, 1.0, 1.0))
            .collect();
        let spread = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            let at = |share: f64| values[((values.len() - 1) as f64 * share) as usize];
            format!(
                "median {:.2}, 90% {:.2}, 99% {:.2}, 99.9% {:.2}, most {:.2}",
                at(0.5),
                at(0.9),
                at(0.99),
                at(0.999),
                at(1.0)
            )
        };
        println!(
            "{} moments on their feet in {} fights, {} more than a second from a fall or bone showing:",
            moments.len(),
            seeds.len(),
            calm.len()
        );
        println!(
            "  foot lifted above the recording's, metres: {}",
            spread(&mut calm.iter().map(|moment| moment.3).collect())
        );
        for (index, name) in ["ankle", "hip", "knee"].iter().enumerate() {
            println!(
                "  {name}, degrees: {}",
                spread(&mut calm.iter().map(|moment| moment.4[index]).collect())
            );
        }
        for (lift, ankle, hip) in [(0.2, 60.0, 50.0), (0.25, 70.0, 60.0), (0.3, 80.0, 70.0)] {
            let past = |moment: &&(u64, usize, f64, f64, [f64; 3])| {
                moment.3 > lift || moment.4[0] > ankle || moment.4[1] > hip
            };
            let events_caught = events
                .iter()
                .filter(|&&(seed, body, at, _)| {
                    moments.iter().any(|moment| {
                        moment.0 == seed
                            && moment.1 == body
                            && moment.2 <= at
                            && moment.2 >= at - 0.5
                            && past(&moment)
                    })
                })
                .count();
            println!(
                "  limits: foot lifted {lift} m, ankle {ankle} deg, hip {hip} deg: past them on {:.2}% of the calm moments; in the half second before {events_caught} of the {} falls and bones",
                100.0 * calm.iter().filter(|moment| past(moment)).count() as f64 / calm.len().max(1) as f64,
                events.len()
            );
        }
        // Each event once per half second: the most in the half second before.
        let mut last: Option<(u64, usize, f64, &str)> = None;
        for &(seed, body, at, what) in &events {
            if last.is_some_and(|(s, b, t, w)| s == seed && b == body && w == what && at - t < 0.5)
            {
                continue;
            }
            last = Some((seed, body, at, what));
            let before: Vec<_> = moments
                .iter()
                .filter(|moment| {
                    moment.0 == seed && moment.1 == body && moment.2 <= at && moment.2 >= at - 0.5
                })
                .collect();
            let most = |pick: &dyn Fn(&(u64, usize, f64, f64, [f64; 3])) -> f64| {
                before.iter().map(|moment| pick(moment)).fold(0.0, f64::max)
            };
            println!(
                "  {what} of fighter {body} in fight {seed} at {at:.2} s: before it, foot lifted {:.2} m, ankle {:.0}, hip {:.0}, knee {:.0} deg",
                most(&|moment| moment.3),
                most(&|moment| moment.4[0]),
                most(&|moment| moment.4[1]),
                most(&|moment| moment.4[2]),
            );
        }
    }

    /// How far out an arm reaches, its knuckles' distance from its shoulder
    /// over the arm's whole length (upper arm, forearm, hand): 1 straight.
    fn reach_of(shoulder: Place, elbow: Place, wrist: Place, knuckles: Place) -> f64 {
        let apart = |a: Place, b: Place| libm::hypot(a.0 - b.0, a.1 - b.1);
        apart(shoulder, knuckles)
            / (apart(shoulder, elbow) + apart(elbow, wrist) + apart(wrist, knuckles)).max(1e-9)
    }

    /// The joint groups whose shaking the read-outs measure
    /// (`wobble_group`).
    const WOBBLE_GROUPS: [&str; 4] = ["arms", "trunk", "neck and head", "legs"];

    /// The group (`WOBBLE_GROUPS`) of the joint at `place` among the AI's
    /// pose's joints (`Hinge::ALL`).
    fn wobble_group(place: usize) -> usize {
        use crate::profile::Hinge;
        match Hinge::ALL[place] {
            Hinge::Shoulder(_) | Hinge::Elbow(_) | Hinge::Wrist(_) => 0,
            Hinge::Back | Hinge::Mid => 1,
            Hinge::Neck | Hinge::Head => 2,
            Hinge::Hip(_) | Hinge::Knee(_) | Hinge::Ankle(_) => 3,
        }
    }

    /// Adds to `wobble` each joint's turn's second difference across three
    /// readings in a row, `a`, `b` and `c`, a thirtieth of a second apart,
    /// squared, by its group (`wobble_group`): the shake the read-outs
    /// measure.
    fn add_wobble(wobble: &mut [(f64, u32); 4], a: &[f64], b: &[f64], c: &[f64]) {
        for place in 0..POSE_JOINTS {
            let second = c[place] - 2.0 * b[place] + a[place];
            let entry = &mut wobble[wobble_group(place)];
            entry.0 += second * second;
            entry.1 += 1;
        }
    }

    /// Each group's wobble (`add_wobble`), the root mean square, in degrees.
    fn wobble_degrees((sum, count): (f64, u32)) -> f64 {
        (sum / f64::from(count.max(1))).sqrt().to_degrees()
    }

    /// The recorded person's wobble (`add_wobble`), every move the one AI
    /// learns laid on the game's stance, as its AIs read them.
    /// Prints how far the recorded person's trunk bends, move by move, as
    /// the AIs read the recordings (`Clip::readings`): each of the lower
    /// back's and the mid spine's turns' spread about its mean and its
    /// range, in degrees, and its shake as the read-outs measure it (`cargo
    /// test --release --lib print_recorded_trunk -- --ignored --nocapture`),
    /// to set a fighter's trunk beside (`print_still_shake`'s `RP_SERIES`).
    #[test]
    #[ignore = "prints the recorded person's trunk bending; run with --ignored --nocapture"]
    fn print_recorded_trunk() {
        use crate::profile::Hinge;
        let place = |hinge| {
            Hinge::ALL
                .iter()
                .position(|&joint| joint == hinge)
                .expect("a pose joint")
        };
        for clip in [
            Clip::Stand,
            Clip::Advance,
            Clip::Retreat,
            Clip::Jab,
            Clip::Cross,
        ] {
            let readings = clip.readings(profile::Stance::Classic);
            let mut line = format!("{clip:?} ({} readings):", readings.len());
            for (name, hinge) in [("lower back", Hinge::Back), ("mid spine", Hinge::Mid)] {
                let turns: Vec<f64> = readings
                    .iter()
                    .map(|reading| reading.turns[place(hinge)].to_degrees())
                    .collect();
                let mean = turns.iter().sum::<f64>() / turns.len() as f64;
                let spread = (turns.iter().map(|turn| (turn - mean).powi(2)).sum::<f64>()
                    / turns.len() as f64)
                    .sqrt();
                let (low, high) = turns
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &turn| {
                        (low.min(turn), high.max(turn))
                    });
                let jolts: Vec<f64> = turns
                    .windows(3)
                    .map(|three| three[2] - 2.0 * three[1] + three[0])
                    .collect();
                let shake = (jolts.iter().map(|jolt| jolt * jolt).sum::<f64>()
                    / jolts.len().max(1) as f64)
                    .sqrt();
                line.push_str(&format!(
                    " {name} spread {spread:.2} deg, range {:.1} deg, shake {shake:.3} deg;",
                    high - low
                ));
            }
            println!("{line}");
        }
    }

    fn recorded_wobble() -> [(f64, u32); 4] {
        let mut wobble = [(0.0f64, 0u32); 4];
        for clip in [
            Clip::Stand,
            Clip::Advance,
            Clip::Retreat,
            Clip::Jab,
            Clip::Cross,
        ] {
            let readings = clip.readings(profile::Stance::Classic);
            for window in readings.windows(3) {
                add_wobble(
                    &mut wobble,
                    &window[0].turns,
                    &window[1].turns,
                    &window[2].turns,
                );
            }
        }
        wobble
    }

    /// A movement AI that senses its fighter late (`Materials::ai_sense_delay`)
    /// senses, at each of its actions, its body and the other fighter as
    /// they were at its action before, and its move and the move's age as
    /// they are now, as a person's intentions reach them at once: given the
    /// same actions, so that the fighters move alike either way, each thing
    /// sensed an action late is what the fighter sensing at once sensed an
    /// action before, and its move is what it senses now.
    #[test]
    fn an_ai_senses_its_body_an_action_late() {
        let sensed = |delay: usize| -> Vec<Vec<f32>> {
            let settings = vec![
                ("boxer_stance".to_string(), "true".to_string()),
                ("fighter_toes".to_string(), "false".to_string()),
                ("ai_sense_delay".to_string(), delay.to_string()),
            ];
            let mut materials = Materials {
                fighters_by_ai: true,
                ..Materials::default()
            };
            crate::apply_settings(&mut materials, &settings).expect("the settings");
            let mut world = create_side_fighters_with(materials, SIDE_FIGHTER_SPACING, &settings);
            world.hand_the_ais_to_training(None, true, None, false);
            world.practise_ais();
            let still = {
                let mut action = one_ai::free_action(&world, 0, &[0.0; ACTION_SIZE]);
                action.resize(one_ai::free_action_size(&world, 0), 0.0);
                action
            };
            let mut seen = Vec::new();
            while seen.len() < 6 {
                for body in 0..2 {
                    if let Some(now) = world.ai_due(body).map(<[f32]>::to_vec) {
                        if body == 0 {
                            seen.push(now);
                        }
                        world.act_for_ai(body, &still);
                    }
                }
                // A jab asked for after the second action, so that the move
                // sensed changes.
                let moves = if seen.len() == 2 {
                    vec![(0, Move::Jab)]
                } else {
                    Vec::new()
                };
                step_world(&mut world, &moves);
                world.practise_ais();
                let _ = (world.take_judged(0), world.take_judged(1));
            }
            seen
        };
        let (now, late) = (sensed(0), sensed(1));
        let base = now[0].len();
        let intended = base - one_ai::MOVES.len() - 4..base - 3;
        assert_eq!(
            late[0], now[0],
            "the first action has nothing older to sense"
        );
        for action in 1..now.len() {
            for place in 0..base {
                let (sensed_late, expected) = if intended.contains(&place) {
                    (late[action][place], now[action][place])
                } else {
                    (late[action][place], now[action - 1][place])
                };
                assert_eq!(
                    sensed_late.to_bits(),
                    expected.to_bits(),
                    "action {action}, number {place}: sensed {sensed_late}, expected {expected}"
                );
            }
        }
        assert!(
            (1..now.len())
                .any(|action| now[action][intended.clone()] != now[action - 1][intended.clone()]),
            "the move sensed never changed: this test shows nothing of the move"
        );
    }

    /// A fighter the AI moves with slower muscles (`Materials::muscle_rise`)
    /// changes how hard its muscles pull by no more than their whole
    /// strength over that time: its lead hip aimed far from its stance at
    /// once, the hip's torque changes from one step to the next by no more
    /// than the hip's strength times the step over `muscle_rise`, where
    /// muscles that answer at once change it several times as fast.
    #[test]
    fn slower_muscles_change_their_pull_no_faster_than_muscle_rise() {
        use crate::profile::Hinge;
        let place = Hinge::ALL
            .iter()
            .position(|&joint| joint == Hinge::Hip(Side::Lead))
            .expect("the lead hip");
        // The most the lead hip's torque changed from one step to the next
        // once the AI moved the fighter, and the most `rise` lets it.
        let fastest = |rise: f64| -> (f64, f64) {
            let settings = vec![
                ("boxer_stance".to_string(), "true".to_string()),
                ("fighter_toes".to_string(), "false".to_string()),
                ("muscle_rise".to_string(), rise.to_string()),
            ];
            let mut materials = Materials {
                fighters_by_ai: true,
                ..Materials::default()
            };
            crate::apply_settings(&mut materials, &settings).expect("the settings");
            let mut world = create_side_fighters_with(materials, SIDE_FIGHTER_SPACING, &settings);
            world.hand_the_ais_to_training(None, true, None, false);
            world.practise_ais();
            let hip = world.bodies[0]
                .fighter
                .as_ref()
                .expect("a fighter")
                .hinge(Hinge::Hip(Side::Lead));
            // The hip's torque after each step from the AI's first action on
            // (the AI takes the fighter once it has settled, `SETTLE_STEPS`):
            // the stance held for six actions, then the lead hip aimed far at
            // once for six.
            let mut torques = Vec::new();
            let mut actions = 0;
            while actions < 12 {
                for body in 0..2 {
                    if world.ai_due(body).is_some() {
                        let mut turns = [0.0; ACTION_SIZE];
                        if body == 0 && actions >= 6 {
                            turns[place] = 0.6;
                        }
                        let mut action = one_ai::free_action(&world, body, &turns);
                        action.resize(one_ai::free_action_size(&world, body), 0.0);
                        world.act_for_ai(body, &action);
                        if body == 0 {
                            actions += 1;
                        }
                    }
                }
                step_world(&mut world, &[]);
                world.practise_ais();
                let _ = (world.take_judged(0), world.take_judged(1));
                if actions > 0 {
                    torques.push(world.joint_torque(hip));
                }
            }
            let most = torques
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f64::max);
            let allowed =
                world.bone_joints[hip].drive.max_torque * world.materials.fixed_dt / rise.max(1e-9);
            (most, allowed)
        };
        let (slow, allowed) = fastest(0.1);
        assert!(
            slow <= allowed * 1.001,
            "the hip's torque changed {slow:.1} N m in a step, more than {allowed:.1}"
        );
        let (quick, _) = fastest(0.0);
        assert!(
            quick > 1.5 * allowed,
            "muscles that answer at once changed the hip's torque only {quick:.1} N m in a step, against {allowed:.1}"
        );
    }

    /// A fighter the AI moves whose muscles follow it a moment late
    /// (`Materials::muscle_lag`) has each joint's aim move that share of the
    /// way toward what the AI asks each step: its lead hip asked at once for
    /// 0.6 rad more than its stance, the hip's aim moves about
    /// `1 - exp(-step / lag)` of that in the first step and nearly all of it
    /// within six actions, where with no lag it is there within the step.
    #[test]
    fn muscles_follow_the_ai_a_moment_late_with_muscle_lag() {
        use crate::profile::Hinge;
        const ASKED: f64 = 0.6;
        let place = Hinge::ALL
            .iter()
            .position(|&joint| joint == Hinge::Hip(Side::Lead))
            .expect("the lead hip");
        // How far the hip's aim moved in the first step after the AI asked
        // for the turn, and in all the six actions after; and the step.
        let follows = |lag: f64| -> (f64, f64, f64) {
            let settings = vec![
                ("boxer_stance".to_string(), "true".to_string()),
                ("fighter_toes".to_string(), "false".to_string()),
                ("muscle_lag".to_string(), lag.to_string()),
            ];
            let mut materials = Materials {
                fighters_by_ai: true,
                ..Materials::default()
            };
            crate::apply_settings(&mut materials, &settings).expect("the settings");
            let mut world = create_side_fighters_with(materials, SIDE_FIGHTER_SPACING, &settings);
            world.hand_the_ais_to_training(None, true, None, false);
            world.practise_ais();
            let hip = world.bodies[0]
                .fighter
                .as_ref()
                .expect("a fighter")
                .hinge(Hinge::Hip(Side::Lead));
            // The hip's aim after each step from the AI's first action on
            // (the AI takes the fighter once it has settled,
            // `SETTLE_STEPS`), with how many actions it had taken: the
            // stance held for six actions, then the turn asked for six.
            let mut aims: Vec<(u32, f64)> = Vec::new();
            let mut actions = 0;
            while actions < 12 {
                for body in 0..2 {
                    if world.ai_due(body).is_some() {
                        let mut turns = [0.0; ACTION_SIZE];
                        if body == 0 && actions >= 6 {
                            turns[place] = ASKED;
                        }
                        let mut action = one_ai::free_action(&world, body, &turns);
                        action.resize(one_ai::free_action_size(&world, body), 0.0);
                        world.act_for_ai(body, &action);
                        if body == 0 {
                            actions += 1;
                        }
                    }
                }
                step_world(&mut world, &[]);
                world.practise_ais();
                let _ = (world.take_judged(0), world.take_judged(1));
                if actions > 0 {
                    aims.push((actions, world.bone_joints[hip].drive.swing));
                }
            }
            let before = aims
                .iter()
                .rev()
                .find(|(taken, _)| *taken <= 6)
                .expect("steps before the turn was asked")
                .1;
            let after: Vec<f64> = aims
                .iter()
                .filter(|(taken, _)| *taken > 6)
                .map(|&(_, aim)| aim)
                .collect();
            (
                (after[0] - before).abs(),
                (after[after.len() - 1] - before).abs(),
                world.materials.fixed_dt,
            )
        };
        let (at_once, _, _) = follows(0.0);
        assert!(
            at_once > 0.7 * ASKED,
            "with no lag the hip's aim moved only {at_once:.3} rad in the first step"
        );
        let (first, all, dt) = follows(0.05);
        let share = ASKED * (1.0 - libm::exp(-dt / 0.05));
        assert!(
            first <= share + 0.04 && first >= 0.5 * share,
            "the hip's aim moved {first:.3} rad in the first step, where the lag moves it about {share:.3}"
        );
        assert!(
            all >= 0.8 * ASKED,
            "the hip's aim came only {all:.3} rad toward the {ASKED} asked in six actions"
        );
    }

    /// Prints, for each joint of a fighter the AI moves (`RP_AIS`'s body,
    /// `RP_SET`), how stiffly its muscles hold it as built and as the solver
    /// lets them (`World::solve_joint_drives`: no stiffer than its two
    /// pieces' turning mass rings at a quarter of the substep rate), in
    /// newton metres a radian, and the two pieces' turning masses, in
    /// kilogram square metres (`cargo test --release --lib print_joint_caps
    /// -- --ignored --nocapture`). A joint the cap holds far below its
    /// muscles' stiffness bends far more under a push than its muscles would
    /// let it.
    #[test]
    #[ignore = "prints how the solver caps each joint's muscles; run with --ignored --nocapture"]
    fn print_joint_caps() {
        let mut world = fighters();
        for _ in 0..30 {
            step_world(&mut world, &[]);
        }
        world.measure_bone_pieces();
        world.measure_joint_sides();
        let h = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
        let cap = 2.0 * std::f64::consts::PI * 0.25 / h;
        let newton_metres = world.newton_metres();
        let kg_square_metres = |mass: f64| {
            let m_per_px = world.mm_per_px() * 0.001;
            mass * super::super::soft::KG_PER_MASS * m_per_px * m_per_px
        };
        println!("joint: muscles' stiffness as built / as the solver lets it, N m a radian (share); the pieces' turning mass, kg m^2");
        for (index, joint) in world.bone_joints.iter().enumerate() {
            if world.joint_body(joint) != 0 || joint.drive.stiffness <= 0.0 {
                continue;
            }
            let Some(Some(sides)) = world.joint_sides.get(index) else {
                continue;
            };
            let mass = sides.turning_mass(false);
            let built = joint.drive.stiffness;
            let allowed = mass * cap * cap / newton_metres;
            let [inner, outer] = sides.pieces();
            println!(
                "  {:<40} {:>7.0} / {:>7.0} ({:>3.0}%); inner {:.4}, outer {:.4}",
                crate::inspect::joint_name(&world, index),
                built,
                built.min(allowed),
                100.0 * built.min(allowed) / built,
                kg_square_metres(inner.inertia),
                kg_square_metres(outer.inertia),
            );
        }
    }

    /// Prints how much the fighters the AI moves shake standing with their
    /// aims held still, against the recorded person's (`cargo test
    /// --release --lib print_still_shake -- --ignored --nocapture`): two
    /// fighters built as `fighters` builds them (`RP_AIS`'s body, `RP_SET`),
    /// handed to training, and given on every action the action that holds
    /// each joint at its stance's turn, no key pressed, for `RP_SECONDS`
    /// (default 10); each joint group's wobble as `print_punch_reach_and_shake`
    /// measures it. What shakes then is the body's own, which no price on the
    /// AI's actions can take away. `RP_STILL=ai` gives the run's AI its own
    /// actions instead (`RP_AIS`), and `RP_STILL=ai-trunk` its own but for
    /// the trunk's (its two joints and its turn), held at the stance's:
    /// what the trunk does then is not its AI's aims; `ai-arms` and
    /// `ai-legs` move only the arms or only the legs as the AI chooses, the
    /// rest held, and `ai-legs-smooth` the legs with each action's aims
    /// halfway from the last's toward the AI's. With the trunk held, joints15's
    /// trunk shook 25.3 times the recorded person's in fights; moving only
    /// the arms 7.0, only the legs 24.7, the legs smoothed 18.5 (2026-12-07):
    /// stepping shakes the trunk, through the hips. `RP_STILL=legs-wave`
    /// steps the legs in place in a smooth wave with no AI (`legs_wave`).
    /// `RP_KEYS=1` presses keys as the random fights do (`RandomMoves`, one
    /// fight a seed of `RP_SEEDS`, default 1 to 8, 20 s each). Each also
    /// prints how much of the trunk's turn is tremor, what a moving average
    /// over five actions (a sixth of a second) leaves, against the
    /// recordings'. For the first seed's fight, `RP_SERIES=FILE` writes the
    /// left fighter step by step (`series_line`: its feet, its legs' and
    /// lower back's torques, and for its hips and lower back what their
    /// muscles were asked for beside what the joints did), and `RP_JOLTS=1`
    /// prints which of the solver's work jolted its pelvis, lower back and
    /// hips (`StageJolts`). `RP_SET=muscle_rise=SECONDS` gives the AI's
    /// fighters' muscles that build-up time (`Materials::muscle_rise`).
    /// Found with them (2026-12-07): the muscles carry the pelvis's jolts
    /// (their share 1.7 of them in joints15's fights, the joints' holds
    /// taking 1.3 back, the flesh and the feet next to nothing), and the
    /// hips' muscles' torques change 56 to 77 N m a step, mostly as the
    /// AI's hip aims jump (12 degrees a step at the lead hip), which the
    /// muscles pass on at once.
    #[test]
    #[ignore = "prints how far an AI's hands stand off their guards; run with --ignored --nocapture"]
    /// Prints how far an AI's fighter's hands stand from where their guards
    /// hold them (`World::guard_off`), in 8 random fights of 20 s pressed as
    /// the random fights press keys (`RandomMoves`; `RP_SEEDS`), each
    /// fighter up and each hand not punching read every step: the median,
    /// the 90th percentile, and how often past `GUARD_ROOM`, standing,
    /// stepping, and the other hand while punching (`cargo test --release
    /// --lib print_ai_guard -- --ignored --nocapture`, `RP_AIS=RUN\ais`).
    /// The user found the hands "all over the place" standing and walking
    /// (2026-12-08), where nothing paid for a guard.
    fn print_ai_guard() {
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or_else(
            |_| (1..=8).collect(),
            |text| {
                text.split(',')
                    .map(|seed| seed.trim().parse().expect("a seed"))
                    .collect()
            },
        );
        let found = crate::simulation::on_all_cores::all_in_order(seeds.len(), |index| {
            let mut world = fighters();
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(seeds[index]);
            let mut off: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for _ in 0..(20.0 / dt) as usize {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        input.moves[body] = Some((body, made));
                    }
                }
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                for body in 0..2 {
                    let Some(ai) = world.bodies[body].ai.as_ref() else {
                        continue;
                    };
                    if world.fighter_fallen(body) {
                        continue;
                    }
                    let punching = ai.punching.as_ref().map(|punch| punch.hand);
                    let doing = match ai.follow.clip {
                        Clip::Advance | Clip::Retreat => 1,
                        clip if clip.is_strike() => 2,
                        _ => 0,
                    };
                    for side in [Side::Lead, Side::Rear] {
                        if punching != Some(side) {
                            off[doing].push(world.guard_off(body, side));
                        }
                    }
                }
            }
            off
        });
        println!(
            "hands off their guards in {} random fights (cm; median / 90% / share past {:.0} cm):",
            seeds.len(),
            GUARD_ROOM * 100.0
        );
        for (doing, name) in ["standing", "stepping", "punching (the other hand)"]
            .iter()
            .enumerate()
        {
            let mut all: Vec<f64> = found
                .iter()
                .flat_map(|off| off[doing].iter().copied())
                .collect();
            if all.is_empty() {
                continue;
            }
            all.sort_by(f64::total_cmp);
            let past = all.iter().filter(|&&off| off > GUARD_ROOM).count();
            println!(
                "  {name:>26}: {:5.1} / {:5.1} / {:3.0}% ({} hand-steps)",
                all[all.len() / 2] * 100.0,
                all[all.len() * 9 / 10] * 100.0,
                100.0 * past as f64 / all.len() as f64,
                all.len()
            );
        }
    }

    #[test]
    #[ignore = "prints how much a fighter held still shakes; run with --ignored --nocapture"]
    fn print_still_shake() {
        let mode = std::env::var("RP_STILL").unwrap_or_default();
        let keys = std::env::var("RP_KEYS").is_ok();
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or_else(
            |_| if keys { (1..=8).collect() } else { vec![1] },
            |seeds| {
                seeds
                    .split(',')
                    .map(|seed| seed.trim().parse().expect("a seed"))
                    .collect()
            },
        );
        let seconds: f64 = std::env::var("RP_SECONDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(if keys { 20.0 } else { 10.0 });
        let mut wobble = [(0.0f64, 0u32); 4];
        let mut tremor = (0.0f64, 0u32);
        let mut down_steps = 0;
        let mut dt = 0.0;
        for &seed in &seeds {
            let (fight, fight_tremor, down) =
                still_fight(&mode, keys, seed, seconds, seed == seeds[0]);
            for (sum, mine) in wobble.iter_mut().zip(fight) {
                sum.0 += mine.0;
                sum.1 += mine.1;
            }
            tremor.0 += fight_tremor.0;
            tremor.1 += fight_tremor.1;
            down_steps += down;
            dt = Materials::default().fixed_dt;
        }
        let recorded = recorded_wobble();
        let recorded_tremor = recorded_trunk_tremor();
        println!(
            "{}, {}, {} fight{} of {seconds:.0} s; {:.1} fighter-seconds down",
            match mode.as_str() {
                "ai" => "the run's AI choosing its own actions",
                "ai-trunk" =>
                    "the run's AI choosing its own actions but the trunk's, held at the stance's",
                "ai-arms" => "the run's AI moving only the arms, the rest held at the stance's",
                "ai-legs" => "the run's AI moving only the legs, the rest held at the stance's",
                "legs-wave" => "the legs stepping in place in a smooth wave, no AI, the rest held at the stance's",
                "ai-legs-smooth" => {
                    "the run's AI moving only the legs, its leg aims smoothed, the rest held at the stance's"
                }
                _ => "aims held at the stance's on every action",
            },
            if keys {
                "keys pressed as in the random fights"
            } else {
                "no key pressed"
            },
            seeds.len(),
            if seeds.len() == 1 { "" } else { "s" },
            f64::from(down_steps) * dt
        );
        for (index, name) in WOBBLE_GROUPS.iter().enumerate() {
            println!(
                "wobble of the {name}: {:.2} deg, the recordings' {:.2} deg ({:.1} times)",
                wobble_degrees(wobble[index]),
                wobble_degrees(recorded[index]),
                wobble_degrees(wobble[index]) / wobble_degrees(recorded[index]).max(1e-9)
            );
        }
        println!(
            "the trunk's tremor, its turn off its moving average over five actions: {:.2} deg, the recordings' {:.2} deg ({:.1} times)",
            wobble_degrees(tremor),
            wobble_degrees(recorded_tremor),
            wobble_degrees(tremor) / wobble_degrees(recorded_tremor).max(1e-9)
        );
    }

    /// The trunk's two joints' turns off their moving average over five
    /// readings in a row, squared and counted (`print_still_shake`): the
    /// tremor in a turn read a thirtieth of a second apart.
    fn add_tremor(tremor: &mut (f64, u32), turns: &[[f64; ACTION_SIZE]]) {
        for window in turns.windows(5) {
            for place in (0..POSE_JOINTS).filter(|&place| wobble_group(place) == 1) {
                let average = window.iter().map(|turns| turns[place]).sum::<f64>() / 5.0;
                let off = window[2][place] - average;
                tremor.0 += off * off;
                tremor.1 += 1;
            }
        }
    }

    /// The recorded person's trunk tremor (`add_tremor`), every move the one
    /// AI learns, as its AIs read them.
    fn recorded_trunk_tremor() -> (f64, u32) {
        let mut tremor = (0.0f64, 0u32);
        for clip in [
            Clip::Stand,
            Clip::Advance,
            Clip::Retreat,
            Clip::Jab,
            Clip::Cross,
        ] {
            let turns: Vec<[f64; ACTION_SIZE]> = clip
                .readings(profile::Stance::Classic)
                .iter()
                .map(|reading| reading.turns)
                .collect();
            add_tremor(&mut tremor, &turns);
        }
        tremor
    }

    /// What each kind of the solver's work did to the left fighter's pelvis,
    /// lower back and hips over the steps of a fight (`print_still_shake`
    /// with `RP_JOLTS=1`; `World::trace` on its pelvis, its two thighs and
    /// its lumbar bone): each step's jolt of each, how much its turn over
    /// the step changed from the step before's (the second difference of its
    /// angle a step apart), split by which work turned it, the phases of
    /// one constraint (its warm start and its passes) taken together. A
    /// work's share of a jolt is how much of the jolt's spread it carries;
    /// the shares add up to about one, and a negative share takes the jolt
    /// back.
    #[derive(Default)]
    struct StageJolts {
        /// Each work: its name, its turn over the last step of the pelvis,
        /// the lower back, the lead hip and the rear hip, and its share of
        /// each one's jolt so far, added up (`add`).
        works: Vec<(String, [f64; 4], [f64; 4])>,
        /// Each one's jolt, squared and added up; the steps counted.
        jolts: [f64; 4],
        steps: u32,
        /// Whether the step before was counted, so that this step's turns
        /// can be set against its.
        counted: bool,
    }

    impl StageJolts {
        /// The bones traced for fighter `body`: its pelvis, the second bones
        /// of its lead hip, its rear hip and its lower back, in that order.
        fn bones(world: &World, body: usize) -> Vec<Traced> {
            use crate::profile::Hinge;
            let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
            let beyond = |hinge| world.bone_joints[rig.hinge(hinge)].b;
            vec![
                Traced::Bone(rig.pelvis),
                Traced::Bone(beyond(Hinge::Hip(Side::Lead))),
                Traced::Bone(beyond(Hinge::Hip(Side::Rear))),
                Traced::Bone(beyond(Hinge::Back)),
            ]
        }

        /// Adds the last step's traced phases; `standing` is false for a
        /// step the fighter was down in, which is not counted, nor is the
        /// step after it set against it.
        fn add(&mut self, world: &World, standing: bool) {
            // Each work's turn over the step of the pelvis, the lower back,
            // the lead hip and the rear hip.
            let mut turns: Vec<(String, [f64; 4])> = Vec::new();
            for stage in world.traced_stages() {
                // The step's prediction is taken back, untraced, as the
                // solver splits the step into substeps
                // (`inspect::followed_joint`).
                if stage.phase == "predict" {
                    continue;
                }
                let name = stage.phase.trim_start_matches("warm start: ").to_string();
                let index = match turns.iter().position(|(work, _)| *work == name) {
                    Some(index) => index,
                    None => {
                        turns.push((name, [0.0; 4]));
                        turns.len() - 1
                    }
                };
                let sums = &mut turns[index].1;
                // The pelvis turns itself and, the other way, each joint it is
                // the first bone of; the others turn their own joint.
                match stage.target {
                    0 => {
                        sums[0] += stage.turned;
                        sums[1] -= stage.turned;
                        sums[2] -= stage.turned;
                        sums[3] -= stage.turned;
                    }
                    1 => sums[2] += stage.turned,
                    2 => sums[3] += stage.turned,
                    _ => sums[1] += stage.turned,
                }
            }
            for (name, _) in &turns {
                if !self.works.iter().any(|(work, _, _)| work == name) {
                    self.works.push((name.clone(), [0.0; 4], [0.0; 4]));
                }
            }
            let now = |name: &str| {
                turns
                    .iter()
                    .find(|(work, _)| work == name)
                    .map_or([0.0; 4], |(_, sums)| *sums)
            };
            if standing && self.counted {
                let mut jolt = [0.0; 4];
                for (name, before, _) in &self.works {
                    let after = now(name);
                    for q in 0..4 {
                        jolt[q] += after[q] - before[q];
                    }
                }
                for q in 0..4 {
                    self.jolts[q] += jolt[q] * jolt[q];
                }
                for work in &mut self.works {
                    let after = now(&work.0);
                    for q in 0..4 {
                        work.2[q] += (after[q] - work.1[q]) * jolt[q];
                    }
                }
                self.steps += 1;
            }
            for work in &mut self.works {
                work.1 = now(&work.0);
            }
            self.counted = standing;
        }

        /// Prints what `add` gathered: each one's jolt, then each work's
        /// share of each.
        fn print(&self) {
            let steps = f64::from(self.steps.max(1));
            let degrees = |sum: f64| (sum / steps).sqrt().to_degrees();
            println!(
                "jolts, deg a step (root mean square over {} steps): pelvis {:.3}, lower back {:.3}, lead hip {:.3}, rear hip {:.3}",
                self.steps,
                degrees(self.jolts[0]),
                degrees(self.jolts[1]),
                degrees(self.jolts[2]),
                degrees(self.jolts[3])
            );
            println!(
                "work: share of the jolt of the pelvis, the lower back, the lead hip, the rear hip"
            );
            let share = |work: &(String, [f64; 4], [f64; 4]), q: usize| {
                work.2[q] / self.jolts[q].max(1e-30)
            };
            let mut works: Vec<_> = self.works.iter().collect();
            works.sort_by(|a, b| {
                let size = |work: &(String, [f64; 4], [f64; 4])| {
                    (0..4).map(|q| share(work, q).abs()).fold(0.0, f64::max)
                };
                size(b).total_cmp(&size(a))
            });
            let mut total = [0.0; 4];
            for work in &works {
                for (q, sum) in total.iter_mut().enumerate() {
                    *sum += share(work, q);
                }
            }
            for work in works.iter().take(14) {
                println!(
                    "  {:<22} {:+.2} {:+.2} {:+.2} {:+.2}",
                    work.0,
                    share(work, 0),
                    share(work, 1),
                    share(work, 2),
                    share(work, 3)
                );
            }
            println!(
                "  {:<22} {:+.2} {:+.2} {:+.2} {:+.2}",
                "(all together)", total[0], total[1], total[2], total[3]
            );
        }
    }

    /// Milliseconds since the first call: the clock `RP_TIMES` times each
    /// phase of a step by (`World::time_phases`).
    fn now_ms() -> f64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1000.0
    }

    /// Prints where a fight's steps' time went (`print_still_shake` with
    /// `RP_TIMES=1`): the time a step on average, then each phase's time a
    /// step and share of it, slowest first, the phases of one constraint
    /// (its warm start and its passes) taken together.
    fn print_phase_times(times: &PhaseTimes) {
        let steps = times.steps.max(1) as f64;
        let mut works: Vec<(String, f64)> = Vec::new();
        for phase in &times.phases {
            let name = phase.name.trim_start_matches("warm start: ").to_string();
            match works.iter_mut().find(|(work, _)| *work == name) {
                Some((_, ms)) => *ms += phase.total_ms,
                None => works.push((name, phase.total_ms)),
            }
        }
        works.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!(
            "{} steps timed on one thread, {:.3} ms a step on average; by work, ms a step and share:",
            times.steps,
            times.total_ms / steps
        );
        for (name, ms) in works.iter().take(16) {
            println!(
                "  {:<24} {:>7.3} {:>5.1}%",
                name,
                ms / steps,
                100.0 * ms / times.total_ms.max(f64::EPSILON)
            );
        }
    }

    /// One fight of `print_still_shake`: its wobble, its trunk's tremor, and
    /// the fighter-steps down; with `record` and `RP_SERIES=FILE`, the left
    /// fighter step by step into FILE (`series_line`), and with `record` and
    /// `RP_JOLTS=1`, what each phase of the solver did to its hips and lower
    /// back over the steps (`StageJolts`).
    fn still_fight(
        mode: &str,
        keys: bool,
        seed: u64,
        seconds: f64,
        record: bool,
    ) -> ([(f64, u32); 4], (f64, u32), u32) {
        let mut series = std::env::var("RP_SERIES")
            .ok()
            .filter(|_| record)
            .map(|path| vec![path, SERIES_HEADER.to_string()]);
        let own = mode.starts_with("ai");
        let mut world = fighters();
        // A second in their stances, moved by the run's AI, as the check-up's
        // punches begin (`diagnosis::throw`).
        for _ in 0..60 {
            step_world(&mut world, &[]);
        }
        let policy = world.bodies[0]
            .ai
            .as_ref()
            .and_then(|ai| ai.ais.free.as_ref());
        let last_action =
            own && policy.is_some_and(|policy| diagnosis::sees_last_action(&world, policy));
        world.hand_the_ais_to_training(None, true, None, last_action);
        world.practise_ais();
        let mut stages = (record && std::env::var("RP_JOLTS").is_ok()).then(StageJolts::default);
        if stages.is_some() {
            let traced = StageJolts::bones(&world, 0);
            world.trace(&traced);
        }
        // With `RP_TIMES=1`, each phase of the first fight's steps timed.
        let timed = record && std::env::var("RP_TIMES").is_ok();
        if timed {
            world.time_phases(Some(now_ms));
        }
        let still: Vec<Vec<f32>> = (0..2)
            .map(|body| {
                let mut action = one_ai::free_action(&world, body, &[0.0; ACTION_SIZE]);
                action.resize(one_ai::free_action_size(&world, body), 0.0);
                action
            })
            .collect();
        let dt = world.materials.fixed_dt;
        let mut wobble = [(0.0f64, 0u32); 4];
        let mut tremor = (0.0f64, 0u32);
        let mut turns: [Vec<[f64; ACTION_SIZE]>; 2] = [Vec::new(), Vec::new()];
        let mut down_steps = 0;
        let mut moves = RandomMoves::new(seed);
        // The places in the action held at the stance's: the trunk's (its
        // two joints and its turn) with `ai-trunk`, and all but the arms'
        // or the legs' with `ai-arms` or `ai-legs`.
        let moving = |group: usize| match mode {
            "ai-trunk" => group != 1,
            "ai-arms" => group == 0,
            "ai-legs" | "ai-legs-smooth" => group == 3,
            _ => true,
        };
        // With `ai-legs-smooth`, each action's leg aims halfway from the last
        // action's toward what the AI chose: its legs' commands smoothed.
        let mut last_legs: [Option<Vec<f32>>; 2] = [None, None];
        let held: Vec<usize> = (0..POSE_JOINTS)
            .filter(|&place| !moving(wobble_group(place)))
            .chain((ACTION_SIZE..ACTION_SIZE + one_ai::TRUNK_AIMS).filter(|_| !moving(1)))
            .collect();
        let steps = (seconds / dt) as usize;
        // Steps since the moves began, for `legs-wave`.
        let mut waved = 0.0;
        for _ in 0..steps {
            for body in 0..2 {
                // At each action's start, as training asks for it: the
                // turns then, for the wobble.
                let Some(seen) = world.ai_due(body).map(<[f32]>::to_vec) else {
                    continue;
                };
                turns[body].push(super::super::follow::read_fighter(&world, body).turns);
                let n = turns[body].len();
                if n >= 3 {
                    let row = &turns[body];
                    add_wobble(&mut wobble, &row[n - 3], &row[n - 2], &row[n - 1]);
                }
                let mut action = match (own, policy) {
                    (true, Some(policy)) => policy.act(&seen[..policy.inputs().min(seen.len())]),
                    _ if mode == "legs-wave" => {
                        legs_wave(&world, body, waved * world.materials.fixed_dt)
                    }
                    _ => still[body].clone(),
                };
                if mode == "ai-legs-smooth" {
                    if let Some(before) = &last_legs[body] {
                        for place in (0..POSE_JOINTS).filter(|&place| wobble_group(place) == 3) {
                            action[place] = 0.5 * before[place] + 0.5 * action[place];
                        }
                    }
                    last_legs[body] = Some(action.clone());
                }
                if own {
                    for &place in &held {
                        if let (Some(slot), Some(&held)) =
                            (action.get_mut(place), still[body].get(place))
                        {
                            *slot = held;
                        }
                    }
                }
                world.act_for_ai(body, &action);
            }
            let pressed: Vec<(usize, Move)> = if keys {
                moves
                    .next_step()
                    .into_iter()
                    .enumerate()
                    .filter_map(|(body, made)| made.map(|made| (body, made)))
                    .collect()
            } else {
                Vec::new()
            };
            step_world(&mut world, &pressed);
            world.practise_ais();
            waved += 1.0;
            if let Some(lines) = series.as_mut() {
                lines.push(series_line(&world, 0));
            }
            if let Some(stages) = stages.as_mut() {
                stages.add(&world, !world.fighter_fallen(0));
            }
            for body in 0..2 {
                let _ = world.take_judged(body);
                // Down, it is the hand-written moves', and its turns count
                // afresh once it is up.
                if world.fighter_fallen(body) {
                    down_steps += 1;
                    add_tremor(&mut tremor, &turns[body]);
                    turns[body].clear();
                }
            }
        }
        for row in &turns {
            add_tremor(&mut tremor, row);
        }
        if let Some(lines) = series {
            std::fs::write(&lines[0], lines[1..].join("\n") + "\n")
                .expect("RP_SERIES names a file to write");
        }
        if let Some(stages) = &stages {
            stages.print();
        }
        if timed {
            print_phase_times(world.phase_times());
        }
        (wobble, tremor, down_steps)
    }

    /// The action that steps fighter `body`'s legs in place in a smooth
    /// wave `seconds` into it, its other joints held at the stance's
    /// (`print_still_shake`'s `legs-wave`): each hip, knee and ankle turned
    /// from its stance's by a sine at 1.5 a second (`RP_WAVE_HZ` another),
    /// the legs half a wave apart, as far as a slow step in place turns them
    /// (hip 0.25 rad, knee 0.35, ankle 0.15; `RP_WAVE_SCALE` times as far
    /// with it), the knee bending as the hip
    /// comes forward. No AI: what shakes the trunk then is the body and its
    /// muscles.
    fn legs_wave(world: &World, body: usize, seconds: f64) -> Vec<f32> {
        use crate::profile::Hinge;
        let hertz: f64 = std::env::var("RP_WAVE_HZ")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1.5);
        let scale: f64 = std::env::var("RP_WAVE_SCALE")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1.0);
        let smooth = std::env::var("RP_WAVE_SMOOTH").is_ok();
        let mut turns = [0.0; ACTION_SIZE];
        for (side, phase) in [(Side::Lead, 0.0), (Side::Rear, std::f64::consts::PI)] {
            let angle = 2.0 * std::f64::consts::PI * hertz * seconds + phase;
            // With `RP_WAVE_SMOOTH=1`, a raised cosine, which turns and
            // stops turning without a corner, where the half sine's lower
            // half cut off starts each lift with a jump in its speed.
            let up = if smooth {
                scale * 0.5 * (1.0 - libm::cos(angle))
            } else {
                scale * libm::sin(angle).max(0.0)
            };
            for (hinge, turn) in [
                (Hinge::Hip(side), 0.25 * up),
                (Hinge::Knee(side), -0.35 * up),
                (Hinge::Ankle(side), 0.15 * up),
            ] {
                if let Some(place) = Hinge::ALL.iter().position(|&joint| joint == hinge) {
                    turns[place] = turn;
                }
            }
        }
        let mut action = one_ai::free_action(world, body, &turns);
        action.resize(one_ai::free_action_size(world, body), 0.0);
        action
    }

    /// The columns of `series_line`.
    const SERIES_HEADER: &str = "move,down,back,mid,pelvis,lead_lifted,lead_slip,lead_push,rear_lifted,rear_slip,rear_push,lead_hip,rear_hip,lead_knee,rear_knee,lead_ankle,rear_ankle,back_torque,\
lead_hip_aim,lead_hip_turn,lead_hip_speed,lead_hip_wanted,lead_hip_on_f,lead_hip_on_b,lead_hip_stop,\
rear_hip_aim,rear_hip_turn,rear_hip_speed,rear_hip_wanted,rear_hip_on_f,rear_hip_on_b,rear_hip_stop,\
back_aim,back_turn,back_speed,back_wanted,back_on_f,back_on_b,back_stop,\
lead_foot_x,lead_foot_y,rear_foot_x,rear_foot_y,\
lead_knee_aim,lead_knee_turn,rear_knee_aim,rear_knee_turn,lead_ankle_aim,lead_ankle_turn,rear_ankle_aim,rear_ankle_turn,\
landed,struck";

    /// Side-view fighter `body` as a step left it, for `RP_SERIES`: its
    /// move, whether it is down, its trunk's two joints' turns and its
    /// pelvis's angle in degrees; each foot (lead, then rear) by how many of
    /// its ends are up off the floor, how many are pushed across to their
    /// grip (slipping), and the floor's hold's push on it, in newtons; its
    /// legs' and lower back's muscles' torques, in newton metres; and, for
    /// each hip (lead, then rear) and the lower back, where its muscles aim
    /// it and where it is from its rest angle, in degrees, how fast it
    /// turns, in degrees a second, the torque its muscles last wanted
    /// before what they had switched on held it back, in newton metres, how
    /// far each way's muscles are switched on (`JointDrive::activation`),
    /// and its range's stop's torque, in newton metres: what the muscles
    /// were asked for, set beside what the body did; then each foot's place
    /// and height, in centimetres, and each knee's and ankle's aim and turn,
    /// in degrees; and how fast a punch it threw, and one thrown at it,
    /// landed during the step, in metres a second (0 for none).
    fn series_line(world: &World, body: usize) -> String {
        use crate::profile::Hinge;
        let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
        let ai = world.bodies[body].ai.as_ref().expect("an AI fighter");
        let turns = super::super::follow::read_fighter(world, body).turns;
        let pelvis = world.bones[rig.pelvis];
        let pelvis_angle = libm::atan2(pelvis.b.y - pelvis.a.y, pelvis.b.x - pelvis.a.x);
        let substep = world.materials.fixed_dt / world.materials.substeps.max(1) as f64;
        let newtons = 1.0 / substep / world.newtons();
        let mut out = vec![
            format!("{}", ai.follow.clip.index()),
            format!("{}", u8::from(world.fighter_fallen(body))),
            format!("{:.4}", turns[0].to_degrees()),
            format!("{:.4}", turns[1].to_degrees()),
            format!("{:.4}", pelvis_angle.to_degrees()),
        ];
        for side in [Side::Lead, Side::Rear] {
            let foot = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[side.index()]);
            let (lifted, slipping, push) = foot.map_or((2, 0, 0.0), |hold| {
                let lifted = hold.lifted.iter().filter(|&&up| up).count();
                // Pushed across as hard as the floor grips it: sliding. The
                // hold's impulse is the floor's push up as well as across,
                // and its grip is how hard it may push across.
                let slipping = (0..2)
                    .filter(|&end| {
                        hold.grip[end] > 0.0 && hold.impulse[end].x.abs() >= 0.99 * hold.grip[end]
                    })
                    .count();
                let push: f64 = (0..2)
                    .map(|end| hypot(hold.impulse[end].x, hold.impulse[end].y))
                    .sum();
                (lifted, slipping, push * newtons)
            });
            out.push(format!("{lifted}"));
            out.push(format!("{slipping}"));
            out.push(format!("{push:.1}"));
        }
        for hinge in [
            Hinge::Hip(Side::Lead),
            Hinge::Hip(Side::Rear),
            Hinge::Knee(Side::Lead),
            Hinge::Knee(Side::Rear),
            Hinge::Ankle(Side::Lead),
            Hinge::Ankle(Side::Rear),
            Hinge::Back,
        ] {
            out.push(format!("{:.1}", world.joint_torque(rig.hinge(hinge))));
        }
        let newton_metres = 1.0 / substep / world.newton_metres();
        let direction = |bone: usize| {
            let bone = world.bones[bone];
            libm::atan2(bone.b.y - bone.a.y, bone.b.x - bone.a.x)
        };
        for hinge in [Hinge::Hip(Side::Lead), Hinge::Hip(Side::Rear), Hinge::Back] {
            let joint = world.bone_joints[rig.hinge(hinge)];
            let turn = super::super::soft::JointTurn::of(&joint, &world.bones);
            out.push(format!(
                "{:.3}",
                (joint.drive.aim + joint.drive.swing).to_degrees()
            ));
            // Where the bones are now: `JointTurn` reads them where the
            // substep began, which after a step is a whole step back.
            out.push(format!(
                "{:.3}",
                wrap_angle(direction(joint.b) - direction(joint.a) - joint.rest_angle).to_degrees()
            ));
            // After a step, `previous` is a whole step behind, at the
            // velocity the last substep ended with (`join_substeps`).
            out.push(format!(
                "{:.2}",
                turn.speed(&world.bones, world.materials.fixed_dt)
                    .to_degrees()
            ));
            out.push(format!("{:.1}", joint.drive.wanted * newton_metres));
            out.push(format!("{:.3}", joint.drive.activation[0]));
            out.push(format!("{:.3}", joint.drive.activation[1]));
            out.push(format!("{:.1}", joint.angular_impulse * newton_metres));
        }
        // Each foot where it stands, in centimetres, as the check-up's steps
        // read it (`diagnosis::step_feet`), then each knee's and ankle's aim
        // and turn from its rest angle, in degrees.
        let centimetres = super::super::training::METRES * 100.0;
        for (x, y) in super::super::follow::read_fighter(world, body).feet {
            out.push(format!("{:.2}", x * centimetres));
            out.push(format!("{:.2}", y * centimetres));
        }
        for hinge in [
            Hinge::Knee(Side::Lead),
            Hinge::Knee(Side::Rear),
            Hinge::Ankle(Side::Lead),
            Hinge::Ankle(Side::Rear),
        ] {
            let joint = world.bone_joints[rig.hinge(hinge)];
            out.push(format!(
                "{:.3}",
                (joint.drive.aim + joint.drive.swing).to_degrees()
            ));
            out.push(format!(
                "{:.3}",
                wrap_angle(direction(joint.b) - direction(joint.a) - joint.rest_angle).to_degrees()
            ));
        }
        // How fast a punch it threw landed during the step, and one thrown
        // at it, in metres a second (0 for none), so that the shake can be
        // split by the moments around blows.
        let landed = |by_it: bool| {
            world
                .landed_punches()
                .iter()
                .filter(|punch| {
                    if by_it {
                        punch.by == body
                    } else {
                        punch.on == body
                    }
                })
                .map(|punch| punch.speed)
                .fold(0.0, f64::max)
        };
        out.push(format!("{:.2}", landed(true)));
        out.push(format!("{:.2}", landed(false)));
        out.join(",")
    }

    /// Writes one step in or out by the left fighter the run's AI moves
    /// (`RP_AIS`; `RP_STEP=out` for a step out, in if not), as the check-up's
    /// step test takes it (`diagnosis::step_feet`): 1.5 s standing, its key,
    /// and 1.5 s more, step by step into `RP_SERIES=FILE` (`series_line`,
    /// each foot's place and height among it), and prints each foot's lifts
    /// off the floor, how far it went and how far it moved (`cargo test
    /// --release --lib print_step_series -- --ignored --nocapture`).
    #[test]
    #[ignore = "writes one step step by step; run with --ignored --nocapture"]
    fn print_step_series() {
        let made = if std::env::var("RP_STEP").as_deref() == Ok("out") {
            Move::StepOut
        } else {
            Move::StepIn
        };
        let path = std::env::var("RP_SERIES").expect("RP_SERIES names a file to write");
        let mut world = fighters();
        for _ in 0..90 {
            step_world(&mut world, &[]);
        }
        let mut lines = vec![SERIES_HEADER.to_string(), series_line(&world, 0)];
        let mut feet = vec![super::super::follow::read_fighter(&world, 0).feet];
        for n in 0..90 {
            let moves = if n == 0 { vec![(0, made)] } else { Vec::new() };
            step_world(&mut world, &moves);
            lines.push(series_line(&world, 0));
            feet.push(super::super::follow::read_fighter(&world, 0).feet);
        }
        std::fs::write(&path, lines.join("\n") + "\n").expect("RP_SERIES names a file to write");
        let centimetres = super::super::training::METRES * 100.0;
        for (side, name) in [(0, "lead"), (1, "rear")] {
            let heights: Vec<f64> = feet.iter().map(|at| at[side].1 * centimetres).collect();
            let lowest = heights.iter().copied().fold(f64::INFINITY, f64::min);
            let off = |height: f64| height > lowest + 1.0;
            let lifts = heights
                .windows(2)
                .filter(|pair| !off(pair[0]) && off(pair[1]))
                .count();
            let way: f64 = feet
                .windows(2)
                .map(|pair| (pair[1][side].0 - pair[0][side].0).abs() * centimetres)
                .sum();
            let moved = (feet[feet.len() - 1][side].0 - feet[0][side].0).abs() * centimetres;
            let lift = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max) - lowest;
            println!(
                "{:?}: the {name} foot left the floor {lifts} times, lifted {lift:.0} cm, and went {way:.0} cm in all for {moved:.0} cm moved",
                made
            );
        }
        println!("wrote {path}");
    }

    /// Prints how far the punches reach and how much the fighters shake,
    /// for the recordings and for the fighters the AI moves in the random
    /// fights `RP_SEEDS` names (1 to 24 if not; `RP_AIS` for a run's AIs):
    /// each punch's furthest reach (`reach_of`), and each joint group's
    /// wobble, the root mean square of its turn's second difference from
    /// one thirtieth of a second to the next, in degrees, against the
    /// recordings' (`cargo test --release --lib print_punch_reach_and_shake
    /// -- --ignored --nocapture`). For an AI that follows a move list
    /// (`Materials::ai_targets`), also what the list asked beside what the
    /// AI did: each punch's furthest reach, the list's fist's speed as each
    /// punch landed, and how steady the list's chest lean and hips were
    /// against the AI's: whether its punches fall short, land soft or shake
    /// because the list asked it to. With `RP_NO_KEYS` no key is pressed,
    /// `RP_SPACING` stands the fighters that many body heights apart (far
    /// apart, nothing of the other's touches them), and `RP_SECONDS` makes
    /// each fight that long (20 if not): how much each shakes on its own.
    /// `RP_KEYS_BODY=N` presses keys for fighter N alone (0 the left) and
    /// `RP_WOBBLE_BODY=N` reads fighter N's shake alone: a fighter that only
    /// attacks, or one that only stands and takes the other's punches.
    #[test]
    #[ignore = "prints punch reach and shaking; run with --ignored --nocapture"]
    fn print_punch_reach_and_shake() {
        // The recordings: each punch's reach.
        let stance = profile::stance();
        for clip in [Clip::Jab, Clip::Cross] {
            let recording = clip.recording();
            let frames: Vec<Joints> = (0..)
                .map(|frame| f64::from(frame) / 30.0)
                .take_while(|&seconds| seconds <= recording.duration())
                .map(|seconds| Joints::of(&recording.pose_at(seconds, &stance)))
                .collect();
            let side = punching_side(clip).index();
            let reach = |joints: &Joints| {
                reach_of(
                    joints.shoulder[side],
                    joints.elbow[side],
                    joints.wrist[side],
                    joints.knuckles[side],
                )
            };
            let most = frames.iter().map(reach).fold(0.0, f64::max);
            // The fist's fastest, laid over the fighter, at sixty moments a
            // second, in metres a second.
            let fine: Vec<Joints> = (0..)
                .map(|frame| f64::from(frame) / 60.0)
                .take_while(|&seconds| seconds <= recording.duration())
                .map(|seconds| Joints::of(&recording.pose_at(seconds, &stance)))
                .collect();
            let fastest = fine
                .windows(2)
                .map(|pair| {
                    let (a, b) = (pair[0].knuckles[side], pair[1].knuckles[side]);
                    libm::hypot(b.0 - a.0, b.1 - a.1) * 60.0 * METRES
                })
                .fold(0.0, f64::max);
            println!(
                "recorded {}: reach in the guard {:.2}, at its furthest {:.2}; fist at {:.1} m/s at the fastest",
                clip.name(),
                reach(&frames[0]),
                most,
                fastest
            );
        }
        let recorded_wobble = recorded_wobble();
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=24).collect(), |seeds| {
            seeds
                .split(',')
                .map(|seed| seed.trim().parse().expect("a seed"))
                .collect()
        });
        // Each punch's furthest reach, and the wobble's sums, all of it and
        // by what the fighter was doing (`WOBBLE_DOING`), from all cores.
        let found = std::sync::Mutex::new((
            Vec::<(Clip, f64)>::new(),
            [(0.0f64, 0u32); 4],
            [[(0.0f64, 0u32); 4]; 4],
            [(0.0f64, 0u32); 4],
            (0.0f64, 0u32),
        ));
        // For an AI that follows a move list (`Materials::ai_targets`), what
        // the list itself asked beside what the AI did: each punch's
        // furthest reach (the punch, the AI's, the list's); each punch it
        // landed (its speed, the list's fist's speed then, and the list's
        // fastest in that punch until then); and the steadiness sums, by
        // what the fighter was doing (`WOBBLE_DOING`), of the list's chest
        // lean, the AI's, the list's hips, the AI's, and the middle of the
        // AI's feet, where the list is made to stand (`Mover::anchor_ghost`).
        #[derive(Default)]
        struct ListAsked {
            reaches: Vec<(Clip, f64, f64)>,
            landings: Vec<(f64, f64, f64)>,
            steady: [[(f64, u32); 5]; 4],
        }
        let list_found = std::sync::Mutex::new(ListAsked::default());
        let no_keys = std::env::var("RP_NO_KEYS").is_ok();
        let keys_body: Option<usize> = std::env::var("RP_KEYS_BODY")
            .ok()
            .and_then(|v| v.parse().ok());
        let wobble_body: Option<usize> = std::env::var("RP_WOBBLE_BODY")
            .ok()
            .and_then(|v| v.parse().ok());
        let spacing: Option<f64> = std::env::var("RP_SPACING")
            .ok()
            .and_then(|v| v.parse().ok());
        let fight_seconds: f64 = std::env::var("RP_SECONDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20.0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&seed) = seeds.get(index) else {
                        break;
                    };
                    let mut world = spacing.map_or_else(fighters, fighters_at);
                    let dt = world.materials.fixed_dt;
                    let mut moves = RandomMoves::new(seed);
                    let mut reaches = Vec::new();
                    let mut listed = ListAsked::default();
                    // Per fighter: the list's furthest reach in the punch
                    // under way and its fastest fist there; where its fists
                    // were a step ago; and its chest lean and hips beside
                    // the AI's at each action's start.
                    let mut list_punch: [Option<f64>; 2] = [None, None];
                    let mut list_fastest = [0.0f64; 2];
                    let mut list_fists_before: [Option<[Place; 2]>; 2] = [None, None];
                    type Steady = (f64, f64, Place, Place, f64);
                    let mut steady_rows: [Vec<Steady>; 2] = [Vec::new(), Vec::new()];
                    let mut wobble = [(0.0f64, 0u32); 4];
                    let mut doing = [[(0.0f64, 0u32); 4]; 4];
                    // The wobble of what the AI's actions asked of each
                    // joint (`one_ai::free_turns`), beside what the joints did.
                    let mut asked = [(0.0f64, 0u32); 4];
                    let mut aims: [Vec<[f64; ACTION_SIZE]>; 2] = [Vec::new(), Vec::new()];
                    // How far the muscles switched on and off, step by step,
                    // and the actions it was summed over
                    // (`World::muscle_force_rate`).
                    let mut switched_on: [Vec<[f64; 2]>; 2] = [Vec::new(), Vec::new()];
                    let mut switching = (0.0f64, 0u32);
                    // Per fighter: the punch under way and its furthest
                    // reach; the last two turns read at an action's start;
                    // how long since a punch landed by it or on it.
                    let mut punch: [Option<(Clip, f64)>; 2] = [None, None];
                    let mut age_before = [0.0f64; 2];
                    let mut turns: [Vec<[f64; ACTION_SIZE]>; 2] = [Vec::new(), Vec::new()];
                    let mut since_blow = [f64::INFINITY; 2];
                    for _ in 0..(fight_seconds / dt) as usize {
                        let mut input = InputState::default();
                        let pressed = moves.next_step();
                        for (body, made) in pressed.into_iter().enumerate() {
                            if let Some(made) = made
                                .filter(|_| !no_keys && keys_body.is_none_or(|only| only == body))
                            {
                                input.moves[body] = Some((body, made));
                            }
                        }
                        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                        for (body, since) in since_blow.iter_mut().enumerate() {
                            let blow = world
                                .landed_punches()
                                .iter()
                                .any(|punch| punch.by == body || punch.on == body);
                            *since = if blow { 0.0 } else { *since + dt };
                        }
                        for body in 0..2 {
                            let Some(ai) = world.bodies[body].ai.as_ref() else {
                                continue;
                            };
                            let down = world.fighter_fallen(body);
                            let clip = ai.follow.clip;
                            if !down {
                                switching.0 += world.muscle_force_rate(
                                    body,
                                    &mut switched_on[body],
                                    ai.punching.as_ref().map(|punch| punch.hand),
                                );
                            }
                            let rig = world.bodies[body].fighter.clone().expect("a fighter");
                            let frame = world.fighter_frame(body).expect("a frame");
                            // The list's pose now, and its fists' speeds since
                            // the last step, in metres a second.
                            let list_joints =
                                ai.ghost.as_ref().map(|ghost| Joints::of(&ghost.pose()));
                            let list_speeds = list_joints.as_ref().and_then(|joints| {
                                let before = list_fists_before[body].replace(joints.knuckles)?;
                                Some([0, 1].map(|k| {
                                    libm::hypot(
                                        joints.knuckles[k].0 - before[k].0,
                                        joints.knuckles[k].1 - before[k].1,
                                    ) / dt
                                        * METRES
                                }))
                            });
                            // A punch's reach, each step it is under way.
                            if clip.is_strike() && !down {
                                let side = punching_side(clip).index();
                                let upper = world.bones[rig.upper_arms[side]];
                                let fore = world.bones[rig.forearms[side]];
                                let hand = world.bones[rig.hands[side]];
                                let reach = reach_of(
                                    frame.own(upper.a),
                                    frame.own(upper.b),
                                    frame.own(fore.b),
                                    frame.own(hand.b),
                                );
                                let list_reach = list_joints.as_ref().map(|joints| {
                                    reach_of(
                                        joints.shoulder[side],
                                        joints.elbow[side],
                                        joints.wrist[side],
                                        joints.knuckles[side],
                                    )
                                });
                                // A new punch: a punch where there was none
                                // or another, or its clock gone back.
                                let fresh = punch[body].is_none_or(|(was, _)| was != clip)
                                    || ai.move_age < age_before[body];
                                if fresh {
                                    if let Some(done) = punch[body].take() {
                                        if let Some(asked) = list_punch[body].take() {
                                            listed.reaches.push((done.0, done.1, asked));
                                        }
                                        reaches.push(done);
                                    }
                                    punch[body] = Some((clip, reach));
                                    list_punch[body] = list_reach;
                                    list_fastest[body] = 0.0;
                                } else if let Some((_, most)) = punch[body].as_mut() {
                                    *most = most.max(reach);
                                    if let (Some(asked), Some(now)) =
                                        (list_punch[body].as_mut(), list_reach)
                                    {
                                        *asked = asked.max(now);
                                    }
                                }
                                if let Some(speeds) = list_speeds {
                                    list_fastest[body] = list_fastest[body].max(speeds[side]);
                                }
                            } else if let Some(done) = punch[body].take() {
                                if let Some(asked) = list_punch[body].take() {
                                    listed.reaches.push((done.0, done.1, asked));
                                }
                                reaches.push(done);
                            }
                            // The punches it landed this step, with the list's
                            // fist's speed then.
                            if let Some(speeds) = list_speeds {
                                for landed in world
                                    .landed_punches()
                                    .iter()
                                    .filter(|landed| landed.by == body)
                                {
                                    let side = match landed.kind {
                                        super::super::sight::PunchKind::Jab => 0,
                                        super::super::sight::PunchKind::Cross => 1,
                                    };
                                    listed.landings.push((
                                        landed.speed,
                                        speeds[side],
                                        list_fastest[body].max(speeds[side]),
                                    ));
                                }
                            }
                            age_before[body] = ai.move_age;
                            // The wobble, from the turns at each action's start.
                            let starting = ai.action.is_some_and(|action| action.steps == 1)
                                && wobble_body.is_none_or(|only| only == body);
                            if starting && !down && ai.settling == 0 {
                                switching.1 += 1;
                                turns[body]
                                    .push(super::super::follow::read_fighter(&world, body).turns);
                                aims[body].push(one_ai::free_turns(&world, body, &ai.last_action));
                                if aims[body].len() >= 3 {
                                    let n = aims[body].len();
                                    let row = &aims[body];
                                    add_wobble(&mut asked, &row[n - 3], &row[n - 2], &row[n - 1]);
                                }
                                if turns[body].len() >= 3 {
                                    let n = turns[body].len();
                                    let row = &turns[body];
                                    add_wobble(&mut wobble, &row[n - 3], &row[n - 2], &row[n - 1]);
                                    let what = if since_blow[body] <= BLOW_HOLD {
                                        0
                                    } else {
                                        match clip {
                                            Clip::Stand | Clip::Bounce => 1,
                                            Clip::Advance | Clip::Retreat => 2,
                                            Clip::Jab | Clip::Cross => 3,
                                        }
                                    };
                                    add_wobble(
                                        &mut doing[what],
                                        &row[n - 3],
                                        &row[n - 2],
                                        &row[n - 1],
                                    );
                                }
                                // The list's chest lean and hips beside the
                                // AI's, whose second differences are read as
                                // the joints' turns are.
                                if let Some(ghost) = ai.ghost.as_ref() {
                                    let wanted = one_ai::targets_of(ghost);
                                    let reading = super::super::follow::read_fighter(&world, body);
                                    let feet = world.fighter_feet(body).unwrap_or([0.0; 2]);
                                    steady_rows[body].push((
                                        wanted.chest,
                                        super::super::follow::chest_lean(&world, body),
                                        wanted.hips,
                                        reading.hips,
                                        0.5 * (feet[0] + feet[1]),
                                    ));
                                    let n = steady_rows[body].len();
                                    if n >= 3 {
                                        let what = if since_blow[body] <= BLOW_HOLD {
                                            0
                                        } else {
                                            match clip {
                                                Clip::Stand | Clip::Bounce => 1,
                                                Clip::Advance | Clip::Retreat => 2,
                                                Clip::Jab | Clip::Cross => 3,
                                            }
                                        };
                                        let row = &steady_rows[body][n - 3..];
                                        let bend = |a: f64, b: f64, c: f64| a - 2.0 * b + c;
                                        let moved = |a: Place, b: Place, c: Place| {
                                            libm::hypot(bend(a.0, b.0, c.0), bend(a.1, b.1, c.1))
                                        };
                                        let parts = [
                                            bend(row[0].0, row[1].0, row[2].0),
                                            bend(row[0].1, row[1].1, row[2].1),
                                            moved(row[0].2, row[1].2, row[2].2),
                                            moved(row[0].3, row[1].3, row[2].3),
                                            bend(row[0].4, row[1].4, row[2].4),
                                        ];
                                        for (sum, part) in listed.steady[what].iter_mut().zip(parts)
                                        {
                                            sum.0 += part * part;
                                            sum.1 += 1;
                                        }
                                    }
                                }
                            } else if down {
                                turns[body].clear();
                                aims[body].clear();
                                steady_rows[body].clear();
                            }
                        }
                    }
                    let mut all = found.lock().expect("found");
                    all.0.extend(reaches);
                    for (sum, mine) in all.1.iter_mut().zip(wobble) {
                        sum.0 += mine.0;
                        sum.1 += mine.1;
                    }
                    all.4 .0 += switching.0;
                    all.4 .1 += switching.1;
                    for (sum, mine) in all.3.iter_mut().zip(asked) {
                        sum.0 += mine.0;
                        sum.1 += mine.1;
                    }
                    for (sums, mine) in all.2.iter_mut().zip(doing) {
                        for (sum, group) in sums.iter_mut().zip(mine) {
                            sum.0 += group.0;
                            sum.1 += group.1;
                        }
                    }
                    let mut asked_all = list_found.lock().expect("list found");
                    asked_all.reaches.extend(listed.reaches);
                    asked_all.landings.extend(listed.landings);
                    for (sums, mine) in asked_all.steady.iter_mut().zip(listed.steady) {
                        for (sum, part) in sums.iter_mut().zip(mine) {
                            sum.0 += part.0;
                            sum.1 += part.1;
                        }
                    }
                });
            }
        });
        let (reaches, wobble, doing, asked, switching) = found.into_inner().expect("found");
        for clip in [Clip::Jab, Clip::Cross] {
            let mut mine: Vec<f64> = reaches
                .iter()
                .filter(|(made, _)| *made == clip)
                .map(|(_, reach)| *reach)
                .collect();
            mine.sort_by(f64::total_cmp);
            if mine.is_empty() {
                continue;
            }
            let at = |share: f64| mine[((mine.len() - 1) as f64 * share) as usize];
            println!(
                "AI {}s in {} fights: {} punches, furthest reach median {:.2}, 90% {:.2}, most {:.2}",
                clip.name(),
                seeds.len(),
                mine.len(),
                at(0.5),
                at(0.9),
                at(1.0)
            );
        }
        for (index, name) in WOBBLE_GROUPS.iter().enumerate() {
            println!(
                "wobble of the {name}: the AI's {:.2} deg, the recordings' {:.2} deg ({:.1} times)",
                wobble_degrees(wobble[index]),
                wobble_degrees(recorded_wobble[index]),
                wobble_degrees(wobble[index]) / wobble_degrees(recorded_wobble[index]).max(1e-9)
            );
        }
        // What the AI's actions asked of the joints, wobbling as much: the
        // AI's own aims shake; wobbling less, the body shakes beyond them.
        let times = |sums: &[(f64, u32); 4]| -> String {
            WOBBLE_GROUPS
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    format!(
                        "{name} {:.1}",
                        wobble_degrees(sums[index])
                            / wobble_degrees(recorded_wobble[index]).max(1e-9)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "what the AI's actions asked of the joints, times the recordings': {}",
            times(&asked)
        );
        println!(
            "the muscles' switching on and off, summed over an action (`World::muscle_force_rate`, the punching arm left out while it punches): {:.3} on average",
            switching.0 / f64::from(switching.1.max(1))
        );
        // A blow landing jolts the struck fighter's head and trunk, and the
        // puncher's arm, as a person's: that is no shake of the AI's.
        println!(
            "by what the fighter was doing, times the recordings' ({}, then each other move away from blows):",
            "within 0.3 s of a punch landing by it or on it"
        );
        for (what, sums) in WOBBLE_DOING.iter().zip(doing) {
            let times: Vec<String> = WOBBLE_GROUPS
                .iter()
                .enumerate()
                .map(|(index, name)| {
                    format!(
                        "{name} {:.1}",
                        wobble_degrees(sums[index])
                            / wobble_degrees(recorded_wobble[index]).max(1e-9)
                    )
                })
                .collect();
            println!(
                "  {what:<22} {:>6} actions: {}",
                sums[0].1 / 6,
                times.join(", ")
            );
        }
        // What a move list asked, beside what the AI following it did.
        let listed = list_found.into_inner().expect("list found");
        let steadied = listed.steady.iter().any(|sums| sums[0].1 > 0);
        if !listed.reaches.is_empty() || steadied {
            let median = |mut values: Vec<f64>| -> f64 {
                values.sort_by(f64::total_cmp);
                values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
            };
            println!("the move list's own asks, for the AIs that follow one:");
            for clip in [Clip::Jab, Clip::Cross] {
                let mine: Vec<&(Clip, f64, f64)> = listed
                    .reaches
                    .iter()
                    .filter(|(made, _, _)| *made == clip)
                    .collect();
                if mine.is_empty() {
                    continue;
                }
                let past = |reach: fn(&(Clip, f64, f64)) -> f64| {
                    100.0 * mine.iter().filter(|r| reach(r) > 0.9).count() as f64
                        / mine.len() as f64
                };
                println!(
                    "  {}s: {} punches; furthest reach median: the list's {:.2}, the AI's {:.2}; past 0.9 of the arm: the list's {:.0}% of them, the AI's {:.0}%",
                    clip.name(),
                    mine.len(),
                    median(mine.iter().map(|r| r.2).collect()),
                    median(mine.iter().map(|r| r.1).collect()),
                    past(|r| r.2),
                    past(|r| r.1)
                );
            }
            if !listed.landings.is_empty() {
                println!(
                    "  punches landed: {}; the AI's fist at landing median {:.1} m/s; the list's fist at that moment median {:.1} m/s, its fastest in that punch until then median {:.1} m/s",
                    listed.landings.len(),
                    median(listed.landings.iter().map(|l| l.0).collect()),
                    median(listed.landings.iter().map(|l| l.1).collect()),
                    median(listed.landings.iter().map(|l| l.2).collect())
                );
            }
            println!(
                "  steadiness, the root mean square of the change of the change from one action to the next, the list's against the AI's:"
            );
            let centimetres = METRES * 100.0;
            for (what, sums) in WOBBLE_DOING.iter().zip(listed.steady) {
                let rms = |k: usize| (sums[k].0 / f64::from(sums[k].1.max(1))).sqrt();
                println!(
                    "    {what:<22} {:>6} actions: chest lean {:.2} against {:.2} deg, hips {:.2} against {:.2} cm; the middle of its feet, where the list stands, {:.2} cm",
                    sums[0].1,
                    rms(0).to_degrees(),
                    rms(1).to_degrees(),
                    rms(2) * centimetres,
                    rms(3) * centimetres,
                    rms(4).abs() * centimetres
                );
            }
        }
    }

    /// What a fighter was doing as its wobble was read, for
    /// `print_punch_reach_and_shake`: just after a punch landed by it or on
    /// it (`BLOW_HOLD`), and else standing, stepping, or punching.
    const WOBBLE_DOING: [&str; 4] = ["near a blow", "standing", "stepping", "punching"];

    /// Prints how the fighters the AI moves punch in the random fights
    /// `RP_SEEDS` names (1 to 40 if not; `RP_AIS` for a run's AIs), played
    /// on all cores: the punches each throws (jabs and crosses begun) and
    /// those that land, on the head, the body, or an arm, with how fast the
    /// fist went, and the falls (`cargo test --release --lib
    /// print_ai_fight_punches -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints how the AI fighters punch in random fights; run with --ignored --nocapture"]
    fn print_ai_fight_punches() {
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or((1..=40).collect(), |seeds| {
            seeds
                .split(',')
                .map(|seed| seed.trim().parse().expect("a seed"))
                .collect()
        });
        // Thrown, landed on the head, the body, an arm or a leg, the landing
        // speeds summed, and falls; each fighter's apart, the left's first
        // (with `RP_AIS_RIGHT`, two AIs against each other).
        let totals = std::sync::Mutex::new([[0.0f64; 7]; 2]);
        // How near the fighters stood: the steps both stood, the steps their
        // hips were nearer than two fighters stand (`mover::NEAREST_STAND`),
        // the room between them summed, and the falls that came while they
        // stood that near.
        let room = std::sync::Mutex::new([0.0f64; 4]);
        // Each fall: whether a blow had knocked the fighter out, the move it
        // was making, how long since it last stood up (or the fight began),
        // and the fight it was in.
        let falls = std::sync::Mutex::new(Vec::<(bool, Clip, f64, u64, f64)>::new());
        // How far the chest leaned forward on each step a fighter stood
        // (`chest_lean`), in tenths of a radian: lunging at the other shows as
        // a lean far past a boxer's.
        let leans = std::sync::Mutex::new([0u32; 16]);
        // Each punch apart, the jab's first: thrown, landed on the head, and
        // those landings' speeds summed.
        let by_punch = std::sync::Mutex::new([[0.0f64; 4]; 2]);
        // How hard the muscles worked (`World::muscle_effort`) on the steps a
        // fighter stood, summed and counted, in the guard, stepping, and
        // punching; and the most.
        let efforts = std::sync::Mutex::new(([0.0f64; 3], [0u32; 3], 0.0f64));
        // Each landing on the head: its fist's speed, and how much it changed
        // the struck head's turning within a blow's time, as a knockout is
        // measured (`knockout.rs`), in radians a second: the damage the MuJoCo
        // copy's practice pays for (the user's decision, 2026-12-14).
        let head_turns = std::sync::Mutex::new(Vec::<(f64, f64, f64)>::new());
        // Each time a blow rocked a fighter (`rocked.rs`): the fight, when,
        // which fighter, and whether it went down within 3 s.
        let rocks = std::sync::Mutex::new(Vec::<(u64, f64, usize, bool)>::new());
        let skip_holds = std::env::var("RP_SKIP_HOLDS").is_ok();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&seed) = seeds.get(index) else {
                        break;
                    };
                    let mut world = fighters();
                    let dt = world.materials.fixed_dt;
                    let mut moves = RandomMoves::new(seed);
                    let mut mine = [[0.0f64; 7]; 2];
                    let mut near = [0.0f64; 4];
                    let mut fell = Vec::new();
                    let mut leaned = [0u32; 16];
                    let mut punches = [[0.0f64; 4]; 2];
                    let mut effort = ([0.0f64; 3], [0u32; 3], 0.0f64);
                    let mut stood_at = [0.0f64; 2];
                    let mut clock = 0.0f64;
                    let mut was = [(false, Clip::Stand, 0.0f64); 2];
                    // Each head's turning over every substep of the fight, and
                    // each landing on a head: the head, where its step's
                    // substeps begin in that list, and the fist's speed.
                    let mut spins: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
                    let mut blows: Vec<(usize, usize, f64, f64)> = Vec::new();
                    let substeps = world.materials.substeps;
                    let mut rocked = Vec::<(u64, f64, usize, bool)>::new();
                    let mut rocks_seen = [0u32; 2];
                    for _ in 0..(20.0 / dt) as usize {
                        let mut input = InputState::default();
                        for (body, made) in moves.next_step().into_iter().enumerate() {
                            // With `RP_SKIP_HOLDS`, the lean backs, ducks and
                            // blocks the players press are left out, as
                            // training never presses them: an AI with no move
                            // list takes no notice of them anyway, so its
                            // fights play the same, while one under a move
                            // list (`Materials::ai_targets`) would try to
                            // follow them.
                            let skipped = |made: &Move| {
                                skip_holds
                                    && matches!(
                                        made,
                                        Move::LeanBack(_) | Move::Duck(_) | Move::Block(_)
                                    )
                            };
                            if let Some(made) = made.filter(|made| !skipped(made)) {
                                input.moves[body] = Some((body, made));
                            }
                        }
                        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                        clock += dt;
                        for (body, seen) in rocks_seen.iter_mut().enumerate() {
                            let (times, _) = world.rocked(body);
                            if times > *seen {
                                rocked.push((seed, clock, body, false));
                                *seen = times;
                            }
                            if world.fighter_fallen(body) {
                                for rock in rocked.iter_mut() {
                                    if rock.2 == body && clock - rock.1 <= 3.0 {
                                        rock.3 = true;
                                    }
                                }
                            }
                        }
                        for (body, list) in spins.iter_mut().enumerate() {
                            let recent = world.bodies[body].head.recent_spins();
                            let kept = crate::simulation::knockout::BLOW_SUBSTEPS;
                            match recent {
                                Some(recent) if substeps <= kept => {
                                    list.extend_from_slice(&recent[kept - substeps..])
                                }
                                _ => list.extend(std::iter::repeat(0.0).take(substeps)),
                            }
                        }
                        for punch in world.landed_punches() {
                            if punch.struck == Struck::Head && punch.on < 2 {
                                blows.push((
                                    punch.on,
                                    spins[punch.on].len() - substeps,
                                    punch.speed,
                                    punch.weight,
                                ));
                            }
                            let place = match punch.struck {
                                Struck::Head => 1,
                                Struck::Body => 2,
                                Struck::Arm => 3,
                                Struck::Leg => 4,
                            };
                            let by = punch.by.min(1);
                            mine[by][place] += 1.0;
                            mine[by][5] += punch.speed;
                            let clip = world.bodies[punch.by].ai.as_ref().map(|ai| ai.follow.clip);
                            if let (Some(clip @ (Clip::Jab | Clip::Cross)), Struck::Head) =
                                (clip, punch.struck)
                            {
                                let which = usize::from(clip == Clip::Cross);
                                punches[which][1] += 1.0;
                                punches[which][2] += punch.speed;
                                punches[which][3] += punch.weight;
                            }
                        }
                        // The room beyond where two fighters stand, in body
                        // heights (`World::hips_room`), while both stand.
                        let gap = world.hips_room(0);
                        let crowded = gap < 0.0;
                        if gap.is_finite() && !world.fighter_fallen(0) && !world.fighter_fallen(1) {
                            near[0] += 1.0;
                            near[1] += f64::from(u8::from(crowded));
                            near[2] += gap;
                        }
                        for body in 0..2 {
                            if !world.fighter_fallen(body) {
                                let tenths = (chest_lean(&world, body).max(0.0) * 10.0) as usize;
                                leaned[tenths.min(15)] += 1;
                                let worked = world.muscle_effort(body);
                                let doing = world.bodies[body].ai.as_ref().map_or(0, |ai| match ai
                                    .follow
                                    .clip
                                {
                                    Clip::Jab | Clip::Cross => 2,
                                    Clip::Advance | Clip::Retreat => 1,
                                    _ => 0,
                                });
                                effort.0[doing] += worked;
                                effort.1[doing] += 1;
                                effort.2 = effort.2.max(worked);
                            }
                        }
                        for (body, before) in was.iter_mut().enumerate() {
                            let down = world.fighter_fallen(body);
                            if down && !before.0 {
                                mine[body][6] += 1.0;
                                near[3] += f64::from(u8::from(crowded));
                                let clip = world.bodies[body]
                                    .ai
                                    .as_ref()
                                    .map_or(Clip::Stand, |ai| ai.follow.clip);
                                fell.push((
                                    world.knocked_out(body),
                                    clip,
                                    clock - stood_at[body],
                                    seed,
                                    clock,
                                ));
                            }
                            if !down && before.0 {
                                stood_at[body] = clock;
                            }
                            if let Some(ai) = world.bodies[body].ai.as_ref() {
                                // A punch begun: its move is a punch whose
                                // clock went back to its start.
                                let clip = ai.follow.clip;
                                if clip.is_strike() && (clip != before.1 || ai.move_age < before.2)
                                {
                                    mine[body][0] += 1.0;
                                    punches[usize::from(clip == Clip::Cross)][0] += 1.0;
                                }
                                *before = (down, clip, ai.move_age);
                            } else {
                                before.0 = down;
                            }
                        }
                    }
                    // Each blow's change in the struck head's turning within a
                    // blow's time (`knockout::BLOW_SUBSTEPS`), the most of it
                    // from the landing's step to two steps after.
                    let window = crate::simulation::knockout::BLOW_SUBSTEPS;
                    let mut turns = Vec::new();
                    for &(on, start, speed, weight) in &blows {
                        let list = &spins[on];
                        let end = (start + 3 * substeps).min(list.len());
                        let most = (start..end.saturating_sub(window - 1))
                            .map(|i| {
                                let part = &list[i..i + window];
                                part.iter().copied().fold(f64::MIN, f64::max)
                                    - part.iter().copied().fold(f64::MAX, f64::min)
                            })
                            .fold(0.0, f64::max);
                        turns.push((speed, most, weight));
                    }
                    head_turns.lock().expect("head turns").extend(turns);
                    rocks.lock().expect("rocks").extend(rocked);
                    let mut all = totals.lock().expect("totals");
                    for (side, values) in all.iter_mut().zip(mine) {
                        for (sum, value) in side.iter_mut().zip(values) {
                            *sum += value;
                        }
                    }
                    let mut room = room.lock().expect("room");
                    for (sum, value) in room.iter_mut().zip(near) {
                        *sum += value;
                    }
                    falls.lock().expect("falls").extend(fell);
                    for (sum, count) in leans.lock().expect("leans").iter_mut().zip(leaned) {
                        *sum += count;
                    }
                    for (sum, one) in by_punch.lock().expect("punches").iter_mut().zip(punches) {
                        for (total, value) in sum.iter_mut().zip(one) {
                            *total += value;
                        }
                    }
                    let mut all = efforts.lock().expect("efforts");
                    for kind in 0..3 {
                        all.0[kind] += effort.0[kind];
                        all.1[kind] += effort.1[kind];
                    }
                    all.2 = all.2.max(effort.2);
                });
            }
        });
        let sides = totals.into_inner().expect("totals");
        let room = room.into_inner().expect("room");
        let falls = falls.into_inner().expect("falls");
        let leans = leans.into_inner().expect("leans");
        let by_punch = by_punch.into_inner().expect("punches");
        let efforts = efforts.into_inner().expect("efforts");
        let mut head_turns = head_turns.into_inner().expect("head turns");
        if !head_turns.is_empty() {
            head_turns.sort_by(|a, b| a.1.total_cmp(&b.1));
            let n = head_turns.len() as f64;
            let mean_turn = head_turns.iter().map(|blow| blow.1).sum::<f64>() / n;
            let mean_speed = head_turns.iter().map(|blow| blow.0).sum::<f64>() / n;
            let mean_weight = head_turns.iter().map(|blow| blow.2).sum::<f64>() / n;
            let past = |share: f64| {
                head_turns
                    .iter()
                    .filter(|blow| blow.1 >= share * crate::simulation::knockout::KNOCKOUT_TURN)
                    .count()
            };
            // All the head turning the fighters' landings did, a fighter-minute:
            // what the punches' damage pay (`pair_env.py`) asks for most.
            let minutes = seeds.len() as f64 * 2.0 * 20.0 / 60.0;
            println!(
                "head turning by landings on the head, as a knockout measures it (its turning changed within a blow): {:.1} rad/s on average (middle {:.1}, most {:.1}) for fists landing at {:.2} m/s with {:.2} kg behind them; {} of {} past half a knockout's {:.0} rad/s, {} past it; {:.0} rad/s of head turning a fighter-minute",
                mean_turn,
                head_turns[head_turns.len() / 2].1,
                head_turns[head_turns.len() - 1].1,
                mean_speed,
                mean_weight,
                past(0.5),
                head_turns.len(),
                crate::simulation::knockout::KNOCKOUT_TURN,
                past(1.0),
                mean_turn * n / minutes
            );
            if let Ok(path) = std::env::var("RP_HEAD_TURNS") {
                let lines: Vec<String> = head_turns
                    .iter()
                    .map(|(speed, turn, weight)| format!("{speed:.4},{turn:.4},{weight:.4}"))
                    .collect();
                std::fs::write(&path, format!("speed,turn,weight\n{}\n", lines.join("\n")))
                    .expect("the head turns' file");
            }
        }
        // The rocks (`rocked.rs`): how many came, against the sum of the
        // landings' chances, and real fights' rate, 0.061 concussions a
        // fight-minute in 60 professional fights reviewed on video
        // (doi:10.1080/00913847.2020.1856631).
        let mut rocks = rocks.into_inner().expect("rocks");
        rocks.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let even_odds = fighters().materials.rock_even_odds;
        let expected: f64 = head_turns
            .iter()
            .map(|blow| crate::simulation::rocked::rock_chance(blow.1, even_odds))
            .sum();
        let fight_minutes = seeds.len() as f64 * 20.0 / 60.0;
        println!(
            "rocked: {} times ({:.1} expected from the landings' chances, {:.2} a fight-minute against real fights' 0.061), down within 3 s after {} of them",
            rocks.len(),
            expected,
            rocks.len() as f64 / fight_minutes,
            rocks.iter().filter(|rock| rock.3).count()
        );
        for (seed, at, body, down) in &rocks {
            println!(
                "  fight {seed} at {at:.2} s, the {} fighter{}",
                if *body == 0 { "left" } else { "right" },
                if *down { ", down within 3 s" } else { "" }
            );
        }
        let mean = |kind: usize| efforts.0[kind] / f64::from(efforts.1[kind].max(1));
        println!(
            "muscle effort (World::muscle_effort), on the steps stood: {:.3} in the guard, {:.3} stepping, {:.3} punching; {:.3} at the most",
            mean(0),
            mean(1),
            mean(2),
            efforts.2
        );
        println!(
            "by punch: {}",
            [("jab", by_punch[0]), ("cross", by_punch[1])]
                .map(|(name, [thrown, head, speed, weight])| format!(
                    "{name} thrown {thrown:.0}, landed on the head {head:.0} ({:.0}%) at {:.2} m/s with {:.2} kg behind the fist",
                    100.0 * head / thrown.max(1.0),
                    speed / head.max(1.0),
                    weight / head.max(1.0)
                ))
                .join("; ")
        );
        if std::env::var("RP_AIS_RIGHT").is_ok() {
            let fighter_minutes = seeds.len() as f64 * 20.0 / 60.0;
            for (side, name) in [(0, "left (RP_AIS)"), (1, "right (RP_AIS_RIGHT)")] {
                let one = sides[side];
                let landed = one[1] + one[2] + one[3] + one[4];
                println!(
                    "the {name}: punches thrown {:.0}, landed {:.0} ({:.0}%) at {:.2} m/s on average; fell {:.0} times ({:.2} a fighter-minute)",
                    one[0],
                    landed,
                    100.0 * landed / one[0].max(1.0),
                    one[5] / landed.max(1.0),
                    one[6],
                    one[6] / fighter_minutes
                );
            }
        }
        let mut all = [0.0f64; 7];
        for side in sides {
            for (sum, value) in all.iter_mut().zip(side) {
                *sum += value;
            }
        }
        let landed = all[1] + all[2] + all[3] + all[4];
        let minutes = seeds.len() as f64 * 2.0 * 20.0 / 60.0;
        println!(
            "{} fights, {:.0} fighter-minutes: punches thrown {:.0} ({:.1} a fighter-minute), landed {:.0} ({:.0}%): on the head {:.0}, the body {:.0}, an arm {:.0}, a leg {:.0}; landing at {:.2} m/s on average; falls {:.0} ({:.2} a fighter-minute)",
            seeds.len(),
            minutes,
            all[0],
            all[0] / minutes,
            landed,
            100.0 * landed / all[0].max(1.0),
            all[1],
            all[2],
            all[3],
            all[4],
            all[5] / landed.max(1.0),
            all[6],
            all[6] / minutes
        );
        println!(
            "standing: hips nearer than two fighters stand on {:.0}% of the steps, {:.3} body heights of room beyond that on average; {:.0} of the {:.0} falls came while that near",
            100.0 * room[1] / room[0].max(1.0),
            room[2] / room[0].max(1.0),
            room[3],
            all[6]
        );
        // What each fall was: a knockout or not, how soon after standing up,
        // the move, and how the falls lie across the fights.
        let knocked = falls.iter().filter(|fall| fall.0).count();
        let soon = falls.iter().filter(|fall| !fall.0 && fall.2 < 2.0).count();
        let mut by_move: Vec<(Clip, usize)> = Vec::new();
        for fall in falls.iter().filter(|fall| !fall.0) {
            match by_move.iter_mut().find(|(clip, _)| *clip == fall.1) {
                Some(entry) => entry.1 += 1,
                None => by_move.push((fall.1, 1)),
            }
        }
        let mut per_fight: Vec<(u64, usize)> = Vec::new();
        for fall in &falls {
            match per_fight.iter_mut().find(|(seed, _)| *seed == fall.3) {
                Some(entry) => entry.1 += 1,
                None => per_fight.push((fall.3, 1)),
            }
        }
        per_fight.sort_by_key(|fight| std::cmp::Reverse(fight.1));
        // Each fight's first fall, from the start, and the falls after it.
        let mut firsts: Vec<f64> = per_fight
            .iter()
            .map(|(seed, _)| {
                falls
                    .iter()
                    .filter(|fall| fall.3 == *seed)
                    .map(|fall| fall.4)
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        firsts.sort_by(f64::total_cmp);
        println!(
            "first falls: {} of the {} fights had a fall; the first came {} s in (middle), {} s at the soonest; {} of the {} falls came after a fight's first",
            firsts.len(),
            seeds.len(),
            firsts.get(firsts.len() / 2).map_or("-".to_string(), |t| format!("{t:.1}")),
            firsts.first().map_or("-".to_string(), |t| format!("{t:.1}")),
            falls.len() - firsts.len(),
            falls.len()
        );
        let stood: u32 = leans.iter().sum();
        let share = |from: usize| {
            100.0 * f64::from(leans[from..].iter().sum::<u32>()) / f64::from(stood.max(1))
        };
        println!(
            "chest leaning forward, of the steps a fighter stood: past 0.3 rad (17 deg) {:.1}%, past 0.5 rad (29 deg) {:.1}%, past 0.7 rad (40 deg) {:.1}%",
            share(3),
            share(5),
            share(7)
        );
        println!(
            "falls: {knocked} knockouts; of the {} others, {soon} within 2 s of standing up (or the fight's start); by move: {}; the most in one fight: {}",
            falls.len() - knocked,
            by_move
                .iter()
                .map(|(clip, count)| format!("{} {count}", clip.name()))
                .collect::<Vec<_>>()
                .join(", "),
            per_fight
                .iter()
                .take(5)
                .map(|(seed, count)| format!("fight {seed}: {count}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    /// Prints, for the random fights `RP_SEEDS` names (`1,2,...`; 1 if not)
    /// of two fighters the AI moves (`RP_AIS` for a run's AIs), each step on
    /// which bone shows through whole skin, as the random fights count it
    /// (`side_fights::play_side_fight`), and each time a fighter goes down
    /// or stands again: which bone and how far out, and how the fighter
    /// stands then (`cargo test --release --lib print_ai_fight_bone --
    /// --ignored --nocapture`).
    #[test]
    #[ignore = "prints when bone shows in random fights; run with --ignored --nocapture"]
    fn print_ai_fight_bone() {
        let seeds: Vec<u64> = std::env::var("RP_SEEDS").map_or(vec![1], |seeds| {
            seeds
                .split(',')
                .map(|seed| seed.trim().parse().expect("a seed"))
                .collect()
        });
        for seed in seeds {
            let mut world = fighters();
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(seed);
            let mut was_down = [false; 2];
            let mut wounded = vec![false; world.bones.len()];
            for step in 0..(20.0 / dt) as usize {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        input.moves[body] = Some((body, made));
                    }
                }
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                let seconds = (step + 1) as f64 * dt;
                for (body, was) in was_down.iter_mut().enumerate() {
                    let down = world.fighter_fallen(body);
                    if down != *was {
                        println!(
                            "seed {seed} {seconds:5.2} s: fighter {body} {} ({})",
                            if down { "went down" } else { "stood up" },
                            fighter_state(&world, body)
                        );
                        *was = down;
                    }
                }
                wounded.resize(world.bones.len(), false);
                let mut showing = vec![false; world.bones.len()];
                for bare in crate::inspect::bare_bones(&world) {
                    let body = world.bones[bare.bone].body as usize;
                    if body > 1 {
                        continue;
                    }
                    let kind = crate::inspect::shown(&world, &bare);
                    if kind.is_some() {
                        showing[bare.bone] = true;
                    }
                    if kind == Some(crate::inspect::Shown::InWound) {
                        wounded[bare.bone] = true;
                    }
                    if kind == Some(crate::inspect::Shown::Whole) && !wounded[bare.bone] {
                        // How far along the bone, from its `a` end to its
                        // `b` end, the place farthest out lies.
                        let bone = world.bones[bare.bone];
                        let along = {
                            let (dx, dy) = (bone.b.x - bone.a.x, bone.b.y - bone.a.y);
                            ((bare.farthest.x - bone.a.x) * dx + (bare.farthest.y - bone.a.y) * dy)
                                / (dx * dx + dy * dy).max(1e-9)
                        };
                        // `RP_DRAW=FILE` writes the moment, following the
                        // bone, for `tools/draw_moment.py`.
                        if let Ok(path) = std::env::var("RP_DRAW") {
                            use std::io::Write as _;
                            let mut file = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(path)
                                .expect("RP_DRAW names a file to write");
                            writeln!(
                                file,
                                "{}",
                                super::super::folded_joints::moment_json(
                                    &world,
                                    step + 1,
                                    bare.bone
                                )
                            )
                            .expect("write the moment");
                        }
                        println!(
                            "seed {seed} {seconds:5.2} s (step {}): fighter {body}'s {} through whole skin, {:.1} px out, {along:.2} along it ({}; {})",
                            step + 1,
                            crate::inspect::bone_name(&world, bare.bone),
                            bare.out,
                            fighter_state(&world, body),
                            legs_state(&world, body)
                        );
                    }
                }
                for (wound, shows) in wounded.iter_mut().zip(showing) {
                    *wound &= shows;
                }
            }
        }
    }

    /// Prints, as both fighters walk toward each other and punch, where
    /// each stands and how much room it sees, a line every quarter of a
    /// second (`cargo test --release --lib print_ai_walk_in -- --ignored
    /// --nocapture`; `RP_MOVES=jab` has them jab as they come).
    #[test]
    #[ignore = "prints a walk in; run with --ignored --nocapture"]
    fn print_ai_walk_in() {
        let mut world = fighters();
        let punch = std::env::var("RP_MOVES").ok();
        for step in 0..600 {
            let mut moves = Vec::new();
            // `RP_WALKERS=1` walks the left fighter in alone.
            let walkers = if std::env::var("RP_WALKERS").is_ok_and(|walkers| walkers == "1") {
                1
            } else {
                2
            };
            if step >= 60 && step % 30 == 0 {
                for body in 0..walkers {
                    moves.push((body, Move::StepIn));
                }
            }
            // One fighter punches, the other stands: `RP_MOVES=jab` or
            // `cross` for the left fighter's punch, every 1.5 s; `both` has
            // both throw a jab and a cross in turn, the right a beat after.
            if punch.as_deref() == Some("both") {
                for (body, offset) in [(0, 0), (1, 20)] {
                    if step >= 60 && (step + offset) % 90 == 0 {
                        let cross = (step / 90) % 2 == 1;
                        moves.push((body, if cross { Move::Cross } else { Move::Jab }));
                    }
                }
            } else if let Some(punch) = &punch {
                if step >= 60 && step % 90 == 0 {
                    moves.push((
                        0,
                        if punch == "cross" {
                            Move::Cross
                        } else {
                            Move::Jab
                        },
                    ));
                }
            }
            step_world(&mut world, &moves);
            // `RP_DRAW=FILE` writes each step's moment for
            // `tools/draw_moment.py`.
            if let Ok(path) = std::env::var("RP_DRAW") {
                use std::io::Write as _;
                let rig = world.bodies[0].fighter.clone().expect("a fighter");
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("RP_DRAW names a file to write");
                writeln!(
                    file,
                    "{}",
                    super::super::folded_joints::moment_json(&world, step, rig.pelvis)
                )
                .expect("write the moment");
            }
            for punch in world.landed_punches() {
                println!(
                    "  {:5.2} s: fighter {}'s {:?} landed on fighter {}'s {:?} at {:.1} m/s",
                    step as f64 * world.materials.fixed_dt,
                    punch.by,
                    punch.kind,
                    punch.on,
                    punch.struck,
                    punch.speed
                );
            }
            if step % 15 == 0 {
                let hips = [0, 1].map(|body| {
                    let rig = world.bodies[body].fighter.clone().expect("a fighter");
                    world.bones[rig.pelvis].b.x
                });
                let metres = world.mm_per_px() * 0.001;
                println!(
                    "{:5.2} s: hips {:.2} m apart; feet {:.3} bh apart; hips' room {:+.3} and {:+.3}; moves {:?} {:?}; down {} {}",
                    step as f64 * world.materials.fixed_dt,
                    (hips[1] - hips[0]) * metres,
                    world.feet_room(0),
                    world.hips_room(0),
                    world.hips_room(1),
                    world.bodies[0].ai.as_ref().map(|ai| ai.follow.clip),
                    world.bodies[1].ai.as_ref().map(|ai| ai.follow.clip),
                    world.fighter_fallen(0),
                    world.fighter_fallen(1),
                );
            }
        }
    }

    /// Prints each joint that slips out of place or tears as one fighter
    /// throws a punch again and again, the other standing out of reach: in
    /// the world of two fighters the AI moves, and in the playground the
    /// AIs learned in (`cargo test --release --lib print_ai_punch_joints --
    /// --ignored --nocapture`; `RP_MOVES=cross` for crosses).
    #[test]
    #[ignore = "prints joints a punch slips; run with --ignored --nocapture"]
    fn print_ai_punch_joints() {
        let cross = std::env::var("RP_MOVES").is_ok_and(|moves| moves == "cross");
        let (made, clip) = if cross {
            (Move::Cross, Clip::Cross)
        } else {
            (Move::Jab, Clip::Jab)
        };
        let mut world = fighters();
        world.keep_journal();
        let mut seen = (0, 0);
        for step in 0..1800 {
            let moves = if step >= 60 && step % 120 == 0 {
                vec![(0, made)]
            } else {
                Vec::new()
            };
            step_world(&mut world, &moves);
            let now = (
                world.stats.bone_joint_subluxations,
                world.stats.broken_bone_joints,
            );
            if now != seen {
                println!(
                    "two fighters, {:5.2} s: slipped {} torn {} (the left fighter's move {:?}, {:.2} s into it)",
                    step as f64 * world.materials.fixed_dt,
                    now.0,
                    now.1,
                    world.bodies[0].ai.as_ref().map(|ai| ai.follow.clip),
                    world.bodies[0].ai.as_ref().map_or(0.0, |ai| ai.follow.time),
                );
                seen = now;
            }
        }
        println!(
            "two fighters: slipped {} torn {} in 30 s",
            world.stats.bone_joint_subluxations, world.stats.broken_bone_joints
        );
        if let Some(journal) = world.journal() {
            for line in crate::inspect::story(&world, journal)
                .iter()
                .filter(|line| line.contains("joint"))
            {
                println!("  {line}");
            }
        }
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/trained");
        let mut play = super::super::play::Playground::from_folder(&folder).expect("the AIs");
        let mut seen = (0, 0);
        let mut seconds = 0.0;
        while seconds < 30.0 {
            let wanted = if (seconds % 2.0) < 0.1 {
                clip
            } else {
                Clip::Stand
            };
            play.act(wanted);
            seconds += play.action_seconds();
            let stats = &play.world().stats;
            let now = (stats.bone_joint_subluxations, stats.broken_bone_joints);
            if now != seen {
                println!(
                    "playground, {seconds:5.2} s: slipped {} torn {} (move {:?})",
                    now.0,
                    now.1,
                    play.clip()
                );
                seen = now;
            }
        }
        let stats = &play.world().stats;
        println!(
            "playground: slipped {} torn {} in 30 s, fell {} times",
            stats.bone_joint_subluxations,
            stats.broken_bone_joints,
            play.falls()
        );
    }

    /// Prints how quickly an AI's fighter answers a key (`cargo test
    /// --release --lib print_ai_reaction -- --ignored --nocapture`): two
    /// fighters the AI moves, 0.55 body heights apart (`RP_SPACING`), the
    /// left one given a jab, a cross, a step in, and a step out, each
    /// pressed at eight moments of its stance; for each, the time from the
    /// key to the first motion (a punch's fist 0.03 body heights, 5 cm,
    /// forward of where it stood in its guard, `FIST_SET_OFF`; a step's hips
    /// 0.01, 2 cm, the way it goes), to the punch landing, to the fist back
    /// within 0.03 of its guard, and to the punch's move being over
    /// (`AiMover::punching`), in milliseconds, the least, the middle, and the
    /// most. Before the plan's step 2 a punch asked for waited for that;
    /// since, it is taken at the next action. Players notice added delay from about 50 to 100
    /// ms in fast games, and a fighting game's quick punch starts in about
    /// four frames (67 ms).
    #[test]
    #[ignore = "prints how quickly an AI's fighter answers a key; run with --ignored --nocapture"]
    fn print_ai_reaction() {
        let spacing = std::env::var("RP_SPACING")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(0.55);
        let presses: Vec<usize> = (0..8).map(|k| 90 + 7 * k).collect();
        let ms = |steps: usize, dt: f64| steps as f64 * dt * 1000.0;
        let summary = |times: &[f64]| -> String {
            if times.is_empty() {
                return "never".to_string();
            }
            let mut sorted = times.to_vec();
            sorted.sort_by(f64::total_cmp);
            format!(
                "{:.0} / {:.0} / {:.0} ms ({} of {})",
                sorted[0],
                sorted[sorted.len() / 2],
                sorted[sorted.len() - 1],
                sorted.len(),
                presses.len()
            )
        };
        for (made, name) in [
            (Move::Jab, "jab"),
            (Move::Cross, "cross"),
            (Move::StepIn, "step in"),
            (Move::StepOut, "step out"),
        ] {
            let results = crate::simulation::on_all_cores::all_in_order(presses.len(), |index| {
                let press = presses[index];
                let mut world = fighters_at(spacing);
                let dt = world.materials.fixed_dt;
                let side = match made {
                    Move::Cross => Side::Rear,
                    _ => Side::Lead,
                }
                .index();
                let forward = |world: &World| {
                    let fighter = read_fighter(world, 0);
                    (fighter.fists[side].0 - fighter.hips.0, fighter.hips.0)
                };
                let (mut guard, mut hips_at_press) = (0.0, 0.0);
                let (mut moved, mut landed, mut back, mut free) = (None, None, None, None);
                let mut was_out = false;
                // Each fist's (lead, rear) times out over the second after
                // the key, from where it stood as the key came: out once 5
                // cm forward of it (`FIST_SET_OFF`), in again once within
                // half that; and the punches the fighter landed.
                let fists_forward = |world: &World| {
                    let fighter = read_fighter(world, 0);
                    [0, 1].map(|k| fighter.fists[k].0 - fighter.hips.0)
                };
                let mut fists_at_press = [0.0; 2];
                let mut fist_out = [false; 2];
                let mut outs = [0usize; 2];
                // And far out, as a punch goes: three times that (16 cm),
                // in again within half of it.
                let mut fist_far = [false; 2];
                let mut fars = [0usize; 2];
                // And each arm straightened, as only a punch does: its
                // reach (`reach_of`) past 0.9 of its length, bent again
                // under 0.75, so that a body leaning or turning, which
                // carries the fists forward of the hips, is not counted.
                let reaches = |world: &World| {
                    let rig = world.bodies[0].fighter.clone().expect("a fighter");
                    let frame = world.fighter_frame(0).expect("a frame");
                    [0, 1].map(|k| {
                        reach_of(
                            frame.own(world.bones[rig.upper_arms[k]].a),
                            frame.own(world.bones[rig.upper_arms[k]].b),
                            frame.own(world.bones[rig.forearms[k]].b),
                            frame.own(world.bones[rig.hands[k]].b),
                        )
                    })
                };
                let mut arm_straight = [false; 2];
                let mut straightened = [0usize; 2];
                let mut landings = 0usize;
                // How far its hips went toward the other at most in that
                // second, in body heights: a punch should not step in.
                let mut hips_ahead = 0.0f64;
                for step in 0..press + 150 {
                    let moves = if step == press {
                        vec![(0, made)]
                    } else {
                        Vec::new()
                    };
                    if step == press {
                        (guard, hips_at_press) = forward(&world);
                        fists_at_press = fists_forward(&world);
                    }
                    step_world(&mut world, &moves);
                    if step < press {
                        continue;
                    }
                    let since = step + 1 - press;
                    if since <= 60 {
                        let now = fists_forward(&world);
                        for k in 0..2 {
                            let ahead = now[k] - fists_at_press[k];
                            if !fist_out[k] && ahead > FIST_SET_OFF {
                                fist_out[k] = true;
                                outs[k] += 1;
                            } else if fist_out[k] && ahead < 0.5 * FIST_SET_OFF {
                                fist_out[k] = false;
                            }
                            if !fist_far[k] && ahead > 3.0 * FIST_SET_OFF {
                                fist_far[k] = true;
                                fars[k] += 1;
                            } else if fist_far[k] && ahead < 1.5 * FIST_SET_OFF {
                                fist_far[k] = false;
                            }
                        }
                        let reach = reaches(&world);
                        for k in 0..2 {
                            if !arm_straight[k] && reach[k] > 0.9 {
                                arm_straight[k] = true;
                                straightened[k] += 1;
                            } else if arm_straight[k] && reach[k] < 0.75 {
                                arm_straight[k] = false;
                            }
                        }
                        landings += world
                            .landed_punches()
                            .iter()
                            .filter(|punch| punch.by == 0)
                            .count();
                        hips_ahead = hips_ahead.max(forward(&world).1 - hips_at_press);
                    }
                    let (fist, hips) = forward(&world);
                    let set_off = match made {
                        Move::Jab | Move::Cross => fist - guard > FIST_SET_OFF,
                        Move::StepIn => hips - hips_at_press > 0.01,
                        _ => hips_at_press - hips > 0.01,
                    };
                    if set_off && moved.is_none() {
                        moved = Some(ms(since, dt));
                    }
                    if world.landed_punches().iter().any(|punch| punch.by == 0) && landed.is_none()
                    {
                        landed = Some(ms(since, dt));
                    }
                    if matches!(made, Move::Jab | Move::Cross) {
                        was_out |= fist - guard > FIST_SET_OFF;
                        if was_out && back.is_none() && fist - guard < FIST_SET_OFF {
                            back = Some(ms(since, dt));
                        }
                        let punching = world.bodies[0].ai.as_ref().is_some_and(AiMover::punching);
                        if moved.is_some() && !punching && free.is_none() {
                            free = Some(ms(since, dt));
                        }
                    }
                }
                (
                    (moved, landed, back, free),
                    (outs, fars, straightened, landings, hips_ahead),
                )
            });
            let pick = |which: usize| -> Vec<f64> {
                results
                    .iter()
                    .filter_map(|(times, _)| [times.0, times.1, times.2, times.3][which])
                    .collect()
            };
            println!("{name} (least / middle / most, and how many of the presses):");
            println!("  first motion:            {}", summary(&pick(0)));
            if matches!(made, Move::Jab | Move::Cross) {
                println!("  landed:                  {}", summary(&pick(1)));
                println!("  fist back at its guard:  {}", summary(&pick(2)));
                println!("  the punch's move over:   {}", summary(&pick(3)));
            }
            // How many times each fist went out in the second after one key,
            // press by press: one key should throw at most one punch.
            let each = |which: usize, k: usize| {
                results
                    .iter()
                    .map(|(_, (outs, fars, straightened, _, _))| {
                        [outs, fars, straightened][which][k].to_string()
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let landings: usize = results.iter().map(|(_, (_, _, _, landed, _))| landed).sum();
            if matches!(made, Move::Jab | Move::Cross) {
                let hips: Vec<String> = results
                    .iter()
                    .map(|(_, (_, _, _, _, ahead))| format!("{:.0}", ahead * METRES * 100.0))
                    .collect();
                println!(
                    "  hips toward the other at most in the second after the key, press by press (cm): {}",
                    hips.join(" ")
                );
            }
            println!(
                "  fists out 5 cm in the second after the key, press by press: lead {}; rear {}",
                each(0, 0),
                each(0, 1)
            );
            println!(
                "  fists out 16 cm: lead {}; rear {}",
                each(1, 0),
                each(1, 1)
            );
            println!(
                "  arms straightened (0.9 of their length), as only a punch does: lead {}; rear {}; punches landed {} in all",
                each(2, 0),
                each(2, 1),
                landings
            );
        }
    }

    /// Prints how fast a fresh fighter's jab and cross land, and on what,
    /// thrown at a fighter standing still at each distance, its hips the
    /// distance in body heights from the other's (`cargo test --release
    /// --lib print_ai_punch_speeds -- --ignored --nocapture`): what a game
    /// counts a hard punch by.
    #[test]
    #[ignore = "prints punches landing at each distance; run with --ignored --nocapture"]
    fn print_ai_punch_speeds() {
        let spacings: Vec<f64> = (0..13).map(|i| 0.50 + 0.02 * f64::from(i)).collect();
        for (made, name) in [(Move::Jab, "jab"), (Move::Cross, "cross")] {
            let lines = crate::simulation::on_all_cores::all_in_order(spacings.len(), |index| {
                let spacing = spacings[index];
                let mut world = fighters_at(spacing);
                let hips = |world: &World| {
                    let [left, right] = [0, 1].map(|body| {
                        let rig = world.bodies[body].fighter.clone().expect("a fighter");
                        world.bones[rig.pelvis].b.x
                    });
                    (right - left) * world.mm_per_px() * 0.001
                };
                let mut landed = Vec::new();
                let mut apart = 0.0;
                // `RP_DRAW=FILE` with `RP_SPACING=S` writes the punch's
                // moments at that distance for `tools/draw_moment.py`.
                let draw = std::env::var("RP_DRAW").ok().filter(|_| {
                    std::env::var("RP_SPACING")
                        .ok()
                        .and_then(|value| value.parse::<f64>().ok())
                        .is_some_and(|wanted| (wanted - spacing).abs() < 0.005)
                });
                for step in 0..240 {
                    let moves = if step == 90 {
                        vec![(0, made)]
                    } else {
                        Vec::new()
                    };
                    if step == 90 {
                        apart = hips(&world);
                    }
                    step_world(&mut world, &moves);
                    if let (Some(path), true) = (&draw, (100..160).contains(&step)) {
                        use std::io::Write as _;
                        let rig = world.bodies[0].fighter.clone().expect("a fighter");
                        let hand = rig.hands[punching_side(if made == Move::Jab {
                            Clip::Jab
                        } else {
                            Clip::Cross
                        })
                        .index()];
                        let mut file = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(path)
                            .expect("RP_DRAW names a file to write");
                        writeln!(
                            file,
                            "{}",
                            super::super::folded_joints::moment_json(&world, step, hand)
                        )
                        .expect("write the moment");
                    }
                    for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
                        landed.push(format!("{:?} at {:.1} m/s", punch.struck, punch.speed));
                    }
                }
                format!(
                    "  {name} from {spacing:.2} body heights (hips {apart:.2} m apart): {}",
                    if landed.is_empty() {
                        "missed".to_string()
                    } else {
                        landed.join(", ")
                    }
                )
            });
            for line in lines {
                println!("{line}");
            }
        }
    }

    /// Prints a punch of the left fighter step by step (`cargo test
    /// --release --lib print_ai_punch_trace -- --ignored --nocapture`;
    /// `RP_PUNCH=jab` or `cross`, jab if not; `RP_SPACING`, 0.55 body heights
    /// if not): from its key, each sixtieth of a second, how far its fist has
    /// gone forward of where it stood in its guard, from the hips, and how
    /// far the hips themselves went, in centimetres; how straight the arm is
    /// (`reach_of`, 1 straight); where the fist is from the other's jaw,
    /// forward and up, in centimetres; whether its fist has set off
    /// (`Punch::set_off`); what it landed on, with the weight behind it; how
    /// fast the hips and the arm's joints go forward, to tell a punch the
    /// body drives from one the arm alone throws; and the punching arm's
    /// shoulder, elbow and wrist, each as its AI aims it (`one_ai::free_turns` of
    /// its last action) and as it is turned, in degrees from the stance, to
    /// tell an arm its AI aims slowly from one its muscles cannot keep up
    /// with. For an AI that follows a move list (`Materials::ai_targets`),
    /// also where the list wants the fist (how far out from the guard, as the
    /// fist's own column, and how far the fist is from it), the elbow the
    /// list's pose bends to put it there (`follow::read_pose` of the ghost's
    /// pose, in degrees from the stance, as the AI's are), and what the
    /// action ending there was paid (`one_ai::target_share`, the punching
    /// fist's part of it after). Then the recording's punch laid on the
    /// fighter's stance, the same way, each thirtieth. With `RP_FEATURES=PATH`, what the fighter
    /// did over each action from the key on, as the style judge is shown it
    /// (`one_ai::amp_features`), goes to `PATH_ai.csv` (the time, the move's
    /// place in `one_ai::MOVES`, the features), and the judge's examples
    /// from the recordings (`one_ai::amp_reference`) to `PATH_ref.csv`, for
    /// `tools/motion/judge_check.py`.
    #[test]
    #[ignore = "prints a punch step by step; run with --ignored --nocapture"]
    fn print_ai_punch_trace() {
        let spacing = std::env::var("RP_SPACING")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(0.55);
        let (made, clip) = match std::env::var("RP_PUNCH").as_deref() {
            Ok("cross") => (Move::Cross, Clip::Cross),
            _ => (Move::Jab, Clip::Jab),
        };
        let side = punching_side(clip).index();
        // The arm's shoulder and elbow among the joints (`Hinge::ALL`).
        use crate::profile::Hinge;
        let [shoulder, elbow, wrist] = [Hinge::Shoulder, Hinge::Elbow, Hinge::Wrist].map(|hinge| {
            Hinge::ALL
                .iter()
                .position(|&joint| joint == hinge(punching_side(clip)))
                .expect("a joint of the arm")
        });
        let cm = |value: f64| value * METRES * 100.0;
        let mut world = fighters_at(spacing);
        let press = 90;
        let (mut guard, mut hips_at) = (0.0, 0.0);
        let features_to = std::env::var("RP_FEATURES").ok();
        let mut boundary: Option<Reading> = None;
        let mut rows = String::new();
        println!(
            "{} from {spacing:.2} body heights: ms, fist out, hips moved, arm straight, fist from jaw (forward, up), shoulder, elbow and wrist aimed / turned, the hips', the punching shoulder's, elbow's and fist's speeds forward (m/s), set off, landed",
            clip.name()
        );
        // Where the hips and the punching arm's joints were a step ago.
        let mut arm_then: Option<[Place; 4]> = None;
        for step in 0..press + 45 {
            let moves = if step == press {
                vec![(0, made)]
            } else {
                Vec::new()
            };
            if step == press {
                let fighter = read_fighter(&world, 0);
                guard = fighter.fists[side].0 - fighter.hips.0;
                hips_at = fighter.hips.0;
            }
            step_world(&mut world, &moves);
            // An action's end: the next step begins another.
            let ai = world.bodies[0].ai.as_ref().expect("an AI fighter");
            if step + 1 >= press
                && ai
                    .action
                    .is_some_and(|action| action.steps == STEPS_PER_ACTION)
            {
                let now = one_ai::amp_reading(&world, 0);
                if let Some(from) = boundary.filter(|_| step >= press) {
                    let move_index = one_ai::MOVES
                        .iter()
                        .position(|&clip| clip == ai.follow.clip)
                        .unwrap_or(0);
                    let features = one_ai::amp_features(&from, &now, action_seconds(&world));
                    rows.push_str(&format!(
                        "{:.0},{move_index},{}
",
                        (step + 1 - press) as f64 * world.materials.fixed_dt * 1000.0,
                        features.map(|value| format!("{value:.6}")).join(",")
                    ));
                }
                boundary = Some(now);
            }
            if step < press {
                continue;
            }
            let fighter = read_fighter(&world, 0);
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            let frame = world.fighter_frame(0).expect("a frame");
            let straight = reach_of(
                frame.own(world.bones[rig.upper_arms[side]].a),
                frame.own(world.bones[rig.upper_arms[side]].b),
                frame.own(world.bones[rig.forearms[side]].b),
                frame.own(world.bones[rig.hands[side]].b),
            );
            let fist = frame.own(world.bones[rig.hands[side]].b);
            let arm_now = [
                fighter.hips,
                frame.own(world.bones[rig.upper_arms[side]].a),
                frame.own(world.bones[rig.forearms[side]].a),
                fist,
            ];
            let going = arm_then.map_or([0.0; 4], |then| {
                [0, 1, 2, 3].map(|k| (arm_now[k].0 - then[k].0) * METRES / world.materials.fixed_dt)
            });
            arm_then = Some(arm_now);
            let jaw = world.jaw_ahead(0).unwrap_or((0.0, 0.0));
            let marked = world.bodies[0]
                .ai
                .as_ref()
                .and_then(|ai| ai.punching)
                .map_or(
                    "-",
                    |punch| if punch.set_off { "set off" } else { "waiting" },
                );
            let landed: Vec<String> = world
                .landed_punches()
                .iter()
                .filter(|punch| punch.by == 0)
                .map(|punch| {
                    format!(
                        "{:?} at {:.1} m/s, {:.2} kg",
                        punch.struck, punch.speed, punch.weight
                    )
                })
                .collect();
            let aimed = world.bodies[0]
                .ai
                .as_ref()
                .map_or([0.0; ACTION_SIZE], |ai| {
                    one_ai::free_turns(&world, 0, &ai.last_action)
                });
            // Where its move list wants the fist, if it follows one.
            let listed = world.bodies[0].ai.as_ref().and_then(|ai| {
                let ghost = ai.ghost.as_ref()?;
                let wanted = one_ai::targets_of(ghost);
                let turns = super::super::follow::read_pose(&ghost.pose(), ai.follow.stance).turns;
                let off = libm::hypot(
                    fighter.fists[side].0 - wanted.fists[side].0,
                    fighter.fists[side].1 - wanted.fists[side].1,
                );
                let mut fist_only = fighter;
                for k in 0..2 {
                    if k != side {
                        fist_only.fists[k] = wanted.fists[k];
                    }
                }
                fist_only.hips = wanted.hips;
                let chest = chest_lean(&world, 0);
                // Paid as the run paid (its `pay.txt`).
                let tail = ai_pay().target_tail;
                let hips = hips_weight(ai_pay().target_hips);
                let share = one_ai::target_share(&fighter, chest, &wanted, tail, hips);
                let fist_part = one_ai::target_share(&fist_only, wanted.chest, &wanted, tail, hips)
                    - (one_ai::target_most(hips) - 0.3);
                Some(format!(
                    "  list: out {:5.1}  off {:5.1}  elbow {:5.0}  paid {:.2} (fist {:.2} of 0.30)",
                    cm(wanted.fists[side].0 - fighter.hips.0 - guard),
                    cm(off),
                    turns[elbow].to_degrees(),
                    share,
                    fist_part
                ))
            });
            println!(
                "  {:4.0} ms  out {:5.1}  hips {:5.1}  straight {:.2}  from jaw ({:6.1}, {:6.1})  shoulder {:5.0} / {:5.0}  elbow {:5.0} / {:5.0}  wrist {:4.0} / {:4.0}  going {:+.1} {:+.1} {:+.1} {:+.1}  {marked}  {}{}",
                (step + 1 - press) as f64 * world.materials.fixed_dt * 1000.0,
                cm(fighter.fists[side].0 - fighter.hips.0 - guard),
                cm(fighter.hips.0 - hips_at),
                straight,
                cm(fist.0 - jaw.0),
                cm(fist.1 - jaw.1),
                aimed[shoulder].to_degrees(),
                fighter.turns[shoulder].to_degrees(),
                aimed[elbow].to_degrees(),
                fighter.turns[elbow].to_degrees(),
                aimed[wrist].to_degrees(),
                fighter.turns[wrist].to_degrees(),
                going[0],
                going[1],
                going[2],
                going[3],
                landed.join(", "),
                listed.unwrap_or_default()
            );
        }
        if let Some(path) = &features_to {
            std::fs::write(format!("{path}_ai.csv"), &rows).expect("write the AI's features");
            let (features, moves) = one_ai::amp_reference(&world.materials);
            let reference: String = features
                .chunks(one_ai::AMP_FEATURES)
                .zip(moves)
                .map(|(row, move_index)| {
                    format!(
                        "{move_index},{}
",
                        row.iter()
                            .map(|value| format!("{value:.6}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                })
                .collect();
            std::fs::write(format!("{path}_ref.csv"), reference)
                .expect("write the recordings' features");
        }
        let stance = if world.materials.boxer_stance {
            profile::Stance::Boxer
        } else {
            profile::Stance::Classic
        };
        let readings = clip.readings(stance);
        let base = match stance {
            profile::Stance::Boxer => profile::boxer_stance(),
            profile::Stance::Classic => profile::stance(),
        };
        let recording = clip.recording();
        let first = &readings[0];
        println!(
            "recorded {} on the {stance:?} stance: ms, fist out, hips moved, arm straight",
            clip.name()
        );
        for (frame, reading) in readings.iter().enumerate() {
            let seconds = frame as f64 / 30.0;
            let joints = Joints::of(&recording.pose_at(seconds, &base));
            println!(
                "  {:4.0} ms  out {:5.1}  hips {:5.1}  straight {:.2}",
                seconds * 1000.0,
                cm((reading.fists[side].0 - reading.hips.0) - (first.fists[side].0 - first.hips.0)),
                cm(reading.hips.0 - first.hips.0),
                reach_of(
                    joints.shoulder[side],
                    joints.elbow[side],
                    joints.wrist[side],
                    joints.knuckles[side]
                )
            );
        }
    }

    /// Stood a few seconds asking for nothing, both fighters stand, mirror
    /// images of each other, their hips held by nothing but their AIs: to
    /// within 3 px (about 9 mm). On the released AI's body they stood
    /// mirrored to the last millionth of a pixel; on the boxer's body of
    /// engine v0.23 (`built_in_body`: the muscle model and the joints held
    /// again after the floor's passes, solved one fighter after the other)
    /// they come 1.6 px apart along the floor and 0.15 up in 3 s, a
    /// mirrored difference, which the good-enough rule lets drift.
    #[test]
    fn two_fighters_the_ai_moves_stand_as_mirror_images() {
        let mut world = fighters();
        for _ in 0..180 {
            step_world(&mut world, &[]);
        }
        for body in 0..2 {
            assert!(world.moved_by_ai(body));
            assert!(!world.fighter_fallen(body), "fighter {body} fell standing");
            assert_eq!(world.carry_strength_of(body), 0.0);
        }
        let middle = crate::scenarios::SCENARIO_WIDTH / 2.0;
        let [left, right] = [0, 1].map(|body| {
            let rig = world.bodies[body].fighter.clone().expect("a fighter");
            world.bones[rig.pelvis].b
        });
        assert!(
            ((left.x - middle) + (right.x - middle)).abs() < 3.0 && (left.y - right.y).abs() < 3.0,
            "the hips stand at {left:?} and {right:?}, not mirror images"
        );
    }
}
