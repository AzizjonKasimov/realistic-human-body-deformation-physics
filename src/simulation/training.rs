//! What the movement AI's practice is made of: how it practises and what it is
//! paid for (`Practice`), the moves a fighter makes, each with the recording
//! of a person making it that the style judge learns from (`Clip`), and what
//! a step of practice gives (`Stepped`). `pairs.rs` plays the practice, two
//! fighters against each other; `src/bin/train_env.rs` plays many such pairs
//! on all cores for `tools/motion/train.py`, which trains the AI. Most of its
//! training is done before that, in a faster copy of the fighters' bodies
//! (`tools/motion/mujoco`).

use super::reading::{read_pose, Reading};
use super::*;
#[cfg(test)]
use crate::profile::Side;
use crate::profile::{self, Hinge, Stance};
use crate::recorded::Recording;

pub use super::one_ai::{amp_reference, AMP_FEATURES, CRITIC_INPUTS, FREE_OBSERVATION, MOVES};
pub use super::pairs::{PairVecEnv, StepTimes};

/// Joints a pose turns (`Hinge::ALL`), each of which the AI turns.
pub(crate) const POSE_JOINTS: usize = 16;
/// The most joints the AI turns: every joint a pose turns, then each foot's
/// toes, the lead foot's first, for a fighter whose feet bend at them
/// (`Materials::fighter_toes`).
pub(crate) const ACTION_SIZE: usize = POSE_JOINTS + 2;
/// Steps of the world for each action: the AI acts 30 times a second, as
/// DeepMimic's controllers do (Peng et al. 2018).
pub(crate) const STEPS_PER_ACTION: usize = 2;
/// Hips lower than this, in body heights above the floor, have fallen.
pub(crate) const FALLEN_HIPS: f64 = 0.30;
/// The trunk leaning further than this, in radians, has fallen.
pub(crate) const FALLEN_LEAN: f64 = 1.1;
/// Body heights to metres.
pub(crate) const METRES: f64 = 1.75;

/// How the AI practises in pairs (`pairs.rs`), and what its actions are paid
/// and charged past what its moves are for (`one_ai::task_reward`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Practice {
    /// What a run's pairs draw their starts, their players and their moves
    /// from: runs with other seeds practise from other draws, so a comparison
    /// can repeat a run.
    pub seed: u64,
    /// A try ends after this many seconds, if it has not ended before: a time
    /// limit, not a failure (`Ended::TimeUp`).
    pub max_try: Option<f64>,
    /// The one AI also sees the action it chose last
    /// (`one_ai::free_observation`), as walking robots' AIs do (Rudin et
    /// al. 2022 and most since): knowing what it last commanded, it can keep
    /// its next command smooth.
    pub last_action: bool,
    /// The one AI in pairs: its critics also see what its actor does not,
    /// after all the actor sees (`World::critic_inputs`): how hard the floor
    /// pushes each foot, and where the other fighter's hips and fists are,
    /// how far it leans, and the move it makes. Critics that see the whole
    /// state judge better, while the actor still plays from what it can
    /// sense (Pinto et al. 2017, "Asymmetric Actor Critic for Image-Based
    /// Robot Learning", arXiv 1710.06542); the reviews of 2026-12-08 found
    /// that the critics saw no more than the AI, the other fighter's fists
    /// and the floor's push on the feet unseen by either. Training alone
    /// reads them: the game's AI never sees them.
    pub critic_inputs: bool,
    /// Pairs practising fight on after a fall, as the game does
    /// (`pairs.rs`): the fall ends the fallen fighter's run of actions as a
    /// failure, and its AI goes on from there, getting it up; the other
    /// fights on; only the time limit (`max_try`, 20 s if none)
    /// or the world's sides start both again. Practice that started both
    /// again at every fall never showed the AI a fighter getting up or a
    /// fight going on after one, and two thirds of the AI's falls in random
    /// fights came after a fight's first (run 2 trained on, 2026-12-06).
    pub fight_on: bool,
    /// For the one AI in pairs, what each blow taken costs an action's
    /// reward (`ai_fighters::AiPractice::blow_cost`): that times the blow's
    /// speed over a hard punch's, 9 m/s; 0 for none. A fighter then keeps
    /// its guard for what it is for, not to look like the recordings.
    pub blow_cost: f64,
    /// For the one AI in pairs, what its muscles' work costs an action's
    /// reward (`World::muscle_effort`): that times how hard its muscles
    /// worked over the action, 0 at rest to 1 with all of them pulling
    /// their hardest; 0 for none. People move the cheapest way that does
    /// the job, which is much of why their motion looks as it does: walking
    /// learned with no examples came out natural with such a cost (Yu, Turk
    /// and Liu 2018; energy-optimal musculoskeletal walking, 2023), and the
    /// user chose it in place of the style judge on 2026-12-06.
    pub effort_cost: f64,
    /// For the one AI in pairs, how long after a punch's key its muscles'
    /// work costs nothing, in seconds (`effort_cost` priced the punch too,
    /// and the AI learned to punch late and softly: run effort_only, the
    /// jab landing 300 ms after its key where it had landed at 167); a fixed
    /// time from the key, not the punch's whole length, so that holding a
    /// fist out does not keep the work free. The user's idea, 2026-12-06.
    pub punch_effort_free: f64,
    /// For the one AI in pairs, what a punch landing on the head is paid
    /// once more, on the action it lands, by how hard and how soon
    /// (`one_ai::hard_hit_share`): a hit at 9 m/s within 0.35 s of its key
    /// is paid all of it, one at 3 m/s a ninth; 0 for none. Before, a soft
    /// hit was paid nearly as much as a hard one (0.69 against 0.86 an
    /// action for 3.4 and 6.5 m/s), and the punches pushed the fist out
    /// slowly, landing at 3 to 4 m/s. The user's wish, 2026-12-06: punches
    /// as fast and as strong as they can be.
    pub hard_hit_pay: f64,
    /// For the one AI in pairs, a punch paid by what it does: up to this,
    /// once, as it first lands on the head, by how hard and how soon after
    /// its key (`one_ai::landing_share`, in full by 0.2 s), and a quarter of
    /// what its landing was paid more as its fist comes back to the guard,
    /// by how soon after the landing (`one_ai::back_share`). While it goes
    /// out, until it lands and for at most `one_ai::PUNCH_LATE` after its
    /// key, each action is
    /// paid for its fist coming to the jaw as before (which draws the
    /// fighters into reach: without it they kept 0.29 body heights more room
    /// than two fighters stand at, run landpay5); from then on, as standing
    /// in the guard is. 0 pays a punch as before, each action after its
    /// fist first came within `HIT_DISTANCE` of the jaw, landed or not,
    /// until the fist came back: the AIs left their fists out and touched
    /// slowly, which paid half as much as the hardest hit on every action
    /// (runs free15, shake15, joints15: the jab's fist never back at its
    /// guard, joints15's landing 467 ms after its key). The user's
    /// direction, 2026-12-07 ("Yes, fix the pay"), as boxing AIs are paid
    /// for each hit's damage as it lands (Won, Gopinath and Hodgins 2021;
    /// Zhu et al. 2023).
    pub landing_pay: f64,
    /// For the one AI in pairs, what its muscles switching on and off cost
    /// each action's reward: this times how far they changed how hard they
    /// are switched on over the action, step by step, weighed by each
    /// joint's strength (`World::muscle_force_rate`: 1 for every muscle
    /// switched fully on or off once), the punching arm's free while its
    /// punch is under way; 0 for none. Building force fast costs a person
    /// far more energy than holding it (van der Zee and Kuo 2021: at high
    /// frequencies, 40% of what cyclic contractions cost, the calcium pumped
    /// each time a muscle switches on; Doke and Kuo 2007), so people do not
    /// flick their muscles on and off; the engine's muscles cost nothing to
    /// switch, and in random fights the one AI's aims shook its trunk 70
    /// times as much as the recorded person's, the body held still 1
    /// (`print_punch_reach_and_shake`, `print_still_shake`). The user's
    /// direction, 2026-12-07: give the body a person's limits and let the AI
    /// find a person's ways.
    pub force_rate_cost: f64,
    /// For the one AI in pairs, whether its other arm and its head still
    /// pay for their work while a punch's work is free
    /// (`punch_effort_free`), only the punching arm, the trunk and the legs
    /// that drive the punch going free (1 for yes, 0 for the whole body
    /// free, as before). With the whole body free after any punch key, and
    /// practice's players pressing a punch key about every 0.6 s, the work
    /// was free half the time or more, and after one jab key the rear hand
    /// punched too in 6 of 8 presses (run smooth5s, `print_ai_reaction`;
    /// the user saw both hands strike at one key, 2026-12-08).
    pub punch_effort_others: f64,
    /// For the one AI in pairs, what a hand off its guard costs an action's
    /// reward: that times how far each hand that is not punching stands
    /// from where its guard holds it beyond `ai_fighters::GUARD_ROOM`, in
    /// metres, summed over both hands and averaged over the action's steps
    /// (`World::guard_off`); 0 for none. Nothing paid for a guard and the
    /// work of holding the hands up cost, and the user found the hands "all
    /// over the place" standing and walking (2026-12-08): "it's okay if
    /// it's a bit out of place".
    pub guard_cost: f64,
    /// For the one AI in pairs, what a punch no key asked for costs an
    /// action's reward: that times how straight each arm stands past
    /// `ai_fighters::UNASKED_REACH` of its length (0 there, 1 straight)
    /// while it has no punch of its own under way, or straightens again
    /// after bending back within its own punch, summed over the arms and
    /// averaged over the action's steps; 0 for none. The user's rule
    /// (2026-12-08): "If I click once one punch or one cross, it should
    /// punch with correlated arm one time"; after one cross key run punch5
    /// straightened the rear arm twice on 6 of 8 presses, and a step in
    /// straightened it on 4 of 8.
    pub unasked_punch_cost: f64,
    /// For the one AI in pairs, what a proper punch is paid, once: that
    /// times how fast its fist went and how soon after its key it came to
    /// full reach or landed (`one_ai::landing_share`), and how level with the
    /// other's jaw its fist was, whether or not it landed; 0 for none. With
    /// it, nothing is paid for a punch's fist coming nearer the jaw, which a
    /// fighter could earn by stepping or lunging in. The user's wish
    /// (2026-12-08): the AI should land fast, accurate, hard punches, but a
    /// key pressed out of reach should still throw a proper punch, not
    /// close the distance by itself: "I want the players to make decision to
    /// move in for the appropriate distance by themselves".
    pub proper_punch_pay: f64,
}

/// How near the punching hand's knuckles come to the target, in metres,
/// for the punch to have hit it: about where the knuckles meet the skin of
/// the jaw, whose bone lies a centimetre or so under the skin.
pub(crate) const HIT_DISTANCE: f64 = 0.06;
/// How far apart two fighters' hips stand at the most, in body heights, for a
/// punch to be paid for its fist coming nearer the other's jaw (`World::judge`):
/// about as far as the punches reach (1.0 m). Paid out to 1.09 m as well (0.62),
/// the jab reached for what lay beyond, and its fighter fell 1.4 times a
/// minute under quick random presses, mostly jabbing, where it had fallen
/// 0.22 times.
pub(crate) const PUNCH_REACHES: f64 = 0.57;

/// The moves a fighter makes, in the order of `MOVES`, each with a recording
/// of a person making it (`recording`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    /// Standing still in a fighting stance, its guard up
    /// (`src/recorded/stand.csv`): what a fighter does when asked for nothing.
    Stand,
    /// Stepping forward in a fighting stance (ACCAD, `src/recorded/advance.csv`).
    Advance,
    /// Stepping back in a fighting stance, 2.9 m in 7.7 s
    /// (`src/recorded/retreat.csv`).
    Retreat,
    /// A jab with the lead hand, stepping in, from the guard back to the
    /// guard in 1.7 s (`src/recorded/jab.csv`): a strike (`is_strike`).
    Jab,
    /// A cross with the rear hand, from the guard back to the guard in
    /// 1.77 s (`src/recorded/cross.csv`): a strike (`is_strike`).
    Cross,
}

impl Clip {
    pub fn name(self) -> &'static str {
        match self {
            Clip::Stand => "stand",
            Clip::Advance => "advance",
            Clip::Retreat => "retreat",
            Clip::Jab => "jab",
            Clip::Cross => "cross",
        }
    }

    /// Where the move stands in `MOVES`.
    pub fn index(self) -> usize {
        self as usize
    }

    /// A punch: thrown once from the guard and back to it, where the other
    /// moves go on for as long as they are held.
    pub fn is_strike(self) -> bool {
        matches!(self, Clip::Jab | Clip::Cross)
    }

    /// The move's recording, read once and shared by every fighter.
    pub(crate) fn recording(self) -> &'static Recording {
        static RECORDINGS: std::sync::OnceLock<[Recording; MOVES.len()]> =
            std::sync::OnceLock::new();
        &RECORDINGS.get_or_init(|| {
            [
                Recording::parse(include_str!("../recorded/stand.csv")),
                Recording::parse(include_str!("../recorded/advance.csv")),
                Recording::parse(include_str!("../recorded/retreat.csv")),
                Recording::parse(include_str!("../recorded/jab.csv")),
                Recording::parse(include_str!("../recorded/cross.csv")),
            ]
        })[self.index()]
    }

    /// The part of the take in which the person keeps doing the move, in
    /// seconds: each take begins with them standing still in the stance and
    /// ends with them stopping (read from the takes: hips height and speed,
    /// trunk lean, knees, feet apart, the guard). Stepping forward and back
    /// were cut and played 1.5 times as fast on 2026-12-05
    /// (`tools/motion/edit_timing.py`, the user's direction: leave out where
    /// the person stops and stands up, and step as fast as trained boxers): the
    /// advance stops at 3.2 s, and so does the retreat.
    #[cfg(test)]
    pub(crate) fn held(self) -> (f64, f64) {
        match self {
            Clip::Advance => (0.5, 3.167),
            Clip::Retreat => (0.267, 2.533),
            // The stance held: every moment alike.
            Clip::Stand => (0.5, 3.5),
            // A punch, guard to guard: the whole take.
            Clip::Jab | Clip::Cross => (0.0, self.recording().duration()),
        }
    }

    /// The recording laid on `stance` within the fighter's joints' ranges
    /// (`laid_within_ranges`) and read as a fighter built in it is read
    /// (`read_pose`) at each thirtieth of a second from its start, worked
    /// out once: the style judge's examples (`one_ai::amp_reference`).
    pub(crate) fn readings(self, stance: Stance) -> &'static [Reading] {
        static READINGS: [std::sync::OnceLock<[Vec<Reading>; MOVES.len()]>; 2] =
            [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
        &READINGS[stance.index()].get_or_init(|| {
            MOVES.map(|clip| {
                let recording = clip.recording();
                moments_between(0.0, recording.duration())
                    .into_iter()
                    .map(|seconds| {
                        read_pose(&laid_within_ranges(recording, seconds, stance), stance)
                    })
                    .collect()
            })
        })[self.index()]
    }
}

/// `recording`'s pose at `seconds` laid on `stance` (`Recording::pose_at`)
/// and brought within every joint's range (`fighter::hinge_range`): the
/// part of the pose that sets a joint past its range moved just far enough.
/// A recording laid on the boxer's stance
/// asked the rear hip to swing the thigh back past its range on 21% of
/// stepping forward, by up to 12 degrees, the rear ankle down by up to 13
/// in the jab, and the head back by up to 14 in the cross
/// (`print_recording_ranges`): the style judge was shown poses the fighter
/// cannot make, partly from flattening a turned-out rear leg into a side
/// view, where the recorded person's rear knee even bent backward, up to 17
/// degrees in the jab. The parts moved: the lower back's, the chest's, the
/// neck's and the head's leans for their joints, each turning what it
/// carries with it, and a foot's pitch for the ankle, each turned the least
/// either way that does; a fist toward the stance's guard for the shoulder,
/// elbow and wrist; and a foot's ball toward where the stance stands it
/// from the hips for the hip and the knee.
pub(crate) fn laid_within_ranges(
    recording: &Recording,
    seconds: f64,
    stance: Stance,
) -> profile::Pose {
    let stood = stance.pose();
    within_ranges(recording.pose_at(seconds, &stood), &stood)
}

/// `pose` with every joint brought within its range, as
/// `laid_within_ranges` says, toward `stood`.
fn within_ranges(pose: profile::Pose, stood: &profile::Pose) -> profile::Pose {
    use profile::{Joints, Pose};
    let straight = Joints::of(&profile::upright()).directions();
    let past = |pose: &Pose, hinge: Hinge| {
        let turn = wrap_angle(Joints::of(pose).directions().turn(hinge) - straight.turn(hinge));
        let (low, high) = super::fighter::hinge_range(hinge);
        (low - turn).max(turn - high).max(0.0)
    };
    let guard = |side: usize| {
        let held = Joints::of(stood).shoulder[side];
        (stood.fists[side].0 - held.0, stood.fists[side].1 - held.1)
    };
    // `pose` with the part that turns `hinge` turned `by` radians, for a
    // joint a single angle turns: a trunk's or neck's lean, which carries
    // what lies beyond it, and a foot's pitch.
    let turned = |pose: &Pose, hinge: Hinge, by: f64| {
        let mut out = *pose;
        let field = match hinge {
            Hinge::Back => 0,
            Hinge::Mid => 1,
            Hinge::Neck => 2,
            Hinge::Head => 3,
            Hinge::Ankle(side) => {
                out.feet[side.index()].pitch += by;
                return out;
            }
            _ => return out,
        };
        for (at, value) in [
            &mut out.lumbar,
            &mut out.thorax,
            &mut out.neck,
            &mut out.head,
        ]
        .into_iter()
        .enumerate()
        {
            if at >= field {
                *value += by;
            }
        }
        out
    };
    // `pose` with `hinge`'s part moved `share` of the way to where the
    // stance holds it, for a joint its fist or its foot's place turns.
    let moved = |pose: &Pose, hinge: Hinge, share: f64| {
        let mut out = *pose;
        match hinge {
            Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head | Hinge::Ankle(_) => {}
            Hinge::Shoulder(side) | Hinge::Elbow(side) | Hinge::Wrist(side) => {
                let s = side.index();
                let shoulder = Joints::of(pose).shoulder[s];
                let (along, up) = guard(s);
                let wanted = (shoulder.0 + along, shoulder.1 + up);
                out.fists[s] = (
                    pose.fists[s].0 + share * (wanted.0 - pose.fists[s].0),
                    pose.fists[s].1 + share * (wanted.1 - pose.fists[s].1),
                );
            }
            Hinge::Hip(side) | Hinge::Knee(side) => {
                let s = side.index();
                let ball = stood.feet[s].ball;
                let wanted = (
                    pose.hips.0 + ball.0 - stood.hips.0,
                    pose.hips.1 + ball.1 - stood.hips.1,
                );
                let now = pose.feet[s].ball;
                out.feet[s].ball = (
                    now.0 + share * (wanted.0 - now.0),
                    now.1 + share * (wanted.1 - now.1),
                );
            }
        }
        out
    };
    let mut pose = pose;
    // A joint brought in may push one before it out again (a foot moved in
    // for the hip turns the ankle): three passes.
    for _ in 0..3 {
        for &hinge in &Hinge::ALL {
            if past(&pose, hinge) <= 0.0 {
                continue;
            }
            if matches!(
                hinge,
                Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head | Hinge::Ankle(_)
            ) {
                // Turned the least either way that brings it within its
                // range: outward a half degree at a time, then finer.
                let step = 0.5f64.to_radians();
                let found = (1..=180).find_map(|k| {
                    [1.0, -1.0].into_iter().find_map(|way| {
                        let by = way * step * f64::from(k);
                        (past(&turned(&pose, hinge, by), hinge) <= 0.0).then_some(by)
                    })
                });
                if let Some(by) = found {
                    let (mut within, mut beyond) = (by, by - by.signum() * step);
                    for _ in 0..16 {
                        let middle = 0.5 * (within + beyond);
                        if past(&turned(&pose, hinge, middle), hinge) > 0.0 {
                            beyond = middle;
                        } else {
                            within = middle;
                        }
                    }
                    pose = turned(&pose, hinge, within);
                }
                continue;
            }
            if past(&moved(&pose, hinge, 1.0), hinge) > 0.0 {
                pose = moved(&pose, hinge, 1.0);
                continue;
            }
            let (mut within, mut beyond) = (1.0, 0.0);
            for _ in 0..24 {
                let share = 0.5 * (within + beyond);
                if past(&moved(&pose, hinge, share), hinge) > 0.0 {
                    beyond = share;
                } else {
                    within = share;
                }
            }
            pose = moved(&pose, hinge, within);
        }
    }
    pose
}

/// Each thirtieth of a second from `from` to `to`, in seconds.
pub(crate) fn moments_between(from: f64, to: f64) -> Vec<f64> {
    let first = libm::ceil(from * 30.0 - 1e-9).max(0.0) as u32;
    (first..)
        .map(|frame| f64::from(frame) / 30.0)
        .take_while(|&seconds| seconds <= to + 1e-9)
        .collect()
}

/// Which thirtieth of a second `seconds` is (`Clip::readings`).
#[cfg(test)]
pub(crate) fn frame_of(seconds: f64) -> usize {
    libm::round(seconds * 30.0).max(0.0) as usize
}

/// Why a fighter's try ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Fell,
    TimeUp,
}

/// What came of the fighters' actions, one fighter after another
/// (`PairVecEnv::wait`).
pub struct Stepped {
    /// What each sees now, for its next action: from its new start if its
    /// try ended, in its new move if its move changed.
    pub seen: Vec<f32>,
    /// What each saw as its action ended, in the move that played it, for
    /// judging that action (the same as `seen` but where the try ended or
    /// the move changed): a move that handed over, or a try cut off by its
    /// time limit, is judged as if it went on.
    pub seen_after: Vec<f32>,
    pub rewards: Vec<f32>,
    pub ended: Vec<Option<Ended>>,
    /// The move each makes now, for its next action.
    pub clips: Vec<Clip>,
    /// What each did over its action, for the judge of how a person moves
    /// (`one_ai::amp_features`).
    pub amp: Vec<f32>,
    /// Whether each fighter took the action it was given (`Practice::fight_on`:
    /// one down or getting up takes none, and nothing of its step is to be
    /// learned from).
    pub acted: Vec<bool>,
    /// Whether a blow landed by each fighter or on it within
    /// `ai_fighters::BLOW_HOLD` of its action's end, what it did then not
    /// to be set before the judge.
    pub blows: Vec<bool>,
}

/// The `Materials` a training fighter is built with: as the game has them,
/// then `settings` (each `name=value`, as `--set` takes them).
pub fn ai_materials(settings: &[String]) -> Materials {
    let mut materials = Materials {
        // As the game plays it: each substep's soft work worked out once
        // for its passes, the same to the last bit and faster.
        reuse_soft_work: true,
        ..Materials::default()
    };
    for setting in settings {
        let (name, value) = setting
            .split_once('=')
            .unwrap_or_else(|| panic!("a setting is name=value, not `{setting}`"));
        materials
            .set(name, value)
            .unwrap_or_else(|error| panic!("{error}"));
    }
    materials
}

/// Which way a joint's muscles turn it, in plain words: first the way a
/// pose's turn of it is negative, then positive (`fighter::hinge_range`).
#[cfg(test)]
fn hinge_ways(hinge: Hinge) -> [&'static str; 2] {
    match hinge {
        Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head => ["forward", "back"],
        Hinge::Shoulder(_) => ["arm back", "arm forward"],
        Hinge::Elbow(_) => ["straightening", "bending"],
        Hinge::Wrist(_) => ["one way", "the other way"],
        Hinge::Hip(_) => ["thigh back", "thigh forward"],
        Hinge::Knee(_) => ["bending", "straightening"],
        Hinge::Ankle(_) => ["toes down", "toes up"],
    }
}

/// A joint's name in plain words.
#[cfg(test)]
fn hinge_name(hinge: Hinge) -> String {
    let side = |side: Side| if side == Side::Lead { "lead" } else { "rear" };
    match hinge {
        Hinge::Back => "lower back".to_string(),
        Hinge::Mid => "middle back".to_string(),
        Hinge::Neck => "neck".to_string(),
        Hinge::Head => "head".to_string(),
        Hinge::Shoulder(s) => format!("{} shoulder", side(s)),
        Hinge::Elbow(s) => format!("{} elbow", side(s)),
        Hinge::Wrist(s) => format!("{} wrist", side(s)),
        Hinge::Hip(s) => format!("{} hip", side(s)),
        Hinge::Knee(s) => format!("{} knee", side(s)),
        Hinge::Ankle(s) => format!("{} ankle", side(s)),
    }
}

/// The name of the joint at `place` among those the AI turns
/// (`ACTION_SIZE`): a pose's joints, in `Hinge::ALL`'s order, then the lead
/// foot's toes and the rear's.
#[cfg(test)]
pub(super) fn place_name(place: usize) -> String {
    match Hinge::ALL.get(place) {
        Some(&hinge) => hinge_name(hinge),
        None => format!("{} toes", ["lead", "rear"][(place - POSE_JOINTS).min(1)]),
    }
}

/// Which way the joint at `place` turns, in plain words: first the way its
/// turn is negative, then positive (`hinge_ways`).
#[cfg(test)]
pub(super) fn place_ways(place: usize) -> [&'static str; 2] {
    match Hinge::ALL.get(place) {
        Some(&hinge) => hinge_ways(hinge),
        None => ["curled down", "bent up"],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Joints;

    /// Each move stands in `MOVES` where its number says, which the AI sees it
    /// by (`one_ai::move_inputs`) and `tools/motion/one_ai.py` reads it by.
    #[test]
    fn each_move_has_its_place_in_the_list() {
        for (place, clip) in MOVES.into_iter().enumerate() {
            assert_eq!(clip.index(), place, "{clip:?}");
        }
    }

    /// How far from the fighter's guard a move may hold its back, neck, or
    /// head over half of it, in radians
    /// (`no_move_holds_the_spine_far_from_the_guard`): the moves hold them
    /// within 0.05.
    const MOST_HELD_LEAN: f64 = 0.15;

    /// A move leans the trunk and the neck as the person's leaned since its
    /// first frame (`Recording::pose_at`), so that frame must stand for the
    /// person's guard: over half of each move the back, the neck, and the
    /// head stay near the fighter's guard. The stepping-back take's first
    /// 0.04 s held a neck marker that jumped 8 cm in a frame, and from there
    /// the whole move asked the fighter's neck 0.28 rad back. (The limbs move
    /// by where the feet and fists go, and the moves hold the knees and the
    /// shoulders up to 0.34 rad from the guard over half of them.) A punch,
    /// cut since 2026-12-05 to begin where the punch begins, is mostly the
    /// punch, and the recorded cross tilts the head back about 0.25 rad
    /// through most of it: a punch is held to it at its first and last
    /// moments instead, which stand in the guard.
    #[test]
    fn no_move_holds_the_spine_far_from_the_guard() {
        for clip in MOVES {
            let recording = clip.recording();
            let stance = profile::square_stance();
            let poses: Vec<Reading> = (0..)
                .map(|frame| f64::from(frame) / 30.0)
                .take_while(|&seconds| seconds <= recording.duration())
                .map(|seconds| read_pose(&recording.pose_at(seconds, &stance), Stance::Square))
                .collect();
            for (place, hinge) in Hinge::ALL.iter().enumerate() {
                if !matches!(hinge, Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head) {
                    continue;
                }
                if clip.is_strike() {
                    for (moment, pose) in [("first", &poses[0]), ("last", &poses[poses.len() - 1])]
                    {
                        let turn = pose.turns[place];
                        assert!(
                            turn.abs() < MOST_HELD_LEAN,
                            "{clip:?}: the {} is turned {turn:+.3} rad from the guard at its {moment} moment",
                            hinge_name(*hinge)
                        );
                    }
                    continue;
                }
                let mut turns: Vec<f64> = poses.iter().map(|pose| pose.turns[place]).collect();
                turns.sort_by(f64::total_cmp);
                let middle = turns[turns.len() / 2];
                assert!(
                    middle.abs() < MOST_HELD_LEAN,
                    "{clip:?}: the {} is turned {middle:+.3} rad from the guard over half the move",
                    hinge_name(*hinge)
                );
            }
        }
    }

    /// Prints, for each move, how often its recording
    /// asks a joint for more than the fighter's joint turns
    /// (`fighter::hinge_range`), over its held part, and by how much at the
    /// most: where the body's ranges, not the AI, stop the fighter from
    /// doing what the recorded person did (`cargo test --release --lib
    /// print_recording_ranges -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints where the recordings ask more than the joints turn; run with --ignored --nocapture"]
    fn print_recording_ranges() {
        for stance in stances_to_print() {
            println!("Laid on the {stance:?} stance:");
            print_recording_ranges_on(stance);
        }
    }

    /// The stances a print names in `RP_STANCE` (`square`, `boxer`), both
    /// if it names none.
    fn stances_to_print() -> Vec<Stance> {
        match std::env::var("RP_STANCE").ok().as_deref() {
            Some("square") => vec![Stance::Square],
            Some("boxer") => vec![Stance::Boxer],
            _ => Stance::ALL.to_vec(),
        }
    }

    fn print_recording_ranges_on(stance: Stance) {
        let straight = Joints::of(&profile::upright()).directions();
        let laid_on = stance.pose();
        for clip in MOVES {
            let (from, to) = clip.held();
            let recording = clip.recording();
            let mut past = [[0u32; 2]; POSE_JOINTS];
            let mut most = [[0.0f64; 2]; POSE_JOINTS];
            // The same of the poses brought within the ranges, as the style
            // judge is shown them (`laid_within_ranges`).
            let mut fitted_past = 0u32;
            let mut fitted_most = 0.0f64;
            let mut moments = 0u32;
            let mut seconds = from;
            while seconds <= to {
                let asked = Joints::of(&recording.pose_at(seconds, &laid_on)).directions();
                let fitted =
                    Joints::of(&super::laid_within_ranges(recording, seconds, stance)).directions();
                for (place, &hinge) in Hinge::ALL.iter().enumerate() {
                    let turn = wrap_angle(asked.turn(hinge) - straight.turn(hinge));
                    let (low, high) = super::super::fighter::hinge_range(hinge);
                    for (way, over) in [low - turn, turn - high].into_iter().enumerate() {
                        if over > 0.0 {
                            past[place][way] += 1;
                            most[place][way] = most[place][way].max(over);
                        }
                    }
                    let turn = wrap_angle(fitted.turn(hinge) - straight.turn(hinge));
                    let over = (low - turn).max(turn - high);
                    if over > 1e-6 {
                        fitted_past += 1;
                        fitted_most = fitted_most.max(over);
                    }
                }
                moments += 1;
                seconds += 1.0 / 30.0;
            }
            println!("{}, its held part {from:.2}-{to:.2} s:", clip.name());
            let mut any = false;
            for place in 0..POSE_JOINTS {
                for way in 0..2 {
                    if past[place][way] == 0 {
                        continue;
                    }
                    any = true;
                    println!(
                        "  {} asked {} past its range on {:.0}% of the moments, by up to {:.0} deg",
                        place_name(place),
                        place_ways(place)[way],
                        100.0 * f64::from(past[place][way]) / f64::from(moments),
                        most[place][way].to_degrees()
                    );
                }
            }
            if !any {
                println!("  every joint asked within its range");
            }
            if fitted_past == 0 {
                println!("  as the judge is shown it, every joint within its range");
            } else {
                println!(
                    "  as the judge is shown it, still past a range {fitted_past} times, by up to {:.1} deg",
                    fitted_most.to_degrees()
                );
            }
            // The ankles, which are asked the most: how far up the stance
            // already turns each, how far the move's poses turn it, and how
            // far the recorded person's own ankle was turned, by the angle
            // between their shin and the line from heel to ball (a right
            // angle with the foot flat under an upright shin, give or take
            // how the markers sit on the foot).
            let stood = Joints::of(&laid_on).directions();
            for side in Side::BOTH {
                let s = side.index();
                let hinge = Hinge::Ankle(side);
                let stance_turn = wrap_angle(stood.turn(hinge) - straight.turn(hinge));
                let (mut least, mut most_up) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut person_least, mut person_most) = (f64::INFINITY, f64::NEG_INFINITY);
                let mut seconds = from;
                while seconds <= to {
                    let asked = Joints::of(&recording.pose_at(seconds, &laid_on)).directions();
                    let turn = wrap_angle(asked.turn(hinge) - straight.turn(hinge));
                    least = least.min(turn);
                    most_up = most_up.max(turn);
                    let frame = recording.frame_at(seconds);
                    let shin = (
                        frame.knee[s].0 - frame.ankle[s].0,
                        frame.knee[s].1 - frame.ankle[s].1,
                    );
                    let foot = (
                        frame.ball[s].0 - frame.heel[s].0,
                        frame.ball[s].1 - frame.heel[s].1,
                    );
                    let between = libm::acos(
                        (shin.0 * foot.0 + shin.1 * foot.1)
                            / (libm::hypot(shin.0, shin.1) * libm::hypot(foot.0, foot.1)).max(1e-9),
                    );
                    let up = std::f64::consts::FRAC_PI_2 - between;
                    person_least = person_least.min(up);
                    person_most = person_most.max(up);
                    seconds += 1.0 / 30.0;
                }
                println!(
                    "  {}: the stance turns it {:+.0} deg up; the move's poses {:+.0} to {:+.0}; \
                     the recorded person's own {:+.0} to {:+.0} (the fighter's turns up {:.0} at the most)",
                    hinge_name(hinge),
                    stance_turn.to_degrees(),
                    least.to_degrees(),
                    most_up.to_degrees(),
                    person_least.to_degrees(),
                    person_most.to_degrees(),
                    super::super::fighter::hinge_range(hinge).1.to_degrees(),
                );
            }
        }
    }
}
