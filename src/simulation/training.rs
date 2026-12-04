//! A side-view fighter for a movement AI to learn on: one fighter alone, its
//! moves set from outside thirty times a second, and what it is doing read
//! back as numbers. `src/bin/train_env.rs` plays many of these on all cores
//! for `tools/motion/train.py`, which trains the AI.
//!
//! The AI learns as DeepMimic's controllers do (Peng, Abbeel, Levine and van
//! de Panne 2018, https://xbpeng.github.io/projects/DeepMimic/): a recorded
//! move gives the pose to follow at each moment, the AI adds a turn to each
//! joint's aim on top of it, the muscles follow as they follow any move, and
//! the reward says how close the body came to the recording: its joints'
//! turns and their speeds, its fists and feet, and its hips. The fighter's
//! own hold on its hips is off (`carry_strength` 0 unless `assist` says
//! otherwise) and so are its catching steps (`Mover::driven`), so what keeps
//! it up is the AI's. An episode ends when the fighter falls, or when the
//! recording runs out; practising (`Practice`), it starts at a moment of
//! the recording chosen at random and also ends once the fighter strays
//! from it.
//!
//! Its feet grip the floor by how hard the floor bears them
//! (`Materials::feet_grip_by_floor`). The game's fighters grip by the weight
//! the hold on their hips gives back to their feet, and with the hold off
//! that is none: each foot gripped by its own leg's weight, 85 N, a third of
//! what a shoe on a dry floor grips with under the weight the floor bore, and
//! the first AI trained so learned to skate, its feet sliding 1.5 to 1.8 m
//! while they stood on the floor in the 6.4 s recording (`Feet`, which
//! `train.py --play` prints). What else the engine may hold the AI back by
//! is read out the same way: its muscles' strength (`Strength`), and the
//! sides of its world, which nothing passes and which stood 1.9 m ahead of
//! it in the game's world (`Walls`, `TRAINING_WIDTH`).

use super::fighter::{create_side_fighter_in, Rig};
use super::mover::{Driven, Frame};
use super::stance::{FOOT_FRICTION, FOOT_LIFT_MARGIN};
use super::*;
use crate::profile::{self, Hinge, Joints, Place, Side};
use crate::recorded::Recording;

/// Joints a pose turns (`Hinge::ALL`), each of which the AI turns past the
/// recorded pose.
const POSE_JOINTS: usize = 16;
/// The most joints the AI turns: every joint a pose turns, then each foot's
/// toes, the lead foot's first, for a fighter whose feet bend at them
/// (`Materials::fighter_toes`, `Env::action_size`).
pub const ACTION_SIZE: usize = POSE_JOINTS + 2;
/// What a fighter with no toes sees each time it acts (`Env::observation`);
/// one with toes sees their turns and speeds besides
/// (`Env::observation_size`).
pub const OBSERVATION_SIZE: usize = 63;
/// Steps of the world for each action: the AI acts 30 times a second, as
/// DeepMimic's controllers do.
const STEPS_PER_ACTION: usize = 2;
/// How far an action of 1 turns a joint past the recorded pose, in radians.
const ACTION_SCALE: f64 = 0.5;
/// Hips lower than this, in body heights above the floor, have fallen.
const FALLEN_HIPS: f64 = 0.30;
/// The trunk leaning further than this, in radians, has fallen.
const FALLEN_LEAN: f64 = 1.1;
/// How wide a training fighter's world is, in pixels: four of the game's
/// (`SCENARIO_WIDTH`, 4.0 m), 16 m, with the fighter about its middle
/// (`Env::new`), so it has 7.9 m ahead and 8.0 m behind. In the game's world
/// it had 1.9 m ahead: the first AI to walk on real grip met the right side
/// 3.4 s in, 1.45 m forward, and fell back off it at 5.5 s, the "invisible
/// wall" the user saw in its film; in this world the same AI stayed up all
/// 6.4 s and walked 1.82 m (`Walls`). Standing 666 px from the left side,
/// as in the game's world, it had 2.0 m behind, and the first AI to step
/// back, along a recording going 2.9 m back, met the left side 3.5 s in.
pub const TRAINING_WIDTH: f64 = 4.0 * crate::scenarios::SCENARIO_WIDTH;
/// Body heights to metres, for the reward's distances.
const METRES: f64 = 1.75;
/// The shortest try a random start leaves before the recording ends, in
/// seconds (`start_moments`).
const SHORTEST_TRY: f64 = 1.5;
/// The share of the body's weight a foot bears for its slide to count as
/// slipping under the body (`Feet::slid_loaded_cm`): a quarter, half of
/// what each foot bears standing still.
const LOADED_SHARE: f64 = 0.25;

/// How the AI practises beyond following the recording from its start,
/// as DeepMimic's controllers do (Peng et al. 2018, section 6): each try
/// starting somewhere along the recording (its reference state
/// initialisation), so the AI practises its later parts as often as its
/// first, and a try ending once the fighter strays from it (early
/// termination; DeepMimic ends one at a fall, and later trackers when the
/// body strays half a metre from the recording, as Luo et al.'s do), so
/// standing still and copying the joints' turns no longer pays: done so,
/// the first AIs on real grip walked 1.0 to 1.8 m of the recording's 3.45,
/// while three quarters of the reward a step needs no walking at all.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Practice {
    /// Each try starts at a moment of the recording chosen at random among
    /// those where the person stands nearest the fighter's stance
    /// (`start_moments`): the fighter cannot be put into a recorded pose
    /// mid-step, as DeepMimic puts its character, without rebuilding its
    /// flesh, so it starts in its stance where the recording nearly is.
    pub random_starts: bool,
    /// A try ends once the hips are this far, in metres, from where the
    /// recording puts them, ahead or behind.
    pub stray_limit: Option<f64>,
    /// Every try starts at this moment of the recording, in seconds, over
    /// `random_starts`: to test an AI from each start moment in turn
    /// (`train.py --evaluate`).
    pub start_at: Option<f64>,
    /// Which random start moments a run's fighters draw: runs with other
    /// seeds practise from other draws, so a comparison can repeat a run.
    pub seed: u64,
    /// Start more tries just before where tries fail: each start moment is
    /// drawn as often as tries going on from it fell or strayed before the
    /// next one, with a floor for the moments that go well (BeyondMimic,
    /// Liao et al. 2025, https://arxiv.org/abs/2508.08241: without it 3 of
    /// its 4 motions never learned their hardest part; GMT and EGM do the
    /// same). `VecEnv` keeps the failure averages.
    pub adaptive_starts: bool,
    /// The fighter also sees the target poses `LOOKAHEAD` seconds ahead,
    /// not only the next one (GMT, Chen et al. 2025,
    /// https://arxiv.org/abs/2506.14770: the next frame alone gave 9-13%
    /// more position error than poses up to 2 s ahead), so it can shift its
    /// weight before a step.
    pub lookahead: bool,
    /// The stray limit tightens toward this, in metres, as the move is
    /// learned, from `stray_limit` at the start: loose while the AI can do
    /// little, so its first tries are not all wasted, and tight once it can
    /// (GMT's 0.6 to 0.25 m; ASAP's and KungfuBot's 1.5 to 0.3 m). `VecEnv`
    /// tightens it while few tries stray and loosens it back when many do.
    pub stray_tighten_to: Option<f64>,
    /// A move reaching the end of its held part goes on from its nearest
    /// moment in that part (`Clip::held`), as the playground plays a held
    /// move, rather than ending the try there.
    pub loops: bool,
    /// The moves a try may start in and change among, by `Clip::index`;
    /// none means the fighter's own move alone.
    pub clips: [bool; Clip::COUNT],
    /// Change moves as a player would, every this many seconds on average
    /// (each hold 0.15 s plus a random wait, exponential): to a move drawn
    /// from `clips`, at once, from its moment nearest the way the fighter
    /// stands (`Env::switch_to_nearest`), as the playground changes moves.
    /// Each AI then learns to take over from what the others hand it: one
    /// that learned only to begin from a still stance fell when it took
    /// over a fighter in the middle of a step.
    pub switch_every: Option<f64>,
    /// A try that loops ends after this many seconds, if it has not fallen
    /// or strayed: a time limit, not a failure (`Ended::TimeUp`).
    pub max_try: Option<f64>,
    /// One try only: once it ends, the fighter stands where it ended and
    /// plays no more (`VecEnv::scoring`).
    pub once: bool,
    /// The share of the practice's holds that are long, `LONG_HOLD` times
    /// `switch_every` on average (`Practice::switch_every`): a player also
    /// holds a move for many seconds, which holds of 1.5 s on average alone
    /// almost never practised (one in 37 lasted 5 s), and the AIs trained so
    /// followed their moves worse from a still start to the end of their held
    /// parts (the advance kept up 74% of the way, where it kept up 93%).
    pub long_holds: f64,
}

/// How much longer a long hold of a move is on average than
/// `Practice::switch_every` (`Practice::long_holds`).
const LONG_HOLD: f64 = 4.0;

/// The shortest hold of a move when practising changes
/// (`Practice::switch_every`), in seconds: a quick tap.
const SHORTEST_HOLD: f64 = 0.15;

/// How long a player holds a move, in seconds, `mean` on average: a quick
/// tap and then a wait drawn from an exponential, `uniform` a random number
/// from 0 up to 1. The training's practice (`Practice::switch_every`) and
/// the checks' random player (`play::Presses`) press alike.
pub fn hold_seconds(mean: f64, uniform: f64) -> f64 {
    SHORTEST_HOLD - (mean - SHORTEST_HOLD).max(0.0) * libm::log(1.0 - uniform)
}

/// How far ahead the fighter sees the target poses, in seconds, with
/// `Practice::lookahead`: each the 16 joints' turns and where the hips
/// should be against where they are.
const LOOKAHEAD: [f64; 3] = [0.2, 0.5, 1.0];

/// How fast a start moment's failure average follows its tries, and the
/// share of starts drawn evenly whatever the failures
/// (`Practice::adaptive_starts`): faster than BeyondMimic's 0.999 a try,
/// since a run here makes far fewer tries.
const FAILURE_RATE: f64 = 0.05;
const EVEN_STARTS: f64 = 0.25;

/// How the stray limit follows the share of tries that strayed
/// (`Practice::stray_tighten_to`): tightened by 2% at each try's end while
/// fewer than 15% strayed of late, loosened while more than 40% did, the
/// share followed at 2% a try.
const TIGHTEN: f64 = 0.98;
const STRAY_FEW: f64 = 0.15;
const STRAY_MANY: f64 = 0.40;
const STRAY_SHARE_RATE: f64 = 0.02;

/// The recorded moves the AI can learn to follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    /// Stepping forward in a fighting stance (ACCAD, `src/recorded/advance.csv`).
    Advance,
    /// Stepping back in a fighting stance, 2.9 m in 7.7 s
    /// (`src/recorded/retreat.csv`).
    Retreat,
    /// Bouncing in place in a fighting stance, 7.5 s
    /// (`src/recorded/bounce.csv`).
    Bounce,
    /// Standing still in a fighting stance, its guard up (`src/recorded/stand.csv`:
    /// the stance held, what the playground does when no key is held).
    Stand,
    /// A jab with the lead hand, stepping in, from the guard back to the
    /// guard in 1.7 s (`src/recorded/jab.csv`): a strike (`is_strike`).
    Jab,
    /// A cross with the rear hand, from the guard back to the guard in
    /// 1.77 s (`src/recorded/cross.csv`): a strike (`is_strike`).
    Cross,
}

impl Clip {
    /// How many moves there are.
    pub const COUNT: usize = 6;

    /// Every move, in the order their AIs are kept (`index`).
    pub const ALL: [Clip; Clip::COUNT] = [
        Clip::Advance,
        Clip::Retreat,
        Clip::Bounce,
        Clip::Stand,
        Clip::Jab,
        Clip::Cross,
    ];

    pub fn named(name: &str) -> Option<Clip> {
        Clip::ALL.into_iter().find(|clip| clip.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Clip::Advance => "advance",
            Clip::Retreat => "retreat",
            Clip::Bounce => "bounce",
            Clip::Stand => "stand",
            Clip::Jab => "jab",
            Clip::Cross => "cross",
        }
    }

    /// Where the move stands in `ALL`.
    pub fn index(self) -> usize {
        match self {
            Clip::Advance => 0,
            Clip::Retreat => 1,
            Clip::Bounce => 2,
            Clip::Stand => 3,
            Clip::Jab => 4,
            Clip::Cross => 5,
        }
    }

    /// A punch: thrown once from its start, the guard, and played out to
    /// the guard again before any other move, as a punch once thrown cannot
    /// be called back; held, it is thrown again (`Env::practise_change`,
    /// `play::Playground::act`). The other moves go on for as long as they
    /// are held, from whichever of their moments fits the fighter.
    pub fn is_strike(self) -> bool {
        matches!(self, Clip::Jab | Clip::Cross)
    }

    /// The move's recording, read once and shared by every fighter.
    fn recording(self) -> &'static Recording {
        static RECORDINGS: std::sync::OnceLock<[Recording; Clip::COUNT]> =
            std::sync::OnceLock::new();
        &RECORDINGS.get_or_init(|| {
            [
                Recording::parse(include_str!("../recorded/advance.csv")),
                Recording::parse(include_str!("../recorded/retreat.csv")),
                Recording::parse(include_str!("../recorded/bounce.csv")),
                Recording::parse(include_str!("../recorded/stand.csv")),
                Recording::parse(include_str!("../recorded/jab.csv")),
                Recording::parse(include_str!("../recorded/cross.csv")),
            ]
        })[self.index()]
    }

    /// The moments a try may start at (`start_moments`), worked out once: a
    /// strike's only at its start, the guard before the punch.
    fn starts(self) -> &'static [f64] {
        static STARTS: std::sync::OnceLock<[Vec<f64>; Clip::COUNT]> = std::sync::OnceLock::new();
        &STARTS.get_or_init(|| {
            Clip::ALL.map(|clip| {
                if clip.is_strike() {
                    return vec![0.0];
                }
                start_moments(clip.recording(), clip.held().1)
                    .into_iter()
                    .map(|(seconds, _)| seconds)
                    .collect()
            })
        })[self.index()]
    }

    /// The part of the take a held move keeps going in, in seconds: once it
    /// reaches the second moment it goes on from the moment between the
    /// first and a second before the second whose pose is nearest the
    /// fighter's (`Env::switch_to_nearest`), and a move changed to begins
    /// anywhere before the second. Each take begins with the person standing
    /// still in the stance, which a move may begin from, and ends with them
    /// stopping, which a held move must not reach (`take_ends`, read from
    /// the takes: hips height and speed, trunk lean, knees, feet apart, the
    /// guard): the advance pauses from 5.0 s and at 6.25 s the person stands
    /// up and drops the guard, the fighter copying it before it fell; the
    /// retreat stops stepping at 6.0 s; the bounce calms down from 6.5 s.
    /// Each second moment is a moment of both feet down and slow, which
    /// earlier moments of the take match (the advance's 4.0 and 2.25 s, the
    /// retreat's 4.0 s, the bounce's peaks at 2.75 and 4.75 s).
    pub fn held(self) -> (f64, f64) {
        match self {
            Clip::Advance => (1.0, 5.0),
            Clip::Retreat => (1.6, 5.0),
            Clip::Bounce => (0.6, 6.0),
            // The stance held: every moment alike, any loops into any.
            Clip::Stand => (0.5, 3.5),
            // A punch, guard to guard: the whole take, thrown again from its
            // start (`loop_point`).
            Clip::Jab | Clip::Cross => (0.0, self.recording().duration()),
        }
    }
}

/// How far before the end of a move's held part (`Clip::held`) the moment
/// it goes on from may lie, in seconds: so that it does not jump back again
/// at once.
const HELD_MARGIN: f64 = 1.0;

/// How much a difference in the hips' speed counts against a moment to go
/// on from (`Env::go_to_nearest`), per (body height a second) squared: a
/// metre a second (0.57 body heights a second) counts about as much as a
/// pose 1.3 radians off in all (`pose_distance`).
const SPEED_WEIGHT: f64 = 4.0;

/// How far back a held move goes at the end of its held part
/// (`Clip::loop_point`), in seconds: about one step of the walks. Gone back
/// at least 2 s, the held forward move fell every time at the same moment of
/// its second time round (the take at 4.43 s, 3.2 s after going back, 14
/// times in 4 minutes, `play_check --hold-move`): the practice seldom holds a
/// move that long, while a loop of one step comes round in every hold that
/// reaches the end.
const SHORTEST_LOOP: f64 = 0.7;
/// How long the path a fighter follows takes to come back to it along the
/// floor, in seconds (`Env::step`): a fighter keeping 3% ahead of a
/// recording at 0.6 m/s stays about 4 cm off it.
const PATH_FOLLOW: f64 = 2.0;
const LONGEST_LOOP: f64 = 1.5;

impl Clip {
    /// Where a held move goes on from once it reaches the end of its held
    /// part (`Env::loop_back`), in seconds: the moment
    /// `SHORTEST_LOOP` to `LONGEST_LOOP` before the end whose pose and hips' speed are nearest
    /// the end's, as motion matching would pick them (`pose_distance`,
    /// `SPEED_WEIGHT`), worked out once.
    pub fn loop_point(self) -> f64 {
        static POINTS: std::sync::OnceLock<[f64; Clip::COUNT]> = std::sync::OnceLock::new();
        POINTS.get_or_init(|| {
            Clip::ALL.map(|clip| {
                // A punch held is thrown again, from the guard it began in.
                if clip.is_strike() {
                    return clip.held().0;
                }
                let readings = clip.readings();
                let (from, end) = clip.held();
                let speed = |frame: usize| {
                    let frame = frame.min(readings.len() - 2);
                    (
                        (readings[frame + 1].hips.0 - readings[frame].hips.0) * 30.0,
                        (readings[frame + 1].hips.1 - readings[frame].hips.1) * 30.0,
                    )
                };
                let last = frame_of(end);
                let mut nearest = (f64::MAX, from);
                for seconds in moments_between((end - LONGEST_LOOP).max(from), end - SHORTEST_LOOP)
                {
                    let frame = frame_of(seconds);
                    let (a, b) = (speed(last), speed(frame));
                    let off = pose_distance(&readings[last], &readings[frame])
                        + SPEED_WEIGHT * ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2));
                    if off < nearest.0 {
                        nearest = (off, seconds);
                    }
                }
                nearest.1
            })
        })[self.index()]
    }

    /// The recording read as the fighter is read (`read_pose`) at each
    /// thirtieth of a second from its start, worked out once: what changing
    /// moves compares the fighter with.
    fn readings(self) -> &'static [Reading] {
        static READINGS: std::sync::OnceLock<[Vec<Reading>; Clip::COUNT]> =
            std::sync::OnceLock::new();
        &READINGS.get_or_init(|| {
            Clip::ALL.map(|clip| {
                let recording = clip.recording();
                let stance = profile::stance();
                moments_between(0.0, recording.duration())
                    .into_iter()
                    .map(|seconds| read_pose(&recording.pose_at(seconds, &stance)))
                    .collect()
            })
        })[self.index()]
    }
}

/// Each thirtieth of a second from `from` to `to`, in seconds.
fn moments_between(from: f64, to: f64) -> Vec<f64> {
    let first = libm::ceil(from * 30.0 - 1e-9).max(0.0) as u32;
    (first..)
        .map(|frame| f64::from(frame) / 30.0)
        .take_while(|&seconds| seconds <= to + 1e-9)
        .collect()
}

/// Which thirtieth of a second `seconds` is (`Clip::readings`).
fn frame_of(seconds: f64) -> usize {
    libm::round(seconds * 30.0).max(0.0) as usize
}

/// Why an episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Fell,
    TimeUp,
    /// The hips strayed past `Practice::stray_limit` from the recording's.
    Strayed,
}

/// The moments a try may start at (`Practice::random_starts`): the
/// recording's start, and each moment whose joints stand nearest the
/// stance there, a least of how far its joints' turns are from the
/// stance's among the lowest quarter of the recording's, at least a third
/// of a second after the last, and `SHORTEST_TRY` before `end` (the end of
/// the part a held move keeps going in, `Clip::held`). The quarter is of
/// the whole recording but its last `SHORTEST_TRY`, so that the moments are
/// those of the whole take that lie before `end`.
pub(crate) fn start_moments(recording: &Recording, end: f64) -> Vec<(f64, f64)> {
    let stance = profile::stance();
    let last = recording.duration() - SHORTEST_TRY;
    let latest = end.min(recording.duration()) - SHORTEST_TRY;
    let times: Vec<f64> = (0..)
        .map(|frame| f64::from(frame) / 30.0)
        .take_while(|&seconds| seconds <= last)
        .collect();
    let off: Vec<f64> = times
        .iter()
        .map(|&seconds| {
            read_pose(&recording.pose_at(seconds, &stance))
                .turns
                .iter()
                .map(|turn| turn * turn)
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut sorted = off.clone();
    sorted.sort_by(f64::total_cmp);
    let low = sorted.get(sorted.len() / 4).copied().unwrap_or(0.0);
    let mut moments = vec![(0.0, 0.0)];
    for k in 1..times.len().saturating_sub(1) {
        let least = off[k] <= off[k - 1] && off[k] <= off[k + 1];
        let apart = times[k] - moments.last().map_or(0.0, |moment| moment.0) >= 1.0 / 3.0;
        if least && apart && off[k] <= low && times[k] <= latest + 1e-9 {
            moments.push((times[k], off[k]));
        }
    }
    moments
}

/// What one action did: what the AI sees now, the reward for it, and
/// whether the episode ended.
#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub reward: f32,
    pub ended: Option<Ended>,
    /// Which start moment the try began at (an index into the start
    /// moments, 0 for the recording's start) and how far into the
    /// recording it is now, in seconds: where a try that ended failed.
    pub start: usize,
    pub at: f64,
}

/// How a try went, from where it started to its end, for scoring an AI
/// (`train.py`'s scoring plays one try from each start moment of each move).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TryStats {
    pub clip: Clip,
    /// The moment of the recording it started at, in seconds.
    pub start: f64,
    pub ended: Ended,
    /// How long it lasted, in seconds, and its reward a step on average
    /// (the tracking score).
    pub seconds: f64,
    pub reward: f64,
    /// How far the fighter went, forward or back, by its bones' middles,
    /// and how far the recording's hips go from the moment the try started
    /// at to the end of its move's held part (`Clip::held`), in metres: how
    /// far a try that keeps up all the way goes.
    pub went: f64,
    pub recording_went: f64,
    /// How far its feet slid on the floor bearing at least a quarter of the
    /// body's weight, in centimetres (`Feet::slid_loaded_cm`, both feet).
    pub slipped_cm: f64,
    /// How long a try from its start moment to the end of its move's held
    /// part lasts, in seconds: as long as a try that stays up can.
    pub possible: f64,
}

impl TryStats {
    /// One line, as `train_env`'s `T` command gives it: the move, start,
    /// how it ended, then seconds, reward a step, went, the recording's
    /// way, slip and the seconds possible, spaces between.
    pub fn line(&self) -> String {
        format!(
            "{} {:.4} {} {:.4} {:.5} {:.4} {:.4} {:.2} {:.4}",
            self.clip.name(),
            self.start,
            match self.ended {
                Ended::Fell => "fell",
                Ended::TimeUp => "time_up",
                Ended::Strayed => "strayed",
            },
            self.seconds,
            self.reward,
            self.went,
            self.recording_went,
            self.slipped_cm,
            self.possible
        )
    }
}

/// What the fighter's feet did on the floor over an episode, for the tools
/// that print it (`Env::feet`): how far each slid while it stood on the
/// floor and moved while off it, and, over the steps it stood, how hard the
/// floor bore it, the most the engine let it push across (its grip,
/// `World::solve_foot_holds`), and how hard it pushed across. A shoe on a
/// dry floor grips with about 0.6 of the weight on it (`FOOT_FRICTION`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Feet {
    /// Each foot, the lead's first, in centimetres: how far its ends slid
    /// while they stood on the floor, and moved while off it, the two ends'
    /// paths averaged.
    pub slid_cm: [f64; 2],
    pub moved_cm: [f64; 2],
    /// How much of that slide the foot made bearing at least
    /// `LOADED_SHARE` of the body's weight, in centimetres: a foot slipping
    /// under the body, rather than drawn lightly along the floor, as a
    /// boxer's shuffle draws it.
    pub slid_loaded_cm: [f64; 2],
    /// Summed over the steps it stood on the floor, in newtons: the floor's
    /// push up on it, its grip, and its push across.
    pub floor_push: [f64; 2],
    pub grip: [f64; 2],
    pub across: [f64; 2],
    /// The steps it stood on the floor, and of those, the steps it pushed
    /// across as hard as its grip let it.
    pub standing: [u32; 2],
    pub at_grip: [u32; 2],
    /// How much of the floor's push up its heel took, and its toes, summed
    /// over the steps it stood, in newtons (its ball took the rest): none
    /// for the toes of a foot that has none (`toes.rs`). And the steps the
    /// floor bore its heel at all.
    pub heel_push: [f64; 2],
    pub toes_push: [f64; 2],
    pub heel_down: [u32; 2],
}

impl Feet {
    /// One line a foot: how far it slid and moved, and, over its steps on
    /// the floor, the floor's push up, its grip against what a shoe on a dry
    /// floor would grip with, and how often it pushed across at its grip.
    pub fn lines(&self) -> Vec<String> {
        (0..2)
            .map(|side| {
                let steps = f64::from(self.standing[side].max(1));
                let push = self.floor_push[side] / steps;
                let grip = self.grip[side] / steps;
                format!(
                    "{} foot: slid {:.1} cm standing on the floor ({:.1} cm of it bearing at \
                     least {:.0}% of the body's weight), moved {:.1} cm off it; standing ({} \
                     steps) the floor bore it with {:.0} N, the engine let it grip with {:.0} N \
                     ({:.2} of that; a shoe on a dry floor grips with at least {FOOT_FRICTION}), \
                     it pushed across with {:.0} N, at its grip on {:.0}% of the steps{}",
                    ["lead", "rear"][side],
                    self.slid_cm[side],
                    self.slid_loaded_cm[side],
                    100.0 * LOADED_SHARE,
                    self.moved_cm[side],
                    self.standing[side],
                    push,
                    grip,
                    grip / push.max(1e-9),
                    self.across[side] / steps,
                    100.0 * f64::from(self.at_grip[side]) / steps,
                    format!(
                        "; of the floor's push its heel took {:.0} N (borne on {:.0}% of the steps){}",
                        self.heel_push[side] / steps,
                        100.0 * f64::from(self.heel_down[side]) / steps,
                        if self.toes_push[side] > 0.0 {
                            format!(" and its toes {:.0} N", self.toes_push[side] / steps)
                        } else {
                            String::new()
                        }
                    ),
                )
            })
            .collect()
    }
}

/// How often each of the fighter's joints pulled with all its muscles'
/// strength over an episode, for the tools that print it (`Env::strength`):
/// a joint that needed more than its muscles have is where the muscles, not
/// the AI, set the limit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strength {
    /// For each joint the AI turns, in `Hinge::ALL`'s order and then the
    /// toes (`place_name`), the world's steps whose last substep it pulled
    /// at its full strength each way: first the way a turn of it is
    /// negative, then positive (`place_ways`); and the steps counted.
    pub at_full: [[u32; 2]; ACTION_SIZE],
    pub steps: u32,
}

impl Strength {
    /// The joints that pulled at full strength on at least one step in a
    /// hundred, the most often first, as a share of the steps, and which
    /// way.
    pub fn line(&self) -> String {
        let steps = f64::from(self.steps.max(1));
        let share = |count: u32| 100.0 * f64::from(count) / steps;
        let mut strained: Vec<(f64, String)> = (0..ACTION_SIZE)
            .zip(self.at_full)
            .filter(|(_, ways)| share(ways[0] + ways[1]) >= 1.0)
            .map(|(place, ways)| {
                let names = place_ways(place);
                let each: Vec<String> = (0..2)
                    .filter(|&way| ways[way] > 0)
                    .map(|way| format!("{} {:.0}%", names[way], share(ways[way])))
                    .collect();
                (
                    share(ways[0] + ways[1]),
                    format!(
                        "{} {:.0}% ({})",
                        place_name(place),
                        share(ways[0] + ways[1]),
                        each.join(", ")
                    ),
                )
            })
            .collect();
        strained.sort_by(|a, b| b.0.total_cmp(&a.0));
        if strained.is_empty() {
            return "no joint pulled at its full strength".to_string();
        }
        let listed: Vec<String> = strained.into_iter().map(|(_, text)| text).collect();
        format!(
            "joints at their full strength, share of the steps: {}",
            listed.join(", ")
        )
    }
}

/// When the fighter met the sides of its world over an episode, for the
/// tools that print it (`Env::walls`): nothing passes them
/// (`World::constrain_to_world`), so a fighter walking into one is stopped
/// as by a wall no one can see. The game's world, 1280 px (4.0 m) wide, had
/// the training fighter stand 1.9 m from its right side, while the recording
/// it learned to follow walks 3.45 m forward (`TRAINING_WIDTH`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Walls {
    /// The world's steps on which some of the fighter's flesh or bones
    /// stood at a side, and when the first began, in seconds.
    pub steps: u32,
    pub first: Option<f64>,
}

impl Walls {
    pub fn line(&self) -> String {
        match self.first {
            Some(first) => format!(
                "met the world's side on {} steps, the first at {first:.1} s",
                self.steps
            ),
            None => "never met the world's sides".to_string(),
        }
    }
}

/// Everything the read-outs found over an episode, a line each: each foot,
/// the joints at full strength, and the world's sides.
pub fn report_lines(feet: &Feet, strength: &Strength, walls: &Walls) -> Vec<String> {
    let mut lines = feet.lines();
    lines.push(strength.line());
    lines.push(walls.line());
    lines
}

/// Which way a joint's muscles turn it, in plain words: first the way a
/// pose's turn of it is negative, then positive (`fighter::hinge_range`).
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
fn place_name(place: usize) -> String {
    match Hinge::ALL.get(place) {
        Some(&hinge) => hinge_name(hinge),
        None => format!("{} toes", ["lead", "rear"][(place - POSE_JOINTS).min(1)]),
    }
}

/// Which way the joint at `place` turns, in plain words: first the way its
/// turn is negative, then positive (`hinge_ways`).
fn place_ways(place: usize) -> [&'static str; 2] {
    match Hinge::ALL.get(place) {
        Some(&hinge) => hinge_ways(hinge),
        None => ["curled down", "bent up"],
    }
}

/// How the body stood, read the same way from the world and from a pose:
/// each joint's turn (a pose's joints, then the toes, which no pose turns),
/// and where its hips, fists, and feet are.
#[derive(Clone, Copy, Debug)]
struct Reading {
    turns: [f64; ACTION_SIZE],
    hips: Place,
    fists: [Place; 2],
    feet: [Place; 2],
}

/// One fighter learning to follow a recorded move.
#[derive(Clone)]
pub struct Env {
    start: World,
    world: World,
    /// The move it follows (its recording, `Clip::recording`).
    clip: Clip,
    /// Seconds into the recording.
    time: f64,
    /// The recording's length, in seconds, which the AI sees how far into
    /// it is against.
    seconds: f64,
    /// How the world and the recording read as the episode began, which
    /// every later reading is measured from, so that where a bone's end lies
    /// against a figure's joint does not count against the AI.
    first_body: Reading,
    first_pose: Reading,
    /// The last readings, for speeds.
    last_body: Reading,
    last_pose: Reading,
    /// What the feet did on the floor this episode, and over the last
    /// episode that ended; how often its joints pulled at full strength; and
    /// when it met the world's sides.
    feet: Feet,
    last_feet: Feet,
    strength: Strength,
    last_strength: Strength,
    walls: Walls,
    last_walls: Walls,
    /// How wide its world is, in pixels: nothing passes its sides.
    width: f64,
    /// How it practises, when this try started, in seconds into the
    /// recording, and the random numbers that pick the next start and move
    /// (xorshift).
    practice: Practice,
    start_time: f64,
    /// Which start moment this try began at (an index into the move's
    /// `Clip::starts`), and how likely each is to be drawn next
    /// (`Practice::adaptive_starts`; `VecEnv` sets them; empty draws
    /// evenly).
    start_index: usize,
    start_weights: Vec<f64>,
    random: u64,
    /// Seconds left before the practice's player changes moves
    /// (`Practice::switch_every`).
    hold_left: f64,
    /// This try so far: the move and moment it started at, how long it has
    /// lasted, its rewards, and where the fighter's bones' middle stood as
    /// it began, in metres (`bones_middle`); and the last try that ended.
    try_clip: Clip,
    try_start: f64,
    try_seconds: f64,
    try_reward: f64,
    try_steps: u32,
    try_from: f64,
    last_try: Option<TryStats>,
    /// Its one try is over (`Practice::once`): it plays no more.
    stopped: bool,
    /// How fast its hips moved over the last action, in body heights a
    /// second, along and up; and how its last change of move fitted it.
    hips_speed: (f64, f64),
    last_match: Option<Match>,
    /// How its joints moved over all its play, never reset (`JointUse`);
    /// the turns asked and held two actions back, the last action, and the
    /// actions so far in this try.
    joint_use: JointUse,
    turns_before: [[f64; ACTION_SIZE]; 2],
    last_action: [f64; ACTION_SIZE],
    try_actions: u32,
    /// The action begun whose steps of the world are not all played yet
    /// (`begin_action`, `step_world`).
    playing: Option<Playing>,
}

/// An action begun and not yet played out: the turns it asked for past the
/// recorded pose for the moment it plays to, and its steps of the world
/// played so far.
#[derive(Clone, Copy, Debug)]
struct Playing {
    turns: [f64; ACTION_SIZE],
    pose: profile::Pose,
    ahead: f64,
    steps: usize,
}

/// How each joint the AI turns moved over all of a fighter's play, for the
/// checks (`play_check --joints`), each in `Hinge::ALL`'s order and then the
/// toes (`place_name`): the world's
/// steps it stood at an end of its range (within 0.02 rad) and those its
/// muscles pulled with all their strength, each way (the way a pose's turn
/// of it is negative first, `hinge_ways`); and over its actions, how much
/// its turn wobbled from one to the next (the sum of squares of its second
/// difference, radians), how much the recorded person's turn did over the
/// same moments, and how much the AI's action changed (the sum of squares,
/// in radians of aim).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointUse {
    /// Whether the fighter's feet bend at their toes, the last two joints
    /// listed.
    pub toes: bool,
    pub steps: u32,
    pub at_stop: [[u32; 2]; ACTION_SIZE],
    pub at_full: [[u32; 2]; ACTION_SIZE],
    pub actions: u32,
    pub wobble: [f64; ACTION_SIZE],
    pub recorded_wobble: [f64; ACTION_SIZE],
    pub action_change: [f64; ACTION_SIZE],
}

impl JointUse {
    /// The two summed.
    pub fn add(&mut self, other: &JointUse) {
        self.toes |= other.toes;
        self.steps += other.steps;
        self.actions += other.actions;
        for place in 0..ACTION_SIZE {
            for way in 0..2 {
                self.at_stop[place][way] += other.at_stop[place][way];
                self.at_full[place][way] += other.at_full[place][way];
            }
            self.wobble[place] += other.wobble[place];
            self.recorded_wobble[place] += other.recorded_wobble[place];
            self.action_change[place] += other.action_change[place];
        }
    }

    /// A line a joint: at its range's ends and at full strength, each way,
    /// as shares of the steps; its wobble against the recording's, and the
    /// AI's action changing, each the root mean square between actions, in
    /// degrees.
    pub fn lines(&self) -> Vec<String> {
        let steps = f64::from(self.steps.max(1));
        let actions = f64::from(self.actions.max(1));
        let rms = |sum: f64| (sum / actions).sqrt().to_degrees();
        let joints = if self.toes { ACTION_SIZE } else { POSE_JOINTS };
        (0..joints)
            .map(|place| {
                let ways = place_ways(place);
                let share = |count: u32| 100.0 * f64::from(count) / steps;
                format!(
                    "{:<15} at its range's end: {} {:.1}%, {} {:.1}%; at full strength: {} {:.1}%, {} {:.1}%; \
                     wobble {:.2} deg (the recording's {:.2}); the AI's aim changing {:.2} deg",
                    place_name(place),
                    ways[0],
                    share(self.at_stop[place][0]),
                    ways[1],
                    share(self.at_stop[place][1]),
                    ways[0],
                    share(self.at_full[place][0]),
                    ways[1],
                    share(self.at_full[place][1]),
                    rms(self.wobble[place]),
                    rms(self.recorded_wobble[place]),
                    rms(self.action_change[place]),
                )
            })
            .collect()
    }
}

/// How the moment a change of move went on from fitted the fighter
/// (`Env::switch_to_nearest`, `Env::last_match`): the move and moment, how
/// far its pose was from the fighter's (`pose_distance`), and how far the
/// fighter's hips' speed was from the recording's there, in metres a second,
/// with the two speeds along the floor (forward positive).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub clip: Clip,
    pub at: f64,
    pub distance: f64,
    pub speed_gap: f64,
    pub hips_speed: f64,
    pub recorded_speed: f64,
}

impl Env {
    /// One fighter built in its stance and settled with its hips held, as the
    /// game builds one, then `assist` of that hold left on (0 for none), in
    /// a world `width` pixels wide (`TRAINING_WIDTH`; the fighter stands as
    /// far from the world's middle as the game's world has it, 26 px to the
    /// right of it, so 666 px from the left side in the game's). `settings`
    /// (each `name=value`, as `--set` takes them) change its `Materials`
    /// before it is built.
    pub fn new(clip: Clip, assist: f64, settings: &[String], width: f64) -> Env {
        let mut materials = Materials {
            // As the game plays it: each substep's soft work worked out once
            // for its passes, the same to the last bit and faster.
            reuse_soft_work: true,
            // Its feet grip by how hard the floor bears them: with the hold
            // on the hips off, the weight it gives back to the feet, which
            // they grip by otherwise, is none, and they slid.
            feet_grip_by_floor: true,
            // As firmly as DeepMimic's ground grips: trained to the same
            // samples, an AI on a floor gripping with 0.6 of its push walked
            // 2.37 m of the recording's 3.45, its feet sliding 1.1 m each
            // while they stood, and one on 0.9 walked 3.21 m, its feet
            // sliding 0.3 and 0.7 m. The game's feet, gripping by the hold
            // on the hips, grip with 0.7 to 0.8 of the floor's push in
            // random fights.
            floor_grip: 0.9,
            // Its feet bend at the toes (`toes.rs`): on stiff feet, the AI
            // stepping forward stood its rear ankle at its toes-up stop on
            // a third of its steps. `fighter_toes=false` builds the game's
            // stiff feet, which the AIs trained before the toes play on.
            fighter_toes: true,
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
        // Where the game's world has it, about the middle of this one, so
        // that a wider world leaves as much room behind the fighter as ahead.
        let mut frame = crate::world_frame();
        frame.origin.x += (width - crate::scenarios::SCENARIO_WIDTH) / 2.0;
        let mut start = create_side_fighter_in(frame, materials);
        let dt = start.materials.fixed_dt;
        for _ in 0..60 {
            start.step(dt, &InputState::default(), width);
        }
        start.materials.carry_strength = assist;
        let start_has_toes = start.bodies[0]
            .fighter
            .as_ref()
            .is_some_and(|rig| rig.toes.is_some());
        let mut env = Env {
            world: start.clone(),
            start,
            clip,
            time: 0.0,
            seconds: clip.recording().duration(),
            first_body: Reading::zero(),
            first_pose: Reading::zero(),
            last_body: Reading::zero(),
            last_pose: Reading::zero(),
            feet: Feet::default(),
            last_feet: Feet::default(),
            strength: Strength::default(),
            last_strength: Strength::default(),
            walls: Walls::default(),
            last_walls: Walls::default(),
            width,
            practice: Practice::default(),
            start_time: 0.0,
            start_index: 0,
            start_weights: Vec::new(),
            random: 0x9E37_79B9_7F4A_7C15,
            hold_left: f64::INFINITY,
            try_clip: clip,
            try_start: 0.0,
            try_seconds: 0.0,
            try_reward: 0.0,
            try_steps: 0,
            try_from: 0.0,
            last_try: None,
            stopped: false,
            hips_speed: (0.0, 0.0),
            last_match: None,
            joint_use: JointUse {
                toes: start_has_toes,
                ..JointUse::default()
            },
            turns_before: [[0.0; ACTION_SIZE]; 2],
            last_action: [0.0; ACTION_SIZE],
            try_actions: 0,
            playing: None,
        };
        env.reset();
        env
    }

    /// How its joints moved over all its play (`JointUse`).
    pub fn joint_use(&self) -> &JointUse {
        &self.joint_use
    }

    /// The AI's last action, as each joint's turn past the recorded pose
    /// (radians), and each joint's turn as the fighter holds it now
    /// (`read_body`), both in `Hinge::ALL`'s order: for the checks that
    /// look at single moments (`play_check --hold`).
    pub fn last_action(&self) -> [f64; ACTION_SIZE] {
        self.last_action
    }

    pub fn held_turns(&self) -> [f64; ACTION_SIZE] {
        self.last_body.turns
    }

    /// How far the fighter's hips are behind where the recording's path
    /// has them now, in metres along the floor (ahead is negative, for a
    /// move forward; the path runs the move's way).
    pub fn lag(&self) -> f64 {
        let target = self.first_body.hips.0 + (self.last_pose.hips.0 - self.first_pose.hips.0);
        (target - self.last_body.hips.0) * METRES
    }

    /// The same fighter practising as `practice` says, its random starts
    /// drawn from `seed`.
    pub fn practising(mut self, practice: Practice, seed: u64) -> Env {
        self.practice = practice;
        self.random = 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.reset();
        self
    }

    /// A start moment drawn at random: as `start_weights` say, or evenly.
    fn draw_start(&mut self) -> usize {
        let count = self.clip.starts().len();
        if self.start_weights.len() != count {
            return (self.next_random() % count as u64) as usize;
        }
        let roll = (self.next_random() >> 11) as f64 / (1u64 << 53) as f64;
        let total: f64 = self.start_weights.iter().sum();
        let mut left = roll * total;
        for (index, weight) in self.start_weights.iter().enumerate() {
            left -= weight;
            if left < 0.0 {
                return index;
            }
        }
        count - 1
    }

    /// Whether the fighter's feet bend at their toes
    /// (`Materials::fighter_toes`).
    pub fn has_toes(&self) -> bool {
        self.joint_use.toes
    }

    /// How many joints the AI turns: a pose's, and the toes of a fighter
    /// that has them.
    pub fn action_size(&self) -> usize {
        POSE_JOINTS + if self.has_toes() { 2 } else { 0 }
    }

    /// How many numbers the fighter sees each time it acts: more with
    /// `Practice::lookahead`, and its toes' turns and speeds if it has
    /// toes.
    pub fn observation_size(&self) -> usize {
        OBSERVATION_SIZE
            + if self.practice.lookahead {
                LOOKAHEAD.len() * (POSE_JOINTS + 2)
            } else {
                0
            }
            + if self.has_toes() { 4 } else { 0 }
    }

    /// The next random number (xorshift64).
    fn next_random(&mut self) -> u64 {
        let mut x = self.random.max(1);
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.random = x;
        x
    }

    /// What the read-outs found this episode so far, a line each
    /// (`report_lines`).
    pub fn report(&self) -> Vec<String> {
        report_lines(&self.feet, &self.strength, &self.walls)
    }

    /// What the read-outs found over the last episode that ended.
    pub fn last_report(&self) -> Vec<String> {
        report_lines(&self.last_feet, &self.last_strength, &self.last_walls)
    }

    /// The moments of the recording a practice try may start at, in
    /// seconds (`start_moments`).
    pub fn start_moments(&self) -> &[f64] {
        self.clip.starts()
    }

    /// The last try that ended, how it went.
    pub fn last_try(&self) -> Option<TryStats> {
        self.last_try
    }

    /// A random number from 0 up to 1.
    fn uniform(&mut self) -> f64 {
        (self.next_random() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// How long the practice's player holds the next move, in seconds
    /// (`Practice::switch_every`, `hold_seconds`).
    fn draw_hold(&mut self) -> f64 {
        let mean = self.practice.switch_every.unwrap_or(1.0);
        let long = self.practice.long_holds > 0.0 && self.uniform() < self.practice.long_holds;
        let uniform = self.uniform();
        hold_seconds(if long { mean * LONG_HOLD } else { mean }, uniform)
    }

    /// The moves a try may start in and change among
    /// (`Practice::clips`): the fighter's own alone unless it says.
    fn allowed_clips(&self) -> Vec<Clip> {
        let allowed: Vec<Clip> = Clip::ALL
            .into_iter()
            .filter(|clip| self.practice.clips[clip.index()])
            .collect();
        if allowed.is_empty() {
            vec![self.clip]
        } else {
            allowed
        }
    }

    /// The practice's player: once its hold of the move is over, changes to
    /// another of `Practice::clips` at once, from its moment nearest the way
    /// the fighter stands (`Practice::switch_every`), a punch from its start
    /// and only once the punch it is throwing is back at the guard
    /// (`Clip::is_strike`), where a punch still held is thrown again. Gives
    /// what the fighter saw just before the change, for the move handing
    /// over: its AI's last action is judged by what came of it as if it
    /// went on.
    pub fn practise_change(&mut self) -> Option<Vec<f32>> {
        if self.practice.switch_every.is_none() {
            // With no player changing moves, a punch held in a loop is
            // thrown again once it is back at the guard.
            if self.practice.loops && self.strike_done() {
                let seen = self.observation();
                self.switch_to_nearest(self.clip, true);
                return Some(seen);
            }
            return None;
        }
        self.hold_left -= self.action_seconds();
        if self.clip.is_strike() {
            // A punch plays out to the guard whatever the player does; at
            // the guard, one still held is thrown again.
            if !self.strike_done() {
                return None;
            }
            if self.hold_left > 0.0 {
                let seen = self.observation();
                self.switch_to_nearest(self.clip, true);
                return Some(seen);
            }
        } else if self.hold_left > 0.0 {
            return None;
        }
        self.hold_left = self.draw_hold();
        let others: Vec<Clip> = self
            .allowed_clips()
            .into_iter()
            .filter(|&clip| clip != self.clip)
            .collect();
        if others.is_empty() {
            // Its own move alone: a punch is thrown again.
            if !self.strike_done() {
                return None;
            }
            let seen = self.observation();
            self.switch_to_nearest(self.clip, true);
            return Some(seen);
        }
        let seen = self.observation();
        let next = others[(self.next_random() % others.len() as u64) as usize];
        self.switch_to_nearest(next, false);
        Some(seen)
    }

    /// The move it follows now.
    pub fn clip(&self) -> Clip {
        self.clip
    }

    /// Its move is a punch that has come back to the guard: the end of its
    /// take (`Clip::is_strike`).
    pub fn strike_done(&self) -> bool {
        self.clip.is_strike() && self.time + 1e-9 >= self.clip.held().1
    }

    /// The world it moves in.
    pub fn world(&self) -> &World {
        &self.world
    }

    /// The world, to draw it between two steps (`World::blend_motion`,
    /// `World::restore_motion`) and nothing else: what is drawn must leave
    /// the world as it was.
    pub(crate) fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// How far into its recording it is, in seconds.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Where the fighter's hips are in its world, in pixels.
    pub fn hips_in_world(&self) -> Vec2 {
        let (rig, _) = self.rig();
        self.world.bones[rig.pelvis].b
    }

    /// How far forward of where it was built the fighter's hips are, in
    /// metres (back is negative).
    pub fn metres_forward(&self) -> f64 {
        self.read_body().hips.0 * METRES
    }

    /// Follows `clip` from here on without standing the fighter back in its
    /// stance: from the moment of the recording whose pose is nearest the
    /// way the fighter stands now (`pose_distance`; motion matching), among
    /// its start moments if `from_starts` (`start_moments`, where the AI
    /// learned to begin) or else any up to `HELD_MARGIN` before the end of
    /// its held part (`Clip::held`), its still beginning included, measured
    /// from where the fighter is. Gives that moment, in seconds.
    pub fn switch_to_nearest(&mut self, clip: Clip, from_starts: bool) -> f64 {
        let (_, end) = clip.held();
        // A punch is thrown from its start whatever the fighter is doing.
        let moments: Vec<f64> = if from_starts || clip.is_strike() {
            clip.starts().to_vec()
        } else {
            moments_between(0.0, end - HELD_MARGIN)
        };
        self.go_to_nearest(clip, &moments)
    }

    /// A held move at the end of its held part goes on from its loop point
    /// (`Clip::loop_point`), the path its hips, fists and feet are to follow
    /// going on from where it has reached rather than starting again from
    /// where the fighter stands: so nothing the AI sees jumps but the
    /// recording's next pose, which the loop point matches. Going on from the
    /// moment nearest the fighter's pose, as a change of move does, a held
    /// step went back about once a second, and right after each time the AI's
    /// aim for the legs changed 1.7 times as much as at other moments
    /// (`play_check --hold`).
    fn loop_back(&mut self) -> f64 {
        let at = self.clip.loop_point();
        let next = self.clip.readings()[frame_of(at)];
        // Where the path has the hips, fists and feet now, kept as the
        // anchor of the path from the loop point on.
        let on = |first: Place, pose: Place, first_pose: Place| {
            (
                first.0 + pose.0 - first_pose.0,
                first.1 + pose.1 - first_pose.1,
            )
        };
        let (first, pose, first_pose) = (self.first_body, self.last_pose, self.first_pose);
        self.first_body.hips = on(first.hips, pose.hips, first_pose.hips);
        for side in 0..2 {
            self.first_body.fists[side] =
                on(first.fists[side], pose.fists[side], first_pose.fists[side]);
            self.first_body.feet[side] =
                on(first.feet[side], pose.feet[side], first_pose.feet[side]);
        }
        self.first_pose = next;
        self.last_pose = next;
        self.time = at;
        self.start_time = at;
        at
    }

    /// Follows `clip` from whichever of `moments` (seconds, each a thirtieth
    /// of a second) has the pose nearest the fighter's, measured from there.
    fn go_to_nearest(&mut self, clip: Clip, moments: &[f64]) -> f64 {
        self.clip = clip;
        self.seconds = clip.recording().duration();
        let body = self.read_body();
        let readings = clip.readings();
        // The recording's hips' speed at a thirtieth of a second, in body
        // heights a second.
        let speed_at = |frame: usize| {
            let frame = frame.min(readings.len() - 2);
            (
                (readings[frame + 1].hips.0 - readings[frame].hips.0) * 30.0,
                (readings[frame + 1].hips.1 - readings[frame].hips.1) * 30.0,
            )
        };
        // The pose, and the hips' speed: a moment whose pose is near but whose
        // hips move a metre a second faster or slower than the fighter's
        // asks for what no body can do at once, and changes of move from such
        // moments ended in a fall ten times as often as those within a
        // quarter of a metre a second (`play_check`), as motion matching
        // compares the hips' speed as well as the pose (Clavet 2016;
        // Holden et al. 2020).
        let mut nearest = (f64::MAX, 0.0);
        for &seconds in moments {
            let frame = frame_of(seconds);
            let speed = speed_at(frame);
            let gap = (self.hips_speed.0 - speed.0).powi(2) + (self.hips_speed.1 - speed.1).powi(2);
            let off = pose_distance(&body, &readings[frame]) + SPEED_WEIGHT * gap;
            if off < nearest.0 {
                nearest = (off, seconds);
            }
        }
        let at = nearest.1;
        // How the moment chosen fits the way the fighter moves, for the
        // checks that look for why a change of move fails (`last_match`).
        let recorded = speed_at(frame_of(at));
        self.last_match = Some(Match {
            clip,
            at,
            distance: pose_distance(&body, &readings[frame_of(at)]),
            speed_gap: libm::hypot(
                self.hips_speed.0 - recorded.0,
                self.hips_speed.1 - recorded.1,
            ) * METRES,
            hips_speed: self.hips_speed.0 * METRES,
            recorded_speed: recorded.0 * METRES,
        });
        self.time = at;
        self.start_time = at;
        self.start_index = 0;
        self.first_body = body;
        self.first_pose = readings[frame_of(at)];
        self.try_actions = 0;
        self.last_pose = self.first_pose;
        at
    }

    /// How the last change of move fitted the fighter (`Match`).
    pub fn last_match(&self) -> Option<Match> {
        self.last_match
    }

    /// Notes whether any of the fighter's flesh or bones stood at a side of
    /// its world after the world's last step, `seconds` into the episode.
    fn log_walls(&mut self, seconds: f64) {
        let world = &self.world;
        let (low, high) = (
            WORLD_SIDE_MARGIN + 0.5,
            self.width - WORLD_SIDE_MARGIN - 0.5,
        );
        let at_side = |x: f64| x <= low || x >= high;
        let met = world.points.iter().any(|point| at_side(point.position.x))
            || world
                .bones
                .iter()
                .any(|bone| at_side(bone.a.x) || at_side(bone.b.x));
        if met {
            self.walls.steps += 1;
            self.walls.first.get_or_insert(seconds);
        }
    }

    /// Counts the joints that pulled at their full strength on the world's
    /// last step's last substep (`World::solve_joint_drives`).
    fn log_strength(&mut self) {
        let (rig, frame) = self.rig();
        let world = &self.world;
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        let toes = rig.toes.map(|toes| toes.joints);
        for (place, &index) in rig.hinges.iter().chain(toes.iter().flatten()).enumerate() {
            let joint = world.bone_joints[index];
            // At an end of its range, the same way round as the strength.
            if let Some(turn) = world.joint_turn(index) {
                let window_way = if turn <= joint.min_angle + 0.02 {
                    -1.0
                } else if turn >= joint.max_angle - 0.02 {
                    1.0
                } else {
                    0.0
                };
                if window_way != 0.0 {
                    let way = usize::from(-frame.facing * window_way > 0.0);
                    self.joint_use.at_stop[place][way] += 1;
                }
            }
            let limit =
                world.drive_limit(&joint) * h * world.muscle_strength(world.joint_body(&joint));
            if limit <= 0.0 {
                continue;
            }
            let (least, most) = joint.drive.bounds(limit);
            // A pose's turns are `-facing` times the window's
            // (`read_body`): a fighter facing right turning a joint with
            // positive torque in the window turns it the pose's negative way.
            let window_way = if joint.drive_impulse >= 0.99 * most && most > 0.0 {
                1.0
            } else if joint.drive_impulse <= 0.99 * least && least < 0.0 {
                -1.0
            } else {
                continue;
            };
            let way = usize::from(-frame.facing * window_way > 0.0);
            self.strength.at_full[place][way] += 1;
            self.joint_use.at_full[place][way] += 1;
        }
        self.strength.steps += 1;
        self.joint_use.steps += 1;
    }

    /// Each foot's ends, the lead's first, where they are and whether they
    /// stand on the floor, judged as `World::solve_foot_holds` judges it:
    /// its heel and its ball, which on a foot that bends at its toes lies
    /// past its bone's end (`FootHold::ball`).
    fn feet_ends(&self) -> [[(Vec2, bool); 2]; 2] {
        let (rig, _) = self.rig();
        let world = &self.world;
        let mut ends = [[(Vec2::default(), false); 2]; 2];
        for (side, ends) in ends.iter_mut().enumerate() {
            let bone = world.bones[rig.feet[side]];
            let floor = world.floor_y() - bone.sole.max(bone.radius.max(1.0)) - FOOT_LIFT_MARGIN;
            let hold = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[side]);
            let ball = hold.map_or(bone.b, |hold| hold.ball(bone.a, bone.b));
            let heel_rest = hold.map_or(0.0, |hold| hold.heel_rest);
            *ends = [
                (bone.a, bone.a.y >= floor - heel_rest),
                (ball, ball.y >= floor),
            ];
        }
        ends
    }

    /// Adds what the feet did over the world's last step, from where their
    /// ends stood before it (`Feet`).
    fn log_feet(&mut self, before: &[[(Vec2, bool); 2]; 2]) {
        let after = self.feet_ends();
        let (rig, _) = self.rig();
        let world = &self.world;
        let cm = world.mm_per_px() * 0.1;
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        // An impulse over the substep, in newtons.
        let newtons = world.newtons() * h;
        let weight = super::tissue::BODY_MASS_KG * world.materials.gravity;
        for side in 0..2 {
            let hold = world
                .foot_holds
                .iter()
                .find(|hold| hold.bone == rig.feet[side]);
            // What the floor gave the foot's toes, if it has toes, and the
            // most it let them push across with.
            let (toes, toes_grip) = hold
                .and_then(|hold| hold.toes)
                .map_or((Vec2::default(), 0.0), |toes| (toes.impulse, toes.grip));
            // Whether the floor bore the foot with a good share of the
            // body's weight on the step's last substep.
            let push = hold.map_or(0.0, |hold| {
                -(hold.impulse[0].y + hold.impulse[1].y + toes.y) / newtons
            });
            let loaded = push >= LOADED_SHARE * weight;
            for end in 0..2 {
                let path = (after[side][end].0.x - before[side][end].0.x).abs() * cm * 0.5;
                if before[side][end].1 && after[side][end].1 {
                    self.feet.slid_cm[side] += path;
                    if loaded {
                        self.feet.slid_loaded_cm[side] += path;
                    }
                } else {
                    self.feet.moved_cm[side] += path;
                }
            }
            let Some(hold) = hold else {
                continue;
            };
            if hold.grip.iter().all(|&grip| grip <= 0.0) && toes_grip <= 0.0 {
                continue;
            }
            self.feet.standing[side] += 1;
            self.feet.floor_push[side] -=
                (hold.impulse[0].y + hold.impulse[1].y + toes.y) / newtons;
            self.feet.grip[side] += (hold.grip[0] + hold.grip[1] + toes_grip) / newtons;
            self.feet.across[side] +=
                (hold.impulse[0].x + hold.impulse[1].x + toes.x).abs() / newtons;
            if (0..2).any(|end| {
                hold.grip[end] > 0.0 && hold.impulse[end].x.abs() >= 0.999 * hold.grip[end]
            }) || (toes_grip > 0.0 && toes.x.abs() >= 0.999 * toes_grip)
            {
                self.feet.at_grip[side] += 1;
            }
            // How much of the floor's push the heel and the toes took.
            self.feet.heel_push[side] -= hold.impulse[0].y / newtons;
            self.feet.toes_push[side] -= toes.y / newtons;
            if hold.impulse[0].y < 0.0 {
                self.feet.heel_down[side] += 1;
            }
        }
    }

    fn rig(&self) -> (Rig, Frame) {
        let rig = self.world.bodies[0].fighter.clone().expect("a fighter");
        let frame = self.world.fighter_frame(0).expect("a fighter's frame");
        (rig, frame)
    }

    /// Back to the start of the recording, the fighter in its stance.
    pub fn reset(&mut self) -> Vec<f32> {
        self.stopped = false;
        self.playing = None;
        if self.try_steps > 0 {
            self.last_feet = self.feet;
            self.last_strength = self.strength;
            self.last_walls = self.walls;
        }
        self.feet = Feet::default();
        self.strength = Strength::default();
        self.walls = Walls::default();
        self.world = self.start.clone();
        // A practice changing moves starts each try in one of them, drawn
        // at random.
        if self.practice.switch_every.is_some() {
            let allowed = self.allowed_clips();
            self.clip = allowed[(self.next_random() % allowed.len() as u64) as usize];
        }
        self.seconds = self.clip.recording().duration();
        // From the recording's start, from the moment asked for
        // (`Practice::start_at`), or from a moment of it chosen at random
        // (`Practice::random_starts`).
        let (_, end) = self.clip.held();
        self.start_index = 0;
        self.start_time = if let Some(at) = self.practice.start_at {
            at.clamp(0.0, (end - SHORTEST_TRY).max(0.0))
        } else if self.practice.random_starts {
            self.start_index = self.draw_start();
            self.clip.starts()[self.start_index]
        } else {
            0.0
        };
        self.time = self.start_time;
        self.first_body = self.read_body();
        self.first_pose = read_pose(
            &self
                .clip
                .recording()
                .pose_at(self.start_time, &profile::stance()),
        );
        self.last_body = self.first_body;
        self.last_pose = self.first_pose;
        self.hips_speed = (0.0, 0.0);
        self.try_actions = 0;
        self.try_clip = self.clip;
        self.try_start = self.start_time;
        self.try_seconds = 0.0;
        self.try_reward = 0.0;
        self.try_steps = 0;
        self.try_from = self.bones_middle();
        self.hold_left = if self.practice.switch_every.is_some() {
            self.draw_hold()
        } else {
            f64::INFINITY
        };
        self.observation()
    }

    /// Where the fighter's bones' middles are on average along the floor,
    /// in metres forward of where it was built.
    fn bones_middle(&self) -> f64 {
        let (_, frame) = self.rig();
        let bones = &self.world.bones;
        let sum: f64 = bones
            .iter()
            .map(|bone| (frame.own(bone.a).0 + frame.own(bone.b).0) / 2.0)
            .sum();
        sum / bones.len().max(1) as f64 * METRES
    }

    /// Notes how the try that just ended went (`TryStats`).
    fn finish_try(&mut self, ended: Ended) {
        let (_, end) = self.try_clip.held();
        let readings = self.try_clip.readings();
        let last = frame_of(end).min(readings.len() - 1);
        let first = readings[frame_of(self.try_start).min(last)];
        self.last_try = Some(TryStats {
            clip: self.try_clip,
            start: self.try_start,
            ended,
            seconds: self.try_seconds,
            reward: self.try_reward / f64::from(self.try_steps.max(1)),
            went: self.bones_middle() - self.try_from,
            recording_went: (readings[last].hips.0 - first.hips.0) * METRES,
            slipped_cm: self.feet.slid_loaded_cm[0] + self.feet.slid_loaded_cm[1],
            possible: end - self.try_start,
        });
        self.stopped = self.practice.once;
    }

    /// The fighter as it stands now.
    fn read_body(&self) -> Reading {
        let (rig, frame) = self.rig();
        let world = &self.world;
        let mut turns = [0.0; ACTION_SIZE];
        if let Some(toes) = world.toe_turns(0) {
            turns[POSE_JOINTS..].copy_from_slice(&toes);
        }
        for (place, hinge) in rig.hinges.iter().enumerate() {
            let joint = &world.bone_joints[*hinge];
            let relative = wrap_angle(
                bone_angle(world.bones[joint.b])
                    - bone_angle(world.bones[joint.a])
                    - joint.rest_angle
                    - joint.drive.aim,
            );
            // The muscles are aimed `-facing` times a pose's turn past the
            // joint's own angle (`World::aim_joints`).
            turns[place] = -frame.facing * relative;
        }
        let middle = |bone: usize| {
            let b = &world.bones[bone];
            frame.own(Vec2 {
                x: (b.a.x + b.b.x) / 2.0,
                y: (b.a.y + b.b.y) / 2.0,
            })
        };
        Reading {
            turns,
            hips: frame.own(world.bones[rig.pelvis].b),
            fists: [middle(rig.hands[0]), middle(rig.hands[1])],
            feet: [middle(rig.feet[0]), middle(rig.feet[1])],
        }
    }

    /// What the AI sees: how far into the recording it is; how the hips
    /// stand and move; each joint's turn and speed; where the feet are; and
    /// the turns the recording asks for next and how far its hips are from
    /// where the recording has them.
    pub fn observation(&self) -> Vec<f32> {
        let body = self.read_body();
        let pose_next = read_pose(
            &self
                .clip
                .recording()
                .pose_at(self.time + self.action_seconds(), &profile::stance()),
        );
        let dt = self.action_seconds();
        let (rig, frame) = self.rig();
        let world = &self.world;
        let pelvis = &world.bones[rig.pelvis];
        let thorax = &world.bones[rig.thoracic];
        let mut out = Vec::with_capacity(self.observation_size());
        // Nothing here jumps when a held move goes back in its held part
        // (`loop_back`): how far into the recording it was and how far the
        // hips had gone since the move began jumped there, and the AI's aim
        // jumped with them, 8 times its usual change just after each loop
        // of the stand (`play_check --hold`), which the user saw as the
        // fighter pulsing as it stood.
        out.push(body.hips.1 as f32);
        out.push(((body.hips.0 - self.last_body.hips.0) / dt) as f32);
        out.push(((body.hips.1 - self.last_body.hips.1) / dt) as f32);
        // The pelvis runs down from the sacrum (`a`) to the hips (`b`), the
        // chest up from the waist (`a`) to the neck (`b`).
        out.push(lean_up(frame.own(pelvis.b), frame.own(pelvis.a)) as f32);
        out.push(lean_up(frame.own(thorax.a), frame.own(thorax.b)) as f32);
        for place in 0..POSE_JOINTS {
            out.push(body.turns[place] as f32);
        }
        for place in 0..POSE_JOINTS {
            out.push(((body.turns[place] - self.last_body.turns[place]) / dt * 0.1) as f32);
        }
        for side in 0..2 {
            out.push((body.feet[side].0 - body.hips.0) as f32);
            out.push(body.feet[side].1 as f32);
            out.push((body.fists[side].0 - body.hips.0) as f32);
            out.push((body.fists[side].1 - body.hips.1) as f32);
        }
        for place in 0..POSE_JOINTS {
            out.push(pose_next.turns[place] as f32);
        }
        let wanted = (
            self.first_body.hips.0 + (pose_next.hips.0 - self.first_pose.hips.0),
            self.first_body.hips.1 + (pose_next.hips.1 - self.first_pose.hips.1),
        );
        out.push((wanted.0 - body.hips.0) as f32);
        out.push((wanted.1 - body.hips.1) as f32);
        if self.practice.lookahead {
            // The target poses further ahead, clamped to the recording's
            // end: each the joints' turns and where the hips should be then
            // against where they are now.
            for ahead in LOOKAHEAD {
                let later = (self.time + ahead).min(self.seconds);
                let pose = read_pose(&self.clip.recording().pose_at(later, &profile::stance()));
                for place in 0..POSE_JOINTS {
                    out.push(pose.turns[place] as f32);
                }
                out.push(
                    (self.first_body.hips.0 + (pose.hips.0 - self.first_pose.hips.0) - body.hips.0)
                        as f32,
                );
                out.push(
                    (self.first_body.hips.1 + (pose.hips.1 - self.first_pose.hips.1) - body.hips.1)
                        as f32,
                );
            }
        }
        if self.has_toes() {
            // How each foot's toes are bent, and how fast they are bending:
            // no recording says how they should be.
            for place in POSE_JOINTS..ACTION_SIZE {
                out.push(body.turns[place] as f32);
            }
            for place in POSE_JOINTS..ACTION_SIZE {
                out.push(((body.turns[place] - self.last_body.turns[place]) / dt * 0.1) as f32);
            }
        }
        debug_assert_eq!(out.len(), self.observation_size());
        out
    }

    /// How long each action lasts, in seconds: `STEPS_PER_ACTION` steps of
    /// the world.
    pub fn action_seconds(&self) -> f64 {
        self.start.materials.fixed_dt * STEPS_PER_ACTION as f64
    }

    /// Plays one action: the recorded pose for the next thirtieth of a
    /// second, each joint turned `action * ACTION_SCALE` radians past it,
    /// and the toes of a fighter that has them that far from straight
    /// (`action_size` numbers; any more are not read). The same as
    /// `begin_action` and then `step_world` until the action ends.
    pub fn step(&mut self, action: &[f32]) -> Outcome {
        self.begin_action(action);
        loop {
            if let Some(outcome) = self.step_world() {
                return outcome;
            }
        }
    }

    /// Begins an action as `step` plays it, whose steps of the world
    /// `step_world` then plays one at a time: for a page that plays a step
    /// a frame, drawing the fighter in each (`src/bin/moves.rs`).
    pub fn begin_action(&mut self, action: &[f32]) {
        assert!(
            self.playing.is_none(),
            "an action began before the last one ended"
        );
        let mut turns = [0.0; ACTION_SIZE];
        for (place, turn) in turns.iter_mut().enumerate().take(self.action_size()) {
            *turn = f64::from(action[place]).clamp(-1.0, 1.0) * ACTION_SCALE;
        }
        let ahead = self.time + self.action_seconds();
        let pose = self.clip.recording().pose_at(ahead, &profile::stance());
        if let Some(mover) = self.world.bodies[0].mover.as_mut() {
            let mut posed = [0.0; POSE_JOINTS];
            posed.copy_from_slice(&turns[..POSE_JOINTS]);
            mover.driven = Some(Driven {
                pose,
                turns: posed,
                toes: [turns[POSE_JOINTS], turns[POSE_JOINTS + 1]],
            });
        }
        self.playing = Some(Playing {
            turns,
            pose,
            ahead,
            steps: 0,
        });
    }

    /// An action began and has steps of the world still to play.
    pub fn playing(&self) -> bool {
        self.playing.is_some()
    }

    /// Plays the next step of the world of the action begun
    /// (`begin_action`), and after its last step ends it, giving what it
    /// earned and whether the try ended, as `step` does.
    pub fn step_world(&mut self) -> Option<Outcome> {
        let step = self
            .playing
            .as_ref()
            .expect("a step of the world with no action begun")
            .steps;
        let dt = self.start.materials.fixed_dt;
        let before = self.feet_ends();
        self.world.step(dt, &InputState::default(), self.width);
        self.log_feet(&before);
        self.log_strength();
        self.log_walls(self.time + dt * (step + 1) as f64);
        let playing = self.playing.as_mut().expect("the action being played");
        playing.steps += 1;
        if playing.steps < STEPS_PER_ACTION {
            return None;
        }
        let Playing {
            turns, pose, ahead, ..
        } = self.playing.take().expect("the action being played");
        Some(self.end_action(turns, pose, ahead))
    }

    /// What an action did once all its steps are played: its reward,
    /// whether the fighter fell or strayed, and what it holds for the next.
    fn end_action(
        &mut self,
        turns: [f64; ACTION_SIZE],
        pose: profile::Pose,
        ahead: f64,
    ) -> Outcome {
        self.time = ahead;
        let body = self.read_body();
        let wanted = read_pose(&pose);
        let reward = self.reward(&body, &wanted);
        let fell = body.hips.1 < FALLEN_HIPS
            || self.world.bodies[0]
                .mover
                .as_ref()
                .is_some_and(|mover| mover.down.is_some())
            || {
                let (rig, frame) = self.rig();
                let thorax = &self.world.bones[rig.thoracic];
                lean_up(frame.own(thorax.a), frame.own(thorax.b)).abs() > FALLEN_LEAN
            };
        // How far the hips are from where the recording puts them, each
        // measured from where it started, in metres.
        let strayed = self.practice.stray_limit.is_some_and(|limit| {
            let across =
                (body.hips.0 - self.first_body.hips.0) - (wanted.hips.0 - self.first_pose.hips.0);
            let up =
                (body.hips.1 - self.first_body.hips.1) - (wanted.hips.1 - self.first_pose.hips.1);
            (across * across + up * up).sqrt() * METRES > limit
        });
        // The path's anchor follows the fighter along the floor over
        // `PATH_FOLLOW` seconds, for the next action: a held move's path goes
        // on across its loops (`loop_back`), and a fighter stepping back 3%
        // faster than the recording got 0.3 m past it within 10 s and fell,
        // again and again (`play_check --hold-move retreat`). Slow drift is
        // forgiven; quick straying still counts.
        let drift =
            (body.hips.0 - self.first_body.hips.0) - (wanted.hips.0 - self.first_pose.hips.0);
        let shift = drift * self.action_seconds() / PATH_FOLLOW;
        self.first_body.hips.0 += shift;
        for side in 0..2 {
            self.first_body.fists[side].0 += shift;
            self.first_body.feet[side].0 += shift;
        }
        let seconds = self.action_seconds();
        self.hips_speed = (
            (body.hips.0 - self.last_body.hips.0) / seconds,
            (body.hips.1 - self.last_body.hips.1) / seconds,
        );
        // Each joint's wobble, the fighter's and the recording's, and the
        // AI's aim changing (`JointUse`), from the third action of a try or
        // of a move.
        if self.try_actions >= 2 {
            self.joint_use.actions += 1;
            for place in 0..ACTION_SIZE {
                let held = body.turns[place] - 2.0 * self.last_body.turns[place]
                    + self.turns_before[1][place];
                let asked = wanted.turns[place] - 2.0 * self.last_pose.turns[place]
                    + self.turns_before[0][place];
                let change = turns[place] - self.last_action[place];
                self.joint_use.wobble[place] += held * held;
                self.joint_use.recorded_wobble[place] += asked * asked;
                self.joint_use.action_change[place] += change * change;
            }
        }
        self.turns_before = [self.last_pose.turns, self.last_body.turns];
        self.last_action = turns;
        self.try_actions += 1;
        self.last_body = body;
        self.last_pose = wanted;
        let reward = if fell || strayed { 0.0 } else { reward as f32 };
        self.try_seconds += self.action_seconds();
        self.try_reward += f64::from(reward);
        self.try_steps += 1;
        // The end of the move's held part ends the try, or, held in a loop,
        // goes on from the part's nearest moment.
        let at_end = self.time + 1e-9 >= self.clip.held().1;
        let ended = if fell {
            Some(Ended::Fell)
        } else if strayed {
            Some(Ended::Strayed)
        } else if self.practice.loops {
            self.practice
                .max_try
                .filter(|&most| self.try_seconds + 1e-9 >= most)
                .map(|_| Ended::TimeUp)
        } else if at_end {
            Some(Ended::TimeUp)
        } else {
            None
        };
        let outcome = Outcome {
            reward,
            ended,
            start: self.start_index,
            at: self.time,
        };
        if let Some(how) = ended {
            self.finish_try(how);
        } else if self.practice.loops && at_end && !self.clip.is_strike() {
            // A punch back at the guard waits there for whoever plays the
            // fighter to throw it again or change moves (`practise_change`,
            // `play::Playground::act`).
            self.loop_back();
        }
        outcome
    }

    /// DeepMimic's reward: 0.65 for the joints' turns, 0.1 for their speeds,
    /// 0.15 for the fists and feet, 0.1 for the hips, each 1 when the body is
    /// exactly as recorded and falling off as it strays.
    fn reward(&self, body: &Reading, wanted: &Reading) -> f64 {
        let dt = self.action_seconds();
        let mut turns = 0.0;
        let mut speeds = 0.0;
        // The joints a pose turns: no recording says how the toes should
        // be, and they count for nothing here.
        for place in 0..POSE_JOINTS {
            turns += (body.turns[place] - wanted.turns[place]).powi(2);
            let speed = (body.turns[place] - self.last_body.turns[place]) / dt;
            let wanted_speed = (wanted.turns[place] - self.last_pose.turns[place]) / dt;
            speeds += (speed - wanted_speed).powi(2);
        }
        let moved = |now: Place, first: Place| (now.0 - first.0, now.1 - first.1);
        let apart =
            |a: Place, b: Place| ((a.0 - b.0) * METRES).powi(2) + ((a.1 - b.1) * METRES).powi(2);
        let mut ends = 0.0;
        for side in 0..2 {
            for (now, first, asked, asked_first) in [
                (
                    body.fists[side],
                    self.first_body.fists[side],
                    wanted.fists[side],
                    self.first_pose.fists[side],
                ),
                (
                    body.feet[side],
                    self.first_body.feet[side],
                    wanted.feet[side],
                    self.first_pose.feet[side],
                ),
            ] {
                ends += apart(moved(now, first), moved(asked, asked_first));
            }
        }
        let hips = apart(
            moved(body.hips, self.first_body.hips),
            moved(wanted.hips, self.first_pose.hips),
        );
        0.65 * libm::exp(-2.0 * turns)
            + 0.1 * libm::exp(-0.1 * speeds)
            + 0.15 * libm::exp(-40.0 * ends)
            + 0.1 * libm::exp(-10.0 * hips)
    }

    /// Each of the fighter's bones, both ends, in its own frame (body
    /// heights, facing +x): what a film of the run draws.
    pub fn bones(&self) -> Vec<[f32; 4]> {
        let (_, frame) = self.rig();
        self.world
            .bones
            .iter()
            .map(|bone| {
                let (a, b) = (frame.own(bone.a), frame.own(bone.b));
                [a.0 as f32, a.1 as f32, b.0 as f32, b.1 as f32]
            })
            .collect()
    }
}

impl Reading {
    fn zero() -> Reading {
        Reading {
            turns: [0.0; ACTION_SIZE],
            hips: (0.0, 0.0),
            fists: [(0.0, 0.0); 2],
            feet: [(0.0, 0.0); 2],
        }
    }
}

/// How far the line from `low` up to `high` leans forward from upright, in
/// radians.
fn lean_up(low: Place, high: Place) -> f64 {
    libm::atan2(high.0 - low.0, high.1 - low.1)
}

/// A pose read as the fighter is read: each joint's turn from the stance,
/// as `World::aim_joints` asks it, and where its hips, fists, and feet are.
fn read_pose(pose: &profile::Pose) -> Reading {
    let joints = Joints::of(pose);
    let asked = joints.directions();
    let stood = Joints::of(&profile::stance()).directions();
    let mut turns = [0.0; ACTION_SIZE];
    for (place, &hinge) in Hinge::ALL.iter().enumerate() {
        turns[place] = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
    }
    Reading {
        turns,
        hips: joints.hips,
        fists: joints.knuckles,
        feet: joints.ball,
    }
}

/// How far apart two ways of standing are (`Env::switch_to_nearest`): the
/// joints' turns, in radians, and each foot's place from the hips, a
/// quarter of a body height counting as a radian.
fn pose_distance(a: &Reading, b: &Reading) -> f64 {
    let turns: f64 = (0..POSE_JOINTS)
        .map(|place| (a.turns[place] - b.turns[place]).powi(2))
        .sum();
    let feet: f64 = (0..2)
        .map(|side| {
            let across = (a.feet[side].0 - a.hips.0) - (b.feet[side].0 - b.hips.0);
            let up = (a.feet[side].1 - a.hips.1) - (b.feet[side].1 - b.hips.1);
            across * across + up * up
        })
        .sum();
    turns + 16.0 * feet
}

/// Many fighters learning at once, played on all cores.
pub struct VecEnv {
    envs: Vec<Env>,
    threads: usize,
    practice: Practice,
    /// For each start moment, how often the tries going on from it failed
    /// before the next start moment, of late (`Practice::adaptive_starts`).
    failures: Vec<f64>,
    /// The share of tries that strayed of late, and the stray limit now,
    /// in metres (`Practice::stray_tighten_to`).
    strayed: f64,
    limit: Option<f64>,
}

/// What a step of every fighter gave, one fighter after another
/// (`VecEnv::step`).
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
    /// The move each follows now, for its next action.
    pub clips: Vec<Clip>,
}

impl VecEnv {
    /// `count` fighters practising as `practice` says, on `threads`
    /// threads, in `clips` (the fighters share them out in turn; a practice
    /// that changes moves, `Practice::switch_every`, changes among them).
    pub fn new(
        count: usize,
        threads: usize,
        clips: &[Clip],
        assist: f64,
        settings: &[String],
        width: f64,
        practice: Practice,
    ) -> VecEnv {
        let mut practice = practice;
        for clip in clips {
            practice.clips[clip.index()] = true;
        }
        assert!(
            !(practice.adaptive_starts && clips.len() > 1),
            "adaptive starts follow one move's start moments"
        );
        let one = Env::new(clips[0], assist, settings, width);
        let starts = one.start_moments().len();
        let envs = (0..count)
            .map(|index| {
                let seed = practice.seed.wrapping_mul(1_000_003) + index as u64 + 1;
                let mut env = one.clone();
                env.clip = clips[index % clips.len()];
                env.practising(practice, seed)
            })
            .collect();
        VecEnv::of(envs, threads, practice, starts)
    }

    /// One fighter for each start moment of each of `clips`, each playing
    /// one try from there to the end of its move's held part (`Clip::held`)
    /// or a fall, with nothing changing its move: how `train.py` scores an
    /// AI (`TryStats`). With `practice.lookahead` as the AI learned.
    pub fn scoring(
        threads: usize,
        clips: &[Clip],
        assist: f64,
        settings: &[String],
        width: f64,
        practice: Practice,
    ) -> VecEnv {
        let one = Env::new(clips[0], assist, settings, width);
        let mut envs = Vec::new();
        for &clip in clips {
            for &start in clip.starts() {
                let mut env = one.clone();
                env.clip = clip;
                let pinned = Practice {
                    lookahead: practice.lookahead,
                    start_at: Some(start),
                    once: true,
                    ..Practice::default()
                };
                envs.push(env.practising(pinned, 0));
            }
        }
        VecEnv::of(envs, threads, Practice::default(), 0)
    }

    fn of(envs: Vec<Env>, threads: usize, practice: Practice, starts: usize) -> VecEnv {
        let mut envs = VecEnv {
            envs,
            threads: threads.max(1),
            practice,
            failures: vec![0.5; starts],
            strayed: 1.0,
            limit: practice.stray_limit,
        };
        envs.share_practice();
        envs
    }

    /// Hands each fighter the start moments' weights and the stray limit
    /// as they stand now.
    fn share_practice(&mut self) {
        let weights: Vec<f64> = if self.practice.adaptive_starts {
            let total: f64 = self.failures.iter().sum();
            let count = self.failures.len().max(1) as f64;
            self.failures
                .iter()
                .map(|failure| {
                    EVEN_STARTS / count
                        + (1.0 - EVEN_STARTS)
                            * if total > 0.0 {
                                failure / total
                            } else {
                                1.0 / count
                            }
                })
                .collect()
        } else {
            Vec::new()
        };
        for env in &mut self.envs {
            env.start_weights.clone_from(&weights);
            env.practice.stray_limit = self.limit;
        }
    }

    /// Learns from a try that ended: which start moment's part it failed
    /// in, if it did, and whether it strayed.
    fn note_ending(&mut self, outcome: &Outcome, starts: &[f64]) {
        let failed = matches!(outcome.ended, Some(Ended::Fell | Ended::Strayed));
        if self.practice.adaptive_starts && !starts.is_empty() {
            // Each start moment's part the try went through: passed, or the
            // one it failed in.
            let failed_in = starts
                .iter()
                .rposition(|&start| start <= outcome.at + 1e-9)
                .unwrap_or(0);
            let last = if failed { failed_in } else { starts.len() - 1 };
            for part in outcome.start..=last.max(outcome.start) {
                let missed = if failed && part == failed_in {
                    1.0
                } else {
                    0.0
                };
                self.failures[part] += FAILURE_RATE * (missed - self.failures[part]);
            }
        }
        if let (Some(limit), Some(to)) = (self.limit, self.practice.stray_tighten_to) {
            let strayed = if outcome.ended == Some(Ended::Strayed) {
                1.0
            } else {
                0.0
            };
            self.strayed += STRAY_SHARE_RATE * (strayed - self.strayed);
            let start = self.practice.stray_limit.unwrap_or(limit);
            self.limit = Some(if self.strayed < STRAY_FEW {
                (limit * TIGHTEN).max(to)
            } else if self.strayed > STRAY_MANY {
                (limit / TIGHTEN).min(start)
            } else {
                limit
            });
        }
    }

    /// How the practice stands now, for the training's log: the stray
    /// limit, and each start moment's failure average.
    pub fn practice_line(&self) -> String {
        let failures: Vec<String> = self.failures.iter().map(|f| format!("{f:.2}")).collect();
        format!(
            "stray_limit={} failures={}",
            self.limit
                .map_or("none".to_string(), |limit| format!("{limit:.3}")),
            failures.join(",")
        )
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn env(&self, index: usize) -> &Env {
        &self.envs[index]
    }

    /// Every fighter back to its start; what each sees, one after another.
    pub fn reset(&mut self) -> Vec<f32> {
        self.envs.iter_mut().flat_map(|env| env.reset()).collect()
    }

    /// Plays each fighter's action (`Env::action_size` numbers each, one
    /// fighter after another). A fighter whose try ended starts again, and what it
    /// sees is from its new start; a practice changing moves may change a
    /// fighter's move after its action (`Env::practise_change`).
    pub fn step(&mut self, actions: &[f32]) -> Stepped {
        let count = self.envs.len();
        let mut results: Vec<(Vec<f32>, Vec<f32>, Outcome, Clip)> = Vec::with_capacity(count);
        let per_thread = count.div_ceil(self.threads);
        let joints = self.envs.first().map_or(ACTION_SIZE, Env::action_size);
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .envs
                .chunks_mut(per_thread)
                .zip(actions.chunks(per_thread * joints))
                .map(|(envs, actions)| {
                    scope.spawn(move || {
                        envs.iter_mut()
                            .zip(actions.chunks(joints))
                            .map(|(env, action)| {
                                if env.stopped {
                                    // Its one try is over: it stands, and
                                    // what it sees no longer matters.
                                    let size = env.observation_size();
                                    let idle = Outcome {
                                        reward: 0.0,
                                        ended: None,
                                        start: env.start_index,
                                        at: env.time,
                                    };
                                    return (vec![0.0; size], vec![0.0; size], idle, env.clip);
                                }
                                let outcome = env.step(action);
                                let (seen, after) = if env.stopped {
                                    let seen = env.observation();
                                    (seen.clone(), seen)
                                } else if outcome.ended.is_some() {
                                    let after = env.observation();
                                    (env.reset(), after)
                                } else if let Some(before) = env.practise_change() {
                                    (env.observation(), before)
                                } else {
                                    let seen = env.observation();
                                    (seen.clone(), seen)
                                };
                                (seen, after, outcome, env.clip)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                results.extend(handle.join().expect("a training thread"));
            }
        });
        let size = self
            .envs
            .first()
            .map_or(OBSERVATION_SIZE, Env::observation_size);
        let mut stepped = Stepped {
            seen: Vec::with_capacity(count * size),
            seen_after: Vec::with_capacity(count * size),
            rewards: Vec::with_capacity(count),
            ended: Vec::with_capacity(count),
            clips: Vec::with_capacity(count),
        };
        let starts = self
            .envs
            .first()
            .map(|env| env.start_moments().to_vec())
            .unwrap_or_default();
        for (seen, after, outcome, clip) in results {
            stepped.seen.extend(seen);
            stepped.seen_after.extend(after);
            stepped.rewards.push(outcome.reward);
            stepped.ended.push(outcome.ended);
            stepped.clips.push(clip);
            if outcome.ended.is_some() {
                self.note_ending(&outcome, &starts);
            }
        }
        self.share_practice();
        stepped
    }

    /// How each fighter's last finished try went, a line each
    /// (`TryStats::line`; `none` for one that has not finished a try).
    pub fn try_lines(&self) -> Vec<String> {
        self.envs
            .iter()
            .map(|env| {
                env.last_try()
                    .map_or("none".to_string(), |stats| stats.line())
            })
            .collect()
    }

    /// The move each fighter follows now.
    pub fn clips(&self) -> Vec<Clip> {
        self.envs.iter().map(|env| env.clip).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints how the fighter stands at the start and through the recording
    /// with no action, with its hips' hold on and off and its feet gripping
    /// by the floor's push or by the hold's (`feet_grip_by_floor`), and what
    /// its feet did on the floor (`Feet`) (`cargo test --release --lib
    /// print_training_start -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints the training fighter's start; run with --ignored --nocapture"]
    fn print_training_start() {
        for (assist, by_floor) in [(1.0, false), (0.0, false), (0.0, true)] {
            let settings = [format!("feet_grip_by_floor={by_floor}")];
            let mut env = Env::new(Clip::Advance, assist, &settings, TRAINING_WIDTH);
            let (rig, frame) = env.rig();
            let thorax = &env.world.bones[rig.thoracic];
            let pelvis = &env.world.bones[rig.pelvis];
            println!(
                "assist {assist}, feet grip by the floor {by_floor}: hips {:?}, pelvis a {:?} b {:?}, thorax a {:?} b {:?}, down {}",
                env.first_body.hips,
                frame.own(pelvis.a),
                frame.own(pelvis.b),
                frame.own(thorax.a),
                frame.own(thorax.b),
                env.world.bodies[0].mover.as_ref().is_some_and(|m| m.down.is_some()),
            );
            // The whole recording, a line each half second.
            for step in 0.. {
                let outcome = env.step(&[0.0; ACTION_SIZE]);
                let body = env.read_body();
                if step % 15 == 0 || outcome.ended.is_some() {
                    println!(
                        "  {:.2} s: hips {:.3},{:.3} reward {:.3} ended {:?}",
                        env.time, body.hips.0, body.hips.1, outcome.reward, outcome.ended
                    );
                }
                if outcome.ended.is_some() {
                    break;
                }
            }
            for line in env.report() {
                println!("  {line}");
            }
        }
    }

    /// A fighter with toes turns two joints more and sees four numbers
    /// more, their turns and speeds; one built with the game's stiff feet
    /// sees and turns what the AIs trained before the toes did.
    #[test]
    fn an_episode_sees_and_rewards_in_bounds() {
        for (settings, joints, sees) in [
            (vec![], ACTION_SIZE, OBSERVATION_SIZE + 4),
            (
                vec!["fighter_toes=false".to_string()],
                POSE_JOINTS,
                OBSERVATION_SIZE,
            ),
        ] {
            let mut env = Env::new(Clip::Advance, 1.0, &settings, TRAINING_WIDTH);
            assert_eq!(env.action_size(), joints);
            let first = env.reset();
            assert_eq!(first.len(), sees);
            assert!(first.iter().all(|v| v.is_finite()));
            let outcome = env.step(&[0.0; ACTION_SIZE]);
            assert!(
                (0.0..=1.0).contains(&outcome.reward),
                "reward {}",
                outcome.reward
            );
            assert!(env.observation().iter().all(|v| v.is_finite()));
        }
    }

    /// How far from the fighter's guard a move may hold its back, neck, or
    /// head over half of it, in radians
    /// (`no_move_holds_the_spine_far_from_the_guard`): the three moves hold
    /// them within 0.05.
    const MOST_HELD_LEAN: f64 = 0.15;

    /// A move leans the trunk and the neck as the person's leaned since its
    /// first frame (`Recording::pose_at`), so that frame must stand for the
    /// person's guard: over half of each move the back, the neck, and the
    /// head stay near the fighter's guard. The stepping-back take's first
    /// 0.04 s held a neck marker that jumped 8 cm in a frame, and from there
    /// the whole move asked the fighter's neck 0.28 rad back. (The limbs move
    /// by where the feet and fists go, and the moves hold the knees and the
    /// shoulders up to 0.34 rad from the guard over half of them.)
    #[test]
    fn no_move_holds_the_spine_far_from_the_guard() {
        for clip in Clip::ALL {
            let recording = clip.recording();
            let stance = profile::stance();
            let poses: Vec<Reading> = (0..)
                .map(|frame| f64::from(frame) / 30.0)
                .take_while(|&seconds| seconds <= recording.duration())
                .map(|seconds| read_pose(&recording.pose_at(seconds, &stance)))
                .collect();
            for (place, hinge) in Hinge::ALL.iter().enumerate() {
                if !matches!(hinge, Hinge::Back | Hinge::Mid | Hinge::Neck | Hinge::Head) {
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

    /// The training fighter has room for each recording both ways: its
    /// moves go 3.45 m forward and 2.9 m back at most.
    #[test]
    fn a_training_fighter_has_room_behind_it_as_ahead() {
        let env = Env::new(Clip::Retreat, 0.0, &[], TRAINING_WIDTH);
        let (_, frame) = env.rig();
        let (least, most) = env
            .start
            .points
            .iter()
            .fold((f64::MAX, f64::MIN), |(least, most), point| {
                (least.min(point.position.x), most.max(point.position.x))
            });
        let metres = |pixels: f64| pixels / frame.height * METRES;
        let behind = metres(least - WORLD_SIDE_MARGIN);
        let ahead = metres(TRAINING_WIDTH - WORLD_SIDE_MARGIN - most);
        assert!(
            behind > 7.0 && ahead > 7.0,
            "{behind:.2} m behind, {ahead:.2} m ahead"
        );
        assert!(
            (behind - ahead).abs() < 0.5,
            "{behind:.2} m behind, {ahead:.2} m ahead"
        );
    }

    /// The newer practice learns where tries fail and draws more starts
    /// just before there, and tightens its stray limit while few tries
    /// stray and loosens it back while many do.
    #[test]
    fn the_practice_learns_where_tries_fail_and_tightens_its_limit() {
        let practice = Practice {
            random_starts: true,
            stray_limit: Some(0.8),
            adaptive_starts: true,
            stray_tighten_to: Some(0.3),
            ..Practice::default()
        };
        let mut envs = VecEnv::new(1, 1, &[Clip::Advance], 0.0, &[], TRAINING_WIDTH, practice);
        let starts = envs.env(0).start_moments().to_vec();
        let ending = |ended, start, at| Outcome {
            reward: 0.0,
            ended: Some(ended),
            start,
            at,
        };
        // Tries from the start fail in the third start moment's part.
        for _ in 0..200 {
            envs.note_ending(&ending(Ended::Fell, 0, starts[2] + 0.1), &starts);
        }
        assert!(envs.failures[2] > 0.9, "{:?}", envs.failures);
        assert!(
            envs.failures[0] < 0.1 && envs.failures[1] < 0.1,
            "{:?}",
            envs.failures
        );
        envs.share_practice();
        let weights = envs.env(0).start_weights.clone();
        assert!(weights[2] > 3.0 * weights[0], "{weights:?}");
        // Few strays: the limit tightens to its floor; many: back to its start.
        for _ in 0..500 {
            envs.note_ending(&ending(Ended::TimeUp, 0, 6.0), &starts);
        }
        assert!((envs.limit.unwrap() - 0.3).abs() < 1e-9, "{:?}", envs.limit);
        for _ in 0..500 {
            envs.note_ending(&ending(Ended::Strayed, 0, 1.0), &starts);
        }
        assert!(envs.limit.unwrap() > 0.79, "{:?}", envs.limit);
    }

    /// Seeing ahead adds the target poses further on to what the fighter
    /// sees, every number of them finite.
    #[test]
    fn seeing_ahead_adds_the_poses_further_on() {
        let practice = Practice {
            lookahead: true,
            ..Practice::default()
        };
        let mut env = Env::new(Clip::Advance, 0.0, &[], TRAINING_WIDTH).practising(practice, 1);
        let seen = env.reset();
        // The poses further on, and its toes' turns and speeds.
        assert_eq!(
            env.observation_size(),
            OBSERVATION_SIZE + 3 * (POSE_JOINTS + 2) + 4
        );
        assert_eq!(seen.len(), env.observation_size());
        assert!(seen.iter().all(|value| value.is_finite()));
    }

    /// Practising, a try starts at one of the recording's start moments,
    /// and one whose hips stray past the limit ends there with no reward.
    #[test]
    fn a_practice_try_starts_at_a_start_moment_and_ends_when_it_strays() {
        let env = Env::new(Clip::Advance, 0.0, &[], TRAINING_WIDTH);
        assert!(
            env.start_moments().len() > 1,
            "start moments {:?}",
            env.start_moments()
        );
        let practice = Practice {
            random_starts: true,
            stray_limit: Some(1e-6),
            ..Practice::default()
        };
        let mut env = env.practising(practice, 7);
        let mut started = Vec::new();
        for _ in 0..8 {
            env.reset();
            assert!(env.start_moments().contains(&env.start_time));
            started.push(env.start_time);
        }
        assert!(started.iter().any(|&start| start > 0.0), "{started:?}");
        let outcome = env.step(&[0.0; ACTION_SIZE]);
        assert_eq!(outcome.ended, Some(Ended::Strayed));
        assert_eq!(outcome.reward, 0.0);
    }

    /// The practice's player throws each punch from its start and changes
    /// moves only once it is back at the guard, however short its holds
    /// (`Clip::is_strike`, `Env::practise_change`): a punch once thrown
    /// cannot be called back, so no AI learns to hand over halfway through
    /// one. The fighter's own hold on its hips keeps it up with no AI.
    #[test]
    fn the_practice_throws_each_punch_whole() {
        let mut practice = Practice {
            loops: true,
            switch_every: Some(0.2),
            ..Practice::default()
        };
        for clip in [Clip::Stand, Clip::Jab, Clip::Cross] {
            practice.clips[clip.index()] = true;
        }
        let mut env = Env::new(Clip::Stand, 1.0, &[], TRAINING_WIDTH).practising(practice, 5);
        let (mut thrown, mut whole) = (0, 0);
        for _ in 0..600 {
            let before = env.clip();
            if env.step(&[0.0; ACTION_SIZE]).ended.is_some() {
                env.reset();
                continue;
            }
            let done = env.strike_done();
            if env.practise_change().is_none() {
                continue;
            }
            if before.is_strike() {
                assert!(done, "{before:?} was cut short at {:.2} s", env.time());
                whole += 1;
            }
            if env.clip().is_strike() {
                assert_eq!(env.time(), 0.0, "{:?} began past its start", env.clip());
                thrown += 1;
            }
        }
        assert!(
            thrown >= 4 && whole >= 4,
            "{thrown} punches thrown, {whole} played out"
        );
    }

    /// Prints, for each punch, every tenth of a second, how far the trunk
    /// leans forward and where the punching fist is from its shoulder (its
    /// reach in body heights and its angle above level): the recorded
    /// person's, the pose laid over the fighter's stance asks
    /// (`Recording::pose_at`), and the fighter's with no AI and with its
    /// muscles following that pose. Where the fighter's punch differs from
    /// the person's, it says whether the pose or the body is why (`cargo test
    /// --release --lib print_punch_shapes -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints how the punches lean and reach; run with --ignored --nocapture"]
    fn print_punch_shapes() {
        let degrees = |radians: f64| radians.to_degrees();
        let lean_of = |hips: Place, neck: Place| degrees(lean_up(hips, neck));
        let fist_of = |shoulder: Place, fist: Place| {
            let (dx, dy) = (fist.0 - shoulder.0, fist.1 - shoulder.1);
            (libm::hypot(dx, dy), degrees(libm::atan2(dy, dx)))
        };
        for (clip, side) in [(Clip::Jab, 0), (Clip::Cross, 1)] {
            let recording = clip.recording();
            let stance = profile::stance();
            let mut env = Env::new(clip, 0.0, &[], TRAINING_WIDTH);
            println!(
                "{} ({} fist): trunk lean forward of upright, and the fist's reach and angle above level from its shoulder",
                clip.name(),
                ["lead", "rear"][side]
            );
            loop {
                let seconds = env.time;
                let frame = recording.frame_at(seconds);
                let person_hips = (
                    (frame.hip[0].0 + frame.hip[1].0) / 2.0,
                    (frame.hip[0].1 + frame.hip[1].1) / 2.0,
                );
                let person = (
                    lean_of(person_hips, frame.neck),
                    fist_of(frame.shoulder[side], frame.knuckles[side]),
                );
                let asked = Joints::of(&recording.pose_at(seconds, &stance));
                let posed = (
                    lean_of(asked.hips, asked.neck),
                    fist_of(asked.shoulder[side], asked.knuckles[side]),
                );
                let (rig, own) = env.rig();
                let bones = &env.world.bones;
                let at = |bone: usize, end_b: bool| {
                    own.own(if end_b { bones[bone].b } else { bones[bone].a })
                };
                let held = (
                    lean_of(at(rig.pelvis, true), at(rig.thoracic, true)),
                    fist_of(at(rig.upper_arms[side], false), at(rig.hands[side], true)),
                );
                if libm::round(seconds * 30.0) as i64 % 3 == 0 {
                    println!(
                        "  {seconds:4.2} s  trunk: person {:+5.1}, pose {:+5.1}, fighter {:+5.1}   fist: person {:.3} at {:+5.1}, pose {:.3} at {:+5.1}, fighter {:.3} at {:+5.1}",
                        person.0, posed.0, held.0, person.1 .0, person.1 .1, posed.1 .0, posed.1 .1, held.1 .0, held.1 .1
                    );
                }
                if env.step(&[0.0; ACTION_SIZE]).ended.is_some() {
                    break;
                }
            }
        }
    }

    /// Prints, for each move the playground plays, how often its recording
    /// asks a joint for more than the fighter's joint turns
    /// (`fighter::hinge_range`), over its held part, and by how much at the
    /// most: where the body's ranges, not the AI, stop the fighter from
    /// doing what the recorded person did (`cargo test --release --lib
    /// print_recording_ranges -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints where the recordings ask more than the joints turn; run with --ignored --nocapture"]
    fn print_recording_ranges() {
        let straight = Joints::of(&profile::upright()).directions();
        for clip in crate::simulation::play::MOVES {
            let (from, to) = clip.held();
            let recording = clip.recording();
            let mut past = [[0u32; 2]; POSE_JOINTS];
            let mut most = [[0.0f64; 2]; POSE_JOINTS];
            let mut moments = 0u32;
            let mut seconds = from;
            while seconds <= to {
                let asked =
                    Joints::of(&recording.pose_at(seconds, &profile::stance())).directions();
                for (place, &hinge) in Hinge::ALL.iter().enumerate() {
                    let turn = wrap_angle(asked.turn(hinge) - straight.turn(hinge));
                    let (low, high) = super::super::fighter::hinge_range(hinge);
                    for (way, over) in [low - turn, turn - high].into_iter().enumerate() {
                        if over > 0.0 {
                            past[place][way] += 1;
                            most[place][way] = most[place][way].max(over);
                        }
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
            // The ankles, which are asked the most: how far up the stance
            // already turns each, how far the move's poses turn it, and how
            // far the recorded person's own ankle was turned, by the angle
            // between their shin and the line from heel to ball (a right
            // angle with the foot flat under an upright shin, give or take
            // how the markers sit on the foot).
            let stood = Joints::of(&profile::stance()).directions();
            for side in Side::BOTH {
                let s = side.index();
                let hinge = Hinge::Ankle(side);
                let stance_turn = wrap_angle(stood.turn(hinge) - straight.turn(hinge));
                let (mut least, mut most_up) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut person_least, mut person_most) = (f64::INFINITY, f64::NEG_INFINITY);
                let mut seconds = from;
                while seconds <= to {
                    let asked =
                        Joints::of(&recording.pose_at(seconds, &profile::stance())).directions();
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

    /// Prints how far each moment of the recording stands from the
    /// fighter's stance, and the moments a practice try may start at
    /// (`start_moments`) (`cargo test --release --lib print_start_moments --
    /// --ignored --nocapture`).
    #[test]
    #[ignore = "prints the recording's start moments; run with --ignored --nocapture"]
    fn print_start_moments() {
        let stance = profile::stance();
        for clip in Clip::ALL {
            let recording = clip.recording();
            println!("{clip:?}, {:.2} s:", recording.duration());
            let mut seconds = 0.0;
            let mut line = String::new();
            while seconds <= recording.duration() {
                let off: f64 = read_pose(&recording.pose_at(seconds, &stance))
                    .turns
                    .iter()
                    .map(|turn| turn * turn)
                    .sum::<f64>()
                    .sqrt();
                line.push_str(&format!(" {seconds:.2} s {off:.2},"));
                seconds += 0.25;
            }
            println!("  rad from the stance every quarter second:{line}");
            for (seconds, off) in start_moments(recording, clip.held().1) {
                println!("  start moment {seconds:5.2} s, {off:.3} rad from the stance");
            }
            let (from, end) = clip.held();
            println!(
                "  held part {from:.2}-{end:.2} s, going back to {:.2} s at its end",
                clip.loop_point()
            );
        }
    }
}
