//! What the movement AI's practice is made of: how it practises and what it is
//! paid for (`Practice`), the moves a fighter makes (`Clip`), and what a step
//! of practice gives (`Stepped`). `pairs.rs` plays the practice, two fighters
//! against each other; `src/bin/train_env.rs` plays many such pairs on all
//! cores for `tools/motion/train.py`, which trains the AI. Most of its
//! training is done before that, in a faster copy of the fighters' bodies
//! (`tools/motion/mujoco`).

#[cfg(test)]
use super::Materials;
#[cfg(test)]
use crate::profile::{Hinge, Side};

pub use super::one_ai::{CRITIC_INPUTS, FREE_OBSERVATION, MOVES};
pub use super::pairs::{PairVecEnv, StepTimes};

/// Joints a pose turns (`Hinge::ALL`), each of which the AI turns.
pub(crate) const POSE_JOINTS: usize = 16;
/// Every joint a pose turns, then each foot's toes, the lead foot's first,
/// whose muscles the AI works on a fighter with whole feet
/// (`one_ai::toes_asked`).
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
    /// its guard for what it is for.
    pub blow_cost: f64,
    /// For the one AI in pairs, what its muscles' work costs an action's
    /// reward (`World::muscle_effort`): that times how hard its muscles
    /// worked over the action, 0 at rest to 1 with all of them pulling
    /// their hardest; 0 for none. People move the cheapest way that does
    /// the job, which is much of why their motion looks as it does: walking
    /// learned with no examples came out natural with such a cost (Yu, Turk
    /// and Liu 2018; energy-optimal musculoskeletal walking, 2023), and the
    /// user chose it on 2026-12-06 over paying the AI for moving as the
    /// recorded person does.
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

/// The moves a fighter makes, in the order of `MOVES`. The checks set each
/// beside a recording of a person making it (`recorded_moves`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    /// Standing still in a fighting stance, its guard up: what a fighter does
    /// when asked for nothing.
    Stand,
    /// Stepping forward in a fighting stance.
    Advance,
    /// Stepping back in a fighting stance.
    Retreat,
    /// A jab with the lead hand, from the guard back to the guard: a strike
    /// (`is_strike`).
    Jab,
    /// A cross with the rear hand, from the guard back to the guard: a strike
    /// (`is_strike`).
    Cross,
    /// A push kick with the lead leg (`kicks.rs`). Not among `MOVES`: the AI is told of
    /// it by a number of its own (`one_ai::KICK_SEEN`), and no recording shows it.
    Kick,
    /// Arms that stop what comes at it, for as long as it is held (`guard.rs`). Told and shown as a
    /// kick is (`one_ai::BLOCK_SEEN`).
    Block,
}

impl Clip {
    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Clip::Stand => "stand",
            Clip::Advance => "advance",
            Clip::Retreat => "retreat",
            Clip::Jab => "jab",
            Clip::Cross => "cross",
            Clip::Kick => "kick",
            Clip::Block => "block",
        }
    }

    /// Where the move stands in `MOVES`.
    #[cfg(test)]
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// A punch: thrown once from the guard and back to it, where the other
    /// moves go on for as long as they are held.
    pub fn is_strike(self) -> bool {
        matches!(self, Clip::Jab | Clip::Cross)
    }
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
    /// Whether each fighter took the action it was given (`Practice::fight_on`:
    /// one down or getting up takes none, and nothing of its step is to be
    /// learned from).
    pub acted: Vec<bool>,
}

/// The `Materials` a training fighter is built with: as the game has them,
/// then `settings` (each `name=value`, as `--set` takes them).
#[cfg(test)]
pub(crate) fn ai_materials(settings: &[String]) -> Materials {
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
pub(super) fn hinge_name(hinge: Hinge) -> String {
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

    /// Each move stands in `MOVES` where its number says, which the AI sees it
    /// by (`one_ai::move_inputs`).
    #[test]
    fn each_move_has_its_place_in_the_list() {
        for (place, clip) in MOVES.into_iter().enumerate() {
            assert_eq!(clip.index(), place, "{clip:?}");
        }
    }
}
