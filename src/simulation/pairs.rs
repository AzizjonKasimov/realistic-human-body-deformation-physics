//! Two fighters the AI moves practising against each other in the game's own
//! world (`train_env --pairs`): the world `Materials::fighters_by_ai` builds,
//! both fighters moved exactly as the game moves them (`ai_fighters.rs`),
//! their moves told them by a player as the game's are, but each joint's
//! turns chosen by the AI learning (`World::act_for_ai`) in place of the AIs
//! built in. They walk in, punch, take each other's punches, and step back by
//! the game's own rules, so the AI learns to stay up under real blows as the
//! game deals them, not just under the shoves of practising alone
//! (`training::Practice::pushes`).
//!
//! Each fighter's actions are rewarded as practising alone rewards them
//! (`World::judge`): for following the move's recording, and a punch also
//! for its fist coming to the other fighter's jaw, all of it once it has
//! hit. A fall ends the try for the fighter that fell, as a failure, and so
//! does its hips straying past the stray limit, as practising alone; a
//! knockout, the time limit, or a fighter near the world's
//! sides ends it for both as a time limit does, and so does the other
//! fighter's fall: neither is the AI's own doing. Then both start again
//! from the game's start, settled in their stances, at one of
//! `START_SPACINGS` apart. A fighter hurting itself (a joint slipped out of
//! place or torn apart, `World::joint_hurt`) is counted and ends nothing:
//! the AI is taught no care for a body that gives way, the body is made to
//! bear its own muscles and weight instead (the user's direction,
//! 2026-12-05; `self_harm.rs`).
//!
//! The player of each fighter is drawn anew for each try (`Player`): the
//! random fights' (`side_fights::RandomMoves`), one pressing in and
//! punching once in reach, as the game's own players do, or one making no
//! moves at all, as the game's trial's idle player.

use std::sync::Arc;

use super::ai_fighters::{Judged, TrainedAis};
use super::follow::{fighter_of, has_toes};
use super::one_ai::AMP_FEATURES;
use super::training::{Clip, Ended, Practice, Stepped, ACTION_SIZE, POSE_JOINTS};
use super::*;

/// How far apart the fighters' hips stand as a try starts, in body heights,
/// one drawn at random for each try: the game's start (`SIDE_FIGHTER_SPACING`,
/// 1.37 m) and nearer, down to where the recorded punches reach the other's
/// head (about 0.93 to 1.14 m between the hips), so that a try spends more of
/// its time trading punches, and nearer than two fighters stand
/// (`mover::NEAREST_STAND`), crowded, where players who step in and keep
/// stepping leave them now that no rule of the game's stops them (the
/// Fighter AI plan's step 2).
const START_SPACINGS: [f64; 6] = [0.45, 0.50, 0.55, 0.62, 0.70, SIDE_FIGHTER_SPACING];
/// Steps of the world the fighters stand in their stances before a try,
/// their hips held, as the game's do before the AI takes them
/// (`ai_fighters::SETTLE_STEPS`).
const SETTLE_STEPS: usize = 60;
/// How near either side of the world a fighter's hips may come, in body
/// heights, before the try ends: the game's ring keeps its fighters well
/// away from them.
const SIDE_ROOM: f64 = 0.4;
/// The chance on each step of the world that a player makes a move: about
/// four times a second, as in the random fights.
const MOVE_EVERY: u64 = 15;
/// The same for a player pressing at a person's pace (`Player::Paced`):
/// about one and a half times a second.
const PACED_EVERY: u64 = 40;
/// How long a try of practice that fights on after a fall lasts, in
/// seconds, without `Practice::max_try`: as long as a random fight
/// (`ai_fighters::tests::print_ai_fight_punches`).
const FIGHT_ON_TRY: f64 = 20.0;
/// How much farther apart than two fighters stand (`NEAREST_STAND`) a
/// fighter's hips may be from the other's, in body heights, for a pressing
/// player to take the other as within reach of its punches: 0.62 body
/// heights between the hips, about 1.09 m.
const IN_REACH: f64 = 0.12;

/// Who tells a fighter its moves in a try.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Player {
    /// As the random fights' players do (`side_fights::RandomMoves`): a move
    /// about four times a second, a jab or a cross two times in five, a step
    /// in or out one time in ten each, and otherwise a lean back, a duck, or
    /// a block, which no AI has learned and the fighter takes no notice of.
    Random,
    /// Pressing in: out of reach mostly a step in, within reach mostly a
    /// punch, now and then a step back.
    Pressing,
    /// No moves at all: the fighter stands in its guard and takes what
    /// comes, as the game's trial's idle player does, under whose fighters
    /// the AI moves bone showed through the skin where the random fights'
    /// showed none (one AI copied from the moves' own, 2026-12-04).
    Idle,
    /// A key about every two thirds of a second, as a person at the keys
    /// presses them, with pauses: mostly punches, now and then a step.
    /// The random fights' players press a key the AI acts on every 0.4 s
    /// or so, so a fighter rarely stood in its guard after a punch with no
    /// key to follow, and the AI kept a cross's fist out up to 2 s after it
    /// landed (`print_ai_reaction`, run retrain1).
    Paced,
}

/// What a fighter's tries came to, over the practice's play since the last
/// look (`PairVecEnv::practice_line`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tally {
    seconds: f64,
    tries: u32,
    falls: u32,
    knockouts: u32,
    strays: u32,
    flings: u32,
    injuries: u32,
    head_hits: u32,
    /// The legs flung out, by the move flinging them (`Clip::index`), and
    /// those within half a second of a punch landing on the fighter's head.
    flings_by_move: [u32; Clip::COUNT],
    flings_after_hits: u32,
}

impl Tally {
    fn add(&mut self, other: &Tally) {
        self.seconds += other.seconds;
        self.tries += other.tries;
        self.falls += other.falls;
        self.knockouts += other.knockouts;
        self.strays += other.strays;
        self.flings += other.flings;
        self.injuries += other.injuries;
        self.head_hits += other.head_hits;
        for (mine, theirs) in self.flings_by_move.iter_mut().zip(other.flings_by_move) {
            *mine += theirs;
        }
        self.flings_after_hits += other.flings_after_hits;
    }
}

/// Two fighters the AI moves practising against each other.
#[derive(Clone)]
pub struct PairEnv {
    /// The worlds a try starts from, one at each of `START_SPACINGS`, the
    /// fighters settled and handed to training.
    starts: Arc<[World]>,
    world: World,
    practice: Practice,
    /// Each fighter's player this try.
    players: [Player; 2],
    /// The random numbers that draw the start, the players and their moves
    /// (xorshift).
    random: u64,
    /// How long this try has lasted, in seconds, and when a punch last
    /// landed on each fighter's head in it.
    try_seconds: f64,
    hit_at: [f64; 2],
    /// Each fighter had a leg flung out at its last action, and has hurt
    /// itself in this try (`World::joint_hurt`).
    flung: [bool; 2],
    hurt: [bool; 2],
    /// The one AI for all moves learns (`one_ai.rs`).
    one_ai: bool,
    tally: Tally,
    /// How many numbers each fighter sees, for one that sees nothing now.
    seen_size: usize,
}

/// What a step gave one fighter (`training::Stepped`).
struct FighterStep {
    /// What it sees for its next action, and what it saw as its action
    /// ended.
    seen: Vec<f32>,
    after: Vec<f32>,
    reward: f32,
    /// How its try ended, and the move it follows now.
    ended: Option<Ended>,
    clip: Clip,
    /// What the moves' own AIs would do for its next action, with a teacher
    /// to copy; and what it did over its action, for the one AI's judge.
    label: Vec<f32>,
    amp: Vec<f32>,
    /// It took the action it was given: not while down or getting up, in
    /// practice that fights on (`Practice::fight_on`).
    acted: bool,
    /// A blow landed by it or on it lately (`Judged::blow`).
    blow: bool,
}

impl PairEnv {
    /// The game's two fighters, built on `settings` (each `name=value`, as
    /// `--set` takes them) and moved by training, practising as `practice`
    /// says: its stray and time limits, and its seed. With `one_ai`, the one
    /// AI for all moves learns, with no stray limit (it is never held to a
    /// recording), copying `teacher`'s moves first if given.
    fn new(
        settings: &[String],
        practice: Practice,
        one_ai: bool,
        teacher: Option<&'static TrainedAis>,
    ) -> PairEnv {
        let stray_limit = if one_ai { None } else { practice.stray_limit };
        let starts: Vec<World> = START_SPACINGS
            .iter()
            .map(|&spacing| start_world(settings, spacing, stray_limit, one_ai, teacher, &practice))
            .collect();
        let world = starts[0].clone();
        let mut env = PairEnv {
            starts: starts.into(),
            world,
            practice,
            players: [Player::Random; 2],
            random: 0,
            try_seconds: 0.0,
            hit_at: [f64::NEG_INFINITY; 2],
            flung: [false; 2],
            hurt: [false; 2],
            one_ai,
            tally: Tally::default(),
            seen_size: 0,
        };
        env.seed(practice.seed);
        env.reset();
        env
    }

    /// Its random numbers drawn from `seed`.
    fn seed(&mut self, seed: u64) {
        self.random = 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if self.random == 0 {
            self.random = 1;
        }
    }

    fn next_random(&mut self) -> u64 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        self.random
    }

    /// How many numbers each fighter's AI turns: two more for feet that bend
    /// at their toes; and for the one AI, its toes' places and the trunk's
    /// turns for a fighter whose trunk turns (`one_ai::free_action_size`).
    pub fn action_size(&self) -> usize {
        if self.one_ai {
            super::one_ai::free_action_size(&self.world, 0)
        } else if has_toes(&self.world, 0) {
            ACTION_SIZE
        } else {
            POSE_JOINTS
        }
    }

    /// Both fighters back at the start of a try, from one of the start
    /// worlds drawn at random, each with a player drawn anew: what each
    /// sees, the left fighter's first.
    pub fn reset(&mut self) -> Vec<f32> {
        let pick = (self.next_random() % self.starts.len() as u64) as usize;
        self.world = self.starts[pick].clone();
        for body in 0..2 {
            self.players[body] = match self.next_random() % 7 {
                0 | 1 => Player::Random,
                2 | 3 => Player::Pressing,
                4 | 5 => Player::Paced,
                _ => Player::Idle,
            };
        }
        self.try_seconds = 0.0;
        self.hit_at = [f64::NEG_INFINITY; 2];
        self.flung = [false; 2];
        self.hurt = [false; 2];
        // The fighters settled with their first action's start next: each
        // AI's part of that step chooses its move and gives what it sees.
        self.world.practise_ais();
        let mut seen = Vec::new();
        for body in 0..2 {
            seen.extend_from_slice(
                self.world
                    .ai_due(body)
                    .expect("a fighter at its first action's start"),
            );
        }
        self.seen_size = seen.len() / 2;
        seen
    }

    /// What the moves' own AIs would do for each fighter's action now (the
    /// left's first), if the one AI copies them: empty otherwise.
    fn labels(&self) -> Vec<f32> {
        (0..2)
            .filter_map(|body| self.world.ai_label(body))
            .flat_map(|label| label.iter().copied())
            .collect()
    }

    /// The move player `body` tells its fighter on the next step of the
    /// world, if any (`Player`).
    fn player_move(&mut self, body: usize) -> Option<Move> {
        let every = if self.players[body] == Player::Paced {
            PACED_EVERY
        } else {
            MOVE_EVERY
        };
        if !self.next_random().is_multiple_of(every) {
            return None;
        }
        let pick = self.next_random() % 10;
        match self.players[body] {
            Player::Paced => match pick {
                0..=3 => Some(Move::Jab),
                4..=6 => Some(Move::Cross),
                7 => Some(Move::StepIn),
                8 => Some(Move::StepOut),
                _ => None,
            },
            Player::Random => match pick {
                0 | 1 => Some(Move::Jab),
                2 | 3 => Some(Move::Cross),
                4 => Some(Move::StepIn),
                5 => Some(Move::StepOut),
                _ => None,
            },
            Player::Idle => None,
            Player::Pressing => {
                if self.world.hips_room(body) > IN_REACH {
                    match pick {
                        0..=6 => Some(Move::StepIn),
                        7 => Some(Move::Jab),
                        8 => Some(Move::Cross),
                        _ => None,
                    }
                } else {
                    match pick {
                        0..=2 => Some(Move::Jab),
                        3..=5 => Some(Move::Cross),
                        6 => Some(Move::StepIn),
                        7 => Some(Move::StepOut),
                        _ => None,
                    }
                }
            }
        }
    }

    /// Either fighter's hips are within `SIDE_ROOM` of a side of the world.
    fn near_sides(&self) -> bool {
        (0..2).any(|body| {
            let (rig, frame) = fighter_of(&self.world, body);
            let x = self.world.bones[rig.pelvis].b.x;
            let room = SIDE_ROOM * frame.height;
            x < room || x > crate::scenarios::SCENARIO_WIDTH - room
        })
    }

    /// Plays both fighters' actions (`action_size` numbers each, the left
    /// fighter's first) and the world's steps until their next actions'
    /// start, the players telling them their moves on the way: what came of
    /// them for each fighter. A try that ended starts again for both, and
    /// what each sees then is from the new start: at either fighter's fall,
    /// knockout or straying, or, in practice that fights on
    /// (`Practice::fight_on`), only at the time limit or the world's sides,
    /// a fighter down or getting up taking no action meanwhile.
    fn step(&mut self, actions: &[f32]) -> [FighterStep; 2] {
        let size = actions.len() / 2;
        let acting = [0, 1].map(|body| self.world.ai_due(body).is_some());
        for body in 0..2 {
            if acting[body] {
                self.world
                    .act_for_ai(body, &actions[body * size..(body + 1) * size]);
            }
        }
        let most_try = self
            .practice
            .max_try
            .or(self.practice.fight_on.then_some(FIGHT_ON_TRY));
        let dt = self.world.materials.fixed_dt;
        let mut judged: [Option<Judged>; 2] = [None, None];
        let mut played = 0.0;
        loop {
            let waiting = (0..2).any(|body| acting[body] && judged[body].is_none());
            if acting.iter().any(|&on| on) && !waiting {
                break;
            }
            // Neither acting (both down): on until one is to act again, or
            // the try's time is up.
            if !acting.iter().any(|&on| on)
                && ((0..2).any(|body| self.world.ai_due(body).is_some())
                    || most_try.is_some_and(|most| self.try_seconds + played >= most))
            {
                break;
            }
            let mut input = InputState::default();
            for body in 0..2 {
                if let Some(made) = self.player_move(body) {
                    input.moves[body] = Some((body, made));
                }
            }
            self.world
                .step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            self.tally.seconds += dt;
            played += dt;
            for punch in self.world.landed_punches() {
                if punch.struck == Struck::Head {
                    self.tally.head_hits += 1;
                    if let Some(at) = self.hit_at.get_mut(punch.on) {
                        *at = self.try_seconds + played;
                    }
                }
            }
            self.world.practise_ais();
            for (body, slot) in judged.iter_mut().enumerate() {
                if acting[body] {
                    if let Some(came) = self.world.take_judged(body) {
                        *slot = Some(came);
                    }
                }
            }
        }
        self.try_seconds += played;
        // A fall is the fighter's own failure; a knockout and straying end
        // its run of actions too, but as a time limit does. Hurting itself,
        // a joint slipped out of place or torn apart, ends nothing: it is
        // counted as it happens (`Tally::injuries`).
        let own: [Option<Ended>; 2] = [0, 1].map(|body| {
            let came = judged[body].as_ref()?;
            if came.knocked_out {
                Some(Ended::TimeUp)
            } else if came.fell {
                Some(Ended::Fell)
            } else if came.strayed {
                Some(Ended::Strayed)
            } else {
                None
            }
        });
        let time_up =
            most_try.is_some_and(|most| self.try_seconds + 1e-9 >= most) || self.near_sides();
        let over = time_up || (!self.practice.fight_on && own.iter().any(Option::is_some));
        // A leg flung out, counted as it is flung, for the log: it ends
        // nothing. Falls, knockouts and strays counted as they come.
        for (body, came) in judged.iter().enumerate() {
            let Some(came) = came else {
                continue;
            };
            if came.flung && !self.flung[body] {
                self.tally.flings += 1;
                self.tally.flings_by_move[came.clip.index()] += 1;
                self.tally.flings_after_hits +=
                    u32::from(self.try_seconds - self.hit_at[body] < 0.5);
            }
            self.flung[body] = came.flung;
            if came.injured && !self.hurt[body] {
                self.tally.injuries += 1;
            }
            self.hurt[body] |= came.injured;
            self.tally.knockouts += u32::from(came.knocked_out);
            self.tally.falls += u32::from(own[body] == Some(Ended::Fell));
            self.tally.strays += u32::from(own[body] == Some(Ended::Strayed));
        }
        if over {
            self.tally.tries += 1;
        }
        let one_ai = self.one_ai;
        let nothing = vec![0.0; self.seen_size];
        let rewards = judged
            .each_ref()
            .map(|came| came.as_ref().map_or(0.0, |came| came.reward as f32));
        let amps = judged.each_ref().map(|came| match came {
            Some(came) if one_ai && came.amp.len() == AMP_FEATURES => came.amp.clone(),
            _ if one_ai => vec![0.0; AMP_FEATURES],
            _ => Vec::new(),
        });
        let blows = judged
            .each_ref()
            .map(|came| came.as_ref().is_some_and(|came| came.blow));
        let afters = judged.map(|came| came.map_or_else(|| nothing.clone(), |came| came.after));
        let seen: Vec<Vec<f32>> = if over {
            let both = self.reset();
            let half = both.len() / 2;
            vec![both[..half].to_vec(), both[half..].to_vec()]
        } else {
            (0..2)
                .map(|body| {
                    self.world
                        .ai_due(body)
                        .map_or_else(|| nothing.clone(), <[f32]>::to_vec)
                })
                .collect()
        };
        let clips = [0, 1].map(|body| self.world.ai_clip(body).expect("a fighter the AI moves"));
        let [seen_left, seen_right]: [Vec<f32>; 2] = seen.try_into().expect("two fighters");
        let [after_left, after_right] = afters;
        let ended = [0, 1].map(|body| own[body].or(over.then_some(Ended::TimeUp)));
        let labels = [0, 1].map(|body| {
            self.world
                .ai_label(body)
                .map_or(Vec::new(), <[f32]>::to_vec)
        });
        let [amp_left, amp_right] = amps;
        let [label_left, label_right] = labels;
        [
            FighterStep {
                seen: seen_left,
                after: after_left,
                reward: rewards[0],
                ended: ended[0],
                clip: clips[0],
                label: label_left,
                amp: amp_left,
                acted: acting[0],
                blow: blows[0],
            },
            FighterStep {
                seen: seen_right,
                after: after_right,
                reward: rewards[1],
                ended: ended[1],
                clip: clips[1],
                label: label_right,
                amp: amp_right,
                acted: acting[1],
                blow: blows[1],
            },
        ]
    }

    /// Each of the left fighter's bones, both ends, in its own frame (body
    /// heights, facing +x), as `training::Env::bones` gives them.
    pub fn bones(&self) -> Vec<[f32; 4]> {
        let (_, frame) = fighter_of(&self.world, 0);
        let body = self.world.bodies[0].fighter.as_ref().map(|rig| rig.pelvis);
        let own = body.map(|pelvis| self.world.bones[pelvis].body);
        self.world
            .bones
            .iter()
            .filter(|bone| Some(bone.body) == own)
            .map(|bone| {
                let (a, b) = (frame.own(bone.a), frame.own(bone.b));
                [a.0 as f32, a.1 as f32, b.0 as f32, b.1 as f32]
            })
            .collect()
    }
}

/// The game's two fighters `spacing` body heights apart, built on
/// `settings`, settled in their stances as the game settles them before the
/// AI takes them, and handed to training (`World::hand_the_ais_to_training`)
/// as `practice` says: the AI seeing its last action, and what blows taken
/// and its muscles' work cost it (`World::price_the_ais`).
fn start_world(
    settings: &[String],
    spacing: f64,
    stray_limit: Option<f64>,
    one_ai: bool,
    teacher: Option<&'static TrainedAis>,
    practice: &Practice,
) -> World {
    let mut materials = Materials {
        fighters_by_ai: true,
        // As the game plays it: each substep's soft work worked out once
        // for its passes, the same to the last bit and faster.
        reuse_soft_work: true,
        ..Materials::default()
    };
    let settings = crate::parse_settings(settings).unwrap_or_else(|error| panic!("{error}"));
    crate::apply_settings(&mut materials, &settings).unwrap_or_else(|error| panic!("{error}"));
    // The settings laid over the body the AI learns on, not under it.
    let mut world = create_side_fighters_with(materials, spacing, &settings);
    let dt = world.materials.fixed_dt;
    for _ in 0..SETTLE_STEPS {
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
    }
    world.hand_the_ais_to_training(stray_limit, one_ai, teacher, practice.last_action);
    world.price_the_ais(practice.blow_cost, practice.effort_cost);
    world
}

/// Many pairs of fighters practising at once, played on all cores, each
/// fighter one of the learner's (`training::VecEnv`'s counterpart): fighter
/// `2 * pair + side`, the left fighter of each pair first.
pub struct PairVecEnv {
    pairs: Vec<PairEnv>,
    threads: usize,
}

impl PairVecEnv {
    /// `fighters / 2` pairs (at least one) practising as `practice` says, on
    /// `threads` threads, the fighters built on `settings`; with `one_ai`,
    /// the one AI for all moves learns (`one_ai.rs`), copying the moves' own
    /// AIs in the folder `teacher` names first, if given (a run's `ais/`).
    pub fn new(
        fighters: usize,
        threads: usize,
        settings: &[String],
        practice: Practice,
        one_ai: bool,
        teacher: Option<&std::path::Path>,
    ) -> Result<PairVecEnv, String> {
        let teacher: Option<&'static TrainedAis> = match teacher {
            Some(folder) => Some(Box::leak(Box::new(TrainedAis::from_folder(folder)?))),
            None => None,
        };
        Ok(PairVecEnv::with(
            fighters, threads, settings, practice, one_ai, teacher,
        ))
    }

    fn with(
        fighters: usize,
        threads: usize,
        settings: &[String],
        practice: Practice,
        one_ai: bool,
        teacher: Option<&'static TrainedAis>,
    ) -> PairVecEnv {
        let one = PairEnv::new(settings, practice, one_ai, teacher);
        let pairs = (0..(fighters / 2).max(1))
            .map(|index| {
                let mut env = one.clone();
                env.seed(practice.seed.wrapping_mul(1_000_003) + index as u64 + 1);
                env.reset();
                env
            })
            .collect();
        PairVecEnv {
            pairs,
            threads: threads.max(1),
        }
    }

    /// What the moves' own AIs would do for each fighter's action now, if
    /// the one AI copies them (`one_ai::teacher_action`): `action_size`
    /// numbers a fighter, fighter after fighter; empty otherwise.
    pub fn labels(&self) -> Vec<f32> {
        self.pairs.iter().flat_map(PairEnv::labels).collect()
    }

    /// How many fighters practise: two a pair.
    pub fn len(&self) -> usize {
        2 * self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// How many numbers each fighter's AI sees.
    pub fn observation_size(&self) -> usize {
        self.pairs[0].world.ai_due(0).map_or(0, <[f32]>::len)
    }

    pub fn action_size(&self) -> usize {
        self.pairs[0].action_size()
    }

    /// Every pair back at a try's start; what each fighter sees.
    pub fn reset(&mut self) -> Vec<f32> {
        self.pairs.iter_mut().flat_map(PairEnv::reset).collect()
    }

    /// Plays each fighter's action (`action_size` numbers each, fighter after
    /// fighter), as `training::VecEnv::step` does for fighters practising
    /// alone.
    pub fn step(&mut self, actions: &[f32]) -> Stepped {
        let per_thread = self.pairs.len().div_ceil(self.threads);
        let size = self.action_size();
        let mut results: Vec<FighterStep> = Vec::with_capacity(self.len());
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .pairs
                .chunks_mut(per_thread)
                .zip(actions.chunks(per_thread * 2 * size))
                .map(|(pairs, actions)| {
                    scope.spawn(move || {
                        pairs
                            .iter_mut()
                            .zip(actions.chunks(2 * size))
                            .flat_map(|(pair, actions)| pair.step(actions))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                results.extend(handle.join().expect("a practice thread"));
            }
        });
        let mut stepped = Stepped {
            seen: Vec::new(),
            seen_after: Vec::new(),
            rewards: Vec::with_capacity(results.len()),
            ended: Vec::with_capacity(results.len()),
            clips: Vec::with_capacity(results.len()),
            labels: Vec::new(),
            amp: Vec::new(),
            acted: Vec::with_capacity(results.len()),
            blows: Vec::with_capacity(results.len()),
        };
        for result in results {
            stepped.seen.extend(result.seen);
            stepped.seen_after.extend(result.after);
            stepped.rewards.push(result.reward);
            stepped.ended.push(result.ended);
            stepped.clips.push(result.clip);
            stepped.labels.extend(result.label);
            stepped.amp.extend(result.amp);
            stepped.acted.push(result.acted);
            stepped.blows.push(result.blow);
        }
        stepped
    }

    /// The move each fighter follows now.
    pub fn clips(&self) -> Vec<Clip> {
        self.pairs
            .iter()
            .flat_map(|pair| [0, 1].map(|body| pair.world.ai_clip(body).expect("an AI's move")))
            .collect()
    }

    /// The first pair's left fighter's bones (`PairEnv::bones`).
    pub fn bones(&self) -> Vec<[f32; 4]> {
        self.pairs[0].bones()
    }

    /// What the practice came to since the last look, for training's log:
    /// the seconds played, the tries, and falls, knockouts, strays (the
    /// hips') and punches landing on a head a fighter-minute, and legs flung
    /// out (`follow::leg_flung`, counted, ending nothing), in all, by move,
    /// and within half a second of a punch landing on the fighter's head.
    pub fn practice_line(&mut self) -> String {
        let mut tally = Tally::default();
        for pair in &mut self.pairs {
            tally.add(&pair.tally);
            pair.tally = Tally::default();
        }
        let minutes = (2.0 * tally.seconds / 60.0).max(1e-9);
        format!(
            "pairs seconds={:.1} tries={} falls_a_minute={:.3} knockouts_a_minute={:.3} strays_a_minute={:.3} head_hits_a_minute={:.2} flings_a_minute={:.3}",
            tally.seconds,
            tally.tries,
            f64::from(tally.falls) / minutes,
            f64::from(tally.knockouts) / minutes,
            f64::from(tally.strays) / minutes,
            f64::from(tally.head_hits) / minutes,
            f64::from(tally.flings) / minutes,
        ) + &format!(
            " injuries_a_minute={:.3}",
            f64::from(tally.injuries) / minutes
        ) + &format!(
            " flings={} flings_after_hits={} flings_by_move={}",
            tally.flings,
            tally.flings_after_hits,
            Clip::ALL
                .iter()
                .map(|clip| format!("{}:{}", clip.name(), tally.flings_by_move[clip.index()]))
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints, as one JSON object a line, what growing the one AI from one
    /// body to another needs to know of each (`tools/motion/grow_ai.py`):
    /// the body the released AI learned on (`as_the_ais_learned` as it
    /// stands) and the body `RP_SET` lays over it (`NAME=VALUE`, several
    /// separated by commas; a boxer's stance on stiff feet if not given):
    /// each joint's turn range as the one AI's action spans it
    /// (`one_ai::turn_ranges`), the action that holds every joint at its
    /// stance's turn, and what a fighter settled in its stance sees at the
    /// start of each try, at each of `START_SPACINGS` (`cargo test --release
    /// --lib print_bodies_for_growing -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints both bodies for growing the one AI; run with --ignored --nocapture"]
    fn print_bodies_for_growing() {
        let new = std::env::var("RP_SET")
            .unwrap_or_else(|_| "boxer_stance=true,fighter_toes=false".to_string());
        for (name, settings) in [("old", Vec::new()), ("new", vec![new])] {
            let starts: Vec<World> = START_SPACINGS
                .iter()
                .map(|&spacing| {
                    start_world(&settings, spacing, None, true, None, &Practice::default())
                })
                .collect();
            let world = &starts[0];
            let ranges = super::super::one_ai::turn_ranges(world, 0);
            let action = super::super::one_ai::free_action(world, 0, &[0.0; ACTION_SIZE]);
            let mut seen = Vec::new();
            for start in &starts {
                let mut world = start.clone();
                world.practise_ais();
                for body in 0..2 {
                    seen.push(
                        world
                            .ai_due(body)
                            .expect("a fighter at its first action's start")
                            .to_vec(),
                    );
                }
            }
            let list = |values: &[f64]| {
                values
                    .iter()
                    .map(|value| format!("{value:.6}"))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let ranges_json = ranges
                .iter()
                .map(|(low, high)| format!("[{low:.6},{high:.6}]"))
                .collect::<Vec<_>>()
                .join(",");
            let action: Vec<f64> = action.iter().map(|&value| f64::from(value)).collect();
            let seen_json = seen
                .iter()
                .map(|row| {
                    let row: Vec<f64> = row.iter().map(|&value| f64::from(value)).collect();
                    format!("[{}]", list(&row))
                })
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{{\"body\":\"{name}\",\"settings\":\"{}\",\"toes\":{},\"trunk\":{},\"ranges\":[{ranges_json}],\"stance_action\":[{}],\"seen\":[{seen_json}]}}",
                settings.join(","),
                has_toes(world, 0),
                super::super::one_ai::turns_trunk(world, 0),
                list(&action),
            );
        }
    }

    /// A pair practises: both fighters see as many numbers as the AIs that
    /// aim learned on, their rewards lie between 0 and 1, and what they see
    /// is finite throughout, tries ending and starting again.
    #[test]
    fn a_pair_practises_and_starts_again() {
        let practice = Practice {
            stray_limit: Some(0.5),
            max_try: Some(1.0),
            seed: 3,
            ..Practice::default()
        };
        let mut envs = PairVecEnv::with(2, 1, &[], practice, false, None);
        let size = envs.observation_size();
        assert_eq!(size, super::super::training::OBSERVATION_SIZE + 4 + 3);
        let act = envs.action_size();
        let seen = envs.reset();
        assert_eq!(seen.len(), 2 * size);
        let mut ends = 0;
        for _ in 0..45 {
            let stepped = envs.step(&vec![0.0; 2 * act]);
            assert_eq!(stepped.seen.len(), 2 * size);
            assert_eq!(stepped.seen_after.len(), 2 * size);
            assert!(stepped
                .seen
                .iter()
                .chain(&stepped.seen_after)
                .all(|x| x.is_finite()));
            assert!(stepped
                .rewards
                .iter()
                .all(|&reward| (0.0..=1.0).contains(&reward)));
            ends += stepped.ended.iter().filter(|ended| ended.is_some()).count();
        }
        // A one-second limit ends a try for both fighters at least once in
        // a second and a half.
        assert!(ends >= 2, "{ends} tries ended");
        println!("{}", envs.practice_line());
    }

    /// Plays 24 pairs practising as training plays them, each joint's turns
    /// chosen by the AIs in the folder `RP_AIS` names (a run's `ais/`; those
    /// built in if not) without noise and without learning, for `RP_SECONDS`
    /// (60) of practice each, and prints how the practice went
    /// (`PairVecEnv::practice_line`): what a run's AIs come to in the
    /// practice itself, in about a minute (`cargo test --release --lib
    /// print_pair_practice -- --ignored --nocapture`).
    #[test]
    #[ignore = "plays the pairs practice with trained AIs; run with --ignored --nocapture"]
    fn print_pair_practice() {
        let ais = match std::env::var("RP_AIS") {
            Ok(folder) => &*Box::leak(Box::new(
                super::super::ai_fighters::TrainedAis::from_folder(std::path::Path::new(&folder))
                    .expect("RP_AIS's AIs"),
            )),
            Err(_) => super::super::ai_fighters::trained_ais(),
        };
        let seconds: f64 = std::env::var("RP_SECONDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(60.0);
        let practice = Practice {
            stray_limit: Some(0.5),
            max_try: Some(20.0),
            seed: 11,
            ..Practice::default()
        };
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        // A folder with one AI for all moves practises as that AI learned.
        let one_ai = ais.one_for_all().is_some();
        let mut envs = PairVecEnv::with(48, threads, &[], practice, one_ai, None);
        let size = envs.observation_size();
        let mut seen = envs.reset();
        let mut clips = envs.clips();
        for _ in 0..(seconds * 30.0) as usize {
            let actions: Vec<f32> = seen
                .chunks(size)
                .zip(&clips)
                .flat_map(|(sees, &clip)| {
                    let policy = ais.one_for_all().unwrap_or_else(|| ais.policy(clip));
                    policy.act(&sees[..policy.inputs().min(sees.len())])
                })
                .collect();
            let stepped = envs.step(&actions);
            seen = stepped.seen;
            clips = stepped.clips;
        }
        println!("{}", envs.practice_line());
    }

    /// The one AI for all moves practises: what it sees has its size, and
    /// is finite, with the moves' own AIs' actions to copy for every fighter
    /// and what each did over its action for the judge, every step.
    #[test]
    fn the_one_ai_practises_with_teachers_to_copy() {
        let practice = Practice {
            stray_limit: Some(0.5),
            max_try: Some(1.0),
            seed: 5,
            ..Practice::default()
        };
        let teacher = super::super::ai_fighters::per_move_ais();
        let mut envs = PairVecEnv::with(2, 1, &[], practice, true, Some(teacher));
        let size = envs.observation_size();
        assert_eq!(size, super::super::one_ai::FREE_OBSERVATION);
        let act = envs.action_size();
        envs.reset();
        let mut labels = envs.labels();
        assert_eq!(labels.len(), 2 * act);
        for _ in 0..40 {
            // The teachers move the fighters, as the one AI's first copying
            // does.
            let stepped = envs.step(&labels);
            assert_eq!(stepped.seen.len(), 2 * size);
            assert_eq!(stepped.labels.len(), 2 * act);
            assert_eq!(stepped.amp.len(), 2 * AMP_FEATURES);
            assert!(stepped
                .seen
                .iter()
                .chain(&stepped.labels)
                .chain(&stepped.amp)
                .all(|x| x.is_finite()));
            assert!(stepped.labels.iter().all(|x| (-1.0..=1.0).contains(x)));
            labels = stepped.labels;
        }
    }
}
