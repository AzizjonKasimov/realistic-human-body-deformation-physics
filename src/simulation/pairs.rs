//! Two fighters the AI moves practising against each other in the game's own
//! world (`train_env --pairs`): the world `Materials::fighters_by_ai` builds,
//! both fighters moved exactly as the game moves them (`ai_fighters.rs`),
//! their moves told them by a player as the game's are, but each joint's
//! turns chosen by the AI learning (`World::act_for_ai`) in place of the AIs
//! built in. They walk in, punch, take each other's punches, and step back by
//! the game's own rules, so the AI learns to stay up under real blows as the
//! game deals them, not just under the shoves of practising alone
//! (`training::Practice::pushes`); with `pushes` they take those shoves as
//! well, at random moments, standing and stepping (`PairEnv::shove_due`).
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

use std::ops::Range;
use std::sync::Arc;

use super::ai_fighters::{Judged, TrainedAis};
use super::follow::{fighter_of, has_toes};
use super::one_ai::AMP_FEATURES;
use super::practice_pool::Pool;
use super::training::{Clip, Ended, Practice, Stepped, ACTION_SIZE, POSE_JOINTS, STEPS_PER_ACTION};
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
    /// Seconds until each fighter's next shove (`Practice::pushes`), drawn
    /// anew at each try's start and after each shove; never without pushes.
    push_left: [f64; 2],
    /// Each fighter is to start this try dropped to the floor, on its
    /// first step (`Practice::start_down`).
    drop_at_start: [bool; 2],
    /// The one AI for all moves learns (`one_ai.rs`).
    one_ai: bool,
    tally: Tally,
    /// How many numbers each fighter sees, for one that sees nothing now.
    seen_size: usize,
    /// The world's seconds played so far of a stretch with both fighters
    /// down, which the steps play an action's length at a time (`step`);
    /// and whether they do (`false` plays a stretch in one step, as before,
    /// for the test that cutting it changes nothing).
    stretch: Option<f64>,
    cut: bool,
    /// The world's steps the last `step` played; and, for `train_env
    /// --bench` (`StepTimes`), the seconds its start again took by `clock`,
    /// the clock handed in (`PairVecEnv::time_steps`), if any.
    played: u32,
    reset_seconds: f64,
    clock: Option<PhaseClock>,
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
            push_left: [f64::INFINITY; 2],
            drop_at_start: [false; 2],
            one_ai,
            tally: Tally::default(),
            seen_size: 0,
            stretch: None,
            cut: true,
            played: 0,
            reset_seconds: 0.0,
            clock: None,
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

    /// A random number from 0 up to 1.
    fn uniform(&mut self) -> f64 {
        (self.next_random() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Seconds until a fighter's next shove, as practising alone draws them
    /// (`training::Env::next_push`): an exponential wait of
    /// `Practice::pushes` on average, at least a third of a second; never,
    /// and no number drawn, without pushes, so that practice without them
    /// plays as before.
    fn next_push(&mut self) -> f64 {
        match self.practice.pushes {
            Some(mean) => {
                let uniform = self.uniform();
                (mean * -libm::log(1.0 - uniform)).max(1.0 / 3.0)
            }
            None => f64::INFINITY,
        }
    }

    /// A shove for fighter `body` on the step about to be played, `dt`
    /// seconds long, if its wait is over (`Practice::pushes`), as practising
    /// alone shoves (`training::Env::push_now`): four in five back, as a
    /// landed punch shoves, of 10 to 30 newton seconds, one in five forward,
    /// of 5 to 15; none for a fighter that is down, whose wait starts again.
    /// Real punches land in pairs too, but not on a fighter stepping back
    /// alone, standing, or between blows: the released AI fell 92 times in
    /// the 40 check fights and only 5 within half a second of a blow
    /// (`print_ai_falls`, 2026-12-11).
    fn shove_due(&mut self, body: usize, dt: f64) -> Option<Move> {
        if self.practice.pushes.is_none() {
            return None;
        }
        self.push_left[body] -= dt;
        if self.push_left[body] > 0.0 {
            return None;
        }
        self.push_left[body] = self.next_push();
        if self.world.fighter_fallen(body) {
            return None;
        }
        let back = self.uniform() < 0.8;
        let size = self.uniform();
        let newton_seconds = if back {
            10.0 + 20.0 * size
        } else {
            -(5.0 + 10.0 * size)
        };
        Some(Move::Shoved(libm::round(newton_seconds) as i32))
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
        self.stretch = None;
        self.hit_at = [f64::NEG_INFINITY; 2];
        self.flung = [false; 2];
        self.hurt = [false; 2];
        self.push_left = [self.next_push(), self.next_push()];
        // No number drawn without `start_down`, so that practice without it
        // plays as before.
        if self.practice.start_down > 0.0 {
            for body in 0..2 {
                self.drop_at_start[body] = self.uniform() < self.practice.start_down;
            }
        }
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

    /// What a step that played an action's length of a stretch with both
    /// fighters down gives each fighter: nothing seen, no reward, no action
    /// taken, the try going on; what the step that ends the stretch would
    /// give a fighter not yet to act.
    fn going_on(&self) -> [FighterStep; 2] {
        let nothing = vec![0.0; self.seen_size];
        [0, 1].map(|body| FighterStep {
            seen: nothing.clone(),
            after: nothing.clone(),
            reward: 0.0,
            ended: None,
            clip: self.world.ai_clip(body).expect("a fighter the AI moves"),
            label: self
                .world
                .ai_label(body)
                .map_or(Vec::new(), <[f32]>::to_vec),
            amp: if self.one_ai {
                vec![0.0; AMP_FEATURES]
            } else {
                Vec::new()
            },
            acted: false,
            blow: false,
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
        // A fighter starting this try on the floor (`Practice::start_down`)
        // is dropped limp for 0.4 to 1 s, shoved 20 to 50 newton seconds
        // forward or back as it goes, so that it lies on its front or its
        // back, and gets itself up (`Materials::ai_gets_up`).
        for body in 0..2 {
            if std::mem::take(&mut self.drop_at_start[body]) {
                let limp_for = 0.4 + 0.6 * self.uniform();
                let size = 20.0 + 30.0 * self.uniform();
                let newton_seconds = if self.uniform() < 0.5 { size } else { -size };
                self.world.drop_fighter(body, limp_for, newton_seconds);
            }
        }
        let most_try = self
            .practice
            .max_try
            .or(self.practice.fight_on.then_some(FIGHT_ON_TRY));
        let dt = self.world.materials.fixed_dt;
        let mut judged: [Option<Judged>; 2] = [None, None];
        // A stretch with both fighters down goes on from where the step
        // before left it.
        let stretch = self.stretch.take();
        let mut played = if acting.iter().any(|&on| on) {
            0.0
        } else {
            stretch.unwrap_or(0.0)
        };
        self.played = 0;
        self.reset_seconds = 0.0;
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
            // Neither acting, and an action's length of the world played:
            // the stretch goes on over the next steps, an action's length
            // each, so that no other pair waits seconds for this one while
            // a fighter gets up. The world plays just the steps it would
            // have played in one go, its seconds carried on unchanged.
            if self.cut && !acting.iter().any(|&on| on) && self.played as usize >= STEPS_PER_ACTION
            {
                self.stretch = Some(played);
                return self.going_on();
            }
            let mut input = InputState::default();
            for body in 0..2 {
                if let Some(made) = self.player_move(body) {
                    input.moves[body] = Some((body, made));
                }
            }
            // Shoves from outside (`Practice::pushes`), beside the players'
            // moves.
            for body in 0..2 {
                if let Some(shove) = self.shove_due(body, dt) {
                    input.moves[2 + body] = Some((body, shove));
                }
            }
            self.world
                .step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            self.tally.seconds += dt;
            played += dt;
            self.played += 1;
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
            self.tally.falls += u32::from(own[body] == Some(Ended::Fell) || came.went_down);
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
            let began = self.clock.map(|clock| clock());
            let both = self.reset();
            if let (Some(clock), Some(began)) = (self.clock, began) {
                self.reset_seconds = clock() - began;
            }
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
        // Each substep's soft work worked out afresh in every pass, which
        // plays the same to the last bit as keeping it (as the game does):
        // with eight pairs stepping at once the kept work's 0.8 MB a pair
        // overflows the shared cache, and practice gave 776 samples a second
        // without it against 654 with it (`train_env --bench`, 2026-12-06).
        reuse_soft_work: false,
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
    world.price_the_ais(practice);
    world
}

/// What one pair's step gave, with the world steps it played and the time
/// its start again took (`PairEnv::played`, `PairEnv::reset_seconds`).
struct PairStepped {
    steps: [FighterStep; 2],
    played: u32,
    reset_seconds: f64,
}

/// A pair's step as the practice threads play it (`practice_pool::Pool`).
fn play_pair(pair: &mut PairEnv, actions: &[f32]) -> PairStepped {
    let steps = pair.step(actions);
    PairStepped {
        steps,
        played: pair.played,
        reset_seconds: pair.reset_seconds,
    }
}

/// Many pairs of fighters practising at once, played on all cores, each
/// fighter one of the learner's (`training::VecEnv`'s counterpart): fighter
/// `2 * pair + side`, the left fighter of each pair first. Threads kept for
/// the whole practice step the pairs, each taking the next pair waiting
/// (`practice_pool`); pairs handed in together (`start`) are waited for
/// together (`wait`), apart from any others under way, so that the threads
/// can go on stepping some pairs while the learner reads what others gave.
pub struct PairVecEnv {
    pool: Pool<PairEnv, PairStepped>,
    /// How many numbers each fighter sees and each fighter's AI turns.
    observation: usize,
    action: usize,
    /// Where its steps' time went, measured by `clock` once one is handed
    /// in (`time_steps`), and when each pair was last handed in by it.
    clock: Option<PhaseClock>,
    times: StepTimes,
    handed_in: Vec<f64>,
}

/// Where the time of `PairVecEnv`'s steps went, for `train_env --bench`:
/// summed over the waits timed since a clock was handed in
/// (`PairVecEnv::time_steps`), every time in seconds. A wait is for pairs
/// handed in together (`PairVecEnv::start`), all of them in a step.
#[derive(Clone, Debug, Default)]
pub struct StepTimes {
    /// Waits timed, and their time from the pairs' handing in to the wait's
    /// return.
    pub steps: u64,
    pub wall: f64,
    /// The threads that step the pairs; the busiest thread's time on each
    /// wait's pairs, and every thread's; and the time from the handing in
    /// until the first pair began.
    pub threads: usize,
    pub busiest: f64,
    pub busy: f64,
    pub first_began: f64,
    /// Each pair's step: how many were played, all their time, and the
    /// slowest pair's in each wait.
    pub pair_steps: u64,
    pub pair_seconds: f64,
    pub slowest_pair: f64,
    /// The world's steps the pairs played, and those of pair-steps longer
    /// than an action's: how many such pair-steps, their world steps, and
    /// their time; and pair-steps in which neither fighter took an action
    /// (both down, `PairEnv::stretch`).
    pub world_steps: u64,
    pub long_pair_steps: u64,
    pub long_world_steps: u64,
    pub long_seconds: f64,
    pub idle_pair_steps: u64,
    /// Tries started again within the steps, and their time.
    pub resets: u64,
    pub reset_seconds: f64,
}

impl StepTimes {
    /// The pairs of one wait added, handed in at `handed_in` and waited for
    /// until `now`: each pair's step with the thread that stepped it and
    /// when that began and ended, of `threads` threads.
    fn add(
        &mut self,
        pairs: &[(PairStepped, usize, f64, f64)],
        threads: usize,
        handed_in: f64,
        now: f64,
    ) {
        self.steps += 1;
        self.wall += now - handed_in;
        self.threads = threads;
        let mut busy = vec![0.0; threads];
        let mut slowest: f64 = 0.0;
        let mut first = f64::INFINITY;
        for (stepped, worker, began, ended) in pairs {
            let seconds = ended - began;
            busy[*worker] += seconds;
            first = first.min(*began);
            slowest = slowest.max(seconds);
            self.pair_steps += 1;
            self.pair_seconds += seconds;
            self.world_steps += u64::from(stepped.played);
            if stepped.played as usize > super::training::STEPS_PER_ACTION {
                self.long_pair_steps += 1;
                self.long_world_steps += u64::from(stepped.played);
                self.long_seconds += seconds;
            }
            if stepped.steps.iter().all(|fighter| !fighter.acted) {
                self.idle_pair_steps += 1;
            }
            if stepped.reset_seconds > 0.0 {
                self.resets += 1;
                self.reset_seconds += stepped.reset_seconds;
            }
        }
        self.busiest += busy.iter().copied().fold(0.0, f64::max);
        self.busy += busy.iter().sum::<f64>();
        self.slowest_pair += slowest;
        if first.is_finite() {
            self.first_began += first - handed_in;
        }
    }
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
        let observation = one.world.ai_due(0).map_or(0, <[f32]>::len);
        let action = one.action_size();
        let pairs: Vec<PairEnv> = (0..(fighters / 2).max(1))
            .map(|index| {
                let mut env = one.clone();
                env.seed(practice.seed.wrapping_mul(1_000_003) + index as u64 + 1);
                env.reset();
                env
            })
            .collect();
        let count = pairs.len();
        PairVecEnv {
            pool: Pool::new(pairs, threads, play_pair),
            observation,
            action,
            clock: None,
            times: StepTimes::default(),
            handed_in: vec![0.0; count],
        }
    }

    /// Times its steps from now on by `clock` (seconds, as
    /// `World::time_phases` takes one, so that the browser build needs no
    /// `std::time`), afresh; `None` stops timing them.
    pub fn time_steps(&mut self, clock: Option<PhaseClock>) {
        self.clock = clock;
        self.times = StepTimes::default();
        self.pool.time_by(clock);
        self.pool.each(|pair| pair.clock = clock);
    }

    /// Where its steps' time went since `time_steps` handed it a clock.
    pub fn step_times(&self) -> &StepTimes {
        &self.times
    }

    /// What the moves' own AIs would do for each fighter's action now, if
    /// the one AI copies them (`one_ai::teacher_action`): `action_size`
    /// numbers a fighter, fighter after fighter; empty otherwise.
    pub fn labels(&self) -> Vec<f32> {
        self.pool.each(|pair| pair.labels()).concat()
    }

    /// How many fighters practise: two a pair.
    pub fn len(&self) -> usize {
        2 * self.pool.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pool.len() == 0
    }

    /// How many pairs practise.
    pub fn pairs(&self) -> usize {
        self.pool.len()
    }

    /// How many numbers each fighter's AI sees.
    pub fn observation_size(&self) -> usize {
        self.observation
    }

    pub fn action_size(&self) -> usize {
        self.action
    }

    /// Every pair back at a try's start; what each fighter sees.
    pub fn reset(&mut self) -> Vec<f32> {
        self.pool.each(PairEnv::reset).concat()
    }

    /// Plays each fighter's action (`action_size` numbers each, fighter after
    /// fighter), as `training::VecEnv::step` does for fighters practising
    /// alone: every pair handed in at once and waited for.
    pub fn step(&mut self, actions: &[f32]) -> Stepped {
        let all = 0..self.pool.len();
        self.start(all.clone(), actions);
        self.wait(all)
    }

    /// Hands pairs `pairs` in to play their fighters' actions
    /// (`action_size` numbers each, the pairs' fighters in turn, the left
    /// fighter of each pair first) on the practice threads, and returns at
    /// once: `wait` gives what came of them. A pair must be waited for
    /// before it is handed in again.
    pub fn start(&mut self, pairs: Range<usize>, actions: &[f32]) {
        assert_eq!(
            actions.len(),
            2 * self.action * pairs.len(),
            "two fighters' actions a pair"
        );
        if let Some(clock) = self.clock {
            let now = clock();
            self.handed_in[pairs.clone()].fill(now);
        }
        self.pool.start(pairs, actions, 2 * self.action);
    }

    /// Waits for pairs `pairs`, handed in together by `start`, and gives what
    /// came of each of their fighters' actions, fighter after fighter, as
    /// `step` does for all of them.
    pub fn wait(&mut self, pairs: Range<usize>) -> Stepped {
        let handed_in = self.handed_in.get(pairs.start).copied().unwrap_or(0.0);
        let results = self.pool.wait(pairs);
        if let Some(clock) = self.clock {
            self.times
                .add(&results, self.pool.threads(), handed_in, clock());
        }
        let count = 2 * results.len();
        let mut stepped = Stepped {
            seen: Vec::with_capacity(count * self.observation),
            seen_after: Vec::with_capacity(count * self.observation),
            rewards: Vec::with_capacity(count),
            ended: Vec::with_capacity(count),
            clips: Vec::with_capacity(count),
            labels: Vec::new(),
            amp: Vec::new(),
            acted: Vec::with_capacity(count),
            blows: Vec::with_capacity(count),
        };
        for (result, ..) in results {
            for fighter in result.steps {
                stepped.seen.extend(fighter.seen);
                stepped.seen_after.extend(fighter.after);
                stepped.rewards.push(fighter.reward);
                stepped.ended.push(fighter.ended);
                stepped.clips.push(fighter.clip);
                stepped.labels.extend(fighter.label);
                stepped.amp.extend(fighter.amp);
                stepped.acted.push(fighter.acted);
                stepped.blows.push(fighter.blow);
            }
        }
        stepped
    }

    /// The move each fighter follows now.
    pub fn clips(&self) -> Vec<Clip> {
        self.pool
            .each(|pair| [0, 1].map(|body| pair.world.ai_clip(body).expect("an AI's move")))
            .concat()
    }

    /// The first pair's left fighter's bones (`PairEnv::bones`).
    pub fn bones(&self) -> Vec<[f32; 4]> {
        self.pool.with(0, |pair| pair.bones())
    }

    /// What the practice came to since the last look, for training's log:
    /// the seconds played, the tries, and falls, knockouts, strays (the
    /// hips') and punches landing on a head a fighter-minute, and legs flung
    /// out (`follow::leg_flung`, counted, ending nothing), in all, by move,
    /// and within half a second of a punch landing on the fighter's head.
    pub fn practice_line(&mut self) -> String {
        let mut tally = Tally::default();
        for taken in self.pool.each(|pair| std::mem::take(&mut pair.tally)) {
            tally.add(&taken);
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

    /// With `Practice::critic_inputs` each fighter's row ends with
    /// `CRITIC_INPUTS` numbers for the critics alone, all the AI saw before
    /// unchanged ahead of them: the floor pushing both feet of fighters
    /// standing in their stances, the other fighter's hips ahead, its fists
    /// ahead of its hips, one move flag set, and the two fighters' numbers
    /// as near mirror images as the fighters themselves.
    #[test]
    fn critic_inputs_follow_all_the_ai_sees() {
        use super::super::one_ai::CRITIC_INPUTS;
        let settings = vec![
            "boxer_stance=true".to_string(),
            "fighter_toes=false".to_string(),
        ];
        let practice = Practice {
            last_action: true,
            seed: 5,
            ..Practice::default()
        };
        let mut plain = PairEnv::new(&settings, practice, true, None);
        let mut told = PairEnv::new(
            &settings,
            Practice {
                critic_inputs: true,
                ..practice
            },
            true,
            None,
        );
        let act = plain.action_size();
        for round in 0..3 {
            let (a, b) = if round == 0 {
                (plain.reset(), told.reset())
            } else {
                // Each joint aimed at the middle of its range: the feet come
                // off the floor, which then pushes them no more.
                let actions = vec![0.0; 2 * act];
                let (a, b) = (plain.step(&actions), told.step(&actions));
                for body in 0..2 {
                    // What each saw as its action ended, for its critics too.
                    let (plain_after, told_after) = (&a[body].after, &b[body].after);
                    if !plain_after.is_empty() && plain_after.iter().any(|&x| x != 0.0) {
                        assert_eq!(told_after.len(), plain_after.len() + CRITIC_INPUTS);
                        assert_eq!(&told_after[..plain_after.len()], &plain_after[..]);
                    }
                }
                (
                    [a[0].seen.clone(), a[1].seen.clone()].concat(),
                    [b[0].seen.clone(), b[1].seen.clone()].concat(),
                )
            };
            let size = a.len() / 2;
            assert_eq!(b.len() / 2, size + CRITIC_INPUTS);
            let mut extras = Vec::new();
            for body in 0..2 {
                let row = &b[body * (size + CRITIC_INPUTS)..(body + 1) * (size + CRITIC_INPUTS)];
                assert_eq!(&row[..size], &a[body * size..(body + 1) * size]);
                if row.iter().all(|&x| x == 0.0) {
                    // Down, taking no action: nothing seen.
                    continue;
                }
                let extra = row[size..].to_vec();
                println!("round {round} fighter {body}: {extra:?}");
                assert!(extra.iter().all(|x| x.is_finite()));
                if round == 0 {
                    // Standing in their stances, about 0.26 kN on each foot.
                    assert!(extra[0] > 0.1 && extra[2] > 0.1, "feet: {extra:?}");
                }
                assert!(extra[4] > 0.3, "the other's hips: {extra:?}");
                assert!(extra[6] > 0.0 && extra[8] > 0.0, "its fists: {extra:?}");
                let flags = &extra[11..16];
                assert_eq!(
                    flags.iter().filter(|&&flag| flag == 1.0).count(),
                    1,
                    "{flags:?}"
                );
                assert!((0.0..=1.0).contains(&extra[16]));
                extras.push(extra);
            }
            // Each sees the other as it is once both have taken their turn,
            // the other's move's age included.
            if extras.len() == 2 {
                for (left, right) in extras[0].iter().zip(&extras[1]) {
                    assert!(
                        (left - right).abs() < 0.02 + 0.05 * left.abs(),
                        "{extras:?}"
                    );
                }
            }
        }
    }

    /// A stretch with both fighters down, played an action's length a step
    /// (`PairEnv::stretch`), plays the world just as it played in one step:
    /// two fighters flailing at random fall over and over in a try of four
    /// seconds, fighting on, and whatever each saw, was rewarded, and how
    /// its tries ended over its first 40 actions comes out the same to the
    /// last bit, the try's time running out within a stretch included.
    #[test]
    fn cutting_a_stretch_with_both_fighters_down_changes_nothing() {
        let practice = Practice {
            max_try: Some(4.0),
            fight_on: true,
            seed: 7,
            ..Practice::default()
        };
        let settings = vec![
            "boxer_stance=true".to_string(),
            "fighter_toes=false".to_string(),
        ];
        let mut whole = PairEnv::new(&settings, practice, true, None);
        let mut cut = whole.clone();
        whole.cut = false;
        let act = whole.action_size();
        let play = |env: &mut PairEnv| {
            // Each fighter's own random numbers, taken back for a step it
            // took no action in, so that each sees the same actions however
            // its steps are cut.
            let mut draws = [0x1234_5678_9abc_def1u64, 0x0fed_cba9_8765_4321];
            let mut taken: [Vec<Vec<u64>>; 2] = [Vec::new(), Vec::new()];
            let (mut cuts, mut ends) = (0, 0);
            while taken.iter().any(|actions| actions.len() < 40) {
                let before = draws;
                let mut actions = Vec::with_capacity(2 * act);
                for draw in &mut draws {
                    for _ in 0..act {
                        *draw ^= *draw << 13;
                        *draw ^= *draw >> 7;
                        *draw ^= *draw << 17;
                        actions.push((*draw >> 40) as f32 / (1u64 << 23) as f32 - 1.0);
                    }
                }
                let steps = env.step(&actions);
                cuts += usize::from(env.stretch.is_some());
                for (body, step) in steps.iter().enumerate() {
                    ends += usize::from(step.ended.is_some());
                    if !step.acted {
                        draws[body] = before[body];
                        continue;
                    }
                    if taken[body].len() < 40 {
                        let mut bits: Vec<u64> = step
                            .seen
                            .iter()
                            .chain(&step.after)
                            .map(|&x| u64::from(x.to_bits()))
                            .collect();
                        bits.push(u64::from(step.reward.to_bits()));
                        bits.push(match step.ended {
                            None => 0,
                            Some(Ended::Fell) => 1,
                            Some(Ended::TimeUp) => 2,
                            Some(Ended::Strayed) => 3,
                        });
                        taken[body].push(bits);
                    }
                }
            }
            (taken, cuts, ends)
        };
        let (in_one, _, _) = play(&mut whole);
        let (in_pieces, cuts, ends) = play(&mut cut);
        assert!(cuts > 0, "no stretch with both fighters down was cut");
        assert!(ends > 0, "no try ended");
        assert!(
            in_one == in_pieces,
            "cutting a stretch changed what the fighters saw"
        );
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
