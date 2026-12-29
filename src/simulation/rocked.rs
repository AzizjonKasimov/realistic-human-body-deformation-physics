//! A side-view fighter rocked by a punch to the head: concussed, but still on
//! its feet. Most blows to the head do nothing lasting; the harder a blow
//! turns the head, the likelier it concusses, and a concussed fighter who
//! stays up shows it for some seconds and stays a little worse for the rest of
//! the fight.
//!
//! What real fights and the research say (2026-12-15; `notes/
//! improving-the-engine.md` in the project's notes, Punches that hurt, has
//! every source):
//!
//! - Each head blow carries a chance of concussion that rises steeply with
//!   how fast it turns the head: 10% at 23.3 rad/s, 50% at 28.3, 90% at 33.2
//!   (Rowson et al. 2012, 300,977 head impacts and 57 concussions measured on
//!   football players, doi:10.1007/s10439-011-0392-4, their Table 3: a
//!   logistic curve, its slope in rad/s from their rotational acceleration's
//!   coefficient and their 225.5 s^-1 between acceleration and velocity).
//!   Real punches turn the head 8 to 11 rad/s on average in sparring, so one
//!   rarely concusses, and a hard one often does.
//! - No study shows several blows under that adding up within minutes: a
//!   blow's chance is its own. What is shared is what follows one that
//!   concusses: in 60 professional fights reviewed on video, the signs seen
//!   most were a knockdown, then walking or balance gone wrong, a vacant
//!   stare and slow movements, and the fighter concussed first lost 46 of 47
//!   (doi:10.1080/00913847.2020.1856631). Signs that clear within seconds let
//!   a fighter go on.
//! - A rocked fighter answers slower: a reading test after fights took 59.1
//!   s for fighters with head trauma against 41.0 s without, 44% longer
//!   (doi:10.1212/WNL.0b013e31821184c9), and two or three days on, a simple
//!   reaction was still 26 ms slower (193 to 219 ms; Eckner et al. 2011,
//!   doi:10.1016/j.pmrj.2010.12.003; Del Rossi 2017,
//!   doi:10.4085/1062-6050-52.6.02).
//! - A neck that does not brace lets a blow turn the head about 10% more
//!   (doi:10.1177/0363546513517869).
//! - A blow that throws the head concusses too, however little it turns it:
//!   at even odds at about 100 g (Towns et al. 2026, `THROWN_EVEN_ODDS`). A
//!   punch's throw is not counted: Olympic boxers' hardest threw a dummy's
//!   head at 58 g on average (Walilko, Viano and Bir 2005). A sledgehammer's
//!   is (`World::strike_head`).
//!
//! So each punch that lands on a head is watched for the most it changes the
//! head's turning within a blow's time, as a knockout is measured; then the
//! fighter is rocked with Rowson's chance for that turning, drawn from the
//! world's own numbers, so that a play is the same every time it is played.
//! Rocked, its muscles lose their tone for a moment (`ROCK_LAPSE_SECONDS`) by
//! as much as the blow came near a knockout, its legs giving and its guard
//! sagging, and come back over a second to a dazed fighter's: a little weaker
//! all over, its neck bracing less, until `Materials::rock_dazed_seconds`
//! have passed; meanwhile it takes the keys later, and for the rest of the
//! fight a little later than before. Nothing is scripted: the muscles give
//! less, and whether the fighter dips, staggers, or goes down is the
//! physics's and the AI's. How long each part lasts no study measures: that
//! is the game's, tuned on films. How deep the lapse goes
//! (`Materials::rock_depth`) is set so that about as many dazes end on the
//! floor as real ones do: the 60 fights' doctors saw 120 concussions, 46 of
//! them by a knockdown among other signs, 38 in 100 (30 to 47, by so few;
//! read off Figures 1 and 3 of their preprint, doi:10.1101/
//! 2020.04.28.20073221). In 126 one-minute bouts of the game on engine v0.42's
//! body (2026-12-27), a fighter was down within three seconds of 47 in 100 with
//! the game's 1.05, of 57 with the 1.1 it had, and of 29 with 1. It hangs on the
//! body and on how hard hits push, so `tools/cloud_bouts.ps1` tells it again after a
//! change to either.

use super::*;

/// The turning, in radians a second, at which a blow to the head concusses
/// at even odds, as `Materials::rock_even_odds` is built (Rowson et al. 2012:
/// 28.3 rad/s, 6,383 rad/s^2).
pub(super) const ROCK_EVEN_ODDS: f64 = 28.3;

/// How steeply the chance rises with the turning, per radian a second: their
/// curve rises from 10% at 23.3 rad/s to 90% at 33.2, the logit's 4.39 over
/// 9.9 rad/s (their coefficient of 0.002 per rad/s^2 times their 225.5 s^-1
/// gives 0.451; the table's own points give this).
const ROCK_SLOPE: f64 = 0.4439;

/// How hard a blow must throw the head, in g, to concuss at even odds, and how
/// steeply the chance rises with it, per g (Towns et al. 2026, doi:10.1007/
/// s10439-026-04437-7, arXiv:2507.09098: 47 impacts that concussed athletes in
/// seven sports and 3,805 that did not, measured by mouthguards; the slope is
/// their Extended Data Table 6's). How hard a blow throws the head told a
/// concussion better than how hard it turns it; ten of the 47 lost
/// consciousness.
const THROWN_EVEN_ODDS: f64 = 100.0;
const THROWN_SLOPE: f64 = 0.0904;

/// What an average man's head weighs, in kilograms, as the crash-test dummy's
/// (Hybrid III, 50th percentile): what a tool's blow, over in a few
/// thousandths of a second, throws before the neck has pulled at it.
const HEAD_KG: f64 = 4.54;

/// The least a tool's blow throws a head that is watched, in g: about an
/// average blow of a football game, which concusses once in a thousand.
const THROWN_LEAST: f64 = 25.0;

/// How many steps a punch's blow on a head is watched for after it lands:
/// the fist passes its momentum over 8 ms (`landed_fists::BLOW_SECONDS`) and a
/// blow is measured over 17 ms (`knockout::BLOW_SUBSTEPS`), so the most it
/// turns the head comes within the landing's step and the two after, as the
/// read-outs measure it (`print_ai_fight_punches`).
const BLOW_WATCH_STEPS: usize = 3;

/// How long a rocked fighter's muscles lose their tone, in seconds, as
/// `Materials::rock_lapse_seconds` is built, and how long they take to come
/// back to a dazed fighter's after it.
pub(super) const ROCK_LAPSE_SECONDS: f64 = 0.3;
const ROCK_RECOVER_SECONDS: f64 = 1.0;

/// How long a rocked fighter stays dazed, in seconds, as
/// `Materials::rock_dazed_seconds` is built: the signs a fight's doctors
/// watch for clear within seconds in a fighter allowed to go on (boxing
/// protects a fighter 8 s after a knockdown), and it comes back to itself
/// over the last `DAZE_FADE_SECONDS` of it.
pub(super) const ROCK_DAZED_SECONDS: f64 = 8.0;
const DAZE_FADE_SECONDS: f64 = 2.0;

/// The share of the lapse's loss of tone a dazed fighter keeps: a blow near a
/// knockout leaves its muscles about a fifth weaker while it is dazed.
const DAZED_SHARE: f64 = 0.25;

/// How much later a fighter takes its keys, in seconds: dazed, 44% of a
/// simple reaction of about 0.2 s, as the reading test after fights slowed;
/// for the rest of the fight once rocked, the 26 ms still measured days on.
const DAZED_LATE_SECONDS: f64 = 0.09;
const LASTING_LATE_SECONDS: f64 = 0.026;

/// The chance that a blow which changes a head's turning by `turn` radians a
/// second within it concusses, with even odds at `even_odds` (Rowson et al.
/// 2012's logistic curve).
pub(super) fn rock_chance(turn: f64, even_odds: f64) -> f64 {
    1.0 / (1.0 + libm::exp(-ROCK_SLOPE * (turn - even_odds)))
}

/// The turning, in radians a second, that concusses as often as a head thrown
/// at `thrown` g does, where a turning of `even_odds` does so at even odds.
fn as_turning(thrown: f64, even_odds: f64) -> f64 {
    let logit = THROWN_SLOPE * (thrown - THROWN_EVEN_ODDS);
    (even_odds + logit / ROCK_SLOPE).max(0.0)
}

/// A number from 0 to 1 drawn from `seed`, the same in every build
/// (SplitMix64's finaliser, integers only).
fn draw(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// What a blow to the head has done to a side-view fighter short of a
/// knockout (`rocked.rs`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rocked {
    /// A punch that landed on its head, being watched: the substeps left to
    /// watch it, and the most it has changed the head's turning within a
    /// blow's time so far, in radians a second.
    watch: Option<(usize, f64)>,
    /// How many such punches have been measured, and how hard the last one
    /// turned the head, in radians a second ([`World::head_blows`]).
    blows: (u32, f64),
    /// How long ago it was last rocked, in seconds, and how near a knockout
    /// that blow came, as a share of `Materials::knockout_turn`.
    since: Option<f64>,
    depth: f64,
    /// How many times it has been rocked.
    pub times: u32,
    /// The keys it has not taken yet, each with how long it still waits, in
    /// seconds, oldest first.
    waiting: Vec<(Move, f64)>,
}

impl Rocked {
    /// How much of its muscles' tone a fighter rocked `since` seconds ago, by
    /// a blow `depth` of the way to a knockout, has lost, dazed for
    /// `dazed` seconds after a lapse of `lapse`.
    fn lost(since: f64, depth: f64, lapse: f64, dazed: f64) -> f64 {
        let dazed_loss = depth * DAZED_SHARE;
        if since < lapse {
            depth
        } else if since < lapse + ROCK_RECOVER_SECONDS {
            let back = (since - lapse) / ROCK_RECOVER_SECONDS;
            depth + (dazed_loss - depth) * back
        } else if since < dazed {
            let left = (dazed - since) / DAZE_FADE_SECONDS;
            dazed_loss * left.min(1.0)
        } else {
            0.0
        }
    }
}

impl World {
    /// A punch landed on body `body`'s head: watch how hard its blow turns
    /// the head over the steps it takes to pass (`BLOW_WATCH_STEPS`).
    pub(super) fn watch_blow(&mut self, body: usize) {
        let substeps = BLOW_WATCH_STEPS * self.materials.substeps.max(1);
        if let Some(state) = self.bodies.get_mut(body) {
            let most = state.rocked.watch.map_or(0.0, |(_, most)| most);
            state.rocked.watch = Some((substeps, most));
        }
    }

    /// A tool strikes side-view fighter `body`'s skull with `load`, in the
    /// units of a bone's strength: the blow is watched as a punch's is, and
    /// how hard it throws the head counts as the turning that concusses as
    /// often (`as_turning`). One that counts for more than the turning that
    /// knocks out does so: at 128 g, a blow of 5.7 kN, if the skull stands it.
    pub(super) fn strike_head(&mut self, body: usize, load: f64) {
        let newtons = load / cover::LOAD_PER_NEWTON;
        let thrown = newtons / (HEAD_KG * STANDARD_GRAVITY);
        if thrown < THROWN_LEAST {
            return;
        }
        let turning = as_turning(thrown, self.materials.rock_even_odds);
        self.watch_blow(body);
        if let Some((_, most)) = &mut self.bodies[body].rocked.watch {
            *most = most.max(turning);
        }
        let limit = self.materials.knockout_turn;
        if turning > limit && !self.knocked_out(body) {
            self.knock_out(body, Measure::Turn, turning, limit);
        }
    }

    /// Whether a blow to body `body`'s head has just landed and is still being
    /// measured (`watch_blow`).
    pub(super) fn blow_watched(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .is_some_and(|state| state.rocked.watch.is_some())
    }

    /// Takes how much body `body`'s head turning has changed within a blow's
    /// time as a substep begins (`World::watch_heads`): while a punch's blow
    /// is watched, the most of it, and once it has passed, whether it rocked
    /// the fighter.
    pub(super) fn watch_rock(&mut self, body: usize, change: f64) {
        let Some(state) = self.bodies.get_mut(body) else {
            return;
        };
        let Some((left, most)) = state.rocked.watch else {
            return;
        };
        let most = most.max(change);
        if left > 1 {
            state.rocked.watch = Some((left - 1, most));
            return;
        }
        state.rocked.watch = None;
        state.rocked.blows = (state.rocked.blows.0 + 1, most);
        // A fighter knocked out is past being rocked.
        if self.knocked_out(body) {
            return;
        }
        let chance = rock_chance(most, self.materials.rock_even_odds);
        // Drawn from the world's own count of substeps and the blow itself,
        // not from which fighter took it, so that two fighters struck as
        // mirror images are rocked alike.
        let seed = self.substeps_begun ^ most.to_bits().rotate_left(17);
        if draw(seed) < chance {
            self.rock(body, most);
        }
    }

    /// Body `body` is rocked by a blow that changed its head's turning by
    /// `turn` radians a second: its muscles lose their tone at once, as far
    /// as the blow came to a knockout, and it is dazed from now.
    pub(super) fn rock(&mut self, body: usize, turn: f64) {
        let limit = self.materials.knockout_turn;
        let depth = if limit > 0.0 {
            (self.materials.rock_depth * turn / limit).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let skull = self.bodies[body]
            .fighter
            .as_ref()
            .map_or(MISSING_BONE, |rig| rig.skull);
        let at = self
            .bones
            .get(skull)
            .map_or(Vec2::default(), |bone| lerp(bone.a, bone.b, 0.5));
        let rocked = &mut self.bodies[body].rocked;
        rocked.since = Some(0.0);
        rocked.depth = depth;
        rocked.times += 1;
        self.note(
            EventKind::Rocked,
            Subject::Bone(skull),
            at,
            None,
            Measure::Turn,
            turn,
            self.materials.rock_even_odds,
        );
    }

    /// How many times body `body` has been rocked by a blow to its head, and
    /// how long ago the last time was, in seconds (`rocked.rs`).
    pub fn rocked(&self, body: usize) -> (u32, Option<f64>) {
        self.bodies
            .get(body)
            .map_or((0, None), |state| (state.rocked.times, state.rocked.since))
    }

    /// How many punches on side-view fighter `body`'s head have been measured,
    /// and the most the last one changed the head's turning within a blow's
    /// time, in radians a second, as a knockout is measured (`knockout.rs`):
    /// what the game's trial tells of how hard its punches land.
    pub fn head_blows(&self, body: usize) -> (u32, f64) {
        self.bodies
            .get(body)
            .map_or((0, 0.0), |state| state.rocked.blows)
    }

    /// How far the punch that has just landed on side-view fighter `body`'s
    /// head has changed the head's turning so far, in radians a second, while
    /// its blow still passes; 0 before one lands and once it has been measured
    /// ([`World::head_blows`]). Most of it comes within the step after the
    /// landing's, two before the measure is done.
    pub fn head_blow_so_far(&self, body: usize) -> f64 {
        self.bodies
            .get(body)
            .and_then(|state| state.rocked.watch)
            .map_or(0.0, |(_, most)| most)
    }

    /// The share of their tone body `body`'s muscles have, rocked: all of
    /// them alike, as a knockout takes them all (`knockout.rs`); 1 for a
    /// fighter never rocked or past its daze. Down, it gets up with its own
    /// strength (`rise.rs`), whatever put it there: only a blow it took on the
    /// floor makes its muscles lapse, and they come back whole.
    pub(super) fn rock_tone(&self, body: usize) -> f64 {
        let Some(state) = self.bodies.get(body) else {
            return 1.0;
        };
        let Some(since) = state.rocked.since else {
            return 1.0;
        };
        let (depth, lapse) = (state.rocked.depth, self.materials.rock_lapse_seconds);
        if let Some(down_for) = self.down_for(body) {
            let back = ((since - lapse) / ROCK_RECOVER_SECONDS).clamp(0.0, 1.0);
            return if since < down_for {
                1.0 - depth * (1.0 - back)
            } else {
                1.0
            };
        }
        1.0 - Rocked::lost(since, depth, lapse, self.materials.rock_dazed_seconds)
    }

    /// How much later than it was told body `body` takes its keys, in
    /// seconds: dazed, later still.
    fn late_by(&self, body: usize) -> f64 {
        let Some(state) = self.bodies.get(body) else {
            return 0.0;
        };
        match state.rocked.since {
            Some(since) if since < self.materials.rock_dazed_seconds => DAZED_LATE_SECONDS,
            Some(_) => LASTING_LATE_SECONDS,
            None => 0.0,
        }
    }

    /// The rocked fighters' clocks go on by a step `dt` long.
    pub(super) fn run_rocks(&mut self, dt: f64) {
        for state in &mut self.bodies {
            if let Some(since) = state.rocked.since.as_mut() {
                *since += dt;
            }
            for (_, wait) in &mut state.rocked.waiting {
                *wait -= dt;
            }
        }
    }

    /// Of `moves`, the keys pressed this step, those the fighters take now,
    /// and before them the keys a rocked fighter took late (`late_by`) whose
    /// wait is over; a rocked fighter's own keys wait, in the order they came.
    pub(super) fn take_keys_late(&mut self, moves: Vec<(usize, Move)>) -> Vec<(usize, Move)> {
        let mut now = Vec::new();
        for body in 0..self.bodies.len() {
            let waiting = &mut self.bodies[body].rocked.waiting;
            while waiting.first().is_some_and(|(_, wait)| *wait <= 1e-9) {
                now.push((body, waiting.remove(0).0));
            }
        }
        for (body, made) in moves {
            let late = self.late_by(body);
            let Some(state) = self.bodies.get_mut(body) else {
                continue;
            };
            if late > 0.0 || !state.rocked.waiting.is_empty() {
                // Never before a key that came earlier.
                let after = state.rocked.waiting.last().map_or(0.0, |(_, wait)| *wait);
                state.rocked.waiting.push((made, late.max(after)));
            } else {
                now.push((body, made));
            }
        }
        now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chance_of_a_rock_follows_rowsons_curve() {
        // Their Table 3: 10% at 23.3 rad/s, 50% at 28.3, 90% at 33.2.
        for (turn, chance) in [(23.3, 0.10), (28.3, 0.50), (33.2, 0.90)] {
            let got = rock_chance(turn, ROCK_EVEN_ODDS);
            assert!((got - chance).abs() < 0.01, "{turn} rad/s: {got}");
        }
        // A sparring blow almost never; a knockout's blow almost always.
        assert!(rock_chance(8.5, ROCK_EVEN_ODDS) < 0.001);
        assert!(rock_chance(34.0, ROCK_EVEN_ODDS) > 0.9);
    }

    /// A head thrown concusses as often as the athletes' did (Towns et al.
    /// 2026), counted as the turning that does so as often.
    #[test]
    fn a_thrown_head_counts_as_the_turning_that_concusses_as_often() {
        let chance = |thrown: f64| {
            let turning = as_turning(thrown, ROCK_EVEN_ODDS);
            rock_chance(turning, ROCK_EVEN_ODDS)
        };
        assert!((chance(100.0) - 0.5).abs() < 1.0e-9);
        for (thrown, range) in [(25.0, 0.0005..0.003), (150.0, 0.98..0.995)] {
            let got = chance(thrown);
            assert!(range.contains(&got), "{thrown} g: {got}");
        }
        assert_eq!(as_turning(0.0, 5.0), 0.0);
    }

    #[test]
    fn the_draw_is_spread_evenly() {
        let n = 20_000;
        let under: usize = (0..n).filter(|&i| draw(i as u64 * 7919) < 0.25).count();
        let share = under as f64 / n as f64;
        assert!((share - 0.25).abs() < 0.01, "{share}");
    }

    #[test]
    fn a_rocked_fighters_tone_dips_and_comes_back() {
        let (lapse, dazed) = (ROCK_LAPSE_SECONDS, ROCK_DAZED_SECONDS);
        let lost = |since: f64| Rocked::lost(since, 0.8, lapse, dazed);
        assert_eq!(lost(0.0), 0.8);
        assert_eq!(lost(lapse - 0.01), 0.8);
        assert!((lost(lapse + ROCK_RECOVER_SECONDS) - 0.8 * DAZED_SHARE).abs() < 1e-12);
        assert!((lost(4.0) - 0.8 * DAZED_SHARE).abs() < 1e-12);
        assert!(lost(dazed - 1.0) < 0.8 * DAZED_SHARE);
        assert_eq!(lost(dazed), 0.0);
        assert_eq!(lost(30.0), 0.0);
    }
}
