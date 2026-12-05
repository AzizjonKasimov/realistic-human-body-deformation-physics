//! Playing the moves the movement AI learned: its trained networks
//! (`Policy`, written by `tools/motion/export_policy.py` into
//! `src/trained/`) and a fighter that a player steers with them
//! (`Playground`): it steps forward or back while the player asks, and
//! stands in its guard otherwise, each move followed by the AI trained on
//! it, as `training::Env` trained it.

use super::training::{
    hold_seconds, Clip, Ended, Env, JointUse, Match, Outcome, Practice, ACTION_SIZE,
    OBSERVATION_SIZE,
};
use super::{MotionSnapshot, PhaseClock, Vec2, World};

/// How wide the playground's world is, in pixels: about 200 m, the fighter
/// starting about its middle (`Env::new`), so it can step a long way
/// either way before it meets a side.
pub const PLAY_WIDTH: f64 = 64_000.0;
/// The moves a player steers among: forward and back while a key is held,
/// standing in the guard while none is, and a jab or a cross thrown at a
/// press (`Clip::is_strike`), again and again while it is held. A
/// playground has the punches only when their AIs are given.
pub const MOVES: [Clip; 5] = [
    Clip::Advance,
    Clip::Retreat,
    Clip::Stand,
    Clip::Jab,
    Clip::Cross,
];
/// How long a fighter that fell lies before it stands in its stance again,
/// in seconds.
const DOWN_SECONDS: f64 = 1.5;

/// A trained movement AI as the engine runs it: plain linear layers with
/// ReLU between them and tanh after the last, the network the trained
/// actor folds into, and the actor's own answers to a few inputs, to check
/// this one against (`tools/motion/export_policy.py`).
pub struct Policy {
    layers: Vec<Layer>,
    examples: Vec<(Vec<f32>, Vec<f32>)>,
}

struct Layer {
    outputs: usize,
    inputs: usize,
    /// Row by row, one row of `inputs` weights for each output.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

/// Reads a policy file, little-endian, from its start.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8], String> {
        let end = self.at + count;
        let taken = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| format!("a policy file ended at byte {} of {end}", self.bytes.len()))?;
        self.at = end;
        Ok(taken)
    }

    fn count(&mut self) -> Result<usize, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
    }

    fn floats(&mut self, count: usize) -> Result<Vec<f32>, String> {
        Ok(self
            .take(count * 4)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

impl Policy {
    /// The policy `tools/motion/export_policy.py` wrote.
    pub fn from_bytes(bytes: &[u8]) -> Result<Policy, String> {
        let mut reader = Reader { bytes, at: 0 };
        if reader.take(4)? != b"RPAI" {
            return Err("not a policy file (it should start with RPAI)".to_string());
        }
        let version = reader.count()?;
        if version != 1 {
            return Err(format!("a policy file of version {version}, not 1"));
        }
        let (inputs, outputs, count) = (reader.count()?, reader.count()?, reader.count()?);
        let mut layers: Vec<Layer> = Vec::with_capacity(count);
        for _ in 0..count {
            let (rows, columns) = (reader.count()?, reader.count()?);
            let wanted = layers.last().map_or(inputs, |layer| layer.outputs);
            if columns != wanted {
                return Err(format!("a layer takes {columns} inputs, not {wanted}"));
            }
            layers.push(Layer {
                outputs: rows,
                inputs: columns,
                weights: reader.floats(rows * columns)?,
                biases: reader.floats(rows)?,
            });
        }
        if layers.last().map(|layer| layer.outputs) != Some(outputs) {
            return Err(format!("the last layer does not give {outputs} outputs"));
        }
        let examples = (0..reader.count()?)
            .map(|_| Ok((reader.floats(inputs)?, reader.floats(outputs)?)))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Policy { layers, examples })
    }

    /// The action for what the fighter sees (`Env::observation`), each part
    /// between -1 and 1.
    pub fn act(&self, observation: &[f32]) -> Vec<f32> {
        // An AI trained on what the fighter saw before it changed would
        // otherwise act on a shortened input without a word.
        assert_eq!(
            observation.len(),
            self.layers.first().map_or(0, |layer| layer.inputs),
            "the AI was trained on another observation: train it again"
        );
        let mut values = observation.to_vec();
        for (index, layer) in self.layers.iter().enumerate() {
            let mut next = layer.biases.clone();
            for (row, out) in next.iter_mut().enumerate() {
                let weights = &layer.weights[row * layer.inputs..(row + 1) * layer.inputs];
                *out += weights.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>();
            }
            if index + 1 < self.layers.len() {
                for value in &mut next {
                    *value = value.max(0.0);
                }
            }
            values = next;
        }
        values.into_iter().map(libm::tanhf).collect()
    }

    /// Inputs and the actions the trained actor gave them.
    pub fn examples(&self) -> &[(Vec<f32>, Vec<f32>)] {
        &self.examples
    }

    /// How many joints it turns: two more than a pose's if it learned on a
    /// fighter whose feet bend at their toes (`training::ACTION_SIZE`).
    pub fn outputs(&self) -> usize {
        self.layers.last().map_or(0, |layer| layer.outputs)
    }

    /// How many numbers it sees: three more than a move's AI that learned
    /// before aiming, for a punch that aims (`follow::target_inputs`).
    pub fn inputs(&self) -> usize {
        self.layers.first().map_or(0, |layer| layer.inputs)
    }
}

/// A player pressing at random, for checking how the fighter holds up
/// (`src/bin/play_check.rs`): it holds each move a while, as the training's
/// practice changes moves (`Practice::switch_every`, `training::hold_seconds`),
/// then asks for one of the others its playground has (`Playground::moves`).
pub struct Presses {
    random: u64,
    mean_hold: f64,
    left: f64,
    wanted: Clip,
    moves: Vec<Clip>,
}

impl Presses {
    /// Presses among `moves` drawn from `seed`, each held `mean_hold`
    /// seconds on average, starting by standing, as the playground starts.
    pub fn new(seed: u64, mean_hold: f64, moves: &[Clip]) -> Presses {
        let mut presses = Presses {
            random: 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9),
            mean_hold,
            left: 0.0,
            wanted: Clip::Stand,
            moves: moves.to_vec(),
        };
        presses.left = presses.draw_hold();
        presses
    }

    /// The move wanted for the next action, `seconds` long.
    pub fn next(&mut self, seconds: f64) -> Clip {
        self.left -= seconds;
        if self.left <= 0.0 {
            let others: Vec<Clip> = self
                .moves
                .iter()
                .copied()
                .filter(|&clip| clip != self.wanted)
                .collect();
            self.wanted = others[(self.next_random() % others.len() as u64) as usize];
            self.left = self.draw_hold();
        }
        self.wanted
    }

    fn draw_hold(&mut self) -> f64 {
        let uniform = (self.next_random() >> 11) as f64 / (1u64 << 53) as f64;
        hold_seconds(self.mean_hold, uniform)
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
}

/// When the fighter changes moves (`Playground::act`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switching {
    /// At once, from the moment of the new move nearest the way it stands.
    Anywhere,
    /// At once, from the new move's start moment nearest the way it stands
    /// (`training::start_moments`), where each AI learned to begin.
    FromStarts,
    /// Once its move passes one of its own start moments, from the new
    /// move's nearest start moment.
    AtStarts,
}

/// One fighter that a player steers with the moves the AI learned: forward,
/// back, standing in its guard, and a jab or a cross. Each action goes on
/// with the move asked for from the moment of its recording nearest the way
/// the fighter stands (`Env::switch_to_nearest`), so it changes moves
/// without standing still first, and a punch from its start once the punch
/// before it is back at the guard (`Clip::is_strike`); a move that runs out
/// goes on from its own nearest moment; and a fighter that falls lies a
/// moment, then stands in its stance again where its world began.
pub struct Playground {
    env: Env,
    /// Each move it plays, with the AI trained for it: stepping forward,
    /// stepping back, and standing, then the punches if given.
    policies: Vec<(Clip, Policy)>,
    /// How long it has lain since it fell, while it lies.
    down: Option<f64>,
    falls: u32,
    pub switching: Switching,
    /// Seconds since the player last changed its move, and since its held
    /// move last went back in its held part (`Clip::held`).
    since_change: f64,
    since_loop: f64,
    /// When it last fell, what it was doing.
    last_fall: Option<Fall>,
    /// The clock that times each action's parts, while one is handed it
    /// (`Playground::time_parts`), and what they took since last read.
    clock: Option<PhaseClock>,
    spent: Spent,
    /// Of the action being played: whether it began with the fighter lying
    /// where it fell, and the moment of its move it began at.
    begun_down: bool,
    action_from: f64,
}

/// What a playground's actions took since it was last asked
/// (`Playground::take_spent`), timed by the clock handed it
/// (`Playground::time_parts`): the Moves page's `?stats` shows it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spent {
    /// Actions begun, and steps of the world played.
    pub actions: u32,
    pub steps: u32,
    /// Milliseconds the AI took to choose them: reading what the fighter
    /// sees (`Env::observation`) and the network's answer (`Policy::act`).
    pub ai_ms: f64,
    /// Milliseconds spent changing moves (`Env::switch_to_nearest`, which
    /// looks through the new move for the pose nearest the fighter's) and
    /// standing a fallen fighter in its stance again (`Env::reset`).
    pub switching_ms: f64,
    /// Milliseconds the engine took to play the steps of the world, with
    /// what the training notes of each and of each action
    /// (`Env::step_world`).
    pub physics_ms: f64,
}

/// What a fighter was doing when it fell (`Playground::last_fall`): its
/// move, and how long since the player changed its move and since its held
/// move last went back in its held part, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    pub clip: Clip,
    pub since_change: f64,
    pub since_loop: f64,
}

impl Playground {
    /// The fighter in its stance about the middle of a world `PLAY_WIDTH`
    /// wide, standing in its guard, with the AIs trained for each move. A held move keeps
    /// going in its held part (`Clip::held`, `Practice::loops`). Its feet
    /// bend at their toes if the AIs learned to turn toes, and are the
    /// game's stiff feet if they learned before the fighter had any
    /// (`Policy::outputs`).
    /// `policies` gives each move's AI: stepping forward, stepping back,
    /// and standing, which it must have, and the punches, which it may.
    pub fn new(policies: Vec<(Clip, Policy)>) -> Playground {
        Playground::built(policies, &[])
    }

    /// That playground, its fighter built with `settings` besides (each
    /// `name=value`, as `--set` takes them): the body the AIs learned on,
    /// where their training changed it.
    pub fn built(policies: Vec<(Clip, Policy)>, settings: &[String]) -> Playground {
        for needed in [Clip::Advance, Clip::Retreat, Clip::Stand] {
            assert!(
                policies.iter().any(|(clip, _)| *clip == needed),
                "a playground needs an AI for {}",
                needed.name()
            );
        }
        // Punches that learned to aim aim at a place where another
        // fighter's jaw would be, as they learned (`Practice::target`): AIs
        // that see more than a fighter's own numbers learned beside a
        // target, each seeing as many of the numbers as it learned on.
        let toes = policies[0].1.outputs() == ACTION_SIZE;
        let own = OBSERVATION_SIZE + if toes { 4 } else { 0 };
        let aiming = policies.iter().any(|(_, policy)| policy.inputs() > own);
        let held = Practice {
            loops: true,
            target: aiming,
            ..Practice::default()
        };
        let mut all = vec![format!("fighter_toes={toes}")];
        all.extend(settings.iter().cloned());
        let settings = all;
        Playground {
            env: Env::new(Clip::Stand, 0.0, &settings, PLAY_WIDTH).practising(held, 0),
            policies,
            down: None,
            falls: 0,
            switching: Switching::Anywhere,
            since_change: 0.0,
            since_loop: f64::INFINITY,
            last_fall: None,
            clock: None,
            spent: Spent::default(),
            begun_down: false,
            action_from: 0.0,
        }
    }

    /// The playground with the AIs in `folder`, each move's in its own file
    /// (`advance.bin`, `retreat.bin`, `stand.bin`, and `jab.bin` and
    /// `cross.bin` where the punches were trained), as
    /// `tools/motion/export_policy.py` writes them; for native tools, which
    /// read them as they run rather than built in (`src/bin/play_check.rs`).
    /// A `settings.txt` beside them, a `name=value` a line, is how their
    /// training built the fighter (`train.py --set`), and builds it so
    /// here: played on another body than they learned on, AIs trained with
    /// a wider ankle and feet resting flat fell 1.5 times a minute.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_folder(folder: &std::path::Path) -> Result<Playground, String> {
        let settings: Vec<String> = std::fs::read_to_string(folder.join("settings.txt"))
            .map(|text| {
                text.lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty() && !line.starts_with('#'))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let mut policies = Vec::new();
        for clip in MOVES {
            let path = folder.join(format!("{}.bin", clip.name()));
            if clip.is_strike() && !path.exists() {
                continue;
            }
            let bytes =
                std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            let policy = Policy::from_bytes(&bytes)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            policies.push((clip, policy));
        }
        Ok(Playground::built(policies, &settings))
    }

    /// The moves it plays, in `MOVES`' order: the punches only if their AIs
    /// were given.
    pub fn moves(&self) -> Vec<Clip> {
        self.policies.iter().map(|(clip, _)| *clip).collect()
    }

    /// One action, `action_seconds` long, the player asking for `wanted`
    /// (standing for a move it has no AI for): its steps of the world, one
    /// after another (`step`).
    pub fn act(&mut self, wanted: Clip) {
        self.step(wanted);
        while self.env.playing() {
            self.step(wanted);
        }
    }

    /// One step of the world, `step_seconds` long. An action begins when
    /// the last one has played all its steps, the player asking for
    /// `wanted` then (it changes moves, and the AI chooses the action from
    /// what the fighter sees), and ends after its last step (a fall, or a
    /// move run out): so a page can play a step a frame and draw the
    /// fighter after each, where `act` plays a whole action at once, and
    /// both play the same steps.
    pub fn step(&mut self, wanted: Clip) {
        if !self.env.playing() {
            self.begin_action(wanted);
        }
        let began = self.clock_ms();
        let outcome = self.env.step_world();
        let stepped = self.clock_ms();
        self.note_spent(Spent {
            steps: 1,
            physics_ms: stepped - began,
            ..Spent::default()
        });
        if let Some(outcome) = outcome {
            self.end_action(outcome);
            self.note_spent(Spent {
                switching_ms: self.clock_ms() - stepped,
                ..Spent::default()
            });
        }
    }

    /// The first part of an action: the move asked for (standing for one it
    /// has no AI for; a punch plays out to the guard first), and the AI's
    /// choice of how to turn each joint past it, or nothing while the
    /// fighter lies where it fell.
    fn begin_action(&mut self, wanted: Clip) {
        let wanted = if self.policies.iter().any(|(clip, _)| *clip == wanted) {
            wanted
        } else {
            Clip::Stand
        };
        let seconds = self.env.action_seconds();
        self.since_change += seconds;
        self.since_loop += seconds;
        self.begun_down = self.down.is_some();
        if self.begun_down {
            self.env.begin_action(&[0.0; ACTION_SIZE]);
            self.note_spent(Spent {
                actions: 1,
                ..Spent::default()
            });
            return;
        }
        let began = self.clock_ms();
        let from_starts = self.switching != Switching::Anywhere;
        let current = self.env.clip();
        if current.is_strike() {
            // A punch plays out to the guard; there the move asked for
            // takes over, the same punch again if it is still held.
            if self.env.strike_done() {
                self.env.switch_to_nearest(wanted, from_starts);
                self.since_change = 0.0;
            }
        } else if wanted != current
            && (self.switching != Switching::AtStarts || self.at_start_moment())
        {
            self.env.switch_to_nearest(wanted, from_starts);
            self.since_change = 0.0;
        }
        let switched = self.clock_ms();
        let clip = self.env.clip();
        let policy = &self
            .policies
            .iter()
            .find(|(move_, _)| *move_ == clip)
            .expect("a move of the playground")
            .1;
        let seen = self.env.observation();
        let action = policy.act(&seen[..policy.inputs().min(seen.len())]);
        self.action_from = self.env.time();
        self.env.begin_action(&action);
        let chosen = self.clock_ms();
        self.note_spent(Spent {
            actions: 1,
            switching_ms: switched - began,
            ai_ms: chosen - switched,
            ..Spent::default()
        });
    }

    /// The last part of an action, after its last step: a fallen fighter
    /// stands in its stance again once it has lain long enough; one on its
    /// feet that fell goes down, and a move that ran out goes on from its
    /// nearest moment.
    fn end_action(&mut self, outcome: Outcome) {
        if self.begun_down {
            let lain = self.down.unwrap_or(0.0) + self.env.action_seconds();
            if lain >= DOWN_SECONDS {
                self.env.reset();
                // Up again in its guard, not finishing the punch it fell in.
                if self.env.clip().is_strike() {
                    self.env.switch_to_nearest(Clip::Stand, false);
                }
                self.down = None;
                self.since_change = 0.0;
                self.since_loop = f64::INFINITY;
            } else {
                self.down = Some(lain);
            }
            return;
        }
        if self.env.time() < self.action_from {
            self.since_loop = 0.0;
        }
        match outcome.ended {
            Some(Ended::Fell) => {
                self.falls += 1;
                self.down = Some(0.0);
                self.last_fall = Some(Fall {
                    clip: self.env.clip(),
                    since_change: self.since_change,
                    since_loop: self.since_loop,
                });
            }
            Some(Ended::TimeUp | Ended::Strayed) => {
                // A move goes on from where the fighter is; a punch that
                // strayed is not thrown again unasked.
                let clip = self.env.clip();
                let next = if clip.is_strike() { Clip::Stand } else { clip };
                let from_starts = self.switching != Switching::Anywhere;
                self.env.switch_to_nearest(next, from_starts);
            }
            None => {}
        }
    }

    /// Times each action's parts with `clock` from here on, in milliseconds
    /// (`Spent`), or no longer with `None`. Timing changes nothing the
    /// fighter does.
    pub fn time_parts(&mut self, clock: Option<PhaseClock>) {
        self.clock = clock;
        self.spent = Spent::default();
    }

    /// What the actions took since the last call, timed by the clock
    /// handed to `time_parts`; then counting starts afresh.
    pub fn take_spent(&mut self) -> Spent {
        std::mem::take(&mut self.spent)
    }

    /// The timing clock's reading, or 0 while there is none.
    fn clock_ms(&self) -> f64 {
        self.clock.map_or(0.0, |clock| clock())
    }

    /// Adds a part of an action to what the actions took, while timed.
    fn note_spent(&mut self, part: Spent) {
        if self.clock.is_some() {
            self.spent.actions += part.actions;
            self.spent.steps += part.steps;
            self.spent.switching_ms += part.switching_ms;
            self.spent.ai_ms += part.ai_ms;
            self.spent.physics_ms += part.physics_ms;
        }
    }

    /// How long each step of the world lasts, in seconds: an action plays
    /// `action_seconds / step_seconds` of them.
    pub fn step_seconds(&self) -> f64 {
        self.env.world().materials().fixed_dt
    }

    /// Records where the fighter's tissue and bones are now, before a step,
    /// to draw it between steps (`World::capture_motion`).
    pub fn capture_motion(&self, snapshot: &mut MotionSnapshot) {
        self.env.world().capture_motion(snapshot);
    }

    /// Moves the fighter's tissue and bones `alpha` of the way from where
    /// `earlier` had them toward where they are, to draw it between two
    /// steps, keeping where they are in `actual`; `restore_motion` puts them
    /// back, and must come before the next step (`World::blend_motion`).
    pub fn blend_motion(
        &mut self,
        earlier: &MotionSnapshot,
        alpha: f64,
        actual: &mut MotionSnapshot,
    ) {
        self.env.world_mut().blend_motion(earlier, alpha, actual);
    }

    /// Puts the tissue and bones back where they were before `blend_motion`.
    pub fn restore_motion(&mut self, actual: &MotionSnapshot) {
        self.env.world_mut().restore_motion(actual);
    }

    /// When it last fell, what it was doing.
    pub fn last_fall(&self) -> Option<Fall> {
        self.last_fall
    }

    /// How its last change of move, or going back in its held part, fitted
    /// it (`training::Match`).
    pub fn last_match(&self) -> Option<Match> {
        self.env.last_match()
    }

    /// How its joints moved over all its play (`training::JointUse`).
    pub fn joint_use(&self) -> &JointUse {
        self.env.joint_use()
    }

    /// The fighter's training environment, for the checks that read it
    /// moment by moment (`play_check --hold`).
    pub fn env(&self) -> &Env {
        &self.env
    }

    /// Seconds since its held move last went back in its held part.
    pub fn since_loop(&self) -> f64 {
        self.since_loop
    }

    /// Its last action began a move: a change of move, or a punch thrown
    /// again (`act`).
    pub fn just_changed(&self) -> bool {
        self.since_change == 0.0
    }

    /// Its move has just passed one of its start moments: the last action
    /// ended on or after it.
    fn at_start_moment(&self) -> bool {
        let (now, step) = (self.env.time(), self.env.action_seconds());
        self.env
            .start_moments()
            .iter()
            .any(|&moment| moment <= now + 1e-9 && moment > now - step + 1e-9)
    }

    /// How long each action lasts, in seconds.
    pub fn action_seconds(&self) -> f64 {
        self.env.action_seconds()
    }

    /// The world, to draw.
    pub fn world(&self) -> &World {
        self.env.world()
    }

    /// Where the fighter's hips are in its world, in pixels.
    pub fn hips_in_world(&self) -> Vec2 {
        self.env.hips_in_world()
    }

    /// How far forward of where it began the fighter is, in metres.
    pub fn metres_forward(&self) -> f64 {
        self.env.metres_forward()
    }

    /// The move the fighter is making.
    pub fn clip(&self) -> Clip {
        self.env.clip()
    }

    /// How often it has fallen.
    pub fn falls(&self) -> u32 {
        self.falls
    }

    /// It lies where it fell.
    pub fn down(&self) -> bool {
        self.down.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A player's presses: each move asked for, and for how many seconds.
    const SESSION: [(Clip, f64); 13] = [
        (Clip::Stand, 2.0),
        (Clip::Advance, 4.0),
        (Clip::Stand, 1.5),
        (Clip::Retreat, 4.0),
        (Clip::Advance, 1.0),
        (Clip::Retreat, 1.0),
        (Clip::Advance, 0.5),
        (Clip::Stand, 2.0),
        (Clip::Advance, 9.0),
        (Clip::Stand, 0.7),
        (Clip::Retreat, 9.0),
        (Clip::Advance, 2.0),
        (Clip::Stand, 3.0),
    ];

    /// Steers the playground through `SESSION` and prints where the fighter
    /// went and how often it fell (`cargo test --release --lib
    /// print_play_session -- --ignored --nocapture`).
    #[test]
    #[ignore = "plays 40 s of steering; run with --ignored --nocapture"]
    fn print_play_session() {
        for switching in [
            Switching::Anywhere,
            Switching::FromStarts,
            Switching::AtStarts,
        ] {
            println!("{switching:?}:");
            play_session(switching);
        }
    }

    /// The AIs in `src/trained/`, read as the tests run, so that a newly
    /// trained AI changes no build.
    fn trained() -> Playground {
        Playground::from_folder(&trained_folder()).expect("the trained AIs")
    }

    fn trained_folder() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/trained")
    }

    fn play_session(switching: Switching) {
        let mut play = trained();
        play.switching = switching;
        let mut seconds = 0.0;
        for (wanted, lasting) in SESSION {
            let until = seconds + lasting;
            let mut fell = play.falls();
            while seconds < until {
                play.act(wanted);
                seconds += play.action_seconds();
                if play.falls() > fell {
                    fell = play.falls();
                    println!("  fell at {seconds:.1} s, doing {:?}", play.clip());
                }
            }
            println!(
                "{seconds:5.1} s: asked {wanted:?} for {lasting} s; at {:+.2} m, {} falls so far",
                play.metres_forward(),
                play.falls()
            );
        }
    }

    /// Held forward, then back, the fighter goes forward, then back, as
    /// `src/bin/moves.rs` plays it.
    #[test]
    fn a_player_steers_the_fighter_forward_and_back() {
        let mut play = trained();
        let hold = |play: &mut Playground, wanted: Clip, seconds: f64| {
            for _ in 0..(seconds / play.action_seconds()).round() as usize {
                play.act(wanted);
            }
        };
        hold(&mut play, Clip::Advance, 6.0);
        let forward = play.metres_forward();
        assert!(forward > 1.5, "held forward 6 s, it went {forward:+.2} m");
        hold(&mut play, Clip::Retreat, 6.0);
        let back = play.metres_forward() - forward;
        assert!(back < -1.0, "held back 6 s, it went {back:+.2} m");
    }

    /// A punch tapped is thrown once and played out to the guard, where the
    /// fighter stands again, and one held is thrown again and again, as
    /// `src/bin/moves.rs` plays them; the fighter stays up throughout.
    #[test]
    fn a_tapped_punch_plays_out_and_a_held_one_is_thrown_again() {
        for punch in [Clip::Jab, Clip::Cross] {
            let mut play = trained();
            assert!(play.moves().contains(&punch), "no AI for {punch:?}");
            for _ in 0..30 {
                play.act(Clip::Stand);
            }
            play.act(punch);
            let mut seconds = play.action_seconds();
            while play.clip() == punch {
                play.act(Clip::Stand);
                seconds += play.action_seconds();
                assert!(seconds < 5.0, "{punch:?} never came back to the guard");
            }
            // It plays its whole recording, guard to guard.
            let whole = punch.recording().duration();
            assert!(
                seconds >= whole - 0.1,
                "a tapped {punch:?} lasted only {seconds:.2} s of its {whole:.2} s"
            );
            assert_eq!(play.clip(), Clip::Stand);
            let mut thrown = 0;
            for _ in 0..(4.0 / play.action_seconds()).round() as usize {
                play.act(punch);
                thrown += usize::from(play.clip() == punch && play.just_changed());
            }
            assert!(thrown >= 2, "{punch:?} held 4 s was thrown {thrown} times");
            assert_eq!(play.falls(), 0, "the fighter fell punching");
        }
    }

    /// A clock that moves on a millisecond each time it is read.
    fn ticking_clock() -> f64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static READS: AtomicU64 = AtomicU64::new(0);
        READS.fetch_add(1, Ordering::Relaxed) as f64
    }

    /// Timing each action's parts, as the Moves page's `?stats` does,
    /// changes nothing the fighter does, and counts every action.
    #[test]
    fn timing_the_parts_changes_nothing() {
        let mut timed = trained();
        let mut plain = trained();
        timed.time_parts(Some(ticking_clock));
        for (wanted, actions) in [(Clip::Advance, 30), (Clip::Stand, 10), (Clip::Retreat, 20)] {
            for _ in 0..actions {
                timed.act(wanted);
                plain.act(wanted);
            }
        }
        let alike = timed
            .world()
            .points()
            .iter()
            .zip(plain.world().points())
            .all(|(a, b)| a.position == b.position && a.previous == b.previous);
        assert!(alike, "a timed fighter moved otherwise than one not timed");
        assert_eq!(timed.falls(), plain.falls());
        let spent = timed.take_spent();
        assert_eq!((spent.actions, spent.steps), (60, 120));
        assert!(spent.ai_ms > 0.0 && spent.physics_ms > 0.0 && spent.switching_ms > 0.0);
        assert_eq!(timed.take_spent(), Spent::default());
        assert_eq!(plain.take_spent(), Spent::default());
    }

    /// Played a step of the world at a time and drawn between steps, as the
    /// Moves page plays it (the player's move read at every step, the
    /// fighter blended between its last two steps and put back), a fighter
    /// moves exactly as one played a whole action at a time.
    #[test]
    fn stepping_and_drawing_between_steps_plays_as_acting() {
        let mut stepped = trained();
        let mut acted = trained();
        let (mut earlier, mut actual) = (MotionSnapshot::default(), MotionSnapshot::default());
        let script = [
            (Clip::Advance, 40),
            (Clip::Stand, 9),
            (Clip::Jab, 3),
            (Clip::Stand, 45),
            (Clip::Retreat, 31),
            (Clip::Cross, 2),
            (Clip::Advance, 6),
        ];
        for (wanted, actions) in script {
            for _ in 0..actions {
                acted.act(wanted);
                for half in 0..2 {
                    stepped.capture_motion(&mut earlier);
                    stepped.step(wanted);
                    stepped.blend_motion(&earlier, 0.25 + 0.5 * f64::from(half), &mut actual);
                    stepped.restore_motion(&actual);
                }
                assert!(
                    !stepped.env().playing(),
                    "two steps left an action unfinished"
                );
            }
        }
        let alike = stepped
            .world()
            .points()
            .iter()
            .zip(acted.world().points())
            .all(|(a, b)| a.position == b.position && a.previous == b.previous);
        assert!(alike, "a fighter played a step at a time moved otherwise");
        assert_eq!(stepped.falls(), acted.falls());
        assert_eq!(
            stepped.metres_forward().to_bits(),
            acted.metres_forward().to_bits()
        );
    }

    /// The engine computes the actions the trained actors gave, to within
    /// float rounding.
    #[test]
    fn each_trained_policy_acts_as_its_actor_did() {
        for clip in trained().moves() {
            let name = clip.name();
            let bytes = std::fs::read(trained_folder().join(format!("{name}.bin"))).expect(name);
            let policy = Policy::from_bytes(&bytes).expect("a policy");
            assert!(!policy.examples().is_empty(), "{name} keeps no examples");
            for (inputs, wanted) in policy.examples() {
                let action = policy.act(inputs);
                assert_eq!(action.len(), policy.outputs());
                let worst = action
                    .iter()
                    .zip(wanted)
                    .map(|(a, w)| (a - w).abs())
                    .fold(0.0f32, f32::max);
                assert!(worst < 1e-4, "{name} acts {worst} off its actor");
            }
        }
    }
}
