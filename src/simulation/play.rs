//! Playing the moves the movement AI learned: its trained networks
//! (`Policy`, written by `tools/motion/export_policy.py` into
//! `src/trained/`) and a fighter that a player steers with them
//! (`Playground`): it steps forward or back while the player asks, and
//! stands in its guard otherwise, each move followed by the AI trained on
//! it, as `training::Env` trained it.

use super::training::{hold_seconds, Clip, Ended, Env, JointUse, Match, Practice, ACTION_SIZE};
use super::{Vec2, World};

/// How wide the playground's world is, in pixels: about 200 m, the fighter
/// starting about its middle (`Env::new`), so it can step a long way
/// either way before it meets a side.
pub const PLAY_WIDTH: f64 = 64_000.0;
/// The moves a player steers among: forward and back while a key is held,
/// standing in the guard while none is.
pub const MOVES: [Clip; 3] = [Clip::Advance, Clip::Retreat, Clip::Stand];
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
}

/// A player pressing at random, for checking how the fighter holds up
/// (`src/bin/play_check.rs`): it holds each move a while, as the training's
/// practice changes moves (`Practice::switch_every`, `training::hold_seconds`),
/// then asks for one of the other two.
pub struct Presses {
    random: u64,
    mean_hold: f64,
    left: f64,
    wanted: Clip,
}

impl Presses {
    /// Presses drawn from `seed`, each held `mean_hold` seconds on average,
    /// starting by standing, as the playground starts.
    pub fn new(seed: u64, mean_hold: f64) -> Presses {
        let mut presses = Presses {
            random: 0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xBF58_476D_1CE4_E5B9),
            mean_hold,
            left: 0.0,
            wanted: Clip::Stand,
        };
        presses.left = presses.draw_hold();
        presses
    }

    /// The move wanted for the next action, `seconds` long.
    pub fn next(&mut self, seconds: f64) -> Clip {
        self.left -= seconds;
        if self.left <= 0.0 {
            let others: Vec<Clip> = MOVES
                .into_iter()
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
/// back, or standing in its guard. Each action goes on with the move asked
/// for from the moment of its recording nearest the way the fighter stands
/// (`Env::switch_to_nearest`), so it changes moves without standing still
/// first; a move that runs out goes on from its own nearest moment; and a
/// fighter that falls lies a moment, then stands in its stance again where
/// its world began.
pub struct Playground {
    env: Env,
    /// The AIs for stepping forward, stepping back, and standing, in
    /// `MOVES`' order.
    policies: [Policy; 3],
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
    pub fn new(advance: Policy, retreat: Policy, stand: Policy) -> Playground {
        Playground::built(advance, retreat, stand, &[])
    }

    /// That playground, its fighter built with `settings` besides (each
    /// `name=value`, as `--set` takes them): the body the AIs learned on,
    /// where their training changed it.
    pub fn built(
        advance: Policy,
        retreat: Policy,
        stand: Policy,
        settings: &[String],
    ) -> Playground {
        let held = Practice {
            loops: true,
            ..Practice::default()
        };
        let toes = advance.outputs() == ACTION_SIZE;
        let mut all = vec![format!("fighter_toes={toes}")];
        all.extend(settings.iter().cloned());
        let settings = all;
        Playground {
            env: Env::new(Clip::Stand, 0.0, &settings, PLAY_WIDTH).practising(held, 0),
            policies: [advance, retreat, stand],
            down: None,
            falls: 0,
            switching: Switching::Anywhere,
            since_change: 0.0,
            since_loop: f64::INFINITY,
            last_fall: None,
        }
    }

    /// The playground with the AIs in `folder`, each move's in its own file
    /// (`advance.bin`, `retreat.bin`, `stand.bin`), as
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
        let load = |clip: Clip| {
            let path = folder.join(format!("{}.bin", clip.name()));
            let bytes =
                std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
            Policy::from_bytes(&bytes).map_err(|error| format!("{}: {error}", path.display()))
        };
        Ok(Playground::built(
            load(Clip::Advance)?,
            load(Clip::Retreat)?,
            load(Clip::Stand)?,
            &settings,
        ))
    }

    /// One action, `action_seconds` long, the player asking for `wanted`.
    pub fn act(&mut self, wanted: Clip) {
        let seconds = self.env.action_seconds();
        self.since_change += seconds;
        self.since_loop += seconds;
        if let Some(lain) = self.down {
            self.env.step(&[0.0; ACTION_SIZE]);
            let lain = lain + seconds;
            if lain >= DOWN_SECONDS {
                self.env.reset();
                self.down = None;
                self.since_change = 0.0;
                self.since_loop = f64::INFINITY;
            } else {
                self.down = Some(lain);
            }
            return;
        }
        let from_starts = self.switching != Switching::Anywhere;
        if wanted != self.env.clip()
            && (self.switching != Switching::AtStarts || self.at_start_moment())
        {
            self.env.switch_to_nearest(wanted, from_starts);
            self.since_change = 0.0;
        }
        let policy = &self.policies[MOVES
            .iter()
            .position(|&clip| clip == self.env.clip())
            .expect("a move of the playground")];
        let action = policy.act(&self.env.observation());
        let before = self.env.time();
        let outcome = self.env.step(&action);
        if self.env.time() < before {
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
                let clip = self.env.clip();
                self.env.switch_to_nearest(clip, from_starts);
            }
            None => {}
        }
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

    /// The engine computes the actions the trained actors gave, to within
    /// float rounding.
    #[test]
    fn each_trained_policy_acts_as_its_actor_did() {
        for clip in MOVES {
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
