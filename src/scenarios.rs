//! Scripted strikes and gestures: hand paths in body coordinates and the
//! pointer input that plays them, plus the tuned scenarios with the injury and
//! steadiness bands each one should land in. The strike scenario runner, the
//! visual damage diagnostic, and the app's capture and self-test modes all
//! play them from here, so a scenario plays the same everywhere, in the
//! browser build too.

use std::cell::RefCell;
use std::fmt;
use std::sync::OnceLock;

use crate::simulation::kept::KeptBodies;
use crate::{
    create_lone_boxer, swing_power, world_frame, BodyFrame, BonePart, BoneSegment, InputState,
    Limb, Materials, Move, TissueLayer, ToolMode, Vec2, World, BONE_PARTS, MOVES_A_STEP,
};

mod plays;
pub use plays::scenarios;

/// The settings the tools were given (`--set NAME=VALUE`), applied to every
/// world a scenario, a random blow, or a moved-body test plays on.
static SETTINGS: OnceLock<Vec<(String, String)>> = OnceLock::new();

thread_local! {
    /// The settings that stand in their place on this thread ([`with_settings`]).
    static SETTINGS_HERE: RefCell<Option<Vec<(String, String)>>> = const { RefCell::new(None) };
}

/// The sandbox's boxer ([`create_lone_boxer`]) built from `materials` with the
/// settings given: a copy of the one built from them first
/// (`simulation/kept.rs`). The checks play thousands of runs from the same body,
/// and building it took half of a random blow and most of the self-test.
pub fn settled_body(materials: Materials) -> World {
    // The settings given are laid over those the AI brings, so the materials
    // alone do not say which body they make.
    static BODIES: KeptBodies<(Materials, Vec<(String, String)>)> = KeptBodies::new();
    BODIES
        .get((materials, settings_given()), || {
            create_lone_boxer(materials)
        })
        .clone()
}

/// Plays every scenario from now on with `settings` changed from the defaults
/// (checked by [`crate::parse_settings`]). Only the first call counts.
pub fn use_settings(settings: Vec<(String, String)>) {
    let _ = SETTINGS.set(settings);
}

/// Does `work` as if the tools had been given `settings` in place of their own,
/// on this thread alone: a tool can so play many settings at once, a thread each
/// (`strike_scenarios --each-setting`). Every body built meanwhile has them, those
/// too that are laid down beside the AI (`src/trained/free_settings.txt`).
pub fn with_settings<T>(settings: Vec<(String, String)>, work: impl FnOnce() -> T) -> T {
    let before = SETTINGS_HERE.with(|here| here.borrow_mut().replace(settings));
    let done = work();
    SETTINGS_HERE.with(|here| *here.borrow_mut() = before);
    done
}

/// The settings the tools were given, as `(NAME, VALUE)` pairs: none for
/// the game, which gives none.
pub fn settings_given() -> Vec<(String, String)> {
    SETTINGS_HERE
        .with(|here| here.borrow().clone())
        .or_else(|| SETTINGS.get().cloned())
        .unwrap_or_default()
}

/// The settings the tools were given, as `NAME=VALUE` items.
pub fn settings_used() -> Vec<String> {
    settings_given()
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect()
}

/// The default materials with the settings the tools were given. The
/// browser is given none, so its build leaves the settings parser out.
pub fn set_materials() -> Materials {
    #[allow(unused_mut)]
    let mut materials = Materials::default();
    #[cfg(not(target_arch = "wasm32"))]
    crate::apply_settings(&mut materials, &settings_given()).expect("settings checked when given");
    materials
}

/// Window size the tuned scenarios are played in.
pub const SCENARIO_WIDTH: f64 = 1280.0;
pub const SCENARIO_HEIGHT: f64 = 720.0;

/// Frames the hand holds at the end of a swing with the button down, since the
/// tool trails the hand.
pub const FOLLOW_THROUGH_FRAMES: i32 = 20;

/// A scripted swing. After `windup_frames` the hand moves in a straight line
/// from `start` to `end` (body coordinates) over `strike_frames`, holds there
/// with the button down for the follow-through, then lets go while the body
/// settles until `settle_frames` after the swing. `power` is the tool's
/// [`swing_power`] unless an experiment overrides it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strike {
    pub tool: ToolMode,
    pub start: (f64, f64),
    pub end: (f64, f64),
    pub windup_frames: i32,
    pub strike_frames: i32,
    pub settle_frames: i32,
    pub power: f64,
}

impl Strike {
    pub fn frames(&self) -> i32 {
        self.windup_frames + self.strike_frames + self.settle_frames
    }

    /// Pointer input on `frame` of this strike against a body placed at `body`.
    pub fn input(&self, frame: i32, dt: f64, body: BodyFrame) -> InputState {
        let held_until = self.windup_frames + self.strike_frames + FOLLOW_THROUGH_FRAMES;
        if frame >= held_until {
            return InputState::default();
        }
        let start = body.point(self.start.0, self.start.1);
        let end = body.point(self.end.0, self.end.1);
        let duration = (self.strike_frames - 1).max(1) as f64;
        let t0 = (frame - self.windup_frames).max(0) as f64 / duration;
        let t = t0.clamp(0.0, 1.0);
        let moving = t0 < 1.0;
        // The swing's velocity only matters on the step the tool appears, so a
        // scripted strike can start mid-swing.
        let down = frame >= self.windup_frames;
        InputState {
            active: down,
            down,
            x: start.x + (end.x - start.x) * t,
            y: start.y + (end.y - start.y) * t,
            vx: if down && moving {
                (end.x - start.x) / (duration * dt)
            } else {
                0.0
            },
            vy: if down && moving {
                (end.y - start.y) / (duration * dt)
            } else {
                0.0
            },
            power: self.power,
            tool: self.tool,
            moves: [None; MOVES_A_STEP],
        }
    }

    /// The same swing moved `along` its own direction and `across` it, in body
    /// heights. Small moves show how much an outcome hangs on exact aim.
    pub fn shifted(&self, along: f64, across: f64) -> Strike {
        let (du, dv) = (self.end.0 - self.start.0, self.end.1 - self.start.1);
        let length = libm::hypot(du, dv).max(1.0e-9);
        let (au, av) = (du / length, dv / length);
        let shift = (au * along - av * across, av * along + au * across);
        Strike {
            start: (self.start.0 + shift.0, self.start.1 + shift.1),
            end: (self.end.0 + shift.0, self.end.1 + shift.1),
            ..*self
        }
    }

    /// The same swing mirrored left to right across the body's middle.
    pub fn mirrored(&self) -> Strike {
        Strike {
            start: (-self.start.0, self.start.1),
            end: (-self.end.0, self.end.1),
            ..*self
        }
    }

    /// Parses `tool:u0,v0:u1,v1`, optionally followed by `:frames=16` (strike
    /// frames), `:windup=6`, `:settle=60`, and `:power=P` to try a strength
    /// other than the tool's swing power. Tools are `bat`, `knife`, or `hammer`
    /// (or `blunt`, `sharp`, `heavy`).
    pub fn parse(spec: &str) -> Result<Strike, String> {
        let mut parts = spec.split(':');
        let tool = parse_tool(parts.next().unwrap_or(""))?;
        let point = |text: Option<&str>| -> Result<(f64, f64), String> {
            let text = text.ok_or("expected tool:u0,v0:u1,v1")?;
            let (u, v) = text
                .split_once(',')
                .ok_or_else(|| format!("`{text}` should be u,v"))?;
            let number = |n: &str| {
                n.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("`{n}` is not a number"))
            };
            Ok((number(u)?, number(v)?))
        };
        let mut strike = Strike {
            tool,
            start: point(parts.next())?,
            end: point(parts.next())?,
            windup_frames: 6,
            strike_frames: 16,
            settle_frames: 60,
            power: swing_power(tool),
        };
        for option in parts {
            let (key, value) = option
                .split_once('=')
                .ok_or_else(|| format!("`{option}` should be key=value"))?;
            let number = value
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("`{value}` is not a number"))?;
            if number < 0.0 && key.trim() != "power" && key.trim() != "p" {
                return Err(format!("`{option}`: a number of steps is 0 or more"));
            }
            match key.trim() {
                "power" | "p" => strike.power = number,
                "frames" | "f" => strike.strike_frames = number as i32,
                "windup" | "w" => strike.windup_frames = number as i32,
                "settle" | "s" => strike.settle_frames = number as i32,
                other => return Err(format!("unknown option `{other}`")),
            }
        }
        Ok(strike)
    }
}

/// Writes the swing in the syntax [`Strike::parse`] reads.
impl fmt::Display for Strike {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{:.3},{:.3}:{:.3},{:.3}:power={}:frames={}:windup={}:settle={}",
            tool_spec_name(self.tool),
            self.start.0,
            self.start.1,
            self.end.0,
            self.end.1,
            self.power,
            self.strike_frames,
            self.windup_frames,
            self.settle_frames
        )
    }
}

/// One part of a [`Gesture`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GestureStep {
    /// The hand moves in a straight line to `to` (body coordinates) over
    /// `frames` steps, or jumps there when `frames` is zero.
    Move { to: (f64, f64), frames: i32 },
    /// The button goes down (`true`) or comes up.
    Press(bool),
    /// The hand stays still for this many steps.
    Wait(i32),
    /// Fighter `0`, the only or the left one, or `1` is told to make a move on
    /// the next step (`World::command`), as its key or button does.
    Act(usize, Move),
}

/// A tool used the way a person plays the app: the tool is in hand from the
/// first step and follows the pointer, and the button goes down and up
/// between moves of the hand. Unlike a [`Strike`], the tool starts at rest
/// where the hand first is, so the hand has to get it moving, and it hovers
/// over the body while the button is up, as in the app.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gesture {
    pub tool: ToolMode,
    pub power: f64,
    pub steps: &'static [GestureStep],
}

impl Gesture {
    pub fn frames(&self) -> i32 {
        self.steps
            .iter()
            .map(|step| match *step {
                GestureStep::Move { frames, .. } | GestureStep::Wait(frames) => frames.max(0),
                GestureStep::Press(_) | GestureStep::Act(..) => 0,
            })
            .sum()
    }

    /// Where the hand is (body coordinates) and whether the button is down on
    /// `frame`.
    pub fn hand(&self, frame: i32) -> ((f64, f64), bool) {
        let mut position = match self.steps.first() {
            Some(GestureStep::Move { to, .. }) => *to,
            _ => (0.0, 0.0),
        };
        let mut down = false;
        let mut elapsed = 0;
        for step in self.steps {
            match *step {
                GestureStep::Press(state) => down = state,
                GestureStep::Act(..) => {}
                GestureStep::Wait(frames) => {
                    if frame < elapsed + frames {
                        return (position, down);
                    }
                    elapsed += frames.max(0);
                }
                GestureStep::Move { to, frames } => {
                    if frames > 0 && frame < elapsed + frames {
                        let t = (frame - elapsed + 1) as f64 / frames as f64;
                        let along = (
                            position.0 + (to.0 - position.0) * t,
                            position.1 + (to.1 - position.1) * t,
                        );
                        return (along, down);
                    }
                    elapsed += frames.max(0);
                    position = to;
                }
            }
        }
        (position, down)
    }

    /// The steps that fire on `frame`: a move fires on the first frame after the
    /// steps before it, so several written one after another fire together.
    fn firing(&self, frame: i32) -> impl Iterator<Item = GestureStep> + '_ {
        let mut elapsed = 0;
        self.steps.iter().filter_map(move |step| {
            let fires = elapsed == frame;
            if let GestureStep::Move { frames, .. } | GestureStep::Wait(frames) = *step {
                elapsed += frames.max(0);
            }
            fires.then_some(*step)
        })
    }

    /// The moves the fighters are told to make on `frame`, by body, in the
    /// order written.
    pub fn moves(&self, frame: i32) -> [Option<(usize, Move)>; MOVES_A_STEP] {
        let mut moves = [None; MOVES_A_STEP];
        let made = self.firing(frame).filter_map(|step| match step {
            GestureStep::Act(body, made) => Some((body, made)),
            _ => None,
        });
        for (slot, made) in moves.iter_mut().zip(made) {
            *slot = Some(made);
        }
        moves
    }

    /// Pointer input on `frame` against a body placed at `body`. The tool is
    /// in play on every frame, as it is in the app.
    pub fn input(&self, frame: i32, body: BodyFrame) -> InputState {
        let ((u, v), down) = self.hand(frame);
        let hand = body.point(u, v);
        InputState {
            active: true,
            down,
            x: hand.x,
            y: hand.y,
            vx: 0.0,
            vy: 0.0,
            power: self.power,
            tool: self.tool,
            moves: self.moves(frame),
        }
    }

    /// The same gesture with every point moved `du` across and `dv` down the
    /// body, in body heights. Its steps are leaked to keep `Gesture` `Copy`,
    /// which suits the short-lived programs that shift and parse gestures.
    pub fn shifted(&self, du: f64, dv: f64) -> Gesture {
        let steps: Vec<GestureStep> = self
            .steps
            .iter()
            .map(|step| match *step {
                GestureStep::Move { to, frames } => GestureStep::Move {
                    to: (to.0 + du, to.1 + dv),
                    frames,
                },
                other => other,
            })
            .collect();
        Gesture {
            steps: Vec::leak(steps),
            ..*self
        }
    }

    /// The same gesture mirrored left to right across the body's middle, for a
    /// body built as the mirror image of this one (`World::mirrored`), its steps
    /// leaked as [`Gesture::shifted`]'s are.
    pub fn mirrored(&self) -> Gesture {
        let steps: Vec<GestureStep> = self
            .steps
            .iter()
            .map(|step| match *step {
                GestureStep::Move { to, frames } => GestureStep::Move {
                    to: (-to.0, to.1),
                    frames,
                },
                other => other,
            })
            .collect();
        Gesture {
            steps: Vec::leak(steps),
            ..*self
        }
    }

    /// Parses `tool:` followed by steps separated by `:`: `u,v` puts the hand
    /// there at once, `u,v/N` moves it there over N steps, `down` and `up`
    /// press and release the button, and `wait=N` holds still for N steps.
    /// The body (`World::command`) is told `jab`, `cross`, `step=in` and
    /// `step=out`, the second of two fighters with a 2 after the word (`jab2`,
    /// `step2=out`).
    /// `power=P` tries a strength other than the tool's swing power. For example
    /// `bat:-0.3,0.4:wait=10:down:0.05,0.4/12:wait=40:up:wait=30` hovers,
    /// presses, swings into the chest, leans there, and lets go.
    pub fn parse(spec: &str) -> Result<Gesture, String> {
        let mut parts = spec.split(':');
        let tool = parse_tool(parts.next().unwrap_or(""))?;
        let mut power = swing_power(tool);
        let mut steps = Vec::new();
        for part in parts {
            let part = part.trim();
            let number = |text: &str| {
                text.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("`{text}` is not a number"))
            };
            // A number of steps, which a grid's sum may have made negative.
            let steps_of = |text: &str| {
                let count = number(text)?;
                if count < 0.0 {
                    return Err(format!("`{part}`: a number of steps is 0 or more"));
                }
                Ok(count as i32)
            };
            match part {
                "down" => steps.push(GestureStep::Press(true)),
                "up" => steps.push(GestureStep::Press(false)),
                _ => {
                    if let Some(act) = fighter_move(part) {
                        steps.push(act);
                    } else if let Some(frames) = part.strip_prefix("wait=") {
                        steps.push(GestureStep::Wait(steps_of(frames)?));
                    } else if let Some(value) = part.strip_prefix("power=") {
                        power = number(value)?;
                    } else {
                        let (point, frames) = match part.split_once('/') {
                            Some((point, frames)) => (point, steps_of(frames)?),
                            None => (part, 0),
                        };
                        let (u, v) = point
                            .split_once(',')
                            .ok_or_else(|| format!("`{part}` should be u,v or u,v/N"))?;
                        steps.push(GestureStep::Move {
                            to: (number(u)?, number(v)?),
                            frames,
                        });
                    }
                }
            }
        }
        if !matches!(steps.first(), Some(GestureStep::Move { .. })) {
            return Err("a gesture starts with the point where the hand is".to_string());
        }
        Ok(Gesture {
            tool,
            power,
            steps: Vec::leak(steps),
        })
    }
}

/// Which way a walk goes, as a gesture writes it (`fighter_move`).
pub(crate) fn walk_word(way: i8) -> &'static str {
    match way.signum() {
        -1 => "left",
        1 => "right",
        _ => "off",
    }
}

/// The move `part` of a gesture tells a fighter to make, if it is one: `jab`, `cross`, `punch` (with the arm he would take), `body` (such a punch at his body),
/// `kick`, `block=on` and `block=off`, `step=in`, and `step=out`, `walk=left`, `walk=right` and `walk=off`, the second fighter's with a 2 after the word; and `shove=60`, a shove of 60 N s on its trunk from
/// outside, back toward its rear foot (negative, forward).
pub(crate) fn fighter_move(part: &str) -> Option<GestureStep> {
    let (word, value) = match part.split_once('=') {
        Some((word, value)) => (word, Some(value)),
        None => (part, None),
    };
    let (word, body) = match word.strip_suffix('2') {
        Some(word) => (word, 1),
        None => (word, 0),
    };
    let made = match (word, value) {
        ("jab", None) => Move::Jab,
        ("cross", None) => Move::Cross,
        ("punch", None) => Move::Punch,
        ("body", None) => Move::BodyPunch,
        ("kick", None) => Move::Kick,
        ("block", Some("on")) => Move::Block(true),
        ("block", Some("off")) => Move::Block(false),
        ("step", Some("in")) => Move::StepIn,
        ("step", Some("out")) => Move::StepOut,
        ("walk", Some("left")) => Move::Walk(-1),
        ("walk", Some("right")) => Move::Walk(1),
        ("walk", Some("off")) => Move::Walk(0),
        ("shove", Some(value)) => Move::Shoved(value.parse().ok()?),
        _ => return None,
    };
    Some(GestureStep::Act(body, made))
}

/// The moves a recorded gesture gives two side-view fighters on each step,
/// each with its fighter, to play a fight again step for step: the words
/// [`fighter_move`] reads, each `wait=N` moving on N steps, a tool and its
/// place at the front passed over. The Fight page's bout trial records a
/// bout so (`RP_GESTURE=1`), the computer opponent's decisions included,
/// and the engine's random fights theirs (`print_random_fights`); a world
/// built as theirs was and given these moves step by step does what theirs
/// did (`print_folded_joints` with `RP_REPLAY`).
pub fn replayed_moves(spec: &str) -> Result<Vec<Vec<(usize, Move)>>, String> {
    let mut steps: Vec<Vec<(usize, Move)>> = vec![Vec::new()];
    let parts = spec
        .split(':')
        .map(str::trim)
        .filter(|part| !part.is_empty());
    for (index, part) in parts.enumerate() {
        // The tool in hand, and where it is held.
        let tool = index == 0 && !part.contains('=') && fighter_move(part).is_none();
        if tool || part.contains(',') {
            continue;
        }
        if let Some(frames) = part.strip_prefix("wait=") {
            let frames: usize = frames
                .parse()
                .map_err(|_| format!("`{part}` wants a number of steps"))?;
            steps.extend((0..frames).map(|_| Vec::new()));
            continue;
        }
        match fighter_move(part) {
            Some(GestureStep::Act(body, made)) => {
                steps.last_mut().expect("a step").push((body, made))
            }
            _ => return Err(format!("unknown step `{part}` in a recorded gesture")),
        }
    }
    // The last step's own wait leaves an empty step after it.
    if steps.last().is_some_and(Vec::is_empty) {
        steps.pop();
    }
    Ok(steps)
}

/// Writes the gesture in the syntax [`Gesture::parse`] reads.
impl fmt::Display for Gesture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", tool_spec_name(self.tool))?;
        for step in self.steps {
            match *step {
                GestureStep::Move { to, frames } if frames > 0 => {
                    write!(f, ":{:.3},{:.3}/{frames}", to.0, to.1)?
                }
                GestureStep::Move { to, .. } => write!(f, ":{:.3},{:.3}", to.0, to.1)?,
                GestureStep::Press(true) => write!(f, ":down")?,
                GestureStep::Press(false) => write!(f, ":up")?,
                GestureStep::Wait(frames) => write!(f, ":wait={frames}")?,
                GestureStep::Act(body, made) => {
                    let who = if body == 0 {
                        "".to_string()
                    } else {
                        (body + 1).to_string()
                    };
                    match made {
                        Move::Jab => write!(f, ":jab{who}")?,
                        Move::Cross => write!(f, ":cross{who}")?,
                        Move::Punch => write!(f, ":punch{who}")?,
                        Move::BodyPunch => write!(f, ":body{who}")?,
                        Move::Kick => write!(f, ":kick{who}")?,
                        Move::Block(true) => write!(f, ":block{who}=on")?,
                        Move::Block(false) => write!(f, ":block{who}=off")?,
                        Move::StepIn => write!(f, ":step{who}=in")?,
                        Move::StepOut => write!(f, ":step{who}=out")?,
                        Move::Walk(way) => write!(f, ":walk{who}={}", walk_word(way))?,
                        Move::Shoved(newton_seconds) => write!(f, ":shove{who}={newton_seconds}")?,
                    }
                }
            }
        }
        write!(f, ":power={}", self.power)
    }
}

/// What a scenario plays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Play {
    /// A scripted swing, then maybe a second one after the first one's settle
    /// frames.
    Swing(Strike, Option<Strike>),
    /// A tool used the way a person plays the app.
    Gesture(Gesture),
}

impl Play {
    /// Whether every tool the play uses is the knife.
    pub fn knife_only(&self) -> bool {
        match self {
            Play::Swing(strike, followup) => {
                strike.tool == ToolMode::Sharp
                    && followup.map_or(true, |next| next.tool == ToolMode::Sharp)
            }
            Play::Gesture(gesture) => gesture.tool == ToolMode::Sharp,
        }
    }

    /// The tool the play starts with.
    pub fn tool(&self) -> ToolMode {
        match self {
            Play::Swing(strike, _) => strike.tool,
            Play::Gesture(gesture) => gesture.tool,
        }
    }

    pub fn frames(&self) -> i32 {
        match self {
            Play::Swing(strike, followup) => {
                strike.frames() + followup.map_or(0, |followup| followup.frames())
            }
            Play::Gesture(gesture) => gesture.frames(),
        }
    }

    /// Pointer input on `frame` against a body placed at `body`.
    pub fn input(&self, frame: i32, dt: f64, body: BodyFrame) -> InputState {
        match self {
            Play::Swing(strike, followup) => {
                let first = strike.frames();
                match followup {
                    Some(followup) if frame >= first => followup.input(frame - first, dt, body),
                    _ => strike.input(frame, dt, body),
                }
            }
            Play::Gesture(gesture) => gesture.input(frame, body),
        }
    }

    /// The play aimed a little differently: swings move `along` and `across`
    /// their own paths ([`Strike::shifted`]), and gestures move `along` across
    /// the body and `across` down it, all in body heights.
    pub fn shifted(&self, along: f64, across: f64) -> Play {
        match self {
            Play::Swing(strike, followup) => Play::Swing(
                strike.shifted(along, across),
                followup.map(|followup| followup.shifted(along, across)),
            ),
            Play::Gesture(gesture) => Play::Gesture(gesture.shifted(along, across)),
        }
    }

    /// The play mirrored left to right across the body's middle, for a body
    /// built as the mirror image of this one (`World::mirrored`).
    pub fn mirrored(&self) -> Play {
        match self {
            Play::Swing(strike, followup) => Play::Swing(
                strike.mirrored(),
                followup.map(|followup| followup.mirrored()),
            ),
            Play::Gesture(gesture) => Play::Gesture(gesture.mirrored()),
        }
    }
}

impl fmt::Display for Play {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Play::Swing(strike, None) => write!(f, "{strike}"),
            Play::Swing(strike, Some(followup)) => write!(f, "{strike} then {followup}"),
            Play::Gesture(gesture) => write!(f, "{gesture}"),
        }
    }
}

fn parse_tool(name: &str) -> Result<ToolMode, String> {
    match name.trim() {
        "bat" | "blunt" => Ok(ToolMode::Blunt),
        "knife" | "sharp" => Ok(ToolMode::Sharp),
        "hammer" | "heavy" | "sledgehammer" => Ok(ToolMode::Heavy),
        "fist" => Ok(ToolMode::Fist),
        other => Err(format!(
            "unknown tool `{other}`; use bat, knife, hammer, or fist"
        )),
    }
}

fn tool_spec_name(tool: ToolMode) -> &'static str {
    match tool {
        ToolMode::Blunt => "bat",
        ToolMode::Sharp => "knife",
        ToolMode::Heavy => "hammer",
        ToolMode::Fist => "fist",
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IntBand {
    pub min: i32,
    pub max: i32,
}

impl IntBand {
    pub const fn range(min: i32, max: i32) -> Self {
        Self { min, max }
    }

    pub const fn at_least(min: i32) -> Self {
        Self { min, max: i32::MAX }
    }

    pub fn contains(&self, value: i32) -> bool {
        (self.min..=self.max).contains(&value)
    }
}

impl Default for IntBand {
    fn default() -> Self {
        Self::at_least(0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DoubleBand {
    pub min: f64,
    pub max: f64,
}

impl DoubleBand {
    pub const fn range(min: f64, max: f64) -> Self {
        Self { min, max }
    }

    pub fn contains(&self, value: f64) -> bool {
        value >= self.min && value <= self.max
    }
}

impl Default for DoubleBand {
    fn default() -> Self {
        Self::range(0.0, f64::INFINITY)
    }
}

/// Injury bands a scenario should land in; anything left at its default is
/// unchecked.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScenarioExpectations {
    pub contacts: IntBand,
    pub bone_fractures: IntBand,
    pub rib_fractures: IntBand,
    pub skin_tears: IntBand,
    pub muscle_tears: IntBand,
    pub contusion_events: IntBand,
    pub tissue_fatigue_events: IntBand,
    pub tissue_plastic_events: IntBand,
    pub tear_propagations: IntBand,
    pub muscle_fiber_tears: IntBand,
    pub muscle_crush_ruptures: IntBand,
    pub organ_damage_events: IntBand,
    pub organ_penetrations: IntBand,
    pub rib_organ_punctures: IntBand,
    pub organ_ruptures: IntBand,
    pub skin_flap_detachments: IntBand,
    /// Tissue points split to open cuts.
    pub cut_openings: IntBand,
    pub vessel_lacerations: IntBand,
    pub fragment_vessel_lacerations: IntBand,
    pub wound_reopens: IntBand,
    pub fluid_emitted: IntBand,
    pub wound_fluid: IntBand,
    pub blood_stain_deposits: IntBand,
    /// How far blood ran down the skin, in pixels of trail.
    pub blood_trail_length: DoubleBand,
    pub fracture_marrow_sources: IntBand,
    pub opened_wounds: IntBand,
    pub final_free_fragments: IntBand,
    pub fragment_bone_contacts: IntBand,
    pub fragment_bone_resting_contacts: IntBand,
    pub sleeping_fragments: IntBand,
    pub sleep_events: IntBand,
    pub final_sleeping_fragments: IntBand,
    pub fragment_pair_resting_contacts: IntBand,
    pub fragment_floor_contacts: IntBand,
    pub fragment_floor_resting_contacts: IntBand,
    pub fragment_pair_contacts: IntBand,
    pub fragment_skin_punctures: IntBand,
    pub bone_joint_subluxations: IntBand,
    pub bone_joint_breaks: IntBand,
    pub joint_ligament_damage_events: IntBand,
    pub fragment_overlap: DoubleBand,
    pub bone_spin: DoubleBand,
    pub tissue_softening: DoubleBand,
    pub tissue_fatigue: DoubleBand,
    pub tissue_plasticity: DoubleBand,
    pub organ_damage: DoubleBand,
    pub blood_loss: DoubleBand,
    pub final_blood_volume: DoubleBand,
    pub final_blood_turgor: DoubleBand,
    /// How steady the tool is: the most its long axis may turn in one step
    /// (degrees), how many steps it may snap round by more than
    /// [`TOOL_SNAP_DEGREES`], and how often a held tool may lose touch with
    /// the body and find it again.
    pub tool_turn: DoubleBand,
    pub tool_snaps: IntBand,
    /// All the tool's turning over the run, in degrees.
    pub tool_turning: DoubleBand,
    pub contact_toggles: IntBand,
    /// Fastest a tissue point may move, in pixels per second.
    pub point_speed: DoubleBand,
    /// Farthest the tool may trail the hand while it touches nothing, in
    /// pixels.
    pub free_lag: DoubleBand,
    /// How far the tool may be from the hand at the end, in pixels.
    pub final_lag: DoubleBand,
    /// The fastest a fist moved, in pixels per second: a punch's speed.
    pub fist_speed: DoubleBand,
    /// Whether a body that stands by itself goes down, and whether it is down
    /// when the play ends, 1 if so.
    pub went_down: IntBand,
    pub down_at_end: IntBand,
}

/// A tool whose axis turns more than this in one step has snapped round
/// rather than turned.
pub const TOOL_SNAP_DEGREES: f64 = 45.0;

/// The figure stands for an adult 1.75 m tall, weighing about 70 kg; the
/// injury checks compare it with injury research in real units
/// (`docs/INJURY_REFERENCE.md`).
pub const BODY_HEIGHT_M: f64 = 1.75;

/// Blood in that adult: about 70 ml per kg of body weight (Gutierrez et al.
/// 2004, "Clinical review: Hemorrhagic shock").
pub const BLOOD_VOLUME_ML: f64 = 4900.0;

/// Metres per pixel for a body `body_height` pixels tall.
pub fn metres_per_px(body_height: f64) -> f64 {
    BODY_HEIGHT_M / body_height.max(1.0)
}

/// Metres per pixel in the scenarios' window, where the body is 561.6 px
/// tall: about 3.1 mm.
pub fn scenario_metres_per_px() -> f64 {
    metres_per_px(world_frame().height)
}

/// How often something happens in real life. The sweep judges it over its
/// replays of a scenario, aimed a little differently and on bones a little
/// weaker or stronger, as people's are; a single run can only break `Never`
/// and `Always`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Often {
    /// In no run.
    Never,
    /// In at most a third of the runs.
    Rarely,
    /// In some runs but not all.
    Sometimes,
    /// In at least half of the runs.
    Usually,
    /// In every run.
    Always,
}

impl Often {
    pub fn name(self) -> &'static str {
        match self {
            Often::Never => "never",
            Often::Rarely => "rarely",
            Often::Sometimes => "sometimes",
            Often::Usually => "usually",
            Often::Always => "always",
        }
    }

    /// Whether happening in `hits` of `runs` runs fits.
    pub fn fits(self, hits: usize, runs: usize) -> bool {
        match self {
            Often::Never => hits == 0,
            Often::Rarely => hits * 3 <= runs,
            Often::Sometimes => hits > 0 && hits < runs,
            Often::Usually => hits * 2 >= runs,
            Often::Always => hits == runs,
        }
    }
}

/// Something a blow does to the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// A bone of this part breaks.
    Breaks(BonePart),
    /// Any bone breaks.
    BreaksAnyBone,
    /// The skin splits or is cut open.
    OpensSkin,
    /// A major blood vessel is cut or torn.
    CutsArtery,
    /// The flesh is bruised.
    Bruises,
    /// A bone breaks and the skin opens over it.
    OpenFracture,
    /// A body that stands by itself is knocked out.
    KnocksOut,
    /// A blow concusses it, and it staggers.
    Rocks,
    /// A shin breaks, and it does not go down.
    StandsOnABrokenShin,
}

impl Outcome {
    /// Whether it happened in `result`.
    pub fn happened(self, result: &ScenarioResult) -> bool {
        match self {
            Outcome::Breaks(part) => result.part_fractures[part.index()] > 0,
            Outcome::BreaksAnyBone => result.part_fractures.iter().any(|&count| count > 0),
            Outcome::OpensSkin => result.struck_skin_tears > 0 || result.cut_openings > 0,
            Outcome::CutsArtery => {
                result.vessel_lacerations + result.fragment_vessel_lacerations > 0
            }
            Outcome::Bruises => result.contusion_events > 0,
            Outcome::OpenFracture => result.open_fractures > 0,
            Outcome::KnocksOut => result.knocked_out > 0,
            Outcome::Rocks => result.rocked > 0,
            Outcome::StandsOnABrokenShin => {
                Outcome::Breaks(BonePart::Shin).happened(result) && result.went_down == 0
            }
        }
    }

    pub fn describe(self) -> String {
        match self {
            Outcome::Breaks(part) => format!("the {} breaks", part.name()),
            Outcome::BreaksAnyBone => "a bone breaks".to_string(),
            Outcome::OpensSkin => "the skin opens".to_string(),
            Outcome::CutsArtery => "an artery is cut".to_string(),
            Outcome::Bruises => "the flesh bruises".to_string(),
            Outcome::OpenFracture => "a bone breaks open through the skin".to_string(),
            Outcome::KnocksOut => "he is knocked out".to_string(),
            Outcome::Rocks => "he is rocked".to_string(),
            Outcome::StandsOnABrokenShin => "he stands on a broken shin".to_string(),
        }
    }

    /// A short name for reports.
    pub fn slug(self) -> String {
        match self {
            Outcome::Breaks(part) => format!("breaks_{}", part.name().replace(' ', "_")),
            Outcome::BreaksAnyBone => "breaks_any_bone".to_string(),
            Outcome::OpensSkin => "opens_skin".to_string(),
            Outcome::CutsArtery => "cuts_artery".to_string(),
            Outcome::Bruises => "bruises".to_string(),
            Outcome::OpenFracture => "open_fracture".to_string(),
            Outcome::KnocksOut => "knocks_out".to_string(),
            Outcome::Rocks => "rocks".to_string(),
            Outcome::StandsOnABrokenShin => "stands_on_a_broken_shin".to_string(),
        }
    }
}

/// Something a scenario must do as it happens in real life, how often, and
/// the research it rests on (`docs/INJURY_REFERENCE.md` has the details).
#[derive(Clone, Copy, Debug)]
pub struct RealCheck {
    pub outcome: Outcome,
    pub often: Often,
    pub source: &'static str,
    /// Why the engine cannot meet this yet, or empty. A known gap is still
    /// judged and reported, but apart from the checks that must pass.
    pub gap: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct Scenario {
    pub name: &'static str,
    pub intent: &'static str,
    pub play: Play,
    /// Checks of the engine and of how the tools handle.
    pub expectations: ScenarioExpectations,
    /// What the play does in real life, from injury research.
    pub real: &'static [RealCheck],
    /// How strong the bones are, against the tuned strength: the sweep plays
    /// weaker and stronger bones too, as people's differ.
    pub bone_strength: f64,
}

/// Broken bone stays in the limb ([`Scenario::real_world_problems`]).
const BONE_STAYS: &str =
    "Hu et al. 2024: a bone segment thrown out of a limb is rare, from high-energy crashes";

impl Scenario {
    /// One custom swing or gesture, with no bands to check.
    pub fn custom(play: Play) -> Scenario {
        Scenario {
            name: "custom",
            intent: "custom",
            play,
            expectations: ScenarioExpectations::default(),
            real: &[],
            bone_strength: 1.0,
        }
    }

    pub fn frames(&self) -> i32 {
        self.play.frames()
    }

    /// Pointer input on `frame` of the scenario against a body placed at `body`.
    pub fn input(&self, frame: i32, dt: f64, body: BodyFrame) -> InputState {
        self.play.input(frame, dt, body)
    }

    /// The scenario aimed a little differently ([`Play::shifted`]).
    pub fn shifted(&self, along: f64, across: f64) -> Scenario {
        Scenario {
            play: self.play.shifted(along, across),
            ..*self
        }
    }

    /// The scenario mirrored left to right across the body's middle: the
    /// mirror image of its blow on the mirror image of the body
    /// (`World::mirrored`).
    pub fn mirrored(&self) -> Scenario {
        Scenario {
            play: self.play.mirrored(),
            ..*self
        }
    }

    /// The scenario on a body whose bones are `strength` times as strong as
    /// tuned.
    pub fn with_bone_strength(&self, strength: f64) -> Scenario {
        Scenario {
            bone_strength: strength,
            ..*self
        }
    }

    /// The body it is played on ([`settled_body`]).
    pub fn body(&self) -> World {
        settled_body(self.materials())
    }

    /// The materials the scenario plays on: the defaults with the settings
    /// the tools were given ([`use_settings`]), as [`Scenario::materials_on`]
    /// makes them.
    pub fn materials(&self) -> Materials {
        self.materials_on(set_materials())
    }

    /// `base` as the scenario plays on it: on bones as strong as its
    /// `bone_strength`. A grid of settings plays each of its rows on its own
    /// base.
    pub fn materials_on(&self, base: Materials) -> Materials {
        let mut materials = base;
        materials.bone_fracture_impulse *= self.bone_strength;
        materials
    }

    /// The real-world checks over a sweep's runs of this scenario: how often
    /// each outcome happened against how often it does in real life. Known
    /// gaps are left to [`Scenario::sweep_gaps`].
    pub fn sweep_violations(&self, results: &[&ScenarioResult]) -> Vec<String> {
        self.sweep_misses(results, false)
    }

    /// The known gaps over a sweep's runs: how far each is from real life, or
    /// that it now matches and its note can go.
    pub fn sweep_gaps(&self, results: &[&ScenarioResult]) -> Vec<String> {
        let runs = results.len();
        self.real
            .iter()
            .filter(|check| !check.gap.is_empty())
            .map(|check| {
                let hits = results
                    .iter()
                    .filter(|result| check.outcome.happened(result))
                    .count();
                if check.often.fits(hits, runs) {
                    format!(
                        "{}: {}={hits}/{runs} runs now matches real life ({}); the gap is closed",
                        self.name,
                        check.outcome.slug(),
                        check.often.name()
                    )
                } else {
                    format!(
                        "{}: {}={hits}/{runs} runs, but {} in real life: {}",
                        self.name,
                        check.outcome.slug(),
                        check.often.name(),
                        check.gap
                    )
                }
            })
            .collect()
    }

    fn sweep_misses(&self, results: &[&ScenarioResult], gaps: bool) -> Vec<String> {
        let runs = results.len();
        self.real
            .iter()
            .filter(|check| check.gap.is_empty() != gaps)
            .filter_map(|check| {
                let hits = results
                    .iter()
                    .filter(|result| check.outcome.happened(result))
                    .count();
                (!check.often.fits(hits, runs)).then(|| {
                    format!(
                        "{}: {}={hits}/{runs} runs, but {} in real life ({})",
                        self.name,
                        check.outcome.slug(),
                        check.often.name(),
                        check.source
                    )
                })
            })
            .collect()
    }

    /// What a run did against real life: the scenario's own checks that one
    /// run can judge (never and always), and rules for every play.
    pub fn real_world_problems(&self, result: &ScenarioResult) -> Vec<String> {
        let r = result;
        let mut problems = Vec::new();
        for check in self.real.iter().filter(|check| check.gap.is_empty()) {
            let happened = check.outcome.happened(r);
            let wrong = match check.often {
                Often::Never => happened,
                Often::Always => !happened,
                _ => false,
            };
            if wrong {
                problems.push(format!(
                    "{}={}, but {} in real life ({})",
                    check.outcome.slug(),
                    u8::from(happened),
                    check.often.name(),
                    check.source
                ));
            }
        }
        // A knife notches and cuts into long bones but does not break them;
        // breaking one takes a heavy chopping blade (Lynn and Fairgrieve 2009;
        // Gentile et al. 2019).
        if self.play.knife_only() {
            let long_bones: i32 = BonePart::ALL
                .iter()
                .filter(|part| part.is_long_bone())
                .map(|part| r.part_fractures[part.index()])
                .sum();
            if long_bones > 0 {
                problems.push(format!(
                    "knife_breaks_long_bone={long_bones}, but a knife only notches long bones (Lynn and Fairgrieve 2009)"
                ));
            }
        }
        // Bleeding follows what was cut (Lewis et al. 2017, the surgical
        // bleeding scale, which grades each bleeding site): a wound that
        // misses arteries oozes at most 10 ml a minute, an open fracture's
        // marrow up to 50, and a cut artery spurts at least 10.
        if let Some(total) = r.bleeding_ml_per_min() {
            let per_site = total / f64::from(r.max_active_wounds.max(1));
            let rate = if Outcome::CutsArtery.happened(r) {
                total
            } else {
                per_site
            };
            if Outcome::CutsArtery.happened(r) {
                if rate < 10.0 {
                    problems.push(format!(
                        "bleeding={rate:.1} ml/min, but a cut artery spurts at least 10 (Lewis et al. 2017)"
                    ));
                }
            } else {
                let limit = if r.fracture_marrow_sources > 0 {
                    50.0
                } else {
                    10.0
                };
                if rate > limit {
                    problems.push(format!(
                        "bleeding={rate:.1} ml/min a wound, but wounds that miss arteries bleed at most {limit:.0} (Lewis et al. 2017)"
                    ));
                }
            }
        }
        // Broken bone stays in the limb, and at worst a broken end pokes out
        // through the skin: a segment thrown clear of a limb is rare, and comes
        // from high-energy injuries such as a motorcycle hitting a car (Hu et
        // al. 2024), not from a blow or a cut.
        if r.bone_pieces_out > 0 {
            problems.push(format!(
                "bone_pieces_out={}, but broken bone stays in the limb ({BONE_STAYS})",
                r.bone_pieces_out
            ));
        }
        // Struck flesh moves at most twice as fast as the tool that hit it,
        // the limit of a perfectly elastic collision; faster flesh is the
        // simulation flinging it. His own moves fling it as fast too. Flesh
        // that goes with its bone is not flung, however fast he throws an arm
        // out to catch himself: the bones' speed is watched by itself
        // (`Watchdog::Flung`).
        let flesh_limit = 2.0 * r.max_tool_speed.max(LIVING_SPEED);
        if r.max_thrown_speed > flesh_limit {
            problems.push(format!(
                "flesh_speed={:.0} px/s, above {flesh_limit:.0}: twice the striker's speed",
                r.max_thrown_speed
            ));
        }
        problems
    }

    /// Band violations of `result`, one line each.
    pub fn violations(&self, result: &ScenarioResult) -> Vec<String> {
        let e = &self.expectations;
        let r = result;
        let checks = [
            int("contacts", r.tissue_contacts + r.bone_contacts, e.contacts),
            int("bone_fractures", r.bone_fractures, e.bone_fractures),
            int("rib_fractures", r.rib_fractures, e.rib_fractures),
            int("skin_tears", r.skin_tears, e.skin_tears),
            int("muscle_tears", r.muscle_tears, e.muscle_tears),
            int("contusion_events", r.contusion_events, e.contusion_events),
            int(
                "tissue_fatigue_events",
                r.tissue_fatigue_events,
                e.tissue_fatigue_events,
            ),
            int(
                "tissue_plastic_events",
                r.tissue_plastic_events,
                e.tissue_plastic_events,
            ),
            int(
                "tear_propagations",
                r.tear_propagations,
                e.tear_propagations,
            ),
            int(
                "muscle_fiber_tears",
                r.muscle_fiber_tears,
                e.muscle_fiber_tears,
            ),
            int(
                "muscle_crush_ruptures",
                r.muscle_crush_ruptures,
                e.muscle_crush_ruptures,
            ),
            int(
                "organ_damage_events",
                r.organ_damage_events,
                e.organ_damage_events,
            ),
            int(
                "organ_penetrations",
                r.organ_penetrations,
                e.organ_penetrations,
            ),
            int(
                "rib_organ_punctures",
                r.rib_organ_punctures,
                e.rib_organ_punctures,
            ),
            int("organ_ruptures", r.organ_ruptures, e.organ_ruptures),
            int(
                "skin_flap_detachments",
                r.skin_flap_detachments,
                e.skin_flap_detachments,
            ),
            int("cut_openings", r.cut_openings, e.cut_openings),
            int(
                "vessel_lacerations",
                r.vessel_lacerations,
                e.vessel_lacerations,
            ),
            int(
                "fragment_vessel_lacerations",
                r.fragment_vessel_lacerations,
                e.fragment_vessel_lacerations,
            ),
            int("wound_reopens", r.wound_reopens, e.wound_reopens),
            int("fluid_emitted", r.fluid_emitted, e.fluid_emitted),
            int("wound_fluid", r.wound_fluid, e.wound_fluid),
            int(
                "blood_stain_deposits",
                r.blood_stain_deposits,
                e.blood_stain_deposits,
            ),
            real(
                "blood_trail_length",
                r.blood_trail_length,
                e.blood_trail_length,
            ),
            real("blood_loss", r.blood_loss, e.blood_loss),
            real(
                "final_blood_volume",
                r.final_blood_volume,
                e.final_blood_volume,
            ),
            real(
                "final_blood_turgor",
                r.final_blood_turgor,
                e.final_blood_turgor,
            ),
            real("max_organ_damage", r.max_organ_damage, e.organ_damage),
            int(
                "fracture_marrow_sources",
                r.fracture_marrow_sources,
                e.fracture_marrow_sources,
            ),
            int("opened_wounds", r.opened_wounds, e.opened_wounds),
            int(
                "final_free_fragments",
                r.final_free_fragments,
                e.final_free_fragments,
            ),
            int(
                "fragment_bone_contacts",
                r.fragment_bone_contacts,
                e.fragment_bone_contacts,
            ),
            int(
                "fragment_bone_resting_contacts",
                r.fragment_bone_resting_contacts,
                e.fragment_bone_resting_contacts,
            ),
            int(
                "sleeping_fragments",
                r.max_sleeping_fragments,
                e.sleeping_fragments,
            ),
            int("sleep_events", r.fragment_sleep_events, e.sleep_events),
            int(
                "final_sleeping_fragments",
                r.final_sleeping_fragments,
                e.final_sleeping_fragments,
            ),
            int(
                "fragment_pair_resting_contacts",
                r.fragment_pair_resting_contacts,
                e.fragment_pair_resting_contacts,
            ),
            int(
                "fragment_floor_contacts",
                r.fragment_floor_contacts,
                e.fragment_floor_contacts,
            ),
            int(
                "fragment_floor_resting_contacts",
                r.fragment_floor_resting_contacts,
                e.fragment_floor_resting_contacts,
            ),
            int(
                "fragment_pair_contacts",
                r.fragment_pair_contacts,
                e.fragment_pair_contacts,
            ),
            int(
                "fragment_skin_punctures",
                r.fragment_skin_punctures,
                e.fragment_skin_punctures,
            ),
            int(
                "bone_joint_subluxations",
                r.bone_joint_subluxations,
                e.bone_joint_subluxations,
            ),
            int(
                "bone_joint_breaks",
                r.bone_joint_breaks,
                e.bone_joint_breaks,
            ),
            int(
                "joint_ligament_damage_events",
                r.joint_ligament_damage_events,
                e.joint_ligament_damage_events,
            ),
            real(
                "fragment_overlap",
                r.max_fragment_overlap,
                e.fragment_overlap,
            ),
            real("bone_spin", r.max_bone_angular_speed, e.bone_spin),
            real(
                "tissue_softening",
                r.max_tissue_softening,
                e.tissue_softening,
            ),
            real("tissue_fatigue", r.max_tissue_fatigue, e.tissue_fatigue),
            real(
                "tissue_plasticity",
                r.max_tissue_plasticity,
                e.tissue_plasticity,
            ),
            real("max_tool_turn", r.max_tool_turn, e.tool_turn),
            int("tool_snaps", r.tool_snaps, e.tool_snaps),
            real("tool_turning", r.tool_turning, e.tool_turning),
            int("contact_toggles", r.contact_toggles, e.contact_toggles),
            real("max_point_speed", r.max_point_speed, e.point_speed),
            real("max_free_lag", r.max_free_lag, e.free_lag),
            real("final_lag", r.final_lag, e.final_lag),
            real("max_fist_speed", r.max_fist_speed, e.fist_speed),
            int("went_down", r.went_down, e.went_down),
            int("down_at_end", r.down_at_end, e.down_at_end),
        ];
        let mut problems: Vec<String> = checks.into_iter().flatten().collect();
        problems.extend(self.real_world_problems(r));
        problems
            .into_iter()
            .map(|problem| format!("{}: {problem}", self.name))
            .collect()
    }
}

fn int(name: &str, value: i32, band: IntBand) -> Option<String> {
    (!band.contains(value)).then(|| format!("{name}={value} outside {}..{}", band.min, band.max))
}

fn real(name: &str, value: f64, band: DoubleBand) -> Option<String> {
    (!band.contains(value))
        .then(|| format!("{name}={value:.3} outside {:.3}..{:.3}", band.min, band.max))
}

/// What happened over a scenario: event counts summed over its frames, peaks,
/// and the final state.
#[derive(Clone, Debug, Default)]
pub struct ScenarioResult {
    pub tissue_contacts: i32,
    pub bone_contacts: i32,
    pub fractures: i32,
    pub skin_tears: i32,
    pub muscle_tears: i32,
    pub muscle_fiber_tears: i32,
    pub contusion_events: i32,
    pub tissue_fatigue_events: i32,
    pub tissue_plastic_events: i32,
    pub tear_propagations: i32,
    pub muscle_crush_ruptures: i32,
    pub organ_damage_events: i32,
    pub organ_penetrations: i32,
    pub rib_organ_punctures: i32,
    pub organ_ruptures: i32,
    pub skin_flap_detachments: i32,
    pub cut_openings: i32,
    pub vessel_lacerations: i32,
    pub fragment_vessel_lacerations: i32,
    pub wound_reopens: i32,
    pub max_active_contusions: i32,
    pub detachments: i32,
    pub bone_detachments: i32,
    pub bone_joint_breaks: i32,
    pub bone_joint_subluxations: i32,
    pub joint_ligament_damage_events: i32,
    pub bone_fractures: i32,
    pub rib_fractures: i32,
    pub final_bones: i32,
    pub fluid_emitted: i32,
    pub wound_fluid: i32,
    /// Blood that stayed under unbroken skin, in particles.
    pub internal_bleeding: i32,
    pub blood_loss: f64,
    pub final_blood_volume: f64,
    pub final_blood_turgor: f64,
    pub blood_stain_deposits: i32,
    /// Blood that welled onto the skin, in particles.
    pub skin_blood_drops: i32,
    /// Drops of it that ran off the body's edge and dripped.
    pub blood_drips: i32,
    /// How far it ran down the skin, in pixels of trail.
    pub blood_trail_length: f64,
    pub fracture_marrow_sources: i32,
    /// Bending breaks that broke a butterfly wedge out of the struck side.
    pub butterfly_fragments: i32,
    pub opened_wounds: i32,
    pub max_active_wounds: i32,
    pub wound_leaks: i32,
    pub max_active_fluids: i32,
    pub max_active_blood_stains: i32,
    pub fragment_hits: i32,
    pub fragment_tears: i32,
    pub fragment_skin_punctures: i32,
    pub fragment_bone_contacts: i32,
    pub fragment_bone_resting_contacts: i32,
    pub fragment_pair_contacts: i32,
    pub fragment_pair_resting_contacts: i32,
    pub fragment_floor_contacts: i32,
    pub fragment_floor_resting_contacts: i32,
    pub max_impact: f64,
    pub max_bone_load: f64,
    pub max_point_load: f64,
    pub max_depth: f64,
    pub max_fragment_depth: f64,
    pub max_fragment_impulse: f64,
    pub max_fragment_overlap: f64,
    pub max_wound_pressure: f64,
    pub max_wound_clot: f64,
    pub max_organ_damage: f64,
    pub max_contusion: f64,
    pub max_tissue_softening: f64,
    pub max_tissue_fatigue: f64,
    pub max_tissue_plasticity: f64,
    pub max_bone_angular_speed: f64,
    pub final_free_fragments: i32,
    /// Pieces of broken bone that ended outside the body (`bone_pieces_out`).
    pub bone_pieces_out: i32,
    /// Pieces of a closed break that ended outside the skin
    /// (`closed_pieces_out`).
    pub closed_pieces_out: i32,
    /// Whole bones that ended outside the skin (`whole_bones_out`).
    pub whole_bones_out: i32,
    pub final_spinning_fragments: i32,
    pub final_sleeping_fragments: i32,
    pub max_active_fragments: i32,
    pub max_sleeping_fragments: i32,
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
    pub blood_stain_budget_replacements: i32,
    pub wound_budget_replacements: i32,
    pub max_solver_iterations: i32,
    /// Largest turn of the tool's long axis from one step to the next, in
    /// degrees; the steps it snapped round by more than [`TOOL_SNAP_DEGREES`];
    /// and all of its turning over the run.
    pub max_tool_turn: f64,
    pub tool_snaps: i32,
    pub tool_turning: f64,
    /// Times a held tool lost touch with the body and found it again.
    pub contact_toggles: i32,
    /// Fastest any tissue point moved, in pixels per second.
    pub max_point_speed: f64,
    /// The fastest flesh was thrown past the bones it hangs on
    /// ([`FleshPlaces::thrown`]).
    pub max_thrown_speed: f64,
    /// Farthest the tool trailed the hand while it touched nothing, in
    /// pixels: how tightly it follows the pointer.
    pub max_free_lag: f64,
    /// How far the tool was from the hand on the last step, in pixels: one
    /// held still where nothing is drawn should be in hand.
    pub final_lag: f64,
    /// How well a knife cut follows its blade (`measure_cut`): the length of
    /// the blade's path on the steps it cut fibers, the opened skin slit's
    /// length in the rest shape, and how far, on average, the slit runs from
    /// the path, in pixels.
    pub blade_path_length: f64,
    pub slit_length: f64,
    pub slit_off_path: f64,
    /// How wide an opened cut gapes at the end, in pixels: the skin at the
    /// middle of the blade's path and at its widest, and the muscle at its
    /// widest.
    pub skin_gap_middle: f64,
    pub skin_gap_max: f64,
    pub muscle_gap_max: f64,
    /// Bones broken by part, indexed by [`BonePart::index`].
    pub part_fractures: [i32; BONE_PARTS],
    /// Fibers of the skin that what struck it tore or cut: not those a wound
    /// then tore on, nor those a broken bone tore from inside.
    pub struck_skin_tears: i32,
    /// Breaks whose ends came out through the skin.
    pub open_fractures: i32,
    /// The most load each part of the skeleton took, as a share of what
    /// breaks it: a bone that reached 1 broke.
    pub part_peak_load: [f64; BONE_PARTS],
    /// Fastest the tool moved, in pixels per second.
    pub max_tool_speed: f64,
    /// Fastest a fist (the end of its hand's bone) moved from one step to
    /// the next, in pixels per second.
    pub max_fist_speed: f64,
    /// Steps since the body first lost blood.
    pub bleed_frames: i32,
    /// How he fared, each 1 if so: he went down, was
    /// down when the play ended, was knocked out; and how many blows rocked it.
    pub went_down: i32,
    pub down_at_end: i32,
    pub knocked_out: i32,
    pub rocked: i32,
    last_positions: Vec<Vec2>,
    last_places: FleshPlaces,
    last_tool_axis: Option<Vec2>,
    last_touching: bool,
    touched_this_press: bool,
    /// The knife tip's moves on the steps it cut fibers.
    blade_path: Vec<(Vec2, Vec2)>,
    last_tip: Option<Vec2>,
    last_cuts: i32,
    /// Where each arm's fist was on the last step.
    last_fists: Option<[Vec2; 2]>,
}

// The private ones are what it measures by while the play goes on.
crate::words_of!(ScenarioResult {
    tissue_contacts,
    bone_contacts,
    fractures,
    skin_tears,
    muscle_tears,
    muscle_fiber_tears,
    contusion_events,
    tissue_fatigue_events,
    tissue_plastic_events,
    tear_propagations,
    muscle_crush_ruptures,
    organ_damage_events,
    organ_penetrations,
    rib_organ_punctures,
    organ_ruptures,
    skin_flap_detachments,
    cut_openings,
    vessel_lacerations,
    fragment_vessel_lacerations,
    wound_reopens,
    max_active_contusions,
    detachments,
    bone_detachments,
    bone_joint_breaks,
    bone_joint_subluxations,
    joint_ligament_damage_events,
    bone_fractures,
    rib_fractures,
    final_bones,
    fluid_emitted,
    wound_fluid,
    internal_bleeding,
    blood_loss,
    final_blood_volume,
    final_blood_turgor,
    blood_stain_deposits,
    skin_blood_drops,
    blood_drips,
    blood_trail_length,
    fracture_marrow_sources,
    butterfly_fragments,
    opened_wounds,
    max_active_wounds,
    wound_leaks,
    max_active_fluids,
    max_active_blood_stains,
    fragment_hits,
    fragment_tears,
    fragment_skin_punctures,
    fragment_bone_contacts,
    fragment_bone_resting_contacts,
    fragment_pair_contacts,
    fragment_pair_resting_contacts,
    fragment_floor_contacts,
    fragment_floor_resting_contacts,
    max_impact,
    max_bone_load,
    max_point_load,
    max_depth,
    max_fragment_depth,
    max_fragment_impulse,
    max_fragment_overlap,
    max_wound_pressure,
    max_wound_clot,
    max_organ_damage,
    max_contusion,
    max_tissue_softening,
    max_tissue_fatigue,
    max_tissue_plasticity,
    max_bone_angular_speed,
    final_free_fragments,
    bone_pieces_out,
    closed_pieces_out,
    whole_bones_out,
    final_spinning_fragments,
    final_sleeping_fragments,
    max_active_fragments,
    max_sleeping_fragments,
    fragment_sleep_events,
    fragment_wake_events,
    fragment_budget_skips,
    fracture_budget_blocks,
    fragment_bone_checks,
    fragment_bone_budget_skips,
    fragment_pair_checks,
    fragment_pair_budget_skips,
    fragment_tissue_checks,
    fragment_tissue_budget_skips,
    fluid_budget_replacements,
    blood_stain_budget_replacements,
    wound_budget_replacements,
    max_solver_iterations,
    max_tool_turn,
    tool_snaps,
    tool_turning,
    contact_toggles,
    max_point_speed,
    max_thrown_speed,
    max_free_lag,
    final_lag,
    blade_path_length,
    slit_length,
    slit_off_path,
    skin_gap_middle,
    skin_gap_max,
    muscle_gap_max,
    part_fractures,
    struck_skin_tears,
    open_fractures,
    part_peak_load,
    max_tool_speed,
    max_fist_speed,
    bleed_frames,
    went_down,
    down_at_end,
    knocked_out,
    rocked,
} without {
    last_positions: Vec::new(),
    last_places: FleshPlaces {
        places: Vec::new(),
        his: Vec::new(),
    },
    last_tool_axis: None,
    last_touching: false,
    touched_this_press: false,
    blade_path: Vec::new(),
    last_tip: None,
    last_cuts: 0,
    last_fists: None,
});

impl ScenarioResult {
    /// How fast the body bled on average since it first lost blood, in ml a
    /// minute for the 1.75 m adult the figure stands for, or `None` when it
    /// bled for under half a second.
    pub fn bleeding_ml_per_min(&self) -> Option<f64> {
        (self.bleed_frames >= 30)
            .then(|| self.blood_loss * BLOOD_VOLUME_ML / (f64::from(self.bleed_frames) / 3600.0))
    }

    /// Adds one step's events and peaks; `input` is what the step was played
    /// with.
    pub fn accumulate(&mut self, world: &World, input: &InputState) {
        self.accumulate_steadiness(world, input);
        let tip = world.current_tool_pose().map(|pose| pose.contact_end);
        let cuts = world.stats().broken_skin + world.stats().broken_muscle;
        if let (Some(from), Some(to)) = (self.last_tip, tip) {
            if input.tool == ToolMode::Sharp && cuts > self.last_cuts {
                self.blade_path.push((from, to));
            }
        }
        (self.last_tip, self.last_cuts) = (tip, cuts);
        let debug = world.debug();
        self.tissue_contacts += debug.tissue_contacts;
        self.bone_contacts += debug.bone_contacts;
        self.fractures += debug.fractures;
        for (count, fresh) in self.part_fractures.iter_mut().zip(debug.part_fractures) {
            *count += fresh;
        }
        self.max_tool_speed = self.max_tool_speed.max(debug.striker_speed);
        self.down_at_end = i32::from(world.fighter_fallen(0));
        self.went_down = self.went_down.max(self.down_at_end);
        self.knocked_out = self.knocked_out.max(i32::from(world.knocked_out(0)));
        self.rocked = world.rocked(0).0 as i32;
        let fists = fist_places(world);
        if let Some(last) = self.last_fists {
            let dt = world.materials().fixed_dt.max(1.0e-9);
            for (now, then) in fists.iter().zip(last) {
                let speed = libm::hypot(now.x - then.x, now.y - then.y) / dt;
                self.max_fist_speed = self.max_fist_speed.max(speed);
            }
        }
        self.last_fists = Some(fists);
        for bone in world.bones() {
            let share = bone.break_load / bone.fracture_impulse.max(1.0);
            let peak = &mut self.part_peak_load[bone.part.index()];
            *peak = peak.max(share);
        }
        for (peak, broke) in self.part_peak_load.iter_mut().zip(debug.part_break_share) {
            *peak = peak.max(broke);
        }
        if debug.blood_loss > 0.0 {
            self.bleed_frames += 1;
        }
        self.max_impact = self.max_impact.max(debug.impact);
        self.max_bone_load = self.max_bone_load.max(debug.max_bone_load);
        self.max_point_load = self.max_point_load.max(debug.max_point_load);
        self.max_depth = self.max_depth.max(debug.max_depth);
        self.max_fragment_depth = self.max_fragment_depth.max(debug.max_fragment_depth);
        self.max_fragment_impulse = self.max_fragment_impulse.max(debug.max_fragment_impulse);
        self.max_fragment_overlap = self.max_fragment_overlap.max(debug.max_fragment_overlap);
        self.max_wound_pressure = self.max_wound_pressure.max(debug.max_wound_pressure);
        self.max_wound_clot = self.max_wound_clot.max(debug.max_wound_clot);
        self.max_organ_damage = self.max_organ_damage.max(debug.max_organ_damage);
        self.max_contusion = self.max_contusion.max(debug.max_contusion);
        self.max_tissue_softening = self.max_tissue_softening.max(debug.max_tissue_softening);
        self.max_tissue_fatigue = self.max_tissue_fatigue.max(debug.max_tissue_fatigue);
        self.max_tissue_plasticity = self.max_tissue_plasticity.max(debug.max_tissue_plasticity);
        self.max_bone_angular_speed = self
            .max_bone_angular_speed
            .max(debug.max_bone_angular_speed);
        self.max_active_wounds = self.max_active_wounds.max(debug.active_wounds);
        self.max_active_contusions = self.max_active_contusions.max(debug.active_contusions);
        self.wound_leaks += debug.wound_leaks;
        self.muscle_fiber_tears += debug.muscle_fiber_tears;
        self.muscle_crush_ruptures += debug.muscle_crush_ruptures;
        self.organ_damage_events += debug.organ_damage_events;
        self.organ_penetrations += debug.organ_penetrations;
        self.rib_organ_punctures += debug.rib_organ_punctures;
        self.organ_ruptures += debug.organ_ruptures;
        self.skin_flap_detachments += debug.skin_flap_detachments;
        self.vessel_lacerations += debug.vessel_lacerations;
        self.fragment_vessel_lacerations += debug.fragment_vessel_lacerations;
        self.wound_reopens += debug.wound_reopens;
        self.max_active_blood_stains = self.max_active_blood_stains.max(debug.active_blood_stains);
        self.fragment_bone_contacts += debug.fragment_bone_contacts;
        self.fragment_bone_resting_contacts += debug.fragment_bone_resting_contacts;
        self.fragment_pair_contacts += debug.fragment_pair_contacts;
        self.fragment_pair_resting_contacts += debug.fragment_pair_resting_contacts;
        self.fragment_floor_contacts += debug.fragment_floor_contacts;
        self.fragment_floor_resting_contacts += debug.fragment_floor_resting_contacts;
        self.max_active_fluids = self.max_active_fluids.max(active_fluid_count(world));
        self.max_active_fragments = self.max_active_fragments.max(debug.active_fragments);
        self.max_sleeping_fragments = self.max_sleeping_fragments.max(debug.sleeping_fragments);
        self.fragment_sleep_events += debug.fragment_sleep_events;
        self.fragment_wake_events += debug.fragment_wake_events;
        self.bone_joint_subluxations += debug.bone_joint_subluxations;
        self.joint_ligament_damage_events += debug.joint_ligament_damage_events;
        self.fragment_budget_skips += debug.fragment_budget_skips;
        self.fracture_budget_blocks += debug.fracture_budget_blocks;
        self.fragment_bone_checks += debug.fragment_bone_checks;
        self.fragment_bone_budget_skips += debug.fragment_bone_budget_skips;
        self.fragment_pair_checks += debug.fragment_pair_checks;
        self.fragment_pair_budget_skips += debug.fragment_pair_budget_skips;
        self.fragment_tissue_checks += debug.fragment_tissue_checks;
        self.fragment_tissue_budget_skips += debug.fragment_tissue_budget_skips;
        self.fragment_skin_punctures += debug.fragment_skin_punctures;
        self.fluid_budget_replacements += debug.fluid_budget_replacements;
        self.blood_stain_budget_replacements += debug.blood_stain_budget_replacements;
        self.wound_budget_replacements += debug.wound_budget_replacements;
        self.max_solver_iterations = self.max_solver_iterations.max(debug.solver_iterations);
    }

    fn accumulate_steadiness(&mut self, world: &World, input: &InputState) {
        let axis = tool_axis(world);
        if let (Some(last), Some(axis)) = (self.last_tool_axis, axis) {
            let turn = turn_degrees(last, axis);
            self.max_tool_turn = self.max_tool_turn.max(turn);
            self.tool_turning += turn;
            if turn > TOOL_SNAP_DEGREES {
                self.tool_snaps += 1;
            }
        }
        self.last_tool_axis = axis;

        let touching = tool_touching(world);
        if input.down {
            if touching && !self.last_touching && self.touched_this_press {
                self.contact_toggles += 1;
            }
            self.touched_this_press |= touching;
        } else {
            self.touched_this_press = false;
        }
        if !touching && tool_axis(world).is_some() {
            self.max_free_lag = self.max_free_lag.max(tool_lag(world, input));
        }
        self.final_lag = if tool_axis(world).is_some() {
            tool_lag(world, input)
        } else {
            0.0
        };
        self.last_touching = touching;
        self.max_point_speed = self
            .max_point_speed
            .max(fastest_point_speed(world, &self.last_positions));
        self.max_thrown_speed = (0..world.points().len())
            .map(|point| self.last_places.thrown(world, point))
            .fold(self.max_thrown_speed, f64::max);
        self.last_places = FleshPlaces::of(world);
        self.last_positions.clear();
        self.last_positions
            .extend(world.points().iter().map(|point| point.position));
    }

    /// Takes the running totals and final state from the world at the end.
    pub fn finish(&mut self, world: &World) {
        let stats = world.stats();
        self.skin_tears = stats.broken_skin;
        self.muscle_tears = stats.broken_muscle;
        self.muscle_fiber_tears = stats.muscle_fiber_tears;
        self.contusion_events = stats.contusion_events;
        self.tissue_fatigue_events = stats.tissue_fatigue_events;
        self.tissue_plastic_events = stats.tissue_plastic_events;
        self.tear_propagations = stats.tear_propagations;
        self.muscle_crush_ruptures = stats.muscle_crush_ruptures;
        self.organ_damage_events = stats.organ_damage_events;
        self.organ_penetrations = stats.organ_penetrations;
        self.rib_organ_punctures = stats.rib_organ_punctures;
        self.organ_ruptures = stats.organ_ruptures;
        self.skin_flap_detachments = stats.skin_flap_detachments;
        self.cut_openings = stats.cut_openings;
        self.vessel_lacerations = stats.vessel_lacerations;
        self.fragment_vessel_lacerations = stats.fragment_vessel_lacerations;
        self.wound_reopens = stats.wound_reopens;
        self.detachments = stats.broken_attachments;
        self.bone_detachments = stats.broken_bone_attachments;
        self.bone_joint_breaks = stats.broken_bone_joints;
        self.bone_joint_subluxations = stats.bone_joint_subluxations;
        self.joint_ligament_damage_events = stats.joint_ligament_damage_events;
        self.bone_fractures = stats.fractured_bones;
        self.rib_fractures = stats.fractured_ribs;
        self.open_fractures = stats.open_fractures;
        self.final_bones = world.bones().len() as i32;
        self.fluid_emitted = stats.emitted_fluid_particles;
        self.wound_fluid = stats.wound_fluid_particles;
        self.internal_bleeding = stats.internal_bleeding;
        self.blood_loss = stats.blood_loss;
        self.final_blood_volume = world.blood_volume_fraction();
        self.final_blood_turgor = world.blood_turgor_scale();
        self.blood_stain_deposits = stats.blood_stain_deposits;
        self.skin_blood_drops = stats.skin_blood_drops;
        self.blood_drips = stats.blood_drips;
        self.blood_trail_length = stats.blood_trail_length;
        self.fracture_marrow_sources = stats.fracture_marrow_sources;
        self.butterfly_fragments = stats.butterfly_fragments;
        self.opened_wounds = stats.opened_wounds;
        self.fragment_hits = stats.fragment_tissue_hits;
        self.fragment_tears = stats.fragment_tissue_tears;
        self.fragment_skin_punctures = stats.fragment_skin_punctures;
        self.final_free_fragments = free_fragment_count(world);
        self.final_spinning_fragments = spinning_fragment_count(world);
        self.final_sleeping_fragments = sleeping_fragment_count(world);
        self.bone_pieces_out = bone_pieces_out(world);
        self.closed_pieces_out = closed_pieces_out(world);
        self.whole_bones_out = whole_bones_out(world);
        self.struck_skin_tears = world.body_state(0).map_or(0, |state| state.skin_tears);
        self.measure_cut(world);
    }

    /// Measures the knife's cut against the blade's path (see
    /// `blade_path_length` and the fields after it). Each pair of lips gives
    /// where the cut ran in the rest shape, between the two lips' rest
    /// places, and how far apart they are now.
    fn measure_cut(&mut self, world: &World) {
        let path = &self.blade_path;
        self.blade_path_length = path.iter().map(|&(a, b)| span(a, b)).sum();
        let mut lines = Vec::new();
        for cut in world.opened_cuts() {
            let [(lip_start, lip_end), (twin_start, twin_end)] = cut.lips;
            let [(rest_start, rest_end), (rest_twin_start, rest_twin_end)] = cut.rest_lips;
            let start = midpoint(rest_start, rest_twin_start);
            let end = midpoint(rest_end, rest_twin_end);
            let gap = (span(lip_start, twin_start) + span(lip_end, twin_end)) * 0.5;
            lines.push((cut.layer, start, end, gap));
        }
        let widest = |layer: TissueLayer| {
            lines
                .iter()
                .filter(|line| line.0 == layer)
                .map(|line| line.3)
                .fold(0.0, f64::max)
        };
        self.skin_gap_max = widest(TissueLayer::Skin);
        self.muscle_gap_max = widest(TissueLayer::Muscle);
        let skin: Vec<_> = lines
            .iter()
            .filter(|line| line.0 == TissueLayer::Skin)
            .collect();
        self.slit_length = skin.iter().map(|line| span(line.1, line.2)).sum();
        if skin.is_empty() || path.is_empty() {
            return;
        }
        self.slit_off_path = skin
            .iter()
            .flat_map(|line| [line.1, line.2])
            .map(|point| distance_to_path(point, path))
            .sum::<f64>()
            / (skin.len() * 2) as f64;
        let middle = point_along_path(path, self.blade_path_length * 0.5);
        self.skin_gap_middle = skin
            .iter()
            .map(|line| (span(midpoint(line.1, line.2), middle), line.3))
            .fold((f64::INFINITY, 0.0), |best, here| {
                if here.0 < best.0 {
                    here
                } else {
                    best
                }
            })
            .1;
    }
}

fn span(a: Vec2, b: Vec2) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    (dx * dx + dy * dy).sqrt()
}

fn midpoint(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: (a.x + b.x) * 0.5,
        y: (a.y + b.y) * 0.5,
    }
}

/// The distance from `point` to the nearest of the segments of `path`.
fn distance_to_path(point: Vec2, path: &[(Vec2, Vec2)]) -> f64 {
    path.iter()
        .map(|&(a, b)| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length_sq = dx * dx + dy * dy;
            let t = if length_sq > 1.0e-12 {
                (((point.x - a.x) * dx + (point.y - a.y) * dy) / length_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            span(
                point,
                Vec2 {
                    x: a.x + dx * t,
                    y: a.y + dy * t,
                },
            )
        })
        .fold(f64::INFINITY, f64::min)
}

/// The point `along` pixels down the segments of `path`, taken in order.
fn point_along_path(path: &[(Vec2, Vec2)], along: f64) -> Vec2 {
    let mut left = along;
    for &(a, b) in path {
        let length = span(a, b);
        if left <= length && length > 0.0 {
            let t = left / length;
            return Vec2 {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
            };
        }
        left -= length;
    }
    path[path.len() - 1].1
}

/// Plays `scenario` on a fresh body, calling `observe` after every step, and
/// returns the final world and the result.
pub fn run(
    scenario: &Scenario,
    observe: impl FnMut(i32, &InputState, &World),
) -> (World, ScenarioResult) {
    run_on(create_lone_boxer(scenario.materials()), scenario, observe)
}

/// [`run`] on a body the caller made from the scenario's
/// [`Scenario::materials`], such as one that times its phases
/// ([`World::time_phases`]) or a copy of one built before ([`settled_body`]).
pub fn run_on(
    world: World,
    scenario: &Scenario,
    observe: impl FnMut(i32, &InputState, &World),
) -> (World, ScenarioResult) {
    run_at(world, scenario, world_frame(), observe)
}

/// [`run_on`] on a body standing at `body`, such as the scenarios' body moved
/// across the world ([`World::move_across`]): the play is aimed at the body
/// where it is.
pub fn run_at(
    mut world: World,
    scenario: &Scenario,
    body: BodyFrame,
    mut observe: impl FnMut(i32, &InputState, &World),
) -> (World, ScenarioResult) {
    let mut result = ScenarioResult::default();
    let dt = world.materials().fixed_dt;
    for frame in 0..scenario.frames() {
        let input = scenario.input(frame, dt, body);
        world.step(dt, &input, SCENARIO_WIDTH);
        result.accumulate(&world, &input);
        observe(frame, &input, &world);
    }
    result.finish(&world);
    (world, result)
}

/// How fast a body that moves by itself moves its own flesh, in pixels a
/// second, 7.5 m/s: a fighter's fist flies at 8 to 10, and its head comes down
/// at 5 when it falls.
pub const LIVING_SPEED: f64 = 2400.0;

/// The direction the handle points from the bat's barrel or the hammer's
/// head, or the knife's blade or the fist points, while a tool is in play.
pub fn tool_axis(world: &World) -> Option<Vec2> {
    let pose = world.current_tool_pose()?;
    Some(match pose.tool {
        ToolMode::Sharp | ToolMode::Fist => pose.heading,
        ToolMode::Blunt | ToolMode::Heavy => pose.side,
    })
}

/// Angle between two directions, in degrees.
pub fn turn_degrees(from: Vec2, to: Vec2) -> f64 {
    let cross = from.x * to.y - from.y * to.x;
    let dot = from.x * to.x + from.y * to.y;
    libm::atan2(cross, dot).abs().to_degrees()
}

/// How far the tool's driven point is from the hand, in pixels.
pub fn tool_lag(world: &World, input: &InputState) -> f64 {
    let tool = world.tool_position();
    libm::hypot(input.x - tool.x, input.y - tool.y)
}

/// The tool touched tissue or bone on the last step. It touches only while it
/// is pressed; what touches in a fight, which has no tool, is a fighter's fist.
pub fn tool_touching(world: &World) -> bool {
    let debug = world.debug();
    debug.down && (debug.tissue_contacts > 0 || debug.bone_contacts > 0)
}

/// How many times as fast as his flesh a scrap torn away from it may go before
/// it counts as flung.
const SCRAP_MAY_GO: f64 = 2.0;

/// Where each point of flesh is and where its place on his bones is
/// ([`World::posture_target`]), and which points are still part of him
/// ([`World::flesh_points`]), to tell a step later how fast each was thrown.
#[derive(Clone, Debug, Default)]
pub struct FleshPlaces {
    places: Vec<(Vec2, Option<Vec2>)>,
    his: Vec<bool>,
}

impl FleshPlaces {
    pub fn of(world: &World) -> Self {
        let points = world.points().iter().enumerate();
        Self {
            places: points
                .map(|(index, point)| (point.position, world.posture_target(index)))
                .collect(),
            his: world.flesh_points(),
        }
    }

    /// How fast point `point` has been thrown in the step since, in pixels a
    /// second: through the world, or past its place on the bones where that is
    /// slower, as for the skin of a hand he swings. A scrap torn away, which
    /// nothing draws and no tool meets, counts `SCRAP_MAY_GO` times less: a few
    /// grams on their last fiber are whipped along by a smashed forearm at up to
    /// three and a half times a sledgehammer's speed, unseen (39 of the 43 of 300
    /// blows through the guard that flung any; 2026-12-25).
    pub fn thrown(&self, world: &World, point: usize) -> f64 {
        let (Some(now), Some(&(last, last_place))) =
            (world.points().get(point), self.places.get(point))
        else {
            return 0.0;
        };
        if now.pinned {
            return 0.0;
        }
        let gone = (now.position.x - last.x, now.position.y - last.y);
        let through = libm::hypot(gone.0, gone.1);
        let past = match (world.posture_target(point), last_place) {
            (Some(place), Some(last)) => {
                libm::hypot(gone.0 - (place.x - last.x), gone.1 - (place.y - last.y))
            }
            _ => through,
        };
        let speed = through.min(past) / world.materials().fixed_dt.max(1.0e-9);
        if self.his.get(point) == Some(&false) {
            speed / SCRAP_MAY_GO
        } else {
            speed
        }
    }
}

/// Fastest any free tissue point moved since it was at `last_positions` one
/// step ago, in pixels per second. (A point's `previous` is not always where
/// it was a step ago, so it cannot stand in for this.)
pub fn fastest_point_speed(world: &World, last_positions: &[Vec2]) -> f64 {
    let dt = world.materials().fixed_dt.max(1.0e-9);
    world
        .points()
        .iter()
        .zip(last_positions)
        .filter(|(point, _)| !point.pinned)
        .map(|(point, last)| libm::hypot(point.position.x - last.x, point.position.y - last.y))
        .fold(0.0, f64::max)
        / dt
}

pub fn tool_name(tool: ToolMode) -> &'static str {
    match tool {
        ToolMode::Blunt => "blunt",
        ToolMode::Sharp => "sharp",
        ToolMode::Heavy => "heavy",
        ToolMode::Fist => "fist",
    }
}

pub fn active_fluid_count(world: &World) -> i32 {
    world
        .fluids()
        .iter()
        .filter(|fluid| fluid.life > 0.0)
        .count() as i32
}

/// Broken pieces and splinters: a broken arm's two halves, which hinge where it
/// broke, a rib's, and the chips that lie loose in the flesh.
pub fn free_fragment(bone: &BoneSegment) -> bool {
    !bone.pinned && (bone.fractured || bone.splinter)
}

pub fn free_fragment_count(world: &World) -> i32 {
    world
        .bones()
        .iter()
        .filter(|bone| free_fragment(bone))
        .count() as i32
}

pub fn spinning_fragment_count(world: &World) -> i32 {
    world
        .bones()
        .iter()
        .filter(|bone| free_fragment(bone) && bone.angular_velocity.abs() > 0.08)
        .count() as i32
}

/// How far, in point spacings, a piece of broken bone may lie from all
/// flesh and still be in the body, as in an open wound.
const BONE_OUT_REACH: f64 = 3.0;

/// Pieces of broken bone that have left the body: pieces whose middle lies
/// farther than `BONE_OUT_REACH` point spacings from all of the body's
/// tissue, as one flung out onto the floor. Flesh a blow crushed counts:
/// drawn as crushed flesh, it is still the limb, and a piece lying in a limb
/// smashed to pulp, which the guard holds away from the trunk, has not left
/// the body.
pub fn bone_pieces_out(world: &World) -> i32 {
    let points = world.points();
    let reach = world.materials().point_spacing * BONE_OUT_REACH;
    world
        .bones()
        .iter()
        .filter(|bone| bone.fractured || bone.splinter)
        .filter(|bone| {
            let middle = midpoint(bone.a, bone.b);
            !points
                .iter()
                .any(|point| !point.is_ghost() && span(point.position, middle) <= reach)
        })
        .count() as i32
}

/// Pieces of a closed break, the chips it broke off included, whose middle
/// lies outside the skin. A closed break leaves the skin whole, so its
/// pieces belong inside it, but a hard blow can squeeze the flesh off a
/// broken bone and leave a piece bare beside the limb; this counts how often,
/// for the sweep to report until the flesh holds them (an open break's pieces
/// may poke out).
pub fn closed_pieces_out(world: &World) -> i32 {
    world
        .bones()
        .iter()
        .filter(|bone| (bone.fractured || bone.splinter) && !bone.open_break)
        .filter(|bone| !inside_the_skin(world, midpoint(bone.a, bone.b)))
        .count() as i32
}

/// Whole bones whose middle lies outside the skin. A bone that has not
/// broken belongs inside its limb whatever is done to the flesh on it; this
/// counts how often one ends up bare beside it, as a hand's bone did once a
/// blow stripped its flesh off it, for the sweep to report.
pub fn whole_bones_out(world: &World) -> i32 {
    world
        .bones()
        .iter()
        .filter(|bone| !bone.fractured && !bone.splinter)
        .filter(|bone| !inside_the_skin(world, midpoint(bone.a, bone.b)))
        .count() as i32
}

/// Whether `at` lies within the skin as drawn, torn or crushed skin
/// included.
pub fn inside_the_skin(world: &World, at: Vec2) -> bool {
    let points = world.points();
    world
        .triangles()
        .iter()
        .filter(|triangle| triangle.layer == TissueLayer::Skin)
        .any(|triangle| {
            let [a, b, c] = [triangle.a, triangle.b, triangle.c].map(|i| points[i].position);
            let side = |p: Vec2, q: Vec2| (q.x - p.x) * (at.y - p.y) - (q.y - p.y) * (at.x - p.x);
            let (ab, bc, ca) = (side(a, b), side(b, c), side(c, a));
            (ab >= 0.0 && bc >= 0.0 && ca >= 0.0) || (ab <= 0.0 && bc <= 0.0 && ca <= 0.0)
        })
}

/// Where each arm's fist is, the end of its hand's bone, the viewer's left
/// arm first.
pub fn fist_places(world: &World) -> [Vec2; 2] {
    let mut places = [Vec2::default(); 2];
    for bone in world.bones() {
        if bone.part != BonePart::Hand || bone.splinter {
            continue;
        }
        match bone.limb {
            Limb::LeftArm => places[0] = bone.b,
            Limb::RightArm => places[1] = bone.b,
            _ => {}
        }
    }
    places
}

pub fn sleeping_fragment_count(world: &World) -> i32 {
    world
        .bones()
        .iter()
        .filter(|bone| free_fragment(bone) && bone.sleeping)
        .count() as i32
}

/// The tuned scenario with this name.
pub fn scenario(name: &str) -> Option<Scenario> {
    scenarios()
        .into_iter()
        .find(|scenario| scenario.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy plays exactly as a body built afresh: the checks rely on it, and
    /// anything the world holds that does not copy whole would break it.
    #[test]
    fn a_copied_body_plays_as_one_built_afresh() {
        let materials = Materials::default();
        let mut fresh = create_lone_boxer(materials);
        let _first = settled_body(materials);
        let mut copy = settled_body(materials);
        let frame = world_frame();
        let dt = materials.fixed_dt;
        for step in 0..40 {
            // A hammer swung through his guard into the chest, so the copy is
            // hurt as well as moved.
            let at = frame.point(0.60 - 0.04 * step as f64, 0.30);
            let input = InputState {
                active: true,
                down: step >= 5,
                x: at.x,
                y: at.y,
                tool: ToolMode::Heavy,
                power: swing_power(ToolMode::Heavy),
                ..InputState::default()
            };
            fresh.step(dt, &input, SCENARIO_WIDTH);
            copy.step(dt, &input, SCENARIO_WIDTH);
        }
        assert_eq!(fresh.points().len(), copy.points().len());
        for (a, b) in fresh.points().iter().zip(copy.points()) {
            assert_eq!(
                (a.position.x.to_bits(), a.position.y.to_bits()),
                (b.position.x.to_bits(), b.position.y.to_bits())
            );
        }
        for (a, b) in fresh.bones().iter().zip(copy.bones()) {
            assert_eq!(
                (
                    a.a.x.to_bits(),
                    a.a.y.to_bits(),
                    a.b.x.to_bits(),
                    a.b.y.to_bits()
                ),
                (
                    b.a.x.to_bits(),
                    b.a.y.to_bits(),
                    b.b.x.to_bits(),
                    b.b.y.to_bits()
                )
            );
        }
        assert_eq!(
            format!("{:?}", fresh.stats()),
            format!("{:?}", copy.stats())
        );
    }

    /// Settings given to one thread are its bodies' alone, a value that is the
    /// engine's own default too, over which the AI's file lays another: bodies are
    /// kept once built, and one must not be taken for the other.
    #[test]
    fn settings_given_to_one_thread_are_its_own() {
        let depth = || settled_body(set_materials()).materials().rock_depth;
        let (in_play, default) = (depth(), Materials::default().rock_depth);
        assert_ne!(
            in_play, default,
            "the AI's file no longer changes rock_depth: take another setting"
        );
        let given = vec![("rock_depth".to_string(), default.to_string())];
        let (here, elsewhere) = with_settings(given, || {
            let other = std::thread::scope(|scope| scope.spawn(depth).join());
            (depth(), other.expect("a body"))
        });
        assert_eq!((here, elsewhere, depth()), (default, in_play, in_play));
        assert!(settings_given().is_empty());
    }

    /// A gesture tells him his moves: `jab` and `cross` fire on the step after
    /// the steps before them, read back as written, and stay the same arm's when
    /// the gesture is mirrored for his mirror image.
    #[test]
    fn gestures_tell_him_his_moves() {
        let gesture = Gesture::parse("fist:-0.4,0.3:wait=5:cross:wait=3:jab:wait=9").unwrap();
        assert_eq!(gesture.tool, ToolMode::Fist);
        let told = |gesture: &Gesture| -> Vec<(i32, (usize, Move))> {
            (0..gesture.frames())
                .flat_map(|frame| {
                    let moves = gesture.moves(frame).into_iter().flatten();
                    moves.map(move |made| (frame, made))
                })
                .collect()
        };
        let moves = vec![(5, (0, Move::Cross)), (8, (0, Move::Jab))];
        assert_eq!(told(&gesture), moves);
        assert_eq!(Gesture::parse(&gesture.to_string()).unwrap(), gesture);
        assert_eq!(told(&gesture.mirrored()), moves);
        // Both on the same step are both told.
        let both = Gesture::parse("fist:-0.4,0.3:wait=2:cross:jab:wait=4").unwrap();
        assert_eq!(
            both.moves(2)[..2],
            [Some((0, Move::Cross)), Some((0, Move::Jab))]
        );
    }

    #[test]
    fn strike_spec_parses_tool_path_and_options() {
        let strike = Strike::parse("hammer:-0.26,0.34:0.3,0.34:settle=90").unwrap();
        assert_eq!(strike.tool, ToolMode::Heavy);
        assert_eq!(strike.start, (-0.26, 0.34));
        assert_eq!(strike.end, (0.3, 0.34));
        assert_eq!(strike.power, swing_power(ToolMode::Heavy));
        assert_eq!(strike.settle_frames, 90);
        assert_eq!(Strike::parse("knife:0,0:1,1:power=5").unwrap().power, 5.0);
        assert!(Strike::parse("spoon:0,0:1,1").is_err());
        assert!(Strike::parse("bat:0,0").is_err());
        assert!(Strike::parse("bat:0,0:1,1:settle=-1").is_err());
    }

    #[test]
    fn strike_spec_round_trips() {
        for scenario in scenarios() {
            let strikes = match scenario.play {
                Play::Swing(strike, followup) => [Some(strike), followup],
                Play::Gesture(_) => continue,
            };
            for strike in strikes.into_iter().flatten() {
                let spec = strike.to_string();
                assert_eq!(Strike::parse(&spec), Ok(strike), "{spec}");
            }
        }
    }

    #[test]
    fn gesture_spec_parses_and_round_trips() {
        let gesture =
            Gesture::parse("bat:-0.3,0.4:wait=10:down:0.05,0.4/12:wait=40:up:wait=30").unwrap();
        assert_eq!(gesture.tool, ToolMode::Blunt);
        assert_eq!(gesture.power, swing_power(ToolMode::Blunt));
        assert_eq!(gesture.frames(), 92);
        assert_eq!(Gesture::parse(&gesture.to_string()), Ok(gesture));
        assert!(Gesture::parse("bat:down:0,0.4/4").is_err());
        assert!(Gesture::parse("bat:0,0.4:sideways").is_err());
        assert!(Gesture::parse("bat:0,0.4:wait=-3").is_err());
        assert!(Gesture::parse("bat:0,0.4:0.1,0.4/-2").is_err());
    }

    /// Every gesture scenario is written in the syntax `--gesture` reads and
    /// reads back as the same play: `--list` prints plays that replay as they
    /// are.
    #[test]
    fn gesture_scenarios_read_back_as_written() {
        for scenario in scenarios() {
            if let Play::Gesture(gesture) = scenario.play {
                let spec = gesture.to_string();
                assert_eq!(Gesture::parse(&spec), Ok(gesture), "{}", scenario.name);
            }
        }
    }

    #[test]
    fn gesture_hand_hovers_presses_moves_and_lets_go() {
        let gesture = Gesture::parse("hammer:0,0.5:wait=2:down:0.4,0.5/4:up:wait=1").unwrap();
        assert_eq!(gesture.hand(0), ((0.0, 0.5), false));
        assert_eq!(gesture.hand(1), ((0.0, 0.5), false));
        let ((u, _), down) = gesture.hand(2);
        assert!(down && (u - 0.1).abs() < 1.0e-12);
        assert_eq!(gesture.hand(5), ((0.4, 0.5), true));
        assert_eq!(gesture.hand(6), ((0.4, 0.5), false));
        let body = world_frame();
        assert!(gesture.input(0, body).active);
    }

    #[test]
    fn shifted_strike_moves_along_and_across_its_path() {
        let strike = Strike::parse("bat:0,0.5:0.4,0.5").unwrap();
        let moved = strike.shifted(0.01, 0.02);
        assert!((moved.start.0 - 0.01).abs() < 1.0e-12);
        assert!((moved.start.1 - 0.52).abs() < 1.0e-12);
        assert!((moved.end.0 - 0.41).abs() < 1.0e-12);
    }

    #[test]
    fn scenario_input_holds_through_then_lets_go_and_plays_the_followup() {
        let scenario = scenario("boxer_cut_thigh_bleeds_again").unwrap();
        let dt = 1.0 / 60.0;
        let body = world_frame();
        let Play::Swing(first, Some(followup)) = scenario.play else {
            panic!("boxer_cut_thigh_bleeds_again plays two swings");
        };
        assert!(!scenario.input(first.windup_frames - 1, dt, body).down);
        assert!(scenario.input(first.windup_frames, dt, body).down);
        let released = first.windup_frames + first.strike_frames + FOLLOW_THROUGH_FRAMES;
        assert!(scenario.input(released - 1, dt, body).down);
        assert!(!scenario.input(released, dt, body).down);
        let swing = first.frames() + followup.windup_frames;
        let input = scenario.input(swing, dt, body);
        assert!(input.down);
        assert_eq!(input.tool, ToolMode::Blunt);
    }
}
