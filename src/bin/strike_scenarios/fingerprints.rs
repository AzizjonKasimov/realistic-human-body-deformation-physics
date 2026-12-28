//! Fingerprints (`--fingerprints`): a fixed set of plays, and of each how
//! everything stood and moved on every step, to the last digit, in a few
//! letters. Another build plays the same plays from that list again
//! (`--against LIST`) and says which come out otherwise, from which step on, and
//! how to play each again: the check for a change that must not alter play at
//! all, such as code taken out, renamed, or made faster (`tools\same_play.ps1`).
//! The sweeps and the random blows that `--diff` sets side by side take minutes to
//! hours and tell whether two builds hurt about as often, never whether they play
//! the same.

use super::*;
use random::{play_option, random_plays};
use std::ops::ControlFlow;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::AtomicBool;

/// The file a list of fingerprints is written to.
pub(crate) const PRINTS_FILE: &str = "fingerprints.txt";

/// A blow for what the others never bring about, which most of the code behind an
/// injury waits for: the scenarios and the random blows are as hard as a person's.
pub(crate) struct HardBlow {
    /// What it brings about.
    name: &'static str,
    play: &'static str,
    /// Settings it is played with, as `--set` takes them, that make this all but
    /// certain however the engine changes: blows picked for what they did in one
    /// version did nothing of the kind in the next. Nothing reads them while he is
    /// built, so they are laid on his finished body, and no other has to be built.
    set: &'static str,
    /// Whether it has come about, looked at after every step.
    pub(crate) seen: fn(&rp::World) -> bool,
}

/// The hard blows, those first that show the most settings for the fewest steps
/// (`each_setting.rs`).
pub(crate) const HARD_BLOWS: [HardBlow; 11] = [
    HardBlow {
        name: "bones broken to pieces",
        play: "gesture hammer:0.424,0.352:wait=4:down:-0.089,0.298/3:wait=3:up:0.424,0.352/6:wait=2:down:-0.129,0.294/3:wait=4:up:wait=20:power=9.1",
        set: "",
        seen: |world| world.stats().butterfly_fragments > 0,
    },
    HardBlow {
        name: "a slash across the chest",
        play: "strike knife:0.500,0.278:-0.011,0.288:power=9.1:frames=12:windup=2:settle=81",
        set: "",
        seen: |world| world.stats().skin_flap_detachments > 0,
    },
    HardBlow {
        name: "a quick slash",
        play: "strike knife:-0.365,0.186:0.124,0.183:power=9.1:frames=6:windup=2:settle=30",
        set: "",
        seen: |world| world.stats().tear_propagations > 0,
    },
    HardBlow {
        name: "a rib through an organ",
        play: "strike knife:-0.087,0.456:0.204,-0.332:power=4.155:frames=8:windup=2:settle=12",
        set: "bone_impact_transfer=2,rib_organ_puncture_impulse=100,rib_organ_puncture_radius=40",
        seen: |world| world.stats().rib_organ_punctures > 0,
    },
    HardBlow {
        name: "a blunt blow over an artery",
        play: "strike hammer:0.450,0.600:-0.100,0.600:power=2.6:frames=6:windup=2:settle=20",
        set: "major_vessel_cut_radius=60",
        seen: |world| world.stats().vessel_lacerations > 0,
    },
    HardBlow {
        name: "a wound knocked open again",
        play: "strike knife:0.095,0.560:0.130,0.660:power=3:frames=8:windup=2:settle=50 then bat:0.700,0.640:0.050,0.640:power=2.1:frames=9:windup=2:settle=22",
        set: "wound_clot_rate=2,wound_reopen_load_threshold=50",
        seen: |world| world.stats().wound_reopens > 0,
    },
    HardBlow {
        name: "a cut through the organs",
        play: "strike knife:0.079,0.356:0.154,0.856:power=9.1:frames=10:windup=2:settle=122",
        set: "",
        seen: |world| world.stats().organ_ruptures > 0,
    },
    HardBlow {
        name: "blood at the side of the world",
        play: "strike knife:0.350,0.300:-0.150,0.420:power=9.1:frames=6:windup=2:settle=90",
        set: "fluid_gravity_scale=0,fluid_damping=1.05",
        seen: |world| {
            let mut drops = world.fluids().iter();
            drops.any(|drop| (drop.position.x - SCENARIO_WIDTH / 2.0).abs() > 600.0)
        },
    },
    HardBlow {
        name: "a rocked head",
        play: "strike bat:0.010,0.031:0.248,0.473:power=2.1:frames=6:windup=2:settle=90",
        set: "rock_even_odds=8",
        seen: |world| world.rocked(0).0 > 0 && !world.knocked_out(0),
    },
    HardBlow {
        name: "knocked out and coming to",
        play: "strike bat:0.010,0.031:0.248,0.473:power=2.1:frames=6:windup=2:settle=150",
        set: "knockout_turn=12,knockout_more_seconds=0.5",
        seen: |world| world.knocked_out(0) && !world.skull_cracked(0),
    },
    HardBlow {
        name: "chips of bone at rest",
        play: "gesture hammer:0.500,0.720:wait=2:down:-0.200,0.720/4:wait=2:up:0.500,0.820/5:down:-0.200,0.820/4:wait=2:up:wait=130:power=9.1",
        set: "bone_impact_transfer=3.5,fragment_sleep_speed=60,fragment_sleep_angular_speed=1,fragment_sleep_load=250,fragment_sleep_frames=6",
        seen: |world| rp::scenarios::sleeping_fragment_count(world) > 0,
    },
];

/// How many random blows the set holds, drawn as `--random` draws them from this
/// seed, with every tool, and how long each goes on once the tool lets go, in
/// steps. `--random` waits up to three times as long for the body to settle;
/// builds that part do so while it is struck.
const BLOWS: usize = 300;
const BLOWS_SEED: u64 = 1;
const BLOWS_REST: i32 = 20;

/// How many random fights it holds, seeds 1 on, and how long each goes on, in
/// steps: 6 s, in which both fighters step and punch and most punches land. More
/// than four at once fill this PC's memory bus, so they take a third of the time
/// of the whole set.
const FIGHTS: u64 = 12;
const FIGHT_STEPS: usize = 360;

/// What a play of the set is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum What {
    /// A swing or a gesture on the lone boxer, as the sandbox plays him.
    Blow(Play),
    /// The first `steps` steps of random fight `seed` (`rp::RandomMoves`), as the
    /// game plays its two fighters.
    Fight { seed: u64, steps: usize },
}

impl What {
    /// [`Listed::play`], with the settings `own` laid on the finished bodies.
    fn play(
        &self,
        own: &[(String, String)],
        mut look: impl FnMut(&rp::World) -> ControlFlow<()>,
    ) -> rp::World {
        type Hand = Box<dyn FnMut(usize) -> rp::InputState>;
        let (mut world, steps, mut hand): (rp::World, usize, Hand) = match *self {
            What::Blow(play) => {
                let scenario = Scenario::custom(play);
                let world = rp::create_lone_boxer(scenario.materials());
                let (dt, body) = (world.materials().fixed_dt, rp::world_frame());
                let hand = move |step| scenario.input(step as i32, dt, body);
                (world, scenario.frames() as usize, Box::new(hand))
            }
            What::Fight { seed, steps } => {
                let world = rp::create_side_fighters(rp::Materials {
                    reuse_soft_work: true,
                    ..rp::scenarios::set_materials()
                });
                let mut moves = rp::RandomMoves::new(seed);
                let hand = move |_| {
                    let mut input = rp::InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        input.moves[body] = made.map(|made| (body, made));
                    }
                    input
                };
                (world, steps, Box::new(hand))
            }
        };
        for (name, value) in own {
            world
                .set_setting(name, value)
                .expect("a setting it can have");
        }
        let dt = world.materials().fixed_dt;
        for step in 0..steps {
            if look(&world).is_break() {
                return world;
            }
            world.step(dt, &hand(step), SCENARIO_WIDTH);
        }
        let _ = look(&world);
        world
    }

    /// How many steps it takes.
    fn steps(&self) -> usize {
        match self {
            What::Blow(play) => play.frames() as usize,
            What::Fight { steps, .. } => *steps,
        }
    }

    /// Reads what its `Display` writes.
    pub(crate) fn parse(text: &str) -> Result<What, String> {
        let wrong = || format!("`{text}` is no play");
        let (kind, spec) = text.split_once(' ').ok_or_else(wrong)?;
        Ok(match kind {
            "strike" => What::Blow(blanks::read_swing(spec)?),
            "gesture" => What::Blow(Play::Gesture(Gesture::parse(spec)?)),
            "fight" => {
                let (seed, steps) = spec.split_once(" for ").ok_or_else(wrong)?;
                What::Fight {
                    seed: seed.parse().map_err(|_| wrong())?,
                    steps: (steps.trim_end_matches(" steps").parse()).map_err(|_| wrong())?,
                }
            }
            _ => return Err(wrong()),
        })
    }
}

impl std::fmt::Display for What {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            What::Blow(play @ Play::Swing(..)) => write!(f, "strike {play}"),
            What::Blow(play @ Play::Gesture(_)) => write!(f, "gesture {play}"),
            What::Fight { seed, steps } => write!(f, "fight {seed} for {steps} steps"),
        }
    }
}

/// A play of the set by its name: a scenario's own, a hard blow's, `blow 17`, or
/// `fight 3`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Listed {
    pub(crate) name: String,
    pub(crate) what: What,
    /// Settings of its own, as `--set` takes them; one the tools were given wins.
    set: String,
}

/// The kinds of play the set holds, as a report counts them.
const KINDS: [&str; 4] = ["scenarios", "hard blows", "random blows", "fights"];

impl Listed {
    pub(crate) fn new(name: impl Into<String>, what: What) -> Listed {
        Listed {
            name: name.into(),
            what,
            set: String::new(),
        }
    }

    /// Plays it: `look` sees the world as it is built and after each step, until it
    /// has seen enough. Returns the world as it was last seen.
    pub(crate) fn play(&self, look: impl FnMut(&rp::World) -> ControlFlow<()>) -> rp::World {
        let mut own = rp::parse_settings(&[self.set.clone()]).expect("settings it can have");
        let given = rp::scenarios::settings_given();
        own.retain(|(name, _)| given.iter().all(|(known, _)| known != name));
        self.what.play(&own, look)
    }

    /// Which of [`KINDS`] it is.
    fn kind(&self) -> usize {
        match self.what {
            What::Fight { .. } => 3,
            What::Blow(_) if self.name.starts_with("blow ") => 2,
            What::Blow(_) if HARD_BLOWS.iter().any(|blow| blow.name == self.name) => 1,
            What::Blow(_) => 0,
        }
    }

    /// The options that have the scenario tool play it again: by its name when
    /// this build has a scenario of that name which plays the same.
    fn again(&self) -> String {
        let play = match self.what {
            What::Fight { seed, .. } => format!("--side-fights 1 --seed {seed}"),
            What::Blow(play) => match rp::scenarios::scenario(&self.name) {
                Some(scenario) if scenario.play == play => format!("--only {}", self.name),
                _ => play_option(&play),
            },
        };
        match self.set.as_str() {
            "" => play,
            set => format!("{play} --set {set}"),
        }
    }
}

/// The plays [`HARD_BLOWS`] lists.
pub(crate) fn hard_blows() -> Vec<Listed> {
    HARD_BLOWS
        .iter()
        .map(|blow| Listed {
            set: blow.set.to_string(),
            ..Listed::new(blow.name, What::parse(blow.play).expect("a play"))
        })
        .collect()
}

/// The fixed set: every scenario, the hard blows, [`BLOWS`] random blows with every
/// tool, and [`FIGHTS`] random fights.
pub(crate) fn the_set() -> Vec<Listed> {
    let scenarios = scenarios()
        .into_iter()
        .map(|scenario| Listed::new(scenario.name, What::Blow(scenario.play)));
    let blows = random_plays(BLOWS, BLOWS_SEED, &wild::TOOLS)
        .into_iter()
        .enumerate()
        .map(|(index, play)| Listed::new(format!("blow {}", index + 1), What::Blow(rested(play))));
    let fights = (1..=FIGHTS).map(|seed| {
        let steps = FIGHT_STEPS;
        Listed::new(format!("fight {seed}"), What::Fight { seed, steps })
    });
    scenarios
        .chain(hard_blows())
        .chain(blows)
        .chain(fights)
        .collect()
}

/// `play` ending [`BLOWS_REST`] steps after the tool lets go.
fn rested(play: Play) -> Play {
    match play {
        Play::Swing(strike, None) => {
            let settle_frames = rp::scenarios::FOLLOW_THROUGH_FRAMES + BLOWS_REST;
            Play::Swing(
                Strike {
                    settle_frames,
                    ..strike
                },
                None,
            )
        }
        Play::Gesture(gesture) => {
            let mut steps = gesture.steps.to_vec();
            if let Some(rp::scenarios::GestureStep::Wait(rest)) = steps.last_mut() {
                *rest = BLOWS_REST;
            }
            Play::Gesture(Gesture {
                steps: Vec::leak(steps),
                ..gesture
            })
        }
        other => other,
    }
}

/// How a play went, to the last digit.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Print {
    /// How everything stood and moved at its end (`rp::inspect::motion_digest`).
    end: u64,
    /// The same as the play began and after each step, 16 bits each: enough to
    /// tell on which step two builds part.
    trail: Vec<u16>,
    /// What was counted and told of it, each by name: the injuries (`rp::Stats`)
    /// that are not nought, and in a fight what the game reads of it, the punches
    /// that landed, each on its step, and how each fighter is at the end.
    pub(crate) told: Vec<(String, String)>,
}

/// Every injury the engine counts (`rp::Stats`), by name, and what `world` counts.
pub(crate) fn counts(world: &rp::World) -> Vec<(String, String)> {
    format!("{:?}", world.stats())
        .trim_start_matches("Stats {")
        .trim_end_matches('}')
        .split(", ")
        .filter_map(|count| count.trim().split_once(": "))
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect()
}

/// What `world` tells at the end of a play in which `punches` landed.
fn told(world: &rp::World, punches: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut told = counts(world);
    told.retain(|(_, value)| value.parse() != Ok(0.0));
    told.extend(punches);
    for body in 0..2 {
        if let Some(stamina) = world.fighter_stamina(body) {
            let fighter = format!(
                "{:?} down {} out {} rocked {:?} blows {:?}",
                stamina.arms,
                world.fighter_fallen(body),
                world.knocked_out(body),
                world.rocked(body),
                world.head_blows(body)
            );
            told.push((format!("fighter {}", body + 1), fighter));
        }
    }
    told
}

/// How a play came out beside a print of it taken before.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Outcome {
    /// The same to the last digit.
    Same,
    /// Otherwise from this step on; 0, as the play begins.
    Parts(usize),
    /// Everything stands and moves alike on every step, and only this is counted
    /// or told otherwise.
    Told(String),
    /// The engine stopped on this step.
    Stopped(usize),
}

/// Plays `listed` and takes its fingerprint; with `known`, one taken before, only
/// up to the first step that comes out otherwise. Says how it came out beside
/// that one.
pub(crate) fn take(listed: &Listed, known: Option<&Print>) -> (Print, Outcome) {
    let mut print = Print::default();
    let mut punches = Vec::new();
    let mut parts = None;
    let look = |world: &rp::World| {
        let step = print.trail.len();
        let motion = rp::inspect::motion_digest(world);
        let short = (motion ^ (motion >> 16) ^ (motion >> 32) ^ (motion >> 48)) as u16;
        print.trail.push(short);
        for punch in world.landed_punches() {
            punches.push((format!("punch on step {step}"), format!("{punch:?}")));
        }
        if known.is_some_and(|known| known.trail.get(step) != Some(&short)) {
            parts = Some(step);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    };
    // A body blown apart can stop the engine itself.
    match panic::catch_unwind(AssertUnwindSafe(|| listed.play(look))) {
        Ok(world) => {
            print.end = rp::inspect::motion_digest(&world);
            print.told = told(&world, punches);
        }
        Err(_) => print.told = vec![("the engine".to_string(), "stopped".to_string())],
    }
    let outcome = match (known, parts) {
        (_, Some(step)) => Outcome::Parts(step),
        (None, None) => Outcome::Same,
        (Some(known), None) if *known == print => Outcome::Same,
        (Some(known), None) if known.trail.len() != print.trail.len() => {
            Outcome::Stopped(print.trail.len())
        }
        (Some(known), None) => match told_otherwise(&known.told, &print.told) {
            Some(what) => Outcome::Told(what),
            // The last step alone parted them, in bits its 16 do not show.
            None => Outcome::Parts(print.trail.len() - 1),
        },
    };
    (print, outcome)
}

/// The first thing told otherwise in `now` than in `before`.
fn told_otherwise(before: &[(String, String)], now: &[(String, String)]) -> Option<String> {
    let value = |told: &[(String, String)], name: &str| {
        let found = told.iter().find(|(known, _)| known == name);
        found.map_or("none".to_string(), |(_, value)| value.clone())
    };
    before
        .iter()
        .chain(now)
        .map(|(name, _)| (name, value(before, name), value(now, name)))
        .find(|(_, was, is)| was != is)
        .map(|(name, was, is)| format!("{name}: {was} -> {is}"))
}

/// Calls `play` for each of `plays` on all cores, and gives what it returns in their
/// order: the hard blows first, which a change most often shows in, then the longest,
/// so that no core waits for one at the end.
pub(crate) fn play_all<R: Send>(
    plays: &[Listed],
    play: impl Fn(usize, &Listed) -> R + Sync,
) -> Vec<R> {
    let cost = |index: usize| match (plays[index].kind(), plays[index].what.steps()) {
        (1, _) => usize::MAX,
        // A step of a fight moves two bodies.
        (3, steps) => 2 * steps,
        (_, steps) => steps,
    };
    let mut order: Vec<usize> = (0..plays.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(cost(index)));
    let results = on_all_cores(&order, |&index| play(index, &plays[index]));
    let mut results: Vec<(usize, R)> = order.into_iter().zip(results).collect();
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Every setting by its name, with its value in play: the default, what is laid
/// down beside the fighters' AI, or what the tools were given.
pub(crate) fn settings_in_play() -> Vec<(String, String)> {
    let body = settled_body(rp::scenarios::set_materials());
    let value = |name: &str| body.materials().get(name).expect("a setting by its name");
    (rp::Materials::NAMES.iter())
        .map(|name| (name.to_string(), value(name)))
        .collect()
}

/// How the line of a list that holds [`settings_in_play`] begins.
const IN_PLAY: &str = "# in play: ";

/// The settings that have another value here than in the list `text`, those left out
/// that the tools were given or that one side does not have. A hard blow brings
/// settings of its own, so no play might show it.
fn other_values(text: &str) -> Vec<String> {
    let line = text.lines().find_map(|line| line.strip_prefix(IN_PLAY));
    let given = rp::scenarios::settings_given();
    let now = settings_in_play();
    line.unwrap_or_default()
        .split(' ')
        .filter_map(|item| item.split_once('='))
        .filter(|(name, _)| given.iter().all(|(known, _)| known != name))
        .filter_map(|(name, was)| {
            let (_, is) = now.iter().find(|(known, _)| known == name)?;
            (is != was).then(|| format!("{name} {was} -> {is}"))
        })
        .collect()
}

/// A list of plays with their fingerprints, as it is written: what they were
/// played with, then a play to a line.
fn list_text(prints: &[(Listed, Print)]) -> String {
    let in_play: Vec<String> = (settings_in_play().iter())
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    let mut text = format!(
        "# settings: {}\n# trying: {}\n{IN_PLAY}{}\n# name\tplay\tset\tend\ttrail\ttold\n",
        rp::scenarios::settings_used().join(" "),
        env::var("RP_TRY").unwrap_or_default(),
        in_play.join(" "),
    );
    for (listed, print) in prints {
        let trail: String = (print.trail.iter())
            .map(|step| format!("{step:04x}"))
            .collect();
        let told: Vec<String> = (print.told.iter())
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        text.push_str(&format!(
            "{}\t{}\t{}\t{:016x}\t{trail}\t{}\n",
            listed.name,
            listed.what,
            listed.set,
            print.end,
            told.join(";")
        ));
    }
    text
}

/// Reads what [`list_text`] writes.
fn read_list(text: &str) -> Result<Vec<(Listed, Print)>, String> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let wrong = || {
                format!(
                    "`{}` is no fingerprint",
                    line.chars().take(60).collect::<String>()
                )
            };
            let fields: Vec<&str> = line.split('\t').collect();
            let [name, what, set, end, trail, told] = fields[..] else {
                return Err(wrong());
            };
            let trail = trail.as_bytes().chunks(4).map(|step| {
                let step = std::str::from_utf8(step).ok()?;
                u16::from_str_radix(step, 16).ok()
            });
            let told = (told.split(';').filter(|item| !item.is_empty())).map(|item| {
                let (name, value) = item.split_once('=')?;
                Some((name.to_string(), value.to_string()))
            });
            Ok((
                Listed {
                    set: set.to_string(),
                    ..Listed::new(name, What::parse(what)?)
                },
                Print {
                    end: u64::from_str_radix(end, 16).map_err(|_| wrong())?,
                    trail: trail.collect::<Option<_>>().ok_or_else(wrong)?,
                    told: told.collect::<Option<_>>().ok_or_else(wrong)?,
                },
            ))
        })
        .collect()
}

/// How many of `plays` there are of each kind, in words, or with `among` how many
/// of those.
fn counted(plays: &[&Listed], among: Option<&[&Listed]>) -> String {
    let of = |plays: &[&Listed], kind| plays.iter().filter(|play| play.kind() == kind).count();
    let parts: Vec<String> = (KINDS.iter().enumerate())
        .filter(|&(kind, _)| of(among.unwrap_or(plays), kind) > 0)
        .map(|(kind, name)| match among {
            Some(among) => format!("{} of {} {name}", of(plays, kind), of(among, kind)),
            None => format!("{} {name}", of(plays, kind)),
        })
        .collect();
    parts.join(", ")
}

/// Plays the fixed set and writes its fingerprints to [`PRINTS_FILE`] in
/// `output_dir` (`--fingerprints`).
pub(crate) fn fingerprints(output_dir: &Path) {
    let started = Instant::now();
    let set = the_set();
    let prints = play_all(&set, |_, listed| take(listed, None).0);
    let prints: Vec<(Listed, Print)> = set.into_iter().zip(prints).collect();
    let path = output_dir.join(PRINTS_FILE);
    fs::write(&path, list_text(&prints)).expect("write fingerprints");
    let plays: Vec<&Listed> = prints.iter().map(|(listed, _)| listed).collect();
    println!(
        "the fingerprints of {} plays ({}), in {:.0} s, wrote {}",
        plays.len(),
        counted(&plays, None),
        started.elapsed().as_secs_f64(),
        path.display()
    );
}

/// How many of the plays that come out otherwise a report names.
const NAMED: usize = 10;

/// Plays every play of `list`, or those `only` names, as another build played it
/// (`--fingerprints --against LIST`), and says which come out otherwise. Returns
/// whether all come out the same.
pub(crate) fn against(list: &Path, only: &[String], output_dir: &Path) -> Result<bool, String> {
    let started = Instant::now();
    let text = fs::read_to_string(list).map_err(|error| format!("{}: {error}", list.display()))?;
    let mut known = read_list(&text).map_err(|error| format!("{}: {error}", list.display()))?;
    for name in only {
        if !known.iter().any(|(listed, _)| listed.name == *name) {
            return Err(format!("{} holds no play `{name}`", list.display()));
        }
    }
    known.retain(|(listed, _)| only.is_empty() || only.contains(&listed.name));
    // A setting renamed or taken out leaves the plays that are played with it.
    let mut lost = Vec::new();
    known.retain(
        |(listed, _)| match rp::parse_settings(&[listed.set.clone()]) {
            Ok(_) => true,
            Err(message) => {
                lost.push(format!("{} ({message})", listed.name));
                false
            }
        },
    );
    let (set, known): (Vec<Listed>, Vec<Print>) = known.into_iter().unzip();
    let told = AtomicBool::new(false);
    let outcomes = play_all(&set, |index, listed| {
        let (_, outcome) = take(listed, Some(&known[index]));
        // The first is worth knowing at once, long before the last is played.
        if outcome != Outcome::Same && !told.swap(true, Ordering::Relaxed) {
            println!(
                "after {:.0} s: {} comes out otherwise",
                started.elapsed().as_secs_f64(),
                listed.name
            );
        }
        outcome
    });
    let seconds = started.elapsed().as_secs_f64();

    let all: Vec<&Listed> = set.iter().collect();
    let mut others: Vec<(&Listed, &Outcome)> = (all.iter().copied())
        .zip(&outcomes)
        .filter(|(_, outcome)| **outcome != Outcome::Same)
        .collect();
    // Those that part soonest first: the least has to be looked through.
    others.sort_by_key(|(listed, outcome)| match outcome {
        Outcome::Parts(step) | Outcome::Stopped(step) => (*step, listed.what.steps()),
        _ => (usize::MAX, listed.what.steps()),
    });
    let line = |listed: &Listed, outcome: &Outcome| {
        let steps = listed.what.steps();
        let how = match outcome {
            Outcome::Same => "the same".to_string(),
            Outcome::Parts(0) => "otherwise from the start, as the body is built".to_string(),
            Outcome::Parts(step) => format!("otherwise from step {step} of {steps}"),
            Outcome::Told(what) => format!("moves the same, but told otherwise: {what}"),
            Outcome::Stopped(step) => format!("the engine stops on step {step} of {steps}"),
        };
        format!(
            "  {}: {how}\n    strike_scenarios {}\n",
            listed.name,
            listed.again()
        )
    };
    let values = other_values(&text);
    let mut report = if others.is_empty() {
        let same = format!(
            "all {} plays come out the same to the last digit ({}), in {seconds:.0} s",
            all.len(),
            counted(&all, None)
        );
        if values.is_empty() {
            format!("THE SAME: {same}.\n")
        } else {
            format!("NOT THE SAME, though no play shows it: {same}.\n")
        }
    } else {
        let otherwise: Vec<&Listed> = others.iter().map(|(listed, _)| *listed).collect();
        let only_told = (others.iter())
            .filter(|(_, outcome)| matches!(outcome, Outcome::Told(_)))
            .count();
        let mut text = format!(
            "NOT THE SAME: {} of {} plays come out otherwise ({}), in {seconds:.0} s.\n",
            others.len(),
            all.len(),
            counted(&otherwise, Some(&all))
        );
        if only_told > 0 {
            text.push_str(&format!(
                "{only_told} of them move the same on every step and are only counted or told otherwise.\n"
            ));
        }
        if (others.iter()).all(|(_, outcome)| **outcome == Outcome::Parts(0)) {
            text.push_str(
                "All of these from the start: the body is built or settles otherwise, and what else plays otherwise they cannot tell.\n",
            );
        }
        text
    };
    if !values.is_empty() {
        report.push_str(&format!(
            "Settings with other values: {}.\n",
            values.join(", ")
        ));
    }
    if !lost.is_empty() {
        report.push_str(&format!(
            "Not played, for a setting this build does not have: {}.\n",
            lost.join("; ")
        ));
    }
    // What the list holds is all that was played: a scenario added since, or
    // changed, has nothing to be set beside.
    let mut whole = only.is_empty() && lost.is_empty();
    if whole {
        let own = the_set();
        let unknown: Vec<&str> = (own.iter())
            .filter(|listed| !set.contains(listed))
            .map(|listed| listed.name.as_str())
            .collect();
        if !unknown.is_empty() {
            report.push_str(&format!(
                "{} plays of this build are not in the list, or are others there, so nothing is said of them: {}{}\n",
                unknown.len(),
                unknown[..unknown.len().min(NAMED)].join(", "),
                if unknown.len() > NAMED { ", ..." } else { "" }
            ));
        }
        whole = unknown.is_empty() && own.len() == set.len();
    }
    let mut console = report.clone();
    if !others.is_empty() {
        let heading = "Those that part soonest first, each with what plays it again:\n";
        report.push_str(heading);
        console.push_str(heading);
        for (index, (listed, outcome)) in others.iter().enumerate() {
            let line = line(listed, outcome);
            if index < NAMED {
                console.push_str(&line);
            }
            report.push_str(&line);
        }
        if others.len() > NAMED {
            console.push_str(&format!("  and {} more\n", others.len() - NAMED));
        }
    }
    let path = output_dir.join("same_play_report.txt");
    fs::write(&path, &report).expect("write the report");
    print!("{console}");
    println!("wrote {}", path.display());
    // This build's own list is then the very same, and later builds can be set
    // beside it.
    let same = others.is_empty() && values.is_empty();
    if same && whole {
        fs::write(output_dir.join(PRINTS_FILE), &text).expect("write fingerprints");
    }
    Ok(same)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another build plays the set from its written list, so what is written must
    /// be the very play, every digit of it.
    #[test]
    fn every_play_of_the_set_reads_back_as_written() {
        let set = the_set();
        let of = |kind| set.iter().filter(|listed| listed.kind() == kind).count();
        assert_eq!((of(0), of(1)), (scenarios().len(), HARD_BLOWS.len()));
        assert_eq!((of(2), of(3)), (BLOWS, FIGHTS as usize));
        let mut tools: Vec<&str> = Vec::new();
        for listed in &set {
            assert_eq!(What::parse(&listed.what.to_string()), Ok(listed.what));
            if let What::Blow(play) = listed.what {
                tools.push(tool_name(play.tool()));
            }
        }
        tools.sort();
        tools.dedup();
        assert_eq!(tools.len(), wild::TOOLS.len(), "{tools:?}");
        let mut names: Vec<&str> = set.iter().map(|listed| listed.name.as_str()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), set.len());
        // `--only` takes them with commas between.
        assert!(names.iter().all(|name| !name.contains(',')));
        assert!(What::parse("hammer:0,0:1,1").is_err());
    }

    /// A short blow played again is the same to the last digit, from its written
    /// print too. A millionth more of gravity parts it as he is built, or from the
    /// first step where only the play itself sets it, unless the tools are given the
    /// old again; and a count that is kept otherwise is told apart from a play that is.
    #[test]
    fn a_play_is_the_same_until_something_in_it_is_not() {
        let what = "strike knife:0.500,0.278:-0.011,0.288:power=3:frames=8:windup=2:settle=10";
        let listed = Listed::new("blow 1", What::parse(what).unwrap());
        let (print, _) = take(&listed, None);
        assert_eq!(print.trail.len(), listed.what.steps() + 1);
        assert!(print.told.iter().any(|(name, _)| name == "cut_openings"));
        let text = list_text(&[(listed.clone(), print.clone())]);
        let read = read_list(&text).unwrap();
        assert_eq!(read, [(listed.clone(), print.clone())]);
        assert_eq!(take(&listed, Some(&read[0].1)).1, Outcome::Same);

        let gravity = rp::Materials::default().gravity;
        let heavier = Listed {
            set: format!("gravity={}", gravity * (1.0 + 1.0e-6)),
            ..listed.clone()
        };
        let read = read_list(&list_text(&[(heavier.clone(), print.clone())])).unwrap();
        assert_eq!(read[0].0, heavier);
        assert_eq!(take(&heavier, Some(&print)).1, Outcome::Parts(1));
        for (gravity, outcome) in [
            (gravity, Outcome::Same),
            (gravity * (1.0 + 1.0e-6), Outcome::Parts(0)),
        ] {
            let given = vec![("gravity".to_string(), gravity.to_string())];
            let taken = rp::scenarios::with_settings(given, || take(&heavier, Some(&print)));
            assert_eq!(taken.1, outcome);
        }
        // A blow of another kind goes otherwise only once the tool is there.
        let blunt = What::parse(&what.replace("knife", "bat")).unwrap();
        let (_, outcome) = take(&Listed::new("blow 1", blunt), Some(&print));
        assert!(matches!(outcome, Outcome::Parts(1..=5)), "{outcome:?}");

        let mut renamed = print.clone();
        for (name, _) in &mut renamed.told {
            if name == "cut_openings" {
                *name = "cuts".to_string();
            }
        }
        let (_, outcome) = take(&listed, Some(&renamed));
        assert!(
            matches!(&outcome, Outcome::Told(what) if what.starts_with("cuts: ")),
            "{outcome:?}"
        );
    }

    /// A hard blow's own settings are laid on the finished body, and a report says to
    /// play it again with `--set`, which gives them before he is built: the same play.
    #[test]
    fn a_hard_blow_plays_the_same_with_its_settings_given_from_the_start() {
        let blows: Vec<Listed> = hard_blows()
            .into_iter()
            .filter(|listed| !listed.set.is_empty())
            .collect();
        let outcomes = play_all(&blows, |_, listed| {
            let (print, _) = take(listed, None);
            let given = rp::parse_settings(&[listed.set.clone()]).unwrap();
            let from_the_start = Listed::new(listed.name.as_str(), listed.what);
            rp::scenarios::with_settings(given, || take(&from_the_start, Some(&print)).1)
        });
        assert!(!outcomes.is_empty());
        for (listed, outcome) in blows.iter().zip(outcomes) {
            assert_eq!(outcome, Outcome::Same, "{}", listed.name);
        }
    }

    /// The report counts what came out otherwise by kind, names the soonest first,
    /// and leaves this build's own list only when every play is the same.
    #[test]
    fn the_report_names_what_parts_soonest_first() {
        let folder = env::temp_dir().join(format!("rp-prints-{}", process::id()));
        fs::create_dir_all(&folder).unwrap();
        let blow = |name: &str, tool: &str| {
            let what = format!(
                "strike {tool}:0.500,0.278:-0.011,0.288:power=2:frames=8:windup=2:settle=4"
            );
            let listed = Listed::new(name, What::parse(&what).unwrap());
            let print = take(&listed, None).0;
            (listed, print)
        };
        let (first, mut second) = (blow("blow 1", "knife"), blow("blow 2", "bat"));
        let list = folder.join("list.txt");
        fs::write(&list, list_text(&[first.clone(), second.clone()])).unwrap();
        let of = |only: &[&str]| {
            let only: Vec<String> = only.iter().map(|name| name.to_string()).collect();
            let same = against(&list, &only, &folder);
            let report = fs::read_to_string(folder.join("same_play_report.txt"));
            (same, report.unwrap_or_default())
        };
        let (same, report) = of(&["blow 1", "blow 2"]);
        assert_eq!(same, Ok(true));
        assert!(report.starts_with("THE SAME: all 2 plays"), "{report}");
        // A setting no play shows is told all the same, unless the tools were given it.
        let text = fs::read_to_string(&list).unwrap();
        let of_old = text.replace(" fragment_sleep_frames=36 ", " fragment_sleep_frames=35 ");
        assert_ne!(of_old, text);
        fs::write(&list, of_old).unwrap();
        let (same, report) = of(&["blow 1", "blow 2"]);
        assert_eq!(same, Ok(false));
        assert!(report.starts_with("NOT THE SAME, though"), "{report}");
        assert!(
            report.contains("other values: fragment_sleep_frames 35 -> 36."),
            "{report}"
        );
        let given = vec![("fragment_sleep_frames".to_string(), "36".to_string())];
        let (same, _) = rp::scenarios::with_settings(given, || of(&["blow 1", "blow 2"]));
        assert_eq!(same, Ok(true));
        second.1.trail[5] ^= 1;
        let third = (
            Listed {
                name: "blow 3".to_string(),
                ..first.0.clone()
            },
            first.1.clone(),
        );
        fs::write(&list, list_text(&[first, second, third])).unwrap();
        let (same, report) = of(&["blow 1", "blow 2", "blow 3"]);
        assert_eq!(same, Ok(false));
        assert!(report.starts_with("NOT THE SAME: 1 of 3 plays"), "{report}");
        assert!(
            report.contains("blow 2: otherwise from step 5 of 14"),
            "{report}"
        );
        assert!(
            report.contains("strike_scenarios --strike \"bat:0.500"),
            "{report}"
        );
        assert!(of(&["blow 9"]).0.is_err());
        // A play with a setting that is gone is named, and the rest is judged.
        let text = fs::read_to_string(&list).unwrap();
        let (line, _) = text.split_once("\nblow 2").unwrap();
        let line = line.lines().last().unwrap();
        let gone = line.replacen("blow 1", "blow 4", 1);
        let gone = gone.replacen("\t\t", "\tno_such_setting=1\t", 1);
        fs::write(&list, format!("{line}\n{gone}\n")).unwrap();
        let (same, report) = of(&["blow 1", "blow 4"]);
        assert_eq!(same, Ok(true));
        assert!(
            report.contains("setting this build does not have: blow 4 ("),
            "{report}"
        );
        assert!(!folder.join(PRINTS_FILE).exists());
        fs::remove_dir_all(&folder).unwrap();
    }
}
