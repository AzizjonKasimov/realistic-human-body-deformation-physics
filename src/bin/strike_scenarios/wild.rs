//! Wild plays (`--wild N`): five seconds of a tool in a careless hand, as
//! people play the sandbox, with the two punch keys pressed all the while. The
//! scenarios swing once and the random blows once or twice, on a body that
//! stands in its guard; these hurt an arm again and again while it punches,
//! which is where a loose flap was thrown off the screen and a forearm's bone
//! came out of its flesh (2026-12-23). Each play is played twice, with the
//! keys pressed and without, so what the punches add shows by itself.

use std::panic::{self, AssertUnwindSafe};

use super::*;
use random::{Dice, Targets};
use rp::inspect::{bone_name, joint_name, subject_name, subject_spec, Watchdog, Watchdogs};
use rp::scenarios::GestureStep;

/// How long the hand plays, in steps: five seconds.
const PLAYED: i32 = 300;
/// The waits between one press of the punch keys and the next, in steps:
/// from a fast tap, 30 a second, to a pause of 0.4 s.
pub(crate) const WAITS: [i32; 10] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 24];
/// Every tool a hand can hold.
pub(crate) const TOOLS: [rp::ToolMode; 4] = [
    rp::ToolMode::Sharp,
    rp::ToolMode::Heavy,
    rp::ToolMode::Blunt,
    rp::ToolMode::Fist,
];

/// How the hand uses its tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Manner {
    /// Pressed on the body and dragged about all the while.
    Dragged,
    /// A blow now and then, about three in five seconds, the hand clear of the
    /// body between them.
    Blows,
}

impl Manner {
    pub(crate) const ALL: [Manner; 2] = [Manner::Dragged, Manner::Blows];

    fn name(self) -> &'static str {
        match self {
            Manner::Dragged => "dragged",
            Manner::Blows => "blows",
        }
    }
}

/// A place in body coordinates as the plays are written, to three decimals.
fn near(at: f64) -> f64 {
    (at * 1000.0).round() / 1000.0
}

/// The place `reach` body heights from `through` along `angle`.
fn along(through: (f64, f64), angle: f64, reach: f64) -> (f64, f64) {
    (
        near(through.0 + reach * angle.cos()),
        near(through.1 + reach * angle.sin()),
    )
}

/// A wild play with `tool`, used in this `manner`, with the punch keys pressed
/// or, the same play otherwise, left alone.
pub(crate) fn wild_play(
    dice: &mut Dice,
    targets: &Targets,
    tool: rp::ToolMode,
    manner: Manner,
) -> [Play; 2] {
    let clear = (-0.6, 0.9);
    let mut steps = vec![
        GestureStep::Move {
            to: clear,
            frames: 0,
        },
        GestureStep::Wait(10),
    ];
    let mut frame = 10;
    while frame < PLAYED {
        let arms = dice.whole(1, 3);
        if arms != 2 {
            steps.push(GestureStep::Punch(rp::Limb::LeftArm));
        }
        if arms != 1 {
            steps.push(GestureStep::Punch(rp::Limb::RightArm));
        }
        let wait = dice.pick(&WAITS);
        let through = dice.pick(targets.skin());
        let angle = f64::from(dice.whole(0, 359)).to_radians();
        let outside = -f64::from(dice.whole(30, 45)) / 100.0;
        let past = f64::from(dice.whole(5, 25)) / 100.0;
        match manner {
            Manner::Dragged => {
                steps.push(GestureStep::Press(dice.whole(1, 5) != 1));
                // From outside the body, or through to a little past it.
                let reach = if dice.whole(1, 2) == 1 { outside } else { past };
                steps.push(GestureStep::Move {
                    to: along(through, angle, reach),
                    frames: wait,
                });
                frame += wait;
            }
            // About one press in eight begins a blow: the hand goes round to
            // its start, swings through, and lifts.
            Manner::Blows if dice.whole(1, 8) == 1 => {
                let swing = dice.whole(3, 16);
                steps.push(GestureStep::Move {
                    to: along(through, angle, outside),
                    frames: wait,
                });
                steps.push(GestureStep::Press(true));
                steps.push(GestureStep::Move {
                    to: along(through, angle, past),
                    frames: swing,
                });
                steps.push(GestureStep::Press(false));
                frame += wait + swing;
            }
            Manner::Blows => {
                steps.push(GestureStep::Wait(wait));
                frame += wait;
            }
        }
    }
    steps.push(GestureStep::Press(false));
    steps.push(GestureStep::Move {
        to: clear,
        frames: 20,
    });
    steps.push(GestureStep::Wait(100));
    let still: Vec<GestureStep> = steps
        .iter()
        .copied()
        .filter(|step| !matches!(step, GestureStep::Punch(_)))
        .collect();
    [steps, still].map(|steps| {
        Play::Gesture(Gesture {
            tool,
            power: rp::swing_power(tool),
            steps: Vec::leak(steps),
        })
    })
}

/// What a wild play did to the body, of what no hand and no punch can do.
#[derive(Clone, Debug, Default)]
pub(crate) struct WildResult {
    /// The farthest living flesh came from the middle of the picture, in
    /// pixels, and on which frame; infinite where a place is no number.
    pub(crate) farthest: (f64, i32),
    /// The fastest flesh moved over a step, in metres a second, the frame, and
    /// which flesh.
    pub(crate) fastest: (f64, i32, String),
    /// The first trip of each watchdog: the frame, how many frames it stayed,
    /// and the thing.
    pub(crate) flagged: Vec<(Watchdog, i32, i32, String)>,
    /// Every bone that came out, in each state it was out in.
    pub(crate) bones_out: Vec<BoneOut>,
}

/// A bone out of its flesh in a play: which one, what had become of it by then
/// ([`bone_state`]), on which frame it was first out so, and on how many frames
/// it showed through whole skin and its middle lay outside the skin.
type BoneOut = (String, String, i32, [i32; 2]);

/// What has become of bone `index` of `world`: whether it is broken, which of
/// its joints are torn, loose or out of place, how many of its ties to the
/// muscle are gone where that is a third or more, and whether its arm hangs or
/// is punching; "whole" where none of it is so.
fn bone_state(world: &rp::World, index: usize) -> String {
    let bone = &world.bones()[index];
    let mut state = Vec::new();
    if bone.fractured || bone.splinter {
        state.push("broken".to_string());
    }
    for (number, joint) in world.bone_joints().iter().enumerate() {
        if joint.a != index && joint.b != index || joint.fracture_link {
            continue;
        }
        let how = if joint.broken {
            "torn"
        } else if joint.post_fracture_limited {
            "loose"
        } else if joint.subluxated {
            "out of place"
        } else {
            continue;
        };
        let name = joint_name(world, number);
        let name = name.trim_start_matches("the ");
        let name = name
            .trim_start_matches("left ")
            .trim_start_matches("right ");
        state.push(format!("{name} {how}"));
    }
    let ties = || {
        let ties = world.bone_attachments().iter();
        ties.filter(|tie| tie.bone == index)
    };
    let (all, gone) = (ties().count(), ties().filter(|tie| tie.broken).count());
    if gone * 3 >= all && gone > 0 {
        state.push(format!(
            "{} of its muscle off",
            if gone == all {
                "all"
            } else {
                "a third or more"
            }
        ));
    }
    let body = usize::from(bone.body);
    if world.limp(body, bone.limb) {
        state.push("hanging".to_string());
    } else if world.punch(body, bone.limb).is_some() {
        state.push("punching".to_string());
    }
    if state.is_empty() {
        "whole".to_string()
    } else {
        state.join(", ")
    }
}

/// How far from the middle of the picture living flesh counts as thrown out of
/// it, in pixels: twice the picture's width and more.
pub(crate) const THROWN_PX: f64 = 1500.0;

/// A [`WildResult`] as the parts of a set shared out are written.
type WildWords = (
    (f64, i32),
    (f64, i32, String),
    Vec<(Watchdog, i32, i32, String)>,
    Vec<BoneOut>,
);

impl WildResult {
    fn as_words(&self) -> WildWords {
        (
            self.farthest,
            self.fastest.clone(),
            self.flagged.clone(),
            self.bones_out.clone(),
        )
    }

    fn from_words((farthest, fastest, flagged, bones_out): WildWords) -> WildResult {
        WildResult {
            farthest,
            fastest,
            flagged,
            bones_out,
        }
    }

    pub(crate) fn tripped(&self, watchdog: Watchdog) -> bool {
        self.flagged.iter().any(|(flag, ..)| *flag == watchdog)
    }

    pub(crate) fn thrown(&self) -> bool {
        self.farthest.0 > THROWN_PX || self.tripped(Watchdog::NotFinite)
    }
}

/// How far the living flesh of `world` lies from the middle of the picture at
/// the most, in pixels.
fn farthest_flesh(world: &rp::World) -> f64 {
    let points = world.points();
    world
        .triangles()
        .iter()
        .filter(|triangle| world.triangle_alive(triangle))
        .flat_map(|triangle| [triangle.a, triangle.b, triangle.c])
        .map(|corner| {
            let at = points[corner].position;
            let off = (at.x - SCENARIO_WIDTH * 0.5)
                .abs()
                .max((at.y - SCENARIO_HEIGHT * 0.5).abs());
            if off.is_finite() {
                off
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

/// Plays `play` and says what it did.
pub(crate) fn play_wild(play: Play) -> WildResult {
    let materials = Scenario::custom(play).materials();
    play_wild_on(
        settled_body(SCENARIO_WIDTH, SCENARIO_HEIGHT, materials),
        play,
    )
}

/// Plays `play` on the body of `world` and says what it did. A play whose
/// flesh is four times as far off as it counts as thrown is over: nothing
/// brings it back, and each step takes longer the farther it goes.
fn play_wild_on(mut world: rp::World, play: Play) -> WildResult {
    let scenario = Scenario::custom(play);
    let dt = world.materials().fixed_dt;
    let body = rp::body_frame(SCENARIO_WIDTH, SCENARIO_HEIGHT);
    let metres = world.mm_per_px() * 0.001 / dt;
    let mut watchdogs = Watchdogs::new(&world);
    let mut last: Vec<rp::Vec2> = world.points().iter().map(|point| point.position).collect();
    let mut result = WildResult::default();
    let mut fastest = (0.0, 0, 0);
    for frame in 0..scenario.frames() {
        let input = scenario.input(frame, dt, body);
        // A body blown apart can stop the engine itself, once some number is
        // none: the play ends there, told as flesh infinitely far off, and
        // the rest of the set plays on.
        let step = || world.step(dt, &input, SCENARIO_WIDTH);
        if panic::catch_unwind(AssertUnwindSafe(step)).is_err() {
            result.farthest = (f64::INFINITY, frame);
            fastest.0 = f64::INFINITY;
            fastest.1 = frame;
            break;
        }
        watchdogs.check(frame, &world);
        for trip in watchdogs.trips() {
            let rp::Subject::Bone(bone) = trip.subject else {
                continue;
            };
            if trip.last_frame != frame || !comes_out(trip.watchdog) {
                continue;
            }
            let name = bone_name(&world, bone)
                .trim_start_matches("the ")
                .to_string();
            let state = bone_state(&world, bone);
            let known = result
                .bones_out
                .iter()
                .position(|(known, was, ..)| *known == name && *was == state);
            let at = known.unwrap_or_else(|| {
                result.bones_out.push((name, state, frame, [0, 0]));
                result.bones_out.len() - 1
            });
            let outside = usize::from(trip.watchdog != Watchdog::BoneShows);
            result.bones_out[at].3[outside] += 1;
        }
        let far = farthest_flesh(&world);
        if far > result.farthest.0 {
            result.farthest = (far, frame);
        }
        for (index, (point, last)) in world.points().iter().zip(&last).enumerate() {
            let moved = (point.position.x - last.x).hypot(point.position.y - last.y) * metres;
            if moved > fastest.0 && !point.is_ghost() {
                fastest = (moved, frame, index);
            }
        }
        if far > 4.0 * THROWN_PX {
            break;
        }
        last.clear();
        last.extend(world.points().iter().map(|point| point.position));
    }
    let subject = rp::Subject::Point(fastest.2);
    result.fastest = (
        fastest.0,
        fastest.1,
        format!(
            "{} ({})",
            subject_spec(subject),
            subject_name(&world, subject)
        ),
    );
    for trip in watchdogs.trips() {
        if !result.tripped(trip.watchdog) {
            result.flagged.push((
                trip.watchdog,
                trip.first_frame,
                trip.frames,
                format!(
                    "{} ({})",
                    subject_spec(trip.subject),
                    subject_name(&world, trip.subject)
                ),
            ));
        }
    }
    result
}

/// Whether `watchdog` is one that a bone out of its flesh trips.
fn comes_out(watchdog: Watchdog) -> bool {
    matches!(
        watchdog,
        Watchdog::BoneShows | Watchdog::WholeBoneOut | Watchdog::ClosedPieceOut
    )
}

/// What the report counts in a play.
type Fault = (&'static str, fn(&WildResult) -> bool);

/// What the report counts, in its columns' order.
const FAULTS: [Fault; 6] = [
    ("thrown", WildResult::thrown),
    ("flung", |result| result.tripped(Watchdog::Flung)),
    ("bone out", |result| result.tripped(Watchdog::WholeBoneOut)),
    ("bone shows", |result| result.tripped(Watchdog::BoneShows)),
    ("joint apart", |result| result.tripped(Watchdog::JointApart)),
    ("piece left", |result| {
        result.tripped(Watchdog::BoneLeftBody)
    }),
];

/// Plays `count` wild plays from `seed` with each of `tools` in each manner,
/// each with the punch keys pressed and without, on all cores, and reports in
/// how many the body did what no body can: living flesh thrown out of the
/// picture ([`THROWN_PX`]), flesh flung faster than twice the tool, a whole
/// bone outside the skin, bone showing through whole skin, a whole joint
/// pulled apart, and a piece of broken bone away from all flesh
/// (`wild_plays.csv`, `wild_plays_report.txt`).
///
/// Or, as `share` says, plays a part of them, or reports parts played before;
/// or, with `list`, only writes each play's number and script.
pub(crate) fn wild_plays(
    count: usize,
    seed: u64,
    tools: &[rp::ToolMode],
    output_dir: &Path,
    share: &Share,
    list: bool,
) {
    let started = Instant::now();
    let targets = Targets::new();
    let mut plays: Vec<(rp::ToolMode, Manner, usize, bool, Play)> = Vec::new();
    for &tool in tools {
        for manner in Manner::ALL {
            // The same presses and places for every tool, so that they can be
            // set beside each other.
            for index in 0..count {
                let mut dice = Dice((seed + index as u64) * 7919);
                let [punching, still] = wild_play(&mut dice, &targets, tool, manner);
                plays.push((tool, manner, index, true, punching));
                plays.push((tool, manner, index, false, still));
            }
        }
    }
    if list {
        for (number, (.., play)) in plays.iter().enumerate() {
            println!("{}|{play}", number + 1);
        }
        return;
    }
    let names: Vec<&str> = tools.iter().map(|&tool| tool_name(tool)).collect();
    let set = format!(
        "{count} wild plays from seed {seed} with {}",
        names.join(", ")
    );
    let Some(results) = share.results(&set, &plays, output_dir, |&(.., play)| {
        play_wild(play).as_words()
    }) else {
        return;
    };
    let results: Vec<WildResult> = results.into_iter().map(WildResult::from_words).collect();

    let csv_path = output_dir.join("wild_plays.csv");
    let mut csv = BufWriter::new(File::create(&csv_path).expect("create wild CSV"));
    writeln!(
        csv,
        "# settings: {}\n# trying: {}\n# seed: {seed}\ntool,manner,index,punching,farthest_px,farthest_frame,fastest_m_s,fastest_frame,fastest_what,watchdogs,bones_out,play",
        rp::scenarios::settings_used().join(" "),
        env::var("RP_TRY").unwrap_or_default(),
    )
    .expect("write wild CSV");
    for ((tool, manner, index, punching, play), result) in plays.iter().zip(&results) {
        let flags: Vec<String> = result
            .flagged
            .iter()
            .map(|(watchdog, frame, frames, _)| format!("{}@{frame}x{frames}", watchdog.slug()))
            .collect();
        let bones: Vec<String> = result
            .bones_out
            .iter()
            .map(|(bone, state, first, [shows, outside])| {
                format!("{bone}@{first}x{shows}/{outside} ({state})")
            })
            .collect();
        writeln!(
            csv,
            "{},{},{index},{},{:.0},{},{:.1},{},\"{}\",{},\"{}\",\"{play}\"",
            tool_name(*tool),
            manner.name(),
            u8::from(*punching),
            result.farthest.0,
            result.farthest.1,
            result.fastest.0,
            result.fastest.1,
            result.fastest.2,
            flags.join(";"),
            bones.join("; "),
        )
        .expect("write wild CSV");
    }

    let mut report = format!(
        "Wild plays: {count} from seed {seed} with each tool in each manner, each with the punch keys pressed and without, in {:.0} s\n\n  {:<22} {:<8}",
        started.elapsed().as_secs_f64(),
        "of the plays, how many",
        ""
    );
    for (name, _) in FAULTS {
        report.push_str(&format!(" {name:>11}"));
    }
    report.push('\n');
    let mut row = |name: String, keys: bool, mine: &dyn Fn(rp::ToolMode, Manner) -> bool| {
        let here: Vec<&WildResult> = plays
            .iter()
            .zip(&results)
            .filter(|((tool, manner, _, punching, _), _)| *punching == keys && mine(*tool, *manner))
            .map(|(_, result)| result)
            .collect();
        report.push_str(&format!(
            "  {name:<22} {:<8}",
            if keys { "punching" } else { "still" }
        ));
        for (_, fault) in FAULTS {
            let hurt = here.iter().filter(|result| fault(result)).count();
            report.push_str(&format!(" {:>11}", format!("{hurt}/{}", here.len())));
        }
        report.push('\n');
    };
    for &tool in tools {
        for manner in Manner::ALL {
            for keys in [true, false] {
                row(
                    format!("{} {}", tool_name(tool), manner.name()),
                    keys,
                    &|t, m| t == tool && m == manner,
                );
            }
        }
    }
    for keys in [true, false] {
        row("all".to_string(), keys, &|_, _| true);
    }
    // Which bones showed through whole skin, and what had become of them as they
    // did: the same bone in the same state counted together.
    for keys in [true, false] {
        let mut states: Vec<(String, usize, i32)> = Vec::new();
        for ((.., punching, _), result) in plays.iter().zip(&results) {
            for (bone, state, _, [shows, _]) in &result.bones_out {
                if *punching != keys || *shows == 0 {
                    continue;
                }
                let bone = bone.replace("left ", "").replace("right ", "");
                let bone = bone.split(" (").next().unwrap_or_default().to_string();
                let what = format!("{bone}: {state}");
                match states.iter_mut().find(|(known, ..)| *known == what) {
                    Some(known) => {
                        known.1 += 1;
                        known.2 += shows;
                    }
                    None => states.push((what, 1, *shows)),
                }
            }
        }
        states.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
        report.push_str(&format!(
            "\n  bones through whole skin, {} (plays, frames in all):\n",
            if keys { "punching" } else { "still" }
        ));
        for (what, count, frames) in states {
            report.push_str(&format!("  {count:>5} {frames:>6}  {what}\n"));
        }
    }
    report.push('\n');
    for (name, fault) in FAULTS {
        for ((_, _, _, punching, play), result) in plays
            .iter()
            .zip(&results)
            .filter(|(_, result)| fault(result))
            .take(3)
        {
            let what = result
                .flagged
                .iter()
                .find(|(watchdog, ..)| {
                    watchdog.describe().contains(name) || name == watchdog.slug()
                })
                .map_or(String::new(), |(_, frame, _, what)| {
                    format!(" from frame {frame}, {what};")
                });
            report.push_str(&format!(
                "  {name}{}:{what} flesh {:.0} px off at the most (frame {}), {:.0} m/s at the fastest (frame {}, {})\n    --gesture \"{play}\"\n",
                if *punching { "" } else { " (no punches)" },
                result.farthest.0,
                result.farthest.1,
                result.fastest.0,
                result.fastest.1,
                result.fastest.2,
            ));
        }
    }
    let report_path = output_dir.join("wild_plays_report.txt");
    fs::write(&report_path, &report).expect("write wild report");
    print!("{report}");
    println!("wrote {}", csv_path.display());
    println!("wrote {}", report_path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fastest a play may move flesh, in metres a second: three times the
    /// fastest a hand moves the knife, the fastest of the tools. A blow throws
    /// what it hits at twice its own speed at most; the simulation threw it at
    /// up to 2,400 m/s.
    const FASTEST_M_S: f64 = 45.0;

    /// However a body is cut and beaten while it punches, no flesh runs away:
    /// a cut arm once burst, its flaps and scraps swung on by the bones they
    /// had come off, and the whole body went with them.
    #[test]
    fn wild_plays_throw_no_flesh_faster_than_a_tool_could() {
        let figure = |play: Play| play_wild(play);
        flesh_stays(&Targets::new(), &TOOLS[..2], figure);
    }

    /// Nor does the lone boxer's. Before his flesh held together as a real
    /// body's does (`sleeves.rs`, `World::has_strayed`), it ran away in half
    /// of the hammer's plays, and in some to where no memory could hold it.
    #[test]
    fn wild_plays_throw_none_of_the_boxers_flesh() {
        let body = |materials| rp::create_lone_boxer(materials);
        let boxer = |play: Play| play_wild_on(body(Scenario::custom(play).materials()), play);
        flesh_stays(&Targets::of(body(rp::Materials::default())), &TOOLS, boxer);
    }

    /// Plays six wild plays with each of `tools` in each manner, aimed at
    /// `targets`, each as `played` plays it.
    fn flesh_stays(
        targets: &Targets,
        tools: &[rp::ToolMode],
        played: impl Fn(Play) -> WildResult + Sync,
    ) {
        let mut plays: Vec<Play> = Vec::new();
        for &tool in tools {
            for manner in Manner::ALL {
                for seed in 101..107 {
                    let mut dice = Dice(seed * 7919);
                    let [punching, _] = wild_play(&mut dice, targets, tool, manner);
                    plays.push(punching);
                }
            }
        }
        let ran_away: Vec<String> = on_all_cores(&plays, |&play| played(play))
            .iter()
            .zip(&plays)
            .filter(|(result, _)| {
                result.fastest.0 > FASTEST_M_S || result.tripped(Watchdog::NotFinite)
            })
            .map(|(result, play)| {
                let (speed, frame, what) = &result.fastest;
                format!("{what} at {speed:.0} m/s on frame {frame}\n    --gesture \"{play}\"")
            })
            .collect();
        assert!(
            ran_away.is_empty(),
            "flesh ran away in {} of {} plays:\n{}",
            ran_away.len(),
            plays.len(),
            ran_away.join("\n")
        );
    }
}
