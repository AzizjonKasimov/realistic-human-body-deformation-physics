//! Moved-body tests. The same blows on the body mirrored left to right,
//! on its mirror image as a second fighter is built (`World::mirrored`), or
//! on the body standing where either of two fighters stands, should hurt it
//! alike,
//! judged over the sweep's runs: a rule that differs is reading where
//! something is in the world, or is not the same on the body's two sides,
//! rather than what is happening to the body. And a body falling or
//! drifting free, nothing touching it, should come to no harm, its flesh
//! staying put on its bones: anything else is a rule judging motion against
//! the world instead of against the flesh around it, as broken pieces were
//! once damped against the world.
//!
//! Differences are judged as the sweep comparison judges them (`diff.rs`):
//! how often each count and real-life outcome happened by Fisher's exact
//! test, and the main numbers by the sign test on matching runs, each run
//! set beside its own mirror image or moved copy. With some 400 such tests
//! a few come out unlikely by chance alone, so the same sweep aimed a
//! millionth of a pixel off is judged too: how far runs part on chance
//! alone, which the others are read against.
//!
//! A body standing elsewhere is the scenarios' body moved there
//! (`World::move_across`), as a second fighter is; `--twin` says why two
//! runs part.

use super::*;
use diff::{fisher, sign_test};

/// A way to move the body and its blows that should change nothing but
/// where things happen.
#[derive(Clone, Copy, PartialEq)]
enum Moved {
    Same,
    /// Aimed a millionth of a pixel off: what chance alone does.
    Nudged,
    Mirrored,
    /// The mirror image of the play on the body's mirror image, as the
    /// second fighter is built: solved in the same order, it differs only
    /// as rounding does.
    MirrorImage,
    /// Moved to where fighter N stands (`rp::fighter_frames`).
    AtFighter(usize),
}

/// How far off the nudged runs are aimed, in body heights: about a
/// millionth of a pixel.
const NUDGE: f64 = 2.0e-9;

impl Moved {
    const ALL: [Moved; 6] = [
        Moved::Same,
        Moved::Nudged,
        Moved::Mirrored,
        Moved::MirrorImage,
        Moved::AtFighter(0),
        Moved::AtFighter(1),
    ];

    /// How far across the body stands from the scenarios' place.
    fn across(self) -> f64 {
        match self {
            Moved::AtFighter(fighter) => {
                rp::fighter_frames()[fighter].origin.x - rp::world_frame().origin.x
            }
            _ => 0.0,
        }
    }

    fn describe(self) -> String {
        match self {
            Moved::Same => "as tuned".to_string(),
            Moved::Nudged => "aimed a millionth of a pixel off (chance alone)".to_string(),
            Moved::Mirrored => "mirrored left to right".to_string(),
            Moved::MirrorImage => {
                "mirrored on the body's mirror image (a second fighter)".to_string()
            }
            Moved::AtFighter(fighter) => format!(
                "where the {} fighter stands, {:+.0} px across",
                if fighter == 0 { "left" } else { "right" },
                self.across()
            ),
        }
    }

    /// The sweep's run `along`, `across` of `scenario`, moved this way: a
    /// mirrored run is the mirror image of the same run as tuned, so the two
    /// can be set side by side.
    fn scenario(self, scenario: &Scenario, along: f64, across: f64) -> Scenario {
        match self {
            Moved::Mirrored => scenario.shifted(along, across).mirrored(),
            Moved::MirrorImage => scenario.shifted(along, across).mirrored_for_mirror_image(),
            Moved::Nudged => scenario.shifted(along + NUDGE, across),
            _ => scenario.shifted(along, across),
        }
    }
}

/// A number the comparison judges, how to read it from a run, and the least
/// difference in its median that counts.
struct Metric {
    name: &'static str,
    value: fn(&ScenarioResult) -> f64,
    floor: f64,
}

fn metrics() -> [Metric; 9] {
    [
        Metric {
            name: "bones broken",
            value: |r| r.bone_fractures as f64,
            floor: 1.0,
        },
        Metric {
            name: "skin torn",
            value: |r| r.skin_tears as f64,
            floor: 4.0,
        },
        Metric {
            name: "muscle torn",
            value: |r| r.muscle_tears as f64,
            floor: 4.0,
        },
        Metric {
            name: "bruises",
            value: |r| r.contusion_events as f64,
            floor: 15.0,
        },
        Metric {
            name: "arteries cut",
            value: |r| r.vessel_lacerations as f64,
            floor: 1.0,
        },
        Metric {
            name: "blood lost (ml)",
            value: |r| r.blood_loss * rp::scenarios::BLOOD_VOLUME_ML,
            floor: 2.0,
        },
        Metric {
            name: "fastest tissue (px/s)",
            value: |r| r.max_point_speed,
            floor: 250.0,
        },
        Metric {
            name: "fist off its guard (px)",
            value: |r| r.final_fist_offset,
            floor: 6.0,
        },
        Metric {
            name: "head turn (degrees)",
            value: |r| r.max_head_turn,
            floor: 5.0,
        },
    ]
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|p, q| p.total_cmp(q));
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// A difference between two ways of playing a scenario's sweep, and how
/// likely chance is to make one as large.
struct Difference {
    text: String,
    p: f64,
}

fn stars(p: f64) -> &'static str {
    if p < 0.01 {
        "**"
    } else {
        "*"
    }
}

/// Where `moved`'s runs of `scenario` differ from `base`'s, run for
/// matching run, by more than chance gives one time in twenty: how often
/// each real-life outcome happened, how often the runs stayed in band, and
/// the medians of the main numbers, which must also move a tenth and past
/// their floor to count.
fn differences(
    scenario: &Scenario,
    base: &[(ScenarioResult, bool)],
    other: &[(ScenarioResult, bool)],
) -> Vec<Difference> {
    let runs = base.len();
    let mut found = Vec::new();
    let in_band = |runs: &[(ScenarioResult, bool)]| runs.iter().filter(|(_, ok)| *ok).count();
    let (base_band, other_band) = (in_band(base), in_band(other));
    let p = fisher(base_band, runs, other_band, other.len());
    if p < 0.05 {
        found.push(Difference {
            text: format!("in band {base_band}/{runs} -> {other_band}/{}", other.len()),
            p,
        });
    }
    for check in scenario.real {
        let hits = |runs: &[(ScenarioResult, bool)]| {
            runs.iter()
                .filter(|(result, _)| check.outcome.happened(result))
                .count()
        };
        let (before, after) = (hits(base), hits(other));
        let p = fisher(before, runs, after, other.len());
        if p < 0.05 {
            found.push(Difference {
                text: format!(
                    "{}: {before}/{runs} -> {after}/{}",
                    check.outcome.describe(),
                    other.len()
                ),
                p,
            });
        }
    }
    for metric in &metrics() {
        let pairs: Vec<(f64, f64)> = base
            .iter()
            .zip(other)
            .map(|((a, _), (b, _))| ((metric.value)(a), (metric.value)(b)))
            .collect();
        let (more, less) = pairs.iter().fold((0, 0), |(more, less), (x, y)| {
            if y > x {
                (more + 1, less)
            } else if y < x {
                (more, less + 1)
            } else {
                (more, less)
            }
        });
        let p = sign_test(more, less);
        let before = median(pairs.iter().map(|pair| pair.0).collect());
        let after = median(pairs.iter().map(|pair| pair.1).collect());
        let moved = (after - before).abs();
        if p < 0.05 && moved >= 0.1 * before.abs().max(after.abs()) && moved >= metric.floor {
            found.push(Difference {
                text: format!(
                    "median {} {before:.1} -> {after:.1} (higher in {more} runs, lower in {less})",
                    metric.name
                ),
                p,
            });
        }
    }
    found
}

/// The moved-body tests' report, and the part of it a slice of the
/// scenarios writes instead (`--part K/N`), for `--join-moved`.
pub(crate) const MOVED_REPORT: &str = "strike_moved_report.txt";
pub(crate) const MOVED_PART: &str = "strike_moved_part.txt";

/// What the moved-body tests found in the scenarios played: how many, for
/// each way the scenarios that differ under 1% and the differences under 5%
/// and under 1%, the lines saying where they differ, in the scenarios'
/// order, and the free-body checks. Each scenario's findings come from its
/// own runs alone, so the parts of the scenarios played apart, on other
/// machines, join into exactly what one run finds (`join_moved`).
struct MovedFound {
    scenarios: usize,
    tally: Vec<(usize, usize, usize)>,
    lines: String,
    free: Vec<String>,
}

impl MovedFound {
    /// The report, as one run of every scenario writes it.
    fn text(&self) -> String {
        let mut text = String::from(
            "Moved-body tests: the same blows should hurt the body alike\n(* a difference chance gives under 5% of the time, ** under 1%; read them against the runs aimed a millionth of a pixel off, which differ by chance alone)\n",
        );
        for (way, &moved) in Moved::ALL.iter().enumerate().skip(1) {
            let (scenarios, differences, sure) = self.tally[way];
            text.push_str(&format!(
                "  {}: {scenarios} of {} scenarios differ under 1%; {differences} differences under 5%, {sure} under 1%\n",
                moved.describe(),
                self.scenarios
            ));
        }
        if !self.lines.is_empty() {
            text.push_str("Where they differ, over the sweep's runs (as tuned -> moved):\n");
            text.push_str(&self.lines);
        }
        text.push_str("A body free of everything, nothing touching it, for a second:\n");
        for line in &self.free {
            text.push_str(&format!("  {line}\n"));
        }
        text
    }

    /// Part `part` of `parts`, written for `join_moved` to read.
    fn part_text(&self, part: usize, parts: usize) -> String {
        let mut text = format!(
            "moved part {part} of {parts}\nscenarios {}\n",
            self.scenarios
        );
        for (way, (scenarios, differences, sure)) in self.tally.iter().enumerate().skip(1) {
            text.push_str(&format!("tally {way} {scenarios} {differences} {sure}\n"));
        }
        for line in &self.free {
            text.push_str(&format!("free {line}\n"));
        }
        text.push_str("lines\n");
        text.push_str(&self.lines);
        text
    }

    /// A part as `part_text` wrote it: its number, how many parts there
    /// are, and what it found.
    fn parse_part(text: &str) -> Result<(usize, usize, MovedFound), String> {
        let (head, lines) = text.split_once("lines\n").ok_or("no `lines` in the part")?;
        let mut found = MovedFound {
            scenarios: 0,
            tally: vec![(0, 0, 0); Moved::ALL.len()],
            lines: lines.to_string(),
            free: Vec::new(),
        };
        let mut numbered = None;
        let number = |word: &str| {
            word.parse::<usize>()
                .map_err(|_| format!("`{word}` is not a count"))
        };
        for line in head.lines() {
            let words: Vec<&str> = line.split(' ').collect();
            match words[..] {
                ["moved", "part", part, "of", parts] => {
                    numbered = Some((number(part)?, number(parts)?))
                }
                ["scenarios", count] => found.scenarios = number(count)?,
                ["tally", way, scenarios, differences, sure] => {
                    let way = number(way)?;
                    if way == 0 || way >= Moved::ALL.len() {
                        return Err(format!("no way {way} to tally"));
                    }
                    found.tally[way] = (number(scenarios)?, number(differences)?, number(sure)?);
                }
                _ => match line.strip_prefix("free ") {
                    Some(free) => found.free.push(free.to_string()),
                    None => return Err(format!("unknown line `{line}`")),
                },
            }
        }
        let (part, parts) = numbered.ok_or("no `moved part K of N` line")?;
        Ok((part, parts, found))
    }
}

/// The scenarios of part `part` of `parts` (counted from 1), as even in
/// number as can be, in their order.
fn part_of(selected: &[Scenario], part: usize, parts: usize) -> &[Scenario] {
    let from = (part - 1) * selected.len() / parts;
    let to = part * selected.len() / parts;
    &selected[from..to]
}

/// Joins the parts the `--part K/N` runs wrote in `folders` into the report
/// one run of every scenario writes, in `output_dir`.
pub(crate) fn join_moved(folders: &[PathBuf], output_dir: &Path) -> Result<(), String> {
    let mut parts = Vec::new();
    for folder in folders {
        let path = folder.join(MOVED_PART);
        let text = fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        parts.push(
            MovedFound::parse_part(&text)
                .map_err(|error| format!("{}: {error}", path.display()))?,
        );
    }
    parts.sort_by_key(|(part, _, _)| *part);
    let count = parts.len();
    for (at, (part, of, _)) in parts.iter().enumerate() {
        if *part != at + 1 || *of != count {
            return Err(format!(
                "the parts must be 1 to {count} of {count}, each once; found part {part} of {of}"
            ));
        }
    }
    let mut joined = MovedFound {
        scenarios: 0,
        tally: vec![(0, 0, 0); Moved::ALL.len()],
        lines: String::new(),
        free: parts[0].2.free.clone(),
    };
    for (_, _, found) in &parts {
        if found.free != joined.free {
            return Err(
                "the parts' free-body checks differ: were they played by one build?".to_string(),
            );
        }
        joined.scenarios += found.scenarios;
        for (sum, add) in joined.tally.iter_mut().zip(&found.tally) {
            *sum = (sum.0 + add.0, sum.1 + add.1, sum.2 + add.2);
        }
        joined.lines.push_str(&found.lines);
    }
    let text = joined.text();
    let path = output_dir.join(MOVED_REPORT);
    fs::write(&path, &text).map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    print!("{text}");
    println!("wrote {} (joined from {count} parts)", path.display());
    Ok(())
}

/// Plays every selected scenario's sweep as tuned and moved each way, on
/// all cores, and reports where a move changed what the blows did beyond
/// chance; then lets a body fall and drift free. With `part`, (K, N), only
/// the Kth of N slices of the scenarios is played, and what it found is
/// written for `join_moved` instead of the report.
pub(crate) fn moved_body_tests(
    selected: &[Scenario],
    output_dir: &Path,
    part: Option<(usize, usize)>,
) {
    // A body alone is moved: two fighters stand where they stand.
    let selected: Vec<Scenario> = selected
        .iter()
        .filter(|scenario| scenario.fight().is_none())
        .copied()
        .collect();
    let selected = match part {
        Some((part, parts)) => part_of(&selected, part, parts),
        None => &selected[..],
    };
    let started = Instant::now();
    let mut jobs = Vec::new();
    for (index, _) in selected.iter().enumerate() {
        for (way, _) in Moved::ALL.iter().enumerate() {
            for &strength in &SWEEP_STRENGTH {
                for &along in &SWEEP_ALONG {
                    for &across in &SWEEP_ACROSS {
                        jobs.push((index, way, along, across, strength));
                    }
                }
            }
        }
    }
    let next = AtomicUsize::new(0);
    let finished = Mutex::new(Vec::with_capacity(jobs.len()));
    let workers = thread::available_parallelism().map_or(4, |count| count.get());
    let tuned_frame = rp::body_frame(SCENARIO_WIDTH, SCENARIO_HEIGHT);
    thread::scope(|scope| {
        for _ in 0..workers.min(jobs.len()) {
            scope.spawn(|| loop {
                let job = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(index, way, along, across, strength)) = jobs.get(job) else {
                    break;
                };
                let moved = Moved::ALL[way];
                let scenario = moved
                    .scenario(&selected[index], along, across)
                    .with_bone_strength(strength);
                let mut body = settled_body(SCENARIO_WIDTH, SCENARIO_HEIGHT, scenario.materials());
                if moved == Moved::MirrorImage {
                    body = body.mirrored(tuned_frame.origin.x);
                }
                let dx = moved.across();
                body.move_across(dx);
                let frame = rp::BodyFrame {
                    origin: rp::Vec2 {
                        x: tuned_frame.origin.x + dx,
                        y: tuned_frame.origin.y,
                    },
                    ..tuned_frame
                };
                let (_, result) =
                    rp::scenarios::run_at(body, &scenario, frame, SCENARIO_WIDTH, |_, _, _| {});
                let ok = scenario.violations(&result).is_empty();
                finished
                    .lock()
                    .expect("moved results")
                    .push((job, (index, way, result, ok)));
            });
        }
    });
    let mut runs = finished.into_inner().expect("moved results");
    runs.sort_by_key(|(job, _)| *job);
    // Each scenario's runs played each way.
    let mut played: Vec<Vec<Vec<(ScenarioResult, bool)>>> =
        vec![vec![Vec::new(); Moved::ALL.len()]; selected.len()];
    for (_, (index, way, result, ok)) in runs {
        played[index][way].push((result, ok));
    }

    let mut report = String::new();
    // For each way: the scenarios with a difference chance gives under 1% of
    // the time, and the differences under 5% and under 1%.
    let mut tally = vec![(0, 0, 0); Moved::ALL.len()];
    for (index, scenario) in selected.iter().enumerate() {
        let base = &played[index][0];
        for (way, &moved) in Moved::ALL.iter().enumerate().skip(1) {
            let found = differences(scenario, base, &played[index][way]);
            if found.is_empty() {
                continue;
            }
            let sure = found.iter().filter(|d| d.p < 0.01).count();
            tally[way].0 += usize::from(sure > 0);
            tally[way].1 += found.len();
            tally[way].2 += sure;
            report.push_str(&format!(
                "  {} {}: {}\n",
                scenario.name,
                moved.describe(),
                found
                    .iter()
                    .map(|d| format!("{} {}", stars(d.p), d.text))
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
        }
    }
    let found = MovedFound {
        scenarios: selected.len(),
        tally,
        lines: report,
        free: free_body_checks(),
    };
    let text = found.text();
    let (path, written) = match part {
        Some((part, parts)) => (output_dir.join(MOVED_PART), found.part_text(part, parts)),
        None => (output_dir.join(MOVED_REPORT), text.clone()),
    };
    fs::write(&path, &written).expect("write moved-body report");
    print!("{text}");
    println!(
        "wrote {} ({} runs in {:.0} s)",
        path.display(),
        jobs.len(),
        started.elapsed().as_secs_f64()
    );
}

/// What a second free of everything did to a body: falling under gravity,
/// and drifting sideways at about 1 m/s with no gravity.
fn free_body_checks() -> Vec<String> {
    let falling = free_body(
        "falling free",
        rp::scenarios::set_materials(),
        rp::Vec2::default(),
    );
    let drifting = free_body(
        "drifting at 1 m/s with no gravity",
        rp::Materials {
            gravity: 0.0,
            ..rp::scenarios::set_materials()
        },
        rp::Vec2 { x: 320.0, y: 0.0 },
    );
    vec![falling, drifting]
}

/// A body built in the scenarios' window, its hips let go and its floor
/// taken away, set moving at `velocity`, after a second.
fn free_body(name: &str, materials: rp::Materials, velocity: rp::Vec2) -> String {
    let mut world = settled_body(SCENARIO_WIDTH, SCENARIO_HEIGHT, materials);
    world.release_hips();
    world.set_floor_y(f64::INFINITY);
    world.keep_journal();
    world.set_body_velocity(velocity);
    let flesh_offsets = |world: &rp::World| -> Vec<Option<rp::Vec2>> {
        (0..world.points().len())
            .map(|index| {
                let place = world.posture_target(index)?;
                let point = world.points()[index].position;
                Some(rp::Vec2 {
                    x: point.x - place.x,
                    y: point.y - place.y,
                })
            })
            .collect()
    };
    let turns = |world: &rp::World| -> Vec<f64> {
        (0..world.bone_joints().len())
            .map(|joint| world.joint_turn(joint).unwrap_or(0.0))
            .collect()
    };
    let (offsets_before, turns_before) = (flesh_offsets(&world), turns(&world));
    let dt = world.materials().fixed_dt;
    let frames = (1.0 / dt).round() as i32;
    for _ in 0..frames {
        world.step(dt, &rp::InputState::default(), SCENARIO_WIDTH);
    }
    let slid = flesh_offsets(&world)
        .iter()
        .zip(&offsets_before)
        .filter_map(|(after, before)| {
            let (after, before) = ((*after)?, (*before)?);
            Some((after.x - before.x).hypot(after.y - before.y))
        })
        .fold(0.0, f64::max);
    let bent = turns(&world)
        .iter()
        .zip(&turns_before)
        .map(|(after, before)| (after - before).abs())
        .fold(0.0, f64::max)
        .to_degrees();
    let injuries = world.journal().map_or(0, |journal| {
        journal
            .events
            .iter()
            .filter(|event| !event.kind.is_minor())
            .count()
    });
    let speeds = |velocities: Vec<rp::Vec2>| -> f64 {
        let count = velocities.len().max(1) as f64;
        let sum = velocities
            .iter()
            .fold(rp::Vec2::default(), |sum, v| rp::Vec2 {
                x: sum.x + v.x,
                y: sum.y + v.y,
            });
        (sum.x / count).hypot(sum.y / count)
    };
    let flesh_speed = speeds(
        world
            .points()
            .iter()
            .map(|point| rp::Vec2 {
                x: (point.position.x - point.previous.x) / dt,
                y: (point.position.y - point.previous.y) / dt,
            })
            .collect(),
    );
    let bone_speed = speeds(
        world
            .bones()
            .iter()
            .map(|bone| rp::Vec2 {
                x: (bone.a.x + bone.b.x - bone.previous_a.x - bone.previous_b.x) * 0.5 / dt,
                y: (bone.a.y + bone.b.y - bone.previous_a.y - bone.previous_b.y) * 0.5 / dt,
            })
            .collect(),
    );
    format!(
        "{name}: {injuries} injuries, flesh slid up to {slid:.1} px on its bones, joints bent up to {bent:.1} degrees; flesh ends at {flesh_speed:.0} px/s and bone at {bone_speed:.0} px/s"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_every_scenario_once_in_order() {
        let all: Vec<Scenario> = scenarios()
            .into_iter()
            .filter(|scenario| scenario.fight().is_none())
            .collect();
        let names: Vec<&str> = all.iter().map(|scenario| scenario.name).collect();
        for parts in 1..=9 {
            let joined: Vec<&str> = (1..=parts)
                .flat_map(|part| {
                    part_of(&all, part, parts)
                        .iter()
                        .map(|scenario| scenario.name)
                })
                .collect();
            assert_eq!(joined, names, "{parts} parts");
        }
    }

    #[test]
    fn a_part_reads_back_as_it_was_written() {
        let found = MovedFound {
            scenarios: 3,
            tally: vec![
                (0, 0, 0),
                (1, 2, 3),
                (0, 0, 0),
                (4, 5, 6),
                (0, 0, 0),
                (7, 8, 9),
            ],
            lines: "  a mirrored left to right: ** x\n  b mirrored left to right: * y\n"
                .to_string(),
            free: vec![
                "falling free: 0 injuries".to_string(),
                "drifting: 0 injuries".to_string(),
            ],
        };
        let (part, parts, read) = MovedFound::parse_part(&found.part_text(2, 5)).expect("a part");
        assert_eq!((part, parts), (2, 5));
        assert_eq!(read.text(), found.text());
    }
}
