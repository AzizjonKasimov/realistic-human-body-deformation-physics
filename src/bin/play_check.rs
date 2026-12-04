//! Checks how well the fighter holds up while a player steers it with the
//! moves the movement AI learned (`rp::play::Playground`, as the Moves app
//! plays it): many sessions of random presses (`rp::play::Presses`: each move
//! held a while, then one of the other two), played at once on all cores,
//! with the AIs read from a folder as `tools/motion/export_policy.py` writes
//! them. It prints how often the fighter fell a minute, the one number for
//! "plays well", and what it was doing when it fell.
//!
//!   play_check [--ais src/trained] [--sessions 32] [--minutes 1] [--hold 1.5]
//!              [--threads 8] [--seed 1] [--switching anywhere|from-starts|at-starts] [--joints]
//!   play_check --hold-move MOVE [--minutes 1] [--ais FOLDER]   one move held: do the aim and the joints jump as it loops?
//!
//! The first line is for scripts: `falls_per_minute=F falls=N minutes=M`.

use std::path::PathBuf;

use realistic_physics::play::{Fall, Playground, Presses, Switching, MOVES};
use realistic_physics::training::{Clip, JointUse, Match, ACTION_SIZE};

/// What one session found.
struct Session {
    falls: Vec<Fall>,
    seconds: f64,
    changes: u32,
    /// Every change of move the fighter made: the move it left, how the new
    /// move's moment fitted it, and whether it fell within `SOON` after.
    switches: Vec<(Clip, Match, bool)>,
    /// How its joints moved (`JointUse`).
    joints: JointUse,
}

/// A fall this soon after a change of move, in seconds, counts against
/// the change.
const SOON: f64 = 1.5;

fn play(folder: &PathBuf, seed: u64, minutes: f64, hold: f64, switching: Switching) -> Session {
    let mut play = Playground::from_folder(folder).unwrap_or_else(|error| panic!("{error}"));
    play.switching = switching;
    let mut presses = Presses::new(seed, hold, &play.moves());
    let step = play.action_seconds();
    let actions = (minutes * 60.0 / step).round() as usize;
    let mut session = Session {
        falls: Vec::new(),
        seconds: actions as f64 * step,
        changes: 0,
        switches: Vec::new(),
        joints: JointUse::default(),
    };
    let mut wanted = Clip::Stand;
    let mut since_switch = f64::INFINITY;
    for _ in 0..actions {
        let next = presses.next(step);
        session.changes += u32::from(next != wanted);
        wanted = next;
        let (before, clip, down) = (play.falls(), play.clip(), play.down());
        play.act(wanted);
        since_switch += step;
        if !down && play.clip() != clip {
            if let Some(found) = play.last_match() {
                session.switches.push((clip, found, false));
                since_switch = 0.0;
            }
        }
        if play.falls() > before {
            session.falls.extend(play.last_fall());
            if since_switch < SOON {
                if let Some(last) = session.switches.last_mut() {
                    last.2 = true;
                }
            }
        }
    }
    session.joints = *play.joint_use();
    session
}

/// How often the changes of move in `switches` were followed by a fall,
/// grouped by `group` (each group's name and test), a line.
fn by(
    switches: &[(Clip, Match, bool)],
    what: &str,
    groups: &[(&str, &dyn Fn(&(Clip, Match, bool)) -> bool)],
) -> String {
    let parts: Vec<String> = groups
        .iter()
        .map(|(name, test)| {
            let mine: Vec<_> = switches.iter().filter(|s| test(s)).collect();
            let fell = mine.iter().filter(|s| s.2).count();
            let share = if mine.is_empty() {
                0.0
            } else {
                100.0 * fell as f64 / mine.len() as f64
            };
            format!("{name} {fell} of {} ({share:.0}%)", mine.len())
        })
        .collect();
    format!(
        "changes followed by a fall within {SOON} s, by {what}: {}",
        parts.join(", ")
    )
}

/// The joints the AI turns, by group in `Hinge::ALL`'s order: the upper
/// body (trunk, neck, head, arms) and the legs. The toes of a fighter that
/// has them come after these and are left out, so that one with toes is
/// set against one without joint for joint.
const UPPER: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12];
const LEGS: [usize; 6] = [7, 8, 9, 13, 14, 15];

/// Holds one move for `minutes` and says whether the AI's aim and the
/// joints jump just after the move goes back in its held part (`--hold
/// MOVE`): the root mean square of the aim's change and of the joints'
/// wobble (their turn's second difference) between actions, in degrees,
/// for the upper body and the legs, within 0.2 s after going back against
/// the rest, and the largest changes of the upper body's aim.
fn hold(folder: &PathBuf, clip: Clip, minutes: f64) {
    let mut play = Playground::from_folder(folder).unwrap_or_else(|error| panic!("{error}"));
    let step = play.action_seconds();
    let actions = (minutes * 60.0 / step).round() as usize;
    // Sums of squares and counts: [after a loop, the rest] x [aim, wobble] x [upper, legs].
    let mut sums = [[[0.0f64; 2]; 2]; 2];
    let mut counts = [0usize; 2];
    let mut spikes: Vec<(f64, f64, f64)> = Vec::new();
    let mut before: Option<([f64; ACTION_SIZE], [f64; ACTION_SIZE], [f64; ACTION_SIZE])> = None;
    let mut loops = 0;
    let mut lags: Vec<(f64, f64)> = Vec::new();
    // Each fall: when, how long after going back in the held part, and the
    // recording's moment then.
    let mut falls: Vec<(f64, f64, f64)> = Vec::new();
    for index in 0..actions {
        let down = play.down();
        let since = play.since_loop();
        let fell_before = play.falls();
        let moment = play.env().time();
        play.act(clip);
        if play.since_loop() < since {
            loops += 1;
        }
        if index % 30 == 0 || play.falls() > fell_before {
            lags.push((index as f64 * step, play.env().lag()));
        }
        if play.falls() > fell_before {
            falls.push((index as f64 * step, since, moment));
        }

        let (action, turns) = (play.env().last_action(), play.env().held_turns());
        if down || play.down() {
            before = None;
            continue;
        }
        if let Some((last_action, last_turns, turns_before)) = before {
            let after = usize::from(play.since_loop() >= 0.2);
            counts[after] += 1;
            for (group, joints) in [&UPPER[..], &LEGS[..]].iter().enumerate() {
                for &j in joints.iter() {
                    let change = action[j] - last_action[j];
                    let wobble = turns[j] - 2.0 * last_turns[j] + turns_before[j];
                    sums[after][0][group] += change * change;
                    sums[after][1][group] += wobble * wobble;
                }
            }
            let upper: f64 = UPPER
                .iter()
                .map(|&j| (action[j] - last_action[j]).powi(2))
                .sum::<f64>()
                .sqrt();
            spikes.push((upper.to_degrees(), index as f64 * step, play.since_loop()));
            before = Some((action, turns, last_turns));
        } else {
            before = Some((action, turns, turns));
        }
    }
    let rms = |sum: f64, count: usize, joints: usize| {
        (sum / (count * joints).max(1) as f64).sqrt().to_degrees()
    };
    println!(
        "{} held {minutes} min: went back in its held part {loops} times, fell {} times",
        clip.name(),
        play.falls()
    );
    for (after, name) in [(0, "within 0.2 s after going back"), (1, "the rest")] {
        println!(
            "  {name} ({} actions): aim changing upper body {:.2} deg, legs {:.2}; wobble upper body {:.2} deg, legs {:.2}",
            counts[after],
            rms(sums[after][0][0], counts[after], UPPER.len()),
            rms(sums[after][0][1], counts[after], LEGS.len()),
            rms(sums[after][1][0], counts[after], UPPER.len()),
            rms(sums[after][1][1], counts[after], LEGS.len()),
        );
    }
    spikes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top: Vec<String> = spikes
        .iter()
        .take(6)
        .map(|(size, at, since)| {
            format!("{size:.1} deg at {at:.1} s ({since:.2} s after going back)")
        })
        .collect();
    println!(
        "  largest jumps of the upper body's aim (all its joints together): {}",
        top.join("; ")
    );
    let lag_line: Vec<String> = lags
        .iter()
        .step_by(3)
        .map(|(at, lag)| format!("{at:.0}s {lag:+.2}"))
        .collect();
    println!(
        "  the hips behind the recording's path (metres), every 3 s: {}",
        lag_line.join(", ")
    );
    let fell: Vec<String> = falls
        .iter()
        .map(|(at, since, moment)| {
            format!("{at:.1} s ({since:.2} s after going back, the recording at {moment:.2} s)")
        })
        .collect();
    println!("  falls: {}", fell.join("; "));
    println!("  each joint:");
    for line in play.joint_use().lines() {
        println!("    {line}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let folder = PathBuf::from(value("--ais").unwrap_or_else(|| "src/trained".to_string()));
    let sessions: usize = value("--sessions")
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let minutes: f64 = value("--minutes")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    if let Some(name) = value("--hold-move") {
        let clip = Clip::named(&name).unwrap_or_else(|| panic!("no move {name}"));
        hold(&folder, clip, minutes);
        return;
    }
    let hold: f64 = value("--hold").and_then(|v| v.parse().ok()).unwrap_or(1.5);
    let threads: usize = value("--threads")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().min(8)));
    let seed: u64 = value("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let switching = match value("--switching").as_deref() {
        None | Some("anywhere") => Switching::Anywhere,
        Some("from-starts") => Switching::FromStarts,
        Some("at-starts") => Switching::AtStarts,
        Some(other) => panic!("no switching {other}"),
    };

    let per_thread = sessions.div_ceil(threads.max(1));
    let seeds: Vec<u64> = (0..sessions as u64)
        .map(|index| seed * 1_000_003 + index)
        .collect();
    let results: Vec<Session> = std::thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(per_thread)
            .map(|chunk| {
                let folder = &folder;
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&seed| play(folder, seed, minutes, hold, switching))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a session"))
            .collect()
    });

    let falls: Vec<Fall> = results.iter().flat_map(|s| s.falls.clone()).collect();
    let total_minutes: f64 = results.iter().map(|s| s.seconds).sum::<f64>() / 60.0;
    let changes: u32 = results.iter().map(|s| s.changes).sum();
    println!(
        "falls_per_minute={:.3} falls={} minutes={:.1}",
        falls.len() as f64 / total_minutes,
        falls.len(),
        total_minutes
    );
    println!(
        "{sessions} sessions of {minutes} min, each move held {hold} s on average ({:.0} changes a minute), \
         switching {switching:?}, the AIs in {}",
        f64::from(changes) / total_minutes,
        folder.display()
    );
    let by_move: Vec<String> = MOVES
        .iter()
        .map(|&clip| {
            let count = falls.iter().filter(|fall| fall.clip == clip).count();
            format!("{} {count}", clip.name())
        })
        .collect();
    println!("falls by move: {}", by_move.join(", "));
    let within = |low: f64, high: f64| {
        falls
            .iter()
            .filter(|fall| fall.since_change >= low && fall.since_change < high)
            .count()
    };
    let after_loop = falls.iter().filter(|fall| fall.since_loop < 0.5).count();
    println!(
        "falls by time since the player changed moves: under 0.5 s {}, 0.5-1.5 s {}, 1.5 s or more {}; \
         within 0.5 s of a held move going back in its held part {after_loop}",
        within(0.0, 0.5),
        within(0.5, 1.5),
        within(1.5, f64::INFINITY)
    );
    let switches: Vec<(Clip, Match, bool)> =
        results.iter().flat_map(|s| s.switches.clone()).collect();
    let gap = |low: f64, high: f64| {
        move |s: &(Clip, Match, bool)| s.1.speed_gap >= low && s.1.speed_gap < high
    };
    let (g1, g2, g3, g4) = (
        gap(0.0, 0.25),
        gap(0.25, 0.5),
        gap(0.5, 1.0),
        gap(1.0, f64::INFINITY),
    );
    println!(
        "{}",
        by(
            &switches,
            "the hips' speed against the recording's at the moment gone on from",
            &[
                ("under 0.25 m/s", &g1),
                ("0.25-0.5", &g2),
                ("0.5-1", &g3),
                ("1 or more", &g4)
            ],
        )
    );
    let near = |low: f64, high: f64| {
        move |s: &(Clip, Match, bool)| s.1.distance >= low && s.1.distance < high
    };
    let (d1, d2, d3, d4) = (
        near(0.0, 0.1),
        near(0.1, 0.25),
        near(0.25, 0.5),
        near(0.5, f64::INFINITY),
    );
    println!(
        "{}",
        by(
            &switches,
            "how far that moment's pose was (pose_distance)",
            &[
                ("under 0.1", &d1),
                ("0.1-0.25", &d2),
                ("0.25-0.5", &d3),
                ("0.5 or more", &d4)
            ],
        )
    );
    let mut pairs: Vec<(String, Box<dyn Fn(&(Clip, Match, bool)) -> bool>)> = Vec::new();
    for from in MOVES {
        for to in MOVES {
            if from != to {
                pairs.push((
                    format!("{} to {}", from.name(), to.name()),
                    Box::new(move |s: &(Clip, Match, bool)| s.0 == from && s.1.clip == to),
                ));
            }
        }
    }
    let groups: Vec<(&str, &dyn Fn(&(Clip, Match, bool)) -> bool)> = pairs
        .iter()
        .map(|(name, test)| (name.as_str(), test.as_ref()))
        .collect();
    println!("{}", by(&switches, "change", &groups));
    if args.iter().any(|a| a == "--joints") {
        let mut joints = JointUse::default();
        for session in &results {
            joints.add(&session.joints);
        }
        println!("each joint over all the sessions:");
        for line in joints.lines() {
            println!("  {line}");
        }
    }
}
