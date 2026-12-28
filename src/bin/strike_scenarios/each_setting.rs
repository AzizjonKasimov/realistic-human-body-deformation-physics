//! Each setting in turn (`--each-setting`): every one of `Materials` is changed by
//! itself, a flag turned over and a number raised by a third, and a few short
//! plays are played until one comes out otherwise (`fingerprints.rs`). A setting
//! that changes none of them does nothing any more, however carefully it is tuned
//! or tested: on 2026-12-28 settings and tests were found that had measured
//! nothing for days, since nothing played the code that read them.
//!
//! Many settings matter only in what seldom happens: an organ that bursts, a chip
//! of bone that comes to rest. So the plays are few and hard ones that bring all of
//! that about ([`HARD_BLOWS`]); and a number that still shows nowhere is tried far
//! off as well, which tells a limit that no play comes near from a number that
//! nothing reads.

use super::*;
use fingerprints::{
    counts, hard_blows, play_all, settings_in_play, take, Listed, Outcome, Print, What, HARD_BLOWS,
};
use std::ops::ControlFlow;
use std::panic;
use std::sync::atomic::AtomicBool;

/// The play on two fighters, for what matters only between them: until both have
/// landed a punch. A step of it costs as much as several of the boxer alone, and
/// nothing has shown in it that did not before, so what is left by then is changed
/// all at once, and by itself only when that shows.
const FIGHT: What = What::Fight {
    seed: 5,
    steps: 130,
};

/// Settings that are known to change no play, and why.
const KNOWN: [(&str, &str); 5] = [
    (
        "reuse_soft_work",
        "it only saves the solver work, and every play must come out the same",
    ),
    (
        "point_spacing",
        "a fighter is built with fighter_point_spacing in its place",
    ),
    (
        "floor_grip",
        "it reaches the fighters by their skeleton's file, once refresh_skeleton.ps1 has made that anew",
    ),
    (
        "tissue_plastic_compression_threshold",
        "flesh pressed together hardly ever keeps that shape: it shows with tissue_plastic_rate fifty times as high",
    ),
    (
        "rib_organ_puncture_radius",
        "the end of a broken rib mostly lies in an organ already when it pierces it: it showed in 6 of 120 plays made for it",
    ),
];

/// A setting, changed by itself.
struct Setting {
    name: String,
    /// Its value in play.
    was: String,
    /// The value it is tried at first, then those far off.
    tried: Vec<String>,
}

impl Setting {
    /// It changed to its `turn`th value, if it has so many.
    fn changed(&self, turn: usize) -> Option<(String, String)> {
        Some((self.name.clone(), self.tried.get(turn)?.clone()))
    }
}

/// How a setting showed: at which value, in which play, and how that came out.
#[derive(Clone, Debug)]
struct Shown {
    value: String,
    play: usize,
    outcome: Outcome,
}

/// `number` to three digits that count.
fn rounded(number: f64) -> String {
    if number == 0.0 {
        return "0.0".to_string();
    }
    let scale = 10f64.powi(2 - number.abs().log10().floor() as i32);
    format!("{:?}", (number * scale).round() / scale)
}

/// The other values a setting is tried at that is `was` in play: a flag turned
/// over; or a number a third higher, then nought and ten times as much.
fn others(was: &str) -> Vec<String> {
    let mut others = match (was, was.parse::<i64>(), was.parse::<f64>()) {
        ("true", ..) => vec!["false".to_string()],
        ("false", ..) => vec!["true".to_string()],
        (_, Ok(0), _) => vec!["1".to_string(), "10".to_string()],
        (_, Ok(whole), _) => {
            let third = (whole as f64 * 4.0 / 3.0).round() as i64;
            vec![third.max(whole + 1), 0, whole * 10]
                .into_iter()
                .map(|value| value.to_string())
                .collect()
        }
        (_, _, Ok(number)) if number == 0.0 => vec!["0.1".to_string(), "10.0".to_string()],
        (_, _, Ok(number)) => [number * 4.0 / 3.0, 0.0, number * 10.0]
            .map(rounded)
            .to_vec(),
        _ => Vec::new(),
    };
    others.retain(|value| value != was);
    others
}

/// How `play`, which comes out as `known` with nothing changed, comes out with
/// `changed`.
fn beside(play: &Listed, known: &Print, changed: Vec<(String, String)>) -> Outcome {
    rp::scenarios::with_settings(changed, || take(play, Some(known)).1)
}

/// Tries each of `settings` that `shown` does not hold yet at its `turn`th value on
/// `plays`, of which those from `first` on come out as `known` with nothing
/// changed.
fn try_each(
    settings: &[Setting],
    turn: usize,
    plays: &[(Listed, Print)],
    first: usize,
    shown: &mut [Option<Shown>],
) {
    // All of them on the first play, then those that did not show there on the
    // next, so that nothing more is played for one that has shown.
    let left =
        |setting: &usize| shown[*setting].is_none() && settings[*setting].changed(turn).is_some();
    let left: Vec<usize> = (0..settings.len()).filter(left).collect();
    let jobs: Vec<(usize, usize)> = (first..plays.len())
        .flat_map(|play| left.iter().map(move |&setting| (play, setting)))
        .collect();
    let done: Vec<AtomicBool> = settings.iter().map(|_| AtomicBool::new(false)).collect();
    let found = on_all_cores(&jobs, |&(play, setting)| {
        if done[setting].load(Ordering::Relaxed) {
            return None;
        }
        let (name, value) = settings[setting].changed(turn)?;
        let (listed, known) = &plays[play];
        let outcome = beside(listed, known, vec![(name, value.clone())]);
        if outcome == Outcome::Same {
            return None;
        }
        done[setting].store(true, Ordering::Relaxed);
        Some(Shown {
            value,
            play,
            outcome,
        })
    });
    for ((_, setting), found) in jobs.into_iter().zip(found) {
        // The earliest play it showed in, where two were under way at once.
        if shown[setting].is_none() {
            shown[setting] = found;
        }
    }
}

/// Changes each setting in turn, or those `only` names, and reports which change no
/// play. Returns whether all of those are [`KNOWN`] to.
pub(crate) fn each_setting(only: &[String], output_dir: &Path) -> Result<bool, String> {
    let started = Instant::now();
    if let Some(name) = (only.iter()).find(|name| !rp::Materials::NAMES.contains(&name.as_str())) {
        return Err(format!("no setting is called `{name}`"));
    }
    let mut plays = hard_blows();
    plays.push(Listed::new("a fight", FIGHT));
    let settings: Vec<Setting> = settings_in_play()
        .into_iter()
        .filter(|(name, _)| only.is_empty() || only.contains(name))
        .map(|(name, was)| {
            let tried = others(&was);
            Setting { name, was, tried }
        })
        .collect();
    let known = play_all(&plays, |_, listed| take(listed, None).0);
    let plays: Vec<(Listed, Print)> = plays.into_iter().zip(known).collect();
    let body = settled_body(rp::scenarios::set_materials());
    let never: Vec<String> = (counts(&body).into_iter())
        .map(|(count, _)| count)
        .filter(|count| {
            !(plays.iter()).any(|(_, print)| print.told.iter().any(|(name, _)| name == count))
        })
        .collect();
    // A blow that no longer does what it is for shows none of the settings for it.
    let idle: Vec<&str> = (HARD_BLOWS.iter().zip(&plays))
        .filter(|(blow, (listed, _))| {
            let mut seen = false;
            listed.play(|world| {
                seen |= (blow.seen)(world);
                if seen {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            !seen
        })
        .map(|(_, (listed, _))| listed.name.as_str())
        .collect();
    let mut shown: Vec<Option<Shown>> = vec![None; settings.len()];
    // A value may stop the engine, which shows the setting as well as anything.
    let hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));
    for turn in 0..3 {
        try_each(&settings, turn, &plays[..HARD_BLOWS.len()], 0, &mut shown);
        let left = |(_, shown): &(&Setting, &Option<Shown>)| shown.is_none();
        let together: Vec<(String, String)> = (settings.iter().zip(&shown))
            .filter(left)
            .filter_map(|(setting, _)| setting.changed(turn))
            .collect();
        let (fight, known) = &plays[HARD_BLOWS.len()];
        if !together.is_empty() && beside(fight, known, together) != Outcome::Same {
            try_each(&settings, turn, &plays, HARD_BLOWS.len(), &mut shown);
        }
        println!(
            "after {:.0} s: {} settings show, {} are left{}",
            started.elapsed().as_secs_f64(),
            shown.iter().flatten().count(),
            settings.iter().zip(&shown).filter(left).count(),
            ["", " at nought", " ten times as high"][turn]
        );
    }
    panic::set_hook(hook);

    let how = |shown: &Shown| {
        let play = &plays[shown.play].0.name;
        match &shown.outcome {
            Outcome::Parts(0) => format!("{play}, as the body is built"),
            Outcome::Parts(step) => format!("{play}, from step {step}"),
            Outcome::Told(what) => format!("{play}, told otherwise: {what}"),
            Outcome::Stopped(step) => format!("{play}: the engine stops on step {step}"),
            Outcome::Same => unreachable!("it showed"),
        }
    };
    let mut csv = String::from("setting,in_play,tried,shows_in\n");
    let (mut far, mut none, mut known_to) = (Vec::new(), Vec::new(), Vec::new());
    for (setting, shown) in settings.iter().zip(&shown) {
        let Setting { name, was, tried } = setting;
        let why = KNOWN.iter().find(|(known, _)| known == name);
        let line = format!("  {name:<44} {was:>9}");
        match (shown, why) {
            (Some(shown), _) if shown.value != tried[0] => far.push(format!(
                "{line}, the same at {}; at {}: {}\n",
                tried[0],
                shown.value,
                how(shown)
            )),
            (Some(_), _) => {}
            (None, Some((_, why))) => known_to.push(format!("{line}: {why}\n")),
            (None, None) => none.push(format!("{line}, the same at {}\n", tried.join(", "))),
        }
        csv.push_str(&match shown {
            Some(shown) => format!("{name},{was},{},\"{}\"\n", shown.value, how(shown)),
            None => format!("{name},{was},{},none\n", tried.join(" ")),
        });
    }
    let mut said = format!(
        "{} settings, each changed by itself on {} plays until one came out otherwise, in {:.0} s: {} show with a flag turned over or a number raised by a third, and {} only when pushed far.\n",
        settings.len(),
        plays.len(),
        started.elapsed().as_secs_f64(),
        settings.len() - far.len() - none.len() - known_to.len(),
        far.len(),
    );
    for (heading, lines) in [
        (
            "change NO PLAY at any value tried: nothing reads them in play any more, or only something none of the plays brings about",
            &none,
        ),
        ("are known to change no play", &known_to),
    ] {
        if !lines.is_empty() {
            said.push_str(&format!("{} {heading}:\n{}", lines.len(), lines.concat()));
        }
    }
    if !idle.is_empty() {
        said.push_str(&format!(
            "NO LONGER bring about what they are for, so settings for that show nowhere: {}. Pick other blows for it (HARD_BLOWS).\n",
            idle.join(", ")
        ));
    }
    if !never.is_empty() {
        said.push_str(&format!(
            "None of the plays brings these about, so a setting that is for them alone shows nowhere: {}.\n",
            never.join(", ")
        ));
    }
    let report = format!(
        "{said}{} show only when pushed far, limits that none of the plays comes near:\n{}",
        far.len(),
        far.concat()
    );
    let csv_path = output_dir.join("each_setting.csv");
    fs::write(&csv_path, csv).expect("write each setting");
    let report_path = output_dir.join("each_setting_report.txt");
    fs::write(&report_path, &report).expect("write the report");
    print!("{said}");
    println!(
        "wrote {} (those pushed far too) and {} (every setting, and the play it shows in)",
        report_path.display(),
        csv_path.display()
    );
    Ok(none.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_is_tried_a_third_higher_then_far_off() {
        assert_eq!(others("true"), ["false"]);
        assert_eq!(others("false"), ["true"]);
        assert_eq!(others("1"), ["2", "0", "10"]);
        assert_eq!(others("900"), ["1200", "0", "9000"]);
        assert_eq!(others("0"), ["1", "10"]);
        assert_eq!(others("0.52"), ["0.693", "0.0", "5.2"]);
        assert_eq!(others("1450.0"), ["1930.0", "0.0", "14500.0"]);
        assert_eq!(others("0.0"), ["0.1", "10.0"]);
        // Every one of them is a value its setting takes.
        let defaults = rp::Materials::default();
        for name in rp::Materials::NAMES {
            let was = defaults.get(name).expect("a setting");
            let tried = others(&was);
            assert!(!tried.is_empty(), "{name} is {was}");
            for value in tried {
                assert_eq!(rp::Materials::default().set(name, &value), Ok(()));
            }
        }
    }

    #[test]
    fn the_settings_known_to_change_nothing_are_settings() {
        for (name, _) in KNOWN {
            assert!(rp::Materials::NAMES.contains(&name), "{name}");
        }
    }
}
