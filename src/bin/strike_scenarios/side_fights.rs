//! Random side-view fights (`--side-fights N`): the engine's random fights
//! between two side-view fighters (`rp::play_side_fight`), both making a move
//! about four times a second, played on all cores and written one to a line
//! (`side_fights.csv`), which `--diff` sets beside another build's, fight
//! against fight (`side_fights_diff.rs`). Fight `seed` here is fight `seed`
//! of the engine's `print_random_fights` test, step for step, so any of them
//! can be followed there with `RP_SEED`, `RP_WHY`, and `RP_GESTURE`.

use super::*;
use rp::inspect::joint_name;

/// The file the side-view fights are written to, which `--diff` reads.
pub(crate) const SIDE_FIGHTS_FILE: &str = "side_fights.csv";

/// How high above the floor, in centimetres, a knocked-out fighter's head
/// counts as still up a while after its knockout
/// (`SideFight::head_up_knocked_out`): higher than a head lying on the floor
/// or on its own arm, as a fighter propped on its folded legs holds it.
pub(crate) const HEAD_PROPPED_CM: f64 = 45.0;

/// How long each fight lasts, in seconds: as `print_random_fights` plays
/// them.
pub(crate) const SIDE_FIGHT_SECONDS: f64 = 20.0;

/// The columns of a side-view fights file, after the comment lines that say
/// what the fights were played with.
pub(crate) const SIDE_FIGHTS_HEADER: &str = "fight,seed,seconds,left_joints_torn,right_joints_torn,left_joints_slipped,right_joints_slipped,left_bones_broken,right_bones_broken,left_skin_torn,right_skin_torn,muscle_torn,left_knocked_out,right_knocked_out,left_fell,right_fell,left_head_off_cm,right_head_off_cm,fastest_m_s,left_torn_joints,right_torn_joints,left_slipped_joints,right_slipped_joints,left_downs,right_downs,left_got_up,right_got_up,left_longest_down_s,right_longest_down_s,left_bone_shown,right_bone_shown,left_bone_shown_px,right_bone_shown_px,left_bone_in_wounds,right_bone_in_wounds,left_bone_shown_at_sides,right_bone_shown_at_sides,left_joints_folded,right_joints_folded,left_joint_folded_deg,right_joint_folded_deg,left_joint_folded_most,right_joint_folded_most,left_joints_folded_standing,right_joints_folded_standing,left_head_up_knocked_out_cm,right_head_up_knocked_out_cm,left_joints_overdriven,right_joints_overdriven";

/// What is written of each fighter's feet on the floor (`rp::FeetOnFloor`),
/// after the columns above, a column each for every fighter and foot
/// (`left_lead_slid_cm`): the steps the foot stood; the floor's push on it,
/// its grip, how hard its hold pushed it across, and its leg's share of the
/// push on the hips across, on average over those steps, in newtons; the
/// steps its hold pushed it as hard as its grip and past what a dry floor
/// holds, how much past on average then, in newtons, and the steps the two
/// together pushed it past that; the steps it stood while its fighter
/// punched, and of those, held past friction and pushed past it in all; and
/// how far it slid standing, in centimetres.
const FEET_COLUMNS: [&str; 13] = [
    "standing",
    "floor_push_n",
    "grip_n",
    "across_n",
    "hips_across_n",
    "at_grip",
    "past_friction",
    "past_friction_n",
    "past_friction_all",
    "punching",
    "past_friction_punching",
    "past_friction_all_punching",
    "slid_cm",
];

/// The feet's columns' names, in the order they are written.
fn feet_header() -> String {
    let mut names = Vec::new();
    for fighter in ["left", "right"] {
        for foot in ["lead", "rear"] {
            for column in FEET_COLUMNS {
                names.push(format!("{fighter}_{foot}_{column}"));
            }
        }
    }
    names.join(",")
}

/// Fight `fight`'s feet, as [`feet_header`] names the columns.
fn feet_fields(fight: &rp::SideFight) -> String {
    let mut fields = Vec::new();
    for feet in &fight.feet {
        for side in 0..2 {
            let (push, grip, across) = feet.averages(side);
            let hips = feet.hips_across[side] / f64::from(feet.standing[side].max(1));
            let past = feet.past_friction_n[side] / f64::from(feet.past_friction[side].max(1));
            fields.extend([
                feet.standing[side].to_string(),
                format!("{push:.1}"),
                format!("{grip:.1}"),
                format!("{across:.1}"),
                format!("{hips:.1}"),
                feet.at_grip[side].to_string(),
                feet.past_friction[side].to_string(),
                format!("{past:.1}"),
                feet.past_friction_all[side].to_string(),
                feet.punching[side].to_string(),
                feet.past_friction_punching[side].to_string(),
                feet.past_friction_all_punching[side].to_string(),
                format!("{:.2}", feet.slid_cm[side]),
            ]);
        }
    }
    fields.join(",")
}

/// Plays side-view fights `seed` to `seed + count - 1` one after another on
/// one thread, each [`SIDE_FIGHT_SECONDS`] long, with every phase of their
/// steps timed and the checks each fight makes after a step (bone through
/// the skin, knockouts, falls, heads off their poses), and prints and writes
/// where a step's time goes, slowest phase first (`--side-fights N
/// --phases`, `side_fight_phases.txt`).
pub(crate) fn time_side_fight_phases(count: usize, seed: u64, output_dir: &Path) {
    let materials = rp::scenarios::set_materials();
    let mut total = rp::PhaseTimes::default();
    let mut checks_ms = 0.0;
    let mut fight_lines = String::new();
    for seed in seed..seed + count as u64 {
        let (_, times, checks) =
            rp::play_side_fight_timed(seed, SIDE_FIGHT_SECONDS, materials.clone(), Some(now_ms));
        let steps = times.steps.max(1) as f64;
        fight_lines.push_str(&format!(
            "  {:<30} {:>7.3} {:>8.3} {:>7.3}\n",
            format!("seed {seed}"),
            times.total_ms / steps,
            times.slowest_step_ms,
            checks / steps
        ));
        checks_ms += checks;
        total.merge(&times);
    }
    let steps = total.steps.max(1) as f64;
    let mut report = format!(
        "{} steps of {count} random side-view fights, seeds {seed} to {}, {SIDE_FIGHT_SECONDS} s each, on one thread: {:.3} ms a step on average, {:.3} ms at most; the checks each fight makes after a step took {:.3} ms more\n\n",
        total.steps,
        seed + count as u64 - 1,
        total.total_ms / steps,
        total.slowest_step_ms,
        checks_ms / steps
    );
    report.push_str(&world_sizes(&rp::create_side_fighters(materials)));
    report.push_str(&phase_table(&total));
    report.push_str(&format!(
        "  {:<30} {:>7} {:>8} {:>7}\n",
        "fight", "ms/step", "slowest", "checks"
    ));
    report.push_str(&fight_lines);
    let path = output_dir.join("side_fight_phases.txt");
    fs::write(&path, &report).expect("write side fight phase times");
    print!("{report}");
    println!("wrote {}", path.display());
}

/// What the fighters' feet did on the floor over `fights`, played on
/// `materials`: each fighter's feet summed over the fights (the floor's push
/// against the grip the engine gave, how often a foot was pushed past what a
/// dry floor holds, how far it slid standing), and the fight a foot slid
/// farthest in.
fn feet_report(fights: &[rp::SideFight], materials: &rp::Materials) -> String {
    let mut report = format!(
        "\nThe feet on the floor while their fighters stood on them, over all {} fights (a shoe on a dry floor grips with about 0.6 of the floor's push; the engine gripped {}):\n",
        fights.len(),
        if materials.feet_grip_by_floor {
            "so, by the floor's push solved each pass"
        } else {
            "by the weight the hold on the hips gave back to each foot and its own leg's weight"
        }
    );
    for (body, fighter) in ["left", "right"].iter().enumerate() {
        let mut feet = rp::FeetOnFloor::default();
        for fight in fights {
            feet.add(&fight.feet[body]);
        }
        for line in feet.lines(fights.len()) {
            report.push_str(&format!("  the {fighter} fighter's {line}\n"));
        }
    }
    let farthest = fights
        .iter()
        .flat_map(|fight| {
            (0..2).flat_map(move |body| {
                (0..2).map(move |side| (fight.feet[body].slid_cm[side], fight.seed, body, side))
            })
        })
        .max_by(|x, y| x.0.total_cmp(&y.0));
    if let Some((slid, seed, body, side)) = farthest {
        report.push_str(&format!(
            "  the farthest a foot slid standing in a fight: {slid:.1} cm, the {} fighter's {} foot in fight {seed}\n",
            ["left", "right"][body],
            ["lead", "rear"][side]
        ));
    }
    report
}

/// Plays side-view fights `seed` to `seed + count - 1` on one thread, each
/// twice at once, a step of each in turn: once with the tools' settings and
/// once with `race` changed on top (`rp::race_side_fight`). Prints and writes
/// both ways' phase times side by side, how much faster the second way was,
/// and whether every fight stayed the same to the last bit
/// (`side_fight_race.txt`): the check for a change meant only to make the
/// solver faster, which holds on a busy machine, where runs one after
/// another are timed under different loads.
pub(crate) fn race_side_fights(
    count: usize,
    seed: u64,
    race: &[(String, String)],
    output_dir: &Path,
) {
    let a = rp::scenarios::set_materials();
    let mut b = a.clone();
    rp::apply_settings(&mut b, race).expect("race settings checked when given");
    let changed: Vec<String> = race
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    let mut totals = [rp::PhaseTimes::default(), rp::PhaseTimes::default()];
    let mut fight_lines = String::new();
    let mut parted = Vec::new();
    for seed in seed..seed + count as u64 {
        let (first, second, split) =
            rp::race_side_fight(seed, SIDE_FIGHT_SECONDS, a.clone(), b.clone(), now_ms);
        let per_step = |times: &rp::PhaseTimes| times.total_ms / times.steps.max(1) as f64;
        fight_lines.push_str(&format!(
            "  {:<12} {:>9.3} {:>9.3} {:>7.2}x  {}\n",
            format!("seed {seed}"),
            per_step(&first),
            per_step(&second),
            per_step(&first) / per_step(&second).max(f64::EPSILON),
            split.map_or("same".to_string(), |step| format!(
                "parted after step {step}"
            ))
        ));
        if let Some(step) = split {
            parted.push(format!("seed {seed} after step {step}"));
        }
        totals[0].merge(&first);
        totals[1].merge(&second);
    }
    let steps = totals[0].steps.max(1) as f64;
    let (before, after) = (totals[0].total_ms / steps, totals[1].total_ms / steps);
    let mut report = format!(
        "{count} random side-view fights, seeds {seed} to {}, {SIDE_FIGHT_SECONDS} s each, each played twice at once on one thread, a step of each in turn: as set, and with {}\n\n",
        seed + count as u64 - 1,
        changed.join(" ")
    );
    report.push_str(&format!(
        "  {:.3} ms a step as set, {:.3} ms with {}: {:.2}x as fast\n",
        before,
        after,
        changed.join(" "),
        before / after.max(f64::EPSILON)
    ));
    report.push_str(&if parted.is_empty() {
        "  Every fight stayed the same to the last bit: each step, every point and bone of the two worlds alike.\n\n".to_string()
    } else {
        format!(
            "  The two ways PARTED in {} of {count} fights: {}\n\n",
            parted.len(),
            parted.join("; ")
        )
    });
    report.push_str(&race_table(&totals[0], &totals[1]));
    report.push_str(&format!(
        "  {:<12} {:>9} {:>9} {:>8}\n",
        "fight", "as set", "changed", "faster"
    ));
    report.push_str(&fight_lines);
    let path = output_dir.join("side_fight_race.txt");
    fs::write(&path, &report).expect("write side fight race");
    print!("{report}");
    println!("wrote {}", path.display());
}

/// Two sets of phase times side by side, a phase to a line, the one that
/// took longest as set first: milliseconds a step each way and how many
/// times as fast the second was.
fn race_table(first: &rp::PhaseTimes, second: &rp::PhaseTimes) -> String {
    let (steps_a, steps_b) = (first.steps.max(1) as f64, second.steps.max(1) as f64);
    let mut phases = first.phases.clone();
    phases.sort_by(|x, y| y.total_ms.total_cmp(&x.total_ms));
    let mut table = format!(
        "  {:<30} {:>9} {:>9} {:>8}\n",
        "phase", "as set", "changed", "faster"
    );
    for phase in &phases {
        let other = second
            .phases
            .iter()
            .find(|other| other.name == phase.name)
            .map_or(0.0, |other| other.total_ms / steps_b);
        let mine = phase.total_ms / steps_a;
        table.push_str(&format!(
            "  {:<30} {:>9.3} {:>9.3} {:>7.2}x\n",
            phase.name,
            mine,
            other,
            mine / other.max(f64::EPSILON)
        ));
    }
    for phase in second
        .phases
        .iter()
        .filter(|phase| first.phases.iter().all(|other| other.name != phase.name))
    {
        table.push_str(&format!(
            "  {:<30} {:>9} {:>9.3}\n",
            phase.name,
            "-",
            phase.total_ms / steps_b
        ));
    }
    table.push('\n');
    table
}

/// How many of each thing the solver works through a pass two fighters hold
/// as a fight begins, and the bytes each takes: how much memory a step reads,
/// which bounds it when many fights run at once.
fn world_sizes(world: &rp::World) -> String {
    let line = |name: &str, count: usize, bytes: usize| {
        format!(
            "  {name:<30} {count:>7} x {bytes:>3} bytes = {:>6.0} KB\n",
            (count * bytes) as f64 / 1024.0
        )
    };
    let mut text = String::from("Two fighters as a fight begins:\n");
    text.push_str(&line(
        "points",
        world.points().len(),
        std::mem::size_of_val(&world.points()[0]),
    ));
    text.push_str(&line(
        "fibres",
        world.springs().len(),
        std::mem::size_of_val(&world.springs()[0]),
    ));
    text.push_str(&line(
        "fat ties",
        world.attachments().len(),
        std::mem::size_of_val(&world.attachments()[0]),
    ));
    text.push_str(&line(
        "triangles' areas",
        world.areas().len(),
        std::mem::size_of_val(&world.areas()[0]),
    ));
    text.push_str(&line(
        "muscle ties",
        world.bone_attachments().len(),
        std::mem::size_of_val(&world.bone_attachments()[0]),
    ));
    text.push_str(&line(
        "bones",
        world.bones().len(),
        std::mem::size_of_val(&world.bones()[0]),
    ));
    text.push('\n');
    text
}

/// Plays side-view fights `seed` to `seed + count - 1`, each
/// [`SIDE_FIGHT_SECONDS`] long, on all cores, writes them to
/// `side_fights.csv` in `output_dir`, and prints and writes what they did.
pub(crate) fn side_fights(count: usize, seed: u64, output_dir: &Path) {
    let started = Instant::now();
    let materials = rp::scenarios::set_materials();
    let seeds: Vec<u64> = (0..count as u64).map(|offset| seed + offset).collect();
    let next = AtomicUsize::new(0);
    let finished = Mutex::new(Vec::with_capacity(count));
    let workers = thread::available_parallelism().map_or(4, |workers| workers.get());
    thread::scope(|scope| {
        for _ in 0..workers.min(count) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(&seed) = seeds.get(index) else {
                    break;
                };
                let fight = rp::play_side_fight(seed, SIDE_FIGHT_SECONDS, materials.clone());
                finished.lock().expect("side fights").push((index, fight));
            });
        }
    });
    let mut fights = finished.into_inner().expect("side fights");
    fights.sort_by_key(|(index, _)| *index);
    let fights: Vec<rp::SideFight> = fights.into_iter().map(|(_, fight)| fight).collect();
    // Joints are named from a world built as the fights' were.
    let world = rp::create_side_fighters(materials.clone());
    let names = |joints: &[usize]| {
        joints
            .iter()
            .map(|&joint| joint_name(&world, joint))
            .collect::<Vec<_>>()
            .join("; ")
    };

    let csv_path = output_dir.join(SIDE_FIGHTS_FILE);
    let mut csv = BufWriter::new(File::create(&csv_path).expect("create side fights CSV"));
    writeln!(
        csv,
        "# settings: {}\n# trying: {}\n# seed: {seed}\n# seconds: {SIDE_FIGHT_SECONDS}\n{SIDE_FIGHTS_HEADER},{}",
        rp::scenarios::settings_used().join(" "),
        env::var("RP_TRY").unwrap_or_default(),
        feet_header(),
    )
    .expect("write side fights CSV");
    for (index, fight) in fights.iter().enumerate() {
        let out = |step: Option<usize>| step.map_or(String::new(), |step| step.to_string());
        let head_up = |up: Option<f64>| up.map_or(String::new(), |up| format!("{:.0}", up * 100.0));
        writeln!(
            csv,
            "{index},{},{SIDE_FIGHT_SECONDS},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.1},{:.1},{:.2},\"{}\",\"{}\",\"{}\",\"{}\",{},{},{},{},{:.2},{:.2},{},{},{:.1},{:.1},{},{},{},{},{},{},{:.1},{:.1},\"{}\",\"{}\",{},{},{},{},{},{},{}",
            fight.seed,
            fight.torn_joints[0].len(),
            fight.torn_joints[1].len(),
            fight.slipped_joints[0].len(),
            fight.slipped_joints[1].len(),
            fight.bones_broken[0],
            fight.bones_broken[1],
            fight.skin_torn[0],
            fight.skin_torn[1],
            fight.muscle_torn,
            out(fight.knocked_out[0]),
            out(fight.knocked_out[1]),
            u8::from(fight.fell[0]),
            u8::from(fight.fell[1]),
            fight.head_off[0] * 100.0,
            fight.head_off[1] * 100.0,
            fight.fastest,
            names(&fight.torn_joints[0]),
            names(&fight.torn_joints[1]),
            names(&fight.slipped_joints[0]),
            names(&fight.slipped_joints[1]),
            fight.downs[0],
            fight.downs[1],
            fight.got_up[0],
            fight.got_up[1],
            fight.longest_down[0],
            fight.longest_down[1],
            fight.bone_shown[0],
            fight.bone_shown[1],
            fight.bone_shown_px[0],
            fight.bone_shown_px[1],
            fight.bone_in_wounds[0],
            fight.bone_in_wounds[1],
            fight.bone_shown_at_sides[0],
            fight.bone_shown_at_sides[1],
            fight.joints_folded[0],
            fight.joints_folded[1],
            fight.joint_folded_deg[0],
            fight.joint_folded_deg[1],
            fight.joint_folded_most[0].map_or(String::new(), |joint| joint_name(&world, joint)),
            fight.joint_folded_most[1].map_or(String::new(), |joint| joint_name(&world, joint)),
            fight.joints_folded_standing[0],
            fight.joints_folded_standing[1],
            head_up(fight.head_up_knocked_out[0]),
            head_up(fight.head_up_knocked_out[1]),
            fight.joints_overdriven[0],
            fight.joints_overdriven[1],
            feet_fields(fight),
        )
        .expect("write side fights CSV");
    }
    drop(csv);

    let mut report = format!(
        "{count} random side-view fights, seeds {seed} to {}, {SIDE_FIGHT_SECONDS} s each: both fighters make a move about four times a second, drawn at random (the engine's print_random_fights; replay one there with RP_SEED=N).\n\n",
        seed + count as u64 - 1
    );
    for fight in &fights {
        let mut line = format!(
            "seed {}: joints torn {}, slipped {}, bones broken {}, skin torn {}, muscle torn {}",
            fight.seed,
            fight.torn_joints[0].len() + fight.torn_joints[1].len(),
            fight.slipped_joints[0].len() + fight.slipped_joints[1].len(),
            fight.bones_broken[0] + fight.bones_broken[1],
            fight.skin_torn[0] + fight.skin_torn[1],
            fight.muscle_torn
        );
        for (body, side) in ["left", "right"].iter().enumerate() {
            if let Some(step) = fight.knocked_out[body] {
                line.push_str(&format!("; the {side} fighter knocked out on step {step}"));
            }
            if fight.fell[body] {
                line.push_str(&format!("; the {side} fighter fell with no knockout"));
            }
            if fight.downs[body] > 0 {
                line.push_str(&format!(
                    "; the {side} fighter went down {} times, got up {}, down {:.1} s at the longest",
                    fight.downs[body], fight.got_up[body], fight.longest_down[body]
                ));
            }
            if fight.bone_shown[body] > 0 {
                line.push_str(&format!(
                    "; the {side} fighter's bone showed through whole skin on {} steps, {:.0} px out at most",
                    fight.bone_shown[body], fight.bone_shown_px[body]
                ));
            }
            if fight.bone_in_wounds[body] > 0 {
                line.push_str(&format!(
                    "; the {side} fighter's bone showed in a wound on {} steps",
                    fight.bone_in_wounds[body]
                ));
            }
            if fight.bone_shown_at_sides[body] > 0 {
                line.push_str(&format!(
                    "; the {side} fighter's bone showed near the window's side on {} steps",
                    fight.bone_shown_at_sides[body]
                ));
            }
            if let Some(up) = fight.head_up_knocked_out[body] {
                line.push_str(&format!(
                    "; the {side} fighter's head {:.0} cm up {} s after its knockout",
                    up * 100.0,
                    rp::LIES_AFTER_SECONDS
                ));
            }
            if fight.joints_folded[body] > 0 {
                line.push_str(&format!(
                    "; down, a joint of the {side} fighter ({}) stood folded {:.0} degrees or more past its range on {} steps, {:.0} at the most",
                    fight.joint_folded_most[body]
                        .map_or(String::new(), |joint| joint_name(&world, joint)),
                    rp::JOINT_FOLDS_DEG,
                    fight.joints_folded[body],
                    fight.joint_folded_deg[body]
                ));
            }
        }
        report.push_str(&line);
        report.push('\n');
    }
    let count_of =
        |test: &dyn Fn(&rp::SideFight) -> bool| fights.iter().filter(|f| test(f)).count();
    // How high each knocked-out fighter's head stood a while after, in
    // centimetres.
    let heads_up: Vec<f64> = fights
        .iter()
        .flat_map(|fight| fight.head_up_knocked_out)
        .flatten()
        .map(|up| up * 100.0)
        .collect();
    report.push_str(&format!(
        "\nIn all: {} fights tore or put out a joint, {} broke a bone, {} tore skin or muscle, {} knocked a fighter out, {} had a fighter fall with no knockout; fighters went down {} times and got up {}; heads got {:.0} cm from their poses at the median; bone showed {} px or more through whole skin in {} fights, on {} steps (and in wounds on {} more, and near the window's sides, which the game's ring keeps fighters from, on {} more); a joint of a fighter down stood folded {:.0} degrees or more past its range in {} fights, on {} steps, {:.0} degrees at the most (and of a fighter on its feet on {} steps; by its own muscles, as a rear ankle is on the ball of its foot, on {} steps); {} s after a knockout {} of {} fighters' heads were still more than {:.0} cm up, {:.0} cm at the median.\n",
        count_of(&|f| f.torn_joints.iter().chain(&f.slipped_joints).any(|joints| !joints.is_empty())),
        count_of(&|f| f.bones_broken.iter().sum::<i32>() > 0),
        count_of(&|f| f.skin_torn.iter().sum::<i32>() + f.muscle_torn > 0),
        count_of(&|f| f.knocked_out.iter().any(Option::is_some)),
        count_of(&|f| f.fell.iter().any(|&fell| fell)),
        fights.iter().map(|f| f.downs.iter().sum::<u32>()).sum::<u32>(),
        fights.iter().map(|f| f.got_up.iter().sum::<u32>()).sum::<u32>(),
        diff::median(
            fights
                .iter()
                .flat_map(|fight| fight.head_off.map(|off| off * 100.0))
                .collect()
        ),
        rp::BONE_SHOWS_PX,
        count_of(&|f| f.bone_shown.iter().sum::<u32>() > 0),
        fights.iter().map(|f| f.bone_shown.iter().sum::<u32>()).sum::<u32>(),
        fights.iter().map(|f| f.bone_in_wounds.iter().sum::<u32>()).sum::<u32>(),
        fights.iter().map(|f| f.bone_shown_at_sides.iter().sum::<u32>()).sum::<u32>(),
        rp::JOINT_FOLDS_DEG,
        count_of(&|f| f.joints_folded.iter().sum::<u32>() > 0),
        fights.iter().map(|f| f.joints_folded.iter().sum::<u32>()).sum::<u32>(),
        fights
            .iter()
            .flat_map(|fight| fight.joint_folded_deg)
            .fold(0.0, f64::max),
        fights.iter().map(|f| f.joints_folded_standing.iter().sum::<u32>()).sum::<u32>(),
        fights.iter().map(|f| f.joints_overdriven.iter().sum::<u32>()).sum::<u32>(),
        rp::LIES_AFTER_SECONDS,
        heads_up.iter().filter(|&&up| up > HEAD_PROPPED_CM).count(),
        heads_up.len(),
        HEAD_PROPPED_CM,
        diff::median(heads_up.clone()),
    ));
    report.push_str(&feet_report(&fights, &materials));
    let report_path = output_dir.join("side_fights_report.txt");
    fs::write(&report_path, &report).expect("write side fights report");
    print!("{report}");
    println!(
        "wrote {} and {} in {:.1} s",
        csv_path.display(),
        report_path.display(),
        started.elapsed().as_secs_f64()
    );
}
