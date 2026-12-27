use std::path::Path;

use super::*;

/// Moments of the real MuJoCo (`export_skeleton.py`): what each step starts
/// from and what it made of it.
struct Moments {
    wide: usize,
    numbers: Vec<f64>,
}

impl Moments {
    fn read(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let whole = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let wide = whole(4);
        let numbers = bytes[8..]
            .chunks_exact(8)
            .map(|eight| f64::from_le_bytes(eight.try_into().unwrap()))
            .collect();
        Some(Self { wide, numbers })
    }
}

/// Hands out a moment's numbers in the order they were written.
struct Take<'a>(&'a [f64]);

impl<'a> Take<'a> {
    fn next(&mut self, count: usize) -> &'a [f64] {
        let (taken, rest) = self.0.split_at(count);
        self.0 = rest;
        taken
    }
}

fn two(model: Model) -> Skeletons {
    let places = [
        (model.links[0].at[0], 1.0),
        (model.links[0].at[0] + model.apart, -1.0),
    ];
    Skeletons::new(model, &places)
}

/// Sets both fighters' arms to touch as they do beside their fighter or while
/// they punch.
fn set_arms(skeletons: &mut Skeletons, striking: &[f64]) {
    const BESIDE: [u32; 2] = [0, 1];
    const STRIKING: [[u32; 2]; 2] = [[8, 49], [64, 7]];
    let arms = [
        ["bone24", "bone25", "bone26"],
        ["bone31", "bone32", "bone33"],
    ];
    for (f, fighter) in skeletons.fighters.iter_mut().enumerate() {
        for (a, arm) in arms.iter().enumerate() {
            for (shape, bits) in fighter.model.shapes.iter().zip(&mut fighter.bits) {
                if arm.contains(&shape.name.as_str()) {
                    *bits = if striking[f * 2 + a] > 0.5 {
                        STRIKING[f]
                    } else {
                        BESIDE
                    };
                }
            }
        }
    }
}

/// Forty moments of two fighters standing, punching, falling and lying on each
/// other end a step as fast as the real MuJoCo ends it
/// (`export_skeleton.py --keep`), on the body the game's fighters have.
#[test]
fn steps_as_mujoco_does() {
    let model = Model::read(include_str!("../trained/skeleton.txt"));
    let bytes = include_bytes!("moments.bin");
    let whole = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let (rows, wide) = (whole(0), whole(4));
    let numbers: Vec<f64> = bytes[8..]
        .chunks_exact(8)
        .map(|eight| f64::from_le_bytes(eight.try_into().unwrap()))
        .collect();
    assert_eq!(numbers.len(), rows * wide);
    let (joints, muscles, switching) = (model.joints.len(), model.muscles.len(), model.switching);
    let mut skeletons = two(model);
    let (mut touched_floor, mut touched_other) = (0, 0);
    for (row, moment) in numbers.chunks_exact(wide).enumerate() {
        let mut take = Take(moment);
        set_arms(&mut skeletons, take.next(4));
        let (at, speed) = (take.next(2 * joints), take.next(2 * joints));
        let (switched, told) = (take.next(2 * switching), take.next(2 * muscles));
        for (f, fighter) in skeletons.fighters.iter_mut().enumerate() {
            let mine = f * joints..(f + 1) * joints;
            fighter.at.copy_from_slice(&at[mine.clone()]);
            fighter.speed.copy_from_slice(&speed[mine]);
            fighter
                .switched
                .copy_from_slice(&switched[f * switching..(f + 1) * switching]);
            fighter
                .told
                .copy_from_slice(&told[f * muscles..(f + 1) * muscles]);
        }
        skeletons.step();
        let theirs = take.next(2 * joints);
        for (f, fighter) in skeletons.fighters.iter().enumerate() {
            for (j, mine) in fighter.speed.iter().enumerate() {
                let off = (mine - theirs[f * joints + j]).abs();
                let name = &fighter.model.joints[j].name;
                assert!(
                    off < 1e-6,
                    "moment {row}: {name} of fighter {f} off by {off:.1e} rad/s"
                );
            }
        }
        touched_floor += usize::from(skeletons.contacts.iter().any(|one| one.from.is_none()));
        touched_other += usize::from(skeletons.contacts.iter().any(|one| one.from.is_some()));
    }
    // They meet the floor and each other, or the moments show little.
    assert!(
        touched_floor > rows / 2 && touched_other > rows / 10,
        "{touched_floor}, {touched_other}"
    );
}

/// A push on a bone moves all that is jointed to it, and `Fighter::gives` says by how
/// much: the place pushed gains that speed over the step, on a hand, a forearm and a
/// skull, along the bone and across it. A fighter's hand weighs half a kilogram, and
/// bears a push as three to six do.
#[test]
fn a_push_moves_a_bone_with_all_that_is_behind_it() {
    let model = Model::read(include_str!("../trained/skeleton.txt"));
    let mut skeletons = Skeletons::new(model, &[(0.0, -1.0)]);
    // In the air, so that nothing bears the push but the fighter.
    skeletons.fighters[0].at[1] += 1.0;
    skeletons.place();
    skeletons.begin();
    const NEWTON_SECONDS: f64 = 0.01;
    for name in ["bone26", "bone25", "bone10"] {
        let shape = skeletons.fighters[0]
            .model
            .shapes
            .iter()
            .find(|shape| shape.name == name);
        let (link, on) = shape.map(|shape| (shape.link, shape.ends[1])).expect(name);
        for way in [[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8]] {
            let mut after = |push: f64| {
                let fighter = &mut skeletons.fighters[0];
                let at = fighter.place_on(link, on);
                fighter.pushed.fill(0.0);
                fighter.push_at(link, at, scale(way, push / fighter.model.step));
                skeletons.solve();
                let fighter = &mut skeletons.fighters[0];
                fighter.lay_ahead();
                let gives = fighter.gives(link, at, way);
                (dot(fighter.place_ahead(link, on), way), gives)
            };
            let ((still, gives), (pushed, _)) = (after(0.0), after(NEWTON_SECONDS));
            let step = skeletons.fighters[0].model.step;
            let gained = (pushed - still) / step / NEWTON_SECONDS;
            println!("{name} pushed {way:?}: {gained:.4} m/s for each N s, told {gives:.4}");
            assert!(
                (gained / gives - 1.0).abs() < 0.02,
                "{name} pushed {way:?} gained {gained:.4} m/s for each newton second, not {gives:.4}"
            );
        }
    }
}

/// How deep, in millimetres, the deepest shape of a fighter but its light toes
/// goes into the floor that comes down on it at `speed` m/s, its lowest `off` metres
/// over it to begin with: with a floor that stops it ahead (`Model::stops_ahead`), or as MuJoCo's.
fn deepest_in_the_floor(ahead: bool, speed: f64, off: f64) -> f64 {
    let mut model = Model::read(include_str!("../trained/skeleton.txt"));
    model.stops_ahead = ahead;
    let mut skeletons = Skeletons::new(model, &[(0.0, 1.0)]);
    let lowest = |skeletons: &Skeletons| {
        let fighter = &skeletons.fighters[0];
        (fighter.model.shapes.iter())
            .filter(|shape| !shape.name.ends_with("_2"))
            .flat_map(|shape| {
                shape
                    .ends
                    .map(|end| fighter.place_on(shape.link, end)[1] - shape.round)
            })
            .fold(f64::INFINITY, f64::min)
    };
    // The root's slide up and down.
    let down = lowest(&skeletons) - off;
    skeletons.fighters[0].at[1] -= down;
    skeletons.fighters[0].speed[1] = -speed;
    skeletons.place();
    assert!((lowest(&skeletons) - off).abs() < 1e-9);
    let mut deepest = 0.0f64;
    for _ in 0..12 {
        skeletons.step();
        skeletons.place();
        deepest = deepest.max(-lowest(&skeletons));
    }
    1000.0 * deepest
}

/// The floor stops a foot at its surface: a fighter that comes down on its feet
/// with its whole weight goes into it as far as the floor gives under that, half as
/// far as MuJoCo has it, whose contacts begin once two shapes overlap, so that a
/// foot goes on for a step first (12 mm against 6 at 2 m/s, 19 against 6 at 4).
#[test]
fn the_floor_stops_a_foot_before_it_goes_in() {
    for (speed, off) in [(1.0, 0.001), (2.0, 0.002), (4.0, 0.005)] {
        let (ahead, mujoco) = (
            deepest_in_the_floor(true, speed, off),
            deepest_in_the_floor(false, speed, off),
        );
        println!("{speed} m/s: {ahead:.2} mm, as MuJoCo {mujoco:.2}");
        assert!(
            ahead < 0.65 * mujoco,
            "coming down at {speed} m/s it went {ahead:.1} mm in, and {mujoco:.1} as MuJoCo has it"
        );
    }
}

/// How fast, in rad/s, a head thrown back at `thrown` springs forward in the next
/// tenth of a second, its muscles able to change their pull by all of it only
/// in 0.08 s: with muscles that answer within the step (`Answer`), or held to
/// that narrow strength as MuJoCo holds a muscle to its own.
fn springs_forward(answering: bool, thrown: f64) -> f64 {
    let mut model = Model::read(include_str!("../trained/skeleton.txt"));
    let head = model.joint("head");
    for joint in [head, model.joint("neck")] {
        model.joints[joint].armature = 0.0;
    }
    let change = 50.0 * model.step / 0.08;
    let mine: Vec<usize> = (0..model.muscles.len())
        .filter(|&muscle| model.muscles[muscle].pulls == Pulls::Joint(head))
        .collect();
    // The shoulders held where they are, as their muscles hold them in a fight
    // (`simulation::shoulder_muscles`): hanging on nothing, the arms left the chest so
    // light that the softest throw turned out the other way.
    let shoulders = ["lead", "rear"].map(|side| {
        let slide = model.joint(&format!("{side}_shoulder_seat"));
        (model.muscle(&format!("{side}_shoulder_seat_drive")), slide)
    });
    let mut skeletons = Skeletons::new(model, &[(0.0, 1.0)]);
    skeletons.fighters[0].speed[head] = -thrown;
    let (mut given, mut fastest) = (0.0, 0.0f64);
    for _ in 0..24 {
        let fighter = &mut skeletons.fighters[0];
        for &(muscle, slide) in &shoulders {
            let push = -20000.0 * fighter.at[slide] - 500.0 * fighter.speed[slide];
            fighter.told[muscle] = push.clamp(-470.0, 510.0);
        }
        let within = [given - change, given + change];
        if answering {
            fighter.answers[head] = Some(Answer {
                stiffness: 200.0,
                damping: 10.0,
                aim: [0.0; 2],
                within,
            });
            for &muscle in &mine {
                fighter.gains[muscle] = [[0.0; 3]; 2];
            }
            fighter.strength[head] = None;
        } else {
            fighter.strength[head] = Some(within);
        }
        skeletons.step();
        let fighter = &skeletons.fighters[0];
        let now = fighter.muscles[head] + fighter.answered[head][0];
        assert!(
            (now - given).abs() <= change * 1.000001,
            "the pull went from {given:.2} to {now:.2} N m in a step"
        );
        given = now;
        fastest = fastest.max(fighter.speed[head]);
    }
    fastest
}

/// Muscles that build force slowly stop pulling a head forward in time. Held as
/// MuJoCo holds them, by the speed the step began with, they turned round a
/// step late, and the head sprang forward faster than it had been thrown back.
/// Judged over throws from soft to a knockout's: how much a step late costs
/// hangs on where in its swing the head is, and on one throw alone, at 30
/// rad/s, a head 7% harder to turn (2026-12-25) moved the share from 0.77 to
/// 0.89. On average it was 0.71 on the head before and 0.81 on that one; with
/// the fault it is 1.
#[test]
fn slow_muscles_brake_in_time() {
    let thrown = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0];
    let shares = thrown.map(|thrown| {
        let (answering, held) = (springs_forward(true, thrown), springs_forward(false, thrown));
        assert!(
            answering < held,
            "thrown back at {thrown}, it sprang forward at {answering:.1} rad/s, and at {held:.1} held as MuJoCo holds them"
        );
        answering / held
    });
    let average = shares.iter().sum::<f64>() / shares.len() as f64;
    assert!(
        average < 0.9,
        "it sprang forward {average:.2} times as fast as held as MuJoCo holds them: {shares:.2?}"
    );
}

/// How easily each bone and joint is moved comes out as MuJoCo's compiler has it,
/// which `skeleton.txt` holds: what a broken skeleton's new parts get.
#[test]
fn bones_are_as_easily_moved_as_mujoco_has_them() {
    let read = Model::read(include_str!("../trained/skeleton.txt"));
    let mut ours = read.clone();
    ours.measure_give();
    let off = |mine: f64, theirs: f64| (mine / theirs - 1.0).abs();
    for (index, (mine, theirs)) in ours.links.iter().zip(&read.links).enumerate() {
        for (mine, theirs) in mine.give.into_iter().zip(theirs.give) {
            assert!(
                off(mine, theirs) < 1e-6,
                "bone {index}: {mine} for {theirs}"
            );
        }
    }
    for (mine, theirs) in ours.joints.iter().zip(&read.joints) {
        let (mine, theirs, name) = (mine.give, theirs.give, &theirs.name);
        assert!(off(mine, theirs) < 1e-6, "{name}: {mine} for {theirs}");
    }
}

/// The bone `name` belongs to: the one the joint of that name turns.
fn turned_by(model: &Model, name: &str) -> usize {
    model.joints[model.joint(name)].link
}

/// Where the middle of all of a fighter's mass is.
fn middle_of(fighter: &Fighter) -> Vec2 {
    let links = fighter.model.links.iter().enumerate();
    let (mass, moment) = links.fold((0.0, [0.0; 2]), |(mass, moment), (index, link)| {
        let at = fighter.place_on(index, link.centre);
        (mass + link.mass, add(moment, scale(at, link.mass)))
    });
    scale(moment, 1.0 / mass)
}

/// A fighter's skeleton in the air, turning a little, whose forearm broke a
/// third of the way down and whose hip came out of place.
fn hurt_in_the_air() -> Skeletons {
    let model = Model::read(include_str!("../trained/skeleton.txt"));
    let mut skeletons = Skeletons::new(model, &[(0.0, 1.0)]);
    let fighter = &mut skeletons.fighters[0];
    fighter.at[1] += 2.0;
    for (j, speed) in fighter.speed.iter_mut().enumerate().skip(2) {
        *speed = if j % 3 == 0 { 1.5 } else { -1.0 };
    }
    for name in ["lead_elbow", "lead_hip"] {
        let joint = fighter.model.joint(name);
        fighter.speed[joint] = 6.0;
    }
    fighter.settle_places();
    let room = Room {
        slide: 0.015,
        turn: [-0.7, 0.7],
        slide_damping: 20.0,
        turn_damping: 0.1,
    };
    let mut model = (*fighter.model).clone();
    let (forearm, hand) = (
        turned_by(&model, "lead_elbow"),
        turned_by(&model, "lead_wrist"),
    );
    let to_hand = model.links[hand].at;
    let crack = scale(to_hand, 0.33);
    let whole = &model.links[forearm];
    let weights = [0.33, 0.67].map(|share| Weight {
        mass: whole.mass * share,
        centre: whole.centre,
        turning: whole.turning * share,
    });
    let along = scale(to_hand, 1.0 / dot(to_hand, to_hand).sqrt());
    let (_, moved, taken) = model.part_link(forearm, (crack, along), &[hand], &room, weights);
    fighter.go_on_as(model, &moved, &taken);
    let mut model = (*fighter.model).clone();
    let thigh = turned_by(&model, "lead_hip");
    let moved = model.loosen_link(thigh, [0.0, 1.0], &room, &fighter.at);
    fighter.go_on_as(model, &moved, &[]);
    skeletons
}

/// A bone broken in two and a joint out of place leave every bone where it was,
/// the hand still on the arm, and nothing pushes the body from nowhere: in the
/// air its middle falls as any thing does, and its pieces stay within the room
/// they have.
#[test]
fn a_broken_skeleton_holds_together_and_falls_as_one() {
    let model = Model::read(include_str!("../trained/skeleton.txt"));
    let whole = Skeletons::new(model, &[(0.0, 1.0)]);
    let mut skeletons = hurt_in_the_air();
    let fighter = &skeletons.fighters[0];
    assert_eq!(
        fighter.model.links.len(),
        whole.fighters[0].model.links.len() + 1
    );
    // Three joints for the break, and the hip's second slide.
    assert_eq!(
        fighter.model.joints.len(),
        whole.fighters[0].model.joints.len() + 4
    );
    for name in ["lead_wrist", "head", "rear_ankle", "lead_knee"] {
        let place = |fighter: &Fighter| {
            let link = turned_by(&fighter.model, name);
            fighter.place_on(link, [0.0; 2])
        };
        let off = sub(place(fighter), add(place(&whole.fighters[0]), [0.0, 2.0]));
        assert!(dot(off, off).sqrt() < 1e-9, "{name} lies {off:?} off");
    }
    let (step, gravity) = (fighter.model.step, fighter.model.gravity);
    let mut middles = vec![middle_of(fighter)];
    let mut turned = 0.0f64;
    for _ in 0..100 {
        skeletons.step();
        skeletons.place();
        let fighter = &skeletons.fighters[0];
        middles.push(middle_of(fighter));
        for (joint, at) in fighter.model.joints.iter().zip(&fighter.at) {
            let Some([low, high]) = joint.range else {
                continue;
            };
            if joint.name.starts_with("slide") || joint.name.starts_with("break") {
                // Metres, or radians.
                let past = (low - at).max(at - high);
                let most = if joint.way == Way::Turn { 0.1 } else { 0.01 };
                assert!(past < most, "{} is {past:.3} past its room", joint.name);
            }
            if joint.name.starts_with("break") {
                turned = turned.max(at.abs());
            }
        }
    }
    assert!(turned > 0.1, "the broken forearm bent by {turned:.2} rad");
    // How hard its middle is pushed, over all these steps, across and up.
    let long = step * (middles.len() - 2) as f64;
    let speed = |from: usize| scale(sub(middles[from + 1], middles[from]), 1.0 / step);
    let pushed = scale(sub(speed(middles.len() - 2), speed(0)), 1.0 / long);
    println!("its middle falls at {pushed:.3?} m/s2");
    assert!(
        pushed[0].abs() < 0.1 && (pushed[1] + gravity).abs() < 0.1,
        "its middle is pushed at {pushed:.2?} m/s2"
    );
}

/// `cargo test --release --lib print_against_mujoco -- --ignored --nocapture`:
/// each moment `export_skeleton.py` wrote, stepped here, and how far every
/// part of the step lies from the real MuJoCo's.
#[test]
#[ignore = "reads output/skeleton, written by tools/motion/mujoco/export_skeleton.py"]
fn print_against_mujoco() {
    let dir = std::env::var_os("RP_SKELETON").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("output/skeleton"),
        std::path::PathBuf::from,
    );
    let model = Model::read(
        &std::fs::read_to_string(dir.join("skeleton.txt")).expect("output/skeleton/skeleton.txt"),
    );
    let moments = Moments::read(&dir.join("steps.bin")).expect("output/skeleton/steps.bin");
    let (joints, muscles, switching) = (model.joints.len(), model.muscles.len(), model.switching);
    let mut skeletons = two(model);
    let names = [
        "bias", "smooth", "gained", "held", "speed", "place", "switched",
    ];
    let mut worst = vec![(0.0f64, 0usize, 0usize); names.len()];
    let mut middle: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    let (mut wrong_contacts, mut turns, mut most_turns) = (0, 0, 0);
    let steps = moments.numbers.len() / moments.wide;
    for (step, moment) in moments.numbers.chunks_exact(moments.wide).enumerate() {
        let mut take = Take(moment);
        set_arms(&mut skeletons, take.next(4));
        let (at, speed) = (take.next(2 * joints), take.next(2 * joints));
        let (switched, told, warm) = (
            take.next(2 * switching),
            take.next(2 * muscles),
            take.next(2 * joints),
        );
        for (f, fighter) in skeletons.fighters.iter_mut().enumerate() {
            fighter
                .at
                .copy_from_slice(&at[f * joints..(f + 1) * joints]);
            fighter
                .speed
                .copy_from_slice(&speed[f * joints..(f + 1) * joints]);
            fighter
                .switched
                .copy_from_slice(&switched[f * switching..(f + 1) * switching]);
            fighter
                .told
                .copy_from_slice(&told[f * muscles..(f + 1) * muscles]);
            fighter
                .gained
                .copy_from_slice(&warm[f * joints..(f + 1) * joints]);
        }
        let began = (at, speed);
        skeletons.step();
        turns += skeletons.solver.turns;
        most_turns = most_turns.max(skeletons.solver.turns);
        let (at, speed, switched) = (
            take.next(2 * joints),
            take.next(2 * joints),
            take.next(2 * switching),
        );
        let (gained, bias) = (take.next(2 * joints), take.next(2 * joints));
        let (smooth, held) = (take.next(2 * joints), take.next(2 * joints));
        let counts = take.next(2);
        if std::env::var_os("RP_WHY").is_some() {
            let mine: Vec<Vec<f64>> = skeletons
                .fighters
                .iter()
                .map(|fighter| fighter.gained.clone())
                .collect();
            let off = (0..2 * joints)
                .map(|j| (mine[j / joints][j % joints] - gained[j]).abs())
                .fold(0.0, f64::max);
            if off > 1e-3 {
                let together = skeletons
                    .contacts
                    .iter()
                    .any(|contact| contact.from.is_some());
                let mut costs = [0.0; 2];
                for (k, cost) in costs.iter_mut().enumerate() {
                    for (f, fighter) in skeletons.fighters.iter_mut().enumerate() {
                        fighter.gained.copy_from_slice(if k == 0 {
                            &mine[f]
                        } else {
                            &gained[f * joints..(f + 1) * joints]
                        });
                        fighter
                            .at
                            .copy_from_slice(&began.0[f * joints..(f + 1) * joints]);
                        fighter
                            .speed
                            .copy_from_slice(&began.1[f * joints..(f + 1) * joints]);
                    }
                    *cost = skeletons
                        .solver
                        .cost_of(&skeletons.fighters, &skeletons.contacts);
                }
                if std::env::var("RP_WHY").is_ok_and(|asked| asked == step.to_string()) {
                    for line in skeletons
                        .solver
                        .told_of(&skeletons.fighters, &skeletons.contacts)
                    {
                        println!("{line}");
                    }
                }
                println!(
                    "step {step}: off {off:.2e}, touching {together}, {} contacts, turns {}, cost here {:.9e}, of MuJoCo's answer {:.9e}",
                    counts[0], skeletons.solver.turns, costs[0], costs[1]
                );
            }
        }
        if skeletons.contacts.len() != counts[0] as usize {
            wrong_contacts += 1;
        }
        for (part, theirs) in [bias, smooth, gained, held, speed, at, switched]
            .into_iter()
            .enumerate()
        {
            let mut most = 0.0f64;
            for (f, fighter) in skeletons.fighters.iter().enumerate() {
                let mine: &[f64] = match part {
                    0 => &fighter.bears,
                    1 => &fighter.smooth,
                    2 => &fighter.gained,
                    3 => &fighter.held,
                    4 => &fighter.speed,
                    5 => &fighter.at,
                    _ => &fighter.switched,
                };
                for (j, mine) in mine.iter().enumerate() {
                    let off = (mine - theirs[f * mine_len(part, joints, switching) + j]).abs();
                    most = most.max(off);
                    if off > worst[part].0 || off.is_nan() {
                        worst[part] = (off, step, f * 1000 + j);
                    }
                }
            }
            middle[part].push(most);
        }
    }
    println!("{steps} steps; contacts counted otherwise in {wrong_contacts}; turns of the solver {:.1} on average, {most_turns} at most", turns as f64 / steps as f64);
    for ((name, (most, step, at)), mut middle) in names.iter().zip(worst).zip(middle) {
        middle.sort_by(f64::total_cmp);
        println!(
            "{name:9} off by {:9.2e} in the middle step, {:9.2e} in 95 of 100, {most:9.2e} at most (step {step}, fighter {}, {})",
            middle[steps / 2],
            middle[steps * 95 / 100],
            at / 1000,
            skeletons.fighters[0].model.joints.get(at % 1000).map_or("-", |joint| joint.name.as_str()),
        );
    }
}

fn mine_len(part: usize, joints: usize, switching: usize) -> usize {
    if part == 6 {
        switching
    } else {
        joints
    }
}

/// `cargo test --release --lib print_runs_against_mujoco -- --ignored --nocapture`:
/// whole runs of the real MuJoCo (`export_skeleton.py --every 1`) played here
/// from the same start by the same commands, how far the two part, and what a
/// step costs.
#[test]
#[ignore = "reads output/skeleton_runs, written by tools/motion/mujoco/export_skeleton.py --every 1"]
fn print_runs_against_mujoco() {
    let dir = std::env::var_os("RP_SKELETON_RUNS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("output/skeleton_runs"),
        std::path::PathBuf::from,
    );
    let model = Model::read(
        &std::fs::read_to_string(dir.join("skeleton.txt"))
            .expect("output/skeleton_runs/skeleton.txt"),
    );
    let moments = Moments::read(&dir.join("steps.bin")).expect("output/skeleton_runs/steps.bin");
    let (joints, muscles, switching) = (model.joints.len(), model.muscles.len(), model.switching);
    let step_seconds = model.step;
    let mut skeletons = two(model);
    let mut before: Option<Vec<f64>> = None;
    let (mut run, mut step) = (0, 0);
    // Steps with the two apart, then touching: how many, and their time.
    let mut spent = [(0u32, std::time::Duration::ZERO); 2];
    for moment in moments.numbers.chunks_exact(moments.wide) {
        let mut take = Take(moment);
        set_arms(&mut skeletons, take.next(4));
        let (at, speed) = (take.next(2 * joints), take.next(2 * joints));
        let (switched, told, warm) = (
            take.next(2 * switching),
            take.next(2 * muscles),
            take.next(2 * joints),
        );
        let begins = before.as_ref().map_or(true, |before| before[..] != *at);
        if begins {
            run += 1;
            step = 0;
        }
        for (f, fighter) in skeletons.fighters.iter_mut().enumerate() {
            if begins {
                fighter
                    .at
                    .copy_from_slice(&at[f * joints..(f + 1) * joints]);
                fighter
                    .speed
                    .copy_from_slice(&speed[f * joints..(f + 1) * joints]);
                fighter
                    .switched
                    .copy_from_slice(&switched[f * switching..(f + 1) * switching]);
                fighter
                    .gained
                    .copy_from_slice(&warm[f * joints..(f + 1) * joints]);
            }
            fighter
                .told
                .copy_from_slice(&told[f * muscles..(f + 1) * muscles]);
        }
        let began = std::time::Instant::now();
        skeletons.step();
        let took = began.elapsed();
        let touching = usize::from(
            skeletons
                .contacts
                .iter()
                .any(|contact| contact.from.is_some()),
        );
        spent[touching].0 += 1;
        spent[touching].1 += took;
        step += 1;
        let theirs = take.next(2 * joints);
        before = Some(theirs.to_vec());
        let most = (0..2 * joints)
            .map(|j| (skeletons.fighters[j / joints].at[j % joints] - theirs[j]).abs())
            .fold(0.0, f64::max);
        if [60, 120, 240, 480, 720, 960].contains(&step) {
            println!(
                "run {run}, after {:.2} s: the joint farthest off by {most:.2e}, {} contacts",
                step as f64 * step_seconds,
                skeletons.contacts.len()
            );
        }
    }
    for ((steps, time), how) in spent.into_iter().zip(["apart", "touching"]) {
        println!(
            "two fighters {how}: {:.1} microseconds a step over {steps} steps",
            time.as_secs_f64() * 1e6 / f64::from(steps.max(1))
        );
    }
}
