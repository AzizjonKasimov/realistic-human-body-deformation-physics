//! A training run's AIs chosen in place of the built-in one (`RP_AIS`,
//! `rp::use_ais_from`) move fighters built on the body they learned on, the
//! folder's `settings.txt`, as the built-in AI's fighters are built on its
//! own (`src/trained/free_settings.txt`). A test binary of its own: AIs
//! chosen stay chosen for the whole process, and the library's own tests
//! play the built-in AI.

use realistic_physics as rp;

/// Two fighters the AI moves, as the game builds them (`Game::chosen`).
fn fighters() -> rp::World {
    rp::create_side_fighters(rp::Materials {
        fighters_by_ai: true,
        ..rp::Materials::default()
    })
}

/// Every setting of `world`'s materials, by name.
fn settings(world: &rp::World) -> Vec<(&'static str, Option<String>)> {
    rp::Materials::NAMES
        .iter()
        .map(|&name| (name, world.materials().get(name)))
        .collect()
}

/// Where every point and bone of `world` stands, bit for bit, after two
/// and a half seconds of the game: the fighters standing in their guard,
/// then the left one jabbing, the right one crossing, and the left one
/// stepping in.
fn played(mut world: rp::World) -> Vec<u64> {
    let dt = world.materials().fixed_dt;
    for step in 0..150 {
        let mut input = rp::InputState::default();
        input.moves[0] = match step {
            70 => Some((0, rp::Move::Jab)),
            95 => Some((1, rp::Move::Cross)),
            120 => Some((0, rp::Move::StepIn)),
            _ => None,
        };
        world.step(dt, &input, rp::scenarios::SCENARIO_WIDTH);
    }
    let points = world
        .points()
        .iter()
        .flat_map(|point| [point.position.x, point.position.y]);
    let bones = world
        .bones()
        .iter()
        .flat_map(|bone| [bone.a.x, bone.a.y, bone.b.x, bone.b.y]);
    points.chain(bones).map(f64::to_bits).collect()
}

/// The built-in AI chosen from a folder, as a training run exports it, plays
/// exactly as built in: on the same body, every point where it stands.
#[test]
fn chosen_ais_play_on_the_body_they_learned_on() {
    // The built-in AI's fighters, before any AIs are chosen.
    let built_in = fighters();
    // A run's `ais` folder holding the built-in AI and its run's settings,
    // with the Windows line endings `train.py` writes there.
    let folder = std::env::temp_dir().join(format!("rp_chosen_ais_{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a scratch folder");
    std::fs::write(
        folder.join("free.bin"),
        include_bytes!("../src/trained/free.bin"),
    )
    .expect("free.bin written");
    std::fs::write(
        folder.join("settings.txt"),
        include_str!("../src/trained/free_settings.txt").replace('\n', "\r\n"),
    )
    .expect("settings.txt written");
    let chosen = rp::use_ais_from(&folder);
    std::fs::remove_dir_all(&folder).ok();
    chosen.expect("the folder's AIs");
    let chosen = fighters();
    let differ: Vec<String> = settings(&built_in)
        .into_iter()
        .zip(settings(&chosen))
        .filter(|(built, chosen)| built != chosen)
        .map(|((name, built), (_, chosen))| {
            format!(
                "{name} {} built in, {} chosen",
                built.unwrap_or_default(),
                chosen.unwrap_or_default()
            )
        })
        .collect();
    assert!(
        differ.is_empty(),
        "the chosen AIs' fighters were built on another body: {}",
        differ.join("; ")
    );
    assert!(
        played(built_in) == played(chosen),
        "the chosen AIs moved their fighters otherwise than the built-in AI"
    );
}
