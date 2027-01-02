//! A step's key that is held (`Move::Walk`), as players hold it: the fighter walks on for as long as it is, whatever
//! else he is told and whatever the other does, pushes one who stands in his way, goes over one who lies there and
//! through him as he gets up, and stops when it is let go (`World::walks_on`, `turning.rs`). Until 2027-01-02 a held key
//! was pressed again on every step of a punch, and each press cut the punch off: of punches pressed while walking in 12
//! of 30 came out, and walking back none of 30; and he stopped 79 cm from who stood there, hip to hip ("I don't like
//! that the fighters only come close to a certain distance and will not go beyond that").
//!
//! `cargo test --release --lib print_held_keys -- --ignored --nocapture` prints how fast he goes, in and out, alone and
//! into the other, and how far the other is pushed.

use super::*;
use crate::simulation::on_all_cores::all_in_order;

/// The steps of the world before the key goes down, the AI having its fighter from the 60th on.
const STANDS: usize = 120;

/// Where fighter `body` stands across the world, in body heights: his hips and his two feet on average.
fn across(world: &World, body: usize) -> f64 {
    let (_, frame) = fighter_of(world, body);
    frame.facing * one_ai::stands_at(&read_fighter(world, body)) + frame.stand.x / frame.height
}

/// What came of a key held for `seconds`.
#[derive(Clone, Debug, Default)]
struct Held {
    /// Where the one who walks and the other stood, in body heights from where each was as the key went
    /// down, to the right, at every step since.
    went: [Vec<f64>; 2],
    /// How many seconds after each blow's key its arm stood straight or its foot was up, if it came out.
    blows: Vec<Option<f64>>,
    fell: [bool; 2],
}

/// The left fighter, `apart` body heights from the other, holds a step's key to the `way` for `seconds`, and presses
/// `blow` every half second from half a second on; then he lets go and stands for another second. The other does
/// what `his` says at each step since the key.
fn holds(
    apart: f64,
    wait: usize,
    way: i8,
    seconds: f64,
    blow: Option<Move>,
    his: impl Fn(usize) -> Option<Move>,
) -> Held {
    let mut world = fighters_at(apart);
    if way < 0 {
        // (Room behind him.)
        world.move_across(0.5 * crate::world_frame().height);
    }
    for _ in 0..STANDS + wait {
        step_world(&mut world, &[]);
    }
    let from = [0, 1].map(|body| across(&world, body));
    let held = (seconds * 60.0) as usize;
    let mut out = Held::default();
    let mut pressed: Option<usize> = None;
    for step in 0..held + 60 {
        let mut keys = Vec::new();
        if step == 0 {
            // (A key going down is a step's too, as the game gives it.)
            keys.push((0, if way > 0 { Move::StepIn } else { Move::StepOut }));
        }
        if step == 0 || step == held {
            keys.push((0, Move::Walk(if step == 0 { way } else { 0 })));
        }
        if let Some(blow) = blow.filter(|_| step >= 30 && step % 30 == 0 && step + 30 <= held) {
            keys.push((0, blow));
            out.blows.push(None);
            pressed = Some(step);
        }
        keys.extend(his(step).map(|made| (1, made)));
        step_world(&mut world, &keys);
        for body in 0..2 {
            out.went[body].push(across(&world, body) - from[body]);
            out.fell[body] |= world.fighter_fallen(body);
        }
        if let Some(key) = pressed {
            let came = out.blows.last_mut().expect("a blow's key");
            if came.is_none() && blow_is_out(&world, blow == Some(Move::Kick)) {
                *came = Some((step + 1 - key) as f64 / 60.0);
            }
        }
    }
    out
}

/// Whether one of the left fighter's arms is as good as straight, or one of his feet a knee's height up.
fn blow_is_out(world: &World, kick: bool) -> bool {
    let fighter = read_fighter(world, 0);
    if kick {
        return fighter.feet.iter().any(|foot| foot.1 > 0.20);
    }
    [Side::Lead, Side::Rear]
        .iter()
        .any(|&side| world.arm_straightness(0, side) > 0.88)
}

/// Held, a step's key walks him on, far faster than one step at a time did, and let go it stops him.
#[test]
fn a_step_held_walks_on_until_it_is_let_go() {
    for way in [1, -1] {
        let apart = if way > 0 { 1.5 } else { 0.7 };
        let went = all_in_order(6, |index| holds(apart, 7 * index, way, 1.5, None, |_| None));
        for (index, went) in went.iter().enumerate() {
            let way = f64::from(way);
            let steps = &went.went[0];
            let (after, later) = (way * steps[89], way * steps[steps.len() - 1]);
            assert!(!went.fell[0], "try {index} fell");
            // 0.65 body heights are 1.14 m, in a second and a half.
            assert!(
                after > 0.65,
                "try {index} went {after:.2} body heights {way}"
            );
            assert!(
                (later - after).abs() < 0.25,
                "try {index} went on from {after:.2} to {later:.2}"
            );
        }
    }
}

/// A blow's key comes through while a step's is held, in and out, at once.
#[test]
fn he_strikes_while_he_walks() {
    for (way, blow) in [
        (1, Move::Punch),
        (-1, Move::Punch),
        (1, Move::Kick),
        (-1, Move::Kick),
    ] {
        let apart = if way > 0 { 1.2 } else { 0.7 };
        let tries = all_in_order(5, |index| {
            holds(apart, 7 * index, way, 2.0, Some(blow), |_| None)
        });
        let blows: Vec<Option<f64>> = tries.iter().flat_map(|one| one.blows.clone()).collect();
        let came: Vec<f64> = blows.iter().filter_map(|&after| after).collect();
        let late = came.iter().filter(|&&after| after > 0.35).count();
        println!(
            "{blow:?} walking {way}: {} of {} came out, {late} of them late",
            came.len(),
            blows.len()
        );
        if std::env::var("RP_TELL").is_ok() {
            for one in &tries {
                let at: Vec<String> = one.went[0]
                    .iter()
                    .step_by(15)
                    .map(|at| format!("{at:+.2}"))
                    .collect();
                println!(
                    "    blows {:.2?}; he goes {}; fell {:?}",
                    one.blows,
                    at.join(" "),
                    one.fell
                );
            }
        }
        // (The next kick waits for the one before it to be over.)
        let least = if blow == Move::Kick { 0.6 } else { 0.9 };
        assert!(
            came.len() as f64 >= least * blows.len() as f64,
            "{blow:?} walking {way}: {came:.2?} of {}",
            blows.len()
        );
    }
}

/// Who walks on into one who stands pushes him along, and neither falls for it: he gives way, step by step.
#[test]
fn who_walks_on_into_the_other_pushes_him() {
    let tries = all_in_order(8, |index| holds(0.60, 7 * index, 1, 2.0, None, |_| None));
    let pushed: Vec<f64> = tries.iter().map(|one| one.went[1][119]).collect();
    let fell = tries.iter().filter(|one| one.fell != [false; 2]).count();
    println!("pushed by {pushed:.2?} body heights; {fell} tries with a fall");
    let far = pushed.iter().filter(|&&far| far > 0.30).count();
    assert!(
        far >= 7,
        "pushed by {pushed:.2?} body heights in two seconds"
    );
    assert!(fell <= 1, "one fell in {fell} of 8 tries");
}

/// What the other does changes nothing that one who walks or stands sees, and so nothing that he does before
/// it touches him.
#[test]
fn he_does_what_he_is_told_whatever_the_other_does() {
    let seen = |his: Option<Move>, way: i8| {
        let mut world = fighters_at(1.3);
        for step in 0..STANDS + 40 {
            let mut keys = Vec::new();
            if step == STANDS {
                keys.push((0, Move::Walk(way)));
            }
            if let Some(made) = his.filter(|_| step >= STANDS && step % 20 == 0) {
                keys.push((1, made));
            }
            step_world(&mut world, &keys);
        }
        let ai = world.bodies[0].ai.as_ref().expect("his AI");
        world.ai_senses(0, ai).0
    };
    for way in [0, 1] {
        let alone = seen(None, way);
        for his in [Move::Punch, Move::Kick, Move::StepIn] {
            assert!(
                seen(Some(his), way) == alone,
                "he sees the other's {his:?} walking {way}"
            );
        }
    }
}

/// His step's key held, he walks over one who was just put down and lies there, until he has him behind him and turns
/// round to him. (One who is up again before he gets there is pushed along.)
#[test]
fn he_walks_over_one_who_was_put_down() {
    // How long after his key he had him behind him, and whether he fell.
    let tries = all_in_order(12, |index| {
        let mut world = fighters_at(0.55);
        world.move_across(-0.45 * crate::world_frame().height);
        for _ in 0..STANDS + 7 * index {
            step_world(&mut world, &[]);
        }
        world.drop_fighter(1, 1.5 + 0.1 * index as f64, 110.0);
        let (mut past, mut fell) = (None, false);
        for step in 0..300 {
            let keys = [(0, Move::StepIn), (0, Move::Walk(1))];
            step_world(&mut world, if step == 30 { &keys } else { &[] });
            fell |= world.fighter_fallen(0);
            if past.is_none() && world.fighter_faces(0) == Some(-1.0) {
                past = Some((step - 30) as f64 / 60.0);
            }
        }
        (past, fell)
    });
    let past = tries.iter().filter(|one| one.0.is_some()).count();
    let fell = tries.iter().filter(|one| one.1).count();
    println!("behind him after, and a fall: {tries:.2?}");
    assert!(
        past >= 9 && fell <= 1,
        "{past} of 12 got past him: {tries:.2?}"
    );
}

/// Two who stand in one another, as when one has got up under the other: who holds his step's key goes on through the
/// other and out behind him, and turns round to him there.
#[test]
fn he_walks_on_through_one_who_got_up_under_him() {
    let tries = all_in_order(9, |index| {
        let near = [0.04, 0.12, 0.20][index % 3];
        let mut world = super::fallen::in_one_another(near, 60 + 7 * (index / 3));
        let (mut past, mut fell) = (None, false);
        for step in 0..150 {
            let keys = [(0, Move::StepIn), (0, Move::Walk(1))];
            step_world(&mut world, if step == 0 { &keys } else { &[] });
            fell |= world.fighter_fallen(0) || world.fighter_fallen(1);
            if past.is_none() && world.fighter_faces(0) == Some(-1.0) {
                past = Some(step as f64 / 60.0);
            }
        }
        (past, fell)
    });
    let past = tries.iter().filter(|one| one.0.is_some()).count();
    let fell = tries.iter().filter(|one| one.1).count();
    println!("behind him after, and a fall: {tries:.2?}");
    assert!(
        past >= 8 && fell <= 1,
        "{past} of 9 got out behind him: {tries:.2?}"
    );
}

#[test]
#[ignore = "prints how a held step's key walks a fighter; run with --ignored --nocapture"]
fn print_held_keys() {
    let alone = |way: i8| {
        let apart = if way > 0 { 1.5 } else { 0.7 };
        all_in_order(8, |index| holds(apart, 7 * index, way, 1.5, None, |_| None))
    };
    let middle = |mut list: Vec<f64>| {
        list.sort_by(f64::total_cmp);
        list[list.len() / 2] * METRES
    };
    let at = |tries: &[Held], body: usize, step: usize, way: f64| {
        middle(tries.iter().map(|one| way * one.went[body][step]).collect())
    };
    for (name, way) in [("in", 1), ("out", -1)] {
        let (tries, sign) = (alone(way), f64::from(way));
        let quarters: Vec<String> = (1..=10)
            .map(|quarter| format!("{:.2}", at(&tries, 0, 15 * quarter - 1, sign)))
            .collect();
        let fell = tries.iter().filter(|one| one.fell[0]).count();
        println!(
            "{name}, held for 1.5 s: {} m by each quarter of a second; fell {fell} times",
            quarters.join(" ")
        );
    }
    for (name, way) in [("in", 1), ("out", -1)] {
        let apart = if way > 0 { 1.2 } else { 0.7 };
        let tries = all_in_order(8, |index| holds(apart, 7 * index, way, 0.1, None, |_| None));
        let sign = f64::from(way);
        let went: Vec<String> = [14, 29, 44, 65]
            .map(|step| format!("{:.2}", at(&tries, 0, step, sign)))
            .to_vec();
        println!(
            "one tap {name}: {} m after 0.25, 0.5, 0.75 and 1.1 s",
            went.join(" ")
        );
    }
    let kicks = |step: usize| (step % 40 == 0).then_some(Move::Kick);
    let punches = |step: usize| (step % 20 == 0).then_some(Move::Punch);
    let blocks = |step: usize| (step == 0).then_some(Move::Block(true));
    let walks = |step: usize| (step == 0).then_some(Move::Walk(-1));
    let his: [(&str, &(dyn Fn(usize) -> Option<Move> + Sync)); 5] = [
        ("stands", &|_| None),
        ("blocks", &blocks),
        ("walks in too", &walks),
        ("punches", &punches),
        ("kicks", &kicks),
    ];
    for (name, his) in his {
        let tries = all_in_order(8, |index| holds(0.60, 7 * index, 1, 2.0, None, his));
        let went = |body: usize| {
            [29, 59, 89, 119]
                .map(|step| format!("{:.2}", at(&tries, body, step, 1.0)))
                .join(" ")
        };
        let fell = [0, 1].map(|body| tries.iter().filter(|one| one.fell[body]).count());
        println!(
            "into one who {name}: {} m by each half second, the other {}; fell {} and {} times of 8",
            went(0),
            went(1),
            fell[0],
            fell[1]
        );
    }
}
