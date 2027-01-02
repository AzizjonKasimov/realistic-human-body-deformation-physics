//! What the one AI sees of the other fighter's body
//! (`Materials::ai_sees_body`, `one_ai::body_seen`), the user's decision of
//! 2026-12-21: "can they see, for example, the coordinates of each, body part
//! of the opponent? ... it seems like it's needed", then "those inputs are
//! highly necessary".

use super::*;

/// Where the numbers of one of `one_ai::BODY_PARTS` begin among those of the
/// other's body.
fn part(name: &str) -> usize {
    let at = one_ai::BODY_PARTS.iter().position(|part| *part == name);
    4 * at.unwrap_or_else(|| panic!("no part called {name}"))
}

/// Two fighters in the middle of a fight, their AIs shown each other's body all the time
/// and told of no place of their own, `steps` steps in: both walking in, then
/// punching at each other, on their feet all the while: nobody goes out by a punch.
fn fight(steps: usize) -> World {
    let mut world = fighters_at(0.6);
    world.materials.knockout_turn = f64::INFINITY;
    world.materials.ai_sees_body = true;
    world.materials.ai_looks_to_strike = false;
    world.materials.ai_keeps_place = false;
    for step in 0..steps {
        let moves: &[(usize, Move)] = match step {
            70 | 150 => &[(0, Move::Jab)],
            95 | 170 => &[(1, Move::Cross)],
            120 => &[(0, Move::StepOut), (1, Move::StepIn)],
            200 => &[(0, Move::Cross), (1, Move::Jab)],
            _ => &[],
        };
        step_world(&mut world, moves);
    }
    world
}

/// What fighter `body`'s AI sees of itself and of the other's body: all it
/// sees up to its last action, and the other's body after it (how far off its
/// place it stands, and whether it kicks, blocks, or punches at his body, come last).
fn sees(world: &World, body: usize) -> (Vec<f64>, Vec<f64>) {
    let ai = world.bodies[body].ai.as_ref().expect("its AI");
    let (seen, base) = world.ai_senses(body, ai);
    let own = base + one_ai::SEEN_ACTION;
    let place = own + one_ai::BODY_SEEN;
    let kick = place + 1;
    assert_eq!(
        seen.len(),
        kick + one_ai::KICK_SEEN + one_ai::BLOCK_SEEN + one_ai::AT_BODY_SEEN,
        "how much it sees"
    );
    assert_eq!(seen[place], 0.0, "it has no place of its own");
    assert_eq!(
        seen[kick..],
        [0.0; 3],
        "it does not kick, nor block, nor punch at his body"
    );
    let seen: Vec<f64> = seen.iter().map(|&value| f64::from(value)).collect();
    (seen[..base].to_vec(), seen[own..place].to_vec())
}

/// Each AI sees the other's body where it is and as fast as it moves: its
/// hips as far off as the other sees its own, its jaw where it saw it before,
/// and its fists and its hips' speed as the other's own AI feels them.
#[test]
fn an_ai_sees_the_whole_of_the_others_body() {
    for steps in [75, 101, 125, 158, 204, 217] {
        let world = fight(steps);
        let both = [sees(&world, 0), sees(&world, 1)];
        for body in 0..2 {
            let (own, theirs) = &both[body];
            let (others_own, _) = &both[1 - body];
            let close = |seen: f64, told: f64, what: &str| {
                assert!(
                    (seen - told).abs() < 1.0e-4,
                    "step {steps}, fighter {body}: {what} seen {seen}, {told} told"
                );
            };
            let hips = part("hips");
            let mine = &both[1 - body].1;
            close(theirs[hips], mine[hips], "how far the hips are");
            close(
                theirs[hips + 1],
                -mine[hips + 1],
                "how much higher they are",
            );
            let jaw = part("jaw");
            close(theirs[jaw], own[own.len() - 2], "the jaw forward");
            close(theirs[jaw + 1], own[own.len() - 1], "the jaw up");
            // The other faces the other way, so its forward is this one's
            // back.
            close(theirs[hips + 2], -others_own[1], "the hips' speed forward");
            close(theirs[hips + 3], others_own[2], "the hips' speed up");
            for (name, at) in [("lead fist", 39), ("rear fist", 43)] {
                let fist = part(name);
                close(theirs[fist], theirs[hips] - others_own[at], name);
                close(
                    theirs[fist + 1],
                    theirs[hips + 1] + others_own[at + 1],
                    name,
                );
            }
            // The head over the hips, the feet under them, in front of it.
            assert!(
                theirs[part("crown") + 1] > theirs[jaw + 1],
                "its crown is over its jaw"
            );
            assert!(
                theirs[part("lead heel") + 1] < theirs[part("lead knee") + 1],
                "its heel is under its knee"
            );
            assert!(theirs[hips] > 0.0, "it stands in front");
        }
    }
}

/// A step's key moves an AI's place back or in, from where its fighter stands,
/// in to where its blows reach the other, and from there on into him, and the place then stays where
/// it is while the fighter moves (`Materials::ai_keeps_place`).
#[test]
fn a_steps_key_moves_an_ais_place() {
    let place_off = |world: &World| {
        let ai = world.bodies[0].ai.as_ref().expect("its AI");
        // (Whether it kicks, and whether it blocks, come after it.)
        f64::from(
            world
                .ai_senses(0, ai)
                .0
                .iter()
                .rev()
                .nth(one_ai::KICK_SEEN + one_ai::BLOCK_SEEN + one_ai::AT_BODY_SEEN)
                .copied()
                .expect("its place"),
        )
    };
    let at = |world: &World| one_ai::stands_at(&read_fighter(world, 0));
    for (spacing, made, wanted) in [
        (0.9, Move::StepOut, Some(-one_ai::STEP_PLACE)),
        (0.9, Move::StepIn, Some(one_ai::STEP_IN_PLACE)),
        (0.75, Move::StepIn, None),
        (0.50, Move::StepIn, Some(one_ai::STEP_IN_PLACE)),
    ] {
        let mut world = fighters_at(spacing);
        world.materials.ai_sees_body = true;
        world.materials.ai_keeps_place = true;
        for _ in 0..80 {
            step_world(&mut world, &[]);
        }
        // (From where it stands by now, and not where it was built.)
        world.bodies[0].ai.as_mut().expect("its AI").place = None;
        for _ in 0..2 {
            step_world(&mut world, &[]);
        }
        let before = place_off(&world);
        assert!(
            before.abs() < 0.03,
            "{before:.3} off its place before any key, from {spacing}"
        );
        // (None: to where its blows reach the other, hip to hip.)
        let hips = |body: usize| world.bones[fighter_of(&world, body).0.pelvis].b.x;
        let apart = (hips(1) - hips(0)) / fighter_of(&world, 0).1.height;
        let wanted = wanted.unwrap_or(apart - one_ai::PLACE_ROOM);
        // Until its next action, which takes the key, has begun: a key comes
        // after the AI's part of its own step, and an action takes two.
        step_world(&mut world, &[(0, made)]);
        for _ in 0..2 {
            step_world(&mut world, &[]);
        }
        let off = place_off(&world);
        assert!(
            (off - wanted).abs() < 0.035,
            "{made:?} from {spacing} apart moved its place {off:.3}, {wanted} asked"
        );
        let place = off + at(&world);
        for _ in 0..12 {
            step_world(&mut world, &[]);
        }
        let now = place_off(&world) + at(&world);
        assert!(
            (now - place).abs() < 1.0e-3,
            "its place moved from {place:.3} to {now:.3} with no key"
        );
    }
}

/// A step's key that comes while the last step is under way begins another
/// step, whose clock the AI sees start again, as it does in practice.
#[test]
fn a_step_asked_for_again_begins_again() {
    for places in [false, true] {
        let mut world = fighters_at(1.2);
        world.materials.ai_sees_body = true;
        world.materials.ai_keeps_place = places;
        let clock = |world: &World| world.bodies[0].ai.as_ref().expect("its AI").move_age;
        for step in 0..150 {
            // Every 0.4 s, sooner than a step ends by itself.
            let key = step >= 30 && step % 24 == 6;
            let keys = if key {
                vec![(0, Move::StepIn)]
            } else {
                Vec::new()
            };
            step_world(&mut world, &keys);
            // Its next action takes the key, at most three steps later.
            let since = (step + 18) % 24;
            if step >= 33 && since >= 3 {
                let since = since as f64 / 60.0;
                assert!(
                    clock(&world) <= since + 0.05,
                    "{since:.2} s after its key, the step's clock reads {:.2} s (places: {places})",
                    clock(&world)
                );
            }
        }
    }
}

/// An AI that learned before it was shown the other's body goes on seeing
/// exactly what it did: the numbers come after all it reads, and it is given
/// no more than it takes (`World::ai_turn`). (Until engine v0.25 the built-in
/// AI was such a one, and the test had it fight both ways.)
#[test]
fn what_an_ai_saw_before_the_sight_comes_first() {
    for steps in [75, 101, 158, 217] {
        let mut world = fight(steps);
        for body in 0..2 {
            let mut senses = |sees_body: bool| {
                world.materials.ai_sees_body = sees_body;
                let ai = world.bodies[body].ai.as_ref().expect("its AI");
                world.ai_senses(body, ai).0
            };
            let (with, without) = (senses(true), senses(false));
            assert_eq!(
                with.len(),
                without.len()
                    + one_ai::BODY_SEEN
                    + 1
                    + one_ai::KICK_SEEN
                    + one_ai::BLOCK_SEEN
                    + one_ai::AT_BODY_SEEN
            );
            let alike = with.iter().zip(&without);
            assert!(
                alike.clone().all(|(a, b)| a.to_bits() == b.to_bits()),
                "step {steps}, fighter {body}: the other's body moved what an AI saw before it"
            );
        }
    }
}
