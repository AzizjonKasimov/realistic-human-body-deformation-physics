//! What becomes of punches thrown at a fighter who is down (`cargo test
//! --release --lib print_hits_on_the_fallen -- --ignored --nocapture`).
//!
//! `RP_TRIES` times (96 if not) one fighter is let go limp for a moment before
//! the other and shoved back or forward as it goes, so that it lies on its back
//! or its front, and gets up when its muscles come back; the other goes on
//! punching all the while, a jab and a cross by turns, and steps in when it is
//! out of reach, as a player who never lets go would. The same tries are then
//! played with no key pressed, to set beside them. It prints, by what the
//! fighter struck was doing, lying limp, getting up, or back on its feet: the
//! punches thrown, how many landed, on what and how fast, and how hard they
//! turned the head; how many landed by how high its head was; how soon it stood
//! again, and how often a punch dazed it or put it out before it did; and how
//! often the one punching fell. `RP_TELL=1` prints each try.

use super::*;
use crate::simulation::on_all_cores::all_in_order;

/// The step a fighter is let go on, how long each try goes on after it, in
/// seconds, and how soon the other begins to punch.
const LET_GO: usize = 120;
const SECONDS: f64 = 12.0;
const PUNCHES_AFTER: usize = 30;
/// From how far apart it steps in rather than punches, in body heights (the
/// game's `opponent::REACH`).
const REACH: f64 = 0.56;

/// What the fighter struck was doing.
const DOING: [&str; 3] = ["lying limp", "getting up", "on its feet"];

/// The punches at it while it did one of them.
#[derive(Clone, Default)]
struct Punches {
    seconds: f64,
    thrown: u32,
    /// Landed on the head, the body and a leg, and their speeds added up.
    landed: [u32; 3],
    speeds: f64,
    /// How hard each that landed on the head turned it, in radians a second.
    turns: Vec<f64>,
}

#[derive(Clone, Default)]
struct Try {
    while_it: [Punches; 3],
    /// Seconds from when it was let go until it stood again, if it did, and
    /// how many times it went down after that.
    up_after: Option<f64>,
    down_again: u32,
    /// How often the other fell while it was down, and after.
    other_fell: [u32; 2],
    /// Before it stood again: how often a punch dazed it and put it out.
    dazed: u32,
    put_out: u32,
    /// By how high its head was as each punch was asked for (`HIGH`), how many
    /// were and how many of them landed.
    by_height: [(u32, u32); HIGH.len() + 1],
    /// Seconds it was down in all.
    down_for: f64,
}

/// The heights of a head, in body heights over the floor, that the punches at
/// it are counted between.
const HIGH: [f64; 6] = [0.15, 0.30, 0.45, 0.60, 0.70, 0.80];

/// How high the middle of fighter `body`'s skull is, in body heights.
fn head_height(world: &World, body: usize) -> f64 {
    let (rig, _) = fighter_of(world, body);
    let skull = world.bones[rig.skull];
    let middle = lerp(skull.a, skull.b, 0.5);
    (world.floor_y() - middle.y) / crate::world_frame().height
}

fn drawn(seed: u64, n: u64) -> f64 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(n.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Try `seed`, the other one punching or not, for `seconds` after it is let
/// go, a punch putting out a head it turns by `knockout_turn` radians a second.
fn try_it(seed: u64, punching: bool, seconds: f64, knockout_turn: f64) -> Try {
    let mut world = fighters_at(0.46 + 0.10 * drawn(seed, 2));
    world.materials.knockout_turn = knockout_turn;
    let dt = world.materials.fixed_dt;
    let height = crate::world_frame().height;
    let limp_for = 1.0 + 1.5 * drawn(seed, 0);
    let back = seed.is_multiple_of(2);
    let size = if back { 90.0 } else { 15.0 } + 45.0 * drawn(seed, 1);
    let last = LET_GO + (seconds / dt) as usize;
    let mut out = Try::default();
    let mut was_down = [false; 2];
    let mut cross = false;
    let mut measured = world.head_blows(1).0;
    // The height its head was at as the punch under way was asked for.
    let mut thrown_at: Option<usize> = None;
    let (mut was_out, mut was_dazed) = (false, 0);
    for step in 0..last {
        if step == LET_GO {
            world.drop_fighter(1, limp_for, if back { size } else { -size });
        }
        let doing = |body| world.fighter_doing(body).unwrap_or_default();
        let (puncher, other) = (doing(0), doing(1));
        let state = match (other.fallen, other.getting_up) {
            (true, false) => 0,
            (true, true) => 1,
            _ => 2,
        };
        let mut keys = Vec::new();
        let free = puncher.punch.is_none() && puncher.step.is_none() && !puncher.fallen;
        if punching && step >= LET_GO + PUNCHES_AFTER && free {
            let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
            if (stands(1) - stands(0)).abs() / height > REACH {
                keys.push((0, Move::StepIn));
            } else {
                keys.push((0, if cross { Move::Cross } else { Move::Jab }));
                cross = !cross;
                out.while_it[state].thrown += 1;
                let height = head_height(&world, 1);
                let at = HIGH.iter().filter(|&&high| height > high).count();
                out.by_height[at].0 += 1;
                thrown_at = Some(at);
            }
        }
        step_world(&mut world, &keys);
        if step < LET_GO {
            continue;
        }
        let now = &mut out.while_it[state];
        now.seconds += dt;
        for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
            now.landed[punch.struck as usize] += 1;
            now.speeds += punch.speed;
            if let Some(at) = thrown_at.take() {
                out.by_height[at].1 += 1;
            }
        }
        let (blows, turn) = world.head_blows(1);
        if blows != measured {
            now.turns.push(turn);
            measured = blows;
        }
        let (is_out, dazed) = (world.knocked_out(1), world.rocked(1).0);
        if step > LET_GO && out.up_after.is_none() {
            out.put_out += u32::from(is_out && !was_out);
            out.dazed += dazed - was_dazed;
        }
        (was_out, was_dazed) = (is_out, dazed);
        let down = [0, 1].map(|body| world.fighter_fallen(body));
        out.down_for += if down[1] { dt } else { 0.0 };
        if was_down[1] && !down[1] && out.up_after.is_none() {
            out.up_after = Some((step - LET_GO) as f64 * dt);
        }
        out.down_again += u32::from(down[1] && !was_down[1] && out.up_after.is_some());
        out.other_fell[usize::from(!down[1])] += u32::from(down[0] && !was_down[0]);
        was_down = down;
    }
    out
}

/// A fighter who is down is hit as one who stands. Told to punch on, the other
/// does, and now and then lands one on his head as he gets up, which puts him
/// out again where it turns the head far enough, here at less than a third of
/// the limit. The floor he falls on, and his own way up, never do, though they
/// turn his head as far: with nobody punching, none of the same falls does.
#[test]
fn a_punch_puts_out_a_fighter_who_is_down_and_his_fall_does_not() {
    const TRIES: usize = 12;
    let played =
        |punching: bool| all_in_order(TRIES, |index| try_it(index as u64, punching, 6.0, 10.0));
    let (punched, left_alone) = (played(true), played(false));
    let put_out = |tries: &[Try]| tries.iter().map(|came| came.put_out).sum::<u32>();
    let landed: u32 = (punched.iter())
        .flat_map(|came| &came.while_it[..2])
        .map(|now| now.landed[0])
        .sum();
    println!(
        "{landed} punches landed on a head that was down and put it out {} times",
        put_out(&punched)
    );
    assert!(landed > 0 && put_out(&punched) > 0);
    assert_eq!(put_out(&left_alone), 0, "a fall put its own fighter out");
}

/// A blow that dazes a fighter who is down has his muscles lapse there as it
/// does on his feet, and they come back whole within a second and a half, for
/// him to get up with; one that dazed him before he went down leaves them to
/// him.
#[test]
fn a_daze_on_the_floor_passes() {
    let mut world = fighters_at(1.3);
    let dt = world.materials.fixed_dt;
    let go_on = |world: &mut World, seconds: f64| {
        for _ in 0..(seconds / dt).round() as usize {
            step_world(world, &[]);
        }
    };
    go_on(&mut world, 2.0);
    world.rock(1, 30.0);
    assert!(world.rock_tone(1) < 0.2, "dazed on his feet");
    go_on(&mut world, 0.1);
    world.drop_fighter(1, 0.2, 60.0);
    go_on(&mut world, 0.3);
    assert!(world.fighter_fallen(1) && !world.knocked_out(1));
    assert_eq!(world.rock_tone(1), 1.0, "dazed before he went down");
    world.rock(1, 30.0);
    assert!(world.rock_tone(1) < 0.2, "dazed on the floor");
    let mut lasted = 0.0;
    while world.rock_tone(1) < 1.0 {
        assert!(world.fighter_fallen(1), "he stood up dazed");
        go_on(&mut world, dt);
        lasted += dt;
    }
    assert!((1.0..1.5).contains(&lasted), "it lasted {lasted:.2} s");
}

#[test]
#[ignore = "punches a fighter who is down again and again; run with --ignored --nocapture"]
fn print_hits_on_the_fallen() {
    let count: usize =
        std::env::var("RP_TRIES").map_or(96, |count| count.parse().expect("a count"));
    let tell = std::env::var("RP_TELL").is_ok();
    for (name, punching) in [
        ("the other goes on punching", true),
        ("the other stands and waits", false),
    ] {
        let limit = Materials::default().knockout_turn;
        let tries = all_in_order(count, |index| {
            try_it(index as u64, punching, SECONDS, limit)
        });
        println!("{name}, {count} tries of {SECONDS:.0} s:");
        if tell {
            for (seed, came) in tries.iter().enumerate() {
                println!(
                    "  try {seed}: up after {:?}, down again {}, the other fell {:?}, landed {:?}",
                    came.up_after.map(|up| (up * 10.0).round() / 10.0),
                    came.down_again,
                    came.other_fell,
                    came.while_it.each_ref().map(|now| now.landed)
                );
            }
        }
        for (state, words) in DOING.iter().enumerate() {
            let all: Vec<&Punches> = tries.iter().map(|came| &came.while_it[state]).collect();
            let seconds: f64 = all.iter().map(|now| now.seconds).sum();
            let thrown: u32 = all.iter().map(|now| now.thrown).sum();
            let landed = [0, 1, 2].map(|part| all.iter().map(|now| now.landed[part]).sum::<u32>());
            let every: u32 = landed.iter().sum();
            let speeds: f64 = all.iter().map(|now| now.speeds).sum();
            let mut turns: Vec<f64> = all.iter().flat_map(|now| now.turns.clone()).collect();
            turns.sort_by(f64::total_cmp);
            let turned = |share: f64| {
                turns
                    .get(((turns.len() as f64 * share) as usize).min(turns.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(0.0)
            };
            println!(
                "  {words:<11} {:5.1} s a try: {thrown:4} thrown, {every:4} landed ({:.0}%): head {} body {} leg {}, at {:.1} m/s; the head turned {:.1} rad/s at the middle, {:.1} the hardest tenth, past 34 {} times",
                seconds / count as f64,
                100.0 * f64::from(every) / f64::from(thrown.max(1)),
                landed[0],
                landed[1],
                landed[2],
                speeds / f64::from(every.max(1)),
                turned(0.5),
                turned(0.9),
                turns.iter().filter(|&&turn| turn > 34.0).count(),
            );
        }
        let mut up: Vec<f64> = tries.iter().filter_map(|came| came.up_after).collect();
        up.sort_by(f64::total_cmp);
        println!(
            "  stood again in {} of {count}, after {:.1} s at the middle and {:.1} the slowest tenth; went down again {} times; the other fell {} times while it was down and {} after",
            up.len(),
            up.get(up.len() / 2).copied().unwrap_or(f64::NAN),
            up.get(up.len() * 9 / 10).copied().unwrap_or(f64::NAN),
            tries.iter().map(|came| came.down_again).sum::<u32>(),
            tries.iter().map(|came| came.other_fell[0]).sum::<u32>(),
            tries.iter().map(|came| came.other_fell[1]).sum::<u32>(),
        );
        println!(
            "  before it stood again a punch dazed it {} times and put it out {}; it was down {:.0}% of the time, the longest {:.1} s",
            tries.iter().map(|came| came.dazed).sum::<u32>(),
            tries.iter().map(|came| came.put_out).sum::<u32>(),
            100.0 * tries.iter().map(|came| came.down_for).sum::<f64>() / (SECONDS * count as f64),
            tries.iter().map(|came| came.down_for).fold(0.0, f64::max),
        );
        let heights: Vec<String> = (0..=HIGH.len())
            .map(|at| {
                let (thrown, landed) = tries.iter().fold((0, 0), |all, came| {
                    (all.0 + came.by_height[at].0, all.1 + came.by_height[at].1)
                });
                let from = if at == 0 { 0.0 } else { HIGH[at - 1] };
                format!("over {from:.2}: {landed} of {thrown}")
            })
            .collect();
        println!("  landed, by how high its head was: {}", heights.join(", "));
    }
}
