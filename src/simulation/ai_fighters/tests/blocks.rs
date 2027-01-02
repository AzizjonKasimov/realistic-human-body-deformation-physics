//! What a guard is worth (`guard.rs`): punches, kicks, or both by turns, hammered at a fighter who
//! only stands, at one who takes kicks as they come, at one who blocks, and at one who does as random keys tell him (`cargo test --release
//! --lib print_ai_blocks -- --ignored --nocapture`, `RP_AIS=RUN\ais`, `RP_FIGHTS` of each, 16 as built,
//! `RP_SECONDS` long, 8; `RP_ONLY=kicks` for one kind of blows, and `RP_EACH=1` for a line on each kick
//! too). The practice's `block_check.py` asks the same of its copy.
//!
//! The left fighter steps into reach and strikes as soon as his last blow is over; the right one
//! does nothing, holds the block's key all the time, or fights.

use super::kicks::{share_of_the_most, Meanwhile, MEANWHILE};
use super::*;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::side_fights::RandomMoves;

/// How near the striker comes to strike, hips to hips, in body heights, by what he strikes with.
const NEAR: [(&str, f64); 3] = [("punches", 0.52), ("kicks", 0.62), ("both", 0.55)];

/// What a fight's blows did to the one who blocks, or stands.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Guarded {
    /// His seconds on his feet, and how often he went down.
    up: f64,
    downs: u32,
    /// Punches thrown, landed on his head and on his arms, and how far those on his head turned it
    /// (rad/s, added up).
    punches: u32,
    head: u32,
    arms: u32,
    turned: f64,
    /// Kicks thrown, landed on his body, the energy driven in there, how many of them hurt, how many drove
    /// 20 J or more in below his belt, and the energy driven into his arms; how many his body felt,
    /// through his arms or not, and how much they hurt, added up, 1 the most one can.
    kicks: u32,
    landed: u32,
    joules: f64,
    hurt: u32,
    low: u32,
    into_arms: f64,
    felt: u32,
    hurts: f64,
    /// What his arms have left, added up over his seconds.
    left: f64,
}

impl std::ops::Add for Guarded {
    type Output = Guarded;

    fn add(self, other: Guarded) -> Guarded {
        Guarded {
            up: self.up + other.up,
            downs: self.downs + other.downs,
            punches: self.punches + other.punches,
            head: self.head + other.head,
            arms: self.arms + other.arms,
            turned: self.turned + other.turned,
            kicks: self.kicks + other.kicks,
            landed: self.landed + other.landed,
            joules: self.joules + other.joules,
            hurt: self.hurt + other.hurt,
            low: self.low + other.low,
            into_arms: self.into_arms + other.into_arms,
            felt: self.felt + other.felt,
            hurts: self.hurts + other.hurts,
            left: self.left + other.left,
        }
    }
}

/// A fight `seconds` long in which the left fighter hammers `what` of [`NEAR`] at one who does as
/// `meanwhile` says.
fn hammered(what: usize, meanwhile: Meanwhile, seed: usize, seconds: usize) -> Guarded {
    let each = std::env::var("RP_EACH").is_ok();
    let mut his_keys = RandomMoves::new(seed as u64 + 1);
    let mut world = fighters_at(0.60 + 0.02 * (seed % 8) as f64);
    world.overlook_kicks(1, meanwhile == Meanwhile::Takes);
    let height = crate::world_frame().height;
    let mut out = Guarded::default();
    let mut blows = 0usize;
    let mut kick: Option<crate::Kicking> = None;
    let (mut was_down, mut measured) = (false, world.head_blows(1).0);
    for step in 0..60 * seconds + 70 {
        let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
        let apart = (stands(1) - stands(0)).abs() / height;
        let doing = |body| world.fighter_doing(body).unwrap_or_default();
        let (me, him) = (doing(0), doing(1));
        let mut keys = Vec::new();
        if step == 62 && meanwhile == Meanwhile::Blocks {
            keys.push((1, Move::Block(true)));
        }
        if step >= 62 && meanwhile == Meanwhile::Fights {
            keys.extend(his_keys.next_step()[1].map(|made| (1, made)));
        }
        let free = me.punch.is_none() && me.kick.is_none() && !me.fallen && !him.fallen;
        if step >= 66 + 3 * (seed / 8 % 4) && free {
            if apart > NEAR[what].1 {
                if me.step.is_none() {
                    keys.push((0, Move::StepIn));
                }
            } else {
                let kicks = what == 1 || (what == 2 && blows % 3 == 2);
                let made = match blows % 2 {
                    _ if kicks => Move::Kick,
                    0 => Move::Jab,
                    _ => Move::Cross,
                };
                out.punches += u32::from(!kicks);
                out.kicks += u32::from(kicks);
                blows += 1;
                keys.push((0, made));
            }
        }
        step_world(&mut world, &keys);
        for blow in world.landed_punches().iter().filter(|blow| blow.by == 0) {
            if blow.kind != crate::PunchKind::Kick {
                out.head += u32::from(blow.struck == Struck::Head);
                out.arms += u32::from(blow.struck == Struck::Arm);
            }
        }
        let (count, turn) = world.head_blows(1);
        if count != measured {
            out.turned += turn;
            measured = count;
        }
        // A kick as it is over.
        let now = world.fighter_doing(0).and_then(|doing| doing.kick);
        if let Some(over) = kick.filter(|last| now.is_none_or(|now| now.age < last.age)) {
            out.into_arms += over.into_arms;
            out.felt += u32::from(over.felt >= 60.0);
            out.hurts += share_of_the_most(over.felt);
            if each {
                println!(
                    "kick of {} at one who {}, fight {seed}, {:.2} s: {:.0} J into his body, {:.0} low, {:.0} into his arms, {:.0} felt; arms at {:.0}% after it{}",
                    NEAR[what].0,
                    meanwhile.told(),
                    step as f64 / 60.0,
                    over.hit,
                    over.low,
                    over.into_arms,
                    over.felt,
                    100.0 * world.arms_left(1),
                    if world.fighter_fallen(1) { ", down" } else { "" }
                );
            }
            if over.landed {
                out.landed += 1;
                out.joules += over.hit;
                out.hurt += u32::from(over.hit >= 60.0);
                out.low += u32::from(over.low >= 20.0);
            }
        }
        kick = now;
        let down = world.fighter_fallen(1);
        out.downs += u32::from(down && !was_down);
        was_down = down;
        if !down {
            out.up += 1.0 / 60.0;
            out.left += world.arms_left(1) / 60.0;
        }
    }
    out
}

fn told(sum: Guarded) -> String {
    let minutes = (sum.up / 60.0).max(1e-9);
    let of = |part: f64, whole: u32| part / f64::from(whole.max(1));
    let mut said = Vec::new();
    if sum.punches > 0 {
        said.push(format!(
            "{:3.0} punches a minute: {:3.0}% on the head, {:4.1} rad/s, {:3.0}% stopped by his arms",
            f64::from(sum.punches) / minutes,
            100.0 * of(f64::from(sum.head), sum.punches),
            of(sum.turned, sum.head),
            100.0 * of(f64::from(sum.arms), sum.punches),
        ));
    }
    if sum.kicks > 0 {
        said.push(format!(
            "{:3.0} kicks: {:3.0}% land with {:3.0} J, {:4.1} a minute hurt, {:3.1} low, {:3.0} J into his arms, {:3.0}% felt, {:4.1}% of the most one can hurt",
            f64::from(sum.kicks) / minutes,
            100.0 * of(f64::from(sum.landed), sum.kicks),
            of(sum.joules, sum.landed),
            f64::from(sum.hurt) / minutes,
            f64::from(sum.low) / minutes,
            of(sum.into_arms, sum.kicks),
            100.0 * of(f64::from(sum.felt), sum.kicks),
            100.0 * of(sum.hurts, sum.kicks),
        ));
    }
    format!(
        "{}; he goes down {:4.1} times a minute; arms at {:3.0}%",
        said.join("; "),
        f64::from(sum.downs) / minutes,
        100.0 * sum.left / sum.up.max(1e-9),
    )
}

/// What a kick did to the one it was thrown at.
#[derive(Clone, Copy, Debug)]
struct Done {
    /// What it drove into his arms and what his belly and chest felt of it, in joules, the least his arms had
    /// left of their strength in the two seconds after its key, and whether he went down in them.
    into_arms: f64,
    felt: f64,
    arms: f64,
    down: bool,
}

/// What each of ten kicks did, from where a kick lands, to one who has just raised his arms to block, or
/// to one who takes them as they come. (One who blocks has to see them come, to bring his arms down to them;
/// and now and then he leans out of the way of one.)
fn ten_kicks(blocks: bool) -> Vec<Done> {
    all_in_order(10, |index| {
        let mut world = fighters_at([0.50, 0.55][index % 2]);
        world.overlook_kicks(1, !blocks);
        let told = 106 + 5 * (index / 2);
        let mut done = Done {
            into_arms: 0.0,
            felt: 0.0,
            arms: 1.0,
            down: false,
        };
        for step in 0..told + 120 {
            let mut keys = Vec::new();
            if blocks && step + 40 == told {
                keys.push((1, Move::Block(true)));
            }
            if step == told {
                keys.push((0, Move::Kick));
            }
            step_world(&mut world, &keys);
            if let Some(kick) = world.fighter_doing(0).and_then(|doing| doing.kick) {
                done.into_arms = done.into_arms.max(kick.into_arms);
                done.felt = done.felt.max(kick.felt);
            }
            done.arms = done.arms.min(world.arms_left(1));
            done.down |= world.fighter_fallen(1);
        }
        done
    })
}

/// A kick does something through a block, and far less than without one (the user, 2027-01-02: "I want
/// kicks to have some effect even with a block, but block still should help to some extent"): of ten
/// hard kicks at fresh arms eight or more come to them, and each of those leaves them weaker, the hardest are
/// felt in the belly behind, and together the ten hurt less than a third as much as ten that nothing stops; and
/// none of them puts him down.
#[test]
fn a_kick_is_felt_through_a_block_and_hurts_far_less() {
    let (blocked, clean) = (ten_kicks(true), ten_kicks(false));
    for (name, kicks) in [("blocked", &blocked), ("clean", &clean)] {
        for kick in kicks {
            println!("{name}: {kick:.2?}");
        }
    }
    let hurts =
        |kicks: &[Done]| -> f64 { kicks.iter().map(|kick| share_of_the_most(kick.felt)).sum() };
    let stopped = || blocked.iter().filter(|kick| kick.into_arms > 60.0);
    assert!(
        stopped().count() >= 8,
        "{} of 10 kicks came to his arms",
        stopped().count()
    );
    for kick in stopped() {
        assert!(kick.arms < 0.9, "it cost his arms nothing: {kick:.2?}");
    }
    let downs = |kicks: &[Done]| kicks.iter().filter(|kick| kick.down).count();
    assert_eq!(
        downs(&blocked),
        0,
        "blocked kicks put him down, and clean ones {} times",
        downs(&clean)
    );
    let felt = blocked.iter().filter(|kick| kick.felt > 60.0).count();
    assert!(felt >= 3, "{felt} of 10 blocked kicks were felt");
    assert!(
        hurts(&blocked) < hurts(&clean) / 3.0,
        "blocked kicks hurt {:.2} in all, clean ones {:.2}",
        hurts(&blocked),
        hurts(&clean)
    );
}

#[test]
#[ignore = "prints what a guard is worth; run with --ignored --nocapture"]
fn print_ai_blocks() {
    let number = |name: &str, built: usize| {
        std::env::var(name).map_or(built, |value| value.parse().expect("a number"))
    };
    let (fights, seconds) = (number("RP_FIGHTS", 16), number("RP_SECONDS", 8));
    let only = std::env::var("RP_ONLY").ok();
    let kinds: Vec<(usize, Meanwhile)> = (0..NEAR.len())
        .filter(|&what| only.as_deref().is_none_or(|only| only == NEAR[what].0))
        .flat_map(|what| MEANWHILE.map(|meanwhile| (what, meanwhile)))
        .collect();
    let each = all_in_order(kinds.len() * fights, |index| {
        let (what, meanwhile) = kinds[index / fights];
        hammered(what, meanwhile, index % fights, seconds)
    });
    for (&(what, meanwhile), fights) in kinds.iter().zip(each.chunks(fights)) {
        let sum = fights
            .iter()
            .copied()
            .fold(Guarded::default(), |a, b| a + b);
        println!(
            "{:7} at one who {}: {}",
            NEAR[what].0,
            meanwhile.told(),
            told(sum)
        );
    }
}
