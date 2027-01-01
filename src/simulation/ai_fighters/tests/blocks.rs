//! What a guard is worth (`guard.rs`): punches, kicks, or both by turns, hammered at a fighter who
//! blocks and at one who only stands (`cargo test --release --lib print_ai_blocks -- --ignored
//! --nocapture`, `RP_AIS=RUN\ais`, `RP_FIGHTS` of each, 16 as built, `RP_SECONDS` long, 8). The
//! practice's `block_check.py` asks the same of its copy.
//!
//! The left fighter steps into reach and strikes as soon as his last blow is over; the right one
//! holds the block's key all the time, or does nothing.

use super::*;
use crate::simulation::on_all_cores::all_in_order;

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
    /// 20 J or more in below his belt, and the energy driven into his arms.
    kicks: u32,
    landed: u32,
    joules: f64,
    hurt: u32,
    low: u32,
    into_arms: f64,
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
            left: self.left + other.left,
        }
    }
}

/// A fight `seconds` long in which the left fighter hammers `what` of [`NEAR`] at one who `blocks`, or
/// stands.
pub(super) fn hammered(what: usize, blocks: bool, seed: usize, seconds: usize) -> Guarded {
    let mut world = fighters_at(0.60 + 0.02 * (seed % 8) as f64);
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
        if step == 62 && blocks {
            keys.push((1, Move::Block(true)));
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
            "{:3.0} kicks: {:3.0}% land with {:3.0} J, {:4.1} a minute hurt, {:3.1} low, {:3.0} J into his arms",
            f64::from(sum.kicks) / minutes,
            100.0 * of(f64::from(sum.landed), sum.kicks),
            of(sum.joules, sum.landed),
            f64::from(sum.hurt) / minutes,
            f64::from(sum.low) / minutes,
            of(sum.into_arms, sum.kicks),
        ));
    }
    format!(
        "{}; he goes down {:4.1} times a minute; arms at {:3.0}%",
        said.join("; "),
        f64::from(sum.downs) / minutes,
        100.0 * sum.left / sum.up.max(1e-9),
    )
}

#[test]
#[ignore = "prints what a guard is worth; run with --ignored --nocapture"]
fn print_ai_blocks() {
    let number = |name: &str, built: usize| {
        std::env::var(name).map_or(built, |value| value.parse().expect("a number"))
    };
    let (fights, seconds) = (number("RP_FIGHTS", 16), number("RP_SECONDS", 8));
    let kinds = 2 * NEAR.len();
    let each = all_in_order(kinds * fights, |index| {
        let (kind, seed) = (index / fights, index % fights);
        hammered(kind / 2, kind % 2 == 1, seed, seconds)
    });
    for (kind, fights) in each.chunks(fights).enumerate() {
        let sum = fights
            .iter()
            .copied()
            .fold(Guarded::default(), |a, b| a + b);
        println!(
            "{:7} at one who {}: {}",
            NEAR[kind / 2].0,
            if kind % 2 == 1 { "blocks" } else { "stands" },
            told(sum)
        );
    }
}
