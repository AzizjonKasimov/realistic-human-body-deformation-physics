//! What a rock does to an AI's fighter standing in its guard (`cargo test
//! --release --lib print_rocked -- --ignored --nocapture`, `RP_AIS=RUN\ais`
//! for a run's AIs, `RP_SET` for settings): the right fighter is rocked by a
//! blow of each turning `RP_ROCK_TURNS` names (23,28,33 rad/s if not: 10%,
//! 50% and 90% of concussing, Rowson et al. 2012), with no punch, so that
//! what follows is the rock's alone (`rocked.rs`); the left stands 0.9 body
//! heights off, told nothing. Four plays a turning, each rocked a few steps
//! later than the last. Each tenth of a second for the first, and for every
//! play: how far its hips and head sank, how far its hands stood off their
//! guards, whether it went down, and when it stood again.

use super::*;

/// How long a play goes on after the rock, in seconds.
const AFTER_SECONDS: f64 = 20.0;

#[test]
#[ignore = "prints what a rock does to an AI's standing fighter; run with --ignored --nocapture"]
fn print_rocked() {
    let turns: Vec<f64> = std::env::var("RP_ROCK_TURNS").map_or(vec![23.0, 28.0, 33.0], |text| {
        text.split(',')
            .map(|turn| turn.trim().parse().expect("a turning in rad/s"))
            .collect()
    });
    let plays = 4;
    for &turn in &turns {
        println!("rocked by a blow turning the head {turn:.0} rad/s:");
        for play in 0..plays {
            let mut world = fighters_at(0.9);
            let dt = world.materials.fixed_dt;
            for _ in 0..(120 + 7 * play) {
                step_world(&mut world, &[]);
            }
            let hips_at = |world: &World| {
                world.bones[world.bodies[1].fighter.as_ref().expect("a fighter").pelvis]
                    .a
                    .y
            };
            let head_at = |world: &World| {
                let skull = world.bodies[1].fighter.as_ref().expect("a fighter").skull;
                0.5 * (world.bones[skull].a.y + world.bones[skull].b.y)
            };
            let cm = world.mm_per_px() / 10.0;
            let (hips0, head0) = (hips_at(&world), head_at(&world));
            world.rock(1, turn);
            let (mut sank, mut head_sank, mut off_most) = (0.0f64, 0.0f64, 0.0f64);
            let mut down_at = None;
            let mut up_at = None;
            let steps = (AFTER_SECONDS / dt) as usize;
            for step in 0..steps {
                step_world(&mut world, &[]);
                let t = (step + 1) as f64 * dt;
                let hips = (hips_at(&world) - hips0) * cm;
                let head = (head_at(&world) - head0) * cm;
                let off = world
                    .guard_off(1, Side::Lead)
                    .max(world.guard_off(1, Side::Rear))
                    * 100.0;
                let down = world.fighter_fallen(1);
                if !down {
                    sank = sank.max(hips);
                    head_sank = head_sank.max(head);
                    off_most = off_most.max(off);
                }
                if down && down_at.is_none() {
                    down_at = Some(t);
                }
                if !down && down_at.is_some() && up_at.is_none() {
                    up_at = Some(t);
                }
                if play == 0 && down && (step + 1) % 60 == 0 {
                    println!("  {t:4.1} s: {}", fighter_state(&world, 1));
                }
                if play == 0 && (step + 1) % 6 == 0 && t <= 3.0 {
                    println!(
                        "  {t:4.1} s: tone {:.2}, hips {hips:+5.1} cm, head {head:+5.1} cm (down is +), hands off their guards {off:4.0} cm, {}",
                        world.rock_tone(1),
                        if down { "down" } else { "up" }
                    );
                }
            }
            println!(
                "  play {play}: while up, hips sank {sank:.1} cm at most, head {head_sank:.1} cm, hands {off_most:.0} cm off their guards; {}",
                match (down_at, up_at) {
                    (Some(down), Some(up)) => format!("down at {down:.2} s, up at {up:.2} s"),
                    (Some(down), None) => format!("down at {down:.2} s, still down at {AFTER_SECONDS:.0} s"),
                    _ => "stayed up".to_string(),
                }
            );
        }
    }
}
