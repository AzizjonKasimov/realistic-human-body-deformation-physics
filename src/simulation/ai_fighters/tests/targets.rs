//! What a punch is aimed at, his head or his body (`mover::Target`), it goes to through all else of him: from each distance
//! what a punch at either does (`cargo test --release --lib print_targets -- --ignored --nocapture`, `RP_AIS` for a training run's
//! AI).

use super::*;
use crate::simulation::on_all_cores::all_in_order;

/// What a punch did: what it landed on, how fast, and how much it hurt his body, as a share of the most one can.
#[derive(Clone, Copy, Debug)]
struct Landed {
    apart: f64,
    on: Option<(Struck, f64)>,
    hurt: f64,
    /// How far over where they were the puncher's hips rose within a second and a half, in centimetres, and whether he went down.
    rose: f64,
    fell: bool,
}

/// `made` by the left fighter at one who stands `apart` from him, and blocks or not, thrown `later` steps after both stand there.
fn punched(made: Move, apart: f64, blocks: bool, later: usize) -> Landed {
    let mut world = fighters_at(apart);
    for step in 0..75 + later {
        let keys = [(1, Move::Block(true))];
        step_world(&mut world, if blocks && step == 50 { &keys } else { &[] });
    }
    let stands = [0, 1].map(|body| world.fighter_stands(body).expect("a fighter"));
    let mut seen = Landed {
        apart: (stands[1] - stands[0]) / crate::world_frame().height,
        on: None,
        hurt: 0.0,
        rose: 0.0,
        fell: false,
    };
    let cm = 0.1 * world.mm_per_px();
    let rig = crate::simulation::reading::fighter_of(&world, 0).0;
    let stood = world.bones[rig.pelvis].b.y;
    for step in 0..90 {
        let keys = [(0, made)];
        step_world(&mut world, if step == 0 { &keys } else { &[] });
        seen.rose = (seen.rose).max((stood - world.bones[rig.pelvis].b.y) * cm);
        seen.fell |= world.fighter_fallen(0);
        let landed = world.landed_punches().iter().find(|punch| punch.by == 0);
        seen.on = (seen.on).or(landed.map(|punch| (punch.struck, punch.speed)));
        seen.hurt = (world.winded(1)).map_or(seen.hurt, |(_, hurts)| seen.hurt.max(hurts));
    }
    seen
}

#[test]
#[ignore = "prints what punches at a head and at a body do; run with --ignored --nocapture"]
fn print_targets() {
    for (made, blocks) in [
        (Move::Punch, false),
        (Move::BodyPunch, false),
        (Move::BodyPunch, true),
        (Move::Punch, true),
    ] {
        let only = std::env::var("RP_ONLY").unwrap_or_default();
        if !only.is_empty() && format!("{made:?}{}", u8::from(blocks)) != only {
            continue;
        }
        println!(
            "{made:?}{}: hip to hip, what it landed on, m/s, % of the most one can hurt, cm his hips rose",
            if blocks { " at one who blocks" } else { "" }
        );
        let thrown = all_in_order(43 * 2, |at| {
            punched(made, 0.22 + 0.01 * (at / 2) as f64, blocks, 7 * (at % 2))
        });
        let told: Vec<String> = (thrown.iter())
            .map(|punch| {
                let on = punch
                    .on
                    .map_or("-".to_string(), |(on, speed)| format!("{on:?} {speed:.0}"));
                let fell = if punch.fell { " FELL" } else { "" };
                format!(
                    "{:.2} {on} {:.0} up {:.0}{fell}",
                    punch.apart,
                    100.0 * punch.hurt,
                    punch.rose
                )
            })
            .collect();
        for line in told.chunks(8) {
            println!("  {}", line.join(" | "));
        }
    }
}

/// Chest to chest and from farther off, a punch at his head lands there, past his chest, and a punch at his body lands there,
/// past his arms, and hurts him (the user, 2027-01-02: "if they're aiming for the head, then they can go through other body parts
/// and then just like hit the head", "I still want to be able to do body hits as well").
#[test]
fn a_punch_lands_on_what_it_is_aimed_at() {
    for (made, aimed) in [(Move::Punch, Struck::Head), (Move::BodyPunch, Struck::Body)] {
        for (name, from) in [("chest to chest", 0.26), ("in reach", 0.44)] {
            let thrown = all_in_order(12, |at| punched(made, from + 0.01 * at as f64, false, 0));
            for punch in &thrown {
                println!("{made:?} {name}: {punch:?}");
            }
            let on = |part: Struck| {
                (thrown.iter())
                    .filter(|punch| punch.on.is_some_and(|on| on.0 == part))
                    .count()
            };
            let hurt = thrown.iter().filter(|punch| punch.hurt > 0.0).count();
            assert_eq!(
                on(aimed),
                thrown.iter().filter(|punch| punch.on.is_some()).count(),
                "{made:?}s landed elsewhere"
            );
            assert!(
                on(aimed) >= 7,
                "{} of 12 {made:?}s {name} landed",
                on(aimed)
            );
            assert!(
                made == Move::Punch || hurt >= 6,
                "{hurt} of 12 {made:?}s {name} hurt him"
            );
        }
    }
}

/// The arms of one who blocks stop a punch at his body too, which hurts him far less.
#[test]
fn a_block_stops_punches_at_the_body() {
    let thrown = |blocks: bool| -> Vec<Landed> {
        all_in_order(12, |at| {
            punched(Move::BodyPunch, 0.44 + 0.01 * at as f64, blocks, 0)
        })
    };
    let hurt = |thrown: &[Landed]| thrown.iter().map(|punch| punch.hurt).sum::<f64>();
    let (blocked, open) = (thrown(true), thrown(false));
    for (stopped, punch) in blocked.iter().zip(&open) {
        println!("blocked {stopped:?}; open {punch:?}");
    }
    let on_arms = blocked
        .iter()
        .filter(|punch| matches!(punch.on, Some((Struck::Arm, _))))
        .count();
    assert!(on_arms >= 9, "{on_arms} of 12 landed on his arms");
    assert!(
        hurt(&blocked) < 0.6 * hurt(&open),
        "blocked {:.2}, open {:.2}",
        hurt(&blocked),
        hurt(&open)
    );
}

/// How often a fighter falls after his own punch, from each distance, at one who stays up and at one whom it knocks out (`RP_AIS`).
#[test]
#[ignore = "prints how often a puncher falls; run with --ignored --nocapture"]
fn print_falls_of_punchers() {
    for made in [Move::Punch, Move::BodyPunch] {
        for knocks_out in [true, false] {
            if made == Move::BodyPunch && knocks_out {
                continue;
            }
            let tries = all_in_order(48, |at| {
                let apart = 0.24 + 0.03 * (at % 12) as f64;
                let mut world = fighters_at(apart);
                for _ in 0..75 + 5 * (at / 12) {
                    step_world(&mut world, &[]);
                }
                if knocks_out {
                    world.set_setting("knockout_turn", "8").expect("a setting");
                }
                let mut fell = false;
                for step in 0..120 {
                    let keys = [(0, made)];
                    step_world(&mut world, if step == 0 { &keys } else { &[] });
                    fell |= world.fighter_fallen(0);
                }
                (fell, world.fighter_fallen(1) || world.knocked_out(1))
            });
            let by: Vec<String> = (0..12)
                .map(|near| {
                    let of: Vec<_> = tries.iter().skip(near).step_by(12).collect();
                    let falls = of.iter().filter(|(fell, _)| *fell).count();
                    format!("{:.2}: {falls}", 0.24 + 0.03 * near as f64)
                })
                .collect();
            let out = tries.iter().filter(|(_, out)| *out).count();
            println!("{made:?}, knockouts {knocks_out} ({out} of 48 down or out): he falls, of 4, from {}", by.join(", "));
        }
    }
}
