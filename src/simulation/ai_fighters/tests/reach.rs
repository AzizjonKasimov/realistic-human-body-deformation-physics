//! From how far away an AI's punches land (`cargo test --release --lib
//! print_reach -- --ignored --nocapture`, `RP_AIS` for a training run's AI):
//! two fighters built from near to far stand a second and a half in their
//! stance, then the left one is told one jab, or one cross, and the right one
//! nothing. For each distance: how far apart they stand as the key is pressed,
//! where the puncher's shoulders and the other's head are by then against
//! where each stands, and whether the fist lands on the head and how fast.
//! `print_ai_diagnosis` throws them from three distances; one a centimetre and
//! a half nearer or farther can part a hit from a miss.

use super::*;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::fighter_of;

/// The distances the fighters are built at, in hundredths of a body height.
const FROM: usize = 48;
const TO: usize = 66;
/// How long they stand before the key, and how long the punch is watched, in
/// steps.
const STANDING: usize = 90;
const WATCHED: usize = 60;

/// One punch from one distance: how far apart the two stand at its key, the
/// puncher's shoulders and hips and the other's skull forward of where each
/// stands, in body heights, and the speed it landed on the head at.
struct Thrown {
    apart: f64,
    shoulders: f64,
    hips: f64,
    skull: f64,
    landed: Option<f64>,
}

fn throw(made: Move, spacing: f64) -> Thrown {
    let mut world = fighters_at(spacing);
    for _ in 0..STANDING {
        step_world(&mut world, &[]);
    }
    let height = crate::world_frame().height;
    let stands = [0, 1].map(|body| world.fighter_stands(body).expect("a fighter"));
    let rigs = [0, 1].map(|body| fighter_of(&world, body).0);
    let middle = |bones: &[usize]| {
        let sum: f64 = bones.iter().map(|&bone| world.bones[bone].a.x).sum();
        sum / bones.len() as f64
    };
    let mut thrown = Thrown {
        apart: (stands[1] - stands[0]) / height,
        shoulders: (middle(&rigs[0].upper_arms) - stands[0]) / height,
        hips: (middle(&[rigs[0].pelvis]) - stands[0]) / height,
        skull: (stands[1] - middle(&[rigs[1].skull])) / height,
        landed: None,
    };
    for step in 0..WATCHED {
        let keys = [(0, made)];
        step_world(&mut world, if step == 0 { &keys } else { &[] });
        let on_the_head = world
            .landed_punches()
            .iter()
            .find(|punch| punch.by == 0 && punch.struck == Struck::Head);
        if let (Some(punch), None) = (on_the_head, thrown.landed) {
            thrown.landed = Some(punch.speed);
        }
    }
    thrown
}

#[test]
#[ignore = "prints from how far an AI's punches land; run with --ignored --nocapture"]
fn print_reach() {
    for made in [Move::Jab, Move::Cross] {
        let thrown = all_in_order(TO - FROM + 1, |at| throw(made, (FROM + at) as f64 / 100.0));
        println!("{made:?}, built apart, standing apart at the key, landing on the head at:");
        for (at, thrown) in thrown.iter().enumerate() {
            println!(
                "  {:.2}  {:.3}  {}",
                (FROM + at) as f64 / 100.0,
                thrown.apart,
                thrown
                    .landed
                    .map_or("missed".to_string(), |speed| format!("{speed:.1} m/s"))
            );
        }
        let mean = |of: fn(&Thrown) -> f64| {
            thrown.iter().map(of).sum::<f64>() / thrown.len() as f64 * 175.0
        };
        let farthest = thrown
            .iter()
            .filter(|thrown| thrown.landed.is_some())
            .map(|thrown| thrown.apart)
            .fold(0.0, f64::max);
        println!(
            "  farthest that landed: {farthest:.3} body heights apart; the puncher's shoulders {:+.1} cm and its hips {:+.1} cm forward of where it stands, the other's skull {:+.1} cm",
            mean(|thrown| thrown.shoulders),
            mean(|thrown| thrown.hips),
            mean(|thrown| thrown.skull),
        );
    }
}
