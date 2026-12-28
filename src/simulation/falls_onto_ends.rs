//! Falls onto a hand or a foot, whose joint the floor folds against the end of its
//! range with the body's weight behind it (`many_falls.rs`). Tests only.

use super::many_falls::{fighters_on, Changed, Judged, BODIES};
use super::on_all_cores::all_in_order;
use super::side_fights::JOINT_FOLDS_DEG;
use super::*;
use crate::profile::{Hinge, Side};
use crate::scenarios::SCENARIO_WIDTH;

/// A fall: the move the right fighter makes, how many steps into it it is
/// let go limp, and how hard it is shoved over as it goes, in newton
/// seconds: back, or forward below 0.
type Fall = (Move, usize, f64);

/// The joints of a fighter's hands and feet.
const HINGES: [Hinge; 4] = [
    Hinge::Wrist(Side::Lead),
    Hinge::Wrist(Side::Rear),
    Hinge::Ankle(Side::Lead),
    Hinge::Ankle(Side::Rear),
];

/// Falls onto a foot and falls onto a hand, each with the joint it folds the farthest
/// with those joints' ends taken away (2026-12-26; the wrist's for the one body of
/// the sandbox and the game, 2026-12-27). Which falls do depends on how the AI
/// stands and moves: `print_falls_onto_ends` finds them again for a new one. Few
/// fold a wrist, whose own spring holds it.
const FALLS: [(&str, &[(Fall, Hinge)]); 2] = [
    (
        "ankle",
        &[
            ((Move::StepIn, 18, -140.0), Hinge::Ankle(Side::Lead)),
            ((Move::StepIn, 4, 100.0), Hinge::Ankle(Side::Lead)),
            ((Move::StepOut, 12, -140.0), Hinge::Ankle(Side::Lead)),
            ((Move::Jab, 8, -140.0), Hinge::Ankle(Side::Rear)),
            ((Move::Cross, 10, -100.0), Hinge::Ankle(Side::Rear)),
            ((Move::StepOut, 16, -140.0), Hinge::Ankle(Side::Rear)),
        ],
    ),
    (
        "wrist",
        &[
            ((Move::Cross, 16, 100.0), Hinge::Wrist(Side::Lead)),
            ((Move::Cross, 10, 60.0), Hinge::Wrist(Side::Lead)),
            ((Move::Jab, 12, -100.0), Hinge::Wrist(Side::Lead)),
            ((Move::Jab, 20, 40.0), Hinge::Wrist(Side::Rear)),
            ((Move::Jab, 4, 80.0), Hinge::Wrist(Side::Rear)),
            ((Move::StepIn, 6, 80.0), Hinge::Wrist(Side::Rear)),
        ],
    ),
];

/// How long two fighters stand before the right one makes its move, and
/// how long a fall is followed once it is let go, in steps: by then its
/// hands and feet have folded as far as they do.
const STANDS: usize = 80;
const FALLS_FOR: usize = 60;

/// The farthest each wrist and ankle of the right fighter (`HINGES`) stands
/// past its range in `fall`, its own muscles not pushing it there, in
/// degrees, and whether it slips out of place or tears. `stood` are two
/// fighters that have stood for `STANDS`; `unstopped`, with those joints' ends taken
/// away (`World::take_joint_ends_away`).
fn knocked_down(
    stood: &World,
    (made, delay, shove): Fall,
    unstopped: bool,
) -> [(f64, bool); HINGES.len()] {
    let mut world = stood.clone();
    if unstopped {
        world.take_joint_ends_away();
    }
    let rig = world.bodies[1].fighter.clone().expect("a fighter");
    let joints = HINGES.map(|hinge| rig.hinge(hinge));
    let dt = world.materials.fixed_dt;
    let mut folded = [0.0_f64; HINGES.len()];
    for step in 0..=delay + FALLS_FOR {
        let mut input = InputState::default();
        if step == 0 {
            input.moves[0] = Some((1, made));
        }
        if step == delay {
            world.drop_fighter(1, 10.0, shove);
        }
        world.step(dt, &input, SCENARIO_WIDTH);
        for bent in crate::inspect::bent_joints(&world) {
            let place = joints.iter().position(|&joint| joint == bent.joint);
            if let (Some(place), false) = (place, bent.driven) {
                folded[place] = folded[place].max(bent.past.abs().to_degrees());
            }
        }
    }
    std::array::from_fn(|place| {
        let joint = world.bone_joints[joints[place]];
        (folded[place], joint.subluxated || joint.broken)
    })
}

/// A fighter knocked out as it punches falls onto the arm it had out, and
/// one knocked out stepping onto its feet: the floor pushes the hand or
/// the foot against the end of its joint's range with the body's weight behind
/// it, and the wrists and the ankles stay near their ranges. A fighter of before,
/// knocked out onto its outstretched arm,
/// folded its wrist 65 degrees past its range, and it tore.
#[test]
fn a_fighter_knocked_out_onto_a_hand_or_a_foot_keeps_its_joint_near_its_range() {
    judge_falls_onto_ends(&[]).settle();
}

/// Finds falls for `FALLS` again, once a new AI's fighters fall otherwise:
/// plays every move let go early to late and shoved back or forward, on the
/// game's body and on the bodies built slightly another way (`many_falls`),
/// with those joints' ends taken away, and prints the falls that fold each
/// joint the farthest on average over the bodies, and on how many of them
/// by 5 degrees or more (`cargo test --release --lib
/// print_falls_onto_ends -- --ignored --nocapture`; some four minutes on
/// one of GitHub's computers, `tools\cloud_readout.ps1`; `RP_SET` lays
/// settings over every body).
#[test]
#[ignore = "searches many falls for those that fold a wrist or an ankle; run with --ignored --nocapture"]
fn print_falls_onto_ends() {
    let mut falls: Vec<Fall> = Vec::new();
    for made in [Move::Jab, Move::Cross, Move::StepIn, Move::StepOut] {
        for delay in [4, 6, 8, 10, 12, 14, 16, 18, 20, 24] {
            for shove in [-140.0, -100.0, -60.0, 40.0, 60.0, 80.0, 100.0] {
                falls.push((made, delay, shove));
            }
        }
    }
    let mut folded = vec![[(0.0, 0); HINGES.len()]; falls.len()];
    let laid = std::env::var("RP_SET").map_or(Vec::new(), |set| {
        crate::parse_settings(&[set]).expect("RP_SET takes NAME=VALUE")
    });
    for body in BODIES {
        let mut changed = crate::parse_settings(&[body.to_string()]).expect("a body's settings");
        changed.extend_from_slice(&laid);
        let mut stood = fighters_on(&changed, 1.0);
        let dt = stood.materials.fixed_dt;
        for _ in 0..STANDS {
            stood.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        let played = all_in_order(falls.len(), |index| {
            knocked_down(&stood, falls[index], true)
        });
        for (sums, fall) in folded.iter_mut().zip(&played) {
            for (sum, (past, _)) in sums.iter_mut().zip(fall) {
                sum.0 += past / BODIES.len() as f64;
                sum.1 += usize::from(*past >= 5.0);
            }
        }
    }
    for (place, hinge) in HINGES.iter().enumerate() {
        let mut order: Vec<usize> = (0..falls.len()).collect();
        order.sort_by(|&p, &q| folded[q][place].0.total_cmp(&folded[p][place].0));
        println!("{hinge:?}, unstopped, over {} bodies:", BODIES.len());
        for &index in order.iter().take(14) {
            let ((made, delay, shove), (past, bodies)) = (falls[index], folded[index][place]);
            println!("  {made:?} {delay} steps, {shove:+.0} N s: {past:.1} degrees, 5 or more on {bodies}");
        }
    }
}

/// The ankles and the wrists are each judged by how far they fold on
/// average over the falls onto them, against how far they do with their ends
/// taken away: the ankles 1 degree and the wrists less, against over 100 and 15.
pub(super) fn judge_falls_onto_ends(changed: &Changed) -> Judged {
    let mut stood = fighters_on(changed, 1.0);
    let dt = stood.materials.fixed_dt;
    for _ in 0..STANDS {
        stood.step(dt, &InputState::default(), SCENARIO_WIDTH);
    }
    let mut judged = Judged::default();
    // The farthest any of the four folds in any fall, and which in which.
    let mut most = (0.0, String::new());
    for (joint, falls) in FALLS {
        let played = all_in_order(2 * falls.len(), |index| {
            knocked_down(&stood, falls[index / 2].0, index % 2 == 1)
        });
        // On average over the falls: as they are, and unstopped.
        let mut means = [0.0; 2];
        for (&((made, delay, shove), onto), ways) in falls.iter().zip(played.chunks(2)) {
            let fall = format!("{made:?} {delay} steps, {shove:+.0} N s");
            let place = HINGES.iter().position(|&hinge| hinge == onto);
            let place = place.expect("one of the four");
            judged.fall(format!(
                "{fall}: {onto:?} {:.1} degrees past its range, {:.1} unstopped",
                ways[0][place].0, ways[1][place].0
            ));
            for (mean, way) in means.iter_mut().zip(ways) {
                *mean += way[place].0 / falls.len() as f64;
            }
            for (hinge, &(folded, hurt)) in HINGES.iter().zip(&ways[0]) {
                if folded > most.0 {
                    most = (folded, format!("{hinge:?}, {fall}"));
                }
                judged.ask(!hurt, || format!("{fall}: {hinge:?} slipped or tore"));
            }
        }
        let [with, without] = means;
        let reads = format!(
            "the {joint} folds {with:.1} degrees past its range on average, {without:.1} unstopped"
        );
        judged.ask(without >= 3.0, || {
            format!("{reads}: these falls show nothing")
        });
        judged.number(with < 0.7 * without, reads);
    }
    judged.number(
        most.0 < JOINT_FOLDS_DEG,
        format!("the farthest of all {:.1} ({})", most.0, most.1),
    );
    judged
}
