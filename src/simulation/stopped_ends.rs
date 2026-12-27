//! Hands and feet whose joints stand at their stops, under the floor's push.
//! A joint's stop (`soft.rs`, `solve_joint_limit`) is a soft spring on its
//! two pieces' turning together, so as weak as the lighter piece is light:
//! about 38 N m a radian at a wrist. And the floor pushes a hand or a foot
//! lying on it alone, a piece of half a kilogram or one: pressed down
//! through its joint by the body's weight, it turns under the floor's push
//! at its far end thirty times as easily as its forearm or shin would turn
//! with it. A knocked-out fighter that fell on its outstretched arm stood
//! its forearm upright on its fist, 350 to 500 N through the wrist; the
//! floor turned the fist flat within three steps and on, 65 degrees past
//! the wrist's range, while the stop gave 14 to 28 N m, and the wrist
//! slipped out of place (the Fight page's hard opponent against the boxer,
//! bout seed 1, 42.8 s). Ankles fold so under a fallen body in one random
//! fight in four.
//!
//! A real joint at the end of its range is bone on bone and ligament pulled
//! taut: what pushes one of its bones the way that would fold it further
//! pushes both as one piece. So here: where a side-view fighter's wrist or
//! ankle stands past its range, the floor's push on the hand or foot that
//! would fold it further moves the hand or foot and the piece before the
//! joint together, as one rigid piece; a push that would turn it back toward
//! its range still moves the hand or foot alone. The share grows from none at
//! the range's end to all of it [`FIRM_PAST`] beyond, so that a hand at
//! its stop is not pushed now alone and now with its forearm from one
//! substep to the next. Nothing pulls: a hand or foot the floor does not
//! push is as free as before.
//!
//! A foot its fighter stands on keeps the floor's push to itself. A real
//! foot bends at the toes as the shin leans over it; a foot of one stiff bone
//! (without `Materials::fighter_whole_feet`) cannot, so its ankle comes to its
//! soft stop there and the fighter stands on that: an early AI stepping
//! forward stood its rear ankle at it on a third of its steps. As its fighter goes down, a foot takes the
//! floor's push up with its shin over [`FOOT_HANDS_OVER`] substeps, and gives
//! it back as slowly when its legs bear the fighter again.

use super::sides::BonePiece;
use super::soft::JointTurn;
use super::*;

/// How far past its range, in radians (about 6 degrees), a joint passes all
/// of the floor's push on its hand or foot on to the piece before it.
const FIRM_PAST: f64 = 0.1;

/// Over how many substeps a foot takes up the floor's push with its shin,
/// or gives it back, as its fighter goes down or gets back on its legs.
const FOOT_HANDS_OVER: f64 = 12.0;

/// The way the floor pushes.
const UP: Vec2 = Vec2 { x: 0.0, y: -1.0 };

/// A hand or a foot whose joint stands past its range as the substep
/// begins.
#[derive(Clone, Debug)]
pub(super) struct StoppedEnd {
    /// The hand's or foot's piece, then the piece before its joint.
    pieces: [BonePiece; 2],
    /// Where the joint holds the hand or foot.
    anchor: Vec2,
    /// How far past its range the joint is turned, signed as it turns.
    past: f64,
    /// How much of a push that would fold the joint further both pieces
    /// take as one.
    share: f64,
}

impl World {
    /// Whether a foot's bone `bone` is one its fighter stands on: its
    /// fighter is on its feet, standing or stepping, or getting up with its
    /// legs under it (`rise.rs`). Only a fighter knocked out or fallen, lying
    /// where it fell, rests its weight on a foot as on any other part of it.
    fn stands_under_its_fighter(&self, bone: usize) -> bool {
        let body = self.bones[bone].body as usize;
        !self.fighter_fallen(body) || self.rises_on_its_legs(body)
    }

    /// Finds, as this substep begins, each side-view fighter's hand or foot
    /// whose joint stands past its range (`StoppedEnd`), among the joints
    /// that hold their bones with their flesh (`measure_joint_sides`).
    pub(super) fn measure_stopped_ends(&mut self) {
        self.stopped_ends.clear();
        let strength = self.materials.stops_bear_floor.clamp(0.0, 1.0);
        // A skeleton solved whole has its joints' ends in it.
        if strength <= 0.0 || self.one_skeleton.is_some() {
            return;
        }
        // A foot takes the floor's push up with its shin, or gives it back,
        // over `FOOT_HANDS_OVER` substeps as its fighter goes down or gets
        // back on its legs: the feet's hold carries what it gave from one
        // substep to the next (`warm_start_foot_holds`), and handed all at
        // once to foot and shin together, against an ankle still holding
        // the foot alone, it tore the ankle on the step of a knockout.
        self.foot_floor_shares.resize(self.bones.len(), 0.0);
        for bone in 0..self.bones.len() {
            if self.bones[bone].part != BonePart::Foot {
                continue;
            }
            let step = 1.0 / FOOT_HANDS_OVER;
            let share = self.foot_floor_shares[bone];
            self.foot_floor_shares[bone] = if self.stands_under_its_fighter(bone) {
                (share - step).max(0.0)
            } else {
                (share + step).min(1.0)
            };
        }
        let mut found: Vec<(usize, StoppedEnd)> = Vec::new();
        for (index, sides) in self.joint_sides.iter().enumerate() {
            let Some(sides) = sides else {
                continue;
            };
            let joint = self.bone_joints[index];
            let outer = self.bones[joint.b];
            if !matches!(outer.part, BonePart::Hand | BonePart::Foot)
                || (outer.part == BonePart::Foot && self.foot_floor_shares[joint.b] <= 0.0)
            {
                continue;
            }
            let Some(hold) = self.joint_hold(&joint) else {
                continue;
            };
            let past = hold.past(JointTurn::of(&joint, &self.bones).angle);
            if past == 0.0 {
                continue;
            }
            let [inner, end] = sides.pieces().clone();
            found.push((
                joint.b,
                StoppedEnd {
                    pieces: [end, inner],
                    anchor: lerp(outer.previous_a, outer.previous_b, joint.t_b),
                    past,
                    share: strength
                        * (past.abs() / FIRM_PAST).min(1.0)
                        * if outer.part == BonePart::Foot {
                            self.foot_floor_shares[joint.b]
                        } else {
                            1.0
                        },
                },
            ));
        }
        if found.is_empty() {
            return;
        }
        self.stopped_ends.resize(self.bones.len(), None);
        for (bone, stopped) in found {
            self.stopped_ends[bone] = Some(stopped);
        }
    }

    /// How a push on bone `bone` at `at`, the way `out`, is shared, where
    /// the bone is a hand or foot whose joint stands at its stop and the
    /// push would fold the joint further: the share of it that the hand or
    /// foot and the piece before its joint take as one piece, those two
    /// pieces, and their mass, their middle, and how hard they are to turn
    /// about it together.
    pub(super) fn pushed_through_its_stop(
        &self,
        bone: usize,
        at: Vec2,
        out: Vec2,
    ) -> Option<(f64, &[BonePiece; 2], (f64, Vec2, f64))> {
        let stopped = self.stopped_ends.get(bone)?.as_ref()?;
        // The push turns the hand or foot about its joint the way it is
        // already past its range.
        if cross(subtract(at, stopped.anchor), out) * stopped.past <= 0.0 {
            return None;
        }
        let together = Self::pieces_together(&stopped.pieces)?;
        Some((stopped.share, &stopped.pieces, together))
    }

    /// How readily `piece`, a hand's or a foot's, moves up where the floor
    /// pushes it at `at`: one over its mass there, shared with the piece
    /// before its joint where that joint stands at its stop and the push
    /// would fold it further (`pushed_through_its_stop`).
    pub(super) fn give_to_floor(&self, piece: &BonePiece, at: Vec2) -> f64 {
        let lever = subtract(at, piece.centre);
        let alone = 1.0 / piece.mass + lever.x * lever.x / piece.inertia;
        match self.pushed_through_its_stop(piece.bone, at, UP) {
            Some((share, _, (mass, middle, inertia))) => {
                let across = at.x - middle.x;
                (1.0 - share) * alone + share * (1.0 / mass + across * across / inertia)
            }
            None => alone,
        }
    }

    /// Gives `piece`, a hand's or a foot's, the floor's push `push` at
    /// `at`, over a substep `h` long: the part of it up or down shared with
    /// the piece before its joint where that joint stands at its stop and
    /// the push would fold it further, the two moved as one piece
    /// (`pushed_through_its_stop`); the rest, and the floor's grip across,
    /// on the piece alone.
    pub(super) fn push_from_floor(&mut self, piece: &BonePiece, at: Vec2, push: Vec2, h: f64) {
        let lever = subtract(at, piece.centre);
        let through = self
            .pushed_through_its_stop(piece.bone, at, UP)
            .filter(|_| push.y < 0.0)
            .map(|(share, pieces, _)| (share, pieces.clone()));
        match through {
            Some((share, pieces)) => {
                let shared = Vec2 {
                    x: 0.0,
                    y: push.y * share,
                };
                self.push_piece(piece, lever, subtract(push, shared), h);
                self.push_together(&pieces, at, shared, h);
            }
            None => self.push_piece(piece, lever, push, h),
        }
    }

    /// Lifts each hand or foot whose joint stands at its stop, an end of its
    /// bone sunk below the floor, back toward it with the piece before its
    /// joint as one piece, by the share of the lift the two take together
    /// (`pushed_through_its_stop`); the floor lifts what is left of it as
    /// it lifts every sunken bone (`lift_sunk_bones_with_flesh`). Lifted
    /// alone, a foot under a fallen fighter's shin is turned about its
    /// ankle by the floor a substep at a time, further past its range.
    pub(super) fn lift_stopped_ends(&mut self, floor_y: f64) {
        if self.stopped_ends.is_empty() {
            return;
        }
        let up = UP;
        let mut lifted = false;
        for index in 0..self.stopped_ends.len() {
            if self.stopped_ends[index].is_none() {
                continue;
            }
            for end in 0..2 {
                let bone = self.bones[index];
                let (now, was) = if end == 0 {
                    (bone.a, bone.previous_a)
                } else {
                    (bone.b, bone.previous_b)
                };
                let sunk = now.y - floor_y;
                if sunk <= 0.0 {
                    continue;
                }
                let Some((share, pieces, (mass, middle, inertia))) =
                    self.pushed_through_its_stop(index, was, up)
                else {
                    continue;
                };
                let arm = cross(subtract(was, middle), up);
                let give = 1.0 / mass + arm * arm / inertia;
                let pieces = pieces.clone();
                self.push_together(&pieces, was, scale(up, share * sunk / give), 1.0);
                lifted = true;
            }
        }
        if lifted {
            self.move_flesh_with_sides();
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::many_falls::{bodies_for, fighters_on, joint_by_joint, Changed, Judged};
    use super::super::on_all_cores::all_in_order;
    use super::super::side_fights::JOINT_FOLDS_DEG;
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

    /// Falls onto a foot and falls onto a hand, each with the joint it folds
    /// past its range when the floor pushes that foot or hand alone, on every
    /// body tried or nearly (`many_falls`). Which falls do depends on how the AI
    /// stands and moves: `print_falls_onto_ends` finds them again for a new one
    /// (the wrist's, for the AI on whole feet, 2026-12-23). These are for joints
    /// solved one by one, moved by the sandbox's AI.
    const FALLS: [(&str, &[(Fall, Hinge)]); 2] = [
        (
            "ankle",
            &[
                ((Move::StepOut, 12, -140.0), Hinge::Ankle(Side::Lead)),
                ((Move::StepOut, 16, -140.0), Hinge::Ankle(Side::Lead)),
                ((Move::StepIn, 16, -120.0), Hinge::Ankle(Side::Lead)),
                ((Move::Cross, 12, 60.0), Hinge::Ankle(Side::Rear)),
                ((Move::Jab, 16, 60.0), Hinge::Ankle(Side::Rear)),
                ((Move::StepIn, 12, 80.0), Hinge::Ankle(Side::Rear)),
            ],
        ),
        (
            "wrist",
            &[
                ((Move::Jab, 24, 40.0), Hinge::Wrist(Side::Lead)),
                ((Move::Cross, 6, -140.0), Hinge::Wrist(Side::Lead)),
                ((Move::Cross, 14, 60.0), Hinge::Wrist(Side::Lead)),
                ((Move::Cross, 6, -100.0), Hinge::Wrist(Side::Lead)),
                ((Move::Cross, 6, -60.0), Hinge::Wrist(Side::Lead)),
                ((Move::Jab, 10, 60.0), Hinge::Wrist(Side::Lead)),
                ((Move::Jab, 18, -140.0), Hinge::Wrist(Side::Rear)),
                ((Move::Cross, 20, -140.0), Hinge::Wrist(Side::Rear)),
                ((Move::StepIn, 20, 60.0), Hinge::Wrist(Side::Rear)),
                ((Move::Cross, 20, 40.0), Hinge::Wrist(Side::Rear)),
                ((Move::StepIn, 10, 60.0), Hinge::Wrist(Side::Rear)),
                ((Move::Cross, 20, -100.0), Hinge::Wrist(Side::Rear)),
            ],
        ),
    ];

    /// The same for the game's fighters, on a skeleton solved whole: the falls
    /// that fold a wrist or an ankle there the farthest with those joints' ends
    /// taken away (2026-12-26; the wrist's for the AI on shoulder blades,
    /// 2026-12-27). Few fold a wrist, whose own spring holds it.
    const FALLS_WHOLE: [(&str, &[(Fall, Hinge)]); 2] = [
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
                ((Move::Cross, 18, 100.0), Hinge::Wrist(Side::Lead)),
                ((Move::StepIn, 12, 80.0), Hinge::Wrist(Side::Lead)),
                ((Move::Cross, 10, 80.0), Hinge::Wrist(Side::Lead)),
                ((Move::Jab, 4, 80.0), Hinge::Wrist(Side::Rear)),
                ((Move::StepIn, 6, 80.0), Hinge::Wrist(Side::Rear)),
                ((Move::Jab, 18, 80.0), Hinge::Wrist(Side::Rear)),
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
    /// fighters that have stood for `STANDS`; the floor pushes a hand or foot
    /// at its stop with the piece before its joint, or `alone`; on a skeleton
    /// solved whole, whose joints' ends hold with all behind them, `alone` takes
    /// those ends away (`World::take_joint_ends_away`).
    fn knocked_down(
        stood: &World,
        (made, delay, shove): Fall,
        alone: bool,
    ) -> [(f64, bool); HINGES.len()] {
        let mut world = stood.clone();
        if alone {
            world.materials.stops_bear_floor = 0.0;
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
    /// the foot and the piece before its joint as one once the joint stands at
    /// its stop, so that the wrists and the ankles stay near their ranges.
    /// Pushed alone, the hand or the foot is turned on past them by the body's
    /// weight: a fighter of before, knocked out onto its outstretched arm,
    /// folded its wrist 65 degrees past its range, and it tore. The game's
    /// fighters, and two whose joints are solved one by one, as the sandbox's
    /// boxer's are.
    #[test]
    fn a_fighter_knocked_out_onto_a_hand_or_a_foot_keeps_its_joint_near_its_range() {
        judge_falls_onto_ends(&[]).settle();
        judge_falls_onto_ends(&joint_by_joint()).settle();
    }

    /// Finds falls for `FALLS` again, once a new AI's fighters fall otherwise:
    /// plays every move let go early to late and shoved back or forward, on the
    /// game's body and on the bodies built slightly another way (`many_falls`),
    /// with the hand or foot pushed alone, and prints the falls that fold each
    /// joint the farthest on average over the bodies, and on how many of them
    /// by 5 degrees or more (`cargo test --release --lib
    /// print_falls_onto_ends -- --ignored --nocapture`; some four minutes on
    /// one of GitHub's computers, `tools\cloud_readout.ps1`; `RP_SET` lays
    /// settings over every body, `one_skeleton=false` for joints solved one by
    /// one).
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
        let bodies = bodies_for(&laid);
        for body in &bodies {
            let mut changed =
                crate::parse_settings(&[body.to_string()]).expect("a body's settings");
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
                    sum.0 += past / bodies.len() as f64;
                    sum.1 += usize::from(*past >= 5.0);
                }
            }
        }
        for (place, hinge) in HINGES.iter().enumerate() {
            let mut order: Vec<usize> = (0..falls.len()).collect();
            order.sort_by(|&p, &q| folded[q][place].0.total_cmp(&folded[p][place].0));
            println!("{hinge:?}, pushed alone, over {} bodies:", bodies.len());
            for &index in order.iter().take(14) {
                let ((made, delay, shove), (past, bodies)) = (falls[index], folded[index][place]);
                println!("  {made:?} {delay} steps, {shove:+.0} N s: {past:.1} degrees, 5 or more on {bodies}");
            }
        }
    }

    /// The ankles and the wrists are each judged by how far they fold on
    /// average over the falls onto them, against how far they do with the foot
    /// or hand pushed alone: on 14 sound bodies an ankle 5 degrees against 17
    /// to 18, a wrist 0.39 to 0.48 times as far, and none in any fall more than
    /// 18. On a skeleton solved whole the ankles fold 1 degree and the wrists
    /// less, against over 100 and 15 with their ends taken away.
    pub(in crate::simulation) fn judge_falls_onto_ends(changed: &Changed) -> Judged {
        let mut stood = fighters_on(changed, 1.0);
        let dt = stood.materials.fixed_dt;
        for _ in 0..STANDS {
            stood.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        let mut judged = Judged::default();
        // The farthest any of the four folds in any fall, and which in which.
        let mut most = (0.0, String::new());
        let falls = if stood.one_skeleton.is_some() {
            FALLS_WHOLE
        } else {
            FALLS
        };
        for (joint, falls) in falls {
            let played = all_in_order(2 * falls.len(), |index| {
                knocked_down(&stood, falls[index / 2].0, index % 2 == 1)
            });
            // On average over the falls: with the piece before it, and alone.
            let mut means = [0.0; 2];
            for (&((made, delay, shove), onto), ways) in falls.iter().zip(played.chunks(2)) {
                let fall = format!("{made:?} {delay} steps, {shove:+.0} N s");
                let place = HINGES.iter().position(|&hinge| hinge == onto);
                let place = place.expect("one of the four");
                judged.fall(format!(
                    "{fall}: {onto:?} {:.1} degrees past its range, {:.1} pushed alone",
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
            let [with, alone] = means;
            let reads = format!(
                "the {joint} folds {with:.1} degrees past its range on average, {alone:.1} pushed alone"
            );
            judged.ask(alone >= 3.0, || {
                format!("{reads}: these falls show nothing")
            });
            judged.number(with < 0.7 * alone, reads);
        }
        judged.number(
            most.0 < JOINT_FOLDS_DEG,
            format!("the farthest of all {:.1} ({})", most.0, most.1),
        );
        judged
    }

    /// The floor's push is passed on only for a fighter that is down: one on
    /// its feet plays bit for bit as it does with nothing passed on.
    #[test]
    fn a_fighter_on_its_feet_is_left_as_it_was() {
        let played = |passes: f64| {
            let mut materials = Materials::default();
            materials.stops_bear_floor = passes;
            let mut world = create_side_fighters(materials);
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(1);
            for _ in 0..150 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        input.moves[body] = Some((body, made));
                    }
                }
                world.step(dt, &input, SCENARIO_WIDTH);
            }
            assert!(!world.fighter_fallen(0) && !world.fighter_fallen(1));
            crate::inspect::digest(&world)
        };
        assert_eq!(played(1.0), played(0.0));
    }
}
