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
//! joint together, as one rigid piece, as a braced arm takes a blow
//! (`mover.rs`, `struck_pieces`); a push that would turn it back toward its
//! range still moves the hand or foot alone. The share grows from none at
//! the range's end to all of it [`FIRM_PAST`] beyond, so that a hand at
//! its stop is not pushed now alone and now with its forearm from one
//! substep to the next. Nothing pulls: a hand or foot the floor does not
//! push is as free as before.
//!
//! A foot under a fighter its legs carry keeps the floor's push to itself.
//! A fighter's rear foot stands on its ball, and its moves lean the shin
//! further over it than an ankle bends, 20 to 42 degrees past its range on
//! one step in six of a random fight: a real foot bends at the toes there,
//! which the figure's stiff foot cannot, and its ankle's soft stop is what
//! the stance stands on. As its fighter goes down, a foot takes the floor's
//! push up with its shin over [`FOOT_HANDS_OVER`] substeps, and gives it
//! back as slowly when its legs carry the fighter again.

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
    /// fighter is on its feet, standing or stepping, or down and getting up
    /// on legs that carry it again (`legs_carry`). Only a fighter knocked
    /// out or fallen, lying where it fell, rests its weight on a foot as on
    /// any other part of it.
    fn stands_under_its_fighter(&self, bone: usize) -> bool {
        let body = self.bones[bone].body as usize;
        !self.fighter_fallen(body) || self.legs_carry(body) == Some(true)
    }

    /// Finds, as this substep begins, each side-view fighter's hand or foot
    /// whose joint stands past its range (`StoppedEnd`), among the joints
    /// that hold their bones with their flesh (`measure_joint_sides`).
    pub(super) fn measure_stopped_ends(&mut self) {
        self.stopped_ends.clear();
        let strength = self.materials.stops_bear_floor.clamp(0.0, 1.0);
        if strength <= 0.0 {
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
            if self.bones[bone].part != BonePart::Foot
                || !self.side_fighter(self.bones[bone].body as usize)
            {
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
            if !self.side_fighter(outer.body as usize)
                || !matches!(outer.part, BonePart::Hand | BonePart::Foot)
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
mod tests {
    use super::*;
    use crate::profile::{Hinge, Side};
    use crate::scenarios::SCENARIO_WIDTH;

    /// The left fighter throws `punch` on step 20 at a fighter `spacing`
    /// body heights away whom any clean blow knocks out, and the fight goes
    /// on for `steps` steps, the floor's push on a hand or foot passed on
    /// through a joint at its stop (`passes` 1) or not (0): the farthest the
    /// struck fighter's joint `hinge` stood past its range with its own
    /// muscles not pushing it there, in degrees, and whether it slipped out
    /// of place or tore.
    fn knocked_down(
        punch: Move,
        spacing: f64,
        steps: usize,
        hinge: Hinge,
        passes: f64,
    ) -> (f64, bool) {
        let mut materials = Materials::default();
        materials.knockout_turn = 10.0;
        materials.stops_bear_floor = passes;
        let mut world = create_side_fighters_at(materials, spacing);
        let joint = world.bodies[1].fighter.clone().unwrap().hinge(hinge);
        let dt = world.materials.fixed_dt;
        let mut folded: f64 = 0.0;
        for step in 0..steps {
            let mut input = InputState::default();
            if step == 20 {
                input.moves[0] = Some((0, punch));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            for bent in crate::inspect::bent_joints(&world) {
                if bent.joint == joint && !bent.driven {
                    folded = folded.max(bent.past.abs().to_degrees());
                }
            }
        }
        assert!(world.knocked_out(1), "the punch knocked nobody out");
        let hurt = world.bone_joints[joint].subluxated || world.bone_joints[joint].broken;
        (folded, hurt)
    }

    /// A fighter a jab knocks out falls forward onto its outstretched lead
    /// arm, the fist on the floor and the forearm upright on it. The floor
    /// pushes the fist and the forearm as one piece once the wrist stands
    /// at its stop, and the forearm leans over: the wrist stays within 30
    /// degrees of its range and in place. Pushed alone, the fist is turned
    /// flat under the forearm and on, 65 degrees past the wrist's range
    /// with 390 N through it, and the wrist slips out of place and tears
    /// within a second of the blow.
    #[test]
    fn a_fighter_knocked_out_onto_its_arm_keeps_its_wrist_in_place() {
        let wrist = Hinge::Wrist(Side::Lead);
        let (folded, hurt) = knocked_down(Move::Jab, 0.64, 120, wrist, 1.0);
        println!("with the floor's push passed on: the wrist {folded:.0} degrees past its range at the most, slipped or torn: {hurt}");
        assert!(!hurt, "the wrist slipped out of place or tore");
        assert!(
            folded < 30.0,
            "the wrist folded {folded:.0} degrees past its range"
        );
        let (folded, hurt) = knocked_down(Move::Jab, 0.64, 120, wrist, 0.0);
        println!("with the fist pushed alone: {folded:.0} degrees past, slipped or torn: {hurt}");
        assert!(
            hurt && folded > 45.0,
            "pushed alone, the fist no longer folds its wrist ({folded:.0} degrees, hurt: {hurt}): this test shows nothing"
        );
    }

    /// A fighter a cross knocks out falls onto its folded rear leg and lies
    /// on it. The floor pushes the foot and the shin as one piece once the
    /// ankle stands at its stop, and the ankle stays within 20 degrees of
    /// its range. Pushed alone, the foot is turned up under the shin 32
    /// degrees past the ankle's range as the body lands, 830 N through it,
    /// and lies 22 degrees past for as long as the fighter does.
    #[test]
    fn a_fighter_knocked_out_onto_its_folded_leg_keeps_its_ankle_in_range() {
        let ankle = Hinge::Ankle(Side::Rear);
        let (folded, hurt) = knocked_down(Move::Cross, 0.60, 200, ankle, 1.0);
        println!("with the floor's push passed on: the ankle {folded:.0} degrees past its range at the most, slipped or torn: {hurt}");
        assert!(!hurt, "the ankle slipped out of place or tore");
        assert!(
            folded < 20.0,
            "the ankle folded {folded:.0} degrees past its range"
        );
        let (folded, _) = knocked_down(Move::Cross, 0.60, 200, ankle, 0.0);
        println!("with the foot pushed alone: {folded:.0} degrees past");
        assert!(
            folded > 28.0,
            "pushed alone, the foot no longer folds its ankle ({folded:.0} degrees): this test shows nothing"
        );
    }

    /// The floor's push is passed on only for a fighter that is down: one
    /// on its feet, whose rear foot stands on its ball with its ankle past
    /// its range in most of its moves, is played bit for bit as before.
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
