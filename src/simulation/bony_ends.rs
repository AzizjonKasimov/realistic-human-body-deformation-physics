//! The knees and elbows of a fighter the movement AI moves, bearing on the
//! floor on bone (`Materials::firm_joints`).
//!
//! The figure's bones are thin rods in soft flesh. A knee on the floor bore on
//! its flesh alone, which the body's weight squashed flat, so that the joint
//! came down to the floor itself (2026-12-20, drawn by `print_ai_rises` with
//! `RP_DRAW`). A real knee cannot: bent on the floor it rests on the kneecap
//! in its groove and the shin's top, bone under a few millimetres of skin,
//! with the axis it turns about some 5 cm up; a real elbow rests on the point
//! of the ulna, some 2.5 cm below its axis. So low a fighter getting up by its
//! AI could not bring a foot forward under itself: the foot of the raised leg
//! caught on the floor, and it shuffled on its knees until the fight's end, in
//! 40 of 40 tries from lying on its front, where the practice body, whose knee
//! stood 8 cm up, got up in 99 of 100. (The hand-written get-up has had such
//! pads since it was built, `World::hold_supports_up`, for its own stages
//! alone.)
//!
//! The floor holds each such end up, bone and flesh together, as it holds a
//! foot up on its sole (`World::solve_foot_holds`): never down, wherever it
//! sinks below where the bone would bear, and across by the floor's friction
//! under what it bears there, where it stands until it is pushed harder than
//! that.

use super::soft::Softness;
use super::stance::SOLE_HOLDS;
use super::*;

/// How high a knee's and an elbow's joint stands over the floor bearing the
/// body on it, in millimetres.
const KNEE_REST_MM: f64 = 52.0;
const ELBOW_REST_MM: f64 = 25.0;

/// An end of a bone that bears on the floor on bone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BonyEnd {
    /// The bone below the joint, the shin or the forearm, whose `a` end the
    /// joint is.
    pub bone: usize,
    /// How high it stands over the floor bearing on it, in pixels.
    pub rest: f64,
    /// Where it stands across, while it bears on the floor.
    pub stands: Option<f64>,
    /// The impulse the floor gave it last substep, which warm starts the
    /// next.
    pub impulse: Vec2,
}

impl World {
    /// Has side-view fighter `rig`'s knees and elbows bear on the floor on
    /// bone (`Materials::firm_joints`).
    pub(super) fn firm_the_joints(&mut self, rig: &fighter::Rig) {
        let px = 1.0 / self.mm_per_px();
        let ends = [(rig.shins, KNEE_REST_MM), (rig.forearms, ELBOW_REST_MM)];
        for (bones, rest) in ends {
            for bone in bones {
                self.bony_ends.push(BonyEnd {
                    bone,
                    rest: rest * px,
                    stands: None,
                    impulse: Vec2::default(),
                });
            }
        }
    }

    /// The piece the floor holds up at `end`, bone and the flesh held to it,
    /// if its bone is whole and where the floor would bear it.
    fn borne_piece(&self, end: &BonyEnd) -> Option<(sides::BonePiece, Vec2)> {
        let bone = self.bones.get(end.bone)?;
        let at = bone.previous_a;
        if bone.pinned || bone.fractured || at.y <= self.floor_y - end.rest {
            return None;
        }
        Some((self.bone_pieces.get(end.bone)?.clone()?, at))
    }

    /// Gives each end what the floor gave it last substep, or lets it go if
    /// it has come up off the floor.
    pub(super) fn warm_start_bony_ends(&mut self, h: f64) {
        for index in 0..self.bony_ends.len() {
            let end = self.bony_ends[index];
            match self.borne_piece(&end) {
                Some((piece, at)) if end.impulse != Vec2::default() => {
                    self.push_from_floor(&piece, at, end.impulse, h);
                }
                Some(_) => {}
                None => {
                    self.bony_ends[index].impulse = Vec2::default();
                    self.bony_ends[index].stands = None;
                }
            }
        }
    }

    /// The floor holds up each knee and elbow sunk below where its bone
    /// bears on it (the module's text).
    pub(super) fn solve_bony_ends(&mut self, h: f64) {
        if self.bony_ends.is_empty() {
            return;
        }
        let (stiffness, damping) = self.foot_hold_spring();
        let most = SOLE_HOLDS * tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        for index in 0..self.bony_ends.len() {
            let end = self.bony_ends[index];
            let Some((piece, at)) = self.borne_piece(&end) else {
                continue;
            };
            let stands = end.stands.unwrap_or(at.x);
            let bone = self.bones[end.bone];
            let speed = scale(subtract(bone.a, at), 1.0 / h);
            let lever = subtract(at, piece.centre);
            let mass_x = 1.0 / (1.0 / piece.mass + lever.y * lever.y / piece.inertia);
            let mass_y = 1.0 / self.give_to_floor(&piece, at);
            let soft_x = Softness::of_stiffness(stiffness, damping, mass_x, h);
            let soft_y = Softness::of_stiffness(stiffness, damping, mass_y, h);
            let given = end.impulse;
            let deep = at.y - (self.floor_y - end.rest);
            let up = (given.y + soft_y.impulse(mass_y, speed.y, deep, given.y)).clamp(-most, 0.0);
            let across = given.x + soft_x.impulse(mass_x, speed.x, at.x - stands, given.x);
            let grip = self.materials.floor_friction * -up;
            let total = Vec2 {
                x: across.clamp(-grip, grip),
                y: up,
            };
            let state = &mut self.bony_ends[index];
            state.impulse = total;
            // Pushed harder than the floor grips, it slides, and stands again
            // wherever that leaves it.
            state.stands = Some(if across.abs() > grip { at.x } else { stands });
            self.push_from_floor(&piece, at, subtract(total, given), h);
        }
    }
}
