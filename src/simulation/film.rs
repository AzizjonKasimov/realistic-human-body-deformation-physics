//! For filming only: where everything stood at the end of each substep of the
//! last step, so that slow motion shows what the engine really did inside a
//! step rather than a straight line from its start to its end; and how a
//! fighter's fist stands to the other's head, as drawn, for choosing a punch
//! to film. Nothing here changes the world.

use super::motion::MotionSnapshot;
use super::*;

/// How a fist stands to a head, as drawn. Lengths in centimetres, places in
/// pixels.
#[derive(Clone, Copy, Debug, Default)]
pub struct FistLook {
    /// How far the fist's skin is from the head's at the nearest: under zero,
    /// how deep the fist's skin lies inside the head's flesh.
    pub gap: f64,
    /// How far the fist's bone is from the skull's, their thicknesses taken
    /// off.
    pub bones_apart: f64,
    /// The hand's bone, and the skull's.
    pub hand: (Vec2, Vec2),
    pub skull: (Vec2, Vec2),
    /// How far the elbow is from straight, in degrees.
    pub elbow: f64,
    /// The head's two ends along its skull: the chin's level and the crown's.
    pub ends: (Vec2, Vec2),
    /// How high on the head the skin nearest the fist lies: 0 the chin's
    /// level, 1 the crown's.
    pub high: f64,
    /// Whether the skin nearest the fist is the neck's.
    pub neck: bool,
}

impl World {
    /// Starts keeping where everything stands at each substep's end.
    pub fn film_substeps(&mut self) {
        self.film = Some(Vec::new());
    }

    pub(super) fn film_step_begins(&mut self) {
        if let Some(film) = self.film.as_mut() {
            film.clear();
        }
    }

    /// Keeps where everything stands `share` of the way through the step.
    pub(super) fn film_moment(&mut self, share: f64) {
        if let Some(mut film) = self.film.take() {
            let mut moment = MotionSnapshot::default();
            self.capture_motion(&mut moment);
            film.push((share, moment));
            self.film = Some(film);
        }
    }

    /// Keeps the moment a fist touched the skin, `share` of the way through
    /// the substep being solved.
    pub(super) fn film_touch(&mut self, share: f64, moment: &MotionSnapshot) {
        let substeps = self.materials.substeps.max(1) as f64;
        let at = self.solver_progress - (1.0 - share) / substeps;
        if let Some(film) = self.film.as_mut() {
            film.push((at, moment.clone()));
        }
    }

    /// A fist's distance from the head of fighter `on`, as the world stands
    /// (blend it to a picture's moment first). `None` where either is gone.
    pub fn fist_look(&self, by: usize, hand: usize, on: usize) -> Option<FistLook> {
        let hand_bone = self.bodies.get(by)?.fighter.as_ref()?.hands[hand];
        let rig = self.bodies.get(on)?.fighter.as_ref()?;
        let (skull_bone, neck_bone) = (rig.skull, rig.cervical);
        let arm = self.bodies.get(by)?.fighter.as_ref()?;
        let (upper, fore) = (self.bones[arm.upper_arms[hand]], self.bones[arm.forearms[hand]]);
        let (upper, fore) = (subtract(upper.b, upper.a), subtract(fore.b, fore.a));
        let elbow = libm::atan2(cross(upper, fore), dot(upper, fore)).to_degrees().abs();
        let (fist, skull) = (*self.bones.get(hand_bone)?, *self.bones.get(skull_bone)?);
        let cm = self.mm_per_px() * 0.1;
        let along = subtract(fist.b, fist.a);
        let length = dot(along, along).max(EPSILON);
        let reach = fist.flesh + self.materials.fighter_point_spacing;
        let of_fist = |index: usize| {
            let point = &self.points[index];
            point.body == fist.body
                && point.sheet == fist.sheet
                && !point.is_ghost()
                && dot(subtract(point.position, fist.a), along) / length >= 0.0
                && distance_to_segment(point.position, fist.a, fist.b) <= reach
        };
        let held_by = |index: usize| self.point_holds[index].posture.bones[0];
        let of_head = |index: usize| {
            let point = &self.points[index];
            point.body as usize == on
                && !point.is_ghost()
                && (held_by(index) == skull_bone || held_by(index) == neck_bone)
        };
        let skin = |spring: &&Spring| spring.layer == TissueLayer::Skin && !spring.broken;
        let place = |index: usize| self.points[index].position;
        let knuckles: Vec<(Vec2, Vec2)> = self
            .springs
            .iter()
            .filter(skin)
            .filter(|spring| of_fist(spring.a) && of_fist(spring.b))
            .map(|spring| (place(spring.a), place(spring.b)))
            .collect();
        let face: Vec<(Vec2, Vec2, usize)> = self
            .springs
            .iter()
            .filter(skin)
            .filter(|spring| of_head(spring.a) && of_head(spring.b))
            .map(|spring| (place(spring.a), place(spring.b), held_by(spring.a)))
            .collect();
        let mut nearest = (f64::INFINITY, false, Vec2::default());
        for &(p, q) in &knuckles {
            for &(r, s, bone) in &face {
                let apart = distance_to_segment(p, r, s)
                    .min(distance_to_segment(q, r, s))
                    .min(distance_to_segment(r, p, q))
                    .min(distance_to_segment(s, p, q));
                if apart < nearest.0 {
                    nearest = (apart, bone == neck_bone, lerp(r, s, 0.5));
                }
            }
        }
        // How deep the deepest of the fist's skin lies in the head's flesh.
        let mut deepest: f64 = 0.0;
        for triangle in &self.triangles {
            if triangle.failed || !(of_head(triangle.a) && of_head(triangle.b) && of_head(triangle.c)) {
                continue;
            }
            let (a, b, c) = (place(triangle.a), place(triangle.b), place(triangle.c));
            for &(p, q) in &knuckles {
                for at in [p, lerp(p, q, 0.5)] {
                    let side = |a: Vec2, b: Vec2| cross(subtract(b, a), subtract(at, a));
                    let (u, v, w) = (side(a, b), side(b, c), side(c, a));
                    if (u >= 0.0 && v >= 0.0 && w >= 0.0) || (u <= 0.0 && v <= 0.0 && w <= 0.0) {
                        let depth = face
                            .iter()
                            .map(|&(r, s, _)| distance_to_segment(at, r, s))
                            .fold(f64::INFINITY, f64::min);
                        deepest = deepest.max(depth);
                    }
                }
            }
        }
        let bones = distance_to_segment(fist.a, skull.a, skull.b)
            .min(distance_to_segment(fist.b, skull.a, skull.b))
            .min(distance_to_segment(skull.a, fist.a, fist.b))
            .min(distance_to_segment(skull.b, fist.a, fist.b))
            - fist.radius
            - skull.radius;
        let axis = subtract(skull.b, skull.a);
        let level = |at: Vec2| dot(subtract(at, skull.a), axis) / dot(axis, axis).max(EPSILON);
        let (mut low, mut top) = (f64::INFINITY, f64::NEG_INFINITY);
        for index in 0..self.points.len() {
            let point = &self.points[index];
            if point.body as usize == on
                && point.layer == TissueLayer::Skin
                && !point.is_ghost()
                && held_by(index) == skull_bone
            {
                let at = level(point.position);
                (low, top) = (low.min(at), top.max(at));
            }
        }
        let high = (level(nearest.2) - low) / (top - low).max(EPSILON);
        // The skull's bone may run from the crown down.
        let high = if skull.a.y < skull.b.y { 1.0 - high } else { high };
        Some(FistLook {
            gap: if deepest > 0.0 { -deepest * cm } else { nearest.0 * cm },
            bones_apart: bones * cm,
            hand: (fist.a, fist.b),
            skull: (skull.a, skull.b),
            elbow,
            high,
            ends: (
                add(skull.a, scale(axis, low)),
                add(skull.a, scale(axis, top)),
            ),
            neck: nearest.1,
        })
    }
}
