//! What a tool can reach inside a side-view fighter: his lung, his liver, and
//! his spleen, and the arteries that bleed fastest when they are cut. The
//! front-view body's lie where they are seen from the front (`body.rs`); seen
//! from the side, how deep each lies under the skin is where it is drawn, so a
//! stab reaches it once the blade has gone that deep, and no sooner.
//!
//! An organ lies by one of his back's vertebrae and leans and falls with it
//! (`OrganRegion::on`). An artery runs through the flesh, from one point of
//! its limb's muscle to another, and goes where they go. Only the lone boxer
//! has them: no fist reaches them, and the fights play as before.
//!
//! Where they lie, in a man 1.75 m tall: the aorta, 2 to 2.7 cm wide, on the
//! front of the backbone, which is 3 to 4 cm deep; the common carotid, 6.5 mm,
//! before the neck's transverse processes, up to the level of the jaw; the
//! femoral artery, 9 mm, before the head of the thigh bone at the groin, then
//! down the inside of the thigh and through behind the knee; the tibial
//! artery behind the shin; and the brachial artery, 4.3 mm, along the inside
//! of the upper arm to the crook of the elbow, and on to the palm's side of
//! the wrist (Standring, "Gray's Anatomy"). The right lung reaches from above
//! the collarbone to the diaphragm, the liver lies under it behind the lowest
//! ribs, and the spleen at the back, along the ninth to eleventh ribs.

use super::soft::perpendicular;
use super::*;
use crate::profile::Side;

impl World {
    /// Gives the one side-view fighter of this world, as it was built, its
    /// organs and its arteries.
    pub(super) fn add_insides(&mut self) {
        let Some(rig) = self.bodies[0].fighter.clone() else {
            return;
        };
        let (Some(spine), Some(cage)) = (rig.spine, &rig.rib_cage) else {
            return;
        };
        let px = 1.0 / self.mm_per_px();
        // The bones of the back from the sacrum up: L5 to L1, then the
        // chest's three blocks.
        let [_, l4, _, l2, _, low, middle, high] = spine.bones;
        let breastbone = self.bones[cage.breastbone];
        let before = |bone: usize, mm: f64| self.beside(bone, 0.5, mm * px, Beside::Front);

        // The organs.
        let chest = lerp(
            before(middle, 0.0),
            lerp(breastbone.home_a, breastbone.home_b, 0.5),
            0.5,
        );
        let organs = [
            (OrganKind::RightLung, middle, chest, (58.0, 105.0)),
            (OrganKind::Liver, low, before(low, 95.0), (60.0, 62.0)),
            (OrganKind::Spleen, low, before(low, 28.0), (24.0, 45.0)),
        ];

        // The arteries of the trunk and the neck.
        let neck = rig.cervical;
        let aorta = [high, middle, low, l2, l4].map(|bone| before(bone, 31.0));
        let carotid = [
            self.beside(neck, 0.0, 26.0 * px, Beside::Front),
            self.beside(neck, 1.0, 24.0 * px, Beside::Front),
        ];
        let mut arteries = vec![
            (rig.pelvis, aorta.to_vec(), 11.5, 1.65),
            (neck, carotid.to_vec(), 3.3, 1.25),
        ];
        // And of the limbs.
        for side in Side::BOTH {
            let s = side.index();
            let (thigh, shin) = (rig.thighs[s], rig.shins[s]);
            let behind_knee = self.beside(thigh, 1.0, 24.0 * px, Beside::Back);
            arteries.push((
                thigh,
                vec![
                    self.beside(thigh, 0.03, 34.0 * px, Beside::Front),
                    self.beside(thigh, 0.60, 4.0 * px, Beside::Front),
                    behind_knee,
                ],
                4.5,
                1.22,
            ));
            arteries.push((
                shin,
                vec![
                    self.beside(shin, 0.04, 26.0 * px, Beside::Back),
                    self.beside(shin, 0.95, 14.0 * px, Beside::Back),
                ],
                1.6,
                0.95,
            ));
            let (upper, fore) = (rig.upper_arms[s], rig.forearms[s]);
            let fold = self.elbow_folds_toward(upper, fore);
            arteries.push((
                upper,
                vec![
                    self.beside(upper, 0.08, 12.0 * px, Beside::Toward(fold)),
                    self.beside(upper, 0.97, 18.0 * px, Beside::Toward(fold)),
                ],
                2.2,
                1.05,
            ));
            arteries.push((
                fore,
                vec![
                    self.beside(fore, 0.04, 17.0 * px, Beside::Toward(fold)),
                    self.beside(fore, 0.95, 11.0 * px, Beside::Toward(fold)),
                ],
                1.4,
                0.95,
            ));
        }

        for (kind, bone, center, (deep, tall)) in organs {
            let radius = Vec2 {
                x: deep * px,
                y: tall * px,
            };
            self.add_organ_by(kind, center, radius, bone);
        }
        for (part, places, radius, pressure) in arteries {
            for ends in places.windows(2) {
                self.add_artery(part, [ends[0], ends[1]], radius * px, pressure);
            }
        }
    }

    /// The place `t` of the way along bone `bone` and `off` pixels to the
    /// side `beside` of it, the body as it was built, facing right.
    fn beside(&self, bone: usize, t: f64, off: f64, beside: Beside) -> Vec2 {
        let bone = &self.bones[bone];
        let along = subtract(bone.home_b, bone.home_a);
        let out = perpendicular(normalized(along, Vec2 { x: 0.0, y: -1.0 }));
        let front = Vec2 { x: 1.0, y: 0.0 };
        let toward = match beside {
            Beside::Front => front,
            Beside::Back => scale(front, -1.0),
            Beside::Toward(way) => way,
        };
        let side = if dot(out, toward) < 0.0 { -1.0 } else { 1.0 };
        add(lerp(bone.home_a, bone.home_b, t), scale(out, side * off))
    }

    /// The side of the elbow between bones `upper` and `fore` it bends toward,
    /// its crook, the arm as it was built.
    fn elbow_folds_toward(&self, upper: usize, fore: usize) -> Vec2 {
        let (upper, fore) = (&self.bones[upper], &self.bones[fore]);
        let up = Vec2 { x: 0.0, y: -1.0 };
        add(
            normalized(subtract(upper.home_a, upper.home_b), up),
            normalized(subtract(fore.home_b, fore.home_a), up),
        )
    }

    /// Adds an organ that lies by bone `bone` and moves with it.
    fn add_organ_by(&mut self, kind: OrganKind, center: Vec2, radius: Vec2, bone: usize) {
        let point = self.nearest_muscle_with(bone, center);
        let segment = &self.bones[bone];
        let place = stance::bone_frame(segment.home_a, segment.home_b, center);
        self.organs.push(OrganRegion {
            kind,
            center,
            radius,
            anchor_point: point,
            on: Some(OrganPlace { bone, place }),
            ..OrganRegion::default()
        });
        self.update_organ_anchors();
    }

    /// Adds a stretch of artery between the two points of muscle, in the
    /// flesh bone `part` lies in, nearest `ends`.
    fn add_artery(&mut self, part: usize, ends: [Vec2; 2], radius: f64, pressure: f64) {
        let [anchor_a, anchor_b] = ends.map(|end| self.nearest_muscle_with(part, end));
        if anchor_a == anchor_b {
            return;
        }
        self.vessels.push(VesselSegment {
            radius: radius.max(0.8),
            pressure,
            laceration_impulse: self.materials.major_vessel_laceration_impulse,
            anchor_a,
            anchor_b,
            ..VesselSegment::default()
        });
        self.update_vessel_anchors();
    }

    /// The point of muscle in the flesh bone `bone` lies in that was built
    /// nearest `at`.
    fn nearest_muscle_with(&self, bone: usize, at: Vec2) -> usize {
        let bone = &self.bones[bone];
        (self.points.iter().enumerate())
            .filter(|(_, point)| {
                point.layer == TissueLayer::Muscle
                    && !point.is_ghost()
                    && bone.lies_in_flesh_of(point)
            })
            .min_by(|(_, a), (_, b)| distance_sq(a.home, at).total_cmp(&distance_sq(b.home, at)))
            .map_or(MISSING_ANCHOR, |(index, _)| index)
    }
}

/// Which side of a bone something lies on.
#[derive(Clone, Copy)]
enum Beside {
    Front,
    Back,
    Toward(Vec2),
}
