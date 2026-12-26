//! Bones with a shape of their own. Every bone of the engine is a rod, a
//! line with a radius, and the flesh round it hangs on it by soft ties. Where
//! real bone fills most of a part, as the skull fills the head and the
//! bones of a clenched fist fill the fist, a rod left the part a ball of
//! flesh: a side-view fighter's skull was a rod of 2.5 cm in the back of a
//! head 20 cm long, with nothing in the face or the jaw, and its hand a rod
//! of 1 cm in a fist of 9.5, so a punch sank 14 mm into the face on average
//! (22 at most) and the knuckles' own flesh gave 9 (25), where the flesh
//! over a skull is about 6 mm thick and over the knuckles about 3.
//!
//! A shaped bone keeps its rod for everything a rod does (its joints, its
//! weight, how it breaks), and adds the outline the bone really has, in the
//! bone's own frame, so it turns and moves with the bone: what the drawing
//! shows of it. The flesh lying inside that outline is bone: each such point
//! is held wholly to it, and whatever pushes it pushes the bone with all its
//! flesh as one rigid piece (`sides.rs`), as character simulations weld the
//! mesh inside a skeleton's bones to them and let only the layer between
//! bone and skin give (Sifakis, Neverov and Fedkiw 2005, the face over a
//! rigid skull and jaw, doi:10.1145/1073204.1073208; Kim and Pollard 2011,
//! doi:10.1145/2019627.2019640; Jain and Liu 2011, soft contact over rigid
//! bones, doi:10.1145/2070781.2024197); a push on such a point, as the other
//! fighter's skin presses it, moves the whole piece (`outline.rs`). Only
//! the flesh inside that the skinning holds mostly to the bone is bone: at
//! the jaw's lower edge toward the throat, held as much to the neck, the
//! flesh is the soft floor of the mouth and bends with the neck. The skin
//! over the skull is kept off it by the flesh between, which gives only so
//! far as real flesh is pressed before bone meets bone: a push on the skin
//! past that pushes the bone with it. A clenched fist's skin, 3.5 mm thick,
//! is stretched tight over its knuckles and moves with them as part of the
//! fist. The floor and the sides of the world hold a shaped
//! bone up by its outline, as a rigid body's shape rests on the ground, with
//! the flesh it keeps under it between: the flesh round it touches the floor
//! only at its points, which lie a few centimetres apart, and held up only
//! there, the skull of a fighter knocked down sank 45 mm into the floor as
//! its head struck it, and a fist planted to get up 11 to 15 mm, through
//! their own skin.
//!
//! A fighter's rib cage (`rib_cage.rs`) has such a surface too, a part of it on
//! each block of the chest's vertebrae, but a hollow one (`BoneShape::back`):
//! the skin and the ground meet it as they meet a skull, while the flesh inside
//! it is the chest's wall, lying over the ribs in a side view, and stays flesh.
//! The skin over it is kept off the part nearest under it, whatever bone the
//! skin hangs on (`cover_rib_cage`).
//!
//! The skin of the throat and the nape hangs on the neck and the chest and is
//! kept off the skull where the two come together (`meet_the_throat`): a
//! chin pressed down on a throat stops on it.

use super::sides::BonePiece;
use super::soft::Softness;
use super::stance::bone_frame;
use super::*;

/// How much of its thickness the flesh between a shaped bone and the skin
/// over it gives under a blow before bone meets bone. Skin and fat stiffen
/// sharply as they are pressed, the faster the more (Comley and Fleck 2012,
/// doi:10.1016/j.ijimpeng.2011.12.009), and facial flesh acts only as a
/// short cushion in front of the bone (Huempfner-Hierl et al. 2015,
/// doi:10.1186/s13005-015-0078-5); no study gives how far it gives, and an
/// estimate of 50 to 70% is taken at its middle: 3.6 mm of the 6 over the
/// forehead, 6.6 of the 11 over the chin. A clenched fist's skin gives none
/// (`BoneShape::tight`).
pub(super) const FLESH_GIVES: f64 = 0.6;
/// How much of its thickness the firm front of a boot gives over the toes
/// (`BoneShape::tight`), against the ground: giving as flesh does, it sank a
/// centimetre into the floor under the foot of a kneeling fighter. It gives a
/// little, so that toes lying flat rest on their spring and not on it, and
/// begins past the middle of the toes, as a share of their length from the
/// ball: nearer, it held the ball off its pad.
const CAP_GIVES: f64 = 0.3;
const CAP_BEGINS: f64 = 0.6;
/// How far from the skull, in millimetres, skin that hangs on the neck or the
/// chest lies as built that a head bent hard onto it reaches: down the throat
/// to the top of the breastbone, and down the nape.
const THROAT_MM: f64 = 110.0;
/// How thick the flesh of the throat stays under a chin pressed into it, in
/// millimetres: what is left of the chin's own 11 (`FLESH_GIVES`).
const THROAT_KEEPS_MM: f64 = 4.4;
/// How far from a shaped bone, in millimetres, skin still lies over it: past
/// that, as behind the angle of the jaw over the neck, the flesh between is
/// soft flesh of its own.
const SKIN_ON_BONE_MM: f64 = 20.0;
/// How far from a foot's bones, in millimetres, skin still lies over them: all
/// round them, over the arch and in the front of a boot over the toes too.
/// Left soft there, the flesh over the toes was squashed flat by another
/// fighter's body on the foot, and their bones came 3 to 5 px out through the
/// skin (`self_harm.rs`, pairs).
const SKIN_ON_FOOT_MM: f64 = 40.0;
/// How much of a point of skin the toes must hold for the firm front of the
/// boot to have it (`BoneShape::tight`), of all its two bones hold: that far
/// forward of the ball. The sole nearer the ball, held to the foot and the
/// toes alike, is the ball's soft pad: made part of the toes, it sank 5 mm
/// into the floor with the ball pressed on it.
const HELD_BY_TOES: f64 = 0.6;
/// How far from a rib cage, in millimetres, skin still lies over it, under
/// the muscles of the chest and the back.
const SKIN_ON_CAGE_MM: f64 = 60.0;
/// How far from the two bones of a forearm, in millimetres, skin still lies over
/// them, under its muscles.
const SKIN_ON_FOREARM_MM: f64 = 32.0;
/// The fastest the skin over a shaped bone pressed past its floor, or the
/// bone pressed into the floor or a side of the world, is pushed back out,
/// in metres a second: Box2D's `contactSpeed`, as the skin holds bones in
/// (`skin_hold.rs`).
const PUSH_OUT_SPEED: f64 = 3.0;

/// A point of skin over a shaped bone, kept off it by the flesh between: the
/// place on the bone's surface under it as built (`tau`, `sigma`, as a
/// posture binding places a point), the way out from that place to the skin
/// in the bone's own frame, along it and across it, and the least the flesh
/// between keeps, in pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct SkinOnBone {
    pub(super) point: usize,
    pub(super) bone: usize,
    tau: f64,
    sigma: f64,
    out: (f64, f64),
    floor: f64,
    /// The impulse it has given this substep.
    impulse: f64,
}

/// The outline of a bone that is more than a rod, in its own frame: each
/// place round it as `(tau, sigma)`, how far along the bone from its `a`
/// end and how far across it, a quarter turn counterclockwise, as shares of
/// its length as built (as a posture binding places a point,
/// `PostureBinding`); how thick the flesh over each place is, as a share of
/// the same length; the triangles that fill it; and whether the skin over
/// it is stretched tight over it and moves with it, as a clenched fist's
/// is, or gives as the flesh between gives (`FLESH_GIVES`). And what a
/// drawing shows on it besides, in the same frame, which the simulation
/// leaves alone: the hollows in it, as a skull's eye socket, each a closed
/// outline that bulges nowhere inward, and the lines across it, as the edge
/// of the jaw against the skull or the joints between a fist's bones.
#[derive(Clone, Debug, Default)]
pub struct BoneShape {
    pub outline: Vec<(f64, f64)>,
    pub flesh: Vec<f64>,
    pub triangles: Vec<[u16; 3]>,
    pub tight: bool,
    /// For a part of a rib cage or a forearm's two bones, how many places of its
    /// outline, the first, run along its back; the rest run down its front. Such
    /// a surface is hollow: the flesh inside it, which lies beside those bones as
    /// seen here, stays flesh, and no drawing fills it (`rib_cage.rs`). `None`
    /// for a solid bone.
    pub back: Option<usize>,
    pub hollows: Vec<Vec<(f64, f64)>>,
    pub lines: Vec<Vec<(f64, f64)>>,
}

/// A place round a shaped bone pressed toward the floor or a side of the
/// world this substep: which bone, which place of its outline, which of the
/// three (`GROUNDS`), and the impulse the ground has given it.
#[derive(Clone, Copy, Debug)]
pub(super) struct OnTheGround {
    bone: usize,
    place: usize,
    ground: usize,
    impulse: f64,
}

/// The floor, the world's left side, and its right side, each as the way
/// out of it.
const GROUNDS: [Vec2; 3] = [
    Vec2 { x: 0.0, y: -1.0 },
    Vec2 { x: 1.0, y: 0.0 },
    Vec2 { x: -1.0, y: 0.0 },
];

impl World {
    /// Gives bone `index` the shape whose outline runs through `places`, as
    /// the bone lies as built, counterclockwise or clockwise, under `flesh`
    /// pixels of flesh at each, the skin over it `tight` on it or not.
    pub(super) fn shape_bone(&mut self, index: usize, places: &[Vec2], flesh: &[f64], tight: bool) {
        let bone = self.bones[index];
        let length = distance(bone.home_a, bone.home_b).max(EPSILON);
        let outline: Vec<(f64, f64)> = places
            .iter()
            .map(|&at| bone_frame(bone.home_a, bone.home_b, at))
            .collect();
        let flesh = flesh.iter().map(|&thick| thick / length).collect();
        let triangles = fill_outline(places);
        self.bone_shapes.push(BoneShape {
            outline,
            flesh,
            triangles,
            tight,
            back: None,
            hollows: Vec::new(),
            lines: Vec::new(),
        });
        self.bones[index].shape = self.bone_shapes.len() as u16;
    }

    /// Gives bone `index` a hollow surface, that of the part of a rib cage it
    /// carries or of the two bones of a forearm, the first `back` of its places
    /// along its back, as `shape_bone` gives a bone its shape.
    pub(super) fn hollow_bone(
        &mut self,
        index: usize,
        places: &[Vec2],
        flesh: &[f64],
        back: usize,
    ) {
        self.shape_bone(index, places, flesh, false);
        if let Some(shape) = self.bone_shapes.last_mut() {
            shape.back = Some(back);
            shape.triangles.clear();
        }
    }

    /// Gives the shape of bone `index` what a drawing shows on it besides
    /// its outline (`BoneShape::hollows`, `BoneShape::lines`), each as
    /// places where the bone lies as built.
    pub(super) fn mark_bone(&mut self, index: usize, hollows: &[Vec<Vec2>], lines: &[Vec<Vec2>]) {
        let bone = self.bones[index];
        let Some(shape) = (bone.shape as usize)
            .checked_sub(1)
            .and_then(|shape| self.bone_shapes.get_mut(shape))
        else {
            return;
        };
        let framed = |marks: &[Vec<Vec2>]| -> Vec<Vec<(f64, f64)>> {
            marks
                .iter()
                .map(|mark| {
                    mark.iter()
                        .map(|&at| bone_frame(bone.home_a, bone.home_b, at))
                        .collect()
                })
                .collect()
        };
        shape.hollows = framed(hollows);
        shape.lines = framed(lines);
    }

    /// Where the hollows and the lines a drawing shows on `bone`'s shape lie
    /// now (`BoneShape::hollows`, `BoneShape::lines`); empty for a rod.
    pub fn bone_marks(&self, bone: &BoneSegment) -> (Vec<Vec<Vec2>>, Vec<Vec<Vec2>>) {
        let Some(shape) = self.bone_shape(bone) else {
            return (Vec::new(), Vec::new());
        };
        let placed = |marks: &[Vec<(f64, f64)>]| -> Vec<Vec<Vec2>> {
            marks
                .iter()
                .map(|mark| {
                    mark.iter()
                        .map(|&(tau, sigma)| on_bone(bone.a, bone.b, tau, sigma))
                        .collect()
                })
                .collect()
        };
        (placed(&shape.hollows), placed(&shape.lines))
    }

    /// The shape of `bone`, if it has a solid one and is whole: a broken
    /// bone's pieces are rods.
    pub fn bone_shape(&self, bone: &BoneSegment) -> Option<&BoneShape> {
        self.bone_surface(bone).filter(|shape| shape.back.is_none())
    }

    /// The shape of `bone`, solid or a rib cage's part (`BoneShape::back`), if
    /// it has one and is whole: what the skin and the ground meet.
    fn bone_surface(&self, bone: &BoneSegment) -> Option<&BoneShape> {
        if bone.shape == 0
            || bone.fractured
            || bone.splinter
            || bone.broken_start
            || bone.broken_end
        {
            return None;
        }
        self.bone_shapes.get(bone.shape as usize - 1)
    }

    /// Where the outline of `bone`'s shape lies now, place by place; empty
    /// for a rod.
    pub fn bone_outline(&self, bone: &BoneSegment) -> Vec<Vec2> {
        self.bone_shape(bone)
            .map(|shape| {
                shape
                    .outline
                    .iter()
                    .map(|&(tau, sigma)| on_bone(bone.a, bone.b, tau, sigma))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The shapes, mirrored as the world is (`World::mirrored`): what lies
    /// across a bone lies the other way across it in the mirror.
    pub(super) fn mirror_bone_shapes(&mut self) {
        for shape in &mut self.bone_shapes {
            let marks = shape.hollows.iter_mut().chain(&mut shape.lines).flatten();
            for place in shape.outline.iter_mut().chain(marks) {
                place.1 = -place.1;
            }
        }
    }

    /// The shapes of `other`'s bones joined to this world's, as its bones
    /// join them (`World::add_body`): each added bone's shape follows those
    /// already here, and so do the points of its flesh that are bone and its
    /// skin over bone, by the points and bones already here.
    pub(super) fn take_bone_shapes(
        &mut self,
        other: &[BoneShape],
        bony: &[usize],
        skin: &[SkinOnBone],
        throat: &[(usize, usize)],
        first_point: usize,
        first_bone: usize,
    ) {
        let before = self.bone_shapes.len() as u16;
        self.bone_shapes.extend(other.iter().cloned());
        for bone in &mut self.bones[first_bone..] {
            if bone.shape != 0 {
                bone.shape += before;
            }
        }
        self.bony_flesh
            .extend(bony.iter().map(|&point| point + first_point));
        self.skin_on_bone
            .extend(skin.iter().map(|&held| SkinOnBone {
                point: held.point + first_point,
                bone: held.bone + first_bone,
                ..held
            }));
        self.throat
            .extend((throat.iter()).map(|&(point, bone)| (point + first_point, bone + first_bone)));
    }

    /// Mirrors what lies across the bones of the skin over them, as the
    /// world is mirrored (`World::mirrored`).
    pub(super) fn mirror_skin_on_bone(&mut self) {
        for held in &mut self.skin_on_bone {
            held.sigma = -held.sigma;
            held.out.1 = -held.out.1;
        }
    }

    /// Makes the flesh inside each shaped bone of the body as built part of
    /// it, and keeps the skin over it off it: every point of the bone's own
    /// body and sheet that lies inside its outline is held to it alone
    /// (`PointHold::bony`), and every point of the skin's outline held to
    /// it and lying within `SKIN_ON_BONE_MM` of it keeps the flesh between
    /// it and the bone's surface from giving more than `FLESH_GIVES` of its
    /// thickness, or, where the skin is stretched tight over the bone
    /// (`BoneShape::tight`) and held mostly to it, is part of it too. Called
    /// once the flesh is bound to the bones (`bind_posture`).
    pub(super) fn fill_shaped_bones(&mut self) {
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            let Some(shape) = self.bone_shape(&bone) else {
                continue;
            };
            let reach = match bone.part {
                BonePart::Foot => SKIN_ON_FOOT_MM,
                _ => SKIN_ON_BONE_MM,
            } / self.mm_per_px();
            let tight = shape.tight;
            let outline: Vec<Vec2> = shape
                .outline
                .iter()
                .map(|&(tau, sigma)| on_bone(bone.home_a, bone.home_b, tau, sigma))
                .collect();
            for point in 0..self.points.len() {
                let flesh = self.points[point];
                if flesh.body != bone.body
                    || flesh.sheet != bone.sheet
                    || flesh.pinned
                    || flesh.is_ghost()
                {
                    continue;
                }
                let binding = self.point_holds[point].posture;
                let held_to_it =
                    (0..2).any(|slot| binding.bones[slot] == index && binding.weights[slot] >= 0.5);
                // Flesh inside the outline is part of the bone where its
                // place is held mostly to it. Held mostly to another, as the
                // flesh at the jaw's lower edge toward the throat is held to
                // the neck, it is the soft floor of the mouth between the
                // jaw's two halves, and bends with the neck: made part of
                // the skull, it left the one fibre from it to the throat the
                // whole of the head's bend on the neck, stretched 35% with
                // the head bent forward, and a jab that snapped the head back
                // tore it in 9 of 100 random fights.
                if inside(&outline, flesh.home) {
                    if held_to_it {
                        self.make_bony(point, index);
                    }
                    continue;
                }
                // Skin held to it as much as to another bone, as the skin
                // under the jaw is held to the neck, is kept off it as well,
                // though it does not move with it: left free, it was pressed
                // in past the jaw's lower edge by the other fighter's fist
                // until the bone showed through it, 3.4 px (the Fight page's
                // hard opponent countering a puncher, bout seed 3, 51.12 s).
                // A tight skin is part of its bone, and only where held
                // mostly to it.
                let held_partly =
                    (0..2).any(|slot| binding.bones[slot] == index && binding.weights[slot] > 0.0);
                let kept_off = held_to_it || (held_partly && !tight);
                if flesh.layer != TissueLayer::Skin || flesh.surface_depth > 0.5 || !kept_off {
                    continue;
                }
                let Some((surface, gap)) = nearest_on_outline(&outline, flesh.home) else {
                    continue;
                };
                let reach = self.nose_reach(index, point).unwrap_or(reach);
                if gap > reach || gap <= EPSILON {
                    continue;
                }
                // Skin stretched tight over the bone moves with it. A fist's
                // is 3.5 mm thick, and drawn through points 36 mm apart its
                // straight stretches between them lie as deep over its round
                // knuckles: left to give, it was pushed back off them as a
                // punch landed, and bone showed through it for a frame or
                // two in 25 of 100 random fights.
                let near_the_ball = bone.part == BonePart::Foot
                    && !(0..2).any(|slot| {
                        binding.bones[slot] == index && binding.weights[slot] >= HELD_BY_TOES
                    });
                if tight && !near_the_ball {
                    self.make_bony(point, index);
                    continue;
                }
                self.keep_skin_off(point, index, surface, gap);
            }
        }
        self.bony_flesh.sort_unstable();
    }

    /// Keeps the skin over a fighter's rib cage off it: each point of the
    /// trunk's skin within `SKIN_ON_CAGE_MM` of the cage's back or its front
    /// keeps the flesh between it and the nearest place there from giving more
    /// than `FLESH_GIVES` of its thickness, whatever bone it hangs on. The ribs
    /// slope down, so the skin over their ends hangs on lower vertebrae than
    /// they do: kept off its own vertebrae's part alone, it was pressed in past
    /// the ends of the ribs by another fighter's head, and ribs and breastbones
    /// showed through whole skin on 52 fighter-steps of 16 pairs thrashing in a
    /// heap (`self_harm.rs`), against 3 steps of one rib now. The foot of the
    /// throat hangs on the neck, whose flesh ends at the bone `neck`: left free,
    /// a punch that slid in under the chin pressed it down behind the
    /// breastbone's top, which came 16 mm out through it (random fight 162). The
    /// nape, over the top of the cage's back, is left to the neck, and the
    /// chin to the skull. Called once the flesh is bound to the bones
    /// (`bind_posture`).
    pub(super) fn cover_rib_cage(&mut self, neck: usize) {
        let reach = SKIN_ON_CAGE_MM / self.mm_per_px();
        let mut lines = Vec::new();
        for (index, bone) in self.bones.iter().enumerate() {
            if bone.part != BonePart::Forearm {
                lines.extend(self.hollow_lines(index));
            }
        }
        let Some(&(first, ..)) = lines.first() else {
            return;
        };
        let (body, sheet) = (self.bones[first].body, self.bones[first].sheet);
        for point in 0..self.points.len() {
            let skin = self.points[point];
            if (skin.body, skin.sheet) != (body, sheet)
                || skin.layer != TissueLayer::Skin
                || skin.surface_depth > 0.5
                || skin.pinned
                || skin.is_ghost()
            {
                continue;
            }
            let binding = self.point_holds[point].posture;
            let hangs_on = binding.bones[usize::from(binding.weights[1] > binding.weights[0])];
            let on_skull = self
                .bones
                .get(hangs_on)
                .map_or(true, |bone| bone.part == BonePart::Skull);
            if on_skull {
                continue;
            }
            let nearest = lines
                .iter()
                .filter_map(|(index, back, line)| {
                    let (surface, gap) = nearest_on_line(line, skin.home)?;
                    Some((*index, *back, surface, gap))
                })
                .min_by(|a, b| a.3.total_cmp(&b.3));
            let Some((index, back, surface, gap)) = nearest else {
                continue;
            };
            if gap > EPSILON && gap <= reach && !(back && hangs_on == neck) {
                self.keep_skin_off(point, index, surface, gap);
            }
        }
    }

    /// The back and the front of bone `index`'s hollow surface as the body was
    /// built, if it has one (`hollow_bone`): the bone, whether it is the back,
    /// and its places.
    fn hollow_lines(&self, index: usize) -> Vec<(usize, bool, Vec<Vec2>)> {
        let bone = &self.bones[index];
        let Some((shape, back)) =
            (self.bone_surface(bone)).and_then(|shape| Some((shape, shape.back?)))
        else {
            return Vec::new();
        };
        let places: Vec<Vec2> = shape
            .outline
            .iter()
            .map(|&(tau, sigma)| on_bone(bone.home_a, bone.home_b, tau, sigma))
            .collect();
        vec![
            (index, true, places[..back].to_vec()),
            (index, false, places[back..].to_vec()),
        ]
    }

    /// Keeps the skin round each forearm off its two bones
    /// (`profile::forearm_bones`), as the skin over a rib cage is kept off that:
    /// each point of it within `SKIN_ON_FOREARM_MM` that is not a clenched
    /// fist's own. With one rod in the middle of the forearm, a chin or a chest
    /// that a punch slid along pressed the skin behind the fist 3 cm in, and
    /// tore it from the fist: 68 of the 102 fibers of skin torn in 128 random
    /// fights (2026-12-26). Called once the flesh is bound to the bones
    /// (`bind_posture`) and the fists' is made bone (`fill_shaped_bones`).
    pub(super) fn cover_forearms(&mut self) {
        let reach = SKIN_ON_FOREARM_MM / self.mm_per_px();
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            if bone.part != BonePart::Forearm {
                continue;
            }
            for (_, _, line) in self.hollow_lines(index) {
                // The line's own side of the forearm.
                let side = |at: Vec2| bone_frame(bone.home_a, bone.home_b, at).1 > 0.0;
                let Some(own) = line.first().map(|&place| side(place)) else {
                    continue;
                };
                for point in 0..self.points.len() {
                    let skin = self.points[point];
                    if (skin.body, skin.sheet) != (bone.body, bone.sheet)
                        || skin.layer != TissueLayer::Skin
                        || skin.surface_depth > 0.5
                        || skin.pinned
                        || skin.is_ghost()
                        || self.point_holds[point].bony
                        || side(skin.home) != own
                    {
                        continue;
                    }
                    match nearest_on_line(&line, skin.home) {
                        Some((surface, gap)) if gap > EPSILON && gap <= reach => {
                            self.keep_skin_off(point, index, surface, gap);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Keeps skin point `point` off the place `surface` on the surface of bone
    /// `index`, `gap` under it as the body was built (`SkinOnBone`).
    fn keep_skin_off(&mut self, point: usize, index: usize, surface: Vec2, gap: f64) {
        let bone = self.bones[index];
        let along = normalized(subtract(bone.home_b, bone.home_a), Vec2 { x: 0.0, y: -1.0 });
        let out = scale(subtract(self.points[point].home, surface), 1.0 / gap);
        let (tau, sigma) = bone_frame(bone.home_a, bone.home_b, surface);
        self.skin_on_bone.push(SkinOnBone {
            point,
            bone: index,
            tau,
            sigma,
            out: (dot(out, along), dot(out, perpendicular(along))),
            floor: gap * (1.0 - FLESH_GIVES),
            impulse: 0.0,
        });
    }

    /// Holds point `point` to bone `index` alone, where it lies as built,
    /// to move as part of it (`PointHold::bony`).
    fn make_bony(&mut self, point: usize, index: usize) {
        let bone = self.bones[index];
        let (tau, sigma) = bone_frame(bone.home_a, bone.home_b, self.points[point].home);
        let hold = &mut self.point_holds[point];
        hold.posture = PostureBinding {
            bones: [index, MISSING_BONE],
            weights: [1.0, 0.0],
            tau: [tau, 0.0],
            sigma: [sigma, 0.0],
        };
        hold.posture_impulse = Vec2::default();
        hold.bony = true;
        self.bony_flesh.push(point);
    }

    /// The piece a point of flesh that moves as part of a whole shaped bone
    /// moves with this substep (`moves_as_bone`, `shaped_piece`).
    pub(super) fn bony_piece(&self, point: usize) -> Option<BonePiece> {
        let hold = self.point_holds.get(point)?;
        if !hold.bony {
            return None;
        }
        self.shaped_piece(hold.posture.bones[0])
    }

    /// Moves `piece` as a push `push` on its point `point` moves it, in
    /// mass times length, as a contact moves a point of flesh by its push
    /// over its mass: the piece goes and turns about its centre, from where
    /// the substep began, so that the point moves along the push as far as
    /// the piece's give at it (`move_piece`).
    pub(super) fn push_piece_at(&mut self, piece: &BonePiece, point: usize, push: Vec2) {
        let lever = subtract(self.points[point].previous, piece.centre);
        self.move_piece(
            piece,
            scale(push, 1.0 / piece.mass),
            cross(lever, push) / piece.inertia,
        );
    }

    /// Whether point `index` lies inside a whole shaped bone and moves as
    /// part of it.
    pub(super) fn moves_as_bone(&self, index: usize) -> bool {
        let hold = &self.point_holds[index];
        hold.bony
            && self
                .bones
                .get(hold.posture.bones[0])
                .is_some_and(|bone| self.bone_shape(bone).is_some())
    }

    /// The piece a whole shaped bone `bone` moves as this substep, with the
    /// flesh held to it (`sides.rs`).
    pub(super) fn shaped_piece(&self, bone: usize) -> Option<BonePiece> {
        let segment = self.bones.get(bone)?;
        self.bone_surface(segment)?;
        self.bone_pieces.get(bone).cloned().flatten()
    }

    /// Forgets what the skin over shaped bones, and the floor and the
    /// world's sides under them, gave last substep: each substep they are
    /// found afresh, as Box2D's contacts are without a warm start, which held
    /// the skin's own wall on bones worse (`skin_hold.rs`).
    pub(super) fn begin_shaped_bones(&mut self) {
        for held in &mut self.skin_on_bone {
            held.impulse = 0.0;
        }
        self.bones_on_the_ground.clear();
        self.meet_the_throat();
    }

    /// Finds the skin of each throat and nape (`Self::throat`) that the skull
    /// over it presses as the substep begins, and the place on the skull's
    /// surface that does, which that skin is then kept off as the skin over the
    /// skull is (`solve_skin_on_bone`). Hanging on the neck, it met nothing: a
    /// fighter that fell on the top of its head had its chin driven 45 px down
    /// the throat, and the jaw showed through its whole skin (3 of 294
    /// one-minute bouts, 2026-12-24).
    fn meet_the_throat(&mut self) {
        self.skin_met.clear();
        let mut met = Vec::new();
        let keeps = THROAT_KEEPS_MM / self.mm_per_px();
        let mut last: Option<(usize, Vec<Vec2>)> = None;
        for &(point, index) in &self.throat {
            let bone = self.bones[index];
            let at = self.points[point].previous;
            // The skull is about three times as long as its bone's rod is.
            let middle = lerp(bone.previous_a, bone.previous_b, 0.5);
            let far = 2.0 * distance(bone.previous_a, bone.previous_b) + keeps;
            if distance_sq(at, middle) > far * far {
                continue;
            }
            if last.as_ref().map_or(true, |&(of, _)| of != index) {
                let Some(shape) = self.bone_shape(&bone) else {
                    continue;
                };
                let (a, b) = (bone.previous_a, bone.previous_b);
                let places = (shape.outline.iter()).map(|&(tau, sigma)| on_bone(a, b, tau, sigma));
                last = Some((index, places.collect()));
            }
            let Some((_, outline)) = &last else {
                continue;
            };
            let Some((surface, gap)) = nearest_on_outline(outline, at) else {
                continue;
            };
            let within = inside(outline, at);
            if gap <= EPSILON || (gap > 2.0 * keeps && !within) {
                continue;
            }
            let side = if within { -1.0 } else { 1.0 };
            let out = scale(subtract(at, surface), side / gap);
            let line = subtract(bone.previous_b, bone.previous_a);
            let along = normalized(line, Vec2 { x: 0.0, y: -1.0 });
            let (tau, sigma) = bone_frame(bone.previous_a, bone.previous_b, surface);
            met.push(SkinOnBone {
                point,
                bone: index,
                tau,
                sigma,
                out: (dot(out, along), dot(out, perpendicular(along))),
                floor: keeps,
                impulse: 0.0,
            });
        }
        self.skin_met = met;
    }

    /// Notes the skin of the throat and the nape under each skull
    /// (`Self::throat`): the trunk's skin within `THROAT_MM` of it as built
    /// that no part of the skull carries or keeps off it already. Called once
    /// the flesh is bound to the bones (`bind_posture`).
    pub(super) fn note_the_throat(&mut self) {
        let reach = THROAT_MM / self.mm_per_px();
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            if bone.part != BonePart::Skull {
                continue;
            }
            let Some(shape) = self.bone_shape(&bone) else {
                continue;
            };
            let places = (shape.outline.iter())
                .map(|&(tau, sigma)| on_bone(bone.home_a, bone.home_b, tau, sigma));
            let outline: Vec<Vec2> = places.collect();
            for (point, flesh) in self.points.iter().enumerate() {
                if (flesh.body, flesh.sheet) != (bone.body, bone.sheet)
                    || flesh.layer != TissueLayer::Skin
                    || flesh.surface_depth > 0.5
                    || flesh.pinned
                    || flesh.is_ghost()
                {
                    continue;
                }
                let binding = self.point_holds[point].posture;
                let on_skull =
                    (0..2).any(|slot| binding.bones[slot] == index && binding.weights[slot] >= 0.5);
                let kept_off = (self.skin_on_bone.iter())
                    .any(|held| held.point == point && held.bone == index);
                let near =
                    nearest_on_outline(&outline, flesh.home).is_some_and(|(_, gap)| gap <= reach);
                if near && !on_skull && !kept_off {
                    self.throat.push((point, index));
                }
            }
        }
    }

    /// Holds each shaped bone off the floor and inside the world's sides by
    /// its outline, as Box2D holds a rigid body's shape on the ground, with
    /// the flesh it keeps under each place between: pressed nearer than the
    /// flesh gives (`FLESH_GIVES`), the place is pushed back out with the
    /// whole piece the bone moves as (`push_piece`), as firmly as a substep
    /// allows, and the flesh round it follows. Each shaped bone, or the feet's
    /// alone.
    pub(super) fn solve_shaped_bones_on_the_ground(
        &mut self,
        width: f64,
        floor_y: f64,
        h: f64,
        feet_alone: bool,
    ) {
        if self.bone_shapes.is_empty() {
            return;
        }
        let firmness = Softness::new(2.0 * PI * 0.25 / h, 1.0, h);
        let max_push = PUSH_OUT_SPEED * 1000.0 / self.mm_per_px();
        let mut pushed = false;
        for index in 0..self.bones.len() {
            if feet_alone && self.bones[index].part != BonePart::Foot {
                continue;
            }
            let Some(piece) = self.shaped_piece(index) else {
                continue;
            };
            let shape = self.bones[index].shape as usize - 1;
            let length = distance(self.bones[index].home_a, self.bones[index].home_b);
            let cap = self.bone_shapes[shape].tight && self.bones[index].part == BonePart::Foot;
            for place in 0..self.bone_shapes[shape].outline.len() {
                let (tau, sigma) = self.bone_shapes[shape].outline[place];
                let gives = if cap && tau > CAP_BEGINS {
                    CAP_GIVES
                } else {
                    FLESH_GIVES
                };
                let keeps = self.bone_shapes[shape].flesh[place] * length * (1.0 - gives);
                for (ground, out) in GROUNDS.iter().enumerate() {
                    // The floor bears a skeleton solved whole itself.
                    if ground == 0 && self.on_skeleton(self.carrier(index)) {
                        continue;
                    }
                    let bone = self.bone_as_carried(index);
                    let at = on_bone(bone.a, bone.b, tau, sigma);
                    let was = on_bone(bone.previous_a, bone.previous_b, tau, sigma);
                    let gap = match ground {
                        0 => floor_y - keeps - at.y,
                        1 => at.x - WORLD_SIDE_MARGIN - keeps,
                        _ => width - WORLD_SIDE_MARGIN - keeps - at.x,
                    };
                    let speed = dot(subtract(at, was), *out) / h;
                    let held = self.bones_on_the_ground.iter().position(|held| {
                        held.bone == index && held.place == place && held.ground == ground
                    });
                    // Apart from it and not reaching it this substep.
                    if held.is_none() && gap + speed.min(0.0) * h > 0.0 {
                        continue;
                    }
                    let lever = subtract(was, piece.centre);
                    let arm = cross(lever, *out);
                    // A fist whose wrist stands at its stop takes a push
                    // that would fold it further with its forearm, as one
                    // piece (`stopped_ends.rs`).
                    let through = self
                        .pushed_through_its_stop(index, was, *out)
                        .map(|(share, pieces, together)| (share, pieces.clone(), together));
                    let mass = match &through {
                        Some((share, _, (mass, middle, inertia))) => {
                            let arm_both = cross(subtract(was, *middle), *out);
                            1.0 / ((1.0 - share) * (1.0 / piece.mass + arm * arm / piece.inertia)
                                + share * (1.0 / mass + arm_both * arm_both / inertia))
                        }
                        None => 1.0 / (1.0 / piece.mass + arm * arm / piece.inertia),
                    };
                    let given = held.map_or(0.0, |held| self.bones_on_the_ground[held].impulse);
                    let impulse = firmness.contact_impulse(mass, speed, gap, given, max_push, h);
                    let total = (given + impulse).max(0.0);
                    let applied = total - given;
                    match held {
                        Some(held) => self.bones_on_the_ground[held].impulse = total,
                        None if total > 0.0 => self.bones_on_the_ground.push(OnTheGround {
                            bone: index,
                            place,
                            ground,
                            impulse: total,
                        }),
                        None => {}
                    }
                    if applied == 0.0 {
                        continue;
                    }
                    match through {
                        Some((share, pieces, _)) => {
                            self.push_piece(&piece, lever, scale(*out, applied * (1.0 - share)), h);
                            self.push_together(&pieces, was, scale(*out, applied * share), h);
                        }
                        None => self.push_piece(&piece, lever, scale(*out, applied), h),
                    }
                    pushed = true;
                }
            }
        }
        if pushed {
            self.move_flesh_with_sides();
        }
    }

    /// Keeps the skin over each shaped bone off it by the flesh between, as
    /// Box2D solves a contact point, as firmly as a substep allows: skin
    /// pressed nearer the bone than its flesh gives pushes the bone with all
    /// its flesh as one piece (`push_piece`), and is pushed back out by it.
    pub(super) fn solve_skin_on_bone(&mut self, h: f64) {
        if self.skin_on_bone.is_empty() && self.skin_met.is_empty() {
            return;
        }
        let firmness = Softness::new(2.0 * PI * 0.25 / h, 1.0, h);
        let max_push = PUSH_OUT_SPEED * 1000.0 / self.mm_per_px();
        let mut pushed = false;
        let over = self.skin_on_bone.len();
        for index in 0..over + self.skin_met.len() {
            let held = match index.checked_sub(over) {
                None => self.skin_on_bone[index],
                Some(met) => self.skin_met[met],
            };
            let skin_give = self.inverse_masses[held.point];
            if skin_give <= 0.0 {
                continue;
            }
            // Skin torn away from over the bone lies over it no more: a scrap
            // flying off a foot was thrown on by its toes, wherever it was, to
            // 450 m/s (2026-12-24). Skin met where it lies now, however far it has
            // slid, is there.
            if index < over && self.has_strayed(held.point) {
                continue;
            }
            let Some(piece) = self.shaped_piece(held.bone) else {
                continue;
            };
            let bone = self.bone_as_carried(held.bone);
            let line = subtract(bone.b, bone.a);
            let length = hypot(line.x, line.y).max(EPSILON);
            let way = scale(line, 1.0 / length);
            let out = add(
                scale(way, held.out.0),
                scale(perpendicular(way), held.out.1),
            );
            let surface = on_bone(bone.a, bone.b, held.tau, held.sigma);
            let skin = self.points[held.point];
            let gap = dot(subtract(skin.position, surface), out) - held.floor;
            let surface_velocity = on_bone(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                held.tau,
                held.sigma,
            );
            let skin_velocity = scale(subtract(skin.position, skin.previous), 1.0 / h);
            let speed = dot(subtract(skin_velocity, surface_velocity), out);
            let lever = subtract(surface, piece.centre);
            let arm = cross(lever, out);
            let bone_give = 1.0 / piece.mass + arm * arm / piece.inertia;
            let mass = 1.0 / (skin_give + bone_give);
            let impulse = firmness.contact_impulse(mass, speed, gap, held.impulse, max_push, h);
            let total = (held.impulse + impulse).max(0.0);
            let applied = total - held.impulse;
            match index.checked_sub(over) {
                None => self.skin_on_bone[index].impulse = total,
                Some(met) => self.skin_met[met].impulse = total,
            }
            if applied == 0.0 {
                continue;
            }
            let push = scale(out, applied);
            let point = &mut self.points[held.point];
            point.position = add(point.position, scale(push, skin_give * h));
            self.push_piece(&piece, lever, scale(push, -1.0), h);
            pushed = true;
        }
        if pushed {
            self.move_flesh_with_sides();
        }
    }

    /// Carries the flesh inside each shaped bone as part of it: whatever
    /// moved such a point off its place on the bone this pass, a fibre or a
    /// tie pulling it, a contact pushing it, or the bone's light line moved
    /// alone, moves the bone with all its flesh as one rigid piece by the
    /// momentum it gave the point, and the point is back in its place on the
    /// bone, as a rigid body takes the impulses on any part of it. Of every
    /// shaped bone, or of the feet's alone.
    pub(super) fn carry_bony_flesh(&mut self, feet_alone: bool) {
        if self.bony_flesh.is_empty() {
            return;
        }
        // Each shaped bone's sum of what its flesh was given, and of how
        // that turns it about its piece's centre.
        let mut given: Vec<(usize, BonePiece, Vec2, f64)> = Vec::new();
        for slot in 0..self.bony_flesh.len() {
            let index = self.bony_flesh[slot];
            let hold = self.point_holds[index];
            let bone_index = hold.posture.bones[0];
            if feet_alone && self.bones[bone_index].part != BonePart::Foot {
                continue;
            }
            let at = match given.last() {
                Some((last, ..)) if *last == bone_index => given.len() - 1,
                _ => match given.iter().position(|(bone, ..)| *bone == bone_index) {
                    Some(found) => found,
                    None => {
                        let Some(piece) = self.shaped_piece(bone_index) else {
                            continue;
                        };
                        given.push((bone_index, piece, Vec2::default(), 0.0));
                        given.len() - 1
                    }
                },
            };
            let bone = self.bones[bone_index];
            let place = on_bone(bone.a, bone.b, hold.posture.tau[0], hold.posture.sigma[0]);
            let point = &mut self.points[index];
            let moved = scale(subtract(point.position, place), point.mass);
            point.position = place;
            let lever = subtract(point.previous, given[at].1.centre);
            given[at].2 = add(given[at].2, moved);
            given[at].3 += cross(lever, moved);
        }
        let mut carried = false;
        for (_, piece, moved, turning) in given {
            if moved == Vec2::default() && turning == 0.0 {
                continue;
            }
            self.move_piece(
                &piece,
                scale(moved, 1.0 / piece.mass),
                turning / piece.inertia,
            );
            carried = true;
        }
        if carried {
            self.move_flesh_with_sides();
            // A foot so moved has its toes with it (`feet.rs`).
            self.place_fixed_bones();
        }
    }
}

/// Whether `at` lies inside the polygon `outline`, by the even-odd rule.
pub(super) fn inside(outline: &[Vec2], at: Vec2) -> bool {
    let count = outline.len();
    let mut within = false;
    for k in 0..count {
        let (p, q) = (outline[k], outline[(k + 1) % count]);
        if (p.y > at.y) != (q.y > at.y) {
            let x = p.x + (at.y - p.y) / (q.y - p.y) * (q.x - p.x);
            if at.x < x {
                within = !within;
            }
        }
    }
    within
}

/// The place on the polygon `outline` nearest `at`, and how far it lies.
fn nearest_on_outline(outline: &[Vec2], at: Vec2) -> Option<(Vec2, f64)> {
    let count = outline.len();
    (0..count)
        .map(|k| {
            let (p, q) = (outline[k], outline[(k + 1) % count]);
            let place = lerp(p, q, segment_t(at, p, q));
            (place, distance(at, place))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// The place along the line through `places` nearest `at`, and how far off it
/// is.
fn nearest_on_line(places: &[Vec2], at: Vec2) -> Option<(Vec2, f64)> {
    places
        .windows(2)
        .map(|ends| {
            let place = lerp(ends[0], ends[1], segment_t(at, ends[0], ends[1]));
            (place, distance(at, place))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// A quarter turn counterclockwise.
fn perpendicular(value: Vec2) -> Vec2 {
    Vec2 {
        x: -value.y,
        y: value.x,
    }
}

/// Where a place `(tau, sigma)` on a bone from `a` to `b` lies.
pub(super) fn on_bone(a: Vec2, b: Vec2, tau: f64, sigma: f64) -> Vec2 {
    let along = subtract(b, a);
    let across = Vec2 {
        x: -along.y,
        y: along.x,
    };
    add(a, add(scale(along, tau), scale(across, sigma)))
}

/// Triangles that fill the simple polygon `places`, by ear clipping.
pub(crate) fn fill_outline(places: &[Vec2]) -> Vec<[u16; 3]> {
    let count = places.len();
    if count < 3 {
        return Vec::new();
    }
    let area: f64 = (0..count)
        .map(|k| cross(places[k], places[(k + 1) % count]))
        .sum();
    let turn = if area >= 0.0 { 1.0 } else { -1.0 };
    let mut left: Vec<usize> = (0..count).collect();
    let mut triangles = Vec::new();
    let mut guard = 0;
    while left.len() > 3 && guard < count * count {
        guard += 1;
        let n = left.len();
        let ear = (0..n).find(|&k| {
            let (p, q, r) = (left[(k + n - 1) % n], left[k], left[(k + 1) % n]);
            let (a, b, c) = (places[p], places[q], places[r]);
            let convex = cross(subtract(b, a), subtract(c, b)) * turn > 0.0;
            convex
                && left.iter().all(|&other| {
                    other == p || other == q || other == r || !in_triangle(places[other], a, b, c)
                })
        });
        let Some(k) = ear else {
            break;
        };
        let (p, q, r) = (left[(k + n - 1) % n], left[k], left[(k + 1) % n]);
        triangles.push([p as u16, q as u16, r as u16]);
        left.remove(k);
    }
    if left.len() == 3 {
        triangles.push([left[0] as u16, left[1] as u16, left[2] as u16]);
    }
    triangles
}

/// Whether `p` lies inside the triangle `a`, `b`, `c`, either way round.
fn in_triangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let d1 = cross(subtract(b, a), subtract(p, a));
    let d2 = cross(subtract(c, b), subtract(p, b));
    let d3 = cross(subtract(a, c), subtract(p, c));
    let negative = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let positive = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(negative && positive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// A fighter's skull and fists are filled with bone. The skin over the
    /// skull keeps flesh as thick as a man's off it, 6 mm over the crown and
    /// forehead and 11-12 at the mouth and chin; the skin of a clenched
    /// fist, 3.5 mm over the knuckles, is tight on its bones and part of it. The
    /// tip of the nose alone stands further out, as a real one does.
    #[test]
    fn a_fighter_s_skull_and_fists_are_bone_under_thin_skin() {
        let world = create_side_fighters(Materials::default());
        let rig = world.bodies[0].fighter.clone().unwrap();
        let mm = world.mm_per_px();
        for (name, bone, tight) in [
            ("skull", rig.skull, false),
            ("lead fist", rig.hands[0], true),
            ("rear fist", rig.hands[1], true),
        ] {
            let bony: Vec<usize> = world
                .bony_flesh
                .iter()
                .copied()
                .filter(|&point| world.point_holds[point].posture.bones[0] == bone)
                .collect();
            let bony_skin = bony
                .iter()
                .filter(|&&point| {
                    world.points[point].layer == TissueLayer::Skin
                        && world.points[point].surface_depth <= 0.5
                })
                .count();
            // The tip of the nose stands out on gristle, apart from the rest.
            let off = |nose: bool| -> Vec<f64> {
                world
                    .skin_on_bone
                    .iter()
                    .filter(|held| held.bone == bone)
                    .filter(|held| world.nose_reach(bone, held.point).is_some() == nose)
                    .map(|held| held.floor / (1.0 - FLESH_GIVES) * mm)
                    .collect()
            };
            let (skin, nose) = (off(false), off(true));
            let thinnest = skin.iter().copied().fold(f64::INFINITY, f64::min);
            let thickest = skin.iter().copied().fold(0.0, f64::max);
            println!(
                "{name}: {} points of flesh are bone, {bony_skin} of them its skin; {} points of skin lie over it, {thinnest:.1}-{thickest:.1} mm off it",
                bony.len(),
                skin.len()
            );
            assert!(bony.len() >= 10, "{name}: {}", bony.len());
            if tight {
                assert!(nose.is_empty(), "{name}: a nose on a fist");
                assert!(
                    skin.is_empty() && bony_skin >= 6,
                    "{name}: {} {bony_skin}",
                    skin.len()
                );
            } else {
                assert!(
                    bony_skin == 0 && skin.len() >= 8,
                    "{name}: {bony_skin} {}",
                    skin.len()
                );
                assert!(
                    thinnest > 1.0 && thickest <= SKIN_ON_BONE_MM,
                    "{name}: {thinnest} {thickest}"
                );
                assert!(
                    nose.len() == 1 && (24.0..32.0).contains(&nose[0]),
                    "the tip of the nose lies {nose:?} mm off the skull"
                );
            }
        }
    }

    /// A fighter knocked out rests its skull on the floor as it lies, and
    /// its fists as it gets up on them, on the flesh over them:
    /// no place round either sinks into the floor. Held up only where their
    /// flesh met the floor, the skull of a fighter knocked down sank 45 mm
    /// into it as its head struck it, and a fist planted to get up 11 to 15
    /// mm, through their own skin.
    #[test]
    fn a_skull_and_fists_rest_on_the_floor_on_their_flesh() {
        let mut world = create_side_fighters_at(Materials::default(), 0.60);
        world.materials.knockout_turn = 10.0;
        let dt = world.materials.fixed_dt;
        let mm = world.mm_per_px();
        let mut deepest = (f64::MIN, String::new(), 0);
        for step in 0..600 {
            let mut input = InputState::default();
            if step == 70 {
                input.moves[0] = Some((0, Move::Cross));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            for body in 0..2 {
                let rig = world.bodies[body].fighter.clone().unwrap();
                for (name, bone) in [
                    ("skull", rig.skull),
                    ("lead fist", rig.hands[0]),
                    ("rear fist", rig.hands[1]),
                ] {
                    let sunk = world
                        .bone_outline(&world.bones[bone])
                        .iter()
                        .map(|place| (place.y - world.floor_y()) * mm)
                        .fold(f64::MIN, f64::max);
                    if sunk > deepest.0 {
                        deepest = (sunk, format!("fighter {body}'s {name}"), step);
                    }
                }
            }
        }
        println!("deepest: {deepest:?}");
        assert!(
            deepest.0 < 1.0,
            "{} sank {:.1} mm into the floor on step {}",
            deepest.1,
            deepest.0,
            deepest.2
        );
    }

    #[test]
    fn an_outline_is_filled_by_triangles_covering_its_area() {
        // An L, which has a corner turned in.
        let places: Vec<Vec2> = [
            (0.0, 0.0),
            (4.0, 0.0),
            (4.0, 1.0),
            (1.0, 1.0),
            (1.0, 3.0),
            (0.0, 3.0),
        ]
        .iter()
        .map(|&(x, y)| Vec2 { x, y })
        .collect();
        let triangles = fill_outline(&places);
        assert_eq!(triangles.len(), 4);
        let area: f64 = triangles
            .iter()
            .map(|t| {
                let (a, b, c) = (
                    places[t[0] as usize],
                    places[t[1] as usize],
                    places[t[2] as usize],
                );
                cross(subtract(b, a), subtract(c, a)).abs() * 0.5
            })
            .sum();
        assert!((area - 6.0).abs() < 1.0e-9, "{area}");
    }

    /// How deep the skin of fighter `body`'s throat is inside its skull's surface,
    /// at the deepest, in pixels; 0 for none.
    fn throat_in_skull(world: &World, throat: &[(usize, usize)], body: usize) -> f64 {
        let skull = world.bodies[body]
            .fighter
            .as_ref()
            .expect("a fighter")
            .skull;
        let outline = world.bone_outline(&world.bones[skull]);
        (throat.iter())
            .filter(|&&(_, bone)| bone == skull)
            .map(|&(point, _)| world.points[point].position)
            .filter(|&at| inside(&outline, at))
            .filter_map(|at| nearest_on_outline(&outline, at))
            .fold(0.0, |most: f64, (_, deep)| most.max(deep))
    }

    /// `cargo test --release --lib print_chins_in_throats -- --ignored
    /// --nocapture`: how deep the chin goes into the skin of the throat in random
    /// fights (`RP_FIGHTS`, 24, from `RP_FIRST`, 1), on several settings side by
    /// side (`RP_SIDES`, `;` between them; the game's fighters and two joint by
    /// joint if not): the steps deeper than 0.5, 1, 2 and 3 px, and the deepest
    /// three with their fights and steps.
    #[test]
    #[ignore = "prints how deep chins go into throats; run with --ignored --nocapture"]
    fn print_chins_in_throats() {
        let number = |name: &str, otherwise: usize| -> usize {
            std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
        };
        let (fights, first) = (number("RP_FIGHTS", 24), number("RP_FIRST", 1));
        let sides = std::env::var("RP_SIDES")
            .unwrap_or_else(|_| "one_skeleton=true;one_skeleton=false".into());
        for side in sides.split(';') {
            let changed = crate::parse_settings(&[side.to_string()]).expect("RP_SIDES's settings");
            let stood = super::super::many_falls::fighters_on(&changed, SIDE_FIGHTER_SPACING);
            let throat = stood.throat.clone();
            let played = super::super::on_all_cores::all_in_order(fights, |index| {
                let mut world = stood.clone();
                let mut moves = super::super::side_fights::RandomMoves::new((first + index) as u64);
                let dt = world.materials.fixed_dt;
                let (mut steps, mut deepest) = ([0u32; 4], (0.0, 0));
                for step in 0..1200 {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        input.moves[body] = made.map(|made| (body, made));
                    }
                    world.step(dt, &input, SCENARIO_WIDTH);
                    for body in 0..2 {
                        let deep = throat_in_skull(&world, &throat, body);
                        for (count, least) in steps.iter_mut().zip([0.5, 1.0, 2.0, 3.0]) {
                            *count += u32::from(deep > least);
                        }
                        if deep > deepest.0 {
                            deepest = (deep, step);
                        }
                    }
                }
                (steps, deepest)
            });
            let steps: Vec<u32> = (0..4)
                .map(|least| played.iter().map(|fight| fight.0[least]).sum())
                .collect();
            let mut worst: Vec<(f64, usize, usize)> = (played.iter().enumerate())
                .map(|(index, fight)| (fight.1 .0, first + index, fight.1 .1))
                .collect();
            worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!("{side}: {fights} fights; steps with the throat's skin deeper in the skull than 0.5, 1, 2, 3 px: {steps:?}; deepest (px, fight, step) {:.1?}", &worst[..worst.len().min(4)]);
        }
    }

    /// A chin driven down into the throat stops on its skin: with a fighter's
    /// head driven at its chest at 3 m/s for a fifth of a second, as when it
    /// falls on its crown, no skin of the throat gets past the skull's surface by
    /// more than 2 px, where with nothing between them it got 12 px in and the
    /// jaw showed. "Nothing between them" is without the throat's flesh keeping
    /// its shape too, which alone stops the chin 6 px in
    /// (`squeeze.rs`).
    #[test]
    fn a_chin_stops_on_the_throat() {
        let deepest = |changed: &[(String, String)], meets: bool| {
            let mut world = super::super::many_falls::fighters_on(changed, 1.2);
            for body in &mut world.bodies {
                body.ai = None;
            }
            assert!(!world.throat.is_empty(), "no skin of a throat is noted");
            let throat = world.throat.clone();
            if !meets {
                world.throat.clear();
            }
            let dt = world.materials.fixed_dt;
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            let mut deepest: f64 = 0.0;
            for _ in 0..12 {
                // The skull with all it carries, on toward the chest.
                let toward = normalized(
                    subtract(world.bones[rig.thoracic].b, world.bones[rig.skull].b),
                    Vec2 { x: 0.0, y: 1.0 },
                );
                let travel = scale(toward, 3.0 * 1000.0 / world.mm_per_px() * dt);
                for (point, hold) in world.points.iter_mut().zip(&world.point_holds) {
                    if hold.posture.bones[0] == rig.skull && hold.posture.weights[0] > 0.5 {
                        point.previous = subtract(point.position, travel);
                    }
                }
                let skull = &mut world.bones[rig.skull];
                skull.previous_a = subtract(skull.a, travel);
                skull.previous_b = subtract(skull.b, travel);
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                deepest = deepest.max(throat_in_skull(&world, &throat, 0));
            }
            deepest
        };
        let by_joints = super::super::many_falls::joint_by_joint();
        for (changed, most) in [(&[][..], 2.0), (&by_joints[..], 2.0)] {
            let mut folds = changed.to_vec();
            folds.push(("flesh_keeps_shape".into(), "false".into()));
            let (met, unmet) = (deepest(changed, true), deepest(&folds, false));
            println!(
                "{changed:?}: the throat's skin {met:.1} px inside the skull, {unmet:.1} with nothing between"
            );
            assert!(
                met < most,
                "{changed:?}: the throat's skin is {met:.1} px inside the skull"
            );
            assert!(unmet > 6.0, "the test's blow is too soft: {unmet:.1} px");
        }
    }
}
