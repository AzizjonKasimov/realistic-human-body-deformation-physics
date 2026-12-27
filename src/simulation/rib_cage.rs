//! A side-view fighter's rib cage (`Materials::fighter_rib_cage`).
//!
//! A fighter's chest had four ribs: rods hung on the chest's spine by a joint
//! each, as light as 150 grams, their front ends loose in the flesh, with no
//! breastbone in front of them and no bone at all in the chest's top. The
//! flesh dragged them about, 9 mm on average at the top rib's tip and up to
//! 33 in a fight (`print_rib_cage`, 2026-12-23), and whatever else moved bones
//! treated each as a loose stick. The rule that keeps a bone inside its own
//! skin (`skin_hold.rs`) was the worst of it: as a fighter's chin came down on
//! its chest, the skin folded over in the crease between them, the top rib,
//! deep in the chest, read as 8 cm outside that turned skin, and the rule
//! threw the muscle of the throat and the chest's top 5 to 10 cm a step to
//! cover it: 63 of the 69 fibres twelve random fights tore, and the top rib's
//! joint slipping whenever a fighter folded its head onto its chest, which two
//! tries at that joint had not cured (2026-12-05).
//!
//! Here the cage is a real one's: twelve ribs, sloping down from the back to
//! the front, the first seven's cartilages meeting the breastbone and the next
//! three's the cartilage above, the last two floating, as deep and as sloped
//! as 1,225 men's (Robinson et al. 2024, doi:10.3389/fbioe.2024.1432911: 195
//! mm deep, give or take 18; the first rib 59 degrees from the back's line and
//! the seventh 61; the breastbone leaning 26). Each rib is fixed on the
//! vertebrae it grows from, and the breastbone on the upper six, whose ribs
//! carry it, as one piece of bone: a rib turns a few degrees on its vertebra
//! as its owner breathes and no more, and multibody models of the trunk weld
//! the ribs to their vertebrae or solve them as one closed frame (Bruno,
//! Bouxsein and Anderson 2015, doi:10.1115/1.4030408). So the cage bends where
//! the chest's spine does, between its blocks of vertebrae (`spine.rs`), and
//! holds its shape everywhere else, as the skull holds the head's.
//!
//! A bone fixed on another has no motion of its own ([`FixedBone`]): it is
//! put where the other carries it, it weighs in the other's piece
//! (`sides.rs`), and what pulls or pushes it, its muscle's ties (`soft.rs`)
//! or a fist landing on it, moves that piece, the vertebrae with their slice
//! of the chest. Held on instead by a joint at each end, a light rib between
//! the heavy chest and its heavy flesh tore itself off (2026-12-05: 109
//! joints in 96 tries, against 7). A rib that breaks comes free, and its
//! joint holds the piece on the spine from then on. How far the cage gives
//! under a blow is reckoned where blows are (`cover.rs`,
//! `RIB_CAGE_STIFFNESS`), and the chest's flesh, tied to the cage, gives over
//! it.

use super::sides::BonePiece;
use super::stance::bone_frame;
use super::*;
use crate::profile::{Joints, Place};

/// How many ribs a side has.
pub(super) const RIBS: usize = 12;
/// How many of them, from the first down, the breastbone's block carries: the
/// upper six vertebrae's (`spine::THORACIC_SHARES`), then three, then three.
pub(super) const RIBS_BY_BLOCK: [usize; 3] = [6, 3, 3];

/// Where each rib leaves the back, the first rib first, as a share of the
/// chest's spine from the waist up: at the disc over its own vertebra, or, for
/// the first and the last two, at the vertebra itself, each vertebra as high
/// as its block has it (`profile::CHEST_BLOCKS_UP`).
const ROOTS_UP: [f64; RIBS] = [
    0.965, 0.925, 0.850, 0.775, 0.700, 0.625, 0.550, 0.468, 0.387, 0.305, 0.152, 0.051,
];
/// Where each rib's bone ends and its cartilage begins, forward of the waist
/// and up from it with the chest upright, in body heights. The first seven
/// slope about 30 degrees down from the back's line across, and the next
/// steeper, down to the tenth, whose end is the lowest of the cage in front.
/// The figure's chest is 26 cm from top to bottom along the spine where a man
/// of its height has about 28, so its cage is lower than a man's: 31 cm
/// against 37.
const ENDS: [Place; RIBS] = [
    (0.0580, 0.1165),
    (0.0690, 0.1010),
    (0.0765, 0.0850),
    (0.0825, 0.0695),
    (0.0865, 0.0550),
    (0.0885, 0.0415),
    (0.0875, 0.0285),
    (0.0810, 0.0115),
    (0.0715, -0.0075),
    (0.0590, -0.0265),
    (0.0370, -0.0215),
    (0.0245, -0.0180),
];
/// The breastbone, from the notch at its top, level with the disc between the
/// second and the third vertebra, to its lower end, level with that between
/// the ninth and the tenth: 15.5 cm long, leaning 26 degrees.
const BREASTBONE: [Place; 2] = [(0.0690, 0.1250), (0.1070, 0.0455)];
/// How far down the breastbone the first seven ribs' cartilages meet it, as
/// shares of its length.
const CARTILAGES_MEET: [f64; 7] = [0.12, 0.30, 0.45, 0.59, 0.72, 0.85, 0.98];
/// How far along the cartilage above it the eighth, ninth and tenth ribs'
/// cartilages meet it, from that one's rib toward the breastbone.
const CARTILAGE_MEETS_ABOVE: f64 = 0.55;

/// How thick a rib and the breastbone are, as the radius of their rods, in
/// pixels: about 12 and 17 mm across as they are drawn.
const RIB_RADIUS: f64 = 2.2;
const BREASTBONE_RADIUS: f64 = 3.0;
/// What both sides' ribs and the breastbone weigh, in kilograms.
const RIBS_KG: f64 = 0.5;
const BREASTBONE_KG: f64 = 0.1;
/// How strong the first rib and the last are, against
/// `Materials::bone_fracture_impulse`: as the four ribs before them were, from
/// the highest to the lowest.
const STRONG: [f64; 2] = [0.74, 0.62];
/// How strong the breastbone is: about as a forearm as this engine has it
/// (`body::bone_strength`). Hub impacts on the chest broke it in few of the
/// bodies whose ribs they broke (Kroell et al. 1974).
pub(super) const BREASTBONE_STRONG: f64 = 0.94;
/// How far the back of each rib curves out behind the point it leaves the
/// spine at before it comes round to the side, in body heights: a real one's
/// angle, the hindmost point of the cage.
const RIB_ANGLE_BEHIND: f64 = 0.0095;

/// A bone that has no motion of its own and moves as part of another, as a
/// rib does with the vertebrae it grows from.
#[derive(Clone, Copy, Debug)]
pub(super) struct FixedBone {
    pub(super) bone: usize,
    /// The bone it is fixed on.
    pub(super) on: usize,
    /// The joint between them, which holds nothing while it is fixed
    /// (`BoneJoint::fixed`) and holds what is left of it on once it breaks.
    pub(super) joint: usize,
    /// Where its ends lie in the other's frame, along it and across it
    /// (`stance::bone_frame`).
    a: (f64, f64),
    b: (f64, f64),
    /// Where its far end lay there as the substep began: where it lies now,
    /// but for toes, which bend on their foot (`feet.rs`).
    b_began: (f64, f64),
    /// Whether its far end is held too, as a rib's is by its cartilage on the
    /// breastbone (`bending.rs`).
    pub(super) held_far: bool,
    /// How far its ends lie off the line of the whole bone it is a piece of, there:
    /// nothing for a whole one (`World::fix_halves`).
    off: [(f64, f64); 2],
    /// Where its ends were last put, by which what has moved it since shows.
    at: [Vec2; 2],
}

/// The place `(tau, sigma)` in the frame of a bone from `a` to `b`
/// (`stance::bone_frame`), or how fast it moves for ends moving at `a` and
/// `b`.
pub(super) fn carried(a: Vec2, b: Vec2, (tau, sigma): (f64, f64)) -> Vec2 {
    let along = subtract(b, a);
    add(
        lerp(a, b, tau),
        scale(
            Vec2 {
                x: -along.y,
                y: along.x,
            },
            sigma,
        ),
    )
}

impl FixedBone {
    /// The place `(tau, sigma)` in this bone's frame, in the frame of the bone
    /// it is fixed on: the one frame in the other, each a turn and a stretch.
    pub(super) fn in_carrier(&self, tau: f64, sigma: f64) -> (f64, f64) {
        let along = (self.b.0 - self.a.0, self.b.1 - self.a.1);
        (
            self.a.0 + tau * along.0 - sigma * along.1,
            self.a.1 + tau * along.1 + sigma * along.0,
        )
    }

    /// The same bone in a world its own joins, whose lists hold `bones` bones
    /// and `joints` joints already (`World::add_body`).
    pub(super) fn moved(self, bones: usize, joints: usize) -> Self {
        Self {
            bone: self.bone + bones,
            on: self.on + bones,
            joint: self.joint + joints,
            ..self
        }
    }

    /// The same bone in the mirror (`World::mirrored`): what lies across the
    /// other bone lies the other way across it.
    pub(super) fn mirrored(self) -> Self {
        Self {
            a: (self.a.0, -self.a.1),
            b: (self.b.0, -self.b.1),
            b_began: (self.b_began.0, -self.b_began.1),
            off: self.off.map(|off| (off.0, -off.1)),
            ..self
        }
    }
}

/// The bones of a rib cage in the world's lists: its ribs, the first first,
/// and its breastbone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RibCage {
    pub(super) ribs: [usize; RIBS],
    pub(super) breastbone: usize,
}

impl RibCage {
    /// The cage moved to follow `bones` bones already in a world it joins
    /// (`fighter::Rig::move_indices`).
    pub(super) fn move_indices(&mut self, bones: usize) {
        for rib in &mut self.ribs {
            *rib += bones;
        }
        self.breastbone += bones;
    }
}

/// Where a rib cage's bones lie in the figure with its joints at `joints`:
/// each rib from the spine to its end, the first first, and the breastbone
/// from its top down.
fn places(joints: &Joints) -> ([[Place; 2]; RIBS], [Place; 2]) {
    (
        std::array::from_fn(|rib| {
            [
                joints.chest_spine(ROOTS_UP[rib]),
                joints.on_chest(ENDS[rib]),
            ]
        }),
        BREASTBONE.map(|place| joints.on_chest(place)),
    )
}

/// Builds the rib cage of a fighter whose figure's joints lie at `joints`,
/// each place of the figure where `at` puts it, with `add_bone` (its ends, its
/// radius, its part and its strength), the breastbone after the ribs.
pub(super) fn add_bones(
    world: &mut World,
    joints: &Joints,
    at: impl Fn(Place) -> Vec2,
    mut add_bone: impl FnMut(&mut World, (Vec2, Vec2), f64, BonePart, f64) -> usize,
) -> RibCage {
    let (ribs, breastbone) = places(joints);
    let ribs = std::array::from_fn(|rib| {
        let [root, end] = ribs[rib];
        let down = rib as f64 / (RIBS - 1) as f64;
        let strong = STRONG[0] + (STRONG[1] - STRONG[0]) * down;
        let index = add_bone(
            world,
            (at(root), at(end)),
            RIB_RADIUS,
            BonePart::Rib,
            strong,
        );
        world.bones[index].kind = BoneKind::Rib;
        index
    });
    let breastbone = add_bone(
        world,
        (at(breastbone[0]), at(breastbone[1])),
        BREASTBONE_RADIUS,
        BonePart::Breastbone,
        BREASTBONE_STRONG,
    );
    RibCage { ribs, breastbone }
}

/// The surface of each part of a rib cage in the figure with its joints at
/// `joints`, the part on the chest's highest block of vertebrae first: its back,
/// up the hindmost points of its ribs, and its front, down the breastbone or
/// the ends of its ribs. Its lowest rib closes it.
pub(super) fn surfaces(joints: &Joints) -> [[Vec<Place>; 2]; 3] {
    let (ribs, breastbone) = places(joints);
    let behind = |rib: usize| {
        let ([root, _], [back, _]) = (ribs[rib], [(-RIB_ANGLE_BEHIND, -0.002), (0.0, 0.0)]);
        let turned = joints.on_chest(back);
        let waist = joints.on_chest((0.0, 0.0));
        (root.0 + turned.0 - waist.0, root.1 + turned.1 - waist.1)
    };
    let front = BREASTBONE.map(|(x, y)| joints.on_chest((x + 0.004, y + 0.002)));
    let mut first = 0;
    let mut parts = RIBS_BY_BLOCK.map(|count| {
        let block = first..first + count;
        first += count;
        [
            block.clone().rev().map(behind).collect(),
            block.map(|rib| ribs[rib][1]).collect(),
        ]
    });
    // The breastbone in front of the upper ribs' ends, down to its lower end,
    // and then the end of the last of them.
    let last = ribs[RIBS_BY_BLOCK[0] - 1][1];
    parts[0][1] = vec![
        breastbone[0],
        front[0],
        (
            (front[0].0 + front[1].0) * 0.5,
            (front[0].1 + front[1].1) * 0.5,
        ),
        front[1],
        last,
    ];
    parts
}

impl World {
    /// Fixes the bones of `cage` on the chest's blocks of vertebrae `blocks`,
    /// the lowest first (`FixedBone`): each rib on the block it grows from,
    /// and the breastbone on the highest.
    pub(super) fn fix_rib_cage(&mut self, cage: &RibCage, blocks: [usize; 3]) {
        let mut first = 0;
        for (block, &count) in blocks.iter().rev().zip(&RIBS_BY_BLOCK) {
            for (rib, &bone) in cage.ribs.iter().enumerate().skip(first).take(count) {
                // The last two float: nothing holds their ends.
                self.fix_bone(bone, *block, rib < RIBS - 2, (-0.40, 0.40));
            }
            first += count;
        }
        self.fix_bone(cage.breastbone, blocks[2], true, (-0.40, 0.40));
    }

    /// Fixes bone `bone` on bone `on` where both lie as built, its `a` end the
    /// nearer to it, to move as part of it from now on (`FixedBone`), its far
    /// end held or not; once it breaks, what is left of it turns on the other
    /// within `range`.
    pub(super) fn fix_bone(&mut self, bone: usize, on: usize, held_far: bool, range: (f64, f64)) {
        let (own, other) = (self.bones[bone], self.bones[on]);
        let along = segment_t(own.home_a, other.home_a, other.home_b);
        let Some(joint) = self.add_bone_joint(on, along, bone, 0.0, range.0, range.1) else {
            return;
        };
        self.bone_joints[joint].fixed = true;
        let b = bone_frame(other.home_a, other.home_b, own.home_b);
        self.fixed_bones.push(FixedBone {
            bone,
            on,
            joint,
            a: bone_frame(other.home_a, other.home_b, own.home_a),
            b,
            b_began: b,
            held_far,
            off: [(0.0, 0.0); 2],
            at: [own.a, own.b],
        });
        self.bones[bone].fixed = self.fixed_bones.len() as u16;
    }

    /// How bone `bone` is fixed on another, or `None` for one that moves by
    /// itself.
    pub(super) fn fixed_bone(&self, bone: usize) -> Option<&FixedBone> {
        let place = self.bones.get(bone)?.fixed.checked_sub(1)?;
        self.fixed_bones.get(usize::from(place))
    }

    /// Bone `bone` where it is now: one fixed on another where that one
    /// carries it, which a push has moved since it was last put in its place
    /// (`place_fixed_bones`). Read from its own line, a foot's toes stayed
    /// where they were as the floor pushed the foot by one place round them
    /// after another, each giving the whole push again, and the foot burst as
    /// it came down (`feet.rs`).
    pub(super) fn bone_as_carried(&self, bone: usize) -> BoneSegment {
        let mut segment = self.bones[bone];
        if let Some(fixed) = self.fixed_bone(bone) {
            let on = &self.bones[fixed.on];
            segment.a = carried(on.a, on.b, fixed.a);
            segment.b = carried(on.a, on.b, fixed.b);
        }
        segment
    }

    /// The bone that carries bone `bone`: the one it is fixed on, or itself.
    pub(super) fn carrier(&self, bone: usize) -> usize {
        self.fixed_bone(bone).map_or(bone, |fixed| fixed.on)
    }

    /// Fixes both halves of the fixed bone `first`, just broken, where they lie on
    /// what it is fixed on, `second` the one beyond, `link` the joint between them: a
    /// broken rib is held by the muscles between it and the next ones, a collarbone's
    /// halves by those that hang on them, and hardly stirs. Let go, its light pieces
    /// swam about in the chest, each on a joint of its own, and one that a joint held
    /// with its share of the chest's flesh burst his side (2026-12-25).
    pub(super) fn fix_halves(&mut self, first: usize, second: usize, link: usize) {
        let slot = usize::from(self.bones[first].fixed);
        let Some(whole) = slot
            .checked_sub(1)
            .and_then(|slot| self.fixed_bones.get(slot).copied())
        else {
            return;
        };
        let on = self.bones[whole.on];
        let place = |at: Vec2| bone_frame(on.a, on.b, at);
        let (near, beyond) = (self.bones[first], self.bones[second]);
        let share = near.rest_length / (near.rest_length + beyond.rest_length).max(EPSILON);
        let crack = place(near.b);
        let dent = (
            crack.0 - (whole.a.0 + (whole.b.0 - whole.a.0) * share),
            crack.1 - (whole.a.1 + (whole.b.1 - whole.a.1) * share),
        );
        self.fixed_bones[slot - 1] = FixedBone {
            b: crack,
            b_began: crack,
            held_far: false,
            off: [whole.off[0], dent],
            at: [near.a, near.b],
            ..whole
        };
        let end = place(beyond.b);
        self.fixed_bones.push(FixedBone {
            bone: second,
            joint: link,
            a: place(beyond.a),
            b: end,
            b_began: end,
            off: [dent, whole.off[1]],
            at: [beyond.a, beyond.b],
            ..whole
        });
        self.bones[second].fixed = self.fixed_bones.len() as u16;
    }

    /// Lets bone `bone` go: from now on it moves by itself, and its joint holds what
    /// is left of it on.
    pub(super) fn let_go_of_fixed_bone(&mut self, bone: usize) {
        let Some(&fixed) = self.fixed_bone(bone) else {
            return;
        };
        self.bones[bone].fixed = 0;
        if let Some(joint) = self.bone_joints.get_mut(fixed.joint) {
            joint.fixed = false;
        }
    }

    /// Moves what is fixed on bone `bone`, just broken in two, to the piece
    /// that carries it now, where it lies: the one its joint went to
    /// (`fracture_bone`), or none, if the break tore that joint. Left on the
    /// first piece, a broken foot's toes hung on its heel, a third as long as
    /// they are, and swung their skin round until it left at 575 m/s
    /// (2026-12-24, `feet.rs`).
    pub(super) fn split_fixed_bones(&mut self, bone: usize) {
        for slot in 0..self.fixed_bones.len() {
            let fixed = self.fixed_bones[slot];
            let own = self.bones[fixed.bone];
            if fixed.on != bone || usize::from(own.fixed) != slot + 1 {
                continue;
            }
            let joint = &self.bone_joints[fixed.joint];
            if joint.broken {
                self.let_go_of_fixed_bone(fixed.bone);
                continue;
            }
            let on = joint.a;
            let piece = self.bones[on];
            let b = bone_frame(piece.a, piece.b, own.b);
            self.fixed_bones[slot] = FixedBone {
                on,
                a: bone_frame(piece.a, piece.b, own.a),
                b,
                b_began: b,
                ..fixed
            };
            // The pieces of a broken bone are rods (`World::bone_shape`), and
            // so is what they carry: solid still, a broken foot's toes and its
            // light front piece shook each other until muscle left at 224 m/s.
            self.bones[fixed.bone].shape = 0;
        }
    }

    /// Moves the far end of the fixed bone `bone` to the place `b` in the frame
    /// of the bone it is fixed on, where it is put next (`feet.rs`).
    pub(super) fn move_fixed_end(&mut self, bone: usize, b: (f64, f64)) {
        let slot = usize::from(self.bones[bone].fixed);
        if let Some(fixed) = slot
            .checked_sub(1)
            .and_then(|slot| self.fixed_bones.get_mut(slot))
        {
            fixed.b = b;
        }
    }

    /// Puts the ends of the fixed bone `bone` at `a` and `b` there, the pieces it has
    /// broken into along the line between them (`shoulders.rs`).
    pub(super) fn move_fixed_ends(&mut self, bone: usize, a: (f64, f64), b: (f64, f64)) {
        let whole = self.bones[bone];
        for (slot, fixed) in self.fixed_bones.iter_mut().enumerate() {
            let piece = &self.bones[fixed.bone];
            let of_it = fixed.bone == bone || (piece.fractured && piece.cover == whole.cover);
            if !of_it || usize::from(piece.fixed) != slot + 1 {
                continue;
            }
            let along = |share: f64, off: (f64, f64)| {
                (
                    a.0 + (b.0 - a.0) * share + off.0,
                    a.1 + (b.1 - a.1) * share + off.1,
                )
            };
            fixed.a = along(piece.cover_from, fixed.off[0]);
            fixed.b = along(piece.cover_to, fixed.off[1]);
        }
    }

    /// Notes where each fixed bone's far end lies as the substep begins.
    pub(super) fn begin_fixed_bones(&mut self) {
        for fixed in &mut self.fixed_bones {
            fixed.b_began = fixed.b;
        }
    }

    /// Puts each fixed bone where the bone it is fixed on carries it now, and
    /// where that carried it as the substep began.
    pub(super) fn place_fixed_bones(&mut self) {
        self.slide_girdles();
        for slot in 0..self.fixed_bones.len() {
            self.place_fixed_bone(slot);
        }
    }

    fn place_fixed_bone(&mut self, slot: usize) {
        let fixed = self.fixed_bones[slot];
        let on = self.bones[fixed.on];
        let bone = &mut self.bones[fixed.bone];
        if usize::from(bone.fixed) != slot + 1 {
            return;
        }
        bone.a = carried(on.a, on.b, fixed.a);
        bone.b = carried(on.a, on.b, fixed.b);
        bone.previous_a = carried(on.previous_a, on.previous_b, fixed.a);
        bone.previous_b = carried(on.previous_a, on.previous_b, fixed.b_began);
        self.fixed_bones[slot].at = [bone.a, bone.b];
    }

    /// Draws each whole collarbone's ends in along it until they lie in their skin,
    /// as a substep ends. A real one floats between breastbone and shoulder, and its
    /// ends go in with the flesh pressed on them: the rear one's at the notch of the
    /// throat under a tucked chin, the lead one's under a shoulder pressed in. Left
    /// where the chest carries them, one stood 3 px out of whole skin on one step of
    /// 100 random fights and one of 126 bouts (2026-12-27). Held up over them, the
    /// skin of the throat tore. This moves no flesh, and pushes nothing.
    pub(super) fn keep_collarbones_in(&mut self) {
        for slot in 0..self.fixed_bones.len() {
            let index = self.fixed_bones[slot].bone;
            let bone = self.bones[index];
            if bone.part != BonePart::Collarbone
                || usize::from(bone.fixed) != slot + 1
                || bone.fractured
            {
                continue;
            }
            let steps = distance(bone.a, bone.b).ceil().clamp(1.0, 60.0) as usize;
            // The first place in the skin going from one end to the other: none where
            // all of it lies out, as beside a cut-open chest.
            let first_in = |from: Vec2, to: Vec2| {
                (0..=steps)
                    .map(|step| step as f64 / steps as f64)
                    .find(|&along| self.in_its_skin(&bone, lerp(from, to, along)))
            };
            let (Some(near), Some(far)) = (first_in(bone.a, bone.b), first_in(bone.b, bone.a))
            else {
                continue;
            };
            if near == 0.0 && far == 0.0 {
                continue;
            }
            let ends = |a: Vec2, b: Vec2| (lerp(a, b, near), lerp(b, a, far));
            let bone = &mut self.bones[index];
            (bone.a, bone.b) = ends(bone.a, bone.b);
            (bone.previous_a, bone.previous_b) = ends(bone.previous_a, bone.previous_b);
            self.fixed_bones[slot].at = [bone.a, bone.b];
        }
    }

    /// Gives what moved each fixed bone by itself since it was last put in its
    /// place, a fist landing on it or the floor stopping it, to the bone it is
    /// fixed on with all its flesh, as one piece (`sides.rs`): the momentum
    /// that moved the light bone so. Then puts it back in its place.
    pub(super) fn carry_fixed_bones(&mut self, h: f64) {
        if self.fixed_bones.is_empty() {
            return;
        }
        let mut pushed = false;
        for slot in 0..self.fixed_bones.len() {
            let fixed = self.fixed_bones[slot];
            let bone = self.bones[fixed.bone];
            if usize::from(bone.fixed) != slot + 1 || (bone.a, bone.b) == (fixed.at[0], fixed.at[1])
            {
                continue;
            }
            let Some(piece) = self.bone_pieces.get(fixed.on).cloned().flatten() else {
                continue;
            };
            for (now, put, was) in [
                (bone.a, fixed.at[0], bone.previous_a),
                (bone.b, fixed.at[1], bone.previous_b),
            ] {
                let push = scale(subtract(now, put), bone.mass * 0.5 / h);
                self.push_piece(&piece, subtract(was, piece.centre), push, h);
            }
            pushed = true;
        }
        if pushed {
            self.move_flesh_with_sides();
        }
        // The toes bend as the floor bends them where their foot is now.
        self.bend_toes(h);
        self.place_fixed_bones();
    }

    /// Weighs the bones of `cage`: the ribs by their length, both sides' as
    /// one, and the breastbone.
    pub(super) fn weigh_rib_cage(&mut self, cage: &RibCage) {
        let long: f64 = cage
            .ribs
            .iter()
            .map(|&rib| self.bones[rib].rest_length)
            .sum();
        for &rib in &cage.ribs {
            let bone = &mut self.bones[rib];
            bone.mass = RIBS_KG * bone.rest_length / long.max(EPSILON) / soft::KG_PER_MASS;
        }
        self.bones[cage.breastbone].mass = BREASTBONE_KG / soft::KG_PER_MASS;
    }

    /// Each whole rib of a fighter's cage as a drawing shows it, from behind
    /// the spine round to its end: a line through three points, the middle one
    /// pulling it into its curve. `None` for any other bone.
    pub fn rib_curve(&self, bone: usize) -> Option<[Vec2; 3]> {
        let segment = self.bones.get(bone)?;
        if segment.part != BonePart::Rib || segment.fractured || self.fixed_bone(bone).is_none() {
            return None;
        }
        let behind = RIB_ANGLE_BEHIND * self.body_height;
        let along = subtract(segment.b, segment.a);
        let length = hypot(along.x, along.y).max(EPSILON);
        let way = scale(along, 1.0 / length);
        let back = subtract(segment.a, scale(way, behind));
        // Its middle stands a little over the line between its ends.
        let on = self.bones[self.carrier(bone)];
        let up = normalized(subtract(on.b, on.a), Vec2 { x: 0.0, y: -1.0 });
        let middle = add(lerp(segment.a, segment.b, 0.45), scale(up, behind * 0.55));
        Some([back, middle, segment.b])
    }

    /// Where the cartilages of the fighters' rib cages run now, each with its
    /// body, from its rib's end to where it meets the breastbone or the
    /// cartilage above, for the see-through view: those whose bones are whole.
    pub fn cartilages(&self) -> Vec<(u8, [Vec2; 2])> {
        let mut found = Vec::new();
        for (body, state) in self.bodies.iter().enumerate() {
            let Some(cage) = state.fighter.as_ref().and_then(|rig| rig.rib_cage) else {
                continue;
            };
            let whole =
                |bone: usize| self.fixed_bone(bone).is_some() && !self.bones[bone].fractured;
            if !whole(cage.breastbone) {
                continue;
            }
            let breastbone = self.bones[cage.breastbone];
            let mut above: Option<[Vec2; 2]> = None;
            for (rib, &bone) in cage.ribs.iter().enumerate().take(RIBS - 2) {
                let from = self.bones[bone].b;
                let to = match CARTILAGES_MEET.get(rib) {
                    Some(&down) => lerp(breastbone.a, breastbone.b, down),
                    None => match above {
                        Some([end, met]) => lerp(end, met, CARTILAGE_MEETS_ABOVE),
                        None => continue,
                    },
                };
                above = Some([from, to]);
                if whole(bone) {
                    found.push((body as u8, [from, to]));
                }
            }
        }
        found
    }
}

/// The piece a fixed bone moves with, as its own in the list of pieces: that
/// of the bone it is fixed on.
pub(super) fn share_pieces(
    pieces: &mut [Option<BonePiece>],
    fixed: &[FixedBone],
    bones: &[BoneSegment],
) {
    for (slot, fixed) in fixed.iter().enumerate() {
        if usize::from(bones[fixed.bone].fixed) == slot + 1 {
            pieces[fixed.bone] = pieces[fixed.on].clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Hinge;
    use crate::scenarios::SCENARIO_WIDTH;
    use crate::simulation::ai_fighters::tests::hammered::hammered;
    use crate::simulation::mover::Driven;
    use crate::simulation::on_all_cores::all_in_order;

    /// Two of the game's fighters `spacing` body heights apart, with a whole
    /// rib cage or, without `caged`, the four ribs before it.
    fn fighters(caged: bool, spacing: f64) -> World {
        let mut settings = super::super::ai_fighters::built_in_body();
        settings.push(("fighter_rib_cage".to_string(), caged.to_string()));
        create_side_fighters_with(Materials::default(), spacing, &settings)
    }

    fn cage_of(world: &World, body: usize) -> RibCage {
        let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
        rig.rib_cage.expect("a whole rib cage")
    }

    /// Has both fighters' muscles bring their heads down onto their chests and
    /// throw them back up again, `times` times, a quarter of a second each
    /// way, their other joints held as they stand; `watch` sees every step.
    fn nod(world: &mut World, times: usize, mut watch: impl FnMut(&World)) {
        let dt = world.materials.fixed_dt;
        let steps = (0.25 / dt) as usize;
        for body in 0..2 {
            world.bodies[body].ai = None;
        }
        for half in 0..times * 2 {
            for _ in 0..steps {
                for body in 0..2 {
                    let stance = world.bodies[body].fighter.as_ref().unwrap().stance;
                    let mut turns = [0.0; 16];
                    for (place, hinge) in Hinge::ALL.iter().enumerate() {
                        // Forward is the negative way (`fighter::hinge_range`).
                        turns[place] = match hinge {
                            Hinge::Neck | Hinge::Head if half % 2 == 0 => -0.60,
                            Hinge::Neck | Hinge::Head => 0.35,
                            _ => 0.0,
                        };
                    }
                    if let Some(mover) = world.bodies[body].mover.as_mut() {
                        mover.driven = Some(Driven {
                            pose: stance.pose(),
                            turns,
                            toes: [0.0; 2],
                            trunk: None,
                        });
                    }
                }
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                watch(world);
            }
        }
    }

    /// A collarbone whose ends the chest carries out through the skin gives way: both
    /// lie in their skin once the step is done.
    #[test]
    fn a_collarbone_stays_in_its_skin() {
        let mut world = create_lone_boxer(Materials::default());
        let collarbones: Vec<usize> = (0..world.bones.len())
            .filter(|&bone| world.bones[bone].part == BonePart::Collarbone)
            .collect();
        assert_eq!(collarbones.len(), 2);
        let input = InputState::default();
        for bone in collarbones {
            world.step(1.0 / 60.0, &input, crate::scenarios::SCENARIO_WIDTH);
            let there = world.bones[bone];
            for end in [there.a, there.b] {
                assert!(world.in_its_skin(&there, end), "out of the skin at rest");
            }
            let out = Vec2 { x: 40.0, y: -10.0 };
            let long = &mut world.bones[bone];
            if long.a.x > long.b.x {
                long.a = add(long.a, out);
            } else {
                long.b = add(long.b, out);
            }
            let there = world.bones[bone];
            assert!(![there.a, there.b]
                .iter()
                .all(|&end| world.in_its_skin(&there, end)));
            world.keep_collarbones_in();
            let there = world.bones[bone];
            for end in [there.a, there.b] {
                assert!(world.in_its_skin(&there, end), "left out of its skin");
            }
        }
    }

    /// A rib cage as built is a real one's: closed in front, as deep as a
    /// man's and sloping as his ribs do (Robinson et al. 2024: 195 mm deep,
    /// give or take 18, the first and the seventh rib 59 and 61 degrees from
    /// the line of the back, give or take 8, the breastbone 26, give or take
    /// 6), and inside the skin.
    #[test]
    fn a_rib_cage_is_as_deep_and_sloped_as_a_mans() {
        let upright = Joints::of(&crate::profile::upright());
        let (ribs, breastbone) = places(&upright);
        let mm = 1750.0;
        // How far the line from `from` to `to` leans from the back's, which
        // stands upright here.
        let from_upright = |[from, to]: [Place; 2]| {
            libm::atan2((to.0 - from.0).abs(), (to.1 - from.1).abs()).to_degrees()
        };
        for (rib, wanted) in [(0, 59.0), (6, 61.0)] {
            let leans = from_upright(ribs[rib]);
            assert!(
                (leans - wanted).abs() < 8.0,
                "rib {} stands {leans:.0} degrees from the back's line",
                rib + 1
            );
        }
        let leans = from_upright(breastbone);
        assert!(
            (leans - 26.0).abs() < 6.0,
            "the breastbone leans {leans:.0}"
        );
        let behind = ribs.iter().map(|[root, _]| root.0).fold(1.0, f64::min) - RIB_ANGLE_BEHIND;
        let front = breastbone[1].0 + BREASTBONE_RADIUS / 561.6;
        let deep = (front - behind) * mm;
        assert!(
            (deep - 195.0).abs() < 2.0 * 18.0,
            "the cage is {deep:.0} mm deep"
        );
        for place in ribs.iter().flatten().chain(&breastbone) {
            let under =
                -crate::profile::part_distance(crate::profile::Part::Trunk, &upright, *place);
            assert!(
                under * mm > 20.0,
                "bone at {place:?} lies {:.0} mm deep",
                under * mm
            );
        }
    }

    /// The ribs and the breastbone of both fighters, the second built as the
    /// first's mirror image, move as part of their own vertebrae: they stay
    /// where they were built on them, however the fighters move. So do the
    /// toes of their feet, where they are bent to (`feet.rs`). The only other bones
    /// fixed on another are the shoulders', which slide (`shoulders.rs`).
    #[test]
    fn ribs_stay_on_their_vertebrae() {
        let mut world = fighters(true, 0.60);
        let toes = |world: &World, fixed: &FixedBone| {
            world.bones[fixed.on].part == BonePart::Foot && world.vertebra_name(fixed.on).is_none()
        };
        let feet = (world.fixed_bones.iter())
            .filter(|fixed| toes(&world, fixed))
            .count();
        assert_eq!(feet, 4, "two toes for each fighter");
        let shoulders = |world: &World, fixed: &FixedBone| {
            matches!(
                world.bones[fixed.bone].part,
                BonePart::ShoulderBlade | BonePart::Collarbone
            )
        };
        let sliding = (world.fixed_bones.iter())
            .filter(|fixed| shoulders(&world, fixed))
            .count();
        assert_eq!(
            sliding, 8,
            "two blades and two collarbones for each fighter"
        );
        assert_eq!(world.fixed_bones.len() - feet - sliding, 2 * (RIBS + 1));
        let mut farthest = 0.0_f64;
        nod(&mut world, 1, |world| {
            for (slot, fixed) in world.fixed_bones.iter().enumerate() {
                if shoulders(world, fixed) {
                    continue;
                }
                let (bone, on) = (world.bones[fixed.bone], world.bones[fixed.on]);
                assert_eq!(bone.fixed as usize, slot + 1);
                assert_eq!(bone.body, on.body);
                assert!(world.vertebra_name(fixed.on).is_some() || toes(world, fixed));
                for (end, place) in [(bone.a, fixed.a), (bone.b, fixed.b)] {
                    farthest = farthest.max(distance(end, carried(on.a, on.b, place)));
                }
            }
        });
        assert!(farthest < 1.0e-9, "a rib strayed {farthest} px");
        for body in 0..2 {
            let cage = cage_of(&world, body);
            assert!(cage
                .ribs
                .iter()
                .chain([&cage.breastbone])
                .all(|&bone| usize::from(world.bones[bone].body) == body));
        }
        assert_eq!(world.cartilages().len(), 2 * (RIBS - 2));
    }

    /// A fighter's head brought down onto its chest leaves the chest's flesh
    /// where it is, and tears none of it.
    #[test]
    fn a_chin_on_the_chest_throws_no_muscle() {
        // Out of each other's reach.
        let mut world = fighters(true, 1.2);
        let mm = world.mm_per_px();
        let mut farthest = 0.0_f64;
        nod(&mut world, 3, |world| {
            for tie in &world.bone_attachments {
                let part = world.bones[tie.bone].part;
                if matches!(part, BonePart::Rib | BonePart::Breastbone | BonePart::Spine)
                    && !tie.broken
                {
                    farthest = farthest.max(world.bone_tie_slip(tie) * mm);
                }
            }
        });
        let torn = world.stats.broken_muscle + world.stats.broken_skin;
        println!("muscle {farthest:.0} mm off its bone at the most, {torn} fibres torn");
        assert_eq!(torn, 0, "bringing the chin down tore the chest");
        assert!(
            farthest < 25.0,
            "it pulled muscle {farthest:.0} mm off its bone"
        );
    }

    /// The sandbox's boxer, his punch keys hammered, tucks his chin again and
    /// again, and hurts himself in none of these bursts of five seconds. With the
    /// four loose ribs before the whole cage it was 30 of 48: the top one read as
    /// outside the skin folded over in the crease under the chin, and the rule
    /// that keeps bones inside the skin threw the muscle there centimetres a
    /// step (`skin_hold.rs`). (A nod alone showed that too, until the skull began
    /// to stop on the skin of the throat, `meet_the_throat`, and kept it from
    /// folding over.)
    #[test]
    fn a_whole_rib_cage_bears_its_owners_punches() {
        let gave = all_in_order(12, |seed| {
            let boxer = create_lone_boxer(Materials::default());
            hammered(boxer, seed as u64 + 1).gave.len()
        });
        assert_eq!(gave, [0; 12], "what gave way in each burst");
    }

    /// A limp fighter lies on its rib cage, whether it falls on its front or on
    /// its back: the floor holds the cage up with the flesh over it between,
    /// and no rib and no breastbone comes out through the skin. Most that are
    /// shoved back sit down and stay sitting, so several are, each after
    /// standing a little longer, and every fall is checked. (One shove back
    /// stood here before, which laid a fighter on its back or not by chance
    /// after any change to its body.)
    #[test]
    fn a_fallen_fighter_lies_on_its_ribs() {
        // For how many steps it stands, and how it is shoved as it goes limp,
        // forward below 0.
        let falls = [
            (0, -60.0),
            (72, 30.0),
            (75, 30.0),
            (78, 30.0),
            (81, 30.0),
            (84, 30.0),
        ];
        let lowest = all_in_order(falls.len(), |at| {
            let (stands, shove) = falls[at];
            let mut world = fighters(true, 1.3);
            let dt = world.materials.fixed_dt;
            let mm = world.mm_per_px();
            for _ in 0..stands {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            }
            world.drop_fighter(0, 10.0, shove);
            let mut lowest = f64::INFINITY;
            for step in 0..200 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                for fixed in &world.fixed_bones {
                    let bone = world.bones[fixed.bone];
                    if bone.body == 0 {
                        lowest = lowest.min((world.floor_y() - bone.a.y.max(bone.b.y)) * mm);
                    }
                }
                for bare in crate::inspect::bare_bones(&world) {
                    let part = world.bones[bare.bone].part;
                    assert!(
                        !matches!(part, BonePart::Rib | BonePart::Breastbone),
                        "limp after {stands} steps, shoved {shove}: a {} came {:.0} mm out of the skin on step {step}",
                        part.name(),
                        bare.out * mm
                    );
                }
            }
            assert!(world.fighter_fallen(0), "it did not fall");
            lowest
        });
        for ((stands, shove), lowest) in falls.iter().zip(&lowest) {
            println!("limp after {stands} steps, shoved {shove}: the lowest rib came {lowest:.0} mm from the floor");
            assert!(*lowest > 5.0, "a rib sank {:.0} mm into the floor", -lowest);
        }
        let lay = |back: bool| {
            (falls.iter().zip(&lowest))
                .any(|((_, shove), lowest)| (*shove > 0.0) == back && *lowest < 150.0)
        };
        assert!(lay(false), "it did not fall on its front");
        assert!(lay(true), "none of them fell on its back");
    }

    /// A rib that breaks stays where the muscles between the ribs hold it, cracked
    /// inward, both its pieces moving with the vertebrae it grows from however the
    /// fighter moves; the rest of the cage stays whole.
    #[test]
    fn a_broken_rib_stays_in_its_cage_cracked_inward() {
        let mut world = fighters(true, 1.2);
        let rib = cage_of(&world, 0).ribs[4];
        let inward = Vec2 { x: -1.0, y: 0.0 };
        let (whole, second) = (world.bones[rib], world.bones.len());
        world.fracture_bone(rib, 0.5, inward, whole.fracture_impulse * 1.2);
        assert!(world.bones.len() > second, "the rib did not break");
        let dent = dot(
            subtract(world.bones[rib].b, midpoint(whole.a, whole.b)),
            inward,
        );
        assert!((0.2..5.0).contains(&dent), "it cracked {dent:.1} px inward");
        let mm = world.mm_per_px();
        let mut farthest = 0.0f64;
        nod(&mut world, 1, |world| {
            let [near, beyond] = [rib, second].map(|bone| {
                assert!(world.fixed_bone(bone).is_some(), "bone {bone} came free");
                world.bones[bone]
            });
            farthest = farthest.max(distance(near.b, beyond.a) * mm);
        });
        assert!(farthest < 1.0, "its halves came {farthest:.1} mm apart");
        assert_eq!(world.cartilages().len(), 2 * (RIBS - 2) - 1);
    }

    /// A collarbone that breaks leaves the arm hanging, as people hold it, and stays in
    /// one piece.
    #[test]
    fn a_broken_collarbone_leaves_the_arm_hanging() {
        let mut world = fighters(true, 1.2);
        let girdle = world.bodies[0].fighter.as_ref().and_then(|rig| rig.girdle);
        let collarbone = girdle.expect("its shoulders").collarbones[0];
        let (whole, bones) = (world.bones[collarbone], world.bones.len());
        assert!(world.can_fracture_bone(whole));
        world.fracture_bone(
            collarbone,
            0.5,
            Vec2 { x: 0.0, y: 1.0 },
            whole.fracture_impulse * 1.2,
        );
        assert_eq!(world.bones.len(), bones);
        assert_eq!(
            world.bodies[0].fractures[BonePart::Collarbone.index()],
            1,
            "it did not break"
        );
        assert!(world.limp(0, whole.limb) && !world.can_fracture_bone(world.bones[collarbone]));
    }
}
