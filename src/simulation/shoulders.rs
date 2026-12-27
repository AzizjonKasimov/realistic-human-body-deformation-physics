//! A fighter's shoulders (`Materials::fighter_shoulders`): what joins each arm to
//! the chest.
//!
//! Until then an arm hung on a place on the chest that slid forward and back as it
//! was told, pushed by as much as 4,000 N that nothing in the body gave and that
//! never tired. No bone held it there and no flesh joined it: as a punch landed the
//! arm's end lay 4 cm in front of the chest's skin on average, and up to 8
//! (`print_shoulders`).
//!
//! Now each arm hangs on a shoulder blade, a piece of the body of its own that
//! slides on the ribs (`one_skeleton.rs`), as models of the human shoulder have it
//! (Seth et al. 2016, doi:10.1371/journal.pone.0141028: a blade that slides and
//! turns on an ellipsoid round the chest, tied to the breastbone by the
//! collarbone). Seen from the side a shoulder goes forward and back, both by its
//! blade's sliding on the ribs and by the trunk's turning, one shoulder forward as
//! the other goes back.
//!
//! - Muscles push it (`shoulder_muscles.rs`): those that turn the trunk, and on that
//!   the blade's own, no harder than a trained man's, less the faster they go, and
//!   the blade's tire as the arm's do (`fatigue.rs`).
//! - The collarbone, which keeps the blade off the breastbone, bounds how far it
//!   goes ([`FARTHEST`]).
//! - Flesh runs on from the chest to the arm (`crate::shoulder`), in a sheet of its
//!   own that moves with the blade. Seen from the side its shape changes as the
//!   trunk turns, and no fiber in it is strained by that: each rests as long as
//!   the shape has it wherever the blade has slid ([`World::shape_shoulders`]). So
//!   it is struck, bruised and torn as any other flesh, and pulls on nothing as
//!   the shoulder slides.
//!
//! A fighter on joints solved one by one has the blades fixed on his chest, sliding
//! with the places his arms hang on.

use super::fatigue::{MuscleGroup, SHOULDER};
use super::fighter::Rig;
use super::firm_muscles::Moved;
#[cfg(test)]
pub(super) use super::shoulder_muscles::SHOULDER_MUSCLES;
use super::shoulder_muscles::{Asked, Chain, Pushed, BLADE_FASTEST, BLADE_STRENGTH, TRUNK_REACHES};
use super::stance::bone_frame;
use super::*;
use crate::profile::{Joints, Part, Place, Side};
use crate::shoulder::{self, SLID};

/// What a shoulder blade and a collarbone weigh, in kilograms.
pub(super) const BLADE_KG: f64 = 0.70;
pub(super) const COLLARBONE_KG: f64 = 0.16;
/// What a shoulder weighs with its flesh, as a share of the body: what moves with
/// the blade, 1.7 kg, out of the trunk's share.
pub(super) const SHARE: f64 = 0.024;

/// How far back and forward a shoulder goes at most from where it sits with the
/// trunk square, in body heights: the trunk turned 60 degrees, and the blade as far
/// round the ribs as its collarbone lets it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const FARTHEST: [f64; 2] = [-17.0 / 175.0, 19.5 / 175.0];
/// How far the trunk's turn brings the lead shoulder forward, and the rear one back,
/// and how far each blade goes on the ribs, back and forward at most from where they
/// were built with the shoulders `lay` forward of the chest's middle, in body heights.
pub(crate) fn reaches_from(lay: [f64; 2]) -> [[f64; 2]; 3] {
    let turned = 0.5 * (lay[0] - lay[1]);
    let slid = 0.5 * (lay[0] + lay[1]);
    let blade = [-shoulder::BLADE_BACK - slid, shoulder::BLADE_FORWARD - slid];
    [
        [-TRUNK_REACHES - turned, TRUNK_REACHES - turned],
        blade,
        blade,
    ]
}

/// The blade's bone, from the point of the shoulder down past the arm's socket, up
/// from the arm's joint and down from it, in body heights: the part of it that lies
/// in the arm's own flesh wherever the shoulder is.
const BLADE_BONE: [f64; 2] = [2.6 / 175.0, -3.4 / 175.0];
/// Their radii, in pixels.
const BLADE_RADIUS: f64 = 4.2;
const COLLARBONE_RADIUS: f64 = 2.6;

/// The parts of a fighter's flesh that run on into one another at a shoulder, each a
/// body and a sheet of it (`Point::sheet`), and how far round the arm's joint its top
/// goes that does, in pixels.
#[derive(Clone, Copy, Debug)]
pub struct ShoulderSeam {
    pub chest: (u8, u8),
    pub shoulder: (u8, u8),
    pub arm: (u8, u8),
    pub joint: Vec2,
    pub arm_top: f64,
}

/// A shoulder's bones as the side view shows them, in the world
/// (`crate::shoulder::bones`): round the blade's edge, the ridge across it, and the
/// collarbone from the breastbone out by its two bends.
#[derive(Clone, Debug)]
pub struct ShoulderBones {
    pub blade: Vec<Vec2>,
    pub ridge: [Vec2; 2],
    pub collarbone: Vec<Vec2>,
}

/// How far something moves forward and up along the chest, in pixels, with the
/// shoulder at each of [`SLID`], from where it lies with it as built.
type Along = [(f32, f32); SLID.len()];

/// The way up a chest whose bone runs `along` up it, square to its way `forward`.
fn up_from(forward: Vec2, along: Vec2) -> Vec2 {
    let side = soft::perpendicular(forward);
    if dot(side, along) < 0.0 {
        scale(side, -1.0)
    } else {
        side
    }
}

/// What two or three points of flesh rest apart, however the shoulder has slid.
#[derive(Clone, Debug)]
struct Rests<const N: usize> {
    /// Which fiber, tie or triangle.
    index: usize,
    /// Where its corners past the first lie from it as built, forward and up along
    /// the chest, in pixels, and how much farther forward each lies at each of
    /// [`SLID`].
    from: [(f32, f32); N],
    along: [Along; N],
    /// How long, or how large, that was when its rest was last set.
    was: f32,
}

/// A fighter's two shoulders, the lead side's first, and the trunk that turns under
/// them.
#[derive(Clone, Debug)]
pub(super) struct Shoulders {
    pub(super) body: usize,
    pub(super) sides: [Shoulder; 2],
    chain: Chain,
    /// How far the trunk's turn is told to bring the lead shoulder forward, and the
    /// rear one back, and how far each blade is to go forward on the ribs, from where
    /// they were built, in metres; and how far back and forward each of those goes at
    /// most.
    told: [f64; 3],
    reaches: [[f64; 2]; 3],
    /// What the last substep came to.
    pushed: Pushed,
}

/// One shoulder of a fighter.
#[derive(Clone, Debug)]
pub(super) struct Shoulder {
    chest: usize,
    pub(super) blade: usize,
    collarbone: usize,
    /// The arm's joint on it, whose seat on the chest is where the shoulder is.
    pub(super) joint: usize,
    /// Where that seat was built, and which way it moves for each pixel forward
    /// (`Rig::shoulder_seats`, `Rig::shoulder_slide`).
    built: Vec2,
    slide: Vec2,
    /// How far forward the shoulder lay as built, and how many pixels a body height
    /// is.
    lay: f64,
    height: f64,
    /// Where the blade's two ends and the collarbone's lay in the chest's frame as
    /// built (`stance::bone_frame`), and the collarbone's as the side view has them
    /// (`shoulder::collarbone_ends`).
    blade_lay: [(f64, f64); 2],
    collarbone_lay: [(f64, f64); 2],
    collarbone_seen: [Place; 2],
    /// Each point of its flesh, and how much farther forward than the blade it goes.
    flesh: Vec<(usize, Along)>,
    fibers: Vec<Rests<1>>,
    fat: Vec<Rests<1>>,
    triangles: Vec<Rests<2>>,
    /// Where the shoulder lay, among [`SLID`]'s places, when those rests were last set.
    rests_at: (usize, f64),
    /// The blade's muscles that push it forward and that pull it back.
    muscles: [MuscleGroup; 2],
}

/// `of` with the shoulder slid as `shoulder::between` tells.
fn along_at(of: &Along, (at, on): (usize, f64)) -> (f64, f64) {
    let (a, b) = (of[at], of[at + 1]);
    let part_way = |a: f32, b: f32| f64::from(a) + (f64::from(b) - f64::from(a)) * on;
    (part_way(a.0, b.0), part_way(a.1, b.1))
}

/// What lies `from` something as built, and `along` farther from it, with the
/// shoulder there.
fn off_at(from: (f32, f32), along: &Along, slid: (usize, f64)) -> (f64, f64) {
    let moved = along_at(along, slid);
    (f64::from(from.0) + moved.0, f64::from(from.1) + moved.1)
}

impl Rests<1> {
    fn long(&self, slid: (usize, f64)) -> f64 {
        let (x, y) = off_at(self.from[0], &self.along[0], slid);
        hypot(x, y)
    }
}

impl Rests<2> {
    fn large(&self, slid: (usize, f64)) -> f64 {
        let [p, q] = [0, 1].map(|corner| off_at(self.from[corner], &self.along[corner], slid));
        0.5 * (p.0 * q.1 - p.1 * q.0)
    }
}

/// Adds to `rests` the rest of `copy`, which is that of `from`, if it is there.
fn copy_rests<const N: usize>(rests: &mut Vec<Rests<N>>, from: usize, copy: usize) {
    let found = rests.iter().find(|rests| rests.index == from).cloned();
    rests.extend(found.map(|of| Rests { index: copy, ..of }));
}

impl Shoulders {
    /// Follows a body into a world it joins (`World::add_body`).
    pub(super) fn move_indices(&mut self, body: usize, points: usize, bones: usize, joints: usize) {
        self.body += body;
        for shoulder in &mut self.sides {
            shoulder.move_indices(points, bones, joints);
        }
    }

    /// The same of its flesh's fibers, ties and triangles.
    pub(super) fn move_tissue(&mut self, springs: usize, ties: usize, areas: usize) {
        for shoulder in &mut self.sides {
            shoulder.move_tissue(springs, ties, areas);
        }
    }

    /// The mirror image.
    pub(super) fn mirror(&mut self) {
        self.sides.iter_mut().for_each(Shoulder::mirror);
    }

    /// How far the trunk's turn has brought the lead shoulder forward, and the rear one
    /// back, from where they were built, in body heights: with nothing that turns it by
    /// itself, half of how far apart the two have slid.
    fn turned(&self, joints: &[BoneJoint], metres: f64, by_itself: bool) -> f64 {
        let height = self.sides[0].height;
        if by_itself {
            return self.chain.turned / (height * metres);
        }
        let [lead, rear] = [0, 1].map(|side| self.sides[side].slid(joints).0);
        0.5 * (lead - rear) / height
    }

    /// How far forward each shoulder lies for the trunk being turned, from where it does
    /// with that square, in body heights.
    fn brought(&self, joints: &[BoneJoint], metres: f64, by_itself: bool) -> [f64; 2] {
        let lay = 0.5 * (self.sides[0].lay - self.sides[1].lay);
        let turned = lay + self.turned(joints, metres, by_itself);
        [turned, -turned]
    }
}

impl Shoulder {
    fn move_indices(&mut self, points: usize, bones: usize, joints: usize) {
        for bone in [&mut self.chest, &mut self.blade, &mut self.collarbone] {
            *bone += bones;
        }
        self.joint += joints;
        for (point, _) in &mut self.flesh {
            *point += points;
        }
    }

    fn move_tissue(&mut self, springs: usize, ties: usize, areas: usize) {
        for fiber in &mut self.fibers {
            fiber.index += springs;
        }
        for tie in &mut self.fat {
            tie.index += ties;
        }
        for triangle in &mut self.triangles {
            triangle.index += areas;
        }
    }

    /// What lies across the chest lies the other way across it.
    fn mirror(&mut self) {
        self.built.y = -self.built.y;
        self.slide.y = -self.slide.y;
        for place in (self.blade_lay.iter_mut()).chain(&mut self.collarbone_lay) {
            place.1 = -place.1;
        }
    }

    /// The way up the chest in the chest's frame, square to `slide`.
    fn up(&self) -> Vec2 {
        let side = Vec2 {
            x: self.slide.y,
            y: -self.slide.x,
        };
        if side.x < 0.0 {
            scale(side, -1.0)
        } else {
            side
        }
    }

    /// Where the shoulder lay as the substep `h` long under way began and where its
    /// speed takes it by its end, among [`SLID`]'s places: its seat has gone on
    /// already (`solve_motion`).
    fn goes(&self, joints: &[BoneJoint], h: f64) -> [(usize, f64); 2] {
        let (by, speed) = self.slid(joints);
        [by - speed * h, by].map(|by| shoulder::between(self.lay + by / self.height))
    }

    /// How far the shoulder has slid from where it was built, in pixels, and how
    /// fast, in pixels a second.
    fn slid(&self, joints: &[BoneJoint]) -> (f64, f64) {
        let joint = &joints[self.joint];
        (
            dot(subtract(joint.seat, self.built), self.slide),
            dot(joint.seat_speed, self.slide),
        )
    }
}

/// The ends of a shoulder's bones in the figure with its joints at `joints`: its
/// blade's, and its collarbone's from the breastbone out.
pub(super) fn bone_ends(joints: &Joints, side: Side) -> ([Place; 2], [Place; 2]) {
    let slid = Side::BOTH.map(|side| joints.shoulder_slid(side));
    let (own, other) = (slid[side.index()], slid[1 - side.index()]);
    let blade = BLADE_BONE.map(|up| joints.by_square_shoulder((own, up)));
    let collarbone = shoulder::bones(own, 0.5 * (own - other)).collarbone;
    let ends = [collarbone[0], collarbone[collarbone.len() - 1]];
    (blade, ends.map(|at| joints.by_square_shoulder(at)))
}

/// The bones of both shoulders, built by `add_bone` (its ends, its radius, its part,
/// its side, and the part of the body whose flesh it lies in), each fixed on the
/// chest's bone `chest` for now: the blades, then the collarbones.
pub(super) fn add_bones(
    world: &mut World,
    joints: &Joints,
    chest: usize,
    at: impl Fn(Place) -> Vec2,
    mut add_bone: impl FnMut(&mut World, (Vec2, Vec2), f64, BonePart, Side, Part) -> usize,
) -> ([usize; 2], [usize; 2]) {
    let blades = Side::BOTH.map(|side| {
        let ([top, low], _) = bone_ends(joints, side);
        let ends = (at(top), at(low));
        let flesh = Part::Shoulder(side);
        add_bone(
            world,
            ends,
            BLADE_RADIUS,
            BonePart::ShoulderBlade,
            side,
            flesh,
        )
    });
    let collarbones = Side::BOTH.map(|side| {
        let (_, [from, to]) = bone_ends(joints, side);
        // The near one's inner end lies over the chest and its outer one under the
        // shoulder, the far one's the other way round: each is drawn with the
        // farther of the two.
        let flesh = match side {
            Side::Lead => Part::Shoulder(side),
            Side::Rear => Part::Trunk,
        };
        let ends = (at(from), at(to));
        add_bone(
            world,
            ends,
            COLLARBONE_RADIUS,
            BonePart::Collarbone,
            side,
            flesh,
        )
    });
    for blade in blades {
        world.fix_bone(blade, chest, false, (-0.40, 0.40));
    }
    for collarbone in collarbones {
        world.fix_bone(collarbone, chest, true, (-0.40, 0.40));
    }
    (blades, collarbones)
}

/// Takes what a fighter's shoulders weigh out of the flesh of the chest between them,
/// where they lie: out of the whole sheet it is in, a head weighed 9% less, and a blow
/// knocked it about by as much more.
pub(super) fn take_from_the_chest(world: &mut World, rig: &Rig, joints: &Joints) {
    if rig.girdle.is_none() {
        return;
    }
    // Whole from the height of the shoulders' joints down to where their flesh ends, and
    // less over the 6 cm above and below that, in body heights.
    let (high, low, fades) = (0.0, -12.0 / 175.0, 6.0 / 175.0);
    let sheet = world.bones[rig.thoracic].sheet;
    let share = |point: &Point| {
        if point.sheet != sheet {
            return 0.0;
        }
        let own = (
            (point.home.x - rig.stand.x) / rig.height,
            (rig.stand.y - point.home.y) / rig.height,
        );
        let (_, up) = joints.from_square_shoulder(own);
        let past = (up - high).max(low - up).max(0.0) / fades;
        (1.0 - past).max(0.0)
    };
    let there: f64 = (world.points.iter())
        .map(|point| share(point) * point.mass)
        .sum();
    let theirs = 2.0 * SHARE * tissue::BODY_MASS_KG / soft::KG_PER_MASS;
    let taken = (theirs / there.max(EPSILON)).min(0.9);
    for point in &mut world.points {
        point.mass *= 1.0 - taken * share(point);
    }
}

impl World {
    /// Gives a fighter just built, facing right, with the figure's joints at
    /// `joints`, its shoulders: how the flesh of each lies wherever it slides.
    pub(super) fn give_shoulders(&mut self, rig: &Rig, joints: &Joints) {
        let Some(girdle) = rig.girdle else {
            return;
        };
        let flesh = shoulder::Flesh::new();
        let height = rig.height;
        let sides = Side::BOTH.map(|side| {
            let s = side.index();
            let lay = joints.shoulder_slid(side);
            let sheet = Part::BY_SHEET
                .iter()
                .position(|&part| part == Part::Shoulder(side))
                .unwrap_or_default() as u8;
            // Where each point lies, forward and up along the chest, and how far
            // forward it lies with the shoulder at each place it was laid out for.
            let mut lies: Vec<Option<(Place, Along)>> = vec![None; self.points.len()];
            let mut points = Vec::new();
            for (index, point) in self.points.iter().enumerate() {
                if point.sheet != sheet {
                    continue;
                }
                let own = (
                    (point.home.x - rig.stand.x) / height,
                    (rig.stand.y - point.home.y) / height,
                );
                let at = joints.from_square_shoulder(own);
                let shares = flesh.shares(lay, at);
                let along = flesh.at_each(shares).map(|(ahead, up)| {
                    (
                        ((ahead - at.0) * height) as f32,
                        ((up - at.1) * height) as f32,
                    )
                });
                lies[index] = Some(((at.0 * height, at.1 * height), along));
                // Past the blade, which goes as far as the shoulder does.
                let past = std::array::from_fn(|k| {
                    let (ahead, up) = along[k];
                    (ahead - ((SLID[k] - lay) * height) as f32, up)
                });
                points.push((index, past));
            }
            let between = |a: usize, b: usize| -> Option<((f32, f32), Along)> {
                let ((from, first), (to, second)) = (lies[a]?, lies[b]?);
                let off = ((to.0 - from.0) as f32, (to.1 - from.1) as f32);
                let farther =
                    std::array::from_fn(|k| (second[k].0 - first[k].0, second[k].1 - first[k].1));
                Some((off, farther))
            };
            let at_first = shoulder::between(lay);
            let pair = |index: usize, a: usize, b: usize| -> Option<Rests<1>> {
                let (off, along) = between(a, b)?;
                let mut rests = Rests {
                    index,
                    from: [off],
                    along: [along],
                    was: 0.0,
                };
                rests.was = rests.long(at_first) as f32;
                Some(rests)
            };
            let fibers = (self.springs.iter().enumerate())
                .filter_map(|(index, spring)| pair(index, spring.a, spring.b))
                .filter(|rests| rests.was > 0.1)
                .collect();
            let fat = (self.attachments.iter().enumerate())
                .filter_map(|(index, tie)| pair(index, tie.skin_point, tie.muscle_point))
                .collect();
            let triangles = (self.areas.iter().enumerate())
                .filter_map(|(index, area)| {
                    let (b, along_b) = between(area.a, area.b)?;
                    let (c, along_c) = between(area.a, area.c)?;
                    let mut rests = Rests {
                        index,
                        from: [b, c],
                        along: [along_b, along_c],
                        was: 0.0,
                    };
                    rests.was = rests.large(at_first) as f32;
                    (rests.was.abs() > 1e-3).then_some(rests)
                })
                .collect();
            let chest = self.bones[rig.thoracic];
            let in_chest = |at: Vec2| bone_frame(chest.home_a, chest.home_b, at);
            let (blade, collarbone) = (girdle.blades[s], girdle.collarbones[s]);
            let other = joints.shoulder_slid(Side::BOTH[1 - s]);
            Shoulder {
                chest: rig.thoracic,
                blade,
                collarbone,
                joint: rig.hinge(crate::profile::Hinge::Shoulder(side)),
                built: rig.shoulder_seats[s],
                slide: rig.shoulder_slide,
                lay,
                height,
                blade_lay: [self.bones[blade].home_a, self.bones[blade].home_b].map(in_chest),
                collarbone_lay: [self.bones[collarbone].home_a, self.bones[collarbone].home_b]
                    .map(in_chest),
                collarbone_seen: shoulder::collarbone_ends(lay, 0.5 * (lay - other)),
                flesh: points,
                fibers,
                fat,
                triangles,
                rests_at: at_first,
                muscles: [MuscleGroup::tiring(SHOULDER, BLADE_FASTEST); 2],
            }
        });
        let metres = height * self.mm_per_px() * 0.001;
        let lay = [sides[0].lay, sides[1].lay];
        self.shoulders.push(Shoulders {
            body: 0,
            sides,
            chain: Chain::default(),
            told: [0.0; 3],
            reaches: reaches_from(lay).map(|of| of.map(|far| far * metres)),
            pushed: Pushed::default(),
        });
    }

    /// What the muscles of body `body`'s shoulders are doing (`Chain::as_numbers`), all 0
    /// for one without them.
    #[cfg(test)]
    pub(super) fn shoulder_muscles_of(&self, body: usize) -> [f64; SHOULDER_MUSCLES] {
        self.shoulders_of(body)
            .map_or([0.0; SHOULDER_MUSCLES], |index| {
                self.shoulders[index].chain.as_numbers()
            })
    }

    /// Which of the world's shoulders are body `body`'s.
    pub(super) fn shoulders_of(&self, body: usize) -> Option<usize> {
        self.shoulders.iter().position(|of| of.body == body)
    }

    /// Whether the skeleton moves the shoulder blades by themselves, their muscles
    /// pushing them; else each goes with the place its arm hangs on.
    fn blades_move(&self) -> bool {
        self.one_skeleton.is_some()
    }

    /// Puts each shoulder's bones that move as part of the chest where the shoulder
    /// has slid to and the trunk has turned: its collarbone, and its blade where no
    /// skeleton moves that by itself.
    ///
    /// Turned, the chest takes the breastbone round with it, and so the collarbone's
    /// inner end back. Left where it was built that end came out through the throat of
    /// a fighter fallen on his head, one time in 120 (2026-12-27).
    pub(super) fn slide_girdles(&mut self) {
        let metres = self.mm_per_px() * 0.001;
        let by_themselves = self.blades_move();
        for (index, side) in self.both_of_each() {
            let of = &self.shoulders[index];
            let shoulder = &of.sides[side];
            let by = shoulder.slid(&self.bone_joints).0;
            let chest = &self.bones[shoulder.chest];
            let long = distance(chest.home_a, chest.home_b).max(EPSILON);
            let (slide, up) = (shoulder.slide, shoulder.up());
            let moved = |at: (f64, f64), (ahead, high): Place| {
                let off = scale(add(scale(slide, ahead), scale(up, high)), 1.0 / long);
                (at.0 + off.x, at.1 + off.y)
            };
            let (blade, collarbone) = (shoulder.blade, shoulder.collarbone);
            let [a, b] = shoulder.blade_lay.map(|at| moved(at, (by, 0.0)));
            let turned = of.brought(&self.bone_joints, metres, by_themselves)[side];
            let seen = shoulder::collarbone_ends(shoulder.lay + by / shoulder.height, turned);
            let [inner, outer] = [0, 1].map(|end| {
                let (now, built) = (seen[end], shoulder.collarbone_seen[end]);
                let off = (now.0 - built.0, now.1 - built.1);
                let px = (off.0 * shoulder.height, off.1 * shoulder.height);
                moved(shoulder.collarbone_lay[end], px)
            });
            self.move_fixed_ends(blade, a, b);
            self.move_fixed_ends(collarbone, inner, outer);
        }
    }

    /// Has the flesh of every shoulder go on to the shape it has where the shoulder
    /// is going over the substep `h` long that begins, and rest in it. Its bones
    /// have been moved to where their speed takes them.
    pub(super) fn shape_shoulders(&mut self, h: f64) {
        if self.shoulders.is_empty() {
            return;
        }
        if self.flesh_moved.len() != self.points.len() {
            self.flesh_moved.clear();
            self.flesh_moved.resize(self.points.len(), Moved::default());
        }
        let keeps = 1.0 / (1.0 + h * self.materials.linear_drag);
        let shoulders = std::mem::take(&mut self.shoulders);
        for shoulder in shoulders.iter().flat_map(|of| &of.sides) {
            let [began, ends] = shoulder.goes(&self.bone_joints, h);
            let chest = &self.bones[shoulder.chest];
            let along = normalized(
                subtract(chest.previous_b, chest.previous_a),
                Vec2 { x: 0.0, y: -1.0 },
            );
            let across = soft::perpendicular(along);
            let forward = add(
                scale(along, shoulder.slide.x),
                scale(across, shoulder.slide.y),
            );
            let up = up_from(forward, along);
            let there = |past: &Along, slid: (usize, f64)| {
                let (ahead, high) = along_at(past, slid);
                add(scale(forward, ahead), scale(up, high))
            };
            for (index, past) in &shoulder.flesh {
                let index = *index;
                let of = &self.point_holds[index].of_muscle;
                // Where it rests as the substep begins, and as it ends. Told where the
                // last substep had meant to take it in place of where that did, each
                // change of the shoulder's speed came back twice as large.
                let from = there(past, began);
                let speed = if self.has_come_loose(index) {
                    Vec2::default()
                } else {
                    scale(subtract(there(past, ends), from), 1.0 / h)
                };
                // It went on at the speed it had; only the change is new.
                let more = subtract(speed, scale(of.moved.speed(), keeps));
                let point = &mut self.points[index];
                point.position = add(point.position, scale(more, h));
                self.point_holds[index].of_muscle.moved = Moved::of(from, speed);
                // Its fibers' and triangles' rests have the shape in them already.
                self.flesh_moved[index] = Moved::of(Vec2::default(), speed);
            }
        }
        self.shoulders = shoulders;
        self.rest_shoulders(h);
    }

    /// Sets what each fiber, tie and triangle of the shoulders' flesh rests at to
    /// the shape the flesh had as the substep `h` long under way began: how fast that
    /// shape changes is told apart (`flesh_moved`). Set to the shape it is going to,
    /// each was told of the change twice, and the flesh burst within a tenth of a
    /// second of the first punch.
    fn rest_shoulders(&mut self, h: f64) {
        self.rest_shoulders_at(|shoulder, joints| shoulder.goes(joints, h)[0]);
    }

    /// Does `with` while the shoulders' flesh rests in the shape it was built in,
    /// wherever they have slid: what is told from the places it was built at has to
    /// find it so.
    pub(super) fn with_shoulders_as_built<T>(&mut self, with: impl FnOnce(&World) -> T) -> T {
        let now: Vec<(usize, f64)> = (self.shoulders.iter())
            .flat_map(|of| of.sides.iter().map(|shoulder| shoulder.rests_at))
            .collect();
        self.rest_shoulders_at(|shoulder, _| shoulder::between(shoulder.lay));
        let found = with(self);
        let mut now = now.into_iter();
        self.rest_shoulders_at(|shoulder, _| now.next().unwrap_or(shoulder.rests_at));
        found
    }

    /// Sets what the flesh of each shoulder rests at to its shape with the shoulder
    /// where `at` says. A piece cut off it keeps the shape it had: on the floor it
    /// would grow and shrink with each punch.
    fn rest_shoulders_at(&mut self, mut at: impl FnMut(&Shoulder, &[BoneJoint]) -> (usize, f64)) {
        let mut shoulders = std::mem::take(&mut self.shoulders);
        for shoulder in shoulders.iter_mut().flat_map(|of| &mut of.sides) {
            let slid = at(shoulder, &self.bone_joints);
            shoulder.rests_at = slid;
            for rests in &mut shoulder.fibers {
                let of = self.springs.get(rests.index).map(|spring| spring.a);
                if of.is_some_and(|point| self.has_come_off(point)) {
                    continue;
                }
                let long = rests.long(slid);
                let grown = long / f64::from(rests.was);
                rests.was = long as f32;
                if let (Some(spring), Some(wear)) = (
                    self.springs.get_mut(rests.index),
                    self.spring_wear.get_mut(rests.index),
                ) {
                    spring.rest *= grown;
                    wear.rest_reference *= grown;
                }
            }
            // Many a tie joins two points that lie on one spot, its rest the fat between
            // them: it grows by as much as they part, and not by as many times (which
            // tore a tie at the neck now and then as a punch began).
            for rests in &mut shoulder.fat {
                let of = (self.attachments.get(rests.index)).map(|tie| tie.skin_point);
                if of.is_some_and(|point| self.has_come_off(point)) {
                    continue;
                }
                let long = rests.long(slid);
                if let Some(tie) = self.attachments.get_mut(rests.index) {
                    tie.rest = (tie.rest + long - f64::from(rests.was)).max(0.0);
                }
                rests.was = long as f32;
            }
            for rests in &mut shoulder.triangles {
                let of = self.areas.get(rests.index).map(|area| area.a);
                if of.is_some_and(|point| self.has_come_off(point)) {
                    continue;
                }
                let large = rests.large(slid);
                if let Some(area) = self.areas.get_mut(rests.index) {
                    area.rest_area *= large / f64::from(rests.was);
                }
                rests.was = large as f32;
            }
        }
        self.shoulders = shoulders;
    }

    /// Point `copy`, split off point `from` by a cut or a tear, goes on with its
    /// shoulder as that does. Left where it was, it hung on the flesh beside it, which
    /// the shoulder carried off.
    pub(super) fn copy_shoulder_point(&mut self, from: usize, copy: usize) {
        for shoulder in self.shoulders.iter_mut().flat_map(|of| &mut of.sides) {
            let found = shoulder.flesh.iter().find(|(point, _)| *point == from);
            if let Some(&(_, along)) = found {
                shoulder.flesh.push((copy, along));
            }
        }
    }

    /// Fiber `copy`, made from fiber `from` by a cut or a tear, rests as that does
    /// wherever its shoulder slides.
    pub(super) fn copy_shoulder_fiber(&mut self, from: usize, copy: usize) {
        for shoulder in self.shoulders.iter_mut().flat_map(|of| &mut of.sides) {
            copy_rests(&mut shoulder.fibers, from, copy);
        }
    }

    /// The same of the area of a triangle a cut left in two.
    pub(super) fn copy_shoulder_area(&mut self, from: usize, copy: usize) {
        for shoulder in self.shoulders.iter_mut().flat_map(|of| &mut of.sides) {
            copy_rests(&mut shoulder.triangles, from, copy);
        }
    }

    /// Each of the world's fighters' shoulders, and each side of it.
    fn both_of_each(&self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.shoulders.len()).flat_map(|index| [(index, 0), (index, 1)])
    }

    /// How hard the muscles of shoulders `index` push each along the chest over the
    /// coming substep `h` long, in newtons, slid `slid` metres from where they were
    /// built and going `speed` metres a second.
    pub(super) fn push_shoulders(
        &mut self,
        index: usize,
        slid: [f64; 2],
        speed: [f64; 2],
        h: f64,
    ) -> [f64; 2] {
        let body = self.shoulders[index].body;
        let tone = self.muscle_strength(body) * self.rock_tone(body);
        let arms = [0, 1].map(|side| {
            let joint = &self.bone_joints[self.shoulders[index].sides[side].joint];
            if self.muscles_let_go(body, joint.drive.limb) {
                0.0
            } else {
                tone
            }
        });
        let of = &mut self.shoulders[index];
        if arms == [0.0; 2] {
            of.chain.let_go(slid);
        }
        let blade = |side: usize| {
            of.sides[side]
                .muscles
                .map(|way| way.capacity() * arms[side])
        };
        let asked = Asked {
            slid,
            speed,
            told: of.told,
            reaches: of.reaches,
            left: [[arms[0].max(arms[1]); 2], blade(0), blade(1)],
        };
        of.pushed = of.chain.push(&asked, h);
        of.pushed.push
    }

    /// Notes where the skeleton has shoulders `index` now: slid `slid` metres from where
    /// they were built, going `speed` metres a second.
    pub(super) fn shoulders_are_at(&mut self, index: usize, slid: [f64; 2], speed: [f64; 2]) {
        let px = 1000.0 / self.mm_per_px();
        for side in 0..2 {
            let shoulder = &self.shoulders[index].sides[side];
            let joint = &mut self.bone_joints[shoulder.joint];
            joint.seat = add(shoulder.built, scale(shoulder.slide, slid[side] * px));
            joint.seat_speed = scale(shoulder.slide, speed[side] * px);
        }
    }

    /// Whether the muscles of its shoulders move body `body`'s, which are then told
    /// where to go: `turned` the way the trunk's turn is to bring the lead one forward
    /// and the rear one back from where they were built, and `blades` how far each blade
    /// is to go on the ribs, in body heights. Else the caller slides them there.
    pub(super) fn aim_shoulders(&mut self, body: usize, turned: f64, blades: [f64; 2]) -> bool {
        if !self.blades_move() {
            return false;
        }
        let Some(index) = self.shoulders_of(body) else {
            return false;
        };
        let metres = self.shoulders[index].sides[0].height * self.mm_per_px() * 0.001;
        self.shoulders[index].told = [turned, blades[0], blades[1]].map(|far| far * metres);
        true
    }

    /// Lets a fallen fighter's shoulders lie where they are (`let_fallen_joints_be`).
    pub(super) fn let_shoulders_be(&mut self, body: usize) {
        let metres = self.mm_per_px() * 0.001;
        if let Some(index) = self.shoulders_of(body) {
            let of = &mut self.shoulders[index];
            let slid = [0, 1].map(|side| of.sides[side].slid(&self.bone_joints).0 * metres);
            of.told = of.chain.lies(slid);
        }
    }

    /// The shoulder blades' muscles tire by what they gave over the substep `h` long,
    /// and recover (`fatigue.rs`).
    pub(super) fn tire_shoulders(&mut self, h: f64) {
        let fast = self.materials.muscle_fatigue;
        if fast <= 0.0 {
            return;
        }
        for (index, side) in self.both_of_each() {
            let of = &mut self.shoulders[index];
            let (gave, speed) = (of.pushed.muscles[side], of.pushed.speed[side]);
            for (way, forward) in [1.0, -1.0].into_iter().enumerate() {
                let load = forward * gave / BLADE_STRENGTH[way];
                of.sides[side].muscles[way].work(load, forward * speed, h, fast);
            }
        }
    }

    /// The shoulders of body `body` rest as its arms do (`rest_arms`).
    pub(super) fn rest_shoulder_muscles(&mut self, body: usize, seconds: f64) {
        if let Some(index) = self.shoulders_of(body) {
            for shoulder in &mut self.shoulders[index].sides {
                for muscles in &mut shoulder.muscles {
                    muscles.rest(seconds);
                }
            }
        }
    }

    /// Where the fighters' flesh runs on from the chest over each shoulder into the
    /// arm.
    pub fn shoulder_seams(&self) -> Vec<ShoulderSeam> {
        let seam = |(body, shoulder): (usize, &Shoulder)| {
            let sheet = |bone: usize| (body as u8, self.bones[bone].sheet);
            let arm = self.bone_joints[shoulder.joint].b;
            ShoulderSeam {
                chest: sheet(shoulder.chest),
                shoulder: sheet(shoulder.blade),
                arm: sheet(arm),
                joint: self.bones[arm].a,
                arm_top: shoulder::ARM_TOP * shoulder.height,
            }
        };
        (self.shoulders.iter())
            .flat_map(|of| of.sides.iter().map(|shoulder| (of.body, shoulder)))
            .map(seam)
            .collect()
    }

    /// The bones of the shoulder that bone `bone` is the blade or the collarbone of,
    /// as a drawing shows them now. `None` for any other bone.
    pub fn shoulder_bones(&self, bone: usize) -> Option<ShoulderBones> {
        let own = |shoulder: &Shoulder| shoulder.blade == bone || shoulder.collarbone == bone;
        let of = (self.shoulders.iter()).find(|of| of.sides.iter().any(own))?;
        let side = of.sides.iter().position(own)?;
        let shoulder = &of.sides[side];
        let metres = self.mm_per_px() * 0.001;
        let turned = of.brought(&self.bone_joints, metres, self.blades_move())[side];
        let bones = shoulder::bones(
            shoulder.lay + shoulder.slid(&self.bone_joints).0 / shoulder.height,
            turned,
        );
        // Where a shoulder sits with the trunk square, and the chest's ways there.
        let chest = &self.bones[shoulder.chest];
        let along = normalized(subtract(chest.b, chest.a), Vec2 { x: 0.0, y: -1.0 });
        let across = soft::perpendicular(along);
        let forward = add(
            scale(along, shoulder.slide.x),
            scale(across, shoulder.slide.y),
        );
        let up = up_from(forward, along);
        let mut built = self.bone_joints[shoulder.joint];
        built.seat = shoulder.built;
        let seat = joint_seat(&built, chest, chest.a, chest.b);
        let rest = self.bone_joints[shoulder.joint].rest;
        let square = add(
            add(seat, scale(along, rest)),
            scale(forward, -shoulder.lay * shoulder.height),
        );
        let put = |(ahead, high): Place| {
            add(
                square,
                scale(add(scale(forward, ahead), scale(up, high)), shoulder.height),
            )
        };
        Some(ShoulderBones {
            blade: bones.blade.into_iter().map(put).collect(),
            ridge: bones.ridge.map(put),
            collarbone: bones.collarbone.into_iter().map(put).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::ai_fighters::tests::{fighters_at, step_world};

    /// A collarbone that the chest carries out from under its flesh is drawn in until
    /// flesh lies over both its ends, on every step while he punches; and nothing of him
    /// goes another way for it than if it had been left out.
    #[test]
    fn a_collarbone_stays_under_its_flesh() {
        let mut world = create_lone_boxer(Materials::default());
        // Each one longer by three times itself at both ends: an arm covers the lead one's
        // a long way.
        for shoulder in &mut world.shoulders[0].sides {
            let [a, b] = shoulder.collarbone_lay;
            let on = |from: (f64, f64), to: (f64, f64)| {
                (to.0 + 3.0 * (to.0 - from.0), to.1 + 3.0 * (to.1 - from.1))
            };
            shoulder.collarbone_lay = [on(b, a), on(a, b)];
        }
        let bones = [0, 1].map(|side| world.shoulders[0].sides[side].collarbone);
        let dt = world.materials.fixed_dt;
        let mut carried_out = [0; 2];
        for step in 0..70 {
            let mut input = InputState::default();
            input.moves[0] = match step {
                5 => Some((0, Move::Jab)),
                35 => Some((0, Move::Cross)),
                _ => None,
            };
            // The same, but for the collarbones: where the chest carries them.
            let mut left_out = world.clone();
            for index in bones {
                left_out.bones[index] = world.bone_as_carried(index);
            }
            for world in [&mut world, &mut left_out] {
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            }
            let mut flesh = world.points.iter().zip(&left_out.points);
            assert!(
                flesh.all(|(a, b)| a.position == b.position),
                "step {step}: drawn in, the collarbones moved his flesh"
            );
            for (side, &index) in bones.iter().enumerate() {
                let (bone, carried) = (world.bones[index], world.bone_as_carried(index));
                let bare = |end: Vec2| !world.in_its_skin(&bone, end);
                assert!(
                    !bare(bone.a) && !bare(bone.b),
                    "step {step}: an end of collarbone {side} lies bare"
                );
                carried_out[side] += usize::from(bare(carried.a) || bare(carried.b));
            }
        }
        assert!(
            carried_out.iter().all(|&steps| steps > 0),
            "the chest carried them out on {carried_out:?} steps: this shows nothing"
        );
    }

    /// Through a fight's punches a shoulder's blade stays at the arm's joint and its
    /// collarbone runs from the breastbone to there, wherever both slide; the flesh over
    /// them goes with them and none of it tears; each stays within its range; and the
    /// blades' muscles have tired.
    #[test]
    fn a_shoulders_bones_and_flesh_go_with_it() {
        let mut world = fighters_at(0.6);
        let cm = world.mm_per_px() * 0.1;
        let (mut slid, mut strayed) = ([f64::INFINITY, f64::NEG_INFINITY], 0.0f64);
        let mut strayed_bone = 0.0f64;
        for step in 0..260 {
            let moves: &[(usize, Move)] = match step {
                70 | 150 => &[(0, Move::Jab)],
                95 | 170 | 230 => &[(1, Move::Cross)],
                200 => &[(0, Move::Cross), (1, Move::Jab)],
                _ => &[],
            };
            step_world(&mut world, moves);
            for shoulder in world.shoulders.iter().flat_map(|of| &of.sides) {
                let arm = world.bones[world.bone_joints[shoulder.joint].b].a;
                let blade = world.bones[shoulder.blade];
                let off = distance_to_segment(arm, blade.a, blade.b) * cm;
                assert!(off < 1.0, "step {step}: the arm {off:.1} cm off its blade");
                let drawn = world.shoulder_bones(shoulder.collarbone);
                let [from, .., to] = drawn.expect("its bones").collarbone[..] else {
                    panic!("a collarbone")
                };
                let chest = world.bones[shoulder.chest];
                let off = distance(to, arm) * cm;
                assert!(
                    off < 7.0,
                    "step {step}: the collarbone ends {off:.1} cm off"
                );
                // The bones in the body lie where the see-through view draws them.
                let in_body = world.bones[shoulder.collarbone];
                let off = distance(in_body.a, from).max(distance(in_body.b, to)) * cm;
                strayed_bone = strayed_bone.max(off);
                let long = distance(from, to) * cm;
                let across = distance_to_segment(from, chest.a, chest.b) * cm;
                assert!(long < 22.0, "step {step}: a collarbone {long:.1} cm long");
                assert!(across < 20.0, "step {step}: {across:.1} cm off the spine");
                let by = shoulder.slid(&world.bone_joints).0 / shoulder.height;
                let at = (shoulder.lay + by) * 175.0;
                slid = [slid[0].min(at), slid[1].max(at)];
            }
            for tie in world.bone_attachments.iter().filter(|tie| !tie.broken) {
                if fighter::shoulder_sheet(world.points[tie.point].sheet) {
                    strayed = strayed.max(world.bone_tie_slip(tie) * cm);
                }
            }
        }
        println!(
            "from {:.1} to {:.1} cm, flesh {strayed:.1} cm off, a collarbone {strayed_bone:.2}",
            slid[0], slid[1]
        );
        assert!(
            strayed_bone < 0.5,
            "a collarbone {strayed_bone:.2} cm from where it is drawn"
        );
        assert!(slid[0] > -17.5 && slid[1] < 20.0, "they slid {slid:.1?} cm");
        assert!(slid[1] - slid[0] > 15.0, "they hardly slid: {slid:.1?} cm");
        assert!(strayed < 4.0, "flesh lay {strayed:.1} cm from its place");
        let of_a_shoulder = |point: usize| fighter::shoulder_sheet(world.points[point].sheet);
        let torn = (world.springs.iter())
            .filter(|spring| spring.broken && of_a_shoulder(spring.a))
            .count();
        let loose = (world.attachments.iter())
            .filter(|tie| tie.broken && of_a_shoulder(tie.skin_point))
            .count();
        let off = (world.bone_attachments.iter())
            .filter(|tie| tie.broken && of_a_shoulder(tie.point))
            .count();
        assert_eq!([torn, loose, off], [0; 3], "a shoulder gave way by itself");
        for of in &world.shoulders {
            let left = of
                .sides
                .iter()
                .flat_map(|side| side.muscles.map(|way| way.capacity()));
            assert!(left.fold(1.0, f64::min) < 1.0, "nothing tired");
        }
    }

    /// The shoulders' weight comes out of the chest between them: a fighter's head and
    /// belly weigh what they did without, and he does.
    #[test]
    fn shoulders_weigh_out_of_the_chest() {
        let weighs = |shoulders: bool| {
            // (On joints solved one by one: the skeleton solved whole is the one with
            // shoulders.)
            let changed = [
                ("fighter_shoulders".to_string(), shoulders.to_string()),
                ("one_skeleton".to_string(), "false".to_string()),
            ];
            let world = crate::simulation::many_falls::fighters_on(&changed, 0.78);
            let rig = world.bodies[0].fighter.as_ref().expect("a fighter");
            let (head, belly) = (world.bones[rig.skull], world.bones[rig.lumbar]);
            let near = |bone: BoneSegment| -> f64 {
                (world.points.iter())
                    .filter(|point| point.body == 0 && point.sheet == bone.sheet)
                    .filter(|point| {
                        distance_to_segment(point.home, bone.home_a, bone.home_b) < 25.0
                    })
                    .map(|point| point.mass * soft::KG_PER_MASS)
                    .sum()
            };
            let flesh: f64 = (world.points.iter())
                .filter(|point| point.body == 0)
                .map(|point| point.mass)
                .sum();
            let bones: f64 = (world.bones.iter())
                .filter(|bone| bone.body == 0)
                .map(|bone| bone.mass)
                .sum();
            [near(head), near(belly), (flesh + bones) * soft::KG_PER_MASS]
        };
        let (with, without) = (weighs(true), weighs(false));
        println!("head, belly, all with shoulders {with:.2?}, without {without:.2?} kg");
        for (with, without) in with.into_iter().zip(without) {
            assert!(
                (with / without - 1.0).abs() < 0.01,
                "{with:.2} kg for {without:.2}"
            );
        }
    }

    /// Prints how the shape of each shoulder's flesh changes as it slides: the most a
    /// fiber's and a triangle's rest shrinks and grows from as built, at each place,
    /// and which.
    #[test]
    #[ignore = "prints how the shoulders' flesh changes shape; run with --ignored --nocapture"]
    fn print_shoulder_shapes() {
        let world = crate::simulation::ai_fighters::tests::fighters_at(0.78);
        for (side, shoulder) in world.shoulders[0].sides.iter().enumerate() {
            let cm = 175.0;
            println!(
                "side {side}, built at {:.1} cm: {} points, {} fibers, {} fat ties, {} triangles",
                shoulder.lay * cm,
                shoulder.flesh.len(),
                shoulder.fibers.len(),
                shoulder.fat.len(),
                shoulder.triangles.len()
            );
            let built = shoulder::between(shoulder.lay);
            for step in -17..=22 {
                let at = shoulder::between(f64::from(step) / cm);
                let spread = |of: Vec<(f64, usize)>| {
                    let least =
                        of.iter()
                            .copied()
                            .fold((f64::INFINITY, 0), |a, b| if b.0 < a.0 { b } else { a });
                    let most = of
                        .iter()
                        .copied()
                        .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
                    format!(
                        "{:6.2} ({}) to {:5.2} ({})",
                        least.0, least.1, most.0, most.1
                    )
                };
                let fibers = (shoulder.fibers.iter())
                    .map(|rests| (rests.long(at) / rests.long(built), rests.index))
                    .collect();
                let fat = (shoulder.fat.iter())
                    .map(|rests| (rests.long(at) / rests.long(built), rests.index))
                    .collect();
                let triangles = (shoulder.triangles.iter())
                    .map(|rests| (rests.large(at) / rests.large(built), rests.index))
                    .collect();
                println!(
                    "  at {step:>4} cm: fibers {}, fat {}, triangles {}",
                    spread(fibers),
                    spread(fat),
                    spread(triangles)
                );
            }
        }
    }
}
