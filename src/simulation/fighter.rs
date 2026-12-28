//! A fighter's body, seen from the side and built to move: the figure of
//! `crate::profile` in skin, fat, muscle, and bone. Two fight on the Fight
//! page, and one stands alone in the sandbox.
//!
//! One sheet of flesh for a whole body would not do for one that moves:
//! nothing could pass in front of anything else, and a joint that turns far
//! would stretch or bunch the flesh across it. So a fighter is made of sheets
//! lying over one another, the farthest from the viewer first
//! (`Point::sheet`): each part of a limb
//! has flesh of its own on its own bone, rounded at both ends and
//! overlapping the next part at the joint, and the trunk with the head is
//! one sheet. The sheets of one body pass over each other freely; another
//! body's skin and limbs press on every one of them (`outline.rs`,
//! `clash.rs`).
//!
//! Its skeleton turns in the plane a fight moves in. Every joint's range and
//! its muscles' stiffness and strength are those of bending forward and
//! back. The shoulders and hips sit on the trunk beside the spine's line (`BoneJoint::seat`), and a
//! shoulder slides forward and back across the chest as the trunk turns
//! toward or away from the viewer, which a side view shows only so.

use super::body::{
    add_layer_springs, add_layer_triangles, add_long_fiber_springs, attach_skin_to_muscle,
    bone_strength, build_sheet_mesh, reaches_through_flesh, DRIVE_DAMPING_TIME, MUSCLE_INSET_SCALE,
};
use super::fatigue;
use super::kept::KeptBodies;
use super::rib_cage::{self, RibCage};
use super::shoulders;
use super::soft::KG_PER_MASS;
use super::spine::{self, Spine};
use super::*;
use crate::profile::{self, Hinge, Joints, Part, Place, Side};

/// How far each rib's root lies along the chest's spine, from its lower end,
/// how far the rib reaches forward of it, in body heights, and how strong it
/// is against `Materials::bone_fracture_impulse`.
const RIBS: [(f64, f64, f64); 4] = [
    (0.22, 0.086, 0.62),
    (0.40, 0.092, 0.66),
    (0.58, 0.094, 0.70),
    (0.76, 0.084, 0.74),
];
/// How far a rib's tip lies below its root, in body heights.
const RIB_DROP: f64 = 0.034;

/// What each sheet of flesh weighs with its bones, as a share of the body
/// (de Leva 1996, men): the head and trunk, the upper arm, the forearm with
/// the hand, the thigh, the shin, and the foot.
///
/// The shoulders' share is the trunk's, where a fighter has them: their flesh and
/// blades take it out of the chest between them (`shoulders::take_from_the_chest`).
fn part_mass_share(part: Part) -> f64 {
    match part {
        Part::Trunk => 0.0694 + 0.4346,
        Part::Shoulder(_) => shoulders::SHARE,
        Part::UpperArm(_) => 0.0271,
        Part::Forearm(_) => 0.0162 + 0.0061,
        Part::Thigh(_) => 0.1416,
        Part::Shin(_) => 0.0433,
        Part::Foot(_) => 0.0137,
    }
}

/// How far each joint turns either way from standing upright with the arms
/// hanging, in radians, counterclockwise as seen with the front to the right
/// (bending a knee turns the shin clockwise; raising an arm forward turns it
/// counterclockwise): its range of motion forward and back (AAOS normal
/// ranges, Greene and Heckman 1994; the spine's shared between its joints).
pub(super) fn hinge_range(hinge: Hinge) -> (f64, f64) {
    match hinge {
        // The lower back bends forward about 60 degrees and back 25, the
        // lumbar spine's and the chest's together.
        Hinge::Back => (-0.60, 0.25),
        Hinge::Mid => (-0.50, 0.20),
        // The neck bends forward about 50 degrees and back 60, shared
        // between its foot and the head's nod.
        Hinge::Neck => (-0.50, 0.60),
        Hinge::Head => (-0.45, 0.60),
        // The arm swings forward and up overhead, about 175 degrees, and
        // back about 55.
        Hinge::Shoulder(_) => (-0.95, 3.05),
        // The elbow bends 145 degrees and straightens.
        Hinge::Elbow(_) => (-0.05, 2.53),
        Hinge::Wrist(_) => (-0.80, 0.80),
        // The thigh comes forward 120 degrees and goes back 25.
        Hinge::Hip(_) => (-0.45, 2.10),
        // The knee bends 140 degrees and straightens.
        Hinge::Knee(_) => (-2.44, 0.03),
        // The foot points down 50 degrees and pulls up about 23.
        Hinge::Ankle(_) => (-0.87, ANKLE_LIFT_RANGE),
    }
}

/// How far a fighter's ankle pulls its toes up from standing upright, in
/// radians, as built: about 23 degrees, the clinical figure, measured with
/// the foot hanging free (`Materials::ankle_lift_range` changes it).
pub(super) const ANKLE_LIFT_RANGE: f64 = 0.40;

/// The muscles across `hinge`, bending it forward and back: how stiffly they
/// hold it braced, in newton metres per radian, and how strongly at most, in
/// newton metres, for a healthy man. Estimates within what isokinetic and
/// isometric studies report (Harbo, Brincks, and Andersen 2012 for the limbs'
/// joints; Vasavada, Li, and Delp 2001 for the neck; the trunk's extensors
/// give about 250 N·m and its flexors about 150); `docs/INJURY_REFERENCE.md`
/// lists them.
fn hinge_drive(hinge: Hinge) -> (f64, f64) {
    let strength = match hinge {
        Hinge::Back | Hinge::Mid => 300.0,
        Hinge::Neck | Hinge::Head => 50.0,
        Hinge::Shoulder(_) => 90.0,
        Hinge::Elbow(_) => 65.0,
        Hinge::Wrist(_) => 14.0,
        Hinge::Hip(_) => HIP_STRENGTH,
        Hinge::Knee(_) => 200.0,
        Hinge::Ankle(_) => ANKLE_STRENGTH,
    };
    // A joint's stiffness grows with the torque its muscles hold (at the
    // elbow 8.7 N·m/rad and 6.2 more for each N·m held, Gomi and Osu 1998):
    // a fighter's joints are tensed to move fast, as stiff as its muscles
    // pulling their hardest over a quarter of a radian, which is what the
    // elbow's figures give at full strength. The trunk is stiffer still
    // (Gardner-Morse and Stokes 2001).
    let stiffness = match hinge {
        Hinge::Back | Hinge::Mid => 1500.0,
        _ => strength / FULL_PULL,
    };
    (stiffness, strength)
}

/// How far past its angle in the stance the muscles across `hinge` are aimed, in
/// radians in the window's angles for a fighter facing right, so that the weight they
/// carry there leaves the joint at that angle. A person sets the muscles holding a limb
/// for the load it carries, so that it rests where they mean it to, and the muscles'
/// stiffness resists only a change from there (Feldman 1986, the equilibrium-point
/// model).
///
/// The AI's turns count from these aims (`reading::read_fighter`, `mover::turn_range`),
/// so they are written down to the last digit: as every new fighter learned them while
/// it settled, until engine v0.42 (2026-12-28).
fn stance_aim(hinge: Hinge) -> f64 {
    match hinge {
        Hinge::Back => -0.028323970798352187,
        Hinge::Mid => -0.024914138179656962,
        Hinge::Neck => -0.046693078075488295,
        Hinge::Head => -0.03547213838720269,
        Hinge::Shoulder(Side::Lead) => -0.01697431317198124,
        Hinge::Elbow(Side::Lead) => -0.0008495486379247201,
        Hinge::Wrist(Side::Lead) => -0.004304713149009643,
        Hinge::Hip(Side::Lead) => -0.09585474014089729,
        Hinge::Knee(Side::Lead) => -0.01516501224195759,
        Hinge::Ankle(Side::Lead) => 0.17071826474665602,
        Hinge::Shoulder(Side::Rear) => -0.013591604227550982,
        Hinge::Elbow(Side::Rear) => -0.003746689164812198,
        Hinge::Wrist(Side::Rear) => -0.0008359719334820601,
        Hinge::Hip(Side::Rear) => 0.13400897530780873,
        Hinge::Knee(Side::Rear) => 0.09936248682206669,
        Hinge::Ankle(Side::Rear) => 0.06399315778378041,
    }
}

/// How strongly the muscles across one hip turn it at most, in newton metres
/// (`hinge_drive`): both hips' together are what keeps a settling fighter's
/// pelvis tilted as its stance has it (`settling.rs`, `TILT_LIMIT`).
pub(super) const HIP_STRENGTH: f64 = 200.0;

/// How strongly the muscles across an ankle turn it at most, each way, in
/// newton metres (`hinge_drive`; `Materials::ankle_push_strength` and
/// `ankle_lift_strength` change each way).
pub(super) const ANKLE_STRENGTH: f64 = 110.0;

/// How long a fighter's neck muscles take to change how hard they pull by
/// their whole strength, in seconds (`JointDrive::rise`): struck, a head
/// moves off before the neck's muscles answer, whose activity peaked 78 to
/// 114 ms after the head's acceleration did in rear-impact tests
/// (`docs/INJURY_REFERENCE.md`, Punches). Answering at once, they stopped a
/// head a cross had struck within a step: it moved off at 1.2 m/s where the
/// blow's momentum gives it about 3.5.
const NECK_RISE_SECONDS: f64 = 0.08;

/// The muscles across `hinge` that tire as the fighter works them
/// (`fatigue.rs`), those turning it with positive torque in the window's
/// angles first: the arms', which throw punches and hold the guard. Built
/// facing right, a fighter turns a joint the figure's way forward
/// (`hinge_range`'s positive way: raising the arm, bending the elbow) with
/// negative torque in the window's angles, so the elbow's flexors come
/// second; the second fighter, its mirror image, has them swapped
/// (`World::mirrored`). The shoulder's two ways share the one set of rates
/// measured, and so do the wrist's, held by the grip's muscles.
fn tiring_muscles(hinge: Hinge) -> [MuscleGroup; 2] {
    use fatigue::*;
    match hinge {
        Hinge::Shoulder(_) => [MuscleGroup::tiring(SHOULDER, SHOULDER_FASTEST); 2],
        Hinge::Elbow(_) => [
            MuscleGroup::tiring(ELBOW_EXTENSORS, ELBOW_FASTEST),
            MuscleGroup::tiring(ELBOW_FLEXORS, ELBOW_FASTEST),
        ],
        Hinge::Wrist(_) => [MuscleGroup::tiring(GRIP, WRIST_FASTEST); 2],
        _ => Default::default(),
    }
}

/// The fastest the muscles across `hinge` turn it, in radians a second,
/// past which they give nothing (`JointDrive::fastest`,
/// `Materials::muscle_speed_strength`): the arm's joints' as they tire
/// (`fatigue.rs`); the knee 28.4, the lower limb's fastest in the study the
/// arm's come from (Jessop and Pain 2016); the hip, swinging the whole leg,
/// 15 and the ankle 20, estimated below the knee; the trunk 10 and the neck
/// and head 12, estimated below those.
fn fastest(hinge: Hinge) -> f64 {
    match hinge {
        Hinge::Shoulder(_) => fatigue::SHOULDER_FASTEST,
        Hinge::Elbow(_) => fatigue::ELBOW_FASTEST,
        Hinge::Wrist(_) => fatigue::WRIST_FASTEST,
        Hinge::Knee(_) => 28.4,
        Hinge::Hip(_) => 15.0,
        Hinge::Ankle(_) => 20.0,
        Hinge::Back | Hinge::Mid => 10.0,
        Hinge::Neck | Hinge::Head => 12.0,
    }
}

/// How far from its aim a fighter's joint is when its muscles pull their
/// hardest, in radians (`hinge_drive`).
const FULL_PULL: f64 = 0.25;

/// The bones and joints of a side-view fighter, by their places in the
/// world's lists, and where it was built: what the moves that drive it need
/// to find (`mover.rs`). Sides come the lead side's first.
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    pub(super) pelvis: usize,
    pub(super) lumbar: usize,
    pub(super) thoracic: usize,
    pub(super) cervical: usize,
    pub(super) skull: usize,
    /// Its back's vertebrae, if it is built of them (`spine.rs`): `lumbar`
    /// is then the middle one of the lower back and `thoracic` the block the
    /// neck and the shoulders sit on.
    pub(super) spine: Option<Spine>,
    /// Its rib cage, if it is built with a whole one (`rib_cage.rs`).
    pub(super) rib_cage: Option<RibCage>,
    /// Its shoulders' bones, if it has them (`shoulders.rs`).
    pub(super) girdle: Option<Girdle>,
    /// Where the ends of the chest's spine lie on its lowest and its highest
    /// bone, along and across each as `bone_frame` measures: where the rods'
    /// ends were, so that a chest of several blocks leans as one reads it
    /// (`World::chest_ends`). None for the one rod, whose own ends they are.
    pub(super) chest_marks: Option<[(f64, f64); 2]>,
    pub(super) upper_arms: [usize; 2],
    pub(super) forearms: [usize; 2],
    pub(super) hands: [usize; 2],
    pub(super) thighs: [usize; 2],
    pub(super) shins: [usize; 2],
    pub(super) feet: [usize; 2],
    /// The bones of its toes, if its feet are whole ones (`feet.rs`), the
    /// lead side's first.
    pub(super) toes: Option<[usize; 2]>,
    /// Its joints, in the order of [`Hinge::ALL`].
    pub(super) hinges: [usize; 16],
    /// Where each shoulder's joint sat on the chest as built
    /// (`BoneJoint::seat`), and how far that seat moves, in pixels along the
    /// chest's spine and across it, for each pixel the shoulder slides
    /// forward across the chest.
    pub(super) shoulder_seats: [Vec2; 2],
    pub(super) shoulder_slide: Vec2,
    /// Where each hip's joint sat on the pelvis as built, and, for a
    /// fighter whose hips turn (one built in a boxer's stance), how far that
    /// seat moves along the pelvis and across it for each pixel the hip
    /// moves forward as the pelvis turns (`World::aim_joints`).
    pub(super) hip_seats: [Vec2; 2],
    pub(super) hip_slide: Option<Vec2>,
    /// The stance it was built in, which its joints' turns are counted from
    /// (`Materials::boxer_stance`).
    pub(crate) stance: profile::Stance,
    /// Where on the floor it was built to stand, under its hips, and how
    /// tall it is, in pixels.
    pub(super) stand: Vec2,
    pub(super) height: f64,
}

/// The bones of a fighter's shoulders in the world's lists, the lead side's first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Girdle {
    pub(super) blades: [usize; 2],
    pub(super) collarbones: [usize; 2],
}

impl Rig {
    /// Whether this fighter's joints are aimed only within their ranges, as a
    /// muscle can pull its joint to the end of its range and no further, and
    /// its muscles turn each joint toward its aim the way round inside its
    /// range (`World::aim_joints`, `World::solve_joint_drives`): one built in
    /// a boxer's stance. The square stance stands on its rear ankle's stop,
    /// aimed past it (`stopped_ends.rs`), and the AIs that learned in it aim
    /// past the other joints' ranges too.
    pub(super) fn aims_within_ranges(&self) -> bool {
        self.stance.is_boxers()
    }

    /// The joint `hinge` names.
    pub(super) fn hinge(&self, hinge: Hinge) -> usize {
        let place = Hinge::ALL
            .iter()
            .position(|&other| other == hinge)
            .unwrap_or(0);
        self.hinges[place]
    }

    /// The rig moved to follow `bones` bones and `joints` joints already in
    /// a world it joins (`World::add_body`).
    pub(super) fn move_indices(&mut self, bones: usize, joints: usize) {
        for bone in [
            &mut self.pelvis,
            &mut self.lumbar,
            &mut self.thoracic,
            &mut self.cervical,
            &mut self.skull,
        ] {
            *bone += bones;
        }
        for pair in [
            &mut self.upper_arms,
            &mut self.forearms,
            &mut self.hands,
            &mut self.thighs,
            &mut self.shins,
            &mut self.feet,
        ] {
            for bone in pair.iter_mut() {
                *bone += bones;
            }
        }
        for joint in &mut self.hinges {
            *joint += joints;
        }
        if let Some(spine) = &mut self.spine {
            spine.move_indices(bones, joints);
        }
        if let Some(cage) = &mut self.rib_cage {
            cage.move_indices(bones);
        }
        for bone in self.toes.iter_mut().flatten() {
            *bone += bones;
        }
        if let Some(girdle) = &mut self.girdle {
            for bone in girdle.blades.iter_mut().chain(&mut girdle.collarbones) {
                *bone += bones;
            }
        }
    }

    /// The rig of the body mirrored left to right about `middle`
    /// (`World::mirrored`): what is measured across a bone turns the other
    /// way.
    pub(super) fn mirror(&mut self, middle: f64) {
        self.stand.x = 2.0 * middle - self.stand.x;
        for seat in &mut self.shoulder_seats {
            seat.y = -seat.y;
        }
        self.shoulder_slide.y = -self.shoulder_slide.y;
        for seat in &mut self.hip_seats {
            seat.y = -seat.y;
        }
        if let Some(slide) = &mut self.hip_slide {
            slide.y = -slide.y;
        }
        for (_, across) in self.chest_marks.iter_mut().flatten() {
            *across = -*across;
        }
    }

    /// The bones of its chest's spine, the lowest and the highest: the same
    /// one twice for a back of two rods.
    pub(super) fn chest_bones(&self) -> [usize; 2] {
        self.spine.map_or([self.thoracic; 2], |spine| {
            [spine.bones[spine::LUMBAR], spine.bones[spine::BONES - 1]]
        })
    }

    /// All the bones of its back, from the foot of the spine up to the foot
    /// of the neck.
    pub(super) fn back_bones(&self) -> Vec<usize> {
        self.spine.map_or_else(
            || vec![self.lumbar, self.thoracic],
            |spine| spine.bones.to_vec(),
        )
    }
}

impl World {
    /// Where the ends of fighter `rig`'s chest lie, the waist's first and the
    /// neck's second: its one rod's, or, for a back of vertebrae, where that
    /// rod's ends were on its lowest and its highest block.
    pub(crate) fn chest_ends(&self, rig: &Rig) -> (Vec2, Vec2) {
        let [low, high] = rig.chest_bones().map(|bone| self.bones[bone]);
        let Some([waist, neck]) = rig.chest_marks else {
            return (low.a, high.b);
        };
        let at = |bone: &BoneSegment, (along, across): (f64, f64)| {
            let way = subtract(bone.b, bone.a);
            add(
                lerp(bone.a, bone.b, along),
                scale(
                    Vec2 {
                        x: -way.y,
                        y: way.x,
                    },
                    across,
                ),
            )
        };
        (at(&low, waist), at(&high, neck))
    }

    /// Where the ends of fighter `rig`'s lower back lie, the foot of the
    /// spine's first and the waist's second.
    #[cfg(test)]
    pub(crate) fn lower_back_ends(&self, rig: &Rig) -> (Vec2, Vec2) {
        let lowest = self.bones[rig.back_bones()[0]];
        let waist = match rig.chest_marks {
            Some(_) => self.chest_ends(rig).0,
            None => lowest.b,
        };
        (lowest.a, waist)
    }
}

/// How far short of the joint over it a vertebra's bone ends, in pixels: the
/// disc between two, about 6 mm of which shows between them.
const DISC_GAP: f64 = 2.0;

/// How many sheets of flesh a fighter is made of at most.
pub(super) const SHEETS: usize = Part::BY_SHEET.len();

/// The parts a fighter built from `materials` is made of, by their sheets.
fn parts_of(materials: &Materials) -> &'static [Part] {
    if materials.fighter_shoulders {
        &Part::BY_SHEET
    } else {
        &Part::BY_SHEET[..Part::WITHOUT_SHOULDERS]
    }
}

/// Where sheet `sheet` of a fighter's flesh comes among its others as they are
/// drawn, from the farthest from the viewer to the nearest.
pub fn drawn_at(sheet: u8) -> i16 {
    Part::drawn_at(sheet)
}

/// Whether sheet `sheet` of a fighter's flesh is a shoulder's.
pub(super) fn shoulder_sheet(sheet: u8) -> bool {
    matches!(Part::BY_SHEET.get(sheet as usize), Some(Part::Shoulder(_)))
}

/// The side whose arm sheet `sheet` of a fighter's flesh is part of, if it
/// is part of an arm.
pub(super) fn arm_of_sheet(sheet: u8) -> Option<Side> {
    match Part::BY_SHEET.get(sheet as usize)? {
        Part::UpperArm(side) | Part::Forearm(side) | Part::Shoulder(side) => Some(*side),
        _ => None,
    }
}

/// Whether sheet `sheet` of a fighter's flesh is part of a leg.
pub(super) fn leg_sheet(sheet: u8) -> bool {
    matches!(
        Part::BY_SHEET.get(sheet as usize),
        Some(Part::Thigh(_) | Part::Shin(_) | Part::Foot(_))
    )
}

/// What sheet `sheet` of a fighter's flesh is, for the read-outs.
#[cfg(test)]
pub(super) fn sheet_name(sheet: u8) -> &'static str {
    match Part::BY_SHEET.get(sheet as usize) {
        Some(Part::Shoulder(_)) => "shoulder",
        Some(Part::UpperArm(_) | Part::Forearm(_)) => "arm",
        Some(Part::Thigh(_)) => "thigh",
        Some(Part::Shin(_)) => "shin",
        Some(Part::Foot(_)) => "foot",
        _ => "trunk or head",
    }
}

/// The sheet of a fighter's flesh that is the forearm and hand on `side`.
pub(super) fn forearm_sheet(side: Side) -> u8 {
    Part::BY_SHEET
        .iter()
        .position(|part| *part == Part::Forearm(side))
        .unwrap_or(0) as u8
}

/// The limb a side's arm or leg is: the lead side's are the body's left.
fn arm_of(side: Side) -> Limb {
    match side {
        Side::Lead => Limb::LeftArm,
        Side::Rear => Limb::RightArm,
    }
}

fn leg_of(side: Side) -> Limb {
    match side {
        Side::Lead => Limb::LeftLeg,
        Side::Rear => Limb::RightLeg,
    }
}

/// The lines of the bones of `part` with the figure's joints at `joints`,
/// which steer its muscle's fibers and the lines its skin is stretched
/// along.
fn guide_lines(part: Part, joints: &Joints) -> Vec<(Place, Place)> {
    match part {
        Part::UpperArm(side) => {
            let s = side.index();
            vec![(joints.shoulder[s], joints.elbow[s])]
        }
        Part::Forearm(side) => {
            let s = side.index();
            vec![
                (joints.elbow[s], joints.wrist[s]),
                (joints.wrist[s], joints.knuckles[s]),
            ]
        }
        Part::Thigh(side) => {
            let s = side.index();
            vec![(joints.hip[s], joints.knee[s])]
        }
        Part::Shin(side) => {
            let s = side.index();
            vec![(joints.knee[s], joints.ankle[s])]
        }
        Part::Foot(side) => {
            let s = side.index();
            vec![(joints.heel[s], joints.ball[s])]
        }
        Part::Shoulder(side) => {
            vec![(joints.square_shoulder(), joints.shoulder[side.index()])]
        }
        Part::Trunk => vec![
            (joints.sacrum, joints.hips),
            (joints.sacrum, joints.waist),
            (joints.waist, joints.neck),
            (joints.neck, joints.skull_base),
            (joints.skull_base, joints.skull_top),
        ],
    }
}

/// A side-view fighter facing the right of the window, standing in its
/// stance where `frame` puts it: `frame.origin.x` under its hips, the floor
/// one body height below `frame.origin.y`.
pub fn create_side_fighter_in(frame: BodyFrame, materials: Materials) -> World {
    let mut world = unsettled_side_fighter_in(frame, materials);
    if !materials.one_skeleton {
        settle_side_fighter(&mut world, frame, |_, _| {});
        fill_side_fighter(&mut world);
        return world;
    }
    // Its skeleton stands still in its stance while its flesh comes to rest on it.
    world.put_on_skeletons();
    world.hold_skeletons_still(true);
    let rest_for = |world: &mut World, steps: usize| {
        let width = frame.origin.x * 2.0 + frame.height;
        for _ in 0..steps {
            world.step(materials.fixed_dt, &InputState::default(), width);
        }
    };
    rest_for(&mut world, FLESH_SETTLES);
    // What fills it is measured on the flesh at rest, and then bears it: left where it
    // was measured, a belly's wall pushed or not by what a number rounded to.
    fill_side_fighter(&mut world);
    rest_for(&mut world, FILLED_SETTLES);
    world.bear_the_heads();
    world.hold_skeletons_still(false);
    world.give_mover(0);
    world
}

/// Gives a fighter that has settled what its flesh and skeleton do not have by
/// themselves: the flesh that runs on across its limbs' joints (`sleeves.rs`), its
/// organs and arteries (`fighter_insides.rs`), and a belly as firm as a real one
/// (`belly.rs`). Every fighter has them, the sandbox's and the game's: one body,
/// built and mended in one place (the user's decision, 2026-12-27).
fn fill_side_fighter(world: &mut World) {
    if let Some(rig) = world.bodies[0].fighter.clone() {
        for side in Side::BOTH {
            for hinge in [
                Hinge::Shoulder,
                Hinge::Elbow,
                Hinge::Hip,
                Hinge::Knee,
                Hinge::Ankle,
            ] {
                world.add_sleeve(rig.hinge(hinge(side)));
            }
        }
    }
    world.add_insides();
    if world.materials.firm_belly {
        world.firm_belly();
    }
}

/// A side-view fighter as [`create_side_fighter_in`] builds it, standing on
/// the floor at its soles, before it has settled under its weight.
pub(super) fn unsettled_side_fighter_in(frame: BodyFrame, materials: Materials) -> World {
    // A fighter's flesh is meshed at its own spacing
    // (`Materials::fighter_point_spacing`), and everything that goes by the spacing
    // in its world goes by that.
    let materials = Materials {
        point_spacing: materials.fighter_point_spacing,
        ..materials
    };
    let stance = if materials.boxer_stance && materials.fighter_whole_feet {
        profile::Stance::WholeFeet
    } else {
        profile::Stance::of(materials.boxer_stance)
    };
    let joints = Joints::of(&stance.pose());
    let at = |place: Place| frame.point(place.0, 1.0 - place.1);
    let spacing = materials.point_spacing;
    let mut world = World::new(materials);
    world.body_height = frame.height;

    // The flesh, sheet by sheet from the farthest to the nearest.
    let mut fields = Vec::new();
    let mut guides: Vec<Vec<(Vec2, Vec2)>> = Vec::new();
    let mut muscle_points: Vec<Vec<usize>> = Vec::new();
    for (sheet, &part) in parts_of(&materials).iter().enumerate() {
        let field = profile::part_field(part, &joints);
        let lattice = field.bounds();
        let lines: Vec<(Vec2, Vec2)> = guide_lines(part, &joints)
            .into_iter()
            .map(|(from, to)| (at(from), at(to)))
            .collect();
        let first = world.points.len();
        // The skin of the head has a point at each turn of the face.
        let turns: Vec<Vec2> = match part {
            Part::Trunk => profile::face_turns(&joints).into_iter().map(at).collect(),
            _ => Vec::new(),
        };
        let skin = build_sheet_mesh(
            &mut world,
            frame,
            &field,
            TissueLayer::Skin,
            0.0,
            lattice,
            &turns,
        );
        let muscle = build_sheet_mesh(
            &mut world,
            frame,
            &field,
            TissueLayer::Muscle,
            spacing * MUSCLE_INSET_SCALE,
            lattice,
            &[],
        );
        for point in &mut world.points[first..] {
            point.sheet = sheet as u8;
        }
        let through_flesh = |from: Vec2, to: Vec2| reaches_through_flesh(&field, frame, from, to);
        let skin_edges = add_layer_springs(&mut world, &skin, TissueLayer::Skin, &lines);
        let muscle_edges = add_layer_springs(&mut world, &muscle, TissueLayer::Muscle, &lines);
        add_long_fiber_springs(&mut world, &muscle, &muscle_edges, &lines, &through_flesh);
        add_layer_triangles(&mut world, &skin, &skin_edges, TissueLayer::Skin);
        add_layer_triangles(&mut world, &muscle, &muscle_edges, TissueLayer::Muscle);
        for outline in skin.outlines.iter().chain(&muscle.outlines) {
            world.add_outline_loop(outline.clone());
        }
        attach_skin_to_muscle(&mut world, &skin.points, &muscle.points, &through_flesh);
        muscle_points.push(muscle.points);
        guides.push(lines);
        fields.push(field);
    }

    let (rig, sheet_bones, sheet_of_bone) = add_side_skeleton(&mut world, frame, &joints, stance);
    // The skull and the clenched fists fill the head and the fists as real
    // bone does (`shaped_bones.rs`), each place round them as deep under the
    // flesh as the body's surface lies over it: the head's in the trunk's
    // part, the fist's in the forearm's.
    let shaped = |part: Part, outline: Vec<Place>| -> (Vec<Vec2>, Vec<f64>) {
        let flesh = outline
            .iter()
            .map(|&place| (-profile::part_distance(part, &joints, place)).max(0.0) * frame.height)
            .collect();
        (outline.into_iter().map(at).collect(), flesh)
    };
    // A clenched fist's skin is stretched tight over its bones and moves
    // with them; the head's flesh gives.
    let (skull, flesh) = shaped(Part::Trunk, profile::skull_outline(&joints));
    world.shape_bone(rig.skull, &skull, &flesh, false);
    // What a drawing shows on them besides (`BoneShape::hollows`).
    let marked = |marks: Vec<Vec<Place>>| -> Vec<Vec<Vec2>> {
        marks
            .into_iter()
            .map(|mark| mark.into_iter().map(at).collect())
            .collect()
    };
    let (hollows, lines) = profile::skull_marks(&joints);
    world.mark_bone(rig.skull, &marked(hollows), &marked(lines));
    for side in Side::BOTH {
        let (fist, flesh) = shaped(Part::Forearm(side), profile::fist_outline(&joints, side));
        world.shape_bone(rig.hands[side.index()], &fist, &flesh, true);
        let (hollows, lines) = profile::fist_marks(&joints, side);
        world.mark_bone(rig.hands[side.index()], &marked(hollows), &marked(lines));
    }

    // So do the bones of a whole foot and of its toes fill it (`feet.rs`): the
    // foot's flesh gives as it is pressed, and the front of the boot over the
    // toes is a firm cap that moves with them. Soft, another fighter's body
    // pressing on it pushed it back off the toes' bones, which showed.
    if let Some(toes) = rig.toes {
        for side in Side::BOTH {
            let [foot, front] = profile::foot_outlines(&joints, side);
            let (foot, flesh) = shaped(Part::Foot(side), foot);
            world.shape_bone(rig.feet[side.index()], &foot, &flesh, false);
            let (front, flesh) = shaped(Part::Foot(side), front);
            world.shape_bone(toes[side.index()], &front, &flesh, true);
        }
    }

    // The rib cage has a surface as well, the skin over it and the ground kept
    // off it, but the flesh in it stays flesh (`rib_cage.rs`).
    if let (Some(_), Some(spine)) = (&rig.rib_cage, &rig.spine) {
        let blocks = spine.bones[spine::LUMBAR..].iter().rev();
        for (&block, [back, front]) in blocks.zip(rib_cage::surfaces(&joints)) {
            let (places, flesh) = shaped(Part::Trunk, [back.clone(), front].concat());
            world.cage_bone(block, &places, &flesh, back.len());
        }
    }

    // Each point of muscle is tied to the nearest bone of its own sheet that
    // it reaches through flesh; to a rib or the breastbone only where it keeps
    // its place on the vertebrae that carry them (`bind_posture`), so that the
    // flesh of the belly under the lowest ribs bends with the lower back.
    for (sheet, points) in muscle_points.iter().enumerate() {
        for &point in points {
            let position = world.points[point].position;
            let kept_on = stance::nearest_two(&world, &sheet_bones[sheet], position);
            let mut nearest = (spacing * 2.7, usize::MAX, 0.0);
            for (bone, &of) in sheet_of_bone.iter().enumerate() {
                if of != sheet {
                    continue;
                }
                let segment = world.bones[bone];
                // (Nor to a collarbone, which goes with the shoulder over it.)
                if segment.part == BonePart::Collarbone
                    || (segment.fixed > 0
                        && !kept_on.contains(&bone)
                        && !kept_on.contains(&world.carrier(bone)))
                {
                    continue;
                }
                let t = segment_t(position, segment.a, segment.b);
                let on_bone = bone_point(segment, t);
                let gap = distance(position, on_bone);
                if gap < nearest.0
                    && reaches_through_flesh(&fields[sheet], frame, position, on_bone)
                {
                    nearest = (gap, bone, t);
                }
            }
            if nearest.1 != usize::MAX {
                world.add_bone_attachment(point, nearest.1, nearest.2);
            }
        }
    }
    // What a blow meets over each bone.
    cover::measure_bone_covers(&mut world, frame, &sheet_of_bone, &fields);

    // Seen from the side a limb is as deep as it is wide, the trunk is wider
    // from side to side than it is deep (32.6 cm against 23.8 at the navel,
    // ANSUR II), and the head narrower than it is long.
    let trunk_sheet = Part::BY_SHEET
        .iter()
        .position(|&part| part == Part::Trunk)
        .unwrap_or(0);
    let trunk_lines = guides[trunk_sheet].clone();
    let depth_ratio = move |point: &Point| {
        if point.sheet as usize != trunk_sheet {
            return 1.0;
        }
        let nearest = (0..trunk_lines.len())
            .min_by(|&p, &q| {
                let gap = |index: usize| {
                    distance_to_segment(point.home, trunk_lines[index].0, trunk_lines[index].1)
                };
                gap(p).total_cmp(&gap(q))
            })
            .unwrap_or(0);
        match nearest {
            4 => 0.80,
            3 => 1.0,
            _ => 1.37,
        }
    };
    world.give_tissue_properties(&guides, &depth_ratio);
    weigh_parts(&mut world, &rig, &sheet_of_bone);
    shoulders::take_from_the_chest(&mut world, &rig, &joints);

    // Tissue keeps its place on the bones of its own sheet.
    world.bind_posture(|point| {
        sheet_bones
            .get(point.sheet as usize)
            .cloned()
            .unwrap_or_default()
    });
    // The chin's flesh on the jaw, not on the neck (`face_flesh.rs`).
    world.hold_the_chin(rig.skull);
    // The flesh inside the skull and the fists is bone, and the skin over
    // them gives only as far as the flesh between does (`shaped_bones.rs`).
    world.fill_shaped_bones();
    world.cover_rib_cage(rig.cervical);
    world.note_the_throat();
    // The flesh round the head and neck joints, its nearer bone's alone, so
    // that a struck head moves as a head on a neck does.
    world.unshare_neck_flesh(&rig);
    // The shoulders' flesh, which changes shape as they slide (`shoulders.rs`).
    world.give_shoulders(&rig, &joints);
    // The skin of the throat is loose (`face_flesh.rs`).
    world.loosen_the_throat(rig.skull, rig.cervical);
    // And the muscle that a joint would tear within its range is as long as the
    // range needs (`loose_flesh.rs`).
    if materials.flesh_spans_joints {
        world.loosen_flesh_over_joints();
    }
    // The neck's flesh as soft as it is set (`Materials::neck_flesh_give`).
    if materials.neck_flesh_give > 0.0 && materials.neck_flesh_give != 1.0 {
        world.soften_neck_flesh(&rig, materials.neck_flesh_give);
    }
    // The back's flesh as soft as it is set (`Materials::back_flesh_give`).
    if materials.back_flesh_give > 0.0 && materials.back_flesh_give != 1.0 {
        world.soften_flesh_on(&rig.back_bones(), materials.back_flesh_give);
    }
    world.measure_bone_flesh();
    // The skull, the neck, and the chest where its ribs are under the skin: the
    // vertebrae above the floating ribs'.
    let mut met = vec![rig.skull, rig.cervical];
    met.extend(rig.back_bones().into_iter().rev().take(2));
    world.measure_flesh_round(&met);
    if rig.spine.is_some() {
        let mut back = rig.back_bones();
        back.push(rig.cervical);
        world.measure_back_flesh(&back);
    }
    world.bodies[0].fighter = Some(rig.clone());
    // Its muscles, which make its flesh as firm as they work where that is asked
    // for (`firm_muscles.rs`).
    world.give_muscles(&rig);

    // It stands on the floor at its soles, its hips held up and its feet
    // where they stand. Each foot's bone rests on the pressed pads of its
    // sole (`foot_levels`). Meeting the floor along its own line, the bone
    // sank 3.6 cm through the sole once the legs bore the weight, and the
    // whole fighter with it.
    world.set_floor_y(frame.point(0.0, 1.0).y);
    for (side, foot) in rig.feet.into_iter().enumerate() {
        if let Some(toes) = rig.toes {
            let [_, ball, tip] = whole_foot_levels(&world, frame);
            world.bones[foot].sole = ball;
            world.bones[toes[side]].sole = tip;
            continue;
        }
        world.bones[foot].sole = foot_levels(&world, frame).1;
    }
    for (side, foot) in rig.feet.into_iter().enumerate() {
        world.plant_foot(foot);
        if let Some(toes) = rig.toes {
            let [heel, ball, _] = whole_foot_levels(&world, frame);
            world.rest_heel(foot, (heel - ball).max(0.0));
            // The fighter faces right: its toes bend up counterclockwise, the
            // way the window's angles fall.
            let (middle, radius) = profile::boots_front(&joints, Side::BOTH[side]);
            let front = (at(middle), radius * frame.height);
            world.give_toes(foot, toes[side], front, -1.0);
            continue;
        }
        let (heel, ball) = foot_levels(&world, frame);
        world.rest_heel(foot, (heel - ball).max(0.0));
    }
    if materials.one_skeleton {
        world.press_the_soles();
    }
    if rig.toes.is_some() {
        world.settle_toes();
    }
    // Its knees and elbows bear on the floor on bone.
    world.firm_the_joints(&rig);
    world.begin_holding_hips(0);
    world
}

/// Settles a fighter [`unsettled_side_fighter_in`] built in `frame`, its joints solved
/// one by one, under its weight as its muscles learn to carry it, so that it rests in its
/// stance as built, and gives it what moves it; `watch` sees the world after each step of
/// the settling, for the tools that print it.
fn settle_side_fighter(world: &mut World, frame: BodyFrame, mut watch: impl FnMut(&World, usize)) {
    let dt = world.materials.fixed_dt;
    let width = frame.origin.x * 2.0 + frame.height;
    // They learn their aims as they take the weight.
    for joint in &mut world.bone_joints {
        joint.drive.aim = 0.0;
        joint.drive.activation = [1.0; 2];
    }
    let gravity = world.materials.gravity;
    for step in 0..SETTLE_STEPS {
        let share = ((step + 1) as f64 / WEIGHT_RAMP_STEPS as f64).min(1.0);
        let weight = share * share * (3.0 - 2.0 * share);
        world.materials.gravity = gravity * weight;
        // The toes press only once the feet bear all the weight.
        let after = (step + 1).saturating_sub(WEIGHT_RAMP_STEPS);
        world.press_toes((after as f64 / TOES_RAMP_STEPS as f64).min(1.0));
        world.step(dt, &InputState::default(), width);
        world.learn_the_guards_weight();
        watch(world, step);
    }
    world.materials.gravity = gravity;
    world.press_toes(1.0);
    world.give_mover(0);
}

/// How much of its thickness the flesh of a sole keeps under the body's
/// weight (`BoneSegment::sole`): the heel pad about half (Prichasuk 1994: a
/// compressibility index, loaded over unloaded thickness, of about 0.5-0.6
/// in healthy heels).
const HEEL_PAD_LOADED: f64 = 0.55;

/// How thick a real foot's pads are, in mm, under its heel bone and under
/// the heads of its metatarsals: the heel pad about 18 mm (12 to 28) in
/// ultrasound studies, pressed to about half under the body's weight; the
/// soft tissue under the metatarsal heads 8.9 to 13.5 mm, pressed about 40%.
const HEEL_PAD_MM: f64 = 18.0;
const BALL_PAD_MM: f64 = 11.0;

/// How high a foot without toes rests above the floor bearing the body's
/// weight, in pixels: its bone's heel end and its ball end, each where it
/// stands with the foot flat less what its real pad gives under that weight.
/// With all the flesh under the bone taken for pad, a lead heel sank about 4
/// cm under a third of the weight (2026-12-14).
fn foot_levels(world: &World, frame: BodyFrame) -> (f64, f64) {
    let (heel, ball) = profile::foot_ends_above_floor();
    let give = (1.0 - HEEL_PAD_LOADED) / world.mm_per_px();
    (
        heel * frame.height - HEEL_PAD_MM * give,
        ball * frame.height - BALL_PAD_MM * give,
    )
}

/// How high a whole foot rests above the floor bearing the body's weight, in
/// pixels, its bones as high as they stand with the foot flat less what the
/// pads under them give under that weight: its bone's heel end, its ball, and
/// its toes' tip, in the firm front of the boot (`feet.rs`).
fn whole_foot_levels(world: &World, frame: BodyFrame) -> [f64; 3] {
    let give = (1.0 - HEEL_PAD_LOADED) / world.mm_per_px();
    let [heel, ball, tip] = profile::whole_foot_above_floor().map(|up| up * frame.height);
    [heel - HEEL_PAD_MM * give, ball - BALL_PAD_MM * give, tip]
}

/// How many steps a new fighter's flesh has to come to rest on its bones, which stand
/// still meanwhile: by then none of it moves as fast as a tenth of a pixel a second. And
/// how many more once it is filled.
const FLESH_SETTLES: usize = 40;
const FILLED_SETTLES: usize = 20;

/// How many steps a new fighter settles under its own weight, its muscles
/// learning to carry it all the while, and over how many of those it takes
/// the weight, easing in: all at once, the trunk drops onto the pelvis before
/// the joints and muscles have learned to carry it.
const SETTLE_STEPS: usize = 180;
const WEIGHT_RAMP_STEPS: usize = 30;
/// Over how many steps after that its toes' springs come to their full
/// strength (`World::press_toes`).
const TOES_RAMP_STEPS: usize = 60;

/// Builds the fighter's bones and joints on the figure's joints in `frame`,
/// and returns its rig, the bones each sheet's flesh keeps its place on, and
/// each bone's sheet.
///
/// Every bone of a chain runs from the point its own joint turns about to a
/// joint's rest gap short of the next such point, on its own line: the next
/// bone then starts in line with it however the joint is turned.
fn add_side_skeleton(
    world: &mut World,
    frame: BodyFrame,
    joints: &Joints,
    stance: profile::Stance,
) -> (Rig, Vec<Vec<usize>>, Vec<usize>) {
    let at = |place: Place| frame.point(place.0, 1.0 - place.1);
    let materials = world.materials;
    let gap = materials.point_spacing * 0.70;
    let strength = materials.bone_fracture_impulse;
    let up = Vec2 { x: 0.0, y: -1.0 };
    let toward = |from: Vec2, to: Vec2| normalized(subtract(to, from), up);
    // A joint's rest gap short of `to`, coming from `from`.
    let short_of = |from: Vec2, to: Vec2| subtract(to, scale(toward(from, to), gap));
    let sheet_index = |part: Part| {
        Part::BY_SHEET
            .iter()
            .position(|&other| other == part)
            .unwrap_or(0)
    };
    let mut sheet_of_bone: Vec<usize> = Vec::new();
    let mut add_bone = |world: &mut World,
                        (a, b): (Vec2, Vec2),
                        radius: f64,
                        part: BonePart,
                        strong: f64,
                        limb: Limb,
                        sheet: Part| {
        let index = world.add_bone_segment(a, b, radius, strength * strong, false);
        world.bones[index].part = part;
        world.bones[index].limb = limb;
        world.bones[index].sheet = sheet_index(sheet) as u8;
        sheet_of_bone.push(sheet_index(sheet));
        index
    };

    let (hips, sacrum, waist, neck, skull_base, skull_top) = (
        at(joints.hips),
        at(joints.sacrum),
        at(joints.waist),
        at(joints.neck),
        at(joints.skull_base),
        at(joints.skull_top),
    );
    let trunk = Part::Trunk;
    let none = Limb::None;
    let spine = bone_strength(BonePart::Spine);
    let pelvis = add_bone(
        world,
        (short_of(hips, sacrum), hips),
        6.4,
        BonePart::Pelvis,
        bone_strength(BonePart::Pelvis),
        none,
        trunk,
    );
    // The back's bones from the sacrum up: its vertebrae, each a disc's gap
    // short of the joint over it (the highest a joint's rest gap short of the
    // neck's, as every bone before a joint), or the two rods.
    let back_joints = joints.back_joints().map(at);
    let back: Vec<usize> = if materials.fighter_spine {
        (0..spine::BONES)
            .map(|level| {
                let (from, to) = (back_joints[level], back_joints[level + 1]);
                let short = if level + 1 == spine::BONES {
                    gap
                } else {
                    DISC_GAP
                };
                add_bone(
                    world,
                    (from, subtract(to, scale(toward(from, to), short))),
                    if level < spine::LUMBAR { 7.2 } else { 6.4 },
                    BonePart::Spine,
                    spine,
                    none,
                    trunk,
                )
            })
            .collect()
    } else {
        [(sacrum, waist), (waist, neck)]
            .map(|(from, to)| {
                add_bone(
                    world,
                    (from, short_of(from, to)),
                    7.2,
                    BonePart::Spine,
                    spine,
                    none,
                    trunk,
                )
            })
            .to_vec()
    };
    // The lower back's middle bone, and the one the neck and the shoulders
    // sit on.
    let (lumbar, thoracic) = if materials.fighter_spine {
        (back[spine::LUMBAR / 2], back[spine::BONES - 1])
    } else {
        (back[0], back[1])
    };
    let cervical = add_bone(
        world,
        (neck, short_of(neck, skull_base)),
        5.5,
        BonePart::Spine,
        spine,
        none,
        trunk,
    );
    let skull = add_bone(
        world,
        (skull_base, skull_top),
        8.2,
        BonePart::Skull,
        bone_strength(BonePart::Skull),
        none,
        trunk,
    );
    // A whole rib cage (`rib_cage.rs`), or the four ribs before it.
    let caged = materials.fighter_spine && materials.fighter_rib_cage;
    let rib_cage = caged.then(|| {
        rib_cage::add_bones(world, joints, at, |world, ends, radius, part, strong| {
            add_bone(world, ends, radius, part, strong, none, trunk)
        })
    });
    let mut ribs = Vec::new();
    for (root_t, reach, strong) in RIBS.into_iter().filter(|_| !caged) {
        // On the chest's one rod, or on the block of vertebrae that lies
        // there.
        let (carrier, root_t) = if materials.fighter_spine {
            let along = lerp(waist, short_of(waist, neck), root_t);
            back[spine::LUMBAR..]
                .iter()
                .map(|&bone| {
                    let block = world.bones[bone];
                    let t = segment_t(along, block.a, block.b);
                    (distance(along, lerp(block.a, block.b, t)), bone, t)
                })
                .min_by(|p, q| p.0.total_cmp(&q.0))
                .map_or((thoracic, root_t), |(_, bone, t)| (bone, t))
        } else {
            (thoracic, root_t)
        };
        let chest = world.bones[carrier];
        let root = lerp(chest.a, chest.b, root_t);
        let along = profile::leaned((reach, -RIB_DROP), joints.leans[2]);
        let along = Vec2 {
            x: along.0 * frame.height,
            y: -along.1 * frame.height,
        };
        let tip = add(root, along);
        let rib = add_bone(
            world,
            (add(root, scale(toward(root, tip), gap)), tip),
            3.4,
            BonePart::Rib,
            strong,
            none,
            trunk,
        );
        world.bones[rib].kind = BoneKind::Rib;
        ribs.push((rib, carrier, root_t));
    }

    let mut upper_arms = [0; 2];
    let mut forearms = [0; 2];
    let mut hands = [0; 2];
    let mut thighs = [0; 2];
    let mut shins = [0; 2];
    let mut feet = [0; 2];
    let whole_feet = materials.fighter_whole_feet;
    let mut toe_bones = [0; 2];
    for side in Side::BOTH {
        let s = side.index();
        let (shoulder, elbow, wrist, knuckles) = (
            at(joints.shoulder[s]),
            at(joints.elbow[s]),
            at(joints.wrist[s]),
            at(joints.knuckles[s]),
        );
        let arm = arm_of(side);
        upper_arms[s] = add_bone(
            world,
            (shoulder, short_of(shoulder, elbow)),
            5.7,
            BonePart::UpperArm,
            bone_strength(BonePart::UpperArm),
            arm,
            Part::UpperArm(side),
        );
        forearms[s] = add_bone(
            world,
            (elbow, short_of(elbow, wrist)),
            4.8,
            BonePart::Forearm,
            bone_strength(BonePart::Forearm),
            arm,
            Part::Forearm(side),
        );
        hands[s] = add_bone(
            world,
            (wrist, knuckles),
            3.6,
            BonePart::Hand,
            bone_strength(BonePart::Hand),
            arm,
            Part::Forearm(side),
        );
        let (hip, knee, ankle) = (at(joints.hip[s]), at(joints.knee[s]), at(joints.ankle[s]));
        let leg = leg_of(side);
        thighs[s] = add_bone(
            world,
            (hip, short_of(hip, knee)),
            6.4,
            BonePart::Thigh,
            bone_strength(BonePart::Thigh),
            leg,
            Part::Thigh(side),
        );
        shins[s] = add_bone(
            world,
            (knee, short_of(knee, ankle)),
            5.3,
            BonePart::Shin,
            bone_strength(BonePart::Shin),
            leg,
            Part::Shin(side),
        );
        let whole = profile::whole_foot(&joints, side).map(at);
        let heel = if whole_feet {
            whole[0]
        } else {
            at(joints.heel[s])
        };
        let ball = if whole_feet {
            whole[1]
        } else {
            at(joints.ball[s])
        };
        feet[s] = add_bone(
            world,
            (heel, ball),
            4.0,
            BonePart::Foot,
            bone_strength(BonePart::Foot),
            leg,
            Part::Foot(side),
        );
        if whole_feet {
            toe_bones[s] = add_bone(
                world,
                (whole[1], whole[2]),
                feet::TOES_RADIUS,
                BonePart::Foot,
                bone_strength(BonePart::Foot),
                leg,
                Part::Foot(side),
            );
        }
    }

    // The blades the arms hang on and the collarbones that hold them off the
    // breastbone (`shoulders.rs`).
    let girdle = (materials.fighter_shoulders && caged).then(|| {
        let (blades, collarbones) = shoulders::add_bones(
            world,
            joints,
            thoracic,
            at,
            |world, ends, radius, part, side, flesh| {
                add_bone(
                    world,
                    ends,
                    radius,
                    part,
                    bone_strength(part),
                    arm_of(side),
                    flesh,
                )
            },
        );
        Girdle {
            blades,
            collarbones,
        }
    });

    // The joints. Each turns within its range from upright, less how far
    // the stance already turns it; the window's angles run clockwise where
    // the figure's run counterclockwise, the fighter facing right.
    let built = joints.directions();
    let straight = Joints::of(&profile::upright()).directions();
    let range_of = |hinge: Hinge| {
        let turned = wrap_angle(built.turn(hinge) - straight.turn(hinge));
        let (low, high) = hinge_range(hinge);
        // An ankle that pulls its toes up further than `hinge_range`'s
        // (`Materials::ankle_lift_range`).
        let high = match hinge {
            Hinge::Ankle(_) => materials.ankle_lift_range,
            _ => high,
        };
        (-(high - turned), -(low - turned))
    };
    let drive_of = |hinge: Hinge, limb: Limb| {
        let (stiffness, max_torque) = hinge_drive(hinge);
        let aim = stance_aim(hinge);
        // What holding the stance asks of its muscles, either way.
        let holds = stiffness * aim / max_torque;
        // An ankle whose muscles push the toes down and pull them up with
        // other strengths than `hinge_drive`'s (`Materials`). The fighter
        // faces right, so pushing the toes down turns the foot with positive
        // torque in the window's angles: the first way of `muscles`.
        let each_way = match hinge {
            Hinge::Ankle(_)
                if materials.ankle_push_strength != max_torque
                    || materials.ankle_lift_strength != max_torque =>
            {
                Some([materials.ankle_push_strength, materials.ankle_lift_strength])
            }
            _ => None,
        };
        JointDrive {
            stiffness,
            damping: stiffness * DRIVE_DAMPING_TIME,
            max_torque,
            limb,
            aim,
            swing: 0.0,
            swing_speed: 0.0,
            // While the AI moves the fighter, every muscle takes at least
            // `Materials::muscle_rise` (`World::muscle_rise_of`).
            rise: match hinge {
                Hinge::Neck | Hinge::Head => NECK_RISE_SECONDS,
                _ => 0.0,
            },
            muscles: tiring_muscles(hinge),
            each_way,
            fastest: fastest(hinge),
            // Built holding its guard.
            activation: [holds, -holds].map(|share| share.clamp(0.0, 1.0)),
            ..JointDrive::default()
        }
    };
    let join = |world: &mut World,
                (a, t_a): (usize, f64),
                (b, t_b): (usize, f64),
                hinge: Hinge,
                limb: Limb| {
        let (min, max) = range_of(hinge);
        let index = world
            .add_bone_joint(a, t_a, b, t_b, min, max)
            .expect("the fighter's bones can be joined");
        world.drive_bone_joint(index, drive_of(hinge, limb));
        index
    };
    // A joint seated off its first bone's line, a rest gap before the point
    // `pivot` it turns about, along that bone.
    let seat = |world: &mut World, index: usize, pivot: Vec2| {
        let joint = world.bone_joints[index];
        let first = world.bones[joint.a];
        let along = toward(first.a, first.b);
        let across = Vec2 {
            x: -along.y,
            y: along.x,
        };
        let from = subtract(
            subtract(pivot, scale(along, gap)),
            lerp(first.a, first.b, joint.t_a),
        );
        let joint = &mut world.bone_joints[index];
        joint.seat = Vec2 {
            x: dot(from, along),
            y: dot(from, across),
        };
        joint.rest = gap;
        joint.hold = Vec2 { x: gap, y: 0.0 };
    };

    let mut hinges = [0; 16];
    let mut put = |hinge: Hinge, index: usize| {
        if let Some(place) = Hinge::ALL.iter().position(|&other| other == hinge) {
            hinges[place] = index;
        }
    };
    let mut fighter_spine = None;
    if materials.fighter_spine {
        // The joints between the vertebrae, each within its level's range
        // from upright, less its share of how far the stance bends its
        // region; then the long muscles over them, in the rods' joints'
        // places: the stance bends the lower back by all the trunk bends,
        // since the figure's chest is one piece.
        let stooped = [
            wrap_angle(
                built.turn(Hinge::Back) + built.turn(Hinge::Mid)
                    - straight.turn(Hinge::Back)
                    - straight.turn(Hinge::Mid),
            ),
            0.0,
        ];
        let window = |(low, high): (f64, f64), turned: f64| (-(high - turned), -(low - turned));
        let mut level_joints = [0; spine::BONES];
        for (level, place) in level_joints.iter_mut().enumerate() {
            let region = usize::from(level >= spine::REGIONS[0].1);
            let degree = std::f64::consts::PI / 180.0;
            let (min, max) = window(
                (
                    -spine::LEVELS[level].forward * degree,
                    spine::LEVELS[level].back * degree,
                ),
                stooped[region] * spine::share_of_region(level),
            );
            let (below, t) = if level == 0 {
                (pelvis, 0.0)
            } else {
                (back[level - 1], 1.0)
            };
            *place = world
                .add_bone_joint(below, t, back[level], 0.0, min, max)
                .expect("the back's bones can be joined");
            if level > 0 {
                seat(world, *place, back_joints[level]);
            }
        }
        for (region, hinge) in [Hinge::Back, Hinge::Mid].into_iter().enumerate() {
            let (from, to) = spine::REGIONS[region];
            let (low, high) = if region == 0 {
                (pelvis, back[to - 1])
            } else {
                (back[from - 1], back[to - 1])
            };
            let (min, max) = window(spine::region_range(region), stooped[region]);
            let index = world
                .add_bone_joint(low, 0.0, high, 0.0, min, max)
                .expect("the back's long muscles can be laid");
            world.bone_joints[index].muscle_only = true;
            world.drive_bone_joint(index, drive_of(hinge, none));
            put(hinge, index);
        }
        fighter_spine = Some(Spine {
            bones: std::array::from_fn(|level| back[level]),
            joints: level_joints,
        });
    } else {
        put(
            Hinge::Back,
            join(world, (pelvis, 0.0), (lumbar, 0.0), Hinge::Back, none),
        );
        put(
            Hinge::Mid,
            join(world, (lumbar, 1.0), (thoracic, 0.0), Hinge::Mid, none),
        );
    }
    put(
        Hinge::Neck,
        join(world, (thoracic, 1.0), (cervical, 0.0), Hinge::Neck, none),
    );
    // The head turns on the neck where a real head does, up the skull from
    // its base, where it is set apart (`Materials::skull_pivot_raise_mm`).
    let raise = materials.skull_pivot_raise_mm / world.mm_per_px();
    let head = if raise > 0.0 {
        let bone = world.bones[skull];
        let t = raise / distance(bone.a, bone.b).max(EPSILON);
        let index = join(world, (cervical, 1.0), (skull, t), Hinge::Head, none);
        seat(world, index, lerp(bone.a, bone.b, t));
        index
    } else {
        join(world, (cervical, 1.0), (skull, 0.0), Hinge::Head, none)
    };
    put(Hinge::Head, head);
    if let Some(cage) = &rib_cage {
        let blocks: [usize; spine::THORACIC] =
            std::array::from_fn(|block| back[spine::LUMBAR + block]);
        world.fix_rib_cage(cage, blocks);
    }
    for (rib, carrier, root_t) in ribs {
        if let Some(index) = world.add_bone_joint(carrier, root_t, rib, 0.0, -0.40, 0.40) {
            world.drive_bone_joint(
                index,
                JointDrive {
                    stiffness: 30.0,
                    damping: 30.0 * DRIVE_DAMPING_TIME,
                    max_torque: 50.0,
                    limb: none,
                    aim: 0.0,
                    swing: 0.0,
                    swing_speed: 0.0,
                    rise: 0.0,
                    muscles: Default::default(),
                    each_way: None,
                    ..JointDrive::default()
                },
            );
        }
    }
    // Where a shoulder sits along the chest's spine with the trunk square to
    // the viewer, and how its seat moves as it slides across the chest.
    let chest = world.bones[thoracic];
    let chest_along = toward(chest.a, chest.b);
    let chest_across = Vec2 {
        x: -chest_along.y,
        y: chest_along.x,
    };
    let shoulder_t = segment_t(at(joints.square_shoulder()), chest.a, chest.b);
    let forward = joints.chest_forward();
    let forward = Vec2 {
        x: forward.0,
        y: -forward.1,
    };
    let shoulder_slide = Vec2 {
        x: dot(forward, chest_along),
        y: dot(forward, chest_across),
    };
    let mut shoulder_seats = [Vec2::default(); 2];
    // How a hip's seat moves along the pelvis as the pelvis turns, for a
    // fighter whose stance turns it (`profile::Pose::hip_turn`): forward
    // along the pelvis as it stands, as a shoulder slides across the chest.
    // In the square stance the hips stay where they were built.
    let hip_slide = stance.is_boxers().then(|| {
        let bone = world.bones[pelvis];
        let along = toward(bone.a, bone.b);
        let across = Vec2 {
            x: -along.y,
            y: along.x,
        };
        let forward = profile::leaned((1.0, 0.0), joints.leans[0]);
        let forward = Vec2 {
            x: forward.0,
            y: -forward.1,
        };
        Vec2 {
            x: dot(forward, along),
            y: dot(forward, across),
        }
    });
    let mut hip_seats = [Vec2::default(); 2];
    for side in Side::BOTH {
        let s = side.index();
        let (arm, leg) = (arm_of(side), leg_of(side));
        let shoulder = join(
            world,
            (thoracic, shoulder_t),
            (upper_arms[s], 0.0),
            Hinge::Shoulder(side),
            arm,
        );
        seat(world, shoulder, at(joints.shoulder[s]));
        shoulder_seats[s] = world.bone_joints[shoulder].seat;
        put(Hinge::Shoulder(side), shoulder);
        put(
            Hinge::Elbow(side),
            join(
                world,
                (upper_arms[s], 1.0),
                (forearms[s], 0.0),
                Hinge::Elbow(side),
                arm,
            ),
        );
        put(
            Hinge::Wrist(side),
            join(
                world,
                (forearms[s], 1.0),
                (hands[s], 0.0),
                Hinge::Wrist(side),
                arm,
            ),
        );
        let hip = join(
            world,
            (pelvis, 1.0),
            (thighs[s], 0.0),
            Hinge::Hip(side),
            leg,
        );
        seat(world, hip, at(joints.hip[s]));
        hip_seats[s] = world.bone_joints[hip].seat;
        put(Hinge::Hip(side), hip);
        put(
            Hinge::Knee(side),
            join(
                world,
                (thighs[s], 1.0),
                (shins[s], 0.0),
                Hinge::Knee(side),
                leg,
            ),
        );
        // The ankle turns about a point on the foot's bone, between its
        // heel and its ball.
        let foot = world.bones[feet[s]];
        let ankle_t = segment_t(at(joints.ankle[s]), foot.a, foot.b);
        put(
            Hinge::Ankle(side),
            join(
                world,
                (shins[s], 1.0),
                (feet[s], ankle_t),
                Hinge::Ankle(side),
                leg,
            ),
        );
        if whole_feet {
            // The toes are fixed on the foot and only bend on it (`feet.rs`).
            world.fix_bone(
                toe_bones[s],
                feet[s],
                false,
                (-feet::TOES_UP, feet::TOES_DOWN),
            );
        }
    }

    // The bones each sheet's flesh keeps its place on: the ribs move with
    // the chest's spine and are left out.
    let sheet_bones: Vec<Vec<usize>> = parts_of(&materials)
        .iter()
        .map(|&part| match part {
            Part::Shoulder(side) => girdle
                .iter()
                .map(|girdle| girdle.blades[side.index()])
                .collect(),
            Part::UpperArm(side) => vec![upper_arms[side.index()]],
            Part::Forearm(side) => vec![forearms[side.index()], hands[side.index()]],
            Part::Thigh(side) => vec![thighs[side.index()]],
            Part::Shin(side) => vec![shins[side.index()]],
            Part::Foot(side) if whole_feet => {
                vec![feet[side.index()], toe_bones[side.index()]]
            }
            Part::Foot(side) => vec![feet[side.index()]],
            Part::Trunk => std::iter::once(pelvis)
                .chain(back.iter().copied())
                .chain([cervical, skull])
                .collect(),
        })
        .collect();
    let rig = Rig {
        pelvis,
        lumbar,
        thoracic,
        cervical,
        skull,
        spine: fighter_spine,
        rib_cage,
        girdle,
        chest_marks: materials.fighter_spine.then(|| {
            let on = |bone: usize, place: Vec2| {
                let bone = world.bones[bone];
                stance::bone_frame(bone.a, bone.b, place)
            };
            [
                on(back[spine::LUMBAR], waist),
                on(back[spine::BONES - 1], short_of(waist, neck)),
            ]
        }),
        upper_arms,
        forearms,
        hands,
        thighs,
        shins,
        feet,
        toes: whole_feet.then_some(toe_bones),
        hinges,
        shoulder_seats,
        shoulder_slide,
        hip_seats,
        hip_slide,
        stance,
        stand: frame.point(0.0, 1.0),
        height: frame.height,
    };
    (rig, sheet_bones, sheet_of_bone)
}

/// Weighs each sheet of flesh so that with its bones it weighs its part's
/// share of the body (`part_mass_share`): the tissue's own weights, worked
/// out from how thick the figure is (`tissue.rs`), keep their spread within
/// a part, and the part as a whole weighs what a man's does. How a limb
/// swings and what a blow moves depend on it.
fn weigh_parts(world: &mut World, rig: &Rig, sheet_of_bone: &[usize]) {
    // The ribs stand for a whole chest's.
    for (bone, kilograms) in [(rig.lumbar, 0.5), (rig.thoracic, 0.6), (rig.cervical, 0.15)] {
        world.bones[bone].mass = kilograms / KG_PER_MASS;
    }
    // A back of vertebrae weighs what the rods do.
    if let Some(spine) = rig.spine {
        for (level, &bone) in spine.bones.iter().enumerate() {
            let kilograms = if level < spine::LUMBAR {
                0.5 / spine::LUMBAR as f64
            } else {
                0.6 * spine::THORACIC_SHARES[level - spine::LUMBAR]
            };
            world.bones[bone].mass = kilograms / KG_PER_MASS;
        }
    }
    if let Some(cage) = &rig.rib_cage {
        world.weigh_rib_cage(cage);
    }
    if let Some(girdle) = &rig.girdle {
        for side in 0..2 {
            world.bones[girdle.blades[side]].mass = shoulders::BLADE_KG / KG_PER_MASS;
            world.bones[girdle.collarbones[side]].mass = shoulders::COLLARBONE_KG / KG_PER_MASS;
        }
    }
    // A foot's bone and its toes' weigh together what a stiff foot's one
    // bone does.
    if let Some(toes) = rig.toes {
        for side in 0..2 {
            let whole = world.bones[rig.feet[side]].mass;
            world.bones[toes[side]].mass = whole * feet::TOES_SHARE;
            world.bones[rig.feet[side]].mass = whole * (1.0 - feet::TOES_SHARE);
        }
    }
    for (sheet, &part) in Part::BY_SHEET.iter().enumerate() {
        let bones: f64 = world
            .bones
            .iter()
            .zip(sheet_of_bone)
            .filter(|&(_, &of)| of == sheet)
            .map(|(bone, _)| bone.mass)
            .sum();
        let flesh: f64 = world
            .points
            .iter()
            .filter(|point| point.sheet as usize == sheet)
            .map(|point| point.mass)
            .sum();
        let wanted = tissue::BODY_MASS_KG * part_mass_share(part) / KG_PER_MASS - bones;
        if flesh <= EPSILON || wanted <= 0.0 {
            continue;
        }
        let scale = wanted / flesh;
        for point in &mut world.points {
            if point.sheet as usize == sheet {
                point.mass *= scale;
            }
        }
    }
}

/// Where each of two side-view fighters stands, the viewer's left one
/// first: `spacing` body heights between their hips, about the world's
/// middle, at the scenarios' size, on the scenarios' floor
/// (`crate::world_frame`).
pub fn side_fighter_frames_at(spacing: f64) -> [BodyFrame; 2] {
    let frame = crate::world_frame();
    let middle = crate::scenarios::SCENARIO_WIDTH * 0.5;
    let half = spacing * frame.height * 0.5;
    [middle - half, middle + half].map(|x| BodyFrame {
        origin: Vec2 {
            x,
            y: frame.origin.y,
        },
        height: frame.height,
    })
}

/// How far apart two side-view fighters' hips stand at the start, in body
/// heights: out of reach of each other's fists, a step away from landing
/// one.
pub const SIDE_FIGHTER_SPACING: f64 = 0.78;

/// Two side-view fighters facing each other, the viewer's left one first,
/// each moved by the movement AI (`ai_fighters.rs`): one fighter built where
/// the scenarios stand a body and moved to its place, and its mirror image
/// opposite it, so the two are solved alike. The one fighter is built the
/// first time these settings are asked for, and kept: a fight after that
/// begins in about a millisecond.
pub fn create_side_fighters(materials: Materials) -> World {
    create_side_fighters_at(materials, SIDE_FIGHTER_SPACING)
}

/// Two side-view fighters as [`create_side_fighters`] builds them, `spacing`
/// body heights apart: from `materials`, with the settings of the body their
/// AI learned on (`ai_fighters::built_in_body`) and then those the tools were
/// given (`scenarios::use_settings`) laid over it.
pub fn create_side_fighters_at(materials: Materials, spacing: f64) -> World {
    let mut settings = super::ai_fighters::built_in_body();
    settings.extend(crate::scenarios::settings_given());
    create_side_fighters_with(materials, spacing, &settings)
}

/// Two side-view fighters as [`create_side_fighters_at`] builds them, on the
/// body `settings` describe (`NAME=VALUE`, as `--set` takes them) in place of
/// the AI's own.
pub fn create_side_fighters_with(
    mut materials: Materials,
    spacing: f64,
    settings: &[(String, String)],
) -> World {
    crate::apply_settings(&mut materials, settings).expect("settings checked as given");
    let mut world = side_fighters_from(kept_side_fighter(materials), spacing);
    world.hand_fighters_to(super::ai_fighters::trained_ai());
    world
}

/// How far before a lone boxer the fighter it boxes would stand, in body
/// heights: a step out of reach.
const SHADOW_AHEAD: f64 = 0.8;

/// One side-view fighter alone, the very one that fights in the game
/// ([`create_side_fighters`]), moved by the same AI, standing where the
/// scenarios stand a body: the sandbox's boxer. Nobody stands before it, and
/// the AI has only ever practised against somebody, so it boxes its shadow: it
/// sees another fighter in its stance `SHADOW_AHEAD` before it, where nothing
/// is.
pub fn create_lone_boxer(materials: Materials) -> World {
    lone_boxer_on(materials, crate::scenarios::settings_given())
}

/// [`create_lone_boxer`] with the settings `changed` laid over his body.
pub(super) fn lone_boxer_on(mut materials: Materials, changed: Vec<(String, String)>) -> World {
    let mut settings = super::ai_fighters::built_in_body();
    settings.extend(changed);
    crate::apply_settings(&mut materials, &settings).expect("settings checked as given");
    let body = kept_side_fighter(materials);
    let pair = side_fighters_from(body, SHADOW_AHEAD);
    let shadow = super::one_ai::body_places(&pair, 0, 1);
    let mut world = body.clone();
    world.bodies[0].shadow = Some(shadow);
    world.hand_fighters_to(super::ai_fighters::trained_ai());
    world
}

/// The side-view fighter [`create_side_fighter_in`] builds from `materials`
/// where the scenarios stand a body, kept from the first time it was built
/// from them (`kept.rs`). Every fight's two fighters are made from it
/// ([`side_fighters_from`]), so that only the first fight has to wait while
/// it settles: the Fight page stood still for 0.6 s at every new fight on a
/// fast PC, and for 3 to 5 s with its processor slowed four times
/// (2026-12-22). Kept as one fighter rather than as the finished two, it
/// holds half the memory and serves fighters any distance apart.
fn kept_side_fighter(materials: Materials) -> &'static World {
    static FIGHTERS: KeptBodies<Materials> = KeptBodies::new();
    FIGHTERS.get(materials, || {
        create_side_fighter_in(crate::world_frame(), materials)
    })
}

/// Two side-view fighters made of `body`, one fighter built at
/// [`crate::world_frame`]: it moves to where the first stands and its mirror
/// image to where the second does, `spacing` body heights apart.
pub fn side_fighters_from(body: &World, spacing: f64) -> World {
    let built = crate::world_frame();
    let [left, right] = side_fighter_frames_at(spacing);
    let mut twin = body.mirrored(built.origin.x);
    twin.move_across(right.origin.x - built.origin.x);
    let mut world = body.clone();
    world.move_across(left.origin.x - built.origin.x);
    world.add_body(twin);
    world
}

#[cfg(test)]
mod tests {
    use super::super::ai_fighters::{built_in_body, tests::fighters_at};
    use super::*;
    use crate::simulation::on_all_cores::{all_in_order, in_order, say};
    use crate::simulation::side_fights::fastest_bone;

    /// One fighter as the game builds each of its two.
    fn fighter() -> World {
        let mut materials = Materials::default();
        crate::apply_settings(&mut materials, &built_in_body()).expect("the AI's own settings");
        kept_side_fighter(materials).clone()
    }

    /// The fighter weighs what a man does, part by part.
    #[test]
    fn a_fighter_weighs_what_a_man_does() {
        let world = fighter();
        let flesh: f64 = world.points.iter().map(|point| point.mass).sum();
        let bones: f64 = world.bones.iter().map(|bone| bone.mass).sum();
        let kilograms = (flesh + bones) * KG_PER_MASS;
        assert!(
            (kilograms - tissue::BODY_MASS_KG).abs() < 1.0,
            "the fighter weighs {kilograms:.1} kg"
        );
    }

    /// It settles in its stance as built: standing on its own feet it comes
    /// down as one as far as the flesh of its soles presses, no further, and
    /// from there no bone lies far from where it was built, its toes, built
    /// straight, bent flat onto the floor; nothing torn, and every joint within
    /// its range.
    #[test]
    fn a_fighter_rests_in_its_stance() {
        let world = fighter();
        let rig = world.bodies[0].fighter.clone().unwrap();
        let moved = |bone: &BoneSegment| {
            scale(
                add(subtract(bone.a, bone.home_a), subtract(bone.b, bone.home_b)),
                0.5,
            )
        };
        let drop = scale(
            rig.feet.iter().fold(Vec2::default(), |sum, &foot| {
                add(sum, moved(&world.bones[foot]))
            }),
            0.5,
        );
        // Each sole keeps `HEEL_PAD_LOADED` of its thickness, so it presses
        // the rest of it.
        let pressed = rig
            .feet
            .iter()
            .map(|&foot| world.bones[foot].sole * (1.0 / HEEL_PAD_LOADED - 1.0))
            .fold(0.0, f64::max);
        assert!(
            drop.y <= pressed + 2.0,
            "the fighter came down {:.1} px where its soles press {pressed:.1}",
            drop.y
        );
        for foot in rig.feet {
            let hold = world.foot_holds.iter().find(|hold| hold.bone == foot);
            let toes = hold.and_then(|hold| hold.toes).expect("its toes");
            let up = world.floor_y() - toes.round - world.toes_front(foot).y;
            assert!(
                up.abs() < 1.0,
                "the front of its boot rests {up:.1} px over the floor"
            );
        }
        let worst = world
            .bones
            .iter()
            .filter(|bone| bone.fixed == 0 || bone.part != BonePart::Foot)
            .map(|bone| {
                distance(subtract(bone.a, drop), bone.home_a)
                    .max(distance(subtract(bone.b, drop), bone.home_b))
            })
            .fold(0.0, f64::max);
        // Its hands, at the end of the trunk and the arms, rest a
        // centimetre and a half off at the most.
        assert!(
            worst < 6.0,
            "a bone rests {worst:.1} px from where it was built, from where its feet came down"
        );
        assert_eq!(world.stats.broken_bone_joints, 0, "a joint tore");
        assert!(
            world.springs.iter().all(|spring| !spring.broken),
            "flesh tore as the fighter settled"
        );
        for (index, joint) in world.bone_joints.iter().enumerate() {
            let turn = world.joint_turn(index).unwrap_or(0.0);
            assert!(
                turn > joint.min_angle - 0.02 && turn < joint.max_angle + 0.02,
                "joint {index} rests at {turn:.2}, outside {:.2}..{:.2}",
                joint.min_angle,
                joint.max_angle
            );
        }
    }

    /// A new fighter's flesh has come to rest on its bones: over another second on its
    /// skeleton standing still, none of it goes a twentieth of a pixel on. After 20 steps
    /// a fold of its skin was still to slip over, 2.6 px on; and settled on joints solved
    /// one by one, as it was until engine v0.42, all of it still swayed after 180.
    #[test]
    fn a_new_fighters_flesh_is_at_rest() {
        let mut world = fighter();
        let stood = world.points.clone();
        world.hold_skeletons_still(true);
        let dt = world.materials.fixed_dt;
        for _ in 0..60 {
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        let farthest = (world.points.iter().zip(&stood))
            .map(|(now, then)| distance(now.position, then.position))
            .fold(0.0, f64::max);
        assert!(farthest < 0.05, "a point of it went {farthest:.3} px on");
    }

    /// Prints how a new fighter rests: how far each bone lies from where it
    /// was built, and each joint's turn and torque
    /// (`cargo test --release --lib print_fighter_rest -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_fighter_rest() {
        let world = fighter();
        let px = |v: Vec2| format!("({:+.1}, {:+.1})", v.x, v.y);
        for (index, bone) in world.bones.iter().enumerate() {
            println!(
                "bone {index:2} {:10} {:?}: a {} b {}  mass {:.2} kg flesh {:.1}",
                bone.part.name(),
                bone.limb,
                px(subtract(bone.a, bone.home_a)),
                px(subtract(bone.b, bone.home_b)),
                bone.mass * KG_PER_MASS,
                bone.flesh,
            );
        }
        for (index, joint) in world.bone_joints.iter().enumerate() {
            println!(
                "joint {index:2} {}-{}: turn {:+.3} in {:+.2}..{:+.2}, aim {:+.3}, torque {:+.1} N m, slip {:.1} px",
                world.bones[joint.a].part.name(),
                world.bones[joint.b].part.name(),
                world.joint_turn(index).unwrap_or(0.0),
                joint.min_angle,
                joint.max_angle,
                joint.drive.aim,
                world.joint_torque(index),
                world.joint_slip(index).unwrap_or(-1.0),
            );
        }
        let mut sheets = vec![(0usize, 0.0f64); Part::BY_SHEET.len()];
        for point in &world.points {
            let sheet = &mut sheets[point.sheet as usize];
            sheet.0 += 1;
            sheet.1 += point.mass * KG_PER_MASS;
        }
        for (part, (points, kilograms)) in Part::BY_SHEET.iter().zip(sheets) {
            println!("{part:?}: {points} points, {kilograms:.2} kg of flesh");
        }
        println!(
            "{} points, {} springs, {} triangles, {} bones, {} joints",
            world.points.len(),
            world.springs.len(),
            world.triangles.len(),
            world.bones.len(),
            world.bone_joints.len()
        );
    }

    /// Shoves the first side-view fighter's trunk, back toward its rear foot
    /// and then forward over its lead foot, with growing impulses over a
    /// tenth of a second, a second after its AI took it, and prints for each
    /// whether it held where it stood, stepped (how far its feet went), or
    /// fell, whether it got up again, and what tore (`cargo test --release
    /// --lib print_fighter_shoves -- --ignored --nocapture`). People pushed in
    /// experiments take impulses of 12 to 56 N s, stepping above a threshold
    /// and holding below it (McGreavy et al. 2020). `RP_SHOVES=20,40` gives
    /// the impulses in newton seconds, `RP_SPACING` how far apart the two
    /// stand (1 body height if not), `RP_EVERY=10` prints every tenth step
    /// of each shove, and `RP_AIS` and `RP_SET` choose the AI and settings.
    #[test]
    #[ignore = "prints how hard a shove the AI's fighter stands; run with --ignored --nocapture"]
    fn print_fighter_shoves() {
        let impulses: Vec<f64> = std::env::var("RP_SHOVES")
            .unwrap_or_else(|_| "10,20,30,40,60,80,100,150,200".to_string())
            .split(',')
            .filter_map(|impulse| impulse.parse().ok())
            .collect();
        let every: Option<usize> = std::env::var("RP_EVERY")
            .ok()
            .and_then(|every| every.parse().ok());
        let spacing = std::env::var("RP_SPACING")
            .ok()
            .and_then(|spacing| spacing.parse().ok())
            .unwrap_or(1.0);
        let at: usize = std::env::var("RP_AT").map_or(120, |at| at.parse().expect("a step"));
        let base = fighters_at(spacing);
        let shoves: Vec<(&str, f64, f64)> = [("back", 1.0), ("forward", -1.0)]
            .iter()
            .flat_map(|&(name, way)| impulses.iter().map(move |&impulse| (name, way, impulse)))
            .collect();
        in_order(
            shoves.len(),
            |index| {
                let (name, way, impulse) = shoves[index];
                shove_told(base.clone(), name, way * impulse, at, every)
            },
            |_, told| print!("{told}"),
        );
    }

    /// What `print_fighter_shoves` prints of one shove of `newton_seconds`,
    /// back toward the rear foot (negative, forward), on `world`'s first
    /// fighter.
    fn shove_told(
        mut world: World,
        name: &str,
        newton_seconds: f64,
        at: usize,
        every: Option<usize>,
    ) -> String {
        let mut told = String::new();
        let dt = world.materials.fixed_dt;
        let cm = world.mm_per_px() * 0.1;
        let rig = world.bodies[0].fighter.clone().unwrap();
        play(&mut world, 0..at, &[]);
        let feet_home = rig.feet.map(|foot| world.bones[foot].b.x);
        let (mut farthest_foot, mut fell, mut up_after) = (0.0_f64, false, None);
        let shove = [(at, 0, Move::Shoved(newton_seconds.round() as i32))];
        for step in at..at + (6.0 / dt).round() as usize {
            play(&mut world, step..step + 1, &shove);
            let down = world.fighter_fallen(0);
            fell |= down;
            if fell && !down && up_after.is_none() {
                up_after = Some((step - at) as f64 * dt);
            }
            if !fell {
                for (home, &foot) in feet_home.iter().zip(&rig.feet) {
                    farthest_foot = farthest_foot.max((world.bones[foot].b.x - home).abs() * cm);
                }
            }
            if every.is_some_and(|every| step % every == 0) {
                say!(told, "    step {step:3}: {}", world.mover_line(0));
            }
        }
        let outcome = match (fell, up_after) {
            (true, Some(seconds)) => format!("fell, up again {seconds:.1} s after the shove"),
            (true, None) => "fell, still down 6 s after the shove".to_string(),
            (false, _) if farthest_foot >= 3.0 => format!("stepped {farthest_foot:.0} cm"),
            _ => "held".to_string(),
        };
        say!(
            told,
            "shoved {name} with {:3.0} N s: {outcome}; torn joints {}, skin {}, muscle {}, bones broken {}",
            newton_seconds.abs(),
            world.stats.broken_bone_joints,
            world.stats.broken_skin,
            world.stats.broken_muscle,
            world.stats.fractured_bones,
        );
        told
    }

    /// Prints how one fighter settles under its weight as it is built, every
    /// `RP_EVERY` steps (default 5): how far its hips have moved, how high its
    /// head is, and where each foot's heel and ball stand (`cargo test
    /// --release --lib print_fighter_settling -- --ignored --nocapture`).
    #[test]
    #[ignore = "prints how a new fighter settles; run with --ignored --nocapture"]
    fn print_fighter_settling() {
        let every: usize = std::env::var("RP_EVERY")
            .ok()
            .and_then(|every| every.parse().ok())
            .unwrap_or(5)
            .max(1);
        let frame = crate::world_frame();
        let mut world =
            unsettled_side_fighter_in(frame, fighters_at(SIDE_FIGHTER_SPACING).materials);
        let cm = world.mm_per_px() * 0.1;
        settle_side_fighter(&mut world, frame, |world, step| {
            if step % every != 0 {
                return;
            }
            let Some(rig) = world.bodies[0].fighter.as_ref() else {
                return;
            };
            let skull = world.bones[rig.skull];
            let pelvis = world.bones[rig.pelvis];
            let mut feet = String::new();
            for (name, &foot) in ["lead", "rear"].iter().zip(&rig.feet) {
                let bone = world.bones[foot];
                let Some(hold) = world.foot_holds.iter().find(|hold| hold.bone == foot) else {
                    continue;
                };
                feet.push_str(&format!(
                    "; {name} heel {:+.1} ball {:+.1} cm up{}{}, slid {:+.1} cm",
                    (world.floor_y() - bone.a.y) * cm,
                    (world.floor_y() - bone.b.y) * cm,
                    if hold.lifted[0] { " heel off" } else { "" },
                    if hold.lifted[1] { " ball off" } else { "" },
                    (bone.b.x - bone.home_b.x) * cm,
                ));
            }
            println!(
                "settle step {step:3}: hips {:+5.1} cm across {:+5.1} cm down, head {:3.0} cm up{feet}",
                (pelvis.b.x - pelvis.home_b.x) * cm,
                (pelvis.b.y - pelvis.home_b.y) * cm,
                (world.floor_y() - lerp(skull.a, skull.b, 0.5).y) * cm,
            );
        });
    }

    /// Plays the steps `steps` of `world`, the fighters making the moves
    /// `moves` gives them: each a step, a fighter, and its move. Returns the
    /// fastest an end of any bone moved in a step, in metres a second.
    fn play(
        world: &mut World,
        steps: std::ops::Range<usize>,
        moves: &[(usize, usize, Move)],
    ) -> f64 {
        let dt = world.materials.fixed_dt;
        let mut fastest = 0.0_f64;
        for step in steps {
            let mut input = InputState::default();
            for (slot, &(_, body, made)) in moves.iter().filter(|made| made.0 == step).enumerate() {
                input.moves[slot] = Some((body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            fastest = fastest.max(fastest_bone(world, dt));
        }
        fastest
    }

    /// How many points of body `body` a blow has reddened or bruised: of its
    /// head and trunk, and of its arms.
    fn reddened(world: &World, body: u8) -> [usize; 2] {
        let mut reddened = [0; 2];
        for point in world.points.iter().filter(|point| point.body == body) {
            if point.flush > 0.01 || point.contusion > 0.01 {
                reddened[usize::from(arm_of_sheet(point.sheet).is_some())] += 1;
            }
        }
        reddened
    }

    /// `cargo test --release --lib print_reddened_faces -- --ignored
    /// --nocapture`: how red and bruised random fights (`RP_FIGHTS`, 24, from
    /// `RP_FIRST`, 1) leave the heads, on several settings side by side
    /// (`RP_SIDES`, `;` between them; the game's fighters and two joint by joint if
    /// not): for each second counted punches on heads, how many points of a
    /// head are red, and how deep the bruises go; and the arms' strength left.
    #[test]
    #[ignore = "prints how red fights leave the heads; run with --ignored --nocapture"]
    fn print_reddened_faces() {
        let number = |name: &str, otherwise: usize| -> usize {
            std::env::var(name).map_or(otherwise, |value| value.parse().expect("a number"))
        };
        let (fights, first) = (number("RP_FIGHTS", 24), number("RP_FIRST", 1));
        let sides = std::env::var("RP_SIDES")
            .unwrap_or_else(|_| "one_skeleton=true;one_skeleton=false".into());
        for side in sides.split(';') {
            let changed = crate::parse_settings(&[side.to_string()]).expect("RP_SIDES's settings");
            let stood = super::super::many_falls::fighters_on(&changed, SIDE_FIGHTER_SPACING);
            let settled = [0, 1].map(|body| reddened(&stood, body)[0]);
            let played = all_in_order(fights, |index| {
                let mut world = stood.clone();
                let mut moves = super::super::side_fights::RandomMoves::new((first + index) as u64);
                let dt = world.materials.fixed_dt;
                let (mut punches, mut fast) = (0, 0.0);
                for _ in 0..1200 {
                    let mut input = InputState::default();
                    for (body, made) in moves.next_step().into_iter().enumerate() {
                        input.moves[body] = made.map(|made| (body, made));
                    }
                    world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                    for punch in world.landed_punches() {
                        if punch.struck == Struck::Head {
                            punches += 1;
                            fast += punch.speed;
                        }
                    }
                }
                let red = [0, 1].map(|body| reddened(&world, body)[0]);
                let deep: f64 = (world.points.iter())
                    .filter(|point| arm_of_sheet(point.sheet).is_none())
                    .map(|point| point.contusion)
                    .sum();
                let arms =
                    [0, 1].map(|body| world.fighter_stamina(body).map_or(1.0, |left| left.both()));
                (punches, fast, red, deep, arms)
            });
            let punches: usize = played.iter().map(|fight| fight.0).sum();
            let fast: f64 = played.iter().map(|fight| fight.1).sum();
            let red: usize = (played.iter())
                .map(|fight| {
                    (0..2)
                        .map(|body| fight.2[body] - settled[body].min(fight.2[body]))
                        .sum::<usize>()
                })
                .sum();
            let deep: f64 = played.iter().map(|fight| fight.3).sum();
            let arms: f64 = played
                .iter()
                .map(|fight| fight.4[0] + fight.4[1])
                .sum::<f64>()
                / (2 * fights) as f64;
            println!(
                "{side}: {fights} fights, {punches} punches on heads at {:.2} m/s; {red} points of heads and trunks red at the end ({:.2} a punch), bruised by {deep:.1} in all ({:.3} a punch); arms with {arms:.3} of their strength",
                fast / punches.max(1) as f64,
                red as f64 / punches.max(1) as f64,
                deep / punches.max(1) as f64
            );
        }
    }

    /// Crosses thrown from near to nearly as far as a cross reaches go past the
    /// other fighter's hands, held before its face, and land on its head, and
    /// tear nothing. Many are judged together (2026-12-23): every one leaves
    /// the arms alone, and is counted once or not at all; most land on the head,
    /// and some redden the face. (One may dip onto the chest under it: one in
    /// twenty-four does, moved by the AI of the fighters with shoulder blades.)
    /// One cross from one distance, as thrown
    /// here before, landed and left red or did not by chance after any change;
    /// and of eight, two or three reddened the face on the bodies before engine
    /// v0.35 and none on its, whose fights leave as many red places for each
    /// punch on the head, 2.8 against 2.5 (`print_reddened_faces`): so
    /// twenty-four are thrown.
    #[test]
    fn a_punch_goes_past_the_other_fighters_hands() {
        const CROSSES: usize = 24;
        let thrown = all_in_order(CROSSES, |at| {
            let from = 0.47 + 0.004 * at as f64;
            let mut world = fighters_at(from);
            // (Settling as it was built left a few points of it a little red.)
            let settled = reddened(&world, 1);
            let mut landed = Vec::new();
            for step in 0..110 {
                play(&mut world, step..step + 1, &[(70, 0, Move::Cross)]);
                landed.extend_from_slice(world.landed_punches());
            }
            let now = reddened(&world, 1);
            let red = [0, 1].map(|part: usize| now[part] - settled[part]);
            let hurt = torn_so_far(&world) + world.stats.fractured_bones;
            (from, landed, red, hurt)
        });
        for (from, landed, [head, arms], hurt) in &thrown {
            let how: Vec<String> = landed
                .iter()
                .map(|punch| {
                    format!(
                        "{:?} {:.1} m/s {:.1} kg",
                        punch.struck, punch.speed, punch.weight
                    )
                })
                .collect();
            println!(
                "from {from:.2}: landed {how:?}, reddened {head} points of the head and trunk and {arms} of the arms, tore {hurt}"
            );
        }
        let (mut hits, mut reds) = (0, 0);
        for (from, landed, [head, arms], hurt) in &thrown {
            assert_eq!(*arms, 0, "a cross from {from:.2} reddened the arms");
            assert_eq!(
                *hurt, 0,
                "a cross from {from:.2} past open hands tore or broke something"
            );
            match landed[..] {
                [] => {}
                [LandedPunch {
                    on: 1,
                    struck: Struck::Head,
                    ..
                }] => {
                    hits += 1;
                    reds += usize::from(*head > 0);
                }
                [LandedPunch {
                    on: 1,
                    struck: Struck::Body,
                    ..
                }] => {}
                _ => panic!("a cross from {from:.2} was reported as {landed:?}"),
            }
        }
        assert!(
            4 * hits >= 3 * CROSSES,
            "{hits} of {CROSSES} crosses landed on the head"
        );
        assert!(reds >= 1, "not one of {hits} crosses reddened the head");
    }

    /// What a game can see of the fighters (`sight.rs`): a cross is seen on
    /// its way out, then reported landed once, on the head, at the speed it
    /// landed, and is over once its fist is back; a step in is seen as one.
    #[test]
    fn what_is_seen_of_punches_and_steps() {
        // From where a cross reaches, and from where a step in has room.
        let watch = |from: f64, made: Move, steps: usize, at: usize| {
            let mut world = create_side_fighters_at(Materials::default(), from);
            let (mut landed, mut seen) = (Vec::new(), None);
            for step in 0..70 + steps {
                play(&mut world, step..step + 1, &[(70, 0, made)]);
                landed.extend_from_slice(world.landed_punches());
                if step == 70 + at {
                    seen = Some([0, 1].map(|body| world.fighter_doing(body).unwrap()));
                }
            }
            (landed, seen.unwrap(), world.fighter_doing(0).unwrap())
        };

        let (landed, seen, after) = watch(0.54, Move::Cross, 90, 2);
        let punch = seen[0].punch.expect("the thrower was not seen punching");
        assert!(
            punch.kind == PunchKind::Cross && punch.going_out && !punch.landed,
            "two steps into a cross, the thrower was seen {punch:?}"
        );
        assert!(seen[1].punch.is_none() && after.punch.is_none());
        match landed[..] {
            [LandedPunch {
                by: 0,
                kind: PunchKind::Cross,
                on: 1,
                struck: Struck::Head,
                speed,
                weight,
                at,
            }] if (4.0..12.0).contains(&speed)
                && (0.5..5.0).contains(&weight)
                && (0.0..=1.0).contains(&at) => {}
            _ => panic!("a cross was reported as {landed:?}"),
        }

        let (landed, seen, _) = watch(0.58, Move::StepIn, 40, 15);
        let step = seen[0].step.expect("the fighter was not seen stepping");
        assert!(
            step.forward && (0.0..1.0).contains(&step.progress),
            "a quarter of a second into a step in, the fighter was seen {step:?}"
        );
        assert!(landed.is_empty() && seen[1].step.is_none());
    }

    /// A fighter shoved back, with room behind it, stays on its feet under a light shove
    /// and falls under one no step can catch, whenever it comes (people pushed in
    /// experiments hold below a threshold and step above it).
    #[test]
    fn a_shoved_fighter_stands_or_falls() {
        let (base, width) = many_falls::with_room(create_side_fighters(Materials::default()));
        let whens = [60, 85, 110, 135];
        let falls = |newton_seconds: i32| -> Vec<bool> {
            all_in_order(whens.len(), |at| {
                let mut world = base.clone();
                (0..whens[at] + 100).any(|step| {
                    let mut input = InputState::default();
                    if step == whens[at] {
                        input.moves[0] = Some((0, Move::Shoved(newton_seconds)));
                    }
                    world.step(world.materials.fixed_dt, &input, width);
                    world.fighter_fallen(0)
                })
            })
        };
        assert_eq!(falls(20), [false; 4], "a shove of 20 N s knocked it over");
        assert_eq!(falls(200), [true; 4], "a shove of 200 N s left it standing");
    }

    /// Random fights leave the fighters whole: six fights of twenty seconds
    /// (`cargo test --release --lib random_fights_leave -- --ignored`;
    /// `verify.ps1 -Deep` runs it). `print_random_fights` prints what each
    /// did. The AI's fighters pass it since they have a whole rib cage
    /// (`rib_cage.rs`), tearing 4 fibres, as the hand-written fighters did:
    /// with the four loose ribs before it, a hard punch of their own that met
    /// nothing tore muscle inside their own chest, 39 fibres in the six
    /// fights.
    #[test]
    #[ignore]
    fn random_fights_leave_the_fighters_whole() {
        // The six fights, each watched and played as the scenario tool plays
        // it, on all cores; judged in order on this thread.
        let played = all_in_order(6, |index| {
            let seed = index as u64 + 1;
            let mut told = String::new();
            let seen = random_fight_watched(seed, 20.0, None, None, &mut told);
            (
                seen,
                play_side_fight(seed, 20.0, Materials::default()),
                told,
            )
        });
        let mut fibres = 0;
        for (index, (seen, fight, told)) in played.into_iter().enumerate() {
            let seed = index + 1;
            print!("{told}");
            let stats = seen.world.stats;
            assert_eq!(
                (
                    stats.broken_bone_joints,
                    stats.bone_joint_subluxations,
                    stats.fractured_bones
                ),
                (0, 0, 0),
                "fight {seed} tore or put out a joint, or broke a bone"
            );
            assert!(
                seen.fastest < 20.0,
                "fight {seed} moved a bone at {:.1} m/s",
                seen.fastest
            );
            fibres += stats.broken_skin + stats.broken_muscle;
            // No bone shows through whole skin (`skin_hold.rs`): before the
            // skin held a fighter's bones in, bone showed in fights 1, 3,
            // and 4 as punches landed.
            assert_eq!(
                fight.bone_shown,
                [0, 0],
                "in fight {seed}, bone showed through whole skin on that many steps, left and right"
            );
        }
        assert!(
            fibres <= 4,
            "six random fights tore {fibres} fibres of skin and muscle"
        );
    }

    /// A random fight played, and what was seen of it.
    struct FightSeen {
        world: World,
        /// How far apart the fighters' hips were, in metres, on each step
        /// that tore something or put a joint out, and how many things it
        /// tore; the first entry is the nearest they came, and tore nothing.
        tears: Vec<(f64, i32)>,
        /// Each move made: the frame, the fighter, and the move.
        moves: Vec<(usize, usize, Move)>,
        /// The fastest an end of any bone moved in a step, in metres a
        /// second.
        fastest: f64,
        /// What each fighter's feet did on the floor while it stood on them
        /// (`FeetOnFloor`).
        feet: [FeetOnFloor; 2],
    }

    /// How far apart two fighters' hips are, in metres.
    fn hips_apart(world: &World) -> f64 {
        let hips = |body: usize| {
            let rig = world.bodies[body].fighter.as_ref().unwrap();
            let pelvis = world.bones[rig.pelvis];
            (pelvis.a.x + pelvis.b.x) * 0.5
        };
        (hips(1) - hips(0)).abs() * world.mm_per_px() * 0.001
    }

    /// Everything a fight has torn or put out of joint so far.
    fn torn_so_far(world: &World) -> i32 {
        world.stats.broken_skin
            + world.stats.broken_muscle
            + world.stats.broken_bone_joints
            + world.stats.bone_joint_subluxations
    }

    /// The scenario tool's random side-view fights (`play_side_fight`) are
    /// this module's, step for step: fight 15 played both ways ends with the
    /// same fighters still down, the same skin torn, the same fastest bone,
    /// and the feet having done the same on the floor, to the last bit.
    #[test]
    fn the_scenario_tools_random_fights_are_the_tests() {
        let fight = play_side_fight(15, 20.0, Materials::default());
        let mut told = String::new();
        let seen = random_fight_watched(15, 20.0, None, None, &mut told);
        print!("{told}");
        assert_eq!(fight.fastest, seen.fastest);
        assert_eq!(fight.feet, seen.feet);
        for body in 0..2 {
            assert_eq!(
                fight.downs[body] > fight.got_up[body],
                seen.world.fighter_fallen(body)
            );
            assert_eq!(
                fight.skin_torn[body],
                seen.world.body_state(body).unwrap().skin_tears
            );
        }
    }

    /// A random fight as [`random_fight`] plays it, with what was seen of
    /// it. With `flung`, a speed in metres a second, it stops at the first
    /// step that moves a bone's end faster than that, plays that step again
    /// from where it began with that bone traced, and prints what each phase
    /// of the step did to it. With `followed`, some frames and some bones,
    /// it prints what each phase of each of those frames did to each of
    /// those bones, and which limbs pressed on them. What it prints goes
    /// into `told`, for the fight to be printed whole beside others
    /// (`on_all_cores`).
    fn random_fight_watched(
        seed: u64,
        seconds: f64,
        flung: Option<f64>,
        followed: Option<(std::ops::RangeInclusive<usize>, Vec<usize>)>,
        told: &mut String,
    ) -> FightSeen {
        let mut world = fighters_at(SIDE_FIGHTER_SPACING);
        world.keep_journal();
        let dt = world.materials.fixed_dt;
        let mut tears = vec![(hips_apart(&world), 0)];
        let mut moves = Vec::new();
        let mut fastest = 0.0_f64;
        // The same moves `play_side_fight` and the scenario tool's
        // `--side-fights` draw for this seed (`side_fights.rs`).
        let mut random = RandomMoves::new(seed);
        let mut feet = FeetWatch::default();
        let steps = (seconds / dt) as usize;
        for frame in 0..steps {
            let mut input = InputState::default();
            for (body, made) in random.next_step().into_iter().enumerate() {
                let Some(made) = made else {
                    continue;
                };
                input.moves[body] = Some((body, made));
                moves.push((frame + 1, body, made));
            }
            let before = flung.map(|_| world.clone());
            let torn = torn_so_far(&world);
            let broken = world.stats.fractured_bones;
            let follows = followed
                .as_ref()
                .filter(|(frames, _)| frames.contains(&(frame + 1)));
            if let Some((_, bones)) = follows {
                let traced: Vec<Traced> = bones.iter().map(|&bone| Traced::Bone(bone)).collect();
                world.trace(&traced);
            }
            feet.before_step(&world);
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            feet.after_step(&world);
            // `RP_BREAKS=1` prints what each fighter was doing as a bone broke.
            if world.stats.fractured_bones > broken && std::env::var("RP_BREAKS").is_ok() {
                say!(
                    told,
                    "    frame {}: a bone broke
      fighter 0: {}
      fighter 1: {}",
                    frame + 1,
                    world.mover_line(0),
                    world.mover_line(1)
                );
            }
            if let Some((_, bones)) = follows {
                say!(
                    told,
                    "    frame {}: moves {:?}",
                    frame + 1,
                    &input.moves[..2]
                );
                // Where each fighter's head and hips are, and what it is
                // doing.
                for body in 0..2 {
                    let rig = world.bodies[body].fighter.as_ref().unwrap();
                    let (skull, pelvis) = (world.bones[rig.skull], world.bones[rig.pelvis]);
                    let head = lerp(skull.a, skull.b, 0.5);
                    say!(
                        told,
                        "      fighter {body}: head ({:.0}, {:.0}), hips ({:.0}, {:.0}); {}",
                        head.x,
                        head.y,
                        pelvis.b.x,
                        pelvis.b.y,
                        world.mover_line(body),
                    );
                }
                for (target, &bone) in bones.iter().enumerate() {
                    let segment = world.bones[bone];
                    say!(told,
                        "      bone {bone} ({} of body {}, {:?}), {:?}, from ({:.0}, {:.0}) to ({:.0}, {:.0})",
                        segment.part.name(),
                        segment.body,
                        segment.limb,
                        world.stands(segment.body, segment.sheet),
                        segment.a.x,
                        segment.a.y,
                        segment.b.x,
                        segment.b.y,
                    );
                    for stage in world.traced_stages() {
                        let moved = hypot(stage.moved.x, stage.moved.y);
                        if stage.target == target && (moved > 1.0 || stage.turned.abs() > 0.02) {
                            say!(told,
                                "        {:>20} at {:.2}: moved it ({:+.1}, {:+.1}) px, turned it {:+.3} rad",
                                stage.phase, stage.time, stage.moved.x, stage.moved.y, stage.turned
                            );
                        }
                    }
                    let named = format!("bone {bone} (");
                    for line in world.traced_clashes() {
                        if line.contains(&named) && !line.ends_with(": 0 N") {
                            say!(told, "        {line}");
                        }
                    }
                }
                world.trace(&[]);
            }
            fastest = fastest.max(fastest_bone(&world, dt));
            // `RP_POSTURE=10` prints, every tenth frame, what each fighter is
            // doing.
            let every: Option<usize> = std::env::var("RP_POSTURE")
                .ok()
                .and_then(|frames| frames.parse().ok());
            if every.is_some_and(|every| (frame + 1) % every.max(1) == 0) && followed.is_none() {
                say!(
                    told,
                    "    frame {}:
      {}
      {}",
                    frame + 1,
                    world.mover_line(0),
                    world.mover_line(1),
                );
            }
            // The first entry keeps the nearest the fighters came.
            let apart = hips_apart(&world);
            tears[0].0 = tears[0].0.min(apart);
            if torn_so_far(&world) > torn {
                tears.push((apart, torn_so_far(&world) - torn));
            }
            let (Some(limit), Some(mut before)) = (flung, before) else {
                continue;
            };
            let metres = world.mm_per_px() * 0.001;
            let fastest = (0..world.bones.len())
                .map(|index| {
                    let (now, then) = (world.bones[index], before.bones[index]);
                    (
                        distance(now.a, then.a).max(distance(now.b, then.b)) / dt * metres,
                        index,
                    )
                })
                .max_by(|p, q| p.0.total_cmp(&q.0))
                .unwrap();
            if fastest.0 > limit {
                let bone = world.bones[fastest.1];
                say!(told,
                    "frame {}: bone {} ({} of body {}, {:?}) moved at {:.1} m/s; moves this step {:?}",
                    world.journal().map_or(0, |journal| journal.steps.len()),
                    fastest.1,
                    bone.part.name(),
                    bone.body,
                    bone.limb,
                    fastest.0,
                    input.moves
                );
                before.trace(&[Traced::Bone(fastest.1)]);
                before.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                // Which limbs pressed on each other in each substep.
                for line in before.traced_clashes() {
                    say!(told, "    {line}");
                }
                for stage in before.traced_stages() {
                    let moved = hypot(stage.moved.x, stage.moved.y);
                    if moved > 2.0 {
                        say!(
                            told,
                            "    {:>24}: moved it ({:+.1}, {:+.1}) px, turned it {:+.2} rad",
                            stage.phase,
                            stage.moved.x,
                            stage.moved.y,
                            stage.turned
                        );
                    }
                }
                break;
            }
        }
        FightSeen {
            world,
            tears,
            moves,
            fastest,
            feet: feet.fighters,
        }
    }

    /// Prints what random fights do to the fighters, and how long a step
    /// takes (`cargo test --release --lib print_random_fights -- --ignored
    /// --nocapture`). The fights play on all cores and print in order
    /// (`on_all_cores`), so a step's time is a fight's own while the others
    /// play beside it; `RP_THREADS=1` plays them one at a time, for a step's
    /// time alone.
    #[test]
    #[ignore]
    fn print_random_fights() {
        // `RP_SEED=3` plays that fight alone and prints everything its
        // journal kept up to the first joint that tore.
        let only: Option<u64> = std::env::var("RP_SEED")
            .ok()
            .and_then(|seed| seed.parse().ok());
        // `RP_FIGHTS=24` plays that many fights instead of six.
        let fights: u64 = std::env::var("RP_FIGHTS")
            .ok()
            .and_then(|fights| fights.parse().ok())
            .unwrap_or(6);
        let seeds: Vec<u64> = (1..=fights)
            .filter(|&seed| !only.is_some_and(|only| only != seed))
            .collect();
        // Each fighter's feet on the floor, summed over the fights.
        let mut feet = [FeetOnFloor::default(); 2];
        in_order(
            seeds.len(),
            |index| random_fight_told(seeds[index], only.is_some()),
            |_, (told, fought): (String, [FeetOnFloor; 2])| {
                print!("{told}");
                for (sum, fight) in feet.iter_mut().zip(&fought) {
                    sum.add(fight);
                }
            },
        );
        println!(
            "the feet on the floor while their fighters stood on them, over all {} fights:",
            seeds.len()
        );
        for (body, sum) in feet.iter().enumerate() {
            for line in sum.lines(seeds.len()) {
                println!("  fighter {body}'s {line}");
            }
        }
    }

    /// What `print_random_fights` prints of fight `seed`, played `alone`
    /// (`RP_SEED`) or among others, and what each fighter's feet did on the
    /// floor.
    fn random_fight_told(seed: u64, alone: bool) -> (String, [FeetOnFloor; 2]) {
        let mut told = String::new();
        let started = std::time::Instant::now();
        // `RP_SECONDS=30` plays each fight that long instead of 20 s.
        let seconds = std::env::var("RP_SECONDS")
            .ok()
            .and_then(|seconds| seconds.parse().ok())
            .unwrap_or(20.0);
        // `RP_FLUNG=30` stops at the first bone moved faster than 30 m/s
        // and prints which phase moved it.
        let flung = std::env::var("RP_FLUNG")
            .ok()
            .and_then(|speed| speed.parse().ok());
        let FightSeen {
            world,
            tears,
            moves,
            fastest,
            feet,
        } = random_fight_watched(seed, seconds, flung, None, &mut told);
        // `RP_WHY=8` with `RP_SEED` plays the fight again and follows,
        // through the eight frames up to the first thing torn or put
        // out, the bones it happened at: a joint's two bones, or the
        // bones a torn fibre's two ends are held to.
        let why: Option<usize> = std::env::var("RP_WHY")
            .ok()
            .and_then(|frames| frames.parse().ok());
        let first_hurt = world.journal().and_then(|journal| {
            journal.events.iter().find_map(|event| {
                let bones = match (event.kind, event.subject) {
                    (EventKind::JointSlipped | EventKind::JointTorn, Subject::Joint(joint)) => {
                        let joint = world.bone_joints.get(joint)?;
                        vec![joint.a, joint.b]
                    }
                    (EventKind::SkinTorn | EventKind::MuscleTorn, Subject::Spring(spring)) => {
                        let spring = world.springs.get(spring)?;
                        let mut bones: Vec<usize> = [spring.a, spring.b]
                            .iter()
                            .map(|&point| world.point_holds[point].posture.bones[0])
                            .collect();
                        bones.dedup();
                        bones
                    }
                    _ => return None,
                };
                Some((event.step as usize + 1, bones))
            })
        });
        if let (Some(frames), Some((hurt, bones)), true) = (why, first_hurt, alone) {
            say!(told, "  why the first thing tore, at frame {hurt}:");
            random_fight_watched(
                seed,
                hurt as f64 * world.materials.fixed_dt,
                None,
                Some((hurt.saturating_sub(frames)..=hurt, bones)),
                &mut told,
            );
        }
        let steps = seconds / world.materials.fixed_dt;
        say!(told,
            "seed {seed}: joints torn {}, slipped {}, bones broken {}, skin torn {}, muscle torn {}, bruises {}, {:.2} ms a step",
            world.stats.broken_bone_joints,
            world.stats.bone_joint_subluxations,
            world.stats.fractured_bones,
            world.stats.broken_skin,
            world.stats.broken_muscle,
            world.stats.contusion_events,
            started.elapsed().as_secs_f64() * 1000.0 / steps,
        );
        say!(told, "    the fastest a bone moved was {fastest:.1} m/s");
        // What each fighter's feet did on the floor while it stood on them.
        for (body, fighter_feet) in feet.iter().enumerate() {
            for line in fighter_feet.lines(1) {
                say!(told, "    fighter {body}'s {line}");
            }
        }
        // `RP_GESTURE=1` with `RP_SEED` writes the fight as a gesture the
        // app's capture mode plays (`--side --gesture`), to film it.
        if alone && std::env::var("RP_GESTURE").is_ok() {
            let keys: Vec<(usize, usize, Move)> = moves
                .iter()
                .map(|&(frame, body, made)| (frame - 1, body, made))
                .collect();
            let gesture = super::super::ai_fighters::tests::falls::gesture(&keys, steps as usize);
            say!(told, "    gesture: {gesture}");
        }
        // How hard each head was turned, and whether it was knocked out
        // (`knockout.rs`).
        for body in 0..2 {
            let (hardest, spin, changed) = world.hardest_head_spin(body).unwrap_or_default();
            let out = world.journal().and_then(|journal| {
                journal
                    .events
                    .iter()
                    .find(|event| {
                        event.kind == EventKind::KnockedOut
                            && world.bone_body(match event.subject {
                                Subject::Bone(bone) => bone,
                                _ => MISSING_BONE,
                            }) == body
                    })
                    .map(|event| event.step + 1)
            });
            say!(told,
                "    fighter {body}'s head was turned at up to {hardest:.0} rad/s2 and {spin:.1} rad/s, its turning changed by up to {changed:.1} rad/s within a blow{}{}",
                out.map_or(String::new(), |frame| format!(", knocked out at frame {frame}")),
                if world.fighter_fallen(body) && out.is_none() {
                    ", fallen"
                } else {
                    ""
                },
            );
        }
        // How near the fighters stood when things tore: they begin
        // `SIDE_FIGHTER_SPACING` apart.
        let within = |from: f64, to: f64| -> i32 {
            tears[1..]
                .iter()
                .filter(|(apart, _)| (from..to).contains(apart))
                .map(|(_, torn)| torn)
                .sum()
        };
        say!(told,
            "    hips {:.2} m apart to begin with, nearest {:.2} m; torn with the hips under 0.6 m apart {}, to 0.9 m {}, to 1.2 m {}, farther {}",
            hips_apart(&fighters_at(SIDE_FIGHTER_SPACING)),
            tears[0].0,
            within(0.0, 0.6),
            within(0.6, 0.9),
            within(0.9, 1.2),
            within(1.2, f64::INFINITY),
        );
        // What tore, slipped, or broke, from the journal.
        if let Some(journal) = world.journal() {
            let story = crate::inspect::story(&world, journal);
            if alone {
                let until = story
                    .iter()
                    .position(|line| {
                        ["joint torn", "skin torn", "muscle torn"]
                            .iter()
                            .any(|word| line.contains(word))
                    })
                    .map_or(story.len(), |at| at + 4);
                for line in &story[until.saturating_sub(40)..until.min(story.len())] {
                    say!(told, "    {line}");
                }
                // The moves made in the second and a half before the
                // first joint was put out or torn.
                let hurt = journal
                    .events
                    .iter()
                    .find(|event| {
                        matches!(
                            event.kind,
                            EventKind::JointSlipped
                                | EventKind::JointTorn
                                | EventKind::SkinTorn
                                | EventKind::MuscleTorn
                        )
                    })
                    .map_or(usize::MAX, |event| event.step as usize + 1);
                let lately = hurt.saturating_sub(90)..=hurt;
                for (frame, body, made) in &moves {
                    if lately.contains(frame) {
                        say!(told, "    frame {frame}: fighter {body} {made:?}");
                    }
                }
                // And the punches that landed or gave way in it.
                for event in &journal.events {
                    if event.kind == EventKind::PunchTurnedBack
                        && lately.contains(&(event.step as usize + 1))
                    {
                        say!(told,
                            "    frame {}: punch turned back, {:?} by {:?}, {:?} {:.1} (limit {:.1})",
                            event.step + 1,
                            event.subject,
                            event.by,
                            event.measure,
                            event.value,
                            event.limit
                        );
                    }
                }
                return (told, feet);
            }
            for line in story {
                if ["torn", "slipped", "broke", "came loose"]
                    .iter()
                    .any(|word| line.contains(word))
                {
                    say!(told, "    {}", line.trim());
                }
            }
        }
        (told, feet)
    }

    /// Where two texts first differ, with what stands around it in both.
    fn first_difference(a: &str, b: &str) -> Option<String> {
        let at =
            (0..a.len().max(b.len())).find(|&at| a.as_bytes().get(at) != b.as_bytes().get(at))?;
        let around = |text: &str| -> String {
            text.chars()
                .skip(at.saturating_sub(200))
                .take(260)
                .collect()
        };
        Some(format!("{}\n  against\n{}", around(a), around(b)))
    }

    /// A fight between fighters made from the kept one (`kept_side_fighter`),
    /// as every fight after a game's first is, is to the last bit a fight
    /// between fighters built afresh: everything the two worlds hold is the
    /// same as it begins and after punches have landed. Printed whole, two
    /// numbers that differ in their last bit read differently.
    #[test]
    fn fighters_from_the_kept_one_fight_as_ones_built_afresh() {
        // In reach of each other, once the AI has taken its fighters (a
        // second in).
        let spacing = 0.58;
        let made = [
            (70, 0, Move::Cross),
            (74, 1, Move::Jab),
            (110, 1, Move::Cross),
            (114, 0, Move::Jab),
            (140, 0, Move::StepOut),
            (150, 1, Move::Cross),
        ];
        let materials = Materials {
            // As the game plays them.
            reuse_soft_work: true,
            ..Materials::default()
        };
        // The first of these settings may have built the kept fighter.
        let _first = create_side_fighters_at(materials, spacing);
        let mut kept = create_side_fighters_at(materials, spacing);
        let body = create_side_fighter_in(crate::world_frame(), kept.materials);
        let mut fresh = side_fighters_from(&body, spacing);
        fresh.hand_fighters_to(super::super::ai_fighters::trained_ai());
        let alike = |kept: &World, fresh: &World, when: &str| {
            let differ = first_difference(&format!("{kept:?}"), &format!("{fresh:?}"));
            assert!(differ.is_none(), "{when}: {}", differ.unwrap());
        };
        alike(&kept, &fresh, "as the fight begins");
        let mut landed = 0;
        for step in 0..180 {
            for world in [&mut kept, &mut fresh] {
                play(world, step..step + 1, &made);
            }
            landed += kept.landed_punches().len();
        }
        assert!(landed > 0, "no punch landed");
        alike(&kept, &fresh, "after the fight");
    }

    /// Two fighters stand as mirror images of each other.
    #[test]
    fn two_fighters_face_each_other_as_mirror_images() {
        let world = create_side_fighters(Materials::default());
        assert_eq!(world.body_count(), 2);
        let middle = crate::scenarios::SCENARIO_WIDTH * 0.5;
        let half = world.points.len() / 2;
        for index in 0..half {
            let (a, b) = (world.points[index], world.points[index + half]);
            assert!(
                (a.position.x + b.position.x - 2.0 * middle).abs() < 1.0e-6
                    && (a.position.y - b.position.y).abs() < 1.0e-6,
                "point {index} and its twin are not mirror images"
            );
        }
    }
}
