//! A side-view fighter's back of vertebrae.
//!
//! A fighter's back was two rods, the lower back's and the chest's, bending
//! at the foot of the spine and at the waist alone. Bent as far forward as it
//! went, its outline ran as a straight ramp from the hips to the shoulders
//! with a corner at each end, however soft the flesh on it was
//! (`print_back_bend`, 2026-12-19): the flesh turned with the rods, 95 to
//! 112% as far as they did, and two rods have no curve to give it. The user
//! saw it on a film of the fighters ("the outside didn't even change ... it
//! feels like there is only one point where it bends") and asked for a spine
//! modelled as a real one.
//!
//! Here the back is the five lumbar vertebrae and the chest's twelve in
//! three blocks, the lowest three, the next three, and the upper six, whose
//! ribs are fixed to the breastbone, standing in a real back's double curve
//! (`profile::Joints::back_joints`). Each joint between
//! them turns within a real level's range and is held by a spring of its own,
//! its disc's and ligaments' (`LEVELS`). Long muscles turn the back, one
//! across the lower back and one across the chest's (`Region`), as the
//! erector spinae along it and the muscles of the belly in front of it do:
//! each pulls on the bones at its two ends, so that every joint between
//! carries the same turn, and the springs share the bend among them. A
//! person bends a stretch of their back, not one vertebra, and the musculo-
//! skeletal models in use move the lumbar spine so too (Christophy et al.
//! 2012's lumbar model shares one bend among its levels). A long muscle is a
//! `BoneJoint` that holds no bones together (`BoneJoint::muscle_only`), in
//! the place among the fighter's joints where the rods' joint was, so all
//! that aims, reads and tires a fighter's joints works on it as it did.
//!
//! The back is solved with the rest of the skeleton, all at once (`one_skeleton.rs`):
//! its springs and its long muscles reach it by the skeleton's file, which the
//! practice writes from what is here (`skeleton_export.rs`). Solved joint by joint, a
//! chain of light bones between two heavy ones gives like a rope, each joint's muscle
//! moving only the two bones it joins and the next undoing part of it: with two rods
//! the lower back pulled 80 N m where its aim asked for 243. Each vertebra moves with
//! its slice of the trunk's flesh as one piece (`sides.rs`). A long muscle that reaches
//! over a joint that no longer holds gives nothing (`World::spans_a_torn_joint`).

use super::*;

/// How many bones the lower back has, and how many blocks of vertebrae the
/// chest's spine.
pub(super) const LUMBAR: usize = 5;
pub(super) const THORACIC: usize = 3;
/// What share of the chest's spine's bone each of its blocks is, the lowest
/// first: by their vertebrae's heights (`profile::CHEST_BLOCKS_UP`).
pub(super) const THORACIC_SHARES: [f64; THORACIC] = [0.305, 0.245, 0.450];
/// The bones of a back of vertebrae, each with the joint under it.
pub(super) const BONES: usize = LUMBAR + THORACIC;

/// A joint of the back: how far it bends forward and back from standing
/// upright, in degrees, and how stiffly its disc and ligaments hold it, in
/// newton metres a radian.
pub(super) struct Level {
    pub(super) name: &'static str,
    pub(super) forward: f64,
    pub(super) back: f64,
    pub(super) stiffness: f64,
}

/// The back's joints from the sacrum up.
///
/// How far they bend: the lower back's forward as 11 men's did (Pearcy 1985,
/// doi:10.3109/17453678509154154: 9, 13, 12, 10 and 8 degrees), and back 25
/// in all, shared evenly (Wong et al. 2006, doi:10.1097/01.brs.0000199955.
/// 87517.82; Pearcy's bent back 16, others' 23 to 26). The chest's twelve
/// vertebrae bend 20 forward and 12 back in all (Narimani and Arjmand 2018,
/// doi:10.1016/j.jbiomech.2018.01.017), and the joint under them 3 and 2,
/// more of it low down than high up as Morita et al. 2014 measured
/// (doi:10.1007/s00586-013-3088-7: 2.6 and 1.6 a joint from T12 to T9, 1.5
/// and 0.9 above); a joint between two blocks bends for the half of each
/// block next to it, and the highest for all of the upper six, which bend 6
/// degrees in all (T1 to T5, Hajibozorgi and Arjmand 2016, doi:10.1016/
/// j.jbiomech.2015.09.003). Cut in two as well, the upper chest was a block
/// of three kilograms with both arms and the neck hanging on it, which a
/// fighter getting up on its hands shook loose (`self_harm::print_self_harm`,
/// pairs, seed 13, 2026-12-19).
///
/// How stiff they are: a relaxed man's lower back resists bending forward by
/// 0.34, 0.65, 1.28 and 2.36 N m a degree over the four quarters of its range
/// (Watt et al. 2022, doi:10.1007/s11517-022-02609-w), 66 N m a radian on
/// average, which these springs give in all, each as much softer as its
/// joint bends further, so that all come to the ends of their ranges
/// together. The chest's are held about as firmly as the lower back's, 120
/// in all, firmer than a relaxed chest's joints (2.3 to 8.2 N m a degree each
/// with the ribs on, Sis et al. 2016, about 45 in all), since the rib cage
/// also keeps the blocks from sliding across each other, which nothing else
/// here does.
pub(super) const LEVELS: [Level; BONES] = [
    level("L5-S1", 9.0, 5.0, 423.0),
    level("L4-L5", 13.0, 5.0, 292.0),
    level("L3-L4", 12.0, 5.0, 317.0),
    level("L2-L3", 10.0, 5.0, 380.0),
    level("L1-L2", 8.0, 5.0, 475.0),
    level("T12-L1", 5.6, 3.6, 680.0),
    level("T9-T10", 6.7, 4.1, 308.0),
    level("T6-T7", 10.5, 6.3, 197.0),
];

const fn level(name: &'static str, forward: f64, back: f64, stiffness: f64) -> Level {
    Level {
        name,
        forward,
        back,
        stiffness,
    }
}

/// What the back's bones are called in read-outs, from the sacrum up.
const BONE_NAMES: [&str; BONES] = ["L5", "L4", "L3", "L2", "L1", "T10-T12", "T7-T9", "T1-T6"];

/// Which of the back's joints each long muscle crosses, from the first to the
/// one after the last: the lower back's from the pelvis to the lowest ribs,
/// the chest's from there to the foot of the neck.
pub(super) const REGIONS: [(usize, usize); 2] = [(0, LUMBAR + 1), (LUMBAR + 1, BONES)];

/// How long a level's spring takes to die away, as its damping over its
/// stiffness, in seconds.
#[cfg(test)]
pub(super) const LEVEL_DAMPING_TIME: f64 = 0.03;

/// The bones and joints of a back of vertebrae in the world's lists, from the
/// sacrum up, each bone with the joint under it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Spine {
    pub(super) bones: [usize; BONES],
    pub(super) joints: [usize; BONES],
}

impl Spine {
    /// The spine moved to follow `bones` bones and `joints` joints already
    /// in a world it joins (`fighter::Rig::move_indices`).
    pub(super) fn move_indices(&mut self, bones: usize, joints: usize) {
        for bone in &mut self.bones {
            *bone += bones;
        }
        for joint in &mut self.joints {
            *joint += joints;
        }
    }
}

/// How far region `region` of the back bends forward and back from standing
/// upright, in radians, counterclockwise as the figure's turns count
/// (`fighter::hinge_range`: forward negative): its joints' ranges together.
pub(super) fn region_range(region: usize) -> (f64, f64) {
    let (from, to) = REGIONS[region];
    let sum = |of: fn(&Level) -> f64| LEVELS[from..to].iter().map(of).sum::<f64>() * PI / 180.0;
    (-sum(|level| level.forward), sum(|level| level.back))
}

/// What share of its region's bend the joint `level` takes when its long
/// muscle bends it: as its spring gives against the others'.
pub(super) fn share_of_region(level: usize) -> f64 {
    let region = usize::from(level >= REGIONS[0].1);
    let (from, to) = REGIONS[region];
    let give: f64 = LEVELS[from..to]
        .iter()
        .map(|level| 1.0 / level.stiffness)
        .sum();
    1.0 / LEVELS[level].stiffness / give
}

impl World {
    /// Has side-view fighter `body` hold its stance with its back bent
    /// `forward` radians in all (negative bends it back), no further than it
    /// goes, its lower back and its chest's spine each taking the same share
    /// of its own range: for a film of how a body's outside follows its back
    /// (capture mode's `--bend`). Asked on every step, it holds the pose, and
    /// the fighter's AI moves it no more. Nothing for a body that is no
    /// fighter.
    pub fn bend_back(&mut self, body: usize, forward: f64) {
        use crate::profile::Hinge;
        let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.clone())
        else {
            return;
        };
        let ranges = one_ai::turn_ranges(self, body);
        let places = [Hinge::Back, Hinge::Mid].map(|hinge| {
            Hinge::ALL
                .iter()
                .position(|&other| other == hinge)
                .unwrap_or(0)
        });
        // The figure turns forward the negative way (`fighter::hinge_range`).
        let ends = places.map(|place| {
            if forward >= 0.0 {
                ranges[place].0
            } else {
                ranges[place].1
            }
        });
        let all = ends[0].abs() + ends[1].abs();
        let share = (forward.abs() / all.max(EPSILON)).min(1.0);
        let mut turns = [0.0; 16];
        for (place, end) in places.into_iter().zip(ends) {
            turns[place] = end * share;
        }
        self.bodies[body].ai = None;
        if let Some(mover) = self.bodies[body].mover.as_mut() {
            mover.driven = Some(mover::Driven {
                pose: rig.stance.pose(),
                turns,
                toes: [0.0; 2],
                trunk: None,
            });
        }
    }

    /// Takes the flesh round each of `bones`, a back's vertebrae and the neck
    /// over them, to be as thick as the skin behind it lies from it
    /// (`BoneSegment::flesh`), as built: the least distance to it from along
    /// the bone's middle. Measured as other bones' is, by the middle distance
    /// to the skin held to it (`measure_bone_flesh`), a vertebra, with a
    /// little skin behind it and a little on the belly, came out 15 to 18 cm
    /// thick all round and the neck 11, where the rods had 9 and 6 and their
    /// neck 3, so that an arm beside them counted as inside the other fighter
    /// (`note_passing_parts`); two sets of 40 fights came out the same with
    /// it and without (2026-12-20).
    pub(super) fn measure_back_flesh(&mut self, bones: &[usize]) {
        for &index in bones {
            let bone = self.bones[index];
            let middle = lerp(bone.home_a, bone.home_b, 0.5);
            // Straight across the bone to either side: the skin behind it is
            // the nearer, the spine running along the back.
            let nearest = self
                .outlines
                .iter()
                .flat_map(|outline| {
                    let points = outline.points();
                    (0..points.len()).map(move |at| [points[at], points[(at + 1) % points.len()]])
                })
                .map(|edge| edge.map(|point| self.points[point]))
                .filter(|[p, _]| (p.body, p.sheet) == (bone.body, bone.sheet))
                .map(|[p, q]| (p.home, q.home))
                .filter(|(p, q)| (p.y > middle.y) != (q.y > middle.y))
                .map(|(p, q)| p.x + (q.x - p.x) * (middle.y - p.y) / (q.y - p.y))
                .map(|x| (x - middle.x).abs())
                .fold(f64::INFINITY, f64::min);
            if nearest.is_finite() {
                self.bones[index].flesh = nearest;
            }
        }
    }

    /// Which of its back's bones bone `bone` is, if its fighter has a back of
    /// vertebrae, and whether it is one of the lower back's.
    pub fn vertebra_name(&self, bone: usize) -> Option<(&'static str, bool)> {
        let body = usize::from(self.bones.get(bone)?.body);
        let spine = self.bodies.get(body)?.fighter.as_ref()?.spine;
        let level = spine.bones.iter().position(|&own| own == bone)?;
        Some((BONE_NAMES[level], level < LUMBAR))
    }

    /// What joint `index` of a back of vertebrae is: the level it lies at, or
    /// the stretch of the back a long muscle bends.
    pub fn back_joint_name(&self, index: usize) -> Option<String> {
        let joint = self.bone_joints.get(index)?;
        let spine = self
            .bodies
            .get(self.joint_body(joint))?
            .fighter
            .as_ref()?
            .spine;
        if joint.muscle_only {
            let chest = spine.bones[LUMBAR + 1..].contains(&joint.b);
            let stretch = if chest { "chest's spine" } else { "lower back" };
            return Some(format!("muscles along the {stretch}"));
        }
        let level = spine.joints.iter().position(|&own| own == index)?;
        Some(format!("back at {}", LEVELS[level].name))
    }

    /// Whether a long muscle reaches over a joint of its back that no longer
    /// holds: it then pulls on nothing.
    pub(super) fn spans_a_torn_joint(&self, joint: &BoneJoint) -> bool {
        if !joint.muscle_only {
            return false;
        }
        let Some(spine) = self
            .bodies
            .get(self.joint_body(joint))
            .and_then(|state| state.fighter.as_ref())
            .map(|rig| rig.spine)
        else {
            return true;
        };
        spine.joints.iter().any(|&level| {
            self.bone_joints
                .get(level)
                .is_none_or(|level| !self.joint_holds(level))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's fighter alone, no AI moving it and its weight taken away, so that
    /// its muscles work against its back alone.
    fn weightless_fighter() -> World {
        let mut world = create_lone_boxer(Materials::default());
        world.bodies[0].ai = None;
        world.materials.gravity = 0.0;
        world
    }

    /// Bent 45 degrees forward, a back of vertebrae bends at every joint, no
    /// one of them taking more than a third of it, and as far as its muscles
    /// are asked: bent by two joints, its outline was a ramp with a corner
    /// at each end.
    #[test]
    fn a_back_of_vertebrae_bends_at_every_joint() {
        let mut world = weightless_fighter();
        let spine = world.bodies[0].fighter.clone().unwrap().spine;
        let turns = |world: &World| {
            spine
                .joints
                .map(|joint| world.joint_turn(joint).unwrap().to_degrees())
        };
        let dt = world.materials.fixed_dt;
        let play = |world: &mut World, bend: f64| {
            for step in 1..=90 {
                let come = (f64::from(step) / 30.0).min(1.0);
                world.bend_back(0, (bend * come).to_radians());
                world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
            }
        };
        play(&mut world, 0.0);
        let stood = turns(&world);
        play(&mut world, 45.0);
        let bent: Vec<f64> = turns(&world)
            .iter()
            .zip(stood)
            .map(|(now, stood)| now - stood)
            .collect();
        let all: f64 = bent.iter().sum();
        println!("bent {all:.1} degrees: {bent:.1?}");
        assert!(
            (all - 45.0).abs() < 5.0,
            "asked for 45 degrees, bent {all:.1}"
        );
        for (level, turn) in LEVELS.iter().zip(&bent) {
            assert!(
                *turn > 1.0 && *turn < all / 3.0,
                "{} took {turn:.1} of {all:.1} degrees",
                level.name
            );
        }
    }

    /// A long muscle pulls as hard as its aim asks of it, the chain between
    /// its ends carrying the pull: solved joint by joint, the two rods'
    /// lower back pulled 80 N m where its aim asked for 243.
    #[test]
    fn a_long_muscle_pulls_as_hard_as_it_is_asked() {
        let mut world = weightless_fighter();
        let rig = world.bodies[0].fighter.clone().unwrap();
        let dt = world.materials.fixed_dt;
        // Long enough for its bend to settle.
        for step in 1..=240 {
            let come = (f64::from(step) / 30.0).min(1.0);
            world.bend_back(0, 60.0_f64.to_radians() * come);
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        let joint = rig.hinge(crate::profile::Hinge::Back);
        let drive = world.bone_joints[joint].drive;
        let short = world.joint_aim(joint).unwrap() - world.joint_turn(joint).unwrap();
        let (asked, pulled) = (short * drive.stiffness, world.joint_torque(joint));
        println!("asked {asked:.0} N m, pulled {pulled:.0}");
        assert!(
            asked.abs() > 20.0,
            "asked for {asked:.1} N m: this test shows nothing"
        );
        assert!(
            (pulled - asked).abs() < 0.25 * asked.abs(),
            "asked for {asked:.1} N m, pulled {pulled:.1}"
        );
    }

    /// Each region's joints share its whole bend between them.
    #[test]
    fn a_region_s_joints_share_its_bend() {
        for (from, to) in REGIONS {
            let sum: f64 = (from..to).map(share_of_region).sum();
            assert!((sum - 1.0).abs() < 1.0e-12, "{sum}");
        }
    }
}
