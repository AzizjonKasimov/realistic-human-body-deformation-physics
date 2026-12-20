//! A side-view fighter's back of vertebrae (`Materials::fighter_spine`).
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
//! Solved joint by joint as the others are, a chain of light bones
//! between two heavy ones gives like a rope: each joint's muscle and pin
//! moves only the two bones it joins, and the next undoes part of it. With
//! two rods the lower back already pulled 80 N m where its aim asked for 243.
//! So a back's joints are solved together, exactly, in one go: the method of
//! Baraff 1996, "Linear-Time Dynamics using Lagrange Multipliers", for joints
//! that form no loop, which for a chain is a block tridiagonal system, with
//! each long muscle one more row across several of them (his auxiliary
//! constraints), as Deul, Kugelstadt, Weiler and Bender 2018 solve stiff rods
//! in place of joint by joint ("Direct Position-Based Solver for Stiff
//! Rods"); and the spine of small bones is where ragdolls are known to come
//! apart (Lewin et al., "Rod constraints for simplified ragdolls"). Each
//! vertebra moves with its slice of the trunk's flesh as one piece
//! (`sides.rs`), and each joint's hold, spring and stop are the implicit soft
//! constraints of the rest of the solver (`soft.rs`). A back with a joint
//! slipped or torn is solved joint by joint as before, its long muscles
//! across that joint giving nothing.

use super::sides::JointSides;
use super::soft::{JointPin, JointTurn};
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
pub(super) const LEVEL_DAMPING_TIME: f64 = 0.03;

/// How stiffly a level's ligaments stop it past the end of its range, in
/// newton metres a radian: a level bent to its end by all the strength of
/// the back's muscles gives about 3 degrees past it.
const STOP_STIFFNESS: f64 = 6000.0;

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

type Row = [f64; 3];
type Block = [Row; 3];

fn times(a: &Block, b: &Block) -> Block {
    let mut out = [[0.0; 3]; 3];
    for (row, to) in a.iter().zip(&mut out) {
        for (column, value) in to.iter_mut().enumerate() {
            *value = row[0] * b[0][column] + row[1] * b[1][column] + row[2] * b[2][column];
        }
    }
    out
}

fn apply(a: &Block, v: &Row) -> Row {
    [0, 1, 2].map(|row| a[row][0] * v[0] + a[row][1] * v[1] + a[row][2] * v[2])
}

fn turned(a: &Block) -> Block {
    [0, 1, 2].map(|row| [a[0][row], a[1][row], a[2][row]])
}

fn less(a: &Row, b: &Row) -> Row {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The inverse of a symmetric block, or `None` for one that has none.
fn inverse(a: &Block) -> Option<Block> {
    let minor = |r: [usize; 2], c: [usize; 2]| {
        a[r[0]][c[0]] * a[r[1]][c[1]] - a[r[0]][c[1]] * a[r[1]][c[0]]
    };
    let (c00, c01, c02) = (
        minor([1, 2], [1, 2]),
        -minor([1, 2], [0, 2]),
        minor([1, 2], [0, 1]),
    );
    let determinant = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if !determinant.is_finite() || determinant <= 0.0 {
        return None;
    }
    let k = 1.0 / determinant;
    let (c11, c12, c22) = (
        minor([0, 2], [0, 2]),
        -minor([0, 2], [0, 1]),
        minor([0, 1], [0, 1]),
    );
    Some([
        [c00 * k, c01 * k, c02 * k],
        [c01 * k, c11 * k, c12 * k],
        [c02 * k, c12 * k, c22 * k],
    ])
}

/// A symmetric block tridiagonal system, factored: `ahead[j]` couples joint
/// `j` to the next.
#[derive(Clone, Debug)]
struct Factored {
    ahead: [Block; BONES],
    /// What is left of each joint's own block once the joints below it are
    /// solved for, inverted.
    inverse: [Block; BONES],
}

impl Factored {
    fn of(own: &[Block; BONES], ahead: &[Block; BONES]) -> Option<Self> {
        let mut inverses = [[[0.0; 3]; 3]; BONES];
        inverses[0] = inverse(&own[0])?;
        for j in 1..BONES {
            let below = times(&turned(&ahead[j - 1]), &inverses[j - 1]);
            let taken = times(&below, &ahead[j - 1]);
            let mut left = own[j];
            for (row, taken) in left.iter_mut().zip(&taken) {
                *row = less(row, taken);
            }
            inverses[j] = inverse(&left)?;
        }
        Some(Self {
            ahead: *ahead,
            inverse: inverses,
        })
    }

    fn solve(&self, b: &[Row; BONES]) -> [Row; BONES] {
        let mut x = *b;
        for j in 1..BONES {
            let carried = apply(&self.inverse[j - 1], &x[j - 1]);
            x[j] = less(&x[j], &apply(&turned(&self.ahead[j - 1]), &carried));
        }
        x[BONES - 1] = apply(&self.inverse[BONES - 1], &x[BONES - 1]);
        for j in (0..BONES - 1).rev() {
            let ahead = apply(&self.ahead[j], &x[j + 1]);
            x[j] = apply(&self.inverse[j], &less(&x[j], &ahead));
        }
        x
    }
}

/// A joint of a back as a substep solves it: what its pin and its spring ask
/// for where the substep began, and where they act on the two pieces.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    /// From each piece's centre of mass to the pin: the piece below's and
    /// the one above's.
    levers: [Vec2; 2],
    /// How softly each row gives, per unit of impulse it has given: the
    /// pin's two ways together (a block) and the spring's.
    pin_give: [[f64; 2]; 2],
    turn_give: f64,
    /// The speed each row closes its error at.
    bias: Row,
}

/// A long muscle as a substep solves it.
#[derive(Clone, Debug)]
struct Long {
    /// Its joint in the world's list (`BoneJoint::muscle_only`).
    joint: usize,
    /// How fast the chain's rows move for each unit of its impulse, and what
    /// the chain gives back for it.
    moves: [Row; BONES],
    answered: [Row; BONES],
    give: f64,
    bias: f64,
    /// The least and most it may give this substep.
    bounds: (f64, f64),
}

/// A fighter's back as a substep solves it (`World::measure_spines`).
#[derive(Clone, Debug)]
pub(super) struct Chain {
    joints: [usize; BONES],
    held: [Held; BONES],
    factored: Factored,
    long: [Long; 2],
    /// How fast each long muscle's ends turn against each other for each
    /// unit of each one's impulse, the chain holding together.
    across: [[f64; 2]; 2],
}

/// The sum of two lists of rows, each times the other's.
fn product(a: &[Row; BONES], b: &[Row; BONES]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
        .sum()
}

/// A fighter's chest as one piece, and the blocks of its spine it is made
/// of: none for a chest of one rod, whose own piece it is.
pub(super) struct Slab {
    pub(super) whole: super::sides::BonePiece,
    blocks: Vec<super::sides::BonePiece>,
}

impl World {
    /// Fighter `rig`'s chest as one piece this substep (`Slab`), as its rib
    /// cage holds it together.
    pub(super) fn chest_slab(&self, rig: &fighter::Rig) -> Option<Slab> {
        let piece = |bone: usize| self.bone_pieces.get(bone)?.clone();
        let Some(spine) = rig.spine else {
            return Some(Slab {
                whole: piece(rig.thoracic)?,
                blocks: Vec::new(),
            });
        };
        let blocks: Vec<super::sides::BonePiece> = spine.bones[LUMBAR..]
            .iter()
            .filter_map(|&bone| piece(bone))
            .collect();
        let mass: f64 = blocks.iter().map(|block| block.mass).sum();
        if blocks.len() < THORACIC || mass <= EPSILON {
            return None;
        }
        // About the highest block's middle, so that two fighters standing as
        // mirror images sum the same small numbers.
        let from = blocks[THORACIC - 1].centre;
        let off = blocks.iter().fold(Vec2::default(), |sum, block| {
            add(sum, scale(subtract(block.centre, from), block.mass))
        });
        let centre = add(from, scale(off, 1.0 / mass));
        let inertia = blocks
            .iter()
            .map(|block| {
                let off = subtract(block.centre, centre);
                block.inertia + block.mass * dot(off, off)
            })
            .sum();
        Some(Slab {
            whole: super::sides::BonePiece {
                bone: rig.thoracic,
                mass,
                centre,
                inertia,
            },
            blocks,
        })
    }

    /// Gives chest `slab` the impulse `push` at `lever` from its centre of
    /// mass over a substep `h` long, every block of it moving as part of the
    /// one piece (`World::push_piece`).
    pub(super) fn push_slab(&mut self, slab: &Slab, lever: Vec2, push: Vec2, h: f64) {
        if slab.blocks.is_empty() {
            self.push_piece(&slab.whole, lever, push, h);
            return;
        }
        let shift = scale(push, h / slab.whole.mass);
        let turn = cross(lever, push) * h / slab.whole.inertia;
        for block in &slab.blocks {
            let off = subtract(block.centre, slab.whole.centre);
            let carried = Vec2 {
                x: -off.y * turn,
                y: off.x * turn,
            };
            self.move_piece(block, add(shift, carried), turn);
        }
    }

    /// Has side-view fighter `body` hold its stance with its back bent
    /// `forward` radians in all (negative bends it back), no further than it
    /// goes, its lower back and its chest's spine each taking the same share
    /// of its own range: for a film of how a body's outside follows its back
    /// (capture mode's `--bend`). Asked on every step, it holds the pose in
    /// place of the fighter's moves. Nothing for a body that is no fighter.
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

    /// Whether joint `index` is one a back of vertebrae solves with the rest
    /// of it this substep (`solve_spines`).
    pub(super) fn in_spine(&self, index: usize) -> bool {
        self.in_spine.get(index) == Some(&true)
    }

    /// Which of its back's bones bone `bone` is, if its fighter has a back of
    /// vertebrae, and whether it is one of the lower back's.
    pub fn vertebra_name(&self, bone: usize) -> Option<(&'static str, bool)> {
        let body = usize::from(self.bones.get(bone)?.body);
        let spine = self.bodies.get(body)?.fighter.as_ref()?.spine?;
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
            .spine?;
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
            .and_then(|rig| rig.spine)
        else {
            return true;
        };
        spine.joints.iter().any(|&level| {
            self.bone_joints
                .get(level)
                .is_none_or(|level| !self.joint_holds(level))
        })
    }

    /// Works out, as a substep begins, how each fighter's back of vertebrae
    /// is solved: its joints' pins, springs and stops and its long muscles,
    /// between the pieces they move (`measure_joint_sides`).
    pub(super) fn measure_spines(&mut self, h: f64) {
        let spines: Vec<(usize, Spine, usize, [usize; 2])> = self
            .bodies
            .iter()
            .enumerate()
            .filter_map(|(body, state)| {
                let rig = state.fighter.as_ref()?;
                let long = [crate::profile::Hinge::Back, crate::profile::Hinge::Mid]
                    .map(|hinge| rig.hinge(hinge));
                Some((body, rig.spine?, rig.cervical, long))
            })
            .collect();
        self.spines.clear();
        self.in_spine.clear();
        self.vertebrae.clear();
        if spines.is_empty() {
            return;
        }
        self.in_spine.resize(self.bone_joints.len(), false);
        self.vertebrae.resize(self.bones.len(), false);
        for (body, spine, neck, long) in spines {
            let Some(chain) = self.chain_of(body, &spine, long, h) else {
                continue;
            };
            for &joint in spine.joints.iter().chain(&long) {
                self.in_spine[joint] = true;
            }
            // The neck's bone as well, the spine going on up it: pulled by its
            // flesh alone while its joints moved it with that flesh, it was
            // thrown against its stop by a fighter getting up with its neck
            // pressed, as hard as 900 N m, which the block of the chest under
            // it, lighter than the rods' whole chest, passed down the back
            // until the body burst (`self_harm::print_self_harm`, pairs, seed
            // 216: 1 of 240 pairs, and none of 336 so, 2026-12-20).
            for bone in spine.bones.into_iter().chain([neck]) {
                self.vertebrae[bone] = true;
            }
            self.spines.push(chain);
        }
    }

    /// The back `spine` of body `body` with its long muscles `long`, as this
    /// substep solves it, or `None` for one with a joint that no longer
    /// holds its bones whole.
    fn chain_of(&self, body: usize, spine: &Spine, long: [usize; 2], h: f64) -> Option<Chain> {
        let cap = 0.25 / h;
        let newton_metres = self.newton_metres();
        let mut held = [Held::default(); BONES];
        // Each joint's own block and the one that couples it to the next.
        let mut own = [[[0.0; 3]; 3]; BONES];
        let mut ahead = [[[0.0; 3]; 3]; BONES];
        let mut sides: [Option<&JointSides>; BONES] = [None; BONES];
        for (level, &index) in spine.joints.iter().enumerate() {
            let joint = self.bone_joints.get(index)?;
            if !self.joint_holds(joint) || joint.subluxated {
                return None;
            }
            sides[level] = Some(self.joint_sides.get(index)?.as_ref()?);
        }
        for (level, &index) in spine.joints.iter().enumerate() {
            let joint = &self.bone_joints[index];
            let [below, above] = sides[level]?.pieces();
            let pin = JointPin::of(joint, &self.bones, 1.0);
            let (below_at, above_at) = pin.places(&self.bones);
            let levers = [
                subtract(below_at, below.centre),
                subtract(above_at, above.centre),
            ];
            for (piece, lever) in [below, above].into_iter().zip(levers) {
                add_block(&mut own[level], &pushed(piece, lever, lever), 1.0);
            }
            if level > 0 {
                // The bone between this joint and the one below it carries
                // each one's push to the other, the opposite way.
                let shared = held[level - 1].levers[1];
                add_block(
                    &mut ahead[level - 1],
                    &pushed(below, shared, levers[0]),
                    -1.0,
                );
            }
            // The pin, as firm as every fighter's joint.
            let softness = self.side_hold_softness(index, 1.0, cap, h);
            let (pin_rate, pin_give) = softness.as_give();
            let block = own[level];
            // The spring of its disc and ligaments, and, past the end of its
            // range and not already coming back within the substep, its stop.
            let turn = JointTurn::of(joint, &self.bones);
            let angle = wrap_angle(turn.angle - joint.rest_angle);
            let stiffness =
                LEVELS[level].stiffness * self.materials.spine_stiffness * newton_metres;
            let damping = stiffness * LEVEL_DAMPING_TIME;
            let past = angle - angle.clamp(joint.min_angle, joint.max_angle);
            let coming = past + turn.speed(&self.bones, h) * h;
            let stop = if past != 0.0 && coming * past > 0.0 {
                STOP_STIFFNESS * newton_metres
            } else {
                0.0
            };
            let spring = damping + h * (stiffness + stop);
            held[level] = Held {
                levers,
                pin_give: [
                    [block[0][0] * pin_give, block[0][1] * pin_give],
                    [block[1][0] * pin_give, block[1][1] * pin_give],
                ],
                turn_give: 1.0 / (h * spring).max(1.0e-12),
                bias: [
                    pin.error.x * pin_rate,
                    pin.error.y * pin_rate,
                    (stiffness * angle + stop * past) / spring.max(1.0e-12),
                ],
            };
        }
        let mut soft = own;
        for (block, held) in soft.iter_mut().zip(&held) {
            for row in 0..2 {
                for column in 0..2 {
                    block[row][column] += held.pin_give[row][column];
                }
            }
            block[2][2] += held.turn_give;
        }
        let factored = Factored::of(&soft, &ahead)?;
        let long = [0, 1]
            .map(|region| self.long_muscle(body, region, long[region], &own, &ahead, &factored, h));
        let [Some(lower), Some(upper)] = long else {
            return None;
        };
        let long = [lower, upper];
        let mut across = [[0.0; 2]; 2];
        for (p, row) in across.iter_mut().enumerate() {
            for (q, value) in row.iter_mut().enumerate() {
                // How fast muscle `p`'s joints turn together for a unit of
                // muscle `q`'s impulse, less what the chain takes back.
                let (from, to) = REGIONS[p];
                let turned: f64 = long[q].moves[from..to].iter().map(|row| row[2]).sum();
                *value = turned - product(&long[p].moves, &long[q].answered);
            }
        }
        Some(Chain {
            joints: spine.joints,
            held,
            factored,
            long,
            across,
        })
    }

    /// The long muscle across region `region` of a back, the joint `index`
    /// of body `body`, as this substep solves it.
    #[allow(clippy::too_many_arguments)]
    fn long_muscle(
        &self,
        body: usize,
        region: usize,
        index: usize,
        own: &[Block; BONES],
        ahead: &[Block; BONES],
        factored: &Factored,
        h: f64,
    ) -> Option<Long> {
        let joint = self.bone_joints.get(index)?;
        let (from, to) = REGIONS[region];
        let crossed = |level: usize| (from..to).contains(&level);
        let mut moves = [[0.0; 3]; BONES];
        for (level, row) in moves.iter_mut().enumerate() {
            for (column, value) in row.iter_mut().enumerate() {
                if crossed(level) {
                    *value += own[level][column][2];
                }
                if level > 0 && crossed(level - 1) {
                    *value += ahead[level - 1][2][column];
                }
                if level + 1 < BONES && crossed(level + 1) {
                    *value += ahead[level][column][2];
                }
            }
        }
        let strength = self.muscle_strength(body) * self.rock_tone(body);
        let limit = self.drive_limit(joint) * h * strength;
        let drive = &joint.drive;
        let newton_metres = self.newton_metres();
        let (stiffness, damping) = if self.muscles_let_go(body, drive.limb) {
            (0.0, drive.damping * stance::LIMP_DAMPING_SHARE)
        } else {
            (drive.stiffness, drive.damping)
        };
        let tight = self.materials.ai_joint_stiffness;
        let tight = if tight != 1.0 && self.ai_moving(body) {
            tight
        } else {
            1.0
        };
        let stiffness = stiffness * tight * strength * newton_metres;
        let damping = damping * tight * newton_metres;
        let turn = JointTurn::of(joint, &self.bones);
        let angle = if self.aims_within_ranges(body) {
            let range = (joint.min_angle, joint.max_angle);
            mover::round_to_range(wrap_angle(turn.angle - joint.rest_angle), range)
                - mover::round_to_range(drive.aim + drive.swing, range)
        } else {
            wrap_angle(turn.angle - joint.rest_angle - drive.aim - drive.swing)
        };
        let spring = (damping + h * stiffness).max(1.0e-12);
        Some(Long {
            joint: index,
            answered: factored.solve(&moves),
            moves,
            give: 1.0 / (h * spring),
            bias: stiffness * angle / spring - drive.swing_speed,
            bounds: drive.bounds(limit),
        })
    }

    /// Solves each fighter's back of vertebrae as one: every joint's pin,
    /// spring and stop and both long muscles at once, from how the pieces
    /// move now and what each has given already this substep.
    pub(super) fn solve_spines(&mut self, h: f64) {
        let chains = std::mem::take(&mut self.spines);
        let sides = std::mem::take(&mut self.joint_sides);
        for chain in &chains {
            self.solve_chain(chain, &sides, h);
        }
        self.joint_sides = sides;
        self.spines = chains;
    }

    fn solve_chain(&mut self, chain: &Chain, sides: &[Option<JointSides>], h: f64) {
        let mut turning = [0.0; BONES];
        let mut asked = [[0.0; 3]; BONES];
        for (level, &index) in chain.joints.iter().enumerate() {
            let joint = &self.bone_joints[index];
            let held = &chain.held[level];
            let speed = JointPin::of(joint, &self.bones, 1.0).speed(&self.bones, h);
            turning[level] = JointTurn::of(joint, &self.bones).speed(&self.bones, h);
            let given = joint.hold_impulse;
            asked[level] = [
                -(speed.x
                    + held.bias[0]
                    + held.pin_give[0][0] * given.x
                    + held.pin_give[0][1] * given.y),
                -(speed.y
                    + held.bias[1]
                    + held.pin_give[1][0] * given.x
                    + held.pin_give[1][1] * given.y),
                -(turning[level] + held.bias[2] + held.turn_give * joint.angular_impulse),
            ];
        }
        let alone = chain.factored.solve(&asked);
        // The long muscles: what each still asks for once the chain has
        // answered, both together, each no more than it can give.
        let mut left = [0.0; 2];
        let mut speeds = [0.0; 2];
        // What each is asked for in all, as its ends turn now.
        let mut asks = [0.0; 2];
        for (region, long) in chain.long.iter().enumerate() {
            let (from, to) = REGIONS[region];
            let now: f64 = turning[from..to].iter().sum();
            let answered = product(&long.moves, &alone);
            let given = self.bone_joints[long.joint].drive_impulse;
            left[region] = -(now + long.bias + long.give * given) - answered;
            asks[region] = -(now + long.bias) / long.give;
            speeds[region] = now + answered;
        }
        let own = [0, 1].map(|region| chain.across[region][region] + chain.long[region].give);
        let between = [chain.across[0][1], chain.across[1][0]];
        let determinant = own[0] * own[1] - between[0] * between[1];
        let mut change = if determinant > 0.0 {
            [
                (left[0] * own[1] - between[0] * left[1]) / determinant,
                (left[1] * own[0] - between[1] * left[0]) / determinant,
            ]
        } else {
            [0.0; 2]
        };
        // A muscle held back by its strength leaves the other to be worked
        // out again; twice settles the two. One held back is not asked again:
        // asked for what it was let give, it read as wanting no more, and
        // never switched on further (`JointDrive::wanted`).
        let mut held_back = [false; 2];
        for _ in 0..2 {
            for region in 0..2 {
                if held_back[region] {
                    continue;
                }
                let other = 1 - region;
                if held_back[other] {
                    change[region] = (left[region] - between[region] * change[other]) / own[region];
                }
                let with_other = speeds[region] + between[region] * change[other];
                let allowed = self.long_muscle_gives(
                    &chain.long[region],
                    (change[region], asks[region]),
                    with_other,
                    chain.across[region][region],
                );
                if allowed != change[region] {
                    change[region] = allowed;
                    held_back[region] = true;
                }
            }
        }
        let mut given = alone;
        for (region, long) in chain.long.iter().enumerate() {
            for (row, answered) in given.iter_mut().zip(&long.answered) {
                for (value, answered) in row.iter_mut().zip(answered) {
                    *value -= answered * change[region];
                }
            }
            let joint = &mut self.bone_joints[long.joint];
            joint.drive_impulse += change[region];
        }
        // Each piece takes the push and the turn of the joint under it, and
        // the opposite of those of the joint over it, at once.
        for (level, &index) in chain.joints.iter().enumerate() {
            let Some(pieces) = sides.get(index).and_then(Option::as_ref) else {
                continue;
            };
            let push = Vec2 {
                x: given[level][0],
                y: given[level][1],
            };
            let region = usize::from(level >= REGIONS[0].1);
            let turn = given[level][2] + change[region];
            let joint = &mut self.bone_joints[index];
            joint.hold_impulse = add(joint.hold_impulse, push);
            joint.angular_impulse += given[level][2];
            let [below, above] = pieces.pieces();
            let [below_lever, above_lever] = chain.held[level].levers;
            self.push_piece(below, below_lever, scale(push, -1.0), h);
            self.push_piece(above, above_lever, push, h);
            self.turn_piece(below, -turn, h);
            self.turn_piece(above, turn, h);
        }
    }

    /// How much more of its impulse long muscle `long` gives of the `change`
    /// asked of it, its ends turning against each other at `speed` without
    /// it and `inverse_mass` faster for each unit of it: no more than its
    /// strength, as far as it is switched on and as its speed leaves it, as
    /// every joint's muscles give (`World::solve_joint_drives`). Its spring
    /// and damping ask `asked` of it in all (`Materials::muscles_asked_whole`).
    fn long_muscle_gives(
        &mut self,
        long: &Long,
        (change, asked): (f64, f64),
        speed: f64,
        inverse_mass: f64,
    ) -> f64 {
        let (least, most) = long.bounds;
        let (switched, by_speed) = (
            self.materials.muscle_activation,
            self.materials.muscle_speed_strength,
        );
        let implicit = by_speed && self.materials.muscle_speed_implicit;
        let joint = &mut self.bone_joints[long.joint];
        let given = joint.drive_impulse;
        let wanted = (given + change).clamp(least, most);
        if switched {
            joint.drive.wanted = if self.materials.muscles_asked_whole {
                asked.clamp(least, most)
            } else {
                wanted
            };
        }
        let total = if implicit && inverse_mass > 0.0 {
            joint.drive.give_at_own_speed(
                wanted,
                given,
                speed,
                1.0 / inverse_mass,
                (least, most),
                switched,
            )
        } else {
            let [forward, back] = joint.drive.can_give(speed, switched, by_speed);
            wanted.clamp(least * back, most * forward)
        };
        if total == given + change {
            change
        } else {
            total - given
        }
    }
}

/// How a push at `from` and a turn on `piece` move it at `to` and turn it,
/// each from its centre of mass: the block two joints share through a piece.
fn pushed(piece: &super::sides::BonePiece, from: Vec2, to: Vec2) -> Block {
    let (light, slow) = (1.0 / piece.mass, 1.0 / piece.inertia);
    [
        [
            light + from.y * to.y * slow,
            -from.y * to.x * slow,
            -from.y * slow,
        ],
        [
            -from.x * to.y * slow,
            light + from.x * to.x * slow,
            from.x * slow,
        ],
        [-to.y * slow, to.x * slow, slow],
    ]
}

fn add_block(to: &mut Block, block: &Block, times: f64) {
    for (to, from) in to.iter_mut().zip(block) {
        for (to, from) in to.iter_mut().zip(from) {
            *to += from * times;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block solver gives what the whole system asks for.
    #[test]
    fn a_chain_is_solved_exactly() {
        // A chain of blocks with a heavy diagonal, as masses give, from a
        // fixed list of odd numbers.
        let mut seed = 7_u64;
        let mut number = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / f64::from(u32::MAX >> 1)) - 0.5
        };
        let mut own = [[[0.0; 3]; 3]; BONES];
        let mut ahead = [[[0.0; 3]; 3]; BONES];
        for j in 0..BONES {
            for row in 0..3 {
                for column in 0..=row {
                    let value = number();
                    own[j][row][column] = value;
                    own[j][column][row] = value;
                }
                own[j][row][row] += 4.0;
                for column in 0..3 {
                    ahead[j][row][column] = number();
                }
            }
        }
        let b = [(); BONES].map(|()| [number(), number(), number()]);
        let x = Factored::of(&own, &ahead).unwrap().solve(&b);
        for j in 0..BONES {
            let mut got = apply(&own[j], &x[j]);
            let mut add = |part: Row| {
                for (got, part) in got.iter_mut().zip(part) {
                    *got += part;
                }
            };
            if j > 0 {
                add(apply(&turned(&ahead[j - 1]), &x[j - 1]));
            }
            if j + 1 < BONES {
                add(apply(&ahead[j], &x[j + 1]));
            }
            for (got, asked) in got.iter().zip(&b[j]) {
                assert!((got - asked).abs() < 1.0e-9, "row {j}: {got} for {asked}");
            }
        }
    }

    /// The movement AI's body with a back of vertebrae, its weight taken away
    /// and its hips held from nowhere, so that its muscles work against its
    /// back alone.
    fn weightless_fighter(spine: bool) -> World {
        let mut materials = training::ai_materials(&[
            "boxer_stance=true".to_string(),
            "fighter_toes=false".to_string(),
            format!("fighter_spine={spine}"),
            "back_flesh_give=0.3".to_string(),
        ]);
        materials.legs_carry = false;
        let mut world = create_side_fighter_in(crate::world_frame(), materials);
        world.materials.gravity = 0.0;
        world
    }

    /// Bent 45 degrees forward, a back of vertebrae bends at every joint, no
    /// one of them taking more than a third of it, and as far as its muscles
    /// are asked: bent by two joints, its outline was a ramp with a corner
    /// at each end.
    #[test]
    fn a_back_of_vertebrae_bends_at_every_joint() {
        let mut world = weightless_fighter(true);
        let spine = world.bodies[0].fighter.clone().unwrap().spine.unwrap();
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
        let mut world = weightless_fighter(true);
        let rig = world.bodies[0].fighter.clone().unwrap();
        let dt = world.materials.fixed_dt;
        for step in 1..=120 {
            let come = (f64::from(step) / 30.0).min(1.0);
            world.bend_back(0, 60.0_f64.to_radians() * come);
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        let joint = rig.hinge(crate::profile::Hinge::Back);
        let drive = world.bone_joints[joint].drive;
        let short = drive.aim + drive.swing - world.joint_turn(joint).unwrap();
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

    /// The game's own fighters, and an AI's body that does not ask for
    /// vertebrae, keep the two rods they were trained and tuned on.
    #[test]
    fn the_game_s_fighters_keep_their_two_rods() {
        assert!(!Materials::default().fighter_spine);
        assert!(!training::as_the_ais_learned(Materials::default()).fighter_spine);
        let rig = weightless_fighter(false).bodies[0].fighter.clone().unwrap();
        assert!(rig.spine.is_none() && rig.back_bones().len() == 2);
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
