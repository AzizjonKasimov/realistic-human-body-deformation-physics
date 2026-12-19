//! Side-view mannequin figure that a fighter's body is built from.
//!
//! The sandbox's figure faces the viewer (`crate::silhouette`), which suits
//! a body that stands to be struck. Two fighters face each other, so a
//! fighter is seen from the side: what a fight is made of, stepping in and
//! out, punching, leaning away, and ducking, all happens in that plane. Seen
//! from the side an arm lies in front of the chest and a leg in front of the
//! other, so the figure is not one outline but parts lying over one another:
//! the far arm and leg, the trunk with the head, then the near leg and arm.
//! Each part of a limb is a shape of its own, rounded at both ends and
//! overlapping the next at the joint, as an artist's wooden mannequin is
//! jointed, so an elbow or a knee turns through its whole range without
//! stretching or folding any flesh.
//!
//! A place in the figure is given in the fighter's own frame: how far forward
//! of where it stands, toward its opponent, and how high above the floor,
//! both in body heights. A [`Pose`] says how the figure holds itself with a
//! handful of numbers, and [`Joints`] works out where every joint then lies:
//! the trunk from each of its bones' lean, the legs and arms by reaching for
//! their feet and fists. `simulation::fighter` builds the body in the stance
//! on these joints, and `simulation::mover` moves it through other poses.
//!
//! Proportions follow Winter (2009) and de Leva (1996) for a 1.75 m man:
//! hip joint 0.530 of the height above the floor, knee 0.285, shoulder 0.818,
//! upper arm 0.186, forearm 0.146.

use std::f64::consts::PI;

use crate::silhouette::{capsule, smooth_union, Circle, Landmark, SilhouetteField};

/// A place in the fighter's own frame: forward of where it stands, and above
/// the floor, in body heights.
pub(crate) type Place = (f64, f64);

/// The limbs' lengths between the points their joints turn about.
pub(crate) const THIGH: f64 = 0.245;
pub(crate) const SHIN: f64 = 0.254;
pub(crate) const UPPER_ARM: f64 = 0.186;
pub(crate) const FOREARM: f64 = 0.146;
/// From the wrist to the end of the hand's bone, inside the fist.
pub(crate) const HAND: f64 = 0.045;

/// How high the hip joints stand above the floor with the legs straight.
pub(crate) const HIP_HEIGHT: f64 = 0.530;
/// How high the ankle turns above the sole.
const ANKLE_HEIGHT: f64 = HIP_HEIGHT - THIGH - SHIN;

/// The trunk's bones, each from the joint below it: where its upper joint
/// lies from its lower one when it stands upright. The spine runs up the
/// back of the trunk, behind the middle of the chest and belly.
const PELVIS: Place = (-0.022, 0.058);
const LUMBAR: Place = (-0.012, 0.102);
const THORACIC: Place = (0.010, 0.148);
const CERVICAL: Place = (0.018, 0.060);
const SKULL: Place = (0.008, 0.074);
/// How far a back of vertebrae (`Joints::back_joints`) bulges forward at the
/// middle of the lower back and back at the middle of the chest, standing
/// upright: the height of an arc as long as each turning 50 degrees and 36,
/// as 626 adults' backs did (Yukawa et al. 2018, doi:10.1007/s00586-016-
/// 4807-7).
const LUMBAR_BULGE: f64 = 0.0112;
const CHEST_BULGE: f64 = 0.0116;
/// How far forward of where the figure's two rods met at the waist such a
/// back's joint there sits: straight over the foot of the spine. The middles
/// of a man's discs lie about 7.5 cm in front of the skin of his back (the
/// skin there lengthens 4.4 cm as 33 degrees bend under it); the rods ran 2
/// to 3 cm in front of it.
const WAIST_FORWARD: f64 = 0.012;
/// Where the joints between the lower back's five vertebrae lie, as shares
/// of its length from the sacrum up, and those between the chest's spine's
/// three blocks (T12 to T10, T9 to T7, and T6 up), from the waist up: by each vertebra's height with
/// the disc under it (Busscher et al. 2010, doi:10.1007/s00586-010-1326-9).
const LUMBAR_UP: [f64; 4] = [0.185, 0.392, 0.603, 0.810];
const CHEST_BLOCKS_UP: [f64; 2] = [0.305, 0.550];
/// Where a shoulder sits on the chest, from the thoracic spine's lower end,
/// with the trunk square to the viewer: in the middle of the chest's depth.
const SHOULDER_SEAT: Place = (0.034, 0.128);

/// The foot, from the point its ankle turns about: the ends of its bone, at
/// the heel and under the ball of the foot, and where the ball touches the
/// floor.
const FOOT_HEEL_END: Place = (-0.020, 0.00233);
const FOOT_BALL_END: Place = (0.084, -0.00977);
const BALL_ON_FLOOR: Place = (0.085, -ANKLE_HEIGHT);
/// A foot that bends at its toes (`simulation::toes`): how far forward of
/// the ankle the toes turn on the foot, and how far forward their bone ends,
/// both on the line of the foot's bone. The toes turn at the heads of the
/// metatarsals, about 0.72 of a foot's length from the back of its heel
/// (the figure's foot is 0.1475 of the height long, its heel 0.042 behind
/// the ankle), and the big toe's bones are about 5.5 cm long.
const TOE_JOINT_FORWARD: f64 = 0.066;
const TOE_TIP_FORWARD: f64 = 0.096;

/// Where the flesh of the trunk and head is centred on each bone, from the
/// bone's lower joint with the bone upright, and how far it reaches round
/// there. The buttocks and the back of the hips, the waist, the chest, the
/// top of the chest under the shoulders, the neck, and the head's crown and
/// jaw.
const HIPS_FLESH: Circle = ((-0.012, 0.028), 0.068);
const WAIST_FLESH: Circle = ((0.034, 0.052), 0.056);
const CHEST_FLESH: Circle = ((0.048, 0.070), 0.070);
const SHOULDERS_FLESH: Circle = ((0.036, 0.122), 0.045);
const NECK_LOW: Circle = ((0.020, 0.008), 0.031);
const NECK_HIGH: Circle = ((0.030, 0.054), 0.030);
const CROWN: Circle = ((0.016, 0.042), 0.056);
const JAW: Circle = ((0.036, -0.005), 0.036);

/// Limb radii at the joint each part starts from and at the joint it ends at.
const UPPER_ARM_RADII: (f64, f64) = (0.034, 0.027);
const FOREARM_RADII: (f64, f64) = (0.027, 0.020);
const THIGH_RADII: (f64, f64) = (0.052, 0.036);
const SHIN_RADII: (f64, f64) = (0.035, 0.022);
/// The fist: a short thick capsule round the hand's bone, about 9.5 cm
/// across.
const FIST_RADIUS: f64 = 0.027;
const FIST_FROM: f64 = 0.012;
const FIST_TO: f64 = 0.040;
/// The foot's flesh, from the point its ankle turns about: round the heel,
/// round the toes, and round the ankle.
const HEEL_FLESH: Circle = ((-0.022, 0.020 - ANKLE_HEIGHT), 0.020);
const TOES_FLESH: Circle = ((0.090, 0.0155 - ANKLE_HEIGHT), 0.0155);
const ANKLE_FLESH: Circle = ((-0.002, 0.004), 0.026);

/// Widths of the smooth blends between the trunk's parts and within a foot
/// and a forearm.
const TRUNK_BLEND: f64 = 0.030;
const NECK_BLEND: f64 = 0.024;
const FIST_BLEND: f64 = 0.010;
const FOOT_BLEND: f64 = 0.016;

/// How far past a part's shapes its field is sampled.
const FIELD_MARGIN: f64 = 0.03;

/// The two sides of the body: the lead side, farther from the viewer, whose
/// arm and leg stand toward the opponent, and the rear side, nearer the
/// viewer. A fighter facing right stands as an orthodox boxer does, its left
/// side leading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Lead,
    Rear,
}

impl Side {
    pub(crate) const BOTH: [Side; 2] = [Side::Lead, Side::Rear];

    pub(crate) fn index(self) -> usize {
        match self {
            Side::Lead => 0,
            Side::Rear => 1,
        }
    }
}

/// A foot: where the ball of it is, on the floor or lifted, and how far its
/// heel is raised, in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Foot {
    pub(crate) ball: Place,
    pub(crate) pitch: f64,
}

impl Foot {
    /// Where the ankle stands over the foot's ball, at the foot's pitch: what
    /// the leg reaches for (`Joints::of`).
    pub(crate) fn ankle(&self) -> Place {
        minus(self.ball, leaned(BALL_ON_FLOOR, self.pitch))
    }
}

/// How the figure holds itself: a handful of numbers a move sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    /// Where the hip joints are.
    pub(crate) hips: Place,
    /// How far each of the trunk's bones leans forward from upright, in
    /// radians: the pelvis, the lower back, the chest, the neck, and the
    /// head.
    pub(crate) pelvis: f64,
    pub(crate) lumbar: f64,
    pub(crate) thorax: f64,
    pub(crate) neck: f64,
    pub(crate) head: f64,
    /// How far the lead hip joint lies forward of the hips' middle along
    /// the pelvis, and the rear one behind it by as much, as the pelvis
    /// turns: 0 with the pelvis square to the viewer, half the hip joints'
    /// spread (about 0.1 body heights) with it side-on.
    pub(crate) hip_turn: f64,
    /// How far each shoulder has slid forward across the chest as the trunk
    /// turns, the lead side's first.
    pub(crate) shoulders: [f64; 2],
    /// Where each fist's knuckles are, the lead side's first.
    pub(crate) fists: [Place; 2],
    /// Each foot, the lead side's first.
    pub(crate) feet: [Foot; 2],
}

/// `v` turned `lean` radians toward the front: what stands upright leans
/// forward.
pub(crate) fn leaned(v: Place, lean: f64) -> Place {
    let (sin, cos) = (libm::sin(lean), libm::cos(lean));
    (v.0 * cos + v.1 * sin, -v.0 * sin + v.1 * cos)
}

fn plus(a: Place, b: Place) -> Place {
    (a.0 + b.0, a.1 + b.1)
}

fn minus(a: Place, b: Place) -> Place {
    (a.0 - b.0, a.1 - b.1)
}

fn times(a: Place, k: f64) -> Place {
    (a.0 * k, a.1 * k)
}

fn length(a: Place) -> f64 {
    libm::hypot(a.0, a.1)
}

/// The joint between two bones `first` and `second` long that reach from
/// `root` to `end`, bent to the side `bend` (1 counterclockwise of the line
/// from root to end, seen with the front to the right and up upward, -1
/// clockwise), and where the far bone ends: `end`, or as near it as the two
/// bones reach.
pub(crate) fn reach(root: Place, end: Place, first: f64, second: f64, bend: f64) -> (Place, Place) {
    let line = minus(end, root);
    let far = length(line);
    let span = far.clamp((first - second).abs() + 1.0e-6, first + second - 1.0e-6);
    let cosine =
        ((first * first + span * span - second * second) / (2.0 * first * span)).clamp(-1.0, 1.0);
    let angle = libm::atan2(line.1, line.0) + bend * libm::acos(cosine);
    let joint = plus(root, (first * libm::cos(angle), first * libm::sin(angle)));
    let reached = if far > 1.0e-9 {
        plus(root, times(line, span / far))
    } else {
        plus(root, (span, 0.0))
    };
    (joint, reached)
}

/// Where every joint of the figure lies in a pose, and the ends of the bones
/// that do not end at a joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Joints {
    /// The hip joints' middle, the joint at the foot of the spine, the joint
    /// between the lower back and the chest, the foot of the neck, the base
    /// of the skull, and the top of the skull's bone.
    pub(crate) hips: Place,
    pub(crate) sacrum: Place,
    pub(crate) waist: Place,
    pub(crate) neck: Place,
    pub(crate) skull_base: Place,
    pub(crate) skull_top: Place,
    /// Each side's joints, the lead side's first.
    pub(crate) hip: [Place; 2],
    pub(crate) knee: [Place; 2],
    pub(crate) ankle: [Place; 2],
    pub(crate) heel: [Place; 2],
    pub(crate) ball: [Place; 2],
    pub(crate) shoulder: [Place; 2],
    pub(crate) elbow: [Place; 2],
    pub(crate) wrist: [Place; 2],
    pub(crate) knuckles: [Place; 2],
    /// How far each of the trunk's bones leans, as the pose gave them, and
    /// each foot's pitch.
    pub(crate) leans: [f64; 5],
    pub(crate) pitch: [f64; 2],
}

/// How far the lead hip joint lies forward of the hips' middle along the
/// pelvis in every pose of the game's own fighters (`Pose::hip_turn`), the
/// rear one as far behind: the pelvis stands turned a little, the lead hip
/// forward, about 11 degrees from square.
pub(crate) const HIP_TURN: f64 = 0.010;

impl Joints {
    pub(crate) fn of(pose: &Pose) -> Self {
        let hips = pose.hips;
        let sacrum = plus(hips, leaned(PELVIS, pose.pelvis));
        let waist = plus(sacrum, leaned(LUMBAR, pose.lumbar));
        let neck = plus(waist, leaned(THORACIC, pose.thorax));
        let skull_base = plus(neck, leaned(CERVICAL, pose.neck));
        let skull_top = plus(skull_base, leaned(SKULL, pose.head));
        let mut joints = Joints {
            hips,
            sacrum,
            waist,
            neck,
            skull_base,
            skull_top,
            hip: [hips; 2],
            knee: [hips; 2],
            ankle: [hips; 2],
            heel: [hips; 2],
            ball: [hips; 2],
            shoulder: [hips; 2],
            elbow: [hips; 2],
            wrist: [hips; 2],
            knuckles: [hips; 2],
            leans: [pose.pelvis, pose.lumbar, pose.thorax, pose.neck, pose.head],
            pitch: [pose.feet[0].pitch, pose.feet[1].pitch],
        };
        for side in 0..2 {
            // The leg reaches from its hip to its ankle, the knee forward.
            let turn = if side == 0 {
                pose.hip_turn
            } else {
                -pose.hip_turn
            };
            let hip = plus(hips, leaned((turn, 0.0), pose.pelvis));
            let foot = pose.feet[side];
            let (knee, ankle) = reach(hip, foot.ankle(), THIGH, SHIN, 1.0);
            joints.hip[side] = hip;
            joints.knee[side] = knee;
            joints.ankle[side] = ankle;
            joints.heel[side] = plus(ankle, leaned(FOOT_HEEL_END, foot.pitch));
            joints.ball[side] = plus(ankle, leaned(FOOT_BALL_END, foot.pitch));
            // The arm reaches from its shoulder to its knuckles, the wrist
            // straight and the elbow below the line between them.
            let shoulder = plus(
                waist,
                leaned(
                    (SHOULDER_SEAT.0 + pose.shoulders[side], SHOULDER_SEAT.1),
                    pose.thorax,
                ),
            );
            let (elbow, knuckles) =
                reach(shoulder, pose.fists[side], UPPER_ARM, FOREARM + HAND, -1.0);
            let along = minus(knuckles, elbow);
            joints.shoulder[side] = shoulder;
            joints.elbow[side] = elbow;
            joints.wrist[side] = plus(elbow, times(along, FOREARM / (FOREARM + HAND)));
            joints.knuckles[side] = knuckles;
        }
        joints
    }

    /// Where the middle of the head is: between the crown and the jaw.
    pub(crate) fn head(&self) -> Place {
        let lean = self.leans[4];
        let crown = plus(self.skull_base, leaned(CROWN.0, lean));
        let jaw = plus(self.skull_base, leaned(JAW.0, lean));
        times(plus(crown, jaw), 0.5)
    }

    /// Where a shoulder would sit with the trunk square to the viewer, the
    /// place its slide across the chest is measured from.
    pub(crate) fn square_shoulder(&self) -> Place {
        plus(self.waist, leaned(SHOULDER_SEAT, self.leans[2]))
    }

    /// Where the joints of a back built of vertebrae lie (`simulation::spine`),
    /// from the sacrum up: the lower back's five and the waist's, the two
    /// between the three blocks of the chest's spine, and the foot of the neck.
    /// The back stands in its natural double curve, hollow at the waist and
    /// round at the chest, between the joints the figure's two rods ran
    /// between.
    pub(crate) fn back_joints(&self) -> [Place; 9] {
        let arc = |from: Place, to: Place, at: f64, bulge: f64, lean: f64| {
            plus(
                plus(times(from, 1.0 - at), times(to, at)),
                leaned((4.0 * bulge * at * (1.0 - at), 0.0), lean),
            )
        };
        let waist = plus(self.waist, leaned((WAIST_FORWARD, 0.0), self.leans[1]));
        let mut joints = [self.sacrum; 9];
        for (at, &up) in LUMBAR_UP.iter().enumerate() {
            joints[1 + at] = arc(self.sacrum, waist, up, LUMBAR_BULGE, self.leans[1]);
        }
        joints[5] = waist;
        for (at, &up) in CHEST_BLOCKS_UP.iter().enumerate() {
            joints[6 + at] = arc(waist, self.neck, up, -CHEST_BULGE, self.leans[2]);
        }
        joints[8] = self.neck;
        joints
    }

    /// The way the chest faces: forward along it, as a shoulder slides.
    pub(crate) fn chest_forward(&self) -> Place {
        leaned((1.0, 0.0), self.leans[2])
    }

    /// Where the toes of the foot on `side` turn on it, at the ball of the
    /// foot, and where their bone ends, the toes straight: both on the line
    /// of the foot's bone, which a foot with toes ends short of the first
    /// (`simulation::toes`).
    pub(crate) fn toes(&self, side: usize) -> (Place, Place) {
        let on_foot = |forward: f64| {
            plus(
                self.ankle[side],
                leaned(on_foot_bone(forward), self.pitch[side]),
            )
        };
        (on_foot(TOE_JOINT_FORWARD), on_foot(TOE_TIP_FORWARD))
    }
}

/// The point of the foot bone's line `forward` of the ankle, from the ankle,
/// with the foot flat.
fn on_foot_bone(forward: f64) -> Place {
    let along = minus(FOOT_BALL_END, FOOT_HEEL_END);
    let t = (forward - FOOT_HEEL_END.0) / along.0;
    plus(FOOT_HEEL_END, times(along, t))
}

/// How much higher the heel end of a foot's bone stands than its ball with
/// the foot flat, in body heights: than the bone's other end, or, for a
/// foot that bends at its toes, than the point they turn about
/// (`simulation::stance::FootHold::heel_rest`).
pub(crate) fn heel_above_ball(with_toes: bool) -> f64 {
    let ball = if with_toes {
        on_foot_bone(TOE_JOINT_FORWARD).1
    } else {
        FOOT_BALL_END.1
    };
    FOOT_HEEL_END.1 - ball
}

/// How high a foot's bone's heel end and ball end stand above the floor with
/// the foot flat on it, in body heights, before the sole is pressed
/// (`Materials::firm_feet`).
pub(crate) fn foot_ends_above_floor() -> (f64, f64) {
    (
        ANKLE_HEIGHT + FOOT_HEEL_END.1,
        ANKLE_HEIGHT + FOOT_BALL_END.1,
    )
}

/// How high the point the toes turn about, and their bone's end, stand above
/// the floor with the foot flat on it, in body heights, before the sole is
/// pressed (`simulation::toes`).
pub(crate) fn toes_above_floor() -> (f64, f64) {
    (
        ANKLE_HEIGHT + on_foot_bone(TOE_JOINT_FORWARD).1,
        ANKLE_HEIGHT + on_foot_bone(TOE_TIP_FORWARD).1,
    )
}

/// A joint of the figure, between two of its bones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hinge {
    /// The lower back, between the pelvis and the lumbar spine.
    Back,
    /// Between the lumbar spine and the chest's.
    Mid,
    /// The foot of the neck, and the head on the neck.
    Neck,
    Head,
    Shoulder(Side),
    Elbow(Side),
    Wrist(Side),
    Hip(Side),
    Knee(Side),
    Ankle(Side),
}

impl Hinge {
    /// Every joint of the figure that a pose turns.
    pub(crate) const ALL: [Hinge; 16] = [
        Hinge::Back,
        Hinge::Mid,
        Hinge::Neck,
        Hinge::Head,
        Hinge::Shoulder(Side::Lead),
        Hinge::Elbow(Side::Lead),
        Hinge::Wrist(Side::Lead),
        Hinge::Hip(Side::Lead),
        Hinge::Knee(Side::Lead),
        Hinge::Ankle(Side::Lead),
        Hinge::Shoulder(Side::Rear),
        Hinge::Elbow(Side::Rear),
        Hinge::Wrist(Side::Rear),
        Hinge::Hip(Side::Rear),
        Hinge::Knee(Side::Rear),
        Hinge::Ankle(Side::Rear),
    ];
}

/// Which way each bone of the figure runs in a pose: the angle of the line
/// from its first joint to its second, counterclockwise from forward as seen
/// with the front to the right, in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Directions {
    /// The pelvis from the foot of the spine to the hips, then the trunk's
    /// bones upward.
    pub(crate) pelvis: f64,
    pub(crate) lumbar: f64,
    pub(crate) thoracic: f64,
    pub(crate) cervical: f64,
    pub(crate) skull: f64,
    /// Each side's bones, the lead side's first; the foot's from its heel to
    /// its ball.
    pub(crate) upper_arm: [f64; 2],
    pub(crate) forearm: [f64; 2],
    pub(crate) hand: [f64; 2],
    pub(crate) thigh: [f64; 2],
    pub(crate) shin: [f64; 2],
    pub(crate) foot: [f64; 2],
}

impl Directions {
    /// How far `hinge`'s second bone is turned from its first, in radians,
    /// counterclockwise.
    pub(crate) fn turn(&self, hinge: Hinge) -> f64 {
        match hinge {
            Hinge::Back => self.lumbar - self.pelvis,
            Hinge::Mid => self.thoracic - self.lumbar,
            Hinge::Neck => self.cervical - self.thoracic,
            Hinge::Head => self.skull - self.cervical,
            Hinge::Shoulder(side) => self.upper_arm[side.index()] - self.thoracic,
            Hinge::Elbow(side) => self.forearm[side.index()] - self.upper_arm[side.index()],
            Hinge::Wrist(side) => self.hand[side.index()] - self.forearm[side.index()],
            Hinge::Hip(side) => self.thigh[side.index()] - self.pelvis,
            Hinge::Knee(side) => self.shin[side.index()] - self.thigh[side.index()],
            Hinge::Ankle(side) => self.foot[side.index()] - self.shin[side.index()],
        }
    }
}

impl Joints {
    pub(crate) fn directions(&self) -> Directions {
        let way = |from: Place, to: Place| libm::atan2(to.1 - from.1, to.0 - from.0);
        let sides = |from: &[Place; 2], to: &[Place; 2]| [way(from[0], to[0]), way(from[1], to[1])];
        Directions {
            pelvis: way(self.sacrum, self.hips),
            lumbar: way(self.sacrum, self.waist),
            thoracic: way(self.waist, self.neck),
            cervical: way(self.neck, self.skull_base),
            skull: way(self.skull_base, self.skull_top),
            upper_arm: sides(&self.shoulder, &self.elbow),
            forearm: sides(&self.elbow, &self.wrist),
            hand: sides(&self.wrist, &self.knuckles),
            thigh: sides(&self.hip, &self.knee),
            shin: sides(&self.knee, &self.ankle),
            foot: sides(&self.heel, &self.ball),
        }
    }
}

/// The figure standing upright, its arms hanging and its feet flat, each
/// joint at the middle its range is measured from.
pub(crate) fn upright() -> Pose {
    let hang = |shoulder: Place| (shoulder.0 + 0.004, shoulder.1 - UPPER_ARM - FOREARM - HAND);
    let mut pose = Pose {
        hips: (0.0, HIP_HEIGHT),
        pelvis: 0.0,
        lumbar: 0.0,
        thorax: 0.0,
        neck: 0.0,
        head: 0.0,
        hip_turn: HIP_TURN,
        shoulders: [0.0; 2],
        fists: [(0.0, 0.0); 2],
        feet: [Foot {
            ball: (BALL_ON_FLOOR.0, 0.0),
            pitch: 0.0,
        }; 2],
    };
    let shoulder = Joints::of(&pose).square_shoulder();
    pose.fists = [hang(shoulder); 2];
    pose
}

/// The fighting stance the body is built in, standing where its hips are
/// over the floor's zero: an orthodox boxer's, the lead foot and shoulder
/// toward the opponent, the knees a little bent, the trunk leaning in with
/// the chin down, the rear heel off the floor, the lead fist out in front of
/// the face and the rear fist by the chin, the elbows down in front of the
/// ribs.
pub(crate) fn stance() -> Pose {
    let mut pose = Pose {
        hips: (0.0, 0.495),
        pelvis: 0.05,
        lumbar: 0.10,
        thorax: 0.20,
        neck: 0.28,
        head: 0.14,
        hip_turn: HIP_TURN,
        shoulders: [0.050, -0.035],
        fists: [(0.0, 0.0); 2],
        feet: [
            Foot {
                ball: (0.235, 0.0),
                pitch: 0.0,
            },
            Foot {
                ball: (-0.075, 0.0),
                pitch: 0.32,
            },
        ],
    };
    // The fists stand by the head, wherever the trunk's lean puts it.
    let head = Joints::of(&pose).head();
    pose.fists = guard_fists(head);
    pose
}

/// A boxer's stance, which a movement AI's fighter is built in and stands in
/// (`Stance::Boxer`, `Materials::boxer_stance`), and which the recordings it
/// learns from are laid on: as the recorded boxer stands at the start of
/// every take (ACCAD's Male 2, `src/recorded`), the hips between the feet
/// and turned side-on, the hip joints 0.065 to 0.077 body heights apart
/// along the floor where [`stance`]'s are 0.020 (about 45 degrees from
/// square: AIBA's coaches' manual turns a stance about 45), and the rear
/// leg reaching back from the hip nearly straight, its thigh 10 to 20
/// degrees behind the hip, where [`stance`]'s rear leg folds forward under
/// the hips, its knee bent 46 degrees and its ankle turned 21 degrees up, 2
/// from the end of its range, so that every recorded step asked it past
/// that end (`training::print_recording_ranges`). The rear foot stands on
/// its ball with its heel up (the manual: the rear heel a little up), which
/// lifts its ankle, so the rear leg reaches 0.22 body heights back to keep
/// the knee bent about 27 degrees and the ankle turned 10 up. The lead foot
/// stands a little nearer, so that the weight lies between the feet.
pub(crate) fn boxer_stance() -> Pose {
    let mut pose = Pose {
        hips: (0.0, 0.510),
        pelvis: 0.05,
        lumbar: 0.10,
        thorax: 0.20,
        neck: 0.28,
        head: 0.14,
        hip_turn: 0.035,
        shoulders: [0.050, -0.035],
        fists: [(0.0, 0.0); 2],
        feet: [
            Foot {
                ball: (0.200, 0.0),
                pitch: 0.0,
            },
            Foot {
                ball: (-0.160, 0.0),
                pitch: 0.45,
            },
        ],
    };
    let head = Joints::of(&pose).head();
    pose.fists = guard_fists(head);
    pose
}

/// The stance a side-view fighter is built in and stands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Stance {
    /// The game's own fighters' ([`stance`]).
    #[default]
    Classic,
    /// A boxer's, the hips turned side-on and the rear leg reaching back
    /// ([`boxer_stance`]): a movement AI's fighter's
    /// (`Materials::boxer_stance`).
    Boxer,
}

impl Stance {
    #[cfg(test)]
    pub(crate) const ALL: [Stance; 2] = [Stance::Classic, Stance::Boxer];

    /// The stance a fighter built with `boxer` (`Materials::boxer_stance`)
    /// stands in.
    pub(crate) fn of(boxer: bool) -> Stance {
        if boxer {
            Stance::Boxer
        } else {
            Stance::Classic
        }
    }

    pub(crate) fn pose(self) -> Pose {
        match self {
            Stance::Classic => stance(),
            Stance::Boxer => boxer_stance(),
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Stance::Classic => 0,
            Stance::Boxer => 1,
        }
    }
}

/// The key poses a fighter gets up off the floor through
/// (`simulation::rise`), each with its hips over the floor's zero. People
/// rise from their backs most simply by curling up to sit, coming to a
/// squat, and standing (VanSant 1988); a humanoid robot got up from its back
/// and its front, a hundred times in a hundred, through a handful of key
/// poses, each standing still on what touched the floor, with one short tip
/// over its feet between them (Stückler, Schwenk and Behnke 2006). From the
/// back: sat up onto the hands, the feet drawn in as far apart as they stand
/// in the stance; the hips lifted toward the heels between hands and feet;
/// and tipped forward over the feet into a crouch (`crouching`), from which
/// it stands as it comes up out of a duck. From the front: up onto hands and
/// knees; then the lead foot forward onto the floor, down on the rear knee
/// (`kneeling`), and up. Each gets its feet to where the stance has them on
/// the way, so that standing up needs no step.
pub(crate) fn sitting_up() -> Pose {
    let mut pose = Pose {
        hips: (0.0, 0.062),
        pelvis: -0.55,
        lumbar: -0.45,
        thorax: -0.30,
        neck: 0.05,
        head: 0.05,
        hip_turn: HIP_TURN,
        shoulders: [0.0; 2],
        fists: [(0.0, 0.0); 2],
        feet: [
            Foot {
                ball: (0.50, 0.0),
                pitch: 0.0,
            },
            Foot {
                ball: (0.19, 0.0),
                pitch: 0.0,
            },
        ],
    };
    pose.fists = hands_behind(&pose);
    pose
}

/// The hips lifted toward the heels, the weight between the hands behind
/// and the feet.
pub(crate) fn bridging() -> Pose {
    let mut pose = Pose {
        hips: (0.0, 0.16),
        pelvis: -0.95,
        lumbar: -0.90,
        thorax: -0.80,
        neck: -0.15,
        head: 0.10,
        hip_turn: HIP_TURN,
        shoulders: [0.0; 2],
        fists: [(0.0, 0.0); 2],
        feet: [
            Foot {
                ball: (0.43, 0.0),
                pitch: 0.0,
            },
            Foot {
                ball: (0.12, 0.0),
                pitch: 0.45,
            },
        ],
    };
    pose.fists = hands_behind(&pose);
    pose
}

/// How far a crouch lowers the stance's hips, in body heights, to 0.27 of
/// the height up: a deep squat, its knees bent near their furthest.
pub(crate) const CROUCH_DROP: f64 = 0.225;

/// `pose` crouched down, `amount` of the way from it to a deep crouch: the
/// hips lowered and the trunk folded forward over the knees, the weight
/// kept over the feet as the stance keeps it (`keep_the_weight`), as a
/// person comes up off the floor (`simulation::mover`, `Mover::crouch`).
pub(crate) fn crouched(pose: &Pose, amount: f64) -> Pose {
    let mut deep = *pose;
    deep.hips.1 -= CROUCH_DROP * amount;
    deep.pelvis += 0.35 * amount;
    deep.lumbar += 0.45 * amount;
    deep.thorax += 0.30 * amount;
    deep.neck += 0.10 * amount;
    deep
}

/// The stance crouched all the way down: where a fighter that tipped onto
/// its feet stands up from.
pub(crate) fn crouching() -> Pose {
    let mut pose = crouched(&stance(), 1.0);
    keep_the_weight(&mut pose, &stance());
    let head = Joints::of(&pose).head();
    pose.fists = guard_fists(head);
    pose
}

/// Down on the rear knee, the rear foot behind on its toes and the lead
/// foot flat on the floor in front, the lead glove on the lead knee, its
/// feet as far apart as the stance has them: where a boxer waits out a
/// count, and stands up from.
pub(crate) fn kneeling() -> Pose {
    Pose {
        hips: (0.0, 0.285),
        pelvis: 0.05,
        lumbar: 0.12,
        thorax: 0.22,
        neck: 0.30,
        head: 0.14,
        hip_turn: HIP_TURN,
        shoulders: [0.03, -0.02],
        fists: [(0.25, 0.33), (0.16, 0.48)],
        feet: [
            Foot {
                ball: (0.055, 0.0),
                pitch: 0.0,
            },
            Foot {
                ball: (-0.255, 0.0),
                pitch: 1.30,
            },
        ],
    }
}

/// Up on both knees, the trunk upright over them and the feet behind on
/// their toes: where a fighter getting up from its front brings its lead
/// foot forward from. Brought forward from hands and knees, the trunk lying
/// forward, the lead foot stopped short under the hips, its hip bent as far
/// as it goes.
pub(crate) fn kneeling_up() -> Pose {
    let mut pose = kneeling();
    pose.pelvis = 0.05;
    pose.lumbar = 0.10;
    pose.thorax = 0.18;
    pose.neck = 0.28;
    pose.head = 0.12;
    pose.feet[0] = pose.feet[1];
    let head = Joints::of(&pose).head();
    pose.fists = guard_fists(head);
    pose
}

/// On hands and knees, the hands under the shoulders and the knees under
/// the hips, the feet behind on their toes.
pub(crate) fn on_all_fours() -> Pose {
    let mut pose = Pose {
        hips: (0.0, 0.27),
        pelvis: 1.45,
        lumbar: 1.50,
        thorax: 1.40,
        neck: 1.00,
        head: 0.70,
        hip_turn: HIP_TURN,
        shoulders: [0.0; 2],
        fists: [(0.0, 0.0); 2],
        feet: [
            Foot {
                ball: (-0.26, 0.0),
                pitch: 1.25,
            },
            Foot {
                ball: (-0.255, 0.0),
                pitch: 1.30,
            },
        ],
    };
    let shoulders = Joints::of(&pose).shoulder;
    pose.fists = shoulders.map(|shoulder| (shoulder.0 + 0.02, 0.02));
    pose
}

/// Where hands planted on the floor under a pose's shoulders are, a little
/// behind them, the arms nearly straight, as a person props themselves up
/// sitting: planted at the arms' reach behind the shoulders instead, they
/// asked the shoulders to swing back past their range (about 55 degrees),
/// and one hand never reached the floor while the other was levered over it
/// until its wrist tore.
fn hands_behind(pose: &Pose) -> [Place; 2] {
    Joints::of(pose)
        .shoulder
        .map(|shoulder| (shoulder.0 - 0.04, 0.02))
}

/// Where a side-view fighter's bones lie, in its own frame, each from its
/// first end to its second as the body is built (`simulation::fighter`): the
/// pelvis from the foot of the spine down to the hips, the spine's bones
/// upward, each foot from its heel to its ball; and each fist's knuckles.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BonePlaces {
    pub(crate) pelvis: (Place, Place),
    pub(crate) lumbar: (Place, Place),
    pub(crate) thoracic: (Place, Place),
    pub(crate) cervical: (Place, Place),
    pub(crate) skull: (Place, Place),
    pub(crate) feet: [(Place, Place); 2],
    pub(crate) knuckles: [Place; 2],
}

/// The pose a body whose bones lie at `bones` is in: the one whose joints
/// [`Joints::of`] puts where they are, its hips at the pelvis's lower end,
/// each of the trunk's bones leaning as it lies, each fist at its knuckles
/// and each foot as it stands or lies. Getting up begins from it, so that
/// the body's muscles are asked first for where they already are.
pub(crate) fn measured(bones: &BonePlaces) -> Pose {
    let way = |v: Place| libm::atan2(v.1, v.0);
    // A bone `built` from its joint, leaned by `lean`, runs `built`'s way
    // turned back by `lean`.
    let lean = |built: Place, from: Place, to: Place| wrap(way(built) - way(minus(to, from)));
    let (sacrum_end, hips) = bones.pelvis;
    let mut pose = Pose {
        hips,
        pelvis: lean(PELVIS, hips, sacrum_end),
        lumbar: lean(LUMBAR, bones.lumbar.0, bones.lumbar.1),
        thorax: lean(THORACIC, bones.thoracic.0, bones.thoracic.1),
        neck: lean(CERVICAL, bones.cervical.0, bones.cervical.1),
        head: lean(SKULL, bones.skull.0, bones.skull.1),
        hip_turn: HIP_TURN,
        shoulders: [0.0; 2],
        fists: bones.knuckles,
        feet: [Foot {
            ball: (0.0, 0.0),
            pitch: 0.0,
        }; 2],
    };
    for side in 0..2 {
        let (heel, ball) = bones.feet[side];
        let pitch = wrap(way(minus(FOOT_BALL_END, FOOT_HEEL_END)) - way(minus(ball, heel)));
        let ankle = minus(heel, leaned(FOOT_HEEL_END, pitch));
        pose.feet[side] = Foot {
            ball: plus(ankle, leaned(BALL_ON_FLOOR, pitch)),
            pitch,
        };
    }
    pose
}

/// The pose `t` of the way from `a` to `b`, field by field.
pub(crate) fn blend(a: &Pose, b: &Pose, t: f64) -> Pose {
    let mix = |x: f64, y: f64| x + (y - x) * t;
    let place = |p: Place, q: Place| (mix(p.0, q.0), mix(p.1, q.1));
    let mut pose = *a;
    pose.hips = place(a.hips, b.hips);
    pose.pelvis = mix(a.pelvis, b.pelvis);
    pose.lumbar = mix(a.lumbar, b.lumbar);
    pose.thorax = mix(a.thorax, b.thorax);
    pose.neck = mix(a.neck, b.neck);
    pose.head = mix(a.head, b.head);
    pose.hip_turn = mix(a.hip_turn, b.hip_turn);
    for side in 0..2 {
        pose.shoulders[side] = mix(a.shoulders[side], b.shoulders[side]);
        pose.fists[side] = place(a.fists[side], b.fists[side]);
        pose.feet[side].ball = place(a.feet[side].ball, b.feet[side].ball);
        pose.feet[side].pitch = mix(a.feet[side].pitch, b.feet[side].pitch);
    }
    pose
}

/// `angle` brought within a half turn of zero.
fn wrap(angle: f64) -> f64 {
    let turn = 2.0 * PI;
    angle - turn * libm::floor((angle + PI) / turn)
}

/// How high off the floor a heel or a ball may be, in body heights, and
/// still bear weight on it.
const FOOT_ON_FLOOR: f64 = 0.01;

/// How far inside the stretch of floor the feet touch a move keeps the
/// weight, as a share of its length.
const WEIGHT_MARGIN: f64 = 0.15;

/// Where the body's centre of mass lies standing as `joints` place it, in
/// body heights: each part's share of a man's mass (de Leva 1996) at the
/// middle of its segment, the trunk in its lower, middle, and upper parts,
/// and each arm, light and close to the shoulder in a guard, at the
/// shoulder.
pub(crate) fn centre_of_mass(joints: &Joints) -> Place {
    let middle = |a: Place, b: Place| ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
    let mut parts = vec![
        (0.0694, middle(joints.skull_base, joints.skull_top)),
        (0.1117, middle(joints.hips, joints.sacrum)),
        (0.1633, middle(joints.sacrum, joints.waist)),
        (0.1596, middle(joints.waist, joints.neck)),
    ];
    for side in 0..2 {
        parts.push((0.0271 + 0.0223, joints.shoulder[side]));
        parts.push((0.1416, middle(joints.hip[side], joints.knee[side])));
        parts.push((0.0433, middle(joints.knee[side], joints.ankle[side])));
        parts.push((0.0137, middle(joints.heel[side], joints.ball[side])));
    }
    let mass: f64 = parts.iter().map(|part| part.0).sum();
    let (x, y) = parts.iter().fold((0.0, 0.0), |sum, &(share, at)| {
        (sum.0 + share * at.0, sum.1 + share * at.1)
    });
    (x / mass, y / mass)
}

/// Moves `pose`'s hips across so that its centre of mass lies where
/// `stance`'s would with its hips where `pose` had them: a move sets where
/// the hips go, and so where the weight goes, and the body keeps the weight
/// there however the move bends the trunk, as a person ducking sits back
/// on their heels. Carried by a hold from nowhere, the duck folded the
/// trunk forward over hips that stayed put; standing on its own legs, its
/// centre of mass ran past the front foot's toes and the fighter fell on
/// its face.
pub(crate) fn keep_the_weight(pose: &mut Pose, stance: &Pose) {
    let built = Joints::of(stance);
    let mut wanted = centre_of_mass(&built).0 + (pose.hips.0 - stance.hips.0);
    // No move puts the weight where the feet cannot hold it: over the
    // stretch of floor the feet touch, from the back of the rearmost to the
    // front of the foremost, inside its ends by a margin. A lean back that
    // took the hips as far back as it asked put the weight 2.6 cm in front
    // of the rear foot's ball, all the floor that foot touched with its heel
    // raised, and the fighter tipped over backward.
    let joints = Joints::of(pose);
    let touching: Vec<f64> = (0..2)
        .flat_map(|side| [joints.heel[side], joints.ball[side]])
        .filter(|place| place.1 < FOOT_ON_FLOOR)
        .map(|place| place.0)
        .collect();
    if let (Some(back), Some(front)) = (
        touching.iter().copied().reduce(f64::min),
        touching.iter().copied().reduce(f64::max),
    ) {
        let margin = (front - back) * WEIGHT_MARGIN;
        if front - back > 2.0 * margin && front > back {
            wanted = wanted.clamp(back + margin, front - margin);
        }
    }
    // Shifting the hips shifts the trunk with them and the legs part of the
    // way, about four fifths of the body's mass; a few turns settle it.
    for _ in 0..3 {
        let centre = centre_of_mass(&Joints::of(pose)).0;
        pose.hips.0 += (wanted - centre) / 0.8;
    }
}

/// How thick the flesh over the skull is where a side view shows it, in
/// body heights (living men measured by ultrasound, De Greef et al. 2006,
/// doi:10.1016/j.forsciint.2006.02.034; Stephan and Simpson 2008): the scalp
/// and the forehead about 6 mm, the bridge of the nose 7, the upper lip 12,
/// the chin 11, under the chin 7.5, and over the angle of the jaw about 14.
const SCALP: f64 = 6.0 / 1750.0;
const UPPER_LIP: f64 = 12.0 / 1750.0;
const CHIN: f64 = 11.0 / 1750.0;
const UNDER_CHIN: f64 = 7.5 / 1750.0;
const JAW_ANGLE: f64 = 14.0 / 1750.0;
/// Where the jaw's joint sits from the base of the skull, the head upright:
/// just in front of the ear, a centimetre or so in front of the ear's
/// opening (anatomy texts), which lies a little behind the middle of the
/// head's length.
const JAW_JOINT: Place = (0.008, 0.009);
/// The bones of a clenched fist under its skin, in body heights: about 3.5
/// mm of skin and tendon over the knuckles and the backs of the fingers
/// folded under them (no study measures it; skin of the back of the hand
/// 1-1.5 mm and the extensor tendon's hood over a knuckle 1.5-2), and the
/// wrist's small bones about 2 cm deep.
const KNUCKLE_SKIN: f64 = 3.5 / 1750.0;
const WRIST_BONES: f64 = 0.010;

/// The skull seen from the side under the head's flesh: the cranium, the
/// face, and the jaw held clenched to it, as a boxer's is behind a
/// mouthguard, as places round its outline in the figure's frame with the
/// figure's joints at `joints`, counterclockwise. The mannequin's head has
/// no nose or lips, so the bone follows its outline in, as deep as the
/// flesh over each part of a real skull lies.
pub(crate) fn skull_outline(joints: &Joints) -> Vec<Place> {
    let (crown, crown_radius) = CROWN;
    let (jaw, jaw_radius) = JAW;
    let round = |centre: Place, radius: f64, angle: f64| {
        plus(
            centre,
            (radius * libm::cos(angle), radius * libm::sin(angle)),
        )
    };
    let mut upright: Vec<Place> = Vec::new();
    // Over the brow and the crown to the back of the head.
    let (brow, occiput) = (-0.30, 3.85);
    let arcs = 18;
    for k in 0..=arcs {
        let angle = brow + (occiput - brow) * k as f64 / arcs as f64;
        upright.push(round(crown, crown_radius - SCALP, angle));
    }
    // Under the back of the skull to the bone behind the ear, up in front
    // of it to the jaw's joint, and down the back of the jaw to its angle.
    upright.extend([
        (-0.012, -0.001),
        (-0.004, -0.004),
        (0.004, 0.004),
        JAW_JOINT,
        (0.010, -0.002),
    ]);
    // Along the jaw's lower edge from its angle, under the chin, to the
    // chin, the flesh thinning from the angle to under the chin and
    // thickening again on the chin.
    let (angle_at, under, chin_at) = (-2.60, -PI / 2.0, -0.25);
    let jaw_arcs = 10;
    for k in 0..=jaw_arcs {
        let angle = angle_at + (chin_at - angle_at) * k as f64 / jaw_arcs as f64;
        let flesh = if angle < under {
            JAW_ANGLE + (UNDER_CHIN - JAW_ANGLE) * (angle - angle_at) / (under - angle_at)
        } else {
            UNDER_CHIN + (CHIN - UNDER_CHIN) * (angle - under) / (chin_at - under)
        };
        upright.push(round(jaw, jaw_radius - flesh, angle));
    }
    // Up the face, behind the mouth and the upper lip, to the brow.
    let face = crown.0 + crown_radius;
    upright.extend([
        (face - UPPER_LIP, -0.003),
        (face - UPPER_LIP, 0.008),
        (face - CHIN, 0.017),
    ]);
    upright
        .into_iter()
        .map(|place| plus(joints.skull_base, leaned(place, joints.leans[4])))
        .collect()
}

/// The bones of the fist on `side` seen from the side under its skin: the
/// knuckles and the backs of the fingers folded under them filling its
/// front, narrowing back over the palm to the small bones of the wrist, as
/// places round its outline in the figure's frame with the figure's joints
/// at `joints`, counterclockwise.
pub(crate) fn fist_outline(joints: &Joints, side: Side) -> Vec<Place> {
    let side = side.index();
    let wrist = joints.wrist[side];
    let along = times(minus(joints.knuckles[side], wrist), 1.0 / HAND);
    let across = (-along.1, along.0);
    let radius = FIST_RADIUS - KNUCKLE_SKIN;
    let mut own: Vec<Place> = Vec::new();
    let arcs = 8;
    for k in 0..=arcs {
        let angle = -PI / 2.0 + PI * k as f64 / arcs as f64;
        own.push((
            FIST_TO + radius * libm::cos(angle),
            radius * libm::sin(angle),
        ));
    }
    own.extend([
        (FIST_FROM + 0.012, radius),
        (FIST_FROM, radius - 0.006),
        (0.003, WRIST_BONES),
        (0.003, -WRIST_BONES),
        (FIST_FROM, -(radius - 0.006)),
        (FIST_FROM + 0.012, -radius),
    ]);
    own.into_iter()
        .map(|(x, y)| plus(wrist, plus(times(along, x), times(across, y))))
        .collect()
}

/// Places round a circle of `radius` about `centre`, `count` steps from the
/// angle `from` to the angle `to`, both ends in.
fn arc(centre: Place, radius: (f64, f64), from: f64, to: f64, count: usize) -> Vec<Place> {
    (0..=count)
        .map(|k| {
            let angle = from + (to - from) * k as f64 / count as f64;
            plus(
                centre,
                (radius.0 * libm::cos(angle), radius.1 * libm::sin(angle)),
            )
        })
        .collect()
}

/// What a drawing shows on the skull besides its outline
/// (`skull_outline`), so it reads as a skull seen from the side: its
/// hollows, the eye socket, the opening of the nose, and the ear's; and its
/// lines, the edge of the jaw against the skull from the front teeth back
/// along them and up to its joint in front of the ear, the teeth, and the
/// cheekbone's arch. Places in the figure's frame, as the outline's. They
/// are where an adult's lie on a head this size (anatomy texts' side views:
/// the socket about a third of the way down the face and 15 to 20 mm behind
/// the brow, the nose's opening under it, the teeth level with the mouth);
/// the simulation does nothing with them.
pub(crate) fn skull_marks(joints: &Joints) -> (Vec<Vec<Place>>, Vec<Vec<Place>>) {
    let face = CROWN.0 .0 + CROWN.1;
    let mouth = JAW.0 .1 + 0.001;
    let front = face - UPPER_LIP;
    let socket = arc((face - 0.0185, 0.0315), (0.0062, 0.0082), 0.0, 2.0 * PI, 12);
    let nose = vec![
        (front - 0.0006, 0.0200),
        (front - 0.0085, 0.0120),
        (front - 0.0006, 0.0075),
    ];
    let ear = arc((0.0035, 0.0125), (0.0021, 0.0021), 0.0, 2.0 * PI, 8);
    // The jaw's upper edge: along the teeth, up the front of its branch to
    // the tip the chewing muscle pulls on, and through the notch behind it
    // to the head that sits in the joint.
    let jaw = vec![
        (front, mouth),
        (front - 0.013, mouth - 0.0008),
        (front - 0.025, mouth),
        (0.0310, 0.0025),
        (0.0262, 0.0092),
        (0.0195, 0.0068),
        (0.0125, 0.0096),
        JAW_JOINT,
    ];
    let mut lines = vec![jaw];
    // The teeth, upper and lower, each a short stroke across the line
    // where they meet.
    for k in 0..6 {
        let x = front - 0.0015 - 0.0042 * k as f64;
        lines.push(vec![(x, mouth + 0.0026), (x, mouth - 0.0026)]);
    }
    // The cheekbone's arch, from under the socket back to the ear.
    lines.push(vec![
        (face - 0.0215, 0.0205),
        (0.0340, 0.0178),
        (0.0140, 0.0170),
    ]);
    let placed = |marks: Vec<Vec<Place>>| -> Vec<Vec<Place>> {
        marks
            .into_iter()
            .map(|mark| {
                mark.into_iter()
                    .map(|place| plus(joints.skull_base, leaned(place, joints.leans[4])))
                    .collect()
            })
            .collect()
    };
    (placed(vec![socket, nose, ear]), placed(lines))
}

/// What a drawing shows on the bones of the fist on `side` besides their
/// outline (`fist_outline`): the lines between the bones of the fingers
/// folded round the palm, the hollow of the hand inside them and the
/// joints across them, the knuckles' first. Places in the figure's frame,
/// as the outline's; the simulation does nothing with them.
pub(crate) fn fist_marks(joints: &Joints, side: Side) -> (Vec<Vec<Place>>, Vec<Vec<Place>>) {
    let side = side.index();
    let wrist = joints.wrist[side];
    let along = times(minus(joints.knuckles[side], wrist), 1.0 / HAND);
    let across = (-along.1, along.0);
    let radius = FIST_RADIUS - KNUCKLE_SKIN;
    let inner = radius * 0.52;
    let centre = (FIST_TO, 0.0);
    let mut lines = vec![arc(centre, (inner, inner), -2.2, 2.2, 14)];
    for angle in [0.95_f64, 0.08, -0.88] {
        let way = (libm::cos(angle), libm::sin(angle));
        lines.push(vec![
            plus(centre, times(way, inner)),
            plus(centre, times(way, radius)),
        ]);
    }
    let placed = lines
        .into_iter()
        .map(|line| {
            line.into_iter()
                .map(|(x, y)| plus(wrist, plus(times(along, x), times(across, y))))
                .collect()
        })
        .collect();
    (Vec::new(), placed)
}

/// Where the stance holds the fists' knuckles for a head at `head`: the lead
/// fist out in front at the height of the chin, the rear fist under the
/// chin, both below the face and, in a real stance, one each side of the
/// line a straight punch comes down.
pub(crate) fn guard_fists(head: Place) -> [Place; 2] {
    [plus(head, (0.168, -0.060)), plus(head, (0.090, -0.080))]
}

/// Where a block holds the fists' knuckles for a head at `head`: both at
/// the brow, each straight above its elbow, so the forearms stand upright
/// between the face and a punch. Held closer in, the forearms leaned back
/// from elbows out in front, and a fist that met them slid up and over
/// them.
pub(crate) fn block_fists(head: Place) -> [Place; 2] {
    [plus(head, (0.155, 0.010)), plus(head, (0.095, 0.004))]
}

/// Where a low block holds the fists' knuckles for a head at `head`: down
/// in front of the lower chest, the forearms hanging over the belly and the
/// liver with the elbows tucked to the sides, as boxers drop their elbows
/// onto their ribs against body punches; the face behind them is open.
pub(crate) fn low_block_fists(head: Place) -> [Place; 2] {
    [plus(head, (0.140, -0.200)), plus(head, (0.090, -0.215))]
}

/// A part of the figure with flesh of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    UpperArm(Side),
    Forearm(Side),
    Thigh(Side),
    Shin(Side),
    Foot(Side),
    Trunk,
}

impl Part {
    /// The figure's parts from the farthest from the viewer to the nearest:
    /// the order they lie over one another in, and are drawn in.
    pub(crate) const FAR_TO_NEAR: [Part; 11] = [
        Part::UpperArm(Side::Lead),
        Part::Forearm(Side::Lead),
        Part::Thigh(Side::Lead),
        Part::Shin(Side::Lead),
        Part::Foot(Side::Lead),
        Part::Trunk,
        Part::Thigh(Side::Rear),
        Part::Shin(Side::Rear),
        Part::Foot(Side::Rear),
        Part::UpperArm(Side::Rear),
        Part::Forearm(Side::Rear),
    ];
}

/// A place as the fields take it: `u` forward, `v` down from one body
/// height above the floor.
fn field_place(place: Place) -> Landmark {
    (place.0, 1.0 - place.1)
}

/// The signed distance, in body heights, from `p` to the outline of `part`
/// with the figure's joints at `joints`; negative inside.
pub(crate) fn part_distance(part: Part, joints: &Joints, p: Place) -> f64 {
    let p = field_place(p);
    let round = |at: Place, radius: f64| -> Circle { (field_place(at), radius) };
    let limb = |from: Place, to: Place, radii: (f64, f64)| {
        capsule(p, round(from, radii.0), round(to, radii.1))
    };
    match part {
        Part::UpperArm(side) => {
            let side = side.index();
            limb(joints.shoulder[side], joints.elbow[side], UPPER_ARM_RADII)
        }
        Part::Forearm(side) => {
            let side = side.index();
            let (elbow, wrist) = (joints.elbow[side], joints.wrist[side]);
            let along = times(minus(joints.knuckles[side], wrist), 1.0 / HAND);
            let fist = limb(
                plus(wrist, times(along, FIST_FROM)),
                plus(wrist, times(along, FIST_TO)),
                (FIST_RADIUS, FIST_RADIUS),
            );
            smooth_union(limb(elbow, wrist, FOREARM_RADII), fist, FIST_BLEND)
        }
        Part::Thigh(side) => {
            let side = side.index();
            limb(joints.hip[side], joints.knee[side], THIGH_RADII)
        }
        Part::Shin(side) => {
            let side = side.index();
            limb(joints.knee[side], joints.ankle[side], SHIN_RADII)
        }
        Part::Foot(side) => {
            let side = side.index();
            let (ankle, pitch) = (joints.ankle[side], joints.pitch[side]);
            let at = |shape: Circle| round(plus(ankle, leaned(shape.0, pitch)), shape.1);
            let (round_ankle, radius) = at(ANKLE_FLESH);
            smooth_union(
                capsule(p, at(HEEL_FLESH), at(TOES_FLESH)),
                length(minus(p, round_ankle)) - radius,
                FOOT_BLEND,
            )
        }
        Part::Trunk => {
            let on = |joint: Place, lean: f64, shape: Circle| {
                round(plus(joint, leaned(shape.0, lean)), shape.1)
            };
            let [pelvis, lumbar, thorax, neck, head] = joints.leans;
            let hips = on(joints.hips, pelvis, HIPS_FLESH);
            let waist = on(joints.sacrum, lumbar, WAIST_FLESH);
            let chest = on(joints.waist, thorax, CHEST_FLESH);
            let shoulders = on(joints.waist, thorax, SHOULDERS_FLESH);
            let neck_low = on(joints.neck, neck, NECK_LOW);
            let neck_high = on(joints.neck, neck, NECK_HIGH);
            let crown = on(joints.skull_base, head, CROWN);
            let jaw = on(joints.skull_base, head, JAW);
            let mut trunk = capsule(p, hips, waist);
            for (from, to) in [(waist, chest), (chest, shoulders)] {
                trunk = smooth_union(trunk, capsule(p, from, to), TRUNK_BLEND);
            }
            let head = capsule(p, crown, jaw);
            let neck = capsule(p, neck_low, neck_high);
            smooth_union(smooth_union(trunk, neck, NECK_BLEND), head, NECK_BLEND)
        }
    }
}

/// The field of `part` with the figure's joints at `joints`, sampled over the
/// box that holds it.
pub(crate) fn part_field(part: Part, joints: &Joints) -> SilhouetteField {
    let mut low = (f64::INFINITY, f64::INFINITY);
    let mut high = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut hold = |at: Place, radius: f64| {
        low = (low.0.min(at.0 - radius), low.1.min(at.1 - radius));
        high = (high.0.max(at.0 + radius), high.1.max(at.1 + radius));
    };
    match part {
        Part::UpperArm(side) => {
            let side = side.index();
            hold(joints.shoulder[side], UPPER_ARM_RADII.0);
            hold(joints.elbow[side], UPPER_ARM_RADII.0);
        }
        Part::Forearm(side) => {
            let side = side.index();
            hold(joints.elbow[side], FOREARM_RADII.0);
            hold(joints.knuckles[side], FIST_RADIUS + 0.01);
        }
        Part::Thigh(side) => {
            let side = side.index();
            hold(joints.hip[side], THIGH_RADII.0);
            hold(joints.knee[side], THIGH_RADII.0);
        }
        Part::Shin(side) => {
            let side = side.index();
            hold(joints.knee[side], SHIN_RADII.0);
            hold(joints.ankle[side], SHIN_RADII.0);
        }
        Part::Foot(side) => {
            let side = side.index();
            hold(joints.ankle[side], 0.14);
        }
        Part::Trunk => {
            hold(joints.hips, 0.12);
            hold(joints.waist, 0.14);
            hold(joints.neck, 0.12);
            hold(joints.skull_top, 0.12);
        }
    }
    let (low, high) = (
        (low.0 - FIELD_MARGIN, low.1 - FIELD_MARGIN),
        (high.0 + FIELD_MARGIN, high.1 + FIELD_MARGIN),
    );
    // `v` runs down from one body height above the floor.
    SilhouetteField::sampled((low.0, high.0), (1.0 - high.1, 1.0 - low.1), |(u, v)| {
        part_distance(part, joints, (u, 1.0 - v))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standing upright with the arms hanging, the figure is as tall as a
    /// body height and its joints stand where a man's do.
    #[test]
    fn the_figure_stands_a_body_height_tall() {
        let pose = Pose {
            hips: (0.0, HIP_HEIGHT),
            pelvis: 0.0,
            lumbar: 0.0,
            thorax: 0.0,
            neck: 0.0,
            head: 0.0,
            hip_turn: HIP_TURN,
            shoulders: [0.0; 2],
            fists: [(0.0, 0.3); 2],
            feet: [Foot {
                ball: (BALL_ON_FLOOR.0, 0.0),
                pitch: 0.0,
            }; 2],
        };
        let joints = Joints::of(&pose);
        let top = (0..400)
            .map(|step| 1.2 - step as f64 * 0.001)
            .find(|&y| part_distance(Part::Trunk, &joints, (0.01, y)) < 0.0)
            .unwrap();
        assert!((top - 1.0).abs() < 0.01, "the crown stands at {top}");
        assert!((joints.shoulder[0].1 - 0.818).abs() < 0.002);
        assert!((joints.knee[0].1 - 0.285).abs() < 0.002);
        // The sole lies on the floor.
        let sole = part_distance(Part::Foot(Side::Lead), &joints, (0.02, 0.0));
        assert!(sole.abs() < 0.004, "the sole lies {sole} off the floor");
    }

    /// In each stance every bone's line runs inside its own part's flesh.
    #[test]
    fn the_stances_bones_run_inside_their_flesh() {
        for stance in Stance::ALL {
            bones_run_inside_their_flesh(&Joints::of(&stance.pose()));
        }
    }

    fn bones_run_inside_their_flesh(joints: &Joints) {
        let joints = *joints;
        let inside = |part: Part, from: Place, to: Place, margin: f64| {
            for step in 0..=10 {
                let t = step as f64 / 10.0;
                let at = plus(times(from, 1.0 - t), times(to, t));
                let distance = part_distance(part, &joints, at);
                assert!(
                    distance < -margin,
                    "{part:?} is {distance:.4} from its outline at {at:?}"
                );
            }
        };
        for side in Side::BOTH {
            let s = side.index();
            inside(
                Part::UpperArm(side),
                joints.shoulder[s],
                joints.elbow[s],
                0.015,
            );
            inside(
                Part::Forearm(side),
                joints.elbow[s],
                joints.knuckles[s],
                0.012,
            );
            inside(Part::Thigh(side), joints.hip[s], joints.knee[s], 0.020);
            inside(Part::Shin(side), joints.knee[s], joints.ankle[s], 0.012);
            inside(Part::Foot(side), joints.heel[s], joints.ball[s], 0.006);
        }
        inside(Part::Trunk, joints.hips, joints.sacrum, 0.02);
        inside(Part::Trunk, joints.sacrum, joints.waist, 0.012);
        inside(Part::Trunk, joints.waist, joints.neck, 0.012);
        inside(Part::Trunk, joints.neck, joints.skull_base, 0.008);
        inside(Part::Trunk, joints.skull_base, joints.skull_top, 0.012);
    }

    /// A limb reaches its end with both bones at their lengths, and bends to
    /// the side asked.
    #[test]
    fn a_limb_reaches_for_its_end() {
        let (root, end) = ((0.0, 0.5), (0.1, 0.1));
        let (knee, reached) = reach(root, end, THIGH, SHIN, 1.0);
        assert!((length(minus(knee, root)) - THIGH).abs() < 1.0e-9);
        assert!((length(minus(reached, knee)) - SHIN).abs() < 1.0e-9);
        assert!(length(minus(reached, end)) < 1.0e-9);
        // The knee lies forward of the line from hip to ankle.
        let line = minus(end, root);
        let off = minus(knee, root);
        assert!(line.0 * off.1 - line.1 * off.0 > 0.0);
        // Out of reach, the limb straightens toward its end.
        let (_, short) = reach(root, (0.0, -0.2), THIGH, SHIN, 1.0);
        assert!((length(minus(short, root)) - (THIGH + SHIN)).abs() < 1.0e-5);
    }
}
