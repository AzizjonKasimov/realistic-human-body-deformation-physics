//! What a skeleton is made of: bones, joints, muscles and the shapes that
//! touch, as `export_skeleton.py` writes them.

use std::ops::Range;

use super::Vec2;

/// How soft a joint's end or a contact is (MuJoCo's `solref` and `solimp`):
/// the time it takes to push back out and how much it bounces, and how much
/// of a push it takes at once by how deep it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Softness {
    pub reference: [f64; 2],
    pub impedance: [f64; 5],
}

/// How a shape grips what it touches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    /// Whether it also holds against rolling (MuJoCo's `condim` 6 against 3).
    pub holds_rolling: bool,
    pub slide: f64,
    /// Metres: the turning it holds against for each newton it bears.
    pub roll: f64,
    pub softness: Softness,
}

impl Grip {
    /// The grip between two shapes (`mj_contactParam`): the harder of the two
    /// against sliding and rolling, midway in softness.
    pub fn with(&self, other: &Grip) -> Grip {
        let mut softness = self.softness;
        for (mine, theirs) in softness.reference.iter_mut().zip(other.softness.reference) {
            *mine = 0.5 * (*mine + theirs);
        }
        for (mine, theirs) in softness.impedance.iter_mut().zip(other.softness.impedance) {
            *mine = 0.5 * (*mine + theirs);
        }
        Grip {
            holds_rolling: self.holds_rolling || other.holds_rolling,
            slide: self.slide.max(other.slide),
            roll: self.roll.max(other.roll),
            softness,
        }
    }
}

/// A bone with its share of the flesh, one rigid piece.
#[derive(Clone, Debug)]
pub struct Link {
    pub parent: Option<usize>,
    /// Where it turns about its parent, in its parent's frame (the root's: in
    /// the fighter's).
    pub at: Vec2,
    pub mass: f64,
    /// Its middle of mass and its turning mass about it, in its own frame.
    pub centre: Vec2,
    pub turning: f64,
    /// How easily it is moved and turned as built, the rest of the body on it
    /// (`body_invweight0`): contacts are as soft as this makes them.
    pub give: [f64; 2],
    /// The joints it moves by on its parent: its slides, then its hinge.
    pub joints: Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    Turn,
    /// Slides this way, in its parent's frame.
    Slide(Vec2),
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub link: usize,
    pub way: Way,
    /// What it reads as the skeleton is built.
    pub built: f64,
    pub range: Option<[f64; 2]>,
    pub spring: f64,
    /// Where its spring rests.
    pub rest: f64,
    pub damping: f64,
    /// Turning mass of its own (MuJoCo's armature).
    pub armature: f64,
    /// Its muscles' strength each way.
    pub strength: Option<[f64; 2]>,
    /// How easily it is moved as built (`dof_invweight0`).
    pub give: f64,
    pub stop: Softness,
}

/// A muscle over several joints, pulling each alike (MuJoCo's fixed tendon).
#[derive(Clone, Debug)]
pub struct LongMuscle {
    pub name: String,
    pub armature: f64,
    pub strength: [f64; 2],
    pub over: Vec<(usize, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pulls {
    Joint(usize),
    LongMuscle(usize),
}

/// One of the pulls told from outside (MuJoCo's actuator): `gain` times what
/// it is told, plus `bias`, each by 1, the length and the speed.
#[derive(Clone, Debug)]
pub struct Muscle {
    pub name: String,
    pub pulls: Pulls,
    /// The time it takes to switch to what it is told, in seconds, and its
    /// place among those that take time.
    pub switches: Option<(f64, usize)>,
    pub gain: [f64; 3],
    pub bias: [f64; 3],
    pub told: [f64; 2],
    pub strength: Option<[f64; 2]>,
}

/// A round shape on a bone that touches things: a capsule from end to end, or
/// a ball where the two ends are one.
#[derive(Clone, Debug)]
pub struct Shape {
    pub name: String,
    pub link: usize,
    pub ends: [Vec2; 2],
    pub round: f64,
    /// What it is and what it touches (MuJoCo's `contype`, `conaffinity`), as
    /// the first fighter's and as the second's.
    pub bits: [[u32; 2]; 2],
    pub grip: Grip,
}

#[derive(Clone, Debug)]
pub struct Model {
    /// Seconds a step.
    pub step: f64,
    pub gravity: f64,
    /// How much harder than a contact's push its friction holds.
    pub friction_hold: f64,
    /// Whether the floor stops a shape that would pass into it over the coming
    /// step, at its surface, and not only one that has passed (`contacts::find`).
    /// Not MuJoCo's, so false as read.
    pub stops_ahead: bool,
    pub floor_bits: [u32; 2],
    pub floor: Grip,
    /// How far apart two fighters' hips are as built.
    pub apart: f64,
    pub links: Vec<Link>,
    pub joints: Vec<Joint>,
    pub long_muscles: Vec<LongMuscle>,
    pub muscles: Vec<Muscle>,
    pub shapes: Vec<Shape>,
    /// The engine's own bones, by their numbers in a fighter, each with the
    /// bone here it is part of and where its ends lie on that.
    pub bones: Vec<(usize, usize, [Vec2; 2])>,
    /// How many muscles take time to switch.
    pub switching: usize,
    /// The joints that move each joint's bone, itself last, from the root out.
    pub chains: Vec<Vec<usize>>,
    /// The joints that move each bone, from the root out.
    pub moved_by: Vec<Vec<usize>>,
}

/// The numbers and names left on a line.
struct Words<'a>(std::str::SplitAsciiWhitespace<'a>);

impl<'a> Words<'a> {
    fn word(&mut self) -> &'a str {
        self.0.next().expect("a skeleton's line ends early")
    }
    fn number(&mut self) -> f64 {
        self.word().parse().expect("a number in a skeleton's line")
    }
    fn whole(&mut self) -> usize {
        self.word()
            .parse()
            .expect("a whole number in a skeleton's line")
    }
    fn bits(&mut self) -> [u32; 2] {
        [self.whole() as u32, self.whole() as u32]
    }
    fn numbers<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.number())
    }
    fn softness(&mut self) -> Softness {
        Softness {
            reference: self.numbers(),
            impedance: self.numbers(),
        }
    }
    fn grip(&mut self) -> Grip {
        let holds = self.whole();
        let [slide, _spin, roll] = self.numbers();
        Grip {
            holds_rolling: holds == 6,
            slide,
            roll,
            softness: self.softness(),
        }
    }
}

impl Model {
    /// Reads what `export_skeleton.py` writes.
    pub fn read(text: &str) -> Model {
        let mut model = Model {
            step: 0.0,
            gravity: 0.0,
            friction_hold: 1.0,
            stops_ahead: false,
            floor_bits: [0, 0],
            floor: Grip {
                holds_rolling: false,
                slide: 0.0,
                roll: 0.0,
                softness: Softness {
                    reference: [0.0; 2],
                    impedance: [0.0; 5],
                },
            },
            apart: 0.0,
            links: Vec::new(),
            joints: Vec::new(),
            long_muscles: Vec::new(),
            muscles: Vec::new(),
            shapes: Vec::new(),
            bones: Vec::new(),
            switching: 0,
            chains: Vec::new(),
            moved_by: Vec::new(),
        };
        for line in text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let mut words = Words(line.split_ascii_whitespace());
            match words.word() {
                "step" => model.step = words.number(),
                "gravity" => model.gravity = words.number(),
                "impratio" => model.friction_hold = words.number(),
                "apart" => model.apart = words.number(),
                "floor" => {
                    model.floor_bits = words.bits();
                    model.floor = words.grip();
                }
                "body" => {
                    // Its name, for whoever reads the file.
                    words.word();
                    let parent: i64 = words.word().parse().expect("a bone's parent");
                    model.links.push(Link {
                        parent: usize::try_from(parent).ok(),
                        at: words.numbers(),
                        mass: words.number(),
                        centre: words.numbers(),
                        turning: words.number(),
                        give: words.numbers(),
                        joints: 0..0,
                    });
                }
                "joint" => {
                    let name = words.word().to_string();
                    let link = words.whole();
                    let slides = words.word() == "slide";
                    let along = words.numbers();
                    let built = words.number();
                    let limited = words.whole() == 1;
                    let range = words.numbers();
                    let [spring, rest, damping, armature] = words.numbers();
                    let weak = words.whole() == 1;
                    let strength = words.numbers();
                    model.joints.push(Joint {
                        name,
                        link,
                        way: if slides { Way::Slide(along) } else { Way::Turn },
                        built,
                        range: limited.then_some(range),
                        spring,
                        rest,
                        damping,
                        armature,
                        strength: weak.then_some(strength),
                        give: words.number(),
                        stop: words.softness(),
                    });
                }
                "long_muscle" => {
                    let name = words.word().to_string();
                    let armature = words.number();
                    let strength = words.numbers();
                    let over = (0..words.whole())
                        .map(|_| (words.whole(), words.number()))
                        .collect();
                    model.long_muscles.push(LongMuscle {
                        name,
                        armature,
                        strength,
                        over,
                    });
                }
                "muscle" => {
                    let name = words.word().to_string();
                    let on_joint = words.word() == "joint";
                    let on = words.whole();
                    let time = words.number();
                    let switches = (time > 0.0).then(|| {
                        model.switching += 1;
                        (time, model.switching - 1)
                    });
                    model.muscles.push(Muscle {
                        name,
                        pulls: if on_joint {
                            Pulls::Joint(on)
                        } else {
                            Pulls::LongMuscle(on)
                        },
                        switches,
                        gain: words.numbers(),
                        bias: words.numbers(),
                        told: words.numbers(),
                        strength: (words.whole() == 1).then(|| words.numbers()),
                    });
                }
                "bone" => {
                    let (bone, link) = (words.whole(), words.whole());
                    model
                        .bones
                        .push((bone, link, [words.numbers(), words.numbers()]));
                }
                "shape" => model.shapes.push(Shape {
                    name: words.word().to_string(),
                    link: words.whole(),
                    ends: [words.numbers(), words.numbers()],
                    round: words.number(),
                    bits: [words.bits(), words.bits()],
                    grip: words.grip(),
                }),
                other => panic!("a skeleton's line of an unknown kind: {other}"),
            }
        }
        model.link_up();
        model
    }

    /// Works out which joints move which bone.
    pub(super) fn link_up(&mut self) {
        self.chains.clear();
        self.moved_by.clear();
        for index in 0..self.links.len() {
            let first = self
                .joints
                .iter()
                .position(|joint| joint.link == index)
                .expect("a bone without a joint");
            let count = self
                .joints
                .iter()
                .filter(|joint| joint.link == index)
                .count();
            let joints = first..first + count;
            assert!(
                joints.clone().all(|j| self.joints[j].link == index),
                "a bone's joints in one row"
            );
            assert!(
                joints
                    .clone()
                    .rev()
                    .skip(1)
                    .all(|j| self.joints[j].way != Way::Turn),
                "a bone turns after it slides"
            );
            assert!(
                self.links[index]
                    .parent
                    .map_or(true, |parent| parent < index),
                "a bone after its parent"
            );
            self.links[index].joints = joints.clone();
            let mut chain = self.links[index]
                .parent
                .map_or_else(Vec::new, |parent| self.moved_by[parent].clone());
            for joint in joints {
                chain.push(joint);
                self.chains.push(chain.clone());
            }
            self.moved_by.push(chain);
        }
    }

    /// The joint named `name`.
    pub fn joint(&self, name: &str) -> usize {
        self.joints
            .iter()
            .position(|joint| joint.name == name)
            .unwrap_or_else(|| panic!("no joint {name}"))
    }

    /// The muscle named `name`.
    pub fn muscle(&self, name: &str) -> usize {
        self.muscles
            .iter()
            .position(|muscle| muscle.name == name)
            .unwrap_or_else(|| panic!("no muscle {name}"))
    }
}
