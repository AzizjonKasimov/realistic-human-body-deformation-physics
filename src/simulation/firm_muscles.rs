//! A fighter's flesh as firm as its muscles work. Flesh used to be as soft
//! whatever its muscle did, and moved with its bone as one piece: in 16 random
//! fights that of the arms and legs never moved more than a millimetre on the
//! bone, but for the forearm's (`print_working_muscles`, 2026-12-26), so that a
//! working muscle could not be told from a resting one.
//!
//! A muscle gets stiffer in a straight line with how hard it pulls, up to all
//! it has (Ateş et al. 2015, doi:10.1016/j.jelekin.2015.02.005). So one number,
//! how hard each muscle pulls ([`World::joints_pull`], from what moves the joints it
//! crosses: `JointDrive`), makes its flesh [`FIRMS`] times stiffer still at its
//! hardest than at rest. That one number fits what was measured in people:
//! - A belly tensed to a third of its strength pushed back 2.2 to 2.9 times as
//!   hard, pressed deep, as a relaxed one, and up to 6 times at first (ten
//!   people, Remus et al. 2024, doi:10.3389/fbioe.2024.1384062); here its muscle
//!   is 4.3 times as stiff, under the same skin and fat.
//! - A forearm struck on something hard: its flesh moved up to 17 mm on the bone
//!   and rang at 14 and 20 Hz, and tensed it moved half as far (Pain and Challis
//!   2002, doi:10.1123/jab.18.3.231, its abstract). A layer of flesh on a bone
//!   rings as a wave of shear runs four times through it: at 15 Hz in a relaxed
//!   forearm 35 mm deep, and twice as fast, so half as far, at a third of its
//!   strength.
//!
//! It shows in three ways.
//! - Flesh lags behind when its bone is jolted, and rings until it has died
//!   away ([`World::shake_flesh`]): each muscle is a mass hung on its bone by a
//!   spring and a damper, as models of people landing and running have it
//!   ("wobbling masses": Gruber, Ruder, Denoth and Schneider 1998; Pain and
//!   Challis 2006, doi:10.1016/j.jbiomech.2004.10.036). Its bone does not feel
//!   that: the skeleton's parts weigh with their flesh, as the AI's practice has
//!   them (`one_skeleton.rs`).
//! - Struck or pressed, it gives less ([`World::firm_flesh`]): it keeps to the
//!   shape its bones have it in, whichever way its joints are bent, so that a
//!   hard muscle withstands a blow and bends with a move as a soft one does.
//! - It is thicker: a muscle swells as it shortens itself against its tendons,
//!   most of it by a third of its strength (Hodges et al. 2003,
//!   doi:10.1002/mus.10375).
//!
//! The game's fighters have it (`Materials::muscles_firm_up`). The neck's flesh
//! is left out, whose softness was fitted to how a struck head turns
//! (`Materials::neck_flesh_give`), and so is what lies inside a skull or a fist.

use super::fighter::Rig;
use super::soft::{perpendicular, JointTurn};
use super::stance::bone_frame;
use super::*;
use crate::profile::{Hinge, Side};

/// How many times as stiff again as at rest a muscle's flesh is when it pulls
/// with all it has.
const FIRMS: f64 = 10.0;
/// How soft a firm belly's flesh counts as beside a limb's, for how much its
/// muscles firm it: tensed to a third, it pushes back 1.9 and 1.6 times as
/// hard as relaxed, 25 and 30 mm in, where people's do 2.2 to 2.9 times
/// (`a_tensed_belly_pushes_back_harder`).
const FIRM_BELLY_GIVES: f64 = 0.6;
/// The same for what holds it on its bone, which rings at 30 Hz with the muscle
/// at rest (`Materials::bone_tie_hertz`) and at 50 pulling its hardest, the top
/// of what is measured in people.
const TIE_FIRMS: f64 = 1.8;
/// How calmly flesh rings, as a damping ratio, at rest and how much more pulling
/// its hardest.
const DIES_AWAY: f64 = 0.2;
const DIES_AWAY_SOONER: f64 = 0.3;
/// The farthest flesh lags behind its bone, as a share of how deep it is there,
/// and in millimetres.
const LAGS_AT_MOST: f64 = 0.4;
const LAGS_AT_MOST_MM: f64 = 25.0;
/// How hard a muscle pulls, as a share of its strength, when it has swollen
/// two thirds of the way; and how long it takes to, in seconds.
const SWOLLEN_AT: f64 = 0.12;
const SWELLS_WITHIN: f64 = 0.08;
/// How deep the flesh over a rib cage counts as muscle, in millimetres.
const OVER_THE_CAGE_MM: f64 = 32.0;
/// A bone that moved farther than this in a substep, in pixels, was put there
/// (a fighter back in its corner) rather than jolted.
const PUT_THERE: f64 = 60.0;

/// A muscle of a fighter, or several that work together: the flesh on one side
/// of a bone, or of part of the trunk.
#[derive(Clone, Debug)]
pub(super) struct Muscle {
    /// What it is called, for the read-outs.
    #[cfg_attr(not(test), allow(dead_code))]
    name: &'static str,
    /// The joints it turns, each by its place among its fighter's (`Rig::hinges`),
    /// which way (0 as positive torque does in the window's angles, as
    /// `JointDrive::muscles` has them) and how much of that work shows in it.
    works: Vec<(usize, usize, f64)>,
    /// The bone it hangs on, and where its middle lies on it, along and across
    /// (`bone_frame`).
    bone: usize,
    middle: (f64, f64),
    /// How deep its flesh is at its middle from the bone to the skin, in pixels.
    deep: f64,
    /// Which way was down as it was built, along its bone and across it: its
    /// shape as drawn has its own weight in it.
    down: (f64, f64),
    /// How hard it pulls now, as a share of its strength.
    pub(super) pull: f64,
    /// How it swings now, pulling so.
    rings: Rings,
    /// How far it has swollen, of all it does.
    swollen: f64,
    /// How far its flesh lags behind its bone, in pixels, and how fast that
    /// changes, in pixels a second.
    lag: Vec2,
    lag_speed: Vec2,
    /// Where its middle's place on the bone was as the last substep began, and
    /// how fast it went; `None` before the first.
    was: Option<(Vec2, Vec2)>,
}

impl Muscle {
    /// Follows `bones` bones already in a world it joins (`World::add_body`).
    pub(super) fn move_indices(&mut self, bones: usize) {
        self.bone += bones;
    }

    /// Goes `dx` pixels across with its body (`World::move_across`). Left thinking its
    /// bone was where it had been, its flesh lagged as behind a bone jolted that far.
    pub(super) fn move_across(&mut self, dx: f64) {
        if let Some((at, _)) = &mut self.was {
            at.x += dx;
        }
    }

    /// The mirror image of itself about `middle`: what lay on one side of its bone lies
    /// on the other, and its joints turn the other way.
    pub(super) fn mirror(&mut self, middle: f64) {
        self.middle.1 = -self.middle.1;
        self.down.1 = -self.down.1;
        for (_, way, _) in &mut self.works {
            *way = 1 - *way;
        }
        self.lag.x = -self.lag.x;
        self.lag_speed.x = -self.lag_speed.x;
        if let Some((at, speed)) = &mut self.was {
            (at.x, speed.x) = (2.0 * middle - at.x, -speed.x);
        }
    }

    /// Its flesh comes to rest on its bone, as the fighter it is of comes to a stop.
    pub(super) fn stop(&mut self) {
        self.lag_speed = Vec2::default();
        if let Some((_, speed)) = &mut self.was {
            *speed = Vec2::default();
        }
    }

    /// How many times as stiff as at rest its flesh is now.
    fn firmness(&self) -> f64 {
        1.0 + FIRMS * self.pull
    }

    /// How far it lags, held back the more the farther, as flesh runs out of
    /// give: never past the most its depth lets it, nor past `farthest`.
    fn lags(&self, farthest: f64) -> Vec2 {
        let most = (self.deep * LAGS_AT_MOST).min(farthest).max(EPSILON);
        let share = dot(self.lag, self.lag) / (most * most);
        scale(self.lag, 1.0 / (1.0 + share).sqrt())
    }

    /// Moves it on by a substep `h` long on its bone `bone`: thrown off its place by
    /// how the bone's speed changed, drawn back by its spring, and pressed down by
    /// its own weight where the bone lies another way than it was built.
    fn shake(&mut self, bone: &BoneSegment, h: f64) {
        let (a, b) = (bone.previous_a, bone.previous_b);
        let across = perpendicular(subtract(b, a));
        let at = add(lerp(a, b, self.middle.0), scale(across, self.middle.1));
        self.swollen += (self.rings.swells - self.swollen) * (h / SWELLS_WITHIN).min(1.0);
        let went = match self.was {
            Some((was, _)) if distance_sq(at, was) < PUT_THERE * PUT_THERE => {
                scale(subtract(at, was), 1.0 / h)
            }
            _ => {
                (self.lag, self.lag_speed) = (Vec2::default(), Vec2::default());
                self.was = Some((at, Vec2::default()));
                return;
            }
        };
        let before = self.was.map_or(went, |(_, before)| before);
        self.was = Some((at, went));
        let speed = subtract(self.lag_speed, subtract(went, before));
        // Its weight, less what its shape as built has in it.
        let long = 1.0 / dot(across, across).sqrt().max(EPSILON);
        let along = scale(subtract(b, a), long);
        let built = add(scale(along, self.down.0), scale(across, long * self.down.1));
        let down = subtract(Vec2 { x: 0.0, y: 1.0 }, built);
        let rests = scale(down, self.rings.sags);
        let from = subtract(self.lag, rests);
        let rings = &self.rings;
        let lag = add(scale(from, rings.lag[0]), scale(speed, rings.lag[1]));
        self.lag = add(rests, lag);
        self.lag_speed = add(scale(from, rings.speed[0]), scale(speed, rings.speed[1]));
    }
}

/// How a muscle's flesh swings on its bone, pulling as hard as it does.
#[derive(Clone, Copy, Debug, Default)]
struct Rings {
    /// How far off its rest it is after a substep, for each pixel it was off as the
    /// substep began and for each pixel a second it went; and how fast it goes.
    lag: [f64; 2],
    speed: [f64; 2],
    /// How far it hangs down under its own weight, in pixels.
    sags: f64,
    /// How far it swells, of all it does.
    swells: f64,
}

impl Rings {
    /// Of `muscle`, over substeps `h` long: a wave of shear runs through it at
    /// `runs` at rest, and it would fall at `fall`, in pixels.
    fn of(muscle: &Muscle, runs: f64, fall: f64, h: f64) -> Self {
        // A layer of flesh on a bone rings as the wave runs four times through it.
        let hertz = runs * muscle.firmness().sqrt() / (4.0 * muscle.deep.max(EPSILON));
        let omega = 2.0 * PI * hertz;
        let zeta = DIES_AWAY + DIES_AWAY_SOONER * muscle.pull;
        // A damped spring's own motion over the substep, worked out whole.
        let rings = omega * (1.0 - zeta * zeta).sqrt();
        let dies = libm::exp(-zeta * omega * h);
        let (sin, cos) = libm::sincos(rings * h);
        let sin = sin / rings;
        Self {
            lag: [dies * (cos + zeta * omega * sin), dies * sin],
            speed: [
                -dies * omega * omega * sin,
                dies * (cos - zeta * omega * sin),
            ],
            sags: fall / (omega * omega),
            swells: 1.0 - libm::exp(-muscle.pull / SWOLLEN_AT),
        }
    }
}

/// How much of its muscle's flesh a point is, and how far that has moved it off
/// its place on the bones.
#[derive(Clone, Copy, Debug, Default)]
pub struct OfMuscle {
    /// One past its muscle's place in its body's list, or 0 for none.
    muscle: u8,
    /// How much of the muscle's lag it takes, and how far its swelling moves it
    /// out from its bone, in pixels: less than nothing on the side a quarter turn
    /// back from it.
    lags: f32,
    swells: f32,
    /// How much of the muscle's firmness it has, and how hard that makes it
    /// now: how many times as stiff again as at rest.
    firms: f32,
    firm: f32,
    /// How far off its place on the bones it rests as a substep begins, and how
    /// fast that moves over it.
    pub(super) moved: Moved,
}

impl OfMuscle {
    pub(super) fn mirror(&mut self) {
        self.swells = -self.swells;
        self.moved.off[0] = -self.moved.off[0];
        self.moved.speed[0] = -self.moved.speed[0];
    }

    /// How many times as stiff as at rest its hold on its bone is now.
    pub(super) fn tie_firmness(&self) -> f64 {
        1.0 + TIE_FIRMS / FIRMS * f64::from(self.firm)
    }
}

/// How far off its place its muscle has a point rest as a substep begins, in
/// pixels, and how fast that moves, in pixels a second: small, so that the whole
/// body's stays close at hand for the solver, which asks for every fiber's and
/// triangle's.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Moved {
    off: [f32; 2],
    speed: [f32; 2],
}

impl Moved {
    pub(super) fn off(&self) -> Vec2 {
        Vec2 {
            x: f64::from(self.off[0]),
            y: f64::from(self.off[1]),
        }
    }

    pub(super) fn speed(&self) -> Vec2 {
        Vec2 {
            x: f64::from(self.speed[0]),
            y: f64::from(self.speed[1]),
        }
    }

    pub(super) fn of(off: Vec2, speed: Vec2) -> Self {
        Self {
            off: [off.x as f32, off.y as f32],
            speed: [speed.x as f32, speed.y as f32],
        }
    }
}

/// How far `by` goes along `way`.
fn along(way: Vec2, by: [f32; 2]) -> f64 {
    way.x * f64::from(by[0]) + way.y * f64::from(by[1])
}

/// How many times as stiff again as at rest its muscle's work makes a fiber, or a
/// triangle's hold on its area, and how long or how large its bones have it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Firm {
    more: f32,
    held: f32,
}

impl Firm {
    /// A triangle's in a mirror, where its area has the other sign (`signed_area`).
    /// Left as it was, working flesh pulled itself inside out for a step.
    pub(super) fn mirror(&mut self) {
        self.held = -self.held;
    }
}

impl Firm {
    /// How stiff a fiber or a triangle is with that, and what it rests at: one
    /// that has `stiffness` toward `rest`, and `at_rest` unstrained.
    pub(super) fn with(&self, stiffness: f64, rest: f64, at_rest: f64) -> (f64, f64) {
        if self.more <= 0.0 {
            return (stiffness, rest);
        }
        let more = at_rest * f64::from(self.more);
        let both = stiffness + more;
        (
            both,
            (stiffness * rest + more * f64::from(self.held)) / both,
        )
    }
}

/// The place of joint `hinge` among a fighter's (`Rig::hinges`).
fn place(hinge: Hinge) -> usize {
    (Hinge::ALL.iter())
        .position(|&other| other == hinge)
        .unwrap_or(0)
}

/// How much of a muscle is at `along` of its bone, 0 at its near end to 1 at
/// its far one, for one thickest at `middle`: all of it there, none at the ends.
fn belly(along: f64, middle: f64) -> f64 {
    if along <= 0.0 || along >= 1.0 {
        return 0.0;
    }
    let share = if along < middle {
        along / middle
    } else {
        (1.0 - along) / (1.0 - middle)
    };
    let rise = libm::sin(0.5 * PI * share);
    rise * rise
}

/// How much of a muscle's firmness flesh at `along` of its bone has: all but
/// near the joints, whose flesh bends with them.
fn firm_part(along: f64) -> f64 {
    let near = |gap: f64| (gap / 0.2).clamp(0.0, 1.0);
    near(along) * near(1.0 - along)
}

/// A muscle to be, and the flesh that could be its: each point, how far along it
/// that lies, and how deep under it the bone and over it the skin are, in pixels.
struct Laid {
    muscle: Muscle,
    thickest: f64,
    swells: f64,
    gives: f64,
    /// How much of its lag the flesh right on its bone's line takes.
    beside: f64,
    flesh: Vec<(usize, f64, f64, f64)>,
}

impl World {
    /// Gives a fighter just built, facing right, its muscles. They do nothing to
    /// its flesh but with `Materials::muscles_firm_up`.
    pub(super) fn give_muscles(&mut self, rig: &Rig) {
        let mut laid = self.muscles_of_limbs(rig);
        laid.extend(self.muscles_of_trunk(rig));
        let mut muscles = Vec::new();
        for mut one in laid {
            let near: Vec<f64> = (one.flesh.iter())
                .filter(|&&(_, along, _, _)| (along - one.thickest).abs() < 0.25)
                .map(|&(_, _, under, over)| under + over)
                .collect();
            if near.is_empty() || muscles.len() >= usize::from(u8::MAX) {
                continue;
            }
            one.muscle.deep = near.iter().sum::<f64>() / near.len() as f64;
            // Its middle, by how much of it each point is.
            let (mut sum, mut middle) = (0.0, Vec2::default());
            for &(index, along, under, over) in &one.flesh {
                let share = belly(along, one.thickest) * under / (under + over).max(EPSILON);
                sum += share;
                middle = add(middle, scale(self.points[index].home, share));
            }
            if sum <= EPSILON {
                continue;
            }
            let bone = &self.bones[one.muscle.bone];
            let middle = scale(middle, 1.0 / sum);
            one.muscle.middle = bone_frame(bone.home_a, bone.home_b, middle);
            let along = normalized(subtract(bone.home_b, bone.home_a), Vec2 { x: 0.0, y: 1.0 });
            one.muscle.down = (along.y, perpendicular(along).y);
            for (index, along, under, over) in one.flesh {
                let depth = (under / (under + over).max(EPSILON)).clamp(0.0, 1.0);
                let whole = belly(along, one.thickest);
                // Seen from the side, half of what lies over the line of a limb's
                // bone is flesh beside it, which goes with the rest.
                let lags = whole * (one.beside + (1.0 - one.beside) * depth);
                let hold = &mut self.point_holds[index];
                let outward = hold.posture.sigma[0].signum();
                let of = &mut hold.of_muscle;
                // Flesh two muscles could claim is the one's it is more of.
                if of.muscle > 0 && lags <= f64::from(of.lags) {
                    continue;
                }
                of.muscle = muscles.len() as u8 + 1;
                of.lags = lags as f32;
                of.swells = (whole * depth * one.swells * one.muscle.deep * outward) as f32;
                of.firms = (firm_part(along) / one.gives) as f32;
            }
            muscles.push(one.muscle);
        }
        self.bodies[0].muscles = muscles;
    }

    /// The flesh held most to bone `bone`, on the side `side` of it (1 for a
    /// quarter turn counterclockwise from its `a` to its `b`, or -1), but what
    /// lies inside a skull or a fist: each point, how far along the bone it lies
    /// and how much flesh is under and over it.
    fn flesh_beside(&self, bone: usize, side: f64) -> Vec<(usize, f64, f64, f64)> {
        let segment = &self.bones[bone];
        (self.points.iter().zip(&self.point_holds).enumerate())
            .filter(|(_, (point, hold))| {
                let held = hold.posture.bones[0] == bone && hold.posture.weights[0] >= 0.5;
                held && !hold.bony
                    && point.sheet == segment.sheet
                    && hold.posture.sigma[0] * side > 0.0
            })
            .map(|(index, (point, hold))| {
                let off = hold.posture.sigma[0].abs() * segment.rest_length;
                let under = (off - segment.radius).max(0.0);
                (index, hold.posture.tau[0], under, point.surface_depth)
            })
            .collect()
    }

    fn muscle(name: &'static str, bone: usize, works: Vec<(usize, usize, f64)>) -> Muscle {
        Muscle {
            name,
            works,
            bone,
            rings: Rings::default(),
            middle: (0.5, 0.0),
            deep: 1.0,
            down: (0.0, 1.0),
            pull: 0.0,
            swollen: 0.0,
            lag: Vec2::default(),
            lag_speed: Vec2::default(),
            was: None,
        }
    }

    /// The muscles of a fighter's arms and legs, one on each side of each bone.
    /// Flesh on the side a quarter turn counterclockwise from the way a bone runs
    /// out from the trunk turns the joints at both its ends as positive torque
    /// does: that behind a thigh bends the knee and draws the thigh back, that in
    /// front does the opposite of both.
    fn muscles_of_limbs(&self, rig: &Rig) -> Vec<Laid> {
        let mut laid = Vec::new();
        for side in Side::BOTH {
            let at = side.index();
            let (elbow, shoulder) = (Hinge::Elbow(side), Hinge::Shoulder(side));
            let (knee, hip) = (Hinge::Knee(side), Hinge::Hip(side));
            let (wrist, ankle) = (Hinge::Wrist(side), Hinge::Ankle(side));
            // For each bone and side: its name, the joint beyond it and the one
            // before it with how much of their work shows in it, how far along it
            // is thickest and how much it swells, of its depth.
            type Side2 = [(&'static str, f64, f64, f64, f64); 2];
            let bones: [(usize, Hinge, Hinge, Side2); 4] = [
                (
                    rig.upper_arms[at],
                    elbow,
                    shoulder,
                    [
                        ("triceps", 1.0, 0.6, 0.45, 0.18),
                        ("biceps", 1.0, 0.6, 0.55, 0.2),
                    ],
                ),
                (
                    rig.forearms[at],
                    wrist,
                    elbow,
                    [
                        ("forearm, under", 1.0, 0.5, 0.35, 0.12),
                        ("forearm, over", 1.0, 0.5, 0.35, 0.12),
                    ],
                ),
                (
                    rig.thighs[at],
                    knee,
                    hip,
                    [
                        ("back of the thigh", 1.0, 1.0, 0.5, 0.12),
                        ("front of the thigh", 1.0, 0.5, 0.55, 0.14),
                    ],
                ),
                (
                    rig.shins[at],
                    ankle,
                    knee,
                    [
                        ("calf", 1.0, 0.4, 0.3, 0.15),
                        ("front of the shin", 1.0, 0.0, 0.35, 0.1),
                    ],
                ),
            ];
            for (bone, beyond, before, sides) in bones {
                for (way, (name, most, some, thickest, swells)) in sides.into_iter().enumerate() {
                    let works = vec![(place(beyond), way, most), (place(before), way, some)];
                    laid.push(Laid {
                        muscle: Self::muscle(name, bone, works),
                        thickest,
                        swells,
                        gives: 1.0,
                        beside: 0.5,
                        flesh: self.flesh_beside(bone, if way == 0 { 1.0 } else { -1.0 }),
                    });
                }
            }
        }
        laid
    }

    /// The muscles of a fighter's trunk, facing right: the belly's and the lower
    /// back's, the buttocks, and those over the chest, before and behind.
    fn muscles_of_trunk(&self, rig: &Rig) -> Vec<Laid> {
        let back = rig.spine.bones;
        let chest = rig.chest_bones();
        let first = back.iter().position(|&bone| bone == chest[0]).unwrap_or(1);
        let (lower, upper) = back.split_at(first);
        let (hips, ribs) = (&self.bones[rig.pelvis], &self.bones[chest[0]]);
        let neck = self.bones[chest[1]].home_b;
        let up = |from: Vec2, to: Vec2, at: Vec2| (from.y - at.y) / (from.y - to.y).max(EPSILON);
        // The trunk's bones run up the back, but for the pelvis, which runs down.
        let beside = |bones: &[usize], front: bool| -> Vec<(usize, f64, f64, f64)> {
            (bones.iter())
                .flat_map(|&bone| {
                    let before = if bone == rig.pelvis { -1.0 } else { 1.0 };
                    self.flesh_beside(bone, if front { before } else { -before })
                })
                .collect()
        };
        let over = OVER_THE_CAGE_MM / self.mm_per_px();
        // Only the flesh over the cage, not what is in it.
        let on_the_cage = |flesh: Vec<(usize, f64, f64, f64)>| {
            (flesh.into_iter())
                .filter(|&(_, _, _, deep)| deep < over)
                .map(|(index, along, _, deep)| (index, along, over - deep, deep))
                .collect::<Vec<_>>()
        };
        let along = |mut flesh: Vec<(usize, f64, f64, f64)>, from: Vec2, to: Vec2| {
            for (index, along, _, _) in &mut flesh {
                *along = up(from, to, self.points[*index].home);
            }
            flesh
        };
        let low: Vec<usize> = [&[rig.pelvis], lower, &chest[..1]].concat();
        let gives = match self.materials.back_flesh_give {
            give if give > 0.0 => give,
            _ => 1.0,
        };
        // A firm belly's wall and insides (`belly.rs`) hold it beside its flesh, which
        // tenses that much less of it.
        let belly_gives = if self.materials.firm_belly {
            gives.max(FIRM_BELLY_GIVES)
        } else {
            gives
        };
        let [lead, rear] = Side::BOTH.map(|side| place(Hinge::Shoulder(side)));
        let [lead_hip, rear_hip] = Side::BOTH.map(|side| place(Hinge::Hip(side)));
        let (bend, lean) = (place(Hinge::Back), place(Hinge::Mid));
        vec![
            Laid {
                muscle: Self::muscle("belly", rig.lumbar, vec![(bend, 0, 1.0), (lean, 0, 0.7)]),
                thickest: 0.45,
                swells: 0.0,
                gives: belly_gives,
                beside: 0.0,
                flesh: along(beside(&low, true), hips.home_b, ribs.home_b),
            },
            Laid {
                muscle: Self::muscle(
                    "lower back",
                    rig.lumbar,
                    vec![(bend, 1, 1.0), (lean, 1, 0.7)],
                ),
                thickest: 0.45,
                swells: 0.08,
                gives,
                beside: 0.0,
                flesh: along(beside(&low[1..], false), hips.home_a, ribs.home_b),
            },
            Laid {
                muscle: Self::muscle(
                    "buttocks",
                    rig.pelvis,
                    vec![(lead_hip, 0, 1.0), (rear_hip, 0, 1.0), (bend, 1, 0.4)],
                ),
                thickest: 0.6,
                swells: 0.08,
                gives: 1.0,
                beside: 0.0,
                flesh: beside(&[rig.pelvis], false),
            },
            Laid {
                muscle: Self::muscle(
                    "chest",
                    rig.thoracic,
                    vec![(lead, 1, 1.0), (rear, 1, 1.0), (lean, 0, 0.4)],
                ),
                thickest: 0.6,
                swells: 0.15,
                gives,
                beside: 0.0,
                flesh: along(on_the_cage(beside(upper, true)), ribs.home_a, neck),
            },
            Laid {
                muscle: Self::muscle(
                    "upper back",
                    rig.thoracic,
                    vec![(lead, 0, 1.0), (rear, 0, 1.0), (lean, 1, 1.0)],
                ),
                thickest: 0.5,
                swells: 0.12,
                gives,
                beside: 0.0,
                flesh: along(on_the_cage(beside(upper, false)), ribs.home_a, neck),
            },
        ]
    }

    /// How hard the muscles that turn each of body `body`'s joints either way
    /// (`Rig::hinges`, `JointDrive::muscles`) pull now, as shares of the strength
    /// they have fresh: as far as they are switched on, as strong as they are at the
    /// speed they shorten at, tired and dazed as they are; and not at all once they
    /// have let go.
    fn joints_pull(&self, body: usize, h: f64) -> [[f64; 2]; 16] {
        #[cfg(test)]
        if let Some(pull) = self.muscles_held {
            return [[pull; 2]; 16];
        }
        let Some(rig) = self.bodies[body].fighter.as_ref() else {
            return Default::default();
        };
        let tone = self.muscle_strength(body) * self.rock_tone(body);
        rig.hinges.map(|joint| {
            let joint = &self.bone_joints[joint];
            let drive = &joint.drive;
            if joint.broken || self.muscles_let_go(body, drive.limb) {
                return [0.0; 2];
            }
            let speed = JointTurn::of(joint, &self.bones).speed(&self.bones, h);
            let gives = drive.can_give(speed);
            let tone = tone * self.winded_tone(body, drive.limb);
            [0, 1].map(|way| (tone * gives[way] * drive.muscles[way].capacity()).clamp(0.0, 1.0))
        })
    }

    /// How hard the muscle that point `index` is flesh of works now, as a share of
    /// its strength, less toward its ends; 0 for flesh of no muscle.
    pub fn works_at(&self, index: usize) -> f64 {
        let Some(hold) = self.point_holds.get(index) else {
            return 0.0;
        };
        let of = &hold.of_muscle;
        (self.bodies.get(self.point_body(index)))
            .and_then(|state| state.muscles.get(usize::from(of.muscle).checked_sub(1)?))
            .map_or(0.0, |muscle| muscle.pull * f64::from(of.firms).min(1.0))
    }

    /// How fast a wave of shear runs through relaxed muscle, in pixels a second.
    fn shear_runs_at(&self) -> f64 {
        let modulus = self.materials.shear_modulus(SpringKind::Shear);
        (modulus / tissue::SOFT_TISSUE_DENSITY).sqrt() * 1000.0 / self.mm_per_px()
    }

    /// Lets the flesh of every fighter's muscles lag behind its bones over the
    /// substep `h` long that begins, and moves it so. Its bones have been moved to
    /// where their speed takes them.
    pub(super) fn shake_flesh(&mut self, h: f64) {
        if !self.materials.muscles_firm_up {
            return;
        }
        let bones = &self.bones;
        for state in &mut self.bodies {
            for muscle in &mut state.muscles {
                muscle.shake(&bones[muscle.bone], h);
            }
        }
        let farthest = LAGS_AT_MOST_MM / self.mm_per_px();
        let shifts: Vec<Vec<(Vec2, f64)>> = (self.bodies.iter())
            .map(|state| {
                (state.muscles.iter())
                    .map(|muscle| (muscle.lags(farthest), muscle.swollen))
                    .collect()
            })
            .collect();
        // Which way is out from each bone, on the side a quarter turn round from it.
        let out: Vec<Vec2> = (self.bones.iter())
            .map(|bone| {
                let along = subtract(bone.previous_b, bone.previous_a);
                perpendicular(normalized(along, Vec2 { x: 0.0, y: 1.0 }))
            })
            .collect();
        let keeps = 1.0 / (1.0 + h * self.materials.linear_drag);
        self.flesh_moved.clear();
        self.flesh_moved.resize(self.points.len(), Moved::default());
        for index in 0..self.points.len() {
            let hold = &self.point_holds[index];
            let of = hold.of_muscle;
            if of.muscle == 0 {
                continue;
            }
            // Where it rests as the substep begins: where the last one took it.
            let from = add(of.moved.off(), scale(of.moved.speed(), h));
            let shift = (shifts[self.points[index].body as usize])
                .get(usize::from(of.muscle) - 1)
                .filter(|_| !self.has_come_loose(index));
            let speed = shift.map_or(Vec2::default(), |&(lag, swollen)| {
                let swells = f64::from(of.swells) * swollen;
                let off = add(
                    scale(lag, f64::from(of.lags)),
                    scale(out[hold.posture.bones[0]], swells),
                );
                scale(subtract(off, from), 1.0 / h)
            });
            // It went on at the speed it had; only the change is new.
            let more = subtract(speed, scale(of.moved.speed(), keeps));
            let point = &mut self.points[index];
            point.position = add(point.position, scale(more, h));
            let moved = Moved::of(from, speed);
            self.point_holds[index].of_muscle.moved = moved;
            self.flesh_moved[index] = moved;
        }
    }

    /// How much farther apart points `a` and `b`, `length` apart along `way`, rest
    /// than as built, as their muscles have moved them, and how fast that grows:
    /// what is no strain on the fiber that joins them.
    pub(super) fn muscles_part(&self, a: usize, b: usize, way: Vec2, length: f64) -> (f64, f64) {
        let (Some(a), Some(b)) = (self.flesh_moved.get(a), self.flesh_moved.get(b)) else {
            return (0.0, 0.0);
        };
        let between = |a: [f32; 2], b: [f32; 2]| [b[0] - a[0], b[1] - a[1]];
        (
            along(way, between(a.off, b.off)) / length,
            along(way, between(a.speed, b.speed)) / length,
        )
    }

    /// The same of the area of the triangle of `corners`, which grows with each by
    /// `gradients`.
    pub(super) fn muscles_grow(&self, corners: [usize; 3], gradients: &[Vec2; 3]) -> (f64, f64) {
        let mut grown = (0.0, 0.0);
        if !self.flesh_moved.is_empty() {
            for (corner, &gradient) in corners.into_iter().zip(gradients) {
                let moved = &self.flesh_moved[corner];
                grown.0 += along(gradient, moved.off);
                grown.1 += along(gradient, moved.speed);
            }
        }
        grown
    }

    /// Makes the flesh of every fighter's muscles, and what holds it on their
    /// bones, as firm as they work for the step that begins, in substeps `h` long.
    pub(super) fn firm_flesh(&mut self, h: f64) {
        if !self.materials.muscles_firm_up {
            return;
        }
        let (runs, fall) = (self.shear_runs_at(), self.gravity_px());
        for body in 0..self.bodies.len() {
            let pulls = self.joints_pull(body, h);
            for muscle in &mut self.bodies[body].muscles {
                muscle.pull = (muscle.works.iter())
                    .map(|&(place, way, share)| share * pulls[place][way])
                    .fold(0.0, f64::max);
                muscle.rings = Rings::of(muscle, runs, fall, h);
            }
        }
        if self.flesh_places.len() != self.points.len() {
            return;
        }
        for (point, hold) in self.points.iter().zip(&mut self.point_holds) {
            let of = &mut hold.of_muscle;
            if of.muscle > 0 {
                let muscles = &self.bodies[point.body as usize].muscles;
                let pull = (muscles.get(usize::from(of.muscle) - 1)).map_or(0.0, |of| of.pull);
                of.firm = of.firms * (FIRMS * pull) as f32;
            }
        }
        let firm = |point: usize| self.point_holds[point].of_muscle.firm;
        let place = |point: usize| self.flesh_places[point];
        // The fibers on one step and the triangles on the next: neither a muscle's
        // work nor its bones' pose goes far in a sixtieth of a second.
        let step = self.substeps_begun / self.materials.substeps.max(1) as u64;
        if step.is_multiple_of(2) {
            let firmed = (self.springs.iter()).map(|spring| {
                let more = match spring.layer {
                    TissueLayer::Muscle => 0.5 * (firm(spring.a) + firm(spring.b)),
                    TissueLayer::Skin => 0.0,
                };
                if more <= 0.0 {
                    return Firm::default();
                }
                let held = distance(place(spring.a), place(spring.b)) as f32;
                Firm { more, held }
            });
            self.firm_springs.clear();
            self.firm_springs.extend(firmed);
        } else {
            let firmed = (self.areas.iter()).map(|area| {
                let more = match area.layer {
                    TissueLayer::Muscle => (firm(area.a) + firm(area.b) + firm(area.c)) / 3.0,
                    TissueLayer::Skin => 0.0,
                };
                if more <= 0.0 {
                    return Firm::default();
                }
                let held = signed_area(place(area.a), place(area.b), place(area.c)) as f32;
                Firm { more, held }
            });
            self.firm_areas.clear();
            self.firm_areas.extend(firmed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Hinge;
    use crate::simulation::on_all_cores::in_order;
    use crate::simulation::side_fights::RandomMoves;

    /// What a fighter is doing at a step, for the read-out.
    const WHEN: [&str; 6] = [
        "standing",
        "stepping",
        "punch going out",
        "just landed",
        "just struck",
        "limp",
    ];

    /// The parts its flesh is told by.
    const PARTS: [&str; 8] = [
        "upper arm",
        "forearm",
        "thigh",
        "shin",
        "belly",
        "lower back",
        "chest, front",
        "chest, back",
    ];

    /// What one fight's muscles did.
    #[derive(Clone, Default)]
    struct Worked {
        /// Of each joint, each way it turns, and each thing the fighter does:
        /// how hard the muscles are switched on at each step, and how hard they
        /// pull, as shares of their strength.
        on: Vec<[[Vec<f32>; 6]; 2]>,
        pulls: Vec<[[Vec<f32>; 6]; 2]>,
        /// Of each part and each thing the fighter does: how far each point of
        /// muscle is from where it was in its place on the bones over the last
        /// third of a second, in millimetres.
        off: Vec<[Vec<f32>; 6]>,
        /// The same of the skin over it.
        skin: Vec<[Vec<f32>; 6]>,
    }

    fn worked_in(seed: u64, seconds: f64) -> Worked {
        let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
        let dt = world.materials.fixed_dt;
        let mm = world.mm_per_px();
        let mut moves = RandomMoves::new(seed);
        let mut found = Worked {
            on: vec![Default::default(); 16],
            pulls: vec![Default::default(); 16],
            off: vec![Default::default(); PARTS.len()],
            skin: vec![Default::default(); PARTS.len()],
        };
        let part_of = |world: &World, index: usize| -> Option<usize> {
            let point = &world.points[index];
            let posture = world.point_holds[index].posture;
            if posture.weights[0] < 0.6 {
                return None;
            }
            let bone = world.bones.get(posture.bones[0])?;
            let rig = world.bodies[point.body as usize].fighter.as_ref()?;
            let front = |from: Vec2, to: Vec2| {
                let facing = if point.body == 0 { 1.0 } else { -1.0 };
                let across = cross(subtract(to, from), subtract(point.home, from));
                across * facing > 0.0
            };
            Some(match bone.part {
                BonePart::UpperArm => 0,
                BonePart::Forearm => 1,
                BonePart::Thigh => 2,
                BonePart::Shin => 3,
                BonePart::Pelvis | BonePart::Spine => {
                    let chest = posture.bones[0] == rig.thoracic;
                    // The trunk's bones run upward.
                    let (low, high) = if bone.home_a.y > bone.home_b.y {
                        (bone.home_a, bone.home_b)
                    } else {
                        (bone.home_b, bone.home_a)
                    };
                    match (chest, front(low, high)) {
                        (false, true) => 4,
                        (false, false) => 5,
                        (true, true) => 6,
                        (true, false) => 7,
                    }
                }
                _ => return None,
            })
        };
        let parts: Vec<Option<usize>> = (0..world.points.len())
            .map(|index| part_of(&world, index))
            .collect();
        let mut usual = vec![Vec2::default(); world.points.len()];
        let mut since_punch = [1000usize; 2];
        let mut since_landed = [1000usize; 2];
        let mut since_struck = [1000usize; 2];
        for step in 0..(seconds / dt) as usize {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            for since in since_punch
                .iter_mut()
                .chain(&mut since_landed)
                .chain(&mut since_struck)
            {
                *since += 1;
            }
            for landed in world.landed_punches() {
                since_landed[landed.by] = 0;
                since_struck[landed.on] = 0;
            }
            let mut when = [None; 2];
            for body in 0..2 {
                let Some(doing) = world.fighter_doing(body) else {
                    continue;
                };
                if doing.punch.is_some() {
                    since_punch[body] = 0;
                }
                when[body] = if world.muscles_let_go(body, Limb::None) {
                    Some(5)
                } else if doing.fallen || doing.getting_up {
                    None
                } else if since_struck[body] < 8 {
                    Some(4)
                } else if since_landed[body] < 6 {
                    Some(3)
                } else if doing.punch.is_some_and(|punch| punch.going_out) {
                    Some(2)
                } else if doing.step.is_some() {
                    Some(1)
                } else if since_punch[body] > 20 && since_struck[body] > 40 {
                    Some(0)
                } else {
                    None
                };
                let Some(when) = when[body] else { continue };
                let Some(rig) = world.bodies[body].fighter.as_ref() else {
                    continue;
                };
                let h = dt / world.materials.substeps as f64;
                for (place, &joint) in rig.hinges.iter().enumerate() {
                    let joint = &world.bone_joints[joint];
                    let strongest = joint.drive.max_torque * world.newton_metres() * h;
                    let given = joint.drive_impulse / strongest.max(EPSILON);
                    for way in 0..2 {
                        let pull = if way == 0 { given } else { -given };
                        found.on[place][way][when].push(joint.drive.activation[way] as f32);
                        found.pulls[place][way][when].push(pull.max(0.0) as f32);
                    }
                }
            }
            for index in 0..world.points.len().min(parts.len()) {
                let (Some(part), Some(place)) = (parts[index], world.posture_target(index)) else {
                    continue;
                };
                // Along and across its bone, so that the bone's turn is none
                // of it.
                let bone = &world.bones[world.point_holds[index].posture.bones[0]];
                let along = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
                let off = subtract(world.points[index].position, place);
                let off = Vec2 {
                    x: dot(off, along),
                    y: cross(along, off),
                };
                if step == 0 {
                    usual[index] = off;
                }
                let moved = distance(off, usual[index]) * mm;
                usual[index] = lerp(usual[index], off, dt / 0.33);
                if let Some(when) = when[world.points[index].body as usize] {
                    if (step + index) % 4 == 0 {
                        let of = match world.points[index].layer {
                            TissueLayer::Muscle => &mut found.off,
                            TissueLayer::Skin => &mut found.skin,
                        };
                        of[part][when].push(moved as f32);
                    }
                }
            }
        }
        found
    }

    /// The left of the game's two fighters, the other out of reach, with their
    /// muscles that firm up.
    fn fighters() -> World {
        let changed = [("muscles_firm_up".into(), "true".into())];
        many_falls::fighters_on(&changed, 1.9)
    }

    /// How the flesh of a fighter's forearm swings on its bone, as that goes along
    /// itself at `speed` metres a second and stops at once, its muscles pulling
    /// with `pull` of their strength: the farthest, in millimetres, and how often
    /// a second.
    fn swings(speed: f64, pull: f64) -> (f64, f64) {
        let mut world = fighters();
        let mm = world.mm_per_px();
        let mut muscle = (world.bodies[0].muscles.iter())
            .find(|muscle| muscle.name == "forearm, under")
            .expect("a forearm")
            .clone();
        (muscle.lag, muscle.lag_speed, muscle.was) = (Vec2::default(), Vec2::default(), None);
        muscle.pull = pull;
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        muscle.rings = Rings::of(&muscle, world.shear_runs_at(), 0.0, h);
        let (a, b) = (world.bones[muscle.bone].a, world.bones[muscle.bone].b);
        let along = normalized(subtract(b, a), Vec2 { x: 1.0, y: 0.0 });
        let (mut gone, mut farthest, mut last) = (0.0, 0.0f64, 0.0);
        let mut turns: Vec<usize> = Vec::new();
        for substep in 0..360 {
            let stopped = substep >= 240;
            gone += if stopped {
                0.0
            } else {
                speed * 1000.0 / mm * h
            };
            let bone = &mut world.bones[muscle.bone];
            bone.previous_a = add(a, scale(along, gone));
            bone.previous_b = add(b, scale(along, gone));
            muscle.shake(&world.bones[muscle.bone], h);
            let lag = dot(muscle.lag, along) * mm;
            if stopped {
                farthest = farthest.max(lag.abs());
                if lag * last < 0.0 {
                    turns.push(substep);
                }
            }
            last = lag;
        }
        let hertz = 1.0 / ((turns[2] - turns[0]) as f64 * h);
        (farthest, hertz)
    }

    /// A forearm's flesh swings on its bone when that is stopped as a real one's
    /// does: struck on something hard, it moved up to 17 mm and rang at 14 and 20
    /// times a second, and tensed it moved half as far (Pain and Challis 2002). A
    /// third of its strength does that here.
    #[test]
    fn a_stopped_forearms_flesh_swings_on_and_half_as_far_tensed() {
        let (relaxed, slow) = swings(1.0, 0.0);
        assert!((12.0..21.0).contains(&slow), "it rings at {slow:.1} Hz");
        assert!((4.0..17.0).contains(&relaxed), "by {relaxed:.1} mm");
        let (tensed, fast) = swings(1.0, 1.0 / 3.0);
        assert!(fast > 1.8 * slow, "{fast:.1} Hz tensed, {slow:.1} relaxed");
        let share = tensed / relaxed;
        assert!((0.35..0.6).contains(&share), "{share:.2} of as far");
    }

    /// Where the tests press a belly, in body heights below his crown: its middle, clear
    /// of the ribs and the hips. From one of these places to the next he pushes back up to
    /// half as hard again, by which points of its wall lie before the rod.
    const BELLY: [f64; 7] = [0.425, 0.43, 0.435, 0.44, 0.445, 0.45, 0.455];

    /// A rod of `kg`, `radius_mm` thick from its middle, let go at `speed` metres a
    /// second at each place of the belly (`BELLY`) of a fighter whose skeleton stands
    /// still and whose muscles all pull with `pull` of their strength: how long it has
    /// pressed, how far it has gone in, in millimetres, and how hard he pushed it,
    /// in newtons (`belly::Ram::pushed`).
    fn pressed(rod: (f64, f64, f64), pull: f64) -> Vec<Vec<(f64, f64, f64)>> {
        let mut world = fighters();
        world.muscles_held = Some(pull);
        world.hold_skeletons_still(true);
        let (dt, idle) = (world.materials.fixed_dt, InputState::default());
        let lumbar = world.bodies[0].fighter.as_ref().expect("a fighter").lumbar;
        for _ in 0..30 {
            world.step(dt, &idle, crate::scenarios::SCENARIO_WIDTH);
        }
        on_all_cores::all_in_order(BELLY.len(), |at| {
            let mut world = world.clone();
            world.let_ram_go_at(Some(lumbar), rod, BELLY[at]);
            for _ in 0..24 {
                world.step(dt, &idle, crate::scenarios::SCENARIO_WIDTH);
            }
            world.ram.as_ref().expect("a rod").pushed.clone()
        })
    }

    /// How hard he pushed as the rod was first `deep` millimetres in.
    fn push_at(pushed: &[(f64, f64, f64)], deep: f64) -> Option<f64> {
        (pushed.windows(2).find(|pair| pair[1].1 >= deep)).map(|pair| {
            let share = (deep - pair[0].1) / (pair[1].1 - pair[0].1).max(EPSILON);
            pair[0].2 + (pair[1].2 - pair[0].2) * share
        })
    }

    /// A rod that presses slowly, as a thumb does: heavy, so that what it presses
    /// does not stop it.
    const PRESSES: (f64, f64, f64) = (60.0, 0.4, 30.0);

    /// The mean over the places of a belly pressed.
    fn over_the_belly(
        pressed: &[Vec<(f64, f64, f64)>],
        of: impl Fn(&[(f64, f64, f64)]) -> f64,
    ) -> f64 {
        pressed.iter().map(|pushed| of(pushed)).sum::<f64>() / pressed.len() as f64
    }

    /// A belly tensed to a third of its strength pushes back harder at what presses it
    /// than a relaxed one, 1.9 and 1.6 times as hard 25 and 30 mm in, and so is pressed in
    /// less far. People's do 2.2 to 2.9 times as hard (Remus et al. 2024), which
    /// `FIRM_BELLY_GIVES` was set for from one place of it, on a skeleton that gave way
    /// under the rod (until 2026-12-28). With the muscles' work left out of it, no harder.
    #[test]
    fn a_tensed_belly_pushes_back_harder() {
        let (relaxed, tensed) = (pressed(PRESSES, 0.0), pressed(PRESSES, 1.0 / 3.0));
        for deep in [25.0, 30.0] {
            let [relaxed, tensed] = [&relaxed, &tensed].map(|pressed| {
                over_the_belly(pressed, |pushed| {
                    push_at(pushed, deep).expect("a rod so far in")
                })
            });
            let times = tensed / relaxed;
            println!("{deep} mm in, {relaxed:.0} N relaxed and {tensed:.0} tensed");
            assert!(
                (1.4..3.5).contains(&times),
                "{times:.1} times, {deep} mm in"
            );
        }
        let [relaxed, tensed] = [&relaxed, &tensed].map(|pressed| {
            over_the_belly(pressed, |pushed| {
                pushed.iter().map(|push| push.1).fold(0.0, f64::max)
            })
        });
        println!("at the deepest, {relaxed:.1} mm relaxed and {tensed:.1} tensed");
        let share = tensed / relaxed;
        assert!(share < 0.92, "{share:.3} of as far in");
    }

    /// A limp fighter's flesh swings farther on its bones than one's whose muscles
    /// work: over the same knockout fall, more than twice as far on the thighs.
    /// Neither parts from them: where the bones carry it is never left by more than
    /// a muscle's depth lets it.
    #[test]
    fn a_limp_fighters_flesh_swings_farther() {
        let swung = |pull: Option<f64>| -> f64 {
            let mut world = fighters();
            let (dt, idle) = (world.materials.fixed_dt, InputState::default());
            let mm = world.mm_per_px();
            for _ in 0..70 {
                world.step(dt, &idle, crate::scenarios::SCENARIO_WIDTH);
            }
            world.knock_out(0, Measure::Turn, 40.0, 34.0);
            world.muscles_held = pull;
            let mut farthest = 0.0f64;
            for _ in 0..90 {
                world.step(dt, &idle, crate::scenarios::SCENARIO_WIDTH);
                for muscle in &world.bodies[0].muscles {
                    let lag = muscle.lags(LAGS_AT_MOST_MM / mm);
                    let far = hypot(lag.x, lag.y) * mm;
                    assert!(far <= (muscle.deep * mm * LAGS_AT_MOST).min(LAGS_AT_MOST_MM));
                    if muscle.name.ends_with("of the thigh") {
                        farthest = farthest.max(far);
                    }
                }
            }
            farthest
        };
        let (limp, working) = (swung(None), swung(Some(0.6)));
        assert!(limp > 8.0, "limp, by {limp:.1} mm");
        assert!(
            limp > 2.0 * working,
            "limp {limp:.1} mm, working {working:.1}"
        );
    }

    /// Its mirror image's muscles work as a fighter's own do: each has the same
    /// flesh, turns its joints the other way round, and lies on the other side.
    #[test]
    fn a_mirrored_fighter_has_the_same_muscles() {
        let world = fighters();
        let [left, right] = [0, 1].map(|body| &world.bodies[body].muscles);
        assert_eq!(left.len(), 21);
        assert_eq!(left.len(), right.len());
        for (one, other) in left.iter().zip(right) {
            assert_eq!((one.name, one.deep), (other.name, other.deep));
            assert_eq!(one.middle.1, -other.middle.1);
            for (&(place, way, share), &mirrored) in one.works.iter().zip(&other.works) {
                assert_eq!((place, 1 - way, share), mirrored);
            }
        }
        // What bends the elbow lies before the upper arm, and works as it bends.
        let elbow = place(Hinge::Elbow(Side::Lead));
        for (body, muscles) in [(0, left), (1, right)] {
            let biceps = muscles.iter().find(|muscle| muscle.name == "biceps");
            let (_, way, _) = biceps.expect("a biceps").works[0];
            let joint = world.bodies[body]
                .fighter
                .as_ref()
                .expect("a fighter")
                .hinges[elbow];
            let joint = &world.bone_joints[joint];
            // Bent, the hand comes up to the shoulder: the way of less room from
            // a guard, whose elbow is already bent.
            let room = [joint.max_angle, -joint.min_angle];
            assert!(room[way] < room[1 - way], "{room:?}, way {way}");
        }
    }

    /// Prints how a fighter's belly pushes back at a rod that presses it slowly and
    /// at one that strikes, by how hard its muscles pull, the mean over its middle (`cargo test --release
    /// --lib print_pressed_muscles -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_pressed_muscles() {
        for (name, rod) in [
            ("pressed by 60 kg at 0.4 m/s", PRESSES),
            ("struck by 2.9 kg at 6 m/s", (2.9, 6.0, 30.0)),
        ] {
            println!("a belly {name}:");
            for pull in [0.0, 1.0 / 3.0, 0.6, 1.0] {
                let pressed = pressed(rod, pull);
                let most = |of: fn(&(f64, f64, f64)) -> f64| {
                    over_the_belly(&pressed, |pushed| pushed.iter().map(of).fold(0.0, f64::max))
                };
                let tell = |deep: f64| {
                    let all: Option<Vec<f64>> =
                        pressed.iter().map(|pushed| push_at(pushed, deep)).collect();
                    all.map_or("     -".into(), |all| {
                        format!("{:>6.0}", all.iter().sum::<f64>() / all.len() as f64)
                    })
                };
                println!(
                    "  pulling {pull:.2}: 10, 20, 30 and 40 mm in he pushes with {} N; at most {:>6.0} N; {:>5.1} mm in at the deepest",
                    [10.0, 20.0, 30.0, 40.0].map(tell).join(" "),
                    most(|push| push.2),
                    most(|push| push.1),
                );
            }
        }
    }

    /// Prints how far each muscle of a fighter swings on its bone, the most of
    /// every ten steps, with how hard it pulls then, over steps `RP_FROM` to `RP_TO`
    /// of fight `RP_FIRST` (`RP_BODY`, 0 for the left fighter; `RP_AIS` with
    /// `RP_SET=muscles_firm_up=true` and `RP_SET_AT` for the moment it begins).
    #[test]
    #[ignore]
    fn print_muscles_swinging() {
        let number = |name: &str, or: usize| -> usize {
            (std::env::var(name).ok()).map_or(or, |value| value.parse().expect("a number"))
        };
        let (body, set_at) = (number("RP_BODY", 1), number("RP_SET_AT", 0));
        let (from, to) = (number("RP_FROM", 915), number("RP_TO", 1000));
        let mut world = ai_fighters::tests::fighters_set_from(set_at, SIDE_FIGHTER_SPACING);
        let (dt, mm) = (world.materials.fixed_dt, world.mm_per_px());
        let mut moves = RandomMoves::new(number("RP_FIRST", 8) as u64);
        let count = world.bodies[body].muscles.len();
        let mut most = vec![(0.0f64, 0.0f64); count];
        println!(
            "steps  {}",
            (world.bodies[body].muscles.iter())
                .map(|muscle| format!("{:>10.9}", muscle.name))
                .collect::<String>()
        );
        for step in 1..=to {
            if step == set_at && set_at > 0 {
                let set = std::env::var("RP_SET").expect("RP_SET with RP_SET_AT");
                for (name, value) in crate::parse_settings(&[set]).expect("settings") {
                    world.set_setting(&name, &value).expect("a setting");
                }
            }
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            if step < from {
                continue;
            }
            for (most, muscle) in most.iter_mut().zip(&world.bodies[body].muscles) {
                let lag = muscle.lags(LAGS_AT_MOST_MM / mm);
                let far = hypot(lag.x, lag.y) * mm;
                if far >= most.0 {
                    *most = (far, muscle.pull);
                }
            }
            if step % 10 == 0 {
                let told: String = (most.iter())
                    .map(|(far, pull)| format!("{far:>5.1}/{pull:.2}"))
                    .collect();
                println!("{step:>5}  {told}");
                most.fill((0.0, 0.0));
            }
        }
    }

    /// Prints a fighter's muscles: how much flesh each has, how deep it is, and
    /// how fast it rings at rest and pulling its hardest
    /// (`cargo test --release --lib print_the_muscles -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_the_muscles() {
        let changed = [("muscles_firm_up".into(), "true".into())];
        let world = many_falls::fighters_on(&changed, SIDE_FIGHTER_SPACING);
        let mm = world.mm_per_px();
        let runs = world.shear_runs_at();
        println!(
            "{} points, {} fibers, {} bodies; a wave of shear runs at {:.2} m/s in relaxed muscle",
            world.points.len(),
            world.springs.len(),
            world.bodies.len(),
            runs * mm * 0.001
        );
        for (place, muscle) in world.bodies[0].muscles.iter().enumerate() {
            let of: Vec<&PointHold> = (world.points.iter().zip(&world.point_holds))
                .filter(|(point, hold)| {
                    point.body == 0 && usize::from(hold.of_muscle.muscle) == place + 1
                })
                .map(|(_, hold)| hold)
                .collect();
            let most = of
                .iter()
                .map(|hold| hold.of_muscle.lags)
                .fold(0.0, f32::max);
            let swells = (of.iter())
                .map(|hold| hold.of_muscle.swells.abs())
                .fold(0.0, f32::max);
            let hertz = runs / (4.0 * muscle.deep);
            println!(
                "  {:<20} {:>4} points, {:>4.0} mm deep, rings at {:>4.1} Hz, {:>4.1} at its hardest; lags by {most:.2} of its middle at most, swells {:.1} mm; works at {}",
                muscle.name,
                of.len(),
                muscle.deep * mm,
                hertz,
                hertz * (1.0 + FIRMS).sqrt(),
                f64::from(swells) * mm,
                (muscle.works.iter())
                    .map(|&(place, way, share)| format!("{:?} {way} {share}", Hinge::ALL[place]))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
    }

    /// Prints, step by step, one muscle of the fighter that throws a punch: how
    /// hard it pulls, how fast its bone goes, how far its flesh lags by its own
    /// reckoning and how far the skin over it really is off its place
    /// (`RP_MUSCLE`, a name; `RP_FIRST` the fight; `RP_FROM` and `RP_TO` steps).
    #[test]
    #[ignore]
    fn print_one_muscle() {
        let text = |name: &str, or: &str| std::env::var(name).unwrap_or(or.into());
        let number = |name: &str, or: &str| text(name, or).parse::<usize>().expect("a number");
        let name = text("RP_MUSCLE", "forearm, under");
        let body = number("RP_BODY", "0");
        let mut world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
        let (dt, mm) = (world.materials.fixed_dt, world.mm_per_px());
        let mut moves = RandomMoves::new(number("RP_FIRST", "1") as u64);
        let place = (world.bodies[body].muscles.iter())
            .position(|muscle| muscle.name == name)
            .expect("a muscle of that name")
            + number("RP_REAR", "0") * 8;
        let flesh: Vec<usize> = (0..world.points.len())
            .filter(|&index| {
                let of = world.point_holds[index].of_muscle;
                world.points[index].body as usize == body
                    && world.points[index].layer == TissueLayer::Skin
                    && usize::from(of.muscle) == place + 1
                    && of.lags > 0.8
            })
            .collect();
        println!(
            "{} points of skin over the middle of the {name}",
            flesh.len()
        );
        let under: Vec<usize> = (world.attachments.iter())
            .filter(|tie| flesh.contains(&tie.skin_point))
            .map(|tie| tie.muscle_point)
            .take(1)
            .collect();
        let told = number("RP_TELL", "100000");
        for step in 0..=number("RP_TO", "200") {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            if step == told {
                world.trace(&[Traced::Point(flesh[0]), Traced::Point(under[0])]);
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            if step == told {
                for (target, name) in ["skin", "muscle"].iter().enumerate() {
                    let index = [flesh[0], under[0]][target];
                    let of = world.point_holds[index].of_muscle;
                    println!("{name} {index}: {of:?}");
                    for stage in world.traced_stages() {
                        if stage.target == target {
                            println!(
                                "   {:.2} {:<18} changes its speed by {:>7.2} {:>7.2} m/s",
                                stage.time,
                                stage.phase,
                                (stage.velocity_after.x - stage.velocity_before.x) * mm * 0.001,
                                (stage.velocity_after.y - stage.velocity_before.y) * mm * 0.001,
                            );
                        }
                    }
                }
                world.trace(&[]);
            }
            if step < number("RP_FROM", "0") {
                continue;
            }
            let muscle = &world.bodies[body].muscles[place];
            let went = muscle.was.map_or(Vec2::default(), |(_, went)| went);
            let (mut off, mut asked) = (Vec2::default(), Vec2::default());
            for &index in &flesh {
                let place = world.posture_target(index).unwrap_or_default();
                let of = world.point_holds[index].of_muscle;
                let share = 1.0 / flesh.len() as f64;
                off = add(
                    off,
                    scale(subtract(world.points[index].position, place), share),
                );
                asked = add(asked, scale(of.moved.off(), share));
            }
            let doing = world.fighter_doing(body).unwrap_or_default();
            println!(
                "{step:>4} pulls {:.2}, bone at {:>5.1} {:>5.1} m/s, lags {:>6.1} {:>6.1} mm, asked {:>6.1} {:>6.1}, is off {:>6.1} {:>6.1}  {}",
                muscle.pull,
                went.x * mm * 0.001,
                went.y * mm * 0.001,
                muscle.lag.x * mm,
                muscle.lag.y * mm,
                asked.x * mm,
                asked.y * mm,
                off.x * mm,
                off.y * mm,
                doing.punch.map_or(String::new(), |punch| format!("{punch:?}")),
            );
        }
    }

    /// Prints how hard the fighters' muscles work in random fights, joint by
    /// joint and way by way, and how far their flesh moves on the bones, by what
    /// the fighter is doing (`cargo test --release --lib print_working_muscles --
    /// --ignored --nocapture`; `RP_FIGHTS`, `RP_FIRST`, `RP_SECONDS` and `RP_SET`
    /// as `print_torn_places` takes them).
    #[test]
    #[ignore]
    fn print_working_muscles() {
        let number = |name: &str| -> Option<f64> { std::env::var(name).ok()?.parse().ok() };
        let fights = number("RP_FIGHTS").map_or(16, |fights| fights as usize);
        let first = number("RP_FIRST").map_or(1, |first| first as u64);
        let seconds = number("RP_SECONDS").unwrap_or(20.0);
        let mut all = Worked::default();
        in_order(
            fights,
            |index| worked_in(first + index as u64, seconds),
            |_, one| {
                if all.on.is_empty() {
                    all = one;
                    return;
                }
                for (sum, more) in [(&mut all.on, one.on), (&mut all.pulls, one.pulls)] {
                    for (sum, more) in sum
                        .iter_mut()
                        .flatten()
                        .flatten()
                        .zip(more.into_iter().flatten().flatten())
                    {
                        sum.extend(more);
                    }
                }
                for (sum, more) in [(&mut all.off, one.off), (&mut all.skin, one.skin)] {
                    for (sum, more) in sum.iter_mut().flatten().zip(more.into_iter().flatten()) {
                        sum.extend(more);
                    }
                }
            },
        );
        let at = |found: &mut Vec<f32>, share: f64| {
            if found.is_empty() {
                return f32::NAN;
            }
            let place = (share * (found.len() - 1) as f64) as usize;
            *found.select_nth_unstable_by(place, f32::total_cmp).1
        };
        println!("shares of their strength, middle and one in ten over, {fights} fights of {seconds:.0} s");
        println!(
            "  {:<34}{}",
            "",
            WHEN.map(|when| format!("{when:>18}")).concat()
        );
        for (name, all) in [("switched on", &mut all.on), ("pull", &mut all.pulls)] {
            println!("{name}:");
            for (place, ways) in all.iter_mut().enumerate() {
                for (way, when) in ways.iter_mut().enumerate() {
                    let told: String = when
                        .iter_mut()
                        .map(|found| format!("{:>10.2} {:>5.2}  ", at(found, 0.5), at(found, 0.9)))
                        .collect();
                    println!(
                        "  {:<24}{:>8}  {told}",
                        format!("{:?}", Hinge::ALL[place]),
                        ["first", "second"][way]
                    );
                }
            }
        }
        for (name, all) in [("muscle", &mut all.off), ("the skin", &mut all.skin)] {
            println!("how far {name} moves on its bones, mm, middle, one in ten and one in a hundred over:");
            for (part, when) in all.iter_mut().enumerate() {
                let told: String = when
                    .iter_mut()
                    .map(|found| {
                        let [half, tenth, hundredth] =
                            [0.5, 0.9, 0.99].map(|share| at(found, share));
                        format!("{half:>6.1}{tenth:>6.1}{hundredth:>6.1}")
                    })
                    .collect();
                println!("  {:<34}{told}", PARTS[part]);
            }
        }
    }
}
