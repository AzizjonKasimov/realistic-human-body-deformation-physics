//! The solver that moves the body's tissue and bones, rebuilt from Box2D v3's
//! soft step (Erin Catto, MIT: `b2MakeSoft` in `solver.h`, the stages of
//! `solver.c`, the spring of `distance_joint.c`). Each step splits into
//! substeps. Each substep integrates velocities, warm starts every soft
//! constraint with the impulse it carried last, and solves each against the
//! error it had when the substep began, in passes between which the body's
//! contacts and bones' lengths are still projected by position. Box2D then
//! relaxes its constraints once more to take out the speed their position
//! correction added; here the projections would cancel that speed again
//! every step, and leave it hidden in a body at rest, so there is no relax.
//!
//! A soft constraint is a spring and damper solved implicitly (Catto, "Soft
//! Constraints", GDC 2011): given its stiffness as a frequency and its damping
//! ratio, `Softness` says how much of its error it closes each substep, how
//! much of its effective mass it pushes with, and how much the impulse it has
//! already given softens the next. Tissue (`tissue.rs`) sets each spring's
//! stiffness from what the real tissue measures, so the body is as stiff with
//! any number of substeps, unlike the share of the error each pass closed
//! before.
//!
//! The tissue and bones keep their positions as now and a step ago, as the
//! rest of the engine reads them. While the substeps run, `previous` is where
//! a point was when the substep began, and a point's velocity is how far it
//! moves in a substep over the substep's length, so a velocity change moves
//! `position`.

use super::*;

/// The engine's unit of mass, in kilograms. The tools' inertia was set in it
/// and a muscle point of the old mesh weighed 1.25 of it; tissue weighs what
/// it does in a body (`tissue.rs`), in the same unit.
pub(super) const KG_PER_MASS: f64 = 0.1;

/// Share of its speed past the flesh it hangs from a cut's ghost keeps each
/// substep.
const GHOST_SPEED_KEPT: f64 = 0.5;

/// How a soft constraint closes its error over a substep of length `h`, from
/// its angular frequency `omega` and damping ratio `zeta` (`b2MakeSoft`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Softness {
    bias_rate: f64,
    mass_scale: f64,
    impulse_scale: f64,
}

impl Softness {
    pub(super) fn new(omega: f64, zeta: f64, h: f64) -> Self {
        let a1 = 2.0 * zeta + h * omega;
        let a2 = h * omega * a1;
        let a3 = 1.0 / (1.0 + a2);
        Self {
            bias_rate: omega / a1.max(EPSILON),
            mass_scale: a2 * a3,
            impulse_scale: a3,
        }
    }

    /// The softness of a spring of stiffness `stiffness` (in newtons per
    /// metre) on a constraint of effective mass `mass` (in the engine's unit).
    pub(super) fn of_spring(stiffness: f64, mass: f64, zeta: f64, h: f64) -> Self {
        Self::new(
            (stiffness / (mass * KG_PER_MASS).max(1.0e-12)).sqrt(),
            zeta,
            h,
        )
    }

    /// The softness of a spring of stiffness `stiffness` and damping
    /// `damping`, in the engine's units, on a constraint of effective mass
    /// `mass`: the same implicit spring as [`Softness::new`], set by how stiff
    /// and how damped the spring is rather than by how fast it rings on this
    /// mass, as Jolt's `SpringPart` takes it (Jorrit Rouwe, MIT), so it holds
    /// as the spring it stands for whatever the mass it acts on directly.
    pub(super) fn of_stiffness(stiffness: f64, damping: f64, mass: f64, h: f64) -> Self {
        let spring = damping + h * stiffness;
        if spring <= EPSILON {
            return Self {
                bias_rate: 0.0,
                mass_scale: 0.0,
                impulse_scale: 1.0,
            };
        }
        // Jolt's softness, 1 / (h (c + h k)), times the mass.
        let softness = mass / (h * spring);
        Self {
            bias_rate: stiffness / spring,
            mass_scale: 1.0 / (1.0 + softness),
            impulse_scale: softness / (1.0 + softness),
        }
    }

    /// The same constraint as a solver of many at once takes it (`spine.rs`):
    /// the rate it closes its error at, and how much it gives for each unit
    /// of impulse, as a share of what that impulse moves its effective mass
    /// by.
    pub(super) fn as_give(&self) -> (f64, f64) {
        (
            self.bias_rate,
            self.impulse_scale / self.mass_scale.max(1.0e-12),
        )
    }

    /// The impulse to add to a constraint with effective mass `mass`, moving
    /// at `speed` along it with error `error`, that has given `given` already.
    pub(super) fn impulse(&self, mass: f64, speed: f64, error: f64, given: f64) -> f64 {
        -self.mass_scale * mass * (speed + self.bias_rate * error) - self.impulse_scale * given
    }

    /// The terms of [`Softness::impulse`] for effective mass `mass` and
    /// error `error`, which hold while the speed and the impulse given
    /// change.
    fn terms(&self, mass: f64, error: f64) -> ImpulseTerms {
        ImpulseTerms {
            mass: -self.mass_scale * mass,
            bias: self.bias_rate * error,
            impulse_scale: self.impulse_scale,
        }
    }
}

/// The terms of a soft constraint's impulse that hold through a substep:
/// minus its mass scale times its effective mass, its bias rate times its
/// error, and its impulse scale ([`Softness::impulse`]).
#[derive(Clone, Copy, Debug, Default)]
struct ImpulseTerms {
    mass: f64,
    bias: f64,
    impulse_scale: f64,
}

impl ImpulseTerms {
    /// [`Softness::impulse`] at `speed`, `given` given already: the same sums
    /// in the same order, so the same impulse to the last bit.
    fn impulse(&self, speed: f64, given: f64) -> f64 {
        self.mass * (speed + self.bias) - self.impulse_scale * given
    }
}

/// What a soft constraint pulling along the line between two points works
/// out from where they were as the substep began, the same in every pass of
/// the substep: one over the distance between them, and its impulse's
/// terms. The way it pulls, from its first point to its second, is the line
/// between them times that ([`SoftLine::normal`]): worked out again in each
/// pass from the places it loads anyway, the same to the last bit, rather
/// than kept, which kept half as much again to read through every pass.
/// It does not act where it was skipped (no mass to move, its points on top
/// of each other, or no stiffness), which leaves the distance's inverse 0.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SoftLine {
    inverse_length: f64,
    terms: ImpulseTerms,
}

impl SoftLine {
    fn acts(&self) -> bool {
        self.inverse_length > 0.0
    }

    /// The way the line pulls, from `a` to `b`, where its points began the
    /// substep: as `scale(along, 1.0 / length)` worked it out.
    fn normal(&self, a: Vec2, b: Vec2) -> Vec2 {
        scale(subtract(b, a), self.inverse_length)
    }
}

/// What a triangle's soft hold on its area works out from where its corners
/// were as the substep began: its impulse's terms. The gradient of its area
/// at each corner (`area_gradients`) is worked out again in each pass from
/// the corners' places, which costs a few subtractions, rather than kept.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SoftArea {
    terms: ImpulseTerms,
    acts: bool,
}

/// The tissue's soft constraints judge themselves from where their points
/// were as the substep began (`place`), so each fiber, fat tie, and triangle
/// works out the same length, direction, stiffness, and softness in every
/// pass of a substep: only its speed and the impulse it has given change.
/// While `Materials::reuse_soft_work` is set, a substep's first pass keeps that
/// work here and its other passes use it, rather than working it out again,
/// to the same impulses to the last bit. The work is worked out afresh in a
/// pass after any point's place has moved (`World::places_moved`: a loose
/// piece of bone pushing flesh, `solve_bone_fragment_tissue_contacts`), or
/// the constraints grew; a constraint that broke since is still skipped, as
/// each pass asks. The ties of muscle to bone are left out: a bone that
/// breaks in a pass ties its flesh to its new pieces.
#[derive(Clone, Debug, Default)]
pub(super) struct SoftReuse {
    fibers: Vec<SoftLine>,
    fat: Vec<SoftLine>,
    areas: Vec<SoftArea>,
    /// The substep and the version of the points' places each list was
    /// worked out for (`World::substeps_begun`, `World::places_moved`).
    fibers_for: Option<(u64, u64)>,
    fat_for: Option<(u64, u64)>,
    areas_for: Option<(u64, u64)>,
    /// How many fibers have broken (`World::break_spring`): a triangle two
    /// of whose sides broke since its work was kept is no longer held, so
    /// the triangles' work is worked out again after any break.
    pub(super) springs_broken: u64,
}

/// Whether a list of kept work made for `made_for` may be used now, `now`,
/// for `count` constraints; if not, and work is kept at all, it is cleared
/// to `count` entries to be worked out in this pass, and marked for `now`.
fn kept_work<T: Clone + Default>(
    keep: bool,
    entries: &mut Vec<T>,
    made_for: &mut Option<(u64, u64)>,
    count: usize,
    now: (u64, u64),
) -> bool {
    if !keep {
        return false;
    }
    if *made_for == Some(now) && entries.len() == count {
        return true;
    }
    entries.clear();
    entries.resize(count, T::default());
    *made_for = Some(now);
    false
}

impl Softness {
    /// The impulse to add to a contact of effective mass `mass` whose two
    /// sides part at `speed` (negative closing) with `gap` between their
    /// surfaces (negative where they overlap), that has given `given`
    /// already, as Box2D v3 solves a contact point (`b2SolveContact`, Erin
    /// Catto, MIT): apart, only enough that they do not meet within the
    /// substep `h` (speculative); overlapping, softly, pushing them apart no
    /// faster than `max_push`.
    pub(super) fn contact_impulse(
        &self,
        mass: f64,
        speed: f64,
        gap: f64,
        given: f64,
        max_push: f64,
        h: f64,
    ) -> f64 {
        if gap > 0.0 {
            -mass * (speed + gap / h)
        } else {
            let bias = (self.bias_rate * gap).max(-max_push);
            -self.mass_scale * mass * (speed + bias) - self.impulse_scale * given
        }
    }
}

/// Where a point was when the substep began, which a constraint is judged
/// from.
fn place(point: &Point) -> Vec2 {
    point.previous
}

fn velocity(point: &Point, h: f64) -> Vec2 {
    scale(subtract(point.position, point.previous), 1.0 / h)
}

/// Changes a point's velocity by `change`, over a substep `h` long.
fn speed_up(point: &mut Point, change: Vec2, h: f64) {
    point.position = add(point.position, scale(change, h));
}

pub(super) fn bone_place(bone: &BoneSegment) -> (Vec2, Vec2) {
    (bone.previous_a, bone.previous_b)
}

pub(super) fn speed_up_bone(bone: &mut BoneSegment, change_a: Vec2, change_b: Vec2, h: f64) {
    bone.a = add(bone.a, scale(change_a, h));
    bone.b = add(bone.b, scale(change_b, h));
}

/// A quarter turn counterclockwise.
pub(super) fn perpendicular(value: Vec2) -> Vec2 {
    Vec2 {
        x: -value.y,
        y: value.x,
    }
}

impl Point {
    /// One over the point's mass; nothing moves a pinned point.
    pub(super) fn inverse_mass(&self) -> f64 {
        if self.pinned {
            0.0
        } else {
            1.0 / self.mass.max(EPSILON)
        }
    }
}

impl World {
    /// Works out each point's inverse mass for the substep about to be
    /// solved. Nothing a substep does changes what a point weighs or whether
    /// it is pinned: cuts and tears split points only once the step's motion
    /// is solved (`cuts.rs`), and a debug build checks it after each
    /// substep. So the soft constraints take each end's inverse mass from
    /// here, rather than dividing for it at every end on every pass.
    fn refresh_inverse_masses(&mut self) {
        self.inverse_masses.clear();
        self.inverse_masses
            .extend(self.points.iter().map(Point::inverse_mass));
    }
}

impl BoneSegment {
    /// One over the mass at each end of the bone, which carries half of it;
    /// nothing moves a pinned bone.
    pub(super) fn inverse_end_mass(&self) -> f64 {
        if self.pinned {
            0.0
        } else {
            2.0 / self.mass.max(EPSILON)
        }
    }

    /// Whether `point` is of the flesh this bone lies in: its own body's,
    /// and, of a side-view fighter, the sheet of its flesh the bone lies in
    /// (`Point::sheet`). A break and its pieces harm only that flesh. Seen
    /// from the side, an arm lies across the chest on the screen, a
    /// fighter's own held beside it or the other fighter's as its fist
    /// lands, and it is not round the chest's ribs: judged by where things
    /// are on the screen alone, a rib a cross broke tore the muscle of the
    /// fist that broke it, thirteen fibres in the step it broke and 267 by
    /// the end of that fight.
    pub(super) fn lies_in_flesh_of(&self, point: &Point) -> bool {
        point.body == self.body && point.sheet == self.sheet
    }

    /// Whether `other` lies in the same flesh as this bone
    /// (`lies_in_flesh_of`).
    pub(super) fn lies_with(&self, other: &BoneSegment) -> bool {
        other.body == self.body && other.sheet == self.sheet
    }
}

impl World {
    /// Solves this step's motion: the body's soft constraints in substeps, and
    /// its contacts and joints in passes within each. The tissue and bones come
    /// in where the step will carry them, as the step's prediction and the
    /// tool's shoves left them; each moves from where it began the step at
    /// that velocity instead, and ends with `previous` a step behind again.
    ///
    /// A step in which a tool strikes the belly fast takes more substeps than
    /// the others (`World::finer_substeps`).
    pub(super) fn solve_motion(&mut self, dt: f64, width: f64, floor_y: f64) {
        let usual = self.materials.substeps.max(1);
        let finer = self.finer_substeps(dt);
        self.finer = finer;
        let substeps = usual * finer;
        if finer > 1 {
            self.materials.substeps = substeps;
            self.scale_soft_impulses(1.0 / finer as f64);
        }
        let h = dt / substeps as f64;
        // A cut makes its ghosts only once a step's motion is solved
        // (`cuts.rs`), so whether there are any holds for the whole step. A
        // fight, with no knife, never has any, and looking through every
        // fiber for them each substep took a fiftieth of its step.
        let ghosts = self.points.iter().any(Point::is_ghost);
        self.timed("firm muscles", |world| world.firm_flesh(h));
        self.split_step_into_substeps(substeps);
        for substep in 0..substeps {
            self.solving = true;
            // Work kept from an earlier substep no longer holds.
            self.substeps_begun += 1;
            self.solver_dt = h;
            self.solver_progress = (substep + 1) as f64 / substeps as f64;
            self.mark_trace_time(substep as f64 / substeps as f64);
            // How each fighter's head turns as the substep begins, from how
            // it turned over the last (`knockout.rs`), watched as often in a
            // step of more substeps.
            if substep % finer == 0 {
                self.timed("heads", |world| world.watch_heads(h, h * finer as f64));
            }
            // Points, the outline's hold on them, the cuts' ghosts, then the
            // bones: each a phase of its own, so a trace names which moved
            // what. Each foot's flesh push over the last substep, for its
            // grip, before the floor lifts the flesh anew.
            self.timed("foot flesh", |world| world.measure_foot_flesh(h));
            self.timed("integrate", |world| {
                world.integrate_points(h, substeps, floor_y)
            });
            self.timed("outline hold", |world| world.pull_outline_round(h));
            self.timed("ghosts", |world| {
                if ghosts {
                    world.carry_ghosts_with_their_flesh();
                }
            });
            self.timed("integrate", |world| world.integrate_bones(h, substeps));
            // A joint's seat sliding over its bone moves on (`BoneJoint::seat`).
            for joint in &mut self.bone_joints {
                if joint.seat_speed != Vec2::default() {
                    joint.seat = add(joint.seat, scale(joint.seat_speed, h));
                }
            }
            // What tears this substep tears before the rest are warm started:
            // a tie that let go gives none of the pull it carried, which
            // nothing would take back.
            self.timed("bone attachments", Self::judge_bone_attachments);
            self.timed("attachments", Self::judge_attachments);
            self.timed("bone joints", Self::judge_bone_joints);
            self.refresh_inverse_masses();
            self.timed("bone pieces", Self::measure_bone_pieces);
            self.timed("skeleton", |world| world.begin_skeletons(h));
            // The flesh lags behind bones that were jolted, and swells as its
            // muscles work (`firm_muscles.rs`).
            self.timed("firm muscles", |world| world.shake_flesh(h));
            // And the shoulders' flesh goes on to the shape they have it in
            // (`shoulders.rs`).
            self.timed("shoulders", |world| world.shape_shoulders(h));
            self.timed("blows land", |world| world.land_fist_blows(h));
            self.timed("limbs meet", |world| world.measure_clashes(h));
            self.timed("foot pieces", Self::measure_feet);
            self.timed("joint sides", Self::measure_joint_sides);
            self.timed("spines", |world| world.measure_spines(h));
            if !self.outline_back.is_empty() {
                self.timed("outline hold", |world| world.give_outline_back(h));
            }
            // What holds a settling fighter up (`settling.rs`), before its
            // hold warm starts and pushes back on its feet; and what bears
            // one getting up (`rise.rs`).
            self.timed("settling", Self::measure_settling);
            self.timed("supports", Self::measure_rests);
            // The hands and feet whose joints stand at their stops, once it
            // is known which feet their fighters stand on
            // (`stopped_ends.rs`).
            self.timed("stopped ends", Self::measure_stopped_ends);
            // Where bones may meet the skin round them from inside this
            // substep (`skin_hold.rs`).
            self.timed("bones in skin", |world| world.measure_skin_holds(h));
            // Where a tool that presses the belly has got to (`press.rs`).
            self.timed("tool contact", |world| world.begin_press(h));
            self.begin_shaped_bones();
            if self.materials.warm_starting {
                self.warm_start_soft(h);
            } else {
                self.forget_soft_impulses();
            }
            for pass in 0..self.materials.contact_passes.max(1) {
                // The tissue's soft constraints, then how the body holds its
                // stance (`stance.rs`) and its joints, each kind a phase of its
                // own. A joint's muscles come before its limit and its hold on
                // the bones, as Box2D orders a joint's rows. The tissue's soft
                // hold on the skeleton, a spring of a hertz or two, is taken
                // on the substep's first pass only: it moves a point by a hair
                // a pass, and the warm start carries what it gave from one
                // substep to the next.
                self.timed("fibers", |world| world.solve_soft_springs(h));
                self.timed("fat", |world| world.solve_soft_attachments(h));
                self.timed("muscle ties", |world| world.solve_soft_bone_ties(h));
                self.timed("sleeves", |world| world.solve_sleeves(h));
                self.timed("areas", |world| world.solve_soft_areas(h));
                if pass == 0 {
                    self.timed("posture", |world| world.solve_posture(h));
                }
                self.timed("hip hold", |world| world.hold_settling_hips(h));
                self.timed("supports", |world| world.hold_supports_up(h));
                self.timed("bony ends", |world| world.solve_bony_ends(h));
                // The flesh on a whole foot's bones and their outline bear it
                // on the floor besides its hold (`feet.rs`), so they push it
                // where its hold does, before its ankle's muscles pull: only
                // after them, as they push a skull or a fist, they left the
                // AI's ankles 0.62 to 0.65 of what its aims asked of them,
                // where stiff feet's gave 0.92 to 1.05 (2026-12-23,
                // `print_ankles_given`).
                self.timed("bony flesh", |world| world.carry_bony_flesh(true));
                self.timed("foot hold", |world| world.solve_foot_holds(h));
                self.timed("bones on the ground", |world| {
                    world.solve_shaped_bones_on_the_ground(width, floor_y, h, true)
                });
                self.timed("joint muscles", |world| world.solve_joint_drives(h));
                self.timed("limbs clash", |world| {
                    world.solve_clashes(h);
                    world.hold_landed_fists(h, pass == 0);
                });
                self.striking = true;
                self.timed("tool contact", |world| world.solve_press_on_bones(h));
                self.striking = false;
                self.timed("joints", |world| world.solve_soft_joints(h));
                // The bones the holds, the joints and their muscles moved
                // this pass carry their flesh with them (`sides.rs`), before
                // anything that presses the flesh: none of them reads where
                // the flesh is, so it follows once for them all.
                self.timed("flesh follows", Self::move_flesh_with_sides);
                // The wall of the belly, with the tool that presses it.
                let wall = if self.press.is_some() {
                    "tool contact"
                } else {
                    "front wall"
                };
                self.timed(wall, |world| world.solve_front_walls(h));
                self.timed("tool contact", |world| world.solve_press(h));
                self.timed("bones", Self::solve_bones);
                self.timed("fragment-bone", Self::solve_bone_fragment_bone_contacts);
                self.timed("fragment-tissue", Self::solve_bone_fragment_tissue_contacts);
                self.timed("fragment pairs", Self::solve_bone_fragment_repulsion);
                self.timed("outline contact", Self::solve_outline_contacts);
                // Skin pressed onto a skull or a fist pushes the bone with
                // its flesh (`shaped_bones.rs`).
                self.timed("skin on bone", |world| world.solve_skin_on_bone(h));
                self.timed("skin holds bones", |world| world.solve_skin_holds(h));
                self.timed("skin holds pieces", Self::hold_closed_pieces_in_the_skin);
                // The floor and the world's sides hold a skull or a fist up
                // by its outline (`shaped_bones.rs`).
                self.timed("bones on the ground", |world| {
                    world.solve_shaped_bones_on_the_ground(width, floor_y, h, false)
                });
                self.timed("world bounds", |world| {
                    world.constrain_to_world(width, floor_y)
                });
                // The ribs move as part of the vertebrae they grow from,
                // whatever this pass moved them by (`rib_cage.rs`), and the
                // flesh inside a skull or a fist as part of it
                // (`shaped_bones.rs`).
                self.timed("rib cage", |world| world.carry_fixed_bones(h));
                self.timed("bony flesh", |world| world.carry_bony_flesh(false));
                // A side-view fighter's joints hold its bones again against
                // where the floor has just put them, as many times as
                // `Materials::joint_floor_passes` asks, the floor last.
                // A skeleton solved whole has the floor in it.
                let floor_passes = if self.one_skeleton.is_some() {
                    0
                } else {
                    self.materials.joint_floor_passes
                };
                for _ in 0..floor_passes {
                    self.timed("joints", |world| world.solve_soft_joints(h));
                    self.timed("flesh follows", Self::move_flesh_with_sides);
                    self.timed("bones on the ground", |world| {
                        world.solve_shaped_bones_on_the_ground(width, floor_y, h, false)
                    });
                    self.timed("world bounds", |world| {
                        world.constrain_to_world(width, floor_y)
                    });
                    self.timed("rib cage", |world| world.carry_fixed_bones(h));
                    self.timed("bony flesh", |world| world.carry_bony_flesh(false));
                }
            }
            // Whatever the floor and the skin pushed last, the skeletons end
            // the substep whole.
            self.timed("skeleton", |world| world.solve_skeletons(h));
            // But for a fist that touches the other fighter in it, which stops
            // there (`landed_fists.rs`).
            self.timed("strikes land", |world| {
                world.note_what_stopped_fists();
                world.stop_fists_at_the_skin(h);
            });
            self.timed("skeleton", |world| world.finish_skeletons(h));
            self.solving = false;
            self.timed("bones break", |world| {
                world.break_bones_due();
                world.judge_skeletons_joints();
            });
            // Nor does any flesh end it turned over (`squeeze.rs`).
            if self.materials.flesh_keeps_shape {
                self.timed("flesh unfolded", Self::keep_flesh_unfolded);
            }
            self.timed("rib cage", Self::keep_collarbones_in);
            debug_assert!(
                self.points
                    .iter()
                    .zip(&self.inverse_masses)
                    .all(|(point, &weighed)| point.inverse_mass().to_bits() == weighed.to_bits()),
                "a point's weight changed during a substep"
            );
            // Fighters' fists land over the motion this substep's solve gave
            // them, where they really are: a whole step's motion taken before
            // the solver carried a fist up to 12 cm past where its arm held
            // it, and a substep's, 3 cm, past a fist its arm was pulling back.
            let share = 1.0 / substeps as f64;
            self.timed("strikes land", |world| world.land_strikes(h, share));
            // Where everything stood through the step, for slow motion
            // (`World::blend_motion_along`); at its end the world itself is.
            if substep + 1 < substeps {
                self.add_to_path(self.solver_progress);
            }
            // The joints' muscles tire by what they pulled this substep, and
            // recover (`fatigue.rs`).
            self.timed("muscles tire", |world| {
                world.tire_muscles(h);
                world.tire_shoulders(h);
            });
            self.record_traced_clashes(substep, h);
            self.record_met();
        }
        self.join_substeps(substeps);
        self.end_skeletons_step();
        if finer > 1 {
            self.finer = 1;
            self.materials.substeps = usual;
            self.scale_soft_impulses(finer as f64);
        }
        self.clashes.clear();
        self.foot_pieces.clear();
        self.bone_pieces.clear();
        self.joint_sides.clear();
        self.spines.clear();
        self.in_spine.clear();
        self.vertebrae.clear();
        self.stopped_ends.clear();
        self.side_motion.clear();
        self.loose_flesh.clear();
        self.side_flesh.clear();
        self.side_bones.clear();
        self.solver_dt = dt;
        self.solver_progress = 1.0;
        self.mark_trace_time(1.0);
    }

    /// Puts each point and bone back where it began the step, moving at the
    /// velocity the step gave it: `previous` one substep behind.
    fn split_step_into_substeps(&mut self, substeps: usize) {
        let share = 1.0 / substeps as f64;
        for point in &mut self.points {
            if point.pinned {
                point.position = point.home;
                point.previous = point.home;
                continue;
            }
            let travel = subtract(point.position, point.previous);
            point.position = point.previous;
            point.previous = subtract(point.position, scale(travel, share));
        }
        for bone in &mut self.bones {
            if bone.pinned || (bone.sleeping && free_bone_fragment(*bone)) {
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                continue;
            }
            let (travel_a, travel_b) = (
                subtract(bone.a, bone.previous_a),
                subtract(bone.b, bone.previous_b),
            );
            bone.a = bone.previous_a;
            bone.b = bone.previous_b;
            bone.previous_a = subtract(bone.a, scale(travel_a, share));
            bone.previous_b = subtract(bone.b, scale(travel_b, share));
        }
    }

    /// Sets `previous` back to a whole step behind, at the velocity the last
    /// substep ended with.
    fn join_substeps(&mut self, substeps: usize) {
        let steps = substeps as f64;
        for point in &mut self.points {
            let travel = subtract(point.position, point.previous);
            point.previous = subtract(point.position, scale(travel, steps));
        }
        for bone in &mut self.bones {
            let (travel_a, travel_b) = (
                subtract(bone.a, bone.previous_a),
                subtract(bone.b, bone.previous_b),
            );
            bone.previous_a = subtract(bone.a, scale(travel_a, steps));
            bone.previous_b = subtract(bone.b, scale(travel_b, steps));
        }
    }

    /// How fast things fall here, in pixels per second squared:
    /// `Materials::gravity` at the body's scale.
    pub fn gravity_px(&self) -> f64 {
        self.materials.gravity * 1000.0 / self.mm_per_px()
    }

    /// Moves every point through one substep at its velocity, under gravity
    /// and a little drag, onto the floor at the most.
    fn integrate_points(&mut self, h: f64, substeps: usize, floor_y: f64) {
        let keep = 1.0 / (1.0 + h * self.materials.linear_drag);
        let fall = self.gravity_px() * h * h;
        let floor_keep = libm::pow(self.materials.floor_friction, 1.0 / substeps as f64);
        let mut push = self.floor_push.take();
        let mut flesh = self.flesh_on_floor.take();
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned {
                point.position = point.home;
                point.previous = point.home;
                continue;
            }
            let travel = scale(subtract(point.position, point.previous), keep);
            point.previous = point.position;
            point.position = add(point.position, travel);
            point.position.y += fall;
            if point.position.y > floor_y {
                let lifted = point.mass * (point.position.y - floor_y);
                if let Some(pushed) = push.as_mut().and_then(|push| push.get_mut(index)) {
                    *pushed += lifted;
                }
                if let Some(flesh) = flesh.as_mut() {
                    flesh.add(index, lifted);
                }
                point.position.y = floor_y;
                point.previous.x =
                    point.position.x + (point.previous.x - point.position.x) * floor_keep;
            }
        }
        self.floor_push = push;
        self.flesh_on_floor = flesh;
    }

    /// Moves every bone through one substep at its velocity, under gravity
    /// and a little drag, and spins loose pieces of bone.
    fn integrate_bones(&mut self, h: f64, substeps: usize) {
        let fall = self.gravity_px() * h * h;
        let bone_keep = libm::pow(self.materials.bone_damping, 1.0 / substeps as f64);
        let spin_keep = libm::pow(self.materials.bone_angular_damping, 1.0 / substeps as f64);
        for index in 0..self.bones.len() {
            let mut bone = self.bones[index];
            if bone.pinned {
                bone.a = bone.home_a;
                bone.b = bone.home_b;
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[index] = bone;
                continue;
            }
            let free_fragment = free_bone_fragment(bone);
            if bone.sleeping && free_fragment {
                bone.angular_velocity = 0.0;
                bone.previous_a = bone.a;
                bone.previous_b = bone.b;
                self.bones[index] = bone;
                continue;
            }
            let travel_a = scale(subtract(bone.a, bone.previous_a), bone_keep);
            let travel_b = scale(subtract(bone.b, bone.previous_b), bone_keep);
            bone.previous_a = bone.a;
            bone.previous_b = bone.b;
            bone.a = add(bone.a, travel_a);
            bone.b = add(bone.b, travel_b);
            bone.a.y += fall;
            bone.b.y += fall;
            bone.angular_velocity *= spin_keep;
            if !free_fragment && bone.angular_velocity.abs() < 0.01 {
                bone.angular_velocity = 0.0;
            }
            if free_fragment {
                self.debug.max_bone_angular_speed = self
                    .debug
                    .max_bone_angular_speed
                    .max(bone.angular_velocity.abs());
                let turn = bone.angular_velocity * h;
                rotate_bone_around_center(&mut bone, turn);
            }
            self.bones[index] = bone;
        }
        // A bone fixed on another goes where that one went (`rib_cage.rs`), a
        // foot's toes bent as they were (`feet.rs`).
        self.begin_toes(h);
        self.place_fixed_bones();
    }

    /// A cut's ghost carries its piece's shape across the cut but holds no
    /// flesh (`cuts.rs`), so nothing but its piece's springs moves it: a
    /// piece hinged on a single point of flesh could spin there freely. Each
    /// ghost keeps half of how fast it moves past the flesh its springs tie
    /// it to, each substep.
    fn carry_ghosts_with_their_flesh(&mut self) {
        let mut flesh_velocity: Vec<(Vec2, f64)> = Vec::new();
        for spring in &self.springs {
            if spring.broken {
                continue;
            }
            let (a, b) = (&self.points[spring.a], &self.points[spring.b]);
            for (ghost, flesh, index) in [(a, b, spring.a), (b, a, spring.b)] {
                if !ghost.is_ghost() || flesh.is_ghost() {
                    continue;
                }
                if flesh_velocity.is_empty() {
                    flesh_velocity = vec![(Vec2::default(), 0.0); self.points.len()];
                }
                let travel = subtract(flesh.position, flesh.previous);
                let entry = &mut flesh_velocity[index];
                entry.0 = add(entry.0, travel);
                entry.1 += 1.0;
            }
        }
        for (index, &(sum, count)) in flesh_velocity.iter().enumerate() {
            if count <= 0.0 {
                continue;
            }
            let point = &mut self.points[index];
            let travel = subtract(point.position, point.previous);
            let flesh = scale(sum, 1.0 / count);
            let kept = add(flesh, scale(subtract(travel, flesh), GHOST_SPEED_KEPT));
            point.position = add(point.previous, kept);
        }
    }

    /// Gives every soft constraint the impulse it ended the last substep with,
    /// as Box2D's warm start does, so a held load is carried from the start:
    /// each kind a phase of its own, so a trace names which carried what.
    fn warm_start_soft(&mut self, h: f64) {
        self.timed("warm start: fibers", |world| world.warm_start_fibers(h));
        self.timed("warm start: areas", |world| world.warm_start_areas(h));
        self.timed("warm start: fat", |world| world.warm_start_fat(h));
        self.timed("warm start: muscle ties", |world| {
            world.warm_start_muscle_ties(h)
        });
        self.timed("warm start: posture", |world| world.warm_start_posture(h));
        self.timed("warm start: hip hold", |world| {
            world.warm_start_settling_hips(h)
        });
        self.timed("warm start: foot hold", |world| {
            world.warm_start_foot_holds(h)
        });
        self.timed("warm start: bony ends", |world| {
            world.warm_start_bony_ends(h)
        });
        self.timed("warm start: joint muscles", |world| {
            world.warm_start_joint_drives(h)
        });
        self.timed("warm start: joints", |world| world.warm_start_joints(h));
        self.timed("warm start: sleeves", |world| world.warm_start_sleeves(h));
        self.timed("warm start: front wall", |world| {
            world.warm_start_front_walls(h)
        });
        self.striking = true;
        self.timed("tool contact", |world| world.warm_start_press(h));
        self.striking = false;
        self.timed("warm start: flesh follows", Self::move_flesh_with_sides);
    }

    fn warm_start_fibers(&mut self, h: f64) {
        for index in 0..self.springs.len() {
            let spring = self.springs[index];
            if spring.broken || spring.impulse == 0.0 {
                continue;
            }
            let (a, b) = (self.points[spring.a], self.points[spring.b]);
            let along = subtract(b.previous, a.previous);
            let length = hypot(along.x, along.y);
            if length < EPSILON {
                continue;
            }
            let push = scale(along, spring.impulse / length);
            let (wa, wb) = (self.inverse_masses[spring.a], self.inverse_masses[spring.b]);
            speed_up(&mut self.points[spring.a], scale(push, -wa), h);
            speed_up(&mut self.points[spring.b], scale(push, wb), h);
        }
    }

    fn warm_start_areas(&mut self, h: f64) {
        for index in 0..self.areas.len() {
            let area = self.areas[index];
            if area.impulse == 0.0 || !self.area_alive(&area) {
                continue;
            }
            let gradients = area_gradients(&self.points, &area);
            for (corner, gradient) in [area.a, area.b, area.c].into_iter().zip(gradients) {
                let w = self.inverse_masses[corner];
                speed_up(
                    &mut self.points[corner],
                    scale(gradient, w * area.impulse),
                    h,
                );
            }
        }
    }

    fn warm_start_fat(&mut self, h: f64) {
        for index in 0..self.attachments.len() {
            let attachment = self.attachments[index];
            if attachment.broken || attachment.impulse == 0.0 {
                continue;
            }
            let (skin, muscle) = (
                self.points[attachment.skin_point],
                self.points[attachment.muscle_point],
            );
            let along = subtract(muscle.previous, skin.previous);
            let length = hypot(along.x, along.y);
            if length < EPSILON {
                continue;
            }
            let push = scale(along, attachment.impulse / length);
            let (ws, wm) = (
                self.inverse_masses[attachment.skin_point],
                self.inverse_masses[attachment.muscle_point],
            );
            speed_up(&mut self.points[attachment.skin_point], scale(push, -ws), h);
            speed_up(
                &mut self.points[attachment.muscle_point],
                scale(push, wm),
                h,
            );
        }
    }

    fn warm_start_muscle_ties(&mut self, h: f64) {
        for index in 0..self.bone_attachments.len() {
            let attachment = self.bone_attachments[index];
            if attachment.broken
                || attachment.point >= self.points.len()
                || attachment.bone >= self.bones.len()
            {
                continue;
            }
            self.apply_bone_tie(index, attachment.impulse, h);
        }
        self.move_flesh_with_sides();
    }

    fn warm_start_joints(&mut self, h: f64) {
        let sides = std::mem::take(&mut self.joint_sides);
        for index in 0..self.bone_joints.len() {
            let joint = self.bone_joints[index];
            let Some(hold) = self.joint_hold(&joint) else {
                continue;
            };
            if joint.impulse != 0.0 {
                let link = JointLink::of(&joint, &self.bones);
                match sides.get(index).and_then(Option::as_ref) {
                    // A fighter's slipped joint pulls its second bone's
                    // anchor back toward where it held it (`solve_side_play`).
                    Some(pieces) if hold.play > 0.0 => {
                        let pin = JointPin::of(&joint, &self.bones, 1.0);
                        let way = normalized(pin.error, link.normal);
                        self.push_joint_sides(&pin, pieces, scale(way, joint.impulse), h);
                    }
                    Some(pieces) => {
                        let push = scale(link.normal, joint.impulse);
                        let (a, b) = (self.bones[joint.a], self.bones[joint.b]);
                        let inner_at = joint_seat(&joint, &a, a.previous_a, a.previous_b);
                        let outer_at = lerp(b.previous_a, b.previous_b, joint.t_b);
                        self.push_link_sides(pieces, (inner_at, outer_at), push, h);
                    }
                    None => self.apply_joint_link(&joint, &link, joint.impulse, h),
                }
            }
            if joint.hold_impulse != Vec2::default() {
                let pin = JointPin::of(&joint, &self.bones, hold.reach());
                match sides.get(index).and_then(Option::as_ref) {
                    Some(sides) => self.push_joint_sides(&pin, sides, joint.hold_impulse, h),
                    None => self.apply_joint_pin(&joint, &pin, joint.hold_impulse, h),
                }
            }
            if joint.angular_impulse != 0.0 {
                match sides.get(index).and_then(Option::as_ref) {
                    Some(sides) => self.turn_joint_sides(sides, joint.angular_impulse, h),
                    None => {
                        let turn = JointTurn::of(&joint, &self.bones);
                        self.apply_joint_turn(&joint, &turn, joint.angular_impulse, h);
                    }
                }
            }
        }
        self.joint_sides = sides;
    }

    /// Makes the impulse every soft constraint carries from substep to
    /// substep `share` as large, as the substeps get so much shorter or
    /// longer, so that each goes on pulling as hard.
    pub(super) fn scale_soft_impulses(&mut self, share: f64) {
        for spring in &mut self.springs {
            spring.impulse *= share;
        }
        for area in &mut self.areas {
            area.impulse *= share;
        }
        for attachment in &mut self.attachments {
            attachment.impulse *= share;
        }
        for attachment in &mut self.bone_attachments {
            attachment.impulse = scale(attachment.impulse, share);
        }
        for hold in &mut self.point_holds {
            hold.posture_impulse = scale(hold.posture_impulse, share);
        }
        for hold in &mut self.hip_holds {
            hold.impulse = scale(hold.impulse, share);
            hold.tilt_impulse *= share;
        }
        for hold in &mut self.foot_holds {
            hold.impulse = hold.impulse.map(|impulse| scale(impulse, share));
            hold.grip = hold.grip.map(|grip| grip * share);
            if let Some(toes) = &mut hold.toes {
                toes.impulse = scale(toes.impulse, share);
                toes.grip *= share;
            }
        }
        for end in &mut self.bony_ends {
            end.impulse = scale(end.impulse, share);
        }
        for joint in &mut self.bone_joints {
            joint.impulse *= share;
            joint.hold_impulse = scale(joint.hold_impulse, share);
            joint.angular_impulse *= share;
            joint.drive_impulse *= share;
        }
        for sleeve in &mut self.sleeves {
            sleeve.impulse *= share;
        }
        for wall in &mut self.front_walls {
            wall.scale_impulses(share);
        }
        if let Some(press) = &mut self.press {
            press.scale_impulses(share);
        }
    }

    /// Starts every soft constraint afresh, with no impulse carried over.
    fn forget_soft_impulses(&mut self) {
        for wall in &mut self.front_walls {
            wall.scale_impulses(0.0);
        }
        for spring in &mut self.springs {
            spring.impulse = 0.0;
        }
        for area in &mut self.areas {
            area.impulse = 0.0;
        }
        for attachment in &mut self.attachments {
            attachment.impulse = 0.0;
        }
        for attachment in &mut self.bone_attachments {
            attachment.impulse = Vec2::default();
        }
        for hold in &mut self.point_holds {
            hold.posture_impulse = Vec2::default();
        }
        for hold in &mut self.hip_holds {
            hold.impulse = Vec2::default();
            hold.tilt_impulse = 0.0;
        }
        for hold in &mut self.foot_holds {
            hold.impulse = [Vec2::default(); 2];
            hold.let_toes_go();
        }
        for end in &mut self.bony_ends {
            end.impulse = Vec2::default();
        }
        for joint in &mut self.bone_joints {
            joint.impulse = 0.0;
            joint.hold_impulse = Vec2::default();
            joint.angular_impulse = 0.0;
            joint.drive_impulse = 0.0;
        }
    }

    /// Starts every soft constraint on a point `marked` afresh, with no
    /// impulse carried over.
    pub(super) fn forget_soft_impulses_at(&mut self, marked: &[bool]) {
        let touches = |point: usize| marked.get(point).copied().unwrap_or(false);
        for spring in &mut self.springs {
            if touches(spring.a) || touches(spring.b) {
                spring.impulse = 0.0;
            }
        }
        for area in &mut self.areas {
            if touches(area.a) || touches(area.b) || touches(area.c) {
                area.impulse = 0.0;
            }
        }
        for attachment in &mut self.attachments {
            if touches(attachment.skin_point) || touches(attachment.muscle_point) {
                attachment.impulse = 0.0;
            }
        }
        for attachment in &mut self.bone_attachments {
            if touches(attachment.point) {
                attachment.impulse = Vec2::default();
            }
        }
        for (index, hold) in self.point_holds.iter_mut().enumerate() {
            if touches(index) {
                hold.posture_impulse = Vec2::default();
            }
        }
    }

    /// Where joint `joint` sits on its first bone (`BoneJoint::seat`), and
    /// where its second bone's anchor is.
    pub fn joint_anchors(&self, joint: usize) -> Option<(Vec2, Vec2)> {
        let joint = self.bone_joints.get(joint)?;
        let (a, b) = (self.bones.get(joint.a)?, self.bones.get(joint.b)?);
        Some((joint_seat(joint, a, a.a, a.b), lerp(b.a, b.b, joint.t_b)))
    }

    /// How far whole joint `joint` has let its second bone's anchor move
    /// from where it was built on the first bone, in pixels: what the settle
    /// learns to hold at nothing under the body's weight, and a blow can
    /// move. `None` for a joint loosened or torn, which holds only a gap.
    /// (Against where the joint holds the anchor, `BoneJoint::hold`, a joint
    /// at rest would read the give the settle learned out.)
    pub fn joint_slip(&self, joint: usize) -> Option<f64> {
        if self.joint_on_skeleton(joint) {
            return Some(self.skeleton_joint_slip(joint));
        }
        let joint = self.bone_joints.get(joint)?;
        let hold = self.joint_hold(joint)?;
        if hold.pulls_only {
            return None;
        }
        let (a, b) = (&self.bones[joint.a], &self.bones[joint.b]);
        if joint.seat != Vec2::default() {
            // A joint seated off its bone's line, which may slide: against
            // where it holds the anchor now.
            let length = a.rest_length.max(EPSILON);
            let tau = joint.t_a + (joint.seat.x + joint.hold.x * hold.reach()) / length;
            let sigma = (joint.seat.y + joint.hold.y * hold.reach()) / length;
            let held = add(
                lerp(a.a, a.b, tau),
                scale(perpendicular(subtract(a.b, a.a)), sigma),
            );
            return Some(distance(lerp(b.a, b.b, joint.t_b), held));
        }
        let built = |bone: &BoneSegment| BoneSegment {
            a: bone.home_a,
            b: bone.home_b,
            ..*bone
        };
        let meant = joint_hold_offset(
            &built(a),
            joint.t_a,
            bone_point(built(b), joint.t_b),
            joint.rest,
        );
        let length = a.rest_length.max(EPSILON);
        let tau = joint.t_a + meant.x * hold.reach() / length;
        let sigma = meant.y * hold.reach() / length;
        let held = add(
            lerp(a.a, a.b, tau),
            scale(perpendicular(subtract(a.b, a.a)), sigma),
        );
        Some(distance(lerp(b.a, b.b, joint.t_b), held))
    }

    /// A whole joint holds its bones together and within their range, as
    /// Box2D's joints do: stiff, but soft enough to stay steady, at most a
    /// quarter of the substep rate, and heavily damped. It holds its second
    /// bone's anchor where it was built on the first bone, as Box2D's
    /// revolute joint holds its two anchors together, so the second bone
    /// turns about it and cannot swing round the first's anchor. A joint
    /// slipped out of place holds only the gap between them, more loosely,
    /// and only against pulling further apart; one a break or an injury has
    /// loosened holds like a slack rope, only once its bones pull past its
    /// slack, and lets them bend further.
    fn solve_soft_joints(&mut self, h: f64) {
        let cap = 0.25 / h;
        let zeta = self.materials.bone_joint_damping_ratio;
        // A skeleton solved whole has all its joints solved at once.
        self.solve_skeletons(h);
        // A back of vertebrae is solved as one, its muscles with it.
        self.solve_spines(h);
        let sides = std::mem::take(&mut self.joint_sides);
        for index in 0..self.bone_joints.len() {
            if self.in_spine(index) || self.joint_on_skeleton(index) {
                continue;
            }
            let joint = self.bone_joints[index];
            let Some(hold) = self.joint_hold(&joint) else {
                continue;
            };
            if !hold.pulls_only {
                self.bone_joints[index].impulse = 0.0;
                // An arm's joints hold their bones with their flesh
                // (`sides.rs`).
                if let Some(sides) = sides.get(index).and_then(Option::as_ref) {
                    self.solve_side_pin(index, &hold, sides, cap, h);
                    self.solve_joint_limit(index, &hold, Some(sides), cap, h);
                    continue;
                }
                let pin = JointPin::of(&joint, &self.bones, hold.reach());
                if pin.inverse_mass > EPSILON {
                    let neck = self.neck_pin_setting(index);
                    let own_hertz = match neck {
                        Some((hertz, _)) if hertz > 0.0 => hertz,
                        _ => self.materials.bone_joint_hertz,
                    };
                    let own_zeta = match neck {
                        Some((_, ratio)) if ratio > 0.0 => ratio,
                        _ => zeta,
                    };
                    let hertz = (own_hertz * hold.loosened).min(cap);
                    let softness = Softness::new(2.0 * PI * hertz, own_zeta, h);
                    let mass = 1.0 / pin.inverse_mass;
                    let speed = pin.speed(&self.bones, h);
                    let given = joint.hold_impulse;
                    let impulse = Vec2 {
                        x: softness.impulse(mass, speed.x, pin.error.x, given.x),
                        y: softness.impulse(mass, speed.y, pin.error.y, given.y),
                    };
                    self.bone_joints[index].hold_impulse = add(given, impulse);
                    self.apply_joint_pin(&joint, &pin, impulse, h);
                } else {
                    self.bone_joints[index].hold_impulse = Vec2::default();
                }
                self.solve_joint_limit(index, &hold, None, cap, h);
                continue;
            }
            self.bone_joints[index].hold_impulse = Vec2::default();
            // A slipped joint of an arm still holds its bones with their
            // flesh (`sides.rs`).
            if let Some(sides) = sides.get(index).and_then(Option::as_ref) {
                if hold.play > 0.0 {
                    self.solve_side_play(index, sides, hold.play, hold.loosened, cap, h);
                } else {
                    self.solve_side_link(index, sides, hold.length, hold.loosened, cap, h);
                }
                self.solve_joint_limit(index, &hold, Some(sides), cap, h);
                continue;
            }
            let link = JointLink::of(&joint, &self.bones);
            let error = link.length - hold.length;
            if hold.loose {
                let stretch = link.length / hold.rest.max(1.0);
                self.debug.max_post_fracture_joint_stretch =
                    self.debug.max_post_fracture_joint_stretch.max(stretch);
            }
            let slack = hold.pulls_only && error < 0.0;
            if link.inverse_mass > EPSILON && !slack {
                let hertz = (self.materials.bone_joint_hertz * hold.loosened).min(cap);
                let softness = Softness::new(2.0 * PI * hertz, zeta, h);
                let speed = link.speed(&self.bones, h);
                let given = joint.impulse;
                let mut total =
                    given + softness.impulse(1.0 / link.inverse_mass, speed, error, given);
                // A slack hold only pulls its bones together.
                if hold.pulls_only {
                    total = total.min(0.0);
                }
                self.bone_joints[index].impulse = total;
                self.apply_joint_link(&joint, &link, total - given, h);
                if hold.loose {
                    self.debug.post_fracture_joint_corrections += 1;
                }
            } else {
                self.bone_joints[index].impulse = 0.0;
            }
            self.solve_joint_limit(index, &hold, None, cap, h);
        }
        self.joint_sides = sides;
    }

    /// A side-view fighter's head or neck joint's own hold, where it is set
    /// apart (`Materials::neck_pin_hertz` and `neck_pin_damping_ratio`, each
    /// 0 for every joint's): those two settings as they stand, or `None` for
    /// any other joint or when neither is set.
    pub(super) fn neck_pin_setting(&self, index: usize) -> Option<(f64, f64)> {
        let materials = &self.materials;
        if materials.neck_pin_hertz <= 0.0
            && materials.neck_pin_damping_ratio <= 0.0
            && materials.head_pin_hertz <= 0.0
            && materials.head_pin_damping_ratio <= 0.0
        {
            return None;
        }
        let joint = self.bone_joints.get(index)?;
        let rig = self
            .bones
            .get(joint.a)
            .and_then(|bone| self.bodies.get(bone.body as usize))
            .and_then(|body| body.fighter.as_ref())?;
        let neck = (materials.neck_pin_hertz, materials.neck_pin_damping_ratio);
        if index == rig.hinge(crate::profile::Hinge::Head) {
            // The head's joint: its own where set, else the neck's.
            let own = |head: f64, neck: f64| if head > 0.0 { head } else { neck };
            return Some((
                own(materials.head_pin_hertz, neck.0),
                own(materials.head_pin_damping_ratio, neck.1),
            ));
        }
        if index != rig.hinge(crate::profile::Hinge::Neck) {
            return None;
        }
        Some(neck)
    }

    /// Joint `index`'s hold on its bones' turn, `hold` as it holds them now:
    /// it pushes them back once they turn past its range, turning `sides`,
    /// its bones with their flesh, where it holds them so.
    fn solve_joint_limit(
        &mut self,
        index: usize,
        hold: &JointHold,
        sides: Option<&sides::JointSides>,
        cap: f64,
        h: f64,
    ) {
        let joint = self.bone_joints[index];
        let turn = JointTurn::of(&joint, &self.bones);
        let angle = wrap_angle(turn.angle - hold.rest_angle);
        if hold.loose {
            self.debug.max_post_fracture_joint_angle =
                self.debug.max_post_fracture_joint_angle.max(angle.abs());
        }
        let past = past_range(angle, (hold.min_angle, hold.max_angle));
        let given = joint.angular_impulse;
        // A turn's inverse mass is small in pixels, for long, heavy bones
        // such as the thigh and spine, but only nothing moves at zero.
        if past == 0.0 || turn.inverse_mass <= 0.0 {
            self.bone_joints[index].angular_impulse = 0.0;
            return;
        }
        let zeta = self.materials.bone_joint_damping_ratio;
        // A stop holds as firmly as a substep allows (`cap`): it is a spring as
        // stiff as its lighter piece is heavy, and at 30 Hz a fighter's own
        // weight bent its
        // ankles and toes 50 to 68 degrees past their ranges until they
        // slipped and tore. Moved by random aims at full strength
        // (`self_harm::print_self_harm`, 48 tries of 10 s each), its joints
        // slipped or tore 17 times alone and 19 in pairs where at 30 Hz they
        // did 113 and 207 times: a body the AI moves must not be able to hurt
        // itself (the user's direction, 2026-12-05).
        let softness = Softness::new(2.0 * PI * (cap * hold.loosened).min(cap), zeta, h);
        let speed = turn.speed(&self.bones, h);
        let mass = sides.map_or(1.0 / turn.inverse_mass, |sides| sides.turning_mass(false));
        let mut impulse = softness.impulse(mass, speed, past, given);
        // A limit only pushes back toward the range.
        let total = if past > 0.0 {
            (given + impulse).min(0.0)
        } else {
            (given + impulse).max(0.0)
        };
        impulse = total - given;
        self.bone_joints[index].angular_impulse = total;
        match sides {
            Some(sides) => self.turn_joint_sides(sides, impulse, h),
            None => self.apply_joint_turn(&joint, &turn, impulse, h),
        }
        if hold.loose {
            // A broken piece that turns against what holds it stops
            // spinning on its own.
            for bone in [joint.a, joint.b] {
                self.bones[bone].angular_velocity *= 1.0 - LOOSE_JOINT_SPIN_LOSS;
            }
        }
    }

    /// How far, in pixels, `joint` lets its second bone's anchor wander from
    /// where it held it whole: one slipped out of place, by how far it has
    /// slipped (`Materials::fighter_slip_play`).
    fn slip_play(&self, joint: &BoneJoint) -> f64 {
        if joint.subluxated {
            self.materials.fighter_slip_play.max(0.0) * joint.rest * joint.subluxation
        } else {
            0.0
        }
    }

    /// How joint `joint` holds its bones now, or `None` if it holds nothing:
    /// whole, or loose, as a break or an injury left it.
    pub(super) fn joint_hold(&self, joint: &BoneJoint) -> Option<JointHold> {
        if joint.muscle_only || joint.fixed {
            return None;
        }
        let (a, b) = (self.bones.get(joint.a)?, self.bones.get(joint.b)?);
        let m = &self.materials;
        if !joint.broken && !joint.post_fracture_limited {
            let slack = m.bone_joint_subluxation_angular * joint.subluxation * 0.55;
            let play = self.slip_play(joint);
            return Some(JointHold {
                rest: joint.rest,
                length: if play > 0.0 {
                    joint.rest
                } else {
                    joint.rest + m.bone_joint_subluxation_slack * joint.subluxation
                },
                rest_angle: joint.rest_angle,
                min_angle: joint.min_angle - slack,
                max_angle: joint.max_angle + slack,
                loosened: if joint.subluxated {
                    m.bone_joint_subluxation_stiffness_scale.sqrt()
                } else {
                    1.0
                },
                pulls_only: joint.subluxated,
                loose: false,
                play,
            });
        }
        if a.splinter || b.splinter {
            return None;
        }
        let remapped = joint.post_fracture_rest > 0.0;
        let rest = if remapped {
            joint.post_fracture_rest
        } else {
            joint.rest
        }
        .max(1.0);
        let (slack, angle_slack) = if joint.fracture_link {
            (m.fracture_link_slack, m.fracture_link_angle_slack)
        } else {
            (
                m.post_fracture_joint_slack,
                m.post_fracture_joint_angle_slack,
            )
        };
        Some(JointHold {
            rest,
            length: if joint.fracture_link {
                rest + slack
            } else {
                (rest + slack).max(rest * m.post_fracture_joint_max_stretch)
            },
            rest_angle: if remapped {
                joint.post_fracture_rest_angle
            } else {
                joint.rest_angle
            },
            min_angle: joint.min_angle - angle_slack,
            max_angle: joint.max_angle + angle_slack,
            loosened: 1.0,
            pulls_only: true,
            loose: true,
            play: 0.0,
        })
    }

    /// A joint whose bones the soft solver holds whole: between two bones,
    /// and not loosened by a break or torn apart.
    pub(super) fn joint_holds(&self, joint: &BoneJoint) -> bool {
        !joint.broken
            && !joint.fixed
            && !joint.post_fracture_limited
            && joint.a < self.bones.len()
            && joint.b < self.bones.len()
    }

    /// Gives joint `joint`'s bones `impulse` along `link`, pulling their
    /// anchors together.
    fn apply_joint_link(&mut self, joint: &BoneJoint, link: &JointLink, impulse: f64, h: f64) {
        let push = scale(link.normal, impulse);
        if link.sigma != 0.0 {
            // A joint seated off its first bone's line turns that bone too:
            // the bone's ends take the push back through the seat's place,
            // as a pin's first bone does (`apply_joint_pin`).
            let w = self.bones[joint.a].inverse_end_mass();
            let turned = perpendicular(push);
            let change_a = scale(
                add(scale(push, 1.0 - link.tau), scale(turned, link.sigma)),
                -w,
            );
            let change_b = scale(
                subtract(scale(push, link.tau), scale(turned, link.sigma)),
                -w,
            );
            speed_up_bone(&mut self.bones[joint.a], change_a, change_b, h);
            let w = self.bones[joint.b].inverse_end_mass();
            speed_up_bone(
                &mut self.bones[joint.b],
                scale(push, w * (1.0 - joint.t_b)),
                scale(push, w * joint.t_b),
                h,
            );
            return;
        }
        for (bone, t, sign) in [(joint.a, joint.t_a, -1.0), (joint.b, joint.t_b, 1.0)] {
            let w = self.bones[bone].inverse_end_mass() * sign;
            speed_up_bone(
                &mut self.bones[bone],
                scale(push, w * (1.0 - t)),
                scale(push, w * t),
                h,
            );
        }
    }

    /// Gives joint `joint`'s second bone `impulse` at its anchor, and its
    /// first bone the same back at the place `pin` holds that anchor.
    fn apply_joint_pin(&mut self, joint: &BoneJoint, pin: &JointPin, impulse: Vec2, h: f64) {
        let w = self.bones[joint.b].inverse_end_mass();
        speed_up_bone(
            &mut self.bones[joint.b],
            scale(impulse, w * (1.0 - pin.t_b)),
            scale(impulse, w * pin.t_b),
            h,
        );
        // The place is (1 - tau) a + tau b + sigma times b - a turned a
        // quarter turn, so the first bone's ends take the impulse back
        // through that, as a muscle tie's bone does.
        let w = self.bones[joint.a].inverse_end_mass();
        let turned = perpendicular(impulse);
        let change_a = scale(
            add(scale(impulse, 1.0 - pin.tau), scale(turned, pin.sigma)),
            -w,
        );
        let change_b = scale(
            subtract(scale(impulse, pin.tau), scale(turned, pin.sigma)),
            -w,
        );
        speed_up_bone(&mut self.bones[joint.a], change_a, change_b, h);
    }

    /// Turns joint `joint`'s bones by angular impulse `impulse`, the second
    /// bone one way and the first the other.
    pub(super) fn apply_joint_turn(
        &mut self,
        joint: &BoneJoint,
        turn: &JointTurn,
        impulse: f64,
        h: f64,
    ) {
        for (bone, gradient, sign) in [
            (joint.a, turn.gradient_a, -1.0),
            (joint.b, turn.gradient_b, 1.0),
        ] {
            let w = self.bones[bone].inverse_end_mass() * sign * impulse;
            speed_up_bone(
                &mut self.bones[bone],
                scale(gradient, -w),
                scale(gradient, w),
                h,
            );
        }
    }

    /// Each fiber pulls and pushes its ends by its stiffness at its stretch
    /// (`tissue.rs`), damped along its length.
    fn solve_soft_springs(&mut self, h: f64) {
        let now = (self.substeps_begun, self.places_moved);
        let reuse = &mut self.soft_reuse;
        let again = kept_work(
            self.materials.reuse_soft_work,
            &mut reuse.fibers,
            &mut reuse.fibers_for,
            self.springs.len(),
            now,
        );
        for index in 0..self.springs.len() {
            let spring = self.springs[index];
            if spring.broken {
                continue;
            }
            let line = if again {
                self.soft_reuse.fibers[index]
            } else {
                let line = self.fiber_line(index, &spring, h);
                if self.materials.reuse_soft_work {
                    self.soft_reuse.fibers[index] = line;
                }
                line
            };
            if !line.acts() {
                continue;
            }
            let (a, b) = (self.points[spring.a], self.points[spring.b]);
            let (wa, wb) = (self.inverse_masses[spring.a], self.inverse_masses[spring.b]);
            let normal = line.normal(place(&a), place(&b));
            let speed = dot(normal, subtract(velocity(&b, h), velocity(&a, h)));
            let impulse = line.terms.impulse(speed, spring.impulse);
            self.springs[index].impulse += impulse;
            let push = scale(normal, impulse);
            speed_up(&mut self.points[spring.a], scale(push, -wa), h);
            speed_up(&mut self.points[spring.b], scale(push, wb), h);
        }
    }

    /// What fiber `index`, `spring`, works out this substep from where its ends
    /// began it (`SoftLine`).
    fn fiber_line(&self, index: usize, spring: &Spring, h: f64) -> SoftLine {
        let (a, b) = (&self.points[spring.a], &self.points[spring.b]);
        let w = self.inverse_masses[spring.a] + self.inverse_masses[spring.b];
        if w <= EPSILON {
            return SoftLine::default();
        }
        let along = subtract(place(b), place(a));
        let length = hypot(along.x, along.y);
        if length < EPSILON {
            return SoftLine::default();
        }
        // The ends rest where their muscles have them (`firm_muscles.rs`).
        let (parted, parting) = self.muscles_part(spring.a, spring.b, along, length);
        let (mut stiffness, mut rest) = self.spring_stiffness_at(spring, length - parted);
        if let Some(firm) = self.firm_springs.get(index) {
            (stiffness, rest) = firm.with(stiffness, rest, spring.stiffness);
        }
        if stiffness <= 0.0 {
            return SoftLine::default();
        }
        let mass = 1.0 / w;
        let softness = Softness::of_spring(stiffness, mass, self.spring_damping(spring), h);
        let mut terms = softness.terms(mass, length - parted - rest);
        terms.bias -= parting;
        SoftLine {
            inverse_length: 1.0 / length,
            terms,
        }
    }

    /// The fat under the skin holds each skin point to the muscle beneath it,
    /// softly.
    fn solve_soft_attachments(&mut self, h: f64) {
        let now = (self.substeps_begun, self.places_moved);
        let reuse = &mut self.soft_reuse;
        let again = kept_work(
            self.materials.reuse_soft_work,
            &mut reuse.fat,
            &mut reuse.fat_for,
            self.attachments.len(),
            now,
        );
        for index in 0..self.attachments.len() {
            let attachment = self.attachments[index];
            if attachment.broken || attachment.stiffness <= 0.0 {
                continue;
            }
            let line = if again {
                self.soft_reuse.fat[index]
            } else {
                let line = self.fat_line(&attachment, h);
                if self.materials.reuse_soft_work {
                    self.soft_reuse.fat[index] = line;
                }
                line
            };
            if !line.acts() {
                continue;
            }
            let (skin, muscle) = (
                self.points[attachment.skin_point],
                self.points[attachment.muscle_point],
            );
            let (ws, wm) = (
                self.inverse_masses[attachment.skin_point],
                self.inverse_masses[attachment.muscle_point],
            );
            let normal = line.normal(place(&skin), place(&muscle));
            let speed = dot(normal, subtract(velocity(&muscle, h), velocity(&skin, h)));
            let impulse = line.terms.impulse(speed, attachment.impulse);
            self.attachments[index].impulse += impulse;
            let push = scale(normal, impulse);
            speed_up(&mut self.points[attachment.skin_point], scale(push, -ws), h);
            speed_up(
                &mut self.points[attachment.muscle_point],
                scale(push, wm),
                h,
            );
        }
    }

    /// What the fat tie `attachment` works out this substep from where its
    /// skin and muscle began it (`SoftLine`).
    fn fat_line(&self, attachment: &Attachment, h: f64) -> SoftLine {
        let (skin, muscle) = (
            &self.points[attachment.skin_point],
            &self.points[attachment.muscle_point],
        );
        let w = self.inverse_masses[attachment.skin_point]
            + self.inverse_masses[attachment.muscle_point];
        if w <= EPSILON {
            return SoftLine::default();
        }
        let along = subtract(place(muscle), place(skin));
        let length = hypot(along.x, along.y);
        if length < EPSILON {
            return SoftLine::default();
        }
        let mass = 1.0 / w;
        let shear = self.fat_shear(attachment, length);
        let stiffness = attachment.stiffness * self.fat_stiffening(shear);
        let softness = Softness::of_spring(stiffness, mass, self.materials.fat_damping_ratio, h);
        SoftLine {
            inverse_length: 1.0 / length,
            terms: softness.terms(mass, length - attachment.rest),
        }
    }

    /// Muscle is tied to the bone in it where it lay when the body was built,
    /// in the bone's own frame, so it turns with the bone; flesh and bone pull
    /// each other by their masses, and a blow to the flesh moves the bone in
    /// it. A piece of broken bone the flesh holds is held at the tie's own
    /// frequency whatever it weighs, and the flesh feels the pull back.
    fn solve_soft_bone_ties(&mut self, h: f64) {
        let zeta = self.materials.bone_tie_damping_ratio;
        for index in 0..self.bone_attachments.len() {
            let attachment = self.bone_attachments[index];
            if attachment.broken
                || attachment.point >= self.points.len()
                || attachment.bone >= self.bones.len()
            {
                continue;
            }
            let point = self.points[attachment.point];
            let (pulled, tie) = self.bone_tie(&attachment);
            let bone = self.bones[pulled];
            if tie.inverse_mass <= EPSILON {
                continue;
            }
            let hertz = match bone.part {
                BonePart::Foot => self.materials.foot_tie_hertz,
                _ => self.materials.bone_tie_hertz,
            };
            let omega = 2.0 * PI * hertz;
            let (a, b) = bone_place(&bone);
            // Where the flesh rests off its place as its muscle shakes, and how
            // much firmer the muscle's work holds it there (`firm_muscles.rs`).
            let of = &self.point_holds[attachment.point].of_muscle;
            let error = subtract(subtract(place(&point), tie.target(a, b)), of.moved.off());
            let bone_velocity = tie.anchor(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            );
            let speed = subtract(
                subtract(velocity(&point, h), bone_velocity),
                of.moved.speed(),
            );
            let firmer = of.tie_firmness();
            // A bone of the hips or a leg is pulled with its flesh, as heavy
            // as the piece its joints move it as (`World::side_piece`).
            let masses = match (attachment.holds_piece, self.side_piece(attachment.bone)) {
                (false, Some(piece)) => {
                    let lever = subtract(tie.anchor(a, b), piece.centre);
                    let flesh = tie.point_inverse_mass;
                    (
                        1.0 / (flesh + 1.0 / piece.mass + lever.y * lever.y / piece.inertia),
                        1.0 / (flesh + 1.0 / piece.mass + lever.x * lever.x / piece.inertia),
                    )
                }
                _ => (1.0 / tie.inverse_mass, 1.0 / tie.inverse_mass),
            };
            let soft = |mass: f64| {
                if attachment.holds_piece {
                    Softness::new(omega, zeta, h)
                } else {
                    // The tie is as stiff as the flesh it holds is heavy,
                    // whatever the bone weighs.
                    let stiffness = point.mass * KG_PER_MASS * omega * omega * firmer;
                    Softness::of_spring(stiffness, mass, zeta, h)
                }
            };
            let impulse = Vec2 {
                x: soft(masses.0).impulse(masses.0, speed.x, error.x, attachment.impulse.x),
                y: soft(masses.1).impulse(masses.1, speed.y, error.y, attachment.impulse.y),
            };
            self.bone_attachments[index].impulse = add(attachment.impulse, impulse);
            self.apply_bone_tie(index, impulse, h);
        }
        self.move_flesh_with_sides();
    }

    /// Gives the flesh and bone of tie `index` the impulse `impulse`, the
    /// flesh one way and the bone the other.
    fn apply_bone_tie(&mut self, index: usize, impulse: Vec2, h: f64) {
        let attachment = self.bone_attachments[index];
        let (pulled, tie) = self.bone_tie(&attachment);
        let bone = self.bones[pulled];
        speed_up(
            &mut self.points[attachment.point],
            scale(impulse, tie.point_inverse_mass),
            h,
        );
        if tie.end_inverse_mass <= 0.0 {
            return;
        }
        if let (false, Some(piece)) = (attachment.holds_piece, self.side_piece(attachment.bone)) {
            let (a, b) = bone_place(&bone);
            let lever = subtract(tie.anchor(a, b), piece.centre);
            self.push_piece(&piece, lever, scale(impulse, -1.0), h);
            return;
        }
        // The anchor is (1 - tau) a + tau b + sigma times b - a turned a
        // quarter turn, so the bone's ends take the impulse back through that.
        let turned = perpendicular(impulse);
        let change_a = scale(
            add(scale(impulse, 1.0 - tie.tau), scale(turned, tie.sigma)),
            -tie.end_inverse_mass,
        );
        let change_b = scale(
            subtract(scale(impulse, tie.tau), scale(turned, tie.sigma)),
            -tie.end_inverse_mass,
        );
        speed_up_bone(&mut self.bones[pulled], change_a, change_b, h);
    }

    /// Gives bone `index`, and none of the flesh on it, the impulse `push` at
    /// its middle and the angular impulse `turn` about it, over a substep `h`
    /// long.
    pub(super) fn push_bare_bone(&mut self, index: usize, push: Vec2, turn: f64, h: f64) {
        let bone = &mut self.bones[index];
        let (a, b) = bone_place(bone);
        let along = subtract(b, a);
        let about = scale(perpendicular(along), turn / dot(along, along).max(EPSILON));
        let (w, half) = (bone.inverse_end_mass(), scale(push, 0.5));
        let change_a = scale(subtract(half, about), w);
        let change_b = scale(add(half, about), w);
        speed_up_bone(bone, change_a, change_b, h);
    }

    /// The bone the tie `attachment` pulls, and how it reaches it: its own,
    /// or, of one fixed on another, that other one (`rib_cage.rs`).
    fn bone_tie(&self, attachment: &BoneAttachment) -> (usize, BoneTie) {
        let bone = &self.bones[attachment.bone];
        // A piece the flesh holds drags it as the flesh drags the piece. Held
        // one way, a broken forearm lifted itself: its pieces, pulled to the
        // flesh by nothing that pulled back, drew the arm up by the elbow, and
        // the arm the flesh, again and again.
        let tie = BoneTie::of(attachment, self.inverse_masses[attachment.point], bone);
        match self.fixed_bone(attachment.bone) {
            Some(fixed) => (fixed.on, tie.on_carrier(fixed, &self.bones[fixed.on])),
            None => (attachment.bone, tie),
        }
    }

    /// Each triangle of tissue resists growing or shrinking, as tissue that
    /// keeps its volume bulges rather than squashes.
    fn solve_soft_areas(&mut self, h: f64) {
        // Both counts only grow, so their sum changes whenever either does.
        let now = (
            self.substeps_begun,
            self.places_moved
                .wrapping_add(self.soft_reuse.springs_broken),
        );
        let reuse = &mut self.soft_reuse;
        let again = kept_work(
            self.materials.reuse_soft_work,
            &mut reuse.areas,
            &mut reuse.areas_for,
            self.areas.len(),
            now,
        );
        let turgor_by_body = if again {
            Vec::new()
        } else {
            self.turgor_by_body()
        };
        for index in 0..self.areas.len() {
            let area = self.areas[index];
            // Kept work holds only for triangles whole when it was worked
            // out, and none of their sides has broken since: a triangle that
            // had come apart kept nothing, and does not act.
            if area.stiffness <= 0.0 || (!again && !self.area_alive(&area)) {
                continue;
            }
            let gradients = area_gradients(&self.points, &area);
            let held = if again {
                self.soft_reuse.areas[index]
            } else {
                let held = self.area_hold(index, &area, &gradients, &turgor_by_body, h);
                if self.materials.reuse_soft_work {
                    self.soft_reuse.areas[index] = held;
                }
                held
            };
            if !held.acts {
                continue;
            }
            let corners = [area.a, area.b, area.c];
            let mut speed = 0.0;
            for (corner, gradient) in corners.into_iter().zip(gradients) {
                speed += dot(gradient, velocity(&self.points[corner], h));
            }
            let impulse = held.terms.impulse(speed, area.impulse);
            self.areas[index].impulse += impulse;
            for (corner, gradient) in corners.into_iter().zip(gradients) {
                let w = self.inverse_masses[corner];
                speed_up(&mut self.points[corner], scale(gradient, w * impulse), h);
            }
        }
    }

    /// What triangle `index`, `area`, works out this substep from where its
    /// corners began it, the gradient of its area at each corner `gradients`
    /// (`area_gradients`), its body's flesh as firm as `turgor_by_body` says
    /// (`SoftArea`).
    fn area_hold(
        &self,
        index: usize,
        area: &AreaConstraint,
        gradients: &[Vec2; 3],
        turgor_by_body: &[f64],
        h: f64,
    ) -> SoftArea {
        let turgor = turgor_by_body
            .get(self.points[area.a].body as usize)
            .copied()
            .unwrap_or(1.0);
        let corners = [area.a, area.b, area.c];
        let mut weight = 0.0;
        for (corner, &gradient) in corners.into_iter().zip(gradients) {
            weight += self.inverse_masses[corner] * dot(gradient, gradient);
        }
        if weight <= EPSILON {
            return SoftArea::default();
        }
        let (pa, pb, pc) = (
            place(&self.points[area.a]),
            place(&self.points[area.b]),
            place(&self.points[area.c]),
        );
        // As it would be without what its corners' muscles do to it
        // (`firm_muscles.rs`).
        let (grown, growing) = self.muscles_grow(corners, gradients);
        let now = signed_area(pa, pb, pc) - grown;
        let mass = 1.0 / weight;
        // Stiffness per unit area change, from the sheet's modulus over the
        // triangle's rest area (`tissue.rs`).
        let mut stiffness = area.stiffness * turgor / area.rest_area.abs().max(1.0);
        let mut rest = area.rest_area;
        if let Some(firm) = self.firm_areas.get(index) {
            (stiffness, rest) = firm.with(stiffness, rest, stiffness);
        }
        let keeps_shape = self.materials.flesh_keeps_shape;
        let (stiffness, error) = if keeps_shape {
            squeeze::squeezed(stiffness, now, rest)
        } else {
            (stiffness, now - rest)
        };
        let softness = Softness::of_spring(stiffness, mass, self.area_damping(area), h);
        let mut terms = softness.terms(mass, error);
        if keeps_shape && now / rest < squeeze::LAW_HOLDS_TO {
            let most = self.springs_back_at(gradients);
            terms.bias = terms.bias.clamp(-most, most);
        }
        terms.bias -= growing;
        SoftArea { terms, acts: true }
    }

    /// How far the flesh of `attachment` sits off its place on its bone, in
    /// pixels.
    pub fn bone_tie_slip(&self, attachment: &BoneAttachment) -> f64 {
        let point = &self.points[attachment.point];
        let bone = &self.bones[attachment.bone];
        let tie = BoneTie::of(attachment, point.inverse_mass(), bone);
        let mut place = tie.target(bone.a, bone.b);
        // A shoulder's flesh lies where the shoulder has it (`shoulders.rs`).
        if fighter::shoulder_sheet(point.sheet) {
            let moved = &self.point_holds[attachment.point].of_muscle.moved;
            place = add(place, moved.off());
        }
        distance(point.position, place)
    }

    /// A triangle's area constraint counts while two of its sides hold.
    pub(super) fn area_alive(&self, area: &AreaConstraint) -> bool {
        self.live_edge_count(area.edge_ab, area.edge_bc, area.edge_ca) >= 2
    }
}

/// A held piece of bone at least this long, in pixels, is held in its own
/// frame (`BoneTie`): about one and a half point spacings, longer than the
/// splinters and wedges a break chips off.
const HELD_IN_FRAME_LENGTH: f64 = 17.0;

/// How a muscle point's tie to its bone reaches the bone: the anchor lies at
/// `(1 - tau) a + tau b + sigma perp(b - a)`, so it turns and slides with the
/// bone, and the masses each end and the flesh weigh in. A piece of broken
/// bone is held instead at its own nearest point to the flesh, the flesh as
/// far off it as when the flesh took it, the way the old position-based ties
/// held it: anchored in its frame, a chip a few pixels long held by flesh
/// many times as far away would be swung round on those long levers.
struct BoneTie {
    tau: f64,
    sigma: f64,
    /// Where the flesh lies off the anchor, for a held piece.
    offset: Vec2,
    point_inverse_mass: f64,
    end_inverse_mass: f64,
    inverse_mass: f64,
}

impl BoneTie {
    /// The tie `attachment` from flesh of inverse mass `point_inverse_mass`
    /// to `bone`.
    fn of(attachment: &BoneAttachment, point_inverse_mass: f64, bone: &BoneSegment) -> Self {
        let length = bone.rest_length.max(EPSILON);
        // A chip is held at its nearest point, the flesh at its world offset;
        // a longer piece is held in its own frame, so it turns with the flesh
        // as a limb hanging from the break swings round.
        let (tau, sigma, offset) = if attachment.holds_piece && length < HELD_IN_FRAME_LENGTH {
            (attachment.t.clamp(0.0, 1.0), 0.0, attachment.offset)
        } else {
            (
                attachment.t + attachment.along / length,
                attachment.across / length,
                Vec2::default(),
            )
        };
        let end_inverse_mass = bone.inverse_end_mass();
        let inverse_mass = point_inverse_mass
            + end_inverse_mass * ((1.0 - tau) * (1.0 - tau) + tau * tau + 2.0 * sigma * sigma);
        Self {
            tau,
            sigma,
            offset,
            point_inverse_mass,
            end_inverse_mass,
            inverse_mass,
        }
    }

    /// This tie to a bone fixed on `on` as `fixed` says, as a tie to `on`
    /// itself at the same place.
    fn on_carrier(self, fixed: &rib_cage::FixedBone, on: &BoneSegment) -> Self {
        let (tau, sigma) = fixed.in_carrier(self.tau, self.sigma);
        let end_inverse_mass = on.inverse_end_mass();
        Self {
            tau,
            sigma,
            end_inverse_mass,
            inverse_mass: self.point_inverse_mass
                + end_inverse_mass * ((1.0 - tau) * (1.0 - tau) + tau * tau + 2.0 * sigma * sigma),
            ..self
        }
    }

    /// The anchor on a bone with ends `a` and `b`, or how fast it moves for
    /// ends moving at `a` and `b`.
    fn anchor(&self, a: Vec2, b: Vec2) -> Vec2 {
        add(
            lerp(a, b, self.tau),
            scale(perpendicular(subtract(b, a)), self.sigma),
        )
    }

    /// Where the tie holds the flesh on a bone with ends `a` and `b`.
    fn target(&self, a: Vec2, b: Vec2) -> Vec2 {
        add(self.anchor(a, b), self.offset)
    }
}

/// How much of its spin a broken piece turning against a loose joint's limit
/// loses each pass.
const LOOSE_JOINT_SPIN_LOSS: f64 = 0.08;

/// How a joint holds its bones this substep (`World::joint_hold`): how far
/// apart it keeps their anchors, from the length it rests at and the most it
/// lets them part, and the angle it lets them turn through.
pub(super) struct JointHold {
    rest: f64,
    length: f64,
    rest_angle: f64,
    min_angle: f64,
    max_angle: f64,
    /// How much of its stiffness it keeps, as a joint slipped out of place
    /// holds more loosely.
    pub(super) loosened: f64,
    /// It only pulls its bones together, never pushes them apart.
    pub(super) pulls_only: bool,
    /// A break or an injury has loosened it.
    loose: bool,
    /// How far, in pixels, a side-view fighter's joint slipped out of place
    /// lets its second bone's anchor wander from where it held it whole
    /// (`World::slip_play`); 0 for any other.
    pub(super) play: f64,
}

impl JointHold {
    /// How far it holds its bones apart against how far they rest apart: a
    /// joint slipping out of place holds them further.
    pub(super) fn reach(&self) -> f64 {
        self.length / self.rest.max(EPSILON)
    }

    /// How far a joint whose second bone is turned `angle` against its
    /// first (`JointTurn::angle`) stands past the range it is held within,
    /// signed as it turns; nothing within the range.
    pub(super) fn past(&self, angle: f64) -> f64 {
        past_range(
            wrap_angle(angle - self.rest_angle),
            (self.min_angle, self.max_angle),
        )
    }
}

/// How far `angle`, counted within a half turn either way, lies past the range
/// `(low, high)`, signed as it turns: past the range's end nearer it round the
/// circle, and nothing within the range. An elbow hangs straight about 134
/// degrees from the guard it is measured from (`body.rs`), so bent 46 degrees
/// past straight its angle comes round to the other side of the half turn.
/// Taken from there, it stood 170 degrees past the range's other end, and its
/// stop hurled the forearm on the wrong way round, right round the elbow, at
/// 38 degrees a step: its flesh, which could not follow, tore off the bone.
pub(super) fn past_range(angle: f64, (low, high): (f64, f64)) -> f64 {
    let past = angle - angle.clamp(low, high);
    let full = 2.0 * PI;
    if past > low + full - angle {
        angle - full - low
    } else if -past > angle + full - high {
        angle + full - high
    } else {
        past
    }
}

/// Where a whole joint holds its second bone's anchor (`BoneJoint::hold`)
/// when the substep began: how far the anchor is from there, and how hard
/// the two are to move together. The place is `(1 - tau) a + tau b + sigma
/// perp(b - a)` on the first bone, with ends `a` and `b`, so it turns and
/// slides with that bone as a muscle tie's anchor does (`BoneTie`).
pub(super) struct JointPin {
    pub(super) error: Vec2,
    a: usize,
    b: usize,
    tau: f64,
    sigma: f64,
    /// How fast the seat slides along its bone and across it, as shares of
    /// the bone's length a second (`BoneJoint::seat_speed`).
    slide: Vec2,
    t_b: f64,
    inverse_mass: f64,
}

impl JointPin {
    /// The hold reaching `reach` times as far from the first bone's anchor
    /// as it was built (`JointHold::reach`).
    pub(super) fn of(joint: &BoneJoint, bones: &[BoneSegment], reach: f64) -> Self {
        let (a, b) = (&bones[joint.a], &bones[joint.b]);
        let length = a.rest_length.max(EPSILON);
        // From the joint's seat on the first bone (`BoneJoint::seat`), if it
        // sits off the bone's line.
        let seated = joint.seat != Vec2::default();
        let (tau, sigma) = if seated {
            (
                joint.t_a + (joint.seat.x + joint.hold.x * reach) / length,
                (joint.seat.y + joint.hold.y * reach) / length,
            )
        } else {
            (
                joint.t_a + joint.hold.x * reach / length,
                joint.hold.y * reach / length,
            )
        };
        let (a0, a1) = bone_place(a);
        let (b0, b1) = bone_place(b);
        let held = add(
            lerp(a0, a1, tau),
            scale(perpendicular(subtract(a1, a0)), sigma),
        );
        let share = |t: f64| (1.0 - t) * (1.0 - t) + t * t;
        Self {
            error: subtract(lerp(b0, b1, joint.t_b), held),
            a: joint.a,
            b: joint.b,
            tau,
            sigma,
            slide: scale(joint.seat_speed, 1.0 / length),
            t_b: joint.t_b,
            inverse_mass: a.inverse_end_mass() * (share(tau) + 2.0 * sigma * sigma)
                + b.inverse_end_mass() * share(joint.t_b),
        }
    }

    /// Where the place the second bone is held lies on the first bone, and
    /// where the second bone's anchor is, when the substep began.
    pub(super) fn places(&self, bones: &[BoneSegment]) -> (Vec2, Vec2) {
        let (a0, a1) = bone_place(&bones[self.a]);
        let (b0, b1) = bone_place(&bones[self.b]);
        let held = add(
            lerp(a0, a1, self.tau),
            scale(perpendicular(subtract(a1, a0)), self.sigma),
        );
        (held, lerp(b0, b1, self.t_b))
    }

    /// How fast the second bone's anchor moves off the place it is held.
    pub(super) fn speed(&self, bones: &[BoneSegment], h: f64) -> Vec2 {
        let (a, b) = (&bones[self.a], &bones[self.b]);
        let (a0, a1) = (subtract(a.a, a.previous_a), subtract(a.b, a.previous_b));
        let held = add(
            lerp(a0, a1, self.tau),
            scale(perpendicular(subtract(a1, a0)), self.sigma),
        );
        let anchor = lerp(
            subtract(b.a, b.previous_a),
            subtract(b.b, b.previous_b),
            self.t_b,
        );
        let speed = scale(subtract(anchor, held), 1.0 / h);
        if self.slide == Vec2::default() {
            return speed;
        }
        // The seat itself slides over the first bone: the second bone's
        // anchor is held to it as it goes.
        let along = subtract(a.previous_b, a.previous_a);
        subtract(
            speed,
            add(
                scale(along, self.slide.x),
                scale(perpendicular(along), self.slide.y),
            ),
        )
    }
}

/// How a joint's anchors, `t_a` along its first bone and `t_b` along its
/// second, lie when the substep began: how far apart, along which line, and how hard
/// they are to move apart.
struct JointLink {
    length: f64,
    normal: Vec2,
    a: usize,
    b: usize,
    /// Where the joint sits on its first bone: `tau` along it and `sigma`
    /// of its length across it (`BoneJoint::seat`), `t_a` and nothing for a
    /// joint on the bone's line.
    tau: f64,
    sigma: f64,
    t_b: f64,
    inverse_mass: f64,
}

impl JointLink {
    fn of(joint: &BoneJoint, bones: &[BoneSegment]) -> Self {
        let (a, b) = (&bones[joint.a], &bones[joint.b]);
        let (a0, a1) = bone_place(a);
        let (b0, b1) = bone_place(b);
        let along = subtract(lerp(b0, b1, joint.t_b), joint_seat(joint, a, a0, a1));
        let length = hypot(along.x, along.y);
        let normal = if length > EPSILON {
            scale(along, 1.0 / length)
        } else {
            Vec2 { x: 1.0, y: 0.0 }
        };
        let reach = |t: f64| (1.0 - t) * (1.0 - t) + t * t;
        let (tau, sigma) = if joint.seat == Vec2::default() {
            (joint.t_a, 0.0)
        } else {
            let bone_length = a.rest_length.max(EPSILON);
            (
                joint.t_a + joint.seat.x / bone_length,
                joint.seat.y / bone_length,
            )
        };
        Self {
            length,
            normal,
            a: joint.a,
            b: joint.b,
            tau,
            sigma,
            t_b: joint.t_b,
            inverse_mass: a.inverse_end_mass() * (reach(tau) + 2.0 * sigma * sigma)
                + b.inverse_end_mass() * reach(joint.t_b),
        }
    }

    /// How fast the anchors move apart.
    fn speed(&self, bones: &[BoneSegment], h: f64) -> f64 {
        let anchor_velocity = |bone: &BoneSegment, t: f64| {
            scale(
                lerp(
                    subtract(bone.a, bone.previous_a),
                    subtract(bone.b, bone.previous_b),
                    t,
                ),
                1.0 / h,
            )
        };
        let mut seat = anchor_velocity(&bones[self.a], self.tau);
        if self.sigma != 0.0 {
            let a = &bones[self.a];
            let spread = subtract(subtract(a.b, a.previous_b), subtract(a.a, a.previous_a));
            seat = add(seat, scale(perpendicular(spread), self.sigma / h));
        }
        dot(
            self.normal,
            subtract(anchor_velocity(&bones[self.b], self.t_b), seat),
        )
    }
}

/// How a joint's second bone is turned against its first when the substep
/// began, and how each bone's ends move it.
pub(super) struct JointTurn {
    pub(super) angle: f64,
    a: usize,
    b: usize,
    gradient_a: Vec2,
    gradient_b: Vec2,
    pub(super) inverse_mass: f64,
}

impl JointTurn {
    pub(super) fn of(joint: &BoneJoint, bones: &[BoneSegment]) -> Self {
        let (a, b) = (&bones[joint.a], &bones[joint.b]);
        let (a0, a1) = bone_place(a);
        let (b0, b1) = bone_place(b);
        let (da, db) = (subtract(a1, a0), subtract(b1, b0));
        let (la, lb) = (dot(da, da).max(EPSILON), dot(db, db).max(EPSILON));
        // A bone's angle turns by its far end moving across it over its
        // length squared, and its near end the other way.
        let gradient_a = scale(perpendicular(da), 1.0 / la);
        let gradient_b = scale(perpendicular(db), 1.0 / lb);
        Self {
            angle: libm::atan2(db.y, db.x) - libm::atan2(da.y, da.x),
            a: joint.a,
            b: joint.b,
            gradient_a,
            gradient_b,
            inverse_mass: 2.0 * a.inverse_end_mass() * dot(gradient_a, gradient_a)
                + 2.0 * b.inverse_end_mass() * dot(gradient_b, gradient_b),
        }
    }

    /// How fast the second bone turns against the first.
    pub(super) fn speed(&self, bones: &[BoneSegment], h: f64) -> f64 {
        let spread = |bone: &BoneSegment| {
            scale(
                subtract(
                    subtract(bone.b, bone.previous_b),
                    subtract(bone.a, bone.previous_a),
                ),
                1.0 / h,
            )
        };
        dot(self.gradient_b, spread(&bones[self.b])) - dot(self.gradient_a, spread(&bones[self.a]))
    }
}

/// The gradient of a triangle's signed area with respect to each corner,
/// where the corners were when the substep began.
fn area_gradients(points: &[Point], area: &AreaConstraint) -> [Vec2; 3] {
    area_gradients_at(
        place(&points[area.a]),
        place(&points[area.b]),
        place(&points[area.c]),
    )
}

/// The gradient of the signed area of a triangle with corners at `a`, `b`, and
/// `c` with respect to each.
pub(super) fn area_gradients_at(a: Vec2, b: Vec2, c: Vec2) -> [Vec2; 3] {
    [
        Vec2 {
            x: (b.y - c.y) * 0.5,
            y: (c.x - b.x) * 0.5,
        },
        Vec2 {
            x: (c.y - a.y) * 0.5,
            y: (a.x - c.x) * 0.5,
        },
        Vec2 {
            x: (a.y - b.y) * 0.5,
            y: (b.x - a.x) * 0.5,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A piece of a fighter's broken forearm and the flesh that holds it pull
    /// each other alike. When only the piece felt the pull, the flesh, the
    /// piece and the joint between them lifted the arm by themselves, and it
    /// swung up in the air for as long as it was watched.
    #[test]
    fn a_piece_of_a_fighter_s_bone_and_its_flesh_pull_each_other_alike() {
        let mut world = create_lone_boxer(Materials::default());
        let piece = world.bodies[0]
            .fighter
            .as_ref()
            .expect("a fighter")
            .forearms[0];
        world.fracture_bone(piece, 0.5, Vec2 { x: -1.0, y: 0.0 }, 1.0e4);
        world.hold_piece_in_flesh(piece);
        world.refresh_inverse_masses();
        let held = world
            .bone_attachments
            .iter()
            .position(|tie| tie.bone == piece && tie.holds_piece && !tie.broken)
            .expect("flesh holds the piece");
        let point = world.bone_attachments[held].point;
        let (h, pull) = (1.0 / 240.0, Vec2 { x: 3.0, y: -2.0 });
        let (flesh, bone) = (world.points[point], world.bones[piece]);
        world.apply_bone_tie(held, pull, h);
        let moved = |from: Vec2, to: Vec2| scale(subtract(to, from), 1.0 / h);
        let on_flesh = scale(
            moved(flesh.position, world.points[point].position),
            1.0 / world.inverse_masses[point],
        );
        let after = world.bones[piece];
        let on_bone = scale(
            add(moved(bone.a, after.a), moved(bone.b, after.b)),
            1.0 / bone.inverse_end_mass(),
        );
        for (got, given) in [(on_flesh, pull), (on_bone, scale(pull, -1.0))] {
            assert!(distance(got, given) < 1.0e-6, "{got:?}, not {given:?}");
        }
    }

    /// A ball on a spring hanging from a pinned point, released stretched.
    fn spring_world(stiffness: f64, zeta: f64, substeps: usize) -> World {
        let mut materials = Materials {
            substeps,
            gravity: 0.0,
            linear_drag: 0.0,
            skin_posture_hertz: 0.0,
            muscle_posture_hertz: 0.0,
            skin_damping_ratio: zeta,
            ..Materials::default()
        };
        materials.skin_stiffening_stretch = 10.0;
        let mut world = World::new(materials);
        let top = world.add_point(Vec2 { x: 100.0, y: 100.0 }, TissueLayer::Skin, true);
        let ball = world.add_point(Vec2 { x: 100.0, y: 200.0 }, TissueLayer::Skin, false);
        world.add_spring(
            top,
            ball,
            TissueLayer::Skin,
            stiffness / STANDARD_SPRING_STIFFNESS,
            10.0,
            1.0e9,
            false,
        );
        world.points[ball].position.y = 210.0;
        world.points[ball].previous.y = 210.0;
        world
    }

    fn ball_height(world: &World) -> f64 {
        world.points[1].position.y
    }

    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// A joint's pin moves the place it holds and the anchor it holds
        /// there apart by exactly its impulse over its effective mass, the
        /// same every way, wherever the two bones lie and whatever the
        /// hold: the effective mass the solver divides by is the one the
        /// bones' ends really give.
        #[test]
        fn a_joint_pin_moves_its_anchor_as_its_mass_says(
            ax in -200.0..200.0f64, ay in -200.0..200.0f64, bx in -200.0..200.0f64, by in -200.0..200.0f64,
            cx in -200.0..200.0f64, cy in -200.0..200.0f64, dx in -200.0..200.0f64, dy in -200.0..200.0f64,
            t_a in 0.0..1.0f64, t_b in 0.0..1.0f64,
            along in -20.0..20.0f64, across in -20.0..20.0f64,
            push_x in -50.0..50.0f64, push_y in -50.0..50.0f64,
        ) {
            let (a0, a1) = (Vec2 { x: ax, y: ay }, Vec2 { x: bx, y: by });
            let (b0, b1) = (Vec2 { x: cx, y: cy }, Vec2 { x: dx, y: dy });
            prop_assume!(distance(a0, a1) > 5.0 && distance(b0, b1) > 5.0);
            let mut world = World::new(Materials::default());
            let first = world.add_bone_segment(a0, a1, 4.0, 1.0e9, false);
            let second = world.add_bone_segment(b0, b1, 4.0, 1.0e9, false);
            world.bones[first].mass = 3.0;
            world.bones[second].mass = 7.0;
            let joint = BoneJoint {
                a: first,
                b: second,
                t_a,
                t_b,
                rest: 8.0,
                hold: Vec2 { x: along, y: across },
                ..BoneJoint::default()
            };
            let h = 1.0 / 240.0;
            let pin = JointPin::of(&joint, &world.bones, 1.0);
            let error_now = |world: &World| JointPin::of(&joint, &world.bones, 1.0).error;
            // The pin is judged from where the substep began, so let the
            // bones begin where they are.
            let before = error_now(&world);
            let impulse = Vec2 { x: push_x, y: push_y };
            world.apply_joint_pin(&joint, &pin, impulse, h);
            for bone in [first, second] {
                world.bones[bone].previous_a = world.bones[bone].a;
                world.bones[bone].previous_b = world.bones[bone].b;
            }
            let after = error_now(&world);
            let moved = subtract(after, before);
            let expected = scale(impulse, pin.inverse_mass * h);
            prop_assert!(
                distance(moved, expected) < 1e-6 * (1.0 + hypot(expected.x, expected.y)),
                "moved {moved:?}, expected {expected:?}"
            );
        }
    }

    /// An elbow bent past straight is brought back the way it came. Bent 50
    /// degrees past, it stands more than half a turn from the guard it is
    /// measured from: read from the other side of the half turn, its stop
    /// hurled the forearm on right round the elbow instead.
    #[test]
    fn an_elbow_bent_past_straight_comes_back_the_way_it_came() {
        let mut world = World::new(Materials {
            gravity: 0.0,
            ..Materials::default()
        });
        let elbow = Vec2 { x: 400.0, y: 400.0 };
        let forearm_at = |degrees: f64| {
            let turn = degrees.to_radians();
            let (x, y) = (libm::cos(turn), libm::sin(turn));
            let from = add(elbow, scale(Vec2 { x, y }, 8.0));
            (from, add(elbow, scale(Vec2 { x, y }, 88.0)))
        };
        // The upper arm straight down; the forearm in the guard, 134 degrees
        // short of straight on from it (`body.rs`).
        let upper = world.add_bone_segment(Vec2 { x: 400.0, y: 300.0 }, elbow, 4.0, 1.0e9, true);
        let (from, to) = forearm_at(90.0 - 134.0);
        let forearm = world.add_bone_segment(from, to, 4.0, 1.0e9, false);
        world.bones[forearm].mass = 15.0;
        let joint = world
            .add_bone_joint(upper, 1.0, forearm, 0.0, -0.19, 2.40)
            .unwrap();
        let (from, to) = forearm_at(90.0 + 50.0);
        let bone = &mut world.bones[forearm];
        (bone.a, bone.b) = (from, to);
        (bone.previous_a, bone.previous_b) = (from, to);
        let turn = |world: &World| world.joint_turn(joint).unwrap();
        let (mut last, mut turned) = (turn(&world), 0.0);
        for _ in 0..60 {
            run(&mut world);
            turned += wrap_angle(turn(&world) - last);
            last = turn(&world);
        }
        let turned = f64::to_degrees(turned);
        // Back to straight at least, and on into its range as far as it swings.
        assert!(
            (-180.0..-30.0).contains(&turned),
            "bent 50 degrees past straight, the elbow turned {turned:.0} degrees on"
        );
    }

    /// One whole step, with no tool in play.
    fn run(world: &mut World) {
        let dt = world.materials.fixed_dt;
        world.step(dt, &InputState::default(), 1000.0);
    }

    /// Every point's place now and as its step began, every bone's ends,
    /// and every spring's carried impulse, to the last bit.
    fn motion_bits(world: &World) -> Vec<u64> {
        let mut bits = Vec::new();
        for point in &world.points {
            for value in [
                point.position.x,
                point.position.y,
                point.previous.x,
                point.previous.y,
            ] {
                bits.push(value.to_bits());
            }
        }
        for bone in &world.bones {
            for value in [bone.a.x, bone.a.y, bone.b.x, bone.b.y] {
                bits.push(value.to_bits());
            }
        }
        bits.extend(world.springs.iter().map(|spring| spring.impulse.to_bits()));
        bits
    }

    /// Keeping each fiber's, fat tie's, and triangle's work from a substep's
    /// first pass for its other passes (`Materials::reuse_soft_work`) moves
    /// everything as working it out again each pass does, to the last bit,
    /// step for step: through a random fight of two side-view fighters, and
    /// through blows of each tool that break bones, cut, and tear, one of
    /// them leaving loose pieces of bone that push flesh mid-pass, after
    /// which the kept work is worked out again (`World::places_moved`).
    #[test]
    fn keeping_the_soft_constraints_work_changes_nothing() {
        let fighters = create_side_fighters(Materials::default());
        let mut worked = fighters.clone();
        let mut kept = fighters;
        kept.materials.reuse_soft_work = true;
        let mut moves = RandomMoves::new(3);
        let dt = worked.materials.fixed_dt;
        for step in 1..=900 {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                if let Some(made) = made {
                    input.moves[body] = Some((body, made));
                }
            }
            worked.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            kept.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            assert!(
                motion_bits(&worked) == motion_bits(&kept),
                "random side-view fight 3 parted on step {step}"
            );
        }
        let mut places_moved = 0;
        for name in [
            "boxer_hammer_through_the_guard",
            "boxer_bat_hard_on_the_guard",
            "boxer_bat_hard_on_the_shin",
            "boxer_knife_slashes_the_guard",
            "boxer_fist_on_the_head",
        ] {
            let scenario = crate::scenarios::scenario(name).unwrap();
            let play = |reuse: bool| {
                let mut materials = scenario.materials();
                materials.reuse_soft_work = reuse;
                let world = create_lone_boxer(materials);
                let mut steps = Vec::new();
                let (world, _) = crate::scenarios::run_on(world, &scenario, |_, _, world| {
                    steps.push(motion_bits(world));
                });
                (steps, world.places_moved)
            };
            let (worked, _) = play(false);
            let (kept, moved) = play(true);
            places_moved += moved;
            let parted = worked.iter().zip(&kept).position(|(a, b)| a != b);
            assert!(
                parted.is_none() && worked.len() == kept.len(),
                "{name} parted on step {parted:?}"
            );
        }
        assert!(
            places_moved > 0,
            "no loose piece of bone moved flesh's places mid-pass, so the work worked out again after it went untried"
        );
    }

    #[test]
    fn a_soft_spring_rings_at_its_own_frequency_with_any_number_of_substeps() {
        // 10 N/m on 0.1 kg rings at sqrt(100) = 10 rad/s, 1.59 Hz: the ball
        // comes back up past its rest after about a third of a second.
        for substeps in [2, 4, 8] {
            let mut world = spring_world(10.0, 0.0, substeps);
            let mut crossed_at = None;
            for frame in 0..60 {
                run(&mut world);
                if ball_height(&world) < 200.0 {
                    crossed_at = Some(frame + 1);
                    break;
                }
            }
            // A quarter of the period is 0.157 s, between steps 9 and 10.
            let crossed = crossed_at.expect("the spring should pull the ball back");
            assert!(
                (9..=11).contains(&crossed),
                "with {substeps} substeps the ball came back after {crossed} steps"
            );
        }
    }

    #[test]
    fn damping_ratio_settles_a_spring() {
        let mut ringing = spring_world(10.0, 0.0, 4);
        let mut damped = spring_world(10.0, 1.0, 4);
        for _ in 0..40 {
            run(&mut ringing);
            run(&mut damped);
        }
        let ring = (ball_height(&ringing) - 200.0).abs();
        let rest = (ball_height(&damped) - 200.0).abs();
        assert!(
            rest < 0.6,
            "a critically damped spring should settle, {rest}"
        );
        assert!(ring > rest * 2.0, "{ring} against {rest}");
    }

    #[test]
    fn a_blow_to_the_flesh_moves_the_bone_in_it() {
        let mut materials = Materials {
            gravity: 0.0,
            muscle_posture_hertz: 0.0,
            ..Materials::default()
        };
        materials.linear_drag = 0.0;
        let mut world = World::new(materials);
        let bone = world.add_bone_segment(
            Vec2 { x: 100.0, y: 100.0 },
            Vec2 { x: 100.0, y: 200.0 },
            5.0,
            1.0e9,
            false,
        );
        world.bones[bone].mass = 1.0;
        for y in [120.0, 150.0, 180.0] {
            let point = world.add_point(Vec2 { x: 115.0, y }, TissueLayer::Muscle, false);
            world.points[point].mass = 3.0;
            world.add_bone_attachment(point, bone, (y - 100.0) / 100.0);
            // Shoved sideways as a tool would.
            world.points[point].previous.x -= 4.0;
        }
        for _ in 0..12 {
            run(&mut world);
        }
        let middle = midpoint(world.bones[bone].a, world.bones[bone].b);
        let flesh = world.points.iter().map(|p| p.position.x).sum::<f64>() / 3.0;
        assert!(
            middle.x > 115.0,
            "the flesh should carry the bone, which moved to {:.1}",
            middle.x
        );
        assert!(
            (flesh - middle.x - 15.0).abs() < 3.0,
            "the flesh should stay where it sits on the bone: {flesh:.1} against {:.1}",
            middle.x
        );
    }
}
