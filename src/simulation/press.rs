//! A blunt tool meets him as one solid body meets another: the push between
//! them grows from substep to substep until his flesh and his bones keep out
//! of the tool, and he gets exactly what the tool loses.
//!
//! Before (until 2026-12-25) a tool put the flesh it touched half way out of
//! itself afresh in each pass, with no push carried from the pass before, was
//! given back a seventh of what the flesh took, and set the bones aside by how
//! deep it lay in them. Weighed in the air (`struck.rs`), he got 0.35 of what a
//! sledgehammer lost to him, and 0.63 of what a bat did.
//!
//! A contact is solved as Box2D v3 solves one (Erin Catto, MIT,
//! `contact_solver.c`): its impulse gathers over the passes, only ever pushes,
//! warm starts the next substep, and keeps what is about to meet from meeting
//! deeper within the substep. Where a tool presses the wall of the belly, the
//! wall is solved with it (`World::solve_front_walls`).
//!
//! The flesh over a bone gives under a tool as a spring as stiff as the one
//! that says how hard a blow lands on the bone (`cover::stiffness_over`), until
//! it is pressed as flat as it gets; then the tool meets the bone. The bone
//! takes the push with all the flesh held to it, as one piece (`sides.rs`).
//!
//! The tool weighs what a real one does (`tools::tool_mass_kg`), and the arm
//! behind it pushes no harder than an arm can ([`Arm`]).
//!
//! A step a tool strikes in fast takes more substeps ([`World::finer_substeps`]):
//! at 10 m/s it crosses 4 cm of flesh in one of the usual four, more than there
//! is between two points of it, and tore the flesh apart that it should press.

use super::bending::pressed_stretch;
use super::cover::stiffness_over;
use super::shaped_bones::{inside, on_bone, FLESH_GIVES};
use super::sides::BonePiece;
use super::soft::Softness;
use super::stance::bone_frame;
use super::*;

/// How far a tool may go in a substep while it presses him, in millimetres, a
/// fifth of the distance between two points of flesh; and the most times over a
/// step's usual substeps are split for it.
const FINE_TRAVEL_MM: f64 = 7.0;
pub(super) const FINEST: usize = 4;

/// The fastest he is pushed out of a tool he lies inside of, in metres a
/// second: Box2D's `contactSpeed`, as the skin's own contact
/// (`OUTLINE_PUSH_SPEED`). And the share of such an overlap pushed out in each
/// substep.
pub(super) const PUSH_SPEED: f64 = 3.0;
const PUSH_SHARE: f64 = 0.25;

/// How much of a blow's bounce the flesh over a bone swallows, as the share of
/// the damping with which it would not bounce at all: struck, bone and tool
/// part again at about a third of the speed they met at.
const FLESH_DAMPING: f64 = 0.3;

/// How thick the skin and the fat over the wall are where a tool presses them
/// flat, in millimetres: about half of the 12 they are.
const PRESSED_FAT_MM: f64 = 6.0;

/// A tool in the solver, for the step it presses him in.
#[derive(Clone, Debug, Default)]
pub(super) struct Press {
    pub(super) touches: Vec<Touch>,
    /// The bones on its way in this step, and those it can reach in this
    /// substep.
    bones_ahead: Vec<usize>,
    bones: Vec<BoneTouch>,
    /// Where the middle of its striking part was as the substep began.
    at: Vec2,
    pub(super) velocity: Vec2,
    /// The mass that carries its momentum into him, and the arm behind it.
    pub(super) inertia: f64,
    arm: Option<Arm>,
    /// Its axis's ends from there, as the step begins and as it ends.
    axis: [[Vec2; 2]; 2],
    radius: f64,
    sideways: Vec2,
    /// How stiff the tool itself is (`tools::tool_stiffness`).
    stiffness: f64,
    /// How long its substeps are, once one has begun.
    substep: Option<f64>,
    /// Where it was and how fast as each substep began, for the read-outs.
    #[cfg(test)]
    pub(super) trace: Vec<(Vec2, Vec2)>,
    /// What the arm gave it in this step, for the read-outs.
    #[cfg(test)]
    pub(super) drawn: Vec2,
}

/// A point of his flesh that the tool touches, or may in this step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Touch {
    point: usize,
    /// Which point of the front wall it is, if it is one (`FrontWall::node`).
    pub(super) node: Option<usize>,
    /// The way out of the tool, and how far out of it the point lay, as the
    /// substep began: less than nothing inside it.
    pub(super) normal: Vec2,
    gap: f64,
    /// Whether the tool can reach it within the substep.
    pub(super) near: bool,
    /// The impulse it has been pushed by, which warm starts the next substep.
    pub(super) impulse: f64,
}

impl Touch {
    /// How much faster than the tool the point is to go along the way out of
    /// it, turned about ([`bias_of`]).
    pub(super) fn bias(&self, max_push: f64, h: f64) -> f64 {
        bias_of(self.gap, max_push, h)
    }
}

/// How much faster than the tool what lies `gap` out of it is to go along the
/// way out of it, turned about: held to just reach it within substep `h` while
/// still outside, and led out no faster than `max_push` from inside.
fn bias_of(gap: f64, max_push: f64, h: f64) -> f64 {
    if gap > 0.0 {
        gap / h
    } else {
        (PUSH_SHARE * gap / h).max(-max_push)
    }
}

/// A bone of his that the tool touches, or may in this substep.
#[derive(Clone, Debug)]
pub(super) struct BoneTouch {
    bone: usize,
    /// What the push moves: the bone, or the one it is fixed on, with the flesh
    /// held to it (`sides.rs`); where on that bone it is pushed, and how far
    /// that lies from the middle of what is moved.
    piece: BonePiece,
    place: (f64, f64),
    lever: Vec2,
    /// The way out of the tool, and how far out of it the bone lay as the
    /// substep began, with the flesh over it pressed as flat as it gets.
    normal: Vec2,
    gap: f64,
    /// How far the flesh over the bone gives before that, and how stiffly, in
    /// newtons a metre.
    room: f64,
    stiffness: f64,
    /// How far of that it was pressed already as the tool came upon the bone from
    /// where it does not count ([`in_the_hip`]), which pushes nothing: with all of it
    /// pushing at once, a weight sliding down into the crease of a hip was flung out.
    passed: f64,
    /// How readily the two part, pushed there: one over the mass between them.
    gives: f64,
    /// The impulse the flesh has pushed them apart with, and that of the two
    /// meeting with it pressed flat.
    spring: f64,
    impulse: f64,
}

/// How a bone lies out of a tool ([`World::bone_out_of`]).
#[derive(Clone, Copy, Debug)]
struct Out {
    /// The way out of the tool to the bone, and where on the bone they meet.
    normal: Vec2,
    at: Vec2,
    /// How far out of the tool the bone lies with the flesh over it pressed as
    /// flat as it gets, and how far that is, both in pixels.
    gap: f64,
    room: f64,
    /// What lies over the bone there on a real person, in millimetres.
    real: f64,
}

/// Whether the place `along` bone `bone`, as a share of its length, lies over
/// the top end of a thigh bone: the leg's round top and the bone's head in it
/// are the inside of the hip, and what a tool meets there is the trunk. A bar
/// pushed into his belly met them as well, and the belly pushed back twice as
/// hard as a real one.
fn in_the_hip(bone: &BoneSegment, along: f64) -> bool {
    bone.part == BonePart::Thigh && !bone.broken_start && along <= 0.0
}

/// How hard an arm pushes a tool against him at most, in newtons, and how it
/// follows the hand: its pull for each metre the hand leads, and for each metre
/// a second it goes faster. Men push with 110 to 200 N standing on a floor of
/// ordinary grip, both hands on a handle at the height of the hips to the chest
/// (`docs/INJURY_REFERENCE.md`, The arm behind a tool).
const ARM_PUSH: f64 = 200.0;
const ARM_STIFFNESS: f64 = 640.0;
const ARM_DAMPING: f64 = 80.0;

/// The arm behind a tool that touches him: it draws the tool after the hand as
/// a spring and a damper do, no harder than an arm can push, as Box2D's mouse
/// joint draws a body after the pointer (Erin Catto, MIT, `mouse_joint.c`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Arm {
    /// Where the hand is as the step ends, and how fast it goes.
    hand: Vec2,
    velocity: Vec2,
    /// The farthest the hand leads: farther, it pulls no harder.
    reach: f64,
    /// How stiffly it draws, how much it damps, and the most it pushes with,
    /// in the engine's units.
    stiffness: f64,
    damping: f64,
    strength: f64,
}

impl Arm {
    /// How fast a tool as heavy as `inertia`, at `at` and going at `velocity`,
    /// goes once the arm has drawn it for `h` seconds, `left` seconds before
    /// the step ends.
    pub(super) fn draw(&self, at: Vec2, velocity: Vec2, inertia: f64, h: f64, left: f64) -> Vec2 {
        let hand = subtract(self.hand, scale(self.velocity, left));
        let ahead = subtract(hand, add(at, scale(velocity, h)));
        let lead = clamp_magnitude(ahead, self.reach);
        let slip = subtract(self.velocity, velocity);
        let push = add(scale(lead, self.stiffness), scale(slip, self.damping));
        let gives = 1.0 + h * (self.damping + h * self.stiffness) / inertia;
        let push = clamp_magnitude(scale(push, 1.0 / gives), self.strength);
        add(velocity, scale(push, h / inertia))
    }
}

/// A tool's striking part over a step: its shape as the step begins and as it
/// would end, and where its middle would go from and to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sweep {
    pub(super) shapes: [ToolContactShape; 2],
    pub(super) way: [Vec2; 2],
    /// How stiff the tool itself is (`tools::tool_stiffness`).
    pub(super) stiffness: f64,
}

impl Press {
    /// The tool gives the flesh `push`, and loses it.
    pub(super) fn lose(&mut self, push: Vec2) {
        self.velocity = subtract(self.velocity, scale(push, 1.0 / self.inertia));
    }

    /// Its striking part where its middle is at `at`, `progress` of the way
    /// through the step.
    fn shape(&self, at: Vec2, progress: f64) -> ToolContactShape {
        let end = |which: usize| add(at, lerp(self.axis[0][which], self.axis[1][which], progress));
        ToolContactShape {
            axis_start: end(0),
            axis_end: end(1),
            blade_normal: self.sideways,
            radius: self.radius,
            ..ToolContactShape::default()
        }
    }

    /// Makes the push at each touch `share` as large, as the substeps get so
    /// much shorter or longer (`World::scale_soft_impulses`).
    pub(super) fn scale_impulses(&mut self, share: f64) {
        for touch in &mut self.touches {
            touch.impulse *= share;
        }
        for touch in &mut self.bones {
            touch.spring *= share;
            touch.impulse *= share;
        }
    }
}

impl World {
    /// The arm whose hand is at `hand` as the step ends and goes at `velocity`,
    /// leading the tool by `reach` pixels at most.
    pub(super) fn arm_behind(&self, hand: Vec2, velocity: Vec2, reach: f64) -> Arm {
        let (newtons, metre) = (self.newtons(), 1000.0 / self.mm_per_px());
        Arm {
            hand,
            velocity,
            reach,
            stiffness: ARM_STIFFNESS * newtons / metre,
            damping: ARM_DAMPING * newtons / metre,
            strength: ARM_PUSH * newtons,
        }
    }

    /// Where his flesh lies, before a tool sweeps through it.
    pub(super) fn places(&self) -> Vec<Vec2> {
        self.points.iter().map(|point| point.position).collect()
    }

    /// Puts his flesh back to `places`: the sweep tells what a blow does to what
    /// it passes, and the solver how he moves and how much of the blow he takes.
    pub(super) fn put_back(&mut self, places: &[Vec2]) {
        for (point, &place) in self.points.iter_mut().zip(places) {
            point.position = place;
        }
    }

    /// A tool as heavy as `inertia`, going at `velocity` with `arm` behind it,
    /// meets whatever of him lies on its way, `sweep`, through this step's
    /// substeps, with the pushes of `before`, the last step's, to start with.
    /// `None` if nothing does.
    pub(super) fn meet_tool(
        &self,
        sweep: Sweep,
        velocity: Vec2,
        inertia: f64,
        arm: Option<Arm>,
        before: Option<Press>,
    ) -> Option<Press> {
        let [start, end] = sweep.shapes;
        let [from, to] = sweep.way;
        let travel = subtract(to, from);
        let stops = (hypot(travel.x, travel.y) / start.radius.max(1.0)).ceil() as usize + 1;
        let on_the_way: Vec<ToolContactShape> = (0..=stops)
            .map(|stop| {
                let by = scale(travel, stop as f64 / stops as f64);
                ToolContactShape {
                    axis_start: add(start.axis_start, by),
                    axis_end: add(start.axis_end, by),
                    ..start
                }
            })
            .collect();
        let reach = start.influence + self.materials.point_spacing;
        let (touched, pressed) =
            before.map_or_else(Default::default, |before| (before.touches, before.bones));
        let touches: Vec<Touch> = (self.points.iter().enumerate())
            .filter(|&(index, point)| {
                let hold = self.point_holds[index].posture;
                let bone = self.bones.get(hold.bones[0]);
                !point.pinned
                    && is_flesh(&self.flesh, index)
                    && !self.moves_as_bone(index)
                    && !bone.is_some_and(|bone| in_the_hip(bone, hold.tau[0]))
                    && (on_the_way.iter())
                        .any(|shape| sample_point_contact(point.previous, shape).distance <= reach)
            })
            .map(|(point, _)| Touch {
                point,
                node: self.front_walls.iter().find_map(|wall| wall.node(point)),
                impulse: (touched.iter())
                    .find(|touch| touch.point == point)
                    .map_or(0.0, |touch| touch.impulse),
                ..Touch::default()
            })
            .collect();
        let bones_ahead: Vec<usize> = (0..self.bones.len())
            .filter(|&bone| {
                (on_the_way.iter()).any(|shape| self.bone_out_of(bone, shape, reach).is_some())
            })
            .collect();
        let axis = |shape: &ToolContactShape, middle: Vec2| {
            [
                subtract(shape.axis_start, middle),
                subtract(shape.axis_end, middle),
            ]
        };
        (!touches.is_empty() || !bones_ahead.is_empty()).then(|| Press {
            touches,
            bones_ahead,
            bones: pressed,
            at: from,
            velocity,
            inertia,
            arm,
            axis: [axis(&start, from), axis(&end, to)],
            radius: start.radius + 1.0,
            sideways: start.blade_normal,
            stiffness: sweep.stiffness,
            substep: None,
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            drawn: Vec2::default(),
        })
    }

    /// How bone `index` lies out of the tool `shape`, where it was as the
    /// substep began. `None` if the flesh over it lies farther than `near`
    /// from the tool.
    fn bone_out_of(&self, index: usize, shape: &ToolContactShape, near: f64) -> Option<Out> {
        let bone = &self.bones[index];
        let out = match self.bone_shape(bone) {
            Some(solid) => self.outline_out_of(index, solid, shape)?,
            None => self.rod_out_of(index, shape, near)?,
        };
        (out.gap - out.room <= near).then_some(out)
    }

    /// How a bone that fills its flesh, a skull or a foot, lies out of the
    /// tool by its outline (`shaped_bones.rs`).
    fn outline_out_of(
        &self,
        index: usize,
        solid: &BoneShape,
        shape: &ToolContactShape,
    ) -> Option<Out> {
        let bone = &self.bones[index];
        let (a, b) = (bone.previous_a, bone.previous_b);
        let places: Vec<Vec2> = (solid.outline.iter())
            .map(|&(tau, sigma)| on_bone(a, b, tau, sigma))
            .collect();
        let count = places.len();
        let (pair, over) = (0..count)
            .map(|k| {
                let next = (k + 1) % count;
                let (from, to) = (places[k], places[next]);
                let pair = closest_segment_points(shape.axis_start, shape.axis_end, from, to);
                let over = solid.flesh[k] + (solid.flesh[next] - solid.flesh[k]) * pair.t_b;
                (pair, over * distance(a, b))
            })
            .min_by(|p, q| p.0.distance.total_cmp(&q.0.distance))?;
        let side = if inside(&places, pair.point_a) {
            -1.0
        } else {
            1.0
        };
        let out = scale(subtract(pair.point_b, pair.point_a), side);
        let normal = normalized(out, shape.direction);
        let along = segment_t(pair.point_b, a, b);
        Some(Out {
            normal,
            at: pair.point_b,
            gap: side * pair.distance - shape.radius - (1.0 - FLESH_GIVES) * over,
            room: FLESH_GIVES * over,
            real: self.bone_cover(index, along, scale(normal, -1.0)).real,
        })
    }

    /// How a long bone, a rod with the flesh the figure has over it, lies out of
    /// the tool.
    fn rod_out_of(&self, index: usize, shape: &ToolContactShape, near: f64) -> Option<Out> {
        let bone = &self.bones[index];
        let rod = BoneSegment {
            a: bone.previous_a,
            b: bone.previous_b,
            ..*bone
        };
        let nearest = closest_segment_points(shape.axis_start, shape.axis_end, rod.a, rod.b);
        let touching = shape.radius + rod.radius;
        let too_far = nearest.distance > near + touching + self.max_figure_cover();
        if too_far || in_the_hip(bone, nearest.t_b) {
            return None;
        }
        // A tool lying along a bone presses the middle of the stretch it lies
        // along.
        let (from, to) = pressed_stretch(
            shape.axis_start,
            shape.axis_end,
            nearest.distance.max(shape.radius) + rod.radius,
            &rod,
            nearest.t_b,
        );
        let along = (from + to) * 0.5;
        let at = lerp(rod.a, rod.b, along);
        let across = segment_t(at, shape.axis_start, shape.axis_end);
        let on_tool = lerp(shape.axis_start, shape.axis_end, across);
        let normal = normalized(subtract(at, on_tool), shape.direction);
        let cover = self.bone_cover(index, along, scale(normal, -1.0));
        Some(Out {
            normal,
            at,
            gap: distance(at, on_tool) - touching - (1.0 - FLESH_GIVES) * cover.figure,
            room: FLESH_GIVES * cover.figure,
            real: cover.real,
        })
    }

    /// How many times over this step's usual substeps are split, so that a tool
    /// that presses him goes no farther in one than `FINE_TRAVEL_MM`.
    pub(super) fn finer_substeps(&self, dt: f64) -> usize {
        let Some(press) = &self.press else {
            return 1;
        };
        let speed = hypot(press.velocity.x, press.velocity.y) * self.mm_per_px();
        let travel = speed * dt / self.materials.substeps.max(1) as f64;
        ((travel / FINE_TRAVEL_MM).ceil() as usize).clamp(1, FINEST)
    }

    /// Finds, as a substep `h` long begins, where the tool has got to and what
    /// of him it can reach within it.
    pub(super) fn begin_press(&mut self, h: f64) {
        let Some(mut press) = self.press.take() else {
            return;
        };
        let fat = PRESSED_FAT_MM / self.mm_per_px();
        if let Some(last) = press.substep.replace(h) {
            press.at = add(press.at, scale(press.velocity, last));
        }
        #[cfg(test)]
        press.trace.push((press.at, press.velocity));
        let began = self.solver_progress - 1.0 / self.materials.substeps.max(1) as f64;
        let shape = press.shape(press.at, began.max(0.0));
        if let Some(arm) = press.arm {
            let left = (1.0 - self.solver_progress) * h * self.materials.substeps.max(1) as f64;
            let drawn = arm.draw(press.at, press.velocity, press.inertia, h, left);
            #[cfg(test)]
            {
                let given = scale(subtract(drawn, press.velocity), press.inertia);
                press.drawn = add(press.drawn, given);
            }
            press.velocity = drawn;
        }
        let near = 2.0 * hypot(press.velocity.x, press.velocity.y) * h + 4.0;
        let warm = self.materials.warm_starting;
        for touch in &mut press.touches {
            let contact = sample_point_contact(self.points[touch.point].previous, &shape);
            touch.normal = contact.normal;
            touch.gap = contact.distance - shape.radius;
            if touch.node.is_some() {
                touch.gap -= fat;
            }
            touch.near = touch.gap <= near;
            if !touch.near || !warm {
                touch.impulse = 0.0;
            }
        }
        press.bones = (press.bones_ahead.iter())
            .filter_map(|&bone| {
                let mut touch = self.bone_touch(&press, bone, &shape, near)?;
                let before = press.bones.iter().find(|before| before.bone == bone);
                if let (true, Some(before)) = (warm, before) {
                    (touch.spring, touch.impulse) = (before.spring, before.impulse);
                }
                let of = &self.bones[bone];
                if of.part == BonePart::Thigh && !of.fractured {
                    let pressed = (touch.room - touch.gap).clamp(0.0, touch.room);
                    touch.passed = before.map_or(pressed, |before| before.passed.min(pressed));
                }
                Some(touch)
            })
            .collect();
        self.press = Some(press);
    }

    /// How `press`'s tool, `shape`, meets bone `bone` within a substep, if the
    /// flesh over it comes within `near` of the tool.
    fn bone_touch(
        &self,
        press: &Press,
        bone: usize,
        shape: &ToolContactShape,
        near: f64,
    ) -> Option<BoneTouch> {
        let out = self.bone_out_of(bone, shape, near)?;
        let piece = self.bone_pieces.get(self.carrier(bone))?.clone()?;
        let moved = &self.bones[piece.bone];
        if moved.pinned {
            return None;
        }
        let lever = subtract(out.at, piece.centre);
        let turns = cross(lever, out.normal);
        Some(BoneTouch {
            bone,
            place: bone_frame(moved.previous_a, moved.previous_b, out.at),
            lever,
            normal: out.normal,
            gap: out.gap,
            room: out.room,
            stiffness: stiffness_over(self.bones[bone].part, press.stiffness, out.real),
            passed: 0.0,
            gives: 1.0 / piece.mass + turns * turns / piece.inertia + 1.0 / press.inertia,
            piece,
            spring: 0.0,
            impulse: 0.0,
        })
    }

    /// Gives him the pushes the tool ended the last substep with.
    pub(super) fn warm_start_press(&mut self, h: f64) {
        let Some(mut press) = self.press.take() else {
            return;
        };
        for index in 0..press.touches.len() {
            let touch = press.touches[index];
            self.push_touch(&mut press, &touch, touch.impulse, h);
        }
        for index in 0..press.bones.len() {
            let touch = &press.bones[index];
            let push = scale(touch.normal, touch.spring + touch.impulse);
            self.push_piece(&touch.piece, touch.lever, push, h);
            press.lose(push);
        }
        self.move_flesh_with_sides();
        self.press = Some(press);
    }

    /// One pass of the push between the tool and what of him it presses, but
    /// for the wall of the belly's, which is solved with the wall.
    pub(super) fn solve_press(&mut self, h: f64) {
        let Some(mut press) = self.press.take() else {
            return;
        };
        let max_push = PUSH_SPEED * 1000.0 / self.mm_per_px();
        for index in 0..press.touches.len() {
            let touch = press.touches[index];
            if !touch.near || touch.node.is_some() {
                continue;
            }
            let point = &self.points[touch.point];
            let velocity = scale(subtract(point.position, point.previous), 1.0 / h);
            let speed = dot(subtract(velocity, press.velocity), touch.normal);
            let gives = self.inverse_masses[touch.point] + 1.0 / press.inertia;
            let wanted = -(speed + touch.bias(max_push, h)) / gives;
            let total = (touch.impulse + wanted).max(0.0);
            press.touches[index].impulse = total;
            self.push_touch(&mut press, &touch, total - touch.impulse, h);
        }
        self.press = Some(press);
    }

    /// One pass of the push between the tool and the bones it presses. Solved
    /// before the joints (`World::solve_soft_joints`), as two bodies' limbs are
    /// (`clash.rs`), so that they have the last word: a heavy tool that has it
    /// draws a light bone out of its joint.
    pub(super) fn solve_press_on_bones(&mut self, h: f64) {
        let Some(mut press) = self.press.take() else {
            return;
        };
        let max_push = PUSH_SPEED * 1000.0 / self.mm_per_px();
        for index in 0..press.bones.len() {
            let touch = &press.bones[index];
            let bone = &self.bones[touch.piece.bone];
            let velocity = on_bone(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                touch.place.0,
                touch.place.1,
            );
            let mut speed = dot(subtract(velocity, press.velocity), touch.normal);
            let mass = 1.0 / touch.gives;
            // The flesh over it gives as a spring, from where the tool touches
            // the skin, until it is as flat as it gets.
            let pressed = (touch.gap - touch.room).max(-touch.room) + touch.passed;
            let mut spring = 0.0;
            if pressed + speed * h < 0.0 {
                let softness = Softness::of_spring(touch.stiffness, mass, FLESH_DAMPING, h);
                let more = softness.impulse(mass, speed, pressed, touch.spring);
                spring = (touch.spring + more).max(0.0);
            }
            speed += (spring - touch.spring) * touch.gives;
            let wanted = -(speed + bias_of(touch.gap, max_push, h)) * mass;
            let total = (touch.impulse + wanted).max(0.0);
            let push = scale(touch.normal, spring - touch.spring + total - touch.impulse);
            self.push_piece(&touch.piece, touch.lever, push, h);
            press.bones[index].spring = spring;
            press.bones[index].impulse = total;
            press.lose(push);
        }
        self.press = Some(press);
    }

    /// Pushes the point of `touch` out of the tool with `impulse`, and the tool
    /// back.
    fn push_touch(&mut self, press: &mut Press, touch: &Touch, impulse: f64, h: f64) {
        if impulse == 0.0 {
            return;
        }
        let push = scale(touch.normal, impulse);
        let moved = scale(push, self.inverse_masses[touch.point] * h);
        let point = &mut self.points[touch.point];
        point.position = add(point.position, moved);
        press.lose(push);
    }

    /// The points of flesh the tool presses, or may, in this step.
    pub(super) fn pressed_points(&self) -> impl Iterator<Item = usize> + '_ {
        (self.press.iter()).flat_map(|press| press.touches.iter().map(|touch| touch.point))
    }

    /// Where a tool that pressed him ended the step, and how fast.
    pub(super) fn end_press(&self) -> Option<(Vec2, Vec2)> {
        let press = self.press.as_ref()?;
        let at = add(press.at, scale(press.velocity, press.substep?));
        Some((at, press.velocity))
    }
}

#[cfg(test)]
mod tests {
    use super::super::soft::KG_PER_MASS;
    use super::super::tools::{swing_power, tool_geometry, tool_mass_kg};
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// A tool runs past no flesh in its way, however fast: a light bit of it
    /// goes ahead of the bat, and one far heavier than the bat stops it.
    /// Pushed out the nearest way by where it lay as a substep ended, flesh the
    /// bat's middle had run past came out behind it, and a braced forearm's
    /// skin was dragged back across its bone and tore.
    #[test]
    fn a_tool_runs_past_no_flesh_in_its_way() {
        for (kilograms, substeps) in [(0.01, 1), (0.01, 4), (50.0, 1), (50.0, 4)] {
            let mut world = World::new(Materials {
                substeps,
                gravity: 0.0,
                ..Materials::default()
            });
            let (from, y) = (600.0, 300.0);
            let point = world.add_point(Vec2 { x: 620.0, y }, TissueLayer::Skin, false);
            world.points[point].mass = kilograms / KG_PER_MASS;
            let tool = ToolMode::Blunt;
            let dt = world.materials.fixed_dt;
            // The bat's middle goes 40 px in a step, far past where it lay.
            let speed = 40.0 / dt;
            for step in 1..=6 {
                let input = InputState {
                    active: true,
                    down: true,
                    tool,
                    power: swing_power(tool),
                    x: from + 40.0 * f64::from(step),
                    y,
                    vx: speed,
                    ..InputState::default()
                };
                world.step(dt, &input, SCENARIO_WIDTH);
                let ahead = world.points[point].position.x - world.tool.position.x;
                assert!(
                    ahead > 0.8 * tool_geometry(tool).contact_radius,
                    "{kilograms} kg of flesh lies {ahead:.1} px ahead of the bat after \
                     {step} steps of {substeps} substeps"
                );
            }
        }
    }

    /// The arm behind a tool that is held up pushes with an arm's push and no
    /// more, however far the hand leads; and it brings a tool that is free to
    /// the hand, a tenth of the way past it at the most.
    #[test]
    fn an_arm_pushes_no_harder_than_an_arm_can() {
        let world = create_lone_boxer(Materials::default());
        let metre = 1000.0 / world.mm_per_px();
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        let still = Vec2::default();
        for tool in [ToolMode::Heavy, ToolMode::Blunt, ToolMode::Fist] {
            let inertia = tool_mass_kg(tool) / KG_PER_MASS;
            let far = world.arm_behind(
                Vec2 {
                    x: 2.0 * metre,
                    y: 0.0,
                },
                still,
                0.5 * metre,
            );
            let held = far.draw(still, still, inertia, h, 0.0);
            let push = held.x * inertia / h / world.newtons();
            assert!(
                push <= ARM_PUSH + 1.0e-6,
                "{tool:?} pushed with {push:.0} N"
            );
            assert!(push > 0.5 * ARM_PUSH, "{tool:?} pushed with {push:.0} N");

            let hand = Vec2 {
                x: 0.4 * metre,
                y: 0.0,
            };
            let arm = world.arm_behind(hand, still, 0.5 * metre);
            let (mut at, mut velocity, mut farthest) = (still, still, 0.0_f64);
            for _ in 0..480 {
                velocity = arm.draw(at, velocity, inertia, h, 0.0);
                at = add(at, scale(velocity, h));
                farthest = farthest.max(at.x);
            }
            assert!(farthest < 1.1 * hand.x, "{tool:?} went {farthest:.0} px");
            assert!(
                (at.x - hand.x).abs() < 0.01 * metre,
                "{tool:?} stayed {at:?}"
            );
        }
    }
}
