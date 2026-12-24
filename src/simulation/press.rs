//! A blunt tool pressed on a firm belly (`belly.rs`), as one solid body on
//! another: the push between them grows from substep to substep until the flesh
//! keeps out of the tool, and the tool loses all that the flesh takes from it.
//!
//! Elsewhere on the body a tool meets the flesh more loosely
//! (`World::press_out_of`): each pass puts it half way out of the tool afresh,
//! with no push carried from the pass before, and the tool is given back a
//! seventh of what the flesh takes. Flesh as firm as a real belly's sank into
//! such a tool in place of stopping it: made 16 times as firm, the belly still
//! let a hammer 75 mm in, where it had let it 86.
//!
//! A contact is solved as Box2D v3 solves one (Erin Catto, MIT,
//! `contact_solver.c`): its impulse gathers over the passes, only ever pushes,
//! warm starts the next substep, and keeps what is about to meet from meeting
//! deeper within the substep. Where a tool presses the wall of the belly, the
//! wall is solved with it (`World::solve_front_walls`).
//!
//! A step a tool strikes in fast takes more substeps ([`World::finer_substeps`]):
//! at 10 m/s it crosses 4 cm of flesh in one of the usual four, more than there
//! is between two points of it, and tore the flesh apart that it should press.

use super::bending::pressed_stretch;
use super::cover::stiffness_over;
use super::rib_cage::FixedBone;
use super::shaped_bones::{inside, on_bone, FLESH_GIVES};
use super::sides::BonePiece;
use super::soft::{perpendicular, Softness};
use super::stance::bone_frame;
use super::*;

/// How far a tool may go in a substep while it presses the belly, in
/// millimetres, a fifth of the distance between two points of flesh; and the
/// most times over a step's usual substeps are split for it.
const FINE_TRAVEL_MM: f64 = 7.0;
pub(super) const FINEST: usize = 4;

/// The fastest the belly is pushed out of a tool it lies inside of, in metres a
/// second: Box2D's `contactSpeed`, as the skin's own contact
/// (`OUTLINE_PUSH_SPEED`). And the share of such an overlap pushed out in each
/// substep.
pub(super) const PUSH_SPEED: f64 = 3.0;
const PUSH_SHARE: f64 = 0.25;

/// How thick the skin and the fat over the wall are where a tool presses them
/// flat, in millimetres: about half of the 12 they are.
const PRESSED_FAT_MM: f64 = 6.0;

/// A tool in the solver, for the step it presses a belly in.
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

/// A point of the belly's flesh that the tool touches, or may in this step.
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
    /// held to it (`sides.rs`), where on that bone it is pushed, and how far
    /// that lies from the middle of what is moved.
    piece: BonePiece,
    moves: Moves,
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
    /// How readily the two part, pushed there: one over the mass between them.
    gives: f64,
    /// The impulse the flesh has pushed them apart with, and that of the two
    /// meeting with it pressed flat.
    spring: f64,
    impulse: f64,
}

/// What a push on a bone moves ([`BoneTouch::piece`]).
#[derive(Clone, Debug)]
enum Moves {
    /// A piece of a broken bone, without the flesh round it.
    Bare,
    /// The bone, or the one it is fixed on, with the flesh held to it.
    Piece,
    /// The blocks of his back that carry his rib cage, each with its slice of
    /// the chest, as one: the cage spreads a blow over them.
    Cage(Vec<BonePiece>),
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

/// The arm behind a tool that touches him: it draws the tool after the hand as
/// a spring and a damper do, no harder than an arm can push, as Box2D's mouse
/// joint draws a body after the pointer (Erin Catto, MIT, `mouse_joint.c`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Arm {
    /// Where the hand is as the step ends, and how fast it goes.
    pub(super) hand: Vec2,
    pub(super) velocity: Vec2,
    /// The farthest the hand leads: farther, it pulls no harder.
    pub(super) reach: f64,
    /// How stiffly it draws, how much it damps, and the most it pushes with,
    /// in the engine's units.
    pub(super) stiffness: f64,
    pub(super) damping: f64,
    pub(super) strength: f64,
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
                !point.pinned
                    && is_flesh(&self.flesh, index)
                    && !self.moves_as_bone(index)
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
            .filter(|&index| {
                on_the_way
                    .iter()
                    .any(|shape| self.bone_out_of(index, shape, reach).is_some())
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

    /// How bone `index` lies out of the tool `shape` where it was as the
    /// substep began. `None` for one farther than `reach` from the tool.
    fn bone_out_of(&self, index: usize, shape: &ToolContactShape, reach: f64) -> Option<Out> {
        let bone = &self.bones[index];
        if let Some(surface) = self.bone_shape(bone) {
            let places: Vec<Vec2> = (surface.outline.iter())
                .map(|&(tau, sigma)| on_bone(bone.previous_a, bone.previous_b, tau, sigma))
                .collect();
            let length = distance(bone.previous_a, bone.previous_b);
            let count = places.len();
            let (pair, flesh) = (0..count)
                .map(|k| {
                    let next = (k + 1) % count;
                    let pair = closest_segment_points(
                        shape.axis_start,
                        shape.axis_end,
                        places[k],
                        places[next],
                    );
                    let over = &surface.flesh;
                    let flesh = over[k] + (over[next] - over[k]) * pair.t_b;
                    (pair, flesh * length)
                })
                .min_by(|p, q| p.0.distance.total_cmp(&q.0.distance))?;
            let within = inside(&places, pair.point_a);
            let gap = if within {
                -pair.distance
            } else {
                pair.distance
            };
            if gap > reach + flesh {
                return None;
            }
            let out = subtract(pair.point_b, pair.point_a);
            let normal = normalized(if within { scale(out, -1.0) } else { out }, shape.direction);
            let along = segment_t(pair.point_b, bone.previous_a, bone.previous_b);
            return Some(Out {
                normal,
                at: pair.point_b,
                gap: gap - shape.radius - (1.0 - FLESH_GIVES) * flesh,
                room: FLESH_GIVES * flesh,
                real: self.bone_cover(index, along, scale(normal, -1.0)).real,
            });
        }
        let rod = BoneSegment {
            a: bone.previous_a,
            b: bone.previous_b,
            ..*bone
        };
        let near = closest_segment_points(shape.axis_start, shape.axis_end, rod.a, rod.b);
        if near.distance > reach + rod.radius + self.max_figure_cover() {
            return None;
        }
        // A tool lying along a bone presses the middle of the stretch it lies
        // along (`shove_bones`).
        let (from, to) = pressed_stretch(
            shape.axis_start,
            shape.axis_end,
            near.distance.max(shape.radius) + rod.radius,
            &rod,
            near.t_b,
        );
        let along = (from + to) * 0.5;
        let at = lerp(rod.a, rod.b, along);
        let on_tool = lerp(
            shape.axis_start,
            shape.axis_end,
            segment_t(at, shape.axis_start, shape.axis_end),
        );
        let normal = normalized(subtract(at, on_tool), shape.direction);
        let cover = self.bone_cover(index, along, scale(normal, -1.0));
        let kept = (1.0 - FLESH_GIVES) * cover.figure;
        let gap = distance(at, on_tool) - shape.radius - rod.radius - kept;
        (gap <= reach).then_some(Out {
            normal,
            at,
            gap,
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
                // A light piece of a broken bone takes up the tool's speed within
                // a pass or two. Carried on, the push that held it against its
                // joint threw it ahead of the hammer at 13 m/s, and it threw the
                // flesh before it.
                let bare = matches!(touch.moves, Moves::Bare) && tried("RP_COLD", 1.0) > 0.0;
                let before = (press.bones.iter())
                    .find(|before| warm && !bare && before.bone == bone);
                if let Some(before) = before {
                    (touch.spring, touch.impulse) = (before.spring, before.impulse);
                }
                Some(touch)
            })
            .collect();
        self.press = Some(press);
    }

    /// How `press`'s tool, `shape`, meets bone `bone` within a substep, if it
    /// comes within `near` of it.
    fn bone_touch(
        &self,
        press: &Press,
        bone: usize,
        shape: &ToolContactShape,
        near: f64,
    ) -> Option<BoneTouch> {
        let out = self.bone_out_of(bone, shape, near + 100.0)?;
        let (piece, moves) = self.moved_by_a_push_on(bone)?;
        let moved = &self.bones[piece.bone];
        let lever = subtract(out.at, piece.centre);
        let turns = cross(lever, out.normal);
        let gives = 1.0 / piece.mass + turns * turns / piece.inertia + 1.0 / press.inertia;
        (out.gap - out.room <= near && !moved.pinned).then(|| BoneTouch {
            bone,
            moves,
            place: bone_frame(moved.previous_a, moved.previous_b, out.at),
            piece,
            lever,
            normal: out.normal,
            gap: out.gap,
            room: out.room,
            stiffness: stiffness_over(self.bones[bone].part, press.stiffness, out.real),
            gives,
            spring: 0.0,
            impulse: 0.0,
        })
    }

    /// What a push on bone `bone` moves, all of it as one piece.
    fn moved_by_a_push_on(&self, bone: usize) -> Option<(BonePiece, Moves)> {
        let struck = &self.bones[bone];
        let way = tried("RP_PIECE", 0.0);
        if way == 2.0 && (struck.fractured || struck.splinter) {
            return None;
        }
        let fleshed = (self.bone_pieces.get(bone))
            .and_then(Option::as_ref)
            .is_some_and(|piece| piece.mass > 1.5 * struck.mass);
        if (struck.fractured || struck.splinter) && !(way == 1.0 && fleshed) {
            // Its joint holds a piece of a broken bone without its flesh
            // (`World::holds_sides`), and so it is pushed.
            let length = distance_sq(struck.previous_a, struck.previous_b);
            let piece = BonePiece {
                bone,
                mass: struck.mass,
                centre: midpoint(struck.previous_a, struck.previous_b),
                inertia: (struck.mass * length * 0.25).max(EPSILON),
            };
            return Some((piece, Moves::Bare));
        }
        let on = self.carrier(bone);
        let piece = self.bone_pieces.get(on)?.clone()?;
        let caged = |other: &&FixedBone| {
            matches!(
                self.bones[other.bone].part,
                BonePart::Rib | BonePart::Breastbone
            ) && self.bones[other.bone].body == struck.body
                && self.bones[other.bone].fixed != 0
        };
        let mut blocks: Vec<usize> = (self.fixed_bones.iter().filter(caged))
            .map(|other| other.on)
            .collect();
        blocks.dedup();
        if !blocks.contains(&on) || tried("RP_CAGE", 1.0) <= 0.0 {
            return Some((piece, Moves::Piece));
        }
        let blocks: Vec<BonePiece> = (blocks.iter())
            .filter_map(|&block| self.bone_pieces.get(block)?.clone())
            .collect();
        let mass: f64 = blocks.iter().map(|block| block.mass).sum();
        let centre = blocks.iter().fold(Vec2::default(), |sum, block| {
            add(sum, scale(block.centre, block.mass / mass))
        });
        let inertia = (blocks.iter())
            .map(|block| block.inertia + block.mass * distance_sq(block.centre, centre))
            .sum();
        let whole = BonePiece {
            bone: on,
            mass,
            centre,
            inertia,
        };
        Some((whole, Moves::Cage(blocks)))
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
            self.push_bone(touch, push, h);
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
            // The flesh over it gives as a spring, from where the tool touches
            // the skin, until it is as flat as it gets.
            let pressed = (touch.gap - touch.room).max(-touch.room);
            let mass = 1.0 / touch.gives;
            let mut spring = 0.0;
            let bare = matches!(touch.moves, Moves::Bare) && tried("RP_NAKED", 1.0) > 0.0;
            if !bare && tried("RP_SPRING", 1.0) > 0.0 && pressed + speed * h < 0.0 {
                let zeta = tried("RP_ZETA", 0.3);
                let softness = Softness::of_spring(touch.stiffness, mass, zeta, h);
                let more = softness.impulse(mass, speed, pressed, touch.spring);
                spring = (touch.spring + more).max(0.0);
            }
            speed += (spring - touch.spring) * touch.gives;
            let wanted = -(speed + bias_of(touch.gap, max_push, h)) * mass;
            let total = (touch.impulse + wanted).max(0.0);
            let push = scale(touch.normal, spring - touch.spring + total - touch.impulse);
            self.push_bone(touch, push, h);
            press.bones[index].spring = spring;
            press.bones[index].impulse = total;
            press.lose(push);
        }
        self.press = Some(press);
    }

    /// Gives the bone of `touch`, with what moves with it, `push`.
    fn push_bone(&mut self, touch: &BoneTouch, push: Vec2, h: f64) {
        let piece = &touch.piece;
        match &touch.moves {
            Moves::Bare => self.push_bare_bone(touch.bone, push, cross(touch.lever, push), h),
            Moves::Piece => self.push_piece(piece, touch.lever, push, h),
            Moves::Cage(blocks) => {
                let shift = scale(push, h / piece.mass);
                let turn = cross(touch.lever, push) * h / piece.inertia;
                for block in blocks {
                    let off = subtract(block.centre, piece.centre);
                    let shift = add(shift, scale(perpendicular(off), turn));
                    self.move_piece(block, shift, turn);
                }
            }
        }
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

/// A number being tried, `name` in the environment or `name=value` among the
/// experiments of `RP_TRY`, or `otherwise`.
pub(super) fn tried(name: &str, otherwise: f64) -> f64 {
    static SEEN: std::sync::OnceLock<HashMap<String, f64>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| {
        let mut seen: HashMap<String, f64> = std::env::vars()
            .filter(|(name, _)| name.starts_with("RP_"))
            .filter_map(|(name, value)| Some((name, value.parse().ok()?)))
            .collect();
        let listed = std::env::var("RP_TRY").unwrap_or_default();
        for item in listed.split(',') {
            if let Some((name, value)) = item.split_once('=') {
                if let Ok(value) = value.trim().parse() {
                    seen.insert(name.trim().to_string(), value);
                }
            }
        }
        seen
    });
    seen.get(name).copied().unwrap_or(otherwise)
}
