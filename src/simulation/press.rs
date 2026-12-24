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
    /// Where the middle of its striking part was as the substep began.
    at: Vec2,
    pub(super) velocity: Vec2,
    /// The mass that carries its momentum into him, with the arm's.
    pub(super) inertia: f64,
    /// Where that middle would go from and to in this step if nothing held it
    /// back; and its axis's ends from it, as the step begins and as it ends.
    way: [Vec2; 2],
    axis: [[Vec2; 2]; 2],
    radius: f64,
    sideways: Vec2,
    /// How long its substeps are, once one has begun.
    substep: Option<f64>,
    /// Where it was and how fast as each substep began, for the read-outs.
    #[cfg(test)]
    pub(super) trace: Vec<(Vec2, Vec2)>,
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
    /// it, turned about: held to just reach it within substep `h` while still
    /// outside, and led out no faster than `max_push` from inside.
    pub(super) fn bias(&self, max_push: f64, h: f64) -> f64 {
        if self.gap > 0.0 {
            self.gap / h
        } else {
            (PUSH_SHARE * self.gap / h).max(-max_push)
        }
    }
}

/// A tool's striking part over a step: its shape as the step begins and as it
/// would end, and where its middle would go from and to.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sweep {
    pub(super) shapes: [ToolContactShape; 2],
    pub(super) way: [Vec2; 2],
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
    }
}

impl World {
    /// Where the flesh of a firm belly lies, before a tool sweeps through it.
    pub(super) fn belly_places(&self) -> Vec<(usize, Vec2)> {
        if self.front_walls.is_empty() {
            return Vec::new();
        }
        (self.points.iter().zip(&self.point_holds).enumerate())
            .filter(|(_, (_, hold))| hold.belly)
            .map(|(index, (point, _))| (index, point.position))
            .collect()
    }

    /// Puts the belly's flesh back to `places`, and returns the momentum a
    /// sweep of `dt` had given it: the sweep tells what a blow does to the
    /// flesh it passes, and the solver how the flesh moves and how much of the
    /// blow it takes.
    pub(super) fn put_belly_back(&mut self, places: &[(usize, Vec2)], dt: f64) -> Vec2 {
        let mut taken = Vec2::default();
        for &(index, place) in places {
            let point = &mut self.points[index];
            let moved = subtract(point.position, place);
            taken = add(taken, scale(moved, point.mass / dt));
            point.position = place;
        }
        taken
    }

    /// A tool as heavy as `inertia`, going at `velocity`, presses whatever of
    /// the belly lies on its way, `sweep`, through this step's substeps, with
    /// the pushes of `before`, the last step's, to start with. `None` if none
    /// of it does.
    pub(super) fn press_belly(
        &self,
        sweep: Sweep,
        velocity: Vec2,
        inertia: f64,
        before: Option<Press>,
    ) -> Option<Press> {
        let [start, end] = sweep.shapes;
        let [from, to] = sweep.way;
        let travel = subtract(to, from);
        let reach = start.influence + self.materials.point_spacing;
        let stops = (hypot(travel.x, travel.y) / start.radius.max(1.0)).ceil() as usize + 1;
        let on_the_way = |place: Vec2| {
            (0..=stops).any(|stop| {
                let by = scale(travel, stop as f64 / stops as f64);
                let shape = ToolContactShape {
                    axis_start: add(start.axis_start, by),
                    axis_end: add(start.axis_end, by),
                    ..start
                };
                sample_point_contact(place, &shape).distance <= reach
            })
        };
        let carried = before.map_or(Vec::new(), |before| before.touches);
        let touches: Vec<Touch> = (self.points.iter().zip(&self.point_holds).enumerate())
            .filter(|&(index, (point, hold))| {
                hold.belly
                    && !point.pinned
                    && is_flesh(&self.flesh, index)
                    && on_the_way(point.previous)
            })
            .map(|(point, _)| Touch {
                point,
                node: self.front_walls.iter().find_map(|wall| wall.node(point)),
                impulse: (carried.iter())
                    .find(|touch| touch.point == point)
                    .map_or(0.0, |touch| touch.impulse),
                ..Touch::default()
            })
            .collect();
        let axis = |shape: &ToolContactShape, middle: Vec2| {
            [
                subtract(shape.axis_start, middle),
                subtract(shape.axis_end, middle),
            ]
        };
        (!touches.is_empty()).then(|| Press {
            touches,
            at: from,
            velocity,
            inertia,
            way: [from, to],
            axis: [axis(&start, from), axis(&end, to)],
            radius: start.radius + 1.0,
            sideways: start.blade_normal,
            substep: None,
            #[cfg(test)]
            trace: Vec::new(),
        })
    }

    /// How many times over this step's usual substeps are split, so that a tool
    /// that presses the belly goes no farther in one than `FINE_TRAVEL_MM`.
    pub(super) fn finer_substeps(&self, dt: f64) -> usize {
        let Some(press) = &self.press else {
            return 1;
        };
        let speed = hypot(press.velocity.x, press.velocity.y) * self.mm_per_px();
        let travel = speed * dt / self.materials.substeps.max(1) as f64;
        ((travel / FINE_TRAVEL_MM).ceil() as usize).clamp(1, FINEST)
    }

    /// Finds, as a substep `h` long begins, where the tool has got to and which
    /// of the belly it can reach within it.
    pub(super) fn begin_press(&mut self, h: f64) {
        let fat = PRESSED_FAT_MM / self.mm_per_px();
        let Some(press) = &mut self.press else {
            return;
        };
        if let Some(last) = press.substep.replace(h) {
            press.at = add(press.at, scale(press.velocity, last));
        }
        #[cfg(test)]
        press.trace.push((press.at, press.velocity));
        let began = self.solver_progress - 1.0 / self.materials.substeps.max(1) as f64;
        let shape = press.shape(press.at, began.max(0.0));
        let near = 2.0 * hypot(press.velocity.x, press.velocity.y) * h + 4.0;
        for touch in &mut press.touches {
            let contact = sample_point_contact(self.points[touch.point].previous, &shape);
            touch.normal = contact.normal;
            touch.gap = contact.distance - shape.radius;
            if touch.node.is_some() {
                touch.gap -= fat;
            }
            touch.near = touch.gap <= near;
            if !touch.near || !self.materials.warm_starting {
                touch.impulse = 0.0;
            }
        }
    }

    /// Gives the belly the pushes the tool ended the last substep with.
    pub(super) fn warm_start_press(&mut self, h: f64) {
        let Some(mut press) = self.press.take() else {
            return;
        };
        for index in 0..press.touches.len() {
            let touch = press.touches[index];
            self.push_touch(&mut press, &touch, touch.impulse, h);
        }
        self.press = Some(press);
    }

    /// One pass of the push between the tool and the flesh of the belly it
    /// presses, but for the wall's, which is solved with the wall.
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

    /// How far the belly has held the tool back, by the end of this substep,
    /// from the way it would have gone. `None` where it presses no belly.
    pub(super) fn held_back(&self) -> Option<Vec2> {
        let press = self.press.as_ref()?;
        let at = add(press.at, scale(press.velocity, press.substep?));
        let [from, to] = press.way;
        Some(subtract(at, lerp(from, to, self.solver_progress)))
    }

    /// Moves a tool that presses the belly by `shift`, as the rest of the flesh
    /// it touches pushes it back.
    pub(super) fn shift_press(&mut self, shift: Vec2) {
        if let Some(press) = &mut self.press {
            press.at = add(press.at, shift);
        }
    }

    /// Where a tool that pressed the belly ended the step, and how fast.
    pub(super) fn end_press(&self) -> Option<(Vec2, Vec2)> {
        let press = self.press.as_ref()?;
        let at = add(press.at, scale(press.velocity, press.substep?));
        Some((at, press.velocity))
    }
}
