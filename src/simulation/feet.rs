//! A side-view fighter's whole feet (`Materials::fighter_whole_feet`).
//!
//! A fighter's foot was one straight rod from its heel to a "ball" that lay
//! almost at its tip, 0.86 of the foot's length from the back of the heel
//! where a person's toes turn at 0.72. A boxer stands with the rear heel up,
//! the weight on the ball of the foot and the toes flat on the floor before
//! it; the stiff foot could only tip up onto its tip like a dancer's, and did
//! on nine tenths of the steps the floor bore it, 38 degrees on average
//! (`print_feet`, 2026-12-23).
//!
//! Here the foot is a real one's: its heel bone, the bones of its arch and
//! its metatarsals fill it as one piece, as the skull fills the head
//! (`shaped_bones.rs`, `profile::foot_outline`), down to the ball, the heads
//! of the metatarsals; and the bones of its toes run on from there and turn
//! about it.
//!
//! The toes have no motion of their own. A first try (2026-12-03 to 12-05)
//! hung them on a joint as every other bone hangs on its own: 190 grams with
//! their flesh, between the floor and the whole body's weight, they were what
//! the fighter hurt itself at, pushed past their range by the floor and torn
//! off, 40 times in 48 tries of two fighters thrashing on each other
//! (`self_harm.rs`), and still 15 times in 24 on the body of 2026-12-23. What
//! pushes a light bone must push its whole part, never the light bone alone
//! (the spine's and the rib cage's rule), so here the toes are fixed on the
//! foot (`FixedBone`), which takes every push on them, and only how far they
//! are bent changes: as far as the floor under them bends them, back toward
//! straight on their spring.
//!
//! That is what toes so light on a spring do. The floor's push on them and the
//! spring at the ball balance in them, so the floor pushes them by the spring's
//! torque over their reach, and foot and leg feel that push where they stand:
//! the heel up, the toes stay flat and press, harder the further they are
//! bent, and past the end of their range the foot stands on them as on any
//! bone. The floor meets the boot's round front (`FootToes::front`), so that
//! it bears and grips the toes whichever way the foot stands on them: met only
//! under their bone's end, a foot tipped past upright stood on the front of the
//! boot with no grip, and a fighter told to step in slid backward on it.
//!
//! The spring: walkers' toes pressed the floor as they pushed off with 8 N m
//! for each radian they were bent (Sanchis-Sales et al. 2016,
//! doi:10.7547/14-141: 0.11 N m a radian for each kilogram of the body) to 29
//! to 46 (Nigro and Arch 2022, doi:10.1123/jab.2021-0385: 0.0007 to 0.0011 N m
//! a degree for each newton of its weight), measured two ways, and the toes'
//! muscles alone give 6 to 14 N m at their hardest (Goldmann and Brueggemann
//! 2012). They have the softest of these: at 15 and more the toes bore four
//! fifths of what a boxer's rear foot bears in the stance, and its ball came
//! off the floor as the heel rose, where a person's stays down. They bend up
//! 70 degrees: 42 in walking, 58 on the balls of the feet with the heels raised
//! (Nawoczenski, Baumhauer and Umberger 1999), and usually 70 to 90 bent up by
//! hand.
//!
//! The toes' own muscles press them down or lift them as the AI asks (the
//! user's decision, 2026-12-24), beside the spring: asked nothing, they hang
//! on it. Like every push on the toes, the muscles' goes to the whole foot, so
//! they cannot tear the toes off. Pressing, they give 6.3 N m with the toes
//! straight and 14.2 with them bent up 25 to 45 degrees (Goldmann and
//! Brueggemann 2012, doi:10.1111/j.1469-7580.2012.01524.x), here on a line
//! between and on down; lifting, 0.58 of what they press with straight, as the
//! big toe's 52 N up is to its 89 N down (doi:10.3390/s23104654).

use super::soft::Softness;
use super::stance::{bone_frame, SOLE_HOLDS};
use super::*;

/// How far the toes bend up on the foot and curl down from straight, in
/// radians.
pub(super) const TOES_UP: f64 = 1.22;
pub(super) const TOES_DOWN: f64 = 0.52;

/// How hard the toes press for each radian they are bent, in newton metres,
/// and how long, in seconds, they take to straighten by most of the way with
/// nothing on them: the spring's damping over its stiffness.
pub(super) const TOES_STIFFNESS: f64 = 8.0;
pub(super) const TOES_EASE: f64 = 0.05;

/// How hard the toes' muscles press them down at their hardest, in newton
/// metres: straight, more for each radian they are bent up, and at most.
pub(super) const TOES_PRESS: [f64; 3] = [6.3, 12.9, 14.2];
/// How hard they lift them at their hardest, in newton metres.
pub(super) const TOES_LIFT: f64 = 3.7;
/// How long the toes' muscles take to follow what is asked of them by most of
/// the way, in seconds: the AI's aims' lag (`Materials::muscle_lag`, 0.02) and
/// a muscle's switching on (0.015) together.
pub(super) const TOES_MUSCLE_SECONDS: f64 = 0.035;

/// The least the toes' tip reaches across from the ball, as a share of their
/// length, for how hard their spring presses it on the floor: toes standing
/// nearly on end press no harder than that.
const LEAST_REACH: f64 = 0.3;

/// How thick the toes' bones are, as the radius of their rod, in pixels.
pub(super) const TOES_RADIUS: f64 = 3.0;
/// What the toes' bones weigh of a foot's (`tissue.rs` weighs a foot's bones
/// together): about a sixth.
pub(super) const TOES_SHARE: f64 = 1.0 / 6.0;

/// The toes of a fighter's foot (`FootHold::toes`): how far they are bent,
/// and what the floor gives their tip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootToes {
    /// Their bone, fixed on the foot's (`FixedBone`), from the ball of the
    /// foot, its `a` end, to their tip.
    pub bone: usize,
    /// How far they are bent up from straight, in radians, down below 0; and
    /// how far they were as the substep began.
    pub bent: f64,
    began: f64,
    /// Where their bone's end lies in the foot's frame with them straight
    /// (`stance::bone_frame`), and which way the window's angles turn as
    /// they bend up.
    tip: (f64, f64),
    up: f64,
    /// The round front of the boot over them, which the floor meets whichever
    /// way the foot stands on it: its middle in the foot's frame with the toes
    /// straight, and how far it reaches round it, in pixels.
    front: (f64, f64),
    pub round: f64,
    /// How much of its strength their spring has: all of it, but while a new
    /// fighter settles, whose weight comes on little by little
    /// (`World::press_toes`).
    strength: f64,
    /// What the AI asks of their muscles, from -1, pressing them down their
    /// hardest, to 1, lifting them; and how far the muscles that press and
    /// those that lift are switched on toward it, as shares of their strength.
    pub asked: f64,
    pub pull: [f64; 2],
    /// Where along the floor their front stands.
    pub planted: f64,
    /// The impulse the floor gave their front last substep, which warm starts
    /// the next, and the most it let it be pushed across with: its grip, 0 off
    /// the floor.
    pub impulse: Vec2,
    pub grip: f64,
}

impl FootToes {
    /// How hard the spring and the muscles press the toes down bent up by
    /// `bent`, in newton metres (up, below 0), and how much harder for each
    /// radian more.
    fn presses(&self, bent: f64) -> (f64, f64) {
        let [press, lift] = self.pull;
        let [straight, more, most] = TOES_PRESS;
        let (pressing, stiffer) = match press * (straight + more * bent) {
            muscles if muscles <= 0.0 => (0.0, 0.0),
            muscles if muscles >= most => (most, 0.0),
            muscles => (muscles, press * more),
        };
        let spring = TOES_STIFFNESS * self.strength;
        (
            spring * bent + pressing - lift * TOES_LIFT,
            spring + stiffer,
        )
    }

    /// How far up the toes are bent with nothing on them: where their spring
    /// and their muscles balance, straight with the muscles at rest.
    fn rests(&self) -> f64 {
        let [press, lift] = self.pull;
        let [straight, more, _] = TOES_PRESS;
        ((lift * TOES_LIFT - press * straight) / (TOES_STIFFNESS + press * more))
            .clamp(-TOES_DOWN, TOES_UP)
    }

    /// Where the place `at` on the toes, in the foot's frame with them
    /// straight, lies with them bent up by `bent`: turned about the foot's far
    /// end.
    fn bent_to(&self, at: (f64, f64), bent: f64) -> (f64, f64) {
        let turn = self.up * bent;
        let (sin, cos) = (libm::sin(turn), libm::cos(turn));
        let (along, across) = (at.0 - 1.0, at.1);
        (1.0 + along * cos - across * sin, along * sin + across * cos)
    }

    /// The same toes in the mirror (`World::mirrored`), what lies across the
    /// foot lying the other way across it; where they stand is the world's to
    /// mirror.
    pub(super) fn mirror(&mut self) {
        self.tip.1 = -self.tip.1;
        self.front.1 = -self.front.1;
        self.up = -self.up;
    }

    /// The floor lets go of their front.
    pub(super) fn let_go(&mut self) {
        self.impulse = Vec2::default();
        self.grip = 0.0;
    }
}

/// How the floor meets the toes of a foot whose bone lies from `a` to `b`.
#[derive(Clone, Copy, Debug)]
struct Met {
    /// How far the floor bends them from straight, up positive, for their
    /// front to lie on it: within their range.
    bent: f64,
    /// Whether it pushes them up, or curls them under.
    up: bool,
    /// How far their front lies in the floor, in pixels, the toes at the end of
    /// their range: 0 within it.
    sunk: f64,
    /// How far across from the ball their front meets it then, in pixels.
    reach: f64,
}

impl World {
    /// Gives the foot whose bone is `foot`, already planted
    /// (`World::plant_foot`), its toes, whose bone `toes`, fixed on it, runs
    /// on from its `b` end to their tip, under the round front of the boot, its
    /// middle at `front` as built and `round` pixels round it; `up` is the way
    /// the window's angles turn as they bend up.
    pub(super) fn give_toes(
        &mut self,
        foot: usize,
        toes: usize,
        (front, round): (Vec2, f64),
        up: f64,
    ) {
        let (foot_bone, bone) = (self.bones[foot], self.bones[toes]);
        let framed = |at: Vec2| bone_frame(foot_bone.home_a, foot_bone.home_b, at);
        let (tip, front) = (framed(bone.home_b), framed(front));
        for hold in &mut self.foot_holds {
            if hold.bone == foot {
                hold.toes = Some(FootToes {
                    bone: toes,
                    bent: 0.0,
                    began: 0.0,
                    tip,
                    up,
                    front,
                    round,
                    strength: 1.0,
                    asked: 0.0,
                    pull: [0.0; 2],
                    planted: bone.b.x,
                    impulse: Vec2::default(),
                    grip: 0.0,
                });
            }
        }
    }

    /// How the floor meets the toes `toes` of a foot whose bone lies from `a`
    /// to `b`, or `None` where they lie clear of it at rest
    /// (`FootToes::rests`). Of the two ways
    /// round that lift their front out of it, bent up or curled under,
    /// the floor turns them the way they point already, on this side of
    /// straight down or beyond it. Taking curled toes the way they were bent
    /// instead, however far round, drove toes only a little curled on down
    /// through the sole of a fighter on the floor.
    fn toes_met(&self, toes: &FootToes, a: Vec2, b: Vec2) -> Option<Met> {
        let straight = subtract(rib_cage::carried(a, b, toes.front), b);
        let length = hypot(straight.x, straight.y);
        if length <= EPSILON {
            return None;
        }
        // The window's angles run from forward down: the front's middle lies
        // `length` times the sine of its angle below the ball.
        let room = (self.floor_y - toes.round - b.y) / length;
        let lies = libm::atan2(straight.y, straight.x);
        if libm::sin(lies + toes.up * toes.rests()) <= room {
            return None;
        }
        let flat = libm::asin(room.clamp(-1.0, 1.0));
        let points = wrap_angle(lies + toes.up * toes.bent - PI / 2.0);
        let way = if points < 0.0 { flat } else { PI - flat };
        let needed = wrap_angle(way - lies) * toes.up;
        let bent = needed.clamp(-TOES_DOWN, TOES_UP);
        let lies_bent = lies + toes.up * bent;
        let sunk = if bent == needed {
            0.0
        } else {
            (length * (libm::sin(lies_bent) - room)).max(0.0)
        };
        Some(Met {
            bent,
            up: needed > toes.rests(),
            sunk,
            reach: (length * libm::cos(lies_bent).abs()).max(LEAST_REACH * length),
        })
    }

    /// Notes how far each fighter's toes are bent as the substep, `h` long,
    /// begins, and switches their muscles on or off toward what is asked of
    /// them, no harder than the fighter's muscles have left.
    pub(super) fn begin_toes(&mut self, h: f64) {
        self.begin_fixed_bones();
        let along = 1.0 - libm::exp(-h / TOES_MUSCLE_SECONDS);
        for index in 0..self.foot_holds.len() {
            let body = self.bones[self.foot_holds[index].bone].body as usize;
            let strength = self.muscle_strength(body) * self.rock_tone(body);
            if let Some(toes) = &mut self.foot_holds[index].toes {
                toes.began = toes.bent;
                let asked = [-toes.asked, toes.asked].map(|share| share.clamp(0.0, 1.0) * strength);
                for (pull, asked) in toes.pull.iter_mut().zip(asked) {
                    *pull += along * (asked - *pull);
                }
            }
        }
    }

    /// Breaks bone `index` by a blow of `load`, in the units of a bone's
    /// strength, without its coming apart, as a skull cracks under its scalp:
    ///
    /// - A whole foot keeps its shape, held by its many bones, the ligaments
    ///   between them, its sole and the boot round it, and still bears him
    ///   (`Limb::falls_when_broken`). Broken in two as a long bone is, its halves
    ///   slid apart on 2 cm of slack and left the toes bare: a whole bone lay
    ///   outside his skin in 62 of 384 wild plays, most of them a foot's or its
    ///   toes', and in 10 with feet that keep their shape (2026-12-25).
    /// - So do the other short bones of a fighter's skeleton (`cracks_in_place`):
    ///   a pelvis is a ring, a hand many bones under a wrap, and a shoulder blade
    ///   lies in muscle. Broken in two like a stick, a pelvis folded, and its pieces
    ///   were most of the bone that came out of the skin in wild plays (2026-12-23).
    pub(super) fn crack_in_place(&mut self, index: usize, load: f64) {
        let bone = self.bones[index];
        let acted = self.acting(Actor::Bone(index));
        let crack = lerp(bone.a, bone.b, bone.break_t);
        self.bones[index].fracture_generation = self.materials.max_bone_fracture_depth;
        self.bones[index].break_load = 0.0;
        self.note(
            EventKind::BoneBroken,
            Subject::Bone(index),
            crack,
            Some(bone.break_by),
            Measure::Strength,
            load / bone.fracture_impulse,
            1.0,
        );
        self.bruise_tissue_around_fracture(&bone, crack, bone.radius, load);
        self.count_fracture(bone.body as usize, bone.part, bone.kind, load);
        self.let_go_of_broken_limb(bone.body as usize, bone.limb, bone.part);
        self.acting(acted);
    }

    /// Bends each fighter's toes as far as the floor bends them where their
    /// foot is now, or lets their spring and muscles bring them to rest as fast as they do
    /// over a substep `h` long, and turns their flesh with them
    /// (`carry_fixed_bones`): a fibre's length of flesh that weighs next to
    /// nothing beside what stands on it, so nothing is asked for it.
    pub(super) fn bend_toes(&mut self, h: f64) {
        for index in 0..self.foot_holds.len() {
            let hold = self.foot_holds[index];
            let Some(toes) = hold.toes else {
                continue;
            };
            // Broken toes, or those of a broken foot, stay as they are bent;
            // and a skeleton solved whole bends its own (`bend_toes_to`).
            if self.carrier(toes.bone) != hold.bone || self.on_skeleton(hold.bone) {
                continue;
            }
            let foot = self.bones[hold.bone];
            let rests = toes.rests();
            let eased = rests + (toes.began - rests) / (1.0 + h / TOES_EASE);
            let bent = match self.toes_met(&toes, foot.a, foot.b) {
                Some(met) if met.up => met.bent.max(eased),
                Some(met) => met.bent.min(eased),
                None => eased,
            };
            let by = bent - toes.bent;
            if by == 0.0 {
                continue;
            }
            self.foot_holds[index].toes = Some(FootToes { bent, ..toes });
            self.move_fixed_end(toes.bone, toes.bent_to(toes.tip, bent));
            self.turn_toes_flesh(toes.bone, foot.b, toes.up * by, false);
        }
    }

    /// Bends the toes of the foot hold `index` to `bent`, their flesh with
    /// them, where a skeleton solved whole has them (`one_skeleton.rs`).
    pub(super) fn bend_toes_to(&mut self, index: usize, bent: f64) {
        let hold = self.foot_holds[index];
        let Some(toes) = hold.toes else {
            return;
        };
        let by = bent - toes.bent;
        if by == 0.0 || self.carrier(toes.bone) != hold.bone {
            return;
        }
        let ball = self.bones[hold.bone].b;
        self.foot_holds[index].toes = Some(FootToes { bent, ..toes });
        self.move_fixed_end(toes.bone, toes.bent_to(toes.tip, bent));
        self.turn_toes_flesh(toes.bone, ball, toes.up * by, false);
    }

    /// Turns the flesh of the toes whose bone is `bone` by `turn` about the
    /// ball of the foot at `ball`, each point as far as it hangs on them
    /// (`sides::share_of`); `at_rest`, without setting it moving.
    fn turn_toes_flesh(&mut self, bone: usize, ball: Vec2, turn: f64, at_rest: bool) {
        let Some(flesh) = self.side_flesh.get(bone) else {
            return;
        };
        for &(index, share) in flesh {
            let (sin, cos) = (libm::sin(turn * share), libm::cos(turn * share));
            let point = &mut self.points[index];
            let off = subtract(point.position, ball);
            let moved = Vec2 {
                x: off.x * (cos - 1.0) - off.y * sin,
                y: off.x * sin + off.y * (cos - 1.0),
            };
            point.position = add(point.position, moved);
            if at_rest {
                point.previous = add(point.previous, moved);
            }
        }
    }

    /// Lowers a fighter just built until the floor bears the first of its soles, whose
    /// pads its weight presses (`BoneSegment::sole`, `FootHold::heel_rest`): it is drawn
    /// standing on them unpressed.
    pub(super) fn press_the_soles(&mut self) {
        let over = (self.foot_holds.iter())
            .flat_map(|hold| {
                let foot = &self.bones[hold.bone];
                let bears = self.floor_y - foot.sole;
                [bears - hold.heel_rest - foot.a.y, bears - foot.b.y]
            })
            .fold(f64::INFINITY, f64::min);
        if !over.is_finite() {
            return;
        }
        for point in &mut self.points {
            point.position.y += over;
            point.previous.y += over;
        }
        for bone in &mut self.bones {
            for end in [
                &mut bone.a,
                &mut bone.b,
                &mut bone.previous_a,
                &mut bone.previous_b,
            ] {
                end.y += over;
            }
        }
        for hold in &mut self.foot_holds {
            for place in &mut hold.planted {
                place.y += over;
            }
        }
    }

    /// Bends the toes of a fighter just built as its feet stand, their flesh
    /// with them, at rest: a foot built with its heel up has its straight toes
    /// in the floor.
    pub(super) fn settle_toes(&mut self) {
        self.measure_bone_pieces();
        for index in 0..self.foot_holds.len() {
            let hold = self.foot_holds[index];
            let Some(toes) = hold.toes else {
                continue;
            };
            let foot = self.bones[hold.bone];
            let bent = self
                .toes_met(&toes, foot.a, foot.b)
                .map_or(0.0, |met| met.bent);
            self.move_fixed_end(toes.bone, toes.bent_to(toes.tip, bent));
            self.turn_toes_flesh(toes.bone, foot.b, toes.up * bent, true);
            self.foot_holds[index].toes = Some(FootToes {
                bent,
                began: bent,
                ..toes
            });
        }
        self.begin_fixed_bones();
        self.place_fixed_bones();
        for hold in &mut self.foot_holds {
            let foot = self.bones[hold.bone];
            if let Some(toes) = &mut hold.toes {
                let front = toes.bent_to(toes.front, toes.bent);
                toes.planted = rib_cage::carried(foot.a, foot.b, front).x;
            }
        }
        self.bone_pieces.clear();
        self.side_motion.clear();
        self.side_flesh.clear();
        self.loose_flesh.clear();
    }

    /// Gives the spring of every fighter's toes `strength` of its own, as a new
    /// fighter's weight comes on (`fighter::settle_side_fighter`): at full
    /// strength under a body with no weight yet, it lifted the fighter onto
    /// its rear foot, and it settled there with its lead foot in the air.
    pub(super) fn press_toes(&mut self, strength: f64) {
        for toes in self
            .foot_holds
            .iter_mut()
            .filter_map(|hold| hold.toes.as_mut())
        {
            toes.strength = strength;
        }
    }

    /// The floor pushes the front of the toes of the standing foot whose hold
    /// is `index` and whose piece is `piece` (`solve_foot_holds`), and the
    /// foot takes the push where they stand on it: as hard as the spring and the
    /// muscles at the ball press them down, bent as they are, and past the end of their
    /// range as firmly as the floor holds an end of the foot up; never down,
    /// and across no harder than its grip.
    pub(super) fn solve_toes(&mut self, index: usize, piece: &sides::BonePiece, h: f64) {
        let hold = self.foot_holds[index];
        let Some(toes) = hold.toes else {
            return;
        };
        let Some((met, at)) = self.toes_on_floor(&hold) else {
            return;
        };
        let foot = self.bones[hold.bone];
        let given = toes.impulse;
        // How fast the foot sinks where the toes meet the floor, which is how
        // fast they are bent, over their reach.
        let under = bone_frame(foot.previous_a, foot.previous_b, at);
        let sinks = (rib_cage::carried(foot.a, foot.b, under).y - at.y) / h;
        let mass_y = 1.0 / self.give_to_floor(piece, at);
        let (firm, firm_damping) = self.foot_hold_spring();
        let (moment, stiffness) = toes.presses(met.bent);
        let spring = stiffness * self.newton_metres() / (met.reach * met.reach);
        // How far the spring and the muscles are pressed, as the front would be
        // in the floor with the toes at rest.
        let against = if met.up { moment } else { -moment };
        let pressed = against.max(0.0) / stiffness.max(EPSILON) * met.reach;
        let (stiffness, damping, error) = if met.sunk > 0.0 {
            (firm, firm_damping, met.sunk + spring * pressed / firm)
        } else {
            (spring, spring * TOES_EASE, pressed)
        };
        let soft_y = Softness::of_stiffness(stiffness, damping, mass_y, h);
        // The body's weight, as an impulse over the substep.
        let weight = tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        let up = (given.y + soft_y.impulse(mass_y, sinks, error, given.y))
            .clamp(-SOLE_HOLDS * weight, 0.0);
        // Pushed across where they stand on the floor, toes on a hinge pass the
        // push to the ball along the line from there, as it slopes.
        let along = self.along_toes(&hold, at);
        let ball = foot.previous_b;
        let lever = subtract(ball, piece.centre);
        let arm = cross(lever, along);
        let mass_x = 1.0 / (dot(along, along) / piece.mass + arm * arm / piece.inertia);
        let speed_x = dot(subtract(foot.b, ball), along) / h;
        let friction = self.materials.floor_grip * -up;
        let soft_x = Softness::of_stiffness(firm, firm_damping, mass_x, h);
        let across = given.x + soft_x.impulse(mass_x, speed_x, at.x - toes.planted, given.x);
        let total = Vec2 {
            x: across.clamp(-friction, friction),
            y: up,
        };
        if let Some(state) = self.foot_holds[index].toes.as_mut() {
            state.impulse = total;
            state.grip = friction;
            // Pushed harder than their grip holds, they slide and stand
            // wherever that leaves them.
            if across.abs() > friction {
                state.planted = at.x;
            }
        }
        self.push_toes(piece, &hold, at, subtract(total, given), h);
    }

    /// The way a push across on the toes of the foot `hold` holds, where they
    /// meet the floor at `at`, reaches its ball, for each unit of it: along the
    /// line from there.
    fn along_toes(&self, hold: &FootHold, at: Vec2) -> Vec2 {
        let ball = self.bones[hold.bone].previous_b;
        let toes = subtract(at, ball);
        let length = hypot(toes.x, toes.y).max(EPSILON);
        let reach = toes.x.abs().max(LEAST_REACH * length) * toes.x.signum();
        Vec2 {
            x: 1.0,
            y: toes.y / reach,
        }
    }

    /// Gives the foot whose piece is `piece` the floor's push `push` on its toes
    /// where they meet it at `at`: up there, the spring holding the toes against
    /// it, and across at the ball, along the line between.
    fn push_toes(
        &mut self,
        piece: &sides::BonePiece,
        hold: &FootHold,
        at: Vec2,
        push: Vec2,
        h: f64,
    ) {
        let along = self.along_toes(hold, at);
        let ball = self.bones[hold.bone].previous_b;
        let up = Vec2 { x: 0.0, y: push.y };
        self.push_from_floor(piece, at, up, h);
        self.push_piece(piece, subtract(ball, piece.centre), scale(along, push.x), h);
    }

    /// How the floor meets the toes of the standing foot `hold` holds as the
    /// substep begins, and where; `None` where they lie clear of it, or are
    /// broken off.
    fn toes_on_floor(&self, hold: &FootHold) -> Option<(Met, Vec2)> {
        let toes = hold.toes?;
        self.fixed_bone(toes.bone)?;
        let foot = self.bones[hold.bone];
        let met = self.toes_met(&toes, foot.previous_a, foot.previous_b)?;
        let front = toes.bent_to(toes.front, met.bent);
        let middle = rib_cage::carried(foot.previous_a, foot.previous_b, front);
        let at = Vec2 {
            x: middle.x,
            y: middle.y + toes.round,
        };
        Some((met, at))
    }

    /// Gives the toes of the foot hold `index`, whose piece is `piece`, the
    /// impulse the floor ended the last substep with
    /// (`warm_start_foot_holds`); toes that have come up off it are let go,
    /// and stand again wherever they come down.
    pub(super) fn warm_start_toes(&mut self, index: usize, piece: &sides::BonePiece, h: f64) {
        let hold = self.foot_holds[index];
        let Some(toes) = hold.toes else {
            return;
        };
        match self.toes_on_floor(&hold) {
            Some((_, at)) if toes.grip > 0.0 => {
                self.push_toes(piece, &hold, at, toes.impulse, h);
            }
            met => {
                if let Some(state) = self.foot_holds[index].toes.as_mut() {
                    state.let_go();
                    if let Some((_, at)) = met {
                        state.planted = at.x;
                    }
                }
            }
        }
    }

    /// Where the middle of the round front of the boot on the foot whose bone is
    /// `foot` is now (`FootToes::front`); its ball for a foot with none.
    #[cfg(test)]
    pub(super) fn toes_front(&self, foot: usize) -> Vec2 {
        let bone = self.bones[foot];
        self.foot_holds
            .iter()
            .find(|hold| hold.bone == foot)
            .and_then(|hold| hold.toes)
            .map_or(bone.b, |toes| {
                rib_cage::carried(bone.a, bone.b, toes.bent_to(toes.front, toes.bent))
            })
    }

    /// How far each of fighter `body`'s feet's toes is bent up from
    /// straight, in radians, the lead foot's first; `None` for a body whose
    /// feet have none.
    pub fn toes_bent(&self, body: usize) -> Option<[f64; 2]> {
        let rig = self.bodies.get(body)?.fighter.as_ref()?;
        let mut bent = [0.0; 2];
        for (side, &foot) in rig.feet.iter().enumerate() {
            bent[side] = self
                .foot_holds
                .iter()
                .find(|hold| hold.bone == foot)?
                .toes?
                .bent;
        }
        Some(bent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{self, Stance};
    use crate::scenarios::SCENARIO_WIDTH;
    use crate::simulation::many_falls::{fighters_on, joint_by_joint};
    use crate::simulation::mover::Driven;

    /// Two of the game's fighters on whole feet, out of each other's reach, no
    /// AI moving them.
    fn fighters() -> World {
        fighters_with(&[])
    }

    /// The same, and two whose joints are solved one by one, as a new fighter's are
    /// while it settles: a foot's toes are bent and borne by other code there.
    fn both_kinds() -> [World; 2] {
        [fighters(), fighters_with(&joint_by_joint())]
    }

    fn fighters_with(changed: &[(String, String)]) -> World {
        let mut changed = changed.to_vec();
        changed.push(("fighter_whole_feet".to_string(), "true".to_string()));
        let mut world = fighters_on(&changed, 1.2);
        for body in &mut world.bodies {
            body.ai = None;
        }
        world
    }

    /// Fighter `body`'s foot on `side` (the lead one first): its hold, its
    /// bone, and its toes'.
    fn foot(world: &World, body: usize, side: usize) -> (FootHold, BoneSegment, BoneSegment) {
        let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
        let bone = rig.feet[side];
        let hold = world.foot_holds.iter().find(|hold| hold.bone == bone);
        let hold = *hold.expect("the foot's hold");
        let toes = hold.toes.expect("its toes");
        (hold, world.bones[bone], world.bones[toes.bone])
    }

    /// What the floor pushes the heel, the ball and the toes of such a foot up
    /// with, in newtons.
    fn borne(world: &World, hold: &FootHold) -> [f64; 3] {
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        let up = |push: Vec2| -push.y / (world.newtons() * h);
        [
            up(hold.impulse[0]),
            up(hold.impulse[1]),
            hold.toes.map_or(0.0, |toes| up(toes.impulse)),
        ]
    }

    /// Steps `world` `steps` times, its left fighter's pose pitching both feet
    /// `pitch` radians more than the stance does, over a second and then held, and
    /// has a `look` at it after each.
    fn raise_heels(world: &mut World, pitch: f64, steps: usize, mut look: impl FnMut(&World)) {
        for step in 0..steps {
            let raised = (step as f64 / 60.0).min(1.0);
            let pitch = pitch * raised * raised * (3.0 - 2.0 * raised);
            let mut pose = Stance::WholeFeet.pose();
            for foot in &mut pose.feet {
                foot.pitch += pitch;
                foot.ball.1 = 0.0;
                *foot = profile::on_its_ball(*foot);
            }
            pose.hips.1 += 0.066 * libm::sin(pitch);
            if let Some(mover) = world.bodies[0].mover.as_mut() {
                mover.driven = Some(Driven {
                    pose,
                    turns: [0.0; 16],
                    toes: [0.0; 2],
                    trunk: None,
                });
            }
            let dt = world.materials.fixed_dt;
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            look(world);
        }
    }

    /// Standing in its stance, a fighter bears its rear foot on the ball and the
    /// toes, the heel up and the toes flat on the floor, bent as far as the foot
    /// is tipped; and as its heels rise the ball and the toes stay down, the toes
    /// bent further and within their range, whose end gives a hair, where a stiff
    /// foot tips up onto its tip. Raised highest, it is watched as the heels come up, over a second: no
    /// AI balances this fighter, and held there half a second more it topples
    /// forward, its hips 20 cm on, over the front of its rear foot. It rocks to and
    /// fro meanwhile, its weight now on the ball and now on the toes, so what bears
    /// it is told over all the time and not at one moment.
    #[test]
    fn the_toes_stay_flat_and_the_ball_down_as_the_heel_rises() {
        for stood in both_kinds() {
            let mut bent_before = 0.2;
            for (raised, steps) in [(0.0, 90), (0.3, 90), (0.5, 60)] {
                let mut world = stood.clone();
                let cm = world.mm_per_px() * 0.1;
                // Once it stands in the pose: half a second.
                let (mut step, mut bore) = (0, [0.0; 3]);
                raise_heels(&mut world, raised, steps, |world| {
                    step += 1;
                    if step <= 30 {
                        return;
                    }
                    let (hold, bone, toes) = foot(world, 0, 1);
                    let up = |place: Vec2, rest: f64| (world.floor_y - place.y - rest) * cm;
                    let (heel, ball, tip) = (
                        up(bone.a, bone.sole + hold.heel_rest),
                        up(bone.b, bone.sole),
                        up(toes.b, toes.sole),
                    );
                    assert!(
                        heel > 3.0 && ball.abs() < 0.5 && tip.abs() < 0.2,
                        "raised by {raised}, step {step}: the heel is {heel:.1} cm up, the ball {ball:.1}, the toes' tip {tip:.1}"
                    );
                    for (bore, now) in bore.iter_mut().zip(borne(world, &hold)) {
                        *bore += now / (steps - 30) as f64;
                    }
                });
                let [on_heel, on_ball, on_toes] = bore;
                assert!(
                    on_heel < 1.0 && on_ball > 20.0 && on_toes > 20.0,
                    "raised by {raised}: the floor bears the heel with {on_heel:.0} N, the ball {on_ball:.0}, the toes {on_toes:.0}"
                );
                let (hold, ..) = foot(&world, 0, 1);
                let bent = hold.toes.expect("its toes").bent;
                assert!(
                    bent > bent_before && bent < TOES_UP + 0.05,
                    "raised by {raised}: the toes are bent {:.0} degrees",
                    bent.to_degrees()
                );
                bent_before = bent + 0.1;
            }
        }
    }

    /// Moves both fighters up by `up` pixels.
    fn raise_body(world: &mut World, up: f64) {
        for point in &mut world.points {
            point.position.y -= up;
            point.previous.y -= up;
        }
        for bone in &mut world.bones {
            for at in [
                &mut bone.a,
                &mut bone.b,
                &mut bone.previous_a,
                &mut bone.previous_b,
            ] {
                at.y -= up;
            }
        }
        world.raise_skeletons(up);
    }

    /// How hard fighter 0's rear toes press the floor, in newton metres about the
    /// ball, averaged over the last half of a second in its stance with its AI
    /// asking `asked` of them, and how far they are bent then.
    fn asked_of_the_toes(mut world: World, asked: f64, lifted_foot: bool) -> (f64, f64) {
        let rear = foot(&world, 0, 1).0.bone;
        let (mut newtons, mut bent) = (0.0, 0.0);
        if lifted_foot {
            // Hung in the air, with nothing to pull it down.
            world.materials.gravity = 0.0;
            raise_body(&mut world, 0.15 * STANDARD_FIGHTER);
        }
        for step in 0..60 {
            if let Some(mover) = world.bodies[0].mover.as_mut() {
                mover.driven = Some(Driven {
                    pose: Stance::WholeFeet.pose(),
                    turns: [0.0; 16],
                    toes: [0.0, asked],
                    trunk: None,
                });
            }
            let dt = world.materials.fixed_dt;
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            if step >= 30 {
                let hold = foot(&world, 0, 1).0;
                assert_eq!(hold.bone, rear);
                newtons += borne(&world, &hold)[2] / 30.0;
                bent += hold.toes.unwrap().bent / 30.0;
            }
        }
        (newtons, bent)
    }

    /// The toes press the floor harder when the AI presses with them and let it
    /// go when it lifts them, and with the floor away they curl under and rise by
    /// their own muscles, within their range, where they lay straight on their
    /// spring alone.
    #[test]
    fn the_ai_presses_and_lifts_its_toes() {
        for stood in both_kinds() {
            let [pressed, still, lifted] =
                [-1.0, 0.0, 1.0].map(|asked| asked_of_the_toes(stood.clone(), asked, false).0);
            assert!(
            pressed > 1.4 * still && lifted < 0.7 * still,
            "the floor bears the rear toes with {pressed:.0} N pressed, {still:.0} at rest, {lifted:.0} lifted"
        );
            let [curled, hanging, raised] = [-1.0, 0.0, 1.0]
                .map(|asked| asked_of_the_toes(stood.clone(), asked, true).1.to_degrees());
            assert!(
            (-20.0..-12.0).contains(&curled)
                && hanging.abs() < 3.0
                && (20.0..29.0).contains(&raised),
            "off the floor the toes stand {curled:.0} degrees pressed, {hanging:.0} at rest, {raised:.0} lifted"
        );
        }
    }

    /// What pushes the toes pushes the whole foot: a push of a man's weight up
    /// and back on their flesh alone lifts the foot off the floor, the toes with
    /// it, their base at its ball and their length theirs. Hung on a joint, the
    /// light toes took such pushes alone and were torn off it (2026-12-05).
    #[test]
    fn a_push_on_the_toes_moves_the_foot() {
        for mut world in both_kinds() {
            let (hold, bone, before) = foot(&world, 0, 0);
            let index = hold.toes.unwrap().bone;
            let length = distance(before.a, before.b);
            let flesh: Vec<usize> = (0..world.points.len())
                .filter(|&point| world.point_holds[point].posture.bones[0] == index)
                .collect();
            let mass: f64 = flesh.iter().map(|&point| world.points[point].mass).sum();
            let dt = world.materials.fixed_dt;
            let push = 700.0 * world.newtons() * dt * dt / mass;
            for _ in 0..20 {
                for &point in &flesh {
                    // Set moving, as the solver reads a point's speed.
                    let previous = &mut world.points[point].previous;
                    previous.x += 0.5 * push;
                    previous.y += push;
                }
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                let (_, bone, toes) = foot(&world, 0, 0);
                assert!(
                    distance(bone.b, toes.a) < 0.05
                        && (distance(toes.a, toes.b) - length).abs() < 0.05 * length,
                    "the toes come off the foot's ball"
                );
            }
            let (_, moved, _) = foot(&world, 0, 0);
            let lifted = (bone.b.y - moved.b.y) * world.mm_per_px() * 0.1;
            assert!(
                lifted > 2.0,
                "a push of a man's weight on the toes lifted the foot {lifted:.1} cm"
            );
        }
    }

    /// A foot that comes down fast on its toes holds together: thrown down onto
    /// the floor at 3 m/s from a body height's twentieth up, no part of either
    /// fighter moves faster than twice that, and nothing tears. The floor pushing
    /// the toes by one place round them after another, each push read before the
    /// foot had moved, threw the foot off at 70 m/s within two steps.
    #[test]
    fn a_foot_that_lands_fast_holds_together() {
        for mut world in both_kinds() {
            let up = 0.05 * STANDARD_FIGHTER;
            raise_body(&mut world, up);
            let px_per_m = 1000.0 / world.mm_per_px();
            world.set_body_velocity(Vec2 {
                x: 0.0,
                y: 3.0 * px_per_m,
            });
            let dt = world.materials.fixed_dt;
            for step in 0..40 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                let fastest = world
                    .points
                    .iter()
                    .map(|point| distance(point.position, point.previous) / dt / px_per_m)
                    .fold(0.0, f64::max);
                assert!(
                    fastest < 6.0,
                    "{step} steps after it was thrown down, flesh moves at {fastest:.0} m/s"
                );
            }
            assert!(world.springs.iter().all(|spring| !spring.broken));
        }
    }

    /// A foot that breaks keeps its shape, its toes at its end and as long as
    /// they are, as he falls; it is broken once, whatever strikes it again.
    #[test]
    fn a_broken_foot_keeps_its_shape_and_its_toes() {
        for mut world in both_kinds() {
            let (hold, whole, before) = foot(&world, 0, 1);
            let toes = hold.toes.unwrap().bone;
            let bones = world.bones.len();
            let length = distance(before.a, before.b);
            let ahead = Vec2 { x: 0.0, y: -1.0 };
            world.fracture_bone(hold.bone, 0.45, ahead, 3000.0);
            assert_eq!(world.bodies[0].fractures[BonePart::Foot.index()], 1);
            assert!(!world.can_fracture_bone(world.bones[hold.bone]));
            let dt = world.materials.fixed_dt;
            for step in 0..60 {
                assert_eq!(world.bones.len(), bones, "it came apart");
                assert_eq!(world.carrier(toes), hold.bone);
                let (own, foot) = (world.bones[toes], world.bones[hold.bone]);
                assert!(world.bone_shape(&foot).is_some());
                let (off, long) = (distance(own.a, foot.b), distance(own.a, own.b));
                let stretched = distance(foot.a, foot.b) / distance(whole.a, whole.b);
                assert!(
                    off < 0.1 * length
                        && (long - length).abs() < 0.25 * length
                        && (stretched - 1.0).abs() < 0.05,
                    "{step} steps on, the toes are {long:.1} px long, not {length:.1}, and \
                 {off:.1} px off their foot, {stretched:.2} times its length"
                );
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            }
        }
    }

    /// How tall a fighter is, in pixels.
    const STANDARD_FIGHTER: f64 = 561.6;

    /// Toes a little curled, their foot low over the floor, are bent back up by
    /// it: the way they point, not the way they were bent, which drove them down
    /// through the sole to the end of their range.
    #[test]
    fn curled_toes_are_bent_the_way_they_point() {
        let world = fighters();
        for body in 0..2 {
            let (hold, bone, _) = foot(&world, body, 1);
            let toes = hold.toes.unwrap();
            for bent in [-0.3, -0.1, 0.0, 0.1, 0.6] {
                let met = world.toes_met(&FootToes { bent, ..toes }, bone.a, bone.b);
                let met = met.expect("the floor meets a rear foot's straight toes");
                assert!(
                    met.bent > 0.3 && met.sunk == 0.0,
                    "fighter {body}'s toes, bent {bent} before, are bent {:.2}",
                    met.bent
                );
            }
        }
    }

    /// The floor meets the round front of the boot whichever way the foot
    /// stands on it, tipped from flat to well past upright: wherever the
    /// straight toes' front would lie in the floor, it meets them, under that
    /// front, and either bends them clear of it or bears the foot on them. Met
    /// only under the end of the toes' bone, a foot tipped past upright stood on
    /// the front of its boot with no grip, and a fighter told to step in again
    /// and again slid backward on it.
    #[test]
    fn the_floor_meets_the_toes_however_the_foot_is_tipped() {
        let mut world = fighters();
        for body in 0..2 {
            let (hold, bone, _) = foot(&world, body, 1);
            let toes = hold.toes.unwrap();
            let index = hold.bone;
            let length = distance(bone.a, bone.b);
            for tipped in (0..=130).step_by(10) {
                // Heel up and over by `tipped` degrees, the way that bends its
                // toes up, and the ball as high as leaves the straight toes'
                // front 3 px in the floor.
                let turn = -toes.up * f64::from(tipped).to_radians();
                let ahead = -toes.up;
                let along = Vec2 {
                    x: ahead * libm::cos(turn),
                    y: ahead * libm::sin(turn),
                };
                let mut ball = Vec2 { x: 640.0, y: 0.0 };
                let heel = |ball: Vec2| subtract(ball, scale(along, length));
                let front = rib_cage::carried(heel(ball), ball, toes.front);
                ball.y = world.floor_y + 3.0 - toes.round - front.y;
                let straight = FootToes { bent: 0.0, ..toes };
                let hold = world.foot_holds.iter_mut().find(|hold| hold.bone == index);
                hold.expect("the foot's hold").toes = Some(straight);
                let foot = &mut world.bones[index];
                (foot.a, foot.b) = (heel(ball), ball);
                (foot.previous_a, foot.previous_b) = (foot.a, foot.b);
                let hold = *(world.foot_holds.iter())
                    .find(|hold| hold.bone == index)
                    .expect("the foot's hold");
                let met = world.toes_on_floor(&hold);
                let (met, at) = met.unwrap_or_else(|| {
                    panic!("fighter {body}'s foot, tipped {tipped} degrees, stands on nothing")
                });
                assert!(
                    (at.y - world.floor_y - met.sunk).abs() < 0.5,
                    "fighter {body}'s foot, tipped {tipped} degrees: its toes meet the floor {:.1} px off it, {:.1} px in",
                    at.y - world.floor_y,
                    met.sunk
                );
            }
        }
    }

    /// Two fighters on whole feet are built as each other's mirror images, their
    /// toes bent alike, and stand so, to the rounding, as the game's fighters do
    /// on any feet (`two_fighters_the_ai_moves_stand_as_mirror_images`).
    #[test]
    fn fighters_on_whole_feet_stand_as_mirror_images() {
        for mut world in both_kinds() {
            let dt = world.materials.fixed_dt;
            for (steps, apart, turned) in [(0, 1.0e-6, 1.0e-9), (40, 0.01, 1.0e-3)] {
                for _ in 0..steps {
                    world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                }
                for side in 0..2 {
                    let [left, right] = [0, 1].map(|body| foot(&world, body, side));
                    let across = left.2.b.x + right.2.b.x - SCENARIO_WIDTH;
                    let bent = [left.0, right.0].map(|hold| hold.toes.unwrap().bent);
                    assert!(
                    across.abs() < apart && (left.2.b.y - right.2.b.y).abs() < apart,
                    "after {steps} steps a foot's toes stand {across:.1e} px off its mirror image's"
                );
                    assert!((bent[0] - bent[1]).abs() < turned, "bent {bent:?}");
                }
            }
        }
    }

    /// The legs that carry a settling fighter's hips count both its feet as
    /// standing in its stance, its rear foot on its ball and toes with the heel
    /// up.
    #[test]
    fn both_feet_of_a_standing_fighter_stand() {
        for mut world in both_kinds() {
            let dt = world.materials.fixed_dt;
            for _ in 0..30 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            }
            world.measure_bone_pieces();
            world.measure_feet();
            world.measure_joint_sides();
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            for side in profile::Side::BOTH {
                assert!(
                    world.foot_on_floor(rig.feet[side.index()])
                        && world.planted_foot(0, &rig, side).is_some(),
                    "the {side:?} foot of a standing fighter is off the floor"
                );
            }
        }
    }

    /// A flat foot bears on its heel: the AI stands its fighter back on the
    /// lead one, and the floor bears its bone with a good part of his weight.
    /// Built with its heel's end of the bone to come down as low as its ball's
    /// (`FootHold::heel_rest`), it bore nothing there.
    #[test]
    fn a_flat_foot_bears_on_its_heel() {
        for changed in [Vec::new(), joint_by_joint()] {
            let mut world = fighters_on(&changed, 1.2);
            let dt = world.materials.fixed_dt;
            let mut heel = 0.0;
            for step in 0..150 {
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
                if step >= 90 {
                    heel += borne(&world, &foot(&world, 0, 0).0)[0] / 60.0;
                }
            }
            assert!(
                heel > 100.0,
                "the floor bears the lead heel with {heel:.0} N"
            );
        }
    }

    /// Where a step takes more substeps than usual (`World::finer_substeps`),
    /// the floor's push on the toes is carried over as hard as it was, like
    /// every other push of the solver's: carried whole into a substep a quarter
    /// as long, it would push four times as hard.
    #[test]
    fn the_toes_push_is_as_hard_over_a_shorter_substep() {
        let [_, mut world] = both_kinds();
        let dt = world.materials.fixed_dt;
        for _ in 0..30 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        let before = foot(&world, 0, 1).0;
        world.scale_soft_impulses(0.25);
        let after = foot(&world, 0, 1).0;
        let (toes, less) = (before.toes.unwrap(), after.toes.unwrap());
        assert!(toes.impulse.y < 0.0 && toes.grip > 0.0);
        assert!((less.impulse.y - 0.25 * toes.impulse.y).abs() < 1.0e-12);
        assert!((less.grip - 0.25 * toes.grip).abs() < 1.0e-12);
    }

    /// An ankle built to pull its toes up further does, by as much, and
    /// points them down as far as before (`Materials::ankle_lift_range`).
    #[test]
    fn an_ankle_built_to_bend_further_does() {
        let built = |range: f64| {
            let materials = Materials {
                ankle_lift_range: range,
                ..Materials::default()
            };
            let world = create_side_fighter_in(crate::world_frame(), materials);
            let rig = world.bodies[0].fighter.clone().expect("a fighter");
            profile::Side::BOTH.map(|side| {
                let joint = world.bone_joints[rig.hinge(profile::Hinge::Ankle(side))];
                (joint.min_angle, joint.max_angle)
            })
        };
        let (narrow, wide) = (built(super::super::fighter::ANKLE_LIFT_RANGE), built(0.70));
        for side in 0..2 {
            // Facing right, pulling the toes up turns the foot the window's
            // negative way: the low end of the joint's range.
            let further = narrow[side].0 - wide[side].0;
            assert!(
                (further - 0.30).abs() < 1.0e-9 && narrow[side].1 == wide[side].1,
                "an ankle built for 0.70 rad turns {further:.3} rad further up than one built for 0.40"
            );
        }
    }
}
