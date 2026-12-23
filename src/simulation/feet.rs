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
//! That is what toes so light on a spring do. The floor's push on their tip
//! and the spring at the ball balance in them, so the floor pushes the tip by
//! the spring's torque over its reach, and foot and leg feel that push where
//! the tip stands: the heel up, the toes stay flat and press, harder the
//! further they are bent, and past the end of their range the foot stands on
//! their tip as on any bone.
//!
//! The spring: walkers' toes pressed the floor as they pushed off with 8 N m
//! for each radian they were bent (Sanchis-Sales et al. 2016,
//! doi:10.7547/14-141: 0.11 N m a radian for each kilogram of the body) to 29
//! to 46 (Nigro and Arch 2022, doi:10.1123/jab.2021-0385: 0.0007 to 0.0011 N m
//! a degree for each newton of its weight), measured two ways, and the toes'
//! muscles alone give 6 to 14 N m at their hardest (Goldmann and Brueggemann
//! 2012). At 25 a boxer's stance bore four fifths of the rear foot's load on
//! the toes, and its ball came off the floor as the heel rose; at 15 the ball
//! stays down. They bend up 70 degrees: 42 in walking, 58 on the balls
//! of the feet with the heels raised (Nawoczenski, Baumhauer and Umberger
//! 1999), and usually 70 to 90 bent up by hand.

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
const TOES_STIFFNESS: f64 = 15.0;
const TOES_EASE: f64 = 0.05;

/// The least the toes' tip reaches across from the ball, as a share of their
/// length, for how hard their spring presses it on the floor: toes standing
/// nearly on end press no harder than that.
const LEAST_REACH: f64 = 0.3;

/// How thick the toes' bones are, as the radius of their rod, in pixels.
pub(super) const TOES_RADIUS: f64 = 3.0;
/// What the toes' bones weigh of a foot's (`tissue.rs` weighs a foot's bones
/// together): about a sixth.
pub(super) const TOES_SHARE: f64 = 1.0 / 6.0;

/// The toes of a fighter's foot (`FootHold::sprung`): how far they are bent,
/// and what the floor gives their tip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SprungToes {
    /// Their bone, fixed on the foot's (`FixedBone`), from the ball of the
    /// foot, its `a` end, to their tip.
    pub bone: usize,
    /// How far they are bent up from straight, in radians, down below 0; and
    /// how far they were as the substep began.
    pub bent: f64,
    began: f64,
    /// Where their tip lies in the foot's frame with them straight
    /// (`stance::bone_frame`), and which way the window's angles turn as
    /// they bend up.
    tip: (f64, f64),
    up: f64,
    /// How much of its strength their spring has: all of it, but while a new
    /// fighter settles, whose weight comes on little by little
    /// (`World::press_toes`).
    strength: f64,
    /// Where along the floor the tip stands.
    pub planted: f64,
    /// The impulse the floor gave the tip last substep, which warm starts
    /// the next, and the most it let the tip be pushed across with: its
    /// grip, 0 off the floor.
    pub impulse: Vec2,
    pub grip: f64,
}

impl SprungToes {
    /// Where the tip lies in the foot's frame with the toes bent up by
    /// `bent`: turned about the foot's far end.
    fn tip_bent(&self, bent: f64) -> (f64, f64) {
        let turn = self.up * bent;
        let (sin, cos) = (libm::sin(turn), libm::cos(turn));
        let (along, across) = (self.tip.0 - 1.0, self.tip.1);
        (1.0 + along * cos - across * sin, along * sin + across * cos)
    }

    /// The same toes in the mirror (`World::mirrored`), what lies across the
    /// foot lying the other way across it; where they stand is the world's to
    /// mirror.
    pub(super) fn mirror(&mut self) {
        self.tip.1 = -self.tip.1;
        self.up = -self.up;
    }

    /// The floor lets go of the tip.
    pub(super) fn let_go(&mut self) {
        self.impulse = Vec2::default();
        self.grip = 0.0;
    }
}

/// How the floor meets the toes of a foot whose bone lies from `a` to `b`.
#[derive(Clone, Copy, Debug)]
struct Met {
    /// How far the floor bends them from straight, up positive, for their tip
    /// to lie on it: within their range.
    bent: f64,
    /// How far the tip lies below where it rests, in pixels, the toes at the
    /// end of their range: 0 within it.
    sunk: f64,
    /// How far across from the ball the tip reaches then, in pixels.
    reach: f64,
}

impl World {
    /// Gives the foot whose bone is `foot`, already planted
    /// (`World::plant_foot`), its toes, whose bone `toes`, fixed on it, runs
    /// on from its `b` end to their tip; `up` is the way the window's angles
    /// turn as they bend up.
    pub(super) fn give_toes(&mut self, foot: usize, toes: usize, up: f64) {
        let (foot_bone, bone) = (self.bones[foot], self.bones[toes]);
        let tip = bone_frame(foot_bone.home_a, foot_bone.home_b, bone.home_b);
        for hold in &mut self.foot_holds {
            if hold.bone == foot {
                hold.sprung = Some(SprungToes {
                    bone: toes,
                    bent: 0.0,
                    began: 0.0,
                    tip,
                    up,
                    strength: 1.0,
                    planted: bone.b.x,
                    impulse: Vec2::default(),
                    grip: 0.0,
                });
            }
        }
    }

    /// How the floor meets the toes `toes` of a foot whose bone lies from `a`
    /// to `b`, or `None` where they lie clear of it straight. Of the two ways
    /// round that lift the tip to where it rests, bent up or curled under,
    /// they go the way they are bent already, or, straight, the shorter.
    fn toes_met(&self, toes: &SprungToes, a: Vec2, b: Vec2) -> Option<Met> {
        let rest = self.bones[toes.bone].sole;
        let straight = subtract(rib_cage::carried(a, b, toes.tip), b);
        let length = hypot(straight.x, straight.y);
        if length <= EPSILON {
            return None;
        }
        // The window's angles run from forward down: the tip lies `length`
        // times the sine of its angle below the ball.
        let room = (self.floor_y - rest - b.y) / length;
        let lies = libm::atan2(straight.y, straight.x);
        if straight.y / length <= room {
            return None;
        }
        let flat = libm::asin(room.clamp(-1.0, 1.0));
        let ways = [flat, PI - flat].map(|angle| wrap_angle(angle - lies) * toes.up);
        let bent_up = ways[0].max(ways[1]);
        let curled = ways[0].min(ways[1]);
        // Both ways round are the same way where the tip has gone right round
        // it: then there is but one.
        let needed = if curled >= 0.0 {
            curled
        } else if bent_up <= 0.0 {
            bent_up
        } else if toes.bent > 0.02 || (toes.bent >= -0.02 && bent_up <= -curled) {
            bent_up
        } else {
            curled
        };
        let bent = needed.clamp(-TOES_DOWN, TOES_UP);
        let lies_bent = lies + toes.up * bent;
        let sunk = if bent == needed {
            0.0
        } else {
            (length * (libm::sin(lies_bent) - room)).max(0.0)
        };
        Some(Met {
            bent,
            sunk,
            reach: (length * libm::cos(lies_bent).abs()).max(LEAST_REACH * length),
        })
    }

    /// Notes how far each fighter's toes are bent as the substep begins.
    pub(super) fn begin_toes(&mut self) {
        self.begin_fixed_bones();
        for hold in &mut self.foot_holds {
            if let Some(toes) = &mut hold.sprung {
                toes.began = toes.bent;
            }
        }
    }

    /// Bends each fighter's toes as far as the floor bends them where their
    /// foot is now, or lets their spring straighten them as fast as it does
    /// over a substep `h` long, and turns their flesh with them
    /// (`carry_fixed_bones`): a fibre's length of flesh that weighs next to
    /// nothing beside what stands on it, so nothing is asked for it.
    pub(super) fn bend_toes(&mut self, h: f64) {
        if trying("no_bend") {
            return;
        }
        for index in 0..self.foot_holds.len() {
            let hold = self.foot_holds[index];
            let Some(toes) = hold.sprung else {
                continue;
            };
            if self.fixed_bone(toes.bone).is_none() {
                continue;
            }
            let foot = self.bones[hold.bone];
            let eased = toes.began / (1.0 + h / TOES_EASE);
            let bent = match self.toes_met(&toes, foot.a, foot.b) {
                Some(met) if met.bent >= 0.0 => met.bent.max(eased),
                Some(met) => met.bent.min(eased),
                None => eased,
            };
            let by = bent - toes.bent;
            if by == 0.0 {
                continue;
            }
            self.foot_holds[index].sprung = Some(SprungToes { bent, ..toes });
            self.move_fixed_end(toes.bone, toes.tip_bent(bent));
            self.turn_toes_flesh(toes.bone, foot.b, toes.up * by, false);
        }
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

    /// Bends the toes of a fighter just built as its feet stand, their flesh
    /// with them, at rest: a foot built with its heel up has its straight toes
    /// in the floor.
    pub(super) fn settle_toes(&mut self) {
        self.measure_bone_pieces();
        for index in 0..self.foot_holds.len() {
            let hold = self.foot_holds[index];
            let Some(toes) = hold.sprung else {
                continue;
            };
            let foot = self.bones[hold.bone];
            let bent = self
                .toes_met(&toes, foot.a, foot.b)
                .map_or(0.0, |met| met.bent);
            self.move_fixed_end(toes.bone, toes.tip_bent(bent));
            self.turn_toes_flesh(toes.bone, foot.b, toes.up * bent, true);
            self.foot_holds[index].sprung = Some(SprungToes {
                bent,
                began: bent,
                ..toes
            });
        }
        self.begin_fixed_bones();
        self.place_fixed_bones();
        for index in 0..self.foot_holds.len() {
            if let Some(toes) = self.foot_holds[index].sprung.as_mut() {
                toes.planted = self.bones[toes.bone].b.x;
            }
        }
        self.bone_pieces.clear();
        self.side_motion.clear();
        self.side_flesh.clear();
        self.loose_skin.clear();
    }

    /// Gives the spring of every fighter's toes `strength` of its own, as a new
    /// fighter's weight comes on (`fighter::settle_side_fighter`): at full
    /// strength under a body with no weight yet, it lifted the fighter onto
    /// its rear foot, and it settled there with its lead foot in the air.
    pub(super) fn press_toes(&mut self, strength: f64) {
        for toes in self
            .foot_holds
            .iter_mut()
            .filter_map(|hold| hold.sprung.as_mut())
        {
            toes.strength = strength;
        }
    }

    /// The floor pushes the tip of the toes of the standing foot whose hold
    /// is `index` and whose piece is `piece` (`solve_foot_holds`), and the
    /// foot takes the push where the tip stands: as hard as the spring at the
    /// ball presses the tip down, bent as they are, and past the end of their
    /// range as firmly as the floor holds an end of the foot up; never down,
    /// and across no harder than its grip.
    pub(super) fn solve_sprung_toes(&mut self, index: usize, piece: &sides::BonePiece, h: f64) {
        let hold = self.foot_holds[index];
        let Some(toes) = hold.sprung else {
            return;
        };
        if trying("no_toe_push") {
            return;
        }
        let Some((met, at)) = self.toes_on_floor(&hold) else {
            return;
        };
        let foot = self.bones[hold.bone];
        let given = toes.impulse;
        // How fast the foot sinks where the tip stands, which is how fast the
        // toes are bent, over their reach.
        let sinks = (rib_cage::carried(foot.a, foot.b, toes.tip_bent(met.bent)).y - at.y) / h;
        let mass_y = 1.0 / self.give_to_floor(piece, at);
        let (firm, firm_damping) = self.foot_hold_spring();
        let spring =
            TOES_STIFFNESS * toes.strength * self.newton_metres() / (met.reach * met.reach);
        // How far the spring is pressed, as the tip would be below its rest
        // with the toes straight.
        let pressed = met.bent.abs() * met.reach;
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
        // Pushed across at their tip, toes on a hinge pass the push to the
        // ball along their own length, up or down it as they slope.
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
        if let Some(state) = self.foot_holds[index].sprung.as_mut() {
            state.impulse = total;
            state.grip = friction;
            // Pushed harder than its grip holds, the tip slides and stands
            // wherever that leaves it.
            if across.abs() > friction {
                state.planted = at.x;
            }
        }
        if trying("tell_feet") && index == 1 {
            let n = self.newtons() * h;
            println!("TELL toes: bent {:.1} deg reach {:.1} px sinks {:.0} given ({:.1}, {:.1}) total ({:.1}, {:.1}) along {:.2} mass {:.4}", met.bent.to_degrees(), met.reach, sinks, given.x / n, given.y / n, total.x / n, total.y / n, along.y, mass_y);
        }
        self.push_toes(piece, &hold, at, subtract(total, given), h);
    }

    /// The way a push across on the tip, at `at`, of the toes of the foot
    /// `hold` holds reaches its ball, for each unit of it: along the toes.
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

    /// Gives the foot whose piece is `piece` the floor's push `push` on the
    /// tip of its toes at `at`: up where the tip stands, the spring holding
    /// the toes against it, and across at the ball, along the toes.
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
    /// substep begins, and where their tip stands then; `None` where they lie
    /// clear of it, or are broken off.
    fn toes_on_floor(&self, hold: &FootHold) -> Option<(Met, Vec2)> {
        let toes = hold.sprung?;
        self.fixed_bone(toes.bone)?;
        let foot = self.bones[hold.bone];
        let met = self.toes_met(&toes, foot.previous_a, foot.previous_b)?;
        let at = rib_cage::carried(foot.previous_a, foot.previous_b, toes.tip_bent(met.bent));
        Some((met, at))
    }

    /// Gives the toes of the foot hold `index`, whose piece is `piece`, the
    /// impulse the floor ended the last substep with
    /// (`warm_start_foot_holds`); toes that have come up off it are let go,
    /// and stand again wherever they come down.
    pub(super) fn warm_start_sprung_toes(
        &mut self,
        index: usize,
        piece: &sides::BonePiece,
        h: f64,
    ) {
        let hold = self.foot_holds[index];
        let Some(toes) = hold.sprung else {
            return;
        };
        match self.toes_on_floor(&hold) {
            Some((_, at)) if toes.grip > 0.0 => {
                self.push_toes(piece, &hold, at, toes.impulse, h);
            }
            met => {
                let tip = self.bones[toes.bone].previous_b;
                if let Some(state) = self.foot_holds[index].sprung.as_mut() {
                    state.let_go();
                    state.planted = met.map_or(tip.x, |(_, at)| at.x);
                }
            }
        }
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
                .sprung?
                .bent;
        }
        Some(bent)
    }
}
