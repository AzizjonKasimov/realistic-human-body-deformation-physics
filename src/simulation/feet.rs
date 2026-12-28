//! A side-view fighter's whole feet.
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
//! The skeleton has the toes as a part of their own (`one_skeleton.rs`): a hinge at
//! the ball with a spring, the ends of its range and their muscles, solved with the
//! leg over them and the floor under them, so that the heel up, they stay flat and
//! press, harder the further they are bent. The floor meets the boot's round front
//! (`FootToes::front`), so that it bears and grips the toes whichever way the foot
//! stands on them: met only under their bone's end, a foot tipped past upright stood
//! on the front of the boot with no grip, and a fighter told to step in slid
//! backward on it.
//!
//! To the flesh and whatever strikes it the toes are one piece with the foot, their
//! bone fixed on its (`FixedBone`), and only bend as far as the skeleton has them
//! (`World::bend_toes_to`): 190 grams with their flesh, they moved wildly pushed by
//! themselves, and the floor tore them off (2026-12-03 to 12-05).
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
//! The toes' own muscles press them down or lift them as the AI asks (the user's
//! decision, 2026-12-24), beside the spring: asked nothing, they hang on it.
//! Pressing, they give 6.3 N m with the toes straight and 14.2 with them bent up 25
//! to 45 degrees (Goldmann and Brueggemann 2012,
//! doi:10.1111/j.1469-7580.2012.01524.x), here on a line between and on down;
//! lifting, 0.58 of what they press with straight, as the big toe's 52 N up is to
//! its 89 N down (doi:10.3390/s23104654).

use super::stance::bone_frame;
use super::*;

/// How far the toes bend up on the foot and curl down from straight, in
/// radians.
pub(super) const TOES_UP: f64 = 1.22;
pub(super) const TOES_DOWN: f64 = 0.52;

/// How hard the toes' spring presses for each radian they are bent, in newton metres,
/// and how long, in seconds, they take to straighten by most of the way with
/// nothing on them: the spring's damping over its stiffness. This and what their
/// muscles give reach the game by the skeleton's file (`skeleton_export.rs`).
#[cfg(test)]
pub(super) const TOES_STIFFNESS: f64 = 8.0;
#[cfg(test)]
pub(super) const TOES_EASE: f64 = 0.05;

/// How hard the toes' muscles press them down at their hardest, in newton
/// metres: straight, more for each radian they are bent up, and at most.
#[cfg(test)]
pub(super) const TOES_PRESS: [f64; 3] = [6.3, 12.9, 14.2];
/// How hard they lift them at their hardest, in newton metres.
#[cfg(test)]
pub(super) const TOES_LIFT: f64 = 3.7;
/// How long the toes' muscles take to follow what is asked of them by most of
/// the way, in seconds: the AI's aims' lag (0.02, `fighter_env.MUSCLE_TIME_DEFAULT`)
/// and a muscle's switching on (0.015) together.
#[cfg(test)]
pub(super) const TOES_MUSCLE_SECONDS: f64 = 0.035;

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
    /// How far they are bent up from straight, in radians, down below 0.
    pub bent: f64,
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
    /// What the AI asks of their muscles, from -1, pressing them down their
    /// hardest, to 1, lifting them.
    pub asked: f64,
    /// The impulse the floor gave their front last substep, and the most it let it be
    /// pushed across with: its grip, 0 off the floor.
    pub impulse: Vec2,
    pub grip: f64,
}

impl FootToes {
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
                    tip,
                    up,
                    front,
                    round,
                    asked: 0.0,
                    impulse: Vec2::default(),
                    grip: 0.0,
                });
            }
        }
    }

    /// How far the floor bends the straight toes `toes` of a foot whose bone lies
    /// from `a` to `b`, up positive and within their range, for their front to lie
    /// on it: not at all where they lie clear of it. Of the two ways round that lift
    /// their front out of it, bent up or curled under, it turns them the way they
    /// point, on this side of straight down or beyond it.
    fn floor_bends(&self, toes: &FootToes, a: Vec2, b: Vec2) -> f64 {
        let straight = subtract(rib_cage::carried(a, b, toes.front), b);
        let length = hypot(straight.x, straight.y);
        if length <= EPSILON {
            return 0.0;
        }
        // The window's angles run from forward down: the front's middle lies
        // `length` times the sine of its angle below the ball.
        let room = (self.floor_y - toes.round - b.y) / length;
        let lies = libm::atan2(straight.y, straight.x);
        if libm::sin(lies) <= room {
            return 0.0;
        }
        let flat = libm::asin(room.clamp(-1.0, 1.0));
        let ahead = wrap_angle(lies - PI / 2.0) < 0.0;
        let way = if ahead { flat } else { PI - flat };
        (wrap_angle(way - lies) * toes.up).clamp(-TOES_DOWN, TOES_UP)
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

    /// Bends the toes of the foot hold `index` to `bent`, their flesh with
    /// them, where the skeleton has them (`one_skeleton.rs`).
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
            let bent = self.floor_bends(&toes, foot.a, foot.b);
            self.move_fixed_end(toes.bone, toes.bent_to(toes.tip, bent));
            self.turn_toes_flesh(toes.bone, foot.b, toes.up * bent, true);
            self.foot_holds[index].toes = Some(FootToes { bent, ..toes });
        }
        self.begin_fixed_bones();
        self.place_fixed_bones();
        self.bone_pieces.clear();
        self.side_motion.clear();
        self.side_flesh.clear();
        self.loose_flesh.clear();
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
    use crate::simulation::many_falls::fighters_on;
    use crate::simulation::mover::Driven;

    /// The game's two fighters, out of each other's reach, no AI moving them.
    fn fighters() -> World {
        let mut world = fighters_on(&[], 1.2);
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
    /// toes, the heel up and the toes flat on the floor, bent as far as the foot is
    /// tipped; and as its heels rise the ball and the toes stay down, the toes bent
    /// further and within their range, whose end gives a hair, where a stiff foot
    /// tips up onto its tip. Raised highest, it is watched as the heels come up,
    /// over a second: no AI balances this fighter, and held there half a second more
    /// it topples forward, its hips 20 cm on, over the front of its rear foot. It
    /// rocks to and fro meanwhile, its weight now on the ball and now on the toes,
    /// so what bears it is told over all the time and not at one moment.
    #[test]
    fn the_toes_stay_flat_and_the_ball_down_as_the_heel_rises() {
        let stood = fighters();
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
        let stood = fighters();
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

    /// What pushes the toes pushes the whole foot: a push of a man's weight up
    /// and back on their flesh alone lifts the foot off the floor, the toes with
    /// it, their base at its ball and their length theirs. Hung on a joint, the
    /// light toes took such pushes alone and were torn off it (2026-12-05).
    #[test]
    fn a_push_on_the_toes_moves_the_foot() {
        let mut world = fighters();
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

    /// A foot that comes down fast on its toes holds together: thrown down onto
    /// the floor at 3 m/s from a body height's twentieth up, no part of either
    /// fighter moves faster than twice that, and nothing tears. The floor pushing
    /// the toes by one place round them after another, each push read before the
    /// foot had moved, threw the foot off at 70 m/s within two steps.
    #[test]
    fn a_foot_that_lands_fast_holds_together() {
        let mut world = fighters();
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

    /// A foot that breaks keeps its shape, its toes at its end and as long as
    /// they are, as he falls; it is broken once, whatever strikes it again.
    #[test]
    fn a_broken_foot_keeps_its_shape_and_its_toes() {
        let mut world = fighters();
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

    /// How tall a fighter is, in pixels.
    const STANDARD_FIGHTER: f64 = 561.6;

    /// Toes curled under as their foot comes down are bent up flat by the floor, not
    /// driven on down through the sole to the end of their range.
    #[test]
    fn toes_curled_under_come_up_as_the_foot_comes_down() {
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        let falls = std::mem::take(&mut world.materials.gravity);
        raise_body(&mut world, 0.05 * STANDARD_FIGHTER);
        let asked = |world: &mut World, toes: f64, steps: usize| {
            for _ in 0..steps {
                for body in &mut world.bodies {
                    if let Some(mover) = body.mover.as_mut() {
                        mover.driven = Some(Driven {
                            pose: Stance::WholeFeet.pose(),
                            turns: [0.0; 16],
                            toes: [toes; 2],
                            trunk: None,
                        });
                    }
                }
                world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            }
            [0, 1].map(|body| world.toes_bent(body).expect("their toes")[1].to_degrees())
        };
        for curled in asked(&mut world, -1.0, 30) {
            assert!(
                curled < -12.0,
                "asked to curl, they stand {curled:.0} degrees"
            );
        }
        world.materials.gravity = falls;
        for stands in asked(&mut world, 0.0, 40) {
            assert!(stands > 15.0, "come down, they stand {stands:.0} degrees");
        }
    }

    /// Two fighters on whole feet are built as each other's mirror images, their
    /// toes bent alike, and stand so, to the rounding, as the game's fighters do
    /// on any feet (`two_fighters_the_ai_moves_stand_as_mirror_images`).
    #[test]
    fn fighters_on_whole_feet_stand_as_mirror_images() {
        let mut world = fighters();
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

    /// The legs that carry a settling fighter's hips count both its feet as
    /// standing in its stance, its rear foot on its ball and toes with the heel
    /// up.
    #[test]
    fn both_feet_of_a_standing_fighter_stand() {
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        for _ in 0..30 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world.measure_bone_pieces();
        world.measure_feet();
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        for side in profile::Side::BOTH {
            assert!(
                world.planted_foot(0, &rig, side).is_some(),
                "the {side:?} foot of a standing fighter is off the floor"
            );
        }
    }

    /// A flat foot bears on its heel: the AI stands its fighter back on the
    /// lead one, and the floor bears its bone with a good part of his weight.
    /// Built with its heel's end of the bone to come down as low as its ball's
    /// (`FootHold::heel_rest`), it bore nothing there.
    #[test]
    fn a_flat_foot_bears_on_its_heel() {
        let mut world = fighters_on(&[], 1.2);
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

    /// Where a step takes more substeps than usual (`World::finer_substeps`),
    /// the floor's push on the toes is carried over as hard as it was, like
    /// every other push of the solver's: carried whole into a substep a quarter
    /// as long, it would push four times as hard.
    #[test]
    fn the_toes_push_is_as_hard_over_a_shorter_substep() {
        let mut world = fighters();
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
