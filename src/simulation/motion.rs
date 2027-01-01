//! Drawing between simulation steps. The simulation steps at a fixed 60 Hz,
//! but screens refresh at 120 Hz or more, where a body drawn only as each step
//! left it moves in visible jumps while the cursor glides. The app keeps where
//! everything was before the last step and draws the tissue, bones, and tool
//! that far between the two, which trails the simulation by less than a step.
//!
//! Slow motion needs more than the two: a fist's contact is over within a
//! step, and a straight line from one step's end to the next's misses it. So a
//! world can keep where everything stood through its last step (`MotionPath`)
//! and be drawn along the way it really went.

use super::*;

/// Where the tissue, bones, and tool were at one moment.
#[derive(Clone, Debug, Default)]
pub struct MotionSnapshot {
    points: Vec<Vec2>,
    bones: Vec<(Vec2, Vec2)>,
    /// The tool's position, heading, and side, while it is in play.
    tool: Option<(Vec2, Vec2, Vec2)>,
    /// Where each drop of blood is and was a step before, where drawing moves
    /// them ([`World::blend_motion_along`]).
    drops: Vec<(Vec2, Vec2)>,
}

/// Where the tissue and bones stood through one step: at the end of each of
/// its substeps but the last, which the world itself holds, and as each fist
/// that landed in it touched the skin.
#[derive(Clone, Debug, Default)]
pub(super) struct MotionPath {
    /// Each moment's share of the step, in order. Only the first `kept` are
    /// the last step's; the others wait to be filled again.
    moments: Vec<(f64, MotionSnapshot)>,
    kept: usize,
}

impl MotionPath {
    /// The next moment, `share` of the way through the step, to be filled.
    fn next(&mut self, share: f64) -> &mut MotionSnapshot {
        if self.kept == self.moments.len() {
            self.moments.push(Default::default());
        }
        let (at, moment) = &mut self.moments[self.kept];
        *at = share;
        self.kept += 1;
        moment
    }

    /// The last moment by `alpha` of the way through the step and the first
    /// after it, where it has them.
    fn around(&self, alpha: f64) -> [Option<&(f64, MotionSnapshot)>; 2] {
        let kept = &self.moments[..self.kept];
        let after = kept.partition_point(|(at, _)| *at <= alpha);
        [
            after.checked_sub(1).map(|before| &kept[before]),
            kept.get(after),
        ]
    }
}

/// How much of the way a drop of blood goes in a step it smears along, drawn
/// in slow motion, where a frame shows only a part of a step.
const SLOW_SMEAR: f64 = 0.25;

impl World {
    /// Keeps, from the next step on, where everything stands through each step
    /// ([`World::blend_motion_along`]), or keeps it no longer. What a step does
    /// is the same either way.
    pub fn keep_path(&mut self, keep: bool) {
        if keep != self.path.is_some() {
            self.path = keep.then(Box::default);
        }
    }

    /// Begins a new step's path, if one is kept.
    pub(super) fn begin_path(&mut self) {
        if let Some(path) = &mut self.path {
            path.kept = 0;
        }
    }

    /// Adds where everything stands now to the path kept of this step, `share`
    /// of the way through it.
    pub(super) fn add_to_path(&mut self, share: f64) {
        if let Some(mut path) = self.path.take() {
            self.capture_motion(path.next(share));
            self.path = Some(path);
        }
    }

    /// Adds `moment` to the path kept of this step, `share` of the way through
    /// it.
    pub(super) fn add_moment_to_path(&mut self, share: f64, moment: &MotionSnapshot) {
        if let Some(path) = &mut self.path {
            path.next(share).clone_from(moment);
        }
    }

    /// Records where the tissue, bones, and tool are now.
    pub fn capture_motion(&self, snapshot: &mut MotionSnapshot) {
        snapshot.points.clear();
        snapshot
            .points
            .extend(self.points.iter().map(|point| point.position));
        snapshot.bones.clear();
        snapshot
            .bones
            .extend(self.bones.iter().map(|bone| (bone.a, bone.b)));
        snapshot.tool = self
            .current_tool_pose()
            .map(|pose| (pose.center, pose.heading, pose.side));
        snapshot.drops.clear();
    }

    /// Has the step's frame show `moment`, as a fist or a foot touched the other fighter
    /// ([`World::blend_motion`]); a second one's in the same step is the next step's frame.
    pub(super) fn show_touch(&mut self, moment: MotionSnapshot) {
        if self.impact.is_none() {
            self.impact = Some(moment);
        } else {
            self.impact_next = Some(moment);
        }
    }

    /// Records where the tissue and bones stood `share` of the way through
    /// the substep just solved, between where it began (`previous`) and
    /// where it ended, and the tool where it is now.
    pub(super) fn capture_motion_within_substep(&self, share: f64, snapshot: &mut MotionSnapshot) {
        self.capture_motion(snapshot);
        for (at, point) in snapshot.points.iter_mut().zip(&self.points) {
            *at = lerp(point.previous, point.position, share);
        }
        for (at, bone) in snapshot.bones.iter_mut().zip(&self.bones) {
            *at = (
                lerp(bone.previous_a, bone.a, share),
                lerp(bone.previous_b, bone.b, share),
            );
        }
    }

    /// Moves the tissue, bones, and tool back toward where they were in
    /// `earlier`, leaving them `alpha` of the way from there to where they
    /// are, so they can be drawn between two steps. Where they really are goes
    /// into `actual`; [`World::restore_motion`] puts them back before the next
    /// step. Anything new since `earlier`, such as a fresh bone fragment,
    /// stays where it is.
    pub fn blend_motion(
        &mut self,
        earlier: &MotionSnapshot,
        alpha: f64,
        actual: &mut MotionSnapshot,
    ) {
        self.capture_motion(actual);
        // The step a fist landed in is drawn at the moment it touched the
        // skin (`World::impact`): its blow parts fist and head
        // within milliseconds, where a real punch's contact lasts 20 to 30
        // ms (27 bare-fisted, Adamec et al. 2021) and a film at 60 frames a
        // second shows it; drawn at the step's end, half the punches that
        // touched never showed touching (2026-12-15, `print_landings_seen`).
        // A second fist's touch in the same step is drawn for the next one
        // (`World::impact_next`).
        if let Some(moment) = self.impact.take() {
            self.place(&moment);
            self.impact = Some(moment);
            return;
        }
        let alpha = alpha.clamp(0.0, 1.0);
        for (point, &before) in self.points.iter_mut().zip(&earlier.points) {
            point.position = lerp(before, point.position, alpha);
        }
        for (bone, &(before_a, before_b)) in self.bones.iter_mut().zip(&earlier.bones) {
            bone.a = lerp(before_a, bone.a, alpha);
            bone.b = lerp(before_b, bone.b, alpha);
        }
        if let (Some((position, heading, side)), true) = (earlier.tool, self.tool.present) {
            self.tool.position = lerp(position, self.tool.position, alpha);
            self.tool.heading =
                normalized(lerp(heading, self.tool.heading, alpha), self.tool.heading);
            self.tool.side = normalized(lerp(side, self.tool.side, alpha), self.tool.side);
        }
    }

    /// Moves the tissue and bones to where they were at `moment`.
    fn place(&mut self, moment: &MotionSnapshot) {
        for (point, &at) in self.points.iter_mut().zip(&moment.points) {
            point.position = at;
        }
        for (bone, &(a, b)) in self.bones.iter_mut().zip(&moment.bones) {
            bone.a = a;
            bone.b = b;
        }
    }

    /// Where everything was as the first fist or foot to land in the last step
    /// touched, which that step is drawn as ([`World::blend_motion`]): for
    /// holding the picture there while the world goes on ([`World::show`]).
    /// Every blow of [`World::landed_punches`] has one, in its step or the next.
    pub fn touch(&self) -> Option<&MotionSnapshot> {
        self.impact.as_ref()
    }

    /// Moves the tissue and bones to where they were at `moment`, to be drawn;
    /// where they really are goes into `actual`, as in
    /// [`World::blend_motion`].
    pub fn show(&mut self, moment: &MotionSnapshot, actual: &mut MotionSnapshot) {
        self.capture_motion(actual);
        self.place(moment);
    }

    /// Moves the tissue, the bones, and the blood in the air to where they were
    /// `alpha` of the way through the last step, along the way they really went
    /// through it, so that it can be drawn slowly: a fist coming in, touching,
    /// and driving on, each where it was, instead of its touch alone
    /// ([`World::blend_motion`]). `earlier` is where they were as the step
    /// began, and where they really are goes into `actual`, as there. A world
    /// that kept no path of the step is drawn as there too.
    pub fn blend_motion_along(
        &mut self,
        earlier: &MotionSnapshot,
        alpha: f64,
        actual: &mut MotionSnapshot,
    ) {
        let Some(path) = self.path.take_if(|path| path.kept > 0) else {
            self.blend_motion(earlier, alpha, actual);
            return;
        };
        self.capture_motion(actual);
        actual.drops.extend(
            self.fluids
                .iter()
                .map(|fluid| (fluid.position, fluid.previous)),
        );
        let alpha = alpha.clamp(0.0, 1.0);
        let [before, after] = path.around(alpha);
        let (from, before) = before.map_or((0.0, earlier), |(at, moment)| (*at, moment));
        let (to, after) = after.map_or((1.0, &*actual), |(at, moment)| (*at, moment));
        let share = if to - from > EPSILON {
            (alpha - from) / (to - from)
        } else {
            1.0
        };
        for (point, (&p, &q)) in self
            .points
            .iter_mut()
            .zip(before.points.iter().zip(&after.points))
        {
            point.position = lerp(p, q, share);
        }
        for (bone, (&p, &q)) in self
            .bones
            .iter_mut()
            .zip(before.bones.iter().zip(&after.bones))
        {
            bone.a = lerp(p.0, q.0, share);
            bone.b = lerp(p.1, q.1, share);
        }
        for drop in self.fluids.iter_mut().filter(|drop| drop.on_skin.is_none()) {
            let travel = subtract(drop.position, drop.previous);
            drop.position = lerp(drop.previous, drop.position, alpha);
            drop.previous = subtract(drop.position, scale(travel, SLOW_SMEAR));
        }
        self.path = Some(path);
    }

    /// Whether the last step had a fist touch the skin, whose moment
    /// [`World::blend_motion`] draws.
    pub fn shows_impact(&self) -> bool {
        self.impact.is_some()
    }

    /// Puts the tissue, bones, and tool back where [`World::blend_motion`]
    /// found them, and the blood where [`World::blend_motion_along`] did.
    pub fn restore_motion(&mut self, actual: &MotionSnapshot) {
        for (drop, &(position, previous)) in self.fluids.iter_mut().zip(&actual.drops) {
            drop.position = position;
            drop.previous = previous;
        }
        for (point, &position) in self.points.iter_mut().zip(&actual.points) {
            point.position = position;
        }
        for (bone, &(a, b)) in self.bones.iter_mut().zip(&actual.bones) {
            bone.a = a;
            bone.b = b;
        }
        if let (Some((position, heading, side)), true) = (actual.tool, self.tool.present) {
            self.tool.position = position;
            self.tool.heading = heading;
            self.tool.side = side;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// When two fists touch in one step, the first touch is that step's frame
    /// and the other's the next step's; then the frames go on as before, and
    /// the world itself is never moved by them.
    #[test]
    fn a_second_fists_touch_is_the_next_frame() {
        let width = 1280.0;
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        let still = InputState::default();
        world.step(dt, &still, width);
        let mut moments = [MotionSnapshot::default(), MotionSnapshot::default()];
        for (moment, shift) in moments.iter_mut().zip([5.0, 9.0]) {
            world.capture_motion(moment);
            moment.points[0].x += shift;
        }
        let shown = moments.clone().map(|moment| moment.points[0].x);
        let [first, second] = moments;
        (world.impact, world.impact_next) = (Some(first), Some(second));
        for (frame, wanted) in [Some(shown[0]), Some(shown[1]), None]
            .into_iter()
            .enumerate()
        {
            let mut earlier = MotionSnapshot::default();
            world.capture_motion(&mut earlier);
            if frame > 0 {
                world.step(dt, &still, width);
            }
            assert_eq!(world.shows_impact(), wanted.is_some(), "frame {frame}");
            let real = world.points[0].position;
            let mut actual = MotionSnapshot::default();
            world.blend_motion(&earlier, 1.0, &mut actual);
            let drawn = world.points[0].position.x;
            assert_eq!(drawn, wanted.unwrap_or(real.x), "frame {frame}");
            world.restore_motion(&actual);
            assert_eq!(world.points[0].position.x, real.x, "frame {frame}");
        }
    }

    /// How a test draws a fight.
    #[derive(Clone, Copy, PartialEq)]
    enum Drawn {
        Never,
        BetweenSteps,
        AlongItsPath,
    }

    /// A fight drawn between its steps, as the game draws every fight, or along
    /// the way it went through them, as it draws slow motion, goes as one never
    /// drawn, to the last bit: the skeletons that move the fighters keep a place
    /// of their own for every bone (`one_skeleton.rs`). Drawn along its path at
    /// the moment a fist touched, everything is where it was then, and a moment
    /// before and after it no farther off than it moves in that time.
    #[test]
    fn a_fight_drawn_between_its_steps_goes_as_one_never_drawn() {
        let width = crate::scenarios::SCENARIO_WIDTH;
        let mut touches = 0;
        let ways = [Drawn::BetweenSteps, Drawn::AlongItsPath, Drawn::Never];
        let mut fights = ways.map(|drawn| {
            let mut world = many_falls::fighters_on(&[], 0.6);
            world.keep_path(drawn == Drawn::AlongItsPath);
            (drawn, world, MotionSnapshot::default())
        });
        for (drawn, world, earlier) in &mut fights {
            let mut moves = side_fights::RandomMoves::new(5);
            let dt = world.materials.fixed_dt;
            for step in 0..200 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.capture_motion(earlier);
                world.step(dt, &input, width);
                let mut actual = MotionSnapshot::default();
                let alpha = f64::from(step % 4) / 4.0;
                match drawn {
                    Drawn::Never => {}
                    Drawn::BetweenSteps => {
                        world.blend_motion(earlier, alpha, &mut actual);
                        world.restore_motion(&actual);
                    }
                    Drawn::AlongItsPath => {
                        world.blend_motion_along(earlier, alpha, &mut actual);
                        world.restore_motion(&actual);
                        if let (Some(moment), [punch]) = (&world.impact, world.landed_punches()) {
                            let (moment, at) = (moment.clone(), punch.at);
                            let mut seen = [MotionSnapshot::default(), MotionSnapshot::default()];
                            for (seen, at) in seen.iter_mut().zip([at, at - 0.01]) {
                                world.blend_motion_along(earlier, at, &mut actual);
                                world.capture_motion(seen);
                                world.restore_motion(&actual);
                            }
                            let farthest = |seen: &MotionSnapshot| {
                                let points = seen.points.iter().zip(&moment.points);
                                points.map(|(&p, &q)| distance(p, q)).fold(0.0, f64::max)
                            };
                            let [touching, before] = seen.map(|seen| farthest(&seen));
                            assert!(
                                touching < 1.0e-6,
                                "step {step}: {touching} px off the touch"
                            );
                            assert!(before < 2.0, "step {step}: {before} px a moment before it");
                            touches += 1;
                        }
                    }
                }
            }
        }
        let [between, along, never] = fights.map(|(_, world, _)| crate::inspect::digest(&world));
        assert_eq!(between, never);
        assert_eq!(along, never);
        assert!(touches > 0, "no fist landed in the fight");
    }

    #[test]
    fn blending_draws_between_steps_and_restores_the_world() {
        let width = 1280.0;
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        let hand = InputState {
            active: true,
            x: 300.0,
            y: 300.0,
            ..InputState::default()
        };
        world.step(dt, &hand, width);
        let mut earlier = MotionSnapshot::default();
        world.capture_motion(&mut earlier);
        world.step(dt, &InputState { x: 360.0, ..hand }, width);
        let tissue: Vec<Vec2> = world.points.iter().map(|point| point.position).collect();
        let tool = world.tool.position;
        let tool_before = earlier.tool.expect("the tool is in play").0;

        let mut actual = MotionSnapshot::default();
        world.blend_motion(&earlier, 0.5, &mut actual);
        let halfway = world.tool.position;
        assert!((halfway.x - (tool_before.x + tool.x) * 0.5).abs() < 1.0e-9);
        assert!(
            tool.x > tool_before.x,
            "the tool should have moved toward the hand"
        );

        world.restore_motion(&actual);
        assert_eq!(world.tool.position.x, tool.x);
        for (point, position) in world.points.iter().zip(&tissue) {
            assert_eq!(point.position.x, position.x);
            assert_eq!(point.position.y, position.y);
        }
    }
}
