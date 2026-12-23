//! Drawing between simulation steps. The simulation steps at a fixed 60 Hz,
//! but screens refresh at 120 Hz or more, where a body drawn only as each step
//! left it moves in visible jumps while the cursor glides. The app keeps where
//! everything was before the last step and draws the tissue, bones, and tool
//! that far between the two, which trails the simulation by less than a step.

use super::*;

/// Where the tissue, bones, and tool were at one moment.
#[derive(Clone, Debug, Default)]
pub struct MotionSnapshot {
    points: Vec<Vec2>,
    bones: Vec<(Vec2, Vec2)>,
    /// The tool's position, heading, and side, while it is in play.
    tool: Option<(Vec2, Vec2, Vec2)>,
}

impl World {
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
        if self.film.as_ref().is_some_and(|film| !film.is_empty()) {
            self.blend_filmed(earlier, alpha.clamp(0.0, 1.0), actual);
            return;
        }
        // The step a fist landed in is drawn at the moment it touched the
        // skin (`Materials::fist_lands_solved`): its blow parts fist and head
        // within milliseconds, where a real punch's contact lasts 20 to 30
        // ms (27 bare-fisted, Adamec et al. 2021) and a film at 60 frames a
        // second shows it; drawn at the step's end, half the punches that
        // touched never showed touching (2026-12-15, `print_landings_seen`).
        // A second fist's touch in the same step is drawn for the next one
        // (`World::impact_next`).
        if let Some(moment) = self.impact.take() {
            for (point, &at) in self.points.iter_mut().zip(&moment.points) {
                point.position = at;
            }
            for (bone, &(a, b)) in self.bones.iter_mut().zip(&moment.bones) {
                bone.a = a;
                bone.b = b;
            }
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

    /// Whether the last step had a fist touch the skin, whose moment
    /// [`World::blend_motion`] draws (`Materials::fist_lands_solved`).
    pub fn shows_impact(&self) -> bool {
        self.impact.is_some()
    }

    /// [`World::blend_motion`] on a world whose substeps are kept
    /// (`World::film_substeps`): from one kept moment to the next, the last
    /// of them the step's own end.
    fn blend_filmed(&mut self, earlier: &MotionSnapshot, alpha: f64, actual: &MotionSnapshot) {
        let film = self.film.take().unwrap_or_default();
        let mut before = (0.0, earlier);
        let mut after = (1.0, actual);
        for (share, moment) in &film {
            let end = *share >= 1.0;
            let moment = if end { actual } else { moment };
            if *share <= alpha {
                before = (*share, moment);
            } else {
                after = (*share, moment);
                break;
            }
        }
        let span: f64 = after.0 - before.0;
        let t = if span > 0.0 { (alpha - before.0) / span } else { 1.0 };
        for (index, point) in self.points.iter_mut().enumerate() {
            if let (Some(&from), Some(&to)) = (before.1.points.get(index), after.1.points.get(index)) {
                point.position = lerp(from, to, t);
            }
        }
        for (index, bone) in self.bones.iter_mut().enumerate() {
            if let (Some(from), Some(to)) = (before.1.bones.get(index), after.1.bones.get(index)) {
                bone.a = lerp(from.0, to.0, t);
                bone.b = lerp(from.1, to.1, t);
            }
        }
        self.film = Some(film);
    }

    /// Puts the tissue, bones, and tool back where [`World::blend_motion`]
    /// found them.
    pub fn restore_motion(&mut self, actual: &MotionSnapshot) {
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
        let mut world = create_layered_body(width, 720.0, Materials::default());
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

    #[test]
    fn blending_draws_between_steps_and_restores_the_world() {
        let (width, height) = (1280.0, 720.0);
        let mut world = create_layered_body(width, height, Materials::default());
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
