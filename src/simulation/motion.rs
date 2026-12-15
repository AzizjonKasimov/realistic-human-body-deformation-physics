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
        // The step a fist landed in is drawn at the moment it touched the
        // skin (`Materials::fist_lands_solved`): its blow parts fist and head
        // within milliseconds, where a real punch's contact lasts 20 to 30
        // ms (27 bare-fisted, Adamec et al. 2021) and a film at 60 frames a
        // second shows it; drawn at the step's end, half the punches that
        // touched never showed touching (2026-12-15, `print_landings_seen`).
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
