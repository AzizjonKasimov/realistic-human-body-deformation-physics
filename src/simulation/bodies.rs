//! Several bodies in one world. A fight puts two side-view fighters in the
//! same world (`create_side_fighters`), each standing in its own place at the
//! same size: their flesh and bones lie in the world's one set of lists, so
//! the solver and the blows treat them alike, and each point and bone is
//! marked with the body it belongs to. What is a body's own beyond its flesh
//! and bones (its blood, its limbs that hang, the punches its arms throw, and
//! the bones it has broken) lies in its [`BodyState`].
//!
//! A second fighter is the first's exact mirror image ([`World::mirrored`]),
//! point for point and bone for bone, so the solver takes the two in the
//! same order, mirrored: a blow from either fighter on the other is solved
//! as the mirror image of the same blow the other way, and the fight is fair
//! however a body solved one piece after another leans at rest.

use super::*;

/// What the world keeps of each body besides its flesh and bones.
#[derive(Clone, Debug)]
pub struct BodyState {
    /// The blood it has left, in the units of `Materials::blood_volume_capacity`.
    pub(super) blood_volume: f64,
    /// Which limbs hang from a broken bone, their muscles let go, in the
    /// order of [`Limb::index`].
    pub(super) limp_limbs: [bool; 4],
    /// Whether it was built as another body's mirror image
    /// ([`World::mirrored`]), so what was taken on a bone's left as the
    /// body was tuned is taken on its right.
    pub(super) mirrored: bool,
    /// How many of its bones of each part have broken, by
    /// [`BonePart::index`]; `Stats` counts every body's together.
    pub fractures: [i32; BONE_PARTS],
    /// How many of its skin's fibers have torn or been cut; `Stats` counts
    /// every body's together.
    pub skin_tears: i32,
    /// Its bones and joints by name, if it is a side-view fighter
    /// (`fighter.rs`); `None` for a body a test puts together.
    pub(super) fighter: Option<super::fighter::Rig>,
    /// Its muscles, if it is a side-view fighter (`firm_muscles.rs`).
    pub(super) muscles: Vec<super::firm_muscles::Muscle>,
    /// What moves a side-view fighter (`mover.rs`).
    pub(super) mover: Option<super::mover::Mover>,
    /// How a side-view fighter's head has turned, and whether a blow has
    /// knocked it out (`knockout.rs`).
    pub(super) head: super::knockout::HeadSpin,
    /// What moves a side-view fighter by the movement AI, if it does
    /// (`ai_fighters.rs`).
    pub(super) ai: Option<super::ai_fighters::AiMover>,
    /// What blows to its head have done short of a knockout, if a side-view
    /// fighter (`rocked.rs`).
    pub(super) rocked: super::rocked::Rocked,
    /// Whether a blow has cracked its skull, if a side-view fighter
    /// (`World::crack_skull`).
    pub(super) skull_cracked: bool,
    /// Where each part of the fighter a lone one boxes stands, in its own
    /// frame (`fighter::create_lone_boxer`): nobody is there.
    pub(super) shadow: Option<super::one_ai::BodyPlaces>,
}

impl BodyState {
    pub(super) fn new(materials: &Materials) -> Self {
        Self {
            blood_volume: materials.blood_volume_capacity.max(0.0),
            limp_limbs: [false; 4],
            mirrored: false,
            fractures: [0; BONE_PARTS],
            skin_tears: 0,
            fighter: None,
            muscles: Vec::new(),
            mover: None,
            head: Default::default(),
            ai: None,
            rocked: Default::default(),
            skull_cracked: false,
            shadow: None,
        }
    }
}

/// An index into one of the world's lists, moved past the `offset` entries
/// already there, unless it is the list's "none" sentinel.
fn moved(index: usize, offset: usize, missing: usize) -> usize {
    if index == missing {
        index
    } else {
        index + offset
    }
}

impl World {
    /// How many bodies the world holds.
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// What body `body` has broken, bled, and let hang.
    pub fn body_state(&self, body: usize) -> Option<&BodyState> {
        self.bodies.get(body)
    }

    /// The body point `index` belongs to.
    pub(super) fn point_body(&self, index: usize) -> usize {
        self.points
            .get(index)
            .map_or(0, |point| point.body as usize)
    }

    /// The body bone `index` belongs to.
    pub(super) fn bone_body(&self, index: usize) -> usize {
        self.bones.get(index).map_or(0, |bone| bone.body as usize)
    }

    /// Where the two ends of a whole bone lay as its body was built, however
    /// many pieces it has broken into since: its first piece keeps the one
    /// and its last piece the other. The first bone of that `part` in that
    /// `sheet` of body `body`'s flesh, of a back's vertebrae the lowest; none
    /// where there is none.
    pub fn bone_as_built(&self, body: u8, sheet: u8, part: BonePart) -> Option<(Vec2, Vec2)> {
        let of_it = |bone: &&BoneSegment| {
            bone.body == body && bone.sheet == sheet && bone.part == part && !bone.splinter
        };
        // The pieces of one bone share its measure of the flesh over it.
        let cover = self.bones.iter().find(of_it)?.cover;
        let pieces = || {
            self.bones
                .iter()
                .filter(of_it)
                .filter(|piece| piece.cover == cover)
        };
        let first = pieces().min_by(|a, b| a.cover_from.total_cmp(&b.cover_from))?;
        let last = pieces().max_by(|a, b| a.cover_to.total_cmp(&b.cover_to))?;
        Some((first.home_a, last.home_b))
    }

    /// Where body `body`'s midline lies across the world: where its spine
    /// was built.
    pub(super) fn midline_of(&self, body: usize) -> Option<f64> {
        // A side-view fighter moves about: where its hips are now.
        if let Some(rig) = self
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
        {
            let pelvis = self.bones.get(rig.pelvis)?;
            return Some((pelvis.a.x + pelvis.b.x) * 0.5);
        }
        self.bones
            .iter()
            .find(|bone| bone.kind == BoneKind::Spine && bone.body as usize == body)
            .map(|spine| (spine.home_a.x + spine.home_b.x) * 0.5)
    }

    /// The body whose flesh lies nearest `at`.
    pub(super) fn body_near(&self, at: Vec2) -> usize {
        if self.bodies.len() < 2 {
            return 0;
        }
        self.points
            .iter()
            .map(|point| (distance_sq(point.position, at), point.body as usize))
            .min_by(|p, q| p.0.total_cmp(&q.0))
            .map_or(0, |(_, body)| body)
    }

    /// The body joint `joint` belongs to: its bones'.
    pub(super) fn joint_body(&self, joint: &BoneJoint) -> usize {
        self.bone_body(joint.a)
    }

    /// The bodies of `other`, a world of their own, added to this one, each
    /// after the bodies already here: their flesh, bones, and everything
    /// joining them, moved to follow what is already in the world's lists.
    /// Returns the index the first of them takes. Both must be at rest, as
    /// built: blood out of the body, open wounds, and a tool in play are not
    /// carried over.
    pub fn add_body(&mut self, other: World) -> usize {
        debug_assert!(
            other.wounds.is_empty() && other.fluids.is_empty() && other.blood_trails.is_empty(),
            "only a body at rest can be added to a world"
        );
        let first = self.bodies.len();
        let points = self.points.len();
        let springs = self.springs.len();
        let triangles = self.triangles.len();
        let bones = self.bones.len();
        let covers = self.bone_covers.len();
        let joints = self.bone_joints.len();
        let (ties, areas) = (self.attachments.len(), self.areas.len());
        let before = one_skeleton::Before {
            bodies: first,
            bones,
            joints,
            shoulders: self.shoulders.len(),
            foot_holds: self.foot_holds.len(),
        };
        // How firm each body's muscles have its fibers and triangles goes on, index for
        // index, and where they are kept to: left out, a fight's second fighter began
        // it with softer muscles than the first.
        for (ours, theirs, before) in [
            (&mut self.firm_springs, other.firm_springs, springs),
            (&mut self.firm_areas, other.firm_areas, areas),
        ] {
            if !(ours.is_empty() && theirs.is_empty()) {
                ours.resize(before, Default::default());
                ours.extend(theirs);
            }
        }
        self.flesh_places.extend(other.flesh_places);
        let point = |index: usize| moved(index, points, MISSING_POINT);
        let spring = |index: usize| moved(index, springs, MISSING_SPRING);
        let bone = |index: usize| moved(index, bones, MISSING_BONE);
        let anchor = |index: usize| moved(index, points, MISSING_ANCHOR);
        for mut added in other.points {
            added.ghost_of = point(added.ghost_of);
            added.body += first as u8;
            self.points.push(added);
        }
        for mut hold in other.point_holds {
            hold.posture.bones = hold.posture.bones.map(bone);
            self.point_holds.push(hold);
        }
        for mut added in other.springs {
            (added.a, added.b) = (point(added.a), point(added.b));
            self.springs.push(added);
        }
        for mut wear in other.spring_wear {
            wear.twin = spring(wear.twin);
            self.spring_wear.push(wear);
        }
        for mut area in other.areas {
            (area.a, area.b, area.c) = (point(area.a), point(area.b), point(area.c));
            (area.edge_ab, area.edge_bc, area.edge_ca) = (
                spring(area.edge_ab),
                spring(area.edge_bc),
                spring(area.edge_ca),
            );
            self.areas.push(area);
        }
        for mut tie in other.attachments {
            (tie.skin_point, tie.muscle_point) = (point(tie.skin_point), point(tie.muscle_point));
            self.attachments.push(tie);
        }
        for mut triangle in other.triangles {
            (triangle.a, triangle.b, triangle.c) =
                (point(triangle.a), point(triangle.b), point(triangle.c));
            (triangle.edge_ab, triangle.edge_bc, triangle.edge_ca) = (
                spring(triangle.edge_ab),
                spring(triangle.edge_bc),
                spring(triangle.edge_ca),
            );
            if let Some(cut) = &mut triangle.cut {
                cut.partner += triangles;
            }
            self.triangles.push(triangle);
        }
        let fixed = self.fixed_bones.len() as u16;
        self.fixed_bones.extend(
            other
                .fixed_bones
                .into_iter()
                .map(|fixed| fixed.moved(bones, joints)),
        );
        for mut added in other.bones {
            added.cover = moved(added.cover, covers, MISSING_COVER);
            added.body += first as u8;
            if added.fixed > 0 {
                added.fixed += fixed;
            }
            self.bones.push(added);
        }
        self.take_bone_shapes(
            &other.bone_shapes,
            &other.bony_flesh,
            &other.skin_on_bone,
            &other.throat,
            points,
            bones,
        );
        self.bone_covers.extend(other.bone_covers);
        for mut tie in other.bone_attachments {
            (tie.point, tie.bone) = (point(tie.point), bone(tie.bone));
            self.bone_attachments.push(tie);
        }
        for mut joint in other.bone_joints {
            (joint.a, joint.b) = (bone(joint.a), bone(joint.b));
            self.bone_joints.push(joint);
        }
        self.front_walls.extend(
            other
                .front_walls
                .into_iter()
                .map(|wall| wall.moved(points, springs, bones)),
        );
        for mut sleeve in other.sleeves {
            (sleeve.joint, sleeve.point) = (sleeve.joint + joints, point(sleeve.point));
            self.sleeves.push(sleeve);
        }
        for mut vessel in other.vessels {
            (vessel.anchor_a, vessel.anchor_b) = (anchor(vessel.anchor_a), anchor(vessel.anchor_b));
            self.vessels.push(vessel);
        }
        for mut organ in other.organs {
            organ.anchor_point = anchor(organ.anchor_point);
            if let Some(on) = &mut organ.on {
                on.bone = bone(on.bone);
            }
            self.organs.push(organ);
        }
        for mut outline in other.outlines {
            outline.move_indices(points, springs);
            self.outlines.push(outline);
        }
        for mut hold in other.hip_holds {
            hold.bone = bone(hold.bone);
            self.hip_holds.push(hold);
        }
        for mut hold in other.foot_holds {
            hold.bone = bone(hold.bone);
            if let Some(toes) = &mut hold.toes {
                toes.bone = bone(toes.bone);
            }
            self.foot_holds.push(hold);
        }
        for mut end in other.bony_ends {
            end.bone = bone(end.bone);
            self.bony_ends.push(end);
        }
        self.open_skin
            .extend(other.open_skin.into_iter().map(spring));
        self.flesh.extend(other.flesh);
        for mut shoulders in other.shoulders {
            shoulders.move_indices(first, points, bones, joints);
            shoulders.move_tissue(springs, ties, areas);
            self.shoulders.push(shoulders);
        }
        for mut state in other.bodies {
            if let Some(rig) = &mut state.fighter {
                rig.move_indices(bones, joints);
            }
            for muscle in &mut state.muscles {
                muscle.move_indices(bones);
            }
            self.bodies.push(state);
        }
        self.join_skeletons(other.one_skeleton, &before);
        self.topology_version += 1;
        first
    }

    /// This world mirrored left to right about `middle`, across the world:
    /// every point and bone where its mirror image lies, moving as its
    /// mirror image moves, and everything that holds the body together
    /// turned to match, in the same order. Played the mirror image of any
    /// play, it plays the mirror image of what this world does, up to how
    /// differently the same numbers round on the other side (`strike_scenarios
    /// --twin mirrored-body`).
    pub fn mirrored(&self, middle: f64) -> World {
        let mut world = self.clone();
        let place = |at: Vec2| Vec2 {
            x: 2.0 * middle - at.x,
            y: at.y,
        };
        let motion = |by: Vec2| Vec2 { x: -by.x, y: by.y };
        for point in &mut world.points {
            point.position = place(point.position);
            point.previous = place(point.previous);
            point.home = place(point.home);
        }
        for state in &mut world.bodies {
            state.mirrored = !state.mirrored;
            state.head.mirror();
            if let Some(rig) = &mut state.fighter {
                rig.mirror(middle);
            }
            for muscle in &mut state.muscles {
                muscle.mirror(middle);
            }
        }
        for at in &mut world.flesh_places {
            *at = place(*at);
        }
        for area in &mut world.firm_areas {
            area.mirror();
        }
        // What is measured across a bone, a quarter turn counterclockwise
        // from it, turns the other way in the mirror; so do angles and turns.
        world.mirror_bone_shapes();
        world.mirror_skin_on_bone();
        for hold in &mut world.point_holds {
            hold.posture.sigma = hold.posture.sigma.map(|sigma| -sigma);
            hold.posture_impulse = motion(hold.posture_impulse);
            hold.wrap = motion(hold.wrap);
            hold.of_muscle.mirror();
        }
        for area in &mut world.areas {
            area.rest_area = -area.rest_area;
            area.impulse = -area.impulse;
        }
        for bone in &mut world.bones {
            for at in [
                &mut bone.a,
                &mut bone.b,
                &mut bone.previous_a,
                &mut bone.previous_b,
                &mut bone.home_a,
                &mut bone.home_b,
            ] {
                *at = place(*at);
            }
            bone.break_normal = motion(bone.break_normal);
            bone.flesh_round = super::clash::mirrored_flesh(bone.flesh_round);
            bone.broken_start_normal = motion(bone.broken_start_normal);
            bone.broken_end_normal = motion(bone.broken_end_normal);
            bone.angular_velocity = -bone.angular_velocity;
        }
        for cover in &mut world.bone_covers {
            cover.mirror();
        }
        for fixed in &mut world.fixed_bones {
            *fixed = fixed.mirrored();
        }
        for shoulders in &mut world.shoulders {
            shoulders.mirror();
        }
        for wall in &mut world.front_walls {
            wall.mirror();
        }
        for tie in &mut world.bone_attachments {
            tie.offset = motion(tie.offset);
            tie.across = -tie.across;
            tie.impulse = motion(tie.impulse);
        }
        for joint in &mut world.bone_joints {
            joint.seat.y = -joint.seat.y;
            joint.seat_speed.y = -joint.seat_speed.y;
            joint.hold.y = -joint.hold.y;
            joint.rest_angle = -joint.rest_angle;
            (joint.min_angle, joint.max_angle) = (-joint.max_angle, -joint.min_angle);
            joint.post_fracture_rest_angle = -joint.post_fracture_rest_angle;
            joint.hold_impulse = motion(joint.hold_impulse);
            joint.angular_impulse = -joint.angular_impulse;
            joint.drive.aim = -joint.drive.aim;
            joint.drive.swing = -joint.drive.swing;
            joint.drive.swing_speed = -joint.drive.swing_speed;
            joint.drive_impulse = -joint.drive_impulse;
            // Mirrored, the muscles that turned the joint each way turn it
            // the other way in the window's angles.
            joint.drive.muscles.swap(0, 1);
            joint.drive.activation.swap(0, 1);
            joint.drive.wanted = -joint.drive.wanted;
            if let Some(each_way) = &mut joint.drive.each_way {
                each_way.swap(0, 1);
            }
        }
        for vessel in &mut world.vessels {
            (vessel.a, vessel.b) = (place(vessel.a), place(vessel.b));
            (vessel.offset_a, vessel.offset_b) = (motion(vessel.offset_a), motion(vessel.offset_b));
        }
        for organ in &mut world.organs {
            organ.center = place(organ.center);
            organ.upright = motion(organ.upright);
            if let Some(on) = &mut organ.on {
                on.place.1 = -on.place.1;
            }
        }
        for outline in &mut world.outlines {
            outline.mirror();
        }
        for hold in &mut world.hip_holds {
            hold.home = place(hold.home);
            hold.impulse = motion(hold.impulse);
            hold.offset = motion(hold.offset);
            hold.speed = motion(hold.speed);
            hold.from_ankles = hold.from_ankles.map(motion);
            // A mirror image turns the other way.
            hold.tilt_impulse = -hold.tilt_impulse;
        }
        for hold in &mut world.foot_holds {
            hold.planted = hold.planted.map(place);
            hold.impulse = hold.impulse.map(motion);
            if let Some(toes) = &mut hold.toes {
                toes.planted = place(Vec2 {
                    x: toes.planted,
                    y: 0.0,
                })
                .x;
                toes.impulse = motion(toes.impulse);
                toes.mirror();
            }
        }
        for end in &mut world.bony_ends {
            end.stands = end.stands.map(|x| place(Vec2 { x, y: 0.0 }).x);
            end.impulse = motion(end.impulse);
        }
        world.mirror_skeletons(middle);
        world
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far, at most, any point of `other` is from where `place` puts the same point
    /// of `world`, in pixels.
    fn farthest_apart(world: &World, other: &World, place: impl Fn(Vec2) -> Vec2) -> f64 {
        let pairs = world.points.iter().zip(&other.points);
        pairs
            .map(|(a, b)| distance(place(a.position), b.position))
            .fold(0.0, f64::max)
    }

    /// A boxer moved across the world, and his mirror image, are the same body: on his
    /// skeleton and told to punch, each does what he does, to the rounding. Before
    /// 2026-12-27 his skeleton stayed where it was, and tore him apart; his muscles
    /// took the move for a jolt of their bones; and in the mirror working flesh pulled
    /// itself inside out for a step, by 25 px, and each joint's muscles began it
    /// switched on the wrong way round.
    #[test]
    fn a_boxer_moved_or_mirrored_plays_the_same() {
        let dt = Materials::default().fixed_dt;
        let (wide, by) = (crate::scenarios::SCENARIO_WIDTH, 208.0);
        let mut world = create_lone_boxer(Materials::default());
        let mut image = world.mirrored(0.5 * wide);
        let mut moved = world.clone();
        moved.move_across(by);
        for step in 0..70 {
            let mut input = InputState::default();
            input.moves[0] = match step {
                5 => Some((0, Move::Jab)),
                35 => Some((0, Move::Cross)),
                _ => None,
            };
            for world in [&mut world, &mut image, &mut moved] {
                world.step(dt, &input, wide);
            }
            let across = farthest_apart(&world, &moved, |at| Vec2 { x: at.x + by, ..at });
            let mirrored = farthest_apart(&world, &image, |at| Vec2 {
                x: wide - at.x,
                ..at
            });
            assert!(
                across < 1.0e-4 && mirrored < 1.0e-4,
                "step {step}: moved he is {across:.1e} px off, mirrored {mirrored:.1e}"
            );
        }
    }

    /// A thigh broken twice is still found as it was built: what is drawn by
    /// it, such as a fighter's shorts, stays where it was. (Joints solved one by
    /// one: a bone of a skeleton solved whole cracks and stays whole,
    /// `World::crack_in_place`.)
    #[test]
    fn a_broken_bone_is_found_as_it_was_built() {
        let mut world = many_falls::fighters_on(&many_falls::joint_by_joint(), 0.78);
        let right = |bone: &&BoneSegment| bone.body == 1 && bone.part == BonePart::Thigh;
        let thigh = *world.bones.iter().find(right).expect("a thigh");
        let built = world.bone_as_built(1, thigh.sheet, BonePart::Thigh);
        assert_eq!(built, Some((thigh.home_a, thigh.home_b)));
        let whole = |world: &World| {
            let pieces = world.bones.iter().filter(right);
            pieces.filter(|bone| bone.sheet == thigh.sheet).count()
        };
        assert_eq!(whole(&world), 1);
        for _ in 0..2 {
            // The longest piece left, broken across its middle.
            let longest = (0..world.bones.len())
                .filter(|&index| right(&&world.bones[index]))
                .filter(|&index| world.bones[index].sheet == thigh.sheet)
                .max_by(|&a, &b| {
                    let long = |index: usize| world.bones[index].rest_length;
                    long(a).total_cmp(&long(b))
                })
                .expect("a piece of it");
            let push = Vec2 { x: 1.0, y: 0.0 };
            world.fracture_bone(longest, 0.5, push, thigh.fracture_impulse * 2.2);
        }
        assert!(whole(&world) >= 3, "{} pieces", whole(&world));
        assert_eq!(
            world.bone_as_built(1, thigh.sheet, BonePart::Thigh),
            built,
            "broken into {} pieces",
            whole(&world)
        );
        assert_eq!(world.bone_as_built(1, thigh.sheet, BonePart::Skull), None);
    }
}
