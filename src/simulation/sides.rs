//! A joint holding its two bones with their flesh. The skeleton's joints
//! hold their light bones' anchors together (`soft.rs`), and the flesh, most
//! of a limb's weight, hangs on the bones by soft ties; pressed on bone and
//! flesh at once, as another fighter's arm presses them (`clash.rs`), an
//! arm's joints, held on their light bones alone, came apart: punches thrown
//! fast one after another tore the puncher's wrist and elbow, and the struck
//! guard's. Here each of a joint's two bones moves with the flesh held to
//! it, as one piece, the way Box2D's revolute joint holds two bodies.
//!
//! A point of flesh held seven tenths or more to a bone moves with it
//! wholly, and one held between three and seven tenths blends between its
//! two bones (`share_of`). Shared out by how much each point is held to each
//! bone, a point mid-forearm held seven tenths to the forearm moved only
//! seven tenths as far as the forearm's bone, and pushed again and again,
//! the bone slid out of its flesh; given wholly to the bone it is held to
//! most, the flesh at the elbow split along the line between the two bones'
//! shares, and the skin across it tore. Moved instead with everything on
//! each side of the joint as one piece, as v0.15.1's punch held its arm,
//! the joints beyond were held as if welded, and a limp arm stayed up in
//! its guard.
//!
//! Whatever moves a bone with its flesh moves these same pieces: the
//! joints' muscles and range, a punch's and a lean's muscles, and two
//! bodies' limbs pressing on each other (`clash.rs`). Each moving them by
//! its own reckoning of the flesh, they pushed and pulled the same bone
//! hundreds of pixels each way within a few frames, and it slid out of
//! its skin.
//!
//! Skin that has come away from the muscle under it, as a cut's flap does,
//! is no longer the bone's to carry (`World::loose_skin`): swung with the
//! arm as part of it, a flap a knife had cut loose was flung across the
//! window, and random knife cuts flung flesh three times as often.
//!
//! Every joint holds its bones so, the trunk's and the legs' as well as the
//! arms'. With the arms' joints alone holding their flesh, the trunk's still
//! held only their light bones while the arms swung theirs, and the lower
//! back tore in 72 of 300 random fights, twice as often as before.

use super::soft::{perpendicular, JointHold, JointPin, Softness};
use super::*;

/// How much more stiffly a joint holds its bones with their flesh than
/// Box2D lets a joint hold two bodies: at half the substep rate rather
/// than a quarter. A soft joint gives under a push by the push over its
/// pieces' mass and the square of its rate, and a hand and forearm weigh
/// little against a fist: held at a quarter, a fist landing on a punching
/// hand pushed the wrist out of place.
const SIDE_HOLD_STIFFENING: f64 = 2.0;

/// A bone and its share of the flesh held to it (`share_of`), as one piece
/// where the substep began: its mass, its centre of mass, and how hard it is
/// to turn about it.
#[derive(Clone, Debug)]
pub(super) struct BonePiece {
    pub(super) bone: usize,
    pub(super) mass: f64,
    pub(super) centre: Vec2,
    pub(super) inertia: f64,
}

/// The pieces a joint holds together: its first bone's and its second's.
#[derive(Clone, Debug)]
pub(super) struct JointSides {
    sides: [BonePiece; 2],
    /// Where the joint holds its first bone, as the substep began.
    anchor: Vec2,
    /// Where a side-view fighter's whole joint pins its two pieces
    /// together, as the substep began: the place on its first bone where it
    /// holds its second bone's anchor, and that anchor (`JointPin::places`).
    /// `None` for any other joint, and for one slipped out of place, which
    /// holds no pin.
    pin: Option<(Vec2, Vec2)>,
}

impl JointSides {
    /// Where the joint holds its first bone, as the substep began.
    pub(super) fn anchor(&self) -> Vec2 {
        self.anchor
    }

    /// The joint's two pieces: its first bone's, then its second's.
    pub(super) fn pieces(&self) -> &[BonePiece; 2] {
        &self.sides
    }

    /// The push on the piece beyond the joint, at the joint's pin, that
    /// keeps the two pieces' anchors together as the turning impulse
    /// `impulse` turns them against each other; the piece before takes the
    /// same back. `None` where the joint holds no pin to turn about
    /// (`JointSides::pin`).
    fn pin_push(&self, impulse: f64) -> Option<Vec2> {
        let (inner_at, outer_at) = self.pin?;
        let [inner, outer] = &self.sides;
        let (r_inner, r_outer) = (
            subtract(inner_at, inner.centre),
            subtract(outer_at, outer.centre),
        );
        let (m_inner, m_outer) = (1.0 / inner.mass, 1.0 / outer.mass);
        let (i_inner, i_outer) = (1.0 / inner.inertia, 1.0 / outer.inertia);
        // The pin's mass matrix, as `solve_side_pin` has it.
        let k11 =
            m_inner + m_outer + r_inner.y * r_inner.y * i_inner + r_outer.y * r_outer.y * i_outer;
        let k12 = -r_inner.y * r_inner.x * i_inner - r_outer.y * r_outer.x * i_outer;
        let k22 =
            m_inner + m_outer + r_inner.x * r_inner.x * i_inner + r_outer.x * r_outer.x * i_outer;
        let determinant = k11 * k22 - k12 * k12;
        if determinant.abs() <= EPSILON * EPSILON {
            return None;
        }
        // How fast the turn alone parts the anchors.
        let parting = scale(
            add(
                scale(perpendicular(r_outer), i_outer),
                scale(perpendicular(r_inner), i_inner),
            ),
            impulse,
        );
        Some(Vec2 {
            x: -(k22 * parting.x - k12 * parting.y) / determinant,
            y: -(k11 * parting.y - k12 * parting.x) / determinant,
        })
    }

    /// How hard the two pieces are to turn against each other, or, with
    /// the piece beyond the joint `planted` on the floor, the piece before
    /// it alone, about the joint (`World::turn_joint_sides_from`).
    pub(super) fn turning_mass(&self, planted: bool) -> f64 {
        let [inner, outer] = &self.sides;
        if planted {
            let off = subtract(inner.centre, self.anchor);
            inner.inertia + inner.mass * dot(off, off)
        } else {
            1.0 / (1.0 / inner.inertia + 1.0 / outer.inertia)
        }
    }
}

/// How much of a bone's motion a point of flesh held to it by `weight`
/// (`PostureBinding`) takes as a joint moves the bone and its flesh: all of
/// it held seven tenths or more, none held three tenths or less, and in
/// between in proportion, so that a point's shares of its two bones still
/// add up to one.
pub(super) fn share_of(weight: f64) -> f64 {
    ((weight - 0.3) / 0.4).clamp(0.0, 1.0)
}

impl World {
    /// Whether joint `index` holds its bones with their flesh this substep:
    /// any joint not torn or loosened by a break, slipped out of place or
    /// not, between whole bones that move and that no tool presses
    /// (`tool_pressed`). Held on its light bones alone once it had slipped,
    /// a wrist let the hand's flesh fly off and tore apart.
    fn holds_sides(&self, index: usize) -> bool {
        let joint = &self.bone_joints[index];
        self.joint_holds(joint)
            && [joint.a, joint.b].iter().all(|&bone| {
                let pressed = self.tool_pressed.get(bone) == Some(&true);
                let bone = &self.bones[bone];
                !bone.pinned && !bone.splinter && !bone.fractured && !pressed
            })
    }

    /// Marks each hand and foot a tool, not a fist, presses this substep,
    /// through the flesh held mostly to it: its joint holds it on its light
    /// bone while it is pressed, as the tool shoves it out of its way by
    /// where it is, whatever it weighs. Held with its flesh to a leg or an
    /// arm as heavy as their flesh, a foot a bat swept along the floor
    /// turned half round about its ankle and came out of its skin: 32 of 700
    /// random bat blows left a whole bone outside the skin, 17 on light
    /// bones. A longer bone keeps its flesh: held light while a hammer
    /// pressed on the elbow, a broken arm fell 2 spacings into the chest. A
    /// joint changing its hold so keeps what it carried in: started afresh,
    /// the joints round a hammer pressed into a wound let go each time and
    /// flung flesh in 6 of 45 runs.
    fn measure_tool_pressed(&mut self) {
        let mut pressed = vec![false; self.bones.len()];
        for point in self.tool_pressed_points() {
            let binding = self.point_holds[point].posture;
            for slot in 0..2 {
                let bone = binding.bones[slot];
                let end = self
                    .bones
                    .get(bone)
                    .is_some_and(|bone| matches!(bone.part, BonePart::Hand | BonePart::Foot));
                if binding.weights[slot] >= 0.5 && end {
                    pressed[bone] = true;
                }
            }
        }
        self.tool_pressed = pressed;
    }

    /// Measures, as this substep begins, each bone with its share of the
    /// flesh held to it (`share_of`), as one piece: what the joints that hold
    /// their bones with their flesh hold together (`measure_joint_sides`) and
    /// what two bodies' limbs push apart (`clash.rs`), so that both move the
    /// same flesh with each bone. Pushed on a piece of its bone and each
    /// point's whole share of it, against a joint holding it with the share
    /// `share_of` gives, the forearm was pushed one way and pulled the other
    /// 290 px over ten frames, and slid out of its skin.
    pub(super) fn measure_bone_pieces(&mut self) {
        self.side_motion = vec![(Vec2::default(), 0.0); self.bones.len()];
        self.loose_skin = self.loose_skin();
        self.side_flesh.resize_with(self.bones.len(), Vec::new);
        for flesh in &mut self.side_flesh {
            flesh.clear();
        }
        // Each bone with its share of the flesh: its mass, the moment of the
        // mass about the bone's middle, and the second moment. Measured from
        // each bone's own middle rather than the window's origin, two
        // fighters standing as mirror images sum the same small numbers, and
        // stay mirror images: summed from the origin, they parted half a
        // pixel within a punch.
        let middles: Vec<Vec2> = self
            .bones
            .iter()
            .map(|bone| lerp(bone.previous_a, bone.previous_b, 0.5))
            .collect();
        let mut buckets = vec![(0.0, Vec2::default(), 0.0); self.bones.len()];
        let add_to = |bucket: &mut (f64, Vec2, f64), mass: f64, at: Vec2| {
            bucket.0 += mass;
            bucket.1 = add(bucket.1, scale(at, mass));
            bucket.2 += mass * dot(at, at);
        };
        for (index, bone) in self.bones.iter().enumerate() {
            let middle = middles[index];
            add_to(
                &mut buckets[index],
                bone.mass * 0.5,
                subtract(bone.previous_a, middle),
            );
            add_to(
                &mut buckets[index],
                bone.mass * 0.5,
                subtract(bone.previous_b, middle),
            );
        }
        for (index, (point, hold)) in self.points.iter().zip(&self.point_holds).enumerate() {
            if point.pinned || point.is_ghost() || self.loose_skin[index] {
                continue;
            }
            for slot in 0..2 {
                let bone = hold.posture.bones[slot];
                let share = share_of(hold.posture.weights[slot]);
                if let (Some(bucket), true) = (buckets.get_mut(bone), share > 0.0) {
                    add_to(
                        bucket,
                        point.mass * share,
                        subtract(point.previous, middles[bone]),
                    );
                    self.side_flesh[bone].push((index, share));
                }
            }
        }
        self.bone_pieces = buckets
            .into_iter()
            .enumerate()
            .map(|(bone, (mass, moment, second))| {
                if mass <= EPSILON {
                    return None;
                }
                let about = scale(moment, 1.0 / mass);
                let inertia = second - mass * dot(about, about);
                let centre = add(middles[bone], about);
                (inertia > EPSILON).then_some(BonePiece {
                    bone,
                    mass,
                    centre,
                    inertia,
                })
            })
            .collect();
    }

    /// Each point of skin that has come away from the muscle under it, every
    /// fat tie that held it broken, as a cut's flap comes away: no bone
    /// carries it with its flesh.
    pub(super) fn loose_skin(&self) -> Vec<bool> {
        let mut ties = vec![(0u32, 0u32); self.points.len()];
        for attachment in &self.attachments {
            if let Some(count) = ties.get_mut(attachment.skin_point) {
                count.0 += 1;
                if attachment.broken {
                    count.1 += 1;
                }
            }
        }
        ties.iter()
            .map(|&(all, broken)| all > 0 && broken == all)
            .collect()
    }

    /// Measures, as this substep begins, the two pieces each joint that
    /// holds its bones with their flesh holds together (`holds_sides`): each
    /// of its bones with its share of the flesh held to it
    /// (`measure_bone_pieces`).
    pub(super) fn measure_joint_sides(&mut self) {
        self.joint_sides.clear();
        self.measure_tool_pressed();
        let piece = |bone: usize| self.bone_pieces.get(bone)?.clone();
        let sides: Vec<Option<JointSides>> = (0..self.bone_joints.len())
            .map(|index| {
                if !self.holds_sides(index) {
                    return None;
                }
                let joint = self.bone_joints[index];
                let a = self.bones[joint.a];
                let pin = self
                    .joint_hold(&joint)
                    .filter(|hold| {
                        // An experiment: 1 turns so the elbow and the wrist
                        // of an arm closed in a block, 2 every joint of a
                        // fighter's arms, 3 every joint of a fighter.
                        let outer = self.bones[joint.b];
                        let arm = matches!(
                            outer.part,
                            BonePart::UpperArm | BonePart::Forearm | BonePart::Hand
                        );
                        let braced = matches!(outer.part, BonePart::Forearm | BonePart::Hand)
                            && self.stands(outer.body, outer.sheet)
                                == super::mover::Stands::Guarding;
                        let turns = self.materials.joints_turn_about_pins;
                        (turns >= 3.0 || (turns >= 2.0 && arm) || (turns > 0.0 && braced))
                            && !hold.pulls_only
                            && self.side_fighter(a.body as usize)
                    })
                    .map(|hold| {
                        JointPin::of(&joint, &self.bones, hold.reach()).places(&self.bones)
                    });
                Some(JointSides {
                    sides: [piece(joint.a)?, piece(joint.b)?],
                    anchor: joint_seat(&joint, &a, a.previous_a, a.previous_b),
                    pin,
                })
            })
            .collect();
        self.side_bones = vec![false; self.bones.len()];
        for joint_sides in sides.iter().flatten() {
            for piece in &joint_sides.sides {
                self.side_bones[piece.bone] = true;
            }
        }
        self.joint_sides = sides;
    }

    /// The piece bone `bone` moves as this substep, where its muscle's ties
    /// pull it with its flesh (`soft.rs`): a bone of the hips or a leg that
    /// a joint holds with its flesh (`measure_joint_sides`), as the hold on
    /// the hips and the feet's holds move them too. Pulled alone, a light
    /// bone, the hips' muscles turned the pelvis against the hold on the
    /// hips and the joints, which moved it with its flesh, and a leaning
    /// fighter's far foot slid 13 px. The trunk's and the arms' ties pull
    /// their bones alone: pulling the spine with the chest's flesh, they
    /// tipped a trunk whose ribs a hammer had broken over the hips.
    pub(super) fn side_piece(&self, bone: usize) -> Option<BonePiece> {
        let below_back = self.bones.get(bone).is_some_and(|bone| {
            matches!(
                bone.part,
                BonePart::Pelvis | BonePart::Thigh | BonePart::Shin | BonePart::Foot
            )
        });
        if !below_back || self.side_bones.get(bone) != Some(&true) {
            return None;
        }
        self.bone_pieces.get(bone).cloned().flatten()
    }

    /// Gives `piece` the impulse `push` at `lever` from its centre of mass,
    /// over a substep `h` long: its bone moves and turns at once, and its
    /// share of the flesh follows once the joints are done
    /// (`move_flesh_with_sides`).
    pub(super) fn push_piece(&mut self, piece: &BonePiece, lever: Vec2, push: Vec2, h: f64) {
        let shift = scale(push, h / piece.mass);
        let turn = cross(lever, push) * h / piece.inertia;
        self.move_piece(piece, shift, turn);
    }

    /// Turns `piece` about its centre by the angular impulse `impulse` over
    /// a substep `h` long, its flesh following as `push_piece`'s does.
    pub(super) fn turn_piece(&mut self, piece: &BonePiece, impulse: f64, h: f64) {
        let turn = impulse * h / piece.inertia;
        self.move_piece(piece, Vec2::default(), turn);
    }

    /// Moves `piece`'s bone by `shift` and turns it by `turn` about the
    /// piece's centre, from where the substep began, at once, and keeps the
    /// motion for its flesh (`move_flesh_with_sides`). Each point turns about
    /// the centre rather than the window's origin, so two fighters standing
    /// as mirror images move alike to the last bit: turned about the origin,
    /// a punch's two fighters stood half a pixel off mirror images.
    pub(super) fn move_piece(&mut self, piece: &BonePiece, shift: Vec2, turn: f64) {
        let motion = &mut self.side_motion[piece.bone];
        motion.0 = add(motion.0, shift);
        motion.1 += turn;
        let moved = |at: Vec2| {
            add(
                shift,
                scale(perpendicular(subtract(at, piece.centre)), turn),
            )
        };
        let bone = &mut self.bones[piece.bone];
        bone.a = add(bone.a, moved(bone.previous_a));
        bone.b = add(bone.b, moved(bone.previous_b));
    }

    /// Turns a joint's two pieces against each other by the angular impulse
    /// `impulse` over a substep `h` long, the piece beyond it one way and the
    /// piece before it the other, each about its centre, as Box2D's
    /// revolute joint turns two bodies: how a joint's muscles and its range
    /// turn its bones with their flesh. Turned on the light bones alone, the
    /// muscles spun them inside the flesh the joint holds with them, and the
    /// wrist was pulled apart.
    pub(super) fn turn_joint_sides(&mut self, sides: &JointSides, impulse: f64, h: f64) {
        self.turn_joint_sides_from(sides, impulse, false, h);
    }

    /// Turns a joint's two pieces against each other as `turn_joint_sides`
    /// does, or, with the piece beyond the joint `planted` on the floor,
    /// which takes the push back through the feet, the piece before it
    /// alone.
    pub(super) fn turn_joint_sides_from(
        &mut self,
        sides: &JointSides,
        impulse: f64,
        planted: bool,
        h: f64,
    ) {
        let [inner, outer] = &sides.sides;
        if planted {
            // The piece beyond stands on the floor, so the joint stays put
            // and the piece before turns about it, as a trunk bends at the
            // lower back over hips standing on their feet: turned about its
            // own middle, the trunk swung the joint aside, which dragged the
            // hips round with it.
            let off = subtract(inner.centre, sides.anchor);
            let turn = -impulse * h / (inner.inertia + inner.mass * dot(off, off));
            self.move_piece(inner, scale(perpendicular(off), turn), turn);
            return;
        }
        self.turn_piece(inner, -impulse, h);
        self.turn_piece(outer, impulse, h);
        // A side-view fighter's joint turns its pieces about its pin: with
        // the turn goes the push at the pin that keeps the two anchors
        // together, as Box2D v2 solved a revolute joint's point and angle
        // as one block (Erin Catto, zlib, `b2RevoluteJoint.cpp`). Turned
        // each about its own middle, the pieces' anchors part sideways and
        // the pin pulls them back a pass later: under an elbow's muscles
        // pulling their hardest, 64 N m as a cross lands on a block, the gap
        // read a fifth longer than at rest, and the elbow slipped.
        if let Some(push) = sides.pin_push(impulse) {
            let (inner_at, outer_at) = sides.pin.expect("a pin's push");
            self.push_piece(
                inner,
                subtract(inner_at, inner.centre),
                scale(push, -1.0),
                h,
            );
            self.push_piece(outer, subtract(outer_at, outer.centre), push, h);
        }
    }

    /// Gives the piece beyond a joint `push` at its anchor, `anchors.1`, and
    /// the piece before it the same back at its own anchor, `anchors.0`.
    pub(super) fn push_link_sides(
        &mut self,
        sides: &JointSides,
        anchors: (Vec2, Vec2),
        push: Vec2,
        h: f64,
    ) {
        let [inner, outer] = &sides.sides;
        self.push_piece(
            inner,
            subtract(anchors.0, inner.centre),
            scale(push, -1.0),
            h,
        );
        self.push_piece(outer, subtract(anchors.1, outer.centre), push, h);
    }

    /// Gives the piece beyond `pin`'s joint `impulse` at its anchor and the
    /// piece before it the same back at the place it holds that anchor.
    pub(super) fn push_joint_sides(
        &mut self,
        pin: &JointPin,
        sides: &JointSides,
        impulse: Vec2,
        h: f64,
    ) {
        let (inner_at, outer_at) = pin.places(&self.bones);
        let [inner, outer] = &sides.sides;
        self.push_piece(
            inner,
            subtract(inner_at, inner.centre),
            scale(impulse, -1.0),
            h,
        );
        self.push_piece(outer, subtract(outer_at, outer.centre), impulse, h);
    }

    /// Holds joint `index`'s bones' anchors no further apart than `length`,
    /// as a joint slipped out of place holds them (`solve_soft_joints`), but
    /// between its two bones with their flesh, each moved as one piece: the
    /// pull along the line between the anchors, through each piece's mass
    /// and its turn about its centre. Returns the impulse it carries on.
    pub(super) fn solve_side_link(
        &mut self,
        index: usize,
        sides: &JointSides,
        length: f64,
        loosened: f64,
        cap: f64,
        h: f64,
    ) {
        let joint = self.bone_joints[index];
        let (a, b) = (self.bones[joint.a], self.bones[joint.b]);
        let inner_at = joint_seat(&joint, &a, a.previous_a, a.previous_b);
        let outer_at = lerp(b.previous_a, b.previous_b, joint.t_b);
        let along = subtract(outer_at, inner_at);
        let apart = hypot(along.x, along.y);
        if apart <= EPSILON {
            self.bone_joints[index].impulse = 0.0;
            return;
        }
        let normal = scale(along, 1.0 / apart);
        let [inner, outer] = &sides.sides;
        let (r_inner, r_outer) = (
            subtract(inner_at, inner.centre),
            subtract(outer_at, outer.centre),
        );
        let (arm_inner, arm_outer) = (cross(r_inner, normal), cross(r_outer, normal));
        let inverse = 1.0 / inner.mass
            + 1.0 / outer.mass
            + arm_inner * arm_inner / inner.inertia
            + arm_outer * arm_outer / outer.inertia;
        let error = apart - length;
        let given = joint.impulse;
        if inverse <= EPSILON || (error < 0.0 && given >= 0.0) {
            self.bone_joints[index].impulse = 0.0;
            return;
        }
        let hertz = (self.materials.bone_joint_hertz * SIDE_HOLD_STIFFENING * loosened)
            .min(cap * SIDE_HOLD_STIFFENING);
        let softness = Softness::new(2.0 * PI * hertz, self.materials.bone_joint_damping_ratio, h);
        let velocity = |bone: &BoneSegment, t: f64| {
            lerp(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                t,
            )
        };
        // How fast the joint's seat on the first bone moves: on the bone's
        // line, or off it, turning with the bone (`BoneJoint::seat`).
        let seat_velocity = if joint.seat == Vec2::default() {
            velocity(&a, joint.t_a)
        } else {
            let moved = |at: Vec2, was: Vec2| scale(subtract(at, was), 1.0 / h);
            joint_seat(
                &joint,
                &a,
                moved(a.a, a.previous_a),
                moved(a.b, a.previous_b),
            )
        };
        let speed = dot(subtract(velocity(&b, joint.t_b), seat_velocity), normal);
        // A slack hold only pulls its bones together.
        let total = (given + softness.impulse(1.0 / inverse, speed, error, given)).min(0.0);
        self.bone_joints[index].impulse = total;
        let push = scale(normal, total - given);
        self.push_piece(inner, r_inner, scale(push, -1.0), h);
        self.push_piece(outer, r_outer, push, h);
    }

    /// Holds the second bone's anchor of joint `index`, a side-view
    /// fighter's slipped out of place, no further than `play` from where the
    /// whole joint held it on the first bone (`JointPin`), between its two
    /// bones with their flesh as `solve_side_link` holds them: a slipped
    /// joint is loose in its socket, not out of it. Held by the gap between
    /// its anchors alone, up to `bone_joint_subluxation_slack` (18 px)
    /// further apart than a rest gap of 8, a joint that slipped could not
    /// stay slipped: pulled taut, the slack read as a stretch of half its
    /// length again, which slipped it further and lengthened the slack,
    /// until the stretch passed what tears it. A wrist a knocked-out
    /// fighter's own weight bent 52 degrees past its range, its arm folded
    /// under it, slipped at no load on its bones and was 120% past its rest
    /// gap and torn two steps later, under about 100 N (the Fight page's
    /// hard opponent against the boxer, bout seed 1, 42.80 to 42.83 s); the
    /// hand's and the forearm's bones, apart, then showed through the skin
    /// of the wrist.
    pub(super) fn solve_side_play(
        &mut self,
        index: usize,
        sides: &JointSides,
        play: f64,
        loosened: f64,
        cap: f64,
        h: f64,
    ) {
        let joint = self.bone_joints[index];
        let pin = JointPin::of(&joint, &self.bones, 1.0);
        let (inner_at, outer_at) = pin.places(&self.bones);
        let apart = hypot(pin.error.x, pin.error.y);
        let given = joint.impulse;
        let error = apart - play;
        if apart <= EPSILON || (error < 0.0 && given >= 0.0) {
            self.bone_joints[index].impulse = 0.0;
            return;
        }
        let normal = scale(pin.error, 1.0 / apart);
        let [inner, outer] = &sides.sides;
        let (r_inner, r_outer) = (
            subtract(inner_at, inner.centre),
            subtract(outer_at, outer.centre),
        );
        let (arm_inner, arm_outer) = (cross(r_inner, normal), cross(r_outer, normal));
        let inverse = 1.0 / inner.mass
            + 1.0 / outer.mass
            + arm_inner * arm_inner / inner.inertia
            + arm_outer * arm_outer / outer.inertia;
        if inverse <= EPSILON {
            self.bone_joints[index].impulse = 0.0;
            return;
        }
        let hertz = (self.materials.bone_joint_hertz * SIDE_HOLD_STIFFENING * loosened)
            .min(cap * SIDE_HOLD_STIFFENING);
        let softness = Softness::new(2.0 * PI * hertz, self.materials.bone_joint_damping_ratio, h);
        let speed = dot(pin.speed(&self.bones, h), normal);
        // It only pulls the anchor back toward its place.
        let total = (given + softness.impulse(1.0 / inverse, speed, error, given)).min(0.0);
        self.bone_joints[index].impulse = total;
        self.push_joint_sides(&pin, sides, scale(normal, total - given), h);
    }

    /// Joint `index` holds its second bone's anchor where it was built on
    /// the first, as `solve_soft_joints` holds a whole joint, but between
    /// its two bones with their flesh, each moved as one piece: the point
    /// constraint of Box2D's revolute joint (Erin Catto, MIT,
    /// `revolute_joint.c`), as soft as the joint's own hold, through each
    /// piece's mass and its turn about its centre.
    pub(super) fn solve_side_pin(
        &mut self,
        index: usize,
        hold: &JointHold,
        sides: &JointSides,
        cap: f64,
        h: f64,
    ) {
        let joint = self.bone_joints[index];
        let pin = JointPin::of(&joint, &self.bones, hold.reach());
        let (inner_at, outer_at) = pin.places(&self.bones);
        let [inner, outer] = &sides.sides;
        let (r_inner, r_outer) = (
            subtract(inner_at, inner.centre),
            subtract(outer_at, outer.centre),
        );
        let (m_inner, m_outer) = (1.0 / inner.mass, 1.0 / outer.mass);
        let (i_inner, i_outer) = (1.0 / inner.inertia, 1.0 / outer.inertia);
        let k11 =
            m_inner + m_outer + r_inner.y * r_inner.y * i_inner + r_outer.y * r_outer.y * i_outer;
        let k12 = -r_inner.y * r_inner.x * i_inner - r_outer.y * r_outer.x * i_outer;
        let k22 =
            m_inner + m_outer + r_inner.x * r_inner.x * i_inner + r_outer.x * r_outer.x * i_outer;
        let determinant = k11 * k22 - k12 * k12;
        if determinant.abs() <= EPSILON * EPSILON {
            return;
        }
        let hertz = (self.materials.bone_joint_hertz * SIDE_HOLD_STIFFENING * hold.loosened)
            .min(cap * SIDE_HOLD_STIFFENING);
        let softness = Softness::new(2.0 * PI * hertz, self.materials.bone_joint_damping_ratio, h);
        let speed = pin.speed(&self.bones, h);
        // The softness's impulse on a unit mass, then that through the
        // inverse of the anchors' mass matrix.
        let target = Vec2 {
            x: softness.impulse(1.0, speed.x, pin.error.x, 0.0),
            y: softness.impulse(1.0, speed.y, pin.error.y, 0.0),
        };
        let given = joint.hold_impulse;
        let impulse = Vec2 {
            x: (k22 * target.x - k12 * target.y) / determinant
                + softness.impulse(0.0, 0.0, 0.0, given.x),
            y: (k11 * target.y - k12 * target.x) / determinant
                + softness.impulse(0.0, 0.0, 0.0, given.y),
        };
        self.bone_joints[index].hold_impulse = add(given, impulse);
        self.push_joint_sides(&pin, sides, impulse, h);
    }

    /// Moves the flesh as the bones were moved with it since it last moved
    /// (`push_piece`): each point by its share of each of its bones' motion,
    /// only the flesh of the bones that moved (`side_flesh`), once after the
    /// holds, the joints, and the muscles that move bones with their flesh
    /// rather than after each. Every point of both bodies gone through after
    /// each of them, the solver took a sixth longer a step.
    pub(super) fn move_flesh_with_sides(&mut self) {
        for bone in 0..self.side_motion.len() {
            let (shift, turn) = self.side_motion[bone];
            if shift == Vec2::default() && turn == 0.0 {
                continue;
            }
            self.side_motion[bone] = (Vec2::default(), 0.0);
            let Some(Some(piece)) = self.bone_pieces.get(bone) else {
                continue;
            };
            let centre = piece.centre;
            let points = &mut self.points;
            for &(index, share) in &self.side_flesh[bone] {
                let point = &mut points[index];
                let at = add(
                    shift,
                    scale(perpendicular(subtract(point.previous, centre)), turn),
                );
                point.position = add(point.position, scale(at, share));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{Hinge, Side};
    use crate::scenarios::SCENARIO_WIDTH;

    /// The push `JointSides::pin_push` gives with a turn keeps the two
    /// pieces' anchors together: the turn and the push, on two pieces of
    /// unlike weight met off their middles, leave the place the joint pins
    /// moving alike on both.
    #[test]
    fn a_joint_turned_about_its_pin_keeps_its_anchors_together() {
        let piece = |bone, mass, centre: (f64, f64), inertia| BonePiece {
            bone,
            mass,
            centre: Vec2 {
                x: centre.0,
                y: centre.1,
            },
            inertia,
        };
        let pin = Vec2 { x: 30.0, y: 4.0 };
        let sides = JointSides {
            sides: [
                piece(0, 18.0, (0.0, 0.0), 6200.0),
                piece(1, 5.0, (41.0, -9.0), 310.0),
            ],
            anchor: pin,
            pin: Some((pin, pin)),
        };
        let impulse = 730.0;
        let push = sides.pin_push(impulse).expect("the joint has a pin");
        // How fast each piece's place at the pin moves, for a turning
        // impulse and a push there.
        let moved = |piece: &BonePiece, turn: f64, push: Vec2| {
            let lever = subtract(pin, piece.centre);
            let spin = (turn + cross(lever, push)) / piece.inertia;
            add(
                scale(push, 1.0 / piece.mass),
                scale(perpendicular(lever), spin),
            )
        };
        let [inner, outer] = &sides.sides;
        let parted = subtract(
            moved(outer, impulse, push),
            moved(inner, -impulse, scale(push, -1.0)),
        );
        let alone = subtract(
            moved(outer, impulse, Vec2::default()),
            moved(inner, -impulse, Vec2::default()),
        );
        println!(
            "the turn alone parts the anchors at ({:.2}, {:.2}), with the pin's push at ({:.1e}, {:.1e})",
            alone.x, alone.y, parted.x, parted.y
        );
        assert!(
            hypot(alone.x, alone.y) > 1.0,
            "the turn alone parts nothing"
        );
        assert!(hypot(parted.x, parted.y) < 1.0e-9, "{parted:?}");
    }

    /// A cross into a block from 0.585 body heights lands on the blocking
    /// forearm near its elbow and bends the elbow, whose muscles pull
    /// against it with all they have, 64 N m. Turned about the elbow's pin,
    /// forearm and upper arm stay together, and no joint of the blocker
    /// slips. Turned each about its own middle, their anchors parted
    /// sideways faster than the pin drew them back, the gap read 22% longer
    /// than at rest while the bones still carried the blow, and the elbow
    /// slipped out of place.
    #[test]
    fn a_cross_into_a_block_leaves_the_blocker_s_elbow_in_place() {
        let blocked = |about_pins: f64| {
            let mut materials = Materials::default();
            materials.joints_turn_about_pins = about_pins;
            let mut world = create_side_fighters_at(materials, 0.585);
            let rig = world.bodies[1].fighter.clone().unwrap();
            let elbow = rig.hinge(Hinge::Elbow(Side::Lead));
            let dt = world.materials.fixed_dt;
            let mut stretched: f64 = 0.0;
            for step in 0..70 {
                let mut input = InputState::default();
                if step == 0 {
                    input.moves[0] = Some((1, Move::Block(true)));
                }
                if step == 20 {
                    input.moves[1] = Some((0, Move::Cross));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                stretched = stretched.max(world.bone_joints[elbow].stress);
            }
            let slipped = world.stats.bone_joint_subluxations;
            println!(
                "turned about pins {about_pins}: the elbow read {:.0}% past its rest gap at the most, joints slipped {slipped}",
                stretched * 100.0
            );
            (stretched, slipped)
        };
        let (stretched, slipped) = blocked(1.0);
        assert_eq!(slipped, 0, "a joint slipped out of place");
        assert!(
            stretched < 0.1,
            "the elbow read {:.0}% past its rest gap",
            stretched * 100.0
        );
        let (_, slipped) = blocked(0.0);
        assert!(
            slipped > 0,
            "turned about their middles, the blocked cross no longer slips the elbow: this test shows nothing"
        );
    }

    /// A fighter's wrist that has slipped out of place stays in its socket
    /// while the fighter goes on jabbing at the air: its hand is held within
    /// a play of where the whole wrist held it (`solve_side_play`), and
    /// never comes more than half the wrist's rest gap further from the
    /// forearm. Held by the gap between its anchors alone, with the
    /// sandbox's slack (`fighter_slip_play` 0), the same jabs pull the slack
    /// taut, which reads as a stretch, slips the wrist further, lengthens
    /// the slack, and tears it.
    #[test]
    fn a_fighter_s_slipped_wrist_stays_in_its_socket() {
        let jabbing = |play: f64| {
            let mut materials = Materials::default();
            materials.fighter_slip_play = play;
            // Out of each other's reach.
            let mut world = create_side_fighters_at(materials, 1.2);
            let rig = world.bodies[0].fighter.clone().unwrap();
            let wrist = rig.hinge(Hinge::Wrist(Side::Lead));
            world.bone_joints[wrist].subluxated = true;
            world.bone_joints[wrist].subluxation = 0.3;
            let dt = world.materials.fixed_dt;
            let mut stretched: f64 = 0.0;
            for step in 0..240 {
                let mut input = InputState::default();
                if step % 40 == 10 {
                    input.moves[0] = Some((0, Move::Jab));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                stretched = stretched.max(world.bone_joints[wrist].stress);
            }
            let joint = world.bone_joints[wrist];
            println!(
                "play {play}: the slipped wrist stretched {:.0}% past its rest gap at the most, slipped {:.2} of the way, torn: {}",
                stretched * 100.0,
                joint.subluxation,
                joint.broken
            );
            (joint.broken, stretched)
        };
        let (torn, stretched) = jabbing(Materials::default().fighter_slip_play);
        assert!(!torn, "the slipped wrist tore");
        assert!(
            stretched < 0.5,
            "the slipped wrist came {:.0}% past its rest gap",
            stretched * 100.0
        );
        let (torn, _) = jabbing(0.0);
        assert!(
            torn,
            "held by its gap alone, the slipped wrist no longer tears: this test shows nothing"
        );
    }
}
