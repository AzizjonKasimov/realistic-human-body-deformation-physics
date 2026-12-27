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
//! Flesh that has come loose is no longer the bone's to carry
//! (`World::loose_flesh`): skin come away from the muscle under it, as a
//! cut's flap does, muscle come away from its bone, and any piece cut or torn
//! off (`cut_off.rs`). Swung with the arm as part of it, a flap a knife had
//! cut loose was flung across the window, and random knife cuts flung flesh
//! three times as often. Moved with the pelvis after a hammer had torn it off,
//! the hip's muscle took every correction the hip's joints and hold made and
//! none of the pull of the ties that would have balanced it: a quarter of a
//! kilogram left the body at 35 m/s within a step.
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

/// How far flesh lies from its place on its bones, in pixels, when they carry
/// it no more: 9 cm, three times what a fist or a brisk move shifts it. A bit
/// of the hip's muscle that hung on some skin a hand's width from the pelvis
/// swung with it as if on a rod, and left at 70 m/s.
const STRAYED: f64 = 30.0;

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
    /// The flesh a side-view fighter's head and neck joints share between
    /// their bones, the skull and the neck's or the neck's and the chest's,
    /// made its nearer bone's alone: the tissue between them then gives as
    /// its springs and triangles let it, rather than moving with both bones at
    /// once and holding them together, so that a struck head moves as a head
    /// on a neck does.
    pub(super) fn unshare_neck_flesh(&mut self, rig: &super::fighter::Rig) {
        let neck = [rig.skull, rig.cervical, rig.thoracic];
        for hold in &mut self.point_holds {
            let posture = &mut hold.posture;
            if posture.bones[0] == posture.bones[1]
                || !neck.contains(&posture.bones[0])
                || !neck.contains(&posture.bones[1])
            {
                continue;
            }
            if posture.weights[1] > posture.weights[0] {
                posture.bones.swap(0, 1);
                posture.tau.swap(0, 1);
                posture.sigma.swap(0, 1);
            }
            posture.weights = [1.0, 0.0];
        }
    }

    /// The flesh a side-view fighter's neck bone carries, its springs, its
    /// skin's ties to the flesh under it and its triangles' hold on their
    /// area, made `factor` times as stiff (`Materials::neck_flesh_give`).
    pub(super) fn soften_neck_flesh(&mut self, rig: &super::fighter::Rig, factor: f64) {
        self.soften_flesh_on(&[rig.cervical], factor);
    }

    /// The flesh the bones `bones` of one side-view fighter carry (held
    /// first to one of them), its springs, its skin's ties to the flesh under
    /// it and its triangles' hold on their area, made `factor` times as stiff
    /// (`Materials::neck_flesh_give`, `back_flesh_give`).
    pub(super) fn soften_flesh_on(&mut self, bones: &[usize], factor: f64) {
        let Some(&first) = bones.first() else {
            return;
        };
        let body = self.bones[first].body;
        let carried: Vec<bool> = self
            .points
            .iter()
            .zip(&self.point_holds)
            .map(|(point, hold)| point.body == body && bones.contains(&hold.posture.bones[0]))
            .collect();
        for spring in &mut self.springs {
            if carried[spring.a] || carried[spring.b] {
                spring.stiffness *= factor;
            }
        }
        for tie in &mut self.attachments {
            if carried[tie.skin_point] || carried[tie.muscle_point] {
                tie.stiffness *= factor;
            }
        }
        for area in &mut self.areas {
            if carried[area.a] || carried[area.b] || carried[area.c] {
                area.stiffness *= factor;
            }
        }
    }

    /// Whether joint `index` holds its bones with their flesh this substep:
    /// any joint not torn or loosened by a break, slipped out of place or
    /// not, between bones that move, a piece of a broken arm or leg bone as well
    /// as a whole one, and the link between such a bone's two pieces
    /// (`fracture_bone`). Held on its light bones alone once it had slipped, a
    /// wrist let the hand's flesh fly off and tore apart; and an elbow whose
    /// forearm a hammer had just broken let the piece it held go 3 cm off its
    /// place, and tore, in 45 of 45 runs (`boxer_hammer_on_the_guard`;
    /// 2026-12-25). The link has to weigh a piece as the joint at its other end
    /// does: pulling the light bone alone, it and the knee drove the short piece
    /// between them ever faster, and the leg burst at 60 m/s two seconds after
    /// the blow; 16 of 1,536 wild plays flung flesh, and 7 since. The flesh round
    /// a rib hangs on the whole cage: held with its share of it, a broken one was
    /// spun round its joint and burst his side open.
    fn holds_sides(&self, index: usize) -> bool {
        let joint = &self.bone_joints[index];
        let links = joint.fracture_link && !joint.broken;
        (links || self.joint_holds(joint))
            && [joint.a, joint.b].iter().all(|&bone| {
                let bone = &self.bones[bone];
                let of_the_cage = matches!(bone.part, BonePart::Rib | BonePart::Breastbone);
                !bone.pinned && !bone.splinter && !(bone.fractured && of_the_cage)
            })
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
        self.measure_loose_flesh();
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
            // A bone fixed on another weighs in its piece (`rib_cage.rs`).
            let index = self.carrier(index);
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
            if point.pinned || point.is_ghost() || self.has_come_loose(index) {
                continue;
            }
            for slot in 0..2 {
                let bone = hold.posture.bones[slot];
                // Flesh on a bone fixed on another, as on a foot's toes
                // (`feet.rs`), weighs in the other's piece and moves with it.
                let on = self.carrier(bone);
                let share = share_of(hold.posture.weights[slot]);
                if let (Some(bucket), true) = (buckets.get_mut(on), share > 0.0) {
                    add_to(
                        bucket,
                        point.mass * share,
                        subtract(point.previous, middles[on]),
                    );
                    self.side_flesh[on].push((index, share));
                    if on != bone {
                        self.side_flesh[bone].push((index, share));
                    }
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
        rib_cage::share_pieces(&mut self.bone_pieces, &self.fixed_bones, &self.bones);
    }

    /// Finds the flesh that has come loose from what held it, which no bone
    /// carries (`has_come_loose`): skin come away from the muscle under it,
    /// every fat tie that held it broken, as a cut's flap comes away; muscle
    /// come away from its bone, every tie that held it there broken; pieces
    /// cut or torn off (`cut_off.rs`); and flesh farther than `STRAYED` from
    /// its place on its bones, however it still hangs on. A point never tied
    /// is as the flesh round it is held.
    ///
    /// Flesh inside a whole skull or fist is part of the bone
    /// (`shaped_bones.rs`), whatever a knife cut of its ties. Counted as
    /// loose, it was missing from the weight of the fist it still moved, so
    /// that each push of it threw the hand twice as far back as the one
    /// before, until the engine had no numbers left.
    pub(super) fn measure_loose_flesh(&mut self) {
        // How many ties each point has had, and how many of them broke.
        let mut ties = vec![(0u32, 0u32); self.points.len()];
        let fat = self
            .attachments
            .iter()
            .map(|tie| (tie.skin_point, tie.broken));
        let to_bone = self
            .bone_attachments
            .iter()
            .filter(|tie| !tie.holds_piece)
            .map(|tie| (tie.point, tie.broken));
        let mut broken_ties = 0;
        for (point, broken) in fat.chain(to_bone) {
            if let Some(count) = ties.get_mut(point) {
                count.0 += 1;
                count.1 += u32::from(broken);
                broken_ties += usize::from(broken);
            }
        }
        self.look_for_pieces_cut_off(broken_ties);
        self.loose_flesh = (ties.iter().zip(&self.cut_off).enumerate())
            .map(|(index, (&(all, broken), &cut_off))| {
                let untied = all > 0 && broken == all;
                (cut_off || untied || self.has_strayed(index)) && !self.moves_as_bone(index)
            })
            .collect();
    }

    /// Whether flesh `index` lies farther than `STRAYED` from its place on its
    /// bones as the substep began.
    pub(super) fn has_strayed(&self, index: usize) -> bool {
        let point = &self.points[index];
        let binding = &self.point_holds[index].posture;
        let (mut place, mut held) = (Vec2::default(), 0.0);
        for slot in 0..2 {
            let Some(bone) = self.bones.get(binding.bones[slot]) else {
                continue;
            };
            let (a, b) = (bone.previous_a, bone.previous_b);
            let at = add(
                lerp(a, b, binding.tau[slot]),
                scale(perpendicular(subtract(b, a)), binding.sigma[slot]),
            );
            place = add(place, scale(at, binding.weights[slot]));
            held += binding.weights[slot];
        }
        // A shoulder's flesh lies where the shoulder has it (`shoulders.rs`).
        if fighter::shoulder_sheet(point.sheet) {
            place = add(place, self.point_holds[index].of_muscle.moved.off());
        }
        held > 0.5 && distance_sq(point.previous, place) > STRAYED * STRAYED
    }

    /// Whether no bone carries flesh `index` this substep
    /// (`measure_loose_flesh`).
    pub(super) fn has_come_loose(&self, index: usize) -> bool {
        self.loose_flesh.get(index) == Some(&true)
    }

    /// Measures, as this substep begins, the two pieces each joint that
    /// holds its bones with their flesh holds together (`holds_sides`): each
    /// of its bones with its share of the flesh held to it
    /// (`measure_bone_pieces`).
    pub(super) fn measure_joint_sides(&mut self) {
        self.joint_sides.clear();
        let piece = |bone: usize| self.bone_pieces.get(bone)?.clone();
        let sides: Vec<Option<JointSides>> = (0..self.bone_joints.len())
            .map(|index| {
                if !self.holds_sides(index) {
                    return None;
                }
                let joint = self.bone_joints[index];
                let a = self.bones[joint.a];
                Some(JointSides {
                    sides: [piece(joint.a)?, piece(joint.b)?],
                    anchor: joint_seat(&joint, &a, a.previous_a, a.previous_b),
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
    ///
    /// A back's vertebrae and the neck over them (`spine.rs`) are pulled with
    /// their slice of the body: a tenth of a kilogram of bone under two of
    /// flesh, each was moved by whichever tie pulled it last.
    ///
    /// A bone fixed on another is pulled as that one is (`rib_cage.rs`).
    pub(super) fn side_piece(&self, bone: usize) -> Option<BonePiece> {
        let bone = self.carrier(bone);
        let below_back = self.bones.get(bone).is_some_and(|bone| {
            matches!(
                bone.part,
                BonePart::Pelvis | BonePart::Thigh | BonePart::Shin | BonePart::Foot
            )
        });
        if !(below_back || self.vertebra(bone)) || self.side_bones.get(bone) != Some(&true) {
            return None;
        }
        self.bone_pieces.get(bone).cloned().flatten()
    }

    /// Whether bone `bone` is one of a back's vertebrae, a block of them, or
    /// the neck's over them, whose back is solved as one this substep
    /// (`spine.rs`): whatever pushes it pushes its whole slice of the body.
    /// So it is with every bone of a skeleton solved whole
    /// (`one_skeleton.rs`), none of which gives by itself.
    pub(super) fn vertebra(&self, bone: usize) -> bool {
        self.vertebrae.get(bone) == Some(&true) || self.on_skeleton(bone)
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
        self.shove_skeleton(piece.bone, shift, turn);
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

    /// How fast, in hertz, a joint that holds its bones with their flesh
    /// holds them, `loosened` as a slip loosens it: at `SIDE_HOLD_STIFFENING`
    /// times every joint's rate (`Materials::bone_joint_hertz`), or a
    /// side-view fighter's head and neck joints at their own, where set
    /// (`World::neck_pin_setting`); at most `SIDE_HOLD_STIFFENING` times
    /// `cap`.
    fn side_hold_hertz(&self, index: usize, loosened: f64, cap: f64) -> f64 {
        match self.neck_pin_setting(index) {
            Some((hertz, _)) if hertz > 0.0 => hertz * loosened,
            _ => self.materials.bone_joint_hertz * SIDE_HOLD_STIFFENING * loosened,
        }
        .min(cap * SIDE_HOLD_STIFFENING)
    }

    /// How a joint that holds its bones with their flesh holds them: at
    /// `side_hold_hertz`, damped as every joint
    /// (`Materials::bone_joint_damping_ratio`), or as a side-view fighter's
    /// head and neck joints' own, where set (`World::neck_pin_setting`).
    pub(super) fn side_hold_softness(
        &self,
        index: usize,
        loosened: f64,
        cap: f64,
        h: f64,
    ) -> Softness {
        let hertz = self.side_hold_hertz(index, loosened, cap);
        let ratio = match self.neck_pin_setting(index) {
            Some((_, ratio)) if ratio > 0.0 => ratio,
            _ => self.materials.bone_joint_damping_ratio,
        };
        Softness::new(2.0 * PI * hertz, ratio, h)
    }

    /// Joint `index`'s stretch (its anchors' distance apart over its rest
    /// gap) judged by the load its hold carries there, as the stretch at
    /// which a joint held as every joint is would carry that load:
    /// `stretch` as it is for every joint but a side-view fighter's head
    /// and neck joints held at their own, softer rate
    /// (`Materials::neck_pin_hertz`, the game's fighters' real neck). A hold
    /// is a spring of the mass on its anchor times its rate squared, the
    /// same mass at any rate, so under the same load a hold at 17 Hz gives
    /// (120/17)², about 50, times as far as every fighter's joint at 120 Hz.
    /// Judged by its give, the real neck slipped out of place under its own
    /// head's weight in a brisk move, 133 times in 40 fights, and then hung
    /// as a slack rope, where the neck held as every joint never slipped
    /// (run realneck17, 2026-12-17, `print_neck_hold`). Judged so, it slips
    /// and tears under the same loads as the neck before it: by the masses
    /// on its anchors (`print_skeleton`'s `pin`) and the way it is pulled,
    /// slipping from about 4 kN and tearing from about 5 when pulled alone,
    /// and from about 2 under a blow that loads its bones, where a real neck
    /// pulled apart fails at 1.8 to 2.4 kN with its muscles slack and 4.2 kN
    /// with them braced (Van Ee et al. 2000, PubMed 17458720). Engines break
    /// joints by the force they carry too (Box2D 3.2's joints'
    /// `forceThreshold`, Unity's `Joint2D.breakForce`).
    pub(super) fn stretch_under_load(&self, index: usize, stretch: f64) -> f64 {
        if self.neck_pin_setting(index).is_none() {
            return stretch;
        }
        let cap = 0.25 * self.materials.substeps.max(1) as f64 / self.materials.fixed_dt;
        let every = (self.materials.bone_joint_hertz * SIDE_HOLD_STIFFENING)
            .min(cap * SIDE_HOLD_STIFFENING);
        let own = self.side_hold_hertz(index, 1.0, cap);
        if own >= every || every <= 0.0 {
            return stretch;
        }
        1.0 + (stretch - 1.0) * (own / every).powi(2)
    }

    /// How far whole joint `index` has slipped (`joint_slip`), judged by the
    /// load its hold carries there (`stretch_under_load`), in pixels.
    pub fn joint_slip_under_load(&self, index: usize) -> Option<f64> {
        let slip = self.joint_slip(index)?;
        Some(self.stretch_under_load(index, 1.0 + slip) - 1.0)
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
        let softness = self.side_hold_softness(index, loosened, cap, h);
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
        let softness = self.side_hold_softness(index, loosened, cap, h);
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
        let softness = self.side_hold_softness(index, hold.loosened, cap, h);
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
            self.note_flesh_carried(bone, (shift, turn));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{Hinge, Side};
    use crate::scenarios::SCENARIO_WIDTH;

    /// A bone carries no flesh that has come loose from it: a point of the
    /// hip's muscle once every tie that held it to its bone is broken, and a
    /// point of skin once every tie to the muscle under it is. All the rest it
    /// carries as before.
    #[test]
    fn a_bone_carries_no_flesh_that_has_come_loose() {
        let mut world = create_lone_boxer(Materials::default());
        let carried = |world: &mut World| -> Vec<bool> {
            world.measure_bone_pieces();
            let mut carried = vec![false; world.points.len()];
            for &(point, _) in world.side_flesh.iter().flatten() {
                carried[point] = true;
            }
            carried
        };
        let whole = carried(&mut world);
        let pelvis = world
            .bones
            .iter()
            .position(|bone| bone.part == BonePart::Pelvis)
            .unwrap();
        let muscle = world
            .bone_attachments
            .iter()
            .find(|tie| tie.bone == pelvis && whole[tie.point])
            .expect("the hips' muscle is tied to them")
            .point;
        let skin = world
            .attachments
            .iter()
            .find(|tie| whole[tie.skin_point])
            .expect("the skin is tied to the muscle")
            .skin_point;
        for tie in &mut world.bone_attachments {
            tie.broken |= tie.point == muscle;
        }
        for tie in &mut world.attachments {
            tie.broken |= tie.skin_point == skin;
        }
        let after = carried(&mut world);
        let changed: Vec<usize> = (0..whole.len())
            .filter(|&index| whole[index] != after[index])
            .collect();
        let mut loose = vec![muscle, skin];
        loose.sort_unstable();
        assert_eq!(changed, loose);
    }

    /// Nor any that has strayed from its place on it, however it still hangs
    /// on: of a fighter's hip not a point 40 px off its place, but one 20 off.
    #[test]
    fn a_fighter_s_bone_carries_no_flesh_that_has_strayed() {
        let mut world = create_lone_boxer(Materials::default());
        world.measure_bone_pieces();
        let pelvis = world.bodies[0].fighter.as_ref().expect("a fighter").pelvis;
        let (point, _) = world.side_flesh[pelvis][0];
        let place = world.points[point].previous;
        for (off, carried) in [(20.0, true), (40.0, false)] {
            world.points[point].previous.x = place.x + off;
            world.measure_bone_pieces();
            let carries = world.side_flesh[pelvis]
                .iter()
                .any(|&(index, _)| index == point);
            assert_eq!(carries, carried, "{off} px off its place");
        }
    }

    /// The flesh inside a fighter's fist weighs in the fist it moves, with
    /// every tie of it cut.
    #[test]
    fn a_fighter_s_fist_weighs_all_the_flesh_inside_it() {
        let mut world = create_lone_boxer(Materials::default());
        let hand = world.bodies[0].fighter.as_ref().expect("a fighter").hands[0];
        let inside: Vec<usize> = (0..world.points.len())
            .filter(|&index| {
                world.moves_as_bone(index) && world.point_holds[index].posture.bones[0] == hand
            })
            .collect();
        assert!(!inside.is_empty(), "the fist holds no flesh");
        for tie in &mut world.attachments {
            tie.broken |= inside.contains(&tie.skin_point);
        }
        for tie in &mut world.bone_attachments {
            tie.broken |= inside.contains(&tie.point);
        }
        world.measure_bone_pieces();
        let flesh: f64 = inside.iter().map(|&index| world.points[index].mass).sum();
        let fist = world.bone_pieces[hand].as_ref().expect("a piece").mass;
        let least = flesh + world.bones[hand].mass;
        assert!(fist >= least, "the fist weighs {fist}, less than {least}");
    }

    /// A fighter's wrist that has slipped out of place stays in its socket
    /// while the fighter goes on jabbing at the air: its hand is held within
    /// a play of where the whole wrist held it (`solve_side_play`), and
    /// comes about half the wrist's rest gap further from the forearm at the
    /// most. Held by the gap between its anchors alone, with 18 px of
    /// slack (`fighter_slip_play` 0), the same jabs pull the slack
    /// taut, which reads as a stretch, slips the wrist further, lengthens
    /// the slack, and tears it. (Joints solved one by one: a skeleton solved
    /// whole slips at none.)
    #[test]
    fn a_fighter_s_slipped_wrist_stays_in_its_socket() {
        let jabbing = |play: f64| {
            // Out of each other's reach.
            let mut world = many_falls::fighters_on(&many_falls::joint_by_joint(), 1.2);
            world.materials.fighter_slip_play = play;
            let rig = world.bodies[0].fighter.clone().unwrap();
            let wrist = rig.hinge(Hinge::Wrist(Side::Lead));
            world.bone_joints[wrist].subluxated = true;
            world.bone_joints[wrist].subluxation = 0.3;
            let dt = world.materials.fixed_dt;
            let mut stretched: f64 = 0.0;
            for step in 0..300 {
                let mut input = InputState::default();
                if step >= 60 && step % 40 == 30 {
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
            stretched < 0.6,
            "the slipped wrist came {:.0}% past its rest gap",
            stretched * 100.0
        );
        let (torn, _) = jabbing(0.0);
        assert!(
            torn,
            "held by its gap alone, the slipped wrist no longer tears: this test shows nothing"
        );
    }

    /// The link between the pieces of a broken shin weighs each as the joint at
    /// its other end does, the knee and the ankle: with its flesh. Weighing them
    /// apart, the link and the knee drove the piece between them ever faster
    /// (`holds_sides`).
    #[test]
    fn a_break_weighs_its_pieces_as_their_joints_do() {
        let mut world = create_lone_boxer(Materials::default());
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let shin = rig.shins[Side::Rear.index()];
        let strong = world.bones[shin].fracture_impulse;
        world.fracture_bone(shin, 0.3, Vec2 { x: 1.0, y: 0.0 }, strong * 1.1);
        let link = (world.bone_joints.iter())
            .position(|joint| joint.fracture_link)
            .expect("its pieces are linked");
        world.measure_bone_pieces();
        world.measure_joint_sides();
        let pieces = |joint: usize| -> Vec<(usize, f64)> {
            let sides = world.joint_sides[joint].as_ref();
            let sides = sides.expect("it holds its bones with their flesh");
            (sides.pieces().iter())
                .map(|piece| (piece.bone, piece.mass))
                .collect()
        };
        let halves = pieces(link);
        assert_eq!(halves[0], pieces(rig.hinge(Hinge::Knee(Side::Rear)))[1]);
        assert_eq!(halves[1], pieces(rig.hinge(Hinge::Ankle(Side::Rear)))[0]);
        for (bone, mass) in halves {
            let own = world.bones[bone].mass;
            assert!(mass > 2.0 * own, "{mass:.1} with its flesh, {own:.1} alone");
        }
    }

    /// A side-view fighter's neck held at its own, softer rate, as a real
    /// neck holds a head (`Materials::neck_pin_hertz`), slips out of place
    /// by the load its hold carries, not by how far that hold gives
    /// (`World::stretch_under_load`): its anchors pulled twice their rest
    /// gap apart, which slips the neck held as every joint, it holds; pulled
    /// as far as its hold then carries the load that slips the other, it
    /// slips too. (Joints solved one by one.)
    #[test]
    fn a_soft_neck_slips_by_its_load_not_by_its_give() {
        let slipped = |hertz: f64, stretch: f64| {
            let mut settings = many_falls::joint_by_joint();
            settings.push(("neck_pin_hertz".to_string(), hertz.to_string()));
            // Out of each other's reach.
            let mut world = many_falls::fighters_on(&settings, 1.2);
            let rig = world.bodies[0].fighter.clone().unwrap();
            let neck = rig.hinge(Hinge::Neck);
            let joint = world.bone_joints[neck];
            let (a, b) = (world.bones[joint.a], world.bones[joint.b]);
            let apart = subtract(bone_point(b, joint.t_b), joint_seat(&joint, &a, a.a, a.b));
            let now = hypot(apart.x, apart.y);
            let shift = scale(apart, (stretch * joint.rest - now) / now);
            let bone = &mut world.bones[joint.b];
            (bone.a, bone.b) = (add(bone.a, shift), add(bone.b, shift));
            world.bones[joint.a].load = 0.0;
            world.bones[joint.b].load = 0.0;
            world.judge_bone_joints();
            world.bone_joints[neck].subluxated
        };
        assert!(
            slipped(0.0, 2.0),
            "the neck held as every joint does not slip at twice its rest gap: this test shows nothing"
        );
        assert!(
            !slipped(17.0, 2.0),
            "the soft neck slipped by how far its hold gave"
        );
        let every = Materials::default().bone_joint_hertz * SIDE_HOLD_STIFFENING;
        let as_loaded = 1.0 + 1.01 * (every / 17.0).powi(2);
        assert!(
            slipped(17.0, as_loaded),
            "the soft neck did not slip under the load that slips the neck held as every joint"
        );
    }
}
