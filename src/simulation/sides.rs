//! Each bone with the flesh held to it, as one piece. Most of a limb's weight is
//! flesh, which hangs on the bones by soft ties; so the skeleton
//! (`one_skeleton.rs`) moves each bone with all of it, and so does whatever else
//! moves a bone: the hold on a settling fighter's hips, a fist, and two
//! bodies' limbs pressing on each other (`clash.rs`). Each moving them by
//! its own reckoning of the flesh, they pushed and pulled the same bone
//! hundreds of pixels each way within a few frames, and it slid out of
//! its skin.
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
//! Flesh that has come loose is no longer the bone's to carry
//! (`World::loose_flesh`): skin come away from the muscle under it, as a
//! cut's flap does, muscle come away from its bone, and any piece cut or torn
//! off (`cut_off.rs`). Swung with the arm as part of it, a flap a knife had
//! cut loose was flung across the window, and random knife cuts flung flesh
//! three times as often. Moved with the pelvis after a hammer had torn it off,
//! the hip's muscle took every correction the hip's joints and hold made and
//! none of the pull of the ties that would have balanced it: a quarter of a
//! kilogram left the body at 35 m/s within a step.

use super::soft::perpendicular;
use super::*;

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

    /// Whether joint `index` holds its bones with their flesh this substep: any
    /// joint not torn or loosened by a break, slipped out of place or not, between
    /// bones that move, a piece of a broken arm or leg bone as well as a whole one,
    /// and the link between such a bone's two pieces (`fracture_bone`). The flesh
    /// round a rib hangs on the whole cage: held with its share of it, a broken one
    /// was spun round its joint and burst his side open.
    pub(super) fn holds_sides(&self, index: usize) -> bool {
        let joint = &self.bone_joints[index];
        let links = joint.fracture_link && !joint.broken;
        (links || self.joint_holds(joint))
            && [joint.a, joint.b].iter().all(|&bone| {
                let bone = &self.bones[bone];
                let of_the_cage = matches!(bone.part, BonePart::Rib | BonePart::Breastbone);
                !bone.pinned && !bone.splinter && !(bone.fractured && of_the_cage)
            })
    }

    /// Measures, as this substep begins, each bone with its share of the flesh held
    /// to it (`share_of`), as one piece: what the skeleton moves (`one_skeleton.rs`)
    /// and what two bodies' limbs push apart (`clash.rs`), so that both move the
    /// same flesh with each bone. Pushed on a piece of its bone and each point's
    /// whole share of it, against a joint holding it with the share `share_of`
    /// gives, the forearm was pushed one way and pulled the other 290 px over ten
    /// frames, and slid out of its skin.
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

    /// Notes, as this substep begins, which bones a joint holds with their flesh
    /// (`side_piece`).
    pub(super) fn measure_side_bones(&mut self) {
        self.side_bones = vec![false; self.bones.len()];
        for index in 0..self.bone_joints.len() {
            let ends = [self.bone_joints[index].a, self.bone_joints[index].b];
            let weighed = |&bone: &usize| matches!(self.bone_pieces.get(bone), Some(Some(_)));
            if self.holds_sides(index) && ends.iter().all(weighed) {
                for bone in ends {
                    self.side_bones[bone] = true;
                }
            }
        }
    }

    /// The piece bone `bone` moves as this substep, where its muscle's ties
    /// pull it with its flesh (`soft.rs`): a bone of a skeleton that a joint holds with
    /// its flesh (`measure_side_bones`). Pulled alone, a
    /// vertebra, a tenth of a kilogram of bone under two of flesh, was moved by
    /// whichever tie pulled it last.
    ///
    /// A bone fixed on another is pulled as that one is (`rib_cage.rs`).
    pub(super) fn side_piece(&self, bone: usize) -> Option<BonePiece> {
        let bone = self.carrier(bone);
        if !self.on_skeleton(bone) || self.side_bones.get(bone) != Some(&true) {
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
        self.shove_skeleton(piece.bone, shift, turn);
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
}
