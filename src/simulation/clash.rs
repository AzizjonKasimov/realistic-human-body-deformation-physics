//! Where two bodies' limbs meet, they press on each other's bones through the
//! flesh between them. The skins of two fighters push each other apart
//! (`outline.rs`), but skin moves only skin and the muscle under it: two arms
//! driven into each other by a punch's muscles, as two fighters punching a
//! few steps apart drive their guards elbow into elbow, ran their bones on
//! through each other's flesh until the bones crossed, the skin crumpled, and
//! bone showed.
//!
//! So each bone of a limb, and the skull, is a capsule as thick as the flesh
//! round it (a skull's, which lies nearer the back of the head than the face,
//! as thick each way round it as the head's flesh lies that way:
//! `flesh_toward`), and where two bodies' capsules overlap they are pushed
//! apart as Box2D v3 pushes two bodies' shapes apart (Erin Catto, MIT,
//! `contact_solver.c`: a soft contact at 30 Hz, damped tenfold, pushing out no
//! faster than 3 m/s, speculative before they touch), on the bone and the
//! flesh held to it as one piece, in the same pass as the muscles that drive
//! the limbs, so a driven arm is stopped or turned aside by the other instead
//! of passing through. A punching arm pressed hard gives way
//! (`World::block_punch`).
//!
//! All the pairs are pushed apart at once, each from where things stood as
//! the pass began, so that neither of two fighters is solved first. A piece
//! pressed at several places at once and pushed at each as if that were the
//! only one is pushed too hard by all of them together: seen from the side,
//! two fighters' limbs lie in one plane, and an arm pressed on another at
//! seven places was pushed seven times too hard, back and forth harder each
//! pass, until within one step the arms flew apart at three kilometres a
//! second. So a piece shares its weight among the places it is pressed, each
//! place pushing only its share, as a solver that takes its contacts all at
//! once splits a body's mass among them (Tonge, Benevolenski and Voroshilov,
//! "Mass Splitting for Jitter-Free Parallel Rigid Body Simulation", SIGGRAPH
//! 2012).

use super::sides::BonePiece;
use super::soft::Softness;
use super::*;

/// How stiff the push between two limbs is, in hertz, and how damped: Box2D's
/// contact softness (`b2_contactHertz`, `contactDampingRatio`), capped at a
/// quarter of the substep's rate as it caps it.
const CLASH_HERTZ: f64 = 30.0;
const CLASH_DAMPING_RATIO: f64 = 10.0;

/// The fastest an overlap of two limbs is pushed apart, in metres a second:
/// Box2D's `contactSpeed`, as the skin's own contact (`OUTLINE_PUSH_SPEED`).
const CLASH_PUSH_SPEED: f64 = 3.0;

/// How hard, in newtons, another body may press on an arm its punch drives
/// before the punch gives way: driven on at full strength into an arm held
/// there, a punching arm pressed it into its own body until a forearm's bone
/// came out through its skin, the hips' hold pushing behind both. Since the
/// arms' joints hold their bones with their flesh (`sides.rs`), the guard a
/// punch rides over presses back with the arm's weight: at 400 N the punch
/// gave way to it short of the head, and at 800 N punches thrown again and
/// again pressed on into the guard until a wrist tore.
const CLASH_BLOCK_FORCE: f64 = 600.0;

/// How many ways round a bone its flesh is measured (`BoneSegment::flesh_round`):
/// every eighth of a turn, from beyond its `b` end, counterclockwise.
/// Measured as one thickness all round, a skull, which lies nearer the back
/// of the head than the face, met a fist at the flesh of the back of the
/// head: after a cross landed on the jaw the hand's bone drove about 11 px
/// (3.5 cm) on through its own knuckles' flesh before the skull's flesh
/// stopped it, and the hand's flesh tore off its bone a few punches a
/// minute.
pub const FLESH_WAYS: usize = 8;

/// The way round bone `along` (from its `a` end to its `b`) that `off`
/// points, in [`FLESH_WAYS`]ths of a turn from beyond its `b` end,
/// counterclockwise.
fn way_round(along: Vec2, off: Vec2) -> f64 {
    let turn = libm::atan2(cross(along, off), dot(along, off));
    turn / (2.0 * PI) * FLESH_WAYS as f64
}

/// How far `bone`'s flesh reaches from it the way `way` points, as built:
/// its flesh measured each way round it (`flesh_round`), between the two
/// nearest ways in proportion, its flesh all round (`flesh`) where none of
/// its skin lies a way.
pub(super) fn flesh_toward(bone: &BoneSegment, way: Vec2) -> f64 {
    let along = subtract(bone.b, bone.a);
    if bone.flesh_round == [0.0; FLESH_WAYS]
        || dot(along, along) <= EPSILON
        || dot(way, way) <= EPSILON
    {
        return bone.flesh;
    }
    let turn = way_round(along, way);
    let below = libm::floor(turn);
    let share = turn - below;
    let at = |way: f64| {
        let index = (way as i64).rem_euclid(FLESH_WAYS as i64) as usize;
        let flesh = bone.flesh_round[index];
        if flesh > 0.0 {
            flesh
        } else {
            bone.flesh
        }
    };
    at(below) * (1.0 - share) + at(below + 1.0) * share
}

/// `flesh_round` as a mirror image of the body has it: each way turned the
/// other way round.
pub(super) fn mirrored_flesh(round: [f64; FLESH_WAYS]) -> [f64; FLESH_WAYS] {
    std::array::from_fn(|way| round[(FLESH_WAYS - way) % FLESH_WAYS])
}

/// A bone of one body and a bone of another whose flesh overlaps, or may
/// overlap within this substep, and how they press on each other.
#[derive(Clone, Debug)]
pub(super) struct Clash {
    /// The two bones and the flesh held to each, moved as one piece.
    sides: [ClashSide; 2],
    /// From the first bone toward the second, where they come closest.
    normal: Vec2,
    /// The flesh both carry, axis to axis: how near the bones may come.
    reach: f64,
    /// How readily each side moves along `normal` where the bones come closest,
    /// one over its mass there: its piece alone, or, where a landed arm presses,
    /// with its whole skeleton (`World::skeleton_gives`).
    gives: [f64; 2],
    /// The impulse it has given this substep, pushing them apart.
    impulse: f64,
    /// For an arm whose blow is passing to the head it struck: which side it is,
    /// since it alone is pushed (`landed_fists.rs`).
    only: Option<usize>,
}

/// One side of a [`Clash`]: a bone and the flesh held to it as one piece.
#[derive(Clone, Debug)]
struct ClashSide {
    bone: usize,
    /// Where along the bone, from its `a` end, the two bones come closest.
    along: f64,
    /// The bone met with its share of the flesh, the piece the joints hold
    /// it by (`World::measure_bone_pieces`).
    piece: BonePiece,
    /// From the piece's centre of mass to where the bones come closest.
    lever: Vec2,
}

impl Clash {
    /// Whether it pushes side `at`.
    fn pushes(&self, at: usize) -> bool {
        self.only.is_none_or(|only| only == at)
    }
}

/// Whether `bone` is of a fighter's neck, or of its chest where the rib cage is
/// under the skin: the vertebrae whose flesh is measured each way round them
/// (`World::measure_flesh_round`).
fn is_trunk(bone: &BoneSegment) -> bool {
    bone.part == BonePart::Spine && bone.flesh_round != [0.0; FLESH_WAYS]
}

/// Whether `bone` is of an arm.
fn is_arm(bone: &BoneSegment) -> bool {
    matches!(
        bone.part,
        BonePart::UpperArm | BonePart::Forearm | BonePart::Hand
    )
}

/// Which of the two bones, 0 or 1, is of an arm that meets the other's skull, neck
/// or chest, if one is.
fn arm_on_a_body(a: &BoneSegment, b: &BoneSegment) -> Option<usize> {
    [(a, b), (b, a)].into_iter().position(|(arm, struck)| {
        is_arm(arm) && (struck.part == BonePart::Skull || is_trunk(struck))
    })
}

/// Where along two segments, from `a0` and `b0`, they come closest, and the
/// two closest points: where they cross, the crossing.
fn closest_between(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> (f64, f64, Vec2, Vec2) {
    let pair = closest_segment_points(a0, a1, b0, b1);
    (pair.t_a, pair.t_b, pair.point_a, pair.point_b)
}

impl World {
    /// Measures, once, how thick each bone's flesh is: the middle distance
    /// from the bone to the points of the skin's outline that keep their
    /// place mostly on it, as built.
    pub(super) fn measure_bone_flesh(&mut self) {
        for (bone, mut reach) in self.held_skin_reaches().into_iter().enumerate() {
            reach.sort_by(|p, q| p.0.total_cmp(&q.0));
            self.bones[bone].flesh = reach.get(reach.len() / 2).map_or(0.0, |&(gap, _)| gap);
        }
    }

    /// Measures, once, how thick the flesh of `bones` of a side-view fighter is
    /// each way round them (`flesh_round`): the middle distance from each to the
    /// points of the skin's outline that keep their place mostly on it and lie
    /// that way from the nearest place on it, as built. Its skull lies nearer the
    /// back of the head than the face (13 px of flesh over the crown, 19-24
    /// behind, 33-39 toward the face and the jaw), and its neck's bone and its
    /// chest's vertebrae near the back of theirs. A limb's bone lies in the
    /// middle of its flesh, about as deep all round (a fighter's forearm 13-15
    /// px every way, its hand 12-15, its shin 16-20), and keeps one thickness.
    pub(super) fn measure_flesh_round(&mut self, bones: &[usize]) {
        for (bone, reach) in self.held_skin_reaches().into_iter().enumerate() {
            if !bones.contains(&bone) {
                continue;
            }
            self.bones[bone].flesh_round = std::array::from_fn(|way| {
                let mut gaps: Vec<f64> = reach
                    .iter()
                    .filter(|&&(_, at)| at == way)
                    .map(|&(gap, _)| gap)
                    .collect();
                gaps.sort_by(f64::total_cmp);
                gaps.get(gaps.len() / 2).copied().unwrap_or(0.0)
            });
        }
    }

    /// For each bone, how far from it, as built, lies each point of the
    /// skin's outline that keeps its place mostly on it, and which way round
    /// it from the nearest place on it ([`FLESH_WAYS`]).
    fn held_skin_reaches(&self) -> Vec<Vec<(f64, usize)>> {
        let mut reaches: Vec<Vec<(f64, usize)>> = vec![Vec::new(); self.bones.len()];
        for outline in &self.outlines {
            for &index in outline.points() {
                let point = self.points[index];
                if point.layer != TissueLayer::Skin || point.is_ghost() {
                    continue;
                }
                let binding = self.point_holds[index].posture;
                for slot in 0..2 {
                    let bone = binding.bones[slot];
                    if binding.weights[slot] < 0.5 {
                        continue;
                    }
                    if let Some(segment) = self.bones.get(bone) {
                        let along = subtract(segment.home_b, segment.home_a);
                        let nearest = lerp(
                            segment.home_a,
                            segment.home_b,
                            segment_t(point.home, segment.home_a, segment.home_b),
                        );
                        let off = subtract(point.home, nearest);
                        let way = (libm::round(way_round(along, off)) as i64)
                            .rem_euclid(FLESH_WAYS as i64)
                            as usize;
                        reaches[bone].push((
                            distance_to_segment(point.home, segment.home_a, segment.home_b),
                            way,
                        ));
                    }
                }
            }
        }
        reaches
    }

    /// Whether bone `index` meets other bodies' limbs: a whole bone of an
    /// arm or a leg, or the skull, with flesh round it; and, for the arm of a
    /// punch that has landed, the neck and the chest (`is_trunk`). The hand of
    /// an arm whose punch is on its way out meets only another such fist
    /// (`punching_fist`); on anything else it is left to its knuckles, which
    /// land as the bare fist does (`land_fist`). Coming back, left out, it
    /// sank into the arm that had blocked it.
    fn clashes_with_others(&self, index: usize) -> bool {
        let Some(bone) = self.bones.get(index) else {
            return false;
        };
        let limb_part = matches!(
            bone.part,
            BonePart::UpperArm
                | BonePart::Forearm
                | BonePart::Hand
                | BonePart::Thigh
                | BonePart::Shin
                | BonePart::Foot
                | BonePart::Skull
        );
        (limb_part || is_trunk(bone))
            && bone.flesh > 0.0
            && !bone.fractured
            && !bone.splinter
            && !bone.pinned
    }

    /// Whether bone `index` is the fist of a punch still on its way out.
    /// Two such fists meet bone on bone, as two arms do: left both to their
    /// knuckles, crossing punches' fists rode over each other, and one
    /// folded the other's hand back until the wrist tore.
    fn punching_fist(&self, index: usize) -> bool {
        self.bones.get(index).is_some_and(|bone| {
            bone.part == BonePart::Hand && self.fist_in_flight(bone.body as usize, bone.limb)
        })
    }

    /// Whether one of the two bones is of the arm of a punch that has landed
    /// (`World::landed_arm`), and the other of a skull, a neck or a chest.
    fn landed_arm_on_a_body(&self, a: &BoneSegment, b: &BoneSegment) -> bool {
        arm_on_a_body(a, b).is_some_and(|at| {
            let arm = [a, b][at];
            self.landed_arm(arm.body as usize, arm.limb)
        })
    }

    /// Why bones `first` and `second` pass each other over the substep under way,
    /// however near they come; none if they press on each other.
    pub(super) fn pass_each_other(&self, first: usize, second: usize) -> Option<&'static str> {
        let (a, b) = (self.bones[first], self.bones[second]);
        if a.body == b.body {
            return Some("of one body");
        }
        // A fist on its way out is left to its knuckles, which land on what it is aimed at, or pass
        // it; and where it can land, on an arm that blocks it.
        let fists = [self.punching_fist(first), self.punching_fist(second)];
        let (fist, met) = if fists[0] { (&a, &b) } else { (&b, &a) };
        if fists[0] != fists[1]
            && (!self.of_a_guard(met) || self.can_land(fist.body as usize, fist.limb))
        {
            return Some("a fist on its way");
        }
        if self.kick_meets(&a, &b) || self.kick_meets(&b, &a) {
            return Some("a kick, which meets a head or a guard skeleton on skeleton");
        }
        let landed = self.landed_arm_on_a_body(&a, &b);
        if landed && self.landed_arms_pass() {
            return Some("a landed arm");
        }
        // A fist that landed stays outside what it hit, whatever else of its arm lies across that.
        if self.fist_at_its_target(first, second) || self.fist_at_its_target(second, first) {
            return None;
        }
        // The neck and the chest are met by such an arm alone: skin on
        // skin stops the rest, but a fist that slid down off a chin sank
        // 6 to 9 cm into the throat, and the skin behind it tore.
        if (is_trunk(&a) || is_trunk(&b)) && !landed {
            return Some("a trunk and no landed arm");
        }
        // A fighter's arm held beside it is out of the other's way,
        // and two punching arms pass each other (`World::parts_meet`).
        (!self.parts_meet((a.body, a.sheet), (b.body, b.sheet)))
            .then_some("parts out of each other's way")
    }

    /// Finds, as this substep begins, the bones of different bodies whose
    /// flesh overlaps or may overlap before it ends, and how hard each side
    /// is to move there.
    pub(super) fn measure_clashes(&mut self, h: f64) {
        self.clashes.clear();
        if self.bodies.len() < 2 {
            return;
        }
        self.decide_which_fists_can_land(h);
        let candidates: Vec<usize> = (0..self.bones.len())
            .filter(|&index| self.clashes_with_others(index))
            .collect();
        for (slot, &first) in candidates.iter().enumerate() {
            for &second in &candidates[slot + 1..] {
                let (a, b) = (self.bones[first], self.bones[second]);
                if self.pass_each_other(first, second).is_some() {
                    continue;
                }
                // A landed punch hits the head once, by its blow, and while that
                // passes its arm is kept off the skull without pushing it
                // (`landed_fists.rs`): both pushing the head, one hit counted
                // twice.
                let only = arm_on_a_body(&a, &b).filter(|&at| self.blow_passes([&a, &b][at]));
                let (t_a, t_b, p_a, p_b) =
                    closest_between(a.previous_a, a.previous_b, b.previous_a, b.previous_b);
                let apart = distance(p_a, p_b);
                // Nearly crossed, the normal is the way the second body
                // stands from the first.
                let normal = if apart > EPSILON {
                    scale(subtract(p_b, p_a), 1.0 / apart)
                } else {
                    let toward = self.midline_of(b.body as usize).unwrap_or(0.0)
                        - self.midline_of(a.body as usize).unwrap_or(0.0);
                    Vec2 {
                        x: if toward >= 0.0 { 1.0 } else { -1.0 },
                        y: 0.0,
                    }
                };
                // The flesh each carries the way the other lies.
                let reach = flesh_toward(&a, normal) + flesh_toward(&b, scale(normal, -1.0));
                // How far the two could close within the substep.
                let velocity = |bone: &BoneSegment, t: f64| {
                    lerp(
                        scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                        scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                        t,
                    )
                };
                let closing_velocity = subtract(velocity(&a, t_a), velocity(&b, t_b));
                let margin = hypot(closing_velocity.x, closing_velocity.y) * h;
                if apart > reach + margin {
                    continue;
                }
                let (Some(side_a), Some(side_b)) = (
                    self.clash_side(first, t_a, p_a),
                    self.clash_side(second, t_b, p_b),
                ) else {
                    continue;
                };
                let turning = |side: &ClashSide| {
                    let arm = side.lever.x * normal.y - side.lever.y * normal.x;
                    1.0 / side.piece.mass + arm * arm / side.piece.inertia
                };
                // A landed arm presses with all that is behind it, and what it
                // presses gives with all that it is jointed to. Taken as the hand
                // alone, half a kilogram, each push stopped only part of what drove
                // the fist on, and it crept into the head it pressed.
                let landed = self.landed_arm_on_a_body(&a, &b);
                let gives =
                    [(first, &side_a, p_a), (second, &side_b, p_b)].map(|(bone, side, at)| {
                        let whole = landed.then(|| self.skeleton_gives(bone, at, normal));
                        whole.flatten().unwrap_or_else(|| turning(side))
                    });
                self.clashes.push(Clash {
                    sides: [side_a, side_b],
                    normal,
                    reach,
                    gives,
                    impulse: 0.0,
                    only,
                });
            }
        }
    }

    /// A line for each pair of limbs pressing on each other as a substep
    /// `h` long ends: the two bones, how hard they pressed, in newtons, and
    /// how far apart their axes stand against the flesh both carry. For the
    /// tools that look for what flung a bone (`World::traced_clashes`).
    pub(super) fn clash_lines(&self, h: f64) -> Vec<String> {
        let newtons = self.newtons();
        self.clashes
            .iter()
            .map(|clash| {
                let name = |side: &ClashSide| {
                    let bone = self.bones[side.bone];
                    format!(
                        "bone {} ({} of body {}, {:?})",
                        side.bone,
                        bone.part.name(),
                        bone.body,
                        bone.limb,
                    )
                };
                let [first, second] = &clash.sides;
                let (a, b) = (self.bones[first.bone], self.bones[second.bone]);
                let apart = dot(
                    subtract(lerp(b.a, b.b, second.along), lerp(a.a, a.b, first.along)),
                    clash.normal,
                );
                format!(
                    "{} on {}: {:.0} N, {:.1} px apart against {:.1}",
                    name(&clash.sides[0]),
                    name(&clash.sides[1]),
                    clash.impulse / h / newtons,
                    apart,
                    clash.reach
                )
            })
            .collect()
    }

    /// The two bones of each pair of limbs of two bodies pressing on each
    /// other as a substep ends, and the push the first took from the second
    /// over it, in newton-seconds (`World::weigh_pushes`).
    pub(super) fn clash_pushes(&self) -> Vec<(usize, usize, Vec2)> {
        let newton_seconds = 1.0 / self.newtons();
        self.clashes
            .iter()
            .filter(|clash| clash.impulse != 0.0)
            .map(|clash| {
                let [first, second] = &clash.sides;
                // `normal` points from the first to the second.
                let push = scale(clash.normal, -clash.impulse * newton_seconds);
                (first.bone, second.bone, push)
            })
            .filter(|&(first, second, _)| self.bones[first].body != self.bones[second].body)
            .collect()
    }

    /// The bones of the arms kept off the skull they struck while their blow
    /// passes (`Clash::only`), and what pushed each over the substep just solved,
    /// in the engine's units of momentum.
    pub(super) fn arms_kept_off_skulls(&self) -> Vec<(usize, Vec2)> {
        (self.clashes.iter())
            .filter_map(|clash| {
                let side = clash.only?;
                let push = if side == 0 {
                    -clash.impulse
                } else {
                    clash.impulse
                };
                Some((clash.sides[side].bone, scale(clash.normal, push)))
            })
            .collect()
    }

    /// Whether bone `bone` is part of an arm whose punch is on its way out,
    /// met by another body's bone `other`.
    fn punching_arm(&self, bone: usize, other: usize) -> bool {
        let (Some(bone), Some(other)) = (self.bones.get(bone), self.bones.get(other)) else {
            return false;
        };
        bone.body != other.body
            && matches!(
                bone.part,
                BonePart::UpperArm | BonePart::Forearm | BonePart::Hand
            )
            && self.striking_out(bone.body as usize, bone.limb)
    }

    /// Whether bone `index` is of a limb hanging limp (`World::let_limb_go`)
    /// or of a body knocked out (`knockout.rs`), which knocked aside blocks
    /// no punch: held at its joints with its flesh, a dropped guard's
    /// hanging hand pressed on the punching arm going over it harder than an
    /// arm gives way to, and the punch turned back short of the head.
    fn hangs_limp(&self, index: usize) -> bool {
        self.bones
            .get(index)
            .is_some_and(|bone| self.muscles_let_go(bone.body as usize, bone.limb))
    }

    /// Bone `index` with its share of the flesh, the piece the joints hold
    /// it by (`World::measure_bone_pieces`), as the substep began, pressed at
    /// `at`, `along` the bone. The joints carry the push on to the bones
    /// beyond: held on their light bones alone, a punching forearm pressed
    /// on its own, its hand left behind, pulled the wrist apart, and the
    /// bones out to the hand were pushed with it.
    fn clash_side(&self, index: usize, along: f64, at: Vec2) -> Option<ClashSide> {
        let piece = self.bone_pieces.get(index)?.clone()?;
        let lever = subtract(at, piece.centre);
        Some(ClashSide {
            bone: index,
            along,
            piece,
            lever,
        })
    }

    /// Pushes apart every pair of limbs whose flesh overlaps, as Box2D's
    /// soft contact does, each pair by how fast and how far it presses from
    /// where things stand as this pass reaches it, all at once (Jacobi), so
    /// that two fighters pressing on each other are solved alike, neither
    /// first, each piece sharing its weight among the pairs pressing on it
    /// (the module's own words say why). A punching arm pressed harder than
    /// `CLASH_BLOCK_FORCE` gives way (`World::block_punch`).
    pub(super) fn solve_clashes(&mut self, h: f64) {
        if self.clashes.is_empty() {
            return;
        }
        let hertz = CLASH_HERTZ.min(0.25 / h);
        let softness = Softness::new(2.0 * PI * hertz, CLASH_DAMPING_RATIO, h);
        let max_push = CLASH_PUSH_SPEED * 1000.0 / self.mm_per_px();
        // How far apart and how fast each pair stands as the pass begins,
        // and how many pressing pairs each piece is in: a pair presses if it
        // has pushed already this substep, or would now.
        let mut pressed = vec![0.0_f64; self.bones.len()];
        let measured: Vec<(f64, f64)> = self
            .clashes
            .iter()
            .map(|clash| {
                let [first, second] = &clash.sides;
                let (a, b) = (self.bones[first.bone], self.bones[second.bone]);
                let gap = dot(
                    subtract(lerp(b.a, b.b, second.along), lerp(a.a, a.b, first.along)),
                    clash.normal,
                ) - clash.reach;
                let velocity = |bone: &BoneSegment, t: f64| {
                    lerp(
                        scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                        scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                        t,
                    )
                };
                let speed = dot(
                    subtract(velocity(&b, second.along), velocity(&a, first.along)),
                    clash.normal,
                );
                let presses = clash.impulse > 0.0
                    || softness.contact_impulse(1.0, speed, gap, 0.0, max_push, h) > 0.0;
                if presses {
                    for (at, side) in clash.sides.iter().enumerate() {
                        if clash.pushes(at) {
                            pressed[side.bone] += 1.0;
                        }
                    }
                }
                (gap, speed)
            })
            .collect();
        let mut pushes = Vec::with_capacity(self.clashes.len());
        for (index, clash) in self.clashes.iter_mut().enumerate() {
            let (gap, speed) = measured[index];
            // Each side it pushes as heavy as its share of its piece.
            let gives: f64 = (0..2)
                .filter(|&at| clash.pushes(at))
                .map(|at| pressed[clash.sides[at].bone].max(1.0) * clash.gives[at])
                .sum();
            let normal_mass = 1.0 / gives;
            let impulse =
                softness.contact_impulse(normal_mass, speed, gap, clash.impulse, max_push, h);
            let total = (clash.impulse + impulse).max(0.0);
            let applied = total - clash.impulse;
            clash.impulse = total;
            if applied != 0.0 {
                pushes.push((index, scale(clash.normal, applied)));
            }
        }
        let clashes = std::mem::take(&mut self.clashes);
        for (index, push) in pushes {
            let clash = &clashes[index];
            for (at, push) in [scale(push, -1.0), push].into_iter().enumerate() {
                if clash.pushes(at) {
                    let side = &clash.sides[at];
                    self.push_piece(&side.piece, side.lever, push, h);
                }
            }
        }
        self.clashes = clashes;
        // What holds a landed fist (`World::hold_landed_fists`) reads how it goes with
        // its whole arm.
        if self.clashes.iter().any(|clash| clash.only.is_some()) {
            self.solve_skeletons(h);
        }
        self.debug.limb_clashes = self.clashes.len() as i32;
        let newtons = self.newtons();
        // A fighter's punching arm is pressed by all the pairs pressing on it
        // together: each arm with how hard in all, and the pair that pressed
        // it hardest.
        let mut arms: Vec<((u8, Limb), f64, (usize, usize, f64))> = Vec::new();
        for clash in &self.clashes {
            let force = clash.impulse / h / newtons;
            self.debug.max_clash_force = self.debug.max_clash_force.max(force);
            let [first, second] = &clash.sides;
            for (side, other) in [(first, second.bone), (second, first.bone)] {
                let bone = side.bone;
                if force <= 0.0 || !self.punching_arm(bone, other) || self.hangs_limp(other) {
                    continue;
                }
                let arm = (self.bones[bone].body, self.bones[bone].limb);
                match arms.iter_mut().find(|(known, ..)| *known == arm) {
                    Some((_, total, hardest)) => {
                        *total += force;
                        if force > hardest.2 {
                            *hardest = (bone, other, force);
                        }
                    }
                    None => arms.push((arm, force, (bone, other, force))),
                }
            }
        }
        for (_, total, (bone, other, _)) in arms {
            if total > CLASH_BLOCK_FORCE {
                self.block_punch(bone, other, Measure::Force, total, CLASH_BLOCK_FORCE);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// A skull lies nearer the back of the head than the face, and meets
    /// another body's limb at the flesh lying that way (`flesh_toward`): a
    /// fist landing on the face or the jaw at that flesh, a third deeper than
    /// all round, and one at the back of the head at less. So do the neck and
    /// the chest, which the arm of a landed punch meets (`is_trunk`): their
    /// bones lie near the back, under a throat and a breast far deeper than
    /// what is behind them. Both fighters alike, the second built as the first's
    /// mirror image. A limb's bone, in the middle of its flesh, meets one at its
    /// flesh all round.
    #[test]
    fn a_skull_meets_a_fist_at_its_face() {
        let world = create_side_fighters(Materials::default());
        let mut skulls = Vec::new();
        let mut trunks = [Vec::new(), Vec::new()];
        for bone in &world.bones {
            // The other fighter stands the way this one faces.
            let facing = if world.bodies[bone.body as usize].mirrored {
                -1.0
            } else {
                1.0
            };
            let toward = |x: f64, y: f64| {
                let length = hypot(x, y);
                flesh_toward(
                    bone,
                    Vec2 {
                        x: x * facing / length,
                        y: y / length,
                    },
                )
            };
            if is_trunk(bone) {
                let (front, behind) = (toward(1.0, 0.0), toward(-1.0, 0.0));
                assert!(
                    front > 2.0 * behind,
                    "body {}: a throat or a breast of {front:.1} px, {behind:.1} behind it",
                    bone.body
                );
                trunks[bone.body as usize].push([front, behind]);
                continue;
            }
            if bone.part != BonePart::Skull {
                for way in [(1.0, 0.0), (0.0, 1.0), (-0.6, 0.8)] {
                    assert_eq!(toward(way.0, way.1), bone.flesh);
                }
                continue;
            }
            let (face, jaw, back) = (toward(1.0, 0.0), toward(1.0, 0.5), toward(-1.0, 0.0));
            assert!(
                face > 1.3 * bone.flesh && jaw > 1.3 * bone.flesh && back < bone.flesh,
                "body {}: the face {face:.1} px, the jaw {jaw:.1}, the back of the head {back:.1}, all round {:.1}",
                bone.body,
                bone.flesh
            );
            skulls.push([face, jaw, back]);
        }
        assert_eq!(skulls.len(), 2);
        for (first, second) in skulls[0].iter().zip(&skulls[1]) {
            assert!(
                (first - second).abs() < 1.0e-9,
                "the mirror image's skull {skulls:?}"
            );
        }
        // The neck, and the chest's two upper blocks of vertebrae.
        assert_eq!(trunks.each_ref().map(Vec::len), [3, 3]);
        for (first, second) in trunks[0].iter().flatten().zip(trunks[1].iter().flatten()) {
            assert!(
                (first - second).abs() < 1.0e-9,
                "the mirror image's neck and chest {trunks:?}"
            );
        }
    }

    /// Crosses thrown flat out at the other fighter's jaw leave the
    /// punching hand's flesh on its bone, its muscle ties well short of
    /// tearing: met at the flesh of the back of the head, the hand's bone
    /// drove on through its knuckles' flesh after each landing, the ties
    /// slipped 27 mm of the 40 they tear at, and a few tore every minute of
    /// a bout, until the hand's bone showed through the knuckles.
    #[test]
    fn crosses_on_the_jaw_leave_the_hand_s_flesh_on_its_bone() {
        // Near enough for a cross to land, on a head no blow knocks out.
        let materials = Materials {
            knockout_turn: f64::INFINITY,
            knockout_spin: f64::INFINITY,
            rock_even_odds: f64::INFINITY,
            ..Materials::default()
        };
        let mut world = create_side_fighters_at(materials, 0.56);
        let dt = world.materials.fixed_dt;
        let hand = world.bodies[0].fighter.as_ref().expect("a fighter").hands[1];
        let tears_at = world.materials.bone_tie_tear_mm;
        let (mut landed, mut slipped) = (0, 0.0_f64);
        for step in 0..900 {
            let mut input = InputState::default();
            if step % 40 == 25 {
                input.moves[0] = Some((0, Move::Cross));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            landed += world
                .landed_punches()
                .iter()
                .filter(|punch| punch.by == 0 && punch.struck == Struck::Head)
                .count();
            for tie in world.bone_attachments.iter().filter(|tie| tie.bone == hand) {
                slipped = slipped.max(world.bone_tie_slip(tie) * world.mm_per_px());
            }
        }
        let torn = world
            .bone_attachments
            .iter()
            .filter(|tie| tie.bone == hand && tie.broken)
            .count();
        assert!(landed >= 10, "{landed} crosses landed on the head");
        assert!(
            torn == 0 && slipped < 0.6 * tears_at,
            "{landed} crosses on the jaw slipped the hand's ties {slipped:.0} mm and tore {torn}"
        );
    }

    /// Two fighters, the first's cross on its way out with its fist pressed a
    /// centimetre into the other's face, going `speed` metres a second over
    /// the substep just solved, `off` degrees off the way it points, nothing else
    /// moving: the world, the fist's bone, the skull, and how long the substep is.
    fn fist_on_a_face(speed: f64, off: f64) -> (World, usize, usize, f64) {
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        let h = dt / world.materials.substeps.max(1) as f64;
        for step in 0..78 {
            let mut input = InputState::default();
            if step == 70 {
                input.moves[0] = Some((0, Move::Cross));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
        }
        let fighter = |body: usize| world.bodies[body].fighter.clone().expect("a fighter");
        let hand = fighter(0).hands[crate::profile::Side::Rear.index()];
        let skull = fighter(1).skull;
        // The other fighter as it stands, brought to where its face is on
        // the fist: its head to the fist's height, then across by what still
        // parts them, again and again, and a centimetre on.
        let fist = world.fist_skin(hand);
        let head = world.bones[skull].sheet;
        let face: Vec<(usize, usize)> = world
            .springs
            .iter()
            .filter(|spring| spring.layer == TissueLayer::Skin)
            .filter(|spring| {
                let point = world.points[spring.a];
                point.body == 1 && point.sheet == head
            })
            .map(|spring| (spring.a, spring.b))
            .collect();
        let bring = |world: &mut World, x: f64, y: f64| {
            let by = Vec2 { x, y };
            for point in world.points.iter_mut().filter(|point| point.body == 1) {
                point.position = add(point.position, by);
            }
            for bone in world.bones.iter_mut().filter(|bone| bone.body == 1) {
                (bone.a, bone.b) = (add(bone.a, by), add(bone.b, by));
            }
        };
        let height =
            world.bones[hand].b.y - (world.bones[skull].a.y + world.bones[skull].b.y) / 2.0;
        bring(&mut world, 0.0, height);
        loop {
            let at = |point: usize| world.points[point].position;
            let apart = fist
                .iter()
                .flat_map(|&(a, b)| face.iter().map(move |&(c, d)| (a, b, c, d)))
                .map(|(a, b, c, d)| closest_segment_points(at(a), at(b), at(c), at(d)).distance)
                .fold(f64::INFINITY, f64::min);
            if apart < 0.2 {
                break;
            }
            bring(&mut world, -apart, 0.0);
        }
        let centimetre = 10.0 / world.mm_per_px();
        bring(&mut world, -centimetre, 0.0);
        // Everything still, but for the fist.
        for point in &mut world.points {
            point.previous = point.position;
        }
        for bone in &mut world.bones {
            (bone.previous_a, bone.previous_b) = (bone.a, bone.b);
        }
        let bone = world.bones[hand];
        let way = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
        let came = scale(turned(way, off), speed * 1000.0 / world.mm_per_px() * h);
        world.bones[hand].previous_a = subtract(bone.a, came);
        world.bones[hand].previous_b = subtract(bone.b, came);
        for (a, b) in fist {
            for point in [a, b] {
                world.points[point].previous = subtract(world.points[point].position, came);
            }
        }
        world.measure_bone_pieces();
        (world, hand, skull, h)
    }

    /// `way` turned by `degrees`.
    fn turned(way: Vec2, degrees: f64) -> Vec2 {
        let (sin, cos) = libm::sincos(degrees.to_radians());
        Vec2 {
            x: way.x * cos - way.y * sin,
            y: way.x * sin + way.y * cos,
        }
    }

    /// Whether bones `one` and `other` press on each other over the substep under way.
    fn clash_between(world: &World, one: usize, other: usize) -> bool {
        world.clashes.iter().any(|clash| {
            let bones = [clash.sides[0].bone, clash.sides[1].bone];
            bones.contains(&one) && bones.contains(&other)
        })
    }

    /// A fist that comes at the face it is aimed at the way it points lands on it, and one that comes with its side first goes on
    /// past it, beside it as one sees it from the side, and presses on nothing (`mover::Target`): by what it is as the substep begins,
    /// however its hand turns meanwhile. Asked again as the substep ended, a fist was to land by the first answer and not by the
    /// second (2026-12-27).
    #[test]
    fn a_fist_at_a_face_lands_or_passes() {
        for off in [0.0, 60.0, 85.0, 88.0, 92.0, 95.0, 120.0, 180.0] {
            for turns in [-5.0, 0.0, 5.0] {
                let (mut world, hand, skull, h) = fist_on_a_face(6.0, off);
                let limb = world.bones[hand].limb;
                world.measure_clashes(h);
                let pressed = clash_between(&world, hand, skull);
                let bone = world.bones[hand];
                let along = turned(subtract(bone.b, bone.a), turns);
                world.bones[hand].b = add(bone.a, along);
                world.stop_fists_at_the_skin(h);
                world.land_strikes(h, 0.25);
                let landed = !world.fist_in_flight(0, limb);
                let case = format!(
                    "a fist {off} degrees off the way it points, its hand turning by {turns}"
                );
                assert!(!pressed, "{case}, presses");
                assert_eq!(landed, off < 90.0, "{case}: whether it landed");
            }
        }
    }

    /// The picture of a landing is of the moment its fist first touches the skin,
    /// on the way it went once it was stopped there, however it came and its hand
    /// turned: by then the two are as near as a touch, 4 mm, and a sixteenth of the
    /// substep before they were not. Reckoned from how much slower the fist went
    /// once stopped, the moment was as much as three quarters of a substep off, and
    /// in a fight a punch was drawn 5 mm from the skin it hit (2026-12-29).
    #[test]
    fn a_landing_is_drawn_as_its_fist_first_touches() {
        const SHARE: f64 = 0.25;
        let mut seen = 0;
        for speed in [3.0, 6.0, 9.0] {
            for off in [0.0, 30.0, 60.0] {
                for turns in [-8.0, 0.0, 8.0] {
                    let (mut world, hand, _, h) = fist_on_a_face(speed, off);
                    let bone = world.bones[hand];
                    let along = turned(subtract(bone.b, bone.a), turns);
                    world.bones[hand].b = add(bone.a, along);
                    let fist = world.fist_skin(hand);
                    let mut points: Vec<usize> = fist.iter().flat_map(|&(a, b)| [a, b]).collect();
                    points.sort_unstable();
                    points.dedup();
                    for point in points {
                        let from = subtract(world.points[point].position, bone.a);
                        world.points[point].position = add(bone.a, turned(from, turns));
                    }
                    world.measure_bone_pieces();
                    world.stop_fists_at_the_skin(h);
                    let stopped = world.clone();
                    world.land_strikes(h, SHARE);
                    let Some(landed) = world.landed_punches.last().copied() else {
                        continue;
                    };
                    // Half of each edge is the skin of the point at its end.
                    let struck: Vec<(usize, usize)> = (stopped.springs.iter())
                        .filter(|spring| spring.layer == TissueLayer::Skin && !spring.broken)
                        .flat_map(|spring| [(spring.a, spring.b), (spring.b, spring.a)])
                        .filter(|&(end, _)| {
                            let bone = stopped.point_holds[end].posture.bones[0];
                            stopped.points[end].body == 1
                                && bone != MISSING_BONE
                                && !stopped.points[end].is_ghost()
                                && fighter::arm_of_sheet(stopped.points[end].sheet).is_none()
                                && stopped.part_of_fighter(1, bone) == landed.struck
                        })
                        .collect();
                    let apart_mm = |t: f64| {
                        let at = |point: usize| {
                            let point = &stopped.points[point];
                            lerp(point.previous, point.position, t)
                        };
                        fist.iter()
                            .flat_map(|&edge| struck.iter().map(move |&half| (edge, half)))
                            .map(|((a, b), (end, other))| {
                                let end = at(end);
                                let middle = lerp(end, at(other), 0.5);
                                closest_segment_points(at(a), at(b), end, middle).distance
                            })
                            .fold(f64::INFINITY, f64::min)
                            * stopped.mm_per_px()
                    };
                    let drawn = 1.0 - (stopped.solver_progress - landed.at) / SHARE;
                    let case = format!(
                        "at {speed} m/s, {off} degrees off, its hand turning by {turns}: drawn {drawn:.3} of the way through, {:.1} mm off",
                        apart_mm(drawn)
                    );
                    // One held a hair short of a touch is drawn at its nearest.
                    if (0..=16).any(|k| apart_mm(f64::from(k) / 16.0) <= 4.0) {
                        seen += 1;
                        assert!(apart_mm(drawn) <= 4.001, "{case}");
                        let before = drawn - 1.0 / 16.0;
                        assert!(before < 0.0 || apart_mm(before) > 4.0, "{case}, too late");
                    }
                }
            }
        }
        assert!(seen >= 12, "only {seen} fists landed");
    }

    /// A fist on its way out that goes too slowly to land, or not the way it
    /// points, passes the face it is at, and dents nothing; one going fast enough lands. But on an arm of one
    /// who blocks the first presses as any limb does, bone on bone: nothing else stops a punch.
    #[test]
    fn a_fist_that_cannot_land_passes_a_head_and_presses_on_a_guard() {
        for (speed, dents, lands) in [(1.0, false, false), (-6.0, false, false), (6.0, true, true)]
        {
            let (mut world, hand, skull, h) = fist_on_a_face(speed, 0.0);
            let case = format!("a fist at {speed} m/s");
            let limb = world.bones[hand].limb;
            assert!(world.fist_in_flight(0, limb), "{case}: not on its way out");
            world.measure_clashes(h);
            let met = clash_between(&world, hand, skull);
            assert!(!met, "{case}: its bones meet the skull's");
            let mut guarded = world.clone();
            guarded.set_guard(1, true);
            guarded.passing_parts.clear();
            let arm = guarded.bodies[1]
                .fighter
                .as_ref()
                .expect("a fighter")
                .forearms[0];
            let stops = guarded.pass_each_other(hand, arm).is_none();
            assert_eq!(
                stops, !lands,
                "{case}: whether it presses on an arm that blocks"
            );
            let before: Vec<Vec2> = world.points.iter().map(|point| point.position).collect();
            world.stop_fists_at_the_skin(h);
            world.land_strikes(h, 0.25);
            let dent = world
                .points
                .iter()
                .zip(&before)
                .filter(|(point, _)| point.body == 1)
                .map(|(point, &before)| distance(point.position, before))
                .fold(0.0, f64::max);
            assert_eq!(dent > 0.0, dents, "{case}: the face dented {dent:.3} px");
            assert_eq!(
                !world.fist_in_flight(0, limb),
                lands,
                "{case}: whether it landed"
            );
        }
    }
}
