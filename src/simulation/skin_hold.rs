//! A bone stays inside its own skin. Flesh hangs on the bones by soft ties
//! (`soft.rs`) that tear once the flesh slips far enough off its place, and
//! nothing else kept a bone from passing out through its own skin. Whatever
//! moved the skin without its bone, or the bone without its skin, pulled
//! them apart: a punch's fist landing, whose skin the other fighter's skin
//! stops (`outline.rs`) while the hand's bone coasts on, came out bare
//! through its knuckles for a few frames in most random fights, tearing
//! the ties as it went; a fighter down on a knee, the floor pushing the
//! foot's flesh and its bone up by different amounts each step, had the
//! foot's flesh torn off and thrown into the air; a joint by a broken bone
//! drives the light bone without its flesh (`sides.rs`). Only a closed
//! break's pieces were held in, near the skin.
//!
//! So each place along a bone the normal view draws meets the skin round it
//! from inside, as one body meets another: a contact, as Box2D v3 solves a
//! contact point (Erin Catto, MIT, `contact_solver.c`: speculative before
//! they touch, pushing out no faster than 3 m/s), between the bone and the
//! stretch of skin nearest it, the skin pressing with the muscle the fat
//! ties under it, as the skin of two bodies presses (`outline.rs`). The skin
//! is a wall: it stops the place where the drawing would begin to show the
//! bone, half its stroke inside the skin (or four fifths of how deep it lay
//! as the body was built, where it lay shallower, so nothing at rest is
//! pushed), at the stiffest rate a substep allows. A push on the skin
//! reaches the bone through the flesh, as
//! skeleton-driven soft bodies pass a contact on their surface to the bones
//! inside (Jain and Liu 2011, "Controlling physics-based characters using
//! soft contacts"; Shinar, Schroeder and Fedkiw 2008, "Two-way coupling of
//! rigid and deformable bodies"). Only where the skin is torn or cut, or
//! the flesh at it torn away, or round an open break, can bone come out.
//! Skin folded over onto its own flesh, as a hand pushed back inside its
//! forearm once the wrist tore folds it, has flesh beyond it too and is no
//! wall: a place meets the nearest skin with nothing beyond it instead.
//! Two pushes from outside the hold, which it cannot outrun, are kept from
//! dragging bone and flesh apart where they begin: the skull meets a landed
//! fist at the face's flesh, not the back of the head's (`clash.rs`,
//! `flesh_toward`), so the punching hand's bone no longer drives on through
//! its own knuckles and tears their flesh off it; and the floor lifts a
//! fighter's sunken bone with its flesh (`lift_sunk_bones_with_flesh`), so a
//! fall onto a folded leg no longer drags the shin out of its flesh.
//! Each tried and dropped for holding bones in worse: the push carried from
//! one substep to the next, as Box2D warm starts a contact (bone through
//! whole skin 756 frames against 40 over five random fights); skin pressed
//! from outside, by the other fighter or the floor, taking none of the push
//! (4,725 frames against 3 over the game's bouts); and places a step left
//! outside the skin put back in after it, outside the solver, which flung
//! bones across the ring.
//!
//! Skin round a broken vertebra or a rib's piece, which this holds nothing of,
//! has its own hold (`hold_closed_pieces_in_the_skin`).

use super::soft::{speed_up_bone, Softness};
use super::*;
use crate::profile::Part;

/// The fastest a bone found outside its skin is drawn back in, in metres a
/// second: Box2D's `contactSpeed`, as the skin's own contacts push.
const SKIN_HOLD_PUSH_SPEED: f64 = 3.0;
/// How far apart, in point spacings, the places along a bone the skin holds
/// lie: about as far as the skin's own points.
const SKIN_HOLD_SPACING: f64 = 1.0;
/// How far outside the skin round it, in point spacings, a bone's place is
/// still drawn back in: past that the flesh has let it go.
const SKIN_HOLD_REACH: f64 = 3.0;

/// How much farther, in square pixels, than the nearest found yet (or the
/// reach) a stretch of skin's box must lie to be passed over without its
/// distance worked out (`nearest_skin_from`): many times what rounding could
/// move a squared distance by in a world a few thousand pixels wide, and far
/// less than any distance that matters.
const BOX_SPARE_PX2: f64 = 1.0e-6;
/// The most of its depth as built a place along a bone is kept inside the
/// skin, so that nothing at rest is pushed.
const MOST_KEPT: f64 = 0.8;
/// How firmly, in damping ratio, the skin stops a bone at its wall: at the
/// stiffest rate a substep allows (a quarter of it, as Box2D caps a soft
/// constraint), critically damped. As soft as a contact between two limbs
/// (30 Hz, damped tenfold, `clash.rs`), a knocked-out fighter's forearm lay
/// with a centimetre of bone out of its skin for seconds: the ties to flesh
/// its fall had shifted pulled it out as hard as the skin pushed it in. Kept
/// softly half as deep as built besides, as pressed flesh is left under a
/// bone, a fighter getting up off its back sat a little higher on its own
/// flesh than its key poses were set on, and took a second try.
const WALL_DAMPING_RATIO: f64 = 1.0;

/// A place along a bone and the stretch of skin round it nearest it this
/// substep, which keep apart by at least `margin`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SkinHold {
    bone: usize,
    /// Where along the bone, from its `a` end.
    along: f64,
    /// The stretch of skin: its two points, and where along it the place is
    /// nearest.
    skin: [usize; 2],
    at: f64,
    /// Into the flesh from the skin there, as the substep began.
    normal: Vec2,
    /// How far inside the skin the place is kept (`BoneInSkin::margins`).
    margin: f64,
    /// The impulse it has given this substep.
    impulse: f64,
    /// One over the mass each of the two skin points presses with, its own
    /// and the muscle's under it (`column_inverse_mass`): the same through
    /// the substep, so worked out once as it begins rather than in each
    /// pass.
    gives: [f64; 2],
}

/// What the skin holds of one bone, as the body was built: the skin's
/// outline round it, the stretches of that outline round it, and for each
/// place along it, evenly spaced from end to end, how far inside the skin it
/// is kept, or nothing where it lay outside.
#[derive(Clone, Debug, Default)]
pub(super) struct BoneInSkin {
    outline: Option<usize>,
    edges: Vec<usize>,
    margins: Vec<Option<f64>>,
}

/// Which stretches of skin a place may meet: any (as the body was built),
/// whole skin, or whole skin not folded over onto its own flesh
/// (`World::skin_edge_on_surface`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Surface {
    Any,
    Whole,
    Unfolded,
}

/// How far outside a stretch of skin, in pixels, the flesh is looked for
/// beyond it, as skin folded over onto its own flesh has it
/// (`World::skin_edge_on_surface`).
const FOLD_TEST_PX: f64 = 0.5;

/// The nearest stretch of skin round a place: the stretch, where along it,
/// the way into the flesh there, and how far inside the skin the place is
/// (negative outside).
#[derive(Clone, Copy, Debug)]
struct NearestSkin {
    edge: usize,
    at: f64,
    normal: Vec2,
    depth: f64,
}

impl World {
    /// Whether the skin holds `bone` in: any bone the normal view draws but
    /// the pieces of an open break, which come out through the skin they cut.
    pub(super) fn skin_holds(&self, bone: &BoneSegment) -> bool {
        self.materials.skin_holds_bones && self.skin_could_hold(bone)
    }

    /// Whether the skin would hold `bone` in with `Materials::skin_holds_bones`
    /// on: what is worked out of it once per mesh (`refresh_bones_in_skin`)
    /// whatever the setting, so that turning it on partway into a play holds
    /// it. Never a bone fixed on
    /// another, as a rib on its vertebrae: it moves with the chest's flesh as
    /// one piece and cannot leave it. Held so, a rib deep in the chest read as
    /// outside the skin folded over in the crease under a lowered chin, and
    /// the hold threw the chest's muscle up to 10 cm a step to cover it
    /// (`rib_cage.rs`).
    fn skin_could_hold(&self, bone: &BoneSegment) -> bool {
        bone.kind != BoneKind::Spine
            && bone.fixed == 0
            && !bone.open_break
            && bone.a.x.is_finite()
            && bone.b.x.is_finite()
    }

    /// Whether skin point `point` is of the skin round bone `index`: kept in
    /// its place by a bone of the same limb, or, for the head and trunk, by
    /// any bone of them. The same part alone, as a broken piece's skin is
    /// found (`skin_round`), found no skin round a rib: the chest's skin
    /// keeps its place on the spine.
    fn skin_round_whole(&self, point: usize, index: usize) -> bool {
        let Some(hold) = self.point_holds.get(point) else {
            return false;
        };
        let bone = &self.bones[index];
        let binding = hold.posture;
        binding
            .bones
            .iter()
            .zip(binding.weights)
            .any(|(&other, weight)| {
                weight > 0.0
                    && self
                        .bones
                        .get(other)
                        .is_some_and(|other| other.body == bone.body && other.limb == bone.limb)
            })
    }

    /// The skin's outline round bone `index` and its stretches round it: the
    /// skin loop of the bone's own body and sheet, and each edge of it both
    /// of whose points are of the skin round it (`skin_round_whole`).
    fn skin_round_bone(&self, index: usize) -> (Option<usize>, Vec<usize>) {
        let bone = self.bones[index];
        for (number, outline) in self.outlines.iter().enumerate() {
            let points = outline.points();
            let Some(&first) = points.first() else {
                continue;
            };
            let first = self.points[first];
            if first.layer != TissueLayer::Skin
                || first.body != bone.body
                || first.sheet != bone.sheet
            {
                continue;
            }
            let count = points.len();
            let edges: Vec<usize> = (0..count)
                .filter(|&edge| {
                    self.skin_round_whole(points[edge], index)
                        && self.skin_round_whole(points[next_around(edge, count)], index)
                })
                .collect();
            if !edges.is_empty() {
                return (Some(number), edges);
            }
        }
        (None, Vec::new())
    }

    /// Each whole stretch of the skin round bone `index` (`skin_round_bone`),
    /// its two points in the order that has `perpendicular` of the way from
    /// the first to the second point out of the flesh. For the tools that
    /// look into a run (`inspect::follow_skin`).
    pub fn skin_stretches_round(&self, index: usize) -> Vec<[usize; 2]> {
        if index >= self.bones.len() {
            return Vec::new();
        }
        let (Some(outline), edges) = self.skin_round_bone(index) else {
            return Vec::new();
        };
        let loop_ = &self.outlines[outline];
        let points = loop_.points();
        edges
            .into_iter()
            .filter(|&edge| self.skin_edge_whole(outline, edge))
            .map(|edge| {
                let (a, b) = (points[edge], points[next_around(edge, points.len())]);
                if loop_.outward() > 0.0 {
                    [a, b]
                } else {
                    [b, a]
                }
            })
            .collect()
    }

    /// The holds of the last substep (`solve_skin_holds`) that pushed point
    /// `point`, of skin or of the muscle under it, away from a bone: for the
    /// tools that look into a run. For each, the bone, how far along it from
    /// its `a` end the place lies, the two points of the skin it met, the way
    /// out of the flesh there, how far inside that skin the place now is
    /// (negative outside), how far inside it is kept, both in pixels, and the
    /// impulse it gave, in newton seconds.
    #[allow(clippy::type_complexity)]
    pub fn skin_holds_pushing(
        &self,
        point: usize,
    ) -> Vec<(usize, f64, [usize; 2], Vec2, f64, f64, f64)> {
        let newton_seconds = super::soft::KG_PER_MASS * self.mm_per_px() * 0.001;
        self.skin_holds
            .iter()
            .filter(|hold| {
                hold.impulse > 0.0
                    && hold.skin.iter().any(|&skin| {
                        skin == point || self.skin_column(skin).any(|(muscle, _)| muscle == point)
                    })
            })
            .map(|hold| {
                let bone = self.bones[hold.bone];
                let [first, second] = hold.skin;
                let skin = lerp(
                    self.points[first].position,
                    self.points[second].position,
                    hold.at,
                );
                let place = lerp(bone.a, bone.b, hold.along);
                (
                    hold.bone,
                    hold.along,
                    hold.skin,
                    scale(hold.normal, -1.0),
                    dot(subtract(place, skin), hold.normal),
                    hold.margin,
                    hold.impulse * newton_seconds,
                )
            })
            .collect()
    }

    /// Works out again, once the bones or the mesh have changed since, what
    /// the skin holds of each bone (`BoneInSkin`): for each place along it,
    /// how far inside the skin it is kept: half the stroke the drawing gives
    /// the bone, so a bone held in is not seen, or four fifths of how deep it
    /// lay as the body was built where that is less, so nothing at rest is
    /// pushed.
    fn refresh_bones_in_skin(&mut self) {
        let key = (
            self.topology_version,
            self.bones.len(),
            self.points.len(),
            self.attachments.len(),
        );
        if self.bones_in_skin_key == Some(key) {
            return;
        }
        let spacing = self.materials.point_spacing.max(1.0);
        let held: Vec<BoneInSkin> = (0..self.bones.len())
            .map(|index| {
                let bone = self.bones[index];
                if !self.skin_could_hold(&bone) {
                    return BoneInSkin::default();
                }
                let (outline, edges) = self.skin_round_bone(index);
                let Some(outline) = outline else {
                    return BoneInSkin::default();
                };
                let samples = (distance(bone.home_a, bone.home_b) / (spacing * SKIN_HOLD_SPACING))
                    .ceil()
                    .max(1.0) as usize;
                let half = Self::drawn_half_width(&bone);
                let margins = (0..=samples)
                    .map(|sample| {
                        let at = lerp(bone.home_a, bone.home_b, sample as f64 / samples as f64);
                        let found = self.nearest_skin(
                            outline,
                            &edges,
                            at,
                            f64::INFINITY,
                            Surface::Any,
                            |point| point.home,
                        )?;
                        (found.depth > 0.0).then(|| (found.depth * MOST_KEPT).min(half))
                    })
                    .collect();
                BoneInSkin {
                    outline: Some(outline),
                    edges,
                    margins,
                }
            })
            .collect();
        self.bones_in_skin = held;
        self.bones_in_skin_key = Some(key);
        // The fat ties under each skin point, which the skin presses with
        // (`measure_skin_columns`).
        let mut ties: Vec<(usize, usize)> = self
            .attachments
            .iter()
            .enumerate()
            .map(|(tie, attachment)| (attachment.skin_point, tie))
            .collect();
        ties.sort_unstable();
        self.fat_ties_by_skin = ties;
    }

    /// Finds, as this substep begins, each place along a bone that may reach
    /// the skin round it within the substep, or lies outside it within
    /// reach, and the stretch of skin it meets there.
    pub(super) fn measure_skin_holds(&mut self, h: f64) {
        self.skin_holds.clear();
        if self.outlines.is_empty() {
            return;
        }
        self.refresh_bones_in_skin();
        let spacing = self.materials.point_spacing.max(1.0);
        let reach = SKIN_HOLD_REACH * spacing;
        let mut holds = Vec::new();
        for (index, held) in self.bones_in_skin.iter().enumerate() {
            let Some(outline) = held.outline else {
                continue;
            };
            let bone = self.bones[index];
            if !self.skin_holds(&bone) {
                continue;
            }
            let points = self.outlines[outline].points();
            let count = points.len();
            let samples = held.margins.len().saturating_sub(1).max(1);
            // Each place along the bone looks first where the place before
            // it found its nearest stretch, which is near it.
            let mut start = 0;
            for (sample, &margin) in held.margins.iter().enumerate() {
                let Some(margin) = margin else {
                    continue;
                };
                let along = sample as f64 / samples as f64;
                let at = lerp(bone.previous_a, bone.previous_b, along);
                let nearest_found = self.nearest_skin_from(
                    outline,
                    &held.edges,
                    start,
                    at,
                    reach,
                    Surface::Whole,
                    |point| point.previous,
                );
                let Some((mut found, position)) = nearest_found else {
                    continue;
                };
                start = position;
                let mut due = self.skin_hold_due(&bone, along, outline, &found, margin, h);
                // Skin folded over onto its own flesh, as a hand
                // slid back inside its forearm once the wrist tore folds it,
                // has flesh on both sides and is no wall: the place meets the
                // nearest stretch with nothing beyond it instead. Held to the
                // folded skin, a forearm's bone was pushed two ways at once,
                // and its end stood out of the top of the fist for the rest
                // of the fight.
                if due
                    && !self
                        .skin_edge_on_surface(outline, found.edge, &|point: &Point| point.previous)
                {
                    let Some(unfolded) = self.nearest_skin(
                        outline,
                        &held.edges,
                        at,
                        reach,
                        Surface::Unfolded,
                        |point| point.previous,
                    ) else {
                        continue;
                    };
                    found = unfolded;
                    due = self.skin_hold_due(&bone, along, outline, &found, margin, h);
                }
                if !due {
                    continue;
                }
                let skin = [points[found.edge], points[(found.edge + 1) % count]];
                holds.push(SkinHold {
                    bone: index,
                    along,
                    skin,
                    at: found.at,
                    normal: found.normal,
                    margin,
                    impulse: 0.0,
                    gives: [0.0; 2],
                });
            }
        }
        self.skin_holds = holds;
        self.measure_skin_columns();
        for index in 0..self.skin_holds.len() {
            let [first, second] = self.skin_holds[index].skin;
            self.skin_holds[index].gives = [
                self.column_inverse_mass(first),
                self.column_inverse_mass(second),
            ];
        }
    }

    /// Whether the place `along` bone `bone` may reach the stretch of skin
    /// `found` of outline `outline` within the substep `h`, kept `margin`
    /// inside it, or lies past that already: how far they could close,
    /// moving as they do, against how far apart they are, with a point
    /// spacing to spare.
    fn skin_hold_due(
        &self,
        bone: &BoneSegment,
        along: f64,
        outline: usize,
        found: &NearestSkin,
        margin: f64,
        h: f64,
    ) -> bool {
        let points = self.outlines[outline].points();
        let count = points.len();
        let skin = [points[found.edge], points[(found.edge + 1) % count]];
        let bone_velocity = lerp(
            scale(subtract(bone.a, bone.previous_a), 1.0 / h),
            scale(subtract(bone.b, bone.previous_b), 1.0 / h),
            along,
        );
        let skin_velocity = lerp(
            self.point_velocity(skin[0], h),
            self.point_velocity(skin[1], h),
            found.at,
        );
        let closing = (-dot(subtract(bone_velocity, skin_velocity), found.normal)).max(0.0);
        found.depth - margin <= closing * h + self.materials.point_spacing.max(1.0)
    }

    /// Whether `at` lies in the skin of the flesh `bone` lies in, or of what of its
    /// body is drawn over that, where they are now.
    pub(super) fn in_its_skin(&self, bone: &BoneSegment, at: Vec2) -> bool {
        (0..self.outlines.len()).any(|outline| {
            let points = self.outlines[outline].points();
            points.first().is_some_and(|&first| {
                let first = self.points[first];
                first.layer == TissueLayer::Skin
                    && first.body == bone.body
                    && Part::drawn_at(first.sheet) >= Part::drawn_at(bone.sheet)
            }) && self.winding(outline, at, &|point| point.position) != 0
        })
    }

    /// How many times outline `outline` goes round `at`, judged where
    /// `place` puts each point: none outside it, once inside, twice where
    /// it has folded over itself (the nonzero winding rule).
    fn winding(&self, outline: usize, at: Vec2, place: &impl Fn(&Point) -> Vec2) -> i32 {
        let points = self.outlines[outline].points();
        let count = points.len();
        let mut winding = 0;
        for index in 0..count {
            let a = place(&self.points[points[index]]);
            let b = place(&self.points[points[(index + 1) % count]]);
            let side = (b.x - a.x) * (at.y - a.y) - (at.x - a.x) * (b.y - a.y);
            if a.y <= at.y {
                if b.y > at.y && side > 0.0 {
                    winding += 1;
                }
            } else if b.y <= at.y && side < 0.0 {
                winding -= 1;
            }
        }
        winding
    }

    /// Whether edge `edge` of outline `outline` lies on the flesh's
    /// surface, judged where `place` puts each point: just outside its
    /// middle, the outline goes round nothing. Skin folded over onto its
    /// own flesh has flesh beyond it too.
    fn skin_edge_on_surface(
        &self,
        outline: usize,
        edge: usize,
        place: &impl Fn(&Point) -> Vec2,
    ) -> bool {
        let loop_ = &self.outlines[outline];
        let points = loop_.points();
        let count = points.len();
        let (a, b) = (
            place(&self.points[points[edge]]),
            place(&self.points[points[next_around(edge, count)]]),
        );
        let along = subtract(b, a);
        let length = hypot(along.x, along.y);
        if length <= EPSILON {
            return true;
        }
        let outward = Vec2 {
            x: -along.y / length * loop_.outward(),
            y: along.x / length * loop_.outward(),
        };
        let beyond = add(lerp(a, b, 0.5), scale(outward, FOLD_TEST_PX));
        self.winding(outline, beyond, place) == 0
    }

    fn point_velocity(&self, point: usize, h: f64) -> Vec2 {
        let point = &self.points[point];
        scale(subtract(point.position, point.previous), 1.0 / h)
    }

    /// The muscle the fat ties under each skin point a hold presses, which
    /// presses with it, and how many such skin points each of those muscle
    /// points is tied to, as a pair between two bodies presses
    /// (`find_flesh_under_skin`).
    fn measure_skin_columns(&mut self) {
        self.skin_columns.clear();
        self.skin_column_ties.clear();
        if self.skin_holds.is_empty() {
            return;
        }
        let mut touched: Vec<usize> = self.skin_holds.iter().flat_map(|hold| hold.skin).collect();
        touched.sort_unstable();
        touched.dedup();
        for skin in touched {
            let from = self
                .fat_ties_by_skin
                .partition_point(|&(point, _)| point < skin);
            for &(point, tie) in &self.fat_ties_by_skin[from..] {
                if point != skin {
                    break;
                }
                let attachment = &self.attachments[tie];
                if !attachment.broken {
                    self.skin_columns.push((skin, attachment.muscle_point));
                }
            }
        }
        self.skin_columns.sort_unstable();
        let mut muscles: Vec<usize> = self
            .skin_columns
            .iter()
            .map(|&(_, muscle)| muscle)
            .collect();
        muscles.sort_unstable();
        for muscle in muscles {
            match self.skin_column_ties.last_mut() {
                Some((last, count)) if *last == muscle => *count += 1,
                _ => self.skin_column_ties.push((muscle, 1)),
            }
        }
    }

    /// The muscle points under skin point `skin` that press with it, each
    /// with how many pressed skin points it is tied to.
    fn skin_column(&self, skin: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let from = self
            .skin_columns
            .partition_point(|&(point, _)| point < skin);
        self.skin_columns[from..]
            .iter()
            .take_while(move |&&(point, _)| point == skin)
            .map(|&(_, muscle)| {
                let ties = self
                    .skin_column_ties
                    .binary_search_by_key(&muscle, |&(muscle, _)| muscle)
                    .map_or(1, |index| self.skin_column_ties[index].1);
                (muscle, ties)
            })
    }

    /// One over the mass skin point `skin` presses with: its own and its
    /// share of the muscle under it; nothing moves a pinned point.
    fn column_inverse_mass(&self, skin: usize) -> f64 {
        if self.inverse_masses[skin] <= 0.0 {
            return 0.0;
        }
        let column: f64 = self
            .skin_column(skin)
            .map(|(muscle, ties)| self.points[muscle].mass / ties as f64)
            .sum();
        1.0 / (self.points[skin].mass + column).max(EPSILON)
    }

    /// Gives skin point `skin` and the muscle under it the velocity change
    /// `change` over a substep `h` long: the muscle by its share of the
    /// skin points it is tied to.
    fn speed_up_column(&mut self, skin: usize, change: Vec2, h: f64) {
        let moved = scale(change, h);
        self.points[skin].position = add(self.points[skin].position, moved);
        let from = self
            .skin_columns
            .partition_point(|&(point, _)| point < skin);
        for index in from..self.skin_columns.len() {
            let (point, muscle) = self.skin_columns[index];
            if point != skin {
                break;
            }
            let ties = self
                .skin_column_ties
                .binary_search_by_key(&muscle, |&(muscle, _)| muscle)
                .map_or(1, |found| self.skin_column_ties[found].1);
            if self.inverse_masses[muscle] > 0.0 {
                self.points[muscle].position = add(
                    self.points[muscle].position,
                    scale(moved, 1.0 / ties as f64),
                );
            }
        }
    }

    /// Keeps each place a hold found as far inside the skin as its margin,
    /// as Box2D solves a contact point, one after another, as firmly as a
    /// substep allows: the bone pushed in at the place, by its ends' shares,
    /// and the skin with the muscle under it out.
    pub(super) fn solve_skin_holds(&mut self, h: f64) {
        if self.skin_holds.is_empty() {
            return;
        }
        let firmness = Softness::new(2.0 * PI * 0.25 / h, WALL_DAMPING_RATIO, h);
        let max_push = SKIN_HOLD_PUSH_SPEED * 1000.0 / self.mm_per_px();
        for index in 0..self.skin_holds.len() {
            let hold = self.skin_holds[index];
            let bone = self.bones[hold.bone];
            let [first, second] = hold.skin;
            let place = lerp(bone.a, bone.b, hold.along);
            let skin = lerp(
                self.points[first].position,
                self.points[second].position,
                hold.at,
            );
            let gap = dot(subtract(place, skin), hold.normal) - hold.margin;
            let bone_velocity = lerp(
                scale(subtract(bone.a, bone.previous_a), 1.0 / h),
                scale(subtract(bone.b, bone.previous_b), 1.0 / h),
                hold.along,
            );
            let skin_velocity = lerp(
                self.point_velocity(first, h),
                self.point_velocity(second, h),
                hold.at,
            );
            let speed = dot(subtract(bone_velocity, skin_velocity), hold.normal);
            let end = bone.inverse_end_mass();
            // A vertebra is pushed with its slice of the trunk (`spine.rs`):
            // pushed alone, a tenth of a kilogram, it was knocked 6 px out of
            // its slice and back each step until a back flew apart
            // (`self_harm::print_self_harm`, pairs, seed 14, 2026-12-19).
            let slice = self
                .vertebra(hold.bone)
                .then(|| self.side_piece(hold.bone))
                .flatten()
                .map(|slice| {
                    let at = lerp(bone.previous_a, bone.previous_b, hold.along);
                    let lever = subtract(at, slice.centre);
                    (slice, lever)
                });
            let bone_give = match &slice {
                Some((slice, lever)) => {
                    1.0 / slice.mass + cross(*lever, hold.normal).powi(2) / slice.inertia
                }
                None => end * ((1.0 - hold.along).powi(2) + hold.along.powi(2)),
            };
            let [give_first, give_second] = hold.gives;
            let skin_give = (1.0 - hold.at).powi(2) * give_first + hold.at.powi(2) * give_second;
            if bone_give + skin_give <= EPSILON {
                continue;
            }
            let mass = 1.0 / (bone_give + skin_give);
            let impulse = firmness.contact_impulse(mass, speed, gap, hold.impulse, max_push, h);
            let total = (hold.impulse + impulse).max(0.0);
            let applied = total - hold.impulse;
            self.skin_holds[index].impulse = total;
            if applied == 0.0 {
                continue;
            }
            let push = scale(hold.normal, applied);
            match &slice {
                Some((slice, lever)) => self.push_piece(slice, *lever, push, h),
                None => speed_up_bone(
                    &mut self.bones[hold.bone],
                    scale(push, end * (1.0 - hold.along)),
                    scale(push, end * hold.along),
                    h,
                ),
            }
            self.speed_up_column(first, scale(push, -give_first * (1.0 - hold.at)), h);
            self.speed_up_column(second, scale(push, -give_second * hold.at), h);
            self.debug.skin_held_bones += 1;
        }
    }

    /// The nearest whole stretch of skin among `edges` of outline `outline`
    /// to `at`, judged where `place` puts each point, within `reach`: how
    /// far inside the skin `at` lies by the outline's way in there, an
    /// edge's own across it and, where its nearest is a corner, the way in
    /// between the corner's two edges, so a place just outside a rounded
    /// end reads as outside. On a `Surface::Whole` or `Unfolded`, a stretch of
    /// skin torn or cut, or of flesh torn away, is no surface; on an `Unfolded`
    /// one neither is a stretch folded over onto the flesh.
    fn nearest_skin(
        &self,
        outline: usize,
        edges: &[usize],
        at: Vec2,
        reach: f64,
        surface: Surface,
        place: impl Fn(&Point) -> Vec2,
    ) -> Option<NearestSkin> {
        self.nearest_skin_from(outline, edges, 0, at, reach, surface, place)
            .map(|(found, _)| found)
    }

    /// [`World::nearest_skin`], looking first from position `start` in
    /// `edges`, such as where the nearest to the place before it lay: the
    /// stretch found is the same from any start (the nearest, and of
    /// stretches as near, the first in `edges`), only found sooner, so that
    /// most stretches' boxes lie farther than it and they are passed over
    /// without their distance worked out. Returns it with its position in
    /// `edges`.
    #[allow(clippy::too_many_arguments)]
    fn nearest_skin_from(
        &self,
        outline: usize,
        edges: &[usize],
        start: usize,
        at: Vec2,
        reach: f64,
        surface: Surface,
        place: impl Fn(&Point) -> Vec2,
    ) -> Option<(NearestSkin, usize)> {
        let loop_ = &self.outlines[outline];
        let points = loop_.points();
        let count = points.len();
        let inward = |edge: usize| {
            let (a, b) = (
                place(&self.points[points[edge]]),
                place(&self.points[points[next_around(edge, count)]]),
            );
            let along = subtract(b, a);
            let length = hypot(along.x, along.y);
            (length > EPSILON).then(|| Vec2 {
                x: along.y / length * loop_.outward(),
                y: -along.x / length * loop_.outward(),
            })
        };
        // The nearest found yet: its squared distance, its position in
        // `edges`, the stretch, and where along it.
        let mut nearest: Option<(f64, usize, usize, f64)> = None;
        let reach_sq = reach * reach;
        let start = if start < edges.len() { start } else { 0 };
        for position in (start..edges.len()).chain(0..start) {
            let edge = edges[position];
            let (a, b) = (
                place(&self.points[points[edge]]),
                place(&self.points[points[next_around(edge, count)]]),
            );
            // A stretch whose box lies farther than the reach, or than the
            // nearest found yet, is farther than that whatever its nearest
            // point, so it is passed over before the division `segment_t`
            // costs; with a hair to spare, so rounding never passes over one
            // the full test below would keep.
            let bound = nearest.map_or(reach_sq, |(closest, ..)| closest.min(reach_sq));
            let box_x = (a.x.min(b.x) - at.x).max(at.x - a.x.max(b.x)).max(0.0);
            let box_y = (a.y.min(b.y) - at.y).max(at.y - a.y.max(b.y)).max(0.0);
            if box_x * box_x + box_y * box_y > bound + bound * 1.0e-9 + BOX_SPARE_PX2 {
                continue;
            }
            let t = segment_t(at, a, b);
            // Squared, as only which is nearer matters: `hypot` on every
            // stretch of skin for every place was most of the hold's cost.
            let gap = distance_sq(at, lerp(a, b, t));
            // Whether it is whole skin is asked only of a stretch nearer
            // than the nearest found yet, which few are; of two as near, the
            // first in `edges` is kept, whichever was looked at first.
            if gap > reach_sq
                || nearest.is_some_and(|(closest, kept, ..)| (gap, position) >= (closest, kept))
                || (surface != Surface::Any && !self.skin_edge_whole(outline, edge))
            {
                continue;
            }
            if surface == Surface::Unfolded && !self.skin_edge_on_surface(outline, edge, &place) {
                continue;
            }
            nearest = Some((gap, position, edge, t));
        }
        let (_, position, edge, t) = nearest?;
        let own = inward(edge)?;
        // A corner's way in lies between its two edges' (the pseudonormal).
        let normal = if t <= 0.0 || t >= 1.0 {
            let other = if t <= 0.0 {
                (edge + count - 1) % count
            } else {
                (edge + 1) % count
            };
            inward(other).map_or(own, |other| normalized(add(own, other), own))
        } else {
            own
        };
        let (a, b) = (
            place(&self.points[points[edge]]),
            place(&self.points[points[next_around(edge, count)]]),
        );
        let depth = dot(subtract(at, lerp(a, b, t)), normal);
        Some((
            NearestSkin {
                edge,
                at: t,
                normal,
                depth,
            },
            position,
        ))
    }

    /// Whether edge `edge` of outline `outline` is whole skin that holds a
    /// bone in: its spring not torn or cut, and both its points flesh of the
    /// body still. A scrap cut off it holds nothing: three grams of skin on the
    /// floor kept in the spine of a fighter sinking onto them, and were shot
    /// across the ring.
    fn skin_edge_whole(&self, outline: usize, edge: usize) -> bool {
        let loop_ = &self.outlines[outline];
        let points = loop_.points();
        let count = points.len();
        let holds = |point: usize| is_flesh(&self.flesh, point) && !self.has_come_off(point);
        loop_.edge_spring(edge).is_some_and(|spring| {
            !self.springs[spring].broken
                && holds(points[edge])
                && holds(points[next_around(edge, count)])
        })
    }

    /// How far inside the skin the normal view hides bone `bone`: half the
    /// stroke the drawing gives it (`draw::bones`).
    fn drawn_half_width(bone: &BoneSegment) -> f64 {
        let broken = bone.fractured || bone.splinter || bone.broken_start || bone.broken_end;
        (bone.radius * if broken { 1.85 } else { 1.45 }).max(2.5) * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The skin holds a fighter's bones in without pushing a fighter at
    /// rest: standing in its stance, no bone comes near enough to its skin
    /// to be pushed.
    #[test]
    fn the_skin_leaves_a_fighter_at_rest_alone() {
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        for step in 0..300 {
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
            assert_eq!(
                world.debug().skin_held_bones,
                0,
                "the skin pushed a bone of a fighter at rest on step {step}"
            );
        }
    }

    /// The bones are held in their skin, and the setting turns it off, leaving
    /// only the pieces of a broken back or rib held in
    /// (`hold_closed_pieces_in_the_skin`), to set the two beside each other.
    #[test]
    fn the_bones_are_held_in_their_skin() {
        let held = create_side_fighters(Materials::default());
        assert!(held.bones.iter().any(|bone| held.skin_holds(bone)));
        let off = create_side_fighters(Materials {
            skin_holds_bones: false,
            ..Materials::default()
        });
        assert!(off.bones.iter().all(|bone| !off.skin_holds(bone)));
    }

    /// Skin folded over onto its own flesh is no wall
    /// (`skin_edge_on_surface`): a fighter's outline laid out as two turns
    /// round one middle, the second inside the first, as a hand slid back
    /// inside its forearm once the wrist tore folds it, has flesh beyond its
    /// inner turn, and only its outer turn is the flesh's surface. As built,
    /// every stretch of every outline is.
    #[test]
    fn skin_folded_over_its_own_flesh_is_no_wall() {
        let world = create_side_fighters(Materials::default());
        let as_built = |point: &Point| point.position;
        for (outline, loop_) in world.outlines.iter().enumerate() {
            for edge in 0..loop_.points().len() {
                assert!(
                    world.skin_edge_on_surface(outline, edge, &as_built),
                    "edge {edge} of outline {outline} reads as folded as built"
                );
            }
        }
        let outline = world
            .bones_in_skin
            .iter()
            .zip(&world.bones)
            .find(|(_, bone)| bone.part == BonePart::Forearm)
            .and_then(|(held, _)| held.outline)
            .expect("skin round a forearm");
        let points = world.outlines[outline].points().to_vec();
        let count = points.len();
        // The way the outline winds as built, which its outward side is
        // set by: the two turns wind the same way.
        let area: f64 = (0..count)
            .map(|index| {
                let (a, b) = (
                    world.points[points[index]].position,
                    world.points[points[(index + 1) % count]].position,
                );
                a.x * b.y - b.x * a.y
            })
            .sum();
        let turn = area.signum();
        let first = count / 2;
        let middle = Vec2 { x: 600.0, y: 400.0 };
        let laid_out: std::collections::HashMap<(u64, u64), Vec2> = points
            .iter()
            .enumerate()
            .map(|(index, &point)| {
                let (radius, share) = if index < first {
                    (40.0, index as f64 / first as f64)
                } else {
                    (20.0, (index - first) as f64 / (count - first) as f64)
                };
                let angle = 2.0 * PI * share;
                let home = world.points[point].home;
                (
                    (home.x.to_bits(), home.y.to_bits()),
                    Vec2 {
                        x: middle.x + radius * libm::cos(angle),
                        y: middle.y + turn * radius * libm::sin(angle),
                    },
                )
            })
            .collect();
        let folded = |point: &Point| laid_out[&(point.home.x.to_bits(), point.home.y.to_bits())];
        for edge in 0..count - 1 {
            if edge + 1 < first {
                assert!(
                    world.skin_edge_on_surface(outline, edge, &folded),
                    "edge {edge} of the outer turn reads as folded"
                );
            } else if edge >= first {
                assert!(
                    !world.skin_edge_on_surface(outline, edge, &folded),
                    "edge {edge} of the inner turn reads as the surface"
                );
            }
        }
    }

    /// The check for bone through whole skin (`inspect::shown`) sees a
    /// hand's bone moved out past its fist, and calls it a wound once the
    /// skin there is torn.
    #[test]
    fn a_bone_out_through_whole_skin_shows_and_in_a_wound_does_not() {
        use crate::inspect::{bare_bones, shown, Shown};
        let mut world = create_lone_boxer(Materials::default());
        let showing = |world: &World, kind: Shown| {
            bare_bones(world)
                .iter()
                .filter(|bare| shown(world, bare) == Some(kind))
                .map(|bare| bare.bone)
                .collect::<Vec<usize>>()
        };
        assert!(
            showing(&world, Shown::Whole).is_empty(),
            "bone shows at rest"
        );
        let hand = world
            .bones
            .iter()
            .position(|bone| bone.part == BonePart::Hand)
            .expect("a hand");
        let bone = world.bones[hand];
        // Out past the knuckles, no farther than a wound there reaches
        // (`bone_in_a_wound`).
        let out = scale(normalized(subtract(bone.b, bone.a), Vec2::default()), 20.0);
        world.bones[hand].a = add(bone.a, out);
        world.bones[hand].b = add(bone.b, out);
        assert_eq!(showing(&world, Shown::Whole), vec![hand]);
        let tip = world.bones[hand].b;
        let reach = 3.0 * world.materials.point_spacing;
        for spring in &mut world.springs {
            let (a, b) = (
                world.points[spring.a].position,
                world.points[spring.b].position,
            );
            if spring.layer == TissueLayer::Skin && distance_to_segment(tip, a, b) < reach {
                spring.broken = true;
            }
        }
        assert!(showing(&world, Shown::Whole).is_empty());
        assert_eq!(showing(&world, Shown::InWound), vec![hand]);
    }
}

#[cfg(test)]
mod print_tests {
    use super::super::soft::perpendicular;
    use super::*;

    /// Replays random side-view fight `RP_SEED` as `print_bare_bones` plays
    /// it to step `RP_STEP`, and prints how the skin holds bone `RP_BONE`
    /// there: each place along it against the nearest whole skin and the
    /// margin it is kept by, the holds the step's last substep found and
    /// what they gave, where it shows bare, and how far its flesh lies off
    /// its ties' places (`cargo test --release --lib print_hold_on_a_bone --
    /// --ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_hold_on_a_bone() {
        let number = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(default)
        };
        let seed = number("RP_SEED", 31) as u64;
        let last = number("RP_STEP", 854);
        let index = number("RP_BONE", 10);
        let first = number("RP_FROM", last);
        let mut world = create_side_fighters(Materials::default());
        let dt = world.materials.fixed_dt;
        let mut moves = crate::simulation::side_fights::RandomMoves::new(seed);
        for step in 1..=last {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                if let Some(made) = made {
                    input.moves[body] = Some((body, made));
                }
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            if step < first {
                continue;
            }
            let bone = world.bones[index];
            let middle = lerp(bone.a, bone.b, 0.5);
            println!(
                "step {step}: bone {index} {:?}, a ({:.1}, {:.1}) b ({:.1}, {:.1}), middle ({:.1}, {:.1}), length {:.1} (rest {:.1}), drawn half {:.2}",
                bone.part,
                bone.a.x,
                bone.a.y,
                bone.b.x,
                bone.b.y,
                middle.x,
                middle.y,
                distance(bone.a, bone.b),
                bone.rest_length,
                World::drawn_half_width(&bone)
            );
            let held = world.bones_in_skin[index].clone();
            let Some(outline) = held.outline else {
                println!("  no skin round it");
                continue;
            };
            let samples = held.margins.len().saturating_sub(1).max(1);
            for (sample, margin) in held.margins.iter().enumerate() {
                let along = sample as f64 / samples as f64;
                let place = lerp(bone.a, bone.b, along);
                let whole = world.nearest_skin(
                    outline,
                    &held.edges,
                    place,
                    f64::INFINITY,
                    Surface::Whole,
                    |point| point.position,
                );
                let any = world.nearest_skin(
                    outline,
                    &held.edges,
                    place,
                    f64::INFINITY,
                    Surface::Any,
                    |point| point.position,
                );
                let points = world.outlines[outline].points();
                let count = points.len();
                let text = |found: Option<NearestSkin>| {
                    found.map_or("none".to_string(), |found| {
                        format!(
                            "edge {} (points {}-{}) at {:.2}, depth {:+.2}, in ({:+.2}, {:+.2})",
                            found.edge,
                            points[found.edge],
                            points[(found.edge + 1) % count],
                            found.at,
                            found.depth,
                            found.normal.x,
                            found.normal.y
                        )
                    })
                };
                let past = match (margin, whole) {
                    (Some(margin), Some(found)) if found.depth < *margin => {
                        format!("  PAST BY {:.2}", margin - found.depth)
                    }
                    _ => String::new(),
                };
                println!(
                    "  {:>4.2} ({:.1}, {:.1}) margin {}: whole {}; any {}{}",
                    along,
                    place.x,
                    place.y,
                    margin.map_or("none".to_string(), |margin| format!("{margin:.2}")),
                    text(whole),
                    if any.map(|found| found.edge) == whole.map(|found| found.edge) {
                        "same".to_string()
                    } else {
                        text(any)
                    },
                    past
                );
            }
            for hold in world.skin_holds.iter().filter(|hold| hold.bone == index) {
                println!(
                    "  hold at {:.2}: skin {:?} at {:.2}, margin {:.2}, in ({:+.2}, {:+.2}), impulse {:.4}",
                    hold.along,
                    hold.skin,
                    hold.at,
                    hold.margin,
                    hold.normal.x,
                    hold.normal.y,
                    hold.impulse
                );
            }
            for bare in crate::inspect::bare_bones(&world)
                .iter()
                .filter(|bare| bare.bone == index)
            {
                println!(
                    "  bare {:.1} px, out {:.2} px at ({:.1}, {:.1}), shown {:?}",
                    bare.bare,
                    bare.out,
                    bare.farthest.x,
                    bare.farthest.y,
                    crate::inspect::shown(&world, bare)
                );
            }
            // How far each tie's flesh lies off its place on the bone, along
            // the bone and across it.
            let length = bone.rest_length.max(EPSILON);
            let axis = normalized(subtract(bone.b, bone.a), Vec2 { x: 1.0, y: 0.0 });
            let across_axis = perpendicular(axis);
            let mut ties = 0;
            let mut off = Vec2::default();
            let mut worst: (f64, usize, Vec2) = (0.0, 0, Vec2::default());
            for tie in world
                .bone_attachments
                .iter()
                .filter(|tie| tie.bone == index)
            {
                if tie.broken {
                    continue;
                }
                let tau = tie.t + tie.along / length;
                let sigma = tie.across / length;
                let target = add(
                    lerp(bone.a, bone.b, tau),
                    scale(perpendicular(subtract(bone.b, bone.a)), sigma),
                );
                let error = subtract(world.points[tie.point].position, target);
                let local = Vec2 {
                    x: dot(error, axis),
                    y: dot(error, across_axis),
                };
                ties += 1;
                off = add(off, local);
                let size = hypot(error.x, error.y);
                if size > worst.0 {
                    worst = (size, tie.point, local);
                }
            }
            let broken = world
                .bone_attachments
                .iter()
                .filter(|tie| tie.bone == index && tie.broken)
                .count();
            println!(
                "  ties {ties} whole, {broken} broken: flesh off its places by ({:+.2} along, {:+.2} across) on average, most {:.2} (point {}, {:+.2}, {:+.2})",
                off.x / ties.max(1) as f64,
                off.y / ties.max(1) as f64,
                worst.0,
                worst.1,
                worst.2.x,
                worst.2.y
            );
            for joint in world
                .bone_joints
                .iter()
                .filter(|joint| joint.a == index || joint.b == index)
            {
                let (first, second) = (world.bones[joint.a], world.bones[joint.b]);
                let at_first = lerp(first.a, first.b, joint.t_a);
                let at_second = lerp(second.a, second.b, joint.t_b);
                println!(
                    "  joint {} {:?} ({:.2}) - {} {:?} ({:.2}): {:.1} px apart (rest {:.1}){}{}{}",
                    joint.a,
                    first.part,
                    joint.t_a,
                    joint.b,
                    second.part,
                    joint.t_b,
                    distance(at_first, at_second),
                    joint.rest,
                    if joint.broken { ", broken" } else { "" },
                    if joint.subluxated { ", slipped" } else { "" },
                    if joint.fracture_link {
                        ", a break's link"
                    } else {
                        ""
                    }
                );
            }
            // `RP_DUMP=FILE` writes, on the last step, the outlines, bones,
            // ties and skin contacts near the bone, to draw them.
            let Ok(path) = std::env::var("RP_DUMP") else {
                continue;
            };
            if step != last {
                continue;
            }
            let near = |at: Vec2| distance_to_segment(at, bone.a, bone.b) < 60.0;
            let mut lines = Vec::new();
            lines.push(format!(
                "traced,{index},{},{},{},{}",
                bone.a.x, bone.a.y, bone.b.x, bone.b.y
            ));
            for (number, loop_) in world.outlines.iter().enumerate() {
                let points = loop_.points();
                if !points
                    .iter()
                    .any(|&point| near(world.points[point].position))
                {
                    continue;
                }
                let count = points.len();
                for (edge, &point) in points.iter().enumerate() {
                    let at = world.points[point].position;
                    let own = number == outline;
                    lines.push(format!(
                        "outline,{number},{edge},{point},{},{},{},{},{},{},{}",
                        at.x,
                        at.y,
                        u8::from(own),
                        u8::from(world.skin_edge_whole(number, edge)),
                        u8::from(own && held.edges.contains(&edge)),
                        world.points[point].body,
                        world.points[point].sheet
                    ));
                    let _ = count;
                }
            }
            for (other, segment) in world.bones.iter().enumerate() {
                if near(segment.a) || near(segment.b) {
                    lines.push(format!(
                        "bone,{other},{},{},{},{},{},{}",
                        segment.a.x,
                        segment.a.y,
                        segment.b.x,
                        segment.b.y,
                        segment.body,
                        segment.sheet
                    ));
                }
            }
            for tie in world
                .bone_attachments
                .iter()
                .filter(|tie| tie.bone == index)
            {
                let tau = tie.t + tie.along / length;
                let sigma = tie.across / length;
                let target = add(
                    lerp(bone.a, bone.b, tau),
                    scale(perpendicular(subtract(bone.b, bone.a)), sigma),
                );
                let at = world.points[tie.point].position;
                lines.push(format!(
                    "tie,{},{},{},{},{},{},{:?}",
                    tie.point,
                    at.x,
                    at.y,
                    target.x,
                    target.y,
                    u8::from(tie.broken),
                    world.points[tie.point].layer
                ));
            }
            for pair in &world.outline_pairs {
                let points = world.outlines[pair.outline].points();
                let count = points.len();
                let (a, b) = (points[pair.edge], points[(pair.edge + 1) % count]);
                let at = world.points[pair.point].position;
                if near(at) {
                    let gap =
                        distance_to_segment(at, world.points[a].position, world.points[b].position);
                    lines.push(format!(
                        "pair,{},{},{},{},{},{:.2}",
                        pair.point, pair.outline, pair.edge, a, b, gap
                    ));
                }
            }
            std::fs::write(&path, lines.join("\n")).expect("RP_DUMP's file");
            println!("  wrote {path}");
        }
    }

    /// Prints how deep inside its own skin each bone lies as built, the
    /// least along it, against half the stroke it is drawn with, and how
    /// many stretches of skin hold it (`cargo test --release --lib
    /// print_bones_in_skin -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn print_bones_in_skin() {
        let world = create_side_fighters(Materials::default());
        {
            let spacing = world.materials.point_spacing;
            for index in 0..world.bones.len() {
                let bone = world.bones[index];
                if !world.skin_holds(&bone) {
                    continue;
                }
                let (outline, edges) = world.skin_round_bone(index);
                let Some(outline) = outline else {
                    println!("  {:>3} {:?}: no skin round it", index, bone.part);
                    continue;
                };
                let samples = (distance(bone.home_a, bone.home_b) / (spacing * SKIN_HOLD_SPACING))
                    .ceil()
                    .max(1.0) as usize;
                let depths: Vec<f64> = (0..=samples)
                    .map(|sample| {
                        let at = lerp(bone.home_a, bone.home_b, sample as f64 / samples as f64);
                        world
                            .nearest_skin(
                                outline,
                                &edges,
                                at,
                                f64::INFINITY,
                                Surface::Any,
                                |point| point.home,
                            )
                            .map_or(f64::NAN, |found| found.depth)
                    })
                    .collect();
                let least = depths.iter().copied().fold(f64::INFINITY, f64::min);
                let ends = (depths[0], depths[depths.len() - 1]);
                println!(
                    "  {:>3} {:>10} body {} sheet {:>2}: least {:6.1} px (ends {:5.1}, {:5.1}), drawn half {:4.1}, {} edges",
                    index,
                    bone.part.name(),
                    bone.body,
                    bone.sheet,
                    least,
                    ends.0,
                    ends.1,
                    World::drawn_half_width(&bone),
                    edges.len()
                );
            }
        }
    }
}
