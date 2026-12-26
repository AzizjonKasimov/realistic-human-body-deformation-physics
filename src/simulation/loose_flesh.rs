//! How long the flesh over a joint is.
//!
//! A body is drawn in one pose, and its flesh is as long there as it is drawn.
//! Over a joint that is too short: a man's chin comes down to his chest and
//! goes back until his throat is three times as long, and he tears nothing.
//! The skin and the muscles there are long enough for the whole of the joint's
//! range, and lie in folds, or slack, where the joint is bent the other way.
//! Models of how people move set the length of a muscle in this way, by how
//! far it is stretched over the range of the joints it crosses (Winby, Lloyd
//! and Kirk 2008, doi:10.1016/j.jbiomech.2008.03.008).
//!
//! So here each fiber of muscle between two bones is as long as the farthest its
//! joints take its ends apart, and each triangle as large as they make it
//! ([`World::most_over_joints`]), less what real muscle is still stretched there
//! ([`MUSCLE_AT_THE_END`]). Slack, it pulls on nothing ([`drawn_out`]) and does
//! not tear.
//!
//! The skin needs none of this but on the throat (`face_flesh.rs`): it slides
//! over the fat, and shares a joint's bend out along the limb, as real skin
//! does, which slid 10 to 12 mm over a wrist bent all the way and was stretched
//! by a third at the most (López-Lugo et al. 2025,
//! doi:10.22201/fi.25940732e.2025.26.4.025), where skin fails at a half.

use super::*;

/// How far real muscle is stretched where its joint can turn no further, of the
/// length it is strongest at. Most of the neck's muscles keep 80% of their
/// strength or more through all of the head's range (Vasavada, Li and Delp 1998,
/// doi:10.1097/00007632-199802150-00002), which a muscle has within about a
/// fifth of that length.
const MUSCLE_AT_THE_END: f64 = 1.2;

/// How stiff slack flesh is taken to be, as a share of what it is drawn out:
/// next to nothing, so that the solver takes back what it gave while it was
/// taut, where flesh of no stiffness would be left as it was.
const SLACK: f64 = 1.0e-9;

/// How many places of a joint's range its flesh is measured at, ends and all.
const PLACES: usize = 9;

/// The bones that carry a point, each with its share of it.
type Carried = Vec<(usize, f64)>;

/// How stiff flesh `loose` times as long, or as large, as it was drawn is where
/// it is `now` and was drawn `rest`, and how far past its slack that is, for
/// flesh as stiff as `stiffness` were it as long as drawn: slack, it pulls on
/// nothing, and then as the longer piece it is.
pub(super) fn drawn_out(stiffness: f64, now: f64, rest: f64, loose: f64) -> (f64, f64) {
    if now / rest <= loose {
        (stiffness * SLACK, 0.0)
    } else {
        (stiffness / loose, now - rest * loose)
    }
}

impl Spring {
    /// How far the fiber is stretched, of its whole length, when it is `drawn`
    /// times as long as it was drawn: slack, not at all.
    pub(super) fn past_its_slack(&self, drawn: f64) -> f64 {
        if self.loose > 1.0 && drawn > 1.0 {
            (drawn / f64::from(self.loose)).max(1.0)
        } else {
            drawn
        }
    }
}

impl World {
    /// Makes each fiber of muscle over a joint as long, and each triangle of it
    /// as large, as the joint's range needs (`Materials::flesh_spans_joints`).
    /// Called once the flesh is bound to the bones and the joints are made.
    pub(super) fn loosen_flesh_over_joints(&mut self) {
        let mut ways = HashMap::new();
        let loose = |most: f64| (most / MUSCLE_AT_THE_END).max(1.0) as f32;
        for index in 0..self.springs.len() {
            let spring = self.springs[index];
            if spring.layer == TissueLayer::Muscle {
                let (most, _) = self.most_over_joints(&[spring.a, spring.b], &mut ways);
                self.springs[index].loose = loose(most);
            }
        }
        for index in 0..self.areas.len() {
            let area = self.areas[index];
            if area.layer == TissueLayer::Muscle {
                let (most, _) = self.most_over_joints(&[area.a, area.b, area.c], &mut ways);
                self.areas[index].loose = loose(most);
            }
        }
    }

    /// The bones that carry point `index`: those it is tied to, as muscle is,
    /// each alike, or else those it keeps its place on (`PostureBinding`).
    fn carriers(&self, index: usize) -> Carried {
        let ties: Vec<usize> = (self.bone_attachments.iter())
            .filter(|tie| tie.point == index && !tie.broken)
            .map(|tie| tie.bone)
            .collect();
        if !ties.is_empty() {
            let share = 1.0 / ties.len() as f64;
            return ties.into_iter().map(|bone| (bone, share)).collect();
        }
        let posture = self.point_holds[index].posture;
        (0..2)
            .filter(|&slot| posture.weights[slot] > 0.0)
            .map(|slot| (posture.bones[slot], posture.weights[slot]))
            .collect()
    }

    /// The joints on the way from bone `from` to each bone of the body, the
    /// nearest to `from` first, each with the way round its angle turns what
    /// lies beyond it: 1 from its first bone to its second, -1 back.
    fn ways_from(&self, from: usize) -> Vec<Option<Vec<(usize, f64)>>> {
        let mut ways: Vec<Option<Vec<(usize, f64)>>> = vec![None; self.bones.len()];
        ways[from] = Some(Vec::new());
        let mut found = vec![from];
        let mut next = 0;
        while let Some(&bone) = found.get(next) {
            next += 1;
            for (index, joint) in self.bone_joints.iter().enumerate() {
                let (beyond, way) = match bone {
                    _ if joint.muscle_only || joint.broken => continue,
                    bone if bone == joint.a => (joint.b, 1.0),
                    bone if bone == joint.b => (joint.a, -1.0),
                    _ => continue,
                };
                if ways[beyond].is_none() {
                    let mut on = ways[bone].clone().unwrap_or_default();
                    // What moves with its bone turns about nothing.
                    if !joint.fixed {
                        on.push((index, way));
                    }
                    ways[beyond] = Some(on);
                    found.push(beyond);
                }
            }
        }
        ways
    }

    /// The longest the joints between them make a fiber between the points
    /// `ends`, or the largest a triangle of them, each joint anywhere in its range
    /// and the points where their bones carry them, as a share of how it was
    /// built; and the joints.
    pub(super) fn most_over_joints(
        &self,
        ends: &[usize],
        ways: &mut HashMap<usize, Vec<Option<Vec<(usize, f64)>>>>,
    ) -> (f64, Vec<usize>) {
        let homes: Vec<Vec2> = ends.iter().map(|&end| self.points[end].home).collect();
        let size = |places: &[Vec2]| match places {
            [a, b] => distance(*a, *b),
            [a, b, c] => signed_area(*a, *b, *c).abs(),
            _ => 0.0,
        };
        let built = size(&homes);
        let ends: Vec<Carried> = ends.iter().map(|&end| self.carriers(end)).collect();
        let Some(&(root, _)) = ends[0].first() else {
            return (1.0, Vec::new());
        };
        let ways = ways.entry(root).or_insert_with(|| self.ways_from(root));
        let mut joints: Vec<usize> = (ends.iter().flatten())
            .filter_map(|&(bone, _)| ways[bone].as_ref())
            .flatten()
            .map(|&(joint, _)| joint)
            .collect();
        joints.sort_unstable();
        joints.dedup();
        if joints.is_empty() || built < EPSILON {
            return (1.0, joints);
        }
        // Where `home` lies with `turns` of the joints: turned about the joint
        // farthest from the root first, as each carries all beyond it.
        let placed = |home: Vec2, carried: &Carried, turns: &[f64]| -> Vec2 {
            let mut at = Vec2::default();
            for &(bone, share) in carried {
                let mut place = home;
                for &(joint, way) in ways[bone].iter().flatten().rev() {
                    let held = &self.bone_joints[joint];
                    let second = &self.bones[held.b];
                    let pivot = lerp(second.home_a, second.home_b, held.t_b);
                    let slot = joints.binary_search(&joint).unwrap_or(0);
                    let (sin, cos) = libm::sincos(turns[slot] * way);
                    let off = subtract(place, pivot);
                    place = add(
                        pivot,
                        Vec2 {
                            x: off.x * cos - off.y * sin,
                            y: off.x * sin + off.y * cos,
                        },
                    );
                }
                at = add(at, scale(place, share));
            }
            at
        };
        let mut most = built;
        let mut turns = vec![0.0; joints.len()];
        for pose in 0..PLACES.pow(joints.len() as u32) {
            let mut left = pose;
            for (turn, &joint) in turns.iter_mut().zip(&joints) {
                let held = &self.bone_joints[joint];
                let along = (left % PLACES) as f64 / (PLACES - 1) as f64;
                *turn = held.min_angle + (held.max_angle - held.min_angle) * along;
                left /= PLACES;
            }
            let places: Vec<Vec2> = (homes.iter().zip(&ends))
                .map(|(&home, carried)| placed(home, carried, &turns))
                .collect();
            most = most.max(size(&places));
        }
        (most / built, joints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::{joint_name, subject_name};

    /// Prints the fibers that the joints between their ends stretch the most as
    /// they turn through their ranges, by joint, and how many are stretched how
    /// far (`cargo test --release --lib print_flesh_over_joints -- --ignored
    /// --nocapture`; `RP_SET` for settings).
    #[test]
    #[ignore]
    fn print_flesh_over_joints() {
        let world = ai_fighters::tests::fighters_set_from(0, SIDE_FIGHTER_SPACING);
        let mut ways = HashMap::new();
        let mut by_joint: Vec<(String, Vec<(f64, usize)>)> = Vec::new();
        let begun = std::time::Instant::now();
        for index in 0..world.springs.len() {
            if world.points[world.springs[index].a].body != 0 {
                continue;
            }
            let ends = [world.springs[index].a, world.springs[index].b];
            let (longest, joints) = world.most_over_joints(&ends, &mut ways);
            if joints.is_empty() {
                continue;
            }
            let names: Vec<String> = (joints.iter())
                .map(|&joint| joint_name(&world, joint).replace("the left fighter's ", ""))
                .collect();
            let name = names.join(" and ");
            match by_joint.iter_mut().find(|(joint, _)| *joint == name) {
                Some((_, found)) => found.push((longest, index)),
                None => by_joint.push((name, vec![(longest, index)])),
            }
        }
        println!("measured in {:.0} ms", begun.elapsed().as_secs_f64() * 1e3);
        println!("fibers over a joint, by how far its range stretches them (skin, muscle):");
        for (joint, mut found) in by_joint {
            found.sort_by(|p, q| q.0.total_cmp(&p.0));
            let over = |least: f64, layer: TissueLayer| {
                (found.iter())
                    .filter(|&&(longest, index)| {
                        longest > least && world.springs[index].layer == layer
                    })
                    .count()
            };
            let counts: Vec<String> = [1.0, 1.2, 1.35, 1.68, 2.0, 3.0]
                .iter()
                .map(|&least| {
                    format!(
                        "over {least}: {}, {}",
                        over(least, TissueLayer::Skin),
                        over(least, TissueLayer::Muscle)
                    )
                })
                .collect();
            println!("  {joint}: {}", counts.join("; "));
            for &(longest, index) in found.iter().take(5) {
                println!(
                    "      {longest:.2} [{index}] {}, {:.1} px",
                    subject_name(&world, Subject::Spring(index)).replace("the left fighter's ", ""),
                    world.springs[index].rest * world.spring_wear[index].prestretch,
                );
            }
        }
    }
}
