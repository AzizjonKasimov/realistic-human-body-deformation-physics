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
//! So here each fiber of muscle that its joints would tear within their own range
//! is as long as the farthest they take its ends apart
//! ([`World::longest_over_joints`]), less what real muscle is still stretched
//! there ([`MUSCLE_AT_THE_END`]). Slack, it pulls on nothing
//! ([`World::spring_stiffness_at`]) and does not tear. Those are the strip down
//! the front of a fighter's neck. The rest is as long as drawn: made slack too, by
//! a fifth to two fifths, the muscle over the joints of the back let a limp body
//! come to rest sitting folded, its head 60 cm up or higher, in 62 of 104 falls of
//! a knocked-out fighter where it did in 36 (`print_judged_falls`, 2026-12-26).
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

/// How many places of a joint's range its flesh is measured at, ends and all.
const PLACES: usize = 9;

/// The bones that carry a point, each with its share of it.
type Carried = Vec<(usize, f64)>;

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
    /// Makes each fiber of muscle that its joints would tear within their range as
    /// long as the range needs (`Materials::flesh_spans_joints`). Called once the
    /// flesh is bound to the bones and the joints are made.
    pub(super) fn loosen_flesh_over_joints(&mut self) {
        let mut ways = HashMap::new();
        for index in 0..self.springs.len() {
            if self.springs[index].layer != TissueLayer::Muscle {
                continue;
            }
            let (longest, _) = self.longest_over_joints(index, &mut ways);
            if longest > self.spring_wear[index].tear_stretch {
                self.springs[index].loose = (longest / MUSCLE_AT_THE_END) as f32;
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

    /// The farthest the joints between them take the ends of fiber `index`
    /// apart, each joint anywhere in its range and its ends where their bones
    /// carry them, as a share of how far apart they were built; and the joints.
    pub(super) fn longest_over_joints(
        &self,
        index: usize,
        ways: &mut HashMap<usize, Vec<Option<Vec<(usize, f64)>>>>,
    ) -> (f64, Vec<usize>) {
        let spring = &self.springs[index];
        let (a, b) = (self.points[spring.a].home, self.points[spring.b].home);
        let built = distance(a, b);
        let ends = [spring.a, spring.b].map(|end| self.carriers(end));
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
        let mut longest = built;
        let mut turns = vec![0.0; joints.len()];
        for pose in 0..PLACES.pow(joints.len() as u32) {
            let mut left = pose;
            for (turn, &joint) in turns.iter_mut().zip(&joints) {
                let held = &self.bone_joints[joint];
                let along = (left % PLACES) as f64 / (PLACES - 1) as f64;
                *turn = held.min_angle + (held.max_angle - held.min_angle) * along;
                left /= PLACES;
            }
            let apart = distance(placed(a, &ends[0], &turns), placed(b, &ends[1], &turns));
            longest = longest.max(apart);
        }
        (longest / built, joints)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::{joint_name, subject_name};

    /// No joint of a fighter tears its muscle within its own range: with every
    /// joint as far as it goes, none is stretched near what it bears. As long as it
    /// was drawn, the strip from the breastbone to the neck was drawn out to three
    /// times its length, where muscle tears at about twice.
    #[test]
    fn no_joint_tears_its_muscle_within_its_range() {
        let nearest_to_tearing = |spans: bool| -> f64 {
            let changed = [("flesh_spans_joints".into(), spans.to_string())];
            let world = many_falls::fighters_on(&changed, SIDE_FIGHTER_SPACING);
            let mut ways = HashMap::new();
            (0..world.springs.len())
                .filter(|&index| world.springs[index].layer == TissueLayer::Muscle)
                .map(|index| {
                    let (longest, _) = world.longest_over_joints(index, &mut ways);
                    let stretched = world.springs[index].past_its_slack(longest);
                    stretched / world.spring_wear[index].tear_stretch
                })
                .fold(0.0, f64::max)
        };
        let most = nearest_to_tearing(true);
        assert!(most < 0.9, "stretched to {most:.2} of what it bears");
        let without = nearest_to_tearing(false);
        assert!(without > 1.3, "as drawn, to {without:.2} of what it bears");
    }

    /// A slack fiber pulls on nothing until it is drawn out, then as the longer
    /// fiber it is: as hard as one drawn taut that is stretched as far. Squeezed,
    /// it pushes back as before.
    #[test]
    fn a_slack_fiber_pulls_on_nothing_until_it_is_drawn_out() {
        let world = World::new(Materials::default());
        let taut = Spring {
            rest: 10.0,
            stiffness: 100.0,
            kind: SpringKind::Fiber,
            layer: TissueLayer::Muscle,
            ..Spring::default()
        };
        let slack = Spring { loose: 2.0, ..taut };
        let pull = |spring: &Spring, length: f64| {
            let (stiffness, rest) = world.spring_stiffness_at(spring, length);
            stiffness * (length - rest)
        };
        for length in [10.5, 15.0, 20.0] {
            assert_eq!(pull(&slack, length), 0.0, "at {length}");
        }
        for stretch in [1.05, 1.3, 1.8] {
            let (longer, shorter) = (pull(&slack, 20.0 * stretch), pull(&taut, 10.0 * stretch));
            assert!(shorter > 0.0 && (longer - shorter).abs() < 1.0e-9);
        }
        assert_eq!(pull(&slack, 8.0), pull(&taut, 8.0));
        for (drawn, stretched) in [(0.8, 0.8), (1.0, 1.0), (1.7, 1.0), (3.0, 1.5)] {
            assert_eq!(slack.past_its_slack(drawn), stretched);
        }
    }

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
            let (longest, joints) = world.longest_over_joints(index, &mut ways);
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
