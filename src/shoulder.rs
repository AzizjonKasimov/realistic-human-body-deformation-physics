//! The shape of a fighter's shoulder seen from the side
//! (`simulation::shoulders`), as `crate::profile` has the rest of him.
//!
//! A shoulder is no hinge on the chest. The arm hangs on the shoulder blade, a
//! plate that lies on the back of the ribs and slides round them, held off the
//! breastbone by the collarbone; and flesh runs on from the chest to the arm
//! over them: the trapezius from the neck, the pectoral muscle in front, the
//! latissimus behind, and the deltoid round the arm's top. Built without them,
//! an arm was a rod laid on the trunk, and in a hard punch its end lay as much
//! as 6 cm in front of the chest with nothing between.
//!
//! Seen from the side a shoulder goes forward and back a long way as the trunk
//! turns, about as far as half the shoulders' width each way, and somewhat
//! farther as its blade slides on the ribs. What is seen of its flesh changes
//! shape with that: with the shoulder in front of the chest it reaches forward
//! from the chest to the arm, with the shoulder behind it back, and between the
//! two it lies on the chest. So the flesh is laid out for a shoulder at each of
//! [`SLID`]'s places, as how far back and how far forward it reaches at each
//! height, and for any place between by going from one to the next.
//!
//! Places here are forward and up along the chest from where a shoulder sits
//! with the trunk square to the viewer (`profile::Joints::square_shoulder`), in
//! body heights.

use crate::profile::{self, Place};
use crate::silhouette::{capsule, smooth_union, Circle};

/// A centimetre of a man 1.75 m tall, in body heights.
const CM: f64 = 1.0 / 175.0;

/// Where a shoulder's flesh is laid out for: how far forward its joint lies.
pub(crate) const SLID: [f64; 7] = [
    -17.0 * CM,
    -10.0 * CM,
    -4.0 * CM,
    4.0 * CM,
    10.0 * CM,
    16.0 * CM,
    22.0 * CM,
];

/// How many columns, from its hind end to its front one, the flesh's upper and lower
/// edges are worked out on.
const COLUMNS: usize = 28;

/// The deltoid round the arm's top: half a centimetre more than the arm itself
/// is there (`profile`'s upper arm, 5.95 cm).
const DELTOID: f64 = 6.4 * CM;
/// How far short of that the flesh ends, straight up and down: rounded off to a
/// point, its triangles there would be slivers, and the arm's own flesh rounds it.
const ENDS_SHORT: f64 = 0.8 * CM;
/// Where the shoulder's muscles come off the chest, and how far they reach round
/// there.
const ROOT: Circle = ((0.7 * CM, -4.6 * CM), 7.6 * CM);
/// How far the flesh reaches past the straight line from there to the deltoid
/// where it rounds off into the chest and the neck, and over how wide a bend.
const ROUNDS_OFF: f64 = 2.8 * CM;
const BEND: f64 = 6.0 * CM;
/// How far past the chest's middle the flesh runs on under or over it, on the
/// side away from the shoulder; how high and how low that end of it is, which
/// nobody sees; and over how much of its way toward the shoulder it grows from that
/// to its whole height.
const PAST_THE_MIDDLE: f64 = 1.0 * CM;
const HIDDEN_END: (f64, f64) = (-6.5 * CM, 4.0 * CM);
const GROWS_OVER: f64 = 5.0 * CM;
/// The highest and the lowest it goes at all.
const HIGHEST: f64 = 9.0 * CM;
const LOWEST: f64 = -11.5 * CM;

/// How far round its joint the arm's top is drawn as one with the chest it lies on:
/// 2.5 cm more than its own flesh goes round there (`profile`'s upper arm).
pub(crate) const ARM_TOP: f64 = 8.5 * CM;

/// Half the way between the two shoulders' joints, as seen from the front: how
/// far each goes forward or back as the trunk turns side-on. Biacromial breadth
/// is about 40 cm in men, and the joints lie some 2.5 cm in from its ends.
pub(crate) const HALF_WIDTH: f64 = 17.5 * CM;

/// The signed distance from `at` to the flesh of a shoulder slid `slid` forward,
/// with no bound to its heights or its far side; below 0 inside it.
fn flesh(slid: f64, at: Place) -> f64 {
    let own = capsule(at, ROOT, ((slid, 0.0), DELTOID));
    let chest = profile::chest_flesh(at, slid < 0.0);
    smooth_union(chest, own, BEND).max(own - ROUNDS_OFF)
}

/// How far back and how far forward the flesh of a shoulder slid `slid` runs.
fn ends(slid: f64) -> (f64, f64) {
    let reaches = DELTOID - ENDS_SHORT;
    if slid < 0.0 {
        (slid - reaches, PAST_THE_MIDDLE)
    } else {
        (-PAST_THE_MIDDLE, slid + reaches)
    }
}

/// The lower and the upper edge of the flesh of a shoulder slid `slid`, at `ahead`.
fn edges(slid: f64, ahead: f64) -> (f64, f64) {
    // Along the middle of it, from where it comes off the chest to the arm's joint.
    let along = ((ahead - ROOT.0 .0) / (slid - ROOT.0 .0)).clamp(0.0, 1.0);
    let middle = ROOT.0 .1 * (1.0 - along);
    let edge = |way: f64, most: f64| -> f64 {
        let inside = |far: f64| flesh(slid, (ahead, middle + way * far)) < 0.0;
        let most = (most - middle) * way;
        let (mut within, mut without) = (0.0, most);
        const STEPS: usize = 40;
        for step in 1..=STEPS {
            let far = most * step as f64 / STEPS as f64;
            if inside(far) {
                within = far;
            } else {
                without = far;
                break;
            }
        }
        if within >= most {
            return middle + way * most;
        }
        for _ in 0..12 {
            let far = 0.5 * (within + without);
            if inside(far) {
                within = far;
            } else {
                without = far;
            }
        }
        middle + way * within
    };
    let (low, high) = (edge(-1.0, LOWEST), edge(1.0, HIGHEST));
    // Its hidden end is lower than the rest.
    let from_the_end = if slid < 0.0 {
        PAST_THE_MIDDLE - ahead
    } else {
        ahead + PAST_THE_MIDDLE
    };
    let grown = (from_the_end / GROWS_OVER).clamp(0.0, 1.0);
    let grown = grown * grown * (3.0 - 2.0 * grown);
    (
        HIDDEN_END.0 + (low - HIDDEN_END.0) * grown,
        HIDDEN_END.1 + (high - HIDDEN_END.1) * grown,
    )
}

/// How the flesh of a shoulder lies wherever it has slid to: a patch from its hind
/// end to its front one between a lower and an upper edge. A place on it keeps its
/// share of the way from end to end and from edge to edge, so that as the patch
/// grows longer or higher all of it grows alike and nothing in it folds over.
pub(crate) struct Flesh {
    /// With the shoulder at each of [`SLID`], how far back and forward it runs, and
    /// its lower and upper edge at each column from its hind end to its front one.
    ends: [(f64, f64); SLID.len()],
    edges: [Vec<(f64, f64)>; SLID.len()],
}

/// Which of [`SLID`]'s places `slid` lies past, and how far on to the next.
pub(crate) fn between(slid: f64) -> (usize, f64) {
    let last = SLID.len() - 2;
    let at = (1..=last)
        .rev()
        .find(|&at| slid >= SLID[at])
        .unwrap_or_default();
    (at, (slid - SLID[at]) / (SLID[at + 1] - SLID[at]))
}

fn part_way(a: (f64, f64), b: (f64, f64), on: f64) -> (f64, f64) {
    (a.0 + (b.0 - a.0) * on, a.1 + (b.1 - a.1) * on)
}

impl Flesh {
    pub(crate) fn new() -> Flesh {
        let ends = SLID.map(ends);
        Flesh {
            ends,
            edges: std::array::from_fn(|at| {
                let (back, front) = ends[at];
                (0..=COLUMNS)
                    .map(|column| {
                        let along = column as f64 / COLUMNS as f64;
                        edges(SLID[at], back + (front - back) * along)
                    })
                    .collect()
            }),
        }
    }

    /// Its edges `along` of the way from its hind end to its front one, with the
    /// shoulder at place `at` of [`SLID`].
    fn edges_at(&self, at: usize, along: f64) -> (f64, f64) {
        let column = (along * COLUMNS as f64).clamp(0.0, COLUMNS as f64 - 1e-9);
        let first = column as usize;
        let edges = &self.edges[at];
        part_way(edges[first], edges[first + 1], column - first as f64)
    }

    /// Its ends, and its edges `along` of the way between them, with the shoulder
    /// slid `slid`.
    fn ends_with(&self, slid: f64) -> (f64, f64) {
        let (at, on) = between(slid);
        part_way(self.ends[at], self.ends[at + 1], on)
    }

    fn edges_with(&self, slid: f64, along: f64) -> (f64, f64) {
        let (at, on) = between(slid);
        part_way(self.edges_at(at, along), self.edges_at(at + 1, along), on)
    }

    /// What share of the way from its hind end to its front one, and from its lower
    /// edge to its upper one, the place `at` lies with the shoulder slid `slid`.
    pub(crate) fn shares(&self, slid: f64, at: Place) -> (f64, f64) {
        let (back, front) = self.ends_with(slid);
        let along = (at.0 - back) / (front - back);
        let (low, high) = self.edges_with(slid, along);
        (along, (at.1 - low) / (high - low))
    }

    /// Where the place with those `shares` lies with the shoulder at each of
    /// [`SLID`].
    pub(crate) fn at_each(&self, (along, up): (f64, f64)) -> [Place; SLID.len()] {
        std::array::from_fn(|at| {
            let (back, front) = self.ends[at];
            let (low, high) = self.edges_at(at, along);
            (back + (front - back) * along, low + (high - low) * up)
        })
    }

    /// Its outline with the shoulder slid `slid`, counterclockwise seen with the
    /// front to the right.
    pub(crate) fn outline(&self, slid: f64) -> Vec<Place> {
        let (back, front) = self.ends_with(slid);
        let columns = || (0..=COLUMNS).map(|column| column as f64 / COLUMNS as f64);
        let ahead = |along: f64| back + (front - back) * along;
        let low = columns().map(|along| (ahead(along), self.edges_with(slid, along).0));
        let high = columns()
            .rev()
            .map(|along| (ahead(along), self.edges_with(slid, along).1));
        low.chain(high).collect()
    }
}

/// The signed distance from `at` to the closed line `outline`; below 0 inside.
pub(crate) fn distance(outline: &[Place], at: Place) -> f64 {
    let mut nearest = f64::INFINITY;
    let mut inside = false;
    for (index, &a) in outline.iter().enumerate() {
        let b = outline[(index + 1) % outline.len()];
        let edge = (b.0 - a.0, b.1 - a.1);
        let off = (at.0 - a.0, at.1 - a.1);
        let long = edge.0 * edge.0 + edge.1 * edge.1;
        let t = ((off.0 * edge.0 + off.1 * edge.1) / long.max(1e-18)).clamp(0.0, 1.0);
        let gap = (off.0 - edge.0 * t, off.1 - edge.1 * t);
        nearest = nearest.min(gap.0 * gap.0 + gap.1 * gap.1);
        if (a.1 > at.1) != (b.1 > at.1) && at.0 < a.0 + edge.0 * (at.1 - a.1) / edge.1 {
            inside = !inside;
        }
    }
    let nearest = nearest.sqrt();
    if inside {
        -nearest
    } else {
        nearest
    }
}

/// The bones of a shoulder of a man standing with it at rest, as the chest has
/// them: forward, up, and out to the side from its middle, in centimetres.
type Round = (f64, f64, f64);

/// Round the shoulder blade's edge: the point of the shoulder, the socket for
/// the arm, the edge under the arm down to the lower tip, the edge along the
/// spine, and the upper edge with the coracoid. It lies turned about 35 degrees
/// to the front on the ribs, some 15 cm long and 10 wide.
const BLADE: [Round; 9] = [
    (0.8, 4.4, 18.2),
    (-0.6, 1.6, 16.6),
    (-1.0, -2.6, 16.0),
    (-4.6, -7.6, 12.8),
    (-7.0, -11.0, 10.4),
    (-7.8, -9.6, 9.0),
    (-8.2, -1.6, 8.0),
    (-6.8, 3.4, 9.0),
    (-2.4, 3.6, 14.0),
];
/// The ridge across the blade, from the edge along the spine to the point of the
/// shoulder.
const RIDGE: [Round; 2] = [(-8.0, 0.2, 8.2), (0.2, 4.0, 17.8)];
/// The collarbone, from the notch of the breastbone to the point of the
/// shoulder, by its two bends: about 15 cm.
const COLLARBONE: [Round; 4] = [
    (7.4, 2.6, 2.2),
    (7.6, 3.4, 6.4),
    (3.6, 4.4, 12.6),
    (0.8, 4.8, 17.4),
];
/// How far forward and back a blade slides on the ribs by itself: its collarbone
/// turning about 30 degrees each way.
pub(crate) const BLADE_FORWARD: f64 = 7.0 * CM;
pub(crate) const BLADE_BACK: f64 = 5.3 * CM;

/// A shoulder's bones as the side view shows them: the outline of its blade, the
/// ridge across it, and its collarbone.
pub(crate) struct Bones {
    pub(crate) blade: Vec<Place>,
    pub(crate) ridge: [Place; 2],
    pub(crate) collarbone: Vec<Place>,
}

/// The bones of a shoulder slid `slid` forward, `turned` of that by the trunk's turn;
/// its blade has slid on the ribs by what is left.
pub(crate) fn bones(slid: f64, turned: f64) -> Bones {
    let seen = Seen::with(slid, turned);
    let last = (COLLARBONE.len() - 1) as f64;
    Bones {
        blade: (BLADE.iter()).map(|&place| seen.at(place, 1.0)).collect(),
        ridge: RIDGE.map(|place| seen.at(place, 1.0)),
        collarbone: (COLLARBONE.iter().enumerate())
            .map(|(at, &place)| seen.at(place, at as f64 / last))
            .collect(),
    }
}

/// The two ends of its collarbone alone, the one at the breastbone first.
pub(crate) fn collarbone_ends(slid: f64, turned: f64) -> [Place; 2] {
    let seen = Seen::with(slid, turned);
    let [inner, .., outer] = COLLARBONE;
    [seen.at(inner, 0.0), seen.at(outer, 1.0)]
}

/// How places on a shoulder come out in the side view with it slid and the trunk
/// turned ([`bones`]).
struct Seen {
    sin: f64,
    cos: f64,
    /// How far the blade has slid on the ribs by itself, and how much farther than
    /// all that leaves it the arm's joint lies, which the arm hangs on.
    by_itself: f64,
    farther: f64,
}

impl Seen {
    fn with(slid: f64, turned: f64) -> Seen {
        let sin = (turned / HALF_WIDTH).clamp(-0.98, 0.98);
        let cos = (1.0 - sin * sin).sqrt();
        let by_itself = ((slid - turned) / cos).clamp(-BLADE_BACK, BLADE_FORWARD);
        let mut seen = Seen {
            sin,
            cos,
            by_itself,
            farther: 0.0,
        };
        seen.farther = slid - seen.at((0.0, 0.0, 17.5), 1.0).0;
        seen
    }

    /// Where `place` lies, which goes `holds` of the way with the blade.
    fn at(&self, (ahead, up, out): Round, holds: f64) -> Place {
        let ahead = ahead * CM + self.by_itself * holds;
        let forward = ahead * self.cos + out * CM * self.sin;
        (forward + self.farther * holds, up * CM)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wherever the shoulder has slid to, its flesh is a patch some way long and
    /// high everywhere, whose edges bend gently, so that nothing in it folds over.
    #[test]
    fn the_flesh_never_folds_over() {
        let flesh = Flesh::new();
        for step in 0..=200 {
            let slid = SLID[0] + (SLID[SLID.len() - 1] - SLID[0]) * f64::from(step) / 200.0;
            let (back, front) = flesh.ends_with(slid);
            assert!(front - back > 9.0 * CM, "slid {:.1} cm", slid / CM);
            for along in 0..=60 {
                let (low, high) = flesh.edges_with(slid, f64::from(along) / 60.0);
                assert!(
                    high - low > 5.0 * CM,
                    "slid {:.1} cm, from {:.1} to {:.1} high",
                    slid / CM,
                    low / CM,
                    high / CM
                );
            }
        }
    }

    /// The flesh reaches round the arm's top wherever the arm lies outside the
    /// chest.
    #[test]
    fn the_flesh_reaches_round_the_arm() {
        let flesh = Flesh::new();
        for slid in [-15.0, -11.0, -8.0, 8.0, 12.0, 17.5, 21.0] {
            let outline = flesh.outline(slid * CM);
            let way = if slid < 0.0 { -1.0 } else { 1.0 };
            for (ahead, up) in [(0.0, 5.9), (0.0, -5.9), (4.2, 2.0), (4.2, -2.0)] {
                let at = ((slid + way * ahead) * CM, up * CM);
                let out = distance(&outline, at) / CM;
                assert!(out < 0.4, "slid {slid} cm, {ahead}, {up}: {out:.2} cm out");
            }
        }
    }

    /// The arm's joint lies in the blade's socket, and the collarbone runs from
    /// the breastbone to the point of the shoulder, however the trunk is turned.
    #[test]
    fn the_bones_go_with_the_arm() {
        for (slid, turned) in [(8.75, 7.4), (-6.1, -7.4), (17.5, 10.5), (-9.6, -13.1)] {
            let bones = bones(slid * CM, turned * CM);
            let socket = 0.5 * (bones.blade[1].0 + bones.blade[2].0) / CM;
            assert!(
                (socket - slid).abs() < 2.5,
                "slid {slid} cm, the socket at {socket:.1}"
            );
            let [first, .., last] = bones.collarbone[..] else {
                panic!("a collarbone")
            };
            // The notch of the breastbone lies in front of the chest's middle, less
            // far the more the trunk is turned toward the viewer or away.
            let (first, last) = (first.0 / CM, last.0 / CM);
            assert!(
                (last - slid).abs() < 3.0 && first > 3.0,
                "slid {slid} cm, the collarbone from {first:.1} to {last:.1}"
            );
        }
    }
}
