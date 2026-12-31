//! Where the skeletons' shapes touch the floor and each other.

use super::{add, dot, quarter, scale, sub, turned, Fighter, Grip, Vec2, TINY};

/// Two shapes touching, or one touching the floor, in the world's frame.
#[derive(Clone, Debug)]
pub struct Contact {
    /// What pushes: a fighter and its shape, or the floor.
    pub from: Option<(usize, usize)>,
    /// What is pushed: a fighter and its shape.
    pub on: (usize, usize),
    pub place: Vec2,
    /// The way it is pushed, away from `from`; none where the middles of two
    /// shapes cross each other: MuJoCo then pushes them apart out of the
    /// picture's plane, so that in it they only rub.
    pub way: Vec2,
    /// How far apart the two are: less than nothing, since they touch, but for
    /// a shape the floor may have to stop (`Model::stops_ahead`).
    pub apart: f64,
    pub grip: Grip,
    /// What the last step pushed with along `way`, across it (a quarter turn
    /// counterclockwise from it), and against rolling; where they cross, out
    /// of the plane, right and up.
    pub push: [f64; 3],
}

impl Contact {
    /// The way its friction acts.
    pub fn across(&self) -> Vec2 {
        quarter(self.way)
    }

    /// Whether the two only rub, their middles crossing.
    pub fn crossed(&self) -> bool {
        self.way == [0.0; 2]
    }
}

/// Every contact between the floor and a shape or between two fighters'
/// shapes (`mj_collision`): a fighter's own shapes pass each other.
pub(super) fn find(fighters: &[Fighter], contacts: &mut Vec<Contact>) {
    contacts.clear();
    for (f, fighter) in fighters.iter().enumerate() {
        let model = &fighter.model;
        for (s, shape) in model.shapes.iter().enumerate() {
            if !touches(model.floor_bits, fighter.bits[s]) {
                continue;
            }
            let ends = in_world(fighter, s);
            let both = if shape.ends[0] == shape.ends[1] {
                &ends[..1]
            } else {
                &ends[..]
            };
            // The far end first, as `mjc_PlaneCapsule` takes them.
            for &middle in both.iter().rev() {
                let apart = middle[1] - shape.round;
                if apart < 0.0 || may_pass_in(fighter, shape.link, middle, apart) {
                    contacts.push(Contact {
                        from: None,
                        on: (f, s),
                        place: [middle[0], middle[1] - shape.round - apart / 2.0],
                        way: [0.0, 1.0],
                        apart,
                        grip: model.floor.with(&shape.grip),
                        push: [0.0; 3],
                    });
                }
            }
        }
    }
    for (f, one) in fighters.iter().enumerate() {
        for (g, other) in fighters.iter().enumerate().skip(f + 1) {
            for (s, mine) in one.model.shapes.iter().enumerate() {
                let mut mine_at = None;
                for (t, theirs) in other.model.shapes.iter().enumerate() {
                    if !touches(one.bits[s], other.bits[t]) {
                        continue;
                    }
                    let mine_at = *mine_at.get_or_insert_with(|| in_world(one, s));
                    let theirs_at = in_world(other, t);
                    let reach = mine.round + theirs.round;
                    if beyond(mine_at, theirs_at, reach) {
                        continue;
                    }
                    let grip = mine.grip.with(&theirs.grip);
                    for (a, b) in nearest(mine_at, theirs_at).into_iter().flatten() {
                        let between = sub(b, a);
                        let far = dot(between, between).sqrt();
                        let apart = far - reach;
                        if apart >= 0.0 {
                            continue;
                        }
                        let way = if far < TINY {
                            [0.0; 2]
                        } else {
                            scale(between, 1.0 / far)
                        };
                        contacts.push(Contact {
                            from: Some((f, s)),
                            on: (g, t),
                            place: add(a, scale(way, mine.round + apart / 2.0)),
                            way,
                            apart,
                            grip,
                            push: [0.0; 3],
                        });
                    }
                }
            }
        }
    }
}

/// How near the floor a shape may come over a step, as it goes when the step
/// begins, for the solver to see to it that it does not pass in, in metres: a foot
/// whose heel comes down is tipped by that, and its ball slams down within the
/// same step.
const AHEAD: f64 = 0.02;

/// Whether what is `apart` over the floor at `middle` on bone `link` may pass into
/// it over the coming step (`Model::stops_ahead`). MuJoCo's contacts begin once two
/// shapes overlap: a foot stamped down at 4 m/s was 17 mm in the floor before that
/// began to stop it, and in the game, whose flesh stops at the floor, its bone
/// showed through its sole for that step (2026-12-26).
fn may_pass_in(fighter: &Fighter, link: usize, middle: Vec2, apart: f64) -> bool {
    let model = &fighter.model;
    model.stops_ahead && {
        let own = fighter.own(middle);
        let rises: f64 = (model.moved_by[link].iter())
            .map(|&j| fighter.speed_of(j, own)[1] * fighter.speed[j])
            .sum();
        apart + model.step * rises < AHEAD
    }
}

/// Whether what has bits `a` touches what has bits `b` (`filterBitmask`).
fn touches(a: [u32; 2], b: [u32; 2]) -> bool {
    a[0] & b[1] != 0 || b[0] & a[1] != 0
}

/// Shape `s`'s two ends in the world.
fn in_world(fighter: &Fighter, s: usize) -> [Vec2; 2] {
    let shape = &fighter.model.shapes[s];
    shape.ends.map(|end| {
        let own = add(
            fighter.lies[shape.link].place,
            turned(fighter.lies[shape.link].facing, end),
        );
        fighter.in_world(own)
    })
}

/// Whether shape `s` of `one` and shape `t` of `other` lie clear of each other, as the
/// fighters stood when the step under way began, whatever touches what
/// (`pair_env.PairPractice.clear`).
pub(super) fn clear(one: &Fighter, s: usize, other: &Fighter, t: usize) -> bool {
    let reach = one.model.shapes[s].round + other.model.shapes[t].round;
    let (a, b) = (in_world(one, s), in_world(other, t));
    beyond(a, b, reach)
        || nearest(a, b).into_iter().flatten().all(|(p, q)| {
            let between = sub(q, p);
            dot(between, between).sqrt() > reach
        })
}

/// Whether two lines' boxes lie more than `reach` apart: the quick look
/// before the exact one.
fn beyond(a: [Vec2; 2], b: [Vec2; 2], reach: f64) -> bool {
    (0..2).any(|axis| {
        a[0][axis].min(a[1][axis]) > b[0][axis].max(b[1][axis]) + reach
            || b[0][axis].min(b[1][axis]) > a[0][axis].max(a[1][axis]) + reach
    })
}

/// The places on two lines nearest each other; two pairs where they lie side
/// by side (`mjc_segWeights`).
fn nearest(a: [Vec2; 2], b: [Vec2; 2]) -> [Option<(Vec2, Vec2)>; 2] {
    let (along, across, between) = (sub(a[1], a[0]), sub(b[1], b[0]), sub(a[0], b[0]));
    let (one, two) = (dot(along, along), dot(across, across));
    let (three, four, five) = (
        dot(across, between),
        dot(along, between),
        dot(along, across),
    );
    let on = |s: f64, t: f64| Some((add(a[0], scale(along, s)), add(b[0], scale(across, t))));
    if one <= TINY && two <= TINY {
        return [on(0.0, 0.0), None];
    }
    if one <= TINY {
        return [on(0.0, (three / two).clamp(0.0, 1.0)), None];
    }
    if two <= TINY {
        return [on((-four / one).clamp(0.0, 1.0), 0.0), None];
    }
    // Where the other line's ends fall on this one.
    let (first, last) = (-four / one, (five - four) / one);
    let held = |s: f64, t: f64| {
        if t < 0.0 {
            on(first.clamp(0.0, 1.0), 0.0)
        } else if t > 1.0 {
            on(last.clamp(0.0, 1.0), 1.0)
        } else {
            on(s, t)
        }
    };
    let turn = along[0] * across[1] - along[1] * across[0];
    if turn * turn > 1e-8 * one * two {
        let other = across[0] * between[1] - across[1] * between[0];
        let s = (turn * other / (turn * turn)).clamp(0.0, 1.0);
        return [held(s, (five * s + three) / two), None];
    }
    [held(0.0, three / two), held(1.0, (five + three) / two)]
}
