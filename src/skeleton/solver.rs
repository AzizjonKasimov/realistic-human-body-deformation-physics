//! The joints at their ends and everything that touches, solved together with
//! the whole skeletons (MuJoCo's Newton solver, `mj_solPrimal`).
//!
//! Each end and each contact asks for a gain in speed that brings it back out
//! softly, and the solver finds the gain of every joint at which the bones'
//! weight and those asks, friction no stronger than its cone, cost the least.
//! There is one such gain, so any solver that gets there gives MuJoCo's
//! answer; this one goes the same way there, by the cost's own curve.

use super::motion::{factor, solve};
use super::{dot, Contact, Fighter, Model, TINY};

/// Stop once the cost lies less than this above its least, on the scale of the
/// skeletons' mass (MuJoCo's `tolerance`, whose own 1e-8 stops a little short).
const CLOSE: f64 = 1e-16;
/// How flat the cost must be along a way before going on from there.
const LINE_CLOSE: f64 = 1e-10;
const MOST_TURNS: usize = 100;
const MOST_LINE_TURNS: usize = 50;
/// MuJoCo's bounds on how much of a push is taken at once.
const LEAST_TAKEN: f64 = 0.0001;
const MOST_TAKEN: f64 = 0.9999;

/// One ask: a joint's end (one way), a joint's answering muscles, or a contact
/// (its push, its friction, and against rolling).
#[derive(Clone, Debug)]
struct Ask {
    /// Its entries in `Solver::over`: the joints that move it, and how.
    entries: std::ops::Range<usize>,
    kind: Kind,
    /// How hard it holds each way (`efc_D`) and the gain it asks for
    /// (`efc_aref`).
    hold: [f64; 3],
    wants: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    End,
    /// Muscles that answer within the step (`super::Answer`), and the least and
    /// most they pull with.
    Answer([f64; 2]),
    /// Its cone's slope as solved (`mjContact.mu`) and what each way of
    /// friction may take of the push.
    Touch {
        slope: f64,
        friction: [f64; 2],
        contact: usize,
    },
}

/// How a contact is held at some gain.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Zone {
    Free,
    Held,
    /// Slipping: on the cone's side, or, of muscles, at their strength.
    Slipping,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Solver {
    /// Where each fighter's joints begin among them all, and after the last where
    /// they end.
    first: Vec<usize>,
    asks: Vec<Ask>,
    /// For each ask, the joints that move it (numbered over all fighters) and
    /// how much each way.
    over: Vec<(usize, [f64; 3])>,
    matrix: Vec<f64>,
    gain: Vec<f64>,
    /// The mass times the gain, and times the way being gone.
    weighed: Vec<f64>,
    way_weighed: Vec<f64>,
    way: Vec<f64>,
    slope: Vec<f64>,
    /// How far each ask is from what it wants, and how fast that changes
    /// along the way.
    short: Vec<[f64; 3]>,
    changes: Vec<[f64; 3]>,
    pushes: Vec<[f64; 3]>,
    /// How many turns the last solving took.
    pub turns: usize,
}

/// How a push is taken at depth `apart` (`getimpedance`, with MuJoCo's own
/// bounds).
fn taken(impedance: [f64; 5], apart: f64) -> f64 {
    let bound = |x: f64| x.clamp(LEAST_TAKEN, MOST_TAKEN);
    let (least, most) = (bound(impedance[0]), bound(impedance[1]));
    let (wide, middle, power) = (
        impedance[2].max(0.0),
        bound(impedance[3]),
        impedance[4].max(1.0),
    );
    if least == most || wide <= TINY {
        return 0.5 * (least + most);
    }
    let x = apart.abs() / wide;
    if x >= 1.0 {
        return most;
    }
    if x <= 0.0 {
        return least;
    }
    let raised = |x: f64| {
        if power == 1.0 {
            x
        } else if power == 2.0 {
            x * x
        } else {
            libm::pow(x, power)
        }
    };
    let share = if power == 1.0 {
        x
    } else if x <= middle {
        raised(x) * middle / raised(middle)
    } else {
        1.0 - raised(1.0 - x) * (1.0 - middle) / raised(1.0 - middle)
    };
    least + share * (most - least)
}

/// How stiffly and how damped an ask is brought back, and how much of it is
/// taken at once (`mj_makeImpedance`).
fn stiffness(softness: &super::Softness, step: f64, apart: f64) -> [f64; 3] {
    let most = softness.impedance[1].clamp(LEAST_TAKEN, MOST_TAKEN);
    let time = softness.reference[0].max(2.0 * step);
    let ratio = softness.reference[1];
    let spring = 1.0 / (most * most * time * time * ratio * ratio).max(TINY);
    let damping = 2.0 / (most * time).max(TINY);
    [spring, damping, taken(softness.impedance, apart)]
}

impl Solver {
    /// Finds every joint's gain in speed (`Fighter::gained`), what the ends
    /// and contacts push each joint with (`Fighter::held`) and each contact's
    /// push. Fighters that do not touch are solved apart.
    pub fn solve(&mut self, fighters: &mut [Fighter], contacts: &mut [Contact]) {
        self.turns = 0;
        if contacts.iter().any(|contact| contact.from.is_some()) {
            self.solve_together(fighters, contacts, 0);
        } else {
            for f in 0..fighters.len() {
                self.solve_together(&mut fighters[f..=f], contacts, f);
            }
        }
    }

    /// Solves `fighters`, the first of them numbered `first` in the contacts.
    fn solve_together(&mut self, fighters: &mut [Fighter], contacts: &mut [Contact], first: usize) {
        self.gather(fighters, contacts, first);
        let all = self.first[fighters.len()];
        for fighter in fighters.iter_mut() {
            fighter.answered.fill([0.0; 2]);
            fighter.stopped.fill(0.0);
        }
        if self.asks.is_empty() {
            for fighter in fighters {
                fighter.gained.copy_from_slice(&fighter.free);
                fighter.held.fill(0.0);
            }
            return;
        }
        for list in [
            &mut self.gain,
            &mut self.weighed,
            &mut self.way_weighed,
            &mut self.way,
            &mut self.slope,
        ] {
            list.clear();
            list.resize(all, 0.0);
        }
        // From the last step's gain, or from the free fall's if that costs
        // less (`warmstart`).
        let warm = self.cost_from(fighters, |fighter| &fighter.gained);
        let free = self.cost_from(fighters, |fighter| &fighter.free);
        if warm <= free {
            self.cost_from(fighters, |fighter| &fighter.gained);
        }
        let trace: f64 = fighters
            .iter()
            .map(|fighter| {
                let count = fighter.at.len();
                (0..count).map(|j| fighter.mass[j * count + j]).sum::<f64>()
            })
            .sum();
        let small = 1.0 / trace.max(TINY);
        for turn in 0..MOST_TURNS {
            self.push();
            self.find_slope(fighters);
            self.curve(fighters);
            self.way.copy_from_slice(&self.slope);
            if fighters.len() == 1 {
                factor(&fighters[0].model, &mut self.matrix);
                solve(&fighters[0].model, &self.matrix, &mut self.way);
            } else {
                split(&mut self.matrix, all);
                solve_split(&self.matrix, all, &mut self.way);
            }
            // What the cost still lacks, by its slope and curve here.
            if 0.5 * small * dot_all(&self.slope, &self.way) < CLOSE {
                break;
            }
            self.way.iter_mut().for_each(|way| *way = -*way);
            let far = self.search(fighters, small);
            if far == 0.0 {
                break;
            }
            self.turns = self.turns.max(turn + 1);
            for j in 0..all {
                self.gain[j] += far * self.way[j];
                self.weighed[j] += far * self.way_weighed[j];
            }
            for (short, change) in self.short.iter_mut().zip(&self.changes) {
                for way in 0..3 {
                    short[way] += far * change[way];
                }
            }
        }
        self.push();
        for (f, fighter) in fighters.iter_mut().enumerate() {
            fighter
                .gained
                .copy_from_slice(&self.gain[self.first[f]..self.first[f + 1]]);
            fighter.held.fill(0.0);
        }
        for ((ask, push), short) in self.asks.iter().zip(&self.pushes).zip(&self.short) {
            for &(j, by) in &self.over[ask.entries.clone()] {
                let (f, j) = self.whose(j);
                fighters[f].held[j] += by[0] * push[0] + by[1] * push[1] + by[2] * push[2];
            }
            match ask.kind {
                Kind::End => {
                    let (j, by) = self.over[ask.entries.start];
                    let (f, j) = self.whose(j);
                    fighters[f].stopped[j] = by[0] * push[0];
                }
                Kind::Touch { contact, .. } => contacts[contact].push = *push,
                Kind::Answer(_) => {
                    let (j, _) = self.over[ask.entries.start];
                    let (f, j) = self.whose(j);
                    fighters[f].answered[j] = [push[0], -ask.hold[0] * short[0]];
                }
            }
        }
    }

    /// Which fighter joint `j` among them all is of, and which of its own it is.
    fn whose(&self, j: usize) -> (usize, usize) {
        let f = usize::from(self.first.len() > 2 && j >= self.first[1]);
        (f, j - self.first[f])
    }

    /// The joints at their ends and the contacts of these fighters
    /// (`mj_instantiateLimit`, `mj_instantiateContact`,
    /// `mj_referenceConstraint`).
    fn gather(&mut self, fighters: &[Fighter], contacts: &[Contact], first: usize) {
        self.first.clear();
        self.first.push(0);
        for fighter in fighters {
            let end = self.first[self.first.len() - 1] + fighter.at.len();
            self.first.push(end);
        }
        self.asks.clear();
        self.over.clear();
        for (f, fighter) in fighters.iter().enumerate() {
            let (model, begins) = (&fighter.model, self.first[f]);
            for (j, joint) in model.joints.iter().enumerate() {
                let Some([low, high]) = joint.range else {
                    continue;
                };
                for (apart, way) in [(fighter.at[j] - low, 1.0), (high - fighter.at[j], -1.0)] {
                    if apart >= 0.0 {
                        continue;
                    }
                    let [spring, damping, taken] = stiffness(&joint.stop, model.step, apart);
                    let start = self.over.len();
                    self.over.push((begins + j, [way, 0.0, 0.0]));
                    self.asks.push(Ask {
                        entries: start..start + 1,
                        kind: Kind::End,
                        hold: [
                            1.0 / ((1.0 - taken) * joint.give / taken).max(TINY),
                            0.0,
                            0.0,
                        ],
                        wants: [
                            -damping * way * fighter.speed[j] - spring * taken * apart,
                            0.0,
                            0.0,
                        ],
                    });
                }
            }
        }
        for (f, fighter) in fighters.iter().enumerate() {
            let (model, begins) = (&fighter.model, self.first[f]);
            for (j, answer) in fighter.answers.iter().enumerate() {
                let Some(answer) = answer else {
                    continue;
                };
                // How much less they pull for each unit of gain, and what they
                // would pull with none.
                let falls = model.step * (answer.damping + model.step * answer.stiffness);
                if falls <= TINY {
                    continue;
                }
                let [aim, turning] = answer.aim;
                let ahead = fighter.at[j] + model.step * fighter.speed[j];
                let pull = answer.stiffness * (aim - ahead)
                    + answer.damping * (turning - fighter.speed[j]);
                let start = self.over.len();
                self.over.push((begins + j, [1.0, 0.0, 0.0]));
                self.asks.push(Ask {
                    entries: start..start + 1,
                    kind: Kind::Answer(answer.within),
                    hold: [falls, 0.0, 0.0],
                    wants: [pull / falls, 0.0, 0.0],
                });
            }
        }
        for (index, contact) in contacts.iter().enumerate() {
            let (on, shape) = contact.on;
            if !(first..first + fighters.len()).contains(&on) {
                continue;
            }
            let start = self.over.len();
            let across = contact.across();
            let mut give = 0.0;
            let begins = &self.first;
            let over = &mut self.over;
            let mut side = |fighter: usize, shape: usize, sign: f64| {
                let moved = &fighters[fighter - first];
                let model = &moved.model;
                let link = model.shapes[shape].link;
                give += model.links[link].give[0];
                let place = moved.own(contact.place);
                for &j in &model.moved_by[link] {
                    let own = moved.speed_of(j, place);
                    let speed = [own[0] * moved.facing, own[1]];
                    let turns = moved.moves[j].turn * moved.facing;
                    let by = if contact.crossed() {
                        [0.0, sign * speed[0], sign * speed[1]]
                    } else {
                        [
                            sign * dot(speed, contact.way),
                            sign * dot(speed, across),
                            sign * turns,
                        ]
                    };
                    over.push((begins[fighter - first] + j, by));
                }
            };
            side(on, shape, 1.0);
            if let Some((from, shape)) = contact.from {
                side(from, shape, -1.0);
            }
            let entries = start..self.over.len();
            let mut speed = [0.0; 3];
            for &(j, by) in &self.over[entries.clone()] {
                let (f, j) = self.whose(j);
                let gone = fighters[f].speed[j];
                for way in 0..3 {
                    speed[way] += by[way] * gone;
                }
            }
            let grip = &contact.grip;
            let model = &fighters[on - first].model;
            let [spring, damping, taken] = stiffness(&grip.softness, model.step, contact.apart);
            let soft = ((1.0 - taken) * give / taken).max(TINY);
            let across_soft = soft / model.friction_hold;
            // What the third way holds against: rolling, nothing, or, where
            // the two cross, sliding the other way in the plane.
            let last = if contact.crossed() {
                grip.slide
            } else if grip.holds_rolling {
                grip.roll
            } else {
                0.0
            };
            let last_hold = if last > 0.0 {
                last * last / (across_soft * grip.slide * grip.slide)
            } else {
                0.0
            };
            self.asks.push(Ask {
                entries,
                kind: Kind::Touch {
                    slope: grip.slide * (across_soft / soft).sqrt(),
                    friction: [grip.slide, last],
                    contact: index,
                },
                hold: [1.0 / soft, 1.0 / across_soft, last_hold],
                wants: [
                    if contact.apart > 0.0 {
                        // Just as fast as it reaches the floor by the step's end.
                        -(speed[0] + contact.apart / model.step) / model.step
                    } else {
                        -damping * speed[0] - spring * taken * contact.apart
                    },
                    -damping * speed[1],
                    if last > 0.0 { -damping * speed[2] } else { 0.0 },
                ],
            });
        }
        let asks = self.asks.len();
        self.short.resize(asks, [0.0; 3]);
        self.changes.resize(asks, [0.0; 3]);
        self.pushes.resize(asks, [0.0; 3]);
    }

    /// Starts from the gain `from` gives each fighter, and what it costs.
    fn cost_from(&mut self, fighters: &[Fighter], from: impl Fn(&Fighter) -> &Vec<f64>) -> f64 {
        let mut cost = 0.0;
        for (f, fighter) in fighters.iter().enumerate() {
            let mine = self.first[f]..self.first[f + 1];
            self.gain[mine.clone()].copy_from_slice(from(fighter));
            weigh(
                &fighter.model,
                &fighter.mass,
                from(fighter),
                &mut self.weighed[mine.clone()],
            );
            for (j, at) in mine.enumerate() {
                cost += 0.5
                    * (self.weighed[at] - fighter.smooth[j])
                    * (self.gain[at] - fighter.free[j]);
            }
        }
        for (ask, short) in self.asks.iter().zip(&mut self.short) {
            *short = [-ask.wants[0], -ask.wants[1], -ask.wants[2]];
            for &(j, by) in &self.over[ask.entries.clone()] {
                for way in 0..3 {
                    short[way] += by[way] * self.gain[j];
                }
            }
            cost += held(ask, *short).2;
        }
        cost
    }

    /// What the fighters' gains cost, for a look at one solving.
    #[cfg(test)]
    pub fn cost_of(&mut self, fighters: &[Fighter], contacts: &[Contact]) -> f64 {
        self.gather(fighters, contacts, 0);
        let all = self.first[fighters.len()];
        self.gain.resize(all, 0.0);
        self.weighed.resize(all, 0.0);
        self.cost_from(fighters, |fighter| &fighter.gained)
    }

    /// Every ask as it was solved last, in words, to set beside MuJoCo's.
    #[cfg(test)]
    pub fn told_of(&self, fighters: &[Fighter], contacts: &[Contact]) -> Vec<String> {
        let name = |(f, shape): (usize, usize)| fighters[f].model.shapes[shape].name.as_str();
        let (asks, pushes) = (self.asks.iter(), &self.pushes);
        asks.zip(pushes)
            .map(|(ask, push)| match ask.kind {
                Kind::End => {
                    let (j, by) = self.over[ask.entries.start];
                    let (f, j) = self.whose(j);
                    format!("end of {} of fighter {f} by {}: hold {:.5} wants {:.4} push {:.4}", fighters[f].model.joints[j].name, by[0], ask.hold[0], ask.wants[0], push[0])
                }
                Kind::Answer(within) => {
                    let (f, j) = self.whose(self.over[ask.entries.start].0);
                    format!("muscles of {} of fighter {f} within {within:.4?}: push {:.4}", fighters[f].model.joints[j].name, push[0])
                }
                Kind::Touch { slope, friction, contact, .. } => {
                    let contact = &contacts[contact];
                    let from = contact.from.map_or("floor".to_string(), |from| format!("{} of {}", name(from), from.0));
                    format!(
                        "{from} on {} of {}: apart {:.6} at {:.5?} way {:.5?} friction {friction:?} slope {slope:.5}\n   hold {:.5?} wants {:.5?} push {push:.5?}",
                        name(contact.on), contact.on.0, contact.apart, contact.place, contact.way, ask.hold, ask.wants
                    )
                }
            })
            .collect()
    }

    /// Each ask's push at the gain now (`mj_constraintUpdate`).
    fn push(&mut self) {
        for ((ask, short), push) in self.asks.iter().zip(&self.short).zip(&mut self.pushes) {
            *push = held(ask, *short).1;
        }
    }

    /// The cost's slope at the gain now (`PrimalUpdateGrad`).
    fn find_slope(&mut self, fighters: &[Fighter]) {
        for (f, fighter) in fighters.iter().enumerate() {
            let begins = self.first[f];
            for (j, smooth) in fighter.smooth.iter().enumerate() {
                self.slope[begins + j] = self.weighed[begins + j] - smooth;
            }
        }
        for (ask, push) in self.asks.iter().zip(&self.pushes) {
            if *push != [0.0; 3] {
                for &(j, by) in &self.over[ask.entries.clone()] {
                    self.slope[j] -= by[0] * push[0] + by[1] * push[1] + by[2] * push[2];
                }
            }
        }
    }

    /// The cost's curve at the gain now, its lower half (`MakeHessian`,
    /// `primalConeFactor`).
    fn curve(&mut self, fighters: &[Fighter]) {
        let all = self.first[fighters.len()];
        self.matrix.clear();
        self.matrix.resize(all * all, 0.0);
        for (f, fighter) in fighters.iter().enumerate() {
            let (from, count) = (self.first[f], fighter.at.len());
            for (j, chain) in fighter.model.chains.iter().enumerate() {
                for &k in chain {
                    self.matrix[(from + j) * all + from + k] = fighter.mass[j * count + k];
                }
            }
        }
        for (ask, &short) in self.asks.iter().zip(&self.short) {
            // The ways it curves: each a mix of the ask's three.
            let mut ways = [[0.0; 3]; 3];
            match held(ask, short).0 {
                Zone::Free => continue,
                Zone::Held => {
                    for way in 0..3 {
                        ways[way][way] = ask.hold[way].sqrt();
                    }
                }
                Zone::Slipping => {
                    let Kind::Touch {
                        slope, friction, ..
                    } = ask.kind
                    else {
                        continue;
                    };
                    let [n, slip, stiff] = on_cone(ask, slope, friction, short);
                    let far = (slip[0] * slip[0] + slip[1] * slip[1]).sqrt();
                    let along = [slip[0] / far, slip[1] / far];
                    let first = stiff[0].sqrt() * slope;
                    ways[0] = [
                        first,
                        -first * along[0] * friction[0],
                        -first * along[1] * friction[1],
                    ];
                    let rest = slope * slope - slope * (n[0] / far);
                    if rest > 0.0 {
                        let second = stiff[0].sqrt() * rest.sqrt();
                        ways[1] = [
                            0.0,
                            -second * along[1] * friction[0],
                            second * along[0] * friction[1],
                        ];
                    }
                }
            }
            let entries = &self.over[ask.entries.clone()];
            for way in ways.iter().filter(|way| **way != [0.0; 3]) {
                for (at, &(j, by)) in entries.iter().enumerate() {
                    let mine = way[0] * by[0] + way[1] * by[1] + way[2] * by[2];
                    if mine == 0.0 {
                        continue;
                    }
                    for &(k, by) in &entries[..=at] {
                        let theirs = way[0] * by[0] + way[1] * by[1] + way[2] * by[2];
                        self.matrix[j.max(k) * all + j.min(k)] += mine * theirs;
                    }
                }
            }
        }
    }

    /// How far to go along `way` for the least cost (`PrimalSearch`): where
    /// the cost along it stops falling, by its own slope and curve, held
    /// between the nearest places known to fall and to rise.
    fn search(&mut self, fighters: &[Fighter], small: f64) -> f64 {
        let long = dot_all(&self.way, &self.way).sqrt();
        if long < TINY {
            return 0.0;
        }
        for (f, fighter) in fighters.iter().enumerate() {
            let mine = self.first[f]..self.first[f + 1];
            weigh(
                &fighter.model,
                &fighter.mass,
                &self.way[mine.clone()],
                &mut self.way_weighed[mine],
            );
        }
        let mut falls = dot_all(&self.way, &self.weighed);
        for (f, fighter) in fighters.iter().enumerate() {
            falls -= dot_all(&self.way[self.first[f]..self.first[f + 1]], &fighter.smooth);
        }
        let bends = dot_all(&self.way, &self.way_weighed);
        for (ask, change) in self.asks.iter().zip(&mut self.changes) {
            *change = [0.0; 3];
            for &(j, by) in &self.over[ask.entries.clone()] {
                for way in 0..3 {
                    change[way] += by[way] * self.way[j];
                }
            }
        }
        let at = |far: f64| {
            let (mut slope, mut curve) = (falls + far * bends, bends);
            for ((ask, short), change) in self.asks.iter().zip(&self.short).zip(&self.changes) {
                let (more, bent) = along(ask, *short, *change, far);
                slope += more;
                curve += bent;
            }
            (slope, curve.max(TINY))
        };
        let near = LINE_CLOSE * long / small;
        let (slope, curve) = at(0.0);
        if slope >= 0.0 {
            return 0.0;
        }
        let (mut low, mut high) = (0.0, f64::INFINITY);
        let mut far = -slope / curve;
        for _ in 0..MOST_LINE_TURNS {
            let (slope, curve) = at(far);
            if slope.abs() < near {
                break;
            }
            if slope < 0.0 {
                low = far;
            } else {
                high = far;
            }
            let next = far - slope / curve;
            let inside = next > low && next < high;
            let after = if inside {
                next
            } else if high.is_finite() {
                0.5 * (low + high)
            } else {
                2.0 * far
            };
            if after == far || (high.is_finite() && high - low <= f64::EPSILON * high) {
                break;
            }
            far = after;
        }
        far
    }
}

/// A slipping contact's push-back measured on its cone: how far out its push
/// is, how far each way it slips, and how stiff the cone's side is.
fn on_cone(ask: &Ask, slope: f64, friction: [f64; 2], short: [f64; 3]) -> [[f64; 2]; 3] {
    let stiff = ask.hold[0] / (slope * slope * (1.0 + slope * slope));
    [
        [short[0] * slope, 0.0],
        [short[1] * friction[0], short[2] * friction[1]],
        [stiff, 0.0],
    ]
}

/// The strength muscles asked for more than they have pull with, when their
/// joint is `short` of the gain they want.
fn at_strength(ask: &Ask, [least, most]: [f64; 2], short: f64) -> Option<f64> {
    let asked = -ask.hold[0] * short;
    if asked > most {
        Some(most)
    } else if asked < least {
        Some(least)
    } else {
        None
    }
}

/// How an ask is held when it is `short` of what it wants, what it pushes
/// with, and what that costs (`updateEllipticScalar`).
fn held(ask: &Ask, short: [f64; 3]) -> (Zone, [f64; 3], f64) {
    let whole = || {
        let mut push = [0.0; 3];
        let mut cost = 0.0;
        for way in 0..3 {
            push[way] = -ask.hold[way] * short[way];
            cost += 0.5 * ask.hold[way] * short[way] * short[way];
        }
        (Zone::Held, push, cost)
    };
    let (slope, friction) = match ask.kind {
        Kind::Touch {
            slope, friction, ..
        } => (slope, friction),
        Kind::End if short[0] < 0.0 => return whole(),
        Kind::End => return (Zone::Free, [0.0; 3], 0.0),
        Kind::Answer(within) => {
            return match at_strength(ask, within, short[0]) {
                None => whole(),
                Some(push) => {
                    let cost = -push * short[0] - 0.5 * push * push / ask.hold[0];
                    (Zone::Slipping, [push, 0.0, 0.0], cost)
                }
            }
        }
    };
    let [[n, _], slip, [stiff, _]] = on_cone(ask, slope, friction, short);
    let far = (slip[0] * slip[0] + slip[1] * slip[1]).sqrt();
    if n >= slope * far || (far <= 0.0 && n >= 0.0) {
        (Zone::Free, [0.0; 3], 0.0)
    } else if slope * n + far <= 0.0 || (far <= 0.0 && n < 0.0) {
        whole()
    } else {
        let over = n - slope * far;
        let push = -stiff * over * slope;
        let across = [
            -push * slip[0] / far * friction[0],
            -push * slip[1] / far * friction[1],
        ];
        (
            Zone::Slipping,
            [push, across[0], across[1]],
            0.5 * stiff * over * over,
        )
    }
}

/// The slope and curve of an ask's cost `far` along the way its shortness
/// `changes` (`PrimalEval`).
fn along(ask: &Ask, short: [f64; 3], changes: [f64; 3], far: f64) -> (f64, f64) {
    let there = [
        short[0] + far * changes[0],
        short[1] + far * changes[1],
        short[2] + far * changes[2],
    ];
    let whole = || {
        (0..3).fold((0.0, 0.0), |(slope, curve), way| {
            (
                slope + ask.hold[way] * there[way] * changes[way],
                curve + ask.hold[way] * changes[way] * changes[way],
            )
        })
    };
    let (slope, friction) = match ask.kind {
        Kind::Touch {
            slope, friction, ..
        } => (slope, friction),
        Kind::End if there[0] < 0.0 => return whole(),
        Kind::End => return (0.0, 0.0),
        Kind::Answer(within) => {
            return at_strength(ask, within, there[0])
                .map_or_else(whole, |push| (-push * changes[0], 0.0))
        }
    };
    let [[n, _], slip, [stiff, _]] = on_cone(ask, slope, friction, there);
    let far_out = (slip[0] * slip[0] + slip[1] * slip[1]).sqrt();
    if n >= slope * far_out || (far_out <= 0.0 && n >= 0.0) {
        (0.0, 0.0)
    } else if slope * n + far_out <= 0.0 || (far_out <= 0.0 && n < 0.0) {
        whole()
    } else {
        let goes = [changes[1] * friction[0], changes[2] * friction[1]];
        let (n1, t1) = (
            changes[0] * slope,
            (slip[0] * goes[0] + slip[1] * goes[1]) / far_out,
        );
        let aside = (slip[0] * goes[1] - slip[1] * goes[0]) / far_out;
        let (over, turns) = (n - slope * far_out, n1 - slope * t1);
        (
            stiff * over * turns,
            stiff * (turns * turns + (n / far_out - slope) * (-slope * aside * aside)),
        )
    }
}

fn dot_all(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `mass` times `by` (`mj_mulM`).
fn weigh(model: &Model, mass: &[f64], by: &[f64], out: &mut [f64]) {
    let count = model.joints.len();
    out.fill(0.0);
    for (j, chain) in model.chains.iter().enumerate() {
        for &k in chain {
            let shared = mass[j * count + k];
            out[j] += shared * by[k];
            if k != j {
                out[k] += shared * by[j];
            }
        }
    }
}

/// Splits a whole matrix into its lower factor, in place (`mju_cholFactor`):
/// for two fighters touching, whose joints then all bear on each other.
fn split(matrix: &mut [f64], size: usize) {
    for j in 0..size {
        let (above, rest) = matrix.split_at_mut(j * size);
        let row = &mut rest[..size];
        for k in 0..j {
            let other = &above[k * size..k * size + size];
            let sum: f64 = row[..k].iter().zip(&other[..k]).map(|(a, b)| a * b).sum();
            row[k] = (row[k] - sum) / other[k];
        }
        let sum: f64 = row[..j].iter().map(|a| a * a).sum();
        row[j] = (row[j] - sum).max(TINY).sqrt();
    }
}

/// Solves with `split`'s factor, in place.
fn solve_split(factor: &[f64], size: usize, x: &mut [f64]) {
    for j in 0..size {
        let row = &factor[j * size..j * size + j + 1];
        let sum: f64 = row[..j].iter().zip(&x[..j]).map(|(a, b)| a * b).sum();
        x[j] = (x[j] - sum) / row[j];
    }
    for j in (0..size).rev() {
        let row = &factor[j * size..j * size + j + 1];
        x[j] /= row[j];
        let mine = x[j];
        for (x, a) in x[..j].iter_mut().zip(&row[..j]) {
            *x -= a * mine;
        }
    }
}
