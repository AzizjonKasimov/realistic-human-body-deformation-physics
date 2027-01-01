//! One fighter's skeleton: where its bones are, what they weigh on its joints,
//! and how its joints move on.

use std::sync::Arc;

use super::{add, dot, quarter, scale, sub, turned, Contact, Model, Vec2, Way};

/// How something moves, all of it at once: its turning, and the speed of the
/// place the skeleton is reckoned about (`Fighter::about`) as if it moved
/// along (MuJoCo's `cvel`, `cdof`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Motion {
    pub turn: f64,
    pub go: Vec2,
}

impl Motion {
    fn plus(self, other: Motion, times: f64) -> Motion {
        Motion {
            turn: self.turn + other.turn * times,
            go: add(self.go, scale(other.go, times)),
        }
    }

    /// How `other`, carried along by this motion, changes (`mju_crossMotion`).
    fn carries(self, other: Motion) -> Motion {
        let swung = quarter(other.go);
        let along = quarter(self.go);
        Motion {
            turn: 0.0,
            go: [
                self.turn * swung[0] - other.turn * along[0],
                self.turn * swung[1] - other.turn * along[1],
            ],
        }
    }
}

/// A push and how it turns about the same place (MuJoCo's `cfrc`).
#[derive(Clone, Copy, Debug, Default)]
struct Push {
    turning: f64,
    push: Vec2,
}

/// A piece's mass as it resists being moved about that place: its mass, its
/// mass times how far its middle is, and its turning mass there (`cinert`).
#[derive(Clone, Copy, Debug, Default)]
struct Heft {
    mass: f64,
    lever: Vec2,
    turning: f64,
}

impl Heft {
    /// What it takes to give it `motion` (`mju_mulInertVec`).
    fn times(self, motion: Motion) -> Push {
        let swung = quarter(self.lever);
        Push {
            turning: self.turning * motion.turn + self.lever[0] * motion.go[1]
                - self.lever[1] * motion.go[0],
            push: [
                self.mass * motion.go[0] + motion.turn * swung[0],
                self.mass * motion.go[1] + motion.turn * swung[1],
            ],
        }
    }
}

fn work(motion: Motion, push: Push) -> f64 {
    motion.turn * push.turning + dot(motion.go, push.push)
}

/// The muscles of a joint that pull as the joint will stand and turn once the
/// step is made, not as it did when the step began, and never harder than they
/// can. A pull the step itself slows (`Fighter::slows`) is left out where the
/// muscles are at their strength, as MuJoCo does, and muscles whose strength
/// now is a narrow band, as of ones that build force slowly, are at it nearly
/// always. Their pull then turned round a step late: a head thrown back at 30
/// rad/s sprang forward at 31 where it does at 24
/// (`tests::slow_muscles_brake_in_time`), and in seven fights the flesh of the
/// neck and the chest came near tearing on 755 steps instead of 433
/// (`print_strained_fibers`, 2026-12-25). Not MuJoCo's; solved as its soft
/// constraints are (`solver::Kind::Answer`).
#[derive(Clone, Copy, Debug)]
pub struct Answer {
    pub stiffness: f64,
    pub damping: f64,
    /// The turn they pull toward, and how fast that turns.
    pub aim: [f64; 2],
    /// The least and the most they pull with.
    pub within: [f64; 2],
}

/// One fighter's skeleton, moving. Matrices over its joints are kept whole,
/// row by row, the lower half filled: a joint shares mass only with the
/// joints between it and the root (`Model::chains`).
#[derive(Clone, Debug)]
pub struct Fighter {
    /// What it is made of: the same for every fighter as built, and its own once a
    /// bone of it breaks or a joint comes apart (`Model::part_link`,
    /// `Model::loosen_joint`).
    pub model: Arc<Model>,
    /// 1 facing right, -1 facing left.
    pub facing: f64,
    /// Where across the world its hips stand with its first slide at 0.
    pub stand: f64,
    /// Each joint's turn or slide, and its speed.
    pub at: Vec<f64>,
    pub speed: Vec<f64>,
    /// Its speed as the last step began.
    pub(super) began: Vec<f64>,
    /// What the muscles that take time to switch have switched to.
    pub switched: Vec<f64>,
    /// What each muscle is told (MuJoCo's `ctrl`).
    pub told: Vec<f64>,
    /// What else pushes on each joint (`push_at`), and on each bone, forward and up;
    /// cleared by the caller (`let_be`).
    pub pushed: Vec<f64>,
    outside: Vec<Vec2>,
    /// What the end of its range pushes each joint back with, as solved last.
    pub stopped: Vec<f64>,
    /// Each shape's touch bits.
    pub bits: Vec<[u32; 2]>,
    /// Each joint's gain in speed, as the last step solved it: the next
    /// solving starts from it (`qacc_warmstart`).
    pub gained: Vec<f64>,
    /// What each muscle pulled with in the last step.
    pub pulls: Vec<f64>,
    /// What all of them together pull each joint with, within its strength.
    pub muscles: Vec<f64>,
    /// What each was asked to pull with, before any strength held it back.
    pub asked: Vec<f64>,
    /// How each muscle pulls now (`Muscle::gain`, `Muscle::bias`), and how
    /// strong each joint's and each long muscle's are each way: the model's,
    /// until the caller sets this fighter's own.
    pub gains: Vec<[[f64; 3]; 2]>,
    pub strength: Vec<Option<[f64; 2]>>,
    pub long_strength: Vec<[f64; 2]>,
    /// The joints with muscles that answer within the step, besides their
    /// others: none, until the caller sets them.
    pub answers: Vec<Option<Answer>>,
    /// What those pulled with as the step was solved last, and what they were
    /// asked to, before their strength held it back.
    pub answered: Vec<[f64; 2]>,

    /// How each bone lies as the step begins.
    pub(super) lies: Vec<Lie>,
    /// The place it is all reckoned about: its root's.
    pub(super) about: Vec2,
    /// What each joint moves by turning or sliding by 1.
    pub(super) moves: Vec<Motion>,
    /// How each bone moves.
    pub(super) going: Vec<Motion>,
    changes: Vec<Motion>,
    heft: Vec<Heft>,
    pub(super) mass: Vec<f64>,
    factored: Vec<f64>,
    /// The same for the step itself (`brace`).
    braced: Vec<f64>,
    /// Weight and swing: what it takes to hold each joint's speed (`qfrc_bias`).
    pub(super) bears: Vec<f64>,
    /// Everything but joint ends and contacts (`qfrc_smooth`), and the gain in
    /// speed it alone gives.
    pub(super) smooth: Vec<f64>,
    pub(super) free: Vec<f64>,
    /// What joint ends and contacts push each joint with (`qfrc_constraint`).
    pub(super) held: Vec<f64>,
    /// How each pull falls with its joints' speeds, for the step itself.
    pub(super) slows: Vec<f64>,
    /// Where the step under way takes each joint and how fast, and the bones
    /// with them (`look_ahead`).
    pub(super) next_at: Vec<f64>,
    pub(super) next_speed: Vec<f64>,
    pub(super) next: Vec<Lie>,
}

/// How a bone lies: its place, its turn, and the turn's cosine and sine.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Lie {
    pub place: Vec2,
    pub turn: f64,
    pub facing: Vec2,
}

/// How each bone lies with the joints at `at` (`mj_kinematics`), and the way
/// each slide slides then, told to `slides`.
fn lie(model: &Model, at: &[f64], lies: &mut [Lie], mut slides: impl FnMut(usize, Vec2)) {
    for (index, link) in model.links.iter().enumerate() {
        let from = link.parent.map_or(
            Lie {
                facing: [1.0, 0.0],
                ..Lie::default()
            },
            |parent| lies[parent],
        );
        let (mut place, mut turn) = (add(from.place, turned(from.facing, link.at)), from.turn);
        for j in link.joints.clone() {
            let moved = at[j] - model.joints[j].built;
            match model.joints[j].way {
                Way::Slide(way) => {
                    let way = turned(from.facing, way);
                    place = add(place, scale(way, moved));
                    slides(j, way);
                }
                Way::Turn => turn += moved,
            }
        }
        lies[index] = Lie {
            place,
            turn,
            facing: [libm::cos(turn), libm::sin(turn)],
        };
    }
}

impl Fighter {
    /// Brings it to a stop as it stands.
    pub fn stop(&mut self) {
        for of in [&mut self.speed, &mut self.began, &mut self.gained] {
            of.fill(0.0);
        }
    }

    pub fn new(model: Arc<Model>, stand: f64, facing: f64) -> Self {
        let (joints, links) = (model.joints.len(), model.links.len());
        let side = usize::from(facing < 0.0);
        let mut fighter = Self {
            model: Arc::clone(&model),
            facing,
            stand,
            at: model.joints.iter().map(|joint| joint.built).collect(),
            speed: vec![0.0; joints],
            began: vec![0.0; joints],
            switched: vec![0.0; model.switching],
            told: vec![0.0; model.muscles.len()],
            pushed: vec![0.0; joints],
            outside: vec![[0.0; 2]; links],
            stopped: vec![0.0; joints],
            bits: model.shapes.iter().map(|shape| shape.bits[side]).collect(),
            gained: vec![0.0; joints],
            pulls: vec![0.0; model.muscles.len()],
            muscles: vec![0.0; joints],
            asked: vec![0.0; model.muscles.len()],
            gains: model
                .muscles
                .iter()
                .map(|muscle| [muscle.gain, muscle.bias])
                .collect(),
            strength: model.joints.iter().map(|joint| joint.strength).collect(),
            long_strength: model
                .long_muscles
                .iter()
                .map(|long| long.strength)
                .collect(),
            answers: vec![None; joints],
            answered: vec![[0.0; 2]; joints],
            lies: vec![Lie::default(); links],
            about: [0.0; 2],
            moves: vec![Motion::default(); joints],
            going: vec![Motion::default(); links],
            changes: vec![Motion::default(); joints],
            heft: vec![Heft::default(); links],
            mass: vec![0.0; joints * joints],
            factored: vec![0.0; joints * joints],
            braced: vec![0.0; joints * joints],
            bears: vec![0.0; joints],
            smooth: vec![0.0; joints],
            free: vec![0.0; joints],
            held: vec![0.0; joints],
            slows: vec![0.0; joints * joints],
            next_at: vec![0.0; joints],
            next_speed: vec![0.0; joints],
            next: vec![Lie::default(); links],
        };
        fighter.settle_places();
        fighter
    }

    /// Where each bone is, what each joint moves, and how fast each bone goes
    /// (`mj_kinematics`, `mj_comPos`, `mj_comVel`).
    pub(super) fn settle_places(&mut self) {
        let model = &*Arc::clone(&self.model);
        let moves = &mut self.moves;
        lie(model, &self.at, &mut self.lies, |j, way| {
            moves[j] = Motion { turn: 0.0, go: way }
        });
        self.about = self.lies[0].place;
        for (index, link) in model.links.iter().enumerate() {
            let hinge = link.joints.end - 1;
            if model.joints[hinge].way == Way::Turn {
                self.moves[hinge] = Motion {
                    turn: 1.0,
                    go: quarter(sub(self.about, self.lies[index].place)),
                };
            }
            let mut going = link
                .parent
                .map_or_else(Motion::default, |parent| self.going[parent]);
            for j in link.joints.clone() {
                self.changes[j] = going.carries(self.moves[j]);
                going = going.plus(self.moves[j], self.speed[j]);
            }
            self.going[index] = going;
        }
    }

    /// What the bones weigh on each joint, still and swinging (`mj_crb`,
    /// `mj_tendonArmature`, `mj_rne`).
    pub(super) fn weigh(&mut self) {
        let model = &*Arc::clone(&self.model);
        let count = model.joints.len();
        let mut pushes = vec![Push::default(); model.links.len()];
        let mut gains = vec![Motion::default(); model.links.len()];
        for (index, link) in model.links.iter().enumerate() {
            let middle = sub(
                add(
                    self.lies[index].place,
                    turned(self.lies[index].facing, link.centre),
                ),
                self.about,
            );
            let heft = Heft {
                mass: link.mass,
                lever: scale(middle, link.mass),
                turning: link.turning + link.mass * dot(middle, middle),
            };
            self.heft[index] = heft;
            // The fall of everything is reckoned as the floor rising.
            let mut gain = link.parent.map_or(
                Motion {
                    turn: 0.0,
                    go: [0.0, model.gravity],
                },
                |parent| gains[parent],
            );
            for j in link.joints.clone() {
                gain = gain.plus(self.changes[j], self.speed[j]);
            }
            gains[index] = gain;
            let going = self.going[index];
            let (bears, swings) = (heft.times(gain), heft.times(going));
            let swung = quarter(swings.push);
            pushes[index] = Push {
                turning: bears.turning + going.go[0] * swings.push[1]
                    - going.go[1] * swings.push[0],
                push: add(bears.push, scale(swung, going.turn)),
            };
        }
        for (index, link) in model.links.iter().enumerate().rev() {
            for j in link.joints.clone() {
                self.bears[j] = work(self.moves[j], pushes[index]);
            }
            if let Some(parent) = link.parent {
                let (push, heft) = (pushes[index], self.heft[index]);
                pushes[parent].turning += push.turning;
                pushes[parent].push = add(pushes[parent].push, push.push);
                self.heft[parent].mass += heft.mass;
                self.heft[parent].lever = add(self.heft[parent].lever, heft.lever);
                self.heft[parent].turning += heft.turning;
            }
        }
        for (j, joint) in model.joints.iter().enumerate() {
            let push = self.heft[joint.link].times(self.moves[j]);
            for &k in &model.chains[j] {
                self.mass[j * count + k] = work(self.moves[k], push);
            }
            self.mass[j * count + j] += joint.armature;
        }
        for long in &model.long_muscles {
            for &(j, mine) in &long.over {
                for &(k, theirs) in long.over.iter().filter(|(k, _)| *k <= j) {
                    self.mass[j * count + k] += long.armature * mine * theirs;
                }
            }
        }
    }

    /// The mass split for solving with it (`mj_factorM`).
    pub(super) fn split_mass(&mut self) {
        let model = &*Arc::clone(&self.model);
        self.factored.copy_from_slice(&self.mass);
        factor(model, &mut self.factored);
    }

    /// The gain in speed that pushing each joint by `push` gives, in place
    /// (`split_mass`).
    pub(super) fn solve_mass(&self, push: &mut [f64]) {
        solve(&self.model, &self.factored, push);
    }

    /// The gain in speed with no joint at its end and nothing touching
    /// (`mj_passive`, `mj_fwdAcceleration`).
    pub(super) fn free_fall(&mut self) {
        let model = &*Arc::clone(&self.model);
        for (j, joint) in model.joints.iter().enumerate() {
            let springs = -joint.spring * (self.at[j] - joint.rest) - joint.damping * self.speed[j];
            self.smooth[j] = springs - self.bears[j] + self.pushed[j] + self.muscles[j];
        }
        self.free.copy_from_slice(&self.smooth);
        solve(model, &self.factored, &mut self.free);
    }

    /// The damping and the muscles' slowing taken over the step itself
    /// (`mj_implicitSkip`), so that a stiff muscle does not shake a light bone.
    pub(super) fn brace(&mut self) {
        let model = &*Arc::clone(&self.model);
        let count = model.joints.len();
        for (j, joint) in model.joints.iter().enumerate() {
            for &k in &model.chains[j] {
                self.braced[j * count + k] =
                    self.mass[j * count + k] + model.step * self.slows[j * count + k];
            }
            self.braced[j * count + j] += model.step * joint.damping;
        }
        factor(model, &mut self.braced);
    }

    /// Where the step takes the joints as it is solved now (`mj_advance`): the
    /// speeds first, and the joints by the new speeds.
    pub(super) fn look_ahead(&mut self) {
        let model = &*Arc::clone(&self.model);
        for (gain, (smooth, held)) in self
            .next_speed
            .iter_mut()
            .zip(self.smooth.iter().zip(&self.held))
        {
            *gain = smooth + held;
        }
        solve(model, &self.braced, &mut self.next_speed);
        for j in 0..model.joints.len() {
            self.next_speed[j] = self.speed[j] + model.step * self.next_speed[j];
            self.next_at[j] = self.at[j] + model.step * self.next_speed[j];
        }
    }

    /// What hangs on each joint with nothing moving, the way it turns or slides: what
    /// pushes on it (`push_at`) less what it takes to hold the bones up there.
    pub fn hangs_on_its_joints(&mut self) -> Vec<f64> {
        self.settle_places();
        self.weigh();
        let pushes = self.pushed.iter().zip(&self.bears);
        pushes.map(|(pushed, bears)| pushed - bears).collect()
    }

    /// The step under way leaves it as it stands, whatever pushes on it.
    pub fn stand_still(&mut self) {
        self.next_at.copy_from_slice(&self.at);
        self.next_speed.fill(0.0);
    }

    /// The step made: the joints and muscles go on to where it took them.
    pub(super) fn go_on(&mut self) {
        self.switch();
        self.at.copy_from_slice(&self.next_at);
        self.began.copy_from_slice(&self.speed);
        self.speed.copy_from_slice(&self.next_speed);
    }

    /// Lays the bones out where the step under way takes them (`place_ahead`).
    pub fn lay_ahead(&mut self) {
        lie(&self.model, &self.next_at, &mut self.next, |_, _| {});
    }

    /// Where `place`, fixed on bone `link`, will be in the world as the step
    /// under way ends (`lay_ahead`).
    pub fn place_ahead(&self, link: usize, place: Vec2) -> Vec2 {
        let lie = self.next[link];
        self.in_world(add(lie.place, turned(lie.facing, place)))
    }

    /// How far joint `j` will be turned or slid as the step under way ends.
    pub fn at_ahead(&self, j: usize) -> f64 {
        self.next_at[j]
    }

    /// How fast joint `j` will turn or slide then.
    pub fn speed_ahead(&self, j: usize) -> f64 {
        self.next_speed[j]
    }

    /// Adds a push `push` on bone `link` at `place`, both in the world's
    /// frame, to what pushes on the joints (`mj_applyFT`).
    pub fn push_at(&mut self, link: usize, place: Vec2, push: Vec2) {
        let model = Arc::clone(&self.model);
        let (place, push) = (self.own(place), [push[0] * self.facing, push[1]]);
        for &j in &model.moved_by[link] {
            self.pushed[j] += dot(self.speed_of(j, place), push);
        }
        self.outside[link] = add(self.outside[link], push);
    }

    /// Forgets what pushed it.
    pub fn let_be(&mut self) {
        self.pushed.fill(0.0);
        self.outside.fill([0.0; 2]);
    }

    /// What goes through each bone's joint in the step as it is solved now, forward
    /// and up, in newtons: what the bone before gives it there for it and all that
    /// hangs on it to move as they do, whatever pushes them from outside and among
    /// `contacts`, in which it is fighter `me` (`mj_rnePostConstraint`'s
    /// `cfrc_int`). What a joint's own muscles press its bones together with is not
    /// in it: they turn the two and nothing else, here as in MuJoCo.
    pub fn carried(&self, contacts: &[Contact], me: usize) -> Vec<Vec2> {
        let model = &self.model;
        let mut gains = vec![Motion::default(); model.links.len()];
        let mut carried = vec![[0.0; 2]; model.links.len()];
        for (index, link) in model.links.iter().enumerate() {
            let floor_rises = Motion {
                turn: 0.0,
                go: [0.0, model.gravity],
            };
            let mut gain = link.parent.map_or(floor_rises, |parent| gains[parent]);
            for j in link.joints.clone() {
                let gained = (self.next_speed[j] - self.speed[j]) / model.step;
                gain = gain
                    .plus(self.changes[j], self.speed[j])
                    .plus(self.moves[j], gained);
            }
            gains[index] = gain;
            let lie = self.lies[index];
            let middle = sub(add(lie.place, turned(lie.facing, link.centre)), self.about);
            let heft = Heft {
                mass: link.mass,
                lever: scale(middle, link.mass),
                turning: 0.0,
            };
            let going = self.going[index];
            let swung = scale(quarter(heft.times(going).push), going.turn);
            carried[index] = sub(add(heft.times(gain).push, swung), self.outside[index]);
        }
        for contact in contacts {
            let [along, across, _] = contact.push;
            let push = add(scale(contact.way, along), scale(contact.across(), across));
            let push = [push[0] * self.facing, push[1]];
            let on = Some(contact.on);
            for ((of, shape), sign) in on
                .map(|on| (on, -1.0))
                .into_iter()
                .chain(contact.from.map(|from| (from, 1.0)))
            {
                if of == me {
                    let link = model.shapes[shape].link;
                    carried[link] = add(carried[link], scale(push, sign));
                }
            }
        }
        for index in (0..model.links.len()).rev() {
            if let Some(parent) = model.links[index].parent {
                carried[parent] = add(carried[parent], carried[index]);
            }
        }
        carried
    }

    /// Adds what turns bone `link` (counterclockwise in the world's frame).
    pub fn turn_link(&mut self, link: usize, turning: f64) {
        for &j in &self.model.moved_by[link] {
            self.pushed[j] += self.moves[j].turn * turning * self.facing;
        }
    }

    /// How fast `place` on bone `link` gains speed along `way`, both in the world's
    /// frame, for each newton second that pushes it that way over the step under way,
    /// all that is jointed to the bone moving with it: one over the weight behind a
    /// contact there, as solvers of jointed bodies weigh one (`J M^-1 J^T`). The
    /// joints' damping and the muscles' slowing are in it (`brace`), and joints at their
    /// ends and what else touches are not.
    pub fn gives(&self, link: usize, place: Vec2, way: Vec2) -> f64 {
        let model = &self.model;
        let (place, way) = (self.own(place), [way[0] * self.facing, way[1]]);
        let mut moved = vec![0.0; model.joints.len()];
        for &j in &model.moved_by[link] {
            moved[j] = dot(self.speed_of(j, place), way);
        }
        let mut gained = moved.clone();
        solve(model, &self.braced, &mut gained);
        moved.iter().zip(&gained).map(|(by, gain)| by * gain).sum()
    }

    /// How fast what was at `place` on bone `link` as the last step began went over it, in
    /// the world's frame: as it began and as it ended, halved. Times what pushed there, that
    /// is the energy the push gave it, whatever else pushed on it.
    pub fn went_over_step(&self, link: usize, place: Vec2) -> Vec2 {
        let place = self.own(place);
        let mut went = [0.0; 2];
        for &j in &self.model.moved_by[link] {
            let speed = 0.5 * (self.began[j] + self.speed[j]);
            went = add(went, scale(self.speed_of(j, place), speed));
        }
        [went[0] * self.facing, went[1]]
    }

    /// The speed joint `j` turning or sliding by 1 gives what is at `place`
    /// (its own frame).
    pub(super) fn speed_of(&self, j: usize, place: Vec2) -> Vec2 {
        let motion = self.moves[j];
        add(
            motion.go,
            scale(quarter(sub(place, self.about)), motion.turn),
        )
    }

    /// A place of the world in the fighter's own frame.
    pub fn own(&self, place: Vec2) -> Vec2 {
        [
            (place[0] - self.stand) * self.facing + self.model.links[0].at[0],
            place[1],
        ]
    }

    /// A place in the fighter's own frame in the world.
    pub fn in_world(&self, place: Vec2) -> Vec2 {
        [
            self.stand + (place[0] - self.model.links[0].at[0]) * self.facing,
            place[1],
        ]
    }

    /// Where `place`, fixed on bone `link` (in the bone's frame), is in the
    /// world.
    pub fn place_on(&self, link: usize, place: Vec2) -> Vec2 {
        self.in_world(add(
            self.lies[link].place,
            turned(self.lies[link].facing, place),
        ))
    }
}

/// Splits a matrix over the joints into factors, in place, from the outermost
/// joint in (`mj_factorI`): no joint gains a term with one off its chain.
pub(super) fn factor(model: &Model, matrix: &mut [f64]) {
    let count = model.joints.len();
    for j in (0..count).rev() {
        let chain = &model.chains[j];
        let through = 1.0 / matrix[j * count + j];
        for (at, &k) in chain[..chain.len() - 1].iter().enumerate().rev() {
            let share = matrix[j * count + k] * through;
            for &i in &chain[..=at] {
                matrix[k * count + i] -= share * matrix[j * count + i];
            }
            matrix[j * count + k] = share;
        }
    }
}

/// Solves with `factor`'s factors, in place (`mj_solveLD`).
pub(super) fn solve(model: &Model, factors: &[f64], x: &mut [f64]) {
    let count = model.joints.len();
    for j in (0..count).rev() {
        let chain = &model.chains[j];
        let mine = x[j];
        for &k in &chain[..chain.len() - 1] {
            x[k] -= factors[j * count + k] * mine;
        }
    }
    for j in 0..count {
        x[j] /= factors[j * count + j];
        let chain = &model.chains[j];
        for &k in &chain[..chain.len() - 1] {
            x[j] -= factors[j * count + k] * x[k];
        }
    }
}
