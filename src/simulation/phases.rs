//! Timing of each phase of a step, to see what a step spends its time on. It
//! runs only when a caller hands the world a clock ([`World::time_phases`]),
//! as `strike_scenarios --phases` does; the app never does, so the browser
//! build needs no clock.
//!
//! The same hook can follow points and bones through every phase
//! ([`World::trace`]), as `strike_scenarios --trace` and `--why` do, to find
//! which phase throws a piece of tissue or bone, and what moved it.
//!
//! And it can add up what each phase pushes each whole body by
//! ([`World::weigh_pushes`]): a body's muscles, joints and flesh push one
//! part of it against another and cannot push the whole of it anywhere, so a
//! phase of theirs that does is a push from nothing.
//!
//! And how much energy each phase gives the flesh and the bones
//! ([`World::weigh_energy`]): nothing drives a flap of skin or a piece of
//! flesh cut off, so a phase that goes on giving one energy is what flings
//! it.

use super::soft::KG_PER_MASS;
use super::{add, midpoint, scale, subtract, BoneSegment, Point, Vec2, World};

/// Reads a clock, in milliseconds.
pub type PhaseClock = fn() -> f64;

/// Time spent in each phase of the steps timed so far.
#[derive(Clone, Debug, Default)]
pub struct PhaseTimes {
    /// Steps timed.
    pub steps: usize,
    /// Milliseconds the timed steps took, whole.
    pub total_ms: f64,
    /// The slowest step, whole.
    pub slowest_step_ms: f64,
    /// Each phase, in the order it first ran.
    pub phases: Vec<PhaseTime>,
    /// Where the next phase to record most likely sits in `phases`, since a
    /// step runs its phases in the same order every time.
    cursor: usize,
}

/// One phase of a step. A phase of the solver loop counts all its passes.
#[derive(Clone, Copy, Debug)]
pub struct PhaseTime {
    pub name: &'static str,
    pub total_ms: f64,
    /// The most this phase took in one step.
    pub slowest_step_ms: f64,
    /// Its time so far in the step being timed.
    this_step_ms: f64,
}

impl PhaseTime {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            total_ms: 0.0,
            slowest_step_ms: 0.0,
            this_step_ms: 0.0,
        }
    }
}

impl PhaseTimes {
    fn index_of(&mut self, name: &'static str) -> usize {
        if self
            .phases
            .get(self.cursor)
            .is_some_and(|phase| phase.name == name)
        {
            return self.cursor;
        }
        self.phases
            .iter()
            .position(|phase| phase.name == name)
            .unwrap_or_else(|| {
                self.phases.push(PhaseTime::new(name));
                self.phases.len() - 1
            })
    }

    fn record(&mut self, name: &'static str, ms: f64) {
        let index = self.index_of(name);
        self.phases[index].this_step_ms += ms;
        self.cursor = index + 1;
    }

    fn finish_step(&mut self, ms: f64) {
        self.steps += 1;
        self.total_ms += ms;
        self.slowest_step_ms = self.slowest_step_ms.max(ms);
        for phase in &mut self.phases {
            phase.total_ms += phase.this_step_ms;
            phase.slowest_step_ms = phase.slowest_step_ms.max(phase.this_step_ms);
            phase.this_step_ms = 0.0;
        }
        self.cursor = 0;
    }

    /// Adds the times of another run, such as another scenario's.
    pub fn merge(&mut self, other: &PhaseTimes) {
        self.steps += other.steps;
        self.total_ms += other.total_ms;
        self.slowest_step_ms = self.slowest_step_ms.max(other.slowest_step_ms);
        for phase in &other.phases {
            let index = self.index_of(phase.name);
            let mine = &mut self.phases[index];
            mine.total_ms += phase.total_ms;
            mine.slowest_step_ms = mine.slowest_step_ms.max(phase.slowest_step_ms);
        }
        self.cursor = 0;
    }
}

/// What [`World::trace`] follows through each phase of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Traced {
    Point(usize),
    /// A bone, by its middle and its angle.
    Bone(usize),
}

/// What one phase of a step did to one traced point or bone: how far it
/// moved it, and its velocity before and after, in pixels per second over
/// the substep (or the whole step) the phase ran in; for a bone, how far it
/// turned it too, and its turning speed before and after, in radians and
/// radians per second.
#[derive(Clone, Copy, Debug)]
pub struct TracedStage {
    /// Which traced thing, by its place in the list [`World::trace`] took.
    pub target: usize,
    pub phase: &'static str,
    /// Which run of a phase in the step this was, counting every phase run
    /// from the step's first, so two worlds' stages line up phase for phase.
    pub call: usize,
    /// When in the step the phase ran, as a share of the step: 0 before
    /// the solver, the start of its substep within it, and 1 after it.
    pub time: f64,
    pub moved: Vec2,
    pub velocity_before: Vec2,
    pub velocity_after: Vec2,
    pub turned: f64,
    pub spin_before: f64,
    pub spin_after: f64,
}

/// What [`World::weigh_pushes`] has added up since it was last taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pushes {
    /// Each phase, in the order it first pushed, with how much it changed
    /// each body's momentum, in newton-seconds (across the window, and down
    /// it).
    pub phases: Vec<(&'static str, Vec<Vec2>)>,
    /// Which bones of two bodies pressed on each other through their flesh
    /// (`clash.rs`), the first with the second, and the push the first took
    /// from it, in newton-seconds.
    pub met: Vec<(usize, usize, Vec2)>,
    /// Which sheets of two bodies' flesh pressed on each other skin to skin
    /// (`outline.rs`), each a body and its sheet, and the push the first
    /// took from the second, in newton-seconds.
    pub skins: Vec<((u8, u8), (u8, u8), Vec2)>,
    /// What each foot's hold on the floor gave its foot, bone and flesh
    /// together, in newton-seconds (`stance.rs`), hold for hold. The phase
    /// that solves it moves the foot's bone alone, and its flesh follows in
    /// another.
    pub holds: Vec<Vec2>,
    /// Whether the phases are weighed too, which takes each body's momentum
    /// before and after every one of them and makes a step several times as
    /// long.
    by_phase: bool,
}

impl Pushes {
    /// What the phases `named` pushed body `body` by, together.
    pub fn of(&self, body: usize, named: &[&str]) -> Vec2 {
        self.phases
            .iter()
            .filter(|(name, _)| named.contains(name))
            .filter_map(|(_, pushed)| pushed.get(body))
            .fold(Vec2::default(), |sum, &push| add(sum, push))
    }

    pub(super) fn note_skin(&mut self, first: (u8, u8), second: (u8, u8), push: Vec2) {
        match self
            .skins
            .iter_mut()
            .find(|(a, b, _)| (*a, *b) == (first, second))
        {
            Some((_, _, sum)) => *sum = add(*sum, push),
            None => self.skins.push((first, second, push)),
        }
    }

    fn note_holds(&mut self, holds: &[Vec2]) {
        if self.holds.len() < holds.len() {
            self.holds.resize(holds.len(), Vec2::default());
        }
        for (sum, &push) in self.holds.iter_mut().zip(holds) {
            *sum = add(*sum, push);
        }
    }

    fn note(&mut self, name: &'static str, body: usize, push: Vec2) {
        let index = self
            .phases
            .iter()
            .position(|(seen, _)| *seen == name)
            .unwrap_or_else(|| {
                self.phases.push((name, Vec::new()));
                self.phases.len() - 1
            });
        let pushed = &mut self.phases[index].1;
        if pushed.len() <= body {
            pushed.resize(body + 1, Vec2::default());
        }
        pushed[body] = add(pushed[body], push);
    }

    fn note_met(&mut self, first: usize, second: usize, push: Vec2) {
        match self
            .met
            .iter_mut()
            .find(|(a, b, _)| (*a, *b) == (first, second))
        {
            Some((_, _, sum)) => *sum = add(*sum, push),
            None => self.met.push((first, second, push)),
        }
    }
}

/// The parts of the body [`World::weigh_energy`] tells apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyPart {
    /// Flesh that has come loose from the muscle under it or from its bone
    /// (`World::measure_loose_flesh`), but still hangs on the rest: a flap.
    Loose,
    /// Flesh no fiber or fat joins to anything a bone holds: a piece cut or
    /// torn off (`cut_off.rs`).
    CutOff,
    /// All other flesh.
    Held,
    Bones,
}

impl EnergyPart {
    pub const ALL: [EnergyPart; 4] = [
        EnergyPart::Loose,
        EnergyPart::CutOff,
        EnergyPart::Held,
        EnergyPart::Bones,
    ];

    pub fn name(self) -> &'static str {
        match self {
            EnergyPart::Loose => "loose flesh",
            EnergyPart::CutOff => "flesh cut off",
            EnergyPart::Held => "flesh held",
            EnergyPart::Bones => "bones",
        }
    }
}

/// What each phase of the last step gave each part of the body, in joules
/// ([`World::weigh_energy`]), by the parts' places in [`EnergyPart::ALL`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnergyGiven {
    /// What each part moved with as the step began.
    pub began: [f64; 4],
    /// Each phase, in the order it first ran, and what it gave.
    pub phases: Vec<(&'static str, [f64; 4])>,
    /// Which part each point belongs to, as the step began.
    parts: Vec<EnergyPart>,
}

/// Where a traced point or bone is, and where it was a substep (or step)
/// ago; a bone's angle now and then.
#[derive(Clone, Copy)]
struct TracedPlace {
    now: Vec2,
    before: Vec2,
    angle: f64,
    angle_before: f64,
}

impl TracedPlace {
    fn of_point(point: &Point) -> Self {
        Self {
            now: point.position,
            before: point.previous,
            angle: 0.0,
            angle_before: 0.0,
        }
    }

    fn of_bone(bone: &BoneSegment) -> Self {
        let angle = |a: Vec2, b: Vec2| libm::atan2(b.y - a.y, b.x - a.x);
        Self {
            now: midpoint(bone.a, bone.b),
            before: midpoint(bone.previous_a, bone.previous_b),
            angle: angle(bone.a, bone.b),
            angle_before: angle(bone.previous_a, bone.previous_b),
        }
    }
}

/// An angle wrapped into -pi to pi.
fn wrapped(angle: f64) -> f64 {
    let turns = libm::floor((angle + std::f64::consts::PI) / std::f64::consts::TAU);
    angle - turns * std::f64::consts::TAU
}

impl World {
    /// Follows each of `traced` through each phase of every later step, for
    /// [`World::traced_stages`]; an empty list stops.
    pub fn trace(&mut self, traced: &[Traced]) {
        self.traced = traced.to_vec();
        self.traced_stages.clear();
        self.traced_clashes.clear();
    }

    /// What each phase of the last step did to what [`World::trace`]
    /// follows, the phases that left a thing alone left out.
    pub fn traced_stages(&self) -> &[TracedStage] {
        &self.traced_stages
    }

    /// While something is traced, which limbs of two bodies pressed on each
    /// other in each substep of the last step, and how hard: a line each.
    pub fn traced_clashes(&self) -> &[String] {
        &self.traced_clashes
    }

    /// Keeps, while something is traced, which limbs pressed on each other
    /// in substep `substep`, `h` long, before they are forgotten.
    pub(super) fn record_traced_clashes(&mut self, substep: usize, h: f64) {
        if self.traced.is_empty() {
            return;
        }
        let lines = self.clash_lines(h);
        self.traced_clashes.extend(
            lines
                .into_iter()
                .map(|line| format!("substep {}: {line}", substep + 1)),
        );
    }

    fn traced_place(&self, traced: Traced) -> Option<TracedPlace> {
        match traced {
            Traced::Point(index) => self.points.get(index).map(TracedPlace::of_point),
            Traced::Bone(index) => self.bones.get(index).map(TracedPlace::of_bone),
        }
    }

    fn traced_places(&self) -> Vec<Option<TracedPlace>> {
        self.traced
            .iter()
            .map(|&traced| self.traced_place(traced))
            .collect()
    }

    fn record_traced_stages(&mut self, phase: &'static str, before: &[Option<TracedPlace>]) {
        let h = self.solver_dt.max(1.0e-9);
        for (target, (&traced, before)) in self.traced.iter().zip(before).enumerate() {
            let (Some(before), Some(after)) = (*before, self.traced_place(traced)) else {
                continue;
            };
            let velocity = |place: TracedPlace| scale(subtract(place.now, place.before), 1.0 / h);
            let spin = |place: TracedPlace| wrapped(place.angle - place.angle_before) / h;
            let stage = TracedStage {
                target,
                phase,
                call: self.trace_call,
                time: self.trace_time,
                moved: subtract(after.now, before.now),
                velocity_before: velocity(before),
                velocity_after: velocity(after),
                turned: wrapped(after.angle - before.angle),
                spin_before: spin(before),
                spin_after: spin(after),
            };
            let changed = subtract(stage.velocity_after, stage.velocity_before);
            if stage.moved != Vec2::default()
                || changed != Vec2::default()
                || stage.turned != 0.0
                || stage.spin_after != stage.spin_before
            {
                self.traced_stages.push(stage);
            }
        }
    }

    /// Adds up what each phase of every later step pushes each body by, from
    /// nothing, for [`World::take_pushes`]; `false` stops. Reading them moves
    /// nothing.
    pub fn weigh_pushes(&mut self, on: bool) {
        self.pushes = on.then(|| Pushes {
            by_phase: true,
            ..Pushes::default()
        });
    }

    /// The same, but for the phases: which bones and skins of two bodies
    /// pressed on each other, and what the floor's holds gave the feet, at
    /// next to no cost.
    pub fn weigh_contacts(&mut self) {
        self.pushes = Some(Pushes::default());
    }

    /// What each phase pushed each body by since [`World::weigh_pushes`] or
    /// the last take, and goes on adding up from nothing. Empty when nothing
    /// is weighed.
    pub fn take_pushes(&mut self) -> Pushes {
        let Some(pushes) = self.pushes.as_mut() else {
            return Pushes::default();
        };
        let goes_on = Pushes {
            by_phase: pushes.by_phase,
            ..Pushes::default()
        };
        std::mem::replace(pushes, goes_on)
    }

    /// Adds up what each phase of every later step gives each part of the
    /// body, for [`World::energy_given`]; `false` stops. Reading it moves
    /// nothing.
    pub fn weigh_energy(&mut self, on: bool) {
        self.energy = on.then(EnergyGiven::default);
    }

    /// What each phase of the last step gave each part of the body, while
    /// [`World::weigh_energy`] is on.
    pub fn energy_given(&self) -> Option<&EnergyGiven> {
        self.energy.as_ref()
    }

    /// Sorts the flesh into its parts and starts the step's sums afresh.
    fn begin_weighing_energy(&mut self) {
        if self.energy.is_none() {
            return;
        }
        self.measure_loose_flesh();
        let parts: Vec<EnergyPart> = self
            .loose_flesh
            .iter()
            .zip(&self.cut_off)
            .map(|(&loose, &cut_off)| match (cut_off, loose) {
                (true, _) => EnergyPart::CutOff,
                (false, true) => EnergyPart::Loose,
                (false, false) => EnergyPart::Held,
            })
            .collect();
        let began = self.energies(&parts);
        self.energy = Some(EnergyGiven {
            began,
            phases: Vec::new(),
            parts,
        });
    }

    /// What each part of the body moves with now, in joules.
    fn energies(&self, parts: &[EnergyPart]) -> [f64; 4] {
        let metres_per_second = self.mm_per_px() * 0.001 / self.solver_dt.max(1.0e-9);
        let per_mass = 0.5 * KG_PER_MASS * metres_per_second * metres_per_second;
        let moves = |now: Vec2, before: Vec2| {
            let travel = subtract(now, before);
            travel.x * travel.x + travel.y * travel.y
        };
        let mut sums = [0.0; 4];
        for (index, point) in self.points.iter().enumerate() {
            if !(point.pinned || point.is_ghost()) {
                let part = parts.get(index).copied().unwrap_or(EnergyPart::Held);
                sums[part as usize] +=
                    per_mass * point.mass * moves(point.position, point.previous);
            }
        }
        for bone in self.bones.iter().filter(|bone| !bone.pinned) {
            sums[EnergyPart::Bones as usize] += per_mass
                * 0.5
                * bone.mass
                * (moves(bone.a, bone.previous_a) + moves(bone.b, bone.previous_b));
        }
        sums
    }

    /// Notes what phase `name` gave each part, from what they moved with
    /// before it.
    fn record_energy(&mut self, name: &'static str, before: [f64; 4]) {
        let Some(given) = self.energy.as_ref() else {
            return;
        };
        let after = self.energies(&given.parts);
        let Some(given) = self.energy.as_mut() else {
            return;
        };
        let index = given
            .phases
            .iter()
            .position(|(seen, _)| *seen == name)
            .unwrap_or_else(|| {
                given.phases.push((name, [0.0; 4]));
                given.phases.len() - 1
            });
        for part in 0..4 {
            given.phases[index].1[part] += after[part] - before[part];
        }
    }

    /// Each body's momentum as it moves now, in newton-seconds: its flesh's
    /// and its bones' mass times how far each came over the solver's present
    /// stretch of time.
    pub fn momenta(&self) -> Vec<Vec2> {
        let per_second = 1.0 / (self.solver_dt.max(1.0e-9) * self.newtons());
        let mut sums = vec![Vec2::default(); self.bodies.len()];
        for point in &self.points {
            if point.pinned || point.is_ghost() {
                continue;
            }
            if let Some(sum) = sums.get_mut(point.body as usize) {
                let travel = subtract(point.position, point.previous);
                *sum = add(*sum, scale(travel, point.mass * per_second));
            }
        }
        self.add_waiting_flesh(&mut sums, per_second);
        for index in 0..self.bones.len() {
            // A bone fixed on another is put where that one carries it at the
            // end of a pass (`rib_cage.rs`).
            let bone = self.bone_as_carried(index);
            if bone.pinned {
                continue;
            }
            if let Some(sum) = sums.get_mut(bone.body as usize) {
                let travel = subtract(
                    midpoint(bone.a, bone.b),
                    midpoint(bone.previous_a, bone.previous_b),
                );
                *sum = add(*sum, scale(travel, bone.mass * per_second));
            }
        }
        sums
    }

    /// Adds to `sums`, each body's momentum, that of the flesh waiting within a
    /// substep to follow the bones a hold, a joint or a muscle has moved
    /// (`move_flesh_with_sides`). Left out, what one phase gave showed half in
    /// it and half in the one the flesh followed in, and no phase balanced.
    fn add_waiting_flesh(&self, sums: &mut [Vec2], per_second: f64) {
        for (bone, &(shift, turn)) in self.side_motion.iter().enumerate() {
            let Some(Some(piece)) = self.bone_pieces.get(bone) else {
                continue;
            };
            if shift == Vec2::default() && turn == 0.0 {
                continue;
            }
            for &(index, share) in &self.side_flesh[bone] {
                let point = &self.points[index];
                let off = subtract(point.previous, piece.centre);
                let quarter = Vec2 {
                    x: -off.y,
                    y: off.x,
                };
                let moved = add(shift, scale(quarter, turn));
                if let Some(sum) = sums.get_mut(point.body as usize) {
                    *sum = add(*sum, scale(moved, share * point.mass * per_second));
                }
            }
        }
    }

    /// Notes what phase `name` pushed each body by, from how they moved
    /// before it.
    fn record_pushes(&mut self, name: &'static str, before: &[Vec2]) {
        let after = self.momenta();
        let Some(pushes) = self.pushes.as_mut() else {
            return;
        };
        for (body, (&before, &after)) in before.iter().zip(&after).enumerate() {
            let push = subtract(after, before);
            if push != Vec2::default() {
                pushes.note(name, body, push);
            }
        }
    }

    /// Notes which bones of two bodies pressed on each other over a substep,
    /// before they are forgotten, while pushes are added up.
    pub(super) fn record_met(&mut self) {
        if self.pushes.is_none() {
            return;
        }
        let met = self.clash_pushes();
        let newton_seconds = 1.0 / self.newtons();
        let holds: Vec<Vec2> = self
            .foot_holds
            .iter()
            .map(|hold| scale(hold.given(), newton_seconds))
            .collect();
        if let Some(pushes) = self.pushes.as_mut() {
            for (first, second, push) in met {
                pushes.note_met(first, second, push);
            }
            pushes.note_holds(&holds);
        }
    }

    /// Marks how far through the step the phases that follow run, for
    /// [`TracedStage::time`].
    pub(super) fn mark_trace_time(&mut self, time: f64) {
        self.trace_time = time;
    }

    /// Times each phase of every later step with `clock`, from fresh totals;
    /// `None` stops timing.
    pub fn time_phases(&mut self, clock: Option<PhaseClock>) {
        self.phase_clock = clock;
        self.phase_times = PhaseTimes::default();
    }

    /// What [`World::time_phases`] has measured so far.
    pub fn phase_times(&self) -> &PhaseTimes {
        &self.phase_times
    }

    /// Runs one phase of a step, timing it when a clock is set.
    pub(super) fn timed(&mut self, name: &'static str, phase: impl FnOnce(&mut Self)) {
        self.journal_phase(name);
        let traced = (!self.traced.is_empty()).then(|| self.traced_places());
        let moving = self
            .pushes
            .as_ref()
            .is_some_and(|pushes| pushes.by_phase)
            .then(|| self.momenta());
        let energies = self
            .energy
            .as_ref()
            .map(|given| self.energies(&given.parts));
        match self.phase_clock {
            Some(clock) => {
                let started = clock();
                phase(self);
                let ms = clock() - started;
                self.phase_times.record(name, ms);
            }
            None => phase(self),
        }
        if let Some(before) = traced {
            self.record_traced_stages(name, &before);
        }
        if let Some(before) = moving {
            self.record_pushes(name, &before);
        }
        if let Some(before) = energies {
            self.record_energy(name, before);
        }
        self.trace_call += 1;
    }

    /// Runs a whole step, timing it when a clock is set.
    pub(super) fn timed_step(&mut self, step: impl FnOnce(&mut Self)) {
        self.traced_stages.clear();
        self.traced_clashes.clear();
        self.trace_time = 0.0;
        self.trace_call = 0;
        self.begin_weighing_energy();
        let Some(clock) = self.phase_clock else {
            return step(self);
        };
        let started = clock();
        step(self);
        let ms = clock() - started;
        self.phase_times.finish_step(ms);
    }
}
