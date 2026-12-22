//! What side-view fighters' feet do on the floor while they stand: how hard
//! the floor bears each foot, the grip the engine gives it (the most it lets
//! the foot be pushed across, `World::solve_foot_holds`), how hard the foot
//! is pushed across, and how far it slides. A shoe on a dry floor grips with
//! about 0.6 of the floor's push on it (`FOOT_FRICTION`, Coulomb's law), so a
//! foot pushed across harder than that would slide on a real floor, and the
//! engine holding it is a grip no floor gives. The random fights read it out
//! (`print_random_fights`, `strike_scenarios --side-fights`), to tell whether
//! the feet grip as the floor's push lets them (`Materials::feet_grip_by_floor`).
//!
//! The floor pushes a fighter across in two ways: on each standing foot, as
//! the foot's hold (`FootHold::impulse`), and on its hips, as the push its
//! legs give them across (`balance.rs`), which stands for the floor's push
//! through the feet and comes back on each foot as its leg's share
//! (`foot_bearing`) but is given the hips alone. A real floor gives both
//! through the foot, so the two together are what its friction bounds.

use super::stance::{FOOT_FRICTION, FOOT_LIFT_MARGIN};
use super::*;

/// What one fighter's feet did on the floor over a fight while it was on
/// them (not down), each foot's, the lead's first, read at each step's last
/// substep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FeetOnFloor {
    /// The steps it stood on the floor: the floor pushed it up, or the
    /// engine gripped it, at one end at least.
    pub standing: [u32; 2],
    /// Summed over those steps, in newtons: the floor's push up on it, its
    /// grip, and how hard it was pushed across.
    pub floor_push: [f64; 2],
    pub grip: [f64; 2],
    pub across: [f64; 2],
    /// And its leg's share of the push the legs gave the hips across, in
    /// newtons, summed over those steps.
    pub hips_across: [f64; 2],
    /// Of those steps, those it was pushed across as hard as its grip let
    /// it, slipping or about to; and those an end of it was pushed across
    /// harder than a shoe on a dry floor holds under the floor's push on that
    /// end, held where a real floor lets it slide, with how much harder,
    /// summed in newtons.
    pub at_grip: [u32; 2],
    pub past_friction: [u32; 2],
    pub past_friction_n: [f64; 2],
    /// The steps the floor pushed it across in all, its hold and its leg's
    /// share of the push on the hips together, harder than a dry floor holds
    /// under the floor's push on it.
    pub past_friction_all: [u32; 2],
    /// The steps it stood while its fighter threw a punch, and of those, the
    /// steps it was held past friction, and pushed past it in all.
    pub punching: [u32; 2],
    pub past_friction_punching: [u32; 2],
    pub past_friction_all_punching: [u32; 2],
    /// How far its ends slid along the floor while they stood on it, the
    /// two ends' paths averaged, in centimetres.
    pub slid_cm: [f64; 2],
}

crate::words_of!(FeetOnFloor {
    standing,
    floor_push,
    grip,
    across,
    hips_across,
    at_grip,
    past_friction,
    past_friction_n,
    past_friction_all,
    punching,
    past_friction_punching,
    past_friction_all_punching,
    slid_cm,
});

impl FeetOnFloor {
    /// Adds another fight's feet to these.
    pub fn add(&mut self, other: &FeetOnFloor) {
        for side in 0..2 {
            self.standing[side] += other.standing[side];
            self.floor_push[side] += other.floor_push[side];
            self.grip[side] += other.grip[side];
            self.across[side] += other.across[side];
            self.hips_across[side] += other.hips_across[side];
            self.at_grip[side] += other.at_grip[side];
            self.past_friction[side] += other.past_friction[side];
            self.past_friction_n[side] += other.past_friction_n[side];
            self.past_friction_all[side] += other.past_friction_all[side];
            self.punching[side] += other.punching[side];
            self.past_friction_punching[side] += other.past_friction_punching[side];
            self.past_friction_all_punching[side] += other.past_friction_all_punching[side];
            self.slid_cm[side] += other.slid_cm[side];
        }
    }

    /// The floor's push on foot `side`, its grip, and how hard it was pushed
    /// across, on average over the steps it stood, in newtons.
    pub fn averages(&self, side: usize) -> (f64, f64, f64) {
        let steps = f64::from(self.standing[side].max(1));
        (
            self.floor_push[side] / steps,
            self.grip[side] / steps,
            self.across[side] / steps,
        )
    }

    /// One line a foot, the lead's first: what the floor bore it with and
    /// what a dry floor grips with under that against the grip the engine
    /// gave it, how often it was pushed across as hard as that or past what
    /// a dry floor holds, by its hold and in all, and how far it slid
    /// standing, over `fights` fights.
    pub fn lines(&self, fights: usize) -> Vec<String> {
        (0..2)
            .map(|side| {
                let steps = f64::from(self.standing[side].max(1));
                let punching = f64::from(self.punching[side].max(1));
                let (push, grip, across) = self.averages(side);
                let friction = FOOT_FRICTION * push;
                format!(
                    "{} foot: stood {} steps; the floor bore it with {:.0} N, a dry floor grips with {:.0} N under that, the engine let it grip with {:.0} N ({:.2} times); its hold pushed it across with {:.0} N, as hard as its grip on {:.1}% of the steps, harder than a dry floor holds on {:.1}% ({:.0} N past on average then; {:.1}% of the steps it stood while punching); its leg's share of the push on the hips across {:.0} N, the two together past what a dry floor holds on {:.1}% ({:.1}% punching); slid {:.1} cm a fight standing",
                    ["lead", "rear"][side],
                    self.standing[side],
                    push,
                    friction,
                    grip,
                    if friction > 0.0 { grip / friction } else { 0.0 },
                    across,
                    100.0 * f64::from(self.at_grip[side]) / steps,
                    100.0 * f64::from(self.past_friction[side]) / steps,
                    self.past_friction_n[side] / f64::from(self.past_friction[side].max(1)),
                    100.0 * f64::from(self.past_friction_punching[side]) / punching,
                    self.hips_across[side] / steps,
                    100.0 * f64::from(self.past_friction_all[side]) / steps,
                    100.0 * f64::from(self.past_friction_all_punching[side]) / punching,
                    self.slid_cm[side] / fights.max(1) as f64,
                )
            })
            .collect()
    }
}

/// Follows both side-view fighters' feet over a fight: `before_step` before
/// each step and `after_step` after it add the step to `fighters`, the
/// left's first.
#[derive(Clone, Debug, Default)]
pub struct FeetWatch {
    pub fighters: [FeetOnFloor; 2],
    /// Where each fighter's feet's ends stood across the window as the step
    /// began, and whether they stood on the floor.
    before: [[[(f64, bool); 2]; 2]; 2],
}

/// How far past a dry floor's friction an end must be pushed across to count
/// as held past it ([`FeetOnFloor::past_friction`]), as a share of that
/// friction and in newtons: the floor's grip solved this pass ends a hair
/// over it.
const PAST_FRICTION_SHARE: f64 = 0.01;
const PAST_FRICTION_N: f64 = 0.5;

impl FeetWatch {
    /// Notes where the feet stand as a step begins.
    pub fn before_step(&mut self, world: &World) {
        self.before = feet_ends(world);
    }

    /// Adds what the feet did over the step just played.
    pub fn after_step(&mut self, world: &World) {
        let after = feet_ends(world);
        let h = world.materials.fixed_dt / world.materials.substeps as f64;
        // An impulse over the substep, in newtons.
        let newtons = world.newtons() * h;
        let cm = world.mm_per_px() * 0.1;
        for body in 0..2 {
            let Some(rig) = world
                .bodies
                .get(body)
                .and_then(|state| state.fighter.as_ref())
            else {
                continue;
            };
            if world.fighter_fallen(body) {
                continue;
            }
            let punching = world
                .fighter_doing(body)
                .is_some_and(|doing| doing.punch.is_some());
            let feet = &mut self.fighters[body];
            for side in 0..2 {
                let Some(index) = world
                    .foot_holds
                    .iter()
                    .position(|hold| hold.bone == rig.feet[side])
                else {
                    continue;
                };
                let hold = world.foot_holds[index];
                // A step carries a swinging foot, and the floor holds none
                // of it.
                if hold.swinging {
                    continue;
                }
                for end in 0..2 {
                    let (from, to) = (self.before[body][side][end], after[body][side][end]);
                    if from.1 && to.1 {
                        feet.slid_cm[side] += (to.0 - from.0).abs() * cm * 0.5;
                    }
                }
                let stands = |end: usize| hold.grip[end] > 0.0 || hold.impulse[end].y < 0.0;
                if !(0..2).any(stands) {
                    continue;
                }
                let past_friction = |across: f64, push: f64| {
                    let friction = FOOT_FRICTION * push.max(0.0);
                    let past = across - friction;
                    (past > friction * PAST_FRICTION_SHARE + PAST_FRICTION_N * newtons)
                        .then_some(past)
                };
                let mut past = 0.0;
                let mut at_grip = false;
                for end in (0..2).filter(|&end| stands(end)) {
                    let across = hold.impulse[end].x.abs();
                    past += past_friction(across, -hold.impulse[end].y).unwrap_or(0.0);
                    at_grip |= hold.grip[end] > 0.0 && across >= 0.999 * hold.grip[end];
                }
                // The floor's push on the foot for its leg's share of the
                // push on the hips is the share itself, the leg passing it on.
                let hips = -world.foot_bearing.get(index).map_or(0.0, |back| back.x);
                let held = hold.impulse[0].x + hold.impulse[1].x;
                let push = -(hold.impulse[0].y + hold.impulse[1].y);
                let past_all = past_friction((held + hips).abs(), push).is_some();
                feet.standing[side] += 1;
                feet.floor_push[side] += push / newtons;
                feet.grip[side] += (hold.grip[0] + hold.grip[1]) / newtons;
                feet.across[side] += held.abs() / newtons;
                feet.hips_across[side] += hips.abs() / newtons;
                feet.at_grip[side] += u32::from(at_grip);
                feet.punching[side] += u32::from(punching);
                if past > 0.0 {
                    feet.past_friction[side] += 1;
                    feet.past_friction_n[side] += past / newtons;
                    feet.past_friction_punching[side] += u32::from(punching);
                }
                if past_all {
                    feet.past_friction_all[side] += 1;
                    feet.past_friction_all_punching[side] += u32::from(punching);
                }
            }
        }
    }
}

/// Where each side-view fighter's feet's ends are across the window, and
/// whether they stand on the floor, as `World::solve_foot_holds` judges it:
/// the left fighter's first, each fighter's lead foot first.
fn feet_ends(world: &World) -> [[[(f64, bool); 2]; 2]; 2] {
    let mut ends = [[[(0.0, false); 2]; 2]; 2];
    for (body, feet) in ends.iter_mut().enumerate() {
        let Some(rig) = world
            .bodies
            .get(body)
            .and_then(|state| state.fighter.as_ref())
        else {
            continue;
        };
        for (side, foot) in feet.iter_mut().enumerate() {
            let Some(bone) = world.bones.get(rig.feet[side]) else {
                continue;
            };
            let floor = world.floor_y - bone.sole.max(bone.radius.max(1.0)) - FOOT_LIFT_MARGIN;
            *foot = [(bone.a.x, bone.a.y >= floor), (bone.b.x, bone.b.y >= floor)];
        }
    }
    ends
}

impl World {
    /// Starts measuring how hard the floor pushes each point of flesh up,
    /// from nothing (`take_floor_push`), for read-outs of which parts the
    /// floor bears: a foot's holds bear only part of a fighter, its flesh
    /// lying on the floor the rest (`print_replay`'s `RP_REPLAY_FEET`).
    /// Measuring moves nothing.
    pub fn measure_floor_push(&mut self) {
        self.floor_push = Some(vec![0.0; self.points.len()]);
    }

    /// How hard the floor pushed each point up since `measure_floor_push`
    /// or the last take, index for index: the point's mass times how far
    /// the floor lifted it, summed over every lift (each lift an impulse
    /// times the substep's length); and goes on measuring from nothing.
    /// Empty when nothing is measured.
    pub fn take_floor_push(&mut self) -> Vec<f64> {
        let points = self.points.len();
        self.floor_push
            .as_mut()
            .map(|push| std::mem::replace(push, vec![0.0; points]))
            .unwrap_or_default()
    }
}

/// The floor's lifts of the flesh over a substep, for the feet's grip by
/// their flesh (`Materials::feet_grip_by_flesh`): each point's mass times how
/// far the floor lifted it, and the points it lifted, each once.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct FleshOnFloor {
    push: Vec<f64>,
    lifted: Vec<usize>,
}

impl FleshOnFloor {
    /// Notes that the floor lifted point `index` by `amount`, its mass times
    /// how far.
    pub(super) fn add(&mut self, index: usize, amount: f64) {
        if self.push.len() <= index {
            self.push.resize(index + 1, 0.0);
        }
        if self.push[index] == 0.0 {
            self.lifted.push(index);
        }
        self.push[index] += amount;
    }
}

impl World {
    /// Each foot hold's flesh push over the last substep, by its heel and
    /// ball, as an impulse (`Materials::feet_grip_by_flesh`): the floor's
    /// lifts of its fighter's flesh lying within its foot's length of its
    /// bone, heel to ball, each given to the nearer foot and to the half of
    /// it nearer the heel or the ball, as `print_replay` reads them; then
    /// notes the next substep's from nothing. Nothing while it is off.
    pub(super) fn measure_foot_flesh(&mut self, h: f64) {
        if !self.materials.feet_grip_by_flesh {
            self.flesh_on_floor = None;
            self.foot_flesh_push.clear();
            return;
        }
        let mut flesh = self.flesh_on_floor.take().unwrap_or_default();
        let feet: Vec<(usize, Vec2, Vec2)> = self
            .foot_holds
            .iter()
            .map(|hold| {
                let bone = self.bones[hold.bone];
                (bone.body as usize, bone.a, hold.ball(bone.a, bone.b))
            })
            .collect();
        self.foot_flesh_push.clear();
        self.foot_flesh_push.resize(feet.len(), [0.0; 2]);
        for &index in &flesh.lifted {
            let pushed = std::mem::take(&mut flesh.push[index]);
            let Some(point) = self.points.get(index) else {
                continue;
            };
            let mut nearest = f64::INFINITY;
            let mut part = None;
            for (foot, &(body, heel, ball)) in feet.iter().enumerate() {
                if body != point.body as usize {
                    continue;
                }
                let t = segment_t(point.position, heel, ball);
                let off = distance(point.position, add(heel, scale(subtract(ball, heel), t)));
                if off < distance(heel, ball) && off < nearest {
                    nearest = off;
                    part = Some((foot, usize::from(t > 0.5)));
                }
            }
            if let Some((foot, end)) = part {
                self.foot_flesh_push[foot][end] += pushed / h;
            }
        }
        flesh.lifted.clear();
        self.flesh_on_floor = Some(flesh);
    }
}
