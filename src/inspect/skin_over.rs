//! Following the skin over a bone through each phase of a step
//! ([`World::trace`]): how deep one place of the bone lay under the skin
//! nearest it before and after each phase, and how much of the change was
//! the skin moving and how much the bone: what lets a bone show through
//! whole skin where its own flesh ([`super::follow_bone`]) stayed in place,
//! as a skull shows through the skin over it pressed in by a fist. The
//! game's bout trial and `print_bare_bones` print it (`RP_BARE_SKIN=1` with
//! `RP_BARE_BONE` and `RP_BARE_TRACE`).

use super::bare::bare_bones;
use crate::simulation::{Traced, TracedStage, Vec2, World};

/// How far apart, in pixels, the places round a bone's outline looked
/// through for the one lying nearest out are.
const PLACE_SPACING: f64 = 1.0;

fn add(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: a.x + b.x,
        y: a.y + b.y,
    }
}

fn sub(a: Vec2, b: Vec2) -> Vec2 {
    Vec2 {
        x: a.x - b.x,
        y: a.y - b.y,
    }
}

fn scale(value: Vec2, by: f64) -> Vec2 {
    Vec2 {
        x: value.x * by,
        y: value.y * by,
    }
}

fn dot(a: Vec2, b: Vec2) -> f64 {
    a.x * b.x + a.y * b.y
}

/// Where a bone lies: its middle, its angle, and its length.
#[derive(Clone, Copy)]
struct Lies {
    middle: Vec2,
    angle: f64,
    length: f64,
}

impl Lies {
    fn of(a: Vec2, b: Vec2) -> Self {
        Self {
            middle: scale(add(a, b), 0.5),
            angle: libm::atan2(b.y - a.y, b.x - a.x),
            length: libm::hypot(b.x - a.x, b.y - a.y).max(1.0e-9),
        }
    }

    fn ways(&self) -> (Vec2, Vec2) {
        let along = Vec2 {
            x: libm::cos(self.angle),
            y: libm::sin(self.angle),
        };
        let across = Vec2 {
            x: -along.y,
            y: along.x,
        };
        (along, across)
    }

    /// Where the place `(tau, sigma)` of the bone lies, along it from its
    /// `a` end and a quarter turn counterclockwise across it, as shares of
    /// its length.
    fn place(&self, (tau, sigma): (f64, f64)) -> Vec2 {
        let (along, across) = self.ways();
        add(
            self.middle,
            add(
                scale(along, (tau - 0.5) * self.length),
                scale(across, sigma * self.length),
            ),
        )
    }

    /// Which place of the bone `at` is.
    fn place_of(&self, at: Vec2) -> (f64, f64) {
        let (along, across) = self.ways();
        let off = sub(at, self.middle);
        (
            dot(off, along) / self.length + 0.5,
            dot(off, across) / self.length,
        )
    }
}

/// How deep `at` lies under the stretch of skin from `a` to `b`, its flesh
/// on the side [`World::skin_stretches_round`] gives (negative: outside it),
/// and how far from it.
fn under(at: Vec2, [a, b]: [Vec2; 2]) -> (f64, f64) {
    let side = sub(b, a);
    let length = libm::hypot(side.x, side.y).max(1.0e-9);
    let t = (dot(sub(at, a), side) / (length * length)).clamp(0.0, 1.0);
    let off = sub(at, add(a, scale(side, t)));
    let outward = Vec2 {
        x: -side.y / length,
        y: side.x / length,
    };
    (-dot(off, outward), libm::hypot(off.x, off.y))
}

/// Starts following `bone` and the whole skin round it through each phase
/// of every later step ([`World::trace`]; `world.trace(&[])` stops), and
/// returns that skin's stretches, for [`followed_skin`].
pub fn follow_skin(world: &mut World, bone: usize) -> Vec<[usize; 2]> {
    let stretches = world.skin_stretches_round(bone);
    let mut targets = vec![Traced::Bone(bone)];
    targets.extend(points_of(&stretches).into_iter().map(Traced::Point));
    world.trace(&targets);
    stretches
}

fn points_of(stretches: &[[usize; 2]]) -> Vec<usize> {
    let mut points: Vec<usize> = stretches.iter().flatten().copied().collect();
    points.sort_unstable();
    points.dedup();
    points
}

/// What the last step did to the skin over `bone`, which [`follow_skin`]
/// follows with its `stretches`, at the place `at` of the bone (along it
/// from its `a` end and across it, as shares of its length), or, with none
/// given, the place showing farthest out of its flesh, or lying nearest out:
/// a first line with the place, the stretch of skin nearest it, and how far
/// each end of that stretch has slid off where it lay on the bone as built;
/// then a line for each phase that changed how deep the place lies by more
/// than `least` pixels, its runs added up over the step, or, with `each_run`,
/// a line for each run, with when in the step it ran.
pub fn followed_skin(
    world: &World,
    bone: usize,
    stretches: &[[usize; 2]],
    at: Option<(f64, f64)>,
    least: f64,
    each_run: bool,
) -> Vec<String> {
    let Some(segment) = world.bones().get(bone) else {
        return Vec::new();
    };
    let points = world.points();
    let lies = Lies::of(segment.a, segment.b);
    let nearest = |place: Vec2| {
        stretches
            .iter()
            .map(|&ends| (ends, under(place, ends.map(|end| points[end].position))))
            .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
    };
    let place = at.or_else(|| {
        let shows = bare_bones(world)
            .into_iter()
            .find(|bare| bare.bone == bone)
            .map(|bare| lies.place_of(bare.farthest));
        shows.or_else(|| {
            let outline = world.bone_outline(segment);
            let mut places = vec![segment.a, segment.b];
            for (k, &from) in outline.iter().enumerate() {
                let to = outline[(k + 1) % outline.len()];
                let way = sub(to, from);
                let count = (libm::hypot(way.x, way.y) / PLACE_SPACING).ceil().max(1.0);
                places.extend(
                    (0..count as usize).map(|step| add(from, scale(way, step as f64 / count))),
                );
            }
            places
                .into_iter()
                .filter_map(|place| Some((nearest(place)?.1 .0, place)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, place)| lies.place_of(place))
        })
    });
    let Some(place) = place else {
        return Vec::new();
    };
    let now = lies.place(place);
    let Some((ends, (deep, _))) = nearest(now) else {
        return Vec::new();
    };
    let built = Lies::of(segment.home_a, segment.home_b);
    let slid = ends.map(|end| {
        let (tau, sigma) = lies.place_of(points[end].position);
        let (tau_built, sigma_built) = built.place_of(points[end].home);
        (
            (tau - tau_built) * lies.length,
            (sigma - sigma_built) * lies.length,
        )
    });
    let mut lines = vec![format!(
        "bone {bone} at ({:.3}, {:.3}) of it, ({:.1}, {:.1}): {deep:+.1} px under the skin between points {} and {} ({:+.1} as built), whose ends slid ({:+.1}, {:+.1}) and ({:+.1}, {:+.1}) px along and across the bone",
        place.0,
        place.1,
        now.x,
        now.y,
        ends[0],
        ends[1],
        under(built.place(place), ends.map(|end| points[end].home)).0,
        slid[0].0,
        slid[0].1,
        slid[1].0,
        slid[1].1,
    )];
    // Walked back from where everything stands after the step, each run's
    // moves taken off, as `followed_phases` walks.
    let order = points_of(stretches);
    let targets = ends.map(|end| order.binary_search(&end).map_or(0, |slot| slot + 1));
    let stages: &[TracedStage] = world.traced_stages();
    let mut calls: Vec<usize> = stages.iter().map(|stage| stage.call).collect();
    calls.sort_unstable();
    calls.dedup();
    let mut bone_at = lies;
    let mut skin_at = ends.map(|end| points[end].position);
    let deep_at = |bone: Lies, skin: [Vec2; 2]| under(bone.place(place), skin).0;
    struct Run {
        phase: &'static str,
        call: usize,
        time: f64,
        after: f64,
        by_skin: f64,
        by_bone: f64,
    }
    let mut runs: Vec<Run> = Vec::new();
    for &call in calls.iter().rev() {
        let mut found: Option<(&'static str, f64)> = None;
        let mut bone_before = bone_at;
        let mut skin_before = skin_at;
        for stage in stages.iter().filter(|stage| stage.call == call) {
            found = Some((stage.phase, stage.time));
            if stage.target == 0 {
                bone_before.middle = sub(bone_at.middle, stage.moved);
                bone_before.angle = bone_at.angle - stage.turned;
            }
            for (slot, &target) in targets.iter().enumerate() {
                if stage.target == target {
                    skin_before[slot] = sub(skin_at[slot], stage.moved);
                }
            }
        }
        let Some((phase, time)) = found else {
            continue;
        };
        // The step's prediction is taken back, untraced, as the solver
        // splits the step into substeps.
        if phase == "predict" {
            continue;
        }
        let before = deep_at(bone_before, skin_before);
        runs.push(Run {
            phase,
            call,
            time,
            after: deep_at(bone_at, skin_at),
            by_skin: deep_at(bone_before, skin_at) - before,
            by_bone: deep_at(bone_at, skin_before) - before,
        });
        bone_at = bone_before;
        skin_at = skin_before;
    }
    runs.reverse();
    let mut shown: Vec<Run> = Vec::new();
    for run in runs {
        match shown
            .iter_mut()
            .find(|known| !each_run && known.phase == run.phase)
        {
            Some(known) => {
                known.by_skin += run.by_skin;
                known.by_bone += run.by_bone;
                known.after = run.after;
            }
            None => shown.push(run),
        }
    }
    for run in shown {
        if run.by_skin.abs() <= least && run.by_bone.abs() <= least {
            continue;
        }
        let when = if each_run {
            format!(
                " at {:.2} (run {}), then {:+.1} deep",
                run.time, run.call, run.after
            )
        } else {
            String::new()
        };
        lines.push(format!(
            "{:>20}{when}: its skin {:+.2} px, the bone {:+.2}",
            run.phase, run.by_skin, run.by_bone
        ));
    }
    lines
}
