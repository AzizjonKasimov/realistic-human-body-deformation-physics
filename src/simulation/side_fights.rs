//! Random fights between two side-view fighters: both make a move about four
//! times a second, drawn at random from a jab, a cross, a step in or out, and
//! a lean back, a duck, or a block held or let go. The same seed plays the
//! same fight step for step, in the tests (`print_random_fights`) and in the
//! scenario tool, which plays many on all cores and sets two builds' fights
//! side by side, fight against fight (`strike_scenarios --side-fights`,
//! `--diff`).

use super::*;
use crate::inspect::Shown;

/// The moves of a random side-view fight, drawn a step at a time from a
/// seed (xorshift64).
#[derive(Clone, Debug)]
pub struct RandomMoves {
    state: u64,
    /// What each fighter holds: a lean back, a duck, and a block.
    held: [[bool; 3]; 2],
}

impl RandomMoves {
    pub fn new(seed: u64) -> RandomMoves {
        RandomMoves {
            state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
            held: [[false; 3]; 2],
        }
    }

    fn next(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// The move each fighter makes on the next step, if any, the left's
    /// first: one about four times a second, a punch two times in five.
    pub fn next_step(&mut self) -> [Option<Move>; 2] {
        let mut made = [None; 2];
        for (body, slot) in made.iter_mut().enumerate() {
            if self.next() % 15 != 0 {
                continue;
            }
            let pick = self.next() % 10;
            let held = &mut self.held[body];
            *slot = Some(match pick {
                0 | 1 => Move::Jab,
                2 | 3 => Move::Cross,
                4 => Move::StepIn,
                5 => Move::StepOut,
                6 => {
                    held[0] = !held[0];
                    Move::LeanBack(held[0])
                }
                7 => {
                    held[1] = !held[1];
                    Move::Duck(held[1])
                }
                _ => {
                    held[2] = !held[2];
                    Move::Block(held[2])
                }
            });
        }
        made
    }
}

/// One time a fighter got up again in a random side-view fight: whether a
/// blow had knocked it out, how long it was down in all, how long of that
/// getting up took, from when it began to get up (`rise.rs`) until it
/// stood, in seconds, and how many times it gave a stage of getting up up
/// and began again. A knocked-out fighter lies limp for as long as the blow
/// was hard, so only the getting up tells one build from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GetUp {
    pub knocked_out: bool,
    pub down: f64,
    pub rising: f64,
    pub began_again: u32,
}

crate::words_of!(GetUp {
    knocked_out,
    down,
    rising,
    began_again,
});

/// What a random side-view fight did, fighter by fighter, the left's first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideFight {
    pub seed: u64,
    /// The joints torn apart and put out of place, by their places in
    /// [`World::bone_joints`].
    pub torn_joints: [Vec<usize>; 2],
    pub slipped_joints: [Vec<usize>; 2],
    /// Bones broken, and fibres of skin torn or cut.
    pub bones_broken: [i32; 2],
    pub skin_torn: [i32; 2],
    /// Fibres of muscle torn, both fighters' together: the world counts
    /// them so.
    pub muscle_torn: i32,
    /// The step a blow first knocked it out on, if one did, and whether it
    /// ever fell with no knockout: its weight ran past where any step could
    /// catch it, or its hips sank to the floor.
    pub knocked_out: [Option<usize>; 2],
    pub fell: [bool; 2],
    /// How many times it went down, knocked out or fallen, how many times it
    /// got up again (`rise.rs`), and the longest it was down, in seconds,
    /// counted to the fight's end for one still down.
    pub downs: [u32; 2],
    pub got_up: [u32; 2],
    pub longest_down: [f64; 2],
    /// Each time it got up again, in order.
    pub get_ups: [Vec<GetUp>; 2],
    /// The farthest its head got from where its moves put it, in metres.
    pub head_off: [f64; 2],
    /// The fastest an end of any bone moved over a step, in metres a second.
    pub fastest: f64,
    /// The steps on which bone of it showed at least [`BONE_SHOWS_PX`] out
    /// of the flesh drawn over it (`inspect::bare_bones`) through whole
    /// skin, away from the window's sides, and the farthest out it showed
    /// so, in pixels; the steps it showed only in a wound, beside skin torn
    /// or cut ([`bone_in_a_wound`]), as an open injury shows it, a bone out
    /// through a wound counted so for as long as it keeps showing; and the
    /// steps it showed near the sides, which only random fights reach: the
    /// game's ring stops well short of them. An open break's pieces, which
    /// come out through the skin they cut, are not counted.
    pub bone_shown: [u32; 2],
    pub bone_shown_px: [f64; 2],
    pub bone_in_wounds: [u32; 2],
    pub bone_shown_at_sides: [u32; 2],
    /// The steps on which, while it was down, a joint of it that still
    /// joined its bones stood [`JOINT_FOLDS_DEG`] or more past its range
    /// with its own muscles not pushing it there (`inspect::bent_joints`),
    /// as a stop that cannot bear a fallen body's weight lets a joint fold;
    /// the farthest any of its joints stood so while it was down, in
    /// degrees; and that joint, by its place in [`World::bone_joints`]. The
    /// steps a joint stood folded so while it was on its feet. And the
    /// steps, down or up, a joint stood that far past its range pushed
    /// there by its own muscles, a pose asking for more than the joint
    /// bends: a fighter's rear foot stands on its ball, and its moves lean
    /// the shin over it further than an ankle bends, as a real foot bends
    /// at the toes.
    pub joints_folded: [u32; 2],
    pub joint_folded_deg: [f64; 2],
    pub joint_folded_most: [Option<usize>; 2],
    pub joints_folded_standing: [u32; 2],
    pub joints_overdriven: [u32; 2],
    /// How high the middle of its skull stood above the floor
    /// [`LIES_AFTER_SECONDS`] after a blow first knocked it out, in metres,
    /// if the fight went on that long: a fighter knocked out lies limp, and
    /// one whose head is still up then is propped on its own folded limbs.
    pub head_up_knocked_out: [Option<f64>; 2],
    /// What its feet did on the floor while it was on them: the floor's push
    /// on each against the grip the engine gave it, and how far each slid
    /// standing (`FeetOnFloor`).
    pub feet: [FeetOnFloor; 2],
    /// Every move made: the step, the fighter, and the move.
    pub moves: Vec<(usize, usize, Move)>,
}

// No report lists the moves: the seed gives them again.
crate::words_of!(SideFight {
    seed,
    torn_joints,
    slipped_joints,
    bones_broken,
    skin_torn,
    muscle_torn,
    knocked_out,
    fell,
    downs,
    got_up,
    longest_down,
    get_ups,
    head_off,
    fastest,
    bone_shown,
    bone_shown_px,
    bone_in_wounds,
    bone_shown_at_sides,
    joints_folded,
    joint_folded_deg,
    joint_folded_most,
    joints_folded_standing,
    joints_overdriven,
    head_up_knocked_out,
    feet,
} without { moves: Vec::new() });

/// How far out of the flesh drawn over it, in pixels (about a centimetre),
/// bone counts as showing in a fight ([`SideFight::bone_shown`]).
pub const BONE_SHOWS_PX: f64 = 3.0;

/// How far past its range, in degrees, a joint counts as folded in a fight
/// ([`SideFight::joints_folded`]): well past what a stop gives under the
/// loads of a fight, and more than halfway to where a joint slips out of
/// place (`bone_joint_subluxation_angular`, 36 degrees).
pub const JOINT_FOLDS_DEG: f64 = 20.0;

/// How long after a knockout, in seconds, a fight notes how high the
/// knocked-out fighter's head stands ([`SideFight::head_up_knocked_out`]):
/// long enough to have fallen, and before the soonest it gets up.
pub const LIES_AFTER_SECONDS: f64 = 1.5;

/// Whether bone `bone`, bare at `at`, shows in a wound: beside a fibre of
/// its own flesh's skin torn or cut, or a triangle of that skin that has
/// failed, within two point spacings.
pub fn bone_in_a_wound(world: &World, bone: &BoneSegment, at: Vec2) -> bool {
    let reach = 2.0 * world.materials.point_spacing;
    let own = |point: usize| {
        let point = &world.points[point];
        point.body == bone.body && point.sheet == bone.sheet
    };
    let near = |a: usize, b: usize| {
        distance_to_segment(at, world.points[a].position, world.points[b].position) < reach
    };
    world.springs.iter().any(|spring| {
        spring.broken
            && spring.layer == TissueLayer::Skin
            && own(spring.a)
            && near(spring.a, spring.b)
    }) || world.triangles.iter().any(|triangle| {
        triangle.layer == TissueLayer::Skin
            && own(triangle.a)
            && !world.triangle_alive(triangle)
            && (near(triangle.a, triangle.b)
                || near(triangle.b, triangle.c)
                || near(triangle.c, triangle.a))
    })
}

/// Plays random fight `seed` for `seconds` between two side-view fighters
/// built on `materials`, and says what it did.
pub fn play_side_fight(seed: u64, seconds: f64, materials: Materials) -> SideFight {
    play_side_fight_timed(seed, seconds, materials, None).0
}

/// Plays random fight `seed` as [`play_side_fight`] does, and with `clock`
/// times every phase of its steps ([`World::time_phases`]) and the checks
/// it makes after each step (bone through the skin, knockouts, falls, heads
/// off their poses), whose milliseconds come last; `strike_scenarios
/// --side-fights N --phases` lists them. Timing changes nothing the fight
/// does.
pub fn play_side_fight_timed(
    seed: u64,
    seconds: f64,
    materials: Materials,
    clock: Option<PhaseClock>,
) -> (SideFight, PhaseTimes, f64) {
    let mut world = create_side_fighters(materials);
    if clock.is_some() {
        world.time_phases(clock);
    }
    let mut checks_ms = 0.0;
    let dt = world.materials.fixed_dt;
    let mut moves = RandomMoves::new(seed);
    let mut fight = SideFight {
        seed,
        ..SideFight::default()
    };
    let steps = (seconds / dt) as usize;
    let metres = world.mm_per_px() * 0.001;
    let mut down_since: [Option<usize>; 2] = [None; 2];
    // The step each fighter down began to get up on, whether a blow had
    // knocked it out as it went down, and how often it has begun again.
    let mut rising_since: [Option<usize>; 2] = [None; 2];
    let mut down_knocked_out = [false; 2];
    let mut began_again = [0; 2];
    // Each bone showing now, and whether it came out in a wound: a bone
    // out through torn skin is a wound's for as long as it keeps showing,
    // though the bare place farthest out moves off the tear as it swings
    // (`bone_in_a_wound` judges a place).
    let mut wounded: Vec<bool> = Vec::new();
    let mut feet = FeetWatch::default();
    for step in 0..steps {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            if let Some(made) = made {
                input.moves[body] = Some((body, made));
                fight.moves.push((step + 1, body, made));
            }
        }
        feet.before_step(&world);
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let checked = clock.map(|clock| clock());
        feet.after_step(&world);
        let fastest = world
            .bones
            .iter()
            .map(|bone| distance(bone.a, bone.previous_a).max(distance(bone.b, bone.previous_b)))
            .fold(0.0, f64::max)
            / dt
            * metres;
        fight.fastest = fight.fastest.max(fastest);
        // Through whole skin, in a wound, and near the sides.
        let mut shown = [[false; 3]; 2];
        wounded.resize(world.bones.len(), false);
        let mut showing = vec![false; world.bones.len()];
        for bare in crate::inspect::bare_bones(&world) {
            let body = world.bones[bare.bone].body as usize;
            if body > 1 {
                continue;
            }
            let kind = crate::inspect::shown(&world, &bare);
            if kind.is_some() {
                showing[bare.bone] = true;
            }
            if kind == Some(Shown::InWound) {
                wounded[bare.bone] = true;
            }
            match kind {
                Some(Shown::AtSides) => shown[body][2] = true,
                Some(Shown::InWound) => shown[body][1] = true,
                Some(Shown::Whole) if wounded[bare.bone] => shown[body][1] = true,
                Some(Shown::Whole) => {
                    shown[body][0] = true;
                    fight.bone_shown_px[body] = fight.bone_shown_px[body].max(bare.out);
                }
                None => {}
            }
        }
        for (wound, shows) in wounded.iter_mut().zip(showing) {
            *wound &= shows;
        }
        for (body, [whole, wound, at_sides]) in shown.into_iter().enumerate() {
            fight.bone_shown[body] += u32::from(whole);
            fight.bone_in_wounds[body] += u32::from(wound && !whole);
            fight.bone_shown_at_sides[body] += u32::from(at_sides && !whole && !wound);
        }
        // Folded under a load, and by its own muscles.
        let mut folded = [[false; 2]; 2];
        let down = [0, 1].map(|body| world.fighter_fallen(body));
        for bent in crate::inspect::bent_joints(&world) {
            let body = world.bones[world.bone_joints[bent.joint].a].body as usize;
            if body > 1 {
                continue;
            }
            let degrees = bent.past.abs().to_degrees();
            if down[body] && !bent.driven && degrees > fight.joint_folded_deg[body] {
                fight.joint_folded_deg[body] = degrees;
                fight.joint_folded_most[body] = Some(bent.joint);
            }
            folded[body][usize::from(bent.driven)] |= degrees >= JOINT_FOLDS_DEG;
        }
        for (body, [borne, driven]) in folded.into_iter().enumerate() {
            if down[body] {
                fight.joints_folded[body] += u32::from(borne);
            } else {
                fight.joints_folded_standing[body] += u32::from(borne);
            }
            fight.joints_overdriven[body] += u32::from(driven);
        }
        for body in 0..2 {
            let off = world.head_off_pose(body).unwrap_or(0.0);
            fight.head_off[body] = fight.head_off[body].max(off);
            if fight.knocked_out[body].is_none() && world.knocked_out(body) {
                fight.knocked_out[body] = Some(step + 1);
            }
            let lies_at =
                fight.knocked_out[body].map(|out| out + (LIES_AFTER_SECONDS / dt).round() as usize);
            if lies_at == Some(step + 1) {
                let skull = world.bodies[body]
                    .fighter
                    .as_ref()
                    .map(|rig| world.bones[rig.skull]);
                fight.head_up_knocked_out[body] =
                    skull.map(|skull| (world.floor_y() - lerp(skull.a, skull.b, 0.5).y) * metres);
            }
            match (down_since[body], world.fighter_fallen(body)) {
                (None, true) => {
                    down_since[body] = Some(step);
                    rising_since[body] = None;
                    began_again[body] = 0;
                    down_knocked_out[body] = world.knocked_out(body);
                    fight.downs[body] += 1;
                    if !world.knocked_out(body) {
                        fight.fell[body] = true;
                    }
                }
                (Some(since), false) => {
                    down_since[body] = None;
                    fight.got_up[body] += 1;
                    fight.longest_down[body] =
                        fight.longest_down[body].max((step - since) as f64 * dt);
                    fight.get_ups[body].push(GetUp {
                        knocked_out: down_knocked_out[body],
                        down: (step - since) as f64 * dt,
                        rising: (step - rising_since[body].unwrap_or(step)) as f64 * dt,
                        began_again: began_again[body],
                    });
                }
                (Some(_), true) => {
                    if rising_since[body].is_none() && world.rising(body) {
                        rising_since[body] = Some(step);
                    }
                    began_again[body] = began_again[body].max(world.began_again(body));
                }
                _ => {}
            }
        }
        if let (Some(clock), Some(checked)) = (clock, checked) {
            checks_ms += clock() - checked;
        }
    }
    for body in 0..2 {
        if let Some(since) = down_since[body] {
            fight.longest_down[body] = fight.longest_down[body].max((steps - since) as f64 * dt);
        }
    }
    for (index, joint) in world.bone_joints.iter().enumerate() {
        let Some(bone) = world.bones.get(joint.a) else {
            continue;
        };
        let body = bone.body as usize;
        if body > 1 || joint.fracture_link {
            continue;
        }
        if joint.broken {
            fight.torn_joints[body].push(index);
        } else if joint.subluxated {
            fight.slipped_joints[body].push(index);
        }
    }
    for body in 0..2 {
        if let Some(state) = world.body_state(body) {
            fight.bones_broken[body] = state.fractures.iter().sum();
            fight.skin_torn[body] = state.skin_tears;
        }
    }
    fight.muscle_torn = world.stats.broken_muscle;
    fight.feet = feet.fighters;
    (fight, world.phase_times().clone(), checks_ms)
}

/// Plays random fight `seed` for `seconds` twice at once on one thread, on
/// fighters built on `a` and on fighters built on `b`, a step of each in
/// turn, every phase of both timed with `clock` ([`World::time_phases`]):
/// two ways of solving the same fight compared at the same moments on the
/// same processor, which separate runs on a busy machine cannot do. Which
/// world steps first alternates, so neither always finds the caches as the
/// other left them. Returns each one's phase times and the first step after
/// which the two worlds' points or bones differ at all, if they part: a
/// setting that only makes the solver faster must keep them the same to the
/// last bit (`strike_scenarios --side-fights N --race NAME=VALUE`).
pub fn race_side_fight(
    seed: u64,
    seconds: f64,
    a: Materials,
    b: Materials,
    clock: PhaseClock,
) -> (PhaseTimes, PhaseTimes, Option<usize>) {
    let mut worlds = [create_side_fighters(a), create_side_fighters(b)];
    let mut parted = (!same_motion(&worlds[0], &worlds[1])).then_some(0);
    for world in &mut worlds {
        world.time_phases(Some(clock));
    }
    let dt = worlds[0].materials.fixed_dt;
    let mut moves = RandomMoves::new(seed);
    for step in 0..(seconds / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            if let Some(made) = made {
                input.moves[body] = Some((body, made));
            }
        }
        let first = step % 2;
        for side in [first, 1 - first] {
            worlds[side].step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        }
        if parted.is_none() && !same_motion(&worlds[0], &worlds[1]) {
            parted = Some(step + 1);
        }
    }
    let [a, b] = worlds;
    (a.phase_times().clone(), b.phase_times().clone(), parted)
}

/// Whether two worlds' points and bones stand and move exactly alike, to the
/// last bit.
fn same_motion(a: &World, b: &World) -> bool {
    let bits = |at: Vec2| (at.x.to_bits(), at.y.to_bits());
    a.points.len() == b.points.len()
        && a.bones.len() == b.bones.len()
        && a.points.iter().zip(&b.points).all(|(p, q)| {
            bits(p.position) == bits(q.position) && bits(p.previous) == bits(q.previous)
        })
        && a.bones.iter().zip(&b.bones).all(|(p, q)| {
            [p.a, p.b, p.previous_a, p.previous_b]
                .into_iter()
                .zip([q.a, q.b, q.previous_a, q.previous_b])
                .all(|(x, y)| bits(x) == bits(y))
        })
}

#[cfg(test)]
mod bare_tests {
    use super::*;
    use crate::inspect::{bare_bones, bone_name, BareBone};
    use crate::simulation::on_all_cores::{in_order, say};

    /// One stretch of frames a bone showed through its flesh.
    struct Episode {
        from: usize,
        to: usize,
        out: f64,
        bare: f64,
        /// Where the bone lay farthest out.
        at: Vec2,
        /// It showed in a wound at some step (`bone_in_a_wound`).
        wound: bool,
        /// Shown on a step's own frame, not only between two.
        on_step: bool,
        doing: String,
    }

    fn doing_text(world: &World, body: usize) -> String {
        let Some(doing) = world.fighter_doing(body) else {
            return String::new();
        };
        let mut text = Vec::new();
        if let Some(punch) = doing.punch {
            text.push(format!(
                "{:?}{} age {:.3}s reach {:.2}{}",
                punch.kind,
                if punch.to_body { " to body" } else { "" },
                punch.age,
                punch.reach,
                if punch.landed { " landed" } else { "" }
            ));
        }
        if doing.step.is_some() {
            text.push("stepping".into());
        }
        if doing.lean > 0.1 {
            text.push(format!("lean {:.1}", doing.lean));
        }
        if doing.duck > 0.1 {
            text.push(format!("duck {:.1}", doing.duck));
        }
        if doing.block > 0.1 {
            text.push(format!("block {:.1}", doing.block));
        }
        if doing.fallen {
            text.push("down".into());
        }
        if doing.getting_up {
            text.push("getting up".into());
        }
        text.join(", ")
    }

    /// What a traced step follows with a bone: the flesh tied to it, or the
    /// skin over it (`RP_BARE_SKIN=1`).
    enum Followed {
        Flesh(Vec<usize>),
        Skin(Vec<[usize; 2]>),
    }

    /// What each phase did over the last step to `bone` and, on average, to
    /// the flesh tied to it (`inspect::followed_phases`), or to the skin over
    /// it (`inspect::followed_skin`): `RP_BARE_MIN=0.05` prints phases that
    /// moved either that far, in pixels, rather than half a pixel (a fifth,
    /// for the skin), and `RP_BARE_RUNS=1` each run of a phase on its own
    /// line. What it prints goes into `told`.
    fn print_traced(told: &mut String, world: &World, step: usize, bone: usize, traced: &Followed) {
        let least: Option<f64> = std::env::var("RP_BARE_MIN")
            .ok()
            .and_then(|value| value.parse().ok());
        let each_run = std::env::var("RP_BARE_RUNS").is_ok();
        let lines = match traced {
            Followed::Flesh(flesh) => {
                crate::inspect::followed_phases(world, bone, flesh, least.unwrap_or(0.5), each_run)
            }
            Followed::Skin(skin) => crate::inspect::followed_skin(
                world,
                bone,
                skin,
                None,
                least.unwrap_or(0.2),
                each_run,
            ),
        };
        let Some((first, phases)) = lines.split_first() else {
            return;
        };
        say!(
            told,
            "  step {step}: {first}, {}",
            doing_text(world, world.bones[bone].body as usize)
        );
        for line in phases {
            say!(told, "    {line}");
        }
    }

    /// Prints where bone shows through the flesh in random side-view fights,
    /// on each step's frame and halfway between steps as the game draws it
    /// (`cargo test --release --lib print_bare_bones -- --ignored
    /// --nocapture`; `RP_FIGHTS`, `RP_SEED`, `RP_SECONDS`, `RP_BARE_OUT` the
    /// least distance out of the flesh to print, in pixels).
    #[test]
    #[ignore]
    fn print_bare_bones() {
        let fights: u64 = std::env::var("RP_FIGHTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(6);
        let only: Option<u64> = std::env::var("RP_SEED")
            .ok()
            .and_then(|value| value.parse().ok());
        let seconds: f64 = std::env::var("RP_SECONDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(60.0);
        let least: f64 = std::env::var("RP_BARE_OUT")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1.5);
        let trace_bone: Option<usize> = std::env::var("RP_BARE_BONE")
            .ok()
            .and_then(|value| value.parse().ok());
        let trace_steps = std::env::var("RP_BARE_TRACE")
            .ok()
            .and_then(|value| {
                let (from, to) = value.split_once('-')?;
                Some(from.parse::<usize>().ok()?..=to.parse::<usize>().ok()?)
            })
            .unwrap_or(1..=0);
        // `RP_FIRST=N` starts at fight N, to split the fights between runs.
        let first: u64 = std::env::var("RP_FIRST")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1);
        let rest = create_side_fighters(Materials::default());
        for found in bare_bones(&rest) {
            println!(
                "at rest: {} bare {:.1} px, out {:.1} px",
                bone_name(&rest, found.bone),
                found.bare,
                found.out
            );
        }
        // The fights play on all cores (`on_all_cores`), and print in order.
        let seeds: Vec<u64> = (first..=fights)
            .filter(|&seed| !only.is_some_and(|only| only != seed))
            .collect();
        in_order(
            seeds.len(),
            |index| bare_bones_told(seeds[index], seconds, least, trace_bone, &trace_steps),
            |_, told| print!("{told}"),
        );
    }

    /// What `print_bare_bones` prints of fight `seed`: bone showing `least`
    /// pixels or more out, and bone `trace_bone` followed through the steps
    /// `trace_steps`.
    fn bare_bones_told(
        seed: u64,
        seconds: f64,
        least: f64,
        trace_bone: Option<usize>,
        trace_steps: &std::ops::RangeInclusive<usize>,
    ) -> String {
        let mut told = String::new();
        // `RP_SET=name=value,...` changes settings as `--set` does, from
        // the start or, with `RP_SET_AT=STEP`, from that step on.
        let settings: Vec<(String, String)> = std::env::var("RP_SET")
            .ok()
            .map(|items| crate::parse_settings(&[items]).expect("RP_SET takes name=value"))
            .unwrap_or_default();
        let set_at: usize = std::env::var("RP_SET_AT")
            .ok()
            .and_then(|step| step.parse().ok())
            .unwrap_or(0);
        let mut materials = Materials::default();
        if set_at == 0 {
            crate::apply_settings(&mut materials, &settings).expect("RP_SET's settings");
        }
        let mut world = create_side_fighters(materials);
        let dt = world.materials.fixed_dt;
        let mut moves = RandomMoves::new(seed);
        // `RP_MOVES=0:step=in,40:duck=on,60:jab` plays those moves on
        // those steps instead of random ones, each written as a gesture
        // writes it (`scenarios::fighter_move`).
        let script: Option<Vec<(usize, usize, Move)>> =
            std::env::var("RP_MOVES").ok().map(|script| {
                script
                    .split(',')
                    .filter_map(|part| {
                        let (step, word) = part.split_once(':')?;
                        match crate::scenarios::fighter_move(word)? {
                            crate::scenarios::GestureStep::Act(body, made) => {
                                Some((step.parse().ok()?, body, made))
                            }
                            _ => None,
                        }
                    })
                    .collect()
            });
        let mut earlier = MotionSnapshot::default();
        let mut actual = MotionSnapshot::default();
        let mut open: std::collections::BTreeMap<usize, Episode> = Default::default();
        let mut episodes: Vec<(usize, Episode)> = Vec::new();
        let mut breaks: Vec<(usize, usize, String)> = Vec::new();
        let mut fractured = world.stats.fractured_bones;
        let steps = (seconds / dt) as usize;
        for step in 1..=steps {
            if set_at > 0 && step == set_at {
                for (name, value) in &settings {
                    world.set_setting(name, value).expect("RP_SET's settings");
                }
            }
            let mut input = InputState::default();
            if let Some(script) = &script {
                for (slot, (_, body, made)) in
                    script.iter().filter(|made| made.0 == step).enumerate()
                {
                    input.moves[slot] = Some((*body, *made));
                }
            } else {
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        input.moves[body] = Some((body, made));
                    }
                }
            }
            world.capture_motion(&mut earlier);
            // `RP_BARE_TRACE=FROM-TO` with `RP_BARE_BONE=N` follows bone N
            // and the flesh tied to it through those steps, phase by
            // phase.
            let traced = trace_bone.filter(|_| trace_steps.contains(&step));
            // `RP_BARE_SKIN=1`: the skin over it instead, where it lies
            // nearest out.
            let followed = traced.map(|bone| {
                if std::env::var("RP_BARE_SKIN").is_ok() {
                    Followed::Skin(crate::inspect::follow_skin(&mut world, bone))
                } else {
                    Followed::Flesh(crate::inspect::follow_bone(&mut world, bone))
                }
            });
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            if let (Some(bone), Some(followed)) = (traced, &followed) {
                print_traced(&mut told, &world, step, bone, followed);
                world.trace(&[]);
            }
            if world.stats.fractured_bones > fractured {
                fractured = world.stats.fractured_bones;
                for (index, bone) in world.bones.iter().enumerate() {
                    if (bone.fractured || bone.splinter)
                        && !breaks.iter().any(|(_, known, _)| *known == index)
                    {
                        breaks.push((step, index, bone_name(&world, index)));
                    }
                }
            }
            let on_step = bare_bones(&world);
            world.blend_motion(&earlier, 0.5, &mut actual);
            let between = bare_bones(&world);
            world.restore_motion(&actual);
            let mut seen: Vec<(BareBone, bool)> = Vec::new();
            for found in on_step.iter().filter(|found| found.out >= least) {
                seen.push((*found, true));
            }
            for found in between.iter().filter(|found| found.out >= least) {
                if let Some(known) = seen.iter_mut().find(|(known, _)| known.bone == found.bone) {
                    known.0.out = known.0.out.max(found.out);
                } else {
                    seen.push((*found, false));
                }
            }
            for (found, shown_on_step) in &seen {
                let body = world.bones[found.bone].body as usize;
                let episode = open.entry(found.bone).or_insert_with(|| Episode {
                    from: step,
                    to: step,
                    out: 0.0,
                    bare: 0.0,
                    at: found.farthest,
                    wound: false,
                    on_step: false,
                    doing: doing_text(&world, body),
                });
                episode.to = step;
                episode.wound |= bone_in_a_wound(&world, &world.bones[found.bone], found.farthest);
                if found.out > episode.out {
                    episode.at = found.farthest;
                }
                episode.out = episode.out.max(found.out);
                episode.bare = episode.bare.max(found.bare);
                episode.on_step |= *shown_on_step;
            }
            let closed: Vec<usize> = open
                .keys()
                .copied()
                .filter(|bone| !seen.iter().any(|(found, _)| found.bone == *bone))
                .collect();
            for bone in closed {
                let episode = open.remove(&bone).expect("open");
                episodes.push((bone, episode));
            }
        }
        for (bone, episode) in open {
            episodes.push((bone, episode));
        }
        episodes.sort_by_key(|(_, episode)| episode.from);
        say!(told,
            "seed {seed}: {} episodes of bone showing {least} px or more out, bones broken {}, world digest {:016x} after {steps} steps",
            episodes.len(),
            world.stats.fractured_bones,
            crate::inspect::digest(&world)
        );
        for (step, bone, name) in &breaks {
            say!(told, "  step {step}: broke, piece {bone} {name}");
        }
        for (bone, episode) in &episodes {
            let segment = &world.bones[*bone];
            say!(told,
                "  steps {}-{} ({} frames){}{}: fighter {} {} [{}{}], out {:.1} px at ({:.0}, {:.0}), bare {:.1} px; {}",
                episode.from,
                episode.to,
                episode.to - episode.from + 1,
                if episode.on_step { "" } else { " between steps only" },
                if episode.wound { " in a wound" } else { "" },
                segment.body,
                bone_name(&world, *bone),
                bone,
                if segment.fractured || segment.splinter {
                    ", broken"
                } else {
                    ""
                },
                episode.out,
                episode.at.x,
                episode.at.y,
                episode.bare,
                episode.doing
            );
        }
        told
    }
}
