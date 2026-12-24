//! The AI's check-up: a read-out that says what is wrong with a trained one
//! AI, what kind of problem each thing is, and what to work on, by trying
//! the proper version of each thing itself rather than leaving numbers to
//! be read (`cargo test --release --lib print_ai_diagnosis -- --ignored
//! --nocapture` with `RP_AIS=RUN\ais`; `tools/motion/diagnose.ps1` runs it
//! and keeps the report in the run's folder). The user's wish, 2026-12-06:
//! something that tells by itself what is wrong and what to do, where each
//! cause had been found by hand.
//!
//! For each punch it throws the AI's own punch and a proper one, the check
//! moving the punching arm itself (straight out to where the recording's
//! fist reaches furthest, as fast as the muscles take it, the AI moving all
//! else), from three distances, in the practice training uses, so that it
//! has what training pays each action. Three questions decide what kind of
//! problem a shortfall is:
//!
//! 1. Can the body do it? If not even the proper punch does, it is the
//!    body (or the distance, if the proper punch does it from farther).
//! 2. Does training pay more for it? If the proper punch does better and
//!    is paid no more than the AI's own, it is the scoring, and the pay's
//!    parts say which part is wrong.
//! 3. If both, the AI has not learned it: the run's saved minutes say
//!    whether it never had it or had it and lost it.
//!
//! It also plays random fights for where punches land from, how close the
//! fighters stand and why (the presses, the steps' lengths, a fighter
//! creeping in while it stands), what the falls come after, and how much
//! each joint group shakes against the recorded person; takes a step in and
//! a step out for whether each foot steps as a person's does (off the floor
//! once, its way about what it moved, lifted a few centimetres) or jitters,
//! slides or flings; and plays the same
//! fights with the run's first saved minute for whether falls and hits got
//! better or worse (the run's training log if it saved none: practice also
//! counts what bold punches and the other fighter's learning do).

use super::*;
use crate::profile::Hinge;

/// Distances the punches are tried from, in body heights between the hips:
/// near, about where fighters stand, and farther.
const SPACINGS: [f64; 3] = [0.52, 0.58, 0.64];
/// Steps of the world for the fighters to settle, as practice settles them,
/// and then before the key.
const SETTLE: usize = 60;
const BEFORE_KEY: usize = 20;
/// Steps watched from the key on (0.8 s).
const WATCHED: usize = 48;
/// How long after the key the check moves the punching arm, at most.
const FORCED_FOR: f64 = 0.4;
/// What a punch should do (the Fighter AI plan's targets): a cross landing
/// at 6.5 m/s or more (a jab at 5), within 0.35 s of its key.
const HARD_CROSS: f64 = 6.5;
const HARD_JAB: f64 = 5.0;
const SOON_MS: f64 = 350.0;
/// The most each joint group may shake against the recorded person (the
/// Fighter AI plan's target).
const SHAKE_MOST: f64 = 2.0;

/// The joint groups the shake is read by, as `print_punch_reach_and_shake`
/// reads it.
const SHAKE_GROUPS: [&str; 4] = ["arms", "trunk", "neck and head", "legs"];

/// How far a foot must be above the lowest it stood through a step to
/// count as off the floor, in centimetres (`step_feet`).
const OFF_THE_FLOOR_CM: f64 = 1.0;

/// What a step should do with each foot (`step_findings`): leave the
/// floor at most twice, go no more than twice as far as it moved plus 5 cm,
/// and lift no higher than 30 cm, a person's stepping foot clearing the
/// floor by a few centimetres.
const STEP_LIFTS_MOST: u32 = 2;
const STEP_WAY_MOST: f64 = 2.0;
const STEP_WAY_SPARE_CM: f64 = 5.0;
const STEP_LIFT_MOST_CM: f64 = 30.0;

/// Random fights played, 20 s each.
const FIGHTS: u64 = 16;

/// One punch thrown from its key on.
#[derive(Clone, Debug, Default)]
struct Thrown {
    /// When it landed on the head, in ms after the key, and how fast.
    landed: Option<(f64, f64)>,
    /// When its fist set off, 5 cm forward of its guard (`Punch::set_off`),
    /// in ms.
    set_off: Option<f64>,
    /// How straight the punching arm got at most (`reach_of`).
    straightest: f64,
    fell: bool,
    /// Where the fist came nearest the other's jaw, forward and up of it,
    /// in centimetres (the jaw point lies inside the head, so a landing
    /// fist stops some way short of it).
    nearest: Option<(f64, f64)>,
    /// How high the fist and the jaw stood then, in centimetres over the
    /// floor: whether a punch passed under the jaw because it went low or
    /// because the other stood high (set beside the MuJoCo copy's,
    /// `tools/motion/mujoco/throw_check.py`).
    heights: Option<(f64, f64)>,
    /// What training paid each action from the key on: when it ended, in ms
    /// after the key, and the reward.
    pay: Vec<(f64, f64)>,
}

impl Thrown {
    fn speed(&self) -> f64 {
        self.landed.map_or(0.0, |(_, speed)| speed)
    }

    fn total(&self) -> f64 {
        self.pay.iter().map(|(_, reward)| reward).sum()
    }

    /// The mean pay an action before it landed (all of them if it did
    /// not), and after: the mean and how many actions.
    fn pay_parts(&self) -> (f64, f64, usize) {
        let landed_ms = self.landed.map_or(f64::INFINITY, |(ms, _)| ms);
        let mean = |part: Vec<f64>| -> f64 {
            if part.is_empty() {
                0.0
            } else {
                part.iter().sum::<f64>() / part.len() as f64
            }
        };
        let before: Vec<f64> = self
            .pay
            .iter()
            .filter(|(ms, _)| *ms <= landed_ms)
            .map(|(_, reward)| *reward)
            .collect();
        let after: Vec<f64> = self
            .pay
            .iter()
            .filter(|(ms, _)| *ms > landed_ms)
            .map(|(_, reward)| *reward)
            .collect();
        let count = after.len();
        (mean(before), mean(after), count)
    }
}

/// `world`'s fighters moved by `policy`.
fn put_ai(world: &mut World, policy: &'static Policy) {
    for state in &mut world.bodies {
        if let Some(ai) = state.ai.as_mut() {
            ai.policy = policy;
        }
    }
}

/// Where the shoulder, elbow and wrist of the arm on `side` stand in what
/// the one AI aims (`Hinge::ALL`).
fn arm_places(side: Side) -> [usize; 3] {
    [
        Hinge::Shoulder(side),
        Hinge::Elbow(side),
        Hinge::Wrist(side),
    ]
    .map(|hinge| {
        Hinge::ALL
            .iter()
            .position(|&joint| joint == hinge)
            .expect("a joint of the arm")
    })
}

/// The proper punch's arm, as the one AI's action for its shoulder, elbow
/// and wrist: the turns of the recording's punch where its fist reaches
/// furthest, laid on the fighter's stance (`Clip::readings`), each placed
/// in its joint's range as `one_ai::free_turns` reads an action.
fn proper_arm(world: &World, clip: Clip) -> [f32; 3] {
    let side = punching_side(clip);
    let readings = clip.readings(profile::Stance::of(world.materials.boxer_stance));
    let furthest = readings
        .iter()
        .max_by(|a, b| {
            let reach = |r: &Reading| r.fists[side.index()].0 - r.hips.0;
            reach(a).total_cmp(&reach(b))
        })
        .expect("a recording");
    let ranges = one_ai::turn_ranges(world, 0);
    arm_places(side).map(|place| {
        let (low, high) = ranges[place];
        (2.0 * (furthest.turns[place] - low) / (high - low).max(1e-9) - 1.0).clamp(-1.0, 1.0) as f32
    })
}

/// Whether `policy` sees its own last action after what the one AI sees
/// (`training::Practice::last_action`).
pub(super) fn sees_last_action(world: &World, policy: &Policy) -> bool {
    let ai = world.bodies[0].ai.as_ref().expect("an AI fighter");
    // What it sees of its body and the fight, before any last action.
    let (_, fight) = world.ai_senses(0, ai);
    policy.inputs() > fight
}

/// The left fighter's `clip` thrown at a fighter standing still, `spacing`
/// body heights apart, in the practice training uses (`World::practise_ais`),
/// both fighters moved by `policy`; with `proper`, the check moves the
/// punching arm itself (`proper_arm`) from the AI's first action after the
/// key, as the game's punch starts, until the punch lands or `FORCED_FOR`.
fn throw(policy: &'static Policy, spacing: f64, clip: Clip, proper: bool) -> Thrown {
    let made = if clip == Clip::Jab {
        Move::Jab
    } else {
        Move::Cross
    };
    let mut world = fighters_at(spacing);
    put_ai(&mut world, policy);
    for _ in 0..SETTLE {
        step_world(&mut world, &[]);
    }
    let last_action = sees_last_action(&world, policy);
    world.hand_the_ais_to_training(last_action);
    // Paid as the run's training paid (`ai_pay`): paid the old way, a run
    // paid only for its punches' landings was told a missed punch was paid
    // almost as much as one that landed (run landpay5).
    world.price_the_ais(&ai_pay());
    world.practise_ais();
    let side = punching_side(clip);
    let arm = arm_places(side);
    let proper_aims = proper_arm(&world, clip);
    let dt = world.materials.fixed_dt;
    let mut thrown = Thrown::default();
    for step in 0..BEFORE_KEY + WATCHED {
        let after_key = (step as f64 - BEFORE_KEY as f64) * dt;
        for body in 0..2 {
            let Some(seen) = world.ai_due(body).map(<[f32]>::to_vec) else {
                continue;
            };
            let mut action = policy.act(&seen[..policy.inputs().min(seen.len())]);
            // From the AI's first action that knows the punch, as the game's
            // punch starts (`World::choose_move`): forced from the action
            // before, the arm went at full speed a step before the punch
            // was a punch, and from 0.52 body heights it sank into the head
            // uncounted (run bold).
            let punch_known = world.bodies[0]
                .ai
                .as_ref()
                .is_some_and(|ai| ai.punching.is_some());
            let forcing = proper
                && body == 0
                && step >= BEFORE_KEY
                && punch_known
                && after_key < FORCED_FOR
                && thrown.landed.is_none();
            if forcing {
                for (&place, &aim) in arm.iter().zip(&proper_aims) {
                    if let Some(slot) = action.get_mut(place) {
                        *slot = aim;
                    }
                }
            }
            world.act_for_ai(body, &action);
        }
        let moves = if step == BEFORE_KEY {
            vec![(0, made)]
        } else {
            Vec::new()
        };
        step_world(&mut world, &moves);
        world.practise_ais();
        let ms = (after_key + dt) * 1000.0;
        if let Some(judged) = world.take_judged(0) {
            if step >= BEFORE_KEY {
                thrown.pay.push((ms, judged.reward));
            }
        }
        let _ = world.take_judged(1);
        if step < BEFORE_KEY {
            continue;
        }
        if thrown.landed.is_none() {
            if let Some(punch) = world
                .landed_punches()
                .iter()
                .find(|punch| punch.by == 0 && punch.struck == Struck::Head)
            {
                thrown.landed = Some((ms, punch.speed));
            }
        }
        let marked = world.bodies[0]
            .ai
            .as_ref()
            .and_then(|ai| ai.punching)
            .is_some_and(|punch| punch.set_off);
        if marked && thrown.set_off.is_none() {
            thrown.set_off = Some(ms);
        }
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let frame = world.fighter_frame(0).expect("a frame");
        let s = side.index();
        thrown.straightest = thrown.straightest.max(reach_of(
            frame.own(world.bones[rig.upper_arms[s]].a),
            frame.own(world.bones[rig.upper_arms[s]].b),
            frame.own(world.bones[rig.forearms[s]].b),
            frame.own(world.bones[rig.hands[s]].b),
        ));
        thrown.fell |= world.fighter_fallen(0);
        if let Some(jaw) = world.jaw_ahead(0) {
            let fist = frame.own(world.bones[rig.hands[s]].b);
            let off = (
                (fist.0 - jaw.0) * METRES * 100.0,
                (fist.1 - jaw.1) * METRES * 100.0,
            );
            let nearer = thrown
                .nearest
                .is_none_or(|was| libm::hypot(off.0, off.1) < libm::hypot(was.0, was.1));
            if nearer {
                thrown.nearest = Some(off);
                thrown.heights = Some((fist.1 * METRES * 100.0, jaw.1 * METRES * 100.0));
            }
        }
    }
    thrown
}

/// One punch's tries: the AI's own and the proper one at each distance.
struct PunchTries {
    clip: Clip,
    own: Vec<Thrown>,
    proper: Vec<Thrown>,
}

impl PunchTries {
    fn of(policy: &'static Policy, clip: Clip) -> PunchTries {
        let tries: Vec<(Thrown, Thrown)> =
            crate::simulation::on_all_cores::all_in_order(SPACINGS.len(), |index| {
                (
                    throw(policy, SPACINGS[index], clip, false),
                    throw(policy, SPACINGS[index], clip, true),
                )
            });
        let (own, proper) = tries.into_iter().unzip();
        PunchTries { clip, own, proper }
    }

    fn name(&self) -> &'static str {
        if self.clip == Clip::Jab {
            "jab"
        } else {
            "cross"
        }
    }

    fn hard(&self) -> f64 {
        if self.clip == Clip::Jab {
            HARD_JAB
        } else {
            HARD_CROSS
        }
    }
}

/// A landing on a head in the random fights: how far apart the hips stood,
/// in body heights, and how fast the fist went, in metres a second.
type Landing = (f64, f64);

/// What the random fights showed: each landing on a head, how far apart the
/// hips stood (body heights) and how fast; the share of the steps both
/// stood nearer than two fighters stand; each fall's move, whether a blow
/// had landed on the fighter in the half second before, and whether they
/// stood that near; the step presses in and out; and the fighter-minutes.
#[derive(Default)]
struct Fights {
    landings: Vec<(f64, f64)>,
    crowded: f64,
    falls: Vec<(Clip, bool, bool)>,
    presses: [u32; 2],
    minutes: f64,
    /// For each joint group (`SHAKE_GROUPS`), the sum of the squared second
    /// differences of its joints' turns from one action's start to the
    /// next, and how many.
    shake: [(f64, u32); 4],
}

/// The group (`SHAKE_GROUPS`) of pose joint `place`.
fn shake_group(place: usize) -> usize {
    match Hinge::ALL[place] {
        Hinge::Shoulder(_) | Hinge::Elbow(_) | Hinge::Wrist(_) => 0,
        Hinge::Back | Hinge::Mid => 1,
        Hinge::Neck | Hinge::Head => 2,
        Hinge::Hip(_) | Hinge::Knee(_) | Hinge::Ankle(_) => 3,
    }
}

/// The recorded person's shake in each group (`SHAKE_GROUPS`): the root
/// mean square of a joint's turn's second difference from one thirtieth of
/// a second to the next, in radians, over every move's recording.
fn recorded_shake() -> [f64; 4] {
    let mut sums = [(0.0f64, 0u32); 4];
    for clip in one_ai::MOVES {
        let readings = clip.readings(profile::Stance::Square);
        for window in readings.windows(3) {
            for place in 0..POSE_JOINTS {
                let second =
                    window[2].turns[place] - 2.0 * window[1].turns[place] + window[0].turns[place];
                let entry = &mut sums[shake_group(place)];
                entry.0 += second * second;
                entry.1 += 1;
            }
        }
    }
    sums.map(|(sum, count)| (sum / f64::from(count.max(1))).sqrt())
}

impl Fights {
    /// How much each joint group shook, against the recorded person's.
    fn shake_times(&self) -> [f64; 4] {
        let recorded = recorded_shake();
        std::array::from_fn(|group| {
            let (sum, count) = self.shake[group];
            (sum / f64::from(count.max(1))).sqrt() / recorded[group].max(1e-12)
        })
    }
}

fn play_fights(policy: &'static Policy) -> Fights {
    let each: Vec<Fights> =
        crate::simulation::on_all_cores::all_in_order(FIGHTS as usize, |index| {
            let mut world = fighters();
            put_ai(&mut world, policy);
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(index as u64 + 1);
            let mut fights = Fights::default();
            let (mut stood, mut near) = (0u32, 0u32);
            let mut was_down = [false; 2];
            let mut hit_at = [f64::NEG_INFINITY; 2];
            let mut clock = 0.0;
            // Each fighter's joints' turns at its last actions' starts.
            let mut turns: [Vec<_>; 2] = [Vec::new(), Vec::new()];
            for _ in 0..(20.0 / dt) as usize {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    if let Some(made) = made {
                        match made {
                            Move::StepIn => fights.presses[0] += 1,
                            Move::StepOut => fights.presses[1] += 1,
                            _ => {}
                        }
                        input.moves[body] = Some((body, made));
                    }
                }
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                clock += dt;
                let crowded = world.hips_room(0) < 0.0;
                for punch in world.landed_punches() {
                    if let Some(at) = hit_at.get_mut(punch.on) {
                        *at = clock;
                    }
                    if punch.struck == Struck::Head {
                        let apart =
                            world.hips_room(punch.by) + crate::simulation::mover::NEAREST_STAND;
                        fights.landings.push((apart, punch.speed));
                    }
                }
                if !world.fighter_fallen(0) && !world.fighter_fallen(1) {
                    stood += 1;
                    near += u32::from(crowded);
                }
                for body in 0..2 {
                    let down = world.fighter_fallen(body);
                    if down && !was_down[body] {
                        let clip = world.bodies[body]
                            .ai
                            .as_ref()
                            .map_or(Clip::Stand, |ai| ai.clip);
                        fights
                            .falls
                            .push((clip, clock - hit_at[body] <= 0.5, crowded));
                    }
                    was_down[body] = down;
                    // The shake, from the turns at each action's start, as
                    // `print_punch_reach_and_shake` reads it.
                    let Some(ai) = world.bodies[body].ai.as_ref() else {
                        continue;
                    };
                    let starting = ai.action == Some(1);
                    if down {
                        turns[body].clear();
                    } else if starting && ai.settling == 0 {
                        turns[body].push(read_fighter(&world, body).turns);
                        let n = turns[body].len();
                        if n >= 3 {
                            let (a, b, c) =
                                (turns[body][n - 3], turns[body][n - 2], turns[body][n - 1]);
                            for place in 0..POSE_JOINTS {
                                let second = c[place] - 2.0 * b[place] + a[place];
                                let entry = &mut fights.shake[shake_group(place)];
                                entry.0 += second * second;
                                entry.1 += 1;
                            }
                        }
                    }
                }
            }
            fights.crowded = f64::from(near) / f64::from(stood.max(1));
            fights.minutes = 2.0 * 20.0 / 60.0;
            fights
        });
    let mut all = Fights::default();
    let count = each.len() as f64;
    for one in each {
        all.landings.extend(one.landings);
        all.falls.extend(one.falls);
        all.presses[0] += one.presses[0];
        all.presses[1] += one.presses[1];
        all.crowded += one.crowded / count;
        all.minutes += one.minutes;
        for (sum, mine) in all.shake.iter_mut().zip(one.shake) {
            sum.0 += mine.0;
            sum.1 += mine.1;
        }
    }
    all
}

/// Whether the fighters shake: each joint group's shake in the random
/// fights against the recorded person's (`Fights::shake_times`), more than
/// `SHAKE_MOST` in any.
fn shake_findings(fights: &Fights) -> Vec<Finding> {
    let times = fights.shake_times();
    let worst = times.iter().copied().fold(0.0, f64::max);
    if worst <= SHAKE_MOST {
        return Vec::new();
    }
    vec![Finding {
        weight: 0.3 + 0.7 * ((worst - SHAKE_MOST) / 8.0).clamp(0.0, 1.0),
        what: format!(
            "the fighters shake (wanted: each joint group at most {SHAKE_MOST:.0} times the recorded person's)"
        ),
        shown: vec![format!(
            "in {FIGHTS} random fights, each joint's turn changed its speed from one action's start to the next, against the recorded person's: {}",
            SHAKE_GROUPS
                .iter()
                .zip(times)
                .map(|(name, time)| format!("{name} {time:.1} times"))
                .collect::<Vec<_>>()
                .join(", ")
        )],
        kind: "the AI's moves: its joints wobble from one moment to the next far more than a person's".to_string(),
        next: "price the shaking in training (`train.py --shake-cost`), or raise the price if this run had one".to_string(),
    }]
}

/// How the fighters keep their distance with no punches: how far one step
/// in and one step out move the left fighter's hips, in centimetres, and
/// how fast the gap between the two closes while both stand with no key,
/// in centimetres a second (positive: they creep together).
fn distance_keeping(policy: &'static Policy) -> (f64, f64, f64) {
    let gap = |world: &World| world.hips_room(0) * METRES * 100.0;
    let hips = |world: &World| read_fighter(world, 0).hips.0 * METRES * 100.0;
    let step = |made: Option<Move>| -> f64 {
        let mut world = fighters();
        put_ai(&mut world, policy);
        for _ in 0..90 {
            step_world(&mut world, &[]);
        }
        let from = hips(&world);
        for n in 0..60 {
            let moves = match (n, made) {
                (0, Some(made)) => vec![(0, made)],
                _ => Vec::new(),
            };
            step_world(&mut world, &moves);
        }
        hips(&world) - from
    };
    let forward = step(Some(Move::StepIn));
    let back = -step(Some(Move::StepOut));
    let mut world = fighters();
    put_ai(&mut world, policy);
    for _ in 0..60 {
        step_world(&mut world, &[]);
    }
    let at_first = gap(&world);
    for _ in 0..300 {
        step_world(&mut world, &[]);
    }
    let creep = (at_first - gap(&world)) / 5.0;
    (forward, back, creep)
}

/// How a step moved the feet: for each foot, the lead's first, how many
/// times it left the floor, how high it lifted, how far it went forward and
/// back in all, and how far it ended from where it began, in centimetres,
/// from the key until a second on (`step_feet`).
#[derive(Clone, Copy, Default)]
struct StepFeet {
    lifts: [u32; 2],
    lift: [f64; 2],
    way: [f64; 2],
    moved: [f64; 2],
}

impl StepFeet {
    /// What is wrong with foot `side`'s part in the step, if anything.
    fn faults(&self, side: usize) -> Vec<&'static str> {
        let mut faults = Vec::new();
        if self.lifts[side] > STEP_LIFTS_MOST {
            faults.push("left the floor again and again");
        }
        if self.way[side] > STEP_WAY_MOST * self.moved[side] + STEP_WAY_SPARE_CM {
            faults.push("went back and forth far more than it moved");
        }
        if self.lift[side] > STEP_LIFT_MOST_CM {
            faults.push("lifted as high as a kick");
        }
        faults
    }

    fn line(&self) -> String {
        let foot = |side: usize| {
            format!(
                "the {} foot left the floor {} times, lifted {:.0} cm, and went {:.0} cm in all for {:.0} cm moved",
                if side == 0 { "lead" } else { "rear" },
                self.lifts[side],
                self.lift[side],
                self.way[side],
                self.moved[side]
            )
        };
        format!("{}; {}", foot(0), foot(1))
    }
}

/// One step in and one step out from standing, as `distance_keeping` takes
/// them, and how each moved the feet (`StepFeet`): a person's stepping foot
/// leaves the floor once, swings a few centimetres above it, and goes about
/// as far as it moves, where a fighter shaking its way forward jitters its
/// feet (run free15, the user's report, 2026-12-06).
fn step_feet(policy: &'static Policy) -> [StepFeet; 2] {
    let feet = |world: &World| {
        read_fighter(world, 0)
            .feet
            .map(|(x, y)| (x * METRES * 100.0, y * METRES * 100.0))
    };
    [Move::StepIn, Move::StepOut].map(|made| {
        let mut world = fighters();
        put_ai(&mut world, policy);
        for _ in 0..90 {
            step_world(&mut world, &[]);
        }
        let mut track = vec![feet(&world)];
        for n in 0..60 {
            let moves = if n == 0 { vec![(0, made)] } else { Vec::new() };
            step_world(&mut world, &moves);
            track.push(feet(&world));
        }
        let mut found = StepFeet::default();
        for side in 0..2 {
            let heights = track.iter().map(|at| at[side].1);
            let lowest = heights.clone().fold(f64::INFINITY, f64::min);
            found.lift[side] = heights.fold(f64::NEG_INFINITY, f64::max) - lowest;
            let off = |at: &[(f64, f64); 2]| at[side].1 > lowest + OFF_THE_FLOOR_CM;
            for pair in track.windows(2) {
                found.way[side] += (pair[1][side].0 - pair[0][side].0).abs();
                found.lifts[side] += u32::from(!off(&pair[0]) && off(&pair[1]));
            }
            let (first, last) = (track[0][side].0, track[track.len() - 1][side].0);
            found.moved[side] = (last - first).abs();
        }
        found
    })
}

/// Whether the steps are not a person's: either foot of a step in or a step
/// out leaving the floor again and again, going back and forth far more than
/// it moved, or lifting as high as a kick (`StepFeet::faults`).
fn step_findings(steps: &[StepFeet; 2]) -> Vec<Finding> {
    let mut shown = Vec::new();
    let mut count = 0;
    for (name, step) in ["one step in", "one step out"].iter().zip(steps) {
        let faults: Vec<String> = (0..2)
            .flat_map(|side| {
                step.faults(side).into_iter().map(move |fault| {
                    format!(
                        "the {} foot {fault}",
                        if side == 0 { "lead" } else { "rear" }
                    )
                })
            })
            .collect();
        count += faults.len();
        shown.push(format!("{name}: {}", step.line()));
        if !faults.is_empty() {
            shown.push(format!("{name}: {}", faults.join(", ")));
        }
    }
    if count == 0 {
        return Vec::new();
    }
    vec![Finding {
        weight: 0.3 + 0.1 * count.min(7) as f64,
        what: format!(
            "the steps are not a person's (wanted: each foot off the floor at most {STEP_LIFTS_MOST} times, going at most {STEP_WAY_MOST:.0} times as far as it moved and {STEP_WAY_SPARE_CM:.0} cm more, lifted at most {STEP_LIFT_MOST_CM:.0} cm)"
        ),
        shown,
        kind: "the AI's moves: its feet jitter, slide or fling rather than lifting once and swinging".to_string(),
        next: "film the steps; check what makes jittering the feet cheaper than stepping for this body (the muscles' speed and switching on, their work, the floor's grip)".to_string(),
    }]
}

/// Falls and head hits a fighter-minute in practice, over the first minute of
/// a training and over its last.
type Trend = ((f64, f64), (f64, f64));

/// What the run's training log beside `RP_AIS` (`one_ai_log.csv`) says.
fn training_trend(folder: &std::path::Path) -> Option<Trend> {
    trend_in(&std::fs::read_to_string(folder.parent()?.join("one_ai_log.csv")).ok()?)
}

/// What a training log says, its columns found by their names: the logs of
/// 2026-12-24 and before have more of them, the style judge's.
fn trend_in(log: &str) -> Option<Trend> {
    let mut lines = log.lines();
    let names: Vec<&str> = lines.next()?.split(',').collect();
    let column = |name: &str| names.iter().position(|&each| each == name);
    let minutes = column("minutes")?;
    let falls = column("falls_a_minute")?;
    let hits = column("head_hits_a_minute")?;
    let rows: Vec<[f64; 3]> = lines
        .filter_map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            let read = |at: usize| cells.get(at)?.parse().ok();
            Some([read(minutes)?, read(falls)?, read(hits)?])
        })
        .collect();
    let last = rows.last()?[0];
    let mean = |pick: &dyn Fn(f64) -> bool| -> (f64, f64) {
        let part: Vec<&[f64; 3]> = rows.iter().filter(|row| pick(row[0])).collect();
        let n = part.len().max(1) as f64;
        (
            part.iter().map(|row| row[1]).sum::<f64>() / n,
            part.iter().map(|row| row[2]).sum::<f64>() / n,
        )
    };
    Some((mean(&|m| m <= 1.0), mean(&|m| m > last - 1.0)))
}

/// The check-up reads the same from a log as the trainer writes it now and
/// from one with the style judge's columns, and nothing from one that lacks a
/// column it needs.
#[test]
fn a_training_log_is_read_by_its_columns_names() {
    let now = "round,minutes,samples,samples_per_s,task_reward,falls_a_minute,knockouts_a_minute,head_hits_a_minute,injuries_a_minute
1,0.5,3072,200,0.7,2.0,0.1,4.0,0.01
2,1.0,6144,200,0.7,4.0,0.1,6.0,0.02
3,3.5,9216,200,0.7,9.0,0.1,1.0,0.03
";
    let before = "round,minutes,samples,samples_per_s,task_reward,style_reward,judge_real,judge_fake,falls_a_minute,knockouts_a_minute,head_hits_a_minute,injuries_a_minute
1,0.5,3072,200,0.7,0.0,0.0,0.0,2.0,0.1,4.0,0.01
2,1.0,6144,200,0.7,0.0,0.0,0.0,4.0,0.1,6.0,0.02
3,3.5,9216,200,0.7,0.0,0.0,0.0,9.0,0.1,1.0,0.03
";
    let read = Some(((3.0, 5.0), (9.0, 1.0)));
    assert_eq!(trend_in(now), read);
    assert_eq!(trend_in(before), read);
    assert_eq!(trend_in(&now.replace("falls_a_minute", "falls")), None);
}

/// The run's AI as saved each minute (`minute_K/ais` beside `RP_AIS`), in
/// order.
fn minute_ais(folder: &std::path::Path) -> Vec<(u32, &'static Policy)> {
    let Some(run) = folder.parent() else {
        return Vec::new();
    };
    (1..=20)
        .filter_map(|minute| {
            let path = run.join(format!("minute_{minute}")).join("ais");
            let policy = ai_from_folder(&path).ok()?;
            Some((minute, &*Box::leak(Box::new(policy))))
        })
        .collect()
}

/// A problem found: how far from what it should be (to rank them), what it
/// is, what showed it, what kind of problem it is, and what to work on.
struct Finding {
    weight: f64,
    what: String,
    shown: Vec<String>,
    kind: String,
    next: String,
}

fn ms(value: Option<f64>) -> String {
    value.map_or("never".to_string(), |ms| format!("{ms:.0} ms"))
}

/// How a try went, in a few words.
fn outcome(thrown: &Thrown) -> String {
    let heights = thrown.heights.map_or(String::new(), |(fist, jaw)| {
        format!(" (the fist {fist:.0} cm over the floor, the jaw {jaw:.0})")
    });
    match (thrown.landed, thrown.nearest) {
        (Some((ms, speed)), _) => format!("landed at {speed:.1} m/s, {ms:.0} ms after the key"),
        (None, Some((forward, up))) => format!(
            "missed, its fist passing {:.0} cm {} and {:.0} cm {} the jaw at its nearest{heights}",
            forward.abs(),
            if forward < 0.0 { "short of" } else { "past" },
            up.abs(),
            if up < 0.0 { "below" } else { "above" }
        ),
        (None, None) => "missed".to_string(),
    }
}

/// What is wrong with one punch, if anything: at each distance, whether the
/// AI's own punch does what it should (lands that hard, that soon), and if
/// not, whether the check's proper punch does better. Where it does, the
/// body can do better, and the pay says which: paid more, the AI has not
/// learned it (training); paid no more, the scoring is wrong. Where it does
/// no better either, it is a limit: of the distance, if a farther try did
/// well, or of the body and the punch's technique.
fn punch_findings(tries: &PunchTries, minutes: &[(u32, &'static Policy)]) -> Vec<Finding> {
    let name = tries.name();
    let hard = tries.hard();
    let good = |thrown: &Thrown| {
        thrown
            .landed
            .is_some_and(|(ms, speed)| speed >= hard && ms <= SOON_MS)
    };
    let better = |own: &Thrown, proper: &Thrown| {
        proper.landed.is_some()
            && match own.landed {
                None => true,
                Some((own_ms, own_speed)) => {
                    let (proper_ms, proper_speed) = proper.landed.unwrap_or((own_ms, own_speed));
                    proper_speed >= 1.2 * own_speed
                        || (proper_ms + 50.0 < own_ms && proper_speed >= own_speed)
                }
            }
    };
    let by_distance: Vec<String> = (0..SPACINGS.len())
        .map(|index| {
            let (own, proper) = (&tries.own[index], &tries.proper[index]);
            format!(
                "from {:.2} body heights: the AI's own {} (arm {:.2}); the check's {} (arm {:.2})",
                SPACINGS[index],
                outcome(own),
                own.straightest,
                outcome(proper),
                proper.straightest
            )
        })
        .collect();
    let (mut scoring, mut learning, mut limits) = (Vec::new(), Vec::new(), Vec::new());
    for index in 0..SPACINGS.len() {
        let (own, proper) = (&tries.own[index], &tries.proper[index]);
        if good(own) {
            continue;
        }
        if better(own, proper) {
            if proper.total() > own.total() * 1.05 {
                learning.push(index);
            } else {
                scoring.push(index);
            }
        } else {
            limits.push(index);
        }
    }
    let mut found = Vec::new();
    let missing = scoring.len() + learning.len() + limits.len();
    if missing == 0 {
        return found;
    }
    let weight = {
        let best = tries.own.iter().map(Thrown::speed).fold(0.0, f64::max);
        0.3 + ((hard - best) / hard).clamp(0.0, 0.7)
    };
    let what = format!(
        "the {name} does not land hard and soon from {missing} of {} distances (wanted: {hard:.1} m/s or more, within {SOON_MS:.0} ms)",
        SPACINGS.len()
    );
    let pay_line = |index: usize| -> String {
        let (own, proper) = (&tries.own[index], &tries.proper[index]);
        let (own_before, own_after, own_count) = own.pay_parts();
        let (proper_before, proper_after, proper_count) = proper.pay_parts();
        format!(
            "from {:.2}: training paid the AI's own {name} {:.2} in all ({:.2} an action until it landed{}) and the check's {:.2} ({:.2} an action until it landed, {:.2} an action for {} actions after)",
            SPACINGS[index],
            own.total(),
            own_before,
            if own.landed.is_some() {
                format!(", {own_after:.2} for {own_count} after")
            } else {
                String::new()
            },
            proper.total(),
            proper_before,
            proper_after,
            proper_count
        )
    };
    if !scoring.is_empty() {
        let mut shown = by_distance.clone();
        shown.extend(scoring.iter().map(|&index| pay_line(index)));
        let index = scoring[0];
        let (own_before, _, _) = tries.own[index].pay_parts();
        let (_, proper_after, proper_count) = tries.proper[index].pay_parts();
        let why = if tries.own[index].landed.is_none() && own_before >= 0.9 * proper_after.max(1e-9)
        {
            "a punch that does not land, its fist near the head, is paid almost as much as one that lands"
        } else if proper_count <= 2 {
            "a landing is paid only until the punch's move ends, and the better punch's move ends right after it lands"
        } else {
            "the better punch is paid no more than the AI's own"
        };
        found.push(Finding {
            weight,
            what: what.clone(),
            shown,
            kind: format!(
                "scoring: the check's punch did better but was paid no more, because {why}"
            ),
            next: "change how the punch is paid so that a better punch earns clearly more"
                .to_string(),
        });
    }
    if !learning.is_empty() {
        let mut shown = by_distance.clone();
        shown.extend(learning.iter().map(|&index| pay_line(index)));
        let mut lost = false;
        if !minutes.is_empty() {
            let at = learning[0];
            let values: Vec<(u32, Thrown)> = minutes
                .iter()
                .map(|&(minute, early)| (minute, throw(early, SPACINGS[at], tries.clip, false)))
                .collect();
            lost = values
                .iter()
                .any(|(_, thrown)| good(thrown) || better(&tries.own[at], thrown));
            shown.push(format!(
                "its own {name} from {:.2} at each saved minute: {}",
                SPACINGS[at],
                values
                    .iter()
                    .map(|(minute, thrown)| format!("minute {minute} {}", outcome(thrown)))
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
        }
        found.push(Finding {
            weight,
            what: what.clone(),
            shown,
            kind: "training: the check's punch did better and is paid more, so the body can and the scoring wants it, but the AI does not throw it".to_string(),
            next: if lost {
                "it did better at an earlier minute: find what in this run pushed it away, or go on from that minute".to_string()
            } else {
                "it never found it: start from an AI that throws it, or let the AI try more new actions (its actions are held near its past ones)".to_string()
            },
        });
    }
    if scoring.is_empty() && learning.is_empty() {
        let mut shown = by_distance;
        let all = || {
            tries
                .own
                .iter()
                .chain(&tries.proper)
                .zip(SPACINGS.iter().chain(&SPACINGS))
        };
        let far_good = all()
            .filter(|(thrown, _)| good(thrown))
            .map(|(_, spacing)| *spacing)
            .fold(f64::NAN, f64::max);
        let fastest = all().map(|(thrown, _)| thrown.speed()).fold(0.0, f64::max);
        let near = tries.own[0].speed().max(tries.proper[0].speed());
        let (kind, next) = if far_good.is_finite() {
            (
                format!("distance: it does well from {far_good:.2} body heights and not from nearer; the fist needs room to speed up"),
                "see the distance finding: the fighters need to punch from farther".to_string(),
            )
        } else {
            if near < 0.7 * fastest.max(1e-9) {
                shown.push(format!(
                    "from near every try is soft: the hardest from near {near:.1} m/s, from anywhere {fastest:.1}"
                ));
            }
            (
                format!(
                    "body or technique: no try does it, the AI's own or the check's (arm only, the AI moving the rest); the hardest landed at {fastest:.1} m/s"
                ),
                "the arm alone is not enough: look at how the trunk and legs drive the punch (the trunk's turn, the step), and the arm's strength".to_string(),
            )
        };
        found.push(Finding {
            weight,
            what,
            shown,
            kind,
            next,
        });
    }
    found
}

/// Whether a punch went through the head without landing: a fist that came
/// within 6 cm of the jaw point, which lies inside the head, and landed on
/// nothing. Before the AI's punches counted from their key, every fast
/// punch did (`World::choose_move`).
fn through_findings(tries: &[PunchTries]) -> Vec<Finding> {
    let mut shown = Vec::new();
    for t in tries {
        for (index, (own, proper)) in t.own.iter().zip(&t.proper).enumerate() {
            for (whose, thrown) in [("the AI's own", own), ("the check's", proper)] {
                let through = thrown.landed.is_none()
                    && thrown
                        .nearest
                        .is_some_and(|(forward, up)| libm::hypot(forward, up) < 6.0);
                if through {
                    shown.push(format!(
                        "{whose} {} from {:.2} body heights: its fist came {:.0} cm from the jaw point and landed on nothing",
                        t.name(),
                        SPACINGS[index],
                        thrown
                            .nearest
                            .map_or(0.0, |(forward, up)| libm::hypot(forward, up))
                    ));
                }
            }
        }
    }
    if shown.is_empty() {
        return Vec::new();
    }
    vec![Finding {
        weight: 0.9,
        what: "a punch went through the head without landing".to_string(),
        shown,
        kind: "the game's rules: a punch that reaches the head is not counted as landing".to_string(),
        next: "look at how the game decides a landing (`World::choose_move` starts the strike, `Mover::land_strikes` sweeps the fist)".to_string(),
    }]
}

/// What is wrong with the distance and the falls, if anything.
fn fight_findings(
    fights: &Fights,
    keeping: (f64, f64, f64),
    tries: &[PunchTries],
    trend: Option<((f64, f64), (f64, f64))>,
    first: Option<&(u32, Fights)>,
) -> Vec<Finding> {
    let mut found = Vec::new();
    // Distance: punches landing from near, and why the fighters stand near.
    let near_line = crate::simulation::mover::NEAREST_STAND + 0.06;
    let (near, far): (Vec<Landing>, Vec<Landing>) = fights
        .landings
        .iter()
        .copied()
        .partition(|(apart, _)| *apart < near_line);
    let mean = |part: &[Landing]| -> f64 {
        part.iter().map(|(_, speed)| speed).sum::<f64>() / part.len().max(1) as f64
    };
    let proper_gain = tries.iter().any(|t| {
        let near = t.own[0].speed().max(t.proper[0].speed());
        let far = t.own[2]
            .speed()
            .max(t.proper[2].speed())
            .max(t.own[1].speed())
            .max(t.proper[1].speed());
        near < 0.7 * far
    });
    if fights.crowded > 0.5 || (proper_gain && near.len() > far.len()) {
        let (forward, back, creep) = keeping;
        let mut shown = vec![
            format!(
                "in {FIGHTS} random fights the fighters stood nearer than two fighters stand on {:.0}% of the steps",
                100.0 * fights.crowded
            ),
            format!(
                "{} of {} landings on a head came from nearer than {near_line:.2} body heights, at {:.1} m/s; the rest at {:.1} m/s",
                near.len(),
                fights.landings.len(),
                mean(&near),
                mean(&far)
            ),
            format!(
                "the presses stepped in {} times and out {} times; one step in moved the hips {forward:.0} cm, one step out {back:.0} cm; standing with no key, the two crept together {creep:.1} cm a second",
                fights.presses[0], fights.presses[1]
            ),
        ];
        let (kind, next) = if creep > 1.0 {
            (
                "training: the fighters creep in while they stand; nothing pays them to keep their distance".to_string(),
                "pay standing for keeping punching distance, or make standing hold its place".to_string(),
            )
        } else if forward > 1.3 * back.max(1e-9)
            && fights.presses[0] as f64 >= 0.8 * fights.presses[1] as f64
        {
            (
                "the steps: a step in goes farther than a step out".to_string(),
                "make a step out go as far as a step in".to_string(),
            )
        } else if fights.presses[0] as f64 > 1.3 * fights.presses[1] as f64 {
            (
                "the test: its presses step in more than out".to_string(),
                "nothing to fix in the AI".to_string(),
            )
        } else {
            shown.push("not the presses, the steps' lengths, or creeping while standing: likely the punches carry them in".to_string());
            (
                "training: punching carries the fighters into each other".to_string(),
                "film the fights and look at the hips during punches; pay for being back at punching distance after a punch".to_string(),
            )
        };
        found.push(Finding {
            weight: fights.crowded,
            what: "the fighters fight too close".to_string(),
            shown,
            kind,
            next,
        });
    }
    // Hits: whether training made the fighters land less, by the same
    // random fights at the run's first saved minute (practice also counts
    // what bold punches and the other fighter's learning do: in run free15
    // its head hits halved while the random fights' landings nearly
    // doubled); by the training log if the run saved no minute.
    if let Some((minute, early)) = first {
        let (before, after) = (early.landings.len() as f64, fights.landings.len() as f64);
        if after < 0.7 * before {
            found.push(Finding {
                weight: 0.5 * (1.0 - after / before.max(1e-9)) + 0.2,
                what: "training made the fighters land fewer punches".to_string(),
                shown: vec![format!(
                    "in the same {FIGHTS} random fights, {before:.0} punches landed on a head at minute {minute} and {after:.0} at the run's end"
                )],
                kind: "training: something in this run pays against landing".to_string(),
                next: "find what pays against landing in this run (a cost charged during punches; a prize that makes the fighters lunge)".to_string(),
            });
        }
    } else if let Some(((_, first_hits), (_, last_hits))) = trend {
        if last_hits < 0.7 * first_hits {
            found.push(Finding {
                weight: 0.5 * (1.0 - last_hits / first_hits.max(1e-9)) + 0.2,
                what: "training made the fighters land fewer punches".to_string(),
                shown: vec![format!(
                    "in practice, punches landing on a head went from {first_hits:.1} to {last_hits:.1} a fighter-minute, first minute to last"
                )],
                kind: "training: something in this run pays against landing".to_string(),
                next: "find what pays against landing in this run (a cost charged during punches; a prize that makes the fighters lunge)".to_string(),
            });
        }
    }
    // Falls: when they come, and whether training made them worse.
    let per_minute = fights.falls.len() as f64 / fights.minutes.max(1e-9);
    let rising = match first {
        Some((_, early)) => fights.falls.len() as f64 > 1.5 * early.falls.len().max(2) as f64,
        None => trend.is_some_and(|((first, _), (last, _))| last > 2.0 * first.max(0.5)),
    };
    if per_minute > 0.3 || rising {
        let count = fights.falls.len().max(1) as f64;
        let after_blow = fights.falls.iter().filter(|fall| fall.1).count();
        let near = fights.falls.iter().filter(|fall| fall.2).count();
        let mut by_move: Vec<(Clip, usize)> = Vec::new();
        for fall in &fights.falls {
            match by_move.iter_mut().find(|(clip, _)| *clip == fall.0) {
                Some(entry) => entry.1 += 1,
                None => by_move.push((fall.0, 1)),
            }
        }
        by_move.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        let mut shown = vec![
            format!(
                "{} falls in {FIGHTS} random fights, {per_minute:.2} a fighter-minute; {after_blow} within half a second of a blow landing on the fighter, {near} while the fighters stood near",
                fights.falls.len()
            ),
            format!(
                "by the move it was making: {}",
                by_move
                    .iter()
                    .map(|(clip, n)| format!("{} {n}", clip.name()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ];
        if let Some((minute, early)) = first {
            shown.push(format!(
                "in the same random fights, falls went from {} at minute {minute} to {} at the run's end",
                early.falls.len(),
                fights.falls.len()
            ));
        }
        if let Some(((first_falls, first_hits), (last_falls, last_hits))) = trend {
            shown.push(format!(
                "in practice, falls went from {first_falls:.1} to {last_falls:.1} a fighter-minute and head hits from {first_hits:.1} to {last_hits:.1}, first minute to last"
            ));
        }
        let (kind, next) = if rising {
            (
                "training: falls rose during this run's training".to_string(),
                "undo this run's last change, or find what it pays for (a cost or a prize that makes the fighters lunge or stand still)".to_string(),
            )
        } else if after_blow as f64 > 0.5 * count {
            (
                "balance after being hit".to_string(),
                "practise taking blows (pushes in practice), and check how the trunk and neck take a blow".to_string(),
            )
        } else if near as f64 > 0.6 * count {
            (
                "balance when the fighters stand on top of each other".to_string(),
                "fix the distance first".to_string(),
            )
        } else {
            let worst = by_move.first().map_or("stand", |(clip, _)| clip.name());
            (
                format!("balance in the {worst} move"),
                format!("film the falls in the {worst} move and look at the feet and the hips"),
            )
        };
        found.push(Finding {
            weight: (per_minute / 0.3).min(3.0) / 3.0,
            what: "the fighters fall too often".to_string(),
            shown,
            kind,
            next,
        });
    }
    found
}

/// Prints the check-up of the AI in `RP_AIS` (`cargo test --release --lib
/// print_ai_diagnosis -- --ignored --nocapture`): what is wrong, worst
/// first, each with what showed it, what kind of problem it is (the body,
/// the scoring, the training, the distance), and what to work on.
#[test]
#[ignore = "prints the AI's check-up; run with --ignored --nocapture and RP_AIS"]
fn print_ai_diagnosis() {
    let folder =
        std::path::PathBuf::from(std::env::var("RP_AIS").expect("RP_AIS names a run's ais folder"));
    let world = fighters();
    let policy = world.bodies[0].ai.as_ref().expect("an AI fighter").policy;
    let minutes = minute_ais(&folder);
    let tries = [
        PunchTries::of(policy, Clip::Jab),
        PunchTries::of(policy, Clip::Cross),
    ];
    let fights = play_fights(policy);
    let first = minutes
        .first()
        .map(|&(minute, early)| (minute, play_fights(early)));
    let keeping = distance_keeping(policy);
    let steps = step_feet(policy);
    let trend = training_trend(&folder);
    let mut found: Vec<Finding> = tries
        .iter()
        .flat_map(|t| punch_findings(t, &minutes))
        .collect();
    found.extend(through_findings(&tries));
    found.extend(fight_findings(
        &fights,
        keeping,
        &tries,
        trend,
        first.as_ref(),
    ));
    found.extend(shake_findings(&fights));
    found.extend(step_findings(&steps));
    found.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    println!("Check-up of {}", folder.display());
    println!(
        "(each punch thrown by the AI and by the check moving the arm itself, from {:?} body heights; {FIGHTS} random fights; the run's training log{})",
        SPACINGS,
        if minutes.is_empty() {
            String::new()
        } else {
            format!(" and its {} saved minutes", minutes.len())
        }
    );
    let times = fights.shake_times();
    println!(
        "shake in the random fights, against the recorded person's: {}",
        SHAKE_GROUPS
            .iter()
            .zip(times)
            .map(|(name, time)| format!("{name} {time:.1} times"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "steps from standing: one step in, {}; one step out, {}",
        steps[0].line(),
        steps[1].line()
    );
    if found.is_empty() {
        println!("\nNothing found against the targets.");
    }
    for (number, finding) in found.iter().enumerate() {
        println!("\n{}. {}", number + 1, finding.what);
        for line in &finding.shown {
            println!("   - {line}");
        }
        println!("   What kind of problem: {}", finding.kind);
        println!("   What to work on: {}", finding.next);
    }
    println!("\nThe tries, for reference:");
    for t in &tries {
        for (index, (own, proper)) in t.own.iter().zip(&t.proper).enumerate() {
            println!(
                "   {} from {:.2}: own arm {:.2}, {}, fist set off {}, paid {:.2}{} | the check's arm {:.2}, {}, paid {:.2}{}",
                t.name(),
                SPACINGS[index],
                own.straightest,
                outcome(own),
                ms(own.set_off),
                own.total(),
                if own.fell { ", fell" } else { "" },
                proper.straightest,
                outcome(proper),
                proper.total(),
                if proper.fell { ", fell" } else { "" },
            );
        }
    }
}
