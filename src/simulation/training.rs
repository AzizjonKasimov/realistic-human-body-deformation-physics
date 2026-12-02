//! A side-view fighter for a movement AI to learn on: one fighter alone, its
//! moves set from outside thirty times a second, and what it is doing read
//! back as numbers. `src/bin/train_env.rs` plays many of these on all cores
//! for `tools/motion/train.py`, which trains the AI.
//!
//! The AI learns as DeepMimic's controllers do (Peng, Abbeel, Levine and van
//! de Panne 2018, https://xbpeng.github.io/projects/DeepMimic/): a recorded
//! move gives the pose to follow at each moment, the AI adds a turn to each
//! joint's aim on top of it, the muscles follow as they follow any move, and
//! the reward says how close the body came to the recording: its joints'
//! turns and their speeds, its fists and feet, and its hips. The fighter's
//! own hold on its hips is off (`carry_strength` 0 unless `assist` says
//! otherwise) and so are its catching steps (`Mover::driven`), so what keeps
//! it up is the AI's. An episode ends when the fighter falls, or when the
//! recording runs out.

use super::fighter::{create_side_fighter_in, Rig};
use super::mover::{Driven, Frame};
use super::*;
use crate::profile::{self, Hinge, Joints, Place};
use crate::recorded::Recording;

/// Joints the AI turns: every joint a pose turns (`Hinge::ALL`).
pub const ACTION_SIZE: usize = 16;
/// What the AI sees each time it acts (`Env::observation`).
pub const OBSERVATION_SIZE: usize = 65;
/// Steps of the world for each action: the AI acts 30 times a second, as
/// DeepMimic's controllers do.
const STEPS_PER_ACTION: usize = 2;
/// How far an action of 1 turns a joint past the recorded pose, in radians.
const ACTION_SCALE: f64 = 0.5;
/// Hips lower than this, in body heights above the floor, have fallen.
const FALLEN_HIPS: f64 = 0.30;
/// The trunk leaning further than this, in radians, has fallen.
const FALLEN_LEAN: f64 = 1.1;
/// Body heights to metres, for the reward's distances.
const METRES: f64 = 1.75;

/// The recorded moves the AI can learn to follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    /// Stepping forward in a fighting stance (ACCAD, `src/recorded/advance.csv`).
    Advance,
}

impl Clip {
    pub fn named(name: &str) -> Option<Clip> {
        match name {
            "advance" => Some(Clip::Advance),
            _ => None,
        }
    }

    fn recording(self) -> Recording {
        match self {
            Clip::Advance => Recording::parse(include_str!("../recorded/advance.csv")),
        }
    }
}

/// Why an episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    Fell,
    TimeUp,
}

/// What one action did: what the AI sees now, the reward for it, and
/// whether the episode ended.
#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub reward: f32,
    pub ended: Option<Ended>,
}

/// How the body stood, read the same way from the world and from a pose.
#[derive(Clone, Copy, Debug)]
struct Reading {
    turns: [f64; 16],
    hips: Place,
    fists: [Place; 2],
    feet: [Place; 2],
}

/// One fighter learning to follow a recorded move.
#[derive(Clone)]
pub struct Env {
    start: World,
    world: World,
    recording: Recording,
    /// Seconds into the episode.
    time: f64,
    /// The longest an episode lasts, in seconds: the recording's length.
    seconds: f64,
    /// How the world and the recording read as the episode began, which
    /// every later reading is measured from, so that where a bone's end lies
    /// against a figure's joint does not count against the AI.
    first_body: Reading,
    first_pose: Reading,
    /// The last readings, for speeds.
    last_body: Reading,
    last_pose: Reading,
}

impl Env {
    /// One fighter built in its stance and settled with its hips held, as the
    /// game builds one, then `assist` of that hold left on (0 for none).
    pub fn new(clip: Clip, assist: f64) -> Env {
        // As the game plays it: each substep's soft work worked out once for
        // its passes, the same to the last bit and faster (`reuse_soft_work`).
        let materials = Materials {
            reuse_soft_work: true,
            ..Materials::default()
        };
        let mut start = create_side_fighter_in(crate::world_frame(), materials);
        let dt = start.materials.fixed_dt;
        for _ in 0..60 {
            start.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        start.materials.carry_strength = assist;
        let recording = clip.recording();
        let seconds = recording.duration();
        let mut env = Env {
            world: start.clone(),
            start,
            recording,
            time: 0.0,
            seconds,
            first_body: Reading::zero(),
            first_pose: Reading::zero(),
            last_body: Reading::zero(),
            last_pose: Reading::zero(),
        };
        env.reset();
        env
    }

    fn rig(&self) -> (Rig, Frame) {
        let rig = self.world.bodies[0].fighter.clone().expect("a fighter");
        let frame = self.world.fighter_frame(0).expect("a fighter's frame");
        (rig, frame)
    }

    /// Back to the start of the recording, the fighter in its stance.
    pub fn reset(&mut self) -> Vec<f32> {
        self.world = self.start.clone();
        self.time = 0.0;
        self.first_body = self.read_body();
        self.first_pose = read_pose(&self.recording.pose_at(0.0, &profile::stance()));
        self.last_body = self.first_body;
        self.last_pose = self.first_pose;
        self.observation()
    }

    /// The fighter as it stands now.
    fn read_body(&self) -> Reading {
        let (rig, frame) = self.rig();
        let world = &self.world;
        let mut turns = [0.0; 16];
        for (place, hinge) in rig.hinges.iter().enumerate() {
            let joint = &world.bone_joints[*hinge];
            let relative = wrap_angle(
                bone_angle(world.bones[joint.b])
                    - bone_angle(world.bones[joint.a])
                    - joint.rest_angle
                    - joint.drive.aim,
            );
            // The muscles are aimed `-facing` times a pose's turn past the
            // joint's own angle (`World::aim_joints`).
            turns[place] = -frame.facing * relative;
        }
        let middle = |bone: usize| {
            let b = &world.bones[bone];
            frame.own(Vec2 {
                x: (b.a.x + b.b.x) / 2.0,
                y: (b.a.y + b.b.y) / 2.0,
            })
        };
        Reading {
            turns,
            hips: frame.own(world.bones[rig.pelvis].b),
            fists: [middle(rig.hands[0]), middle(rig.hands[1])],
            feet: [middle(rig.feet[0]), middle(rig.feet[1])],
        }
    }

    /// What the AI sees: how far into the recording it is; how the hips
    /// stand and move; each joint's turn and speed; where the feet are; and
    /// the turns the recording asks for next and how far its hips are from
    /// where the recording has them.
    pub fn observation(&self) -> Vec<f32> {
        let body = self.read_body();
        let pose_next = read_pose(
            &self
                .recording
                .pose_at(self.time + self.action_seconds(), &profile::stance()),
        );
        let dt = self.action_seconds();
        let (rig, frame) = self.rig();
        let world = &self.world;
        let pelvis = &world.bones[rig.pelvis];
        let thorax = &world.bones[rig.thoracic];
        let mut out = Vec::with_capacity(OBSERVATION_SIZE);
        out.push((self.time / self.seconds.max(1e-9)) as f32);
        out.push(body.hips.1 as f32);
        out.push(((body.hips.0 - self.last_body.hips.0) / dt) as f32);
        out.push(((body.hips.1 - self.last_body.hips.1) / dt) as f32);
        // The pelvis runs down from the sacrum (`a`) to the hips (`b`), the
        // chest up from the waist (`a`) to the neck (`b`).
        out.push(lean_up(frame.own(pelvis.b), frame.own(pelvis.a)) as f32);
        out.push(lean_up(frame.own(thorax.a), frame.own(thorax.b)) as f32);
        out.push((body.hips.0 - self.first_body.hips.0) as f32);
        for place in 0..16 {
            out.push(body.turns[place] as f32);
        }
        for place in 0..16 {
            out.push(((body.turns[place] - self.last_body.turns[place]) / dt * 0.1) as f32);
        }
        for side in 0..2 {
            out.push((body.feet[side].0 - body.hips.0) as f32);
            out.push(body.feet[side].1 as f32);
            out.push((body.fists[side].0 - body.hips.0) as f32);
            out.push((body.fists[side].1 - body.hips.1) as f32);
        }
        for place in 0..16 {
            out.push(pose_next.turns[place] as f32);
        }
        let wanted = (
            self.first_body.hips.0 + (pose_next.hips.0 - self.first_pose.hips.0),
            self.first_body.hips.1 + (pose_next.hips.1 - self.first_pose.hips.1),
        );
        out.push((wanted.0 - body.hips.0) as f32);
        out.push((wanted.1 - body.hips.1) as f32);
        debug_assert_eq!(out.len(), OBSERVATION_SIZE);
        out
    }

    fn action_seconds(&self) -> f64 {
        self.start.materials.fixed_dt * STEPS_PER_ACTION as f64
    }

    /// Plays one action: the recorded pose for the next thirtieth of a
    /// second, each joint turned `action * ACTION_SCALE` radians past it.
    pub fn step(&mut self, action: &[f32]) -> Outcome {
        let mut turns = [0.0; 16];
        for place in 0..16 {
            turns[place] = f64::from(action[place]).clamp(-1.0, 1.0) * ACTION_SCALE;
        }
        let ahead = self.time + self.action_seconds();
        let pose = self.recording.pose_at(ahead, &profile::stance());
        if let Some(mover) = self.world.bodies[0].mover.as_mut() {
            mover.driven = Some(Driven { pose, turns });
        }
        let dt = self.start.materials.fixed_dt;
        for _ in 0..STEPS_PER_ACTION {
            self.world
                .step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        self.time = ahead;
        let body = self.read_body();
        let wanted = read_pose(&pose);
        let reward = self.reward(&body, &wanted);
        let fell = body.hips.1 < FALLEN_HIPS
            || self.world.bodies[0]
                .mover
                .as_ref()
                .is_some_and(|mover| mover.down.is_some())
            || {
                let (rig, frame) = self.rig();
                let thorax = &self.world.bones[rig.thoracic];
                lean_up(frame.own(thorax.a), frame.own(thorax.b)).abs() > FALLEN_LEAN
            };
        self.last_body = body;
        self.last_pose = wanted;
        let ended = if fell {
            Some(Ended::Fell)
        } else if self.time + 1e-9 >= self.seconds {
            Some(Ended::TimeUp)
        } else {
            None
        };
        Outcome {
            reward: if fell { 0.0 } else { reward as f32 },
            ended,
        }
    }

    /// DeepMimic's reward: 0.65 for the joints' turns, 0.1 for their speeds,
    /// 0.15 for the fists and feet, 0.1 for the hips, each 1 when the body is
    /// exactly as recorded and falling off as it strays.
    fn reward(&self, body: &Reading, wanted: &Reading) -> f64 {
        let dt = self.action_seconds();
        let mut turns = 0.0;
        let mut speeds = 0.0;
        for place in 0..16 {
            turns += (body.turns[place] - wanted.turns[place]).powi(2);
            let speed = (body.turns[place] - self.last_body.turns[place]) / dt;
            let wanted_speed = (wanted.turns[place] - self.last_pose.turns[place]) / dt;
            speeds += (speed - wanted_speed).powi(2);
        }
        let moved = |now: Place, first: Place| (now.0 - first.0, now.1 - first.1);
        let apart =
            |a: Place, b: Place| ((a.0 - b.0) * METRES).powi(2) + ((a.1 - b.1) * METRES).powi(2);
        let mut ends = 0.0;
        for side in 0..2 {
            for (now, first, asked, asked_first) in [
                (
                    body.fists[side],
                    self.first_body.fists[side],
                    wanted.fists[side],
                    self.first_pose.fists[side],
                ),
                (
                    body.feet[side],
                    self.first_body.feet[side],
                    wanted.feet[side],
                    self.first_pose.feet[side],
                ),
            ] {
                ends += apart(moved(now, first), moved(asked, asked_first));
            }
        }
        let hips = apart(
            moved(body.hips, self.first_body.hips),
            moved(wanted.hips, self.first_pose.hips),
        );
        0.65 * libm::exp(-2.0 * turns)
            + 0.1 * libm::exp(-0.1 * speeds)
            + 0.15 * libm::exp(-40.0 * ends)
            + 0.1 * libm::exp(-10.0 * hips)
    }

    /// Each of the fighter's bones, both ends, in its own frame (body
    /// heights, facing +x): what a film of the run draws.
    pub fn bones(&self) -> Vec<[f32; 4]> {
        let (_, frame) = self.rig();
        self.world
            .bones
            .iter()
            .map(|bone| {
                let (a, b) = (frame.own(bone.a), frame.own(bone.b));
                [a.0 as f32, a.1 as f32, b.0 as f32, b.1 as f32]
            })
            .collect()
    }
}

impl Reading {
    fn zero() -> Reading {
        Reading {
            turns: [0.0; 16],
            hips: (0.0, 0.0),
            fists: [(0.0, 0.0); 2],
            feet: [(0.0, 0.0); 2],
        }
    }
}

/// How far the line from `low` up to `high` leans forward from upright, in
/// radians.
fn lean_up(low: Place, high: Place) -> f64 {
    libm::atan2(high.0 - low.0, high.1 - low.1)
}

/// A pose read as the fighter is read: each joint's turn from the stance,
/// as `World::aim_joints` asks it, and where its hips, fists, and feet are.
fn read_pose(pose: &profile::Pose) -> Reading {
    let joints = Joints::of(pose);
    let asked = joints.directions();
    let stood = Joints::of(&profile::stance()).directions();
    let mut turns = [0.0; 16];
    for (place, &hinge) in Hinge::ALL.iter().enumerate() {
        turns[place] = wrap_angle(asked.turn(hinge) - stood.turn(hinge));
    }
    Reading {
        turns,
        hips: joints.hips,
        fists: joints.knuckles,
        feet: joints.ball,
    }
}

/// Many fighters learning at once, played on all cores.
pub struct VecEnv {
    envs: Vec<Env>,
    threads: usize,
}

impl VecEnv {
    pub fn new(count: usize, threads: usize, clip: Clip, assist: f64) -> VecEnv {
        let one = Env::new(clip, assist);
        VecEnv {
            envs: vec![one; count],
            threads: threads.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn env(&self, index: usize) -> &Env {
        &self.envs[index]
    }

    /// Every fighter back to its start; what each sees, one after another.
    pub fn reset(&mut self) -> Vec<f32> {
        self.envs.iter_mut().flat_map(|env| env.reset()).collect()
    }

    /// Plays each fighter's action (`ACTION_SIZE` numbers each, one fighter
    /// after another). A fighter whose episode ended starts again, and what
    /// it sees is from its new start. Returns what each sees, each reward,
    /// and how each episode ended, if it did.
    pub fn step(&mut self, actions: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<Option<Ended>>) {
        let count = self.envs.len();
        let mut results: Vec<(Vec<f32>, Outcome)> = Vec::with_capacity(count);
        let per_thread = count.div_ceil(self.threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .envs
                .chunks_mut(per_thread)
                .zip(actions.chunks(per_thread * ACTION_SIZE))
                .map(|(envs, actions)| {
                    scope.spawn(move || {
                        envs.iter_mut()
                            .zip(actions.chunks(ACTION_SIZE))
                            .map(|(env, action)| {
                                let outcome = env.step(action);
                                let seen = if outcome.ended.is_some() {
                                    env.reset()
                                } else {
                                    env.observation()
                                };
                                (seen, outcome)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                results.extend(handle.join().expect("a training thread"));
            }
        });
        let mut seen = Vec::with_capacity(count * OBSERVATION_SIZE);
        let mut rewards = Vec::with_capacity(count);
        let mut ended = Vec::with_capacity(count);
        for (obs, outcome) in results {
            seen.extend(obs);
            rewards.push(outcome.reward);
            ended.push(outcome.ended);
        }
        (seen, rewards, ended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints how the fighter stands at the start and over its first steps
    /// with no action (`cargo test --release --lib print_training_start --
    /// --ignored --nocapture`).
    #[test]
    #[ignore = "prints the training fighter's start; run with --ignored --nocapture"]
    fn print_training_start() {
        for assist in [1.0, 0.0] {
            let mut env = Env::new(Clip::Advance, assist);
            let (rig, frame) = env.rig();
            let thorax = &env.world.bones[rig.thoracic];
            let pelvis = &env.world.bones[rig.pelvis];
            println!(
                "assist {assist}: hips {:?}, pelvis a {:?} b {:?}, thorax a {:?} b {:?}, down {}",
                env.first_body.hips,
                frame.own(pelvis.a),
                frame.own(pelvis.b),
                frame.own(thorax.a),
                frame.own(thorax.b),
                env.world.bodies[0].mover.as_ref().is_some_and(|m| m.down.is_some()),
            );
            for step in 0..60 {
                let outcome = env.step(&[0.0; ACTION_SIZE]);
                let body = env.read_body();
                if step % 6 == 0 || outcome.ended.is_some() {
                    println!(
                        "  {:.2} s: hips {:.3},{:.3} reward {:.3} ended {:?}",
                        env.time, body.hips.0, body.hips.1, outcome.reward, outcome.ended
                    );
                }
                if outcome.ended.is_some() {
                    break;
                }
            }
        }
    }

    #[test]
    fn an_episode_sees_and_rewards_in_bounds() {
        let mut env = Env::new(Clip::Advance, 1.0);
        let first = env.reset();
        assert_eq!(first.len(), OBSERVATION_SIZE);
        assert!(first.iter().all(|v| v.is_finite()));
        let outcome = env.step(&[0.0; ACTION_SIZE]);
        assert!(
            (0.0..=1.0).contains(&outcome.reward),
            "reward {}",
            outcome.reward
        );
        assert!(env.observation().iter().all(|v| v.is_finite()));
    }
}
