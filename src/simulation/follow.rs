//! A side-view fighter following a recorded move as the movement AI that
//! moves it learned to (`training.rs`): how the fighter is read, what the AI
//! sees of it and of the move (`Follower::observation`), the move's pose for
//! the next thirtieth of a second, the path its hips, fists and feet are to
//! follow, and changing moves from the moment of a recording nearest the way
//! the fighter stands (motion matching). Training plays one fighter alone in
//! its world (`training::Env`); a world whose fighters the AIs move plays a
//! follower for each of them (`ai_fighters.rs`). Both read a fighter the same
//! way, by the frame it faces in, so an AI acts on what it saw as it learned
//! whichever fighter it moves, a mirror image included.

use super::fighter::Rig;
use super::mover::{Driven, Frame};
use super::training::{
    frame_of, moments_between, Clip, Match, ACTION_SCALE, ACTION_SIZE, HELD_MARGIN, LOOKAHEAD,
    METRES, OBSERVATION_SIZE, PATH_FOLLOW, POSE_JOINTS, SPEED_WEIGHT, STEPS_PER_ACTION,
};
use super::*;
use crate::profile::{self, Hinge, Joints, Place, Stance};

/// How the body stood, read the same way from the world and from a pose:
/// each joint's turn (a pose's joints, then the toes, which no pose turns),
/// and where its hips, fists, and feet are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reading {
    pub(crate) turns: [f64; ACTION_SIZE],
    pub(crate) hips: Place,
    pub(crate) fists: [Place; 2],
    pub(crate) feet: [Place; 2],
}

impl Reading {
    pub(crate) fn zero() -> Reading {
        Reading {
            turns: [0.0; ACTION_SIZE],
            hips: (0.0, 0.0),
            fists: [(0.0, 0.0); 2],
            feet: [(0.0, 0.0); 2],
        }
    }
}

/// How far the line from `low` up to `high` leans forward from upright, in
/// radians.
pub(crate) fn lean_up(low: Place, high: Place) -> f64 {
    libm::atan2(high.0 - low.0, high.1 - low.1)
}

/// A pose read as a fighter built in `stance` is read: each joint's turn
/// from the stance, as `World::aim_joints` asks it, and where its hips,
/// fists, and feet are.
pub(crate) fn read_pose(pose: &profile::Pose, stance: Stance) -> Reading {
    let joints = Joints::of(pose);
    let asked = joints.directions();
    let stood = Joints::of(&stance.pose()).directions();
    let mut turns = [0.0; ACTION_SIZE];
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

/// How far apart two ways of standing are (`Follower::switch_to_nearest`):
/// the joints' turns, in radians, and each foot's place from the hips, a
/// quarter of a body height counting as a radian.
pub(crate) fn pose_distance(a: &Reading, b: &Reading) -> f64 {
    let turns: f64 = (0..POSE_JOINTS)
        .map(|place| (a.turns[place] - b.turns[place]).powi(2))
        .sum();
    let feet: f64 = (0..2)
        .map(|side| {
            let across = (a.feet[side].0 - a.hips.0) - (b.feet[side].0 - b.hips.0);
            let up = (a.feet[side].1 - a.hips.1) - (b.feet[side].1 - b.hips.1);
            across * across + up * up
        })
        .sum();
    turns + 16.0 * feet
}

/// How far a leg strays from its move's recording, in ways only a leg flung
/// out to keep the balance does, for the practice's log to count it as
/// flung out (`leg_flung`): a foot higher above the floor than the
/// recording's by this much, in body heights (0.25 m), or an ankle or a hip
/// turned this far from the recording's turn, in radians (60 degrees).
/// Practising under shoves and real punches, the AIs learned to fling a leg
/// up, kick it out, or stand on the tip of a foot to keep from falling, and
/// in random fights a foot's bone came out through the skin of the foot it
/// stood on; in 56 random fights, a foot lifted past this or an ankle or a
/// hip turned past it came in the half second before 48 of the 59 falls and
/// showings of bone, and on 3% of the AIs' other moments
/// (`ai_fighters::tests::print_ai_leg_strays`). It is counted, never held
/// against the AI: the AI is never held to the recorded motion (the user's
/// rule, 2026-12-04). Ending a try of practice there, in pairs, and making
/// the game's fighter fall there, the fighters went down 157 times in 100
/// random fights where they had gone down 93.
pub(crate) const FOOT_LIFT_STRAY: f64 = 0.25 / METRES;
pub(crate) const LEG_TURN_STRAY: f64 = 60.0 * std::f64::consts::PI / 180.0;

/// Whether a leg of a fighter that reads as `body` where its recording reads
/// as `wanted` has strayed past `FOOT_LIFT_STRAY` or `LEG_TURN_STRAY`, as a
/// leg flung out does.
pub(crate) fn leg_flung(body: &Reading, wanted: &Reading) -> bool {
    let lifted = (0..2).any(|side| body.feet[side].1 - wanted.feet[side].1 > FOOT_LIFT_STRAY);
    let turned = Hinge::ALL
        .iter()
        .enumerate()
        .filter(|(_, hinge)| matches!(hinge, Hinge::Hip(_) | Hinge::Ankle(_)))
        .any(|(place, _)| {
            wrap_angle(body.turns[place] - wanted.turns[place]).abs() > LEG_TURN_STRAY
        });
    lifted || turned
}

/// How many numbers a target adds to what an AI that aims sees
/// (`target_inputs`): whether it has one, and where it is from its hips,
/// along and up.
pub(crate) const TARGET_INPUTS: usize = 3;

/// What an AI that aims sees of its `target`, a place in fighter `body`'s
/// own frame (body heights, facing +x): 1 and where it is from the hips,
/// along and up; all 0 with none, as for a move that aims at nothing. The
/// numbers come after everything else an AI sees, so an AI that learned
/// before aiming reads what it saw then by taking the first of them.
pub(crate) fn target_inputs(
    world: &World,
    body: usize,
    target: Option<Place>,
) -> [f32; TARGET_INPUTS] {
    let Some(target) = target else {
        return [0.0; TARGET_INPUTS];
    };
    let hips = read_fighter(world, body).hips;
    [1.0, (target.0 - hips.0) as f32, (target.1 - hips.1) as f32]
}

/// Where side-view fighter `body`'s jaw is, in its own frame: the place on
/// a fighter that punches aim at (`World::opponents_head`).
pub(crate) fn jaw_of(world: &World, body: usize) -> Place {
    let (rig, frame) = fighter_of(world, body);
    let skull = &world.bones[rig.skull];
    frame.own(lerp(skull.a, skull.b, super::mover::AIM_UP_THE_SKULL))
}

/// Side-view fighter `body`'s bones by name, and the frame it faces in.
pub(crate) fn fighter_of(world: &World, body: usize) -> (Rig, Frame) {
    let rig = world.bodies[body].fighter.clone().expect("a fighter");
    let frame = world.fighter_frame(body).expect("a fighter's frame");
    (rig, frame)
}

/// Whether side-view fighter `body`'s feet bend at their toes
/// (`Materials::fighter_toes`).
pub(crate) fn has_toes(world: &World, body: usize) -> bool {
    world.bodies[body]
        .fighter
        .as_ref()
        .is_some_and(|rig| rig.toes.is_some())
}

/// How long each of the AI's actions lasts, in seconds: `STEPS_PER_ACTION`
/// steps of the world.
pub(crate) fn action_seconds(world: &World) -> f64 {
    world.materials.fixed_dt * STEPS_PER_ACTION as f64
}

/// The AI's action as each joint's turn past the recorded pose, in
/// radians: its first `size` numbers (`training::Env::action_size`), each
/// held between -1 and 1 and scaled by `ACTION_SCALE`; the rest none.
pub(crate) fn action_turns(action: &[f32], size: usize) -> [f64; ACTION_SIZE] {
    let mut turns = [0.0; ACTION_SIZE];
    for (place, turn) in turns.iter_mut().enumerate().take(size) {
        *turn = f64::from(action[place]).clamp(-1.0, 1.0) * ACTION_SCALE;
    }
    turns
}

/// What a fighter's muscles are set to follow for an action: the recorded
/// `pose`, each joint turned past it by `turns`, and the toes of a fighter
/// whose feet bend at them that far from straight (`Mover::driven`).
pub(crate) fn driven(pose: profile::Pose, turns: &[f64; ACTION_SIZE]) -> Driven {
    let mut posed = [0.0; POSE_JOINTS];
    posed.copy_from_slice(&turns[..POSE_JOINTS]);
    Driven {
        pose,
        turns: posed,
        toes: [turns[POSE_JOINTS], turns[POSE_JOINTS + 1]],
        trunk: None,
    }
}

/// Side-view fighter `body` as it stands now, in its own frame (body
/// heights, facing +x).
pub(crate) fn read_fighter(world: &World, body: usize) -> Reading {
    let (rig, frame) = fighter_of(world, body);
    let mut turns = [0.0; ACTION_SIZE];
    if let Some(toes) = world.toe_turns(body) {
        turns[POSE_JOINTS..].copy_from_slice(&toes);
    }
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

/// How far side-view fighter `body`'s chest leans forward from upright, in
/// radians, in its own frame.
pub(crate) fn chest_lean(world: &World, body: usize) -> f64 {
    let (rig, frame) = fighter_of(world, body);
    let thorax = &world.bones[rig.thoracic];
    lean_up(frame.own(thorax.a), frame.own(thorax.b))
}

/// A fighter following a recorded move: the move, how far into it, and the
/// path its hips, fists and feet are to follow, measured from where the
/// fighter and the recording stood as it began.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Follower {
    /// The move it follows (its recording, `Clip::recording`).
    pub(crate) clip: Clip,
    /// Seconds into the recording.
    pub(crate) time: f64,
    /// The recording's length, in seconds.
    pub(crate) seconds: f64,
    /// How the fighter and the recording read as the move began, which
    /// every later reading is measured from, so that where a bone's end lies
    /// against a figure's joint does not count against the AI.
    pub(crate) first_body: Reading,
    pub(crate) first_pose: Reading,
    /// The last readings, for speeds.
    pub(crate) last_body: Reading,
    pub(crate) last_pose: Reading,
    /// How fast its hips moved over the last action, in body heights a
    /// second, along and up; and how its last change of move fitted it.
    pub(crate) hips_speed: (f64, f64),
    pub(crate) last_match: Option<Match>,
    /// When the move began, in seconds into the recording.
    pub(crate) start_time: f64,
    /// The stance its fighter was built in, which the recording is laid on
    /// (`fighter::Rig::stance`).
    pub(crate) stance: Stance,
}

impl Follower {
    /// Following `clip` for a fighter built in `stance`, not begun yet
    /// (`begin_at`).
    pub(crate) fn new(clip: Clip, stance: Stance) -> Follower {
        Follower {
            stance,
            clip,
            time: 0.0,
            seconds: clip.recording().duration(),
            first_body: Reading::zero(),
            first_pose: Reading::zero(),
            last_body: Reading::zero(),
            last_pose: Reading::zero(),
            hips_speed: (0.0, 0.0),
            last_match: None,
            start_time: 0.0,
        }
    }

    /// Its move is a punch that has come back to the guard: the end of its
    /// take (`Clip::is_strike`).
    pub(crate) fn strike_done(&self) -> bool {
        self.clip.is_strike() && self.time + 1e-9 >= self.clip.held().1
    }

    /// Begins its move `start_time` seconds into the recording, measured
    /// from fighter `body` as it stands now, still.
    pub(crate) fn begin_at(&mut self, world: &World, body: usize, start_time: f64) {
        self.seconds = self.clip.recording().duration();
        self.start_time = start_time;
        self.time = start_time;
        self.first_body = read_fighter(world, body);
        self.first_pose = read_pose(
            &self
                .clip
                .recording()
                .pose_at(self.start_time, &self.stance.pose()),
            self.stance,
        );
        self.last_body = self.first_body;
        self.last_pose = self.first_pose;
        self.hips_speed = (0.0, 0.0);
    }

    /// Follows `clip` from here on without standing the fighter back in its
    /// stance: from the moment of the recording whose pose is nearest the
    /// way fighter `body` stands now (`pose_distance`; motion matching),
    /// among its start moments if `from_starts` (`training::start_moments`,
    /// where the AI learned to begin) or else any up to `HELD_MARGIN` before
    /// the end of its held part (`Clip::held`), its still beginning
    /// included, measured from where the fighter is. Gives that moment, in
    /// seconds.
    pub(crate) fn switch_to_nearest(
        &mut self,
        world: &World,
        body: usize,
        clip: Clip,
        from_starts: bool,
    ) -> f64 {
        let (_, end) = clip.held();
        // A punch is thrown from its start whatever the fighter is doing.
        let moments: Vec<f64> = if from_starts || clip.is_strike() {
            clip.starts(self.stance).to_vec()
        } else {
            moments_between(0.0, end - HELD_MARGIN)
        };
        self.go_to_nearest(world, body, clip, &moments)
    }

    /// A held move at the end of its held part goes on from its loop point
    /// (`Clip::loop_point`), the path its hips, fists and feet are to follow
    /// going on from where it has reached rather than starting again from
    /// where the fighter stands: so nothing the AI sees jumps but the
    /// recording's next pose, which the loop point matches. Going on from the
    /// moment nearest the fighter's pose, as a change of move does, a held
    /// step went back about once a second, and right after each time the AI's
    /// aim for the legs changed 1.7 times as much as at other moments
    /// (`play_check --hold`).
    pub(crate) fn loop_back(&mut self) -> f64 {
        let at = self.clip.loop_point();
        let next = self.clip.readings(self.stance)[frame_of(at)];
        // Where the path has the hips, fists and feet now, kept as the
        // anchor of the path from the loop point on.
        let on = |first: Place, pose: Place, first_pose: Place| {
            (
                first.0 + pose.0 - first_pose.0,
                first.1 + pose.1 - first_pose.1,
            )
        };
        let (first, pose, first_pose) = (self.first_body, self.last_pose, self.first_pose);
        self.first_body.hips = on(first.hips, pose.hips, first_pose.hips);
        for side in 0..2 {
            self.first_body.fists[side] =
                on(first.fists[side], pose.fists[side], first_pose.fists[side]);
            self.first_body.feet[side] =
                on(first.feet[side], pose.feet[side], first_pose.feet[side]);
        }
        self.first_pose = next;
        self.last_pose = next;
        self.time = at;
        self.start_time = at;
        at
    }

    /// Follows `clip` from whichever of `moments` (seconds, each a thirtieth
    /// of a second) has the pose nearest fighter `body`'s, measured from
    /// there.
    pub(crate) fn go_to_nearest(
        &mut self,
        world: &World,
        body: usize,
        clip: Clip,
        moments: &[f64],
    ) -> f64 {
        self.clip = clip;
        self.seconds = clip.recording().duration();
        let body = read_fighter(world, body);
        let readings = clip.readings(self.stance);
        // The recording's hips' speed at a thirtieth of a second, in body
        // heights a second.
        let speed_at = |frame: usize| {
            let frame = frame.min(readings.len() - 2);
            (
                (readings[frame + 1].hips.0 - readings[frame].hips.0) * 30.0,
                (readings[frame + 1].hips.1 - readings[frame].hips.1) * 30.0,
            )
        };
        // The pose, and the hips' speed: a moment whose pose is near but whose
        // hips move a metre a second faster or slower than the fighter's
        // asks for what no body can do at once, and changes of move from such
        // moments ended in a fall ten times as often as those within a
        // quarter of a metre a second (`play_check`), as motion matching
        // compares the hips' speed as well as the pose (Clavet 2016;
        // Holden et al. 2020).
        let mut nearest = (f64::MAX, 0.0);
        for &seconds in moments {
            let frame = frame_of(seconds);
            let speed = speed_at(frame);
            let gap = (self.hips_speed.0 - speed.0).powi(2) + (self.hips_speed.1 - speed.1).powi(2);
            let off = pose_distance(&body, &readings[frame]) + SPEED_WEIGHT * gap;
            if off < nearest.0 {
                nearest = (off, seconds);
            }
        }
        let at = nearest.1;
        // How the moment chosen fits the way the fighter moves, for the
        // checks that look for why a change of move fails (`last_match`).
        let recorded = speed_at(frame_of(at));
        self.last_match = Some(Match {
            clip,
            at,
            distance: pose_distance(&body, &readings[frame_of(at)]),
            speed_gap: libm::hypot(
                self.hips_speed.0 - recorded.0,
                self.hips_speed.1 - recorded.1,
            ) * METRES,
            hips_speed: self.hips_speed.0 * METRES,
            recorded_speed: recorded.0 * METRES,
        });
        self.time = at;
        self.start_time = at;
        self.first_body = body;
        self.first_pose = readings[frame_of(at)];
        self.last_pose = self.first_pose;
        at
    }

    /// What the AI sees of fighter `body`: how its hips stand and move;
    /// each joint's turn and speed; where the feet and fists are; the turns
    /// the recording asks for next and how far its hips are from where the
    /// recording has them; with `lookahead`, the target poses further ahead
    /// (`training::Practice::lookahead`); and the toes' turns and speeds of
    /// a fighter whose feet bend at them.
    pub(crate) fn observation(&self, world: &World, body: usize, lookahead: bool) -> Vec<f32> {
        let toes = has_toes(world, body);
        let size = OBSERVATION_SIZE
            + if lookahead {
                LOOKAHEAD.len() * (POSE_JOINTS + 2)
            } else {
                0
            }
            + if toes { 4 } else { 0 };
        let dt = action_seconds(world);
        let fighter = read_fighter(world, body);
        let pose_next = read_pose(
            &self
                .clip
                .recording()
                .pose_at(self.time + dt, &self.stance.pose()),
            self.stance,
        );
        let (rig, frame) = fighter_of(world, body);
        let pelvis = &world.bones[rig.pelvis];
        let thorax = &world.bones[rig.thoracic];
        let mut out = Vec::with_capacity(size);
        // Nothing here jumps when a held move goes back in its held part
        // (`loop_back`): how far into the recording it was and how far the
        // hips had gone since the move began jumped there, and the AI's aim
        // jumped with them, 8 times its usual change just after each loop
        // of the stand (`play_check --hold`), which the user saw as the
        // fighter pulsing as it stood.
        out.push(fighter.hips.1 as f32);
        out.push(((fighter.hips.0 - self.last_body.hips.0) / dt) as f32);
        out.push(((fighter.hips.1 - self.last_body.hips.1) / dt) as f32);
        // The pelvis runs down from the sacrum (`a`) to the hips (`b`), the
        // chest up from the waist (`a`) to the neck (`b`).
        out.push(lean_up(frame.own(pelvis.b), frame.own(pelvis.a)) as f32);
        out.push(lean_up(frame.own(thorax.a), frame.own(thorax.b)) as f32);
        for place in 0..POSE_JOINTS {
            out.push(fighter.turns[place] as f32);
        }
        for place in 0..POSE_JOINTS {
            out.push(((fighter.turns[place] - self.last_body.turns[place]) / dt * 0.1) as f32);
        }
        for side in 0..2 {
            out.push((fighter.feet[side].0 - fighter.hips.0) as f32);
            out.push(fighter.feet[side].1 as f32);
            out.push((fighter.fists[side].0 - fighter.hips.0) as f32);
            out.push((fighter.fists[side].1 - fighter.hips.1) as f32);
        }
        for place in 0..POSE_JOINTS {
            out.push(pose_next.turns[place] as f32);
        }
        let wanted = (
            self.first_body.hips.0 + (pose_next.hips.0 - self.first_pose.hips.0),
            self.first_body.hips.1 + (pose_next.hips.1 - self.first_pose.hips.1),
        );
        out.push((wanted.0 - fighter.hips.0) as f32);
        out.push((wanted.1 - fighter.hips.1) as f32);
        if lookahead {
            // The target poses further ahead, clamped to the recording's
            // end: each the joints' turns and where the hips should be then
            // against where they are now.
            for ahead in LOOKAHEAD {
                let later = (self.time + ahead).min(self.seconds);
                let pose = read_pose(
                    &self.clip.recording().pose_at(later, &self.stance.pose()),
                    self.stance,
                );
                for place in 0..POSE_JOINTS {
                    out.push(pose.turns[place] as f32);
                }
                out.push(
                    (self.first_body.hips.0 + (pose.hips.0 - self.first_pose.hips.0)
                        - fighter.hips.0) as f32,
                );
                out.push(
                    (self.first_body.hips.1 + (pose.hips.1 - self.first_pose.hips.1)
                        - fighter.hips.1) as f32,
                );
            }
        }
        if toes {
            // How each foot's toes are bent, and how fast they are bending:
            // no recording says how they should be.
            for place in POSE_JOINTS..ACTION_SIZE {
                out.push(fighter.turns[place] as f32);
            }
            for place in POSE_JOINTS..ACTION_SIZE {
                out.push(((fighter.turns[place] - self.last_body.turns[place]) / dt * 0.1) as f32);
            }
        }
        debug_assert_eq!(out.len(), size);
        out
    }

    /// DeepMimic's reward for an action `dt` seconds long that left the
    /// fighter as `body` reads and asked for what `wanted` reads, before
    /// `follow_on` keeps them: 0.65 for the joints' turns, 0.1 for their
    /// speeds, 0.15 for the fists and feet, 0.1 for the hips, each 1 when
    /// the body is exactly as recorded and falling off as it strays, each
    /// measured from where the move began.
    pub(crate) fn tracking_reward(&self, body: &Reading, wanted: &Reading, dt: f64) -> f64 {
        let mut turns = 0.0;
        let mut speeds = 0.0;
        // The joints a pose turns: no recording says how the toes should
        // be, and they count for nothing here.
        for place in 0..POSE_JOINTS {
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

    /// The recorded pose for the end of the next action, `seconds` long,
    /// and how far into the recording that is.
    pub(crate) fn pose_ahead(&self, seconds: f64) -> (profile::Pose, f64) {
        let ahead = self.time + seconds;
        (
            self.clip.recording().pose_at(ahead, &self.stance.pose()),
            ahead,
        )
    }

    /// An action that asked for `pose`, `ahead` seconds into the recording,
    /// has played out: how fighter `body` stands now, and how the pose reads.
    pub(crate) fn arrive(
        &mut self,
        world: &World,
        body: usize,
        pose: &profile::Pose,
        ahead: f64,
    ) -> (Reading, Reading) {
        self.time = ahead;
        (read_fighter(world, body), read_pose(pose, self.stance))
    }

    /// After an action `seconds` long that left the fighter as `body` reads
    /// and asked for what `wanted` reads: the path's anchor follows the
    /// fighter along the floor, and the hips' speed and the last readings
    /// are kept for the next action.
    pub(crate) fn follow_on(&mut self, body: Reading, wanted: Reading, seconds: f64) {
        // The path's anchor follows the fighter along the floor over
        // `PATH_FOLLOW` seconds, for the next action: a held move's path goes
        // on across its loops (`loop_back`), and a fighter stepping back 3%
        // faster than the recording got 0.3 m past it within 10 s and fell,
        // again and again (`play_check --hold-move retreat`). Slow drift is
        // forgiven; quick straying still counts.
        let drift =
            (body.hips.0 - self.first_body.hips.0) - (wanted.hips.0 - self.first_pose.hips.0);
        let shift = drift * seconds / PATH_FOLLOW;
        self.first_body.hips.0 += shift;
        for side in 0..2 {
            self.first_body.fists[side].0 += shift;
            self.first_body.feet[side].0 += shift;
        }
        self.hips_speed = (
            (body.hips.0 - self.last_body.hips.0) / seconds,
            (body.hips.1 - self.last_body.hips.1) / seconds,
        );
        self.last_body = body;
        self.last_pose = wanted;
    }
}
