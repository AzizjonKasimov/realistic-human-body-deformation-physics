//! A side-view fighter knocked out by a blow to the head. What puts a person
//! out is how hard a blow turns the head: the brain lags the skull as it
//! turns, and the strain that comes with the turning takes consciousness,
//! where a blow that only throws the head does far less (Ommaya and
//! Gennarelli 1974; Gennarelli et al. 1982). So the engine watches how each
//! fighter's head turns, substep by substep, as a mouthguard's sensors watch
//! a boxer's, and knocks out a fighter whose head a blow turns past either
//! of the two measures the one knockout measured on a person reached: its
//! turning changed by more than `Materials::knockout_turn` within the blow
//! ([`KNOCKOUT_TURN`]), or faster than `Materials::knockout_spin` from one
//! substep to the next ([`KNOCKOUT_SPIN`]). Its legs give way and stop
//! carrying it, every muscle lets go, as an arm's do when a bone in it breaks
//! (`World::let_limb_go`), and it goes down (`Mover::down`), to lie limp for
//! longer the harder the blow and then get up (`rise.rs`). A blow to the head
//! of one who is down, on his way up again, does the same to him; the floor
//! his head falls on does not.
//!
//! A fighter's punches aim at the other's jaw, as boxers' do (`mover.rs`),
//! and turn the head about as hard as people's: a cross landed well turns
//! the struck head at about 2,800 to 3,100 rad/s² and 17 to 20 rad/s, and
//! jabs and crosses landed from every distance less (`print_fighter_punches`),
//! where boxing turned the heads of 22 West Point cadets sparring at 1,520 ±
//! 960 rad/s² (at most 8,850 in 205 bouts, instrumented mouthguards) and
//! mixed martial arts the heads of 13 fighters at 2,567 ± 1,739 (Tiernan et
//! al. 2020). A dummy's head took Olympic boxers' hardest straight punches to
//! the chin at 6,343 ± 1,789 rad/s² (Walilko, Viano and Bir 2005).
//!
//! A blow hard enough to crack the skull (about 5 kN, `body.rs`), such as a
//! sledgehammer's, puts its owner out too, however little it turned the head,
//! and for good (`World::crack_skull`).
//!
//! Left out for now: the stiff arm two in three knocked-out fighters hold
//! up for a few seconds as they fall (Hosseini and Lifshitz 2009).

use super::rise::Down;
use super::*;

/// How fast a blow must change how fast a fighter's head turns to knock it
/// out, in radians a second squared, from one substep to the next, as
/// `Materials::knockout_spin` is built. No study gives a knockout threshold.
/// Concussion comes at even odds near 5,800 to 6,400 rad/s² and 28 rad/s
/// (King et al. 2003; Rowson et al. 2012), but only about one concussion in
/// ten puts the person out (9.3% of the NFL's, Pellman et al. 2004), and the
/// one knockout measured on a person, a college football player tackled,
/// his head turned mostly sideways, turned it at 12,900 rad/s² and 34 rad/s
/// (Hernandez et al. 2015).
pub(super) const KNOCKOUT_SPIN: f64 = 10_000.0;

/// How much a blow must change how fast a fighter's head turns, within the
/// blow, to knock it out, in radians a second, as `Materials::knockout_turn`
/// is built: as much as the one knockout measured (34 rad/s, above the 28 of
/// concussion at even odds). A punch's blow lasts longer than a tackle's,
/// so it reaches this before [`KNOCKOUT_SPIN`]: over the fighters' 8 ms blow,
/// 10,000 rad/s² would turn the head at 51 rad/s.
pub(super) const KNOCKOUT_TURN: f64 = 34.0;

/// How many substeps a blow's change in the head's turning is measured over
/// (17 ms): the 8 ms of a fist's push and a little more, before the neck
/// pulls the head back. Over 33 ms the head's swing back counted as well,
/// and a cross to the jaw seemed to change its turning by 33 rad/s where the
/// blow itself changed it by 22.
pub(crate) const BLOW_SUBSTEPS: usize = 4;

/// How a side-view fighter's head has turned (`World::watch_heads`), and
/// whether a blow has knocked it out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadSpin {
    /// How fast the head turned over each of the last substeps, in radians
    /// a second, oldest first, and how many of them there are yet.
    recent: [f64; BLOW_SUBSTEPS],
    seen: usize,
    /// Since the fighter was built: the fastest the head has turned, in
    /// radians a second; the fastest its turning has changed from one
    /// substep to the next, in radians a second squared; and the most its
    /// turning has changed within a blow's time, in radians a second.
    pub fastest: f64,
    pub hardest: f64,
    pub changed: f64,
    /// Whether a blow has knocked it out.
    pub knocked_out: bool,
    /// How long ago, in seconds, something last struck the head hard enough to
    /// feel ([`FELT`]); endless before the first time.
    pub(super) struck_ago: Struck,
}

/// The least a blow changes the head's turning within its time, in radians a
/// second, for a fighter to screw its eyes up at it (`draw::face`).
pub(super) const FELT: f64 = 6.0;

/// How long ago a head was struck, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Struck(pub(super) f64);

impl Default for Struck {
    fn default() -> Self {
        Struck(f64::INFINITY)
    }
}

impl HeadSpin {
    /// The same head in a mirror image, turning the other way.
    pub(super) fn mirror(&mut self) {
        for spin in &mut self.recent {
            *spin = -*spin;
        }
    }

    /// How fast the head turned over each of the last substeps a blow is
    /// measured over, in radians a second, oldest first, once that many have
    /// been watched: for the read-outs that measure each blow as a knockout
    /// is measured (`print_ai_fight_punches`), and the MuJoCo copy's pay set
    /// beside it.
    #[cfg(test)]
    pub(crate) fn recent_spins(&self) -> Option<[f64; BLOW_SUBSTEPS]> {
        (self.seen == BLOW_SUBSTEPS).then_some(self.recent)
    }

    /// Takes how fast the head turned over the substep `h` long that just
    /// ended, in radians a second: returns how fast its turning changed from
    /// the substep before, in radians a second squared, and how much it has
    /// changed within a blow's time, in radians a second.
    fn watch(&mut self, spin: f64, h: f64) -> (f64, f64) {
        let jolt = if self.seen > 0 {
            (spin - self.recent[BLOW_SUBSTEPS - 1]).abs() / h
        } else {
            0.0
        };
        self.recent.rotate_left(1);
        self.recent[BLOW_SUBSTEPS - 1] = spin;
        self.seen = (self.seen + 1).min(BLOW_SUBSTEPS);
        let kept = &self.recent[BLOW_SUBSTEPS - self.seen..];
        let change = kept.iter().fold(f64::MIN, |most, &spin| most.max(spin))
            - kept.iter().fold(f64::MAX, |least, &spin| least.min(spin));
        self.fastest = self.fastest.max(spin.abs());
        self.hardest = self.hardest.max(jolt);
        self.changed = self.changed.max(change);
        self.struck_ago = Struck(if change > FELT {
            0.0
        } else {
            self.struck_ago.0 + h
        });
        (jolt, change)
    }
}

impl World {
    /// Watches how each side-view fighter's head turns as a substep `h`
    /// long begins, from how its skull turned over the last, `since` seconds
    /// after it last did, a step's usual substep: a fighter whose head a blow
    /// turns past `Materials::knockout_turn` or `Materials::knockout_spin` is
    /// knocked out. He goes out only by a punch, a kick or a tool that has just
    /// struck his head (`World::blow_watched`), as his AI's practice has it: his own
    /// fall turns it as fast, and so, now and then, do his own moves. Until 2027-01-02
    /// those of one on his feet counted, and once in 32 fighter-minutes of random fights
    /// one fell down out with nobody near his head (`print_head_turning`).
    pub(super) fn watch_heads(&mut self, h: f64, since: f64) {
        let (turn_limit, spin_limit) = (self.materials.knockout_turn, self.materials.knockout_spin);
        for body in 0..self.bodies.len() {
            let Some(skull) = self.bodies[body].fighter.as_ref().map(|rig| rig.skull) else {
                continue;
            };
            let Some(&bone) = self.bones.get(skull) else {
                continue;
            };
            let angle = |a: Vec2, b: Vec2| libm::atan2(b.y - a.y, b.x - a.x);
            let spin =
                wrap_angle(angle(bone.a, bone.b) - angle(bone.previous_a, bone.previous_b)) / h;
            let (jolt, change) = self.bodies[body].head.watch(spin, since);
            let struck = self.blow_watched(body);
            if !self.bodies[body].head.knocked_out && struck {
                if change > turn_limit {
                    self.knock_out(body, Measure::Turn, change, turn_limit);
                } else if jolt > spin_limit {
                    self.knock_out(body, Measure::Spin, jolt, spin_limit);
                }
            }
            // Short of a knockout, a punch's blow may rock it (`rocked.rs`).
            self.watch_rock(body, change);
        }
    }

    /// Knocks side-view fighter `body` out, its head turned by a blow to
    /// `value` past `limit`, as `measure` measures them: every muscle lets
    /// go, the pull each carried with it, its legs no longer carry it, and it
    /// takes no more moves, lying limp for longer the further past the limit
    /// the blow went, until it comes to and gets up (`rise.rs`).
    pub(super) fn knock_out(&mut self, body: usize, measure: Measure, value: f64, limit: f64) {
        self.bodies[body].head.knocked_out = true;
        // Out for longer the harder the blow turned the head past the limit
        // (`rise.rs`).
        let past = if limit > 0.0 {
            (value / limit - 1.0).max(0.0)
        } else {
            0.0
        };
        let out_for = self.materials.knockout_seconds + self.materials.knockout_more_seconds * past;
        if let Some(mover) = &mut self.bodies[body].mover {
            mover.go_down(Down::knocked_out(out_for));
        }
        for index in 0..self.bone_joints.len() {
            if self.joint_body(&self.bone_joints[index]) == body {
                self.bone_joints[index].drive_impulse = 0.0;
            }
        }
        let skull = self.bodies[body]
            .fighter
            .as_ref()
            .map_or(MISSING_BONE, |rig| rig.skull);
        let at = self
            .bones
            .get(skull)
            .map_or(Vec2::default(), |bone| lerp(bone.a, bone.b, 0.5));
        self.note(
            EventKind::KnockedOut,
            Subject::Bone(skull),
            at,
            None,
            measure,
            value,
            limit,
        );
    }

    /// Cracks side-view fighter's skull `index` by a blow of `load`, in the
    /// units of a bone's strength: it keeps its shape, as a skull broken by a
    /// blunt blow does under its scalp, and its owner is out for good, on the
    /// floor or on its feet.
    pub(super) fn crack_skull(&mut self, index: usize, load: f64) {
        let bone = self.bones[index];
        let body = bone.body as usize;
        if std::mem::replace(&mut self.bodies[body].skull_cracked, true) {
            return;
        }
        self.count_fracture(body, bone.part, bone.kind, load);
        self.note(
            EventKind::BoneBroken,
            Subject::Bone(index),
            lerp(bone.a, bone.b, bone.break_t),
            Some(bone.break_by),
            Measure::Strength,
            load / bone.fracture_impulse,
            1.0,
        );
        self.knock_out(body, Measure::Load, load, bone.fracture_impulse);
        if let Some(mover) = &mut self.bodies[body].mover {
            mover.go_down(Down::knocked_out(f64::INFINITY));
        }
    }

    /// Whether a blow has cracked body `body`'s skull.
    pub fn skull_cracked(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .is_some_and(|state| state.skull_cracked)
    }

    /// Whether body `body` has been knocked out.
    pub fn knocked_out(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .is_some_and(|state| state.head.knocked_out)
    }

    /// How long ago, in seconds, something struck body `body`'s head hard enough
    /// for it to feel, a fist, a tool, or the floor; endless if nothing has.
    pub fn head_struck_ago(&self, body: usize) -> f64 {
        let state = self.bodies.get(body);
        state.map_or(f64::INFINITY, |state| state.head.struck_ago.0)
    }

    /// How hard body `body`'s head has been turned, if it is a side-view
    /// fighter ([`HeadSpin`]): the fastest its turning changed from one
    /// substep to the next, in radians a second squared, the fastest it
    /// turned, and the most its turning changed within a blow's time, in
    /// radians a second.
    pub fn hardest_head_spin(&self, body: usize) -> Option<(f64, f64, f64)> {
        self.bodies
            .get(body)
            .filter(|state| state.fighter.is_some())
            .map(|state| (state.head.hardest, state.head.fastest, state.head.changed))
    }

    /// Whether the muscles of body `body`'s `limb` have let go: it hangs
    /// from a broken bone, or the body is knocked out. A knocked-out body's
    /// head and trunk let go too, for which `limb` is `Limb::None`.
    pub(super) fn muscles_let_go(&self, body: usize, limb: Limb) -> bool {
        self.limp(body, limb) || self.knocked_out(body)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::many_falls::{fighters_on, Changed, Judged};
    use super::super::on_all_cores::all_in_order;
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;

    /// A lone boxer struck on the head by the tool of `play`, a gesture, and
    /// watched for `seconds` after it.
    fn struck_on_the_head(play: &str, seconds: f64) -> World {
        struck_once_down(play, seconds, KNOCKOUT_TURN)
    }

    /// The same, a head turned by `limit` radians a second putting him out from
    /// when he is down on.
    fn struck_once_down(play: &str, seconds: f64, limit: f64) -> World {
        use crate::scenarios::{Gesture, Play, Scenario};
        let scenario = Scenario::custom(Play::Gesture(Gesture::parse(play).expect("a gesture")));
        let mut world = create_lone_boxer(Materials::default());
        let dt = world.materials.fixed_dt;
        for frame in 0..scenario.frames() {
            let input = scenario.input(frame, dt, crate::world_frame());
            world.step(dt, &input, SCENARIO_WIDTH);
            if world.fighter_fallen(0) {
                world.materials.knockout_turn = limit;
            }
        }
        for _ in 0..(seconds / dt) as usize {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world
    }

    /// A sledgehammer swung at the head, 4.5 kg at about 6 m/s, cracks the
    /// skull, which about 5 kN break (Allsop et al. 1991; Raymond et al.
    /// 2009), and puts its owner out: he goes down, and does not get up. The
    /// skull keeps its shape. Rested on the head, the same hammer does
    /// neither.
    #[test]
    fn a_sledgehammer_on_the_head_cracks_the_skull_and_puts_its_owner_out() {
        let swung = struck_on_the_head(
            "hammer:0.62,0.07:wait=90:down:0.02,0.07/12:wait=10:up:0.62,0.05/14",
            20.0,
        );
        let skull = swung.bodies[0].fighter.as_ref().unwrap().skull;
        assert!(swung.skull_cracked(0), "the skull is whole");
        assert!(swung.knocked_out(0), "he is not knocked out");
        assert!(swung.fighter_fallen(0), "he is on his feet 20 s later");
        assert!(
            swung.bone_shape(&swung.bones[skull]).is_some(),
            "the skull lost its shape"
        );
        let rested = struck_on_the_head(
            "hammer:0.62,0.07:wait=90:down:0.06,0.07/120:wait=10:up:0.62,0.05/30",
            1.0,
        );
        assert!(!rested.skull_cracked(0), "a hammer pressed on cracked it");
        assert!(!rested.knocked_out(0), "a hammer pressed on put him out");
    }

    /// Two fighters that have stood for half a second.
    fn standing() -> World {
        let mut world = create_side_fighters(Materials::default());
        world.keep_journal();
        let dt = world.materials.fixed_dt;
        for _ in 0..30 {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
        }
        world
    }

    /// What the sledgehammer swung at the head over `steps` steps does at `times`
    /// moments, spread over a second and two thirds: how often it cracks the
    /// skull, and how often it rocks him where the skull stands it.
    fn hammered_on_the_head(steps: u32, times: usize) -> (usize, usize) {
        let felt = all_in_order(times, |index| {
            let wait = 60 + 100 * index / times;
            let play = format!(
                "hammer:0.62,0.07:wait={wait}:down:0.02,0.07/{steps}:wait=10:up:0.62,0.05/14"
            );
            let world = struck_on_the_head(&play, 0.5);
            (world.skull_cracked(0), world.rocked(0).0 > 0)
        });
        let cracked = felt.iter().filter(|(cracked, _)| *cracked).count();
        let rocked = (felt.iter())
            .filter(|(cracked, rocked)| *rocked && !*cracked)
            .count();
        println!("over {steps} steps: cracked {cracked} of {times} skulls, rocked {rocked}");
        (cracked, rocked)
    }

    /// Whenever it comes, a swing of about 5.7 m/s cracks the skull. One of 4.9
    /// or 4.6 it stands, but that throws the head at about 100 g, which concusses
    /// as often as not (Towns et al. 2026), and rocks its owner: judged over
    /// twenty blows, since ten told chance from it badly. Before a throw of
    /// the head counted, a skull that stood the blow stood it unmoved; and
    /// while the skin's hold pushed the head up by 70 N
    /// (`World::give_outline_back`), the faster swing cracked four of ten.
    #[test]
    fn a_hammer_blow_the_skull_stands_rocks_its_owner_as_often_as_not() {
        let (cracked, _) = hammered_on_the_head(12, 10);
        assert!(
            cracked >= 8,
            "the fast swing cracked {cracked} of 10 skulls"
        );
        // Each rocks him by a chance of its own, so many are judged together: of
        // ten, fewer than four rock him once in six bodies as good as another.
        let (cracked, rocked) = hammered_on_the_head(14, 30);
        assert!(
            cracked <= 6,
            "the slower swing cracked {cracked} of 30 skulls"
        );
        assert!(rocked >= 8, "the slower swing rocked {rocked} of 30");
    }

    #[test]
    #[ignore]
    fn print_hammer_on_the_head() {
        for steps in [11, 12, 13, 14, 15, 16, 18, 20] {
            hammered_on_the_head(steps, 30);
        }
    }

    /// A tool puts out a boxer who is down as it does one who stands: a
    /// sledgehammer let down on his head where it lies, which it turns by about
    /// 17 rad/s, does with the limit at 10, and lying there he goes out by
    /// nothing else.
    #[test]
    fn a_hammer_on_the_head_of_a_boxer_who_is_down_puts_him_out() {
        const PUSHED_OVER: &str = "hammer:0.9,0.2:wait=60:shove=160:wait=69";
        let lies = struck_once_down(PUSHED_OVER, 0.5, 10.0);
        assert!(lies.fighter_fallen(0) && !lies.knocked_out(0));
        let lies = struck_once_down(PUSHED_OVER, 0.0, 10.0);
        let skull = lies.bones[lies.bodies[0].fighter.as_ref().unwrap().skull];
        let (u, v) = crate::world_frame().body_coords(lerp(skull.a, skull.b, 0.5));
        let over = v - 0.45;
        let swing =
            format!("{PUSHED_OVER}:{u:.3},{over:.3}:down:{u:.3},{v:.3}/14:up:{u:.3},{over:.3}/6");
        let struck = struck_once_down(&swing, 0.2, 10.0);
        assert_eq!(struck.head_blows(0).0, 1, "the hammer missed his head");
        assert!(struck.knocked_out(0), "struck on the floor he is not out");
    }

    /// A head whose turning a blow changes by more than a knockout takes,
    /// within the blow, or faster than one takes from one substep to the
    /// next, is knocked out, and one turned a little less is not; nor is one that
    /// turns as far with no blow on it, as a fighter's own moves now and then do.
    #[test]
    fn a_head_turned_past_either_limit_is_knocked_out() {
        let h = Materials::default().fixed_dt / Materials::default().substeps as f64;
        for (share, out) in [(0.9, false), (1.1, true)] {
            // Its turning changed by `share` of the limit within the blow,
            // over a substep: far slower than the other limit.
            let mut world = standing();
            world.watch_heads(h, h);
            let now = world.bodies[1].head.recent[BLOW_SUBSTEPS - 1];
            world.bodies[1].head.recent = [now - share * KNOCKOUT_TURN; BLOW_SUBSTEPS];
            let mut alone = world.clone();
            alone.watch_heads(h, h);
            assert!(!alone.knocked_out(1), "his own move knocked him out");
            world.watch_blow(1);
            world.watch_heads(h, h);
            assert_eq!(
                world.knocked_out(1),
                out,
                "a head's turning changed by {share} of the limit within a blow"
            );
            // Its turning changing at `share` of the other limit, from one
            // substep to the next, with no limit on how much.
            let mut world = standing();
            world.materials.knockout_turn = f64::INFINITY;
            world.watch_heads(h, h);
            let now = world.bodies[1].head.recent[BLOW_SUBSTEPS - 1];
            world.bodies[1].head.recent = [now - share * KNOCKOUT_SPIN * h; BLOW_SUBSTEPS];
            world.watch_blow(1);
            world.watch_heads(h, h);
            assert_eq!(
                world.knocked_out(1),
                out,
                "a head's turning changed at {share} of the limit from one substep to the next"
            );
            assert!(!world.knocked_out(0), "the other fighter was knocked out");
        }
    }

    /// How far apart two fighters stand when one jabs the other out, in body
    /// heights: the jab lands well from each (`print_reach`; from 0.57 it knocked
    /// no one out on any of 14 bodies, 2026-12-23).
    const JABBED_FROM: [f64; 8] = [0.49, 0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56];

    /// How much longer a blow a whole limit past the knockout limit keeps a
    /// fighter down here, in seconds: 15 as built
    /// (`rise::KNOCKOUT_MORE_SECONDS`), so that how hard a jab landed made it
    /// lie 3 to 12 s.
    const LONGER: f64 = 2.0;

    /// How long a fighter has to get up once it comes to, in seconds, and how
    /// long it is watched once it has: the AI gets it up within 3 s after 97
    /// falls in 100, and begins again after 5 (`rise::PATIENCE_SECONDS`).
    const UP_WITHIN: f64 = 10.0;
    const WATCHED_UP: f64 = 2.0;

    /// The last step of a fall that never ends as it should: the jab, 8 s limp,
    /// `UP_WITHIN`, and `WATCHED_UP`.
    const LAST: usize = 1330;

    /// What became of a fighter a jab knocked out (`knocked_out_by_a_jab`).
    #[derive(Default)]
    struct KnockedOut {
        /// The step it was knocked out on, and how long the blow keeps it limp,
        /// in seconds.
        out_at: Option<usize>,
        limp_for: f64,
        /// The step its muscles came back on; and just before, how high its hips
        /// and its head lay, in centimetres, and how far its joints hung from
        /// how it stood as the jab was asked for, on average, in degrees.
        woke_at: Option<usize>,
        lay: [f64; 2],
        hung: f64,
        /// The hardest a muscle of its limbs pulled while it was out, in newton
        /// metres.
        pulled: f64,
        /// The step it stood on its feet again on, and whether it went down
        /// once more while it was watched.
        up_at: Option<usize>,
        fell_again: bool,
        /// How much lower the other's hips and its own were at the end than as
        /// the jab was asked for, in centimetres.
        sank: [f64; 2],
        /// Whether either was out at the end, or the other went down.
        out: bool,
        other_fell: bool,
        /// The first step the other punched on while it was down.
        punched_down: Option<usize>,
        /// The joints torn and slipped and the bones broken, of both.
        hurt: i32,
    }

    /// Two fighters `spacing` body heights apart, the right one's head taking
    /// less than a jab gives (`Materials::knockout_turn` at 10 rad/s): the left
    /// one jabs at step 100, steps back out of reach, and is told to punch on
    /// while the right one is down, as that one is told to step in.
    fn knocked_out_by_a_jab(changed: &Changed, spacing: f64) -> KnockedOut {
        let mut world = fighters_on(changed, spacing);
        world.keep_journal();
        world.materials.knockout_turn = 10.0;
        world.materials.knockout_more_seconds = LONGER;
        let dt = world.materials.fixed_dt;
        let steps = |seconds: f64| (seconds / dt).round() as usize;
        let rigs = [0, 1].map(|body: usize| world.bodies[body].fighter.clone().expect("a fighter"));
        let cm = world.mm_per_px() * 0.1;
        let up = |world: &World, at: Vec2| (world.floor_y() - at.y) * cm;
        let hips =
            |world: &World| [0, 1].map(|body: usize| up(world, world.bones[rigs[body].pelvis].b));
        let head = |world: &World| {
            let skull = world.bones[rigs[1].skull];
            up(world, lerp(skull.a, skull.b, 0.5))
        };
        let turns = |world: &World| {
            rigs[1]
                .hinges
                .map(|joint| world.joint_turn(joint).unwrap_or(0.0))
        };
        let mut seen = KnockedOut::default();
        let (mut stood, mut stance) = ([0.0; 2], turns(&world));
        for step in 0..LAST {
            let mut input = InputState::default();
            if step == 100 {
                (stood, stance) = (hips(&world), turns(&world));
                input.moves[0] = Some((0, Move::Jab));
            }
            if [130, 175, 220, 265].contains(&step) {
                input.moves[0] = Some((0, Move::StepOut));
            }
            // Told to move while down, it takes no notice; the other, told to
            // punch, does, too far off to hit it.
            if step > 140 && step % 30 == 0 && seen.up_at.is_none() {
                input.moves[1] = Some((1, Move::StepIn));
                input.moves[2] = Some((0, Move::Cross));
            }
            let (lay, lies) = ([hips(&world)[1], head(&world)], turns(&world));
            world.step(dt, &input, SCENARIO_WIDTH);
            let down = world.fighter_fallen(1);
            if step > 140
                && seen.up_at.is_none()
                && seen.punched_down.is_none()
                && (world.striking_out(0, Limb::RightArm) || world.striking_out(0, Limb::LeftArm))
            {
                seen.punched_down = Some(step);
            }
            if world.knocked_out(1) && seen.out_at.is_some() {
                let h = dt / world.materials.substeps as f64;
                let pulled = rigs[1].hinges.map(|joint| {
                    world.bone_joints[joint].drive_impulse.abs() / (world.newton_metres() * h)
                });
                seen.pulled = pulled.into_iter().fold(seen.pulled, f64::max);
            }
            if world.knocked_out(1) && seen.out_at.is_none() {
                seen.out_at = Some(step);
            }
            if seen.woke_at.is_none()
                && world.fighter_doing(1).is_some_and(|doing| doing.getting_up)
            {
                (seen.woke_at, seen.lay) = (Some(step), lay);
                let hung = lies
                    .iter()
                    .zip(&stance)
                    .map(|(now, was)| wrap_angle(now - was).abs());
                seen.hung = hung.sum::<f64>().to_degrees() / stance.len() as f64;
            }
            match seen.up_at {
                None if seen.out_at.is_some() && !down => seen.up_at = Some(step),
                Some(_) => seen.fell_again |= down,
                None => {}
            }
            seen.other_fell |= world.fighter_fallen(0);
            // Watched long enough on its feet, or not up in time, or never out.
            let since = |from: Option<usize>| from.map_or(0, |from| step - from);
            if since(seen.up_at) >= steps(WATCHED_UP)
                || (seen.up_at.is_none() && since(seen.woke_at) >= steps(UP_WITHIN))
                || (seen.out_at.is_none() && step >= 130)
            {
                break;
            }
        }
        let now = hips(&world);
        seen.sank = [0, 1].map(|body: usize| stood[body] - now[body]);
        seen.out = world.knocked_out(0) || world.knocked_out(1);
        seen.hurt = world.stats.broken_bone_joints
            + world.stats.bone_joint_subluxations
            + world.stats.fractured_bones;
        let blow = world.journal().and_then(|journal| {
            let mut out = journal.events.iter();
            out.find(|event| event.kind == EventKind::KnockedOut)
        });
        seen.limp_for = blow.map_or(0.0, |blow| {
            world.materials.knockout_seconds + LONGER * (blow.value / blow.limit - 1.0)
        });
        seen
    }

    /// A jab knocks out a fighter whose head takes less than it gives, here
    /// with the limit lowered under what a jab landed well gives (10 rad/s
    /// within the blow): the fighter goes limp, falls, and lies limp
    /// for as long as the blow sets, taking no moves. Then it comes to and
    /// gets up (`rise.rs`), and stands, no joint of it out and no bone broken.
    /// The fighter that threw it stands on, steps back, and punches when it is
    /// told to, though the other is down.
    #[test]
    fn a_fighter_knocked_out_lies_limp_then_gets_up() {
        judge_knockouts_by_a_jab(&[]).settle();
    }

    /// What held in all 196 falls of 14 sound bodies is asked of each fall. How
    /// a limp fighter comes to rest, flat or propped on its own folded limbs
    /// with its head high, changes with where the jab came from and with any
    /// change to the body, so how it lies and how it stands again are judged on
    /// average. On sound bodies its joints hang 46 to 56 degrees from how it
    /// stood, against 1 to 4 where its muscles go on holding the stance; its hips
    /// lie 25 to 40 cm up and its head 11 to 46; it is on its feet after 1.8 to
    /// 3.3 s, and then its hips are up to 7 cm lower than before. (On a skeleton
    /// solved whole, 13 sound bodies of engine v0.36 took 2.3 to 5.0 s, and 2.4 to
    /// 4.8 since a neck stops as a real one does, which lie flat more often, from
    /// where getting up takes 4 to 6 s and from sitting folded 2; 2026-12-26.) Muscles that go
    /// on holding it as it falls show in none of these since its AI practised on
    /// whole feet (53 to 55 degrees, 2026-12-24), where they had read 30 to 40, so
    /// what its muscles pull with while it is out is asked for itself: nothing.
    pub(in crate::simulation) fn judge_knockouts_by_a_jab(changed: &Changed) -> Judged {
        let played = all_in_order(JABBED_FROM.len(), |index| {
            knocked_out_by_a_jab(changed, JABBED_FROM[index])
        });
        let dt = Materials::default().fixed_dt;
        let seconds = |from: Option<usize>, to: Option<usize>| Some((to? - from?) as f64 * dt);
        let mut judged = Judged::default();
        for (from, seen) in JABBED_FROM.iter().zip(&played) {
            let named = format!("jabbed from {from:.2} body heights");
            let limp = seconds(seen.out_at, seen.woke_at);
            let rose = seconds(seen.woke_at, seen.up_at);
            judged.fall(format!(
                "{named}: out at {:?}, limp {:.2} s of {:.2}, its hips {:.0} and its head {:.0} cm up and its joints {:.0} degrees from its stance, on its feet {:.1} s after it came to, down again {}, the hips {:.0} cm lower and the other's {:.0}",
                seen.out_at,
                limp.unwrap_or(f64::NAN),
                seen.limp_for,
                seen.lay[0],
                seen.lay[1],
                seen.hung,
                rose.unwrap_or(f64::NAN),
                seen.fell_again,
                seen.sank[1],
                seen.sank[0]
            ));
            judged.ask(
                seen.out_at.is_some_and(|step| (100..130).contains(&step)),
                || format!("{named}, it was knocked out at step {:?}", seen.out_at),
            );
            judged.ask(
                limp.is_some_and(|limp| (limp - seen.limp_for).abs() < 2.5 * dt),
                || {
                    format!(
                        "{named}, it lay limp {limp:?} s, where the blow sets {:.2}",
                        seen.limp_for
                    )
                },
            );
            judged.ask(seen.pulled < 0.01, || {
                format!(
                    "{named}, a muscle pulled with {:.1} N m while it was out",
                    seen.pulled
                )
            });
            judged.ask(seen.punched_down.is_some(), || {
                format!("{named}, the other, told to punch on while it was down, did not")
            });
            judged.ask(!seen.other_fell, || {
                format!("{named}, the other fighter went down")
            });
            judged.ask(seen.hurt == 0, || {
                format!("{named}, {} joints or bones gave way", seen.hurt)
            });
        }
        let mean = |of: &dyn Fn(&KnockedOut) -> f64| {
            played.iter().map(of).sum::<f64>() / played.len() as f64
        };
        let lay = [0, 1].map(|part: usize| mean(&|seen| seen.lay[part]));
        let hung = mean(&|seen| seen.hung);
        judged.number(
            hung > 42.0 && lay[0] < 45.0 && lay[1] < 55.0,
            format!(
                "limp, its joints hang {hung:.0} degrees from its stance on average, its hips lie {:.0} cm up and its head {:.0}",
                lay[0], lay[1]
            ),
        );
        // Once in 112 falls the AI rises, loses its balance and sits down again,
        // and is not up by then: on 14 bodies with a face, on as many without.
        let up = (played.iter())
            .filter(|seen| seen.woke_at.is_some() && seen.up_at.is_some() && !seen.out)
            .count();
        judged.number(
            up + 1 >= played.len(),
            format!(
                "it is on its feet {UP_WITHIN:.0} s after it comes to {up} of {} times",
                played.len()
            ),
        );
        let steady = played.iter().filter(|seen| !seen.fell_again).count();
        let rose = mean(&|seen| seconds(seen.woke_at, seen.up_at).unwrap_or(UP_WITHIN));
        judged.number(
            rose < 5.5 && steady + 1 >= played.len(),
            format!(
                "it is on its feet {rose:.1} s after it comes to, {steady} of {} times to stay",
                played.len()
            ),
        );
        let sank = [0, 1].map(|body: usize| mean(&|seen| seen.sank[body]));
        // The other stepped back, and stands in the crouch its AI likes.
        judged.number(
            sank[1].abs() < 10.0 && sank[0].abs() < 15.0,
            format!(
                "then its hips are {:.1} cm lower than before the jab and the other's {:.1}",
                sank[1], sank[0]
            ),
        );
        judged
    }
}
