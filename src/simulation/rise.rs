//! A side-view fighter down on the floor, and getting up again.
//!
//! A fighter that falls goes on being moved by its AI, which gets it up with
//! its own muscles, with nothing lifting it; one knocked out (`knockout.rs`)
//! first lies limp, for longer the harder the blow turned its head past the
//! knockout limit. Knocked-out people lie limp for seconds: 66% of 35 filmed
//! knockouts held a fencing posture for 2 to 16 s (Hosseini and Lifshitz
//! 2009), and monkeys whose heads were turned harder stayed out longer
//! (Gennarelli et al. 1982). No study ties how hard a blow was to how long a
//! person stays down, so how long is a game's choice, set for the referee's count
//! the Fight game had until 2026-12-29: a blow just past the limit has a fighter
//! up again after about 4 to 6 s, one half a limit past it after more than ten
//! (`Materials::knockout_seconds`, `Materials::knockout_more_seconds`). Its
//! muscles then come back over a moment, as BombSquad's characters' balance does once their knockout timer
//! runs out (Ballistica, MIT: `spaz_node.cc`, the balance climbing back and
//! the stand spring's strength following one less the fourth power of what is
//! left).
//!
//! Here are when it is up again (`Down`), and what bears it on the floor on
//! the way: its knees and fists rest there on the flesh round their bones
//! (`World::hold_supports_up`), besides its feet.

use super::sides::BonePiece;
use super::soft::{Softness, KG_PER_MASS};
use super::*;
use crate::profile::Side;

/// How long a fighter knocked out by a blow just past the knockout limit
/// lies limp, in seconds, and how much longer for each whole limit past it,
/// as `Materials::knockout_seconds` and `knockout_more_seconds` are built.
pub(super) const KNOCKOUT_SECONDS: f64 = 2.0;
pub(super) const KNOCKOUT_MORE_SECONDS: f64 = 15.0;

/// How long he lies limp at the least, in seconds, when he is brought round (`World::rouse`): he is done falling then.
const ROUSED_SECONDS: f64 = 1.0;

/// How long a knocked-out fighter's muscles take to come back to their full
/// strength, in seconds, once it comes to.
const COME_TO_SECONDS: f64 = 0.6;

/// A fighter is up again once its hips stand within this many body heights
/// of its stance's height and its chest leans less than this from upright,
/// in radians (29 degrees; a fighter whose chest leans past 63 is down,
/// `training::FALLEN_LEAN`). Its practice takes it for up by the same two
/// (`pair_env.UP_HIPS`, `UP_LEAN`).
const UP_HIPS: f64 = 0.06;
const UP_LEAN: f64 = 0.5;

/// On its feet with its chest bent over less than this, in radians, for this
/// long, in seconds, it is up too, as a referee takes a boxer on its feet for
/// up: told that it was down, the AI stood so, at rest or leaning on the other
/// fighter, 8 s and more after 4 falls in 100, and was counted out on its feet
/// in the Fight game (2026-12-20). Up at that lean at once, 8 in 100 fell
/// again within a second, still on their way (`pair_env.FEET_LEAN`,
/// `FEET_SECONDS`).
const FEET_LEAN: f64 = 1.0;
const FEET_SECONDS: f64 = 1.0;
/// It is on its feet with its hips up there, or, wherever they are, with
/// nothing but its shins and feet nearer the floor than this, in body
/// heights: a boxer is down only while a part of it other than the soles of
/// its feet touches the canvas (the Association of Boxing Commissions'
/// referee manual). By its hips alone, a fighter whose feet stood wide apart,
/// its hips 0.41 to 0.45 body heights up, stood still so for good after 2
/// falls in 141 of the Fight game's fights without a count, which nothing
/// else ended (2026-12-22). (Practice knows only the hips' height.)
const FEET_CLEAR: f64 = 0.10;

/// Still down this long after its muscles came back, in seconds, it gives
/// the try up: they let go of it for `REST_SECONDS`, and its AI begins again
/// from how it then lies. Its AI gets it up within 3 s after 97 falls in 100;
/// after 1 of those 141 it knelt folded over, still, for the 100 s left of
/// the fight.
const PATIENCE_SECONDS: f64 = 5.0;
const REST_SECONDS: f64 = 0.5;

/// How near the floor the bone of a knee and a fist may be, in body
/// heights, for the flesh round it to rest on the floor and bear weight: the
/// shin's flesh round the knee and the fist's are about 6 and 5 cm thick
/// (`profile.rs`).
const KNEE_ON_FLOOR: f64 = 0.045;
const FIST_ON_FLOOR: f64 = 0.040;

/// How much of its flesh's thickness the floor leaves under the bone of a
/// knee and a fist it bears, in body heights: about half, as a heel's pad
/// keeps (`fighter.rs`, `HEEL_PAD_LOADED`), of the shin's 6 cm round the knee
/// and the fist's 5 cm. A fist whose bones are whole is held up sooner, by
/// their outline (`shaped_bones.rs`), its knuckles 0.021 up resting on
/// them; this holds up a fist whose hand is broken, its bone a rod in its
/// flesh again. And the most the floor holds either up with, in body
/// weights.
const KNEE_PAD: f64 = 0.019;
const FIST_PAD: f64 = 0.015;
const SUPPORT_HOLDS: f64 = 2.0;
/// How firmly, in hertz on a leg's weight, and that weight, in kilograms: about a
/// sixth of the body (de Leva 1996: thigh 14.2%, shin 4.3%, foot 1.4% of a man's mass).
const SUPPORT_HERTZ: f64 = 15.0;
const LEG_MASS_KG: f64 = 0.199 * tissue::BODY_MASS_KG;

/// A side-view fighter off its feet (`Mover::down`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Down {
    /// Seconds since it went down.
    age: f64,
    /// Seconds after going down that it comes to, its muscles limp until
    /// then: knocked out, or resting them after a try at getting up that got
    /// it nowhere (`wakes`). None for one that fell and was never limp.
    limp_until: Option<f64>,
    /// Seconds since its muscles began coming back, or since it fell; none
    /// while it lies limp.
    awake: Option<f64>,
    /// Seconds it has been on its feet without a break, its chest still bent
    /// over (`is_up`).
    on_feet: f64,
}

impl Down {
    /// Knocked out, to lie limp for `limp_for` seconds.
    pub(super) fn knocked_out(limp_for: f64) -> Self {
        Self {
            limp_until: Some(limp_for),
            ..Self::fell()
        }
    }

    /// Fallen: leaning past where it could catch itself, or its hips sunk to
    /// the floor.
    pub(super) fn fell() -> Self {
        Self {
            age: 0.0,
            limp_until: None,
            awake: None,
            on_feet: 0.0,
        }
    }

    /// Whether it lies limp, knocked out and not yet come to.
    pub(super) fn limp_now(&self) -> bool {
        self.limp_until.is_some_and(|until| self.age < until)
    }

    /// Knocked out, it comes to now, or once it has lain there for [`ROUSED_SECONDS`].
    fn roused(&mut self) {
        let now = self.age.max(ROUSED_SECONDS);
        self.limp_until = self.limp_until.map(|until| until.min(now));
    }

    /// It has been down `dt` seconds more: a fallen fighter moves at once, as
    /// a person falling does, and a knocked-out one's muscles come back once
    /// it comes to (`strength`). Not up after `PATIENCE_SECONDS`, it lies limp
    /// a moment and begins again.
    pub(super) fn wakes(&mut self, dt: f64) {
        self.age += dt;
        if self.limp_now() {
            return;
        }
        let awake = self.awake.map_or(0.0, |awake| awake + dt);
        self.awake = Some(awake);
        if awake >= PATIENCE_SECONDS {
            self.limp_until = Some(self.age + REST_SECONDS);
            self.awake = None;
            self.on_feet = 0.0;
        }
    }

    /// Whether it is up again after `dt` seconds more with its hips
    /// `hips_below` body heights below the stance's, its chest leaning `lean`
    /// radians from upright, and its lowest part but its shins and feet
    /// `clear` body heights over the floor.
    pub(super) fn is_up(&mut self, hips_below: f64, lean: f64, clear: f64, dt: f64) -> bool {
        let hips_stand = hips_below < UP_HIPS;
        self.on_feet = if (hips_stand || clear > FEET_CLEAR) && lean < FEET_LEAN {
            self.on_feet + dt
        } else {
            0.0
        };
        (hips_stand && lean < UP_LEAN) || self.on_feet >= FEET_SECONDS
    }

    /// Whether it is getting up: its muscles are its own again.
    pub(super) fn getting_up(&self) -> bool {
        self.awake.is_some()
    }

    /// How strong its muscles are now, from 0, limp, to 1: a knocked-out
    /// fighter's come back as it comes to, as BombSquad's stand spring
    /// follows its balance, one less the fourth power of what is still to
    /// come; a fallen one's hold as they are.
    pub(super) fn strength(&self) -> f64 {
        if self.limp_until.is_none() {
            return 1.0;
        }
        self.awake.map_or(0.0, |awake| {
            let back = (awake / COME_TO_SECONDS).clamp(0.0, 1.0);
            let left = (1.0 - back) * (1.0 - back);
            1.0 - left * left
        })
    }

    /// What it is doing, in words, for the tools that print it.
    #[cfg(test)]
    pub(super) fn describe(&self) -> String {
        let how = if self.limp_until.is_some() {
            "knocked out"
        } else {
            "fallen"
        };
        let now = if self.limp_now() {
            "limp"
        } else {
            "getting up"
        };
        format!(
            "{how}, down {:.2} s, {now}, strength {:.2}",
            self.age,
            self.strength()
        )
    }
}

/// What bears a fighter getting up on the floor besides its feet, as the
/// substep began.
#[derive(Clone, Debug)]
pub(super) struct Rests {
    /// Its knees and fists resting there.
    supports: Vec<Support>,
}

/// A knee or a fist of a fighter getting up that rests on the floor.
#[derive(Clone, Debug)]
struct Support {
    /// The bone and its flesh: the shin, borne at its knee's end, or the
    /// hand, borne at its knuckles'.
    piece: BonePiece,
    /// The bone's end the floor bears: its `b` end, or else its `a` end; and
    /// how far down the window it sinks, its flesh pressed under it.
    end_b: bool,
    level: f64,
    /// All the floor has given it so far this substep.
    given: f64,
}

impl World {
    /// How strong side-view fighter `body`'s muscles are now, from 0 to 1:
    /// less than 1 only while they come back after a knockout (`Down`).
    pub(super) fn muscle_strength(&self, body: usize) -> f64 {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.down.as_ref())
            .map_or(1.0, Down::strength)
    }

    /// Brings side-view fighter `body` round: one who lies knocked out comes to now, or once he has lain there for
    /// [`ROUSED_SECONDS`]. For a game whose fighters go to their corners between two rounds.
    pub fn rouse(&mut self, body: usize) {
        let mover = self
            .bodies
            .get_mut(body)
            .and_then(|state| state.mover.as_mut());
        if let Some(down) = mover.and_then(|mover| mover.down.as_mut()) {
            down.roused();
        }
    }

    /// How long side-view fighter `body` has been down, in seconds, if it is.
    pub(super) fn down_for(&self, body: usize) -> Option<f64> {
        let mover = self.bodies.get(body)?.mover.as_ref()?;
        mover.down.as_ref().map(|down| down.age)
    }

    /// Whether side-view fighter `body` is getting up off the floor.
    pub(super) fn rising(&self, body: usize) -> bool {
        self.bodies
            .get(body)
            .and_then(|state| state.mover.as_ref())
            .and_then(|mover| mover.down.as_ref())
            .is_some_and(Down::getting_up)
    }

    /// Measures what bears each fighter getting up on the floor as this
    /// substep begins: its knees and its fists resting there, of limbs whose
    /// muscles hold.
    pub(super) fn measure_rests(&mut self) {
        self.rests = (0..self.bodies.len())
            .map(|body| {
                let rig = self.bodies[body].fighter.as_ref()?;
                self.rising(body).then(|| self.rests_of(body, rig))
            })
            .collect();
    }

    fn rests_of(&self, body: usize, rig: &fighter::Rig) -> Rests {
        let near = |at: Vec2, reach: f64| self.floor_y - at.y < reach * rig.height;
        let pressed = |pad: f64| self.floor_y - pad * rig.height;
        let piece = |bone: usize| self.bone_pieces.get(bone).cloned().flatten();
        let mut supports = Vec::new();
        for side in Side::BOTH {
            let s = side.index();
            let (leg, arm) = match side {
                Side::Lead => (Limb::LeftLeg, Limb::LeftArm),
                Side::Rear => (Limb::RightLeg, Limb::RightArm),
            };
            let knee = self.bones[rig.shins[s]].previous_a;
            if !self.limp(body, leg) && near(knee, KNEE_ON_FLOOR) {
                if let Some(piece) = piece(rig.shins[s]) {
                    supports.push(Support {
                        piece,
                        end_b: false,
                        level: pressed(KNEE_PAD),
                        given: 0.0,
                    });
                }
            }
            let knuckles = self.bones[rig.hands[s]].previous_b;
            if !self.limp(body, arm) && near(knuckles, FIST_ON_FLOOR) {
                if let Some(piece) = piece(rig.hands[s]) {
                    supports.push(Support {
                        piece,
                        end_b: true,
                        level: pressed(FIST_PAD),
                        given: 0.0,
                    });
                }
            }
        }
        Rests { supports }
    }

    /// The floor holds up each knee and fist a fighter getting up rests on,
    /// bone and flesh together, wherever its bone sinks below the pressed
    /// flesh under it, and never pulls it down: with nothing under its bone but flesh, a
    /// fist was crushed into the floor and a wound on it opened again.
    pub(super) fn hold_supports_up(&mut self, h: f64) {
        // As firmly as a leg springs back on it, critically damped.
        let leg = LEG_MASS_KG / KG_PER_MASS;
        let omega = 2.0 * PI * SUPPORT_HERTZ;
        let (stiffness, damping) = (leg * omega * omega / 2.0, 2.0 * leg * omega / 2.0);
        let most =
            SUPPORT_HOLDS * tissue::BODY_MASS_KG * self.materials.gravity * self.newtons() * h;
        let mut rests = std::mem::take(&mut self.rests);
        for support in rests
            .iter_mut()
            .flatten()
            .flat_map(|rests| &mut rests.supports)
        {
            let bone = self.bones[support.piece.bone];
            let (place, previous) = if support.end_b {
                (bone.b, bone.previous_b)
            } else {
                (bone.a, bone.previous_a)
            };
            let lever = subtract(previous, support.piece.centre);
            let give = 1.0 / support.piece.mass + lever.x * lever.x / support.piece.inertia;
            let mass = 1.0 / give;
            let speed = (place.y - previous.y) / h;
            let given = support.given;
            let impulse = Softness::of_stiffness(stiffness, damping, mass, h).impulse(
                mass,
                speed,
                previous.y - support.level,
                given,
            );
            support.given = (given + impulse).clamp(-most, 0.0);
            self.push_piece(
                &support.piece,
                lever,
                Vec2 {
                    x: 0.0,
                    y: support.given - given,
                },
                h,
            );
        }
        self.rests = rests;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::many_falls::{fighters_on, with_room, Changed, Judged};
    use super::super::on_all_cores::all_in_order;
    use super::*;

    /// A fighter getting up is up at once when it stands upright, and bent
    /// over on its feet, or with them so wide apart that its hips are low,
    /// only after a second there without a break: one the AI held so was
    /// counted out on its feet (2026-12-20), and in a fight without a count
    /// it stood so for good (2026-12-22).
    #[test]
    fn a_fighter_bent_over_on_its_feet_is_up_after_a_second() {
        let dt = 1.0 / 60.0;
        assert!(Down::fell().is_up(0.02, 0.3, 0.2, dt));
        assert!(!Down::fell().is_up(0.10, 0.3, 0.2, dt));
        // How many steps it takes with its hips, its chest, and its lowest
        // part as `at` has them on each, if it gets up within three seconds.
        let steps = |at: &dyn Fn(usize) -> (f64, f64, f64)| {
            let mut down = Down::fell();
            (0..180).find(|&step| {
                let (hips_below, lean, clear) = at(step);
                down.is_up(hips_below, lean, clear, dt)
            })
        };
        let bent = steps(&|_| (0.02, 0.8, 0.0)).expect("bent over on its feet, it gets up");
        assert!((58..=61).contains(&bent), "up after {bent} steps");
        let wide = steps(&|_| (0.10, 0.7, 0.2)).expect("its feet wide apart, it gets up");
        assert_eq!(wide, bent);
        // A knee touching down for a moment, it begins again from there.
        let broken = steps(&|step| (0.10, 0.7, if step == 40 { 0.02 } else { 0.2 }));
        assert!(broken.is_some_and(|step| step >= 98), "{broken:?}");
        // Folded over, or on its knees, it never is.
        assert_eq!(steps(&|_| (0.02, 1.05, 0.2)), None);
        assert_eq!(steps(&|_| (0.2, 0.2, 0.02)), None);
    }

    /// A fighter not up again in `PATIENCE_SECONDS` lets its muscles go for
    /// `REST_SECONDS`, and its AI has as long again.
    #[test]
    fn a_try_at_getting_up_that_goes_nowhere_begins_again() {
        let dt = 1.0 / 60.0;
        let mut down = Down::fell();
        let mut limp: Vec<usize> = Vec::new();
        for step in 0..700 {
            down.wakes(dt);
            if down.limp_now() {
                limp.push(step);
                assert_eq!(down.strength(), 0.0, "its muscles held at step {step}");
            }
        }
        let first = (PATIENCE_SECONDS / dt) as usize;
        assert!(limp[0].abs_diff(first) <= 1, "limp from step {}", limp[0]);
        let rest = (REST_SECONDS / dt) as usize;
        let second = limp.iter().position(|&step| step > limp[0] + 2 * rest);
        let second = second.expect("it never gave the second try up");
        assert!(second.abs_diff(rest) <= 1, "limp for {second} steps");
        assert!(limp[second].abs_diff(2 * first + rest) <= 3, "{limp:?}");
        assert_eq!(down.strength(), 1.0);
    }

    /// Knocked out for long, he comes to when he is brought round, but not before he is done falling; and one who
    /// would come to sooner by himself does.
    #[test]
    fn one_who_is_brought_round_comes_to() {
        let dt = 1.0 / 60.0;
        // After how many seconds he comes to, knocked out for `out_for` and brought round from step `from` on.
        let comes_to = |out_for: f64, from: usize| {
            let mut down = Down::knocked_out(out_for);
            let steps = (0..1200).find(|&step| {
                if step >= from {
                    down.roused();
                }
                down.wakes(dt);
                !down.limp_now()
            });
            steps.expect("he never came to") as f64 * dt
        };
        for (out_for, from, asked) in [
            (10.0, 6, ROUSED_SECONDS),
            (10.0, 180, 3.0),
            (0.5, 6, 0.5),
            (4.0, 1200, 4.0),
        ] {
            let got = comes_to(out_for, from);
            assert!(
                (got - asked).abs() < 2.5 * dt,
                "out for {out_for} s and brought round from step {from} on, he came to after {got:.2} s, not {asked}"
            );
        }
    }

    /// A joint of a fighter is asked for the turn within its range,
    /// or for the range's nearer end (`mover::into_range`), and never for one
    /// end and then the other as the turn asked of it passes half a turn
    /// from its stance's: a boxer's rear ankle (its range -1.07 to +0.20 rad
    /// from the stance), getting up with its foot up in the air, was asked
    /// to fold 3.08 rad and then 3.20 (taken the other way round, -3.08),
    /// was aimed past one end and then past the other in one step, and
    /// slipped (`self_harm::print_self_harm`, pairs, seed 9).
    #[test]
    fn a_turn_no_joint_takes_is_asked_as_its_ranges_nearer_end() {
        use super::super::mover::into_range;
        let ankle = (-1.07, 0.20);
        // Within the range, the same way round a whole turn away or not.
        assert!((into_range(-0.5, ankle) + 0.5).abs() < 1e-12);
        assert!((into_range(-0.5 + 2.0 * PI, ankle) + 0.5).abs() < 1e-12);
        // Just past either end: that end.
        assert_eq!(into_range(0.3, ankle), 0.20);
        assert_eq!(into_range(-1.2, ankle), -1.07);
        // Either side of half a turn from the stance: the same end.
        assert_eq!(into_range(3.08, ankle), -1.07);
        assert_eq!(into_range(3.20 - 2.0 * PI, ankle), -1.07);
        // Nearer the high end round the circle: the high end.
        assert_eq!(into_range(2.5, ankle), 0.20);
    }

    /// A joint whose range spans more than half a turn, a shoulder's, is turned
    /// toward its muscles' aim the way round inside its range
    /// (`mover::round_to_range`): a boxer's lead shoulder (its range -2.17 to +1.83
    /// rad) standing at +1.46, aimed at -1.86, has 3.32 rad to turn back through its
    /// range, where taken within a half turn it read as 2.96 the other way, out past
    /// its high end, and its muscles drove the arm into its stop until the shoulder
    /// slipped (`self_harm::print_self_harm`, alone, seeds 6, 32). A turn a little
    /// past an end stays past that end.
    #[test]
    fn a_shoulder_turns_toward_its_aim_inside_its_range() {
        use super::super::mover::round_to_range;
        let shoulder = (-2.17, 1.83);
        let left = round_to_range(1.46, shoulder) - round_to_range(-1.86, shoulder);
        assert!((left - 3.32).abs() < 1e-9, "{left}");
        assert!((round_to_range(1.94, shoulder) - 1.94).abs() < 1e-12);
        assert!((round_to_range(-2.5, shoulder) + 2.5).abs() < 1e-12);
        assert!((round_to_range(-2.5 + 2.0 * PI, shoulder) + 2.5).abs() < 1e-12);
    }

    /// When `judge_shoved_over` shoves a fighter over, in steps from where a fight begins.
    const SHOVED_AT: [usize; 8] = [60, 75, 90, 105, 120, 135, 150, 165];

    /// Judges `a_fighter_shoved_over_gets_up` on the game's body with `changed` laid
    /// over it. How long one lies hangs on the moment it is shoved, above all on its
    /// front: over 208 falls on thirteen sound bodies 1.3 to 7.1 s on its back and 0.8 to
    /// 11.8 on its front, 2.4 and 3.2 on average, and 2.2 to 3.6 over the sixteen falls of
    /// one body (2026-12-28). So each is asked to get up within twenty, and all together
    /// to be soon about it.
    pub(in crate::simulation) fn judge_shoved_over(changed: &Changed) -> Judged {
        let (base, width) = with_room(fighters_on(changed, SIDE_FIGHTER_SPACING));
        let dt = base.materials.fixed_dt;
        let falls: Vec<(usize, i32)> = (SHOVED_AT.into_iter())
            .flat_map(|at| [(at, 200), (at, -200)])
            .collect();
        // How long each was down, and what of its joints and bones gave way.
        let played = all_in_order(falls.len(), |index| {
            let (at, shove) = falls[index];
            let mut world = base.clone();
            let (mut down_at, mut up_at) = (None, None);
            let tell = std::env::var("RP_TELL").is_ok_and(|one| one == format!("{at}:{shove}"));
            for step in 0..at + 1200 {
                let mut input = InputState::default();
                if step == at {
                    input.moves[0] = Some((1, Move::Shoved(shove)));
                }
                world.step(dt, &input, width);
                if tell && step >= at && (step - at) % 12 == 0 {
                    let (rig, frame) = super::super::reading::fighter_of(&world, 1);
                    let own = |at: Vec2| frame.own(at);
                    let (hips, head) = (
                        own(world.bones[rig.pelvis].b),
                        own(world.bones[rig.skull].b),
                    );
                    println!(
                        "  {:.1} s: {}, hips {:.2} up, head {:.2} up and {:+.2} ahead of them; the other {:+.2} ahead, {}, faces {:?}",
                        (step - at) as f64 * dt,
                        if world.fighter_fallen(1) { "down" } else { "up  " },
                        hips.1,
                        head.1,
                        head.0 - hips.0,
                        world.other_ahead(1).unwrap_or(f64::NAN),
                        if world.fighter_fallen(0) { "down" } else { "up" },
                        world.fighter_faces(1)
                    );
                }
                match (down_at, world.fighter_fallen(1)) {
                    (None, true) => down_at = Some(step),
                    (Some(_), true) => up_at = None,
                    (Some(_), false) if up_at.is_none() => up_at = Some(step),
                    // Up, and still a second later.
                    _ if up_at.is_some_and(|up| step >= up + 60) => break,
                    _ => {}
                }
            }
            let hurt = world.stats.broken_bone_joints
                + world.stats.bone_joint_subluxations
                + world.stats.fractured_bones;
            (down_at, up_at, hurt)
        });
        let mut judged = Judged::default();
        let mut lay = Vec::new();
        for ((at, shove), (down_at, up_at, hurt)) in falls.into_iter().zip(played) {
            let named = format!("shoved with {shove} N s at step {at}");
            let seconds = down_at.zip(up_at).map(|(down, up)| (up - down) as f64 * dt);
            judged.fall(format!("{named}: down at {down_at:?}, for {seconds:.1?} s"));
            judged.ask(seconds.is_some(), || {
                format!("{named}, it went down on step {down_at:?} and got up on {up_at:?}")
            });
            judged.ask(hurt == 0, || {
                format!("{named}, {hurt} joints or bones gave way")
            });
            lay.extend(seconds);
        }
        let mean = lay.iter().sum::<f64>() / lay.len() as f64;
        judged.number(mean < 4.5, format!("down for {mean:.1} s on average"));
        judged
    }

    /// A fighter shoved over backward, or forward, with room behind it, gets up again
    /// within a few seconds and stays up, with no joint out and no bone broken.
    #[test]
    fn a_fighter_shoved_over_gets_up() {
        judge_shoved_over(&[]).settle();
    }
}
