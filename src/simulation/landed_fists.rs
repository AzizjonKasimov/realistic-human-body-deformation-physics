//! What a fist that lands and what it struck do to each other, from the touch
//! until the punch is over.
//!
//! A fist comes in at 5 to 9 metres a second and goes up to 4 cm in a substep,
//! so where it is found to touch the skin (`World::sweep_to_a_touch`) it has
//! gone on into what it touched. In turn:
//! - It is stopped at the skin within the substep it touches it in
//!   (`World::stop_fists_at_the_skin`).
//! - Its blow passes to the bone under that skin over the 8 ms after
//!   (`World::land_fist_blows`). Meanwhile the fist goes on with the place it
//!   struck and no faster (`World::hold_landed_fists`), and its arm is kept off
//!   the skull without pushing it (`clash.rs`): the blow is the hit, and one hit
//!   counts once.
//! - From then on the arm and the head press on each other as limbs do, each with
//!   all that it is jointed to (`clash.rs`), until the arm is back clear of it: the
//!   arm behind the fist pushes the head on as far as it drives.
//!
//! What stops the fist is borne by its arm through the joints, and what the blow
//! gives beyond that comes from the chest behind the arm (`World::settle_blow`):
//! the two are one push, so the fighter gives up what its blow gives, no more and
//! no less.
//!
//! Until 2026-12-27 the hand took the whole push of its blow, and from then on the
//! arm met the struck skull no more. A hand of half a kilogram, with 1.6 behind
//! its blow, was flung off the head, and its arm drove it back into a head it no
//! longer met: of 100 punches on a head 14 went 3 cm or more into the skull and 8
//! on through it, while the head stood almost still (`print_fists_in_heads`).
//! "Sometimes there is an impact, but after that the hand goes through the head,
//! and it feels really like the punch is really softened so much" (the user).

use super::mover::{aimed_part, side_of, Sweep};
use super::sides::BonePiece;
use super::soft::KG_PER_MASS;
use super::tools::Spared;
use super::*;
use crate::profile::Side;

/// How long a fist's push on what it struck lasts, in seconds, rising and
/// falling as half a sine wave (`World::land_fist_blows`): a punch's force
/// on a head spikes over about 8 to 10 ms (80 g blows over about 8 ms; 10 ms
/// in models of punch force), though the fist stays against it longer.
/// Passed on evenly over the 30 ms the fist stays in contact, a cross gave
/// the head the speed Walilko, Viano and Bir (2005) measured (2.9 m/s) but
/// spun it at 768 rad/s^2 and threw it at 10 g, where Olympic boxers'
/// straight punches spun a dummy's head at 6,343 and threw it at 58.
const BLOW_SECONDS: f64 = 0.008;

/// How far past its touch a fist that lands goes on into the skin, in metres:
/// as far as the flesh over a face gives before bone meets bone, 60% of its 6
/// to 14 mm (`shaped_bones::FLESH_GIVES`).
const SKIN_GIVES_METRES: f64 = 0.006;

/// How many times the skeletons are solved again to stop the fists that touch
/// (`Brake`).
const STOPPING_PASSES: usize = 3;

/// The least a piece gives with all that is jointed to it, as a share of what it
/// gives alone (`Brake`).
const GIVES_LEAST: f64 = 0.1;

/// A push that brings a piece to the speed of what it met, found pass by pass.
/// All that is jointed to the piece bears it too, so how readily the piece gives
/// is not known beforehand: it is taken to give as it would alone at first, which
/// stops it only in part, and then as it answered the pass before.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Brake {
    /// The push so far, in the engine's units of momentum.
    given: f64,
    /// How much too fast it went as the last pass began, and what that pass gave.
    last: Option<(f64, f64)>,
}

impl Brake {
    /// What this pass adds to the push for a piece that goes `closing` too fast,
    /// which gives `alone` for each unit of push by itself; the whole push is never a
    /// pull.
    fn press(&mut self, closing: f64, alone: f64) -> f64 {
        let gives = match self.last {
            Some((was, gave)) if gave.abs() > EPSILON => {
                ((was - closing) / gave).clamp(GIVES_LEAST * alone, alone)
            }
            _ => alone,
        };
        let given = (self.given + closing / gives).max(0.0);
        let adds = given - self.given;
        self.given = given;
        self.last = Some((closing, adds));
        adds
    }
}

/// How readily `piece` moves along `way` where `lever` from its middle is pushed
/// that way: one over its mass there.
fn gives_alone(piece: &BonePiece, lever: Vec2, way: Vec2) -> f64 {
    let arm = cross(lever, way);
    1.0 / piece.mass + arm * arm / piece.inertia
}

/// A fist a fighter has landed, while its blow passes to what it landed on
/// (`World::land_fist_blows`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FistBlow {
    /// The fighter that threw it, the side of its punching arm, and that
    /// arm's hand, whose knuckles the push acts at.
    body: usize,
    side: Side,
    hand: usize,
    /// Where its knuckles landed, the way the fist was going, and how fast,
    /// in pixels a second.
    at: Vec2,
    way: Vec2,
    speed: f64,
    /// The weight behind the fist, in the engine's unit of mass.
    mass: f64,
    /// What the fist passes without touching.
    spares: Spared,
    /// The bone under the skin the fist touched (`World::fist_touch`), which
    /// its blow goes to and to no other.
    touched: usize,
    /// Once the pieces that bone moves are measured: the momentum the fist
    /// passes on, and how long it has been passing it.
    passing: Option<(f64, f64)>,
    /// What has stopped the fist so far, along its way, and what holds it on what
    /// it struck over the substep under way (`World::hold_landed_fists`).
    stopped: f64,
    hold: Brake,
}

impl FistBlow {
    /// The blow of the fist that touched in `sweep`, over a substep `h` long,
    /// which passes what `spares` holds.
    pub(super) fn of(sweep: &Sweep, spares: Spared, h: f64) -> Self {
        Self {
            body: sweep.body,
            side: sweep.side,
            hand: sweep.hand,
            at: sweep.at,
            way: sweep.way(),
            speed: sweep.speed(h),
            mass: sweep.weight,
            spares,
            touched: sweep.bone,
            passing: None,
            stopped: sweep.stopped,
            hold: Brake::default(),
        }
    }

    /// Whether `bone` is of the arm that threw it.
    fn is_of(&self, bone: &BoneSegment) -> bool {
        bone.body as usize == self.body && side_of(bone.limb) == Some(self.side)
    }
}

/// How a landed fist met what it struck (`World::measure_fist_blow`), in the
/// engine's units: the momentum passed on to the pieces the struck bone
/// moves; and for the read-outs (`print_blow_ledger`), that bone, the weight
/// behind the fist, how fast the two closed, how far the blow's line passes
/// from those pieces' middle, the fist's way, and how hard the pieces are to
/// turn.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BlowMet {
    pub(super) struck: usize,
    pub(super) impulse: f64,
    pub(super) weight: f64,
    pub(super) closing: f64,
    pub(super) lever: f64,
    pub(super) heading: Vec2,
    pub(super) inertia: f64,
}

impl World {
    /// How fast `place` goes as part of bone `bone`, in pixels a second, over the
    /// substep `h` long under way.
    pub(super) fn speed_at(&self, bone: usize, place: Vec2, h: f64) -> Vec2 {
        let bone = self.bones[bone];
        let (speed_a, speed_b) = (
            scale(subtract(bone.a, bone.previous_a), 1.0 / h),
            scale(subtract(bone.b, bone.previous_b), 1.0 / h),
        );
        let along = subtract(bone.previous_b, bone.previous_a);
        let spin = cross(along, subtract(speed_b, speed_a)) / dot(along, along).max(EPSILON);
        add(
            speed_a,
            scale(soft::perpendicular(subtract(place, bone.previous_a)), spin),
        )
    }

    /// How fast the knuckles of hand `hand` close along `way` on the place of bone
    /// `struck` they are at, in pixels a second, over the substep `h` long.
    fn fist_closes(&self, hand: usize, struck: usize, way: Vec2, h: f64) -> f64 {
        let at = self.bones[hand].previous_b;
        dot(
            subtract(self.speed_at(hand, at, h), self.speed_at(struck, at, h)),
            way,
        )
    }

    /// Finds each fighter's fist on its way out that touches the other fighter's
    /// skin in the substep `h` long just solved, before the skeletons end it, and
    /// stops it there: it goes on past the touch only as far as the flesh gives
    /// (`SKIN_GIVES_METRES`), its arm stopped behind it as the skeletons are
    /// solved again. How it came is kept for its landing (`World::land_strikes`).
    /// Left to go on until the next substep, a fist at 9 m/s was 3 cm into the
    /// face before anything held it, which the slow motion of a hard hit shows.
    pub(super) fn stop_fists_at_the_skin(&mut self, h: f64) {
        let mut sweeps: Vec<Sweep> = (0..self.bodies.len())
            .filter_map(|body| self.sweep_to_a_touch(body, h))
            .collect();
        let gives = SKIN_GIVES_METRES * 1000.0 / self.mm_per_px() / h;
        // Those that go on too far: the hand's piece, how fast the fist may still
        // close on what it touched, and what stops it.
        let mut stopping: Vec<Option<(BonePiece, f64, Brake)>> = sweeps
            .iter()
            .map(|sweep| {
                if self.landed_arms_pass() {
                    return None;
                }
                let hand = self.bone_pieces.get(sweep.hand)?.clone()?;
                let came = self.fist_closes(sweep.hand, sweep.bone, sweep.way(), h);
                let may = came * sweep.touched_at + gives;
                (came > may).then_some((hand, may, Brake::default()))
            })
            .collect();
        if stopping.iter().any(Option::is_some) {
            for _ in 0..STOPPING_PASSES {
                for (sweep, stop) in sweeps.iter().zip(&mut stopping) {
                    let Some((hand, may, brake)) = stop else {
                        continue;
                    };
                    let way = sweep.way();
                    let closing = self.fist_closes(sweep.hand, sweep.bone, way, h) - *may;
                    let lever = subtract(self.bones[sweep.hand].previous_b, hand.centre);
                    let push = brake.press(closing, gives_alone(hand, lever, way));
                    self.push_piece(hand, lever, scale(way, -push), h);
                }
                self.solve_skeletons(h);
            }
        }
        for (sweep, stop) in sweeps.iter_mut().zip(stopping) {
            if let Some((_, _, brake)) = stop {
                sweep.stopped = brake.given;
            }
        }
        self.fist_sweeps = sweeps;
    }

    /// How much momentum the blow `blow` has to pass on, as the substep `h`
    /// long begins: what leaves the fist and the bone under the skin it
    /// touched, with that bone's flesh as one piece (`sides.rs`), going on
    /// together along the fist's way. None if that bone cannot take it, or
    /// already goes that way as fast.
    fn measure_fist_blow(&self, blow: &FistBlow, h: f64) -> Option<BlowMet> {
        let bone = self.bones[blow.touched];
        if bone.body as usize == blow.body
            || (blow.spares).holds(
                bone.body,
                bone.sheet,
                aimed_part(blow.touched, &self.bones, &self.bodies),
            )
            || bone.pinned
            || bone.splinter
            || bone.flesh <= 0.0
        {
            return None;
        }
        let piece = self.bone_pieces.get(blow.touched)?.as_ref()?;
        // How fast the struck place is already moving the fist's way.
        let closing = blow.speed - dot(self.speed_at(blow.touched, blow.at, h), blow.way);
        // How hard the piece is to move at that place, that way.
        let lever = subtract(blow.at, piece.centre);
        let impulse = closing.max(0.0) / (1.0 / blow.mass + gives_alone(piece, lever, blow.way));
        (impulse > 0.0).then_some(BlowMet {
            struck: blow.touched,
            weight: blow.mass,
            closing,
            impulse,
            lever: cross(lever, blow.way),
            heading: blow.way,
            inertia: piece.inertia,
        })
    }

    /// What a fist's blow does to an arm that stopped it (`World::strike_arm`), or to a belly or a chest (`World::strike_body`): the
    /// energy that the two lose as they go on together. Below the belt it does nothing, as a kick's (`kicks::BELOW_THE_BELT`).
    fn hurt_by_a_fist(&mut self, met: BlowMet) {
        let bone = self.bones[met.struck];
        let body = bone.body as usize;
        let metres = self.mm_per_px() * 0.001;
        let joules = 0.5 * met.impulse * met.closing * KG_PER_MASS * metres * metres;
        if let Some(side) = side_of(bone.limb).filter(|_| self.of_a_guard(&bone)) {
            self.strike_arm(body, side, joules);
        } else if self.part_of_fighter(body, met.struck) == Struck::Body
            && !self.below_the_belt(body, met.struck)
        {
            self.strike_body(body, joules, true);
        }
    }

    /// Each fist a fighter has landed gives what it landed on, the bone under
    /// the skin it touched with its flesh as one piece (`sides.rs`), what takes
    /// the two to go on together along the fist's way, as two bodies that meet
    /// and do not bounce do, the fist counting as the weight its arm puts behind
    /// it (`weight_behind_fist`). The fist's own landing (`land_fist`) bruises,
    /// splits, and breaks what it strikes and dents the flesh under the
    /// knuckles; this moves it. It passes as a punch's force does, rising and
    /// falling as half a sine wave over `BLOW_SECONDS`: given all at once, in
    /// one substep, it moved the head off faster than the flesh between head and
    /// neck could follow, and split the skin there; given evenly over the 30 ms
    /// the fist stays in contact, it jolted the head eight times more gently than
    /// a punch does. `h` is the substep it happens in.
    pub(super) fn land_fist_blows(&mut self, h: f64) {
        if self.fist_blows.is_empty() {
            return;
        }
        let mut blows = std::mem::take(&mut self.fist_blows);
        // All that begin are measured before any passes, so that neither of two
        // fists that land together is first.
        for blow in &mut blows {
            if blow.passing.is_some() {
                continue;
            }
            if let Some(met) = self.measure_fist_blow(blow, h) {
                blow.passing = Some((met.impulse, 0.0));
                self.hurt_by_a_fist(met);
                #[cfg(test)]
                self.blows_met.push((blow.body, met));
            }
        }
        blows.retain_mut(|blow| {
            let Some((total, age)) = blow.passing else {
                return false;
            };
            if age >= BLOW_SECONDS {
                self.settle_blow(blow, total, h);
                return false;
            }
            // The share of the push that falls in this substep.
            let passed = |t: f64| 0.5 * (1.0 - libm::cos(PI * (t / BLOW_SECONDS).clamp(0.0, 1.0)));
            let push = scale(blow.way, total * (passed(age + h) - passed(age)));
            blow.passing = Some((total, age + h));
            // Where the knuckles are now.
            let at = self
                .bones
                .get(blow.hand)
                .map_or(blow.at, |hand| hand.previous_b);
            if let Some(piece) = self.bone_pieces.get(blow.touched).cloned().flatten() {
                self.push_piece(&piece, subtract(at, piece.centre), push, h);
            }
            if self.landed_arms_pass() {
                if let Some(hand) = self.bone_pieces.get(blow.hand).cloned().flatten() {
                    self.push_piece(&hand, subtract(at, hand.centre), scale(push, -1.0), h);
                }
            }
            true
        });
        self.fist_blows = blows;
    }

    /// Holds each fist whose blow is passing on the place it struck: it goes on
    /// with it along the punch and no faster, its arm stopped behind it through its
    /// joints. A pass of the substep `h` long; what the `first` meets has not been
    /// solved with the arm yet, and so tells nothing of how the arm answers.
    pub(super) fn hold_landed_fists(&mut self, h: f64, first: bool) {
        if self.fist_blows.is_empty() || self.landed_arms_pass() {
            return;
        }
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            if blow.passing.is_none() {
                continue;
            }
            let Some(hand) = self.bone_pieces.get(blow.hand).cloned().flatten() else {
                continue;
            };
            let closing = self.fist_closes(blow.hand, blow.touched, blow.way, h);
            let lever = subtract(self.bones[blow.hand].previous_b, hand.centre);
            let push = blow
                .hold
                .press(closing, gives_alone(&hand, lever, blow.way));
            if first {
                blow.hold.last = None;
            }
            self.push_piece(&hand, lever, scale(blow.way, -push), h);
        }
        self.fist_blows = blows;
    }

    /// Notes what stopped each fist whose blow is passing over the substep just
    /// solved: what held it, and what kept its arm off the skull (`clash.rs`).
    pub(super) fn note_what_stopped_fists(&mut self) {
        if self.fist_blows.is_empty() {
            return;
        }
        let kept_off = self.arms_kept_off_skulls();
        let mut blows = std::mem::take(&mut self.fist_blows);
        for blow in &mut blows {
            blow.stopped += std::mem::take(&mut blow.hold).given;
            for &(bone, push) in &kept_off {
                if blow.is_of(&self.bones[bone]) {
                    blow.stopped -= dot(push, blow.way);
                }
            }
        }
        self.fist_blows = blows;
    }

    /// The blow `blow` has passed, `total` in all: what it gave beyond what stopped
    /// its fist comes from the chest behind the arm, over the substep `h` long, and
    /// what stopped the fist beyond what it gave goes back there. Taken from the
    /// hand, it flung the fist back off what it had struck.
    fn settle_blow(&mut self, blow: &FistBlow, total: f64, h: f64) {
        if self.landed_arms_pass() {
            return;
        }
        #[cfg(test)]
        self.blows_settled.push((total, blow.stopped));
        let chest = (self.bodies.get(blow.body))
            .and_then(|state| state.fighter.as_ref())
            .and_then(|rig| self.bone_pieces.get(rig.thoracic).cloned().flatten());
        if let Some(chest) = chest {
            let left = scale(blow.way, blow.stopped - total);
            self.push_piece(&chest, Vec2::default(), left, h);
        }
    }

    /// Whether `bone` is of an arm whose blow is still passing to what it hit.
    pub(super) fn blow_passes(&self, bone: &BoneSegment) -> bool {
        (self.fist_blows.iter()).any(|blow| blow.passing.is_some() && blow.is_of(bone))
    }

    /// Whether the fault of before 2026-12-27 is put back, for the tests that hold
    /// it away: the hand takes the whole push of its blow, and a landed arm meets the
    /// head it struck no more. Never outside them.
    pub(super) fn landed_arms_pass(&self) -> bool {
        #[cfg(test)]
        return self.landed_arms_pass;
        #[cfg(not(test))]
        false
    }

    /// A blow with no fist behind it, for the read-outs (`print_head_impulse`):
    /// `momentum`, in the engine's units, passed to the piece bone `bone`
    /// moves at `at` along `heading`, as `land_fist_blows` passes a fist's,
    /// from the next substep on, and taken from no arm.
    #[cfg(test)]
    pub(super) fn give_test_blow(&mut self, bone: usize, at: Vec2, heading: Vec2, momentum: f64) {
        self.fist_blows.push(FistBlow {
            body: usize::MAX,
            side: Side::Rear,
            hand: usize::MAX,
            at,
            way: heading,
            speed: 0.0,
            mass: 0.0,
            spares: Spared::default(),
            touched: bone,
            passing: Some((momentum, 0.0)),
            stopped: 0.0,
            hold: Brake::default(),
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::many_falls::{Changed, Judged};
    use super::*;
    use crate::scenarios::SCENARIO_WIDTH;
    use crate::simulation::side_fights::RandomMoves;

    /// Plays random fight `seed` until skin on an arm tears, or for `most` steps, with
    /// the fault of before 2026-12-27 put back (`World::landed_arms_pass`) or not: the
    /// step it stopped at and how many fibers of the arms' skin are torn.
    fn arm_skin_torn(fault: bool, seed: u64, most: usize) -> (usize, usize) {
        let mut world = many_falls::fighters_on(&[], SIDE_FIGHTER_SPACING);
        world.landed_arms_pass = fault;
        let mut moves = RandomMoves::new(seed);
        let dt = world.materials.fixed_dt;
        for step in 1..=most {
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, SCENARIO_WIDTH);
            let of_an_arm = |spring: &&Spring| {
                let sheet = world.points[spring.a].sheet;
                spring.layer == TissueLayer::Skin && fighter::arm_of_sheet(sheet).is_some()
            };
            let torn = (world.springs.iter().filter(of_an_arm))
                .filter(|spring| spring.broken)
                .count();
            if torn > 0 {
                return (step, torn);
            }
        }
        (most, 0)
    }

    /// Prints the random fights, of `RP_SEEDS=FROM-TO` (1 to 120 if not), whose arms' skin
    /// tears soonest with a landed arm that passes the skull it struck, and whether it does
    /// with one that stays on it: `an_arm_on_a_head_keeps_its_skin` plays the first five.
    #[test]
    #[ignore = "finds that test's fights; run with --ignored --nocapture"]
    fn print_arms_torn_on_heads() {
        const MOST: usize = 260;
        let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 120u64), |text| {
            let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
            (from.parse().expect("a seed"), to.parse().expect("a seed"))
        });
        let seeds: Vec<u64> = (from..=to).collect();
        let mut found: Vec<(usize, usize, u64)> =
            on_all_cores::all_in_order(seeds.len(), |at| arm_skin_torn(true, seeds[at], MOST))
                .into_iter()
                .zip(&seeds)
                .filter(|((_, torn), _)| *torn > 0)
                .map(|((step, torn), &seed)| (step, torn, seed))
                .collect();
        found.sort_unstable();
        found.truncate(10);
        let held = on_all_cores::all_in_order(found.len(), |index| {
            let (step, _, seed) = found[index];
            arm_skin_torn(false, seed, step + 6)
        });
        for ((step, torn, seed), (at, still)) in found.into_iter().zip(held) {
            let with = if still > 0 {
                format!("{still} at step {at}")
            } else {
                "none".into()
            };
            println!(
                "fight {seed}: {torn} fibers torn at step {step}; on the head, {with}: ({seed}, {})",
                step + 4
            );
        }
    }

    /// The arm of a punch that has landed on a head keeps its skin: in the random fights
    /// whose arms' skin tore soonest with a landed arm that met the struck skull no more,
    /// its fist going on while the skins still met, none tears behind a fist, where some
    /// tears in each with that fault put back.
    ///
    /// Which fights those are hangs on the body: after a change to it,
    /// `print_arms_torn_on_heads` finds them anew.
    #[test]
    fn an_arm_on_a_head_keeps_its_skin() {
        const FIGHTS: [(u64, usize); 5] =
            [(43, 104), (538, 110), (490, 114), (520, 119), (148, 125)];
        let torn = |fault: bool| -> Vec<usize> {
            on_all_cores::all_in_order(FIGHTS.len(), |index| {
                let (seed, steps) = FIGHTS[index];
                arm_skin_torn(fault, seed, steps).1
            })
        };
        assert_eq!(torn(false), [0; FIGHTS.len()]);
        let with = torn(true);
        assert!(
            with.iter().all(|&torn| torn > 0),
            "with the fault, {with:?} torn"
        );
    }

    /// The arm of a punch that has landed is in the way of the head it is on until it has
    /// come back clear of it, though the punch is over, as another thrown has it at once.
    /// Out of the way as soon as it was over, a fist still on a chin was pulled back
    /// through the head, up to 5 cm deep (2026-12-27).
    #[test]
    fn a_landed_arm_stays_in_the_way_until_it_is_clear() {
        let held: Vec<usize> = on_all_cores::all_in_order(6, |at| {
            let mut world = many_falls::fighters_on(&unhurt(&[]), 0.50 + 0.02 * at as f64);
            let dt = world.materials.fixed_dt;
            let mut held = Vec::new();
            for step in 0..300 {
                let mut input = InputState::default();
                if step % 45 == 30 {
                    let cross = step % 90 != 30;
                    input.moves[0] = Some((0, if cross { Move::Cross } else { Move::Jab }));
                }
                world.step(dt, &input, SCENARIO_WIDTH);
                let landed = (world.landed_punches().iter())
                    .find(|punch| punch.by == 0 && punch.struck == Struck::Head);
                if let Some(punch) = landed {
                    let side =
                        [Side::Lead, Side::Rear][usize::from(punch.kind == PunchKind::Cross)];
                    held.push(steps_held_after_the_punch(world.clone(), side));
                }
            }
            held
        })
        .into_iter()
        .flatten()
        .collect();
        assert!(
            held.len() >= 10 && held.iter().filter(|&&steps| steps > 0).count() >= 5,
            "steps each landed fist was in the way of the head after its punch was over: {held:?}"
        );
    }

    /// Ends the punch fighter 0 has landed with its arm on `side`, and plays on with no key
    /// pressed until that arm may pass the other fighter's head again: for how many steps
    /// its hand was on that head, a tenth of their flesh or more pressed in, and met it.
    fn steps_held_after_the_punch(mut world: World, side: Side) -> usize {
        let rig = |body: usize| world.bodies[body].fighter.clone().expect("a fighter");
        let (hand, skull) = (rig(0).hands[side.index()], rig(1).skull);
        let dt = world.materials.fixed_dt;
        (world.bodies[0].mover.as_mut().expect("a mover")).end_punch();
        let mut held = 0;
        for steps in 0..40 {
            let (fist, head) = (world.bones[hand], world.bones[skull]);
            let near = closest_segment_points(fist.a, fist.b, head.a, head.b);
            let back = subtract(near.point_a, near.point_b);
            let on_it = near.distance < 0.9 * (fist.flesh + clash::flesh_toward(&head, back));
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            let passes = world.pass_each_other(hand, skull);
            match passes {
                Some(_) => {
                    assert!(
                        !on_it,
                        "{steps} steps after its punch, on the head: {passes:?}"
                    );
                    return held;
                }
                None => held += usize::from(on_it),
            }
        }
        panic!("the arm never came out of the other fighter's way");
    }

    /// How fast the head of fighter `body` turns at the most over the next `steps` steps
    /// of `world`, with no key pressed, in radians a second.
    fn head_turns_at_most(world: &mut World, body: usize, steps: usize) -> f64 {
        let dt = world.materials.fixed_dt;
        let substeps = world.materials.substeps;
        let mut most = 0.0_f64;
        for _ in 0..steps {
            world.step(dt, &InputState::default(), SCENARIO_WIDTH);
            let spins = world.bodies[body]
                .head
                .recent_spins()
                .expect("a head watched");
            let of_the_step = &spins[spins.len() - substeps..];
            most = of_the_step
                .iter()
                .fold(most, |most, spin| most.max(spin.abs()));
        }
        most
    }

    /// `changed` with no hit dazing or knocking out.
    pub(crate) fn unhurt(changed: &Changed) -> Vec<(String, String)> {
        let laid = [
            "knockout_turn=1000",
            "knockout_spin=100000000",
            "rock_even_odds=1000",
        ]
        .map(|setting| setting.to_string());
        let mut unhurt = changed.to_vec();
        unhurt.extend(crate::parse_settings(&laid).expect("settings"));
        unhurt
    }

    /// Judges `a_hit_turns_the_head_as_its_blow_alone_does` on the game's body with
    /// `changed` laid over it (`many_falls.rs`): each punch that lands on the head of a
    /// fighter standing still, from six distances, beside the same with an arm that meets
    /// the head no more once it has landed.
    pub(crate) fn judge_hits_by_their_blows(changed: &Changed) -> Judged {
        let changed = unhurt(changed);
        let hits: Vec<(f64, f64)> = on_all_cores::all_in_order(6, |at| {
            let mut world = many_falls::fighters_on(&changed, 0.50 + 0.02 * at as f64);
            let dt = world.materials.fixed_dt;
            let mut hits = Vec::new();
            for step in 0..300 {
                let mut input = InputState::default();
                if step % 45 == 30 {
                    let punch = if step % 90 == 30 {
                        Move::Jab
                    } else {
                        Move::Cross
                    };
                    input.moves[0] = Some((0, punch));
                }
                let before = world.clone();
                world.step(dt, &input, SCENARIO_WIDTH);
                let landed = (world.landed_punches().iter())
                    .any(|punch| punch.by == 0 && punch.struck == Struck::Head);
                if landed {
                    let turned = [false, true].map(|fault| {
                        let mut hit = before.clone();
                        hit.landed_arms_pass = fault;
                        head_turns_at_most(&mut hit, 1, 2)
                    });
                    hits.push((turned[0], turned[1]));
                }
            }
            hits
        })
        .into_iter()
        .flatten()
        .collect();
        let sum = |of: fn(&(f64, f64)) -> f64| hits.iter().map(of).sum::<f64>();
        let share = sum(|hit| hit.0) / sum(|hit| hit.1).max(EPSILON);
        let mut judged = Judged::default();
        for (with, alone) in &hits {
            judged.fall(format!(
                "a hit turned the head at {with:.1} rad/s, its blow alone at {alone:.1}"
            ));
        }
        judged.number(
            hits.len() >= 10,
            format!("{} punches landed on the head", hits.len()),
        );
        judged.number(
            (0.88..1.12).contains(&share),
            format!("they turned it {share:.2} times as fast as their blows alone"),
        );
        judged
    }

    /// One hit counts once: a punch that lands turns the head as fast as its blow would with
    /// no arm behind it that met the head. The arm pressing on the head too while the blow
    /// passes, the head turned at 0.73 and 0.86 of that in two hits of fights (2026-12-27),
    /// pushed nearer its middle; and on the joints of 2026-12-16, up to twice as fast.
    #[test]
    fn a_hit_turns_the_head_as_its_blow_alone_does() {
        judge_hits_by_their_blows(&[]).settle();
    }
}
