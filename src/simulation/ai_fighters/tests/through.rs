//! Whether a fist that has landed on a head stays outside it, and pushes it
//! (`cargo test --release --lib print_fists_in_heads -- --ignored --nocapture`,
//! with `RP_AIS`, `RP_SET`, `RP_TRY` and `RP_SEEDS=FROM-TO` as the other
//! read-outs take them). The user, 2026-12-27: "sometimes there is an impact,
//! but after that the hand goes through the head, and it feels really like the
//! punch is really softened so much."
//!
//! Each punch counted on a head in the random fights is followed from its
//! landing until it is over, on the bones: the fist's own outline and the
//! skull's (`World::bone_outline`), which no blow can put inside each other.
//! For each: how much of the fist lay inside the skull at the most, how deep,
//! for how long, and whether its middle went past the skull's; how long the
//! fist stayed on the head, how it bounced off, and how far it threw the head;
//! and, step by step after the landing, how fast the two went on along the
//! punch. Beside these, what a change of how they meet must leave alone: how
//! hard the hit turned the head, and whether the head was hit again after it
//! (one hit counted twice), dazes, knockouts, falls, and torn fibers.
//! `RP_STRUCK=body` follows the punches that land on the chest, the belly or the hips
//! instead. `RP_PUNCH=SEED:STEP` tells one punch, landed on that step of that fight,
//! step by step. `RP_ROWS=1` prints a line for each punch and each fight in
//! place of the sums, for `tools/hits_sum.py`, which adds up the parts of a long
//! run played on several computers and sets variants side by side.

use super::*;
use crate::simulation::knockout::{BLOW_SUBSTEPS, KNOCKOUT_TURN};
use crate::simulation::landed_fists::tests::unhurt;
use crate::simulation::many_falls::{self, Changed, Judged};
use crate::simulation::on_all_cores;
use crate::simulation::shaped_bones::inside;

/// For how many steps after its landing a fist is followed at the most: a
/// second.
const FOLLOWED: usize = 60;
/// The steps after a landing the table tells of.
const TOLD: [usize; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 18, 26];
/// The steps a hit's own turning of the head is measured over
/// (`print_ai_fight_punches`), and those after it a second jolt is looked for in.
const HIT: usize = 3;
const AFTER_IT: usize = 15;
/// How near the skull's bone the fist's is while it is on the face, in
/// centimetres: the flesh over the two and a little more.
const ON_THE_FACE: f64 = 2.0;
/// How deep a fist drawn inside a head is seen as a hand in it, in centimetres: past
/// what the flesh of a face and of knuckles gives.
const SEEN: f64 = 3.0;

/// One step of a fist that has landed on a head.
#[derive(Clone, Copy, Default)]
struct Moment {
    /// How much of the fist's bone lies inside the skull's, from 0 to 1; how
    /// deep its deepest place, in centimetres; and how far apart they are.
    share: f64,
    deep: f64,
    apart: f64,
    /// How deep the fist is drawn inside the head, in centimetres: its skin's
    /// deepest place inside the head's (`fist_seen_in`); and inside the neck and
    /// the trunk below it.
    seen: f64,
    seen_below: f64,
    /// Whether the fist's middle is past the skull's, along the punch.
    past: bool,
    /// How fast the knuckles and the skull's middle go along the punch, in
    /// metres a second, and how far that has gone since the landing, in
    /// centimetres.
    fist: f64,
    head: f64,
    gone: f64,
}

/// A punch counted on a head.
struct Followed {
    seed: u64,
    step: usize,
    by: usize,
    on: usize,
    kind: PunchKind,
    speed: f64,
    way: Vec2,
    /// Where the skull's middle was as the step it landed on began.
    head_from: Vec2,
    moments: Vec<Moment>,
    /// How much the hit changed the head's turning within a blow's time, and
    /// the most it changed again after the hit with no other punch landing, in
    /// radians a second.
    turned: f64,
    again: f64,
    /// The head's turning over the substeps of the step it landed on and the
    /// four after, in radians a second.
    spins: Vec<f64>,
}

/// What a random fight did.
#[derive(Default)]
struct Fight {
    punches: Vec<Followed>,
    /// Times a fighter was dazed by a hit, was knocked out, and went down with
    /// no knockout.
    dazed: u32,
    knocked_out: u32,
    fell: u32,
    /// Fibers torn: the arms' skin, all the skin, and the muscles.
    torn: [u32; 3],
    /// Each blow that passed: all it gave, and what stopped its fist, in newton
    /// seconds.
    blows: Vec<(f64, f64)>,
    /// Each time a hand was drawn `SEEN` or more inside the other fighter's head,
    /// whatever its arm was doing.
    hands_in: Vec<HandIn>,
}

/// A hand drawn inside the other fighter's head for some steps on end.
struct HandIn {
    by: usize,
    hand: usize,
    /// The step it began on and how many it lasted.
    step: usize,
    steps: usize,
    /// How deep it lay at the most, in centimetres, and what its arm did then.
    deepest: f64,
    doing: &'static str,
}

impl Followed {
    fn most(&self, of: impl Fn(&Moment) -> f64) -> f64 {
        self.moments.iter().map(of).fold(0.0, f64::max)
    }

    /// Whether half the fist or more lay in the skull and its middle went on
    /// past the skull's: it went through the head.
    fn through(&self) -> bool {
        self.most(|moment| moment.share) >= 0.5 && self.moments.iter().any(|moment| moment.past)
    }

    /// How fast the fist went back off the head within the hit's own steps, in
    /// metres a second.
    fn bounced(&self) -> f64 {
        let early = self.moments.iter().take(HIT);
        early.map(|moment| -moment.fist).fold(0.0, f64::max)
    }

    /// How far the head had gone along the punch at its furthest, in
    /// centimetres, within a fifth of a second.
    fn thrown(&self) -> f64 {
        let early = self.moments.iter().take(12);
        early.map(|moment| moment.gone).fold(0.0, f64::max)
    }

    fn steps(&self, which: impl Fn(&Moment) -> bool) -> f64 {
        self.moments.iter().filter(|moment| which(moment)).count() as f64
    }
}

fn middle_of(outline: &[Vec2]) -> Vec2 {
    let sum = (outline.iter()).fold(Vec2::default(), |sum, &place| add(sum, place));
    scale(sum, 1.0 / outline.len().max(1) as f64)
}

/// How far `place` is from the line of `outline`.
fn from_the_line(outline: &[Vec2], place: Vec2) -> f64 {
    (0..outline.len())
        .map(|at| distance_to_segment(place, outline[at], outline[(at + 1) % outline.len()]))
        .fold(f64::INFINITY, f64::min)
}

/// How much of the area `fist` encloses lies inside `skull`, from 0 to 1, by a
/// grid of places in it; how deep the deepest place of its outline lies there;
/// and how far apart the two are, nothing once they cross.
fn in_the_skull(fist: &[Vec2], skull: &[Vec2]) -> (f64, f64, f64) {
    const ACROSS: usize = 12;
    let (mut low, mut high) = (fist[0], fist[0]);
    for place in fist {
        low = Vec2 {
            x: low.x.min(place.x),
            y: low.y.min(place.y),
        };
        high = Vec2 {
            x: high.x.max(place.x),
            y: high.y.max(place.y),
        };
    }
    let (mut whole, mut within) = (0usize, 0usize);
    for row in 0..ACROSS {
        for column in 0..ACROSS {
            let share = |at: usize| (at as f64 + 0.5) / ACROSS as f64;
            let at = Vec2 {
                x: low.x + (high.x - low.x) * share(column),
                y: low.y + (high.y - low.y) * share(row),
            };
            if inside(fist, at) {
                whole += 1;
                within += usize::from(inside(skull, at));
            }
        }
    }
    let (mut deep, mut apart) = (0.0_f64, f64::INFINITY);
    for &place in fist {
        let from = from_the_line(skull, place);
        if inside(skull, place) {
            deep = deep.max(from);
        }
        apart = apart.min(from);
    }
    for &place in skull {
        apart = apart.min(from_the_line(fist, place));
    }
    let share = within as f64 / whole.max(1) as f64;
    (share, deep, if deep > 0.0 { 0.0 } else { apart })
}

/// How deep the skin of the fist on `hand` lies inside the other fighter's as both
/// are drawn, in pixels: inside the head's, the skin its skull `skull` carries closed
/// across the neck, and inside the rest of that skin, the neck's and the trunk's. The
/// flesh of the two gives a centimetre or two; what lies deeper is seen as a hand in a
/// head.
fn fist_seen_in(world: &World, hand: usize, skull: usize) -> (f64, f64) {
    let carried_by = |point: usize| world.point_holds[point].posture.bones[0];
    let skin_of = |bone: usize| -> &[usize] {
        let bone = world.bones[bone];
        (world.outlines.iter())
            .map(|outline| outline.points())
            .filter(|points| {
                points.first().is_some_and(|&point| {
                    let point = world.points[point];
                    point.layer == TissueLayer::Skin
                        && (point.body, point.sheet) == (bone.body, bone.sheet)
                })
            })
            .max_by_key(|points| points.len())
            .unwrap_or(&[])
    };
    let place = |point: &usize| world.points[*point].position;
    let body = skin_of(skull);
    let whole: Vec<Vec2> = body.iter().map(place).collect();
    let head: Vec<Vec2> = (body.iter())
        .filter(|&&point| carried_by(point) == skull)
        .map(place)
        .collect();
    if head.len() < 3 {
        return (0.0, 0.0);
    }
    let of_the_head = |edge: usize| {
        carried_by(body[edge]) == skull && carried_by(body[(edge + 1) % body.len()]) == skull
    };
    let edges: Vec<(Vec2, Vec2)> = (0..body.len())
        .filter(|&edge| of_the_head(edge))
        .map(|edge| (whole[edge], whole[(edge + 1) % body.len()]))
        .collect();
    let (mut in_head, mut below) = (0.0_f64, 0.0_f64);
    for point in skin_of(hand)
        .iter()
        .filter(|&&point| carried_by(point) == hand)
    {
        let at = place(point);
        if inside(&head, at) {
            let from = (edges.iter())
                .map(|&(a, b)| distance_to_segment(at, a, b))
                .fold(f64::INFINITY, f64::min);
            in_head = in_head.max(from);
        } else if inside(&whole, at) {
            below = below.max(from_the_line(&whole, at));
        }
    }
    (in_head, below)
}

/// How much the turning `spins`, substep by substep, changes within a blow's
/// time at the most.
fn turned_within_a_blow(spins: &[f64]) -> f64 {
    spins
        .windows(BLOW_SUBSTEPS)
        .map(|part| {
            let highest = part.iter().copied().fold(f64::MIN, f64::max);
            highest - part.iter().copied().fold(f64::MAX, f64::min)
        })
        .fold(0.0, f64::max)
}

/// The part whose punches are followed: the head, or the chest, the belly and the hips
/// (`RP_STRUCK=body`), where what tells a fist that goes on into them is how deep the
/// glove is drawn in the trunk (`Moment::seen_below`).
fn followed_on() -> Struck {
    match std::env::var("RP_STRUCK").as_deref() {
        Ok("body") => Struck::Body,
        Ok(other) => panic!("RP_STRUCK={other}: body, or nothing for the head"),
        Err(_) => Struck::Head,
    }
}

/// Plays random fight `seed` for 20 s and follows every punch counted on a
/// head (`followed_on`).
fn play(seed: u64) -> Fight {
    let world = fighters();
    let steps = (20.0 / world.materials.fixed_dt) as usize;
    let mut moves = RandomMoves::new(seed);
    follow(world, seed, steps, |_| moves.next_step(), |_, _| {})
}

/// Plays `world`'s two fighters for `steps` steps, each told what `moves` says on
/// each, and follows every punch counted on a head, as of fight `seed`. `look` is
/// shown the world after each step.
fn follow(
    mut world: World,
    seed: u64,
    steps: usize,
    mut moves: impl FnMut(usize) -> [Option<Move>; 2],
    mut look: impl FnMut(&World, usize),
) -> Fight {
    let dt = world.materials.fixed_dt;
    let substeps = world.materials.substeps;
    let mut fight = Fight::default();
    let followed = followed_on();
    let harmed_before = harm_so_far(&world);
    // Which of the punches are still under way.
    let mut open: Vec<usize> = Vec::new();
    // Each head's turning, substep by substep, and the steps punches landed on it.
    let mut spins: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut landed_on: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut down = [0, 1].map(|body| world.fighter_fallen(body));
    // Each fighter's hands, the lead one first, and its skull.
    let bones_of = [0, 1].map(|body: usize| {
        let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
        (rig.hands, rig.skull)
    });
    let hand_of = |body: usize, kind: PunchKind| {
        let (hands, _) = bones_of[body];
        hands[usize::from(kind == PunchKind::Cross)]
    };
    for step in 0..steps {
        let mut input = InputState::default();
        for (body, made) in moves(step).into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        // Each fist's way as it comes, and where the heads are, from before it
        // can land.
        let ways = [0, 1].map(|body| {
            [PunchKind::Jab, PunchKind::Cross].map(|kind| {
                let hand = world.bones[hand_of(body, kind)];
                subtract(hand.b, hand.previous_b)
            })
        });
        let heads = [0, 1].map(|body: usize| {
            let skull = world.bones[bones_of[body].1];
            midpoint(skull.a, skull.b)
        });
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        look(&world, step + 1);
        let newton_seconds = crate::simulation::soft::KG_PER_MASS * world.mm_per_px() * 0.001;
        let settled = world.blows_settled.iter();
        (fight.blows).extend(
            settled.map(|&(total, taken)| (total * newton_seconds, taken * newton_seconds)),
        );
        for body in 0..2 {
            match world.bodies[body].head.recent_spins() {
                Some(recent) => spins[body].extend_from_slice(&recent[BLOW_SUBSTEPS - substeps..]),
                None => spins[body].extend(std::iter::repeat(0.0).take(substeps)),
            }
            let fallen = world.fighter_fallen(body);
            if fallen && !down[body] {
                if world.knocked_out(body) {
                    fight.knocked_out += 1;
                } else {
                    fight.fell += 1;
                }
            }
            down[body] = fallen;
        }
        for punch in world.landed_punches() {
            if punch.struck != followed || punch.on > 1 {
                continue;
            }
            landed_on[punch.on].push(step);
            let way = ways[punch.by][usize::from(punch.kind == PunchKind::Cross)];
            open.push(fight.punches.len());
            fight.punches.push(Followed {
                seed,
                step: step + 1,
                by: punch.by,
                on: punch.on,
                kind: punch.kind,
                speed: punch.speed,
                way: normalized(way, Vec2 { x: 1.0, y: 0.0 }),
                head_from: heads[punch.on],
                moments: Vec::new(),
                turned: 0.0,
                again: 0.0,
                spins: Vec::new(),
            });
        }
        let centimetres = world.mm_per_px() / 10.0;
        let to_speed = world.mm_per_px() * 0.001 / dt;
        for by in 0..2 {
            for hand in bones_of[by].0 {
                let seen = fist_seen_in(&world, hand, bones_of[1 - by].1).0 * centimetres;
                if seen < SEEN {
                    continue;
                }
                let limb = world.bones[hand].limb;
                let doing = if world.punch_landed(by, limb) {
                    "landed"
                } else if world.landed_arm(by, limb) {
                    "coming back"
                } else if world.striking(by, limb) {
                    "punching"
                } else {
                    "beside"
                };
                let under_way = (fight.hands_in.iter_mut())
                    .find(|known| known.hand == hand && known.step + known.steps == step + 1);
                match under_way {
                    Some(known) => {
                        known.steps += 1;
                        if seen > known.deepest {
                            (known.deepest, known.doing) = (seen, doing);
                        }
                    }
                    None => fight.hands_in.push(HandIn {
                        by,
                        hand,
                        step: step + 1,
                        steps: 1,
                        deepest: seen,
                        doing,
                    }),
                }
            }
        }
        open.retain(|&at| {
            let punch = &mut fight.punches[at];
            let hand = world.bones[hand_of(punch.by, punch.kind)];
            let skull = world.bones[bones_of[punch.on].1];
            let (fist, head) = (world.bone_outline(&hand), world.bone_outline(&skull));
            if fist.is_empty() || head.is_empty() {
                return false;
            }
            let (share, deep, apart) = in_the_skull(&fist, &head);
            let (seen, seen_below) =
                fist_seen_in(&world, hand_of(punch.by, punch.kind), bones_of[punch.on].1);
            let ahead = dot(subtract(middle_of(&fist), middle_of(&head)), punch.way);
            let along = |from: Vec2, to: Vec2| dot(subtract(to, from), punch.way);
            let now = midpoint(skull.a, skull.b);
            punch.moments.push(Moment {
                share,
                deep: deep * centimetres,
                apart: apart * centimetres,
                seen: seen * centimetres,
                seen_below: seen_below * centimetres,
                past: ahead > 0.0,
                fist: along(hand.previous_b, hand.b) * to_speed,
                head: along(midpoint(skull.previous_a, skull.previous_b), now) * to_speed,
                gone: along(punch.head_from, now) * centimetres,
            });
            // Until its punch is over and it is clear of what it struck.
            let going = world.punch_landed(punch.by, hand.limb);
            let in_it = share > 0.0 || (followed == Struck::Body && seen_below > 0.0);
            (going || in_it) && punch.moments.len() < FOLLOWED
        });
    }
    for punch in &mut fight.punches {
        let at = punch.step - 1;
        let list = &spins[punch.on];
        let of_steps = |from: usize, to: usize| {
            &list[(from * substeps).min(list.len())..(to * substeps).min(list.len())]
        };
        punch.turned = turned_within_a_blow(of_steps(at, at + HIT));
        punch.spins = of_steps(at, at + 5).to_vec();
        // Up to the next punch that lands on this head.
        let next = landed_on[punch.on].iter().find(|&&other| other > at);
        let until = next.map_or(usize::MAX, |&other| other);
        let last = until.clamp(at + HIT, at + HIT + AFTER_IT);
        punch.again = turned_within_a_blow(of_steps(at + HIT, last));
    }
    let (dazed, torn) = harm_so_far(&world);
    fight.dazed = dazed - harmed_before.0;
    fight.torn = std::array::from_fn(|kind| torn[kind] - harmed_before.1[kind]);
    fight
}

/// How many times the two fighters of `world` were dazed so far, and how many fibers are
/// torn: of the arms' skin, of all the skin, and of the muscles.
fn harm_so_far(world: &World) -> (u32, [u32; 3]) {
    let mut torn = [0; 3];
    for spring in world.springs.iter().filter(|spring| spring.broken) {
        let sheet = world.points[spring.a].sheet;
        if spring.layer == TissueLayer::Skin {
            torn[0] += u32::from(crate::simulation::fighter::arm_of_sheet(sheet).is_some());
            torn[1] += 1;
        } else {
            torn[2] += 1;
        }
    }
    ((0..2).map(|body| world.rocked(body).0).sum(), torn)
}

/// The value a share `at` of `values` lie below.
fn at_share(values: &[f64], at: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1);
    (sorted.get((last as f64 * at).round() as usize).copied()).unwrap_or(0.0)
}

/// What pressed each fighter's two arms and the other's head, neck and chest on each
/// other in a step, or why its hand and the other's skull passed each other: a line
/// for each, for the arm of fighter `by` that throws `kind`.
struct Met(Vec<(usize, PunchKind, String)>);

impl Met {
    fn on(world: &World) -> Met {
        let mut lines = Vec::new();
        for by in 0..2 {
            let rig = |body: usize| world.bodies[body].fighter.clone().expect("a fighter");
            let skull = rig(1 - by).skull;
            for (kind, hand) in [PunchKind::Jab, PunchKind::Cross]
                .into_iter()
                .zip(rig(by).hands)
            {
                let limb = format!("of body {by}, {:?})", world.bones[hand].limb);
                let mut say = |line: String| lines.push((by, kind, line));
                let pass = world.pass_each_other(hand, skull);
                say(format!("hand and skull: {}", pass.unwrap_or("meet")));
                for line in world
                    .traced_clashes()
                    .iter()
                    .filter(|line| line.contains(&limb))
                {
                    if line.contains("skull") || line.contains("spine") {
                        say(line.clone());
                    }
                }
            }
        }
        Met(lines)
    }
}

/// Tells the punch of fight `seed` that landed on step `step`, or the one that
/// landed nearest to it, step by step, and what its arm met.
fn tell_punch(seed: u64, step: usize) {
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    // Anything traced has the engine keep what pressed on what.
    world.trace(&[crate::simulation::Traced::Bone(0)]);
    let mut moves = RandomMoves::new(seed);
    let mut met: Vec<Met> = Vec::new();
    let fight = follow(
        world,
        seed,
        step + FOLLOWED + 5,
        |_| moves.next_step(),
        |world, _| met.push(Met::on(world)),
    );
    let punch = (fight.punches.iter())
        .min_by_key(|punch| punch.step.abs_diff(step))
        .expect("a punch counted on a head");
    println!(
        "fight {seed} step {}: the {} fighter's {:?} at {:.1} m/s, going {:.0} degrees up; the head's turning changed by {:.1} rad/s in it, by {:.1} again after it",
        punch.step,
        if punch.by == 0 { "left" } else { "right" },
        punch.kind,
        punch.speed,
        libm::atan2(-punch.way.y, punch.way.x.abs()).to_degrees(),
        punch.turned,
        punch.again
    );
    let spins: Vec<String> = (punch.spins.iter())
        .map(|spin| format!("{spin:+.1}"))
        .collect();
    println!(
        "  the head's turning, substep by substep: {}",
        spins.join(" ")
    );
    println!("  step | ms after | cm in the skull | share of the fist in it | cm apart | fist m/s | head m/s | cm the head has gone | cm seen in the head | and below it");
    for (after, moment) in punch.moments.iter().enumerate() {
        println!(
            "  {:>4} | {:>4.0} | {:>5.1} | {:>4.2} {} | {:>5.1} | {:>6.2} | {:>5.2} | {:>5.1} | {:>5.1} | {:>5.1}",
            punch.step + after,
            after as f64 * dt * 1000.0,
            moment.deep,
            moment.share,
            if moment.past { "past" } else { "    " },
            moment.apart,
            moment.fist,
            moment.head,
            moment.gone,
            moment.seen,
            moment.seen_below
        );
        for (by, kind, line) in &met[punch.step + after - 1].0 {
            if *by == punch.by && *kind == punch.kind {
                println!("         {line}");
            }
        }
    }
}

/// Tells, for the steps of fight `seed` round `step`, each hand that is near the other
/// fighter's head: how deep it is drawn in it, what its arm does, and what presses the
/// two apart or why nothing does.
fn tell_hands(seed: u64, step: usize) {
    const ROUND_IT: usize = 9;
    let mut world = fighters();
    world.trace(&[crate::simulation::Traced::Bone(0)]);
    let mut moves = RandomMoves::new(seed);
    println!("fight {seed} round step {step}");
    follow(
        world,
        seed,
        step + ROUND_IT,
        |_| moves.next_step(),
        |world, now| {
            if now + ROUND_IT < step {
                return;
            }
            let met = Met::on(world);
            let centimetres = world.mm_per_px() / 10.0;
            for by in 0..2 {
                let rig = |body: usize| world.bodies[body].fighter.clone().expect("a fighter");
                for (kind, hand) in [PunchKind::Jab, PunchKind::Cross]
                    .into_iter()
                    .zip(rig(by).hands)
                {
                    let (seen, _) = fist_seen_in(world, hand, rig(1 - by).skull);
                    let (fist, head) = (world.bones[hand], world.bones[rig(1 - by).skull]);
                    let apart = distance(fist.b, midpoint(head.a, head.b)) * centimetres;
                    if seen == 0.0 && apart > 25.0 {
                        continue;
                    }
                    println!(
                    "  {now:>5} fighter {by} {kind:?} hand: seen {:.1} cm in the head, {apart:.0} cm from its middle; {}",
                    seen * centimetres,
                    world.mover_line(by).rsplit("; ").next().unwrap_or("")
                );
                    for (by_too, kind_too, line) in &met.0 {
                        if (*by_too, *kind_too) == (by, kind) {
                            println!("          {line}");
                        }
                    }
                }
            }
        },
    );
}

/// A line for each punch, `P,...`, each fight, `F,...`, each time a hand was seen in a
/// head, `H,...`, and each blow, `B,...`, `named` before each.
fn print_rows(named: &str, seeds: &[u64], fights: &[Fight]) {
    let ms = 1000.0 * Materials::default().fixed_dt;
    for (seed, fight) in seeds.iter().zip(fights) {
        for p in &fight.punches {
            let by_step = |of: &dyn Fn(&Moment) -> f64| -> String {
                (0..9)
                    .map(|at| {
                        p.moments
                            .get(at)
                            .map_or(String::new(), |m| format!("{:.2}", of(m)))
                    })
                    .collect::<Vec<_>>()
                    .join(";")
            };
            let peak = p.spins.iter().map(|spin| spin.abs()).fold(0.0, f64::max);
            println!(
                "{named}P,{seed},{},{:?},{:.3},{:.3},{:.3},{},{:.1},{:.1},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{:.2},{:.1},{:.2},{}",
                p.step,
                p.kind,
                p.speed,
                p.most(|m| m.deep),
                p.most(|m| m.share),
                u8::from(p.through()),
                ms * p.steps(|m| m.deep >= 1.0),
                ms * p.steps(|m| m.apart <= ON_THE_FACE),
                p.bounced(),
                p.thrown(),
                p.turned,
                p.again,
                peak,
                by_step(&|m| m.deep),
                by_step(&|m| m.fist),
                by_step(&|m| m.head),
                p.most(|m| m.seen),
                ms * p.steps(|m| m.seen >= SEEN),
                p.most(|m| m.seen_below),
                by_step(&|m| m.seen)
            );
        }
        println!(
            "{named}F,{seed},{},{},{},{},{},{}",
            fight.dazed, fight.knocked_out, fight.fell, fight.torn[0], fight.torn[1], fight.torn[2]
        );
        for hand in &fight.hands_in {
            println!(
                "{named}H,{seed},{},{},{},{:.2},{}",
                hand.step, hand.by, hand.steps, hand.deepest, hand.doing
            );
        }
        for (total, taken) in &fight.blows {
            println!("{named}B,{seed},{total:.3},{taken:.3}");
        }
    }
}

#[test]
#[ignore = "prints how far fists that landed on a head go into it; run with --ignored --nocapture"]
fn print_fists_in_heads() {
    if let Ok(punches) = std::env::var("RP_PUNCH") {
        for punch in punches.split(',') {
            let (seed, step) = punch.trim().split_once(':').expect("RP_PUNCH=SEED:STEP");
            tell_punch(seed.parse().expect("a seed"), step.parse().expect("a step"));
        }
        return;
    }
    if let Ok(hands) = std::env::var("RP_HAND") {
        let (seed, step) = hands.split_once(':').expect("RP_HAND=SEED:STEP");
        tell_hands(seed.parse().expect("a seed"), step.parse().expect("a step"));
        return;
    }
    let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 40u64), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let seeds: Vec<u64> = (from..=to).collect();
    let fights: Vec<Fight> = on_all_cores::all_in_order(seeds.len(), |at| play(seeds[at]));
    if std::env::var("RP_ROWS").is_ok() {
        print_rows("", &seeds, &fights);
        return;
    }
    let punches: Vec<&Followed> = fights.iter().flat_map(|fight| &fight.punches).collect();
    let dt = Materials::default().fixed_dt;
    let count = punches.len().max(1) as f64;
    let of = |which: &dyn Fn(&Followed) -> bool| punches.iter().filter(|p| which(p)).count() as f64;
    let percent = |which: &dyn Fn(&Followed) -> bool| 100.0 * of(which) / count;
    let mean =
        |what: &dyn Fn(&Followed) -> f64| punches.iter().map(|p| what(p)).sum::<f64>() / count;
    println!(
        "{} fights: {} punches counted on a head ({} jabs, {} crosses), landing at {:.2} m/s",
        seeds.len(),
        punches.len(),
        of(&|p| p.kind == PunchKind::Jab),
        of(&|p| p.kind == PunchKind::Cross),
        mean(&|p| p.speed)
    );
    let deepest: Vec<f64> = punches.iter().map(|p| p.most(|m| m.deep)).collect();
    println!(
        "  the fist's bone in the skull's, at its deepest: {:.1} cm at the middle, {:.1} at 90%, {:.1} at most; 1 cm or more in {:.0}%, 3 cm or more in {:.0}%",
        at_share(&deepest, 0.5),
        at_share(&deepest, 0.9),
        at_share(&deepest, 1.0),
        percent(&|p| p.most(|m| m.deep) >= 1.0),
        percent(&|p| p.most(|m| m.deep) >= 3.0),
    );
    println!(
        "  half the fist or more inside the skull in {:.0}%, nine tenths in {:.0}%; went through the head in {:.1}%",
        percent(&|p| p.most(|m| m.share) >= 0.5),
        percent(&|p| p.most(|m| m.share) >= 0.9),
        percent(&|p| p.through()),
    );
    println!(
        "  1 cm or more inside it for {:.0} ms on average; on the face for {:.0} ms",
        1000.0 * dt * mean(&|p| p.steps(|m| m.deep >= 1.0)),
        1000.0 * dt * mean(&|p| p.steps(|m| m.apart <= ON_THE_FACE))
    );
    println!(
        "  bounced off it at 1 m/s or faster in {:.0}%, at 3 or faster in {:.0}%",
        percent(&|p| p.bounced() >= 1.0),
        percent(&|p| p.bounced() >= 3.0)
    );
    println!(
        "  the head thrown {:.1} cm along the punch at its furthest on average, 5 cm or more in {:.0}%, 10 or more in {:.0}%",
        mean(&|p| p.thrown()),
        percent(&|p| p.thrown() >= 5.0),
        percent(&|p| p.thrown() >= 10.0)
    );
    let turned: Vec<f64> = punches.iter().map(|p| p.turned).collect();
    let again: Vec<f64> = punches.iter().map(|p| p.again).collect();
    println!(
        "  the head's turning changed by the hit, within a blow: {:.1} rad/s on average, {:.1} at 90%; past half a knockout's {:.0} in {:.0}%",
        mean(&|p| p.turned),
        at_share(&turned, 0.9),
        KNOCKOUT_TURN,
        percent(&|p| p.turned >= 0.5 * KNOCKOUT_TURN)
    );
    println!(
        "  and again after the hit, with no other punch: {:.1} rad/s on average, {:.1} at 90%; as much as the hit itself in {:.0}%",
        mean(&|p| p.again),
        at_share(&again, 0.9),
        percent(&|p| p.again >= p.turned)
    );
    let sum = |what: &dyn Fn(&Fight) -> u32| fights.iter().map(what).sum::<u32>();
    println!(
        "  dazed {} times, knocked out {}, fell with no knockout {}; fibers torn: the arms' skin {}, all skin {}, muscle {}",
        sum(&|f| f.dazed),
        sum(&|f| f.knocked_out),
        sum(&|f| f.fell),
        sum(&|f| f.torn[0]),
        sum(&|f| f.torn[1]),
        sum(&|f| f.torn[2])
    );
    println!("  steps after the landing | cm in the skull | share of the fist in it | fist m/s | head m/s, along the punch");
    for told in TOLD {
        let there: Vec<Moment> = punches
            .iter()
            .filter_map(|p| p.moments.get(told).copied())
            .collect();
        let n = there.len().max(1) as f64;
        let mean = |what: &dyn Fn(&Moment) -> f64| there.iter().map(what).sum::<f64>() / n;
        println!(
            "  {told:>4} ({:>3.0} ms), {:>4} punches | {:>5.2} | {:>4.2} | {:>5.2} | {:>5.2}",
            told as f64 * dt * 1000.0,
            there.len(),
            mean(&|m| m.deep),
            mean(&|m| m.share),
            mean(&|m| m.fist),
            mean(&|m| m.head)
        );
    }
    let mut worst = punches.clone();
    let inside_for = |p: &Followed| p.moments.iter().map(|m| m.share).sum::<f64>();
    worst.sort_by(|a, b| inside_for(b).total_cmp(&inside_for(a)));
    for p in worst.iter().take(12) {
        println!(
            "  fight {} step {}: the {} fighter's {:?} at {:.1} m/s, {:.0}% of the fist inside the skull, {:.1} cm deep, {} steps 1 cm or more in it{}",
            p.seed,
            p.step,
            if p.by == 0 { "left" } else { "right" },
            p.kind,
            p.speed,
            100.0 * p.most(|m| m.share),
            p.most(|m| m.deep),
            p.steps(|m| m.deep >= 1.0),
            if p.through() { ", through it" } else { "" }
        );
    }
}

/// Each punch that lands on a head in the random fights `RP_SEEDS=FROM-TO`, played as today,
/// played on for `PLAYED_ON` steps from the step it lands in once under each of `RP_SAME`'s
/// sets of experiments, `/` between them: the very same punch under each, so that a few
/// fights tell them apart. A line `NAMES|P,...` each, as `RP_ROWS=1` prints them, and
/// `NAMES|F,...` for what happened over those steps, for `tools/hits_sum.py`.
#[test]
#[ignore = "plays each punch on a head on under several experiments; run with --ignored --nocapture"]
fn print_same_punches() {
    const PLAYED_ON: usize = 40;
    let tried = std::env::var("RP_SAME").unwrap_or_default();
    let tried: Vec<&str> = tried.split('/').collect();
    let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 8u64), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let seeds: Vec<u64> = (from..=to).collect();
    let played = on_all_cores::all_in_order(seeds.len(), |at| {
        crate::simulation::tuning::try_here("");
        let mut world = fighters();
        let dt = world.materials.fixed_dt;
        let mut moves = RandomMoves::new(seeds[at]);
        let mut rows = Vec::new();
        for step in 1..=(20.0 / dt) as usize {
            let (before, moves_before) = (world.clone(), moves.clone());
            let mut input = InputState::default();
            for (body, made) in moves.next_step().into_iter().enumerate() {
                input.moves[body] = made.map(|made| (body, made));
            }
            world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
            let landed: Vec<(usize, PunchKind)> = (world.landed_punches().iter())
                .filter(|punch| punch.struck == Struck::Head && punch.on < 2)
                .map(|punch| (punch.by, punch.kind))
                .collect();
            if landed.is_empty() {
                continue;
            }
            for (index, names) in tried.iter().enumerate() {
                crate::simulation::tuning::try_here(names);
                let mut moves = moves_before.clone();
                let on = before.clone();
                let mut fight = follow(on, seeds[at], PLAYED_ON, |_| moves.next_step(), |_, _| {});
                fight
                    .punches
                    .retain(|p| p.step == 1 && landed.contains(&(p.by, p.kind)));
                for punch in &mut fight.punches {
                    punch.step = step;
                }
                rows.push((index, fight));
            }
            crate::simulation::tuning::try_here("");
        }
        rows
    });
    for (&seed, rows) in seeds.iter().zip(&played) {
        for (index, fight) in rows {
            print_rows(
                &format!("{}|", tried[*index]),
                &[seed],
                std::slice::from_ref(fight),
            );
        }
    }
}

/// Two fighters on the game's body, `changed` laid over it, throwing jabs and crosses at
/// each other's heads by turns from five distances, no hit dazing or knocking out: how
/// many landed on a head, and of those, how many fists went 2 cm or more into the skull's
/// bone or were flung back off it at 2 m/s or more. With the fault of before 2026-12-27 put
/// back (`World::landed_arms_pass`), or not.
fn fists_gone_wrong(changed: &Changed, fault: bool) -> (usize, usize) {
    const EVERY: usize = 22;
    let changed = unhurt(changed);
    let fights = on_all_cores::all_in_order(5, |at| {
        let mut world = many_falls::fighters_on(&changed, 0.50 + 0.02 * at as f64);
        world.landed_arms_pass = fault;
        follow(
            world,
            at as u64,
            330,
            |step| {
                // Left, right, a jab each, then a cross each.
                let turn = (step / EVERY) % 4;
                let punch =
                    (step % EVERY == 10).then_some(if turn < 2 { Move::Jab } else { Move::Cross });
                [0, 1].map(|body| punch.filter(|_| turn % 2 == body))
            },
            |_, _| {},
        )
    });
    let punches = fights.iter().flat_map(|fight| &fight.punches);
    punches.fold((0, 0), |(landed, wrong), punch| {
        let gone_in = punch.most(|moment| moment.deep) >= 2.0;
        let flung = punch.bounced() >= 2.0;
        (landed + 1, wrong + usize::from(gone_in || flung))
    })
}

/// Judges `a_fist_stays_on_the_head_it_lands_on` on the game's body with `changed` laid
/// over it (`many_falls.rs`).
pub(crate) fn judge_fists_on_heads(changed: &Changed) -> Judged {
    let share = |(landed, wrong): (usize, usize)| wrong as f64 / landed.max(1) as f64;
    let now = fists_gone_wrong(changed, false);
    let before = fists_gone_wrong(changed, true);
    let mut judged = Judged::default();
    judged.number(now.0 >= 15, format!("{} fists landed on a head", now.0));
    judged.number(
        share(now) <= 0.2,
        format!("{} of them went in or were flung back", now.1),
    );
    judged.number(
        share(before) > share(now) + 0.1,
        format!("with the fault put back {} of {}", before.1, before.0),
    );
    judged
}

/// A fist that lands on a head stays on it: it neither goes on into the skull nor is
/// flung back off it (the user, 2026-12-27: "sometimes there is an impact, but after that
/// the hand goes through the head, and it feels really like the punch is really softened
/// so much"). In random fights 40 fists of 100 did one or the other before, 6 since.
#[test]
fn a_fist_stays_on_the_head_it_lands_on() {
    judge_fists_on_heads(&[]).settle();
}
