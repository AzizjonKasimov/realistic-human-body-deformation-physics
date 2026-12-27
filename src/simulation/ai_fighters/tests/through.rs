//! Whether a fist that has landed on a head stays outside it (`cargo test
//! --release --lib print_fists_in_heads -- --ignored --nocapture`, with
//! `RP_AIS`, `RP_SET`, `RP_TRY` and `RP_SEEDS=FROM-TO` as the other read-outs
//! take them). The user, 2026-12-27: "sometimes there is an impact, but after
//! that the hand goes through the head, and it feels really like the punch is
//! really softened so much."
//!
//! Each punch counted on a head in the random fights is followed from its
//! landing until it is over, on the bones: the fist's own outline and the
//! skull's (`World::bone_outline`), which no blow can put inside each other.
//! For each: how much of the fist lay inside the skull at the most, how deep,
//! for how long, and whether its middle went past the skull's; and, step by
//! step after the landing, how fast the fist and the head it struck went on
//! along the punch.

use super::*;
use crate::simulation::on_all_cores;
use crate::simulation::shaped_bones::inside;

/// For how many steps after its landing a fist is followed at the most: a
/// second.
const FOLLOWED: usize = 60;
/// The steps after a landing the table tells of.
const TOLD: [usize; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 18, 26];

/// One step of a fist that has landed on a head.
#[derive(Clone, Copy, Default)]
struct Moment {
    /// How much of the fist's bone lies inside the skull's, from 0 to 1, and
    /// how deep its deepest place, in centimetres.
    share: f64,
    deep: f64,
    /// Whether the fist's middle is past the skull's, along the punch.
    past: bool,
    /// How fast the knuckles and the skull's middle go along the punch, in
    /// metres a second.
    fist: f64,
    head: f64,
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
    moments: Vec<Moment>,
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
}

fn middle_of(outline: &[Vec2]) -> Vec2 {
    let sum = (outline.iter()).fold(Vec2::default(), |sum, &place| add(sum, place));
    scale(sum, 1.0 / outline.len().max(1) as f64)
}

/// How much of the area `fist` encloses lies inside `skull`, from 0 to 1, by a
/// grid of places in it, and how deep the deepest place of its outline lies
/// there.
fn in_the_skull(fist: &[Vec2], skull: &[Vec2]) -> (f64, f64) {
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
    let deep = fist
        .iter()
        .filter(|&&place| inside(skull, place))
        .map(|&place| {
            (0..skull.len())
                .map(|at| distance_to_segment(place, skull[at], skull[(at + 1) % skull.len()]))
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max);
    (within as f64 / whole.max(1) as f64, deep)
}

/// Plays random fight `seed` for 20 s and follows every punch counted on a
/// head.
fn heads_struck(seed: u64) -> Vec<Followed> {
    let mut world = fighters();
    let dt = world.materials.fixed_dt;
    let mut moves = RandomMoves::new(seed);
    let mut followed: Vec<Followed> = Vec::new();
    // Which of them are still under way.
    let mut open: Vec<usize> = Vec::new();
    for step in 0..(20.0 / dt) as usize {
        let mut input = InputState::default();
        for (body, made) in moves.next_step().into_iter().enumerate() {
            input.moves[body] = made.map(|made| (body, made));
        }
        // Each fist's way as it comes, from before it can land.
        let hand_of = |world: &World, body: usize, kind: PunchKind| {
            let rig = world.bodies[body].fighter.as_ref().expect("a fighter");
            rig.hands[usize::from(kind == PunchKind::Cross)]
        };
        let ways = [0, 1].map(|body| {
            [PunchKind::Jab, PunchKind::Cross].map(|kind| {
                let hand = world.bones[hand_of(&world, body, kind)];
                subtract(hand.b, hand.previous_b)
            })
        });
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        for punch in world.landed_punches() {
            if punch.struck != Struck::Head || punch.on > 1 {
                continue;
            }
            let way = ways[punch.by][usize::from(punch.kind == PunchKind::Cross)];
            open.push(followed.len());
            followed.push(Followed {
                seed,
                step: step + 1,
                by: punch.by,
                on: punch.on,
                kind: punch.kind,
                speed: punch.speed,
                way: normalized(way, Vec2 { x: 1.0, y: 0.0 }),
                moments: Vec::new(),
            });
        }
        let to_speed = world.mm_per_px() * 0.001 / dt;
        open.retain(|&at| {
            let punch = &mut followed[at];
            let hand = world.bones[hand_of(&world, punch.by, punch.kind)];
            let skull = world.bones[world.bodies[punch.on]
                .fighter
                .as_ref()
                .expect("a fighter")
                .skull];
            let (fist, head) = (world.bone_outline(&hand), world.bone_outline(&skull));
            if fist.is_empty() || head.is_empty() {
                return false;
            }
            let (share, deep) = in_the_skull(&fist, &head);
            let ahead = dot(subtract(middle_of(&fist), middle_of(&head)), punch.way);
            let along = |from: Vec2, to: Vec2| dot(subtract(to, from), punch.way) * to_speed;
            punch.moments.push(Moment {
                share,
                deep: deep * world.mm_per_px() / 10.0,
                past: ahead > 0.0,
                fist: along(hand.previous_b, hand.b),
                head: along(
                    midpoint(skull.previous_a, skull.previous_b),
                    midpoint(skull.a, skull.b),
                ),
            });
            // Until its punch is over and it is clear of the head.
            let going = world.punch_landed(punch.by, hand.limb);
            (going || share > 0.0) && punch.moments.len() < FOLLOWED
        });
    }
    followed
}

/// The value a share `at` of `values` lie below.
fn at_share(values: &[f64], at: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1);
    (sorted.get((last as f64 * at).round() as usize).copied()).unwrap_or(0.0)
}

#[test]
#[ignore = "prints how far fists that landed on a head go into it; run with --ignored --nocapture"]
fn print_fists_in_heads() {
    let (from, to) = std::env::var("RP_SEEDS").map_or((1u64, 40u64), |text| {
        let (from, to) = text.split_once('-').expect("RP_SEEDS=FROM-TO");
        (from.parse().expect("a seed"), to.parse().expect("a seed"))
    });
    let seeds: Vec<u64> = (from..=to).collect();
    let punches: Vec<Followed> =
        on_all_cores::all_in_order(seeds.len(), |at| heads_struck(seeds[at]))
            .into_iter()
            .flatten()
            .collect();
    let dt = Materials::default().fixed_dt;
    let count = punches.len().max(1) as f64;
    let of = |which: &dyn Fn(&Followed) -> bool| punches.iter().filter(|p| which(p)).count() as f64;
    let mean = |what: &dyn Fn(&Followed) -> f64| punches.iter().map(what).sum::<f64>() / count;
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
        100.0 * of(&|p| p.most(|m| m.deep) >= 1.0) / count,
        100.0 * of(&|p| p.most(|m| m.deep) >= 3.0) / count,
    );
    println!(
        "  half the fist or more inside the skull in {:.0}%, nine tenths in {:.0}%; went through the head in {:.0}%",
        100.0 * of(&|p| p.most(|m| m.share) >= 0.5) / count,
        100.0 * of(&|p| p.most(|m| m.share) >= 0.9) / count,
        100.0 * of(&|p| p.through()) / count,
    );
    println!(
        "  1 cm or more inside it for {:.0} ms on average",
        1000.0 * dt * mean(&|p| p.moments.iter().filter(|m| m.deep >= 1.0).count() as f64)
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
    let mut worst: Vec<&Followed> = punches.iter().collect();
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
            p.moments.iter().filter(|m| m.deep >= 1.0).count(),
            if p.through() { ", through it" } else { "" }
        );
    }
}
