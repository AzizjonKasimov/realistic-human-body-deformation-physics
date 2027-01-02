//! What an AI's kicks do (`cargo test --release --lib print_ai_kicks -- --ignored
//! --nocapture`, `RP_AIS=RUN\ais`; 192 kicks took 2.7 minutes in the tests' own build,
//! 2027-01-01, and `RP_TRIES=4` plays a quarter of them).
//!
//! From each of `SPACINGS` the left fighter is told one kick, at a fighter who stands
//! still and gets out of its way by himself, at one who takes it as it comes, as the game's
//! dummy does (`World::overlook_kicks`), at one who blocks (`guard.rs`) and at one who does
//! as random keys tell him (`RandomMoves`), `RP_TRIES` times each (16), each a few steps
//! later than the last; the 2.2 s after are watched. `RP_AT=takes,blocks` kicks at those
//! alone.

use super::landings::segments_apart;
use super::*;
use crate::simulation::kicks;
use crate::simulation::on_all_cores::all_in_order;
use crate::simulation::reading::chest_lean;
use crate::simulation::side_fights::RandomMoves;

/// How far apart the two stand, hips to hips, in body heights, as the first is told to
/// kick, and too far for a kick to reach.
const SPACINGS: [f64; 6] = [0.50, 0.55, 0.60, 0.65, 0.70, 0.90];

/// What the one who is kicked does meanwhile: nothing, and he gets out of a kick's way, or
/// takes it as it comes; or he has held the block's key for `RAISED` steps, or does as random
/// keys tell him.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Meanwhile {
    Stands,
    Takes,
    Blocks,
    Fights,
}

pub(super) const MEANWHILE: [Meanwhile; 4] = [
    Meanwhile::Stands,
    Meanwhile::Takes,
    Meanwhile::Blocks,
    Meanwhile::Fights,
];
const RAISED: usize = 40;

impl Meanwhile {
    pub(super) fn told(self) -> &'static str {
        match self {
            Meanwhile::Stands => "stands",
            Meanwhile::Takes => "takes them",
            Meanwhile::Blocks => "blocks",
            Meanwhile::Fights => "fights",
        }
    }
}

/// How long a kick is watched, in steps, and when after its key it is seen how far it
/// has moved the other.
const WATCHED: usize = 132;
const MOVED_BY: usize = 50;

/// What came of one kick.
#[derive(Clone, Debug, Default)]
struct Kicked {
    /// How long after its key it landed, in seconds, how fast, on what, and with what
    /// weight behind the foot.
    landed: Option<(f64, f64, Struck, f64)>,
    /// The most it pushed him away with, in newton seconds, and how far he went.
    pushed: f64,
    moved: f64,
    /// The energy it drove into his belly and chest, into him below the belt, and into his arms if he
    /// blocked, in joules.
    hit: f64,
    low: f64,
    arms: f64,
    /// What of all that his belly and chest felt, in joules (`Kicking::felt`).
    felt: f64,
    /// How high its foot went, in body heights, and how long after its key it was down
    /// again, in seconds, if it was before the watch was over.
    up: f64,
    down: Option<f64>,
    kicker_fell: bool,
    other_fell: bool,
    /// Whether the kicker lay on the floor, or was knocked out, as the key came: no kick.
    was_down: bool,
    /// How many of the other's punches landed on him from the key until he fell, or the
    /// watch was over, and whether he was knocked out by then.
    struck: usize,
    knocked_out: bool,
    /// How deep the two's skins lay in each other at the most, in millimetres.
    deep: f64,
    /// The fibres it tore, each by whose they are, of what and where, whether he was down
    /// or knocked out by then, and how long after the kick's key, in seconds.
    torn: Vec<(String, f64)>,
}

/// How much a blow of `joules` to the body hurts, as a share of what the hardest does
/// (`World::hurts`, as built).
pub(super) fn share_of_the_most(joules: f64) -> f64 {
    let materials = Materials::default();
    let (felt, full) = (materials.body_blow_felt, materials.body_blow_full);
    ((joules - felt) / (full - felt)).clamp(0.0, 1.0)
}

/// Each torn fibre of the two fighters.
pub(super) fn torn_fibres(world: &World) -> Vec<usize> {
    (0..world.springs.len())
        .filter(|&index| world.springs[index].broken)
        .collect()
}

/// What torn fibre `index` is, the left fighter's or the other's, where, and whether he is down.
pub(super) fn torn_where(world: &World, index: usize) -> String {
    let point = world.points[world.springs[index].a];
    let whose = ["the kicker's", "the other's"][usize::from(point.body)];
    let place = fighter::sheet_name(point.sheet);
    let layer = format!("{:?}", world.springs[index].layer).to_lowercase();
    let fighter = usize::from(point.body);
    let down = world.fighter_fallen(fighter) || world.knocked_out(fighter);
    let state = if down { "down" } else { "on his feet" };
    format!("{whose} {layer}, {place}, {state}")
}

fn kick_once(spacing: f64, meanwhile: Meanwhile, seed: usize) -> Kicked {
    let mut world = fighters_at(spacing);
    world.overlook_kicks(1, meanwhile == Meanwhile::Takes);
    let mut keys = RandomMoves::new(seed as u64 + 1);
    let told = 66 + 5 * seed;
    let mut out = Kicked::default();
    let hips = |world: &World| read_fighter(world, 1).hips.0;
    let mut his = 0.0;
    let mut torn = Vec::new();
    for step in 0..told + WATCHED {
        let mut moves = Vec::new();
        if meanwhile == Meanwhile::Fights && step >= 60 {
            if let Some(made) = keys.next_step()[1] {
                moves.push((1, made));
            }
        }
        if meanwhile == Meanwhile::Blocks && step + RAISED == told {
            moves.push((1, Move::Block(true)));
        }
        if step == told {
            moves.push((0, Move::Kick));
            his = hips(&world);
            torn = torn_fibres(&world);
            out.was_down = world.fighter_fallen(0) || world.knocked_out(0);
        }
        step_world(&mut world, &moves);
        if step < told {
            continue;
        }
        let since = (step - told + 1) as f64 * world.materials.fixed_dt;
        for punch in world.landed_punches() {
            if punch.by == 0 && punch.kind == PunchKind::Kick && out.landed.is_none() {
                out.landed = Some((since, punch.speed, punch.struck, punch.weight));
            }
            if punch.on == 0 && !out.kicker_fell {
                out.struck += 1;
            }
        }
        if !out.kicker_fell {
            out.knocked_out |= world.knocked_out(0);
        }
        if let Some(kick) = world.fighter_doing(0).and_then(|doing| doing.kick) {
            out.pushed = out.pushed.max(kick.pushed);
            (out.hit, out.low) = (out.hit.max(kick.hit), out.low.max(kick.low));
            (out.arms, out.felt) = (out.arms.max(kick.into_arms), out.felt.max(kick.felt));
            let overlap = world.debug.max_overlap_between_bodies * world.mm_per_px();
            out.deep = out.deep.max(overlap);
        }
        // (The higher of his feet, over where it stands.)
        let feet = read_fighter(&world, 0).feet;
        let foot = (0..2)
            .map(|side| feet[side].1 - kicks::STANCE_FEET[side])
            .fold(f64::MIN, f64::max);
        out.up = out.up.max(foot);
        if out.up > 0.08 && out.down.is_none() && foot < kicks::BACK {
            out.down = Some(since);
        }
        for index in torn_fibres(&world) {
            if !torn.contains(&index) {
                torn.push(index);
                out.torn.push((torn_where(&world, index), since));
            }
        }
        if step == told + MOVED_BY {
            // (He faces the kicker: back is against his own way.)
            out.moved = (his - hips(&world)) * METRES;
        }
        out.kicker_fell |= world.fighter_fallen(0);
        out.other_fell |= world.fighter_fallen(1);
    }
    out
}

#[test]
#[ignore = "prints what an AI's kicks do; run with --ignored --nocapture"]
fn print_ai_kicks() {
    let tries = std::env::var("RP_TRIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16usize);
    let asked = std::env::var("RP_AT").ok();
    let wanted = |meanwhile: &Meanwhile| {
        (asked.as_deref()).is_none_or(|asked| {
            asked
                .split(',')
                .any(|name| meanwhile.told().starts_with(name))
        })
    };
    let kinds: Vec<Meanwhile> = MEANWHILE.into_iter().filter(wanted).collect();
    let plays: Vec<(usize, Meanwhile, usize)> = (0..SPACINGS.len())
        .flat_map(|at| kinds.iter().map(move |&meanwhile| (at, meanwhile)))
        .flat_map(|(at, meanwhile)| (0..tries).map(move |seed| (at, meanwhile, seed)))
        .collect();
    let kicks = all_in_order(plays.len(), |index| {
        let (at, meanwhile, seed) = plays[index];
        kick_once(SPACINGS[at], meanwhile, seed)
    });
    let line = |name: String, of: &dyn Fn(usize) -> bool| {
        let these: Vec<Kicked> = (0..plays.len())
            .filter(|&index| of(index))
            .map(|index| kicks[index].clone())
            .collect();
        let landed: Vec<&Kicked> = these.iter().filter(|kick| kick.landed.is_some()).collect();
        let mean = |of: &dyn Fn(&Kicked) -> f64| {
            landed.iter().map(|kick| of(kick)).sum::<f64>() / (landed.len().max(1)) as f64
        };
        let share = |count: usize| 100.0 * count as f64 / these.len().max(1) as f64;
        let hit = |kick: &Kicked| kick.landed.expect("a kick that landed");
        // (One still in the air as the watch ends counts as down then.)
        let down = |kick: &Kicked| kick.down.unwrap_or(WATCHED as f64 / 60.0);
        let on = |struck: Struck| landed.iter().filter(|kick| hit(kick).2 == struck).count();
        let low = landed.iter().filter(|kick| kick.low > kick.hit).count();
        let felt = these.iter().filter(|kick| kick.felt >= 60.0).count();
        let hurts = these
            .iter()
            .map(|kick| share_of_the_most(kick.felt))
            .sum::<f64>();
        let hurt = these.iter().filter(|kick| kick.hit >= 60.0).count();
        let arms = these.iter().map(|kick| kick.arms).sum::<f64>() / these.len().max(1) as f64;
        println!(
            "  {name:<22} felt {:3.0}%, {:2.0}% of the most one can hurt, hurts {:3.0}%, lands {:3.0}% ({} body, {} of them below the belt, {} head) with {:3.0} J into the belly and chest and {:3.0} J below the belt ({arms:3.0} J into his arms, all kicks), {:3.0} ms after its key at {:4.1} m/s, {:4.1} kg behind it, pushes {:4.0} N s, him {:+4.0} cm; the kicker falls {:3.0}%, he {:3.0}%; the foot {:.2} up and down again {:.2} s after its key, later than {:.1} s in {:3.0}%, {:3.0} mm deep at the most, {} fibres torn",
            share(felt),
            100.0 * hurts / these.len().max(1) as f64,
            share(hurt),
            share(landed.len()),
            on(Struck::Body) + on(Struck::Low),
            low,
            on(Struck::Head),
            mean(&|kick| kick.hit),
            mean(&|kick| kick.low),
            1000.0 * mean(&|kick| hit(kick).0),
            mean(&|kick| hit(kick).1),
            mean(&|kick| hit(kick).3),
            mean(&|kick| kick.pushed),
            100.0 * mean(&|kick| kick.moved),
            share(these.iter().filter(|kick| kick.kicker_fell).count()),
            share(these.iter().filter(|kick| kick.other_fell).count()),
            these.iter().map(|kick| kick.up).sum::<f64>() / these.len().max(1) as f64,
            these.iter().map(down).sum::<f64>() / these.len().max(1) as f64,
            kicks::MOST,
            share(these.iter().filter(|kick| down(kick) > kicks::MOST).count()),
            these.iter().map(|kick| kick.deep).fold(0.0, f64::max),
            these.iter().map(|kick| kick.torn.len()).sum::<usize>(),
        );
    };
    println!("{} kicks of the left fighter:", plays.len());
    for (at, spacing) in SPACINGS.iter().enumerate() {
        for &meanwhile in &kinds {
            line(
                format!("from {spacing:.2}, {}", meanwhile.told()),
                &|index| plays[index].0 == at && plays[index].1 == meanwhile,
            );
        }
    }
    let near = |index: usize| SPACINGS[plays[index].0] < 0.75;
    for &meanwhile in &kinds {
        let all: Vec<&Kicked> = (0..plays.len())
            .filter(|&index| near(index) && plays[index].1 == meanwhile)
            .map(|index| &kicks[index])
            .collect();
        let stood: Vec<&&Kicked> = all.iter().filter(|kick| !kick.was_down).collect();
        let of = |is: &dyn Fn(&Kicked) -> bool| stood.iter().filter(|kick| is(kick)).count();
        println!(
            "  at one who {}: {} of {} kickers were down already as the key came; of the other {}, {} land, {} fall: {} knocked out, {} struck first, {} with no punch on them",
            meanwhile.told(),
            all.len() - stood.len(),
            all.len(),
            stood.len(),
            of(&|kick| kick.landed.is_some()),
            of(&|kick| kick.kicker_fell),
            of(&|kick| kick.kicker_fell && kick.knocked_out),
            of(&|kick| kick.kicker_fell && !kick.knocked_out && kick.struck > 0),
            of(&|kick| kick.kicker_fell && !kick.knocked_out && kick.struck == 0),
        );
    }
    for &meanwhile in &kinds {
        line(format!("at one who {}", meanwhile.told()), &|index| {
            near(index) && plays[index].1 == meanwhile
        });
    }
    let mut places: std::collections::BTreeMap<&str, (usize, Vec<usize>, f64)> =
        std::collections::BTreeMap::new();
    for (index, kick) in kicks.iter().enumerate() {
        for (place, since) in &kick.torn {
            let known = places.entry(place).or_default();
            known.0 += 1;
            known.2 += since;
            if !known.1.contains(&index) {
                known.1.push(index);
            }
        }
    }
    for (place, (count, of, since)) in places {
        let standing = (of.iter())
            .filter(|&&index| plays[index].1 == Meanwhile::Stands)
            .count();
        let plays: Vec<String> = (of.iter().take(4))
            .map(|&index| {
                let (at, meanwhile, seed) = plays[index];
                format!("{:.2} {} {seed}", SPACINGS[at], meanwhile.told())
            })
            .collect();
        println!(
            "  torn: {count} of {place}, in {} kicks ({} at one who stands), {:.2} s after the key on average ({})",
            of.len(),
            standing,
            since / count as f64,
            plays.join("; ")
        );
    }
}

/// How far the skin of fighter `by`'s shins and feet is from the skin of the other's trunk and
/// head, in centimetres, at the nearest.
fn legs_off_him(world: &World, by: usize) -> f64 {
    let skin = |body: usize, of: &dyn Fn(BonePart) -> bool| -> Vec<(Vec2, Vec2)> {
        let held = |index: usize| {
            let point = &world.points[index];
            let bone = world.point_holds[index].posture.bones[0];
            let arm = fighter::arm_of_sheet(point.sheet).is_some();
            let skin = point.layer == TissueLayer::Skin && !point.is_ghost();
            skin && !arm
                && point.body as usize == body
                && bone != MISSING_BONE
                && of(world.bones[bone].part)
        };
        (world.springs.iter())
            .filter(|spring| spring.layer == TissueLayer::Skin && !spring.broken)
            .filter(|spring| held(spring.a) && held(spring.b))
            .map(|spring| [spring.a, spring.b].map(|point| world.points[point].position))
            .map(|[a, b]| (a, b))
            .collect()
    };
    let strikes = |part: BonePart| matches!(part, BonePart::Shin | BonePart::Foot);
    let struck = |part: BonePart| !strikes(part) && part != BonePart::Thigh;
    let (legs, him) = (skin(by, &strikes), skin(1 - by, &struck));
    let apart = (legs.iter())
        .flat_map(|&leg| him.iter().map(move |&his| segments_apart(leg, his)))
        .fold(f64::INFINITY, f64::min);
    apart * world.mm_per_px() / 10.0
}

/// The step a kick lands in is drawn as its foot touches him, as a fist's is
/// (`World::blend_motion`): the game holds the picture there. Without a moment of its own
/// it held on the last punch's touch, up to a metre from where the two stood by then (the
/// user, 2027-01-01: "there is some frame cuts happening ... or glitches"). Each kick that
/// lands in three random fights, but for one in the same step as another blow, whose touch
/// that step shows.
#[test]
fn the_step_a_kick_lands_in_is_drawn_as_its_foot_touches_him() {
    let seen: Vec<(bool, f64)> = all_in_order(3, |index| {
        let mut world = fighters_at(0.60);
        let mut keys = RandomMoves::with_kicks(index as u64 + 1);
        let mut seen = Vec::new();
        for _ in 0..20 * 60 {
            let mut moves = Vec::new();
            for (body, made) in keys.next_step().into_iter().enumerate() {
                moves.extend(made.map(|made| (body, made)));
            }
            let mut earlier = MotionSnapshot::default();
            world.capture_motion(&mut earlier);
            step_world(&mut world, &moves);
            if let [blow] = world.landed_punches() {
                if blow.kind == PunchKind::Kick {
                    let (by, shown) = (blow.by, world.shows_impact());
                    let mut actual = MotionSnapshot::default();
                    world.blend_motion(&earlier, 1.0, &mut actual);
                    seen.push((shown, legs_off_him(&world, by)));
                    world.restore_motion(&actual);
                }
            }
        }
        seen
    })
    .into_iter()
    .flatten()
    .collect();
    assert!(seen.len() >= 8, "only {} kicks landed", seen.len());
    for (kick, &(shown, off)) in seen.iter().enumerate() {
        assert!(
            shown,
            "kick {kick} landed in a step not drawn as it touched"
        );
        assert!(
            off < 3.0,
            "kick {kick} is drawn {off:.1} cm off him: {seen:.1?}"
        );
    }
}

/// A fighter who stands gets out of a kick's way by himself, and one who overlooks kicks, as
/// the game's dummy does, takes them: of ten each from where a kick lands, at least eight hurt
/// him, and at least four fewer the one who sees them.
#[test]
fn one_who_overlooks_kicks_takes_them() {
    let hurt = |overlooks: bool| {
        let kicks = all_in_order(10, |index| {
            let mut world = fighters_at([0.55, 0.60][index % 2]);
            world.overlook_kicks(1, overlooks);
            let told = 66 + 5 * (index / 2);
            let mut joules = 0.0_f64;
            for step in 0..told + 60 {
                let kick = (step == told).then_some((0, Move::Kick));
                step_world(&mut world, &kick.into_iter().collect::<Vec<_>>());
                if let Some(kick) = world.fighter_doing(0).and_then(|doing| doing.kick) {
                    joules = joules.max(kick.hit);
                }
            }
            joules
        });
        println!("overlooks them: {overlooks}, {kicks:.0?} J");
        (kicks.iter().filter(|&&joules| joules >= 60.0)).count()
    };
    let (dummy, fighter) = (hurt(true), hurt(false));
    assert!(
        dummy >= 8,
        "{dummy} of 10 kicks hurt one who overlooks them"
    );
    assert!(
        fighter + 4 <= dummy,
        "{fighter} hurt one who sees them, {dummy} one who does not"
    );
}

/// What a kick in the belly did to one who stood there.
#[derive(Clone, Copy, Debug, Default)]
struct Hurt {
    /// The energy it drove into his belly and chest, in joules.
    joules: f64,
    /// How far he bent over, his chest from upright, in degrees, and how long after the
    /// landing he was upright again, in seconds.
    bent: f64,
    upright: Option<f64>,
    /// How long after it he was down, if he went down, and how long he stayed there.
    down: Option<f64>,
    down_for: f64,
    /// How many bits of his skin it left red.
    reddened: usize,
}

/// How long he is watched, in steps.
const HURT_WATCHED: usize = 480;

fn hurt_by_a_kick(spacing: f64, seed: usize) -> Option<Hurt> {
    let mut world = fighters_at(spacing);
    let told = 66 + 5 * seed;
    let mut out: Option<Hurt> = None;
    let mut since = 0.0;
    for step in 0..told + 60 + HURT_WATCHED {
        let mut moves = Vec::new();
        if step == told {
            moves.push((0, Move::Kick));
        }
        step_world(&mut world, &moves);
        let Some(hurt) = out.as_mut() else {
            let landed = world.landed_punches().iter().any(|punch| punch.by == 0);
            out = landed.then(Hurt::default);
            if step > told + 60 {
                return None;
            }
            continue;
        };
        since += world.materials.fixed_dt;
        if let Some(kick) = world.fighter_doing(0).and_then(|doing| doing.kick) {
            hurt.joules = hurt.joules.max(kick.hit);
        }
        let bent = chest_lean(&world, 1).abs().to_degrees();
        hurt.bent = hurt.bent.max(bent);
        let down = world.fighter_fallen(1);
        if down {
            hurt.down.get_or_insert(since);
            hurt.down_for += world.materials.fixed_dt;
        }
        if bent < 25.0 && !down {
            hurt.upright.get_or_insert(since);
        } else {
            hurt.upright = None;
        }
        let red = |point: &&Point| {
            point.body == 1 && point.layer == TissueLayer::Skin && point.flush > 0.05
        };
        hurt.reddened = world.points.iter().filter(red).count();
        if since > HURT_WATCHED as f64 / 60.0 {
            break;
        }
    }
    out
}

/// Prints what kicks in the belly do to one who stands there, by how hard they hit
/// (`winded.rs`): how far he bends over, how many go down, how soon and for how long
/// (`RP_TRIES` kicks from each distance, 6 if not; `RP_SET=body_blow_full=...`).
#[test]
#[ignore = "prints what a kick does to the one kicked; run with --ignored --nocapture"]
fn print_hurt_by_kicks() {
    let tries = std::env::var("RP_TRIES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(6usize);
    let near = &SPACINGS[..5];
    let hurts: Vec<Hurt> = all_in_order(near.len() * tries, |index| {
        hurt_by_a_kick(near[index / tries], index % tries)
    })
    .into_iter()
    .flatten()
    .collect();
    println!("{} kicks landed of {}:", hurts.len(), near.len() * tries);
    let edges = [0.0, 60.0, 100.0, 140.0, 170.0, 200.0, 230.0, f64::INFINITY];
    for band in edges.windows(2) {
        let these: Vec<&Hurt> = (hurts.iter())
            .filter(|hurt| hurt.joules >= band[0] && hurt.joules < band[1])
            .collect();
        let down: Vec<&&Hurt> = these.iter().filter(|hurt| hurt.down.is_some()).collect();
        let mean = |values: &mut dyn Iterator<Item = f64>| {
            let all: Vec<f64> = values.collect();
            all.iter().sum::<f64>() / all.len() as f64
        };
        println!(
            "  {:3.0} to {:3.0} J: {:3} kicks, {:3.0} J; he bends {:3.0} degrees, upright again after {:.1} s; {:2} go down, {:.2} s after it, for {:.1} s; {:.1} bits of skin red",
            band[0],
            band[1],
            these.len(),
            mean(&mut these.iter().map(|hurt| hurt.joules)),
            mean(&mut these.iter().map(|hurt| hurt.bent)),
            mean(&mut these.iter().filter_map(|hurt| hurt.upright)),
            down.len(),
            mean(&mut down.iter().filter_map(|hurt| hurt.down)),
            mean(&mut down.iter().map(|hurt| hurt.down_for)),
            mean(&mut these.iter().map(|hurt| hurt.reddened as f64)),
        );
    }
}

/// A kick of a whole fight.
#[derive(Clone, Debug, Default)]
struct FightKick {
    /// The fight, the step its key was taken at, and which fighter kicked.
    at: (u64, usize, usize),
    /// How far apart the two stood then, hips to hips, in body heights; how the kicker's hips
    /// went toward the other, in metres a second; and whether the other was down.
    apart: f64,
    coming: f64,
    at_the_fallen: bool,
    /// How much of their strength the kicker's legs had then, hurt by a kick or dazed by a punch,
    /// and whether the other was kicking too.
    legs: f64,
    both: bool,
    /// What it landed on first, if it landed, and how high up he was touched there.
    landed: Option<Struck>,
    hit: f64,
    low: f64,
    /// Whether the one kicked was down within 1.5 s of the landing, and no punch on him since.
    felled: bool,
}

/// The kicks of random fight `seed`, `steps` long, whose fighters punch, step and kick.
fn kicks_of_a_fight(seed: u64, steps: usize) -> Vec<FightKick> {
    let mut world = fighters_at(0.60);
    let mut keys = RandomMoves::with_kicks(seed);
    let mut kicks: Vec<FightKick> = Vec::new();
    // For each fighter, its kick under way, how old it was last, and the landing watched.
    let mut under_way: [Option<(usize, f64)>; 2] = [None; 2];
    let mut watched: [Option<(usize, usize)>; 2] = [None; 2];
    let mut hips_before = [0.0; 2];
    for step in 0..steps {
        let mut moves = Vec::new();
        for (body, made) in keys.next_step().into_iter().enumerate() {
            moves.extend(made.map(|made| (body, made)));
        }
        step_world(&mut world, &moves);
        let hips = [0, 1].map(|body| read_fighter(&world, body).hips.0);
        for body in 0..2 {
            let kick = world.fighter_doing(body).and_then(|doing| doing.kick);
            let goes_on = match (under_way[body], kick) {
                (Some((_, age)), Some(kick)) => kick.age >= age,
                _ => false,
            };
            if let (Some(kick), false) = (kick, goes_on) {
                under_way[body] = Some((kicks.len(), kick.age));
                kicks.push(FightKick {
                    at: (seed, step, body),
                    apart: fighters_apart(&world),
                    coming: (hips[body] - hips_before[body]) * METRES / world.materials.fixed_dt,
                    at_the_fallen: world.fighter_fallen(1 - body),
                    legs: world.rock_tone(body) * world.winded_tone(body, Limb::LeftLeg),
                    both: world.kicking(1 - body).is_some(),
                    ..FightKick::default()
                });
            }
            under_way[body] = under_way[body].zip(kick).map(|((index, _), kick)| {
                kicks[index].hit = kicks[index].hit.max(kick.hit);
                kicks[index].low = kicks[index].low.max(kick.low);
                (index, kick.age)
            });
        }
        for punch in world.landed_punches() {
            if punch.kind != PunchKind::Kick {
                watched[punch.on] = None;
            } else if let Some((index, _)) = under_way[punch.by] {
                kicks[index].landed.get_or_insert(punch.struck);
                watched[punch.on] = Some((index, step));
            }
        }
        for body in 0..2 {
            if let Some((index, landed)) = watched[body] {
                kicks[index].felled |= world.fighter_fallen(body) && !kicks[index].at_the_fallen;
                if step > landed + 90 {
                    watched[body] = None;
                }
            }
        }
        hips_before = hips;
    }
    kicks
}

/// How far apart the two stand, hips to hips, in body heights.
fn fighters_apart(world: &World) -> f64 {
    let hips = [0, 1].map(|body| {
        let rig = (world.bodies[body].fighter.as_ref()).expect("a fighter");
        world.bones[rig.pelvis].b.x
    });
    (hips[1] - hips[0]).abs() / world.body_height
}

/// Prints where the kicks of whole fights land, in which both fighters punch, step and kick at
/// random (`RP_FIGHTS`, 40 if not, of `RP_SECONDS`, 20): a single kick at one who stands says
/// nothing of one thrown from too near or on the move (the user, 2027-01-01: "sometimes the
/// fighters kick in genital areas"). To film one: `--side --spacing 0.6 --ai-fight FIGHT --ai-kicks`.
#[test]
#[ignore = "prints where kicks land in fights; run with --ignored --nocapture"]
fn print_kicks_in_fights() {
    let asked = |name: &str, or: usize| {
        let value = std::env::var(name).ok();
        value.and_then(|value| value.parse().ok()).unwrap_or(or)
    };
    let (fights, seconds) = (asked("RP_FIGHTS", 40), asked("RP_SECONDS", 20));
    let kicks: Vec<FightKick> = all_in_order(fights, |index| {
        kicks_of_a_fight(index as u64 + 1, 60 * seconds)
    })
    .into_iter()
    .flatten()
    .collect();
    let line = |name: String, of: &dyn Fn(&FightKick) -> bool| {
        let these: Vec<&FightKick> = kicks.iter().filter(|kick| of(kick)).collect();
        let landed: Vec<&&FightKick> = these.iter().filter(|kick| kick.landed.is_some()).collect();
        let low = landed.iter().filter(|kick| kick.low > kick.hit);
        // (A foot that slides over his shorts after he got out of its way is no low blow.)
        let hard = low.clone().filter(|kick| kick.low >= 20.0).count();
        let fair: Vec<f64> = (landed.iter())
            .filter(|kick| kick.hit >= kick.low)
            .map(|kick| kick.hit)
            .collect();
        println!(
            "  {name:<32} {:4} kicks, {:3.0}% land, {:3.0}% of those below the belt, {:2.0}% with 20 J or more; the others drive in {:3.0} J, {:2.0}% over 60 J; {} put him down",
            these.len(),
            100.0 * landed.len() as f64 / these.len().max(1) as f64,
            100.0 * low.count() as f64 / landed.len().max(1) as f64,
            100.0 * hard as f64 / landed.len().max(1) as f64,
            fair.iter().sum::<f64>() / fair.len().max(1) as f64,
            100.0 * fair.iter().filter(|&&hit| hit > 60.0).count() as f64 / fair.len().max(1) as f64,
            these.iter().filter(|kick| kick.felled).count(),
        );
    };
    println!("{} kicks in {fights} fights of {seconds} s:", kicks.len());
    line("all".into(), &|_| true);
    line("at one who is down".into(), &|kick| kick.at_the_fallen);
    let edges = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, f64::INFINITY];
    for near in edges.windows(2) {
        line(format!("from {:.2} to {:.2}", near[0], near[1]), &|kick| {
            !kick.at_the_fallen && kick.apart >= near[0] && kick.apart < near[1]
        });
    }
    for (name, from, to) in [
        ("whole", 0.999, 1.1),
        ("a little weak", 0.8, 0.999),
        ("weak", 0.0, 0.8),
    ] {
        line(format!("the kicker's legs {name}"), &|kick| {
            !kick.at_the_fallen && kick.legs >= from && kick.legs < to
        });
    }
    line("as the other kicks too".into(), &|kick| {
        !kick.at_the_fallen && kick.both
    });
    for (name, from, to) in [
        ("going back", -9.0, -0.2),
        ("standing", -0.2, 0.2),
        ("going in", 0.2, 9.0),
    ] {
        line(format!("the kicker {name}"), &|kick| {
            !kick.at_the_fallen && kick.coming >= from && kick.coming < to
        });
    }
    for kick in kicks
        .iter()
        .filter(|kick| kick.landed.is_some() && kick.low > kick.hit)
        .take(12)
    {
        let (fight, step, body) = kick.at;
        println!(
            "  low: fight {fight}, step {step}, the {} one's from {:.2}, coming at {:.1} m/s: {:.0} J into the belly and {:.0} below the belt",
            ["left", "right"][body],
            kick.apart,
            kick.coming,
            kick.hit,
            kick.low
        );
    }
}
