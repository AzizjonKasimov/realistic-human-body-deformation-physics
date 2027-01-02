//! What becomes of punches thrown at a fighter who is down (`cargo test
//! --release --lib print_hits_on_the_fallen -- --ignored --nocapture`).
//!
//! `RP_TRIES` times (96 if not) one fighter is let go limp for a moment before
//! the other and shoved back or forward as it goes, so that it lies on its back
//! or its front, and gets up when its muscles come back; the other goes on
//! punching all the while, a jab and a cross by turns, and steps in when it is
//! out of reach, as a player who never lets go would. The same tries are then
//! played with no key pressed, to set beside them. It prints, by what the
//! fighter struck was doing, lying limp, getting up, or back on its feet: the
//! punches thrown, how many landed, on what and how fast, and how hard they
//! turned the head; how many landed by how high its head was; how soon it stood
//! again, and how often a punch dazed it or put it out before it did; and how
//! often the one punching fell. `RP_TELL=1` prints each try.
//!
//! `print_over_the_fallen` has the other walk up to one who lies there instead (`turning.rs`): in
//! a fifth of `RP_TRIES` tries (60) he stands and waits, to set beside the rest; in the next he
//! steps in and in, past him, until he has turned round to face him again; in the next he steps
//! away from him again and again; in the others he stops
//! where his kicks reach, or `RP_NEAR` from his middle, and hammers them, or punches. It prints
//! how many got past him and how soon, how far he went, how often he fell on the way, what the blows did by how
//! high the other's head was, and what was torn or put out in each of them, where the fibres tore and how
//! long after a blow's key; `RP_TELL=N,M` where he stood
//! and what he did all through those tries of each. The one who lies there is limp for `RP_LIMP` seconds (1.5) or
//! up to two more. `RP_DOES=kicks,punches` plays those alone.

use super::kicks::{torn_fibres, torn_where};
use super::*;
use crate::simulation::on_all_cores::all_in_order;

/// The step a fighter is let go on, how long each try goes on after it, in
/// seconds, and how soon the other begins to punch.
const LET_GO: usize = 120;
const SECONDS: f64 = 12.0;
const PUNCHES_AFTER: usize = 30;
/// From how far apart it steps in rather than punches, in body heights (the
/// game's `opponent::REACH`).
const REACH: f64 = 0.56;

/// How many places a punch is told to have struck (`Struck`).
const STRUCK: usize = Struck::Arm as usize + 1;

/// What the fighter struck was doing.
const DOING: [&str; 3] = ["lying limp", "getting up", "on its feet"];

/// The punches at it while it did one of them.
#[derive(Clone, Default)]
struct Punches {
    seconds: f64,
    thrown: u32,
    /// Landed on the head, the body and a leg, and their speeds added up.
    landed: [u32; STRUCK],
    speeds: f64,
    /// How hard each that landed on the head turned it, in radians a second.
    turns: Vec<f64>,
}

#[derive(Clone, Default)]
struct Try {
    while_it: [Punches; 3],
    /// Seconds from when it was let go until it stood again, if it did, and
    /// how many times it went down after that.
    up_after: Option<f64>,
    down_again: u32,
    /// How often the other fell while it was down, and after.
    other_fell: [u32; 2],
    /// Before it stood again: how often a punch dazed it and put it out.
    dazed: u32,
    put_out: u32,
    /// By how high its head was as each punch was asked for (`HIGH`), how many
    /// were and how many of them landed.
    by_height: [(u32, u32); HIGH.len() + 1],
    /// Seconds it was down in all.
    down_for: f64,
}

/// The heights of a head, in body heights over the floor, that the punches at
/// it are counted between.
const HIGH: [f64; 6] = [0.15, 0.30, 0.45, 0.60, 0.70, 0.80];

/// How high the middle of fighter `body`'s skull is, in body heights.
fn head_height(world: &World, body: usize) -> f64 {
    let (rig, _) = fighter_of(world, body);
    let skull = world.bones[rig.skull];
    let middle = lerp(skull.a, skull.b, 0.5);
    (world.floor_y() - middle.y) / crate::world_frame().height
}

fn drawn(seed: u64, n: u64) -> f64 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(n.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Try `seed`, the other one punching or not, for `seconds` after it is let
/// go, a punch putting out a head it turns by `knockout_turn` radians a second.
fn try_it(seed: u64, punching: bool, seconds: f64, knockout_turn: f64) -> Try {
    let mut world = fighters_at(0.46 + 0.10 * drawn(seed, 2));
    world.materials.knockout_turn = knockout_turn;
    let dt = world.materials.fixed_dt;
    let height = crate::world_frame().height;
    let limp_for = 1.0 + 1.5 * drawn(seed, 0);
    let back = seed.is_multiple_of(2);
    let size = if back { 90.0 } else { 15.0 } + 45.0 * drawn(seed, 1);
    let last = LET_GO + (seconds / dt) as usize;
    let mut out = Try::default();
    let mut was_down = [false; 2];
    let mut cross = false;
    let mut measured = world.head_blows(1).0;
    // The height its head was at as the punch under way was asked for.
    let mut thrown_at: Option<usize> = None;
    let (mut was_out, mut was_dazed) = (false, 0);
    for step in 0..last {
        if step == LET_GO {
            world.drop_fighter(1, limp_for, if back { size } else { -size });
        }
        let doing = |body| world.fighter_doing(body).unwrap_or_default();
        let (puncher, other) = (doing(0), doing(1));
        let state = match (other.fallen, other.getting_up) {
            (true, false) => 0,
            (true, true) => 1,
            _ => 2,
        };
        let mut keys = Vec::new();
        let free = puncher.punch.is_none() && puncher.step.is_none() && !puncher.fallen;
        if punching && step >= LET_GO + PUNCHES_AFTER && free {
            let stands = |body| world.fighter_stands(body).unwrap_or(0.0);
            if (stands(1) - stands(0)).abs() / height > REACH {
                keys.push((0, Move::StepIn));
            } else {
                keys.push((0, if cross { Move::Cross } else { Move::Jab }));
                cross = !cross;
                out.while_it[state].thrown += 1;
                let height = head_height(&world, 1);
                let at = HIGH.iter().filter(|&&high| height > high).count();
                out.by_height[at].0 += 1;
                thrown_at = Some(at);
            }
        }
        step_world(&mut world, &keys);
        if step < LET_GO {
            continue;
        }
        let now = &mut out.while_it[state];
        now.seconds += dt;
        for punch in world.landed_punches().iter().filter(|punch| punch.by == 0) {
            now.landed[punch.struck as usize] += 1;
            now.speeds += punch.speed;
            if let Some(at) = thrown_at.take() {
                out.by_height[at].1 += 1;
            }
        }
        let (blows, turn) = world.head_blows(1);
        if blows != measured {
            now.turns.push(turn);
            measured = blows;
        }
        let (is_out, dazed) = (world.knocked_out(1), world.rocked(1).0);
        if step > LET_GO && out.up_after.is_none() {
            out.put_out += u32::from(is_out && !was_out);
            out.dazed += dazed - was_dazed;
        }
        (was_out, was_dazed) = (is_out, dazed);
        let down = [0, 1].map(|body| world.fighter_fallen(body));
        out.down_for += if down[1] { dt } else { 0.0 };
        if was_down[1] && !down[1] && out.up_after.is_none() {
            out.up_after = Some((step - LET_GO) as f64 * dt);
        }
        out.down_again += u32::from(down[1] && !was_down[1] && out.up_after.is_some());
        out.other_fell[usize::from(!down[1])] += u32::from(down[0] && !was_down[0]);
        was_down = down;
    }
    out
}

/// What the one left standing does over the other.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    Waits,
    Walks,
    Leaves,
    Kicks,
    Punches,
}

/// What came of it.
#[derive(Clone, Default)]
struct WentOver {
    /// Seconds after the other was let go until he had him behind him and turned, if he did.
    past: Option<f64>,
    /// How far forward of where he stood as he began he stands at the end, in body heights, and was
    /// at the farthest back.
    went: [f64; 2],
    fell: u32,
    /// By how high the other's head was as the blow began (`HIGH`): how many he made, how many of
    /// them landed, what they drove into the belly or the chest in joules, and how many of them hurt.
    blows: [(u32, u32, f64, u32); HIGH.len() + 1],
    /// How many of his punches landed on the head, and how hard the hardest of them turned it, in radians
    /// a second.
    heads: (u32, f64),
    /// What tore in each of them after the other was let go: each fibre, where it was (`torn_where`), and how
    /// long after his last blow began; and how many joints came out of their places.
    torn: Vec<(String, f64)>,
    out_of_place: [usize; 2],
}

/// From how near to his middle a fighter kicks or punches one who lies there, in body heights.
const KICKS_FROM: f64 = 0.50;

/// Try `seed` of it for `seconds` after the other is let go, limp for at least `limp` of them, with the
/// blows from `near` his middle.
fn go_over(seed: u64, does: Over, seconds: f64, limp: f64, near: f64) -> WentOver {
    let mut world = fighters_at(0.50 + 0.12 * drawn(seed, 2));
    // To the left, so that there is floor behind the one who goes down: at the world's side, his lead
    // foot and hand against it, the other stood over him for as long as he lay there. And to the right, for one who walks away.
    let across = if does == Over::Leaves { 0.45 } else { -0.45 };
    world.move_across(across * crate::world_frame().height);
    let dt = world.materials.fixed_dt;
    let limp_for = limp + 2.0 * drawn(seed, 0);
    let size = 90.0 + 45.0 * drawn(seed, 1);
    let mut out = WentOver::default();
    let apart = |world: &World, body: usize| {
        let (rig, _) = fighter_of(world, body);
        (rig.hinges.iter())
            .filter(|&&joint| {
                world.bone_joints[joint].broken || world.bone_joints[joint].subluxated
            })
            .count()
    };
    let mut was = [0; 2];
    let (mut torn, mut began) = (Vec::new(), f64::NEG_INFINITY);
    let mut was_down = false;
    // The blow under way: how high the other's head was as it began, whether it has landed, and the
    // kick as it was last seen.
    let mut blow: Option<(usize, bool, Option<crate::Kicking>)> = None;
    let (mut began_at, mut waits): (Option<f64>, Option<usize>) = (None, None);
    let mut measured = world.head_blows(1).0;
    let tell = (std::env::var("RP_TELL"))
        .is_ok_and(|tries| tries.split(',').any(|one| one == seed.to_string()));
    if tell {
        world.weigh_contacts();
    }
    for step in 0..LET_GO + (seconds / dt) as usize {
        if step == LET_GO {
            was = [0, 1].map(|body| apart(&world, body));
            torn = torn_fibres(&world);
            world.drop_fighter(1, limp_for, size);
        }
        let me = world.fighter_doing(0).unwrap_or_default();
        let free = me.punch.is_none() && me.kick.is_none() && me.step.is_none() && !me.fallen;
        let faces = world.fighter_faces(0).unwrap_or(1.0);
        let mut keys = Vec::new();
        if step >= LET_GO + PUNCHES_AFTER && free && world.fighter_fallen(1) {
            let ahead = world.other_ahead(0).unwrap_or(0.0);
            let at = (HIGH.iter())
                .filter(|&&high| head_height(&world, 1) > high)
                .count();
            if does == Over::Waits {
            } else if does == Over::Walks {
                if faces > 0.0 {
                    keys.push((0, Move::StepIn));
                }
            } else if does == Over::Leaves {
                // (His step's key held, as a player holds it.)
                keys.push((0, Move::Walk(-faces as i8)));
            } else if ahead > near {
                keys.push((0, Move::StepIn));
            } else {
                let kicks = does == Over::Kicks;
                keys.push((0, if kicks { Move::Kick } else { Move::Punch }));
                // (The key waits until he stands where the blow reaches him: `World::goes_there_first`.)
                waits = Some(at);
            }
        }
        if let Some(at) = waits.filter(|_| !free && (me.kick.is_some() || me.punch.is_some())) {
            out.blows[at].0 += 1;
            began = step as f64 * dt;
            blow = Some((at, false, None));
            waits = None;
        }
        step_world(&mut world, &keys);
        if step < LET_GO {
            continue;
        }
        let now = world.fighter_doing(0).unwrap_or_default();
        if step >= LET_GO + PUNCHES_AFTER && faces > 0.0 {
            let stands = one_ai::stands_at(&read_fighter(&world, 0));
            let from = *began_at.get_or_insert(stands);
            out.went = [stands - from, out.went[1].min(stands - from)];
        }
        let (blows, turn) = world.head_blows(1);
        if blows != measured && does == Over::Punches {
            out.heads = (out.heads.0 + 1, out.heads.1.max(turn));
        }
        measured = blows;
        if tell {
            // Which parts of the two press on each other, and how hard, in newtons.
            let pushes = world.take_pushes();
            let name = |bone: usize| {
                let bone = &world.bones[bone];
                format!("{}'s {:?} {:?}", bone.body, bone.limb, bone.part)
            };
            let mut met: Vec<String> = (pushes.met.iter())
                .map(|&(a, b, push)| (a, b, distance(push, Vec2::default()) / dt))
                .filter(|&(.., newtons)| newtons > 20.0)
                .map(|(a, b, newtons)| format!("{} on {} {newtons:.0} N", name(a), name(b)))
                .collect();
            met.extend((pushes.skins.iter()).filter_map(|&(a, b, push)| {
                let newtons = distance(push, Vec2::default()) / dt;
                (newtons > 20.0).then(|| format!("skin {a:?} on {b:?} {newtons:.0} N"))
            }));
            if !met.is_empty() {
                let at = (step - LET_GO) as f64 * dt;
                println!("  {does:?} {seed} {at:.2} s: {}", met.join("; "));
            }
        }
        if tell && step % 12 == 0 {
            let ai = world.bodies[0].ai.as_ref().expect("his AI");
            let at = one_ai::stands_at(&read_fighter(&world, 0));
            if std::env::var("RP_SENSES").is_ok() {
                println!(
                    "senses {does:?} {seed} {step} {:?}",
                    world.ai_senses(0, ai).0
                );
            }
            println!(
                "  {does:?} {seed} {:.2} s: his middle {:+.2} ahead, head {:.2} up; he stands at {at:+.2}, his place {:+.2}, {:?}{}",
                (step - LET_GO) as f64 * dt,
                world.other_ahead(0).unwrap_or(f64::NAN),
                head_height(&world, 1),
                ai.place.unwrap_or(f64::NAN),
                ai.clip,
                if keys.is_empty() { String::new() } else { format!(", told {:?}", keys[0].1) },
            );
        }
        for landed in world
            .landed_punches()
            .iter()
            .filter(|landed| landed.by == 0)
        {
            if let Some((at, counted, _)) = blow.as_mut().filter(|_| does == Over::Punches) {
                if !*counted && matches!(landed.struck, Struck::Head | Struck::Body) {
                    *counted = true;
                    out.blows[*at].1 += 1;
                }
            }
        }
        if let (Some(kick), Some(last)) = (now.kick, blow.as_mut()) {
            last.2 = Some(kick);
        } else if let Some((at, _, Some(kick))) = blow {
            if kick.landed {
                out.blows[at].1 += 1;
                out.blows[at].2 += kick.hit;
                out.blows[at].3 += u32::from(kick.hit >= 60.0);
            }
            blow = None;
        }
        if let Some(kick) = now.kick.filter(|_| tell && step % 2 == 0) {
            println!(
                "  {does:?} {seed} {:.2} s: kick {:.2} s old, {}; {:.0} J, {:.0} low; feet {:.2?} up",
                (step - LET_GO) as f64 * dt,
                kick.age,
                if kick.landed { "landed" } else { "goes out" },
                kick.hit,
                kick.low,
                read_fighter(&world, 0).feet.map(|foot| foot.1),
            );
        }
        if tell && now.fallen && !was_down {
            println!(
                "  {does:?} {seed} {:.2} s: he goes down; knocked out {}, blows to his head {:?}, rocked {:?}, winded {:?}",
                (step - LET_GO) as f64 * dt,
                world.knocked_out(0),
                world.head_blows(0),
                world.rocked(0),
                world.winded(0),
            );
        }
        for index in torn_fibres(&world) {
            if !torn.contains(&index) {
                torn.push(index);
                let since = step as f64 * dt - began;
                out.torn.push((torn_where(&world, index), since));
                if tell {
                    println!(
                        "  {does:?} {seed} {:.2} s: tears {}, {since:.2} s after his blow began",
                        (step - LET_GO) as f64 * dt,
                        torn_where(&world, index)
                    );
                }
            }
        }
        if out.past.is_none() && world.fighter_faces(0) == Some(-1.0) {
            out.past = Some((step - LET_GO) as f64 * dt);
        }
        out.fell += u32::from(now.fallen && !was_down);
        was_down = now.fallen;
    }
    for (body, was) in was.into_iter().enumerate() {
        out.out_of_place[body] = apart(&world, body).saturating_sub(was);
    }
    out
}

/// Two fighters on their feet who stand in one another, their hips `near` body heights apart, as when
/// one has got up under the other: every part of each passes every part of the other until they are
/// clear (`World::note_passing_parts`). They have stood `steps` steps before it.
pub(super) fn in_one_another(near: f64, steps: usize) -> World {
    let mut world = fighters_at(0.56);
    for _ in 0..steps {
        step_world(&mut world, &[]);
    }
    let hips = |world: &World, body: usize| world.bones[fighter_of(world, body).0.pelvis].b.x;
    let (at, other) = (hips(&world, 1), hips(&world, 0));
    let to = other + near * fighter_of(&world, 0).1.height;
    // (Mirrored about one line and then about another, a body is moved across.)
    world.mirror(Some(1), at);
    world.mirror(Some(1), 0.5 * (at + to));
    let parts: std::collections::BTreeSet<(u8, u8)> = (world.bones.iter())
        .filter(|bone| !bone.splinter && !bone.pinned)
        .map(|bone| (bone.body, bone.sheet))
        .collect();
    for &a in parts.iter().filter(|part| part.0 == 0) {
        for &b in parts.iter().filter(|part| part.0 == 1) {
            world.passing_parts.push([a, b]);
        }
    }
    world.passing_through = true;
    world
}

/// Two who stand in one another step apart by themselves until they are clear of each other and neither goes through the other any
/// more, and neither falls for it.
#[test]
fn two_in_one_another_step_apart() {
    let apart = all_in_order(9, |index| {
        let near = [0.02, 0.1, 0.2][index % 3];
        let mut world = in_one_another(near, 60 + 7 * (index / 3));
        let mut fell = false;
        for _ in 0..120 {
            step_world(&mut world, &[]);
            fell |= [0, 1]
                .map(|body| world.fighter_fallen(body))
                .contains(&true);
        }
        let hips = |body: usize| world.bones[fighter_of(&world, body).0.pelvis].b.x;
        let apart = (hips(1) - hips(0)) / fighter_of(&world, 0).1.height;
        (apart, world.passing_through, fell)
    });
    assert!(
        (apart.iter()).all(|&(apart, in_him, fell)| apart > 0.20 && !in_him && !fell),
        "two seconds later, hip to hip, whether they still pass, and whether one fell: {apart:.2?}"
    );
}

/// How far apart the hips of two are who began in one another, every half second, no key pressed.
#[test]
#[ignore = "has two who stand in one another make room; run with --ignored --nocapture"]
fn print_making_room() {
    let tries: Vec<(f64, usize)> = [0.02, 0.1, 0.2, 0.3]
        .into_iter()
        .flat_map(|near| [60, 67, 75].map(|steps| (near, steps)))
        .collect();
    let told = all_in_order(tries.len(), |index| {
        let (near, steps) = tries[index];
        let mut world = in_one_another(near, steps);
        let mut apart = Vec::new();
        for step in 0..=240 {
            if step % 30 == 0 {
                let hips = |body: usize| world.bones[fighter_of(&world, body).0.pelvis].b.x;
                let height = fighter_of(&world, 0).1.height;
                let down = [0, 1]
                    .map(|body| world.fighter_fallen(body))
                    .contains(&true);
                let place = world.bodies[0]
                    .ai
                    .as_ref()
                    .and_then(|ai| ai.place)
                    .unwrap_or(f64::NAN);
                apart.push(format!(
                    "{:+.2}{} ({:+.2})",
                    (hips(1) - hips(0)) / height,
                    if down { "v" } else { "" },
                    place - one_ai::stands_at(&read_fighter(&world, 0))
                ));
            }
            step_world(&mut world, &[]);
        }
        format!("from {near:.2}: {}", apart.join(" "))
    });
    println!("{}", told.join("\n"));
}

/// A fighter told to step in and in walks over one who lies there and past him, and then faces him
/// from the other side; he hardly ever falls over him, and puts no joint of either out.
#[test]
fn he_walks_over_one_who_lies_there() {
    const TRIES: usize = 12;
    let went = all_in_order(TRIES, |index| {
        go_over(index as u64, Over::Walks, 7.0, 4.5, KICKS_FROM)
    });
    let past: Vec<f64> = went.iter().filter_map(|went| went.past).collect();
    let fell: u32 = went.iter().map(|went| went.fell).sum();
    println!("past him after {past:.1?} s; {fell} falls");
    assert!(
        past.len() >= 9,
        "{} of {TRIES} got past him: {past:.1?}",
        past.len()
    );
    assert!(fell <= 3, "{fell} of {TRIES} fell on the way");
    for (seed, went) in went.iter().enumerate() {
        assert_eq!(went.out_of_place, [0; 2], "try {seed}");
    }
}

/// A fighter told to walk away from one who lies there goes on until the man is well out of
/// reach, as he does from one who stands. (For a day he took one step back and stood: nobody who practised had
/// stepped away from a man on the floor any more, `pair_env.LEAVES`.)
#[test]
fn he_walks_away_from_one_who_lies_there() {
    const TRIES: usize = 12;
    let went = all_in_order(TRIES, |index| {
        go_over(index as u64, Over::Leaves, 3.5, 3.5, KICKS_FROM)
    });
    let back: Vec<f64> = went.iter().map(|went| went.went[0]).collect();
    let fell: u32 = went.iter().map(|went| went.fell).sum();
    println!("three seconds later he stands {back:.2?} from where he was; {fell} falls");
    let far = back.iter().filter(|&&back| back < -0.45).count();
    assert!(far >= 11, "{far} of {TRIES} got away: {back:.2?}");
    assert!(fell <= 1, "{fell} of {TRIES} fell on the way");
}

/// A fighter told to kick, or to punch, one who was just knocked back onto the floor, far out of his reach,
/// goes to him first and hurts him there: a kick drives enough into his belly or his chest, a punch reaches his
/// head. (Until 2027-01-02 2 kicks in 37 hurt one who lay flat, and of 77 punches none came to his head.)
#[test]
fn he_hurts_one_who_lies_there() {
    const TRIES: usize = 8;
    let strikes = |does: Over| {
        all_in_order(TRIES, |index| {
            go_over(index as u64, does, 6.0, 5.0, STRIKE_WALKS)
        })
    };
    let (kicked, punched) = (strikes(Over::Kicks), strikes(Over::Punches));
    let all = |tries: &[WentOver]| {
        (tries.iter().flat_map(|went| went.blows))
            .fold((0, 0), |all, (made, .., hurt)| (all.0 + made, all.1 + hurt))
    };
    let ((kicks, hurt), (punches, _)) = (all(&kicked), all(&punched));
    let heads: u32 = punched.iter().map(|went| went.heads.0).sum();
    let hardest = punched.iter().map(|went| went.heads.1).fold(0.0, f64::max);
    let fell: u32 = (kicked.iter().chain(&punched)).map(|went| went.fell).sum();
    println!(
        "{hurt} of {kicks} kicks hurt him; {heads} of {punches} punches came to his head, the hardest \
         turning it by {hardest:.0} rad/s; {fell} falls in {} tries",
        2 * TRIES
    );
    assert!(
        hurt * 6 >= kicks && hurt >= 2,
        "{hurt} of {kicks} kicks hurt"
    );
    assert!(heads >= 6, "{heads} of {punches} punches came to his head");
    assert!(fell <= 5, "{fell} falls in {} tries", 2 * TRIES);
}

#[test]
#[ignore = "walks over a fighter who lies there, and kicks and punches him; run with --ignored --nocapture"]
fn print_over_the_fallen() {
    let number = |name: &str, default: f64| {
        std::env::var(name).map_or(default, |text| text.parse().expect("a number"))
    };
    let each = (number("RP_TRIES", 60.0) as usize).div_ceil(5);
    let (limp, near) = (number("RP_LIMP", 1.5), number("RP_NEAR", KICKS_FROM));
    let kinds = [
        Over::Waits,
        Over::Walks,
        Over::Leaves,
        Over::Kicks,
        Over::Punches,
    ];
    let does = std::env::var("RP_DOES").unwrap_or_default().to_lowercase();
    let kinds: Vec<Over> = (kinds.into_iter())
        .filter(|kind| does.is_empty() || does.contains(&format!("{kind:?}").to_lowercase()))
        .collect();
    let all = all_in_order(kinds.len() * each, |index| {
        go_over(
            (index % each) as u64,
            kinds[index / each],
            limp + 4.5,
            limp,
            near,
        )
    });
    for (does, tries) in kinds.iter().zip(all.chunks(each)) {
        let sum = |of: fn(&WentOver) -> usize| tries.iter().map(of).sum::<usize>();
        let mut past: Vec<f64> = tries.iter().filter_map(|went| went.past).collect();
        past.sort_by(f64::total_cmp);
        let mut went: Vec<[f64; 2]> = tries.iter().map(|went| went.went).collect();
        went.sort_by(|a, b| a[0].total_cmp(&b[0]));
        println!(
            "{does:?}: past him in {} of {each}, after {:.1} s at the middle; he stands {:+.2} from where he began at the middle, {:+.2} the farthest back; he fell {} times; {} fibres tore, joints out {} and {}",
            past.len(),
            past.get(past.len() / 2).copied().unwrap_or(f64::NAN),
            went[went.len() / 2][0],
            went.iter().map(|went| went[1]).fold(0.0, f64::min),
            tries.iter().map(|went| went.fell).sum::<u32>(),
            sum(|went| went.torn.len()),
            sum(|went| went.out_of_place[0]),
            sum(|went| went.out_of_place[1]),
        );
        let mut places = std::collections::BTreeMap::<&str, (usize, f64, usize)>::new();
        for went in tries {
            let mut here = std::collections::BTreeSet::new();
            for (place, since) in &went.torn {
                let known = places.entry(place).or_default();
                (known.0, known.1) = (known.0 + 1, known.1 + since.min(9.0));
                known.2 += usize::from(here.insert(place));
            }
        }
        let mut places: Vec<_> = places.into_iter().collect();
        places.sort_by_key(|(_, (count, ..))| std::cmp::Reverse(*count));
        for (place, (count, since, of)) in places {
            println!(
                "  torn: {count} of {place}, in {of} tries, {:.2} s after a blow began on average",
                since / count as f64
            );
        }
        if matches!(does, Over::Waits | Over::Walks | Over::Leaves) {
            continue;
        }
        let heights: Vec<String> = (0..=HIGH.len())
            .map(|at| {
                let all = tries.iter().fold((0, 0, 0.0, 0), |all, went| {
                    let (made, landed, joules, hurt) = went.blows[at];
                    (all.0 + made, all.1 + landed, all.2 + joules, all.3 + hurt)
                });
                let from = if at == 0 { 0.0 } else { HIGH[at - 1] };
                let drove = if *does == Over::Kicks {
                    format!(
                        " with {:.0} J, {} hurt",
                        all.2 / f64::from(all.1.max(1)),
                        all.3
                    )
                } else {
                    String::new()
                };
                format!("over {from:.2}: {} of {} land{drove}", all.1, all.0)
            })
            .collect();
        println!("  by how high the other's head was: {}", heights.join("; "));
        if *does == Over::Punches {
            println!(
                "  {} landed on the head, the hardest turning it by {:.0} rad/s",
                tries.iter().map(|went| went.heads.0).sum::<u32>(),
                tries.iter().map(|went| went.heads.1).fold(0.0, f64::max)
            );
        }
    }
}

/// A fighter who is down is hit as one who stands. Told to punch on, the other
/// does, and now and then lands one on his head as he gets up, which puts him
/// out again where it turns the head far enough, here at less than a third of
/// the limit. The floor he falls on, and his own way up, never do, though they
/// turn his head as far: with nobody punching, none of the same falls does.
#[test]
fn a_punch_puts_out_a_fighter_who_is_down_and_his_fall_does_not() {
    const TRIES: usize = 12;
    let played =
        |punching: bool| all_in_order(TRIES, |index| try_it(index as u64, punching, 6.0, 10.0));
    let (punched, left_alone) = (played(true), played(false));
    let put_out = |tries: &[Try]| tries.iter().map(|came| came.put_out).sum::<u32>();
    let landed: u32 = (punched.iter())
        .flat_map(|came| &came.while_it[..2])
        .map(|now| now.landed[Struck::Head as usize])
        .sum();
    println!(
        "{landed} punches landed on a head that was down and put it out {} times",
        put_out(&punched)
    );
    assert!(landed > 0 && put_out(&punched) > 0);
    assert_eq!(put_out(&left_alone), 0, "a fall put its own fighter out");
}

/// A blow that dazes a fighter who is down has his muscles lapse there as it
/// does on his feet, and they come back whole within a second and a half, for
/// him to get up with; one that dazed him before he went down leaves them to
/// him.
#[test]
fn a_daze_on_the_floor_passes() {
    let mut world = fighters_at(1.3);
    let dt = world.materials.fixed_dt;
    let go_on = |world: &mut World, seconds: f64| {
        for _ in 0..(seconds / dt).round() as usize {
            step_world(world, &[]);
        }
    };
    go_on(&mut world, 2.0);
    world.rock(1, 30.0);
    assert!(world.rock_tone(1) < 0.2, "dazed on his feet");
    go_on(&mut world, 0.1);
    world.drop_fighter(1, 0.2, 60.0);
    go_on(&mut world, 0.3);
    assert!(world.fighter_fallen(1) && !world.knocked_out(1));
    assert_eq!(world.rock_tone(1), 1.0, "dazed before he went down");
    world.rock(1, 30.0);
    assert!(world.rock_tone(1) < 0.2, "dazed on the floor");
    let mut lasted = 0.0;
    while world.rock_tone(1) < 1.0 {
        assert!(world.fighter_fallen(1), "he stood up dazed");
        go_on(&mut world, dt);
        lasted += dt;
    }
    assert!((1.0..1.5).contains(&lasted), "it lasted {lasted:.2} s");
}

#[test]
#[ignore = "punches a fighter who is down again and again; run with --ignored --nocapture"]
fn print_hits_on_the_fallen() {
    let count: usize =
        std::env::var("RP_TRIES").map_or(96, |count| count.parse().expect("a count"));
    let tell = std::env::var("RP_TELL").is_ok();
    for (name, punching) in [
        ("the other goes on punching", true),
        ("the other stands and waits", false),
    ] {
        let limit = Materials::default().knockout_turn;
        let tries = all_in_order(count, |index| {
            try_it(index as u64, punching, SECONDS, limit)
        });
        println!("{name}, {count} tries of {SECONDS:.0} s:");
        if tell {
            for (seed, came) in tries.iter().enumerate() {
                println!(
                    "  try {seed}: up after {:?}, down again {}, the other fell {:?}, landed {:?}",
                    came.up_after.map(|up| (up * 10.0).round() / 10.0),
                    came.down_again,
                    came.other_fell,
                    came.while_it.each_ref().map(|now| now.landed)
                );
            }
        }
        for (state, words) in DOING.iter().enumerate() {
            let all: Vec<&Punches> = tries.iter().map(|came| &came.while_it[state]).collect();
            let seconds: f64 = all.iter().map(|now| now.seconds).sum();
            let thrown: u32 = all.iter().map(|now| now.thrown).sum();
            let landed =
                |part: Struck| -> u32 { all.iter().map(|now| now.landed[part as usize]).sum() };
            let every: u32 = all.iter().flat_map(|now| now.landed).sum();
            let speeds: f64 = all.iter().map(|now| now.speeds).sum();
            let mut turns: Vec<f64> = all.iter().flat_map(|now| now.turns.clone()).collect();
            turns.sort_by(f64::total_cmp);
            let turned = |share: f64| {
                turns
                    .get(((turns.len() as f64 * share) as usize).min(turns.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(0.0)
            };
            println!(
                "  {words:<11} {:5.1} s a try: {thrown:4} thrown, {every:4} landed ({:.0}%): head {} body {} leg {}, at {:.1} m/s; the head turned {:.1} rad/s at the middle, {:.1} the hardest tenth, past 34 {} times",
                seconds / count as f64,
                100.0 * f64::from(every) / f64::from(thrown.max(1)),
                landed(Struck::Head),
                landed(Struck::Body),
                landed(Struck::Leg),
                speeds / f64::from(every.max(1)),
                turned(0.5),
                turned(0.9),
                turns.iter().filter(|&&turn| turn > 34.0).count(),
            );
        }
        let mut up: Vec<f64> = tries.iter().filter_map(|came| came.up_after).collect();
        up.sort_by(f64::total_cmp);
        println!(
            "  stood again in {} of {count}, after {:.1} s at the middle and {:.1} the slowest tenth; went down again {} times; the other fell {} times while it was down and {} after",
            up.len(),
            up.get(up.len() / 2).copied().unwrap_or(f64::NAN),
            up.get(up.len() * 9 / 10).copied().unwrap_or(f64::NAN),
            tries.iter().map(|came| came.down_again).sum::<u32>(),
            tries.iter().map(|came| came.other_fell[0]).sum::<u32>(),
            tries.iter().map(|came| came.other_fell[1]).sum::<u32>(),
        );
        println!(
            "  before it stood again a punch dazed it {} times and put it out {}; it was down {:.0}% of the time, the longest {:.1} s",
            tries.iter().map(|came| came.dazed).sum::<u32>(),
            tries.iter().map(|came| came.put_out).sum::<u32>(),
            100.0 * tries.iter().map(|came| came.down_for).sum::<f64>() / (SECONDS * count as f64),
            tries.iter().map(|came| came.down_for).fold(0.0, f64::max),
        );
        let heights: Vec<String> = (0..=HIGH.len())
            .map(|at| {
                let (thrown, landed) = tries.iter().fold((0, 0), |all, came| {
                    (all.0 + came.by_height[at].0, all.1 + came.by_height[at].1)
                });
                let from = if at == 0 { 0.0 } else { HIGH[at - 1] };
                format!("over {from:.2}: {landed} of {thrown}")
            })
            .collect();
        println!("  landed, by how high its head was: {}", heights.join(", "));
    }
}
