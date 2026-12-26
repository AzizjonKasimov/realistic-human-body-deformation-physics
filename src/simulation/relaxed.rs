//! The doctors' test of a relaxed leg, on a knocked-out fighter: its thigh is
//! held, its lower leg is let go, and the leg swings until it rests
//! (Wartenberg's pendulum test). A tensed or a stiff leg swings short and soon
//! stops, so the swings tell whether a limp fighter's joints turn as freely as
//! a relaxed person's, and no more freely. The same test of a relaxed arm, the
//! upper arm held and the forearm let go (Lin et al. 2003,
//! doi:10.1053/apmr.2003.50066), on a fighter whose arm alone hangs limp.
//! Tests only.
//!
//! A knocked-out fighter's joints have no damping of their own, which read as
//! a mistake: a limp limb was meant to keep a quarter of its braced damping
//! (as his back does, `spine::LIMP_DAMPING_SHARE`). Tried so (2026-12-23), a quarter of a
//! fighter's is 10 N m s/rad at the knee, over ten times what a relaxed knee
//! has: its lower leg sank to rest in 2.7 s and never swung back. With none,
//! slowed only by the drag on its flesh and bones, it swings as a person's.

use super::ai_fighters::built_in_body;
use super::many_falls::joint_by_joint;
use super::*;

/// How far from hanging straight down the lower leg is let go, in degrees, as
/// far as a relaxed person's is from where it comes to rest (Valle et al.
/// 2006: a first swing of 99.3 degrees, 1.8 times that).
const LET_GO: f64 = 55.0;

/// How long it is watched, in seconds: seven half swings, of 0.66 s each.
const WATCHED: f64 = 5.0;

/// How a knocked-out fighter's lower leg swung.
struct Swung {
    /// How far its first swing went, for each degree from where it was let go
    /// to where it comes to rest: doctors' relaxation index.
    first: f64,
    /// How much of each half swing the next one kept, over the first seven.
    kept: f64,
    /// How long it took there and back the first time, against a stiff leg of
    /// its weight swinging through a small angle with nothing slowing it.
    slower: f64,
}

impl Swung {
    fn told(&self) -> String {
        let told = format!(
            "its first swing goes {:.2} times as far as it hung from rest, each half swing keeps {:.2} of the one before, and it takes {:.2} times as long as a stiff one of its weight",
            self.first, self.kept, self.slower
        );
        println!("{told}");
        told
    }
}

/// Turns the one fighter of `world` by `angle` about `about` and moves it by
/// `by`, at rest. Its shape as built (`home`) stays where it was, as in a
/// fall: the skin's rest tension is turned from there with each bone
/// (`World::pull_outline_round`), and pulled the leg up when it was moved too.
fn turn_fighter(world: &mut World, about: Vec2, angle: f64, by: Vec2) {
    let (sin, cos) = (libm::sin(angle), libm::cos(angle));
    let place = |at: Vec2| {
        let from = subtract(at, about);
        Vec2 {
            x: about.x + from.x * cos - from.y * sin + by.x,
            y: about.y + from.x * sin + from.y * cos + by.y,
        }
    };
    for point in &mut world.points {
        point.position = place(point.position);
        point.previous = point.position;
    }
    for bone in &mut world.bones {
        (bone.a, bone.b) = (place(bone.a), place(bone.b));
        (bone.previous_a, bone.previous_b) = (bone.a, bone.b);
    }
}

/// How long a stiff leg takes there and back through a small angle about the
/// knee at `knee`, from what the bones `leg` and their flesh weigh and where.
fn stiff_period(world: &World, leg: &[usize], knee: Vec2) -> f64 {
    let (mut moment, mut second) = (0.0, 0.0);
    let mut weigh = |at: Vec2, mass: f64| {
        let off = distance(at, knee);
        moment += mass * off;
        second += mass * off * off;
    };
    for &bone in leg {
        let bone = &world.bones[bone];
        weigh(bone.a, bone.mass * 0.5);
        weigh(bone.b, bone.mass * 0.5);
    }
    for (point, hold) in world.points.iter().zip(&world.point_holds) {
        for slot in 0..2 {
            if leg.contains(&hold.posture.bones[slot]) {
                weigh(point.position, point.mass * hold.posture.weights[slot]);
            }
        }
    }
    2.0 * PI * (second / (moment * world.gravity_px())).sqrt()
}

/// What swings: the lower leg of a fighter knocked out, or the forearm of one
/// whose arm alone has let go, as a break or a torn shoulder makes it.
#[derive(Clone, Copy, PartialEq)]
enum Swings {
    LowerLeg,
    Forearm,
}

/// Knocks a fighter out, or lets its lead arm go, turns it in the air and
/// lets go of its lead lower leg or forearm, everything else of it held. (The
/// rear ones swing alike.) `changed` is laid over its body: on a skeleton solved
/// whole, as the game's fighters are, or `joint_by_joint`.
fn let_go(what: Swings, changed: &[(String, String)]) -> Swung {
    let mut materials = Materials {
        reuse_soft_work: true,
        ..Materials::default()
    };
    for laid in [&built_in_body()[..], changed] {
        crate::apply_settings(&mut materials, laid).expect("the AI's own settings");
    }
    let mut world = create_side_fighter_in(crate::world_frame(), materials);
    let dt = world.materials.fixed_dt;
    let rig = world.bodies[0].fighter.clone().expect("a fighter");
    let leg = match what {
        Swings::LowerLeg => {
            let mut leg = vec![rig.shins[0], rig.feet[0]];
            // The toes of a whole foot are part of it (`feet.rs`).
            leg.extend(rig.toes.map(|toes| toes[0]));
            leg
        }
        Swings::Forearm => vec![rig.forearms[0], rig.hands[0]],
    };
    let hangs = |world: &World| {
        let shin = world.bones[leg[0]];
        libm::atan2(shin.b.x - shin.a.x, shin.b.y - shin.a.y).to_degrees()
    };
    // It faces right, so leaning back turns its legs up to the right, and the
    // knee bends as the lower leg falls. So does its forearm, bent up in its
    // guard: the elbow opens as it falls.
    let knee = world.bones[leg[0]].a;
    let lean = (hangs(&world) - LET_GO).to_radians();
    let up = Vec2 {
        x: 0.0,
        y: world.floor_y() - 300.0 - knee.y,
    };
    turn_fighter(&mut world, knee, lean, up);
    world.put_on_skeletons();
    match what {
        Swings::LowerLeg => world.drop_fighter(0, f64::INFINITY, 0.0),
        Swings::Forearm => world.let_limb_go(0, world.bones[leg[0]].limb),
    }
    // The rest is held as a table's edge holds a thigh: put back at every
    // step, on its way up as fast as it falls back within the step, its bones
    // too heavy for the leg to move. A pinned bone would not do: a joint holds
    // it without its flesh (`World::holds_sides`), as no fighter's joint does.
    let rise = world.gravity_px() * dt * dt * 0.5;
    let lifted = |at: Vec2| Vec2 {
        x: at.x,
        y: at.y + rise,
    };
    let bones: Vec<(usize, [Vec2; 2])> = (0..world.bones.len())
        .filter(|index| !leg.contains(index))
        .map(|index| (index, [world.bones[index].a, world.bones[index].b]))
        .collect();
    let points: Vec<(usize, Vec2)> = (0..world.points.len())
        .filter(|&index| {
            let on = world.point_holds[index].posture;
            (0..2).all(|slot| on.weights[slot] <= 0.0 || !leg.contains(&on.bones[slot]))
        })
        .map(|index| (index, world.points[index].position))
        .collect();
    let whole = materials.one_skeleton;
    let stiff = stiff_period(&world, &leg, world.bones[leg[0]].a);
    if whole {
        world.hold_skeleton_but(&leg);
    } else {
        for (index, _) in &bones {
            world.bones[*index].mass *= 1000.0;
        }
    }
    let mut angles = vec![hangs(&world)];
    for _ in 0..(WATCHED / dt) as usize {
        for &(index, [a, b]) in bones.iter().filter(|_| !whole) {
            let bone = &mut world.bones[index];
            (bone.a, bone.b) = (a, b);
            (bone.previous_a, bone.previous_b) = (lifted(a), lifted(b));
        }
        for &(index, at) in &points {
            let point = &mut world.points[index];
            (point.position, point.previous) = (at, lifted(at));
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        angles.push(hangs(&world));
    }
    assert!(
        world.muscles_let_go(0, world.bones[leg[0]].limb),
        "it came to"
    );
    // Where it turns back, from where it was let go.
    let mut turns = vec![(0, angles[0])];
    for step in 1..angles.len() - 1 {
        let [before, now, after] = [step - 1, step, step + 1].map(|at| angles[at]);
        let far = (now - turns[turns.len() - 1].1).abs() > 0.5;
        if (now - before) * (after - now) <= 0.0 && far {
            turns.push((step, now));
        }
    }
    let half: Vec<f64> = turns
        .windows(2)
        .map(|pair| (pair[1].1 - pair[0].1).abs())
        .collect();
    assert!(half.len() >= 7, "it swung only {} ways", half.len());
    let rest = (turns[half.len()].1 + turns[half.len() - 1].1) * 0.5;
    Swung {
        first: half[0] / (angles[0] - rest).abs(),
        kept: libm::pow(half[6] / half[0], 1.0 / 6.0),
        slower: turns[2].0 as f64 * dt / stiff,
    }
}

/// A knocked-out fighter's lower leg swings as a healthy, relaxed person's.
/// Theirs swings at first 1.8 times as far as from where it was let go to
/// where it comes to rest (1.74 to 1.98 on average, by how 15 adults were
/// tested: Mayer et al. 2024, doi:10.18071/isz.77.0303; 1.8 in 9 women, 1.4 to
/// 2.4: Valle et al. 2006, doi:10.1186/1471-2474-7-89), and each half swing
/// keeps about 0.8 of the one before: 0.79 of the first (Valle et al.), and
/// 0.77 over the 6 to 7 swings until one is under 3% of the first (Mayer et
/// al.; 0.70 to 0.81 within a standard deviation of those). The fighter's goes
/// 1.8 to 1.9 times as far and keeps 0.81 to 0.83, on its own body and on six
/// built slightly another way. With a hundredth of its braced damping it kept
/// 0.61, and with a quarter it did not swing back. The game's fighters, and one
/// whose joints are solved one by one, as the sandbox's boxer's are.
#[test]
fn a_knocked_out_fighters_leg_swings_as_a_relaxed_persons() {
    for changed in [Vec::new(), joint_by_joint()] {
        let swung = let_go(Swings::LowerLeg, &changed);
        let told = swung.told();
        assert!((1.6..2.0).contains(&swung.first), "{changed:?}: {told}");
        assert!((0.70..0.87).contains(&swung.kept), "{changed:?}: {told}");
        // Its weight alone turns it, or this is no test of its joints: through
        // this wide an angle a stiff leg takes 1.05 times as long as through a
        // small one.
        assert!((1.0..1.2).contains(&swung.slower), "{changed:?}: {told}");
    }
}

/// The forearm of an arm that hangs from a break, or from a torn shoulder,
/// swings to and fro about its elbow, as a relaxed person's does and as the
/// leg above. With a quarter of its braced damping, 3.3 N m s/rad, over four
/// times what a relaxed elbow has (0.76, Gomi and Osu 1998), it sank to rest
/// and never swung back.
#[test]
fn a_limp_arms_forearm_swings_as_a_relaxed_persons() {
    for changed in [Vec::new(), joint_by_joint()] {
        let swung = let_go(Swings::Forearm, &changed);
        let told = swung.told();
        assert!((1.6..2.0).contains(&swung.first), "{changed:?}: {told}");
        assert!((0.70..0.90).contains(&swung.kept), "{changed:?}: {told}");
    }
}

/// What is wrong with an arm that hangs limp.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hurt {
    ShoulderSlipped,
    ElbowTorn,
    ForearmBroken,
}

/// Lets the lead arm of a lone boxer go, hurt as `hurts` says, everything else
/// of him held, and tells how far the elbow hangs under the shoulder, as a
/// share of the upper arm's length, each tenth of a second for `seconds`, and
/// how hard each phase of the engine pushed him as a whole over the last
/// second, in newtons: one that moves only his own parts against each other
/// pushes him not at all.
fn hang_hurt(hurts: &[Hurt], seconds: f64) -> (Vec<f64>, Vec<(&'static str, Vec2)>) {
    let mut world = create_lone_boxer(Materials::default());
    let dt = world.materials.fixed_dt;
    let rig = world.bodies[0].fighter.clone().expect("a fighter");
    let limb = world.bones[rig.upper_arms[0]].limb;
    let hinge = |hinge: fn(crate::profile::Side) -> crate::profile::Hinge| {
        rig.hinge(hinge(crate::profile::Side::BOTH[0]))
    };
    let (shoulder, elbow) = (
        hinge(crate::profile::Hinge::Shoulder),
        hinge(crate::profile::Hinge::Elbow),
    );
    for hurt in hurts {
        match hurt {
            Hurt::ShoulderSlipped => {
                world.bone_joints[shoulder].subluxated = true;
                world.bone_joints[shoulder].subluxation = 0.5;
            }
            Hurt::ElbowTorn => world.bone_joints[elbow].broken = true,
            Hurt::ForearmBroken => {
                let toward = Vec2 { x: -1.0, y: 0.0 };
                world.fracture_bone(rig.forearms[0], 0.5, toward, 4000.0);
            }
        }
    }
    world.let_limb_go(0, limb);
    let of_the_arm = |world: &World, bone: usize| world.bones[bone].limb == limb;
    let bones: Vec<(usize, [Vec2; 2])> = (0..world.bones.len())
        .filter(|&index| !of_the_arm(&world, index))
        .map(|index| (index, [world.bones[index].a, world.bones[index].b]))
        .collect();
    let sheets: Vec<u8> = (world.bones.iter())
        .filter(|bone| bone.limb == limb)
        .map(|bone| bone.sheet)
        .collect();
    let points: Vec<(usize, Vec2)> = (0..world.points.len())
        .filter(|&index| !sheets.contains(&world.points[index].sheet))
        .map(|index| (index, world.points[index].position))
        .collect();
    for (index, _) in &bones {
        world.bones[*index].mass *= 1000.0;
    }
    let mut hang = Vec::new();
    let steps = (seconds / dt) as usize;
    for step in 0..steps {
        if step + 60 == steps {
            world.weigh_pushes(true);
        }
        for &(index, [a, b]) in &bones {
            let bone = &mut world.bones[index];
            (bone.a, bone.b, bone.previous_a, bone.previous_b) = (a, b, a, b);
        }
        for &(index, at) in &points {
            let point = &mut world.points[index];
            (point.position, point.previous) = (at, at);
        }
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        if step % 6 == 5 {
            let arm = &world.bones[rig.upper_arms[0]];
            hang.push((arm.b.y - arm.a.y) / arm.rest_length);
        }
    }
    let pushes = world.take_pushes();
    let force = |push: Vec2| scale(push, 1.0 / (60.0 * dt));
    let told = (pushes.phases.iter())
        .map(|(name, bodies)| (*name, force(bodies[0])))
        .collect();
    (hang, told)
}

/// What can be hurt in an arm that has let go, alone and together.
const HURT_ARMS: [&[Hurt]; 8] = [
    &[],
    &[Hurt::ShoulderSlipped],
    &[Hurt::ElbowTorn],
    &[Hurt::ForearmBroken],
    &[Hurt::ElbowTorn, Hurt::ForearmBroken],
    &[Hurt::ShoulderSlipped, Hurt::ElbowTorn],
    &[Hurt::ShoulderSlipped, Hurt::ForearmBroken],
    &[Hurt::ShoulderSlipped, Hurt::ElbowTorn, Hurt::ForearmBroken],
];

/// An arm that has let go swings down and comes to rest hanging from its
/// shoulder, whatever is hurt in it. Before the pieces of a broken bone and
/// the skin over them pushed back on what they push (`pieces.rs`,
/// `World::give_outline_back`), every arm with a broken forearm came to rest
/// 35 to 50 degrees from hanging, and on a free body went on swinging over its
/// owner's head.
#[test]
fn a_limp_arm_hangs_whatever_is_hurt_in_it() {
    let rests = super::on_all_cores::all_in_order(HURT_ARMS.len(), |index| {
        let (hang, _) = hang_hurt(HURT_ARMS[index], 6.0);
        let last = &hang[hang.len() - 10..];
        last.iter().sum::<f64>() / last.len() as f64
    });
    for (hurts, rest) in HURT_ARMS.iter().zip(rests) {
        println!("{hurts:?}: the elbow hangs {rest:.2} of the upper arm's length down");
        assert!(
            rest > 0.92,
            "an arm hurt so, {hurts:?}, rests with its elbow only {rest:.2} of its length down"
        );
    }
}

#[test]
#[ignore]
fn print_limp_arms() {
    let told = super::on_all_cores::all_in_order(HURT_ARMS.len(), |index| {
        let (hang, pushes) = hang_hurt(HURT_ARMS[index], 6.0);
        let line: Vec<String> = hang.iter().step_by(3).map(|h| format!("{h:+.1}")).collect();
        let mut pushes: Vec<String> = (pushes.iter())
            .filter(|(_, force)| hypot(force.x, force.y) > 0.5)
            .map(|(name, force)| format!("{name} ({:+.1}, {:+.1})", force.x, force.y))
            .collect();
        pushes.sort();
        format!(
            "{:?}:\n  {}\n  pushes him by, in N across and down: {}",
            HURT_ARMS[index],
            line.join(" "),
            pushes.join(", ")
        )
    });
    println!("{}", told.join("\n"));
}

/// A knocked-out fighter's head hangs: with its trunk held as it stands, the chin
/// sinks toward the chest and stays there. Relaxed men's necks bend to the end of
/// their range under less than 10 N m (McGill et al. 1994,
/// doi:10.1016/0268-0033(94)90021-3), and the head, its middle in front of the
/// neck, weighs on it with 1.5 N m upright and more the further it leans. While
/// the pull that holds the skin's outline pushed the skull and nothing back
/// (`World::pull_outline_round`), it held the head up with twice its weight: a
/// limp head came 25 degrees forward, one with a face 13 back, and a knocked-out
/// boxer sat on as if he hung by his hair.
#[test]
fn a_knocked_out_fighters_head_hangs_forward() {
    let mut world = create_side_fighters_with(Materials::default(), 1.3, &built_in_body());
    world.drop_fighter(0, 60.0, 0.0);
    let rig = world.bodies[0].fighter.clone().expect("a fighter");
    let hangs = [rig.skull, rig.cervical];
    for (index, bone) in world.bones.iter_mut().enumerate() {
        bone.pinned |= bone.body == 0 && !hangs.contains(&index);
    }
    for (point, hold) in world.points.iter_mut().zip(&world.point_holds) {
        point.pinned |= point.body == 0 && !hangs.contains(&hold.posture.bones[0]);
    }
    let lean = |world: &World| {
        let skull = world.bones[rig.skull];
        libm::atan2(skull.b.x - skull.a.x, skull.a.y - skull.b.y).to_degrees()
    };
    let stood = lean(&world);
    let dt = world.materials.fixed_dt;
    let mut leaned = Vec::new();
    for _ in 0..4 {
        for _ in 0..30 {
            world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
        }
        leaned.push(lean(&world) - stood);
    }
    println!("each half second, the head leans further forward by {leaned:.0?} degrees");
    for forward in &leaned[1..] {
        assert!(
            (15.0..70.0).contains(forward),
            "the head hangs {forward:.0} degrees further forward than it stood"
        );
    }
}
