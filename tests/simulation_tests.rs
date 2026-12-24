use realistic_physics as rp;

fn fail(message: &str) {
    panic!("FAIL: {message}");
}

/// The sandbox's boxer as he is built.
fn boxer() -> rp::World {
    rp::create_lone_boxer(rp::Materials::default())
}

/// How far outside the flesh of `sheet` the place `at` lies, in pixels: 0 inside
/// a triangle of its skin.
fn outside_the_sheet(world: &rp::World, sheet: u8, at: rp::Vec2) -> f64 {
    let points = world.points();
    world
        .triangles()
        .iter()
        .filter(|triangle| {
            triangle.layer == rp::TissueLayer::Skin && points[triangle.a].sheet == sheet
        })
        .map(|triangle| {
            let [a, b, c] = [triangle.a, triangle.b, triangle.c].map(|i| points[i].home);
            let side =
                |p: rp::Vec2, q: rp::Vec2| (q.x - p.x) * (at.y - p.y) - (q.y - p.y) * (at.x - p.x);
            let sides = [side(a, b), side(b, c), side(c, a)];
            if sides.iter().all(|&side| side >= 0.0) || sides.iter().all(|&side| side <= 0.0) {
                return 0.0;
            }
            [(a, b), (b, c), (c, a)]
                .iter()
                .map(|&(p, q)| {
                    let (dx, dy) = (q.x - p.x, q.y - p.y);
                    let t = (((at.x - p.x) * dx + (at.y - p.y) * dy) / (dx * dx + dy * dy))
                        .clamp(0.0, 1.0);
                    (at.x - p.x - dx * t).hypot(at.y - p.y - dy * t)
                })
                .fold(f64::INFINITY, f64::min)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Flesh is tied to flesh and bone only through the flesh of its own part: no
/// tie of skin to muscle or muscle to bone reaches across a gap in it, as under
/// the chin.
#[test]
fn flesh_is_tied_only_through_flesh() {
    let world = boxer();
    let points = world.points();
    let check = |what: &str, sheet: u8, a: rp::Vec2, b: rp::Vec2| {
        for step in 1..8 {
            let t = f64::from(step) / 8.0;
            let at = rp::Vec2 {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
            };
            let out = outside_the_sheet(&world, sheet, at);
            assert!(
                out < 1.5,
                "a {what} of sheet {sheet} runs {out:.1} px outside it at ({:.0}, {:.0})",
                at.x,
                at.y
            );
        }
    };
    for tie in world.attachments() {
        let (skin, muscle) = (&points[tie.skin_point], &points[tie.muscle_point]);
        assert_eq!(skin.sheet, muscle.sheet, "a tie joins two parts of him");
        check("tie of skin to muscle", skin.sheet, skin.home, muscle.home);
    }
    for tie in world.bone_attachments() {
        let bone = &world.bones()[tie.bone];
        let point = &points[tie.point];
        let (ax, ay) = (bone.home_b.x - bone.home_a.x, bone.home_b.y - bone.home_a.y);
        let t = (((point.home.x - bone.home_a.x) * ax + (point.home.y - bone.home_a.y) * ay)
            / (ax * ax + ay * ay))
            .clamp(0.0, 1.0);
        let on_bone = rp::Vec2 {
            x: bone.home_a.x + ax * t,
            y: bone.home_a.y + ay * t,
        };
        check("tie of muscle to bone", point.sheet, point.home, on_bone);
    }
}

/// At rest no muscle shows past the skin of its own part: concave corners of an
/// outline, as under the chin, are where the skin's mesh can come up short.
#[test]
fn skin_covers_the_muscle_at_rest() {
    let world = boxer();
    let points = world.points();
    for triangle in world.triangles() {
        if triangle.layer != rp::TissueLayer::Muscle {
            continue;
        }
        let sheet = points[triangle.a].sheet;
        let [a, b, c] = [triangle.a, triangle.b, triangle.c].map(|i| points[i].home);
        let mid = |p: rp::Vec2, q: rp::Vec2| rp::Vec2 {
            x: (p.x + q.x) * 0.5,
            y: (p.y + q.y) * 0.5,
        };
        for sample in [a, b, c, mid(a, b), mid(b, c), mid(c, a)] {
            assert!(
                outside_the_sheet(&world, sheet, sample) <= 0.0,
                "muscle of sheet {sheet} shows past the skin at ({:.0}, {:.0})",
                sample.x,
                sample.y
            );
        }
    }
}

/// He is built whole: every point of skin tied to the muscle under it, every
/// bone inside his skin, his ribs, his organs, and his arteries.
#[test]
fn the_boxer_is_built_whole() {
    let world = boxer();
    let count = |layer: rp::TissueLayer| {
        let points = world.points().iter();
        points.filter(|point| point.layer == layer).count()
    };
    let (skin, muscle) = (count(rp::TissueLayer::Skin), count(rp::TissueLayer::Muscle));
    assert!(muscle > 0 && muscle < skin, "{muscle} of muscle in {skin}");
    let mut ties = vec![0usize; world.points().len()];
    for attachment in world.attachments() {
        ties[attachment.skin_point] += 1;
    }
    let loose = world
        .points()
        .iter()
        .zip(&ties)
        .filter(|(point, &ties)| point.layer == rp::TissueLayer::Skin && ties == 0)
        .count();
    assert_eq!(loose, 0, "points of skin tied to no muscle");
    let of = |part: rp::BonePart| {
        world
            .bones()
            .iter()
            .filter(|bone| bone.part == part)
            .count()
    };
    assert_eq!(of(rp::BonePart::Rib), 12);
    for part in [
        rp::BonePart::UpperArm,
        rp::BonePart::Forearm,
        rp::BonePart::Hand,
        rp::BonePart::Thigh,
        rp::BonePart::Shin,
    ] {
        assert_eq!(of(part), 2, "{}", part.name());
    }
    // Each foot is a bone from the heel to the ball, and one for its toes.
    assert_eq!(of(rp::BonePart::Foot), 4, "feet and toes");
    assert_eq!(world.organs().len(), 3);
    assert!(world.vessels().len() >= 14, "{}", world.vessels().len());
    let anatomy = rp::validate_anatomy(&world, 16);
    assert_eq!(anatomy.bone_samples_outside_skin, 0);
}

/// One skin spring between `a` and `b`, struck by `tool` driven right through
/// (150, 120). This frame the knife's tip sweeps from about x=168 to x=183.
fn strike_single_spring(tool: rp::ToolMode, a: rp::Vec2, b: rp::Vec2) -> rp::World {
    let mut world = rp::World::new(rp::Materials::default());
    world.add_point(a, rp::TissueLayer::Skin, false);
    world.add_point(b, rp::TissueLayer::Skin, false);
    world.add_spring(0, 1, rp::TissueLayer::Skin, 0.82, 10.0, 1000.0, false);
    let input = rp::InputState {
        active: true,
        down: true,
        x: 150.0,
        y: 120.0,
        vx: 900.0,
        vy: 0.0,
        power: 3.0,
        tool,
        moves: [None; rp::MOVES_A_STEP],
    };
    world.step(world.materials().fixed_dt, &input, 640.0);
    world
}

#[test]
fn knife_cuts_fibers_it_crosses_and_opens_a_wound() {
    let across = strike_single_spring(
        rp::ToolMode::Sharp,
        rp::Vec2 { x: 176.0, y: 100.0 },
        rp::Vec2 { x: 176.0, y: 140.0 },
    );
    if across.debug().tool != rp::ToolMode::Sharp || across.stats().broken_skin != 1 {
        fail("a knife drawn across a skin fiber should sever it");
    }
    if across.stats().opened_wounds <= 0 || !across.wounds().iter().any(|wound| wound.active) {
        fail("a knife cut should open a persistent wound source");
    }
}

#[test]
fn knife_slides_along_fibers_without_cutting_them() {
    let along = strike_single_spring(
        rp::ToolMode::Sharp,
        rp::Vec2 { x: 130.0, y: 120.0 },
        rp::Vec2 { x: 170.0, y: 120.0 },
    );
    if along.stats().broken_skin != 0 {
        fail("a blade moving along a fiber parts tissue beside it but should not sever it");
    }
}

/// Puts the knife down on his side, below the ribs, while it moves
/// (`first_vx`, `first_vy`), then draws the hand straight down toward the
/// pelvis; returns severed skin springs.
fn knife_stroke_down_the_side(first_vx: f64, first_vy: f64) -> i32 {
    let mut world = boxer();
    let dt = world.materials().fixed_dt;
    let start = rp::world_frame().point(0.03, 0.375);
    let mut input = rp::InputState {
        active: true,
        down: true,
        x: start.x,
        y: start.y,
        vx: first_vx,
        vy: first_vy,
        power: 2.0,
        tool: rp::ToolMode::Sharp,
        moves: [None; rp::MOVES_A_STEP],
    };
    world.step(dt, &input, 1280.0);
    for step in 1..=20 {
        input.vx = 0.0;
        input.vy = 300.0;
        input.y = start.y + 300.0 * dt * f64::from(step);
        world.step(dt, &input, 1280.0);
    }
    world.stats().broken_skin
}

#[test]
fn knife_pressed_in_at_an_angle_still_cuts_a_line() {
    let aligned = knife_stroke_down_the_side(0.0, 300.0);
    let turned = knife_stroke_down_the_side(300.0, 0.0);
    if !(4..=30).contains(&aligned) {
        panic!("FAIL: a straight knife stroke should cut a line of skin: severed={aligned}");
    }
    // A blade that swept sideways while turning would scythe a wide fan.
    if turned > aligned + 15 {
        panic!(
            "FAIL: tissue should steer an embedded knife into its stroke instead of it sweeping a fan: turned={turned} aligned={aligned}"
        );
    }
}

#[test]
fn bat_bruises_a_fiber_the_knife_would_cut() {
    let batted = strike_single_spring(
        rp::ToolMode::Blunt,
        rp::Vec2 { x: 150.0, y: 100.0 },
        rp::Vec2 { x: 150.0, y: 140.0 },
    );
    if batted.stats().broken_skin != 0 {
        fail("a blunt bat should not slice through skin like a blade");
    }
    if batted.stats().contusion_events <= 0 {
        fail("a hard bat hit should leave a contusion");
    }
}

#[test]
fn direct_bone_strike_fractures_and_emits_fluid() {
    let mut world = boxer();
    let target = *world
        .bones()
        .iter()
        .find(|bone| bone.part == rp::BonePart::Forearm)
        .expect("he has a forearm");
    let initial_bones = world.bones().len();
    let input = rp::InputState {
        active: true,
        down: true,
        x: (target.a.x + target.b.x) * 0.5,
        y: (target.a.y + target.b.y) * 0.5,
        vx: -3000.0,
        vy: 120.0,
        power: 4.0,
        tool: rp::ToolMode::Blunt,
        moves: [None; rp::MOVES_A_STEP],
    };
    world.step(world.materials().fixed_dt, &input, 1280.0);
    if world.stats().fractured_bones <= 0 || world.bones().len() <= initial_bones {
        fail("direct striker contact should fracture a bone");
    }
    // A break bleeds from the tissue it tears: out of the body through broken
    // skin, and into the flesh as a bruise under skin that held.
    let stats = world.stats();
    if stats.emitted_fluid_particles + stats.internal_bleeding <= 0 {
        fail("bone fracture should bleed from the damaged tissue, inside or out");
    }
    if stats.broken_skin == 0 && !world.fluids().is_empty() {
        fail("blood should not leave the body through unbroken skin");
    }
    if world.debug().bone_contacts <= 0 || world.debug().fractures <= 0 {
        fail("direct strike should expose contact debug metrics");
    }
}

/// Moves the hand toward a spot `lead` pixels past where the knife's middle
/// sits when its tip touches the fiber at x=176, by at most `ease` pixels a
/// step, and holds it there, so the arm presses the blade in that hard.
/// Returns the furthest the tip got.
fn press_knife_on_fiber(world: &mut rp::World, lead: f64, ease: f64, frames: i32) -> f64 {
    let dt = world.materials().fixed_dt;
    let mut furthest_tip = f64::MIN;
    let blade_front = world
        .current_tool_pose()
        .map_or(33.0, |pose| pose.contact_end.x - pose.center.x);
    let target = 176.0 - blade_front + lead;
    let mut hand_x = world.tool_position().x;
    for _ in 0..frames {
        hand_x += (target - hand_x).clamp(-ease, ease);
        let input = rp::InputState {
            active: true,
            down: true,
            x: hand_x,
            y: 120.0,
            vx: 0.0,
            vy: 0.0,
            power: 2.0,
            tool: rp::ToolMode::Sharp,
            moves: [None; rp::MOVES_A_STEP],
        };
        world.step(dt, &input, 640.0);
        if let Some(pose) = world.current_tool_pose() {
            furthest_tip = furthest_tip.max(pose.contact_end.x);
        }
    }
    furthest_tip
}

#[test]
fn knife_rests_against_skin_until_pressed_hard_enough_to_cut() {
    let mut world = rp::World::new(rp::Materials::default());
    world.add_point(rp::Vec2 { x: 176.0, y: 100.0 }, rp::TissueLayer::Skin, true);
    world.add_point(rp::Vec2 { x: 176.0, y: 140.0 }, rp::TissueLayer::Skin, true);
    world.add_spring(0, 1, rp::TissueLayer::Skin, 0.82, 40.0, 1000.0, false);
    // The knife starts at rest with its tip just short of the fiber.
    let start = rp::InputState {
        active: true,
        down: true,
        x: 138.0,
        y: 120.0,
        vx: 0.0,
        vy: 0.0,
        power: 2.0,
        tool: rp::ToolMode::Sharp,
        moves: [None; rp::MOVES_A_STEP],
    };
    world.step(world.materials().fixed_dt, &start, 640.0);

    // The hand eases the blade onto the skin, about 60 px/s, and leans on it.
    let gentle_tip = press_knife_on_fiber(&mut world, 12.0, 1.0, 90);
    if world.springs()[0].broken {
        fail("a gentle push should not cut skin");
    }
    // The tip stays on its side of the fiber, but up against it.
    if !(174.0..=176.0).contains(&gentle_tip) || !world.tool_held() {
        panic!(
            "FAIL: the knife should rest against skin it cannot cut, not pass through it or stop short: tip={gentle_tip:.1} held={}",
            world.tool_held()
        );
    }

    let firm_tip = press_knife_on_fiber(&mut world, 400.0, f64::INFINITY, 30);
    if !world.springs()[0].broken || world.stats().broken_skin != 1 {
        fail("pressing hard enough should cut the skin");
    }
    if firm_tip <= 176.0 {
        panic!("FAIL: once the fiber is cut the knife should go through it: tip={firm_tip:.1}");
    }
}

#[test]
fn knife_stops_at_bone_without_breaking_it() {
    let mut world = rp::World::new(rp::Materials::default());
    world.add_bone_segment(
        rp::Vec2 { x: 176.0, y: 80.0 },
        rp::Vec2 { x: 176.0, y: 160.0 },
        5.0,
        1850.0,
        true,
    );
    let dt = world.materials().fixed_dt;
    let mut furthest_tip = f64::MIN;
    for frame in 0..40 {
        // The knife comes in fast from the left, and the hand keeps pushing.
        let input = rp::InputState {
            active: true,
            down: true,
            x: if frame == 0 { 110.0 } else { 400.0 },
            y: 120.0,
            vx: if frame == 0 { 1500.0 } else { 0.0 },
            vy: 0.0,
            power: 4.0,
            tool: rp::ToolMode::Sharp,
            moves: [None; rp::MOVES_A_STEP],
        };
        world.step(dt, &input, 640.0);
        if let Some(pose) = world.current_tool_pose() {
            furthest_tip = furthest_tip.max(pose.contact_end.x);
        }
    }
    if furthest_tip > 176.0 - 5.0 {
        panic!("FAIL: a knife cannot cut through bone: tip reached {furthest_tip:.1}");
    }
    if !world.tool_held() || world.debug().bone_contacts <= 0 {
        fail("a knife driven into bone should rest against it");
    }
    if world.stats().fractured_bones != 0 {
        fail("a knife should not break bone");
    }
}

/// A bat swung into his front thigh stops in it rather than sweeping through:
/// it bruises, and neither tears nor breaks him.
#[test]
fn bat_swing_stops_in_a_leg_and_bruises_without_tearing() {
    let frame = rp::world_frame();
    let mut world = boxer();
    let dt = world.materials().fixed_dt;
    let (from, to) = (frame.point(0.42, 0.62), frame.point(-0.20, 0.62));
    let swing_frames = 9;
    let mut deepest = f64::MIN;
    for step in 0..40 {
        let t = (f64::from(step) / f64::from(swing_frames)).min(1.0);
        let input = rp::InputState {
            active: true,
            down: step > 0,
            x: from.x + (to.x - from.x) * t,
            y: from.y,
            vx: 0.0,
            vy: 0.0,
            power: 2.0,
            tool: rp::ToolMode::Blunt,
            moves: [None; rp::MOVES_A_STEP],
        };
        world.step(dt, &input, 1280.0);
        // How far past the thigh's bone the bat has got, where they meet.
        let thigh = world
            .bones()
            .iter()
            .find(|bone| bone.part == rp::BonePart::Thigh);
        let thigh = thigh.expect("he has a thigh");
        let down = (world.tool_position().y - thigh.a.y) / (thigh.b.y - thigh.a.y);
        let bone_x = thigh.a.x + (thigh.b.x - thigh.a.x) * down.clamp(0.0, 1.0);
        deepest = deepest.max(bone_x - world.tool_position().x);
    }
    assert!(
        deepest < 0.0,
        "a bat should stop in the leg it hits: it got {deepest:.0} px past the bone"
    );
    let stats = world.stats();
    assert!(stats.contusion_events >= 10, "{}", stats.contusion_events);
    assert!(
        stats.broken_skin <= 4 && stats.fractured_bones == 0,
        "skin={} fractures={}",
        stats.broken_skin,
        stats.fractured_bones
    );
}
