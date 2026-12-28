//! A side-view AI fighter's skeleton read out as JSON, for a rigid copy of
//! it in another simulator: the MuJoCo practice gym of
//! `tools/motion/mujoco/` (2026-12-13), where a movement AI practises
//! hundreds of times faster than in this engine before it is tried here.
//! Read in the fighter's own frame (`mover::Frame`: forward and up, in body
//! heights): each bone's ends, its length, and its skin's distance from it, for the
//! trunk's bones in front and behind; each bone's piece, the bone with its share of
//! the flesh (`sides.rs`), with its mass, centre and turning mass; each
//! joint's anchor, rest angle, range, muscles (`JointDrive`) and its turn as
//! the AI reads it (`reading::read_fighter`), with the strength each way of
//! the turn; what bears each end of a foot; and what the AI sees of the fighter as
//! it stands (`one_ai::free_observation`), to check a copy's readings
//! against. Tests only.
//!
//! Its bones are the body's as built, on no skeleton: the one it stands on in the game
//! was measured on the body before (`one_skeleton.rs`), and has every bone where that
//! one's lay. Its flesh is weighed as it lies at rest on that skeleton, about each bone:
//! as built it has not sunk under its weight yet, the trunk's front 7 mm thinner and a
//! block of the back up to 7% easier to turn than a fight moves them.

use super::ai_fighters::built_in_body;
use super::mover::turn_range;
use super::reading::{fighter_of, read_fighter};
use super::sides::BonePiece;
use super::training::{ai_materials, Clip};
use super::*;
use crate::inspect::joint_name;
use std::fmt::Write as _;

fn pair(place: (f64, f64)) -> String {
    format!("[{:.6}, {:.6}]", place.0, place.1)
}

fn numbers(values: &[f64]) -> String {
    let inner: Vec<String> = values.iter().map(|value| format!("{value:.6}")).collect();
    format!("[{}]", inner.join(", "))
}

/// The pieces of `flesh`'s bones, each as it lies about its bone laid about the same one
/// of `built`.
fn pieces_on(built: &World, flesh: &World) -> Vec<Option<BonePiece>> {
    let pieces = flesh.bone_pieces.iter().zip(&flesh.bones);
    pieces
        .zip(&built.bones)
        .map(|((piece, from), to)| {
            // Weighed where its substep began (`World::measure_bone_pieces`).
            let along = subtract(from.previous_b, from.previous_a);
            let turn = bone_angle(*to) - libm::atan2(along.y, along.x);
            let (sin, cos) = libm::sincos(turn);
            piece.clone().map(|piece| {
                let arm = subtract(piece.centre, lerp(from.previous_a, from.previous_b, 0.5));
                let turned = Vec2 {
                    x: arm.x * cos - arm.y * sin,
                    y: arm.x * sin + arm.y * cos,
                };
                BonePiece {
                    centre: add(lerp(to.a, to.b, 0.5), turned),
                    ..piece
                }
            })
        })
        .collect()
}

/// Writes the AI fighter's skeleton as JSON (`cargo test --release --lib
/// print_skeleton -- --ignored --nocapture`): the fighter alone, as the game builds it
/// (`built_in_body`), or with `RP_SET=a=1,b=2` in place of the game's settings, to
/// `RP_SKELETON` (default `output\mujoco\skeleton.json`).
#[test]
#[ignore = "writes the AI fighter's skeleton as JSON; run with --ignored --nocapture"]
fn print_skeleton() {
    let settings: Vec<String> = std::env::var("RP_SET").map_or_else(
        |_| {
            let settings = built_in_body().into_iter();
            settings
                .map(|(name, value)| format!("{name}={value}"))
                .collect()
        },
        |text| text.split(',').map(|s| s.trim().to_string()).collect(),
    );
    let materials = ai_materials(&settings);
    let mut world = fighter::unsettled_side_fighter_in(crate::world_frame(), materials);
    world.give_mover(0);
    // The same fighter as the game makes it. A body with a bone or a joint more than the
    // one before stands on no skeleton until it has its own.
    let mut at_rest = std::panic::catch_unwind(|| {
        fighter::create_side_fighter_in(crate::world_frame(), materials)
    })
    .ok();
    if at_rest.is_none() {
        println!("this body does not fit src/trained/skeleton.txt: its flesh is weighed as built and pushes no joint; write it again once that file is its own");
    }
    for world in at_rest.iter_mut().chain([&mut world]) {
        // A shoulder blade weighs by itself, as the skeleton moves it (`shoulders.rs`).
        for shoulder in world.shoulders.iter().flat_map(|of| &of.sides) {
            world.bones[shoulder.blade].fixed = 0;
        }
        world.measure_bone_pieces();
    }
    let flesh_turns = (at_rest.as_ref()).map_or([0.0; 16], |world| world.flesh_turns(0));
    let flesh = at_rest.as_ref().unwrap_or(&world);
    let pieces = pieces_on(&world, flesh);
    let (rig, frame) = fighter_of(&world, 0);
    let m_per_px = world.mm_per_px() * 0.001;
    let height_m = frame.height * m_per_px;
    let kg = |mass: f64| mass * soft::KG_PER_MASS;
    let kg_m2 = |inertia: f64| inertia * soft::KG_PER_MASS * m_per_px * m_per_px;
    let own = |at: Vec2| frame.own(at);
    let reading = read_fighter(&world, 0);

    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"settings\": [{}],", {
        let quoted: Vec<String> = settings.iter().map(|s| format!("\"{s}\"")).collect();
        quoted.join(", ")
    });
    let _ = writeln!(
        out,
        "  \"units\": {{\"m_per_px\": {m_per_px:.8}, \"height_px\": {:.4}, \"height_m\": {height_m:.6}, \"facing\": {}, \"stand_px\": {}, \"floor_y_px\": {:.4}}},",
        frame.height,
        frame.facing,
        pair((frame.stand.x, frame.stand.y)),
        world.floor_y(),
    );
    let m = &world.materials;
    let _ = writeln!(
        out,
        "  \"materials\": {{\"fixed_dt\": {:.8}, \"substeps\": {}, \"gravity\": {:.6}, \"floor_grip\": {}, \"floor_friction\": {}, \"muscle_lag\": {}}},",
        m.fixed_dt,
        m.substeps,
        m.gravity,
        m.floor_grip,
        m.floor_friction,
        m.muscle_lag,
    );
    let _ = writeln!(
        out,
        "  \"rig\": {{\"pelvis\": {}, \"lumbar\": {}, \"thoracic\": {}, \"cervical\": {}, \"skull\": {}, \"upper_arms\": [{}, {}], \"forearms\": [{}, {}], \"hands\": [{}, {}], \"thighs\": [{}, {}], \"shins\": [{}, {}], \"feet\": [{}, {}], \"hinges\": [{}], \"stance\": \"{:?}\", \"trunk_turns\": {}}},",
        rig.pelvis,
        rig.lumbar,
        rig.thoracic,
        rig.cervical,
        rig.skull,
        rig.upper_arms[0],
        rig.upper_arms[1],
        rig.forearms[0],
        rig.forearms[1],
        rig.hands[0],
        rig.hands[1],
        rig.thighs[0],
        rig.thighs[1],
        rig.shins[0],
        rig.shins[1],
        rig.feet[0],
        rig.feet[1],
        rig.hinges.map(|j| j.to_string()).join(", "),
        rig.stance,
        rig.hip_slide.is_some(),
    );

    // The trunk's turn (`one_ai::trunk_turns`, `World::aim_joints`): where
    // each shoulder's and hip's joint sits on the chest and the pelvis as
    // built, how far that seat moves for each pixel the shoulder or hip
    // slides, and which way its anchor then moves in the fighter's own
    // frame, in metres for each pixel; the stance's own turn.
    let stance_pose = rig.stance.pose();
    let seat_way = |hinge: crate::profile::Hinge, slide: Vec2| -> String {
        let index = rig.hinge(hinge);
        let joint = world.bone_joints[index];
        let a = world.bones[joint.a];
        let moved = BoneJoint {
            seat: add(joint.seat, slide),
            ..joint
        };
        let from = own(joint_seat(&joint, &a, a.a, a.b));
        let to = own(joint_seat(&moved, &a, a.a, a.b));
        format!(
            "{{\"joint\": {index}, \"seat_px\": {}, \"way_m_per_px\": {}}}",
            pair((joint.seat.x, joint.seat.y)),
            pair(((to.0 - from.0) * height_m, (to.1 - from.1) * height_m)),
        )
    };
    let hip_slide = rig.hip_slide.unwrap_or_default();
    let _ = writeln!(
        out,
        "  \"trunk\": {{\"stance_hip_turn\": {:.6}, \"stance_shoulders\": {}, \"shoulder_seats_px\": [{}, {}], \"shoulder_slide\": {}, \"hip_seats_px\": [{}, {}], \"hip_slide\": {}, \"shoulders\": [{}, {}], \"hips\": [{}, {}]}},",
        stance_pose.hip_turn,
        pair((stance_pose.shoulders[0], stance_pose.shoulders[1])),
        pair((rig.shoulder_seats[0].x, rig.shoulder_seats[0].y)),
        pair((rig.shoulder_seats[1].x, rig.shoulder_seats[1].y)),
        pair((rig.shoulder_slide.x, rig.shoulder_slide.y)),
        pair((rig.hip_seats[0].x, rig.hip_seats[0].y)),
        pair((rig.hip_seats[1].x, rig.hip_seats[1].y)),
        pair((hip_slide.x, hip_slide.y)),
        seat_way(crate::profile::Hinge::Shoulder(crate::profile::Side::Lead), rig.shoulder_slide),
        seat_way(crate::profile::Hinge::Shoulder(crate::profile::Side::Rear), rig.shoulder_slide),
        seat_way(crate::profile::Hinge::Hip(crate::profile::Side::Lead), hip_slide),
        seat_way(crate::profile::Hinge::Hip(crate::profile::Side::Rear), hip_slide),
    );

    // How far the trunk's skin lies straight in front of one of its bones and
    // straight behind it, as the fighter stands: the middle one of five
    // places along the bone.
    let skin_across = |index: usize| -> Option<[f64; 2]> {
        let bone = &flesh.bones[index];
        if !matches!(bone.part, BonePart::Spine | BonePart::Pelvis) {
            return None;
        }
        let mut gaps = [0, 1, 2, 3, 4].map(|part| {
            let from = lerp(bone.a, bone.b, (f64::from(part) + 0.5) / 5.0);
            let mut nearest = [f64::INFINITY; 2];
            for outline in &flesh.outlines {
                let points = outline.points();
                for at in 0..points.len() {
                    let [p, q] = [at, (at + 1) % points.len()].map(|at| flesh.points[points[at]]);
                    if (p.body, p.sheet) != (bone.body, bone.sheet) {
                        break;
                    }
                    let (p, q) = (p.position, q.position);
                    if (p.y > from.y) == (q.y > from.y) {
                        continue;
                    }
                    let x = p.x + (q.x - p.x) * (from.y - p.y) / (q.y - p.y);
                    let side = usize::from((x > from.x) != (frame.facing > 0.0));
                    nearest[side] = nearest[side].min((x - from.x).abs() * m_per_px);
                }
            }
            nearest
        });
        let middle = [0, 1].map(|side| {
            gaps.sort_by(|p, q| p[side].total_cmp(&q[side]));
            gaps[2][side]
        });
        middle.iter().all(|gap| gap.is_finite()).then_some(middle)
    };

    // Its shoulders (`shoulders.rs`): their blades and how far each slides, all the
    // practice needs to push them by the same rule (`shoulder_muscles.rs`), and what an
    // action asks of them (`one_ai::trunk_turns`). Null for a fighter without.
    let shoulders_text = rig.girdle.map_or("null".to_string(), |girdle| {
        use super::one_skeleton::{SWITCH_OFF, SWITCH_ON};
        use super::shoulder_muscles::*;
        let lay = stance_pose.shoulders;
        let far = super::shoulders::FARTHEST;
        let metres = |list: &[f64]| {
            numbers(
                &list
                    .iter()
                    .map(|value| value * height_m)
                    .collect::<Vec<f64>>(),
            )
        };
        let pairs = |list: Vec<String>| format!("[{}]", list.join(", "));
        let chest = [true, false].map(|inward| {
            let (turned, both) = one_ai::chest_turns(lay, inward);
            metres(&[turned, both])
        });
        [
            format!("\"blades\": [{}, {}]", girdle.blades[0], girdle.blades[1]),
            format!(
                "\"ranges_m\": {}",
                pairs(lay.map(|lay| metres(&far.map(|far| far - lay))).to_vec())
            ),
            format!(
                "\"reaches_m\": {}",
                pairs(
                    super::shoulders::reaches_from(lay)
                        .map(|of| metres(&of))
                        .to_vec()
                )
            ),
            format!(
                "\"strength\": {}",
                pairs(STRENGTH.map(|of| numbers(&of)).to_vec())
            ),
            format!("\"fastest\": {}", numbers(&FASTEST)),
            format!(
                "\"stiffness\": {STIFFNESS}, \"damping\": {}",
                numbers(&DAMPING)
            ),
            format!("\"follows_within\": {FOLLOWS_WITHIN}"),
            format!("\"switch_on\": {SWITCH_ON}, \"switch_off\": {SWITCH_OFF}"),
            format!("\"trunk_turns_with_kg\": {TRUNK_TURNS_WITH}"),
            format!("\"tissues_slow\": {TISSUES_SLOW}, \"stops\": {STOPS}, \"rounds\": {ROUNDS}"),
            format!("\"chest_turns_m\": {}", pairs(chest.to_vec())),
            format!(
                "\"blades_go_m\": {}",
                metres(&[crate::shoulder::BLADE_BACK, crate::shoulder::BLADE_FORWARD])
            ),
        ]
        .join(", ")
    });
    let shoulders_text = if rig.girdle.is_some() {
        format!("{{{shoulders_text}}}")
    } else {
        shoulders_text
    };
    let _ = writeln!(out, "  \"shoulders\": {shoulders_text},");

    // Each bone of the fighter, with its piece.
    let _ = writeln!(out, "  \"bones\": [");
    let bones: Vec<usize> = (0..world.bones.len())
        .filter(|&index| world.bones[index].body == 0)
        .collect();
    for (at, &index) in bones.iter().enumerate() {
        let bone = &world.bones[index];
        // A rib fixed on its vertebrae weighs in their piece (`rib_cage.rs`).
        let piece = pieces[index].as_ref().filter(|_| bone.fixed == 0);
        let piece_text = piece.map_or("null".to_string(), |piece| {
            format!(
                "{{\"mass_kg\": {:.6}, \"centre\": {}, \"inertia_kgm2\": {:.8}}}",
                kg(piece.mass),
                pair(own(piece.centre)),
                kg_m2(piece.inertia),
            )
        });
        let _ = writeln!(
            out,
            "    {{\"index\": {index}, \"part\": \"{}\", \"limb\": \"{:?}\", \"a\": {}, \"b\": {}, \"length_m\": {:.6}, \"radius_m\": {:.6}, \"flesh_m\": {:.6}, \"flesh_round_m\": {}, \"skin_across_m\": {}, \"sole_m\": {:.6}, \"bone_mass_kg\": {:.6}, \"piece\": {piece_text}}}{}",
            bone.part.name(),
            bone.limb,
            pair(own(bone.a)),
            pair(own(bone.b)),
            distance(bone.a, bone.b) * m_per_px,
            bone.radius * m_per_px,
            bone.flesh * m_per_px,
            numbers(&bone.flesh_round.map(|v| v * m_per_px)),
            skin_across(index).map_or("null".to_string(), |gaps| numbers(&gaps)),
            bone.sole * m_per_px,
            kg(bone.mass),
            if at + 1 < bones.len() { "," } else { "" },
        );
    }
    let _ = writeln!(out, "  ],");

    // Each joint of the fighter, its muscles' strength each way of the turn
    // the AI reads (`read_fighter`: minus `facing` times the window's way).
    let _ = writeln!(out, "  \"joints\": [");
    let joints: Vec<usize> = (0..world.bone_joints.len())
        .filter(|&index| world.joint_body(&world.bone_joints[index]) == 0)
        .collect();
    for (at, &index) in joints.iter().enumerate() {
        let joint = world.bone_joints[index];
        let (a, b) = (world.bones[joint.a], world.bones[joint.b]);
        let hinge = rig.hinges.iter().position(|&j| j == index);
        let anchor_a = joint_seat(&joint, &a, a.a, a.b);
        let anchor_b = lerp(b.a, b.b, joint.t_b);
        let drive = joint.drive;
        let (forward, back) = match drive.each_way {
            Some([forward, back]) => (forward, back),
            None => (drive.max_torque, drive.max_torque),
        };
        // Positive torque in the window turns the joint's second bone the
        // window's way, which is the turn's way for a fighter facing left.
        let (up_turn, down_turn) = if frame.facing > 0.0 {
            (back, forward)
        } else {
            (forward, back)
        };
        // A joint between two vertebrae (`spine.rs`) turns as the hinges do,
        // counted from where it was built.
        let level = rig.spine.is_some_and(|spine| spine.joints.contains(&index));
        let range = if hinge.is_some() || level {
            let (low, high) = turn_range(&joint, frame.facing);
            numbers(&[low, high])
        } else {
            "null".to_string()
        };
        let turn = match hinge {
            Some(place) => format!("{:.6}", reading.turns[place]),
            None if level => format!(
                "{:.6}",
                -frame.facing * world.joint_turn(index).unwrap_or_default()
            ),
            None => "null".to_string(),
        };
        // What the flesh pushes a joint of the back or the neck with beside its weight,
        // up its turn. (The legs' are what the floor pushes their soles with.)
        let flesh_nm = hinge
            .filter(|&place| place < 4)
            .map_or("null".to_string(), |place| {
                format!("{:.4}", flesh_turns[place])
            });
        // The mass the two pieces of a joint of the neck put on its anchor, in the
        // fighter's own frame, for the copy to let it give by
        // (`build_model.NECK_GIVES_HERTZ`).
        use crate::profile::Hinge;
        let of_the_neck =
            hinge.is_some_and(|place| matches!(Hinge::ALL[place], Hinge::Neck | Hinge::Head));
        let pin = [joint.a, joint.b].map(|bone| pieces[bone].as_ref());
        let pin = match pin {
            [Some(inner), Some(outer)] if of_the_neck => {
                let arm = |centre: Vec2| {
                    let (at, from) = (own(anchor_a), own(centre));
                    ((at.0 - from.0) * height_m, (at.1 - from.1) * height_m)
                };
                let (ri, ro) = (arm(inner.centre), arm(outer.centre));
                let (mi, mo) = (1.0 / kg(inner.mass), 1.0 / kg(outer.mass));
                let (ii, io) = (1.0 / kg_m2(inner.inertia), 1.0 / kg_m2(outer.inertia));
                let k11 = mi + mo + ri.1 * ri.1 * ii + ro.1 * ro.1 * io;
                let k12 = -ri.1 * ri.0 * ii - ro.1 * ro.0 * io;
                let k22 = mi + mo + ri.0 * ri.0 * ii + ro.0 * ro.0 * io;
                let det = k11 * k22 - k12 * k12;
                format!(
                    "{{\"mass_kg\": [{}, {}]}}",
                    numbers(&[k22 / det, -k12 / det]),
                    numbers(&[-k12 / det, k11 / det]),
                )
            }
            _ => "null".to_string(),
        };
        let _ = writeln!(
            out,
            "    {{\"index\": {index}, \"name\": \"{}\", \"hinge\": {}, \"a\": {}, \"b\": {}, \"t_a\": {:.6}, \"t_b\": {:.6}, \"seat_px\": {}, \"rest_gap_m\": {:.6}, \"anchor_a\": {}, \"anchor_b\": {}, \"rest_angle\": {:.6}, \"min_angle\": {:.6}, \"max_angle\": {:.6}, \"angle_now\": {:.6}, \"turn_range\": {range}, \"turn\": {turn}, \"stiffness\": {:.4}, \"damping\": {:.4}, \"max_torque\": {:.4}, \"strength_up_turn\": {:.4}, \"strength_down_turn\": {:.4}, \"aim\": {:.6}, \"fastest\": {:.4}, \"rise\": {:.4}, \"flesh_nm\": {flesh_nm}, \"limb\": \"{:?}\", \"pin\": {pin}}}{}",
            joint_name(&world, index),
            hinge.map_or("null".to_string(), |p| p.to_string()),
            joint.a,
            joint.b,
            joint.t_a,
            joint.t_b,
            pair((joint.seat.x, joint.seat.y)),
            joint.rest * m_per_px,
            pair(own(anchor_a)),
            pair(own(anchor_b)),
            joint.rest_angle,
            joint.min_angle,
            joint.max_angle,
            wrap_angle(bone_angle(b) - bone_angle(a)),
            drive.stiffness,
            drive.damping,
            drive.max_torque,
            up_turn,
            down_turn,
            drive.aim,
            drive.fastest,
            drive.rise,
            drive.limb,
            if at + 1 < joints.len() { "," } else { "" },
        );
    }
    let _ = writeln!(out, "  ],");

    // A back of vertebrae (`spine.rs`): its bones from the sacrum up, the
    // joint under each, how stiffly its discs and ligaments hold it (newton
    // metres a radian, and a radian a second), the share of a bend it takes,
    // which of them each long muscle crosses (the lower back's, then the
    // chest's: the AI's first two hinges), and where the chest's ends lie by
    // which its lean is read (`World::chest_ends`). Null for a back of rods.
    let spine_text = rig.spine.map_or("null".to_string(), |back| {
        let list = |items: &[usize]| {
            let items: Vec<String> = items.iter().map(usize::to_string).collect();
            items.join(", ")
        };
        let stiffness: Vec<f64> = spine::LEVELS
            .iter()
            .map(|level| level.stiffness * world.materials.spine_stiffness)
            .collect();
        let damping: Vec<f64> = stiffness
            .iter()
            .map(|stiffness| stiffness * spine::LEVEL_DAMPING_TIME)
            .collect();
        let share: Vec<f64> = (0..spine::BONES).map(spine::share_of_region).collect();
        let names: Vec<String> = spine::LEVELS
            .iter()
            .map(|level| format!("\"{}\"", level.name))
            .collect();
        let (waist, neck) = world.chest_ends(&rig);
        format!(
            "{{\"bones\": [{}], \"joints\": [{}], \"names\": [{}], \"stiffness\": {}, \"damping\": {}, \"share\": {}, \"regions\": [{}], \"chest_ends\": [{}, {}]}}",
            list(&back.bones),
            list(&back.joints),
            names.join(", "),
            numbers(&stiffness),
            numbers(&damping),
            numbers(&share),
            spine::REGIONS
                .map(|(from, to)| format!("[{from}, {to}]"))
                .join(", "),
            pair(own(waist)),
            pair(own(neck)),
        )
    });
    let _ = writeln!(out, "  \"spine\": {spine_text},");

    // The feet: how high above the floor each end of a foot's bone is borne, heel and
    // ball (`BoneSegment::sole`, `FootHold::heel_rest`), in metres; and its toes
    // (`feet.rs`): where they turn on it, the middle of the
    // boot's round front over them and how far it reaches round it, how far they
    // are bent up from straight and may be, in radians, and their spring's
    // stiffness and damping, in N m a radian and N m s a radian.
    let _ = writeln!(out, "  \"feet\": [");
    for (side, &foot) in rig.feet.iter().enumerate() {
        let toes_text = world
            .foot_holds
            .iter()
            .find(|hold| hold.bone == foot)
            .and_then(|hold| hold.toes)
            .map_or("null".to_string(), |toes| {
                let bone = &world.bones[toes.bone];
                format!(
                    "{{\"bone\": {}, \"turns_at\": {}, \"front\": {}, \"round_m\": {:.6}, \"bent\": {:.6}, \"range\": {}, \"stiffness\": {}, \"damping\": {}, \"press\": {}, \"lift\": {}, \"muscle_seconds\": {}}}",
                    toes.bone,
                    pair(own(bone.a)),
                    pair(own(world.toes_front(foot))),
                    toes.round * m_per_px,
                    toes.bent,
                    numbers(&[-super::feet::TOES_DOWN, super::feet::TOES_UP]),
                    super::feet::TOES_STIFFNESS,
                    super::feet::TOES_STIFFNESS * super::feet::TOES_EASE,
                    numbers(&super::feet::TOES_PRESS),
                    super::feet::TOES_LIFT,
                    super::feet::TOES_MUSCLE_SECONDS,
                )
            });
        let _ = writeln!(
            out,
            "    {{\"bone\": {foot}, \"rest_m\": {}, \"toes\": {toes_text}}}{}",
            numbers(&{
                let sole = world.bones[foot].sole;
                let rest = world
                    .foot_holds
                    .iter()
                    .find(|hold| hold.bone == foot)
                    .map_or(0.0, |hold| hold.heel_rest);
                [(sole + rest) * m_per_px, sole * m_per_px]
            }),
            if side == 0 { "," } else { "" },
        );
    }
    let _ = writeln!(out, "  ],");

    // What the one AI sees of the fighter standing, no move begun, no other
    // fighter (`one_ai::free_observation`), before its own last action.
    let seen = one_ai::free_observation(&world, 0, None, Clip::Stand, 0.0, None, None);
    let seen: Vec<f64> = seen.iter().map(|&v| f64::from(v)).collect();
    let _ = writeln!(out, "  \"observation\": {},", numbers(&seen));
    // Where each part of its body is from its hips, as another fighter's AI
    // sees it (`one_ai::body_places`), for `check_model.py` to set the copy's
    // beside.
    let places: Vec<f64> = one_ai::body_places(&world, 0, 0)
        .iter()
        .flat_map(|place| [place.0 - reading.hips.0, place.1 - reading.hips.1])
        .collect();
    let names: Vec<String> = one_ai::BODY_PARTS
        .iter()
        .map(|name| format!("\"{name}\""))
        .collect();
    let _ = writeln!(out, "  \"body_parts\": [{}],", names.join(", "));
    let _ = writeln!(out, "  \"body_places\": {},", numbers(&places));
    // How fast each step goes, as the move's pay asks (`one_ai::task_reward`),
    // in metres a second, and how far a hand may stand off its guard before
    // it costs (`ai_fighters::GUARD_ROOM`, metres).
    let _ = writeln!(
        out,
        "  \"move_speeds\": {{\"stand\": 0.0, \"advance\": {:.6}, \"retreat\": {:.6}}},",
        recorded_moves::recorded_speed(Clip::Advance),
        recorded_moves::recorded_speed(Clip::Retreat),
    );
    let _ = writeln!(out, "  \"guard_room_m\": {},", ai_fighters::GUARD_ROOM);
    let _ = writeln!(
        out,
        "  \"reading\": {{\"hips\": {}, \"fists\": [{}, {}], \"feet\": [{}, {}], \"turns\": {}}}",
        pair(reading.hips),
        pair(reading.fists[0]),
        pair(reading.fists[1]),
        pair(reading.feet[0]),
        pair(reading.feet[1]),
        numbers(&reading.turns),
    );
    let _ = writeln!(out, "}}");

    let path =
        std::env::var("RP_SKELETON").unwrap_or_else(|_| "output/mujoco/skeleton.json".into());
    if let Some(parent) = std::path::Path::new(&path).parent() {
        std::fs::create_dir_all(parent).expect("the skeleton's folder");
    }
    std::fs::write(&path, &out).expect("the skeleton file");
    // The fighter as it stands, for `tools/draw_moment.py` to draw beside
    // the copy (`tools/motion/mujoco/picture.py`).
    let moment = std::path::Path::new(&path).with_file_name("stance_moment.jsonl");
    std::fs::write(
        &moment,
        super::folded_joints::moment_json(&world, 0, rig.pelvis) + "\n",
    )
    .expect("the moment file");
    println!(
        "{} bones, {} joints, {} inputs seen -> {path}, {}",
        bones.len(),
        joints.len(),
        seen.len(),
        moment.display()
    );
}
