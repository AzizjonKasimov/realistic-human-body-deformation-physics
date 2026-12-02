//! How a side-view fighter's punch looks, set against the pose it is asked
//! to take: a printing diagnostic (`print_punch_form`) that plays one punch
//! and prints, step by step, where the pose puts the hips, the trunk, the
//! head, the punching shoulder and fist, and the other hand, beside where
//! the body really has them, with the elbow's and the wrist's angles and the
//! fist's speed; then what a boxer would judge at the moment the fist lands.
//! A pose that asks for the wrong thing and a body that does not follow its
//! pose look alike in a film; this tells them apart. Tests only.

use super::*;
use crate::profile::{Joints, Place, Side};

/// A fighter's landmarks in its own frame, in metres: forward of where it
/// stands and above the floor.
#[derive(Clone, Copy, Debug, Default)]
struct Form {
    hips: Place,
    neck: Place,
    head: Place,
    shoulder: Place,
    elbow: Place,
    wrist: Place,
    knuckles: Place,
    /// The other hand's knuckles.
    other: Place,
    /// The rear foot's heel.
    heel: Place,
}

fn minus(a: Place, b: Place) -> Place {
    (a.0 - b.0, a.1 - b.1)
}

fn far(a: Place, b: Place) -> f64 {
    libm::hypot(a.0 - b.0, a.1 - b.1)
}

/// The angle at `at` between the ways to `from` and to `to`, in degrees:
/// 180 for a straight line.
fn angle_at(at: Place, from: Place, to: Place) -> f64 {
    let (p, q) = (minus(from, at), minus(to, at));
    let dot = p.0 * q.0 + p.1 * q.1;
    let cross = p.0 * q.1 - p.1 * q.0;
    libm::atan2(cross.abs(), dot).to_degrees()
}

impl Form {
    /// How far the trunk leans forward from upright, in degrees: the line
    /// from the hips to the foot of the neck.
    fn lean(&self) -> f64 {
        let up = minus(self.neck, self.hips);
        libm::atan2(up.0, up.1).to_degrees()
    }

    fn elbow_angle(&self) -> f64 {
        angle_at(self.elbow, self.shoulder, self.wrist)
    }

    /// How far the hand is bent from the forearm's line, in degrees.
    fn wrist_bend(&self) -> f64 {
        180.0 - angle_at(self.wrist, self.elbow, self.knuckles)
    }

    /// Where the pose `joints` puts the landmarks, a body height `metres`
    /// tall, punching with the arm on `side`.
    fn asked(joints: &Joints, side: Side, metres: f64) -> Self {
        let m = |place: Place| (place.0 * metres, place.1 * metres);
        let (s, o) = (side.index(), 1 - side.index());
        Form {
            hips: m(joints.hips),
            neck: m(joints.neck),
            head: m(joints.skull_base),
            shoulder: m(joints.shoulder[s]),
            elbow: m(joints.elbow[s]),
            wrist: m(joints.wrist[s]),
            knuckles: m(joints.knuckles[s]),
            other: m(joints.knuckles[o]),
            heel: m(joints.heel[1]),
        }
    }

    /// Where fighter `body`'s bones have them.
    fn of(world: &World, body: usize, side: Side) -> Option<Self> {
        let frame = world.fighter_frame(body)?;
        let rig = world.bodies.get(body)?.fighter.as_ref()?;
        let metres = frame.height * world.mm_per_px() * 0.001;
        let own = |at: Vec2| {
            let place = frame.own(at);
            (place.0 * metres, place.1 * metres)
        };
        let (s, o) = (side.index(), 1 - side.index());
        Some(Form {
            hips: own(world.bones[rig.pelvis].b),
            neck: own(world.bones[rig.cervical].a),
            head: own(world.bones[rig.skull].a),
            shoulder: own(world.bones[rig.upper_arms[s]].a),
            elbow: own(world.bones[rig.forearms[s]].a),
            wrist: own(world.bones[rig.hands[s]].a),
            knuckles: own(world.bones[rig.hands[s]].b),
            other: own(world.bones[rig.hands[o]].b),
            heel: own(world.bones[rig.feet[1]].a),
        })
    }
}

/// Prints how a punch is thrown, the pose asked for beside what the body
/// does (`cargo test --release --lib print_punch_form -- --ignored
/// --nocapture`). `RP_MOVE=jab` throws a jab rather than a cross;
/// `RP_SPACING=0.65` stands the fighters that many body heights apart (1.2
/// and the punch meets nothing); `RP_STEPS=40` prints that many steps;
/// `RP_SET=name=value,...` changes settings.
#[test]
#[ignore]
fn print_punch_form() {
    let number = |name: &str| -> Option<f64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
    };
    let mut materials = Materials::default();
    if let Ok(settings) = std::env::var("RP_SET") {
        for setting in settings.split(',').filter(|setting| !setting.is_empty()) {
            let (name, value) = setting.split_once('=').expect("RP_SET takes name=value");
            materials.set(name, value).unwrap();
        }
    }
    let spacing = number("RP_SPACING").unwrap_or(0.65);
    let steps = number("RP_STEPS").map_or(34, |steps| steps as usize);
    let (made, side) = match std::env::var("RP_MOVE").as_deref() {
        Ok("jab") => (Move::Jab, Side::Lead),
        _ => (Move::Cross, Side::Rear),
    };
    let mut world = fighter::create_side_fighters_at(materials, spacing);
    let dt = world.materials.fixed_dt;
    let frame = world.fighter_frame(0).unwrap();
    let metres = frame.height * world.mm_per_px() * 0.001;
    // Let the stance settle before the punch.
    let settle = 30;
    for _ in 0..settle {
        world.step(dt, &InputState::default(), crate::scenarios::SCENARIO_WIDTH);
    }
    let asked_now = |world: &World| {
        let pose = world.bodies[0].mover.as_ref().unwrap().pose();
        Form::asked(&Joints::of(&pose), side, metres)
    };
    let (asked_then, was_then) = (asked_now(&world), Form::of(&world, 0, side).unwrap());
    println!(
        "{made:?} from {spacing} body heights apart, a body height {metres:.2} m; \
         each pair is asked/is, centimetres and degrees, forward and up positive"
    );
    println!(
        "in the stance: trunk leans {:+.0}/{:+.0} deg, head {:+.0}/{:+.0} cm ahead of the hips, \
         elbow {:.0}/{:.0} deg, other fist {:.0}/{:.0} cm from the head's foot, \
         rear heel {:.1}/{:.1} cm up",
        asked_then.lean(),
        was_then.lean(),
        (asked_then.head.0 - asked_then.hips.0) * 100.0,
        (was_then.head.0 - was_then.hips.0) * 100.0,
        asked_then.elbow_angle(),
        was_then.elbow_angle(),
        far(asked_then.other, asked_then.head) * 100.0,
        far(was_then.other, was_then.head) * 100.0,
        asked_then.heel.1 * 100.0,
        was_then.heel.1 * 100.0,
    );
    println!(
        "step   ms | hips fwd  | lean deg  | head fwd  | shoulder fwd | fist fwd      up        \
         | m/s  | elbow     | wrist | other fist | heel"
    );
    let mut last = was_then;
    let mut landed: Option<(usize, f64, Form, Form)> = None;
    let mut fastest: f64 = 0.0;
    for step in 0..steps {
        let mut input = InputState::default();
        if step == 0 {
            input.moves[0] = Some((0, made));
        }
        world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
        let (asked, is) = (asked_now(&world), Form::of(&world, 0, side).unwrap());
        let speed = far(is.knuckles, last.knuckles) / dt;
        fastest = fastest.max(speed);
        last = is;
        if landed.is_none() {
            if let Some(punch) = world.landed_punches().iter().find(|punch| punch.by == 0) {
                landed = Some((step, punch.speed, asked, is));
            }
        }
        let fwd = |now: Place, then: Place| (now.0 - then.0) * 100.0;
        println!(
            "{step:4} {:4.0} | {:+4.1}/{:+4.1} | {:+4.0}/{:+4.0} | {:+4.1}/{:+4.1} | {:+5.1}/{:+5.1}  \
             | {:+5.1}/{:+5.1} {:+5.1}/{:+5.1} | {:4.1} | {:4.0}/{:4.0} | {:+5.0} | {:4.0}/{:4.0}  | {:.1}/{:.1}{}",
            (step + 1) as f64 * dt * 1000.0,
            fwd(asked.hips, asked_then.hips),
            fwd(is.hips, was_then.hips),
            asked.lean(),
            is.lean(),
            fwd(asked.head, asked_then.head),
            fwd(is.head, was_then.head),
            fwd(asked.shoulder, asked_then.shoulder),
            fwd(is.shoulder, was_then.shoulder),
            fwd(asked.knuckles, asked_then.knuckles),
            fwd(is.knuckles, was_then.knuckles),
            (asked.knuckles.1 - asked_then.knuckles.1) * 100.0,
            (is.knuckles.1 - was_then.knuckles.1) * 100.0,
            speed,
            asked.elbow_angle(),
            is.elbow_angle(),
            is.wrist_bend(),
            far(asked.other, asked.head) * 100.0,
            far(is.other, is.head) * 100.0,
            asked.heel.1 * 100.0,
            is.heel.1 * 100.0,
            if landed.is_some_and(|landed| landed.0 == step) {
                "  <- lands"
            } else {
                ""
            },
        );
    }
    match landed {
        Some((step, speed, asked, is)) => println!(
            "landed on step {step}, {:.0} ms after it set off, at {speed:.1} m/s (fastest {fastest:.1}): \
             trunk leaning {:+.0} deg (asked {:+.0}), head {:+.1} cm on from the stance (asked {:+.1}), \
             hips {:+.1} cm (asked {:+.1}), elbow {:.0} deg (asked {:.0}), wrist bent {:.0} deg, \
             other fist {:.0} cm from the head's foot (asked {:.0})",
            (step + 1) as f64 * dt * 1000.0,
            is.lean(),
            asked.lean(),
            (is.head.0 - was_then.head.0) * 100.0,
            (asked.head.0 - asked_then.head.0) * 100.0,
            (is.hips.0 - was_then.hips.0) * 100.0,
            (asked.hips.0 - asked_then.hips.0) * 100.0,
            is.elbow_angle(),
            asked.elbow_angle(),
            is.wrist_bend(),
            far(is.other, is.head) * 100.0,
            far(asked.other, asked.head) * 100.0,
        ),
        None => println!("the fist landed on nothing; fastest {fastest:.1} m/s"),
    }
}
