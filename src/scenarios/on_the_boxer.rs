//! The plays on the sandbox's lone boxer ([`create_lone_boxer`]): he is seen
//! from the side, keeps his balance by himself, falls when a blow takes it, and
//! gets up. The research behind each check is in `docs/INJURY_REFERENCE.md`;
//! energies are the 4.5 kg hammer head's or the 0.8 kg bat's at its speed.

use super::*;

const THROWN_HEAD: &str =
    "Towns et al. 2026: a head thrown at about 100 g is concussed as often as not";
const THROWN_HARDER: &str =
    "Towns et al. 2026: 10 of 47 athletes concussed, at even odds at about 100 g, lost consciousness; this blow throws the head harder";
const BROKEN_SHIN: &str =
    "AAOS OrthoInfo: with a broken shin comes the inability to walk or bear weight on the leg";

/// A hand that comes to `from`, waits `wait` steps while he stands, brings the
/// tool down to `to` over `frames` steps, holds it there for ten, and takes it
/// back, and what comes of it is watched for `after` steps.
const fn blow_at(
    from: (f64, f64),
    to: (f64, f64),
    (wait, frames, after): (i32, i32, i32),
) -> [GestureStep; 8] {
    [
        GestureStep::Move {
            to: from,
            frames: 0,
        },
        GestureStep::Wait(wait),
        GestureStep::Press(true),
        GestureStep::Move { to, frames },
        GestureStep::Wait(10),
        GestureStep::Press(false),
        GestureStep::Move {
            to: from,
            frames: 14,
        },
        GestureStep::Wait(after),
    ]
}

const LEFT_ALONE: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.7, 0.05),
        frames: 0,
    },
    GestureStep::Wait(420),
];

/// Jab, cross, and the two again as fast as he comes back from them.
const COMBINATION: &[GestureStep] = &[
    GestureStep::Move {
        to: (-0.7, 0.05),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Punch(Limb::LeftArm),
    GestureStep::Wait(40),
    GestureStep::Punch(Limb::RightArm),
    GestureStep::Wait(40),
    GestureStep::Punch(Limb::LeftArm),
    GestureStep::Wait(20),
    GestureStep::Punch(Limb::RightArm),
    GestureStep::Wait(120),
];

const HAMMER_ON_THE_GUARD: &[GestureStep] = &blow_at((0.62, 0.26), (0.0, 0.26), (60, 12, 110));
const HAMMER_ON_THE_SHIN: &[GestureStep] = &blow_at((0.62, 0.73), (0.04, 0.73), (60, 12, 120));
const HAMMER_ON_THE_THIGH: &[GestureStep] = &blow_at((0.62, 0.60), (0.02, 0.60), (60, 12, 120));
const HAMMER_ON_THE_HEAD: &[GestureStep] = &blow_at((0.62, 0.07), (0.02, 0.07), (80, 12, 120));
const HAMMER_ON_THE_HEAD_SLOWER: &[GestureStep] =
    &blow_at((0.62, 0.07), (0.02, 0.07), (80, 14, 90));
const BAT_ON_THE_BELLY: &[GestureStep] = &blow_at((0.62, 0.44), (0.04, 0.44), (60, 8, 100));

/// The knife set on his side and drawn down and forward across it.
const KNIFE_ACROSS_THE_SIDE: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.02, 0.28),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (0.09, 0.42),
        frames: 16,
    },
    GestureStep::Press(false),
    GestureStep::Move {
        to: (0.5, 0.5),
        frames: 14,
    },
    GestureStep::Wait(80),
];

/// The bat drawn back along the floor through his front ankle.
const BAT_SWEEPS_THE_FOOT: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.62, 0.93),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (0.10, 0.93),
        frames: 10,
    },
    GestureStep::Move {
        to: (-0.50, 0.86),
        frames: 14,
    },
    GestureStep::Press(false),
    GestureStep::Move {
        to: (-0.62, 0.60),
        frames: 14,
    },
    GestureStep::Wait(220),
];

/// A bat about as fast as one swung in an assault, and at an ordinary man's
/// hardest, into the forearms he holds up.
const BAT_ON_THE_GUARD: &[GestureStep] = &blow_at((0.62, 0.24), (0.0, 0.24), (60, 10, 110));
const BAT_HARD_ON_THE_GUARD: &[GestureStep] = &blow_at((0.90, 0.22), (0.0, 0.22), (60, 6, 120));
const BAT_TAPS_THE_GUARD: &[GestureStep] = &blow_at((0.55, 0.24), (0.10, 0.24), (60, 16, 90));
const HAMMER_SLOWLY_ON_THE_GUARD: &[GestureStep] =
    &blow_at((0.40, 0.26), (0.05, 0.26), (60, 12, 110));
const HAMMER_THROUGH_THE_GUARD: &[GestureStep] = &blow_at((0.80, 0.30), (0.0, 0.30), (60, 9, 260));
const HAMMER_ON_THE_BELLY: &[GestureStep] = &blow_at((0.40, 0.42), (0.04, 0.42), (60, 16, 100));
const BAT_ON_THE_SHIN: &[GestureStep] = &blow_at((0.55, 0.74), (0.05, 0.74), (60, 10, 110));
const BAT_HARD_ON_THE_SHIN: &[GestureStep] = &blow_at((0.90, 0.74), (0.0, 0.74), (60, 6, 120));
/// Brought down on his forehead over the fists he holds up.
const BAT_ON_THE_HEAD: &[GestureStep] = &blow_at((0.50, -0.11), (0.02, 0.09), (60, 8, 110));

/// The hammer leant on his belly and held there.
const HAMMER_PUSHED_INTO_THE_BELLY: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.40, 0.42),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (0.05, 0.42),
        frames: 33,
    },
    GestureStep::Wait(40),
    GestureStep::Press(false),
    GestureStep::Wait(80),
];

/// A fist thrown hard from `from` to `to` in six steps, about 8 m/s where it
/// lands, and straight back out, as a punch is.
const fn punch_at(from: (f64, f64), to: (f64, f64)) -> [GestureStep; 7] {
    [
        GestureStep::Move {
            to: from,
            frames: 0,
        },
        GestureStep::Wait(60),
        GestureStep::Press(true),
        GestureStep::Move { to, frames: 6 },
        GestureStep::Move {
            to: from,
            frames: 10,
        },
        GestureStep::Press(false),
        GestureStep::Wait(100),
    ]
}

/// Into the face, over his fists.
const FIST_ON_THE_HEAD: &[GestureStep] = &punch_at((0.52, 0.07), (0.06, 0.07));
/// Into the forearms he holds up.
const FIST_ON_THE_GUARD: &[GestureStep] = &punch_at((0.68, 0.28), (0.22, 0.28));
/// Under his elbows, over the lowest ribs.
const FIST_ON_THE_BODY: &[GestureStep] = &punch_at((0.54, 0.40), (0.08, 0.40));

/// The knife set on the front upper arm and drawn along it to the elbow.
const KNIFE_ALONG_THE_ARM: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.10, 0.235),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (0.215, 0.36),
        frames: 20,
    },
    GestureStep::Press(false),
    GestureStep::Move {
        to: (0.6, 0.5),
        frames: 14,
    },
    GestureStep::Wait(100),
];

/// A knife driven from `from` to `to` in six steps, about 7 m/s, held there,
/// and drawn back. The hand comes nearer first, as one that aims does, which
/// turns the blade toward him.
const fn stab_at(from: (f64, f64), to: (f64, f64)) -> [GestureStep; 9] {
    [
        GestureStep::Move {
            to: (from.0 + 0.40, from.1),
            frames: 0,
        },
        GestureStep::Wait(10),
        GestureStep::Move {
            to: from,
            frames: 50,
        },
        GestureStep::Press(true),
        GestureStep::Move { to, frames: 6 },
        GestureStep::Wait(20),
        GestureStep::Move {
            to: from,
            frames: 20,
        },
        GestureStep::Press(false),
        GestureStep::Wait(80),
    ]
}

const KNIFE_SLASHES_THE_GUARD: &[GestureStep] = &stab_at((0.66, 0.28), (0.20, 0.28));
const KNIFE_INTO_THE_BELLY: &[GestureStep] = &stab_at((0.55, 0.42), (0.12, 0.42));
const KNIFE_INTO_THE_THIGH: &[GestureStep] = &stab_at((0.58, 0.60), (0.14, 0.60));

/// A tool carried across him and back with the button up.
const CARRIED_ACROSS: &[GestureStep] = &[
    GestureStep::Move {
        to: (-0.40, 0.30),
        frames: 0,
    },
    GestureStep::Wait(5),
    GestureStep::Move {
        to: (0.40, 0.35),
        frames: 30,
    },
    GestureStep::Move {
        to: (-0.40, 0.50),
        frames: 30,
    },
    GestureStep::Wait(10),
];

/// Pressed against his back and dragged down it to the hip.
const DRAGGED_DOWN_THE_BACK: &[GestureStep] = &[
    GestureStep::Move {
        to: (-0.30, 0.25),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (-0.07, 0.25),
        frames: 15,
    },
    GestureStep::Move {
        to: (-0.07, 0.45),
        frames: 60,
    },
    GestureStep::Wait(20),
    GestureStep::Press(false),
    GestureStep::Wait(60),
];

/// Swung into his belly and straight back.
const ACROSS_AND_BACK: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.55, 0.42),
        frames: 0,
    },
    GestureStep::Wait(60),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (-0.15, 0.42),
        frames: 10,
    },
    GestureStep::Move {
        to: (0.55, 0.42),
        frames: 10,
    },
    GestureStep::Wait(10),
    GestureStep::Press(false),
    GestureStep::Wait(80),
];

/// The tool rests beside him, then a finger is put down on his chest: the hand
/// is there at once, with the button down.
const FINGER_LANDS_ON_THE_CHEST: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.55, 0.32),
        frames: 0,
    },
    GestureStep::Wait(30),
    GestureStep::Move {
        to: (0.02, 0.32),
        frames: 0,
    },
    GestureStep::Press(true),
    GestureStep::Wait(20),
    GestureStep::Press(false),
    GestureStep::Wait(20),
];

/// A finger put down on the chest of a body nothing has touched yet, so the
/// tool is taken up there for the first time with the button down.
const FIRST_TOUCH_ON_THE_CHEST: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.02, 0.32),
        frames: 0,
    },
    GestureStep::Press(true),
    GestureStep::Wait(30),
    GestureStep::Press(false),
    GestureStep::Wait(20),
];

/// The plays: a knife's must behave as `cut` says, the other tools as `struck`.
pub(super) fn plays(cut: ScenarioExpectations, struck: ScenarioExpectations) -> Vec<Scenario> {
    use Often::*;
    use Outcome::*;
    // The tool never snaps round.
    let steady = ScenarioExpectations {
        tool_turn: DoubleBand::range(0.0, 30.0),
        tool_snaps: IntBand::range(0, 0),
        ..ScenarioExpectations::default()
    };
    // Taken up inside him, a tool passes through and hurts nothing.
    let passes_through = ScenarioExpectations {
        contacts: IntBand::range(0, 0),
        bone_fractures: IntBand::range(0, 0),
        skin_tears: IntBand::range(0, 0),
        contusion_events: IntBand::range(0, 0),
        ..steady
    };
    // A punch lands, and the fist turns no faster than its forearm can swing
    // round behind it.
    let punched = ScenarioExpectations {
        contacts: IntBand::at_least(1),
        ..steady
    };
    // Nothing hurts him, and he is on his feet at the end.
    let unhurt = ScenarioExpectations {
        bone_fractures: IntBand::range(0, 0),
        skin_tears: IntBand::range(0, 0),
        bone_joint_breaks: IntBand::range(0, 0),
        bone_joint_subluxations: IntBand::range(0, 0),
        contusion_events: IntBand::range(0, 0),
        down_at_end: IntBand::range(0, 0),
        ..ScenarioExpectations::default()
    };
    let play = |name, intent, tool, steps, expectations, real| Scenario {
        name,
        region: "boxer",
        intent,
        play: Play::Gesture(Gesture {
            tool,
            power: swing_power(tool),
            steps,
        }),
        on: Figure::Boxer,
        expectations,
        real,
        bone_strength: 1.0,
    };
    vec![
        // Seven seconds with nobody near: he boxes his shadow and stays up.
        play(
            "boxer_left_alone",
            "stance",
            ToolMode::Heavy,
            LEFT_ALONE,
            unhurt,
            &[],
        ),
        // His own punches at nothing hurt him no more than a boxer's do.
        play(
            "boxer_punches",
            "punch",
            ToolMode::Heavy,
            COMBINATION,
            unhurt,
            &[],
        ),
        // The sledgehammer at about 5.7 m/s, 73 J, on the forearms he holds up.
        play(
            "boxer_hammer_on_the_guard",
            "high",
            ToolMode::Heavy,
            HAMMER_ON_THE_GUARD,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Usually, FOREARM),
            ],
        ),
        // The same on the front shin, two thirds of what breaks one, and a man
        // whose shin broke goes down.
        play(
            "boxer_hammer_on_the_shin",
            "high",
            ToolMode::Heavy,
            HAMMER_ON_THE_SHIN,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Shin), Sometimes, SHIN),
                check!(StandsOnABrokenShin, Rarely, BROKEN_SHIN),
            ],
        ),
        // The same on the front thigh, 0.6 of what breaks one.
        play(
            "boxer_hammer_on_the_thigh",
            "high",
            ToolMode::Heavy,
            HAMMER_ON_THE_THIGH,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Thigh), Sometimes, THIGH),
            ],
        ),
        // The same on the forehead: over 5 kN.
        play(
            "boxer_hammer_on_the_head",
            "high",
            ToolMode::Heavy,
            HAMMER_ON_THE_HEAD,
            struck,
            &[
                check!(Breaks(BonePart::Skull), Usually, SKULL),
                check!(KnocksOut, Usually, THROWN_HARDER),
            ],
        ),
        // At about 4.9 m/s the skull stands it, but his head is thrown at about
        // 100 g.
        play(
            "boxer_hammer_on_the_head_slower",
            "medium",
            ToolMode::Heavy,
            HAMMER_ON_THE_HEAD_SLOWER,
            struck,
            &[
                check!(Breaks(BonePart::Skull), Sometimes, SKULL),
                check!(Rocks, Sometimes, THROWN_HEAD),
            ],
        ),
        // A bat at about 9 m/s, 32 J, under his guard into the belly.
        play(
            "boxer_bat_on_the_belly",
            "medium",
            ToolMode::Blunt,
            BAT_ON_THE_BELLY,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(BreaksAnyBone, Rarely, RIBS),
            ],
        ),
        // A knife drawn across his side at about 1 m/s.
        play(
            "boxer_knife_across_the_side",
            "cut",
            ToolMode::Sharp,
            KNIFE_ACROSS_THE_SIDE,
            ScenarioExpectations {
                cut_openings: IntBand::at_least(1),
                ..cut
            },
            &[
                check!(OpensSkin, Always, SKIN_CUT),
                check!(BreaksAnyBone, Never, SKIN_CUT),
            ],
        ),
        // The bat, at about 9.5 m/s, 36 J, sweeps his front foot away: he falls,
        // and has got up by himself before the end.
        play(
            "boxer_bat_sweeps_the_foot",
            "medium",
            ToolMode::Blunt,
            BAT_SWEEPS_THE_FOOT,
            ScenarioExpectations {
                went_down: IntBand::range(1, 1),
                down_at_end: IntBand::range(0, 0),
                ..struck
            },
            &[
                check!(Bruises, Always, BRUISE),
                check!(BreaksAnyBone, Rarely, SHIN_BAT),
            ],
        ),
        // A bat at about 7 m/s, 21 J, into the forearms he holds up: about what
        // breaks one.
        play(
            "boxer_bat_on_the_guard",
            "medium",
            ToolMode::Blunt,
            BAT_ON_THE_GUARD,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Sometimes, FOREARM),
                check!(OpenFracture, Rarely, BAT_OPEN),
            ],
        ),
        // An ordinary man's hard swing, about 16 m/s and 110 J, into the bone
        // bats break most often: a forearm raised to ward off a blow.
        play(
            "boxer_bat_hard_on_the_guard",
            "high",
            ToolMode::Blunt,
            BAT_HARD_ON_THE_GUARD,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Always, BAT_ASSAULTS),
                check!(OpenFracture, Rarely, BAT_OPEN),
            ],
        ),
        // A bat at about 3 m/s, 4 J, knocks his arms aside and no more.
        play(
            "boxer_bat_taps_the_guard",
            "low",
            ToolMode::Blunt,
            BAT_TAPS_THE_GUARD,
            struck,
            &[check!(BreaksAnyBone, Never, FOREARM)],
        ),
        // The sledgehammer at about 3 m/s, 20 J, into the forearms: the blow
        // that broke forearms in the laboratory, where they were held still.
        play(
            "boxer_hammer_slowly_on_the_guard",
            "medium",
            ToolMode::Heavy,
            HAMMER_SLOWLY_ON_THE_GUARD,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Sometimes, FOREARM),
                // A break it only just makes seldom comes out open.
                check!(OpenFracture, Rarely, IRON_OPEN),
            ],
        ),
        // At its top speed, 10.6 m/s and 250 J, through the guard into the
        // chest; the pieces of bone it breaks settle in the flesh round them.
        play(
            "boxer_hammer_through_the_guard",
            "high",
            ToolMode::Heavy,
            HAMMER_THROUGH_THE_GUARD,
            ScenarioExpectations {
                final_free_fragments: IntBand::range(1, 40),
                fragment_bone_contacts: IntBand::at_least(1),
                ..struck
            },
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Always, FOREARM),
                check!(Breaks(BonePart::Rib), Sometimes, RIBS),
                check!(OpenFracture, Sometimes, IRON_OPEN),
            ],
        ),
        // Leant on his belly at about 1.2 m/s, 3 J: at most a light bruise.
        play(
            "boxer_hammer_pushed_into_the_belly",
            "low",
            ToolMode::Heavy,
            HAMMER_PUSHED_INTO_THE_BELLY,
            struck,
            &[
                check!(BreaksAnyBone, Never, FOREARM),
                check!(OpensSkin, Never, BLUNT_SPLIT),
            ],
        ),
        // Swung there at about 2.5 m/s, 14 J: a bruise.
        play(
            "boxer_hammer_on_the_belly",
            "medium",
            ToolMode::Heavy,
            HAMMER_ON_THE_BELLY,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(BreaksAnyBone, Never, RIBS),
                check!(OpensSkin, Rarely, BLUNT_SPLIT),
            ],
        ),
        // A bat into the front shin at about 6 m/s, 15 J.
        play(
            "boxer_bat_on_the_shin",
            "medium",
            ToolMode::Blunt,
            BAT_ON_THE_SHIN,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Shin), Never, SHIN),
            ],
        ),
        // The hard swing into the shin, about as much as it takes.
        play(
            "boxer_bat_hard_on_the_shin",
            "high",
            ToolMode::Blunt,
            BAT_HARD_ON_THE_SHIN,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Shin), Sometimes, SHIN_BAT),
                check!(StandsOnABrokenShin, Rarely, BROKEN_SHIN),
            ],
        ),
        // A bat at about 8 m/s, 20 J, down on his forehead: the skull, which
        // breaks at about 5 kN, holds.
        play(
            "boxer_bat_on_the_head",
            "medium",
            ToolMode::Blunt,
            BAT_ON_THE_HEAD,
            ScenarioExpectations {
                // It glances off his forehead onto his fists.
                tool_turning: DoubleBand::range(0.0, 60.0),
                ..struck
            },
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Skull), Rarely, SKULL),
            ],
        ),
        // A hard bare-knuckle punch, about 8 m/s with 2.9 kg behind it.
        play(
            "boxer_fist_on_the_head",
            "punch",
            ToolMode::Fist,
            FIST_ON_THE_HEAD,
            punched,
            &[
                check!(Bruises, Usually, BRUISE),
                check!(OpensSkin, Rarely, PUNCH_CUT),
                check!(Breaks(BonePart::Skull), Never, PUNCH_SKULL),
            ],
        ),
        play(
            "boxer_fist_on_the_guard",
            "punch",
            ToolMode::Fist,
            FIST_ON_THE_GUARD,
            punched,
            &[
                check!(Bruises, Usually, BRUISE),
                check!(OpensSkin, Rarely, PUNCH_BODY_CUT),
                check!(Breaks(BonePart::Forearm), Never, PUNCH_GUARD),
            ],
        ),
        play(
            "boxer_fist_on_the_body",
            "punch",
            ToolMode::Fist,
            FIST_ON_THE_BODY,
            punched,
            &[
                check!(Bruises, Usually, BRUISE),
                check!(OpensSkin, Rarely, PUNCH_BODY_CUT),
                check!(Breaks(BonePart::Rib), Rarely, PUNCH_RIBS),
            ],
        ),
        // A knife drawn slowly down the front upper arm, over its artery.
        play(
            "boxer_knife_along_the_arm",
            "cut",
            ToolMode::Sharp,
            KNIFE_ALONG_THE_ARM,
            ScenarioExpectations {
                cut_openings: IntBand::at_least(1),
                ..cut
            },
            &[
                check!(OpensSkin, Always, SKIN_CUT),
                check!(BreaksAnyBone, Never, SKIN_CUT),
            ],
        ),
        // A real slash's speed, about 7 m/s, into the forearms he holds up.
        play(
            "boxer_knife_slashes_the_guard",
            "cut",
            ToolMode::Sharp,
            KNIFE_SLASHES_THE_GUARD,
            steady,
            &[check!(OpensSkin, Always, SKIN_CUT)],
        ),
        // Driven into him as fast: deep, but it breaks no bone.
        play(
            "boxer_knife_into_the_belly",
            "cut",
            ToolMode::Sharp,
            KNIFE_INTO_THE_BELLY,
            steady,
            &[
                check!(OpensSkin, Always, SKIN_CUT),
                check!(BreaksAnyBone, Never, SKIN_CUT),
            ],
        ),
        play(
            "boxer_knife_into_the_thigh",
            "cut",
            ToolMode::Sharp,
            KNIFE_INTO_THE_THIGH,
            steady,
            &[
                check!(OpensSkin, Always, SKIN_CUT),
                check!(BreaksAnyBone, Never, SKIN_CUT),
            ],
        ),
        // A bat carried over him with the button up stays upright in the hand
        // and touches nothing.
        play(
            "boxer_bat_carried_across",
            "steady",
            ToolMode::Blunt,
            CARRIED_ACROSS,
            ScenarioExpectations {
                contacts: IntBand::range(0, 0),
                tool_turn: DoubleBand::range(0.0, 1.0),
                tool_turning: DoubleBand::range(0.0, 1.0),
                ..steady
            },
            &[],
        ),
        // Pressed against his back and dragged down it, a bat or a hammer slides
        // along him nearly upright.
        play(
            "boxer_bat_dragged_down_the_back",
            "steady",
            ToolMode::Blunt,
            DRAGGED_DOWN_THE_BACK,
            ScenarioExpectations {
                tool_turning: DoubleBand::range(0.0, 50.0),
                ..struck
            },
            &[check!(BreaksAnyBone, Never, FOREARM)],
        ),
        play(
            "boxer_hammer_dragged_down_the_back",
            "steady",
            ToolMode::Heavy,
            DRAGGED_DOWN_THE_BACK,
            struck,
            &[check!(BreaksAnyBone, Never, FOREARM)],
        ),
        // Swung into his belly and back, a bat keeps its barrel across the
        // swing both ways instead of spinning round at the turn.
        play(
            "boxer_bat_across_and_back",
            "steady",
            ToolMode::Blunt,
            ACROSS_AND_BACK,
            ScenarioExpectations {
                tool_turning: DoubleBand::range(0.0, 50.0),
                ..struck
            },
            &[check!(Bruises, Always, BRUISE)],
        ),
        // A finger put down on his chest, far from where the hammer rested,
        // takes the hammer up there: it is not flung across through his arms,
        // and gripped inside him it passes through.
        play(
            "boxer_finger_lands_on_the_chest",
            "touch",
            ToolMode::Heavy,
            FINGER_LANDS_ON_THE_CHEST,
            passes_through,
            &[],
        ),
        // The first touch of all, on a phone.
        play(
            "boxer_first_touch_on_the_chest",
            "touch",
            ToolMode::Heavy,
            FIRST_TOUCH_ON_THE_CHEST,
            passes_through,
            &[],
        ),
        cut_thigh_bleeds_again(struck),
    ]
}

/// A knife cut down his front thigh clots, then a bat strikes it: a fresh clot
/// is weak, so the cut bleeds again.
fn cut_thigh_bleeds_again(struck: ScenarioExpectations) -> Scenario {
    use Often::*;
    use Outcome::*;
    let swing = |tool, start, end, windup_frames, strike_frames, settle_frames| Strike {
        tool,
        start,
        end,
        windup_frames,
        strike_frames,
        settle_frames,
        power: swing_power(tool),
    };
    Scenario {
        name: "boxer_cut_thigh_bleeds_again",
        region: "boxer",
        intent: "rebleed",
        play: Play::Swing(
            swing(ToolMode::Sharp, (0.095, 0.56), (0.13, 0.66), 40, 16, 260),
            Some(swing(ToolMode::Blunt, (0.50, 0.64), (0.05, 0.64), 6, 9, 60)),
        ),
        on: Figure::Boxer,
        expectations: ScenarioExpectations {
            wound_reopens: IntBand::range(1, 30),
            blood_trail_length: DoubleBand::range(10.0, f64::INFINITY),
            ..struck
        },
        real: &[
            check!(OpensSkin, Always, SKIN_CUT),
            check!(Bruises, Always, BRUISE),
        ],
        bone_strength: 1.0,
    }
}
