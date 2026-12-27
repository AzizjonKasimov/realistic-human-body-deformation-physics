//! The tuned plays: scripted strikes and gestures on the sandbox's boxer
//! ([`create_lone_boxer`]), played the way the app is. He is seen from the side,
//! keeps his balance by himself, falls when a blow takes it, and gets up. Each
//! play checks what it does in real life (`real`, from injury research), and
//! that the engine and the tool in hand behave (`expectations`).

use super::*;

// The research behind the real-world checks, in short; `docs/INJURY_REFERENCE.md`
// has the numbers and the sources in full. Speeds are given for the 1.75 m man
// he stands for, energies for the 4.5 kg hammer head or the 0.8 kg bat. How often
// a blow breaks a bone follows from its energy against the bone's estimated
// breaking energy (forearm 20 J, shin 100 J, thigh 120 J): at 4 times or more
// always, 2-4 times usually, 0.5-2 times sometimes, 0.25-0.5 times rarely, below
// that never.
const BRUISE: &str = "Desmoulin and Anderson 2007: half of 3.2 J blows bruise";
const FOREARM: &str = "Begeman and Pratima 1999: 4.5 kg at 3 m/s, about 20 J, breaks forearms";
const THIGH: &str =
    "Kennedy et al. 2004: 123 J broke all 45 thigh bones held at both ends; Barnes et al. 2022: 47 J on a thigh only bruised";
const SHIN: &str =
    "Nyquist et al. 1985: the shin takes 3 times the forearm's bending, roughly 100 J";
const RIBS: &str = "Kent and Patrie 2005: ribs break once the chest is pressed in about a third";
const BAT_ASSAULTS: &str =
    "Bryant et al. 1992: bats break the forearm most; Guo et al. 2026: an ordinary man's swing carries 112 J";
const SHIN_BAT: &str = "Levy et al. 1994: bat blows break the shin";
const SKIN_CUT: &str =
    "Bleetman et al. 2003: slashes press up to 212 N; skin gives way far below that";
const BAT_OPEN: &str = "Bryant et al. 1992: a fifth of fractures from bat blows were open";
const IRON_OPEN: &str =
    "Nolan et al. 2000: 44% of fractures from clubs were open; Eames et al. 1997: 70% of iron-bar victims had open fractures";
const SKULL: &str =
    "Allsop et al. 1991: the side of the skull breaks at about 5 kN; AAFS 2018: 5.2 kN under bats";
const BLUNT_SPLIT: &str =
    "Sharkey et al. 2012: blunt blows split skin over bone; Barnes et al. 2022: 47 J left a thigh unsplit";
const PUNCH_SKULL: &str =
    "Raymond et al. 2009: the temple breaks at 5.6 kN, Walilko et al. 2005: a boxer's punch peaks at 3.4 kN; one-punch deaths come from the fall (Pilgrim et al. 2014)";
const PUNCH_CUT: &str =
    "Muzzi et al. 2022: 28% of bare-knuckle fighters had a facial cut over a whole bout of punches";
const PUNCH_BODY_CUT: &str =
    "Muzzi et al. 2022 list the cuts of 141 bare-knuckle bouts only on the face and the puncher's hand; Shepherd et al. 1990: two thirds of assault victims' cuts were on the face";
const PUNCH_GUARD: &str =
    "Muzzi et al. 2022 list no broken arm in 141 bare-knuckle bouts; Begeman and Pratima 1999: 1.37 kN breaks a forearm held at both ends";
const PUNCH_RIBS: &str =
    "Muzzi et al. 2022 list no broken rib in 141 bare-knuckle bouts; Viano et al. 1989: ribs broke under 240-1030 J side impacts";
const THROWN_HEAD: &str =
    "Towns et al. 2026: a head thrown at about 100 g is concussed as often as not";
const THROWN_HARDER: &str =
    "Towns et al. 2026: 10 of 47 athletes concussed, at even odds at about 100 g, lost consciousness; this blow throws the head harder";
const BROKEN_SHIN: &str =
    "AAOS OrthoInfo: with a broken shin comes the inability to walk or bear weight on the leg";

/// A [`RealCheck`] built as a constant, so a scenario's list of them lasts as
/// long as the program.
macro_rules! check {
    ($outcome:expr, $often:expr, $source:expr) => {
        RealCheck {
            outcome: $outcome,
            often: $often,
            source: $source,
            gap: "",
        }
    };
    ($outcome:expr, $often:expr, $source:expr, gap: $gap:expr) => {
        RealCheck {
            outcome: $outcome,
            often: $often,
            source: $source,
            gap: $gap,
        }
    };
}

/// How many steps he stands before a blow comes, until he stands still. The AI
/// takes him on step 60, and both his arms jump into its guard for a quarter
/// of a second, at up to 2.4 m/s: every blow came just then until 2026-12-25,
/// and met a guard that came to meet it.
const STANDS: i32 = 100;

/// A hand that comes to `from`, waits while he stands (`STANDS`), brings the
/// tool down to `to` over `frames` steps, holds it there for ten, and takes it
/// back, and what comes of it is watched for `after` steps.
const fn blow_at(
    from: (f64, f64),
    to: (f64, f64),
    (frames, after): (i32, i32),
) -> [GestureStep; 8] {
    [
        GestureStep::Move {
            to: from,
            frames: 0,
        },
        GestureStep::Wait(STANDS),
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
    GestureStep::Wait(STANDS),
    GestureStep::Act(0, Move::Jab),
    GestureStep::Wait(40),
    GestureStep::Act(0, Move::Cross),
    GestureStep::Wait(40),
    GestureStep::Act(0, Move::Jab),
    GestureStep::Wait(20),
    GestureStep::Act(0, Move::Cross),
    GestureStep::Wait(120),
];

const HAMMER_ON_THE_GUARD: &[GestureStep] = &blow_at((0.62, 0.26), (0.0, 0.26), (12, 110));
const HAMMER_ON_THE_SHIN: &[GestureStep] = &blow_at((0.62, 0.73), (0.04, 0.73), (12, 120));
const HAMMER_ON_THE_THIGH: &[GestureStep] = &blow_at((0.62, 0.60), (0.02, 0.60), (12, 120));
/// Over the glove he holds before his face, which else takes the blow.
const HAMMER_ON_THE_HEAD: &[GestureStep] = &blow_at((0.62, 0.05), (0.02, 0.05), (12, 120));
const HAMMER_ON_THE_HEAD_SLOWER: &[GestureStep] = &blow_at((0.62, 0.07), (0.02, 0.07), (14, 90));
const BAT_ON_THE_BELLY: &[GestureStep] = &blow_at((0.62, 0.44), (0.04, 0.44), (8, 100));

/// The knife set on his side and drawn down and forward across it.
const KNIFE_ACROSS_THE_SIDE: &[GestureStep] =
    &draw_along((-0.30, 0.17), (0.02, 0.29), (0.09, 0.45), 18);

/// The bat drawn back along the floor through his front ankle.
const BAT_SWEEPS_THE_FOOT: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.62, 0.93),
        frames: 0,
    },
    GestureStep::Wait(STANDS),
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
    GestureStep::Wait(300),
];

/// The hammer set against his back between the shoulders and pushed on forward.
const HAMMER_PUSHES_HIM_OVER: &[GestureStep] = &[
    GestureStep::Move {
        to: (-0.45, 0.22),
        frames: 0,
    },
    GestureStep::Wait(STANDS),
    GestureStep::Press(true),
    GestureStep::Move {
        to: (0.45, 0.22),
        frames: 36,
    },
    GestureStep::Press(false),
    GestureStep::Move {
        to: (-0.60, 0.10),
        frames: 14,
    },
    GestureStep::Wait(280),
];

/// A bat about as fast as one swung in an assault, and at an ordinary man's
/// hardest, into the forearms he holds up.
const BAT_ON_THE_GUARD: &[GestureStep] = &blow_at((0.62, 0.24), (0.0, 0.24), (10, 110));
const BAT_HARD_ON_THE_GUARD: &[GestureStep] = &blow_at((0.90, 0.22), (0.0, 0.22), (6, 120));
const BAT_TAPS_THE_GUARD: &[GestureStep] = &blow_at((0.55, 0.24), (0.10, 0.24), (16, 90));
const HAMMER_SLOWLY_ON_THE_GUARD: &[GestureStep] = &blow_at((0.40, 0.26), (0.05, 0.26), (12, 110));
const HAMMER_THROUGH_THE_GUARD: &[GestureStep] = &blow_at((0.80, 0.30), (0.0, 0.30), (9, 120));
const HAMMER_ON_THE_BELLY: &[GestureStep] = &blow_at((0.40, 0.42), (0.04, 0.42), (16, 100));
const HAMMER_HARD_ON_THE_BELLY: &[GestureStep] = &blow_at((0.75, 0.42), (0.02, 0.42), (16, 120));
const BAT_ON_THE_SHIN: &[GestureStep] = &blow_at((0.55, 0.80), (0.05, 0.80), (10, 110));
const BAT_HARD_ON_THE_SHIN: &[GestureStep] = &blow_at((0.90, 0.82), (0.0, 0.82), (6, 120));
/// Brought down on his forehead over the fists he holds up.
const BAT_ON_THE_HEAD: &[GestureStep] = &blow_at((0.50, -0.11), (0.02, 0.09), (8, 110));

/// The hammer leant on his belly and held there.
const HAMMER_PUSHED_INTO_THE_BELLY: &[GestureStep] = &[
    GestureStep::Move {
        to: (0.40, 0.42),
        frames: 0,
    },
    GestureStep::Wait(STANDS),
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
        GestureStep::Wait(STANDS),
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

/// The knife set on the upper arm in front and drawn along it to the elbow.
const KNIFE_ALONG_THE_ARM: &[GestureStep] =
    &draw_along((-0.20, 0.06), (0.06, 0.24), (0.18, 0.38), 20);

/// A knife set down at `from` and drawn to `to` in `frames` steps. The hand
/// comes nearer from `far` first, as one that aims does, which turns the blade
/// the way it is to cut: taken up where it is set down, it lay the other way,
/// turned round in the cut, and hardly opened him.
const fn draw_along(
    far: (f64, f64),
    from: (f64, f64),
    to: (f64, f64),
    frames: i32,
) -> [GestureStep; 8] {
    [
        GestureStep::Move { to: far, frames: 0 },
        GestureStep::Wait(STANDS - 50),
        GestureStep::Move {
            to: from,
            frames: 50,
        },
        GestureStep::Press(true),
        GestureStep::Move { to, frames },
        GestureStep::Press(false),
        GestureStep::Move {
            to: (0.6, 0.5),
            frames: 14,
        },
        GestureStep::Wait(100),
    ]
}

/// A knife driven from `from` to `to` in six steps, about 7 m/s, held there,
/// and drawn back. The hand comes nearer from `far` first, as one that aims
/// does, which turns the blade toward him.
const fn stab_at(far: (f64, f64), from: (f64, f64), to: (f64, f64)) -> [GestureStep; 9] {
    [
        GestureStep::Move { to: far, frames: 0 },
        GestureStep::Wait(STANDS - 50),
        GestureStep::Move {
            to: from,
            frames: 50,
        },
        GestureStep::Press(true),
        GestureStep::Move { to, frames: 6 },
        GestureStep::Wait(20),
        GestureStep::Move {
            to: from,
            frames: 26,
        },
        GestureStep::Press(false),
        GestureStep::Wait(80),
    ]
}

/// Through the middle of the forearms he holds up, where their arteries run.
const KNIFE_SLASHES_THE_GUARD: &[GestureStep] = &stab_at((1.06, 0.30), (0.66, 0.30), (0.16, 0.30));
const KNIFE_INTO_THE_BELLY: &[GestureStep] = &stab_at((0.95, 0.42), (0.55, 0.42), (0.12, 0.42));
const KNIFE_INTO_THE_THIGH: &[GestureStep] = &stab_at((0.98, 0.60), (0.58, 0.60), (0.14, 0.60));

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
    GestureStep::Wait(STANDS),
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
    GestureStep::Wait(STANDS),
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

/// The tuned plays.
pub fn scenarios() -> Vec<Scenario> {
    use Often::*;
    use Outcome::*;
    // The tool never snaps round.
    let steady = ScenarioExpectations {
        tool_turn: DoubleBand::range(0.0, 30.0),
        tool_snaps: IntBand::range(0, 0),
        ..ScenarioExpectations::default()
    };
    // A blow reaches him, and broken bone does not sink into itself or spin
    // wildly.
    let cut = ScenarioExpectations {
        contacts: IntBand::at_least(1),
        fragment_overlap: DoubleBand::range(0.0, 18.0),
        bone_spin: DoubleBand::range(0.0, 38.0),
        ..steady
    };
    // A bat or hammer in hand turns smoothly: no faster than it could swing
    // round the hands, which is under 16 degrees a step even at full speed.
    let struck = ScenarioExpectations {
        tool_turn: DoubleBand::range(0.0, 16.0),
        tool_turning: DoubleBand::range(0.0, 50.0),
        ..cut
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
        intent,
        play: Play::Gesture(Gesture {
            tool,
            power: swing_power(tool),
            steps,
        }),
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
        // His own punches at nothing hurt him no more than a boxer's do, and are
        // as fast as people's hardest: 5.7 to 11.1 m/s (Adamec et al. 2021).
        play(
            "boxer_punches",
            "punch",
            ToolMode::Heavy,
            COMBINATION,
            ScenarioExpectations {
                fist_speed: DoubleBand::range(1829.0, 3562.0),
                ..unhurt
            },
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
                check!(OpensSkin, Rarely, BLUNT_SPLIT),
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
        // The bat, at about 9.5 m/s, 36 J, drawn back along the floor against his
        // front foot: it gives him 6 N s and then drags with an arm's 200 N, less than
        // the floor grips a foot with that bears half of him, and he keeps his feet.
        play(
            "boxer_bat_sweeps_the_foot",
            "medium",
            ToolMode::Blunt,
            BAT_SWEEPS_THE_FOOT,
            ScenarioExpectations {
                down_at_end: IntBand::range(0, 0),
                ..struck
            },
            &[
                check!(Bruises, Always, BRUISE),
                check!(BreaksAnyBone, Rarely, SHIN_BAT),
            ],
        ),
        // The hammer set against his back and pushed on with an arm's strength: he
        // goes over it forward, breaks nothing, and has got up by himself before the
        // end.
        play(
            "boxer_hammer_pushes_him_over",
            "low",
            ToolMode::Heavy,
            HAMMER_PUSHES_HIM_OVER,
            ScenarioExpectations {
                went_down: IntBand::range(1, 1),
                down_at_end: IntBand::range(0, 0),
                bone_fractures: IntBand::range(0, 0),
                bone_joint_breaks: IntBand::range(0, 0),
                ..struck
            },
            &[check!(BreaksAnyBone, Never, RIBS)],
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
        // At its top speed, 10.6 m/s and 250 J, through the guard: his arms
        // take it before his ribs do.
        play(
            "boxer_hammer_through_the_guard",
            "high",
            ToolMode::Heavy,
            HAMMER_THROUGH_THE_GUARD,
            ScenarioExpectations {
                final_free_fragments: IntBand::range(2, 40),
                ..struck
            },
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Forearm), Always, FOREARM),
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
        // Swung there hard, at about 5 m/s, 56 J: it dents his belly and leaves
        // it closed, as nothing hard lies behind it to split the skin on. His
        // belly shows no higher than the head of the hammer between his elbow
        // and his thigh, and in a third of the runs it catches the elbow too and
        // breaks the forearm.
        play(
            "boxer_hammer_hard_on_the_belly",
            "high",
            ToolMode::Heavy,
            HAMMER_HARD_ON_THE_BELLY,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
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
        // The hard swing into the shin, about as much as it takes. In front the
        // bone lies right under the skin, which softens nothing.
        play(
            "boxer_bat_hard_on_the_shin",
            "high",
            ToolMode::Blunt,
            BAT_HARD_ON_THE_SHIN,
            struck,
            &[
                check!(Bruises, Always, BRUISE),
                check!(Breaks(BonePart::Shin), Usually, SHIN_BAT),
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
            // Slashed as fast, the blade turns 28 to 31 degrees in a step.
            ScenarioExpectations {
                tool_turn: DoubleBand::range(0.0, 33.0),
                ..steady
            },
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
            struck,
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
            struck,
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
        cut_thigh_bleeds_again(cut),
    ]
}

/// A knife cut down his front thigh clots, then a bat strikes it: a fresh clot
/// is weak, so the cut bleeds again.
fn cut_thigh_bleeds_again(cut: ScenarioExpectations) -> Scenario {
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
        intent: "rebleed",
        play: Play::Swing(
            swing(ToolMode::Sharp, (0.095, 0.56), (0.13, 0.66), 40, 16, 260),
            Some(swing(ToolMode::Blunt, (0.70, 0.64), (0.05, 0.64), 6, 9, 60)),
        ),
        expectations: ScenarioExpectations {
            wound_reopens: IntBand::range(1, 30),
            blood_trail_length: DoubleBand::range(10.0, f64::INFINITY),
            ..cut
        },
        real: &[
            check!(OpensSkin, Always, SKIN_CUT),
            check!(Bruises, Always, BRUISE),
        ],
        bone_strength: 1.0,
    }
}
