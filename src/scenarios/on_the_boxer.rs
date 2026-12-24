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

/// The plays: a knife's must behave as `cut` says, the other tools as `struck`.
pub(super) fn plays(cut: ScenarioExpectations, struck: ScenarioExpectations) -> Vec<Scenario> {
    use Often::*;
    use Outcome::*;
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
    ]
}
