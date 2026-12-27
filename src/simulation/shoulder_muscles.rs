//! What moves a fighter's shoulders (`shoulders.rs`): the trunk turns, each shoulder
//! blade slides on the ribs that turn with it, and the arm hangs on the blade.
//!
//! These work one behind the other ([`Chain`]). What a blade's muscles push the
//! shoulder forward with, they push the ribs back with, and the muscles that turn the
//! trunk have to hold that; so their speeds add up, and their forces do not. A shoulder
//! is pushed no harder than its blade's muscles can, however strong the trunk, and goes
//! fast by the trunk turning under a blade that holds still. (Counted side by side, as
//! they first were, they pushed it with twice what either can, and with a third of it
//! at the speed of a cross, the blade's muscles giving nothing at 3 m/s.)
//!
//! The trunk brings one shoulder forward as it takes the other back, so nothing but the
//! blades' own muscles, which tire, holds both of them forward.
//!
//! Each of the three, the trunk's turn, the lead blade and the rear one, is held where
//! it is told to be by muscles that work like a joint's: they follow a new aim, switch
//! on and off and lose strength with speed as those do (`stance.rs`,
//! `Materials::muscle_switching`). The trunk's turning is worked out here, over each
//! substep's end, as the skeleton knows nothing of it seen from the side; what comes
//! out is how hard each blade is pushed along the chest (`one_skeleton.rs`).

use super::one_skeleton::{SWITCH_OFF, SWITCH_ON};
use super::stance::speed_strength;

/// How hard the muscles that turn a man's trunk push on his shoulders at most, in
/// newtons, both together: 141 +/- 27 N m, the trunks of 40 healthy men turned at
/// (Lindsay and Horton 2006, PMC2953310), one deviation over the mean, 17.5 cm from
/// the trunk's middle.
const TRUNK_STRENGTH: f64 = 960.0;
/// How hard a blade's own muscles push it forward and pull it back at most, held still,
/// in newtons: athletes' gave 4.94 +/- 0.96 N forward for each kilogram they weighed,
/// and 4.69 +/- 0.80 back, at 0.12 m/s, and 3.63 and 3.99 at 0.37 (Cools et al. 2005,
/// PMC1150223, Table 2, the dominant side of 30): one deviation over the mean for this
/// body, on Hill's curve through both speeds.
pub(super) const BLADE_STRENGTH: [f64; 2] = [510.0, 470.0];
/// The most each of the three can give each way: what brings the lead shoulder forward
/// or a blade forward, and what does the other.
pub(super) const STRENGTH: [[f64; 2]; 3] = [
    [TRUNK_STRENGTH, TRUNK_STRENGTH],
    BLADE_STRENGTH,
    BLADE_STRENGTH,
];
/// How fast a blade slides on the ribs when its muscles give nothing any more, in metres
/// a second, on that curve.
pub(super) const BLADE_FASTEST: f64 = 3.3;
/// The same of each, the trunk's by how little its strength falls with speed: 127, 119
/// and 118 N m at 60, 120 and 150 degrees a second, as Lindsay and Horton table it.
pub(super) const FASTEST: [f64; 3] = [15.0, BLADE_FASTEST, BLADE_FASTEST];
/// How stiffly each is held where it is aimed, in newtons a metre, all of its strength
/// over 2.5 to 5 cm; and how it is slowed, in newton seconds a metre.
pub(super) const STIFFNESS: f64 = 20000.0;
pub(super) const DAMPING: [f64; 3] = [900.0, 500.0, 500.0];
/// How long the muscles take to follow a new aim, in seconds; they switch on and off as
/// a joint's do (`one_skeleton.rs`).
pub(super) const FOLLOWS_WITHIN: f64 = 0.02;
/// What the trunk weighs against being turned, as its shoulders have to push it along,
/// in kilograms: about 0.1 kg m^2 without them and the arms, 17.5 cm from its middle.
pub(super) const TRUNK_TURNS_WITH: f64 = 3.3;
/// What slows each besides its muscles, in newton seconds a metre: its own tissues,
/// enough that a limp one does not swing.
pub(super) const TISSUES_SLOW: f64 = 40.0;
/// How stiffly bones and ligaments stop each at the end of its range, in newtons a
/// metre: 1,000 N over 2.5 cm.
pub(super) const STOPS: f64 = 40000.0;
/// How far the trunk turns each way, seen as how far that takes a shoulder forward or
/// back from the chest's middle, in body heights: 60 degrees.
pub(super) const TRUNK_REACHES: f64 = 15.2 / 175.0;
/// How many times the trunk's speed at a substep's end is worked out over again: each
/// time some of the muscles reach the most they can give, or stops touch. More change
/// nothing.
pub(super) const ROUNDS: usize = 4;
/// How much farther each goes for each metre that the trunk's turn brings the lead
/// shoulder forward, with the shoulders where they are.
const WITH_THE_TURN: [f64; 3] = [1.0, -1.0, 1.0];

/// What a fighter's shoulders are doing as a substep begins, the lead one first, what
/// they are told, and what their muscles can give.
#[derive(Clone, Copy, Debug)]
pub(super) struct Asked {
    /// How far forward each has slid from where it was built, in metres, and how fast it
    /// slides, in metres a second.
    pub(super) slid: [f64; 2],
    pub(super) speed: [f64; 2],
    /// How far the trunk is to bring the lead shoulder forward and the rear one back, and
    /// how far each blade is to go forward on the ribs.
    pub(super) told: [f64; 3],
    /// How far back and forward each of the three goes at most.
    pub(super) reaches: [[f64; 2]; 3],
    /// What share of its strength each has: dazed, tired or let go.
    pub(super) left: [[f64; 2]; 3],
}

/// The trunk as it turns, and how far the muscles along it have followed what they are
/// told.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Chain {
    /// How far the trunk's turn has brought the lead shoulder forward, and the rear one
    /// back, from where they were built, in metres, and how fast it does.
    pub(super) turned: f64,
    pub(super) turning: f64,
    /// Where the muscles hold the trunk's turn and each blade now.
    aims: [f64; 3],
    /// How far those that turn or push each of them each way are switched on.
    on: [[f64; 2]; 3],
}

/// How many numbers `Chain::as_numbers` gives.
#[cfg(test)]
pub(super) const SHOULDER_MUSCLES: usize = 11;

/// What a substep of a fighter's shoulders came to: how hard each blade is pushed
/// forward along the chest, in newtons; and of that, what its muscles gave, and how fast
/// it slid on the ribs.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pushed {
    pub(super) push: [f64; 2],
    pub(super) muscles: [f64; 2],
    pub(super) speed: [f64; 2],
}

/// One of the three over a substep, however fast the trunk turns by its end.
#[derive(Clone, Copy, Debug, Default)]
struct Held {
    /// Where it lies at the substep's end and how fast it goes, the trunk not turning,
    /// and how much more of either for each metre a second that it does.
    at: f64,
    speed: f64,
    /// What its muscles pull with then, and how that changes with the trunk's speed.
    pull: f64,
    eases: f64,
    /// The most they can give each way.
    gives: [f64; 2],
}

impl Held {
    /// What pushes it with the trunk turning at `turning`, how that changes with
    /// `turning`, and what of it its muscles give.
    fn pushed(&self, with: f64, [low, high]: [f64; 2], turning: f64, h: f64) -> [f64; 3] {
        let pull = self.pull + self.eases * turning;
        let muscles = pull.clamp(-self.gives[1], self.gives[0]);
        let mut push = muscles - TISSUES_SLOW * (self.speed + with * turning);
        let mut eases = -TISSUES_SLOW * with;
        if muscles == pull {
            eases += self.eases;
        }
        let at = self.at + with * turning * h;
        if at > high || at < low {
            push -= STOPS * (at - if at > high { high } else { low });
            eases -= STOPS * with * h;
        }
        [push, eases, muscles]
    }
}

impl Chain {
    /// Takes the shoulders over a substep `h` long: how hard each is pushed, the trunk
    /// turned on. The practice in MuJoCo has the same rule
    /// (`fighter_env.Shoulders.push`).
    pub(super) fn push(&mut self, asked: &Asked, h: f64) -> Pushed {
        let Asked { slid, speed, .. } = *asked;
        // The trunk, then each blade: its shoulder less what the trunk has brought it.
        let at = [
            self.turned,
            slid[0] + speed[0] * h - self.turned,
            slid[1] + speed[1] * h + self.turned,
        ];
        let speeds = [0.0, speed[0], speed[1]];
        let follows = 1.0 - libm::exp(-h / FOLLOWS_WITHIN);
        let held: [Held; 3] = std::array::from_fn(|one| {
            let with = WITH_THE_TURN[one];
            let [low, high] = asked.reaches[one];
            let told = asked.told[one].clamp(low, high);
            let aim = self.aims[one];
            let moves = (told - aim) / FOLLOWS_WITHIN;
            self.aims[one] += (told - aim) * follows;
            let pull = STIFFNESS * (aim - at[one]) + DAMPING[one] * (moves - speeds[one]);
            let eases = -with * (STIFFNESS * h + DAMPING[one]);
            // Its muscles switch on by what is asked of them, the trunk turning as it
            // does now.
            let wanted = pull + eases * self.turning;
            let goes = speeds[one] + with * self.turning;
            let gives = std::array::from_fn(|way| {
                let ahead = if way == 0 { 1.0 } else { -1.0 };
                let most = STRENGTH[one][way] * asked.left[one][way];
                let share = if most > 0.0 {
                    (ahead * wanted / most).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let on = &mut self.on[one][way];
                let within = if share > *on { SWITCH_ON } else { SWITCH_OFF };
                *on += (share - *on) * (h / within).min(1.0);
                most * speed_strength(ahead * goes / FASTEST[one]) * *on
            });
            Held {
                at: at[one],
                speed: speeds[one],
                pull,
                eases,
                gives,
            }
        });
        let pushed = |turning: f64| {
            std::array::from_fn::<_, 3, _>(|one| {
                held[one].pushed(WITH_THE_TURN[one], asked.reaches[one], turning, h)
            })
        };
        // How fast it turns by the substep's end: what turns it, less what the blades
        // push back on the ribs with, both as they are by then.
        let heavy = TRUNK_TURNS_WITH / h;
        let mut turning = self.turning;
        for _ in 0..ROUNDS {
            let mut left = heavy * (self.turning - turning);
            let mut eases = heavy;
            for (with, [push, by, _]) in WITH_THE_TURN.into_iter().zip(pushed(turning)) {
                left += with * push;
                eases -= with * by;
            }
            turning += left / eases;
        }
        let ends = pushed(turning);
        let turns: f64 = (WITH_THE_TURN.into_iter().zip(ends))
            .map(|(with, [push, ..])| with * push)
            .sum();
        self.turning += turns / heavy;
        self.turned += self.turning * h;
        Pushed {
            push: [ends[1][0], ends[2][0]],
            muscles: [ends[1][2], ends[2][2]],
            speed: [speed[0] - self.turning, speed[1] + self.turning],
        }
    }

    /// Has its muscles hold nothing, and take hold again from where all lies, with the
    /// shoulders slid `slid` metres.
    pub(super) fn let_go(&mut self, slid: [f64; 2]) {
        self.aims = self.lies(slid);
        self.on = [[0.0; 2]; 3];
    }

    /// All of it, for the MuJoCo practice to go on from (`same_start.py`): how far the trunk
    /// is turned and how fast, where the three are held, and how far each one's muscles are
    /// switched on, those that push it ahead first.
    #[cfg(test)]
    pub(super) fn as_numbers(&self) -> [f64; SHOULDER_MUSCLES] {
        let [trunk, lead, rear] = self.aims;
        let [[a, b], [c, d], [e, f]] = self.on;
        [
            self.turned,
            self.turning,
            trunk,
            lead,
            rear,
            a,
            b,
            c,
            d,
            e,
            f,
        ]
    }

    /// How far the trunk's turn has brought the lead shoulder forward, and how far each
    /// blade has gone forward on the ribs, with the shoulders slid `slid` metres.
    pub(super) fn lies(&self, slid: [f64; 2]) -> [f64; 3] {
        [self.turned, slid[0] - self.turned, slid[1] + self.turned]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 1.0 / 240.0;
    /// A cross as an AI asks for it: the rear shoulder 23.6 cm forward, 18 of them by the
    /// trunk's turn.
    const CROSS: [f64; 3] = [-0.179, 0.057, 0.057];
    const REACHES: [[f64; 2]; 3] = [[-0.226, 0.078], [-0.066, 0.057], [-0.066, 0.057]];

    /// How a fighter's shoulders go from rest, told to go to `told`, with `left` of the
    /// blades' strength and `kilograms` hanging on each: each substep how far each has
    /// slid, how fast, and how hard it is pushed, and how far the trunk has turned.
    fn goes(
        told: [f64; 3],
        left: f64,
        kilograms: f64,
        seconds: f64,
    ) -> Vec<([f64; 2], [f64; 2], Pushed, f64)> {
        let mut chain = Chain::default();
        let (mut slid, mut speed) = ([0.0; 2], [0.0; 2]);
        (0..(seconds / H) as usize)
            .map(|_| {
                let asked = Asked {
                    slid,
                    speed,
                    told,
                    reaches: REACHES,
                    left: [[1.0; 2], [left; 2], [left; 2]],
                };
                let pushed = chain.push(&asked, H);
                for side in 0..2 {
                    speed[side] += pushed.push[side] / kilograms * H;
                    slid[side] += speed[side] * H;
                }
                (slid, speed, pushed, chain.turned)
            })
            .collect()
    }

    /// A trained boxer's rear shoulder goes some 20 cm forward in about 0.1 to 0.15 s as
    /// his trunk turns into a cross, no faster than about 3 m/s, stops there and does not
    /// shake, whatever hangs on it; and with his blades' muscles tired it is slower.
    #[test]
    fn a_shoulder_goes_as_fast_as_a_boxers() {
        for kilograms in [1.7, 3.0, 5.0, 7.0] {
            let cross = goes(CROSS, 1.0, kilograms, 1.0);
            let there = cross.iter().position(|(slid, ..)| slid[1] > 0.19);
            let took = there.map_or(f64::INFINITY, |step| step as f64 * H);
            assert!(
                (0.06..0.15).contains(&took),
                "{kilograms} kg took {took:.3} s"
            );
            let fastest = cross
                .iter()
                .fold(0.0f64, |most, (_, speed, ..)| most.max(speed[1]));
            assert!(
                (2.0..3.8).contains(&fastest),
                "{kilograms} kg at {fastest:.2} m/s"
            );
            let farthest = cross
                .iter()
                .fold(0.0f64, |most, (slid, ..)| most.max(slid[1]));
            assert!(farthest < 0.25, "{kilograms} kg went {farthest:.3} m");
            let (slid, speed, _, turned) = cross[cross.len() - 1];
            assert!(
                (slid[1] - 0.236).abs() < 0.004,
                "{kilograms} kg rests at {slid:?}"
            );
            assert!(speed[1].abs() < 0.01 && (turned + 0.179).abs() < 0.004);
        }
        let took = |left: f64| {
            let cross = goes(CROSS, left, 5.0, 1.0);
            cross.iter().position(|(slid, ..)| slid[1] > 0.19)
        };
        assert!(took(0.4).expect("it gets there tired") > took(1.0).expect("it gets there"));
    }

    /// No shoulder is pushed harder than its blade's muscles can push it, however strong
    /// the trunk; and with the blades' muscles let go it is hardly pushed at all.
    #[test]
    fn a_blade_pushes_no_harder_than_its_own_muscles() {
        for (_, _, pushed, _) in goes(CROSS, 1.0, 40.0, 0.6) {
            for side in 0..2 {
                let muscles = pushed.muscles[side];
                assert!(muscles < 1.4 * BLADE_STRENGTH[0] && muscles > -1.4 * BLADE_STRENGTH[1]);
            }
        }
        let limp = goes(CROSS, 0.0, 5.0, 0.12);
        let pushed = limp.iter().fold(0.0f64, |most, (_, _, pushed, _)| {
            most.max(pushed.muscles[1])
        });
        assert!(pushed == 0.0, "let go, it was pushed with {pushed:.0} N");
    }

    /// The trunk brings one shoulder forward by taking the other back: told to turn, it
    /// moves them apart about their middle; and both blades told to go forward, it hardly
    /// turns.
    #[test]
    fn the_trunk_takes_one_shoulder_back_as_the_other_goes_forward() {
        let turned = goes([-0.1, 0.0, 0.0], 1.0, 5.0, 1.0);
        let (slid, ..) = turned[turned.len() - 1];
        assert!(
            (slid[1] - 0.1).abs() < 0.003 && (slid[0] + 0.1).abs() < 0.003,
            "{slid:?}"
        );
        for (slid, _, _, by) in goes([0.0, 0.05, 0.05], 1.0, 5.0, 1.0) {
            assert!(by.abs() < 0.003 && (slid[0] - slid[1]).abs() < 0.003);
        }
    }

    /// Pushed back hard, as by a fist that is stopped, a blade ends at its stop on the
    /// ribs and then takes the trunk with it, and nothing shakes.
    #[test]
    fn a_shoulder_pushed_back_stops_on_the_ribs() {
        let mut chain = Chain::default();
        let (mut slid, mut speed) = ([0.0; 2], [0.0; 2]);
        for step in 0..240 {
            let asked = Asked {
                slid,
                speed,
                told: [0.0; 3],
                reaches: REACHES,
                left: [[1.0; 2]; 3],
            };
            let pushed = chain.push(&asked, H);
            for side in 0..2 {
                // 900 N back on the rear shoulder for a tenth of a second.
                let blow = if side == 1 && step < 24 { -900.0 } else { 0.0 };
                speed[side] += (pushed.push[side] + blow) / 5.0 * H;
                slid[side] += speed[side] * H;
            }
            let [_, _, blade] = chain.lies(slid);
            assert!(
                blade > REACHES[2][0] - 0.03,
                "{:.1} cm past its stop",
                (REACHES[2][0] - blade) * 100.0
            );
            assert!(speed[1].abs() < 6.0);
        }
        assert!(
            slid[1].abs() < 0.01 && speed[1].abs() < 0.05,
            "{slid:?} {speed:?}"
        );
    }
}
