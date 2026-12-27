//! What the muscles pull with, and their switching on and off.

use std::sync::Arc;

use super::{Fighter, Pulls, TINY};

/// How near its strength a long muscle's pull counts as held there.
const AT_STRENGTH: f64 = 1e-10;

impl Fighter {
    /// The length and speed of what muscle pulls: its joint's, or the sum of
    /// its joints'.
    fn stretch(&self, pulls: Pulls) -> [f64; 2] {
        match pulls {
            Pulls::Joint(j) => [self.at[j], self.speed[j]],
            Pulls::LongMuscle(l) => self.model.long_muscles[l]
                .over
                .iter()
                .fold([0.0; 2], |sum, &(j, share)| {
                    [sum[0] + share * self.at[j], sum[1] + share * self.speed[j]]
                }),
        }
    }

    /// What each muscle pulls with and what that comes to at each joint, held
    /// within its strength (`mj_fwdActuation`), and how the pulls fall as the
    /// joints speed up (`mjd_actuator_vel`): not where a pull is held at its
    /// strength, which no speed changes.
    pub(super) fn work_muscles(&mut self) {
        let model = &*Arc::clone(&self.model);
        let count = model.joints.len();
        let mut inputs = vec![0.0; model.muscles.len()];
        for (m, muscle) in model.muscles.iter().enumerate() {
            let input = match muscle.switches {
                Some((_, slot)) => self.switched[slot],
                None => self.told[m].clamp(muscle.told[0], muscle.told[1]),
            };
            let [length, speed] = self.stretch(muscle.pulls);
            let by = |of: [f64; 3]| of[0] + of[1] * length + of[2] * speed;
            inputs[m] = input;
            let [gain, bias] = self.gains[m];
            self.pulls[m] = by(gain) * input + by(bias);
        }
        self.asked.copy_from_slice(&self.pulls);
        let mut long_held = vec![false; model.long_muscles.len()];
        for (l, &[down, up]) in self.long_strength.iter().enumerate() {
            let mine = |muscle: &super::Muscle| muscle.pulls == Pulls::LongMuscle(l);
            let all: f64 = model
                .muscles
                .iter()
                .zip(&self.pulls)
                .filter(|(muscle, _)| mine(muscle))
                .map(|(_, pull)| pull)
                .sum();
            let within = all.clamp(down, up);
            if within != all {
                for (muscle, pull) in model.muscles.iter().zip(&mut self.pulls) {
                    if mine(muscle) {
                        *pull *= within / all;
                    }
                }
            }
            long_held[l] =
                within <= down + AT_STRENGTH * down.abs() || within >= up - AT_STRENGTH * up.abs();
        }
        self.muscles.fill(0.0);
        for (muscle, pull) in model.muscles.iter().zip(&mut self.pulls) {
            if let Some([down, up]) = muscle.strength {
                *pull = pull.clamp(down, up);
            }
            match muscle.pulls {
                Pulls::Joint(j) => self.muscles[j] += *pull,
                Pulls::LongMuscle(l) => {
                    for &(j, share) in &model.long_muscles[l].over {
                        self.muscles[j] += share * *pull;
                    }
                }
            }
        }
        for (strength, muscles) in self.strength.iter().zip(&mut self.muscles) {
            if let Some([down, up]) = *strength {
                *muscles = muscles.clamp(down, up);
            }
        }
        self.slows.fill(0.0);
        for (m, muscle) in model.muscles.iter().enumerate() {
            let [gain, bias] = self.gains[m];
            let falls = -(bias[2] + gain[2] * inputs[m]);
            let held = |pull: f64, [down, up]: [f64; 2]| pull <= down || pull >= up;
            if falls == 0.0
                || muscle
                    .strength
                    .is_some_and(|strength| held(self.pulls[m], strength))
            {
                continue;
            }
            match muscle.pulls {
                Pulls::Joint(j) => {
                    if !self.strength[j].is_some_and(|strength| held(self.muscles[j], strength)) {
                        self.slows[j * count + j] += falls;
                    }
                }
                Pulls::LongMuscle(l) if !long_held[l] => {
                    let over = &model.long_muscles[l].over;
                    for &(j, mine) in over {
                        for &(k, theirs) in over.iter().filter(|(k, _)| *k <= j) {
                            self.slows[j * count + k] += falls * mine * theirs;
                        }
                    }
                }
                Pulls::LongMuscle(_) => {}
            }
        }
    }

    /// What the muscles that pull `pulls` would be asked for as the fighter
    /// stands and moves now.
    pub fn asks(&self, pulls: Pulls) -> f64 {
        let [length, speed] = self.stretch(pulls);
        let by = |of: [f64; 3]| of[0] + of[1] * length + of[2] * speed;
        let muscles = self.model.muscles.iter().enumerate();
        muscles
            .filter(|(_, muscle)| muscle.pulls == pulls)
            .map(|(m, muscle)| {
                let input = match muscle.switches {
                    Some((_, slot)) => self.switched[slot],
                    None => self.told[m].clamp(muscle.told[0], muscle.told[1]),
                };
                by(self.gains[m][0]) * input + by(self.gains[m][1])
            })
            .sum()
    }

    /// How far and how fast what `pulls` pulls is turned.
    pub fn turned_by(&self, pulls: Pulls) -> [f64; 2] {
        self.stretch(pulls)
    }

    /// The muscles that take time switch toward what they are told
    /// (`mj_nextActivation`).
    pub(super) fn switch(&mut self) {
        let model = &self.model;
        for (muscle, told) in model.muscles.iter().zip(&self.told) {
            if let Some((time, slot)) = muscle.switches {
                let time = time.max(TINY);
                let to = told.clamp(muscle.told[0], muscle.told[1]);
                let rate = (to - self.switched[slot]) / time;
                self.switched[slot] += rate * time * (1.0 - libm::exp(-model.step / time));
            }
        }
    }
}
