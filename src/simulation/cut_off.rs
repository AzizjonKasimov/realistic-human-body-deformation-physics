//! Flesh cut or torn off its body: a piece no fibre and no fat joins to
//! anything a bone holds.

use super::*;

/// How far off its place on the bones, in pixels, flesh lets go of it.
fn strays_at() -> f64 {
    static AT: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        [36.0, 48.0, 60.0, 72.0, 96.0]
            .into_iter()
            .find(|at| trying(&format!("e{at}")))
            .unwrap_or(f64::INFINITY)
    })
}

/// How far off its place, in pixels, torn flesh is no longer swung with its
/// bone.
fn adrift_at() -> f64 {
    static AT: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        [24.0, 36.0, 48.0, 60.0, 72.0]
            .into_iter()
            .find(|at| trying(&format!("f{at}")))
            .unwrap_or(f64::INFINITY)
    })
}

impl World {
    /// Which points of flesh with something torn at them lie so far off their
    /// place on the bones that no bone carries them, as this step begins.
    pub(super) fn measure_adrift(&mut self) {
        self.adrift.clear();
        let most = adrift_at();
        if most.is_infinite() {
            return;
        }
        let mut torn = vec![false; self.points.len()];
        for spring in &self.springs {
            let ghost = self.points[spring.a].is_ghost() || self.points[spring.b].is_ghost();
            if spring.broken || ghost {
                torn[spring.a] = true;
                torn[spring.b] = true;
            }
        }
        for tie in self.attachments.iter().filter(|tie| tie.broken) {
            torn[tie.skin_point] = true;
            torn[tie.muscle_point] = true;
        }
        for tie in self.bone_attachments.iter().filter(|tie| tie.broken) {
            if let Some(torn) = torn.get_mut(tie.point) {
                *torn = true;
            }
        }
        self.adrift = (0..self.points.len())
            .map(|index| {
                torn[index]
                    && self.posture_target(index).is_some_and(|place| {
                        !(distance(self.points[index].position, place) <= most)
                    })
            })
            .collect();
    }

    /// Whether flesh `index` is adrift ([`World::measure_adrift`]).
    pub(super) fn is_adrift(&self, index: usize) -> bool {
        self.adrift.get(index) == Some(&true)
    }

    /// Flesh pulled too far off its place on the bones lets go of it for good.
    pub(super) fn let_go_of_strayed_flesh(&mut self) {
        let most = strays_at();
        if most.is_infinite() {
            return;
        }
        for index in 0..self.points.len() {
            let point = &self.points[index];
            if point.pinned || point.is_ghost() || self.point_holds[index].bony {
                continue;
            }
            let strayed = self
                .posture_target(index)
                .is_some_and(|place| !(distance(self.points[index].position, place) <= most));
            if strayed {
                let hold = &mut self.point_holds[index];
                hold.posture = PostureBinding::default();
                hold.posture_impulse = Vec2::default();
                hold.wrap = Vec2::default();
                hold.strayed = true;
            }
        }
    }

    /// Whether flesh `index` has let go of its place on the bones.
    pub(super) fn has_strayed(&self, index: usize) -> bool {
        self.point_holds[index].strayed
    }

    /// Whether point `index` is of a piece cut or torn off its body, as this
    /// step began.
    pub(super) fn is_cut_off(&self, index: usize) -> bool {
        self.cut_off.get(index) == Some(&true)
    }

    /// Which points of flesh are cut or torn off their body: those no
    /// unbroken fibre or fat joins, straight or through other flesh, to a
    /// point a bone still holds.
    pub(super) fn flesh_cut_off(&self) -> Vec<bool> {
        let count = self.points.len();
        let mut joined: Vec<Vec<usize>> = vec![Vec::new(); count];
        let springs = self.springs.iter().filter(|spring| !spring.broken);
        let fat = self.attachments.iter().filter(|tie| !tie.broken);
        for (a, b) in springs
            .map(|spring| (spring.a, spring.b))
            .chain(fat.map(|tie| (tie.skin_point, tie.muscle_point)))
        {
            joined[a].push(b);
            joined[b].push(a);
        }
        let mut off = vec![true; count];
        let mut next: Vec<usize> = self
            .bone_attachments
            .iter()
            .filter(|tie| !tie.broken && !tie.holds_piece)
            .map(|tie| tie.point)
            .collect();
        while let Some(point) = next.pop() {
            if std::mem::replace(&mut off[point], false) {
                next.extend(joined[point].iter().filter(|&&other| off[other]));
            }
        }
        off
    }
}
