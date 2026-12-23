//! Flesh cut or torn off its body: a piece no fibre and no fat joins to
//! anything a bone holds.

use super::*;

impl World {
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
