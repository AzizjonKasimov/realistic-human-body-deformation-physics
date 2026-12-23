//! Pieces of flesh cut or torn off their body. No fibre and no fat joins such
//! a piece to anything a bone holds, so no bone carries it (`sides.rs`):
//! swung on with the arm it was cut from, a scrap of muscle took part in
//! every move the arm's joints made, from farther off each time, until it
//! left the picture at kilometres a second.

use super::*;

/// How much of a world's flesh has come apart, to tell when to look again for
/// pieces cut off: the fibres and the ties that broke, and how often a cut has
/// changed the mesh.
pub(super) type ComeApart = (u64, usize, u64);

impl World {
    /// Looks again for the pieces cut or torn off (`flesh_cut_off`) if more
    /// flesh has come apart since the last look, `broken_ties` of its ties to
    /// muscle and bone now broken.
    pub(super) fn look_for_pieces_cut_off(&mut self, broken_ties: usize) {
        let come_apart = (
            self.soft_reuse.springs_broken,
            broken_ties,
            self.topology_version,
        );
        if come_apart != self.cut_off_after || self.cut_off.len() != self.points.len() {
            self.cut_off_after = come_apart;
            if trying("h") {
                self.let_go_of_ghosts();
                self.cut_off_after.0 = self.soft_reuse.springs_broken;
            }
            self.cut_off = self.flesh_cut_off();
        }
    }

    /// Lets go of every fiber to a cut's ghost that is no living triangle's
    /// side any more: it holds a piece of a cut triangle in shape (`cuts.rs`),
    /// and with the triangle come apart there is none.
    fn let_go_of_ghosts(&mut self) {
        if !self.points.iter().any(Point::is_ghost) {
            return;
        }
        let mut sides = vec![false; self.springs.len()];
        for triangle in &self.triangles {
            if self.triangle_alive(triangle) {
                for edge in [triangle.edge_ab, triangle.edge_bc, triangle.edge_ca] {
                    if let Some(side) = sides.get_mut(edge) {
                        *side = true;
                    }
                }
            }
        }
        for index in 0..self.springs.len() {
            let Spring { a, b, broken, .. } = self.springs[index];
            let ghost = self.points[a].is_ghost() || self.points[b].is_ghost();
            if ghost && !broken && !sides[index] {
                self.break_spring(index);
            }
        }
    }

    /// Which points of flesh are cut or torn off their body: those no
    /// unbroken fibre or fat joins, straight or through other flesh, to a
    /// point a bone still holds, by a tie or, inside a skull or a fist, as
    /// part of it (`shaped_bones.rs`).
    pub(super) fn flesh_cut_off(&self) -> Vec<bool> {
        let count = self.points.len();
        let mut joined: Vec<Vec<usize>> = vec![Vec::new(); count];
        let fibres = self.springs.iter().filter(|spring| !spring.broken);
        let fat = self.attachments.iter().filter(|tie| !tie.broken);
        for (a, b) in fibres
            .map(|spring| (spring.a, spring.b))
            .chain(fat.map(|tie| (tie.skin_point, tie.muscle_point)))
        {
            joined[a].push(b);
            joined[b].push(a);
        }
        let tied = self
            .bone_attachments
            .iter()
            .filter(|tie| !tie.broken && !tie.holds_piece)
            .map(|tie| tie.point);
        let in_bone = (0..count).filter(|&index| self.point_holds[index].bony);
        let mut next: Vec<usize> = tied.chain(in_bone).collect();
        let mut off = vec![true; count];
        while let Some(point) = next.pop() {
            if std::mem::replace(&mut off[point], false) {
                next.extend(joined[point].iter().filter(|&&other| off[other]));
            }
        }
        off
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// None of a whole body is cut off, on either body; a square of muscle
    /// parted from all round it and from its bones is, and nothing else.
    #[test]
    fn a_whole_body_has_nothing_cut_off_and_a_parted_piece_is() {
        let bodies = [
            create_layered_body(1280.0, 720.0, Materials::default()),
            create_side_fighters_at(Materials::default(), 1.2),
        ];
        for mut world in bodies {
            let off = world.flesh_cut_off();
            let count = off.iter().filter(|&&off| off).count();
            assert_eq!(count, 0, "{count} points of a whole body count as cut off");
            let thigh = world
                .bones
                .iter()
                .find(|bone| bone.part == BonePart::Thigh)
                .copied()
                .unwrap();
            let middle = midpoint(thigh.home_a, thigh.home_b);
            let sheet = thigh.sheet;
            let inside: Vec<bool> = world
                .points
                .iter()
                .map(|point| {
                    point.body == thigh.body
                        && point.sheet == sheet
                        && (point.home.x - middle.x).abs() < 25.0
                        && (point.home.y - middle.y).abs() < 25.0
                })
                .collect();
            for index in 0..world.springs.len() {
                let spring = world.springs[index];
                if inside[spring.a] != inside[spring.b] {
                    world.break_spring(index);
                }
            }
            for tie in &mut world.attachments {
                tie.broken |= inside[tie.skin_point] != inside[tie.muscle_point];
            }
            for tie in &mut world.bone_attachments {
                tie.broken |= inside[tie.point];
            }
            assert!(
                inside.iter().any(|&inside| inside),
                "nothing was parted: this test shows nothing"
            );
            world.measure_loose_flesh();
            assert_eq!(world.cut_off, inside);
        }
    }
}
