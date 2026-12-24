//! Shapes as signed distances, and the closed outlines the meshes of flesh are
//! laid along: `crate::profile` puts a body together of tapered capsules
//! blended into each other, and `simulation::body` meshes it.
//!
//! Coordinates: `u` is horizontal and `v` runs down from the top of the head,
//! both in body heights.

use std::collections::HashMap;

/// A position in body coordinates (`u`, `v`).
pub(crate) type Landmark = (f64, f64);

/// A circle in body coordinates: center and radius.
pub(crate) type Circle = (Landmark, f64);

/// Field samples per body height; under a pixel at the default 560 px body.
const FIELD_RESOLUTION: f64 = 640.0;

pub(crate) struct SilhouetteField {
    cols: usize,
    rows: usize,
    cell: f64,
    /// `u` of the first column.
    left: f64,
    /// `v` of the first row.
    top: f64,
    /// Signed distance to the outline in body heights, negative inside.
    sdf: Vec<f64>,
}

impl SilhouetteField {
    /// The field of `distance`, a signed distance in body heights (negative
    /// inside), sampled over `u_range` and `v_range`.
    pub(crate) fn sampled(
        u_range: (f64, f64),
        v_range: (f64, f64),
        distance: impl Fn(Landmark) -> f64,
    ) -> Self {
        let cell = 1.0 / FIELD_RESOLUTION;
        let cols = ((u_range.1 - u_range.0) / cell).ceil() as usize + 1;
        let rows = ((v_range.1 - v_range.0) / cell).ceil() as usize + 1;
        let mut sdf = Vec::with_capacity(cols * rows);
        for row in 0..rows {
            let v = v_range.0 + row as f64 * cell;
            sdf.extend((0..cols).map(|col| distance((u_range.0 + col as f64 * cell, v))));
        }
        Self {
            cols,
            rows,
            cell,
            left: u_range.0,
            top: v_range.0,
            sdf,
        }
    }

    /// The `u` and `v` the field's samples span.
    pub(crate) fn bounds(&self) -> ((f64, f64), (f64, f64)) {
        (
            (self.left, self.left + (self.cols - 1) as f64 * self.cell),
            (self.top, self.top + (self.rows - 1) as f64 * self.cell),
        )
    }

    /// Signed distance to the outline at (u, v) in body heights; negative inside.
    pub(crate) fn distance(&self, u: f64, v: f64) -> f64 {
        let gx = (u - self.left) / self.cell;
        let gy = (v - self.top) / self.cell;
        let max_x = (self.cols - 1) as f64;
        let max_y = (self.rows - 1) as f64;
        let cx = gx.clamp(0.0, max_x);
        let cy = gy.clamp(0.0, max_y);
        // Outside the raster everything is empty space, so add the gap to the edge value.
        let beyond = ((gx - cx).powi(2) + (gy - cy).powi(2)).sqrt() * self.cell;
        self.sample(cx, cy) + beyond
    }

    fn sample(&self, gx: f64, gy: f64) -> f64 {
        let x0 = (gx.floor() as usize).min(self.cols - 2);
        let y0 = (gy.floor() as usize).min(self.rows - 2);
        let fx = gx - x0 as f64;
        let fy = gy - y0 as f64;
        let at = |x: usize, y: usize| self.sdf[y * self.cols + x];
        let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
        let bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    /// Closed outlines where the signed distance equals `level`, as (u, v)
    /// loops, each from its topmost point.
    pub(crate) fn contours(&self, level: f64) -> Vec<Vec<(f64, f64)>> {
        let cols = self.cols;
        let value = |x: usize, y: usize| self.sdf[y * cols + x] - level;
        // Crossing points are keyed by the grid edge they lie on, so the segments
        // from neighboring cells chain into loops.
        let horizontal = |x: usize, y: usize| 2 * (y * cols + x);
        let vertical = |x: usize, y: usize| 2 * (y * cols + x) + 1;
        let mut links: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut link = |a: usize, b: usize| {
            links.entry(a).or_default().push(b);
            links.entry(b).or_default().push(a);
        };

        for y in 0..self.rows - 1 {
            for x in 0..cols - 1 {
                let v00 = value(x, y);
                let v10 = value(x + 1, y);
                let v11 = value(x + 1, y + 1);
                let v01 = value(x, y + 1);
                let case = usize::from(v00 < 0.0)
                    | usize::from(v10 < 0.0) << 1
                    | usize::from(v11 < 0.0) << 2
                    | usize::from(v01 < 0.0) << 3;
                let top = horizontal(x, y);
                let bottom = horizontal(x, y + 1);
                let left = vertical(x, y);
                let right = vertical(x + 1, y);
                let center_inside = (v00 + v10 + v11 + v01) < 0.0;
                match case {
                    1 | 14 => link(left, top),
                    2 | 13 => link(top, right),
                    3 | 12 => link(left, right),
                    4 | 11 => link(right, bottom),
                    6 | 9 => link(top, bottom),
                    7 | 8 => link(left, bottom),
                    // Saddles: the cell center decides which diagonal is connected.
                    5 if center_inside => {
                        link(top, right);
                        link(left, bottom);
                    }
                    5 => {
                        link(left, top);
                        link(right, bottom);
                    }
                    10 if center_inside => {
                        link(left, top);
                        link(right, bottom);
                    }
                    10 => {
                        link(top, right);
                        link(left, bottom);
                    }
                    _ => {}
                }
            }
        }

        let position = |key: usize| -> (f64, f64) {
            let node = key / 2;
            let (x, y) = (node % cols, node / cols);
            let (x1, y1) = if key.is_multiple_of(2) {
                (x + 1, y)
            } else {
                (x, y + 1)
            };
            let a = value(x, y);
            let b = value(x1, y1);
            let t = if (a - b).abs() > 1.0e-12 {
                (a / (a - b)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let gx = x as f64 + (x1 as f64 - x as f64) * t;
            let gy = y as f64 + (y1 as f64 - y as f64) * t;
            (self.left + gx * self.cell, self.top + gy * self.cell)
        };

        let mut keys: Vec<usize> = links.keys().copied().collect();
        keys.sort_unstable();
        let mut visited = HashMap::new();
        let mut loops = Vec::new();
        for start in keys {
            if visited.contains_key(&start) {
                continue;
            }
            let mut outline = Vec::new();
            let mut previous = usize::MAX;
            let mut current = start;
            loop {
                visited.insert(current, ());
                outline.push(position(current));
                let next = links[&current]
                    .iter()
                    .copied()
                    .find(|&candidate| candidate != previous && !visited.contains_key(&candidate));
                match next {
                    Some(next) => {
                        previous = current;
                        current = next;
                    }
                    None => break,
                }
            }
            if outline.len() >= 3 {
                let top = (0..outline.len())
                    .min_by(|&a, &b| outline[a].1.total_cmp(&outline[b].1))
                    .unwrap_or(0);
                outline.rotate_left(top);
                loops.push(outline);
            }
        }
        loops
    }
}

/// Distance to the tapered capsule wrapped around two circles (Inigo Quilez's
/// uneven capsule).
pub(crate) fn capsule(p: Landmark, (a, radius_a): Circle, (b, radius_b): Circle) -> f64 {
    let (px, py) = (p.0 - a.0, p.1 - a.1);
    let (bx, by) = (b.0 - a.0, b.1 - a.1);
    let h = bx * bx + by * by;
    // Across and along the axis, in units of the squared axis length.
    let across = ((px * by - py * bx) / h).abs();
    let along = (px * bx + py * by) / h;
    let taper = radius_a - radius_b;
    let side = (h - taper * taper).sqrt();
    let k = side * along - taper * across;
    if k < 0.0 {
        (h * (across * across + along * along)).sqrt() - radius_a
    } else if k > side {
        (h * (across * across + (along - 1.0) * (along - 1.0))).sqrt() - radius_b
    } else {
        side * across + taper * along - radius_a
    }
}

/// Union of two distances that rounds the crease where they meet over about `width`.
pub(crate) fn smooth_union(a: f64, b: f64, width: f64) -> f64 {
    let h = (width - (a - b).abs()).max(0.0) / width;
    a.min(b) - h * h * width * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tapered capsule comes back as one closed outline, its topmost point
    /// first, and the distance tells its inside from its outside.
    #[test]
    fn a_shape_s_outline_is_one_closed_loop() {
        let shape = |p: Landmark| capsule(p, ((0.0, 0.2), 0.05), ((0.1, 0.6), 0.03));
        let field = SilhouetteField::sampled((-0.1, 0.2), (0.1, 0.7), shape);
        assert!(field.distance(0.05, 0.4) < 0.0, "its middle is inside");
        assert!(field.distance(0.15, 0.2) > 0.0, "beside it is outside");
        let loops = field.contours(0.0);
        assert_eq!(loops.len(), 1, "one piece without islands");
        let top = loops[0][0];
        assert!((top.1 - 0.15).abs() < 0.002, "{top:?}");
        for &(u, v) in &loops[0] {
            assert!(shape((u, v)).abs() < 0.001, "({u}, {v}) lies on it");
        }
    }
}
