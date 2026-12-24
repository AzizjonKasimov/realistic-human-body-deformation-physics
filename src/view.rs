//! How the world is shown on a screen. Every body is simulated at the
//! scenarios' size and place, whatever the window (`world_frame`), because
//! the simulation works in pixels: its point spacing, its tools, and many of
//! its limits. A body built larger for a bigger screen was a finer mesh hit
//! by smaller tools, and was hurt differently. A [`View`] only draws the
//! world larger or smaller, and turns the pointer back into world positions.

use crate::scenarios::{SCENARIO_HEIGHT, SCENARIO_WIDTH};
use crate::{body_frame, BodyFrame, Vec2};

/// Where every body is simulated: the scenarios' place, 561.6 px tall, in a
/// world [`SCENARIO_WIDTH`] pixels wide whose sides nothing passes.
pub fn world_frame() -> BodyFrame {
    body_frame(SCENARIO_WIDTH, SCENARIO_HEIGHT)
}

/// The world drawn uniformly larger or smaller and moved: a world position
/// `p` lands on the screen at `p * scale + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Screen pixels per world pixel.
    pub scale: f64,
    /// Where the world's origin lands on the screen.
    pub offset: Vec2,
}

impl View {
    /// The world drawn as it is, one world pixel to a screen pixel.
    pub const IDENTITY: View = View {
        scale: 1.0,
        offset: Vec2 { x: 0.0, y: 0.0 },
    };

    /// Draws the body simulated at `world` where `screen` places it. The same
    /// frame for both is the identity, exactly.
    pub fn fitting(world: BodyFrame, screen: BodyFrame) -> View {
        let scale = screen.height / world.height;
        View {
            scale,
            offset: Vec2 {
                x: screen.origin.x - world.origin.x * scale,
                y: screen.origin.y - world.origin.y * scale,
            },
        }
    }

    /// This view of a window `width` pixels wide, `seconds` later, following a
    /// body whose middle is at `middle` across the world: slowly while that is
    /// in the middle fifth of the window, so a punch or a sway hardly moves it,
    /// fast once it is not, and never past the world's sides. A phone held
    /// upright shows a third of the world, and a body that falls or walks would
    /// leave it. A window that shows the whole world stays where it is.
    pub fn following(self, middle: f64, width: f64, seconds: f64) -> View {
        let shown = width / self.scale;
        if shown >= SCENARIO_WIDTH {
            return self;
        }
        let half = shown * 0.5;
        let centre = (width * 0.5 - self.offset.x) / self.scale;
        let wanted = middle.clamp(half, SCENARIO_WIDTH - half);
        let hurried = (middle - centre).abs() > shown * 0.1;
        let slowness = if hurried { 0.2 } else { 1.5 };
        let centre = centre + (wanted - centre) * seconds / (seconds + slowness);
        View {
            offset: Vec2 {
                x: width * 0.5 - centre * self.scale,
                y: self.offset.y,
            },
            ..self
        }
    }

    /// Where the world position `at` is drawn.
    pub fn to_screen(self, at: Vec2) -> Vec2 {
        Vec2 {
            x: at.x * self.scale + self.offset.x,
            y: at.y * self.scale + self.offset.y,
        }
    }

    /// The world position drawn at the screen position `at`.
    pub fn to_world(self, at: Vec2) -> Vec2 {
        Vec2 {
            x: (at.x - self.offset.x) / self.scale,
            y: (at.y - self.offset.y) / self.scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(x: f64, y: f64, height: f64) -> BodyFrame {
        BodyFrame {
            origin: Vec2 { x, y },
            height,
        }
    }

    #[test]
    fn a_view_draws_the_body_where_its_screen_frame_places_it() {
        let world = world_frame();
        let screen = frame(998.4, 97.2, 720.0);
        let view = View::fitting(world, screen);
        for (u, v) in [(0.0, 0.0), (0.0, 1.0), (-0.3, 0.4), (0.25, 0.9)] {
            let drawn = view.to_screen(world.point(u, v));
            let wanted = screen.point(u, v);
            assert!(
                (drawn.x - wanted.x).abs() < 1.0e-9 && (drawn.y - wanted.y).abs() < 1.0e-9,
                "({u}, {v}) drawn at {drawn:?}, not {wanted:?}"
            );
        }
    }

    /// A phone's view follows a body that falls out of it, until that is in its
    /// middle again, and stops at the world's side; a punch's third of a second
    /// hardly moves it, and a window as wide as the world never moves.
    #[test]
    fn a_narrow_view_follows_the_body_and_a_wide_one_stays() {
        let phone = View::fitting(world_frame(), frame(195.0, 100.0, 530.0));
        let after = |view: View, frames: usize, middle: f64, width: f64| {
            (0..frames).fold(view, |view, _| view.following(middle, width, 1.0 / 60.0))
        };
        let drawn = |view: View, x: f64| view.to_screen(Vec2 { x, y: 0.0 }).x;
        let punched = after(phone, 20, 660.0, 390.0);
        let moved = (punched.offset.x - phone.offset.x).abs();
        assert!(moved < 5.0, "a punch moved it by {moved:.1} px");
        let falling = drawn(after(phone, 30, 900.0, 390.0), 900.0);
        assert!((40.0..350.0).contains(&falling), "drawn at {falling}");
        let followed = after(phone, 600, 900.0, 390.0);
        let middle = drawn(followed, 900.0);
        assert!((middle - 195.0).abs() < 5.0, "drawn at {middle}");
        assert_eq!(followed.scale, phone.scale);
        let at_the_side = after(phone, 600, 1270.0, 390.0);
        let side = drawn(at_the_side, SCENARIO_WIDTH);
        assert!((side - 390.0).abs() < 1.0, "the world's side is at {side}");
        let wide = View::fitting(world_frame(), world_frame());
        assert_eq!(after(wide, 600, 1200.0, SCENARIO_WIDTH), wide);
    }

    #[test]
    fn the_pointer_comes_back_to_where_it_was_drawn() {
        let view = View::fitting(world_frame(), frame(202.8, 75.96, 501.3));
        for at in [
            Vec2 { x: 0.0, y: 0.0 },
            Vec2 { x: 665.6, y: 300.0 },
            Vec2 {
                x: 1280.0,
                y: 720.0,
            },
            Vec2 {
                x: -40.5,
                y: 912.25,
            },
        ] {
            let back = view.to_world(view.to_screen(at));
            assert!(
                (back.x - at.x).abs() < 1.0e-9 && (back.y - at.y).abs() < 1.0e-9,
                "{at:?} came back as {back:?}"
            );
        }
    }

    /// At 1280x720 the app draws the body where it is simulated, so its
    /// pointer must reach the world unchanged, bit for bit, as the
    /// scenarios' does.
    #[test]
    fn the_scenarios_own_frame_is_drawn_as_it_is() {
        let view = View::fitting(world_frame(), world_frame());
        assert_eq!(view, View::IDENTITY);
        let at = Vec2 {
            x: 358.4 + 1.0e-7,
            y: 331.2,
        };
        assert_eq!(view.to_world(at), at);
        assert_eq!(view.to_screen(at), at);
    }
}
