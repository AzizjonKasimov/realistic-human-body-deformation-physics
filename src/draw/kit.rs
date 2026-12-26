//! What a boxer looks like beyond his body: the colour of his skin, his hair
//! and his beard, and the colours he wears. Only drawn: nothing of it feeds the
//! simulation, and every boxer has the same body under it. A game that wants
//! its boxers told apart gives each a kit of his own ([`SkinRim::wearing`],
//! `super::SkinRim`); the two of [`Kit::BOXERS`] are who stands there
//! otherwise.

/// A colour's darker shade, toward the body's outline, and its lighter one,
/// inside it.
pub type Shades = [(u8, u8, u8); 2];

/// How a boxer looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kit {
    pub skin: Shades,
    /// The colour of his hair, his brows, and his beard.
    pub hair: (u8, u8, u8),
    /// Whether he has hair on his head, and how far it stands off, in
    /// millimetres.
    pub head: Option<f64>,
    /// How thick his beard is, from 0 to 1.
    pub beard: f32,
    /// His shorts, his hand wraps, and his boots, and the shorts' waistband
    /// and the boots' tops.
    pub cloth: Shades,
    pub band: Shades,
}

impl Kit {
    /// The left boxer: short dark hair, in blue.
    pub const LEFT: Kit = Kit {
        skin: [(184, 130, 105), (201, 146, 119)],
        hair: (40, 28, 24),
        head: Some(4.5),
        beard: 0.0,
        cloth: [(24, 62, 128), (62, 128, 222)],
        band: [(176, 172, 164), (240, 236, 228)],
    };
    /// The right one: a shaved head and a beard, in red. Told apart from the
    /// left one at a glance, small on a phone too.
    pub const RIGHT: Kit = Kit {
        hair: (62, 40, 31),
        head: None,
        beard: 0.74,
        cloth: [(124, 26, 30), (218, 58, 58)],
        ..Kit::LEFT
    };
    /// Both, by body.
    pub const BOXERS: [Kit; 2] = [Kit::LEFT, Kit::RIGHT];
}
