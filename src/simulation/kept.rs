//! Bodies built once and kept. A new body settles under its weight for some
//! hundred steps before anything happens to it, which takes half a second for
//! a side-view fighter on a fast PC, and three to five in a browser slowed
//! four times, the page standing still meanwhile. Building is deterministic:
//! the same settings give the same body to the last bit. So the first body
//! built from some settings is kept, and whoever needs one again starts from
//! a copy, which plays exactly as a body built afresh and takes about a
//! millisecond.
//!
//! Others do the same: a robot practising in Brax starts every try from a copy
//! of the first one's start, and games fill their pools of objects while they
//! load. A copy must leave nothing out: a Rapier world restored without one of
//! its work lists drifted apart from the original (its issue 910). A `World`
//! is copied field by field, all of it, and the tests of both its users play a
//! copy beside a body built afresh.

use std::sync::{Mutex, OnceLock};

use super::World;

/// Bodies of one kind, each with the settings it was built from, kept for as
/// long as the program runs: the scenarios' body (`scenarios::settled_body`)
/// and the side-view fighter (`fighter::kept_side_fighter`).
pub(crate) struct KeptBodies<Settings>(Mutex<Vec<(Settings, Slot)>>);

/// Where one body goes once it is built.
type Slot = &'static OnceLock<World>;

impl<Settings: PartialEq> KeptBodies<Settings> {
    pub(crate) const fn new() -> KeptBodies<Settings> {
        KeptBodies(Mutex::new(Vec::new()))
    }

    /// The body `build` builds from `settings`, which say all that decides
    /// it, its place too where that varies. It is built the first time it is
    /// asked for, once even when several threads ask at the same time.
    pub(crate) fn get(&self, settings: Settings, build: impl FnOnce() -> World) -> &'static World {
        let mut bodies = self.0.lock().expect("the bodies kept");
        let known = bodies
            .iter()
            .find(|(built_from, _)| *built_from == settings);
        let slot = match known {
            Some(&(_, slot)) => slot,
            None => {
                let slot: Slot = Box::leak(Box::default());
                bodies.push((settings, slot));
                slot
            }
        };
        // Others can ask for their bodies while this one is built.
        drop(bodies);
        // A copy has no spare room in its lists, which grew as the body was
        // built.
        slot.get_or_init(|| build().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::on_all_cores::all_in_order;
    use crate::simulation::Materials;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// However many ask for a body at once, it is built once and all get the
    /// same one; another is built only from other settings.
    #[test]
    fn a_body_is_built_once_from_the_same_settings() {
        static BODIES: KeptBodies<Materials> = KeptBodies::new();
        let built = AtomicUsize::new(0);
        let get = |materials: Materials| {
            BODIES.get(materials, || {
                built.fetch_add(1, Ordering::Relaxed);
                World::new(materials)
            })
        };
        let asked = all_in_order(8, |_| get(Materials::default()));
        assert_eq!(built.load(Ordering::Relaxed), 1);
        assert!(asked.iter().all(|&body| std::ptr::eq(body, asked[0])));
        let slippery = Materials {
            floor_grip: 0.5,
            ..Materials::default()
        };
        assert_eq!(get(slippery).materials().floor_grip, 0.5);
        assert_eq!(built.load(Ordering::Relaxed), 2);
    }
}
