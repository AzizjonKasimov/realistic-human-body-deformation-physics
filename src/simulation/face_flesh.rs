//! How the flesh of a boxer's face hangs on his skull (`crate::face`).
//!
//! Flesh keeps its place on the bone whose rod lies nearest (`bind_posture`),
//! and the skull's rod runs up from the top of the neck through the back of
//! the head: the underside of the chin lies as near the neck's rod, and hung
//! on the neck it stayed behind as the head turned. The chin is the jaw's,
//! which is held clenched to the skull, and so is the flesh on it. Further back
//! the flesh under the jaw is the soft floor of the mouth, which bends with
//! the neck (`fill_shaped_bones`), and the skin from there down the throat is
//! loose (`THROAT_SLACK`).
//!
//! The tip of the nose stands out over the opening of the nose, 28 mm from
//! the nearest bone, on gristle. It gives under a fist until it lies nearly
//! flat, where the brow and the teeth stop the fist, and springs back: it
//! takes hardly any of a blow (under 3% of a 4 to 16 J impact went into the
//! nose before its bone bore it, Cormier et al. 2010, PMC3242551).

use super::*;
use crate::face;
use crate::profile::{self, Place};

/// How far forward of the base of the skull the chin begins, in millimetres.
const CHIN_FRONT: f64 = 104.0;
/// How far forward of the base of the skull the front of the neck begins, in
/// millimetres.
const THROAT_FRONT: f64 = 30.0;
/// How much longer the throat's skin is than it is drawn. It is loose, and
/// unfolds before it stretches: young men bend their heads through 130 degrees
/// front to back (Sforza et al. 2002, doi:10.1016/s0268-0033(02)00071-2), about
/// 60 of them back, and tipped back so far this figure's chin is 1.97 times as
/// far from its chest as the skin between them is long in its stance. Skin
/// fails at 1.54 times its length (Ni Annaidh et al. 2012), so at least 1.28 of
/// that is slack. Taken to be as long as it is drawn, it tore as a punch threw
/// the head back, 13 times in 100 random fights, where in 141 bare-knuckle bouts
/// every cut was on a face or a hand (Muzzi et al. 2022).
const THROAT_SLACK: f64 = 1.3;
/// How far from the skull, in millimetres, the skin of the nose still lies
/// over it.
const NOSE_ON_BONE_MM: f64 = 32.0;

impl World {
    /// Where `at`, a place as the body was built facing right, lies on the head
    /// whose skull is bone `skull`: from the skull's base with the head
    /// upright, in millimetres of a man 1.75 m tall.
    fn on_the_head(&self, skull: usize, at: Vec2) -> Place {
        let bone = &self.bones[skull];
        let (forward, up) = head_axes(bone.home_a, bone.home_b, false);
        let off = subtract(at, bone.home_a);
        let height = dot(up, up).max(EPSILON) * face::MM;
        (dot(off, forward) / height, dot(off, up) / height)
    }

    /// Gives the flesh of the chin to the skull, bone `skull`, alone. Called
    /// once the flesh is bound to the bones (`bind_posture`).
    pub(super) fn hold_the_chin(&mut self, skull: usize) {
        let bone = self.bones[skull];
        for index in 0..self.points.len() {
            let point = self.points[index];
            if (point.body, point.sheet) != (bone.body, bone.sheet) || point.is_ghost() {
                continue;
            }
            let (forward, up) = self.on_the_head(skull, point.home);
            // Down to the throat, which hangs on the neck.
            if forward < CHIN_FRONT || !(-80.0..0.0).contains(&up) {
                continue;
            }
            let (tau, sigma) = stance::bone_frame(bone.home_a, bone.home_b, point.home);
            self.point_holds[index].posture = PostureBinding {
                bones: [skull, MISSING_BONE],
                weights: [1.0, 0.0],
                tau: [tau, 0.0],
                sigma: [sigma, 0.0],
            };
        }
    }

    /// Gives the skin of the throat the slack a real one has (`THROAT_SLACK`):
    /// how far each fibre of it is stretched counts from there. The throat's is
    /// the skin in front of the neck, bone `neck`, with an end hung on it.
    /// `skull` is the skull. Called once the skin's rest is known
    /// (`give_tissue_properties`) and it is bound to the bones.
    pub(super) fn loosen_the_throat(&mut self, skull: usize, neck: usize) {
        for index in 0..self.springs.len() {
            let spring = self.springs[index];
            let ends = [spring.a, spring.b];
            let on_neck = |&end: &usize| self.point_holds[end].posture.bones[0] == neck;
            let in_front = |&end: &usize| {
                let (forward, _) = self.on_the_head(skull, self.points[end].home);
                forward > THROAT_FRONT
            };
            if spring.layer == TissueLayer::Skin
                && ends.iter().any(on_neck)
                && ends.iter().all(in_front)
            {
                self.spring_wear[index].prestretch *= THROAT_SLACK;
            }
        }
    }

    /// How far from bone `bone`'s surface, in pixels, the skin at point `point`
    /// still lies over it, if it is the skin of the nose on the skull.
    pub(super) fn nose_reach(&self, bone: usize, point: usize) -> Option<f64> {
        if self.bones[bone].part != BonePart::Skull {
            return None;
        }
        let (forward, up) = self.on_the_head(bone, self.points[point].home);
        (forward > 128.0 && (-10.0..45.0).contains(&up)).then(|| NOSE_ON_BONE_MM / self.mm_per_px())
    }

    /// The way forward and the way up of body `body`'s head as it was built,
    /// each a body height long, and the base of its skull they start from: what
    /// places on the head (`crate::face`) are laid by.
    pub(crate) fn head_as_built(&self, body: u8, sheet: u8) -> Option<[Vec2; 3]> {
        let (base, top) = self.bone_as_built(body, sheet, BonePart::Skull)?;
        let mirrored = self.bodies.get(body as usize)?.mirrored;
        let (forward, up) = head_axes(base, top, mirrored);
        Some([base, forward, up])
    }
}

/// The way forward and the way up of a head whose skull's rod runs from `base`
/// to `top` (`profile::SKULL`), each a body height long; `mirrored`, it faces
/// left.
fn head_axes(base: Vec2, top: Vec2, mirrored: bool) -> (Vec2, Vec2) {
    let rod = subtract(top, base);
    let across = if mirrored {
        Vec2 {
            x: rod.y,
            y: -rod.x,
        }
    } else {
        Vec2 {
            x: -rod.y,
            y: rod.x,
        }
    };
    // The rod leans forward on the head by as much as it was drawn.
    let (ahead, tall) = profile::SKULL;
    let square = ahead * ahead + tall * tall;
    (
        add(scale(rod, ahead / square), scale(across, tall / square)),
        add(scale(rod, tall / square), scale(across, -ahead / square)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{create_side_fighter_in, world_frame};

    fn fighter() -> World {
        create_side_fighter_in(world_frame(), Materials::default())
    }

    /// The skin has a point at each turn of the face, held to the skull alone
    /// and kept off it, so that the whole face goes where the head does and no
    /// bone comes out through it.
    #[test]
    fn the_whole_face_hangs_on_the_skull() {
        let world = fighter();
        let skull = world.bodies[0].fighter.as_ref().unwrap().skull;
        let sheet = world.bones[skull].sheet;
        let [base, forward, up] = world.head_as_built(0, sheet).unwrap();
        for turn in face::turns() {
            let at = add(base, add(scale(forward, turn.0), scale(up, turn.1)));
            let name = (turn.0 / face::MM, turn.1 / face::MM);
            let point = (0..world.points.len())
                .find(|&index| {
                    let point = &world.points[index];
                    point.layer == TissueLayer::Skin
                        && point.sheet == sheet
                        && distance(point.home, at) < 0.01
                })
                .unwrap_or_else(|| panic!("no point of the skin at {name:?}"));
            let held = world.point_holds[point].posture;
            assert_eq!(
                (held.bones[0], held.weights),
                (skull, [1.0, 0.0]),
                "{name:?}"
            );
            assert!(
                world
                    .skin_on_bone
                    .iter()
                    .any(|on| on.point == point && on.bone == skull),
                "the skin at {name:?} is not kept off the skull"
            );
        }
    }

    /// Every straight edge of the head's skin runs well in front of the bone, at
    /// its middle too, where no point of the mesh keeps it off (`SkinOnBone`).
    /// With no point on the brow, the edge there ran 3 mm in front of it, and a
    /// fist pressed the skin in until the skull showed through (random fight 41).
    #[test]
    fn no_edge_of_the_head_runs_near_the_bone() {
        let world = fighter();
        let rig = world.bodies[0].fighter.as_ref().unwrap();
        let bone = world.bone_outline(&world.bones[rig.skull]);
        let on_skull = |point: usize| world.point_holds[point].posture.bones[0] == rig.skull;
        let mm = world.mm_per_px();
        let mut edges = 0;
        for outline in &world.outlines {
            let points = outline.points();
            for (k, &a) in points.iter().enumerate() {
                let b = points[(k + 1) % points.len()];
                if world.points[a].layer != TissueLayer::Skin || !on_skull(a) || !on_skull(b) {
                    continue;
                }
                let (from, to) = (world.points[a].position, world.points[b].position);
                let near = (bone.iter())
                    .map(|&place| distance_to_segment(place, from, to) * mm)
                    .fold(f64::INFINITY, f64::min);
                let (x, y) = world.on_the_head(rig.skull, world.points[a].home);
                assert!(
                    near > 3.8,
                    "the skin at ({x:.0}, {y:.0}) runs {near:.1} mm off the bone"
                );
                edges += 1;
            }
        }
        assert!(edges > 12, "{edges} edges of the head");
    }

    /// The skin from the chin to the chest is long enough for a man to tip his
    /// head back as far as men do, 60 degrees, with none of it stretched past
    /// where skin fails, 1.54 times its length (`THROAT_SLACK`): taken as long as
    /// it is drawn, it would reach three quarters of the way.
    #[test]
    fn a_head_tips_all_the_way_back_in_its_skin() {
        const FAILS: f64 = 1.54;
        let world = fighter();
        let rig = world.bodies[0].fighter.as_ref().unwrap();
        let (skull, neck) = (world.bones[rig.skull], world.bones[rig.cervical]);
        let holder = |point: usize| world.point_holds[point].posture.bones[0];
        let outline = (world.outlines.iter())
            .map(|outline| outline.points().to_vec())
            .find(|points| {
                let first = world.points[points[0]];
                first.layer == TissueLayer::Skin && first.sheet == skull.sheet
            })
            .unwrap();
        // Down the throat: from the last point hung on the skull in front of the
        // neck to the first hung on the chest.
        let count = outline.len();
        let front =
            |point: usize| world.on_the_head(rig.skull, world.points[point].home).0 > THROAT_FRONT;
        let mut best: Option<Vec<usize>> = None;
        for start in 0..count {
            for way in [1, count - 1] {
                let walk: Vec<usize> = (0..12)
                    .map(|k| outline[(start + k * way) % count])
                    .collect();
                let Some(end) = walk
                    .iter()
                    .position(|&point| holder(point) != rig.skull && holder(point) != rig.cervical)
                else {
                    continue;
                };
                let path = &walk[..=end];
                if holder(path[0]) == rig.skull
                    && end > 1
                    && path[1..end]
                        .iter()
                        .all(|&point| holder(point) == rig.cervical)
                    && path.iter().all(|&point| front(point))
                {
                    best = Some(path.to_vec());
                }
            }
        }
        let path = best.expect("a throat between the chin and the chest");
        let home = |point: usize| world.points[point].home;
        let reach = |slack: bool| -> f64 {
            path.windows(2)
                .map(|ends| {
                    let spring = (0..world.springs.len())
                        .find(|&index| {
                            let spring = world.springs[index];
                            [(ends[0], ends[1]), (ends[1], ends[0])].contains(&(spring.a, spring.b))
                        })
                        .unwrap();
                    let longer = world.spring_wear[spring].prestretch
                        / world.materials.skin_prestretch_along;
                    distance(home(ends[0]), home(ends[1])) * if slack { longer } else { 1.0 }
                })
                .sum::<f64>()
                * FAILS
        };
        let turned = |at: Vec2, about: Vec2, degrees: f64| -> Vec2 {
            // Back, for a fighter facing right, is counterclockwise as seen.
            let (sin, cos) = (
                libm::sin(-degrees.to_radians()),
                libm::cos(degrees.to_radians()),
            );
            let off = subtract(at, about);
            add(
                about,
                Vec2 {
                    x: off.x * cos - off.y * sin,
                    y: off.x * sin + off.y * cos,
                },
            )
        };
        let chin = turned(turned(home(path[0]), skull.home_a, 30.0), neck.home_a, 30.0);
        let far = distance(chin, home(path[path.len() - 1]));
        assert!(
            reach(true) > far,
            "the skin reaches {:.0} px of {far:.0}",
            reach(true)
        );
        assert!(
            reach(false) < far,
            "without its slack it would reach {:.0} px of {far:.0}",
            reach(false)
        );
    }

    /// Both fighters' heads are laid by the same places, the right one's as the
    /// left one's mirror image: each nose points at the other fighter.
    #[test]
    fn each_nose_points_at_the_other_fighter() {
        let world = crate::create_side_fighters(Materials::default());
        let heads = [0u8, 1].map(|body| {
            let sheet = (0..fighter::SHEETS as u8)
                .find(|&sheet| world.bone_as_built(body, sheet, BonePart::Skull).is_some())
                .unwrap();
            world.head_as_built(body, sheet).unwrap()
        });
        let [left, right] = heads.map(|[_, forward, up]| (forward, up));
        assert!(left.0.x > 0.0 && right.0.x < 0.0);
        assert!((left.0.x + right.0.x).abs() < 1.0e-6 && (left.0.y - right.0.y).abs() < 1.0e-6);
        assert!((left.1.x + right.1.x).abs() < 1.0e-6 && (left.1.y - right.1.y).abs() < 1.0e-6);
        assert!(left.1.y < 0.0, "up is up");
    }

    /// How suddenly heads turn by themselves and struck, which says what tells a
    /// blow from a fighter's own moves (`knockout::FELT`): over random fights,
    /// the most a head's turning changed within a blow's time, on each step with
    /// no punch landed on it in the last half second, and over the six steps
    /// after each punch that did; the most of all; and how often a fighter went out with no blow on
    /// his head in the last half second. `RP_FIGHTS` for more than eight.
    #[test]
    #[ignore = "prints how suddenly heads turn in random fights"]
    fn print_head_turning() {
        let given = std::env::var("RP_FIGHTS").ok();
        let fights = given.and_then(|count| count.parse().ok()).unwrap_or(8usize);
        let told = on_all_cores::all_in_order(fights, |index| {
            let mut world = crate::create_side_fighters(Materials::default());
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(index as u64 + 1);
            let mut since = [10_000; 2];
            let (mut own, mut struck) = (Vec::new(), Vec::new());
            let (mut by_itself, mut was_out) = (0, [false; 2]);
            for _ in 0..1200 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                for landed in world.landed_punches() {
                    since[landed.on] = 0;
                    struck.push(0.0);
                }
                for (body, since) in since.iter_mut().enumerate() {
                    let Some(spins) = world.bodies[body].head.recent_spins() else {
                        continue;
                    };
                    let most = spins.iter().fold(f64::MIN, |most, &spin| most.max(spin));
                    let least = spins.iter().fold(f64::MAX, |least, &spin| least.min(spin));
                    if *since < 6 {
                        if let Some(last) = struck.last_mut() {
                            *last = f64::max(*last, most - least);
                        }
                    } else if *since > 30 && !world.fighter_fallen(body) {
                        own.push(most - least);
                    }
                    let out = world.knocked_out(body);
                    by_itself += u32::from(out && !was_out[body] && *since > 30);
                    was_out[body] = out;
                    *since += 1;
                }
            }
            (own, struck, by_itself)
        });
        for (name, turns) in [
            (
                "steps by itself",
                told.iter().flat_map(|one| &one.0).collect::<Vec<_>>(),
            ),
            (
                "punches landed",
                told.iter().flat_map(|one| &one.1).collect(),
            ),
        ] {
            print!("{} {name}:", turns.len());
            for change in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0] {
                let more = turns.iter().filter(|&&&turn| turn > change).count();
                print!(
                    "  >{change} {:.2}%",
                    100.0 * more as f64 / turns.len().max(1) as f64
                );
            }
            println!(
                "; the most {:.1}",
                turns.iter().fold(0.0, |most, &&turn| f64::max(most, turn))
            );
        }
        let by_itself: u32 = told.iter().map(|one| one.2).sum();
        println!("went out with no blow on the head: {by_itself} times");
    }

    /// Where the skin of the head and the throat tears in random fights, and how
    /// near it comes to that. Each torn fibre is told by its two ends on the
    /// head, in millimetres from the base of the skull with the head upright,
    /// and the bone each hangs on, with the last punch that landed on its
    /// fighter. Then the fibres of the outline that punches on the head stretch
    /// the most, from their length as the body holds them (`SpringWear::
    /// prestretch`; one tears at 1.68): how far each was at the most in the eight
    /// steps after a punch, on average, at the 90th percentile, and ever. Tears
    /// are few, so set two builds side by side by the stretches. `RP_FIGHTS`
    /// (12), `RP_FIRST` the first fight (1).
    #[test]
    #[ignore = "prints where the skin of the head tears in random fights"]
    fn print_head_tears() {
        let number = |name: &str, usual: u64| {
            let given = std::env::var(name).ok();
            given.and_then(|value| value.parse().ok()).unwrap_or(usual)
        };
        let (fights, first) = (number("RP_FIGHTS", 12) as usize, number("RP_FIRST", 1));
        // A fibre by its ends, and its most after each punch.
        type Stretches = std::collections::BTreeMap<String, Vec<f64>>;
        let told = on_all_cores::all_in_order(fights, |index| {
            let seed = first + index as u64;
            let mut world = crate::create_side_fighters(Materials::default());
            let dt = world.materials.fixed_dt;
            let mut moves = RandomMoves::new(seed);
            // The fibres of the head's sheet down to the top of the chest.
            let fibres: Vec<(usize, usize, String)> = (0..world.springs.len())
                .filter_map(|index| {
                    let spring = world.springs[index];
                    if spring.layer != TissueLayer::Skin {
                        return None;
                    }
                    let (a, b) = (world.points[spring.a], world.points[spring.b]);
                    let [base, forward, up] = world.head_as_built(a.body, a.sheet)?;
                    let height = dot(up, up) * face::MM;
                    let on_head = |point: &Point| {
                        let off = subtract(point.home, base);
                        (dot(off, forward) / height, dot(off, up) / height)
                    };
                    let (from, to) = (on_head(&a), on_head(&b));
                    if from.1.min(to.1) < -170.0 || a.surface_depth.max(b.surface_depth) > 0.5 {
                        return None;
                    }
                    let rig = world.bodies[a.body as usize].fighter.as_ref()?;
                    let mut ends = [(from, spring.a), (to, spring.b)].map(|(at, point)| {
                        let bone = world.point_holds[point].posture.bones[0];
                        let on = match bone {
                            _ if bone == rig.skull => "skull",
                            _ if bone == rig.cervical => "neck",
                            _ => "chest",
                        };
                        format!("({:.0}, {:.0}) on the {on}", at.0, at.1)
                    });
                    ends.sort();
                    Some((index, a.body as usize, ends.join(" - ")))
                })
                .collect();
            let stretch = |world: &World, index: usize| {
                let spring = world.springs[index];
                let (a, b) = (&world.points[spring.a], &world.points[spring.b]);
                let rest = spring.rest * world.spring_wear[index].prestretch;
                distance(a.position, b.position) / rest.max(EPSILON)
            };
            let mut torn = vec![false; fibres.len()];
            let mut before = vec![1.0; fibres.len()];
            let mut most = vec![1.0f64; fibres.len()];
            let mut last = [(0, String::from("none")), (0, String::from("none"))];
            let mut watched = [0usize; 2];
            let mut stretches = Stretches::new();
            let mut lines = Vec::new();
            for step in 1..=1200 {
                let mut input = InputState::default();
                for (body, made) in moves.next_step().into_iter().enumerate() {
                    input.moves[body] = made.map(|made| (body, made));
                }
                world.step(dt, &input, crate::scenarios::SCENARIO_WIDTH);
                for landed in world.landed_punches() {
                    let what = format!(
                        "{:?} {:.1} m/s on the {:?}",
                        landed.kind, landed.speed, landed.struck
                    );
                    if what.ends_with("Head") && !world.fighter_fallen(landed.on) {
                        watched[landed.on] = 8;
                    }
                    last[landed.on] = (step, what);
                }
                for (k, (index, body, name)) in fibres.iter().enumerate() {
                    if world.springs[*index].broken {
                        if !std::mem::replace(&mut torn[k], true) {
                            let down = if world.fighter_fallen(*body) {
                                " (down)"
                            } else {
                                ""
                            };
                            let (landed, punch) = &last[*body];
                            lines.push(format!(
                                "fight {seed} step {step}, fighter {body}{down}: {name}, stretched \
                                 {:.2} the step before; {} steps after {punch}",
                                before[k],
                                step - landed,
                            ));
                        }
                        continue;
                    }
                    before[k] = stretch(&world, *index);
                    if watched[*body] > 0 {
                        most[k] = most[k].max(before[k]);
                        if watched[*body] == 1 {
                            stretches.entry(name.clone()).or_default().push(most[k]);
                            most[k] = 1.0;
                        }
                    }
                }
                watched = watched.map(|left| left.saturating_sub(1));
            }
            (lines, stretches)
        });
        let mut all = Stretches::new();
        for (lines, stretches) in told {
            for line in lines {
                println!("{line}");
            }
            for (name, mut most) in stretches {
                all.entry(name).or_default().append(&mut most);
            }
        }
        let mut table: Vec<(f64, String)> = all
            .into_iter()
            .map(|(name, mut most)| {
                most.sort_by(f64::total_cmp);
                let count = most.len();
                let mean = most.iter().sum::<f64>() / count as f64;
                let high = most[(count * 9 / 10).min(count - 1)];
                let told = format!(
                    "{name}: {mean:.2} on average, {high:.2} at the 90th, {:.2} ever, \
                     over {count} punches",
                    most[count - 1]
                );
                (high, told)
            })
            .collect();
        table.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, line) in table.iter().take(12) {
            println!("{line}");
        }
    }
}
