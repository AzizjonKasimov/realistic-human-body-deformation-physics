//! Tool geometry, pose, and motion. The app draws each tool from the same pose
//! and dimensions used here, so what is on screen is what touches the body.
//!
//! Every tool's striking part is a segment with a radius: the knife's blade runs
//! along its heading with a thin edge, the sledgehammer's head runs along its
//! heading so a face leads, and the bat's barrel lies across its heading so the
//! side of the barrel leads. `side` points from the striking part toward the
//! hand along the handle of the hammer and bat.
//!
//! A tool is a solid object with momentum. The hand pulls it toward the pointer
//! like a spring, no harder than an arm can push, and the body pushes back. A bat
//! or hammer gives its momentum to the tissue and bone it shoves, so it slows and
//! stops in the body instead of sweeping through it. A knife moves only through
//! fibers it severs: it rests against skin it cannot cut until it moves fast
//! enough or the hand presses hard enough, and bone stops it.
//!
//! Tools meet only what is there: flesh torn away (points of the tissue sheets
//! left in no live triangle, and the fibers between them; see
//! `World::flesh_points`) stops none, so a tool moves through a wound as freely
//! as through the air and meets only its edges and the bone left in it. They
//! pass the spine too, for now: a blow or a blade breaks no back yet.

use super::belly::BELLY_PRESSED;
use super::bending::pressed_stretch;
use super::press::{Press, Sweep};
use super::soft::perpendicular;
use super::*;

/// Below this speed a tool keeps its orientation instead of turning to follow
/// its motion.
const TOOL_TURN_SPEED: f64 = 40.0;
/// Which way the handle of a bat or hammer points when it is carried with the
/// button up: down from the hand, with the barrel or head standing up.
const CARRIED_HANDLE: Vec2 = Vec2 { x: 0.0, y: 1.0 };
/// How fast a carried bat or hammer settles back to `CARRIED_HANDLE`, in
/// radians per second.
const CARRY_TURN_RATE: f64 = 3.0;
/// Share of its free turning a bat or hammer pressed into tissue keeps; the
/// flesh around it holds it in line.
const EMBEDDED_TURN_SHARE: f64 = 0.2;
/// How fast tissue steers an embedded knife to follow its stroke.
const EMBEDDED_BLADE_TURN_RATE: f64 = 18.0;
/// The front part of the blade, as a fraction of its length, that cuts what it
/// passes; the rest of the blade follows the tip through the cut.
const CUTTING_EDGE_SHARE: f64 = 0.25;
/// Share of a fiber's cutting resistance the knife spends from its momentum to
/// sever it, so a long slash slows down.
const BLADE_CUT_COST: f64 = 0.5;
/// A knife stopped by a fiber or bone keeps this share of its motion along it,
/// so it slides along skin or between fibers it cannot cut.
const BLADE_SLIDE: f64 = 0.5;
/// Most motion steps one tool step is split into, so a fast swing cannot skip
/// over a thin limb or fiber between steps.
const MAX_TOOL_SUBSTEPS: usize = 12;

/// How near the skin of a fist must come to other skin to touch it, in
/// metres (`World::fist_touch`): a pixel or so on the screen, within the
/// 0.5 cm that `print_landings_seen` takes for touching.
const FIST_TOUCH_METRES: f64 = 0.004;
/// How firmly tissue pushes back out of a blunt tool in each solver pass.
const TOOL_CONTACT_STIFFNESS: f64 = 0.5;
/// Share of the tissue's push-back that becomes the tool's rebound velocity.
const TOOL_REBOUND: f64 = 0.6;
/// Bruising load per unit of momentum a blow gives a point of tissue, so a
/// point knocked hard is bruised while one pressed slowly is not.
const BRUISE_PER_IMPULSE: f64 = 2.0;
/// How long after it last touched the body a held tool is still pressed
/// rather than swung, in seconds, so one that bounces off is not flung
/// straight back at the body.
const TOUCH_GRACE: f64 = 0.1;
/// How fast a bat, a hammer or a fist that has touched the body and lost it
/// again comes after the hand it fell behind, in metres a second, unless the
/// hand itself moves faster: a reach, not a swing. A hammer pushed slowly at a
/// boxer who gave way leapt the 13 cm it had fallen behind, and struck his
/// belly at 2.7 m/s (2026-12-24, `blows_sound_as_hard_as_they_land`).
const REACH_AFTER: f64 = 1.0;
/// How near the hand such a tool has caught up with it, in pixels.
const CAUGHT_UP: f64 = 4.0;
/// Share of the newest pointer motion that goes into the hand's velocity each
/// step; the rest smooths over uneven steps between pointer updates.
const HAND_VELOCITY_UPDATE: f64 = 0.5;
/// A press that lands further from the hand than this many steps of the
/// tool's top speed, as a finger put down somewhere new does, takes the tool
/// up there afresh instead of flinging it across the screen.
const REGRIP_JUMP_STEPS: f64 = 2.0;
/// Speed of a firm swing, in pixels per second. A bat or hammer crushes and
/// bruises flesh in proportion to the energy of its blow, so a blow at this
/// speed loads tissue by its momentum, a slower one much less (half the speed,
/// a quarter of the load), and a faster one more.
const FIRM_SWING_SPEED: f64 = 1600.0;
/// Share of a blunt tool's remaining speed spent breaking a bone it hits:
/// snapping bone and driving the limb aside take much of a blow's energy, so a
/// tool does not plow on at full speed through the limb it just broke.
const FRACTURE_SPEED_LOSS: f64 = 0.45;
/// How far around its face a bat or hammer bruises, as a multiple of the
/// face's reach: a blow crushes the flesh around where it lands, too.
const BRUISE_HALO: f64 = 2.2;
/// Share of a blow's load that reaches the flesh around the face.
const BRUISE_HALO_SHARE: f64 = 0.5;
/// Share of the arm's full push a bat or hammer presses with; see
/// `ToolHandling::press_share`.
const PRESS_SHARE: f64 = 0.5;

/// How a hand moves a tool. Carried or swung through the air, the hand grips
/// it firmly: a stiff spring pulls it to where the hand will be and the grip
/// damps any difference from the hand's own motion, so it moves with the
/// pointer, only easing into sudden starts and stops. Touching the body, the
/// arm presses it instead.
#[derive(Clone, Copy, Debug)]
struct ToolHandling {
    /// Acceleration per pixel the tool would miss the hand by, and per unit of
    /// velocity it differs from the hand's, while it moves free.
    drive: f64,
    damping: f64,
    /// Acceleration per pixel the pointer is past a tool touching the body, up
    /// to `press_share` of `hand_press_force`, and velocity damping, so a
    /// light push rests against the body and a harder one presses in.
    press_drive: f64,
    press_damping: f64,
    /// Share of the arm's full push a tool presses with. A broad bat or hammer
    /// face spreads a push the arm can only half put behind it.
    press_share: f64,
    /// Fastest the striking part moves, in pixels per second. For the 1.75 m
    /// adult the figure stands for, 1,000 px/s is about 3.1 m/s
    /// (`docs/INJURY_REFERENCE.md`).
    max_speed: f64,
    /// A press farther from the hand than two steps at this speed is a finger
    /// put down somewhere new, not a swing.
    regrip_speed: f64,
    /// Farthest lead the hand presses with: pulling the pointer farther from a
    /// tool stuck in the body does not press it any harder.
    max_reach: f64,
    /// How far the hand on the handle is from the striking part or the middle
    /// of the blade. A tool turns in the air no faster than that part could
    /// swing round the hand: its speed over this distance.
    swing_radius: f64,
}

fn tool_handling(tool: ToolMode) -> ToolHandling {
    match tool {
        // A knife is gripped a little more gently, so a light push rests its
        // edge on the skin instead of snapping it into the cut.
        ToolMode::Sharp => ToolHandling {
            drive: 400.0,
            damping: 34.0,
            press_drive: 132.0,
            press_damping: 13.0,
            press_share: 1.0,
            // The fastest slashes measured reach about 15 m/s (Bleetman et
            // al. 2003).
            max_speed: 4800.0,
            regrip_speed: 4600.0,
            max_reach: 150.0,
            swing_radius: 60.0,
        },
        // A sledgehammer is slower to get going than a bat and tops out
        // lower, but carries far more momentum once it is swinging.
        ToolMode::Heavy => ToolHandling {
            drive: 600.0,
            damping: 42.0,
            press_drive: 96.0,
            press_damping: 14.0,
            press_share: PRESS_SHARE,
            // About 10.6 m/s: no study has measured a sledgehammer swing, and
            // this is inside the energies people strike with (Sprenger et al.
            // 2016).
            max_speed: 3400.0,
            regrip_speed: 3400.0,
            max_reach: 150.0,
            swing_radius: 140.0,
        },
        ToolMode::Blunt => ToolHandling {
            drive: 800.0,
            damping: 48.0,
            press_drive: 118.0,
            press_damping: 15.0,
            press_share: PRESS_SHARE,
            // About 25 m/s: an ordinary man swings a bat at about 15.5 m/s,
            // trained hitters at over 30 (Guo et al. 2026; Escamilla et al.
            // 2009).
            max_speed: 8000.0,
            regrip_speed: 4200.0,
            max_reach: 150.0,
            swing_radius: 170.0,
        },
        // A fist moves as quickly as the arm throws it, and turns as fast as
        // the forearm behind it can swing round.
        ToolMode::Fist => ToolHandling {
            drive: 800.0,
            damping: 48.0,
            press_drive: 118.0,
            press_damping: 15.0,
            press_share: PRESS_SHARE,
            // About 10 m/s: an untrained man's hardest straight punch
            // averages 8.0 m/s and reaches 11.1 (Adamec et al. 2021).
            max_speed: 3200.0,
            regrip_speed: 3200.0,
            max_reach: 150.0,
            swing_radius: 90.0,
        },
    }
}

/// How hard a person swings each tool, as the strike power the app always
/// plays with: a knife or a bat in one hand, a sledgehammer in both.
pub fn swing_power(tool: ToolMode) -> f64 {
    match tool {
        ToolMode::Sharp => 3.0,
        ToolMode::Blunt => 2.1,
        ToolMode::Heavy | ToolMode::Fist => 2.6,
    }
}

/// The mass, in kilograms, with which each tool's striking part meets what it
/// hits (`cover.rs`). A bat turns about the hands on its handle, so its barrel
/// strikes with less than the whole bat: 1 / (1 / M + b^2 / I), about 0.6 kg
/// of a 0.8 kg bat (Guo et al. 2026's weighed 0.79 kg) struck 15 cm past its
/// centre of mass, where I is about 0.045 kg m^2. A sledgehammer's 4.5 kg
/// (10 lb) head strikes with all of its mass. A knife's blade does not break
/// bone by its blow. A punch strikes with about 2.9 kg, the fist with the
/// arm and body behind it: Olympic boxers' gloved punches (Walilko, Viano,
/// and Bir 2005) and untrained men's bare ones (Adamec et al. 2021, 2.93 +/-
/// 0.81 kg) alike.
pub(super) fn tool_mass_kg(tool: ToolMode) -> f64 {
    match tool {
        ToolMode::Sharp => 0.2,
        ToolMode::Blunt => 0.6,
        ToolMode::Heavy => 4.5,
        ToolMode::Fist => 2.9,
    }
}

/// How stiff the striking part itself is, in newtons a metre, a spring in
/// series with the flesh and bone it meets (`cover.rs`). Steel and wood
/// barely give against flesh and bone; a fist does, through the flesh over
/// its knuckles and the small bones and joints of the hand and wrist behind
/// them, and how well a fist is clenched changes how stiff it is (Morgan and
/// Carrier 2013; Horns, Jung, and Carrier 2015). No study has measured it,
/// so it is set so punches break bones as often as the injury research says
/// (`docs/INJURY_REFERENCE.md`, Punches).
pub(super) fn tool_stiffness(tool: ToolMode) -> f64 {
    match tool {
        ToolMode::Fist => FIST_STIFFNESS,
        ToolMode::Sharp | ToolMode::Blunt | ToolMode::Heavy => f64::INFINITY,
    }
}

/// See `tool_stiffness`: with it a hard punch never breaks the skull or a
/// forearm raised in the guard and rarely a rib, as the research says.
const FIST_STIFFNESS: f64 = 40_000.0;

/// Dimensions of a tool in world pixels, measured from the point the hand drives.
#[derive(Clone, Copy, Debug)]
pub struct ToolGeometry {
    /// Contact segment extent behind and ahead of the driven point, along the
    /// heading (knife, hammer) or along `-side` toward the bat's end.
    pub contact_back: f64,
    pub contact_front: f64,
    /// Half thickness of the striking part where it touches tissue.
    pub contact_radius: f64,
    /// Extra reach before contact starts, softening first touch.
    pub contact_padding: f64,
    /// Visual half width of the blade, hammer head, or bat barrel.
    pub body_half_width: f64,
    pub handle_length: f64,
    pub handle_half_width: f64,
}

pub fn tool_geometry(tool: ToolMode) -> ToolGeometry {
    match tool {
        ToolMode::Sharp => ToolGeometry {
            contact_back: 33.0,
            contact_front: 33.0,
            contact_radius: 2.0,
            contact_padding: 1.5,
            body_half_width: 6.5,
            handle_length: 44.0,
            handle_half_width: 4.5,
        },
        ToolMode::Heavy => ToolGeometry {
            contact_back: 17.0,
            contact_front: 17.0,
            contact_radius: 16.0,
            contact_padding: 6.0,
            body_half_width: 16.0,
            handle_length: 132.0,
            handle_half_width: 4.5,
        },
        ToolMode::Blunt => ToolGeometry {
            contact_back: 58.0,
            contact_front: 18.0,
            contact_radius: 12.0,
            contact_padding: 5.0,
            body_half_width: 12.0,
            handle_length: 150.0,
            handle_half_width: 5.0,
        },
        // A fist about 10 cm across, striking with the row of its knuckles,
        // a face lying across the way it moves, as the bat's barrel does:
        // struck with the round end of a capsule, the skin wrapped round it
        // and split. The face is flat but for its last 2 cm each side; rounder
        // (3 cm), it pushed the skin it struck aside off its ends and split
        // the skin over the side of the head or the ribs in a third of
        // punches. Its forearm behind it is drawn as far as it shows.
        ToolMode::Fist => ToolGeometry {
            contact_back: 9.0,
            contact_front: 9.0,
            contact_radius: 7.0,
            contact_padding: 4.0,
            body_half_width: 16.0,
            handle_length: 80.0,
            handle_half_width: 10.0,
        },
    }
}

/// Where a tool's striking part is in the world.
#[derive(Clone, Copy, Debug)]
pub struct ToolPose {
    pub tool: ToolMode,
    /// The point the hand drives.
    pub center: Vec2,
    /// Direction the tool travels and strikes with.
    pub heading: Vec2,
    /// Perpendicular to `heading`, toward the hand for the hammer and bat.
    pub side: Vec2,
    /// Centerline of the striking part: knife guard to tip, hammer back face to
    /// striking face, bat barrel from the handle side to the end.
    pub contact_start: Vec2,
    pub contact_end: Vec2,
    pub contact_radius: f64,
}

pub fn tool_pose(tool: ToolMode, center: Vec2, heading: Vec2, side: Vec2) -> ToolPose {
    let geometry = tool_geometry(tool);
    let (contact_start, contact_end) = match tool {
        ToolMode::Sharp | ToolMode::Heavy => (
            subtract(center, scale(heading, geometry.contact_back)),
            add(center, scale(heading, geometry.contact_front)),
        ),
        ToolMode::Blunt | ToolMode::Fist => (
            add(center, scale(side, geometry.contact_back)),
            subtract(center, scale(side, geometry.contact_front)),
        ),
    };
    ToolPose {
        tool,
        center,
        heading,
        side,
        contact_start,
        contact_end,
        contact_radius: geometry.contact_radius,
    }
}

/// What the striking part of the tool in play reaches where it is, for
/// diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolReach {
    /// Tissue points of flesh, and of flesh torn away, which nothing draws.
    pub flesh: usize,
    pub torn_away: usize,
    /// Bones, and the spine apart, which tools pass.
    pub bones: usize,
    pub spine: usize,
}

/// The tool in play: where it is, how it moves, and what it presses on.
#[derive(Clone, Debug)]
pub(super) struct ToolBody {
    mode: ToolMode,
    /// A tool is in play. It appears at the hand when input becomes active.
    pub(super) present: bool,
    /// The point the hand drives, in the middle of the striking part.
    pub(super) position: Vec2,
    velocity: Vec2,
    /// Direction the tool faces; it follows the motion when free.
    pub(super) heading: Vec2,
    /// Perpendicular to the heading, toward the hand on the hammer and bat.
    pub(super) side: Vec2,
    /// It touched the body since the button went down, and has not caught up
    /// with the hand since (`REACH_AFTER`).
    fell_behind: bool,
    /// The tool was in tissue last step, so it resists turning.
    embedded: bool,
    /// The knife rests against a fiber or bone it could not get through.
    held: bool,
    /// The button was down last step.
    was_down: bool,
    /// Seconds left in which the tool counts as touching the body since it
    /// last did; see `TOUCH_GRACE`.
    touch_grace: f64,
    /// Where the hand was last step, and how fast it moves.
    last_hand: Option<Vec2>,
    hand_velocity: Vec2,
    /// A bat or hammer gripped while inside the body passes through it until
    /// it is clear; it cannot appear in flesh and blast it apart.
    ghost: bool,
    /// A blunt tool's contact this step, which the solver keeps resolving so
    /// the tissue pushes back on the tool.
    contact: Option<ToolSolverContact>,
    /// How far the tissue has pushed the tool back during this step's solver.
    solver_shift: Vec2,
}

impl Default for ToolBody {
    fn default() -> Self {
        Self {
            mode: ToolMode::default(),
            present: false,
            position: Vec2::default(),
            velocity: Vec2::default(),
            heading: Vec2 { x: 1.0, y: 0.0 },
            side: Vec2 { x: 0.0, y: 1.0 },
            embedded: false,
            held: false,
            was_down: false,
            touch_grace: 0.0,
            fell_behind: false,
            last_hand: None,
            hand_velocity: Vec2::default(),
            ghost: false,
            contact: None,
            solver_shift: Vec2::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ToolSolverContact {
    /// The striking part where the step began and where it ends; the solver
    /// moves it from one to the other through the substeps (`soft.rs`).
    start: ToolContactShape,
    pub(super) shape: ToolContactShape,
    pub(super) inertia: f64,
    /// Tissue points close enough to touch the tool this step.
    candidates: Vec<usize>,
}

/// What one tool step did to a tissue point it touched.
#[derive(Clone, Copy, Debug, Default)]
struct PointHit {
    /// Hardest contact load, from the tool's momentum and how deep it pressed.
    load: f64,
    /// Momentum the tool gave the point.
    impulse: f64,
    /// How far the tool pressed into the point over the step's sub-steps, so
    /// the load does not depend on how finely the motion is divided.
    depth: f64,
}

/// One step's physical values for the tool in hand.
#[derive(Clone, Copy, Debug)]
struct ToolStrike {
    tool: ToolMode,
    profile: ToolProfile,
    power: f64,
    /// The tool's mass, which sets how hard it hits.
    mass: f64,
    /// The tool's mass in kilograms, which sets the force of its blows on
    /// bone (`cover.rs`).
    mass_kg: f64,
    /// The mass that carries momentum into the body: the tool and the arm
    /// swinging it.
    inertia: f64,
    /// What the strike leaves alone ([`Spared`]): nothing, for a tool in the
    /// hand.
    spares: Spared,
    /// For a fighter's fist, which only dents what it meets ([`Dent`]).
    dent: Option<Dent>,
}

/// How a side-view fighter's fist presses in what it lands on, within the
/// substep in which it touches the skin (`World::land_strikes`): it dents the
/// flesh under its knuckles, and the dent carries no momentum of its own and
/// moves no bone, since its blow moves what it struck, over the 8 ms a punch's
/// push lasts (`World::land_fist_blows`). Set aside by the dent as well, the
/// chest's top jumped 7 to 17 mm in one substep, left its arms behind, and a
/// shoulder slipped out of place in 6 of 400 random fights, against 1 without
/// (2026-12-24, `print_joint_slips`). Moved
/// by both, a struck head was pushed twice for the one hit, and turned 15 to
/// 22 rad/s within a blow where either alone turned it 9 to 15 (2026-12-16,
/// `print_hit_anatomy`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Dent {
    /// How far, in pixels, its knuckles go on into what they meet before
    /// they stop: only as deep as the flesh over bone gives, where a tool in
    /// the hand is carried through its whole step.
    pub sink: f64,
    /// The substep's share of the step, by which its pushes are scaled: a
    /// push is a distance over a step. Given whole in a substep, a fist's
    /// push on the face flung the face's skin 7 cm (2026-12-15,
    /// `print_landings_seen`).
    pub share: f64,
}

/// A fist a side-view fighter throws, landing (`World::land_fist`).
#[derive(Clone, Copy, Debug)]
pub(super) struct ThrownFist {
    /// What it leaves alone: the body whose own fist it is, and whatever of
    /// the others stands out of its way.
    pub spares: Spared,
    /// How much of the bare fist's weight is behind it: all of it behind a
    /// punch thrown with the body, less behind a jab.
    pub weight: f64,
    /// Where the centre of its knuckles' face goes from and to, the face
    /// across `heading`.
    pub from: Vec2,
    pub to: Vec2,
    pub heading: Vec2,
    pub dent: Dent,
}

/// What a fist a fighter throws leaves alone as it lands (`land_fist`): the
/// puncher's own body, and the parts of the other fighter that stand out of
/// its way, as its arms do, held beside it (`World::stands`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Spared {
    /// The body throwing the fist.
    puncher: Option<u8>,
    /// For each of the world's first bodies, a bit for each of its sheets of
    /// flesh the fist passes (`Point::sheet`).
    sheets: [u32; 4],
}

impl Spared {
    /// The puncher's own body, and nothing else.
    pub(super) fn body(puncher: u8) -> Self {
        Self {
            puncher: Some(puncher),
            sheets: [0; 4],
        }
    }

    /// And sheet `sheet` of body `body` as well.
    pub(super) fn and_sheet(mut self, body: u8, sheet: u8) -> Self {
        if let Some(mask) = self.sheets.get_mut(body as usize) {
            if sheet < 32 {
                *mask |= 1 << sheet;
            }
        }
        self
    }

    /// Whether the strike leaves sheet `sheet` of body `body` alone.
    pub(super) fn holds(&self, body: u8, sheet: u8) -> bool {
        self.puncher == Some(body)
            || self
                .sheets
                .get(body as usize)
                .is_some_and(|mask| sheet < 32 && mask & (1 << sheet) != 0)
    }
}

/// What a fist a fighter threw did as it landed (`land_fist`).
#[derive(Clone, Debug, Default)]
pub(super) struct FistLanding {
    /// The hardest it struck a bone, in the units of a bone's strength, and
    /// the way it pressed it.
    pub blow: f64,
    pub blow_normal: Vec2,
    #[cfg(test)]
    pub pressed: Pressed,
}

/// What a landing fist pressed, for the read-outs (`print_landings_seen`):
/// the points it hit, each bone it met with how far that bone's rod lay from
/// the fist's own outline, in pixels, and where its knuckles stopped.
#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Pressed {
    pub(super) points: Vec<usize>,
    pub(super) bones: Vec<(usize, f64)>,
    pub(super) stopped: Vec2,
}

fn contact_shape(pose: &ToolPose) -> ToolContactShape {
    let geometry = tool_geometry(pose.tool);
    ToolContactShape {
        axis_start: pose.contact_start,
        axis_end: pose.contact_end,
        direction: pose.heading,
        blade_normal: pose.side,
        radius: pose.contact_radius,
        influence: pose.contact_radius + geometry.contact_padding,
        cutting_edge: pose.tool == ToolMode::Sharp,
    }
}

/// The front part of a blade, which cuts: from the end of the cutting edge to
/// the tip.
fn cutting_edge(shape: &ToolContactShape) -> (Vec2, Vec2) {
    (
        lerp(shape.axis_end, shape.axis_start, CUTTING_EDGE_SHARE),
        shape.axis_end,
    )
}

fn rotate_toward(from: Vec2, to: Vec2, max_angle: f64) -> Vec2 {
    let angle = wrap_angle(libm::atan2(to.y, to.x) - libm::atan2(from.y, from.x));
    if angle.abs() <= max_angle {
        return to;
    }
    let step = max_angle * angle.signum();
    let (sin, cos) = (libm::sin(step), libm::cos(step));
    Vec2 {
        x: from.x * cos - from.y * sin,
        y: from.x * sin + from.y * cos,
    }
}

/// Where two segments cross, as (position along the first, position along the
/// second).
fn segment_crossing(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<(f64, f64)> {
    let r = subtract(a1, a0);
    let s = subtract(b1, b0);
    let denominator = cross(r, s);
    if denominator.abs() < EPSILON {
        return None;
    }
    let offset = subtract(b0, a0);
    let t = cross(offset, s) / denominator;
    let u = cross(offset, r) / denominator;
    ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some((t, u))
}

/// The side of the tool's axis a point came from, as a unit vector across
/// the axis, if the axis ran past it while the point moved from `then`
/// (against the tool at `before`) to `now` (against the tool at `shape`):
/// beside the axis both times, but on its other side now. Past either end
/// of the axis the point only rounds it.
fn side_crossed(
    then: Vec2,
    before: &ToolContactShape,
    now: Vec2,
    shape: &ToolContactShape,
) -> Option<Vec2> {
    let t_then = segment_t(then, before.axis_start, before.axis_end);
    let t_now = segment_t(now, shape.axis_start, shape.axis_end);
    if t_then <= 0.0 || t_then >= 1.0 || t_now <= 0.0 || t_now >= 1.0 {
        return None;
    }
    let along = subtract(shape.axis_end, shape.axis_start);
    let across = Vec2 {
        x: -along.y,
        y: along.x,
    };
    let offset_then = subtract(then, lerp(before.axis_start, before.axis_end, t_then));
    let offset_now = subtract(now, lerp(shape.axis_start, shape.axis_end, t_now));
    let (side_then, side_now) = (dot(offset_then, across), dot(offset_now, across));
    if side_then * side_now >= 0.0 {
        return None;
    }
    let side = normalized(across, shape.blade_normal);
    Some(if side_then > 0.0 {
        side
    } else {
        scale(side, -1.0)
    })
}

/// The part of `velocity` along `along`, scaled by `keep`.
fn slide_along(velocity: Vec2, along: Vec2, keep: f64) -> Vec2 {
    let along = normalized(along, Vec2 { x: 1.0, y: 0.0 });
    scale(along, dot(velocity, along) * keep)
}

impl World {
    /// Moves the tool and where the hand was `dx` pixels across, with the
    /// rest of the world (`World::move_across`).
    pub(super) fn move_tool_across(&mut self, dx: f64) {
        self.tool.position.x += dx;
        if let Some(hand) = &mut self.tool.last_hand {
            hand.x += dx;
        }
    }

    /// The point the hand drives, in the middle of the tool's striking part.
    pub fn tool_position(&self) -> Vec2 {
        self.tool.position
    }

    /// The knife is resting against tissue or bone it could not cut through.
    pub fn tool_held(&self) -> bool {
        self.tool.held
    }

    /// The tool's pose for drawing, once a tool is in play.
    pub fn current_tool_pose(&self) -> Option<ToolPose> {
        self.tool.present.then(|| {
            tool_pose(
                self.tool.mode,
                self.tool.position,
                self.tool.heading,
                self.tool.side,
            )
        })
    }

    /// What the tool's striking part reaches where it is now.
    pub fn tool_reach(&self) -> ToolReach {
        let Some(pose) = self.current_tool_pose() else {
            return ToolReach::default();
        };
        let shape = contact_shape(&pose);
        let flesh = self.flesh_points();
        let mut reach = ToolReach::default();
        for (index, point) in self.points.iter().enumerate() {
            if point.pinned
                || sample_point_contact(point.position, &shape).distance > shape.influence
            {
                continue;
            }
            if flesh[index] {
                reach.flesh += 1;
            } else {
                reach.torn_away += 1;
            }
        }
        for bone in &self.bones {
            let gap = closest_segment_points(shape.axis_start, shape.axis_end, bone.a, bone.b);
            if gap.distance > shape.influence + bone.radius {
                continue;
            }
            if bone.kind == BoneKind::Spine {
                reach.spine += 1;
            } else {
                reach.bones += 1;
            }
        }
        reach
    }

    /// Turns the tool for this step's motion; `down` is whether the button is
    /// held.
    fn turn_tool(&mut self, down: bool, dt: f64) {
        if matches!(self.tool.mode, ToolMode::Sharp | ToolMode::Fist) {
            self.turn_blade(dt);
        } else {
            self.turn_held_tool(down, dt);
        }
    }

    /// A knife turns in the air to lead with its tip, as fast as the hand can
    /// swing the blade round, so it does not snap round when the hand turns
    /// back. Tissue steers an embedded knife to follow its stroke, like a
    /// scalpel, except that a knife pulled backward keeps its line and
    /// withdraws rather than flipping around inside the wound. A fist turns
    /// the same way to lead with its knuckles, the forearm swinging round
    /// behind it.
    fn turn_blade(&mut self, dt: f64) {
        let velocity = self.tool.velocity;
        let speed = hypot(velocity.x, velocity.y);
        if speed > TOOL_TURN_SPEED {
            let target = scale(velocity, 1.0 / speed);
            // A fist pulled back stays facing where it struck, the forearm
            // drawing it back, rather than turning round to lead with it.
            let pulled_back =
                self.tool.mode == ToolMode::Fist && dot(target, self.tool.heading) <= -0.2;
            if !self.tool.embedded && !pulled_back {
                let radius = tool_handling(self.tool.mode).swing_radius.max(1.0);
                self.tool.heading = rotate_toward(self.tool.heading, target, speed / radius * dt);
            } else if dot(target, self.tool.heading) > -0.2 {
                self.tool.heading =
                    rotate_toward(self.tool.heading, target, EMBEDDED_BLADE_TURN_RATE * dt);
            }
        }
        self.tool.side = side_toward(self.tool.heading, self.tool.side, self.outward());
    }

    /// A bat or hammer is held by its handle. Swung, it turns until its
    /// striking part leads with the handle across the path, on the side the
    /// handle already is, but no faster than the striking part could swing
    /// round the hands on the handle, and only a little while flesh holds it.
    /// Carried with the button up, it settles back upright instead of turning
    /// with every move of the hand.
    fn turn_held_tool(&mut self, down: bool, dt: f64) {
        let velocity = self.tool.velocity;
        let speed = hypot(velocity.x, velocity.y);
        let side = self.tool.side;
        if !down {
            self.tool.side = rotate_toward(side, CARRIED_HANDLE, CARRY_TURN_RATE * dt);
        } else if speed > TOOL_TURN_SPEED {
            let across = side_toward(scale(velocity, 1.0 / speed), side, self.outward());
            let share = if self.tool.embedded {
                EMBEDDED_TURN_SHARE
            } else {
                1.0
            };
            let radius = tool_handling(self.tool.mode).swing_radius.max(1.0);
            self.tool.side = rotate_toward(side, across, speed / radius * share * dt);
        }
        self.tool.side = normalized(self.tool.side, CARRIED_HANDLE);
        // The striking face is across the handle, facing the way the tool
        // moves, or the way it faced when it is nearly still.
        let toward = if speed > TOOL_TURN_SPEED {
            velocity
        } else {
            self.tool.heading
        };
        self.tool.heading = side_toward(self.tool.side, toward, self.outward());
    }

    /// A tool taken up at `at`, handle down, faces across the world toward
    /// the middle of the nearest body, as a hand holds a tool toward what it
    /// means to strike: taken up on either side of a body, it is held alike,
    /// mirrored. Facing one way everywhere, a knife taken up on the body's
    /// right pointed away from it and turned round through the arm in the
    /// first slash.
    fn face_the_body(&mut self, at: Vec2) {
        let facing = match self.nearest_midline(at.x) {
            Some(middle) if at.x > middle => Vec2 { x: -1.0, y: 0.0 },
            _ => Vec2 { x: 1.0, y: 0.0 },
        };
        let outward = -facing.x;
        self.tool.side = CARRIED_HANDLE;
        self.tool.heading = facing;
        if matches!(self.tool.mode, ToolMode::Sharp | ToolMode::Fist) {
            self.tool.side = side_toward(facing, CARRIED_HANDLE, outward);
        } else {
            self.tool.heading = side_toward(CARRIED_HANDLE, facing, outward);
        }
    }

    /// The midline of the body nearest `x` across the world: where its spine
    /// stands.
    fn nearest_midline(&self, x: f64) -> Option<f64> {
        self.bones
            .iter()
            .filter(|bone| bone.kind == BoneKind::Spine && !bone.fractured && !bone.splinter)
            .map(|spine| (spine.a.x + spine.b.x) * 0.5)
            .min_by(|p, q| (p - x).abs().total_cmp(&(q - x).abs()))
    }

    /// Which way across the world is away from the nearest body's midline
    /// where the tool is: 1 to the right, -1 to the left, 0 on it.
    fn outward(&self) -> f64 {
        let x = self.tool.position.x;
        match self.nearest_midline(x) {
            Some(middle) if x > middle => 1.0,
            Some(middle) if x < middle => -1.0,
            _ => 0.0,
        }
    }

    /// A tool that appears mid-swing already faces along its motion, as one
    /// being swung would.
    fn align_with_motion(&mut self) {
        let velocity = self.tool.velocity;
        let speed = hypot(velocity.x, velocity.y);
        if speed > TOOL_TURN_SPEED {
            self.tool.heading = scale(velocity, 1.0 / speed);
            self.tool.side = side_toward(self.tool.heading, self.tool.side, self.outward());
        }
    }

    /// Moves the tool one step: the hand pulls it toward the pointer and the
    /// body resists. `input.x`/`y` is where the hand is. While the button is up
    /// the tool only follows the pointer and passes over the body.
    pub(super) fn move_tool(&mut self, input: &InputState, dt: f64) {
        self.tool.contact = None;
        self.tool.solver_shift = Vec2::default();
        let pressed_before = self.press.take();
        self.blunt_knock.clear();
        self.blunt_knock.resize(self.points.len(), 0.0);
        if !input.active {
            self.tool.present = false;
            self.tool.embedded = false;
            self.tool.held = false;
            self.tool.was_down = false;
            self.tool.touch_grace = 0.0;
            self.tool.last_hand = None;
            self.tool.ghost = false;
            return;
        }
        let target = Vec2 {
            x: input.x,
            y: input.y,
        };
        if input.tool != self.tool.mode {
            // A tool taken in hand starts with its handle down, facing the
            // body, rather than turned as the last tool was held.
            self.tool.mode = input.tool;
            self.face_the_body(target);
            self.tool.embedded = false;
            self.tool.held = false;
            self.tool.touch_grace = 0.0;
        }
        let handling = tool_handling(input.tool);
        let profile = tool_profile(input.tool);
        let mass = self.materials.striker_mass * input.power * profile.mass_scale;
        let strike = ToolStrike {
            tool: input.tool,
            profile,
            power: input.power,
            mass,
            mass_kg: tool_mass_kg(input.tool) * input.power / swing_power(input.tool),
            inertia: mass * self.materials.tool_inertia_scale.max(EPSILON),
            spares: Spared::default(),
            dent: None,
        };
        // A hand carries and swings any tool closely, but presses one into the
        // body no harder than an arm can push, whatever the tool weighs.
        self.tool.touch_grace = if self.tool.embedded || self.tool.held {
            TOUCH_GRACE
        } else {
            (self.tool.touch_grace - dt).max(0.0)
        };
        // A press that lands far from where the hand was, as a finger put
        // down somewhere new does, takes the tool up there afresh instead of
        // flinging it across the screen.
        let pressed = input.down && !self.tool.was_down;
        let regrip = pressed
            && self.tool.present
            && self.tool.last_hand.is_some_and(|last| {
                distance(target, last) > handling.regrip_speed * dt * REGRIP_JUMP_STEPS
            });
        if regrip {
            self.tool.present = false;
            self.tool.last_hand = None;
            self.tool.embedded = false;
            self.tool.held = false;
            self.tool.touch_grace = 0.0;
        }
        let pressing = input.down && self.tool.touch_grace > 0.0;
        // Pressing the button grips the tool in hand, and so does taking a tool
        // up at rest with the button down, as a finger put down on a fresh body
        // does; a bat or hammer gripped inside the body passes through until it
        // is clear. A tool that appears already swinging, as a scripted
        // strike's does, is mid-swing instead.
        let appears_at_rest = !self.tool.present && input.vx == 0.0 && input.vy == 0.0;
        let gripped = pressed && (self.tool.present || regrip || appears_at_rest);
        self.tool.was_down = input.down;
        // How hard the arm pushes the tool toward the pointer, which is what
        // drives a knife through fibers.
        let mut push = Vec2::default();
        let moved = match self.tool.last_hand {
            Some(last) => scale(subtract(target, last), 1.0 / dt.max(EPSILON)),
            None => Vec2 {
                x: input.vx,
                y: input.vy,
            },
        };
        self.tool.hand_velocity = if self.tool.last_hand.is_some() && self.tool.present {
            lerp(self.tool.hand_velocity, moved, HAND_VELOCITY_UPDATE)
        } else {
            moved
        };
        self.tool.last_hand = Some(target);
        if !self.tool.present {
            // A tool appears at the hand already moving with it, so a scripted
            // strike can begin mid-swing.
            self.tool.present = true;
            self.tool.velocity = Vec2 {
                x: input.vx,
                y: input.vy,
            };
            self.tool.position = subtract(target, scale(self.tool.velocity, dt));
            self.tool.embedded = false;
            self.tool.held = false;
            if hypot(input.vx, input.vy) <= TOOL_TURN_SPEED {
                self.face_the_body(target);
            }
            self.align_with_motion();
        } else {
            let reach = if input.down {
                handling.max_reach
            } else {
                f64::MAX
            };
            let lead = clamp_magnitude(subtract(target, self.tool.position), reach);
            push = clamp_magnitude(
                scale(lead, handling.press_drive),
                self.materials.hand_press_force * handling.press_share / strike.inertia,
            );
            let accel = if pressing {
                subtract(push, scale(self.tool.velocity, handling.press_damping))
            } else {
                // Where the tool would miss the hand after this step if it kept
                // its velocity, and how its velocity differs from the hand's.
                let miss = subtract(lead, scale(self.tool.velocity, dt));
                let slip = subtract(self.tool.hand_velocity, self.tool.velocity);
                add(scale(miss, handling.drive), scale(slip, handling.damping))
            };
            self.tool.velocity = add(self.tool.velocity, scale(accel, dt));
            self.tool.velocity = clamp_magnitude(self.tool.velocity, handling.max_speed);
            // It comes after the hand no faster than a reach once it has
            // touched the body, until it is back with it.
            let behind = hypot(lead.x, lead.y) > CAUGHT_UP;
            self.tool.fell_behind = input.down
                && input.tool != ToolMode::Sharp
                && (pressing || self.tool.fell_behind && behind);
            if self.tool.fell_behind && !pressing {
                let hand = hypot(self.tool.hand_velocity.x, self.tool.hand_velocity.y);
                let reach = REACH_AFTER * 1000.0 / self.mm_per_px();
                self.tool.velocity = clamp_magnitude(self.tool.velocity, reach.max(hand));
            }
        }

        let speed = hypot(self.tool.velocity.x, self.tool.velocity.y);
        self.debug.striker_position = self.tool.position;
        self.debug.striker_velocity = self.tool.velocity;
        self.debug.striker_speed = speed;
        self.debug.striker_mass = mass;
        self.debug.impact = speed * mass;
        for bone in &mut self.bones {
            bone.load *= 0.88;
            bone.break_load *= 0.88;
        }

        let start = tool_pose(
            input.tool,
            self.tool.position,
            self.tool.heading,
            self.tool.side,
        );
        self.turn_tool(input.down, dt);
        if input.tool == ToolMode::Sharp || !input.down {
            self.tool.ghost = false;
        } else if gripped || self.tool.ghost {
            self.tool.ghost = self.blunt_overlaps_tissue(&start);
        }
        if !input.down || self.tool.ghost {
            self.tool.position = add(self.tool.position, scale(self.tool.velocity, dt));
            self.tool.embedded = false;
            self.tool.held = false;
            return;
        }
        if input.tool == ToolMode::Sharp {
            self.move_blade(input, strike, &start, push, dt);
        } else {
            self.move_blunt(input, strike, &start, pressed_before, dt);
        }
    }

    fn blunt_overlaps_tissue(&self, pose: &ToolPose) -> bool {
        let shape = contact_shape(pose);
        self.points.iter().enumerate().any(|(index, point)| {
            !point.pinned
                && is_flesh(&self.flesh, index)
                && sample_point_contact(point.position, &shape).distance < shape.radius
        })
    }

    /// The knife advances only through fibers it severs. Each fiber its tip or
    /// cutting edge reaches is cut if the knife's momentum or the hand's push
    /// overcomes it; otherwise the knife stops against it, as it does at bone.
    fn move_blade(
        &mut self,
        input: &InputState,
        strike: ToolStrike,
        start_pose: &ToolPose,
        hand_push: Vec2,
        dt: f64,
    ) {
        let start = contact_shape(start_pose);
        let start_center = self.tool.position;
        let end_center = add(start_center, scale(self.tool.velocity, dt));
        let end = contact_shape(&tool_pose(
            strike.tool,
            end_center,
            self.tool.heading,
            self.tool.side,
        ));
        let travel =
            distance(start.axis_end, end.axis_end).max(distance(start.axis_start, end.axis_start));
        let spacing = (self.materials.point_spacing * 0.45).max(1.0);
        let steps = ((travel / spacing).ceil() as usize).clamp(1, MAX_TOOL_SUBSTEPS);
        let candidates = self.springs_near_blade(&start, &end);
        // Fibers already lying across the edge were there when the knife came
        // down into the body; only fibers it reaches now resist it.
        let resting: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&index| self.spring_crosses_edge(index, &start))
            .collect();

        let mut speed = hypot(self.tool.velocity.x, self.tool.velocity.y);
        let mut reached = start;
        let mut reached_center = start_center;
        let mut stop_along = None;
        let mut passed = Vec::with_capacity(steps);
        for step in 1..=steps {
            let t = step as f64 / steps as f64;
            let shape = ToolContactShape {
                axis_start: lerp(start.axis_start, end.axis_start, t),
                axis_end: lerp(start.axis_end, end.axis_end, t),
                ..end
            };
            let direction = normalized(subtract(shape.axis_end, reached.axis_end), end.direction);
            let push = strike.mass * dot(hand_push, direction).max(0.0) * dt;
            // Fibers first: the skin over a bone has to be cut before the knife
            // can reach it.
            let mut stopped = None;
            // How far along this part of the stroke the tip got before a fiber
            // held it, so the knife rests right against that fiber.
            let mut stop_fraction = 0.0;
            for (spring_index, along, by_tip, cut_at) in
                self.springs_reached(&candidates, &resting, &reached, &shape)
            {
                let spring = self.springs[spring_index];
                let wear = self.spring_wear[spring_index];
                if spring.broken || wear.cut {
                    continue;
                }
                let force = (strike.mass * speed).max(push);
                let pressure =
                    force * strike.profile.cut_pressure_scale * self.blade_layer_scale(spring);
                let threshold = wear.tear_impulse * self.materials.sharp_tool_tear_pressure;
                self.spring_wear[spring_index].stress = self.spring_wear[spring_index]
                    .stress
                    .max(pressure / threshold.max(1.0));
                if pressure <= threshold {
                    let a = self.points[spring.a].position;
                    let b = self.points[spring.b].position;
                    stopped = Some(subtract(b, a));
                    if by_tip {
                        let tip_travel = distance(reached.axis_end, shape.axis_end).max(EPSILON);
                        stop_fraction = (along - 0.5 / tip_travel).max(0.0);
                    }
                    break;
                }
                self.sever_with_blade(spring_index, cut_at, pressure, shape.blade_normal, strike);
                speed = (speed - threshold * BLADE_CUT_COST / strike.inertia).max(0.0);
            }
            if stopped.is_none() {
                let force = (strike.mass * speed).max(push);
                stopped = self.blade_meets_bone(&reached, &shape, strike, force);
            }
            let center = lerp(start_center, end_center, t);
            if stopped.is_some() {
                stop_along = stopped;
                reached_center = lerp(reached_center, center, stop_fraction);
                break;
            }
            reached = shape;
            reached_center = center;
            passed.push((shape, (strike.mass * speed).max(push)));
        }

        let direction = normalized(self.tool.velocity, self.tool.heading);
        self.tool.velocity = match stop_along {
            Some(along) => slide_along(self.tool.velocity, along, BLADE_SLIDE),
            None => scale(direction, speed),
        };
        self.tool.position = reached_center;
        self.tool.held = stop_along.is_some();
        for (shape, impact) in &passed {
            self.lacerate_major_vessels_from_striker(input, shape, *impact);
            self.penetrate_organs_from_striker(input, shape, *impact);
        }
        let alongside = self.part_tissue_around_blade(strike, &reached, strike.mass * speed, dt);
        self.tool.embedded = alongside > 0;
        self.open_blade_cuts();
    }

    /// Unbroken springs whose bounds come near the cutting edge's path this step.
    fn springs_near_blade(&self, start: &ToolContactShape, end: &ToolContactShape) -> Vec<usize> {
        let (start_edge, start_tip) = cutting_edge(start);
        let (end_edge, end_tip) = cutting_edge(end);
        let margin = self.materials.point_spacing;
        let min = Vec2 {
            x: start_edge.x.min(start_tip.x).min(end_edge.x).min(end_tip.x) - margin,
            y: start_edge.y.min(start_tip.y).min(end_edge.y).min(end_tip.y) - margin,
        };
        let max = Vec2 {
            x: start_edge.x.max(start_tip.x).max(end_edge.x).max(end_tip.x) + margin,
            y: start_edge.y.max(start_tip.y).max(end_edge.y).max(end_tip.y) + margin,
        };
        self.springs
            .iter()
            .enumerate()
            .filter(|(index, spring)| {
                if spring.broken || self.spring_wear[*index].cut || !self.spring_in_flesh(**spring)
                {
                    return false;
                }
                let a = self.points[spring.a].position;
                let b = self.points[spring.b].position;
                a.x.max(b.x) >= min.x
                    && a.x.min(b.x) <= max.x
                    && a.y.max(b.y) >= min.y
                    && a.y.min(b.y) <= max.y
            })
            .map(|(index, _)| index)
            .collect()
    }

    fn spring_crosses_edge(&self, spring_index: usize, shape: &ToolContactShape) -> bool {
        self.edge_crossing(spring_index, shape).is_some()
    }

    /// For each point on a cut, the side of the cut along `normal` its
    /// triangles lie on: 1 or -1 for a lip, 0 for a point whose triangles
    /// still lie on both sides, and for points not on a cut.
    fn lip_sides(&self, normal: Vec2) -> Vec<f64> {
        let mut lean = vec![0.0; self.points.len()];
        for triangle in &self.triangles {
            if !self.triangle_alive(triangle) {
                continue;
            }
            let corners = [triangle.a, triangle.b, triangle.c];
            if corners.iter().all(|&corner| !self.points[corner].on_cut) {
                continue;
            }
            let centroid = scale(
                add(
                    add(
                        self.points[triangle.a].position,
                        self.points[triangle.b].position,
                    ),
                    self.points[triangle.c].position,
                ),
                1.0 / 3.0,
            );
            for corner in corners {
                if self.points[corner].on_cut {
                    lean[corner] += dot(subtract(centroid, self.points[corner].position), normal);
                }
            }
        }
        let balanced = self.materials.point_spacing * 0.25;
        lean.into_iter()
            .map(|lean| {
                if lean > balanced {
                    1.0
                } else if lean < -balanced {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// The blade meets `spring` at an end already on a cut, `cut_at` of the
    /// way along it: it passes through the cut there, not through the fiber.
    fn crosses_at_cut(&self, spring: Spring, cut_at: f64) -> bool {
        const END: f64 = 0.05;
        (cut_at < END && self.points[spring.a].on_cut)
            || (cut_at > 1.0 - END && self.points[spring.b].on_cut)
    }

    /// Where along spring `spring_index`, from its `a` end, the cutting edge
    /// lies across it, if it does.
    fn edge_crossing(&self, spring_index: usize, shape: &ToolContactShape) -> Option<f64> {
        let spring = self.springs[spring_index];
        let (edge, tip) = cutting_edge(shape);
        segment_crossing(
            self.points[spring.a].position,
            self.points[spring.b].position,
            edge,
            tip,
        )
        .map(|(along_spring, _)| along_spring)
    }

    /// Fibers the tip passes through between two blade positions, or that newly
    /// lie across the cutting edge, nearest along the tip's path first, with
    /// where along that path the tip met each one, whether the tip did, and
    /// where along the fiber the blade crossed it. The rest of the blade
    /// follows the tip through the cut, so it neither cuts nor catches;
    /// letting it cut would scythe through tissue whenever the knife turns.
    fn springs_reached(
        &self,
        candidates: &[usize],
        resting: &[usize],
        from: &ToolContactShape,
        to: &ToolContactShape,
    ) -> Vec<(usize, f64, bool, f64)> {
        let mut reached: Vec<(usize, f64, bool, f64)> = candidates
            .iter()
            .filter_map(|&index| {
                let spring = self.springs[index];
                if spring.broken || self.spring_wear[index].cut {
                    return None;
                }
                // The tip crosses a fiber where the fiber lies now or where
                // it lay when the step began: the blade nudges the tissue
                // ahead of it, so a fiber it is about to cross can run ahead
                // of the tip by the time the step's motion is judged.
                let (a, b) = (self.points[spring.a], self.points[spring.b]);
                let crossing = segment_crossing(a.position, b.position, from.axis_end, to.axis_end)
                    .or_else(|| {
                        segment_crossing(a.previous, b.previous, from.axis_end, to.axis_end)
                    });
                if let Some((cut_at, along)) = crossing {
                    return (!self.crosses_at_cut(spring, cut_at))
                        .then_some((index, along, true, cut_at));
                }
                if resting.contains(&index) {
                    return None;
                }
                self.edge_crossing(index, to)
                    .filter(|&cut_at| !self.crosses_at_cut(spring, cut_at))
                    .map(|cut_at| (index, 1.0, false, cut_at))
            })
            .collect();
        reached.sort_by(|a, b| a.1.total_cmp(&b.1));
        reached
    }

    /// A knife cannot cut bone: it stops where its tip or edge would move into
    /// one. Returns the bone's direction, along which the blade can slide.
    fn blade_meets_bone(
        &mut self,
        from: &ToolContactShape,
        to: &ToolContactShape,
        strike: ToolStrike,
        force: f64,
    ) -> Option<Vec2> {
        let (from_edge, from_tip) = cutting_edge(from);
        let (to_edge, to_tip) = cutting_edge(to);
        for index in 0..self.bones.len() {
            let mut bone = self.bones[index];
            // Tools pass the spine.
            if bone.kind == BoneKind::Spine {
                continue;
            }
            let reach = bone.radius + to.radius;
            let before = closest_segment_points(from_edge, from_tip, bone.a, bone.b).distance;
            let path = closest_segment_points(from_tip, to_tip, bone.a, bone.b).distance;
            let after = closest_segment_points(to_edge, to_tip, bone.a, bone.b);
            let touches = path < reach || after.distance < reach;
            // Resting on a bone already, the knife may still move off it.
            let deeper = before >= reach || after.distance < before - 0.05;
            if !touches || !deeper {
                continue;
            }
            let load = force * strike.profile.bone_load_scale / strike.profile.fracture_scale;
            // A blade notches a long bone but does not break it; that takes a
            // heavy chopping blade (Lynn and Fairgrieve 2009). It can still
            // cut through a rib (Bolliger et al. 2016).
            let load = if bone.part.is_long_bone() {
                load.min(bone.fracture_impulse * BLADE_LONG_BONE_LOAD)
            } else {
                load
            };
            bone.load = bone.load.max(load);
            if load > bone.break_load {
                bone.bear_break_load(
                    load * self.bending_share(index, after.t_b),
                    after.t_b,
                    normalized(self.tool.velocity, to.direction),
                    Actor::Tool,
                );
            }
            if load > self.materials.fragment_wake_load {
                self.wake_fragment(&mut bone);
            }
            self.bones[index] = bone;
            self.debug.bone_contacts += 1;
            self.debug.max_bone_load = self.debug.max_bone_load.max(bone.load);
            let depth = (reach - after.distance).max(0.0);
            if depth > self.debug.max_depth {
                self.debug.max_depth = depth;
                self.debug.strongest_contact = after.point_b;
            }
            return Some(subtract(bone.b, bone.a));
        }
        None
    }

    /// How much more easily a blade parts this fiber than skin: skin is the
    /// tough layer, and the muscle under it cuts readily once reached.
    fn blade_layer_scale(&self, spring: Spring) -> f64 {
        if spring.layer == TissueLayer::Skin {
            1.0
        } else {
            let exposure = self.points[spring.a]
                .exposure
                .max(self.points[spring.b].exposure);
            1.3 + exposure * 0.2
        }
    }

    /// Severs one fiber under the blade and opens a wound where it parted.
    fn sever_with_blade(
        &mut self,
        spring_index: usize,
        cut_at: f64,
        pressure: f64,
        blade_normal: Vec2,
        strike: ToolStrike,
    ) {
        let spring = self.springs[spring_index];
        self.note(
            if spring.layer == TissueLayer::Skin {
                EventKind::SkinCut
            } else {
                EventKind::MuscleCut
            },
            Subject::Spring(spring_index),
            midpoint(
                self.points[spring.a].position,
                self.points[spring.b].position,
            ),
            Some(Actor::Tool),
            Measure::Load,
            pressure,
            self.spring_wear[spring_index].tear_impulse * self.materials.sharp_tool_tear_pressure,
        );
        self.cut_spring(spring_index, cut_at);
        let skin = spring.layer == TissueLayer::Skin;
        let exposure = if skin { 0.92 } else { 1.0 };
        self.bump_point_exposure_load(spring.a, exposure, pressure * 0.18);
        self.bump_point_exposure_load(spring.b, exposure, pressure * 0.18);
        if skin {
            self.count_skin_tear(spring.a);
            self.fresh_skin_cuts.push(spring_index);
        } else {
            self.stats.broken_muscle += 1;
            if self.spring_wear[spring_index].fiber {
                self.stats.muscle_fiber_tears += 1;
                self.debug.muscle_fiber_tears += 1;
            }
        }
        let a = self.points[spring.a].position;
        let b = self.points[spring.b].position;
        let center = midpoint(a, b);
        let tangent = normalized(subtract(b, a), Vec2 { x: 1.0, y: 0.0 });
        let spring_normal = Vec2 {
            x: -tangent.y,
            y: tangent.x,
        };
        // Blood leaves the cut sideways, away from the blade plane.
        let normal = if dot(blade_normal, spring_normal) < 0.0 {
            scale(blade_normal, -1.0)
        } else {
            blade_normal
        };
        // The cut's blood wells out of the wound it opens, at the rate of
        // what it cut (`update_wounds`).
        self.bleed_fresh_injury(
            center,
            if skin { 6 } else { 4 },
            strike.profile.fluid_scale,
            self.points[spring.a].part(),
        );
        self.open_wound(
            center,
            normal,
            spring.layer,
            pressure / if skin { 1250.0 } else { 1050.0 },
            if skin { 2.1 } else { 1.8 },
            if skin { 0.58 } else { 0.92 },
        );
    }

    /// A blade only nudges tissue off its thin edge sideways; it parts tissue
    /// rather than shoving it. Points ahead of the tip are left for the tip to
    /// pierce. Returns how many tissue points lie along the blade, which marks
    /// it as embedded.
    fn part_tissue_around_blade(
        &mut self,
        strike: ToolStrike,
        shape: &ToolContactShape,
        impact: f64,
        dt: f64,
    ) -> usize {
        let along_reach = self.materials.point_spacing * 0.7;
        let velocity = self.tool.velocity;
        let lip_sides = self.lip_sides(shape.blade_normal);
        let mut alongside = 0;
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned || !is_flesh(&self.flesh, index) {
                continue;
            }
            let t = segment_t(point.position, shape.axis_start, shape.axis_end);
            if t <= 0.0 || t >= 1.0 {
                continue;
            }
            let mut point_contact = sample_point_contact(point.position, shape);
            if point_contact.distance <= along_reach {
                alongside += 1;
            }
            if point_contact.distance > shape.influence {
                continue;
            }
            if point.on_cut {
                // A point on a cut lies on the blade's path, so which way the
                // blade wedges it is the side of the cut its own tissue is on.
                // One the cut has not split yet holds both sides together.
                match lip_sides[index] {
                    0.0 => continue,
                    side => point_contact.normal = scale(shape.blade_normal, side),
                }
            }
            let depth = shape.influence - point_contact.distance;
            point.position.x += point_contact.normal.x * depth + velocity.x * dt * 0.06;
            point.position.y += point_contact.normal.y * depth + velocity.y * dt * 0.06;
            let contact_load =
                impact * (depth / shape.influence) * 0.25 * strike.profile.tissue_push_scale;
            point.load = point.load.max(contact_load);
            if apply_point_contusion(
                point,
                self.materials,
                contact_load,
                strike.profile.contusion_scale,
            ) {
                self.stats.contusion_events += 1;
                self.debug.contusion_events += 1;
                self.debug.max_contusion = self.debug.max_contusion.max(point.contusion);
                Journal::note(
                    &mut self.journal,
                    EventKind::Bruised,
                    Subject::Point(index),
                    point.position,
                    Some(Actor::Tool),
                    Measure::Load,
                    contact_load,
                    self.materials.contusion_load_threshold,
                );
            }
            self.debug.tissue_contacts += 1;
            if depth > self.debug.max_depth {
                self.debug.max_depth = depth;
                self.debug.strongest_contact = point.position;
            }
            self.debug.max_point_load = self.debug.max_point_load.max(point.load);
        }
        alongside
    }

    /// A bat or hammer shoves the tissue and bone in its way and gives them its
    /// momentum, so it slows and stops in the body instead of sweeping through.
    /// Tissue then keeps pushing back on it while the solver runs. A firm belly
    /// meets it as a solid body (`press.rs`), with the pushes of the step
    /// before, `pressed_before`, to start with.
    fn move_blunt(
        &mut self,
        input: &InputState,
        strike: ToolStrike,
        start_pose: &ToolPose,
        pressed_before: Option<Press>,
        dt: f64,
    ) {
        let start = contact_shape(start_pose);
        let initial_velocity = self.tool.velocity;
        let end_center = add(self.tool.position, scale(initial_velocity, dt));
        let end = contact_shape(&tool_pose(
            strike.tool,
            end_center,
            self.tool.heading,
            self.tool.side,
        ));
        let travel =
            distance(start.axis_start, end.axis_start).max(distance(start.axis_end, end.axis_end));
        let spacing = (self.materials.point_spacing * 0.25).max(1.0);
        let steps = ((travel / spacing).ceil() as usize).clamp(1, MAX_TOOL_SUBSTEPS);
        let sub_dt = dt / steps as f64;

        let mut hits: Vec<Option<PointHit>> = vec![None; self.points.len()];
        let mut velocity = initial_velocity;
        let mut center = self.tool.position;
        let mut shape = start;
        let mut peak_blow: f64 = 0.0;
        let outward = self.outward();
        let belly = self.belly_places();
        for step in 1..=steps {
            let t = step as f64 / steps as f64;
            center = add(center, scale(velocity, sub_dt));
            // The handle turns smoothly through the step, and the face stays
            // across it.
            let side = normalized(lerp(start_pose.side, self.tool.side, t), self.tool.side);
            let heading = side_toward(side, self.tool.heading, outward);
            shape = contact_shape(&tool_pose(strike.tool, center, heading, side));
            let speed = hypot(velocity.x, velocity.y);
            // Bone breaks under the force of the blow, which grows with its
            // momentum; flesh is crushed and bruised by its energy.
            let impact = strike.mass * speed;
            let blow = impact * speed / FIRM_SWING_SPEED;
            let tissue = self.shove_tissue(&shape, velocity, blow, strike, dt, sub_dt, &mut hits);
            let fractures_before = self.stats.fractured_bones;
            let (bone, _) = self.shove_bones(&shape, velocity, impact, strike, dt, sub_dt);
            let given = add(tissue, bone);
            if hypot(given.x, given.y) > EPSILON {
                peak_blow = peak_blow.max(blow);
            }
            self.lacerate_major_vessels_from_striker(input, &shape, blow);
            velocity = subtract(velocity, scale(given, 1.0 / strike.inertia));
            if self.stats.fractured_bones > fractures_before {
                velocity = scale(velocity, 1.0 - FRACTURE_SPEED_LOSS);
            }
            if dot(velocity, initial_velocity) <= 0.0 {
                // The body has taken all of the swing's momentum.
                velocity = Vec2::default();
                break;
            }
        }
        let touched = self.take_blunt_hits(hits, strike);
        self.tool.embedded = touched > 0;
        if peak_blow > 0.0 {
            self.bruise_around_blow(&shape, peak_blow, strike);
        }
        if strike.profile.crush_tear_scale > 0.0 && peak_blow > 0.0 {
            self.crush_tear_under_tool(strike.profile, &shape, peak_blow, Spared::default());
        }
        if !belly.is_empty() {
            // What of the blow the belly takes, it takes in the solver.
            let taken = scale(self.put_belly_back(&belly, dt), 1.0 / strike.inertia);
            let fastest = hypot(initial_velocity.x, initial_velocity.y);
            let kept = clamp_magnitude(add(velocity, taken), fastest);
            let from = self.tool.position;
            let to = add(from, scale(kept, dt));
            let end = contact_shape(&tool_pose(
                strike.tool,
                to,
                self.tool.heading,
                self.tool.side,
            ));
            let sweep = Sweep {
                shapes: [start, end],
                way: [from, to],
            };
            self.press = self.press_belly(sweep, kept, strike.inertia, pressed_before);
            if self.press.is_some() {
                (center, velocity, shape) = (to, kept, end);
            }
        }
        self.tool.position = center;
        self.tool.velocity = velocity;
        self.tool.held = false;

        let reach = shape.influence + self.materials.point_spacing;
        let candidates: Vec<usize> = self
            .points
            .iter()
            .enumerate()
            .filter(|&(index, point)| {
                !point.pinned
                    && is_flesh(&self.flesh, index)
                    && !self.point_holds[index].belly
                    && (sample_point_contact(point.position, &shape).distance <= reach
                        || sample_point_contact(point.previous, &start).distance <= reach)
            })
            .map(|(index, _)| index)
            .collect();
        if !candidates.is_empty() {
            self.tool.contact = Some(ToolSolverContact {
                start,
                shape,
                inertia: strike.inertia,
                candidates,
            });
        }
    }

    /// Loads and bruises each point a blunt strike knocked, by what gathered
    /// in `hits` through its motion; returns how many it touched.
    fn take_blunt_hits(&mut self, hits: Vec<Option<PointHit>>, strike: ToolStrike) -> usize {
        let mut touched = 0;
        for (index, hit) in hits.into_iter().enumerate() {
            let Some(hit) = hit else {
                continue;
            };
            touched += 1;
            self.blunt_knock[index] = hit.load;
            let point = &mut self.points[index];
            // A blow bruises what it knocks hard, but a broad face spreads its
            // force, so it loads the tissue toward tearing far less.
            // Nothing hard lies behind a firm belly's front to press it against.
            let pressed = if self.point_holds[index].belly {
                BELLY_PRESSED
            } else {
                1.0
            };
            point.load = point
                .load
                .max(hit.load * strike.profile.tissue_load_scale * pressed);
            let bruise = hit.load.max(hit.impulse * BRUISE_PER_IMPULSE);
            if apply_point_contusion(
                point,
                self.materials,
                bruise,
                strike.profile.contusion_scale,
            ) {
                self.stats.contusion_events += 1;
                self.debug.contusion_events += 1;
                self.debug.max_contusion = self.debug.max_contusion.max(point.contusion);
                Journal::note(
                    &mut self.journal,
                    EventKind::Bruised,
                    Subject::Point(index),
                    point.position,
                    Some(Actor::Tool),
                    Measure::Load,
                    bruise,
                    self.materials.contusion_load_threshold,
                );
            }
            self.debug.tissue_contacts += 1;
            self.debug.max_point_load = self.debug.max_point_load.max(point.load);
        }
        touched
    }

    /// A fist a fighter threw, `fist`, lands on whatever of the other fighter
    /// lies in its way over `dt` seconds, as the bare fist does
    /// (`move_blunt`): with the bare fist's weight, face, and give, and it
    /// bruises, dents, and breaks what it meets by the same rules.
    pub(super) fn land_fist(&mut self, fist: ThrownFist, dt: f64) -> FistLanding {
        let ThrownFist {
            spares,
            weight,
            from,
            to,
            heading,
            dent,
        } = fist;
        let tool = ToolMode::Fist;
        let profile = tool_profile(tool);
        let power = swing_power(tool);
        let mass = self.materials.striker_mass * power * profile.mass_scale * weight;
        let strike = ToolStrike {
            tool,
            profile,
            power,
            mass,
            mass_kg: tool_mass_kg(tool) * weight,
            inertia: mass * self.materials.tool_inertia_scale.max(EPSILON),
            spares,
            dent: Some(dent),
        };
        let side = perpendicular(heading);
        let travel = distance(from, to);
        let spacing = (self.materials.point_spacing * 0.25).max(1.0);
        let steps = ((travel / spacing).ceil() as usize).clamp(1, MAX_TOOL_SUBSTEPS);
        let sub_dt = dt / steps as f64;
        let initial_velocity = scale(subtract(to, from), 1.0 / dt.max(EPSILON));
        let mut velocity = initial_velocity;
        let mut center = from;
        let mut hits: Vec<Option<PointHit>> = vec![None; self.points.len()];
        let mut landing = FistLanding::default();
        let mut peak_blow: f64 = 0.0;
        let mut sunk = 0.0;
        let mut shape = contact_shape(&tool_pose(tool, center, heading, side));
        for _ in 0..steps {
            center = add(center, scale(velocity, sub_dt));
            shape = contact_shape(&tool_pose(tool, center, heading, side));
            let speed = hypot(velocity.x, velocity.y);
            let impact = strike.mass * speed;
            let blow = impact * speed / FIRM_SWING_SPEED;
            let tissue = self.shove_tissue(&shape, velocity, blow, strike, dt, sub_dt, &mut hits);
            let fractures_before = self.stats.fractured_bones;
            #[cfg(test)]
            let bones_before: Vec<Vec2> = self.bones.iter().map(|bone| bone.a).collect();
            let (bone, bone_blow) = self.shove_bones(&shape, velocity, impact, strike, dt, sub_dt);
            #[cfg(test)]
            {
                for (index, before) in bones_before.iter().enumerate() {
                    let moved = self.bones.get(index).is_some_and(|now| now.a != *before);
                    if moved && !landing.pressed.bones.iter().any(|&(i, _)| i == index) {
                        let segment = self.bones[index];
                        let pair = closest_segment_points(
                            shape.axis_start,
                            shape.axis_end,
                            segment.a,
                            segment.b,
                        );
                        landing
                            .pressed
                            .bones
                            .push((index, pair.distance - shape.radius - segment.radius));
                    }
                }
            }
            let given = add(tissue, bone);
            if hypot(given.x, given.y) > EPSILON {
                peak_blow = peak_blow.max(blow);
            }
            if bone_blow > landing.blow {
                landing.blow = bone_blow;
                landing.blow_normal = normalized(velocity, heading);
            }
            velocity = subtract(velocity, scale(given, 1.0 / strike.inertia));
            if self.stats.fractured_bones > fractures_before {
                velocity = scale(velocity, 1.0 - FRACTURE_SPEED_LOSS);
            }
            if dot(velocity, initial_velocity) <= 0.0 {
                break;
            }
            // Once it has met something, the fist goes only as far in as the
            // flesh gives.
            if peak_blow > 0.0 {
                sunk += speed * sub_dt;
                if sunk >= dent.sink {
                    break;
                }
            }
        }
        #[cfg(test)]
        {
            landing.pressed.points = (0..hits.len()).filter(|&i| hits[i].is_some()).collect();
            landing.pressed.stopped = scale(add(shape.axis_start, shape.axis_end), 0.5);
        }
        self.take_blunt_hits(hits, strike);
        if peak_blow > 0.0 {
            self.bruise_around_blow(&shape, peak_blow, strike);
            if strike.profile.crush_tear_scale > 0.0 {
                self.crush_tear_under_tool(strike.profile, &shape, peak_blow, spares);
            }
        }
        landing
    }

    /// How far through the substep just solved a fist, its knuckles swept from
    /// `from` to `to` going `heading`, first touches the skin of a body it
    /// does not pass (`spares`), as a share of the substep; `None` where it
    /// touches nothing. The fist is its hand's own skin as drawn
    /// ([`World::fist_skin`] of `hand`), and it touches where one of its edges
    /// comes within `FIST_TOUCH_METRES` of an edge of the other skin (its
    /// unbroken skin springs between points of flesh), both moving as they did
    /// through the substep, from where they began (`previous`). Found
    /// 2026-12-15 (`print_landings_seen`): met by the skin's points alone,
    /// which stand 3.6 cm apart, a fist touched skin it was still a few
    /// centimetres from, or slipped between two; met by its contact shape's
    /// rounded face, it touched 0.5 to 2 cm before the drawn fist on a fifth
    /// of the landings; and taken where the substep ended, a fist that grazed
    /// a face and slid on was counted on it but drawn off it
    /// (`World::capture_motion_within_substep`). With the share, the skin
    /// point at the end of the touched edge nearer where the fist met it (each
    /// half of an edge is its end point's skin, as `print_landings_seen`
    /// reckons it), and the place on the fist's contact shape across from it,
    /// where its blow is given from.
    pub(super) fn fist_touch(
        &self,
        hand: usize,
        spares: Spared,
        from: Vec2,
        to: Vec2,
        heading: Vec2,
    ) -> Option<(f64, usize, Vec2)> {
        let tool = ToolMode::Fist;
        let geometry = tool_geometry(tool);
        let side = perpendicular(heading);
        let tolerance = FIST_TOUCH_METRES * 1000.0 / self.mm_per_px();
        let reach =
            geometry.contact_back.max(geometry.contact_front) + geometry.contact_radius + tolerance;
        let (low, high) = (
            Vec2 {
                x: from.x.min(to.x) - reach,
                y: from.y.min(to.y) - reach,
            },
            Vec2 {
                x: from.x.max(to.x) + reach,
                y: from.y.max(to.y) + reach,
            },
        );
        let inside = |index: usize| {
            let point = &self.points[index];
            [point.previous, point.position]
                .iter()
                .any(|p| p.x >= low.x && p.x <= high.x && p.y >= low.y && p.y <= high.y)
        };
        let solid = |index: usize| {
            let point = &self.points[index];
            !point.pinned
                && !point.is_ghost()
                && !spares.holds(point.body, point.sheet)
                && is_flesh(&self.flesh, index)
        };
        let edges: Vec<(usize, usize)> = self
            .springs
            .iter()
            .filter(|spring| spring.layer == TissueLayer::Skin && !spring.broken)
            .filter(|spring| solid(spring.a) && solid(spring.b))
            .filter(|spring| inside(spring.a) || inside(spring.b))
            .map(|spring| (spring.a, spring.b))
            .collect();
        if edges.is_empty() {
            return None;
        }
        let fist = self.fist_skin(hand);
        if fist.is_empty() {
            return None;
        }
        let travel = distance(from, to);
        let spacing = (self.materials.point_spacing * 0.25).max(1.0);
        let steps = ((travel / spacing).ceil() as usize).clamp(1, MAX_TOOL_SUBSTEPS);
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let center = lerp(from, to, t);
            // Where a point of skin stood at this share of the substep.
            let then =
                |index: usize| lerp(self.points[index].previous, self.points[index].position, t);
            let fist_then: Vec<(Vec2, Vec2)> =
                fist.iter().map(|&(r, s)| (then(r), then(s))).collect();
            // The nearest edge, and how far along it the fist met it.
            let touched = edges
                .iter()
                .filter_map(|&(a, b)| {
                    let (p, q) = (then(a), then(b));
                    let (apart, along) = fist_then
                        .iter()
                        .map(|&(r, s)| {
                            let pair = closest_segment_points(r, s, p, q);
                            (pair.distance, pair.t_b)
                        })
                        .fold((f64::INFINITY, 0.0), |x, y| if y.0 < x.0 { y } else { x });
                    (apart <= tolerance).then_some((apart, a, b, along))
                })
                .min_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            if let Some((_, a, b, along)) = touched {
                let (p, q) = (then(a), then(b));
                let shape = contact_shape(&tool_pose(tool, center, heading, side));
                let at = closest_segment_points(shape.axis_start, shape.axis_end, p, q).point_a;
                let point = if along < 0.5 { a } else { b };
                return Some((t, point, at));
            }
        }
        None
    }

    /// The skin of the fist whose hand bone is `hand`, as drawn: its
    /// unbroken skin springs between points of the hand's sheet round that
    /// bone from the wrist on, within the hand's flesh and a fighter's point
    /// spacing of it (`World::fist_touch`, `print_landings_seen`). Not the
    /// forearm's: taken within two spacings, the skin of the wrist and the
    /// forearm below it touched faces while the knuckles struck the guard,
    /// and a strike counted on the head that way (2026-12-15).
    pub(super) fn fist_skin(&self, hand: usize) -> Vec<(usize, usize)> {
        let Some(bone) = self.bones.get(hand) else {
            return Vec::new();
        };
        let along = subtract(bone.b, bone.a);
        let length = dot(along, along).max(EPSILON);
        let reach = bone.flesh + self.materials.fighter_point_spacing;
        let of_fist = |index: usize| {
            let point = &self.points[index];
            point.body == bone.body
                && point.sheet == bone.sheet
                && !point.is_ghost()
                && dot(subtract(point.position, bone.a), along) / length >= 0.0
                && distance_to_segment(point.position, bone.a, bone.b) <= reach
        };
        self.springs
            .iter()
            .filter(|spring| spring.layer == TissueLayer::Skin && !spring.broken)
            .filter(|spring| of_fist(spring.a) && of_fist(spring.b))
            .map(|spring| (spring.a, spring.b))
            .collect()
    }

    /// Bruises the flesh around where a blow of strength `blow` landed, fading
    /// toward the edge of `BRUISE_HALO`; a slow touch is too weak to bruise.
    fn bruise_around_blow(&mut self, shape: &ToolContactShape, blow: f64, strike: ToolStrike) {
        let reach = shape.influence * BRUISE_HALO;
        let load = blow * 0.58 * strike.profile.tissue_push_scale * BRUISE_HALO_SHARE;
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned
                || !is_flesh(&self.flesh, index)
                || strike.spares.holds(point.body, point.sheet)
            {
                continue;
            }
            // The face itself bruised what it touched; this is the ring
            // around it.
            let distance = sample_point_contact(point.position, shape).distance;
            if distance <= shape.influence || distance > reach {
                continue;
            }
            let falloff = 1.0 - (distance - shape.influence) / (reach - shape.influence);
            if apply_point_contusion(
                point,
                self.materials,
                load * falloff,
                strike.profile.contusion_scale,
            ) {
                self.stats.contusion_events += 1;
                self.debug.contusion_events += 1;
                self.debug.max_contusion = self.debug.max_contusion.max(point.contusion);
                Journal::note(
                    &mut self.journal,
                    EventKind::Bruised,
                    Subject::Point(index),
                    point.position,
                    Some(Actor::Tool),
                    Measure::Load,
                    load * falloff,
                    self.materials.contusion_load_threshold,
                );
            }
        }
    }

    /// Pushes tissue out of the tool at one point of its motion and drags it
    /// along. Returns the momentum the tissue took. `blow` is how hard the
    /// tool hits at this speed. What happened to each point gathers in `hits`,
    /// so load and bruising are recorded once per point.
    #[allow(clippy::too_many_arguments)]
    fn shove_tissue(
        &mut self,
        shape: &ToolContactShape,
        velocity: Vec2,
        blow: f64,
        strike: ToolStrike,
        dt: f64,
        sub_dt: f64,
        hits: &mut [Option<PointHit>],
    ) -> Vec2 {
        let mut given = Vec2::default();
        // Momentum knocked into a point bruises it in step with the blow's
        // energy, so a tool pressed in slowly bruises far less than a blow.
        let bruising_share = hypot(velocity.x, velocity.y) / FIRM_SWING_SPEED;
        let base_strength = 0.58 * strike.profile.tissue_push_scale * (0.85 + strike.power * 0.15);
        let push_scale = strike.dent.map_or(1.0, |dent| dent.share);
        for (index, point) in self.points.iter_mut().enumerate() {
            if point.pinned
                || !is_flesh(&self.flesh, index)
                || strike.spares.holds(point.body, point.sheet)
            {
                continue;
            }
            let point_contact = sample_point_contact(point.position, shape);
            if point_contact.distance > shape.influence {
                continue;
            }
            // The tool presses on skin and the muscle beneath it together;
            // pushing only the skin would shear it off the muscle.
            let strength = base_strength;
            let depth = shape.influence - point_contact.distance;
            let push = depth * strength * strike.profile.rebound_scale;
            let drag = sub_dt * 0.45 * strength * strike.profile.drag_scale;
            let moved = scale(
                Vec2 {
                    x: point_contact.normal.x * push + velocity.x * drag,
                    y: point_contact.normal.y * push + velocity.y * drag,
                },
                push_scale,
            );
            point.position = add(point.position, moved);
            if strike.dent.is_some() {
                point.previous = add(point.previous, moved);
            }
            let momentum = scale(moved, point.mass / dt);
            given = add(given, momentum);
            let hit = hits[index].get_or_insert_with(PointHit::default);
            hit.depth += depth;
            hit.load = hit
                .load
                .max(blow * (hit.depth / shape.influence).min(1.0) * strength);
            hit.impulse += hypot(momentum.x, momentum.y) * bruising_share;
            if depth > self.debug.max_depth {
                self.debug.max_depth = depth;
                self.debug.strongest_contact = point.position;
            }
        }
        given
    }

    /// Pushes and loads bone the tool meets at one point of its motion, and
    /// breaks it if the load is too much. `impact` is the tool's momentum, so
    /// a tool merely resting on a bone does not load it. Returns the momentum
    /// the bones took, and the hardest blow it struck one.
    fn shove_bones(
        &mut self,
        shape: &ToolContactShape,
        velocity: Vec2,
        impact: f64,
        strike: ToolStrike,
        dt: f64,
        sub_dt: f64,
    ) -> (Vec2, f64) {
        let speed = hypot(velocity.x, velocity.y);
        let mut given = Vec2::default();
        let mut hardest: f64 = 0.0;
        let initial_bone_count = self.bones.len();
        // How far it shoved each foot by its own bone.
        let mut feet_shoved: Vec<(usize, Vec2)> = Vec::new();
        for i in 0..initial_bone_count {
            let mut bone = self.bones[i];
            // Tools pass the spine.
            if bone.kind == BoneKind::Spine || strike.spares.holds(bone.body, bone.sheet) {
                continue;
            }
            let pair = closest_segment_points(shape.axis_start, shape.axis_end, bone.a, bone.b);
            let mut dist = pair.distance;
            let t = pair.t_b;
            let closest = pair.point_b;
            let mut normal = normalized(subtract(closest, pair.point_a), shape.direction);
            if dist < EPSILON && speed > EPSILON {
                normal = shape.direction;
                dist = 1.0;
            }
            // A blunt tool cannot pass through bone: one the tool's axis has
            // run past within this sub-step still lies ahead of it, and is
            // shoved the way the tool moves, not out behind it. A bone
            // farther behind was there before the sub-step, as a piece the
            // tool has come to rest on, and is pushed out the nearest way.
            if speed > EPSILON && dot(normal, velocity) < 0.0 {
                let behind = -dot(subtract(closest, pair.point_a), velocity) / speed;
                if behind <= speed * sub_dt + bone.radius {
                    normal = scale(velocity, 1.0 / speed);
                }
            }
            if dist > shape.influence + bone.radius + self.max_figure_cover() {
                continue;
            }
            // The tool meets the bone once it presses the skin over it, and
            // the flesh there softens the blow by what lies over a real bone
            // (`cover.rs`).
            let cover = self.bone_cover(i, t, scale(normal, -1.0));
            let padding = (shape.influence - shape.radius).max(EPSILON);
            let gap = dist - shape.radius - bone.radius;
            let meets = ((cover.figure + padding - gap) / padding).clamp(0.0, 1.0);
            let touches = dist <= shape.influence + bone.radius;
            if meets <= 0.0 && !touches {
                continue;
            }
            let blow = self.blow_on_bone(
                bone.part,
                strike.mass_kg,
                tool_stiffness(strike.tool),
                dot(velocity, normal).max(0.0),
                cover.real,
            );
            let force = meets * blow.force;
            hardest = hardest.max(force);
            bone.load = bone.load.max(force);
            // The blow bends the bone by its lever on the bone's joints, and
            // the bone breaks where it is bent hardest (see `bending.rs`).
            // A tool lying along a bone presses a stretch of it rather than
            // one point, which bends it less: the stretch it presses when the
            // blow peaks, pressed in as far as the flesh and bone give.
            let (from, to) = pressed_stretch(
                shape.axis_start,
                shape.axis_end,
                shape.influence + bone.radius + cover.figure + blow.press,
                &bone,
                t,
            );
            let (share, worst) = self.break_share(i, from, to, normal);
            let blow = force * share;
            bone.bear_break_load(blow, worst, normal, Actor::Tool);
            if bone.part == BonePart::Skull {
                self.strike_head(bone.body as usize, force);
            }
            self.debug.max_bone_load = self.debug.max_bone_load.max(bone.load);
            if !touches {
                let should_fracture =
                    self.can_fracture_bone(bone) && bone.break_load > bone.fracture_impulse;
                self.bones[i] = bone;
                if should_fracture {
                    self.fracture_bone(i, bone.break_t, normal, blow);
                }
                continue;
            }
            let depth = (shape.influence + bone.radius - dist).max(0.0);
            let contact = (1.0 - ((dist - bone.radius) / shape.influence).clamp(0.0, 1.0)).max(0.0);
            // How hard the tool shoves and turns the bone it touches.
            let direct_load = impact * contact * strike.profile.bone_load_scale;
            if direct_load > self.materials.fragment_wake_load
                || speed > self.materials.fragment_sleep_speed * 2.0
            {
                self.wake_fragment(&mut bone);
            }
            self.debug.bone_contacts += 1;
            if depth > self.debug.max_depth {
                self.debug.max_depth = depth;
                self.debug.strongest_contact = closest;
            }
            if bone.pinned {
                // A fixed bone stops whatever of the swing drives into it.
                let into = dot(velocity, normal).max(0.0);
                given = add(given, scale(normal, into * contact * strike.inertia));
            } else {
                let contact_strength = self.materials.bone_direct_contact
                    * strike.profile.bone_push_scale
                    * (0.78 + strike.power * 0.12);
                let push = scale(
                    Vec2 {
                        x: normal.x * depth * contact_strength * strike.profile.rebound_scale
                            + velocity.x
                                * sub_dt
                                * contact_strength
                                * 0.58
                                * strike.profile.drag_scale,
                        y: normal.y * depth * contact_strength * strike.profile.rebound_scale
                            + velocity.y
                                * sub_dt
                                * contact_strength
                                * 0.58
                                * strike.profile.drag_scale,
                    },
                    strike.dent.map_or(1.0, |dent| dent.share),
                );
                // The tool shoves the stretch of bone it presses, so that
                // stretch moves out of its way: a bat lying along a bone moves
                // the whole bone, where shoving at the nearest point, one of
                // the bone's ends, only turned it while the bat ran over it.
                let (from, to) = pressed_stretch(
                    shape.axis_start,
                    shape.axis_end,
                    shape.influence + bone.radius,
                    &bone,
                    t,
                );
                let middle = (from + to) * 0.5;
                let reach = 1.0 / ((1.0 - middle).powi(2) + middle.powi(2));
                // A fighter's fist moves no bone as it dents the flesh over it:
                // its blow does ([`Dent`]).
                let foot = self.foot_of_toes(i).filter(|_| strike.dent.is_none());
                if let Some(foot) = foot {
                    // Toes pass a tool's shove on to their foot at the ball, as
                    // far as it did not shove the foot itself. Shoved alone, as
                    // light as they are, they gave the foot next to nothing of
                    // it, and a bat swept at the foot went into its toes and
                    // left it standing (2026-12-24).
                    let own = (feet_shoved.iter())
                        .find(|(shoved, _)| *shoved == foot)
                        .map_or(Vec2::default(), |(_, own)| *own);
                    if hypot(push.x, push.y) > hypot(own.x, own.y) {
                        let shift = subtract(push, own);
                        self.shove_with_flesh(foot, shift);
                    }
                    feet_shoved.push((foot, own));
                } else if strike.dent.is_none() && self.vertebra_name(i).is_some() {
                    self.bones[i] = bone;
                    self.shove_slice(i, push);
                    bone = self.bones[i];
                } else if strike.dent.is_none() {
                    bone.a = add(bone.a, scale(push, (1.0 - middle) * reach));
                    bone.b = add(bone.b, scale(push, middle * reach));
                    if bone.part == BonePart::Foot {
                        feet_shoved.push((i, push));
                    }
                }
                let mass = (bone.rest_length
                    * bone.radius
                    * bone.radius
                    * self.materials.tool_bone_mass_scale)
                    .max(1.0);
                given = add(given, scale(push, mass / dt));
                if strike.dent.is_none() {
                    let pressed = bone_point(bone, middle);
                    apply_bone_torque(
                        &self.materials,
                        &mut self.debug,
                        &mut bone,
                        pressed,
                        Vec2 {
                            x: normal.x * direct_load * 0.16 * strike.profile.rebound_scale
                                + velocity.x
                                    * contact
                                    * strike.profile.bone_load_scale
                                    * 0.22
                                    * strike.profile.drag_scale,
                            y: normal.y * direct_load * 0.16 * strike.profile.rebound_scale
                                + velocity.y
                                    * contact
                                    * strike.profile.bone_load_scale
                                    * 0.22
                                    * strike.profile.drag_scale,
                        },
                    );
                }
            }
            let should_fracture =
                self.can_fracture_bone(bone) && bone.break_load > bone.fracture_impulse;
            self.bones[i] = bone;
            if should_fracture {
                self.fracture_bone(i, bone.break_t, normal, blow);
            }
        }
        // The toes go with their foot, out of the tool's way. Left where they
        // were, they passed the same shove on again with each stretch of the
        // tool's way, and a hammer threw the foot 35 cm in a step.
        for (foot, _) in feet_shoved {
            self.place_bones_fixed_on(foot);
        }
        (given, hardest)
    }

    /// Moves bone `bone` by `shift` with the flesh held to it, each point by
    /// its share of the bone: how a tool shoves a foot out of its way by its
    /// toes. Moved alone, the bones left their skin behind, and a bat swept at
    /// a foot left its toes outside it in 36 of 45 runs, against none
    /// (2026-12-24, `boxer_bat_sweeps_the_foot`).
    fn shove_with_flesh(&mut self, bone: usize, shift: Vec2) {
        // Between two steps no piece is measured: this step's first shove does
        // it, and the substeps measure theirs afresh.
        if self.bone_pieces.is_empty() {
            self.measure_bone_pieces();
        }
        let segment = &mut self.bones[bone];
        segment.a = add(segment.a, shift);
        segment.b = add(segment.b, shift);
        for &(point, share) in self.side_flesh.get(bone).map_or(&[][..], Vec::as_slice) {
            let point = &mut self.points[point];
            point.position = add(point.position, scale(shift, share));
        }
    }

    /// Shoves the back's bone `bone` with its whole slice of the body, the
    /// flesh held to it, by the momentum with which `push` moves the bone
    /// alone (`sides.rs`). Shoved alone, the chest's top went up to 11 px at
    /// once under a hammer, left its flesh and its arms behind, tore a
    /// shoulder and the muscle off itself, and skin left at 78 m/s
    /// (2026-12-24, `wild_plays_throw_none_of_the_boxers_flesh`).
    fn shove_slice(&mut self, bone: usize, push: Vec2) {
        if self.bone_pieces.is_empty() {
            self.measure_bone_pieces();
        }
        let own = self.bones[bone].mass;
        let whole = (self.bone_pieces.get(bone))
            .and_then(Option::as_ref)
            .map_or(own, |piece| piece.mass.max(own));
        self.shove_with_flesh(bone, scale(push, own / whole.max(EPSILON)));
    }

    /// Tissue a blunt tool presses into pushes back on it, split by mass, so a
    /// tool held against the body sinks only as deep as the tissue gives way.
    /// Through the substeps the tool moves from where the step began to where
    /// it ends, as the tissue does.
    pub(super) fn solve_tool_contact(&mut self) {
        let Some(contact) = self.tool.contact.take() else {
            return;
        };
        let before = self.tool.solver_shift;
        self.tool.solver_shift = match self.held_back() {
            // A tool the belly holds back presses the rest from where it is.
            Some(back) => {
                let pushed = subtract(self.press_out_of(&contact, back), back);
                self.shift_press(pushed);
                add(before, pushed)
            }
            None => self.press_out_of(&contact, before),
        };
        self.tool.contact = Some(contact);
    }

    /// The points of flesh the tool presses on through this step's substeps.
    pub(super) fn pressed_points(&self) -> impl Iterator<Item = usize> + '_ {
        self.tool
            .contact
            .iter()
            .flat_map(|contact| contact.candidates.iter().copied())
    }

    /// Pushes the tissue `contact` touches out of its striking part, where
    /// the solver has moved it to this pass, split by mass with it; `shift` is
    /// how far the tissue has pushed it back so far this step, and the
    /// return how far now.
    fn press_out_of(&mut self, contact: &ToolSolverContact, shift: Vec2) -> Vec2 {
        let progress = self.solver_progress;
        let began = (progress - 1.0 / self.materials.substeps.max(1) as f64).max(0.0);
        let at = |progress: f64| ToolContactShape {
            axis_start: add(
                lerp(contact.start.axis_start, contact.shape.axis_start, progress),
                shift,
            ),
            axis_end: add(
                lerp(contact.start.axis_end, contact.shape.axis_end, progress),
                shift,
            ),
            ..contact.shape
        };
        let (shape, before) = (at(progress), at(began));
        let surface = shape.radius + 1.0;
        let tool_weight = 1.0 / contact.inertia.max(EPSILON);
        let mut pushed_back = Vec2::default();
        for &index in &contact.candidates {
            let point = &mut self.points[index];
            let mut point_contact = sample_point_contact(point.position, &shape);
            let mut depth = surface - point_contact.distance;
            if depth <= 0.0 {
                continue;
            }
            // Tissue the tool's axis ran past since the substep began, held
            // back by the flesh it is part of, still lies on the side it
            // came from and goes back out there, ahead of the tool, as a fast
            // tool shoves a bone (`shove_bones`); pushed out the nearest way,
            // out behind the tool, a braced forearm's skin was dragged back
            // across its bone and tore.
            if let Some(side) = side_crossed(point.previous, &before, point.position, &shape) {
                point_contact.normal = side;
                depth = surface + point_contact.distance;
            }
            let correction = depth * TOOL_CONTACT_STIFFNESS;
            let point_weight = 1.0 / point.mass.max(EPSILON);
            let point_share = point_weight / (point_weight + tool_weight);
            point.position = add(
                point.position,
                scale(point_contact.normal, correction * point_share),
            );
            pushed_back = subtract(
                pushed_back,
                scale(point_contact.normal, correction * (1.0 - point_share)),
            );
        }
        add(shift, pushed_back)
    }

    /// Applies the solver's push-back to the tool, partly as a rebound.
    pub(super) fn finish_tool_step(&mut self, dt: f64) {
        #[cfg(test)]
        if self.land_ram(dt) {
            return;
        }
        let shift = self.tool.solver_shift;
        if let Some((at, velocity)) = self.end_press() {
            self.tool.position = at;
            self.tool.velocity = add(velocity, scale(shift, TOOL_REBOUND / dt.max(EPSILON)));
            return;
        }
        if hypot(shift.x, shift.y) <= EPSILON {
            return;
        }
        self.tool.position = add(self.tool.position, shift);
        self.tool.velocity = add(
            self.tool.velocity,
            scale(shift, TOOL_REBOUND / dt.max(EPSILON)),
        );
    }

    /// A heavy head can split tissue it crushes against bone and itself;
    /// `blow` is how hard it hit. The front of a firm belly has nothing hard
    /// behind it to be crushed against: it gives way whole, and tears only
    /// where it is stretched too far.
    fn crush_tear_under_tool(
        &mut self,
        profile: ToolProfile,
        shape: &ToolContactShape,
        blow: f64,
        spares: Spared,
    ) {
        let influence = shape.influence;
        let mut events = Vec::new();
        for spring_index in 0..self.springs.len() {
            let spring = self.springs[spring_index];
            if spring.broken
                || !self.spring_in_flesh(spring)
                || spares.holds(self.points[spring.a].body, self.points[spring.a].sheet)
            {
                continue;
            }
            if self.point_holds[spring.a].belly && self.point_holds[spring.b].belly {
                continue;
            }
            let a = self.points[spring.a];
            let b = self.points[spring.b];
            let center = midpoint(a.position, b.position);
            let tear_contact = sample_point_contact(center, shape);
            if tear_contact.distance > influence * 0.82 {
                continue;
            }
            let contact =
                1.0 - (tear_contact.distance / (influence * 0.82).max(1.0)).clamp(0.0, 1.0);
            let layer_scale = if spring.layer == TissueLayer::Skin {
                1.0
            } else {
                0.78 + a.exposure.max(b.exposure) * 0.42
            };
            let pressure = blow * profile.crush_tear_scale * contact * layer_scale;
            let threshold = self.spring_wear[spring_index].tear_impulse
                * self.materials.sharp_tool_tear_pressure;
            self.spring_wear[spring_index].stress = self.spring_wear[spring_index]
                .stress
                .max(pressure / threshold.max(1.0));
            if pressure <= threshold {
                continue;
            }
            self.note(
                if spring.layer == TissueLayer::Skin {
                    EventKind::SkinCrushed
                } else {
                    EventKind::MuscleCrushed
                },
                Subject::Spring(spring_index),
                center,
                Some(Actor::Tool),
                Measure::Load,
                pressure,
                threshold,
            );
            self.break_spring(spring_index);
            let exposure = if spring.layer == TissueLayer::Skin {
                0.92
            } else {
                1.0
            };
            self.bump_point_exposure_load(spring.a, exposure, pressure * 0.18);
            self.bump_point_exposure_load(spring.b, exposure, pressure * 0.18);
            if spring.layer == TissueLayer::Skin {
                self.count_skin_tear(spring.a);
            } else {
                self.stats.broken_muscle += 1;
            }
            let tangent = normalized(subtract(b.position, a.position), Vec2 { x: 1.0, y: 0.0 });
            events.push((
                center,
                Vec2 {
                    x: -tangent.y,
                    y: tangent.x,
                },
                spring.layer,
                pressure,
                a.part(),
            ));
        }
        for (center, normal, layer, pressure, part) in events {
            let skin = layer == TissueLayer::Skin;
            let count = if skin { 6 } else { 4 };
            self.bleed_fresh_injury(center, count, profile.fluid_scale, part);
            self.open_wound(
                center,
                normal,
                layer,
                pressure / if skin { 1250.0 } else { 1050.0 },
                if skin { 2.1 } else { 1.8 },
                if skin { 0.58 } else { 0.92 },
            );
        }
    }
}

/// The perpendicular to `heading` on the same side as `previous`, so the
/// handle stays on one side as the tool turns. Given a handle direction, it
/// likewise gives the face across the handle nearest a direction. Where
/// `previous` lies exactly along `heading`, as the upright handle does when a
/// bat is swung straight down, neither side is nearer, and it takes the side
/// away from the body's midline, `outward` (1 right, -1 left): always the
/// screen's left, a bat brought straight down on the right shoulder turned
/// its handle in over the head, and on the left shoulder out away from it.
fn side_toward(heading: Vec2, previous: Vec2, outward: f64) -> Vec2 {
    let perpendicular = Vec2 {
        x: -heading.y,
        y: heading.x,
    };
    let nearer = match dot(perpendicular, previous) {
        tie if tie == 0.0 => perpendicular.x * outward,
        toward => toward,
    };
    if nearer >= 0.0 {
        perpendicular
    } else {
        scale(perpendicular, -1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bat's striking part standing upright at `x`.
    fn upright_at(x: f64) -> ToolContactShape {
        ToolContactShape {
            axis_start: Vec2 { x, y: 40.0 },
            axis_end: Vec2 { x, y: -40.0 },
            direction: Vec2 { x: 1.0, y: 0.0 },
            blade_normal: Vec2 { x: 1.0, y: 0.0 },
            radius: 12.0,
            influence: 17.0,
            cutting_edge: false,
        }
    }

    #[test]
    fn tissue_the_tool_runs_past_goes_out_ahead_of_it() {
        let mut world = World::new(Materials {
            substeps: 1,
            ..Materials::default()
        });
        let point = world.add_point(Vec2 { x: 10.0, y: 0.0 }, TissueLayer::Skin, false);
        // Held back by its flesh, the point fell behind the tool's axis
        // while the tool ran from x = 0 to x = 20 within the substep.
        world.points[point].position = Vec2 { x: 18.0, y: 0.0 };
        world.tool.contact = Some(ToolSolverContact {
            start: upright_at(0.0),
            shape: upright_at(20.0),
            inertia: 1000.0,
            candidates: vec![point],
        });
        world.solver_progress = 1.0;
        world.solve_tool_contact();
        let x = world.points[point].position.x;
        assert!(
            x > 20.0,
            "the point goes back out ahead of the tool, not out behind it: x = {x:.1}"
        );
    }

    /// A fighter's fist landing on another's chest presses its flesh in and
    /// moves none of its bones: the blow does that, over the substeps after.
    /// Set aside at once, the chest's top left its arms behind and its
    /// shoulders slipped.
    #[test]
    fn a_landing_fist_sets_no_bone_aside() {
        let mut world = create_lone_boxer(Materials::default());
        let rig = world.bodies[0].fighter.clone().expect("a fighter");
        let chest = world.bones[rig.thoracic];
        let at = midpoint(chest.a, chest.b);
        let metre = 1000.0 / world.mm_per_px();
        // From in front of him, at a cross's speed, to the skin and on.
        let ahead = Vec2 { x: 1.0, y: 0.0 };
        let front = world
            .points
            .iter()
            .filter(|point| {
                (point.position.y - at.y).abs() < 0.02 * metre && point.sheet == chest.sheet
            })
            .map(|point| point.position.x)
            .fold(at.x, f64::max);
        let dt = world.materials.fixed_dt / 4.0;
        let to = Vec2 { x: front, y: at.y };
        let from = add(to, scale(ahead, 7.0 * dt * metre));
        let bones: Vec<(Vec2, Vec2)> = world.bones.iter().map(|bone| (bone.a, bone.b)).collect();
        let flesh: Vec<Vec2> = world.points.iter().map(|point| point.position).collect();
        world.land_fist(
            ThrownFist {
                spares: Spared::default(),
                weight: 1.0,
                from,
                to: add(to, scale(ahead, -0.02 * metre)),
                heading: scale(ahead, -1.0),
                dent: Dent {
                    sink: 0.02 * metre,
                    share: 0.25,
                },
            },
            dt,
        );
        let pressed = world
            .points
            .iter()
            .zip(&flesh)
            .map(|(point, was)| distance(point.position, *was))
            .fold(0.0, f64::max);
        assert!(pressed > 0.0, "the fist pressed no flesh");
        let loaded = world.bones.iter().any(|bone| bone.load > 0.0);
        assert!(loaded, "no bone under the fist bore its load");
        for (index, (bone, was)) in world.bones.iter().zip(&bones).enumerate() {
            assert_eq!(
                (bone.a, bone.b),
                *was,
                "bone {index}, {:?}, jumped",
                bone.part
            );
        }
    }
}
