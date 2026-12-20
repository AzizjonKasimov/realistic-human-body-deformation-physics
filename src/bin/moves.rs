//! Moves: one fighter you steer with the moves the movement AI learned
//! (`rp::play::Playground`). The right arrow or D steps forward, the left
//! arrow or A steps back, letting go stands in the guard, and J throws a
//! jab and K a cross, as the Fight page's keys do (again and again while
//! held); on a touch screen, the buttons at the bottom do the same. Each
//! move is played by the AI trained on it, on the engine itself; the
//! fighter changes moves at once, as each AI practised taking over from the
//! others, a punch once it has come back to the guard, and one that falls
//! gets up where it began. `tools/build_moves_web.ps1` builds it for the
//! browser; opened with `?stats`, the page shows how each frame went and
//! keeps it for scripts (`page`, `tools/moves_check.ps1`).

use macroquad::prelude::*;
use realistic_physics as rp;
use rp::draw::{with_alpha, Palette, Scene, SkinRim, WorldCamera};
use rp::play::{Playground, Policy};
use rp::training::Clip;

/// The most steps of the world one frame plays. A screen at 60 Hz or more
/// needs at most one a frame; a second makes up a frame that came late, or
/// keeps a 30 Hz screen at the play's speed, and is played only when two
/// fit in `TWO_STEPS_SHARE` of a refresh: a phone whose step took most of a
/// refresh and played two after a late frame was late again, and stayed so
/// (2026-12-04, `tools/moves_check.ps1 -Phone`). Time a frame cannot play
/// goes, and the fighter moves slower for that moment.
const MOST_STEPS_A_FRAME: u32 = 2;
/// The share of a refresh of the screen that two steps must fit in, as the
/// last step took, for a frame to play a second.
const TWO_STEPS_SHARE: f64 = 0.75;
/// Body heights to metres.
const METRES: f64 = 1.75;
/// How much of the window's height the fighter stands.
const BODY_SHARE: f64 = 0.5;
/// Where the floor lies, as a share of the window's height from its top.
const FLOOR_SHARE: f64 = 0.74;

fn window_conf() -> Conf {
    Conf {
        window_title: "Moves".to_owned(),
        window_width: 1100,
        window_height: 700,
        high_dpi: true,
        sample_count: 4,
        ..Conf::default()
    }
}

/// The buttons a touch screen steers with: stepping back and forward at the
/// window's bottom corners, and the jab and the cross between them, there
/// only when the playground has the punches.
struct Buttons {
    back: Rect,
    forward: Rect,
    jab: Option<Rect>,
    cross: Option<Rect>,
}

impl Buttons {
    fn now(punches: bool) -> Buttons {
        let tall = (screen_height() * 0.13).clamp(56.0, 110.0);
        let mut wide = tall * 1.5;
        if punches {
            // Four in a row across a narrow screen, a phone held upright,
            // narrower so that none covers another: at their full width the
            // punches' buttons lay over the steps', and a finger on forward
            // threw a cross (2026-12-04, `tools/moves_check.ps1`).
            wide = wide.min((screen_width() - 2.0 * 16.0 - 2.0 * 12.0 - 16.0) / 4.0);
        }
        let y = screen_height() - tall - 16.0;
        let middle = screen_width() / 2.0;
        Buttons {
            back: Rect::new(16.0, y, wide, tall),
            forward: Rect::new(screen_width() - 16.0 - wide, y, wide, tall),
            jab: punches.then(|| Rect::new(middle - 8.0 - wide, y, wide, tall)),
            cross: punches.then(|| Rect::new(middle + 8.0, y, wide, tall)),
        }
    }
}

/// What the player asks for: the move held this frame (`Asking::read`),
/// and a punch pressed and not yet thrown, so that a tap shorter than an
/// action still throws it, and one pressed during another punch is thrown
/// once that one is back at the guard.
struct Asking {
    held: Clip,
    pressed: Option<Clip>,
}

impl Asking {
    /// Reads this frame's keys, touches, and mouse: a punch while its key
    /// or button is held (the jab first if both are); else forward or back
    /// while its key or button is held, and standing while neither (or
    /// both) are; and a punch's key or button just pressed.
    fn read(&mut self, buttons: &Buttons) {
        let mut forward = is_key_down(KeyCode::Right) || is_key_down(KeyCode::D);
        let mut back = is_key_down(KeyCode::Left) || is_key_down(KeyCode::A);
        let mut jab = is_key_down(KeyCode::J);
        let mut cross = is_key_down(KeyCode::K);
        let on_jab = |at: Vec2| buttons.jab.is_some_and(|rect| rect.contains(at));
        let on_cross = |at: Vec2| buttons.cross.is_some_and(|rect| rect.contains(at));
        let mut press = |at: Vec2| {
            forward |= buttons.forward.contains(at);
            back |= buttons.back.contains(at);
            jab |= on_jab(at);
            cross |= on_cross(at);
        };
        for touch in touches() {
            if !matches!(touch.phase, TouchPhase::Ended | TouchPhase::Cancelled) {
                press(touch.position);
            }
            if touch.phase == TouchPhase::Started {
                if on_jab(touch.position) {
                    self.pressed = Some(Clip::Jab);
                } else if on_cross(touch.position) {
                    self.pressed = Some(Clip::Cross);
                }
            }
        }
        if is_mouse_button_down(MouseButton::Left) {
            press(mouse_position().into());
        }
        if is_mouse_button_pressed(MouseButton::Left) {
            let at: Vec2 = mouse_position().into();
            if on_jab(at) {
                self.pressed = Some(Clip::Jab);
            } else if on_cross(at) {
                self.pressed = Some(Clip::Cross);
            }
        }
        if is_key_pressed(KeyCode::J) {
            self.pressed = Some(Clip::Jab);
        } else if is_key_pressed(KeyCode::K) {
            self.pressed = Some(Clip::Cross);
        }
        self.held = if jab {
            Clip::Jab
        } else if cross {
            Clip::Cross
        } else {
            match (forward, back) {
                (true, false) => Clip::Advance,
                (false, true) => Clip::Retreat,
                _ => Clip::Stand,
            }
        };
    }

    /// The move asked for now: a punch held, else one pressed and not yet
    /// thrown, else the move held.
    fn wanted(&self) -> Clip {
        if self.held.is_strike() {
            self.held
        } else {
            self.pressed.unwrap_or(self.held)
        }
    }

    /// After an action: a punch pressed is thrown once, and no longer asked
    /// for once it has begun.
    fn played(&mut self, play: &Playground) {
        if self.pressed == Some(play.clip()) && play.just_changed() {
            self.pressed = None;
        }
    }
}

/// The playground with the AIs in `src/trained/`, built into this app alone,
/// so that a newly trained AI rebuilds the app and not the engine.
fn trained() -> Playground {
    let load = |bytes: &[u8]| Policy::from_bytes(bytes).expect("a trained policy");
    Playground::new(vec![
        (
            Clip::Advance,
            load(include_bytes!("../trained/advance.bin")),
        ),
        (
            Clip::Retreat,
            load(include_bytes!("../trained/retreat.bin")),
        ),
        (Clip::Stand, load(include_bytes!("../trained/stand.bin"))),
        (Clip::Jab, load(include_bytes!("../trained/jab.bin"))),
        (Clip::Cross, load(include_bytes!("../trained/cross.bin"))),
    ])
}

/// Films a steering session for checking by eye, natively: `moves --film
/// DIR [--seconds 60] [--seed 1] [--hold 1.5] [--script advance:6,retreat:2,...]
/// [--ais FOLDER] [--zoom 2.5] [--anatomy]`
/// plays random presses as `play_check` does (`rp::play::Presses`), or the
/// moves and seconds of `--script`, saves the window each action
/// (`DIR/frame-0000.png`, 30 a second, the real speed), prints when the
/// fighter fell, and quits; `ffmpeg -framerate 30 -i DIR/frame-%04d.png
/// OUT.mp4` makes the film. `--ais` plays the AIs of a training run
/// (`RUN/ais`) in place of the ones built in, on the feet they learned on
/// (`Playground::new`), to film one run beside another; `--zoom` draws the
/// fighter that many times larger, the floor where it was, for a close look
/// at its feet; `--anatomy` draws it see-through, its bones showing.
#[cfg(not(target_arch = "wasm32"))]
async fn film(dir: std::path::PathBuf, args: &[String]) {
    use rp::play::Presses;
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let seconds: f64 = value("--seconds")
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0);
    let seed: u64 = value("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let hold: f64 = value("--hold").and_then(|v| v.parse().ok()).unwrap_or(1.5);
    // The moves asked for, each for its seconds, or random presses.
    let script: Vec<(Clip, f64)> = value("--script")
        .map(|text| {
            text.split(',')
                .map(|part| {
                    let (name, time) = part.split_once(':').expect("move:seconds");
                    (
                        Clip::named(name).unwrap_or_else(|| panic!("no move {name}")),
                        time.parse().expect("seconds"),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    std::fs::create_dir_all(&dir).expect("the film's folder");
    let look = Look {
        zoom: value("--zoom").and_then(|v| v.parse().ok()).unwrap_or(1.0),
        anatomy: args.iter().any(|a| a == "--anatomy"),
    };
    let mut play = match value("--ais") {
        Some(folder) => Playground::from_folder(std::path::Path::new(&folder))
            .unwrap_or_else(|error| panic!("{error}")),
        None => trained(),
    };
    let mut presses = Presses::new(seed, hold, &play.moves());
    let punches = play.moves().contains(&Clip::Jab);
    let mut rim = SkinRim::of(play.world());
    let body_height = rp::world_frame().height;
    let start_x = play.hips_in_world().x;
    let mut camera_x = start_x;
    let step = play.action_seconds();
    let total = if script.is_empty() {
        seconds
    } else {
        script.iter().map(|(_, time)| time).sum()
    };
    // A first frame drawn and thrown away: text drawn for the first time
    // can come out garbled.
    let buttons = Buttons::now(punches);
    draw(
        &play,
        &rim,
        camera_x,
        start_x,
        body_height,
        Clip::Stand,
        &buttons,
        look,
    );
    next_frame().await;
    let actions = (total / step).round() as usize;
    for frame in 0..actions {
        let time = frame as f64 * step;
        let wanted = if script.is_empty() {
            presses.next(step)
        } else {
            let mut until = 0.0;
            script
                .iter()
                .find(|(_, lasting)| {
                    until += lasting;
                    time < until
                })
                .map_or(Clip::Stand, |(clip, _)| *clip)
        };
        let falls = play.falls();
        play.act(wanted);
        if play.falls() > falls {
            println!("fell at {:.1} s, doing {}", time + step, play.clip().name());
        }
        rim.refresh(play.world());
        let hips = play.hips_in_world().x;
        if (hips - camera_x).abs() > 2.0 * body_height {
            camera_x = hips;
        } else {
            camera_x += (hips - camera_x) * (3.0 * step).min(1.0);
        }
        let buttons = Buttons::now(punches);
        draw(
            &play,
            &rim,
            camera_x,
            start_x,
            body_height,
            wanted,
            &buttons,
            look,
        );
        let path = dir.join(format!("frame-{frame:04}.png"));
        get_screen_data().export_png(&path.to_string_lossy());
        next_frame().await;
    }
    println!("wrote {actions} frames to {}", dir.display());
}

fn main() {
    // A film plays by itself and exits, so nobody needs to see its window.
    #[cfg(not(target_arch = "wasm32"))]
    rp::window::open_quietly(std::env::args().skip(1).any(|arg| arg == "--film"));
    // What `#[macroquad::main(window_conf)]` would write.
    macroquad::Window::from_config(window_conf(), run());
}

async fn run() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let args: Vec<String> = std::env::args().collect();
        if let Some(at) = args.iter().position(|a| a == "--film") {
            let dir = std::path::PathBuf::from(args.get(at + 1).expect("--film DIR"));
            film(dir, &args).await;
            return;
        }
    }
    // The fighter changes moves at once, as each AI practised taking over
    // from the others (`Practice::switch_every`).
    let mut play = trained();
    let punches = play.moves().contains(&Clip::Jab);
    let mut rim = SkinRim::of(play.world());
    let body_height = rp::world_frame().height;
    let start_x = play.hips_in_world().x;
    let mut camera_x = start_x;
    // The play moves by the screen's own clock, a step of the world at a
    // time, and the fighter is drawn between where its last step found it
    // (`earlier`) and where it left it, as far as the time owed since, at
    // most a step: so it moves in every frame, at an even speed, whatever
    // the screen's refresh ("Fix Your Timestep!", Glenn Fiedler 2004; the
    // sandbox draws so too). Macroquad's own frame time is measured from
    // the end of one frame to the end of the next in whole milliseconds,
    // and on a phone it swung from 0 to 39 ms while the screen showed a
    // frame every 16.7 ms.
    let step = play.step_seconds();
    let mut owed = 0.0;
    let mut screen = page::ScreenClock::default();
    let (mut earlier, mut actual) = (rp::MotionSnapshot::default(), rp::MotionSnapshot::default());
    play.capture_motion(&mut earlier);
    let mut asking = Asking {
        held: Clip::Stand,
        pressed: None,
    };
    // Opened with ?stats, the page times each frame's parts.
    let stats = page::stats_wanted();
    if stats {
        play.time_parts(Some(page::now_ms));
    }
    loop {
        let buttons = Buttons::now(punches);
        asking.read(&buttons);
        let frame_began = page::now_ms();
        let frame = screen.next_frame();
        owed += frame;
        let mut played = 0;
        let mut last_step_ms = 0.0;
        while owed >= step && played < MOST_STEPS_A_FRAME {
            let elapsed_ms = page::now_ms() - frame_began;
            if played > 0 && elapsed_ms + last_step_ms > TWO_STEPS_SHARE * screen.refresh() * 1000.0
            {
                break;
            }
            let step_began = page::now_ms();
            play.capture_motion(&mut earlier);
            // The move asked for is read as an action begins, every other
            // step; a punch pressed is no longer asked for once it begins.
            play.step(asking.wanted());
            asking.played(&play);
            last_step_ms = page::now_ms() - step_began;
            owed -= step;
            played += 1;
        }
        let wanted = asking.wanted();
        // Time the frame could not play goes: the play owes at most a step.
        let lost = (owed - step).max(0.0);
        owed = owed.min(step);
        play.blend_motion(&earlier, owed / step, &mut actual);
        let drawing_began = if stats { page::now_ms() } else { 0.0 };
        rim.refresh(play.world());
        // The view follows the hips, and jumps with a fighter that got up
        // where it began.
        let hips = play.hips_in_world().x;
        if (hips - camera_x).abs() > 2.0 * body_height {
            camera_x = hips;
        } else {
            camera_x += (hips - camera_x) * (3.0 * frame).min(1.0);
        }
        draw(
            &play,
            &rim,
            camera_x,
            start_x,
            body_height,
            wanted,
            &buttons,
            Look::default(),
        );
        if stats {
            let drawing_ms = page::now_ms() - drawing_began;
            let spent = play.take_spent();
            let view = view_of(play.world(), camera_x, body_height, 1.0);
            let on_screen = |x: f64| view.offset.x + x * view.scale;
            let move_number = |clip: Clip| match clip {
                Clip::Stand => 0.0,
                Clip::Advance => 1.0,
                Clip::Retreat => 2.0,
                Clip::Bounce => 3.0,
                Clip::Jab => 5.0,
                Clip::Cross => 6.0,
            };
            let (back, forward) = (buttons.back, buttons.forward);
            page::frame(&[
                f64::from(spent.actions),
                f64::from(spent.steps),
                spent.ai_ms,
                spent.switching_ms,
                spent.physics_ms,
                drawing_ms,
                owed * 1000.0,
                frame * 1000.0,
                lost * 1000.0,
                play.action_seconds() * 1000.0,
                step * 1000.0,
                play.metres_forward(),
                f64::from(play.falls()),
                move_number(wanted),
                if play.down() {
                    4.0
                } else {
                    move_number(play.clip())
                },
                on_screen(play.hips_in_world().x),
                on_screen(start_x),
                f64::from(screen_width()),
                f64::from(screen_height()),
                f64::from(back.x),
                f64::from(back.y),
                f64::from(back.w),
                f64::from(back.h),
                f64::from(forward.x),
                f64::from(forward.y),
                f64::from(forward.w),
                f64::from(forward.h),
            ]);
        }
        // Where the fighter really is, before the next step.
        play.restore_motion(&actual);
        next_frame().await;
    }
}

/// What the page that runs Moves in a browser (`web/moves.html`) is asked
/// and told: the screen's clock and a fine clock, whether it was opened
/// with `?stats`, and then how each frame went, which the page shows each
/// second and keeps for scripts (`window.__perf`, `tools/moves_check.ps1`).
/// The desktop app has no page: it reads its clocks from macroquad and
/// times nothing.
mod page {
    /// How many numbers a frame's report holds, in this order (the page
    /// names them, `web/moves.html`): the actions begun and the steps of
    /// the world played; the milliseconds the AI took to choose the
    /// actions, spent changing moves, and the engine took to play the steps
    /// (`rp::play::Spent`); the milliseconds drawing took (refreshing the
    /// skin's rim and laying out what is drawn, not handing it to the
    /// browser); the time still owed to the play after the frame (the
    /// fighter is drawn that far past where its last step found it), the
    /// frame's time by the screen's clock, the time let go because the
    /// frame could play no more steps (`MOST_STEPS_A_FRAME`), an action's
    /// time, and a step's, in milliseconds; the metres the fighter stands
    /// from where it began and its falls; the move asked for (0 standing, 1
    /// forward, 2 back, 5 a jab, 6 a cross) and the one it makes (the same,
    /// 3 bouncing, 4 down); where its hips and the floor's 0 m mark are
    /// drawn across the screen, and the screen's width and height, in the
    /// page's pixels; and the back and forward buttons, each its x, y,
    /// width, and height.
    pub const NUMBERS: usize = 27;

    /// The screen's own clock: when each frame is shown, as the browser
    /// times it for requestAnimationFrame (the same in every part of a
    /// frame, and even from frame to frame however long the page took over
    /// the last); natively, when the frame began.
    pub struct ScreenClock {
        last_ms: Option<f64>,
        /// The gaps between the last frames, in seconds, round and round.
        gaps: [f64; 30],
        next: usize,
    }

    impl Default for ScreenClock {
        fn default() -> Self {
            ScreenClock {
                last_ms: None,
                gaps: [1.0 / 60.0; 30],
                next: 0,
            }
        }
    }

    impl ScreenClock {
        /// The seconds since the last frame, by the screen's clock: none for
        /// the first, and at most a quarter of a second (a page that was
        /// hidden goes on from where it was).
        pub fn next_frame(&mut self) -> f64 {
            let now = platform::frame_time_ms();
            let gap = self
                .last_ms
                .map_or(0.0, |last| ((now - last) / 1000.0).clamp(0.0, 0.25));
            self.last_ms = Some(now);
            if gap > 0.0 {
                self.gaps[self.next] = gap;
                self.next = (self.next + 1) % self.gaps.len();
            }
            gap
        }

        /// The screen's refresh, in seconds: the shortest gap between the
        /// last frames, and no shorter than 4 ms.
        pub fn refresh(&self) -> f64 {
            self.gaps
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(0.004)
        }
    }

    #[cfg(target_arch = "wasm32")]
    mod platform {
        extern "C" {
            fn moves_stats() -> u32;
            fn moves_now() -> f64;
            fn moves_frame_time() -> f64;
            fn moves_frame(numbers: *const f64, count: u32);
        }

        pub fn stats_wanted() -> bool {
            // SAFETY: the page provides these through its `moves` gl.js
            // plugin; this takes nothing and returns a number.
            unsafe { moves_stats() != 0 }
        }

        pub fn now_ms() -> f64 {
            // SAFETY: as `stats_wanted`.
            unsafe { moves_now() }
        }

        pub fn frame_time_ms() -> f64 {
            // SAFETY: as `stats_wanted`.
            unsafe { moves_frame_time() }
        }

        pub fn frame(numbers: &[f64]) {
            // SAFETY: as `stats_wanted`; the page reads `count` numbers from
            // the pointer during the call and keeps none of the memory.
            unsafe { moves_frame(numbers.as_ptr(), numbers.len() as u32) }
        }

        /// gl.js checks the page's `moves` plugin version against this: 2
        /// since the page gives the screen's clock.
        #[no_mangle]
        pub extern "C" fn moves_crate_version() -> u32 {
            2
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod platform {
        pub fn stats_wanted() -> bool {
            false
        }

        pub fn now_ms() -> f64 {
            macroquad::time::get_time() * 1000.0
        }

        pub fn frame_time_ms() -> f64 {
            now_ms()
        }

        pub fn frame(_numbers: &[f64]) {}
    }

    /// The page was opened with `?stats`.
    pub fn stats_wanted() -> bool {
        platform::stats_wanted()
    }

    /// A fine clock, in milliseconds: the page's `performance.now()`, or
    /// natively macroquad's.
    pub fn now_ms() -> f64 {
        platform::now_ms()
    }

    /// Tells the page how a frame went.
    pub fn frame(numbers: &[f64; NUMBERS]) {
        platform::frame(numbers);
    }
}

/// How the fighter is drawn: how many times larger than the game draws it,
/// the floor staying where it is, and whether see-through, its bones
/// showing (a film's `--zoom` and `--anatomy`).
#[derive(Clone, Copy)]
struct Look {
    zoom: f64,
    anatomy: bool,
}

impl Default for Look {
    fn default() -> Self {
        Look {
            zoom: 1.0,
            anatomy: false,
        }
    }
}

/// Where the world is drawn on the screen: the fighter `zoom` times as
/// large as the game draws it, the view's middle at `camera_x` in the
/// world, and the floor where it always lies on the screen.
fn view_of(world: &rp::World, camera_x: f64, body_height: f64, zoom: f64) -> rp::View {
    let (width, height) = (screen_width(), screen_height());
    let scale = f64::from(height) * BODY_SHARE / body_height * zoom;
    let floor = f64::from(height) * FLOOR_SHARE;
    rp::View {
        scale,
        offset: rp::Vec2 {
            x: f64::from(width) / 2.0 - camera_x * scale,
            y: floor - world.floor_y() * scale,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn draw(
    play: &Playground,
    rim: &SkinRim,
    camera_x: f64,
    start_x: f64,
    body_height: f64,
    wanted: Clip,
    buttons: &Buttons,
    look: Look,
) {
    let (width, height) = (screen_width(), screen_height());
    let world = play.world();
    let view = view_of(world, camera_x, body_height, look.zoom);
    let scale = view.scale;
    let floor = f64::from(height) * FLOOR_SHARE;
    let palette = Palette::default();
    let scene = Scene {
        world,
        rim,
        palette,
        width,
        height,
        floor_y: floor as f32,
        world_floor_y: world.floor_y() as f32,
        anatomy: look.anatomy,
        debug: false,
        show_tool: false,
        tool_blood: 0.0,
        pressing: false,
    };
    rp::draw::draw_background(&scene);

    // A mark on the floor every metre from where the fighter began.
    let per_metre = body_height / METRES;
    let half = f64::from(width) / 2.0 / scale;
    let first = ((camera_x - half - start_x) / per_metre).floor() as i32;
    let last = ((camera_x + half - start_x) / per_metre).ceil() as i32;
    for metre in first..=last {
        let x = (view.offset.x + (start_x + f64::from(metre) * per_metre) * scale) as f32;
        let y = floor as f32;
        let strong = if metre == 0 { 0.6 } else { 0.3 };
        draw_line(x, y, x, y + 12.0, 2.0, with_alpha(WHITE, strong));
        draw_text(
            &format!("{metre} m"),
            x + 4.0,
            y + 28.0,
            18.0,
            with_alpha(WHITE, strong),
        );
    }

    set_camera(&WorldCamera::of(view));
    rp::draw::draw_body_layers(&scene);
    rp::draw::draw_effects(&scene);
    set_default_camera();

    // What it is doing, how far it has come, and how often it fell.
    let ink = Color::new(0.93, 0.93, 0.95, 1.0);
    let soft = with_alpha(ink, 0.65);
    draw_text("Moves the AI learned", 20.0, 40.0, 32.0, ink);
    let doing = if play.down() {
        "Fell. Getting up again..."
    } else {
        match play.clip() {
            Clip::Advance => "Stepping forward",
            Clip::Retreat => "Stepping back",
            Clip::Bounce => "Bouncing in its stance",
            Clip::Stand => "Standing in its guard",
            Clip::Jab => "Jab",
            Clip::Cross => "Cross",
        }
    };
    draw_text(doing, 20.0, 72.0, 24.0, ink);
    let falls = match play.falls() {
        0 => "no falls yet".to_owned(),
        1 => "fell once".to_owned(),
        n => format!("fell {n} times"),
    };
    draw_text(
        &format!("{:+.1} m from the start, {falls}", play.metres_forward()),
        20.0,
        100.0,
        20.0,
        soft,
    );
    draw_text(
        "Right arrow or D: step forward.  Left arrow or A: step back.  Let go: stand.",
        20.0,
        128.0,
        18.0,
        soft,
    );
    if buttons.jab.is_some() {
        draw_text(
            "J: jab.  K: cross.  Hold to keep punching.",
            20.0,
            152.0,
            18.0,
            soft,
        );
    }

    // The punches' buttons, lit while the punch is asked for or thrown.
    for (rect, punch, label) in [
        (buttons.jab, Clip::Jab, "JAB"),
        (buttons.cross, Clip::Cross, "CROSS"),
    ] {
        let Some(rect) = rect else { continue };
        let lit = wanted == punch || (!play.down() && play.clip() == punch);
        draw_rectangle(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            with_alpha(ink, if lit { 0.32 } else { 0.12 }),
        );
        draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, 2.0, with_alpha(ink, 0.5));
        // As large as the button's height allows, and narrow enough to fit
        // a narrow button.
        let size = (rect.h * 0.3).min(rect.w * 0.26).round();
        let text = measure_text(label, None, size as u16, 1.0);
        draw_text(
            label,
            rect.x + (rect.w - text.width) / 2.0,
            rect.y + (rect.h + text.offset_y) / 2.0,
            size,
            ink,
        );
    }

    // The steps' buttons, lit while their move is asked for.
    for (rect, forward) in [(buttons.back, false), (buttons.forward, true)] {
        let lit = wanted
            == if forward {
                Clip::Advance
            } else {
                Clip::Retreat
            };
        draw_rectangle(
            rect.x,
            rect.y,
            rect.w,
            rect.h,
            with_alpha(ink, if lit { 0.32 } else { 0.12 }),
        );
        draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, 2.0, with_alpha(ink, 0.5));
        let (cx, cy, size) = (rect.x + rect.w / 2.0, rect.y + rect.h / 2.0, rect.h * 0.28);
        let towards = if forward { 1.0 } else { -1.0 };
        draw_triangle(
            vec2(cx + towards * size, cy),
            vec2(cx - towards * size, cy - size),
            vec2(cx - towards * size, cy + size),
            ink,
        );
    }
}
