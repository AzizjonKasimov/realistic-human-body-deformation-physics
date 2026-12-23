//! Screenshot mode, so the real rendering can be checked without a person at
//! the keyboard. `realistic_physics --capture OUT.png [options]` plays an
//! optional scripted strike or gesture from `realistic_physics::scenarios` in
//! a window off the screen (`rp::window`), saves the picture as a PNG, prints
//! a digest of the world it left (`world digest ...`), and exits. Native only.
//!
//! ```text
//! --size WXH                 window size (default 1280x720)
//! --view normal|anatomy|both which view to save; `both` writes OUT-normal.png
//!                            and OUT-anatomy.png (default normal). The anatomy
//!                            view shows muscle and bones through see-through
//!                            skin, for checking; players only get the normal view.
//! --scenario NAME            play a tuned strike scenario first
//! --strike SPEC              play a custom swing first (strike_scenarios --strike syntax)
//! --gesture SPEC             play a gesture first (strike_scenarios --gesture syntax)
//! --frames N                 stop after N steps (default: the whole strike, or
//!                            120 steps of the body settling)
//! --every N                  also save the screen every N steps, as OUT-STEP.png,
//!                            to see how things move
//! --from STEP                with --every, save only from that step on, to film
//!                            a moment deep into a long play
//! --between N                with --every, save N pictures of each step in
//!                            place of one, evenly from the step before to it,
//!                            as the app draws on a fast screen
//!                            (`World::blend_motion`), for slow motion that
//!                            stays smooth: at a quarter of the real speed, 4
//!                            fill every frame of a 60 Hz video. They are
//!                            numbered through, so step S ends on picture
//!                            S x N; the step a fist lands in holds the moment
//!                            it touched
//! --substeps                 with --between, show where everything really stood
//!                            inside each step, at each of its substeps' ends
//!                            and as a fist touched the skin, rather than a
//!                            straight line from the step's start to its end;
//!                            prints when a fist's skin meets the other
//!                            fighter's head (`touch: ... at step 36.08`)
//! --no-ui                    leave out the HUD, control buttons, and pointer ring
//! --no-tool                  leave out the tool, to see what lies under it
//! --label TEXT              write TEXT in the bottom right corner
//! --no-label                 write no label or step number, for frames that
//!                            become a video (`--every 1` saves every step)
//! --body-frame X,Y,H         draw the top of the head at X,Y and the body H
//!                            pixels tall instead of fitting it to the window.
//!                            It is only drawn so: every body is simulated at
//!                            the scenarios' size and place (561.6 px tall,
//!                            `rp::world_frame`), so a play hurts it alike in
//!                            any window and at any size it is drawn.
//! --events FILE              write what happens at each step as CSV: the tool,
//!                            its speed and impact, whether it touches the body,
//!                            and running counts of broken bones, torn skin and
//!                            muscle, bruises, and blood drops (a video's sound
//!                            is made from them)
//! --set NAME=VALUE           play with a setting of `Materials` changed, as
//!                            `strike_scenarios --set` does, to see what a
//!                            change looks like before making it the default
//! --set-at STEP              change the --set settings given after it only
//!                            from that step on (those before it from the
//!                            start), so a film shows a change from the same
//!                            moment of a long play as one without it
//! --fighters                 play on two fighters standing side by side, as
//!                            the fight scenarios stand them, rather than a
//!                            lone body (gestures throw the second fighter's
//!                            punches with `punch2=`)
//! --spacing S                with --fighters, stand them S body heights apart
//! --side                     play on two side-view fighters facing each other
//!                            (`rp::create_side_fighters`) rather than the
//!                            sandbox's front-view bodies, the gesture's moves
//!                            alone and no tool in the world, as the Fight
//!                            page plays them
//! --ai-fight SEED            with --side, press the keys of the engine's random
//!                            fight SEED (`rp::RandomMoves`) for both fighters,
//!                            as the AI fighters' read-outs play it
//!                            (`print_ai_fight_punches`, the quick check's
//!                            fights), leaning back, ducking and blocking left
//!                            out as there (`RP_SKIP_HOLDS`): with
//!                            `--set fighters_by_ai=true` and `RP_AIS`, its
//!                            fight SEED filmed (`--every 1 --frames 1200`);
//!                            prints each punch counted (`landed: the left
//!                            fighter's Cross on the Head at step 683 (7.4
//!                            m/s)`) and each key it presses (`key: the left
//!                            fighter's Cross at step 680`), which
//!                            `tools/motion/compare_films.py --landed` marks
//!                            on the film
//! --sound FILE               write the game's own sound for the steps played,
//!                            as a WAV mixed step by step the way the app plays
//!                            it (`sound::Mixdown`), each step's sounds starting
//!                            a step's time after the last's, so a video can
//!                            carry the game's sound in time with its frames
//! ```

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;

use rp::scenarios::{scenario, tool_name, tool_touching, Gesture, Play, Scenario, Strike};
use rp::sound::{wav_bytes, Foley, Mixdown, SoundBank};

use super::*;

/// Steps the body settles for when no strike is played, as long as the rest test.
const IDLE_FRAMES: i32 = 120;

pub struct CaptureRequest {
    path: PathBuf,
    views: Vec<ViewMode>,
    play: Option<Scenario>,
    frames: Option<i32>,
    every: Option<i32>,
    /// How many pictures `every` saves of a step.
    between: i32,
    /// Whether those show what happened inside the step.
    substeps: bool,
    /// With `every`, the first step a frame is saved on.
    from: i32,
    /// The `--set` settings, changed from this step on rather than as the
    /// world is built.
    set_at: Option<(i32, Vec<(String, String)>)>,
    hide_ui: bool,
    hide_tool: bool,
    label: Option<String>,
    show_label: bool,
    body_frame: Option<rp::BodyFrame>,
    events: Option<PathBuf>,
    /// Where to write the game's own sound for the steps played.
    sound: Option<PathBuf>,
    /// One run of the strike sweep: the play moved along and across its
    /// path, on bones this much stronger (`strike_scenarios --variant`).
    variant: Option<(f64, f64, f64)>,
    /// Play on two fighters rather than a lone body.
    fighters: bool,
    spacing: Option<f64>,
    /// Play on two side-view fighters facing each other.
    side: bool,
    /// Press the keys of the engine's random fight with this seed.
    ai_fight: Option<u64>,
    /// Bend the side-view fighters' backs this many degrees forward and then
    /// back, slowly, over the capture's frames.
    bend: Option<f64>,
}

/// The window size asked for with `--size`, when capturing.
pub fn window_size() -> Option<(i32, i32)> {
    let args: Vec<String> = env::args().collect();
    if !args.iter().any(|arg| arg == "--capture") {
        return None;
    }
    let size = args
        .iter()
        .position(|arg| arg == "--size")
        .and_then(|index| args.get(index + 1))?;
    match parse_size(size) {
        Ok(size) => Some(size),
        Err(message) => fail(&message),
    }
}

/// The capture asked for on the command line, if any. Exits on bad options.
pub fn request() -> Option<CaptureRequest> {
    if !env::args().any(|arg| arg == "--capture") {
        return None;
    }
    let mut args = env::args().skip(1);
    let mut settings = Vec::new();
    let mut set_at = None;
    // The settings given after --set-at, changed from its step on.
    let mut later = Vec::new();
    let mut request = CaptureRequest {
        path: PathBuf::new(),
        views: vec![ViewMode::Normal],
        play: None,
        frames: None,
        every: None,
        between: 1,
        substeps: false,
        from: 0,
        set_at: None,
        hide_ui: false,
        hide_tool: false,
        label: None,
        show_label: true,
        body_frame: None,
        events: None,
        sound: None,
        variant: None,
        fighters: false,
        spacing: None,
        side: false,
        ai_fight: None,
        bend: None,
    };
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| fail(&format!("{name} needs a value")))
        };
        match arg.as_str() {
            "--capture" => request.path = PathBuf::from(value("--capture")),
            "--size" => {
                value("--size");
            }
            "--view" => {
                request.views = match value("--view").as_str() {
                    "normal" => vec![ViewMode::Normal],
                    "anatomy" => vec![ViewMode::Anatomy],
                    "both" => vec![ViewMode::Normal, ViewMode::Anatomy],
                    other => fail(&format!("unknown view `{other}`")),
                }
            }
            "--scenario" => {
                let name = value("--scenario");
                request.play = Some(
                    scenario(&name).unwrap_or_else(|| fail(&format!("unknown scenario `{name}`"))),
                );
            }
            "--strike" => {
                let strike = Strike::parse(&value("--strike")).unwrap_or_else(|error| fail(&error));
                request.play = Some(Scenario::custom(Play::Swing(strike, None)));
            }
            "--gesture" => {
                let gesture =
                    Gesture::parse(&value("--gesture")).unwrap_or_else(|error| fail(&error));
                request.play = Some(Scenario::custom(Play::Gesture(gesture)));
            }
            "--frames" => request.frames = Some(steps(&value("--frames"))),
            "--every" => request.every = Some(steps(&value("--every")).max(1)),
            "--between" => request.between = steps(&value("--between")).max(1),
            "--from" => request.from = steps(&value("--from")),
            "--substeps" => request.substeps = true,
            "--no-ui" => request.hide_ui = true,
            "--no-tool" => request.hide_tool = true,
            "--fighters" => request.fighters = true,
            "--side" => request.side = true,
            "--ai-fight" => {
                let text = value("--ai-fight");
                request.ai_fight = Some(
                    text.parse::<u64>()
                        .unwrap_or_else(|_| fail(&format!("`{text}` is not a fight's seed"))),
                );
            }
            "--bend" => {
                let text = value("--bend");
                request.bend = Some(
                    text.parse::<f64>()
                        .ok()
                        .filter(|degrees| (0.0..=120.0).contains(degrees))
                        .unwrap_or_else(|| fail(&format!("`{text}` is not a bend in degrees"))),
                );
            }
            "--spacing" => {
                let text = value("--spacing");
                request.spacing = Some(
                    text.parse::<f64>()
                        .ok()
                        .filter(|spacing| (0.2..=1.5).contains(spacing))
                        .unwrap_or_else(|| {
                            fail(&format!("`{text}` is not a spacing in body heights"))
                        }),
                );
            }
            "--label" => request.label = Some(value("--label")),
            "--no-label" => request.show_label = false,
            "--body-frame" => {
                request.body_frame =
                    Some(parse_body_frame(&value("--body-frame")).unwrap_or_else(|e| fail(&e)));
            }
            "--events" => request.events = Some(PathBuf::from(value("--events"))),
            "--sound" => request.sound = Some(PathBuf::from(value("--sound"))),
            "--set" => {
                let setting = value("--set");
                if set_at.is_some() {
                    later.push(setting);
                } else {
                    settings.push(setting);
                }
            }
            "--set-at" => set_at = Some(steps(&value("--set-at"))),
            "--variant" => {
                let spec = value("--variant");
                let numbers: Vec<f64> = spec
                    .split(',')
                    .map(|part| part.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .unwrap_or_else(|_| {
                        fail(&format!("--variant takes three numbers, got `{spec}`"))
                    });
                let [along, across, strength] = numbers[..] else {
                    fail(&format!("--variant takes three numbers, got `{spec}`"));
                };
                request.variant = Some((along, across, strength));
            }
            other => fail(&format!("unknown option `{other}`")),
        }
    }
    if !settings.is_empty() {
        let parsed = rp::parse_settings(&settings).unwrap_or_else(|error| fail(&error));
        rp::apply_settings(&mut rp::Materials::default(), &parsed)
            .unwrap_or_else(|error| fail(&error));
        rp::scenarios::use_settings(parsed);
    }
    match set_at {
        Some(step) if !later.is_empty() => {
            let parsed = rp::parse_settings(&later).unwrap_or_else(|error| fail(&error));
            rp::apply_settings(&mut rp::Materials::default(), &parsed)
                .unwrap_or_else(|error| fail(&error));
            request.set_at = Some((step, parsed));
        }
        Some(_) => fail("--set-at needs a --set after it"),
        None => {}
    }
    if let (Some((along, across, strength)), Some(play)) = (request.variant, request.play) {
        request.play = Some(play.shifted(along, across).with_bone_strength(strength));
    }
    Some(request)
}

/// Plays the requested strike or gesture at fixed steps, then saves each view;
/// with `--every`, also on the way.
pub async fn run(request: CaptureRequest) {
    // The window settles at its final size over the first frames.
    for _ in 0..4 {
        clear_background(BLACK);
        next_frame().await;
    }
    warm_glyphs().await;
    let (width, height) = (screen_width() as f64, screen_height() as f64);
    let mut app = AppState::new(width, height);
    let world_frame = rp::world_frame();
    // A fight scenario stands its two fighters as far apart as it says.
    let fight = request.play.and_then(|play| play.fight());
    if let Some(spacing) = request.spacing.or(fight.map(|fight| fight.spacing)) {
        app.spacing = spacing;
    } else if request.side {
        app.spacing = rp::SIDE_FIGHTER_SPACING;
    }
    // A lone body's play, or the app left at rest, is drawn as the app draws
    // its one body; a fight, or two fighters asked for, side by side.
    if fight.is_some() || request.fighters || request.side {
        app.bodies = Bodies::Two;
    }
    app.view_for = None;
    app.fit_view(width as f32, height as f32);
    if let Some(frame) = request.body_frame {
        app.view = rp::View::fitting(world_frame, frame);
    }
    let mut materials = request
        .play
        .map_or_else(rp::Materials::default, |play| play.materials());
    // Side-view fighters are built from materials with the `--set`
    // settings already in them, as the AI fighters' read-outs build them:
    // `create_side_fighters_at` lays the settings over the AI's body only
    // when the materials it is given already have the AI move the fighters,
    // so built from the defaults, `--set fighters_by_ai=true` was left out
    // and the game's own fighters played (2026-12-14: films of a run's AI
    // ended to the bit where the game's own fighters' did, the user having
    // asked whether it was the AI).
    if request.side {
        rp::apply_settings(&mut materials, &rp::scenarios::settings_given())
            .unwrap_or_else(|error| fail(&error));
    }
    // A training run's AIs move side-view fighters the AI moves
    // (`--set fighters_by_ai=true`) in place of those built in: `RP_AIS`
    // names the run's `ais` folder, as for `strike_scenarios`, and they are
    // built on the body they learned on, the folder's `settings.txt`
    // (`use_ais_from`), the `--set` settings laid over it.
    if let Ok(folder) = std::env::var("RP_AIS") {
        rp::use_ais_from(std::path::Path::new(&folder))
            .unwrap_or_else(|error| fail(&format!("RP_AIS: {error}")));
    }
    let world = if request.side {
        Some(rp::create_side_fighters_at(materials, app.spacing))
    } else if let (Some(play), Some(_)) = (request.play, fight) {
        // A fight scenario's two fighters, as the scenarios play it.
        Some(play.ready(rp::create_layered_body_in(world_frame, materials)))
    } else if request.fighters {
        Some(rp::create_fighters_at(materials, app.spacing))
    } else if request.play.is_some() {
        // Bones as strong as the play asks, for a run of the sweep.
        Some(rp::create_layered_body_in(world_frame, materials))
    } else {
        None
    };
    if let Some(world) = world {
        app.world = world;
        app.world.capture_motion(&mut app.earlier);
        app.skin_rim = SkinRim::of(&app.world);
    }
    if request.substeps {
        app.world.film_substeps();
    }
    let mut on_head = [[false; 2]; 2];
    app.hide_ui = request.hide_ui;
    app.hide_tool = request.hide_tool;
    let dt = app.world.materials().fixed_dt;
    let frames = request
        .frames
        .unwrap_or_else(|| request.play.map_or(IDLE_FRAMES, |play| play.frames()));
    let mut events = request.events.as_ref().map(|path| {
        let file = File::create(path)
            .unwrap_or_else(|error| fail(&format!("cannot write {}: {error}", path.display())));
        let mut out = BufWriter::new(file);
        writeln!(out, "{EVENT_HEADER}").unwrap_or_else(|error| fail(&error.to_string()));
        out
    });
    // The game hears each step as the app does and mixes it as the app plays
    // it, one step a step's time long.
    let bank = request.sound.as_ref().map(|_| SoundBank::render());
    let mut sound = bank
        .as_ref()
        .map(|bank| (Foley::new(), Mixdown::new(bank, dt)));
    if request.ai_fight.is_some() && !request.side {
        fail("--ai-fight plays side-view fighters: give --side too");
    }
    if request.bend.is_some() && !request.side {
        fail("--bend bends side-view fighters' backs: give --side too");
    }
    let mut fight = request.ai_fight.map(rp::RandomMoves::new);
    // The fight's punches that landed, on the head, the body, an arm and a
    // leg, to set beside the read-out's count for the same fight.
    let mut landed = [0u32; 4];
    let mut rocks_seen = [0u32; 2];
    for frame in 0..frames {
        if let Some((step, settings)) = &request.set_at {
            if frame == *step {
                for (name, value) in settings {
                    app.world
                        .set_setting(name, value)
                        .unwrap_or_else(|error| fail(&error));
                }
            }
        }
        // The play is in the world, as the scenarios play it; only its
        // pointer ring is drawn through the view.
        let mut input = match &request.play {
            Some(play) => play.input(frame, dt, world_frame),
            None => rp::InputState::default(),
        };
        // The Fight page gives its fighters' world their moves and no tool
        // (`InputState::default()` with the moves), so a side-view play
        // keeps only its moves: a gesture's tool, held off to the side where
        // the sandbox's body stands, touched a fighter stepping back in one
        // random AI fight in 40 and changed the fight (2026-12-11, fight 40
        // of `print_ai_falls`, which plays them without it).
        if request.side {
            input = rp::InputState {
                moves: input.moves,
                ..rp::InputState::default()
            };
        }
        if let Some(moves) = fight.as_mut() {
            for (body, made) in moves.next_step().into_iter().enumerate() {
                let held = matches!(
                    made,
                    Some(rp::Move::LeanBack(_) | rp::Move::Duck(_) | rp::Move::Block(_))
                );
                if let (Some(made), false) = (made, held) {
                    input.moves[body] = Some((body, made));
                    // Each key the fight presses, to show on a film of it.
                    println!(
                        "key: the {} fighter's {:?} at step {}",
                        if body == 0 { "left" } else { "right" },
                        made,
                        frame + 1
                    );
                }
            }
        }
        if input.active {
            app.tool = input.tool;
            app.pointer = app.view.to_screen(rp::Vec2 {
                x: input.x,
                y: input.y,
            });
        }
        app.pointer_down = input.down;
        if let Some(degrees) = request.bend {
            // Forward, held a moment, back through the stance, held, and up
            // again, as smoothly as a person bends.
            let at = frame as f64 / frames.max(1) as f64;
            let ease = |t: f64| {
                let t = t.clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let bend = ease(at / 0.22) - 2.0 * ease((at - 0.34) / 0.28) + ease((at - 0.74) / 0.22);
            for body in 0..2 {
                app.world.bend_back(body, degrees.to_radians() * bend);
            }
        }
        // Where everything is before the step, for the pictures on the way to
        // it (`--between`).
        app.world.capture_motion(&mut app.earlier);
        step_world(&mut app, &input);
        // A scripted fight's punches too, for a film's sound and captions.
        if request.substeps && fight.is_none() {
            for punch in app.world.landed_punches() {
                println!(
                    "landed: the {} fighter's {:?} on the {:?} at step {} ({:.1} m/s)",
                    if punch.by == 0 { "left" } else { "right" },
                    punch.kind,
                    punch.struck,
                    frame + 1,
                    punch.speed
                );
            }
        }
        // Each time a punch rocks a fighter (`rocked.rs`), to film from.
        for (body, seen) in rocks_seen.iter_mut().enumerate() {
            let (times, _) = app.world.rocked(body);
            if times > *seen {
                *seen = times;
                println!(
                    "rocked: the {} fighter at step {} ({:.2} s)",
                    if body == 0 { "left" } else { "right" },
                    frame + 1,
                    f64::from(frame + 1) * dt
                );
            }
        }
        if fight.is_some() {
            for punch in app.world.landed_punches() {
                landed[match punch.struck {
                    rp::Struck::Head => 0,
                    rp::Struck::Body => 1,
                    rp::Struck::Arm => 2,
                    rp::Struck::Leg => 3,
                }] += 1;
                // Each punch counted, to mark on a film of the fight.
                println!(
                    "landed: the {} fighter's {:?} on the {:?} at step {} ({:.1} m/s)",
                    if punch.by == 0 { "left" } else { "right" },
                    punch.kind,
                    punch.struck,
                    frame + 1,
                    punch.speed
                );
            }
        }
        if let Some((foley, mix)) = sound.as_mut() {
            mix.step(&foley.hear(&app.world));
        }
        let step = frame + 1;
        if let Some(out) = events.as_mut() {
            write_event(out, step, &input, &app.world)
                .unwrap_or_else(|error| fail(&error.to_string()));
        }
        if request
            .every
            .is_some_and(|every| step % every == 0 && step >= request.from)
        {
            if request.between > 1 {
                save_between(&mut app, &request, step, &mut on_head).await;
            } else if step < frames {
                save_views(&mut app, &request, Some(step)).await;
            }
        }
    }
    if request.between == 1 || request.every.is_none() {
        save_views(&mut app, &request, request.every.map(|_| frames)).await;
    }
    // A fingerprint of the world the play left, which must not depend on the
    // window: capture.ps1 compares it across the sizes it captures.
    println!(
        "world digest {:016x} after {frames} steps",
        rp::inspect::digest(&app.world)
    );
    if let (Some(seed), Some(_)) = (request.ai_fight, fight) {
        let by_ai = app.world.materials().fighters_by_ai;
        println!(
            "fight {seed} ({}): {} punches landed: on the head {}, the body {}, an arm {}, a leg {}",
            if by_ai { "the AI's fighters" } else { "the game's own fighters" },
            landed.iter().sum::<u32>(),
            landed[0],
            landed[1],
            landed[2],
            landed[3]
        );
    }
    if let Some(mut out) = events {
        out.flush().unwrap_or_else(|error| fail(&error.to_string()));
    }
    if let (Some(path), Some((_, mix))) = (&request.sound, sound) {
        std::fs::write(path, wav_bytes(&mix.finish()))
            .unwrap_or_else(|error| fail(&format!("cannot write {}: {error}", path.display())));
        println!("wrote {}", path.display());
    }
}

const EVENT_HEADER: &str = "step,tool,down,touching,tool_speed,impact,tissue_contacts,\
                            bone_contacts,fractures,skin,muscle,bruises,fluid";

/// One `--events` row: the tool after this step, and running counts of the
/// injuries so far, from which a video's sound is made.
fn write_event(
    out: &mut impl Write,
    step: i32,
    input: &rp::InputState,
    world: &rp::World,
) -> std::io::Result<()> {
    let debug = world.debug();
    let stats = world.stats();
    writeln!(
        out,
        "{step},{},{},{},{:.1},{:.3},{},{},{},{},{},{},{}",
        tool_name(debug.tool),
        u8::from(input.down),
        u8::from(tool_touching(world)),
        debug.striker_speed,
        debug.impact,
        debug.tissue_contacts,
        debug.bone_contacts,
        stats.fractured_bones,
        stats.broken_skin,
        stats.broken_muscle,
        stats.contusion_events,
        stats.emitted_fluid_particles,
    )
}

/// Draws every character the app and the label use at their text sizes once,
/// before any screen grab: a frame that draws new text grows the glyph atlas
/// partway through and garbles that frame's text, and glyphs uploaded after a
/// screen grab land in the grab's texture instead.
async fn warm_glyphs() {
    let characters: String = (' '..='~').collect();
    for size in [15.0, 17.0, 20.0] {
        draw_text(&characters, 0.0, size, size, WHITE);
    }
    next_frame().await;
    clear_background(BLACK);
    next_frame().await;
}

/// Saves each requested view of the app as it is now; `step` names the files
/// of a capture taken on the way.
async fn save_views(app: &mut AppState, request: &CaptureRequest, step: Option<i32>) {
    // A step a fist landed in is drawn at the moment it touched, as the app
    // draws it (`World::blend_motion`); every other step as it ended.
    let impact = app.world.shows_impact();
    if impact {
        let mut actual = rp::MotionSnapshot::default();
        app.world.blend_motion(&app.earlier, 1.0, &mut actual);
        app.actual = actual;
    }
    save_view_frames(app, request, step).await;
    if impact {
        app.world.restore_motion(&app.actual);
    }
}

async fn save_view_frames(app: &mut AppState, request: &CaptureRequest, step: Option<i32>) {
    // Draw every view once before saving any, so text drawn for the first
    // time does not garble the saved frame.
    for &view in &request.views {
        app.view_mode = view;
        draw_view(app, request, step);
        next_frame().await;
    }
    for &view in &request.views {
        app.view_mode = view;
        draw_view(app, request, step);
        let path = view_path(&request.path, view, request.views.len() > 1, step);
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).unwrap_or_else(|error| {
                fail(&format!("cannot create {}: {error}", parent.display()))
            });
        }
        get_screen_data().export_png(&path.to_string_lossy());
        println!("wrote {}", path.display());
        next_frame().await;
    }
}

/// Saves `--between` pictures of the step just taken, evenly spaced from
/// where everything was before it to where it is now, as the app draws on a
/// screen faster than the simulation. The world is left as it was.
async fn save_between(
    app: &mut AppState,
    request: &CaptureRequest,
    step: i32,
    on_head: &mut [[bool; 2]; 2],
) {
    for picture in 1..=request.between {
        let alpha = f64::from(picture) / f64::from(request.between);
        app.world.blend_motion(&app.earlier, alpha, &mut app.actual);
        if request.substeps {
            for (by, hands) in on_head.iter_mut().enumerate() {
                for (hand, on) in hands.iter_mut().enumerate() {
                    let gap = app
                        .world
                        .fist_look(by, hand, 1 - by)
                        .map_or(f64::INFINITY, |look| look.gap);
                    if gap <= 0.1 && !*on {
                        println!(
                            "touch: the {} fighter's fist on the head at step {:.4}",
                            if by == 0 { "left" } else { "right" },
                            f64::from(step - 1) + alpha
                        );
                    }
                    *on = gap <= 0.1 || (*on && gap <= 0.3);
                }
            }
        }
        save_view_frames(app, request, Some((step - 1) * request.between + picture)).await;
        app.world.restore_motion(&app.actual);
    }
}

fn draw_view(app: &AppState, request: &CaptureRequest, step: Option<i32>) {
    draw_app(app);
    if !request.show_label {
        return;
    }
    match (&request.label, step) {
        (Some(label), Some(step)) => draw_label(&format!("{label} step {step}")),
        (Some(label), None) => draw_label(label),
        (None, Some(step)) => draw_label(&format!("step {step}")),
        (None, None) => {}
    }
}

/// The label sits in the empty floor strip at the bottom right, clear of the
/// HUD and the control buttons at any window size.
fn draw_label(text: &str) {
    let size = 20.0;
    let measure = measure_text(text, None, size as u16, 1.0);
    let x = screen_width() - measure.width - 14.0;
    let baseline = screen_height() - 12.0;
    draw_rectangle(
        x - 6.0,
        baseline - size + 2.0,
        measure.width + 12.0,
        size + 6.0,
        rgba(13, 13, 15, 230),
    );
    draw_text(text, x, baseline, size, rgba(232, 226, 212, 255));
}

/// OUT.png for a single view, OUT-normal.png and OUT-anatomy.png for both,
/// with the step number after the name for captures taken on the way
/// (OUT-0012.png).
fn view_path(path: &Path, view: ViewMode, several: bool, step: Option<i32>) -> PathBuf {
    if !several && step.is_none() {
        return path.to_path_buf();
    }
    let mut name = path.file_stem().map_or_else(
        || "capture".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    if let Some(step) = step {
        name.push_str(&format!("-{step:04}"));
    }
    if several {
        name.push_str(match view {
            ViewMode::Normal => "-normal",
            ViewMode::Anatomy => "-anatomy",
        });
    }
    path.with_file_name(format!("{name}.png"))
}

fn steps(text: &str) -> i32 {
    text.parse()
        .ok()
        .filter(|&steps: &i32| steps >= 0)
        .unwrap_or_else(|| fail(&format!("`{text}` is not a step count")))
}

fn parse_size(text: &str) -> Result<(i32, i32), String> {
    let (width, height) = text
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("`{text}` should look like 1280x720"))?;
    let number = |n: &str| {
        n.trim()
            .parse::<i32>()
            .ok()
            .filter(|&n| n >= 64)
            .ok_or_else(|| format!("`{n}` is not a window size"))
    };
    Ok((number(width)?, number(height)?))
}

fn parse_body_frame(text: &str) -> Result<rp::BodyFrame, String> {
    let numbers: Vec<f64> = text
        .split(',')
        .map(|n| n.trim().parse::<f64>().ok().filter(|n| n.is_finite()))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("`{text}` should look like 288,240,561.6"))?;
    match numbers[..] {
        [x, y, height] if height >= 64.0 => Ok(rp::BodyFrame {
            origin: rp::Vec2 { x, y },
            height,
        }),
        _ => Err(format!(
            "`{text}` should be X,Y,HEIGHT with HEIGHT at least 64"
        )),
    }
}

fn fail(message: &str) -> ! {
    eprintln!("capture: {message}");
    process::exit(2);
}
