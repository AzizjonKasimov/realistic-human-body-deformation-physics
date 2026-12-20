//! Where the app's window opens on Windows (`rp::window`): a run that plays by
//! itself shows none, and one an agent's session opens stays behind the others
//! and leaves them the keyboard.
#![cfg(windows)]

use std::ffi::c_void;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const APP: &str = env!("CARGO_BIN_EXE_realistic_physics");

type Window = *mut c_void;

#[link(name = "user32")]
extern "system" {
    fn EnumWindows(each: unsafe extern "system" fn(Window, isize) -> i32, found: isize) -> i32;
    fn GetClassNameW(window: Window, name: *mut u16, size: i32) -> i32;
    fn GetForegroundWindow() -> Window;
    fn GetWindowThreadProcessId(window: Window, process: *mut u32) -> u32;
    fn IsWindowVisible(window: Window) -> i32;
}

fn process_of(window: Window) -> u32 {
    let mut process = 0;
    unsafe { GetWindowThreadProcessId(window, &mut process) };
    process
}

/// The windows shown on the screen's desktop, from the front to the back.
fn windows_shown() -> Vec<Window> {
    unsafe extern "system" fn each(window: Window, found: isize) -> i32 {
        if IsWindowVisible(window) != 0 {
            (*(found as *mut Vec<Window>)).push(window);
        }
        1
    }
    let mut found: Vec<Window> = Vec::new();
    unsafe { EnumWindows(each, &mut found as *mut Vec<Window> as isize) };
    found
}

/// The desktop itself, icons and wallpaper, which lies behind every window.
fn is_the_desktop(window: Window) -> bool {
    let mut name = [0u16; 64];
    let length = unsafe { GetClassNameW(window, name.as_mut_ptr(), name.len() as i32) };
    let name = String::from_utf16_lossy(&name[..length.max(0) as usize]);
    name == "Progman" || name == "WorkerW"
}

/// Ends the app when a test is done with it, or fails.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_capture_shows_no_window_and_still_saves_the_picture() {
    let out = std::env::temp_dir().join(format!("rp-window-test-{}.png", std::process::id()));
    let mut app = Running(
        Command::new(APP)
            .arg("--capture")
            .arg(&out)
            .args(["--size", "640x360", "--frames", "60"])
            .stdout(Stdio::null())
            .spawn()
            .expect("the app starts"),
    );
    let id = app.0.id();
    let status = loop {
        let shown = windows_shown()
            .into_iter()
            .any(|window| process_of(window) == id);
        assert!(!shown, "the capture showed its window on the screen");
        if let Some(status) = app.0.try_wait().expect("the app can be asked") {
            break status;
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    assert!(status.success(), "the capture failed: {status}");
    let png = std::fs::read(&out).expect("the capture saved its picture");
    let _ = std::fs::remove_file(&out);
    // A PNG's width and height stand at bytes 16 and 20. A window Windows does
    // not draw gives a picture of one pixel.
    let side = |at: usize| u32::from_be_bytes(png[at..at + 4].try_into().expect("four bytes"));
    assert!(
        side(16) >= 640 && side(20) >= 360,
        "the picture is {}x{}",
        side(16),
        side(20)
    );
}

#[test]
#[ignore = "opens the app's window for two seconds, behind the others"]
fn a_window_an_agent_opens_stays_behind_the_others() {
    let app = Running(
        Command::new(APP)
            .env("AI_AGENT", "test")
            .stdout(Stdio::null())
            .spawn()
            .expect("the app starts"),
    );
    let id = app.0.id();
    let began = Instant::now();
    let mut seen = 0;
    while began.elapsed() < Duration::from_secs(if seen == 0 { 20 } else { 2 }) || seen < 200 {
        let front = unsafe { GetForegroundWindow() };
        assert_ne!(process_of(front), id, "the window took the keyboard");
        let shown = windows_shown();
        if let Some(at) = shown.iter().position(|&window| process_of(window) == id) {
            seen += 1;
            let behind_it = shown[at + 1..]
                .iter()
                .filter(|&&window| process_of(window) != id && !is_the_desktop(window))
                .count();
            assert_eq!(behind_it, 0, "the window opened in front of others");
        } else {
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "no window opened"
            );
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}
