//! How a native run's window opens on Windows, so that it never gets in the
//! way of someone working at the PC.
//!
//! miniquad shows its window in front of every other and gives it the
//! keyboard, whoever started the program, and has no setting for it. That is
//! right when a person opens the game, but a work session films, captures,
//! and checks dozens of times a day while the person at the PC does
//! something else. So a program calls [`open_quietly`] before it makes its
//! window, and then:
//!
//! - a run that plays by itself and exits (a capture, the self-test) opens
//!   its window on a desktop of its own, which the screen never shows. It is
//!   drawn there to the bit as it is on the screen; a window that is only
//!   hidden may come out empty, since a graphics driver need not draw it;
//! - a window an AI agent's session opens, for someone to play or look at,
//!   waits behind the others and leaves them the keyboard until it is picked;
//! - a program a person starts opens in front, as ever.
//!
//! On other systems these functions do nothing.

/// Keeps the window this program is about to make out of the way: off the
/// screen when the run plays `alone` and exits, behind the other windows when
/// an AI agent's session started it. Call it on the main thread, before
/// `macroquad::Window::from_config`.
pub fn open_quietly(alone: bool) {
    #[cfg(windows)]
    {
        if alone && sys::use_own_desktop() {
            return;
        }
        if alone || started_by_agent() {
            sys::open_behind();
        }
    }
    #[cfg(not(windows))]
    let _ = alone;
}

/// Whether the window opened behind the others and nobody has brought it to
/// the front yet. A game that would play on without its player, and be heard,
/// stands still until then.
///
/// Meant to be asked once a frame: a yes takes a tenth of a second, so that a
/// picture nobody looks at is drawn ten times a second rather than as often
/// as the screen refreshes. The Fight game, waiting for minutes, used a third
/// of a processor core on it.
pub fn waits_behind() -> bool {
    #[cfg(windows)]
    {
        let waits = sys::waits_behind();
        if waits {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        waits
    }
    #[cfg(not(windows))]
    false
}

/// Whether an AI coding agent ran this program, going by the variables they
/// set for the commands they run: the one several agents share, Claude
/// Code's, and Codex's.
#[cfg(windows)]
fn started_by_agent() -> bool {
    ["AI_AGENT", "CLAUDECODE", "CODEX_THREAD_ID"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, Ordering::Relaxed};

    type Handle = *mut c_void;
    type HookProc = unsafe extern "system" fn(i32, usize, isize) -> isize;
    type WindowProc = unsafe extern "system" fn(Handle, u32, usize, isize) -> isize;

    const GENERIC_ALL: u32 = 0x1000_0000;
    const GWLP_WNDPROC: i32 = -4;
    const HCBT_CREATEWND: i32 = 3;
    const HCBT_ACTIVATE: i32 = 5;
    const HWND_BOTTOM: Handle = 1 as Handle;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const WH_CBT: i32 = 5;
    const WM_ACTIVATE: u32 = 0x0006;
    const WM_SHOWWINDOW: u32 = 0x0018;
    const WM_WINDOWPOSCHANGING: u32 = 0x0046;
    /// This module's own message (from `WM_APP` on they are a program's own):
    /// the window has been shown, and the program's loop runs.
    const SHOWN: u32 = 0x8000 + 0x52;

    /// `WINDOWPOS`.
    #[repr(C)]
    struct WindowPos {
        window: Handle,
        insert_after: Handle,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        flags: u32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn CallNextHookEx(hook: Handle, code: i32, wparam: usize, lparam: isize) -> isize;
        fn CallWindowProcW(
            proc: isize,
            window: Handle,
            message: u32,
            wparam: usize,
            lparam: isize,
        ) -> isize;
        fn CreateDesktopW(
            name: *const u16,
            device: *const u16,
            mode: *const c_void,
            flags: u32,
            access: u32,
            security: *const c_void,
        ) -> Handle;
        fn PostMessageW(window: Handle, message: u32, wparam: usize, lparam: isize) -> i32;
        fn SetThreadDesktop(desktop: Handle) -> i32;
        fn SetWindowLongPtrW(window: Handle, index: i32, value: isize) -> isize;
        fn SetWindowsHookExW(kind: i32, hook: HookProc, module: Handle, thread: u32) -> Handle;
        fn UnhookWindowsHookEx(hook: Handle) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    /// The hook on the windows this thread makes, until the first is shown.
    static HOOK: AtomicPtr<c_void> = AtomicPtr::new(null_mut());
    /// The window's own procedure, which `behind` stands in front of.
    static OWN_PROC: AtomicIsize = AtomicIsize::new(0);
    static WAITS: AtomicBool = AtomicBool::new(false);

    /// Moves this thread, and so the window it will make, to a desktop that
    /// the screen never shows. Every run shares the one, which goes when the
    /// last of them ends. False when Windows would not give it.
    pub fn use_own_desktop() -> bool {
        let name: Vec<u16> = "realistic_physics\0".encode_utf16().collect();
        unsafe {
            let desktop = CreateDesktopW(name.as_ptr(), null(), null(), 0, GENERIC_ALL, null());
            !desktop.is_null() && SetThreadDesktop(desktop) != 0
        }
    }

    /// Has the window this thread makes next open behind the others.
    ///
    /// The window is out of reach between miniquad making it and showing it,
    /// so a hook puts `behind` in front of its procedure as it is made, as
    /// MFC does with its windows, and `behind` changes where it is shown.
    pub fn open_behind() {
        let hook = unsafe { SetWindowsHookExW(WH_CBT, as_made, null_mut(), GetCurrentThreadId()) };
        HOOK.store(hook, Relaxed);
        WAITS.store(!hook.is_null(), Relaxed);
    }

    pub fn waits_behind() -> bool {
        WAITS.load(Relaxed)
    }

    /// The hook: takes the first window made, the program's own, and lets none
    /// take the keyboard.
    unsafe extern "system" fn as_made(code: i32, wparam: usize, lparam: isize) -> isize {
        match code {
            HCBT_CREATEWND if OWN_PROC.load(Relaxed) == 0 => {
                let proc = behind as WindowProc as usize as isize;
                OWN_PROC.store(
                    SetWindowLongPtrW(wparam as Handle, GWLP_WNDPROC, proc),
                    Relaxed,
                );
            }
            HCBT_ACTIVATE => return 1,
            _ => {}
        }
        CallNextHookEx(null_mut(), code, wparam, lparam)
    }

    /// Stands in front of the window's procedure until somebody first brings
    /// the window to the front.
    unsafe extern "system" fn behind(
        window: Handle,
        message: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        let own = OWN_PROC.load(Relaxed);
        let opening = !HOOK.load(Relaxed).is_null();
        match message {
            WM_WINDOWPOSCHANGING if opening => {
                let place = &mut *(lparam as *mut WindowPos);
                place.insert_after = HWND_BOTTOM;
                place.flags = (place.flags | SWP_NOACTIVATE) & !SWP_NOZORDER;
            }
            // `ShowWindow` is still at work here. The message waits for the
            // program's loop, by when it is done, and only then may the window
            // be brought to the front.
            WM_SHOWWINDOW if opening => {
                PostMessageW(window, SHOWN, 0, 0);
            }
            SHOWN => {
                UnhookWindowsHookEx(HOOK.swap(null_mut(), Relaxed));
                return 0;
            }
            // The low word says how the window became active, or 0 that it no
            // longer is.
            WM_ACTIVATE if wparam & 0xffff != 0 => {
                WAITS.store(false, Relaxed);
                SetWindowLongPtrW(window, GWLP_WNDPROC, own);
            }
            _ => {}
        }
        CallWindowProcW(own, window, message, wparam, lparam)
    }
}
