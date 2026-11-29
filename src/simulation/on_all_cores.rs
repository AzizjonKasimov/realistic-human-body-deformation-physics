//! Plays the independent runs of a printing diagnostic on all cores, as the
//! scenario tool plays its sweeps and fights (`strike_scenarios`): the
//! random fights of `print_random_fights`, `print_bare_bones`, and
//! `print_getting_up_in_random_fights`, and the punch ladders of
//! `print_fighter_punches` and `print_body_punches`. Each run is handed on
//! in the order the runs are listed, as soon as it and every run before it
//! are done, so the printout reads, line for line, as it did when they
//! played one after another; a run writes what it prints into its own text
//! ([`say!`]) rather than straight out. `RP_THREADS=1` plays them one at a
//! time, to time a step alone: runs played together share the memory bus,
//! and each steps slower than it would alone.
//!
//! Tests only, never the app or the browser build, which have no threads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

/// `println!` into a `String`, so a run played beside others is printed
/// whole, in its turn.
macro_rules! say {
    ($out:expr, $($arg:tt)*) => {{
        use std::fmt::Write as _;
        writeln!($out, $($arg)*).expect("text takes any line");
    }};
}
pub(crate) use say;

/// How many runs play at once: `RP_THREADS`, or one for each hardware
/// thread.
pub(crate) fn workers() -> usize {
    std::env::var("RP_THREADS")
        .ok()
        .and_then(|threads| threads.parse().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or_else(|| thread::available_parallelism().map_or(4, |threads| threads.get()))
}

/// Plays `play(index)` for each index below `count` on [`workers`] threads,
/// and calls `report(index, result)` for each in order of index, as soon as
/// that run and all before it are done.
pub(crate) fn in_order<T: Send>(
    count: usize,
    play: impl Fn(usize) -> T + Sync,
    report: impl FnMut(usize, T) + Send,
) {
    let next = AtomicUsize::new(0);
    // The next index to report, the runs done but not yet reported, and
    // what reports them.
    let done = Mutex::new((0, BTreeMap::new(), report));
    thread::scope(|scope| {
        for _ in 0..workers().min(count) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= count {
                    break;
                }
                let result = play(index);
                let mut done = done.lock().expect("a run's report panicked");
                let (reported, waiting, report) = &mut *done;
                waiting.insert(index, result);
                while let Some(result) = waiting.remove(reported) {
                    report(*reported, result);
                    *reported += 1;
                }
            });
        }
    });
}

/// Plays `play(index)` for each index below `count` on [`workers`] threads,
/// and returns the results in order of index.
pub(crate) fn all_in_order<T: Send>(count: usize, play: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut all = Vec::with_capacity(count);
    in_order(count, play, |_, result| all.push(result));
    all
}

/// Runs that finish out of order are still reported in order, each once.
#[test]
fn runs_are_reported_in_order() {
    let mut seen = Vec::new();
    in_order(
        40,
        |index| {
            // Later runs finish sooner.
            thread::sleep(std::time::Duration::from_millis(40 - index as u64));
            index * 10
        },
        |index, result| seen.push((index, result)),
    );
    let expected: Vec<(usize, usize)> = (0..40).map(|index| (index, index * 10)).collect();
    assert_eq!(seen, expected);
}
