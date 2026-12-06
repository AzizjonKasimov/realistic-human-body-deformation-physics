//! Worker threads kept for a whole practice, stepping the pairs of fighters
//! that train the movement AI (`PairVecEnv`, `train_env --pairs`).
//!
//! Started afresh for each step, as before, eight threads took 2.7 to 7 ms
//! of a step to begin (`train_env --bench`, 2026-12-06), and each thread
//! stepped a fixed share of the pairs, so that every step waited for the
//! thread whose pairs happened to be slowest. Here the threads live as long
//! as the practice and take the next pair waiting, one at a time: a thread
//! done early goes on with another's pairs. Pairs handed in together can be
//! waited for together (`Pool::wait`), and two sets of pairs can be under
//! way at once, so that the threads step one set while the learner reads
//! what the other gave (`train.py --one-ai --groups`).
//!
//! Each pair is stepped on whichever thread takes it, on its own world, so
//! what it plays is the same to the last bit whatever the threads.
//!
//! Training only, never the app or the browser build, which have no threads.

use std::collections::VecDeque;
use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

use super::PhaseClock;

/// One item (a pair of fighters) with what it is to play next and what its
/// last step gave.
struct Slot<T, R> {
    item: T,
    actions: Vec<f32>,
    result: Option<thread::Result<R>>,
    /// The worker that stepped it last, and when that step began and ended,
    /// by the pool's clock (`Pool::time_by`).
    worker: usize,
    began: f64,
    ended: f64,
}

/// The items waiting to be stepped, in the order handed in, and which are
/// done.
struct Queue {
    waiting: VecDeque<usize>,
    done: Vec<bool>,
    quit: bool,
}

struct Shared<T, R> {
    slots: Vec<Mutex<Slot<T, R>>>,
    queue: Mutex<Queue>,
    /// Wakes workers when items are handed in, and the caller when an item
    /// is done.
    work: Condvar,
    finished: Condvar,
    play: fn(&mut T, &[f32]) -> R,
    clock: Mutex<Option<PhaseClock>>,
}

/// Items stepped by `play` on worker threads kept until the pool is dropped.
pub(super) struct Pool<T: Send + 'static, R: Send + 'static> {
    shared: Arc<Shared<T, R>>,
    workers: Vec<JoinHandle<()>>,
}

/// Locks a mutex whose holder may have panicked: the panic is handed on by
/// `Pool::wait`, and what it held is not used again.
fn lock<X>(mutex: &Mutex<X>) -> MutexGuard<'_, X> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl<T: Send + 'static, R: Send + 'static> Pool<T, R> {
    /// `items` stepped by `play` on `threads` threads (at least one, and
    /// no more than there are items).
    pub(super) fn new(items: Vec<T>, threads: usize, play: fn(&mut T, &[f32]) -> R) -> Self {
        let count = items.len();
        let shared = Arc::new(Shared {
            slots: items
                .into_iter()
                .map(|item| {
                    Mutex::new(Slot {
                        item,
                        actions: Vec::new(),
                        result: None,
                        worker: 0,
                        began: 0.0,
                        ended: 0.0,
                    })
                })
                .collect(),
            queue: Mutex::new(Queue {
                waiting: VecDeque::with_capacity(count),
                done: vec![true; count],
                quit: false,
            }),
            work: Condvar::new(),
            finished: Condvar::new(),
            play,
            clock: Mutex::new(None),
        });
        let workers = (0..threads.clamp(1, count.max(1)))
            .map(|worker| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("practice {worker}"))
                    .spawn(move || work(&shared, worker))
                    .expect("a practice thread")
            })
            .collect();
        Pool { shared, workers }
    }

    /// How many items it steps.
    pub(super) fn len(&self) -> usize {
        self.shared.slots.len()
    }

    /// How many threads step them.
    pub(super) fn threads(&self) -> usize {
        self.workers.len()
    }

    /// Times each item's steps by `clock` from now on (`None` stops it).
    pub(super) fn time_by(&self, clock: Option<PhaseClock>) {
        *lock(&self.shared.clock) = clock;
    }

    /// Hands items `range` in to be stepped, each with its `actions`, `each`
    /// numbers an item, one item's after another's. They must not be under
    /// way already.
    pub(super) fn start(&self, range: Range<usize>, actions: &[f32], each: usize) {
        {
            let queue = lock(&self.shared.queue);
            for index in range.clone() {
                assert!(queue.done[index], "item {index} handed in while under way");
            }
        }
        // Not under way, and not waiting until pushed below: no worker
        // touches these slots meanwhile.
        for (index, actions) in range.clone().zip(actions.chunks(each.max(1))) {
            let mut slot = lock(&self.shared.slots[index]);
            slot.actions.clear();
            slot.actions.extend_from_slice(actions);
            slot.result = None;
        }
        let mut queue = lock(&self.shared.queue);
        for index in range {
            queue.done[index] = false;
            queue.waiting.push_back(index);
        }
        drop(queue);
        self.shared.work.notify_all();
    }

    /// Waits until items `range` are stepped, and gives what each gave, in
    /// order, with the worker that stepped it and when that began and ended.
    /// Hands on a panic of the step.
    pub(super) fn wait(&self, range: Range<usize>) -> Vec<(R, usize, f64, f64)> {
        let mut queue = lock(&self.shared.queue);
        while !range.clone().all(|index| queue.done[index]) {
            queue = self
                .shared
                .finished
                .wait(queue)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(queue);
        range
            .map(|index| {
                let mut slot = lock(&self.shared.slots[index]);
                let result = slot
                    .result
                    .take()
                    .unwrap_or_else(|| panic!("item {index} was not handed in"));
                match result {
                    Ok(result) => (result, slot.worker, slot.began, slot.ended),
                    Err(panic) => panic::resume_unwind(panic),
                }
            })
            .collect()
    }

    /// Waits until no item is under way.
    pub(super) fn settle(&self) {
        let mut queue = lock(&self.shared.queue);
        while !queue.done.iter().all(|&done| done) {
            queue = self
                .shared
                .finished
                .wait(queue)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// `look` at item `index`, once no item is under way.
    pub(super) fn with<X>(&self, index: usize, look: impl FnOnce(&mut T) -> X) -> X {
        self.settle();
        look(&mut lock(&self.shared.slots[index]).item)
    }

    /// `look` at every item in turn, once no item is under way, collecting
    /// what each gives.
    pub(super) fn each<X>(&self, mut look: impl FnMut(&mut T) -> X) -> Vec<X> {
        self.settle();
        self.shared
            .slots
            .iter()
            .map(|slot| look(&mut lock(slot).item))
            .collect()
    }
}

/// A worker: steps the next item waiting until the pool is dropped.
fn work<T, R>(shared: &Shared<T, R>, worker: usize) {
    loop {
        let index = {
            let mut queue = lock(&shared.queue);
            loop {
                if queue.quit {
                    return;
                }
                if let Some(index) = queue.waiting.pop_front() {
                    break index;
                }
                queue = shared
                    .work
                    .wait(queue)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        let clock = *lock(&shared.clock);
        {
            let mut slot = lock(&shared.slots[index]);
            let slot = &mut *slot;
            slot.worker = worker;
            slot.began = clock.map_or(0.0, |clock| clock());
            let (item, actions) = (&mut slot.item, &slot.actions);
            slot.result = Some(panic::catch_unwind(AssertUnwindSafe(|| {
                (shared.play)(item, actions)
            })));
            slot.ended = clock.map_or(0.0, |clock| clock());
        }
        lock(&shared.queue).done[index] = true;
        shared.finished.notify_all();
    }
}

impl<T: Send + 'static, R: Send + 'static> Drop for Pool<T, R> {
    fn drop(&mut self) {
        lock(&self.shared.queue).quit = true;
        self.shared.work.notify_all();
        for worker in self.workers.drain(..) {
            // A worker's panic was handed on by `wait`.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(total: &mut f32, actions: &[f32]) -> f32 {
        for action in actions {
            *total += action;
        }
        *total
    }

    /// Items handed in together or in two sets give what each would alone,
    /// in order, whatever the threads.
    #[test]
    fn items_give_what_they_would_alone() {
        for threads in [1, 3, 8] {
            let pool = Pool::new(vec![0.0f32; 10], threads, add);
            let actions: Vec<f32> = (0..20).map(|n| n as f32).collect();
            pool.start(0..5, &actions[..10], 2);
            pool.start(5..10, &actions[10..], 2);
            let second: Vec<f32> = pool.wait(5..10).into_iter().map(|(r, ..)| r).collect();
            let first: Vec<f32> = pool.wait(0..5).into_iter().map(|(r, ..)| r).collect();
            assert_eq!(first, vec![1.0, 5.0, 9.0, 13.0, 17.0]);
            assert_eq!(second, vec![21.0, 25.0, 29.0, 33.0, 37.0]);
            pool.start(0..10, &actions, 2);
            let again: Vec<f32> = pool.wait(0..10).into_iter().map(|(r, ..)| r).collect();
            assert_eq!(again[0], 2.0);
            assert_eq!(pool.each(|total| *total)[9], 74.0);
        }
    }
}
