//! Fighters for a movement AI to learn on, played on all cores and talked to
//! over standard input and output by `tools/motion/train.py`
//! (`rp::training`).
//!
//!   train_env --envs N [--threads T] [--clips advance,retreat,bounce] [--assist A]
//!             [--width PX] [--set NAME=VALUE ...]
//!             [--random-starts] [--stray-limit METRES] [--start-at SECONDS]
//!             [--seed N] [--adaptive-starts] [--lookahead] [--stray-tighten-to METRES]
//!             [--loops] [--switch-every SECONDS] [--long-holds SHARE] [--max-try SECONDS]
//!             [--target] [--pushes SECONDS]
//!   train_env --pairs --envs N [--threads T] [--stray-limit METRES] [--max-try SECONDS]
//!             [--seed N] [--set NAME=VALUE ...] [--one-ai [--teacher FOLDER] [--last-action]]
//!             [--groups G] [--bench AIS [--bench-seconds S] [--bench-actions K] [--bench-noise X]]
//!   train_env --scoring [--threads T] [--clips ...] [--lookahead] [--set ...]
//!
//! `--clips` names the moves the fighters follow (`--clip` one), shared out
//! among them in turn; `--switch-every` changes each fighter's move among
//! them as a player would, every that many seconds on average (with
//! `--long-holds` that share of holds four times as long), so each
//! move's AI learns to take over from the others (`Practice::switch_every`);
//! `--loops` keeps a move that reaches the end of its held part going from
//! its nearest moment in it, as the playground does (`Clip::held`), and
//! `--max-try` ends such tries after that many seconds.
//!
//! `--scoring` plays one fighter from each start moment of each move, each
//! to the end of its move's held part or a fall, nothing changing its move
//! (`VecEnv::scoring`): `T` then says how each try went.
//!
//! `--target` has each punch aim at a place where another fighter's jaw
//! would be, which the fighters see (the header's `obs` grows by three) and
//! are rewarded for hitting (`Practice::target`).
//!
//! `--pushes` shoves each fighter's trunk at random moments that many
//! seconds apart on average, as landed punches do (`Practice::pushes`).
//!
//! `--pairs` has the fighters practise two by two against each other in the
//! game's own world (`PairVecEnv`, `src/simulation/pairs.rs`): N/2 pairs, each
//! fighter moved as the game moves the fighters the AI moves, its moves told
//! it by a player, taking the other's real punches; both see where the
//! other's jaw is, as `--target` has a punch see its target, and the moves
//! are those the game plays, whatever `--clips` says. A fall ends a try as a
//! failure; a knockout, `--stray-limit`, `--max-try`, or the world's sides
//! end it as a time limit does. `P` then says how the practice went since it
//! was last asked: its falls, knockouts, strays and punches landing on a
//! head, each a fighter-minute.
//!
//! `--one-ai` (with `--pairs`) has one AI for all of a fighter's moves learn
//! (`rp::training::MOVES`, `src/simulation/one_ai.rs`), never held to a
//! recording: it sees the fighter's own body, the move asked for, how long
//! ago the move began, and where the other's jaw is (`obs` in the header),
//! and its actions aim each joint anywhere in its range; there is no stray
//! limit. The header then says `amp=K blows=1`, and every `S` answer ends
//! with what each fighter did over its action for the judge of how a person
//! moves (N*K f32, `one_ai::amp_features`), then whether a blow landed by
//! it or on it lately, what it did then not to be judged (N u8,
//! `ai_fighters::BLOW_HOLD`); `A` gives the recordings' own (u32 count,
//! count*K f32, then count u8, each one's move by its place in `MOVES`).
//! `--teacher FOLDER` (a run's `ais/`, an AI for each move) has the
//! header say `labels=1`, and `R` and `S` end with what those AIs would do
//! for each fighter's next action, as the one AI's action (N*A f32,
//! `one_ai::teacher_action`), for the one AI to copy. `--last-action` has
//! the one AI also see the action it chose last, after all it sees
//! (`training::Practice::last_action`). `--critic-inputs` (with `--one-ai`)
//! ends what each fighter sees with numbers for the learner's critics
//! alone, the header saying how many (`critic=C`): the floor's push on its
//! feet and the other fighter's hips, fists, lean and move
//! (`training::Practice::critic_inputs`); the learner's actor reads all but
//! those last C. `--fight-on` has pairs fight on
//! after a fall, as the game does (`training::Practice::fight_on`).
//! `--blow-cost W` and `--effort-cost W` take what blows taken and the
//! muscles' work cost off each action's reward
//! (`training::Practice::blow_cost`, `effort_cost`); `--punch-effort-free S`
//! makes the work free for S seconds after a punch's key, and
//! `--hard-hit-pay W` pays a punch landing on the head up to W once more,
//! by how hard and how soon (`punch_effort_free`, `hard_hit_pay`).
//! `--landing-pay W` pays a punch by what it does: up to W, once, as it
//! lands on the head, by how hard and how soon, and part of that again as
//! its fist comes back to the guard; its fist coming to the jaw is paid only
//! while the punch goes out, and each action after as standing is
//! (`landing_pay`). `--force-rate-cost W` takes off each action's reward W
//! times how far the muscles changed how hard they are switched on over it,
//! by their strength, as building force fast costs a person energy
//! (`force_rate_cost`). `--target-pay W`, with `--set ai_targets=true`, pays
//! each action up to W for how near the fighter's fists, hips and chest are
//! to where its move list, a ghost of the hand-written moves told the same
//! keys, wants them, in place of what its move is for (`target_pay`,
//! `one_ai::target_share`); `--target-tail S` has that share of each place's
//! pay fall off slowly with its distance (`target_tail`), and `--target-hips
//! H` has the hips count H times their share (`target_hips`). `--target-help
//! W` has the move list help another pay instead: the holds paid by it, and
//! up to W an action for the hips near its own (`target_help`). `--hold-keys` has
//! the pairs' players press lean back, duck and block too (`hold_keys`).
//!
//! With `--pairs`, threads kept for the whole practice step the pairs, each
//! taking the next pair waiting (`practice_pool.rs`), and `--groups G` splits
//! the pairs into G groups that can be under way at once: `G` hands one
//! group's actions in and `W` waits for it (below), so that the threads
//! step one group while the learner reads what another gave and chooses its
//! next actions (`train.py --one-ai --groups`). Each pair plays the same to
//! the last bit whatever the threads or groups.
//!
//! `--bench AIS` plays the pairs with the AI in the folder `AIS` (a run's
//! `ais`) choosing every action, `--bench-noise X` added to each as practice
//! tries actions around the AI's own, in the `--groups` given, for
//! `--bench-seconds` (60), or until every fighter took `--bench-actions`
//! actions, and prints the samples a second, where the steps' time went
//! (each thread's busy time, the slowest pair's, the world steps a pair's
//! step played, tries started again; `RP_COUNT_ALLOCATIONS=1` adds the
//! allocations a world step makes), and a hash of what each fighter's
//! actions came to, which must come out the same for the same plays: run it
//! before and after a change to the pairs' stepping (`--bench-actions K`, the
//! hash then of each fighter's first K actions). Random actions cannot time
//! the practice: the fighters fall all the time.
//!
//! `--adaptive-starts` starts more tries just before where tries fail,
//! `--lookahead` lets the fighters see the target poses further ahead (the
//! header's `obs` grows), and `--stray-tighten-to` tightens the stray limit
//! toward that many metres as the move is learned (`Practice`).
//!
//! `--width` is how wide the fighters' world is, in pixels
//! (`TRAINING_WIDTH`, 5120, unless given; the game's is 1280).
//!
//! `--random-starts` starts each try at a moment of the recording chosen at
//! random, and `--stray-limit` ends a try once the hips are that far from
//! where the recording puts them (`Practice`); without them each try starts
//! at the recording's start and ends only at a fall or the end of the
//! move's held part. `--start-at` starts every try at that moment.
//!
//! `--set` changes the fighters' `Materials` as `strike_scenarios --set`
//! does, before they are built (`feet_grip_by_floor=false` to grip as the
//! game's fighters do, by the hold on their hips; `fighter_toes=false` for
//! the game's stiff feet, with two joints fewer to turn and four numbers
//! fewer to see, as the header says).
//!
//! It first writes one line, `rp_train obs=O act=A envs=N clips=a,b,c` (the
//! moves, in `Clip::ALL`'s order, that the clip numbers below index; with
//! `--pairs` also `groups=0,...,N`, where each group's fighters begin and
//! where the last ends), then answers commands, each one byte, with
//! little-endian numbers:
//!
//!   R            every fighter back to its start: N*O f32, what each sees,
//!                then N u8, the move each follows
//!   S + N*A f32  each fighter's action: N*O f32, what each sees for its next
//!                action (a fighter whose try ended has started again, and
//!                this is from its start; one whose move changed sees its new
//!                move); N*O f32, what each saw as its action ended, in the
//!                move that played it (`Stepped::seen_after`); N f32
//!                rewards; N u8 (0 going on, 1 fell, 2 time up, 3 strayed
//!                from the recording, 4 took no action: down or getting up,
//!                with `--fight-on`); N u8, the move each follows now
//!   B            the first fighter's bones: u32 count, then count*4 f32
//!                (each bone's ends, in body heights, facing +x)
//!   F            what the read-outs found over the first fighter's last
//!                episode that ended (`Env::last_report`: its feet on the
//!                floor, its joints at full strength, the world's sides):
//!                u32 byte count, then that many bytes of UTF-8 text, a line
//!                each
//!   P            how the practice stands (`VecEnv::practice_line`: the stray
//!                limit, each start moment's failure average): u32 byte
//!                count, then that many bytes of text
//!   M            the first fighter's move's start moments (`start_moments`):
//!                u32 byte count, then that many bytes of text, seconds apart
//!                by spaces
//!   T            how each fighter's last finished try went
//!                (`TryStats::line`): u32 byte count, then the text, a line a
//!                fighter
//!   G + u8 g + K*A f32  with `--pairs`, group g's K fighters' actions (the
//!                header's `groups=` says where each group's fighters
//!                begin, and where the last ends): its pairs are stepped
//!                while the next commands are read; nothing is answered.
//!                A group must be waited for before it is handed in again,
//!                and before `S` or `R`.
//!   W + u8 g     waits for group g and answers as `S` does, for its K
//!                fighters
//!   Q            quit

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use realistic_physics::play::Policy;
use realistic_physics::training::{
    ai_materials, amp_reference, Clip, Ended, PairVecEnv, Practice, Stepped, VecEnv, AMP_FEATURES,
    CRITIC_INPUTS, TRAINING_WIDTH,
};

/// The fighters the learner talks to: each practising alone, or two by two
/// against each other (`--pairs`).
enum Envs {
    Alone(Box<VecEnv>),
    Pairs(PairVecEnv),
}

impl Envs {
    fn len(&self) -> usize {
        match self {
            Envs::Alone(envs) => envs.len(),
            Envs::Pairs(envs) => envs.len(),
        }
    }

    fn observation_size(&self) -> usize {
        match self {
            Envs::Alone(envs) => envs.env(0).observation_size(),
            Envs::Pairs(envs) => envs.observation_size(),
        }
    }

    fn action_size(&self) -> usize {
        match self {
            Envs::Alone(envs) => envs.env(0).action_size(),
            Envs::Pairs(envs) => envs.action_size(),
        }
    }

    fn reset(&mut self) -> Vec<f32> {
        match self {
            Envs::Alone(envs) => envs.reset(),
            Envs::Pairs(envs) => envs.reset(),
        }
    }

    fn step(&mut self, actions: &[f32]) -> Stepped {
        match self {
            Envs::Alone(envs) => envs.step(actions),
            Envs::Pairs(envs) => envs.step(actions),
        }
    }

    fn clips(&self) -> Vec<Clip> {
        match self {
            Envs::Alone(envs) => envs.clips(),
            Envs::Pairs(envs) => envs.clips(),
        }
    }

    /// What the teachers would do for each fighter's action now
    /// (`--teacher`): empty without them.
    fn labels(&self) -> Vec<f32> {
        match self {
            Envs::Alone(_) => Vec::new(),
            Envs::Pairs(envs) => envs.labels(),
        }
    }

    fn bones(&self) -> Vec<[f32; 4]> {
        match self {
            Envs::Alone(envs) => envs.env(0).bones(),
            Envs::Pairs(envs) => envs.bones(),
        }
    }

    /// The read-outs of the first fighter's last episode: none for pairs.
    fn report(&self) -> String {
        match self {
            Envs::Alone(envs) => envs.env(0).last_report().join("\n"),
            Envs::Pairs(_) => String::new(),
        }
    }

    fn practice_line(&mut self) -> String {
        match self {
            Envs::Alone(envs) => envs.practice_line(),
            Envs::Pairs(envs) => envs.practice_line(),
        }
    }

    /// The first fighter's move's start moments: none for pairs.
    fn moments(&self) -> String {
        match self {
            Envs::Alone(envs) => {
                let moments: Vec<String> = envs
                    .env(0)
                    .start_moments()
                    .iter()
                    .map(|seconds| format!("{seconds:.4}"))
                    .collect();
                moments.join(" ")
            }
            Envs::Pairs(_) => String::new(),
        }
    }

    /// How each fighter's last finished try went: `none` each for pairs.
    fn tries(&self) -> String {
        match self {
            Envs::Alone(envs) => envs.try_lines().join("\n"),
            Envs::Pairs(envs) => vec!["none"; envs.len()].join("\n"),
        }
    }
}

fn floats(out: &mut impl Write, values: &[f32]) -> io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn clip_numbers(clips: &[Clip]) -> Vec<u8> {
    clips.iter().map(|clip| clip.index() as u8).collect()
}

fn text(out: &mut impl Write, text: &str) -> io::Result<()> {
    out.write_all(&(text.len() as u32).to_le_bytes())?;
    out.write_all(text.as_bytes())
}

/// The system's allocator, counting what is asked of it while `COUNTING` is
/// on (`--bench`): how many allocations of each size, by powers of 16 bytes
/// from 16 to 16 MB and above.
struct Counted;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static ALLOCATED: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            count(layout.size());
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            count(layout.size());
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            count(new_size);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn count(size: usize) {
    let mut class = 0;
    let mut limit = 16usize;
    while size > limit && class < 6 {
        limit *= 16;
        class += 1;
    }
    ALLOCATIONS[class].fetch_add(1, Ordering::Relaxed);
    ALLOCATED.fetch_add(size as u64, Ordering::Relaxed);
}

#[global_allocator]
static COUNTED: Counted = Counted;

/// Seconds since the first call, for timing the pairs' steps
/// (`PairVecEnv::time_steps`).
fn clock() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// FNV-1a over what a fighter's actions came to: the same number for the
/// same plays to the last bit.
#[derive(Clone, Copy)]
struct Hash(u64);

impl Hash {
    const START: Hash = Hash(0xcbf2_9ce4_8422_2325);

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn floats(&mut self, values: &[f32]) {
        for value in values {
            self.bytes(&value.to_le_bytes());
        }
    }
}

/// A fighter's own random numbers (xorshift), for the noise on its actions.
#[derive(Clone, Copy)]
struct Draws(u64);

impl Draws {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Box-Muller.
    fn gauss(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

/// Plays the pairs as training does, each fighter's actions chosen by the AI
/// in `folder` (a run's `ais`, its `free.bin`) on this thread, with `noise`
/// added to each before its tanh as practice tries actions around the AI's
/// own (0 for none), in `groups` sets of pairs under way at once as
/// `train.py --groups` plays them, for `seconds`, or until every fighter
/// has taken `most` actions, and prints how many samples a second the
/// engine gave, where its steps' time went (`StepTimes`), and a hash of what
/// each fighter's first `most` actions came to (what it saw, its rewards,
/// how its tries ended). The hash leaves out steps a fighter took no action
/// in, and each fighter's noise is drawn from its own numbers only for the
/// actions it takes, so it comes out the same for the same plays whatever
/// the threads, the groups, or how a stretch with both fighters down is cut
/// into steps (`train_env --bench`).
fn bench(
    envs: &mut PairVecEnv,
    folder: &Path,
    seconds: f64,
    most: usize,
    noise: f64,
    seed: u64,
    sets: &[std::ops::Range<usize>],
) {
    let file = folder.join("free.bin");
    let bytes = std::fs::read(&file).unwrap_or_else(|error| panic!("{}: {error}", file.display()));
    let policy = Policy::from_bytes(&bytes).unwrap_or_else(|error| panic!("{error}"));
    let size = envs.observation_size();
    let act = envs.action_size();
    let fighters = envs.len();
    let pairs = envs.pairs();
    let groups = sets.len();
    let mut draws: Vec<Draws> = (0..fighters as u64)
        .map(|fighter| Draws((seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(fighter + 1) | 1))
        .collect();
    let mut hashes = vec![Hash::START; fighters];
    let mut taken = vec![0usize; fighters];
    // What each fighter's actions were drawn from, before drawing, to take
    // back for a fighter that took no action.
    let mut drawn_from = draws.clone();
    let choose = |seen: &[f32], from: usize, draws: &mut [Draws]| -> Vec<f32> {
        let mut actions = Vec::with_capacity(seen.len() / size * act);
        for (at, sees) in seen.chunks(size).enumerate() {
            let fighter = from + at;
            for action in policy.act(&sees[..policy.inputs().min(sees.len())]) {
                let tried = if noise > 0.0 {
                    let wide = f64::from(action).clamp(-0.999_999, 0.999_999).atanh();
                    (wide + noise * draws[fighter].gauss()).tanh() as f32
                } else {
                    action
                };
                actions.push(tried);
            }
        }
        actions
    };
    let mut seen = envs.reset();
    clock();
    envs.time_steps(Some(clock));
    // Only the engine's steps counted, not the AI's choosing.
    let counting = std::env::var("RP_COUNT_ALLOCATIONS").is_ok();
    let (mut acting, mut stepping, mut steps, mut idle) = (0.0, 0.0, 0usize, 0usize);
    let began = Instant::now();
    COUNTING.store(counting, Ordering::Relaxed);
    for set in sets {
        let fighters = 2 * set.start..2 * set.end;
        let chose = Instant::now();
        drawn_from[fighters.clone()].copy_from_slice(&draws[fighters.clone()]);
        let actions = choose(
            &seen[fighters.start * size..fighters.end * size],
            fighters.start,
            &mut draws,
        );
        acting += chose.elapsed().as_secs_f64();
        envs.start(set.clone(), &actions);
    }
    'playing: loop {
        for set in sets {
            let fighters = 2 * set.start..2 * set.end;
            let waited = Instant::now();
            let stepped = envs.wait(set.clone());
            stepping += waited.elapsed().as_secs_f64();
            for (at, fighter) in fighters.clone().enumerate() {
                let acted = stepped.acted.get(at) != Some(&false);
                if !acted {
                    // Its noise was not used: drawn again for its next action.
                    draws[fighter] = drawn_from[fighter];
                    idle += 1;
                    continue;
                }
                if taken[fighter] >= most {
                    continue;
                }
                taken[fighter] += 1;
                let hash = &mut hashes[fighter];
                hash.floats(&stepped.seen[at * size..(at + 1) * size]);
                hash.floats(&stepped.seen_after[at * size..(at + 1) * size]);
                hash.floats(&stepped.rewards[at..=at]);
                hash.bytes(&[match stepped.ended[at] {
                    None => 0,
                    Some(Ended::Fell) => 1,
                    Some(Ended::TimeUp) => 2,
                    Some(Ended::Strayed) => 3,
                }]);
                hash.bytes(&clip_numbers(&stepped.clips[at..=at]));
                if !stepped.amp.is_empty() {
                    let amp = stepped.amp.len() / stepped.rewards.len();
                    hash.floats(&stepped.amp[at * amp..(at + 1) * amp]);
                }
            }
            seen[fighters.start * size..fighters.end * size].copy_from_slice(&stepped.seen);
            steps += set.len();
            if began.elapsed().as_secs_f64() >= seconds || taken.iter().all(|&count| count >= most)
            {
                break 'playing;
            }
            let chose = Instant::now();
            drawn_from[fighters.clone()].copy_from_slice(&draws[fighters.clone()]);
            let actions = choose(
                &seen[fighters.start * size..fighters.end * size],
                fighters.start,
                &mut draws,
            );
            acting += chose.elapsed().as_secs_f64();
            envs.start(set.clone(), &actions);
        }
    }
    COUNTING.store(false, Ordering::Relaxed);
    let wall = began.elapsed().as_secs_f64();
    // Every set waited for, so that nothing is under way as the pairs drop.
    let times = envs.step_times().clone();
    let per_step = |seconds: f64| 1000.0 * seconds / times.steps.max(1) as f64;
    // A step of every pair: `steps` counts pairs' steps.
    let samples = (2 * steps) as f64;
    println!(
        "bench: {fighters} fighters ({pairs} pairs, {groups} groups) on {} threads, {:.0} steps of all pairs in {wall:.1} s, the AI from {}, noise {noise}",
        times.threads,
        steps as f64 / pairs as f64,
        folder.display()
    );
    println!(
        "  samples a second: {:.0} all told (the AI choosing on this thread {:.1} ms a step of all pairs); {:.1}% of samples a fighter down or getting up",
        samples / wall,
        1000.0 * acting * pairs as f64 / steps.max(1) as f64,
        100.0 * idle as f64 / samples.max(1.0)
    );
    println!(
        "  a wait for a group: {:.1} ms from handing in; its busiest thread {:.1} ms, its threads on average {:.1} ms; its first pair begun after {:.2} ms",
        per_step(times.wall),
        per_step(times.busiest),
        per_step(times.busy / times.threads.max(1) as f64),
        per_step(times.first_began)
    );
    println!(
        "  the threads busy {:.0}% of the run; the engine's waits {:.1} s of it",
        100.0 * (times.pair_seconds) / (wall * times.threads.max(1) as f64),
        stepping
    );
    println!(
        "  a pair's step: {:.2} ms on average, {:.2} world steps; the slowest pair's {:.1} ms a wait; a world step of a pair {:.2} ms",
        1000.0 * times.pair_seconds / times.pair_steps.max(1) as f64,
        times.world_steps as f64 / times.pair_steps.max(1) as f64,
        per_step(times.slowest_pair),
        1000.0 * times.pair_seconds / times.world_steps.max(1) as f64
    );
    println!(
        "  pair-steps longer than an action: {} of {} ({:.2} world steps each), {:.1}% of the pairs' time; with neither fighter acting: {}",
        times.long_pair_steps,
        times.pair_steps,
        times.long_world_steps as f64 / times.long_pair_steps.max(1) as f64,
        100.0 * times.long_seconds / times.pair_seconds.max(1e-9),
        times.idle_pair_steps
    );
    println!(
        "  tries started again: {} ({:.2} ms each), {:.1}% of the pairs' time",
        times.resets,
        1000.0 * times.reset_seconds / times.resets.max(1) as f64,
        100.0 * times.reset_seconds / times.pair_seconds.max(1e-9)
    );
    if counting {
        let world_steps = times.world_steps.max(1) as f64;
        let classes = ["16 B", "256 B", "4 KB", "64 KB", "1 MB", "16 MB", "more"];
        let each: Vec<String> = ALLOCATIONS
            .iter()
            .zip(classes)
            .map(|(made, class)| {
                format!(
                    "{:.1} up to {class}",
                    made.load(Ordering::Relaxed) as f64 / world_steps
                )
            })
            .collect();
        println!(
            "  allocations a world step of a pair: {} ({:.0} KB in all)",
            each.join(", "),
            ALLOCATED.load(Ordering::Relaxed) as f64 / world_steps / 1024.0
        );
    }
    let least = taken.iter().copied().min().unwrap_or(0);
    let mut all = Hash::START;
    for hash in &hashes {
        all.bytes(&hash.0.to_le_bytes());
    }
    println!(
        "  what each fighter's first {} actions came to, hashed: {:016x}{}",
        least.min(most),
        all.0,
        if least < most && most != usize::MAX {
            format!(" (not every fighter took {most}: the fewest {least})")
        } else {
            String::new()
        }
    );
}

/// Little-endian `f32`s from their bytes.
fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// What `S` and `W` answer: what each fighter sees, saw as its action
/// ended, its reward, how its try went, and its move, then for the one AI
/// what it did for the judge and whether a blow landed lately, then what a
/// teacher would do.
fn answer(out: &mut impl Write, stepped: &Stepped, one_ai: bool, labelled: bool) -> io::Result<()> {
    floats(out, &stepped.seen)?;
    floats(out, &stepped.seen_after)?;
    floats(out, &stepped.rewards)?;
    let flags: Vec<u8> = stepped
        .ended
        .iter()
        .enumerate()
        .map(|(at, e)| match e {
            _ if stepped.acted.get(at) == Some(&false) => 4,
            None => 0,
            Some(Ended::Fell) => 1,
            Some(Ended::TimeUp) => 2,
            Some(Ended::Strayed) => 3,
        })
        .collect();
    out.write_all(&flags)?;
    out.write_all(&clip_numbers(&stepped.clips))?;
    if one_ai {
        floats(out, &stepped.amp)?;
        let blows: Vec<u8> = (0..stepped.rewards.len())
            .map(|at| u8::from(stepped.blows.get(at) == Some(&true)))
            .collect();
        out.write_all(&blows)?;
    }
    if labelled {
        floats(out, &stepped.labels)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let count: usize = value("--envs").and_then(|v| v.parse().ok()).unwrap_or(16);
    let threads: usize = value("--threads")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let clips: Vec<Clip> = value("--clips")
        .or_else(|| value("--clip"))
        .unwrap_or_else(|| "advance".to_string())
        .split(',')
        .map(|name| Clip::named(name).unwrap_or_else(|| panic!("no clip {name}")))
        .collect();
    let assist: f64 = value("--assist")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let settings: Vec<String> = args
        .windows(2)
        .filter(|pair| pair[0] == "--set")
        .map(|pair| pair[1].clone())
        .collect();
    let width: f64 = value("--width")
        .and_then(|v| v.parse().ok())
        .unwrap_or(TRAINING_WIDTH);

    let practice = Practice {
        random_starts: flag("--random-starts"),
        stray_limit: value("--stray-limit").and_then(|v| v.parse().ok()),
        start_at: value("--start-at").and_then(|v| v.parse().ok()),
        seed: value("--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        adaptive_starts: flag("--adaptive-starts"),
        lookahead: flag("--lookahead"),
        target: flag("--target"),
        pushes: value("--pushes").and_then(|v| v.parse().ok()),
        stray_tighten_to: value("--stray-tighten-to").and_then(|v| v.parse().ok()),
        loops: flag("--loops"),
        switch_every: value("--switch-every").and_then(|v| v.parse().ok()),
        max_try: value("--max-try").and_then(|v| v.parse().ok()),
        long_holds: value("--long-holds")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        last_action: flag("--last-action"),
        critic_inputs: flag("--critic-inputs"),
        fight_on: flag("--fight-on"),
        hold_keys: flag("--hold-keys"),
        blow_cost: value("--blow-cost")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        effort_cost: value("--effort-cost")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        punch_effort_free: value("--punch-effort-free")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        hard_hit_pay: value("--hard-hit-pay")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        landing_pay: value("--landing-pay")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        punch_effort_others: if flag("--punch-effort-others") {
            1.0
        } else {
            0.0
        },
        guard_cost: value("--guard-cost")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        target_pay: value("--target-pay")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        target_tail: value("--target-tail")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        target_hips: value("--target-hips")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        target_help: value("--target-help")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        unasked_punch_cost: value("--unasked-punch-cost")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        proper_punch_pay: value("--proper-punch-pay")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        force_rate_cost: value("--force-rate-cost")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        ..Practice::default()
    };

    let one_ai = flag("--one-ai");
    let teacher = value("--teacher");
    let mut envs = if flag("--pairs") {
        Envs::Pairs(
            PairVecEnv::new(
                count,
                threads,
                &settings,
                practice,
                one_ai,
                teacher.as_deref().map(std::path::Path::new),
            )
            .unwrap_or_else(|error| panic!("--teacher: {error}")),
        )
    } else if flag("--scoring") {
        Envs::Alone(Box::new(VecEnv::scoring(
            threads, &clips, assist, &settings, width, practice,
        )))
    } else {
        Envs::Alone(Box::new(VecEnv::new(
            count, threads, &clips, assist, &settings, width, practice,
        )))
    };
    // The sets of pairs that can be under way at once (`--groups`, `G` and
    // `W`): as near equal as may be, in order.
    let groups: usize = value("--groups").and_then(|v| v.parse().ok()).unwrap_or(1);
    let pair_count = envs.len() / 2;
    let groups = groups.clamp(1, pair_count.max(1));
    let sets: Vec<std::ops::Range<usize>> = (0..groups)
        .map(|group| group * pair_count / groups..(group + 1) * pair_count / groups)
        .collect();
    if let Some(folder) = value("--bench") {
        let Envs::Pairs(pairs) = &mut envs else {
            panic!("--bench plays --pairs");
        };
        let seconds = value("--bench-seconds")
            .and_then(|v| v.parse().ok())
            .unwrap_or(60.0);
        let most = value("--bench-actions")
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let noise = value("--bench-noise")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        bench(
            pairs,
            Path::new(&folder),
            seconds,
            most,
            noise,
            practice.seed,
            &sets,
        );
        return Ok(());
    }
    let count = envs.len();
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut out = BufWriter::new(io::stdout().lock());
    let names: Vec<&str> = Clip::ALL.iter().map(|clip| clip.name()).collect();
    // How many joints the AI turns: two more for a fighter whose feet bend
    // at their toes, as they do unless `--set fighter_toes=false`.
    let joints = envs.action_size();
    let labelled = one_ai && teacher.is_some();
    write!(
        out,
        "rp_train obs={} act={joints} envs={count} clips={}",
        envs.observation_size(),
        names.join(",")
    )?;
    if one_ai {
        write!(
            out,
            " amp={AMP_FEATURES} labels={} blows=1",
            u8::from(labelled)
        )?;
        if practice.critic_inputs {
            write!(out, " critic={CRITIC_INPUTS}")?;
        }
    }
    if matches!(envs, Envs::Pairs(_)) {
        // Where each group's fighters begin, and where the last ends.
        let bounds: Vec<String> = sets
            .iter()
            .map(|set| (2 * set.start).to_string())
            .chain(std::iter::once((2 * pair_count).to_string()))
            .collect();
        write!(out, " groups={}", bounds.join(","))?;
    }
    writeln!(out)?;
    out.flush()?;
    let mut command = [0u8; 1];
    let mut action_bytes = vec![0u8; count * joints * 4];
    loop {
        if input.read_exact(&mut command).is_err() {
            return Ok(());
        }
        let command_byte = command[0];
        match command_byte {
            b'R' => {
                floats(&mut out, &envs.reset())?;
                out.write_all(&clip_numbers(&envs.clips()))?;
                if labelled {
                    floats(&mut out, &envs.labels())?;
                }
            }
            b'S' => {
                input.read_exact(&mut action_bytes)?;
                let stepped = envs.step(&floats_of(&action_bytes));
                answer(&mut out, &stepped, one_ai, labelled)?;
            }
            b'G' | b'W' => {
                let Envs::Pairs(pairs) = &mut envs else {
                    panic!("groups are for --pairs");
                };
                input.read_exact(&mut command)?;
                let group = sets
                    .get(usize::from(command[0]))
                    .unwrap_or_else(|| panic!("no group {}", command[0]))
                    .clone();
                if command_byte == b'G' {
                    let mut bytes = vec![0u8; 2 * group.len() * joints * 4];
                    input.read_exact(&mut bytes)?;
                    pairs.start(group, &floats_of(&bytes));
                    // Nothing to answer: the threads step the group while
                    // the learner reads what another gave.
                    continue;
                }
                let stepped = pairs.wait(group);
                answer(&mut out, &stepped, one_ai, labelled)?;
            }
            b'A' => {
                let (features, moves) = amp_reference(&ai_materials(&settings));
                out.write_all(&(moves.len() as u32).to_le_bytes())?;
                floats(&mut out, &features)?;
                out.write_all(&moves)?;
            }
            b'B' => {
                let bones = envs.bones();
                out.write_all(&(bones.len() as u32).to_le_bytes())?;
                for bone in bones {
                    floats(&mut out, &bone)?;
                }
            }
            b'F' => text(&mut out, &envs.report())?,
            b'P' => text(&mut out, &envs.practice_line())?,
            b'M' => text(&mut out, &envs.moments())?,
            b'T' => text(&mut out, &envs.tries())?,
            b'Q' => return Ok(()),
            other => panic!("unknown command {other}"),
        }
        out.flush()?;
    }
}
