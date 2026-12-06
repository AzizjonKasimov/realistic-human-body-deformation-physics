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
//! (`training::Practice::last_action`). `--fight-on` has pairs fight on
//! after a fall, as the game does (`training::Practice::fight_on`).
//! `--blow-cost W` and `--effort-cost W` take what blows taken and the
//! muscles' work cost off each action's reward
//! (`training::Practice::blow_cost`, `effort_cost`); `--punch-effort-free S`
//! makes the work free for S seconds after a punch's key, and
//! `--hard-hit-pay W` pays a punch landing on the head up to W once more,
//! by how hard and how soon (`punch_effort_free`, `hard_hit_pay`).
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
//! moves, in `Clip::ALL`'s order, that the clip numbers below index), then
//! answers commands, each one byte, with little-endian numbers:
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
//!   Q            quit

use std::io::{self, BufWriter, Read, Write};

use realistic_physics::training::{
    ai_materials, amp_reference, Clip, Ended, PairVecEnv, Practice, Stepped, VecEnv, AMP_FEATURES,
    TRAINING_WIDTH,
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
        fight_on: flag("--fight-on"),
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
    }
    writeln!(out)?;
    out.flush()?;
    let mut command = [0u8; 1];
    let mut action_bytes = vec![0u8; count * joints * 4];
    loop {
        if input.read_exact(&mut command).is_err() {
            return Ok(());
        }
        match command[0] {
            b'R' => {
                floats(&mut out, &envs.reset())?;
                out.write_all(&clip_numbers(&envs.clips()))?;
                if labelled {
                    floats(&mut out, &envs.labels())?;
                }
            }
            b'S' => {
                input.read_exact(&mut action_bytes)?;
                let actions: Vec<f32> = action_bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let stepped = envs.step(&actions);
                floats(&mut out, &stepped.seen)?;
                floats(&mut out, &stepped.seen_after)?;
                floats(&mut out, &stepped.rewards)?;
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
                    floats(&mut out, &stepped.amp)?;
                    let blows: Vec<u8> = (0..stepped.rewards.len())
                        .map(|at| u8::from(stepped.blows.get(at) == Some(&true)))
                        .collect();
                    out.write_all(&blows)?;
                }
                if labelled {
                    floats(&mut out, &stepped.labels)?;
                }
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
