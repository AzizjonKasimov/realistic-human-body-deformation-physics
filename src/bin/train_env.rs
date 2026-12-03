//! Fighters for a movement AI to learn on, played on all cores and talked to
//! over standard input and output by `tools/motion/train.py`
//! (`rp::training`).
//!
//!   train_env --envs N [--threads T] [--clip advance] [--assist A]
//!             [--width PX] [--set NAME=VALUE ...]
//!             [--random-starts] [--stray-limit METRES] [--start-at SECONDS]
//!             [--seed N] [--adaptive-starts] [--lookahead] [--stray-tighten-to METRES]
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
//! at the recording's start and ends only at a fall or its end.
//! `--start-at` starts every try at that moment of the recording, for
//! testing an AI from each start moment (`train.py --evaluate`).
//!
//! `--set` changes the fighters' `Materials` as `strike_scenarios --set`
//! does, before they are built (`feet_grip_by_floor=false` to grip as the
//! game's fighters do, by the hold on their hips).
//!
//! It first writes one line, `rp_train obs=O act=A envs=N`, then answers
//! commands, each one byte, with little-endian numbers:
//!
//!   R            every fighter back to its start: N*O f32, what each sees
//!   S + N*A f32  each fighter's action: N*O f32 (a fighter whose episode
//!                ended has started again, and this is from its start), N
//!                f32 rewards, N u8 (0 going on, 1 fell, 2 time up, 3
//!                strayed from the recording)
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
//!   M            the recording's start moments (`start_moments`): u32 byte
//!                count, then that many bytes of text, seconds apart by
//!                spaces
//!   Q            quit

use std::io::{self, BufWriter, Read, Write};

use realistic_physics::training::{Clip, Ended, Practice, VecEnv, ACTION_SIZE, TRAINING_WIDTH};

fn floats(out: &mut impl Write, values: &[f32]) -> io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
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
    let count: usize = value("--envs").and_then(|v| v.parse().ok()).unwrap_or(16);
    let threads: usize = value("--threads")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let clip = value("--clip")
        .map(|name| Clip::named(&name).unwrap_or_else(|| panic!("no clip {name}")))
        .unwrap_or(Clip::Advance);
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
        random_starts: args.iter().any(|a| a == "--random-starts"),
        stray_limit: value("--stray-limit").and_then(|v| v.parse().ok()),
        start_at: value("--start-at").and_then(|v| v.parse().ok()),
        seed: value("--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        adaptive_starts: args.iter().any(|a| a == "--adaptive-starts"),
        lookahead: args.iter().any(|a| a == "--lookahead"),
        stray_tighten_to: value("--stray-tighten-to").and_then(|v| v.parse().ok()),
    };

    let mut envs = VecEnv::new(count, threads, clip, assist, &settings, width, practice);
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "rp_train obs={} act={ACTION_SIZE} envs={count}",
        envs.env(0).observation_size()
    )?;
    out.flush()?;
    let mut command = [0u8; 1];
    let mut action_bytes = vec![0u8; count * ACTION_SIZE * 4];
    loop {
        if input.read_exact(&mut command).is_err() {
            return Ok(());
        }
        match command[0] {
            b'R' => {
                floats(&mut out, &envs.reset())?;
            }
            b'S' => {
                input.read_exact(&mut action_bytes)?;
                let actions: Vec<f32> = action_bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let (seen, rewards, ended) = envs.step(&actions);
                floats(&mut out, &seen)?;
                floats(&mut out, &rewards)?;
                let flags: Vec<u8> = ended
                    .iter()
                    .map(|e| match e {
                        None => 0,
                        Some(Ended::Fell) => 1,
                        Some(Ended::TimeUp) => 2,
                        Some(Ended::Strayed) => 3,
                    })
                    .collect();
                out.write_all(&flags)?;
            }
            b'B' => {
                let bones = envs.env(0).bones();
                out.write_all(&(bones.len() as u32).to_le_bytes())?;
                for bone in bones {
                    floats(&mut out, &bone)?;
                }
            }
            b'F' => {
                let text = envs.env(0).last_report().join("\n");
                out.write_all(&(text.len() as u32).to_le_bytes())?;
                out.write_all(text.as_bytes())?;
            }
            b'P' => {
                let text = envs.practice_line();
                out.write_all(&(text.len() as u32).to_le_bytes())?;
                out.write_all(text.as_bytes())?;
            }
            b'M' => {
                let moments: Vec<String> = envs
                    .env(0)
                    .start_moments()
                    .iter()
                    .map(|seconds| format!("{seconds:.4}"))
                    .collect();
                let text = moments.join(" ");
                out.write_all(&(text.len() as u32).to_le_bytes())?;
                out.write_all(text.as_bytes())?;
            }
            b'Q' => return Ok(()),
            other => panic!("unknown command {other}"),
        }
        out.flush()?;
    }
}
