//! Fighters for a movement AI to learn on, played on all cores and talked to
//! over standard input and output by `tools/motion/train.py`
//! (`rp::training`).
//!
//!   train_env --envs N [--threads T] [--clip advance] [--assist A]
//!             [--set NAME=VALUE ...]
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
//!                f32 rewards, N u8 (0 going on, 1 fell, 2 time up)
//!   B            the first fighter's bones: u32 count, then count*4 f32
//!                (each bone's ends, in body heights, facing +x)
//!   F            what the first fighter's feet did on the floor over its
//!                last episode that ended, and how often its joints pulled
//!                at full strength: 14 f32 (`Feet::numbers`), then 17 f32
//!                (`Strength::numbers`)
//!   Q            quit

use std::io::{self, BufWriter, Read, Write};

use realistic_physics::training::{Clip, Ended, VecEnv, ACTION_SIZE, OBSERVATION_SIZE};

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

    let mut envs = VecEnv::new(count, threads, clip, assist, &settings);
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "rp_train obs={OBSERVATION_SIZE} act={ACTION_SIZE} envs={count}"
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
                floats(&mut out, &envs.env(0).last_feet().numbers())?;
                floats(&mut out, &envs.env(0).last_strength().numbers())?;
            }
            b'Q' => return Ok(()),
            other => panic!("unknown command {other}"),
        }
        out.flush()?;
    }
}
