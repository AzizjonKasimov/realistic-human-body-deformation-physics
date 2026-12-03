"""Train a movement AI for the side-view fighter, on the engine itself.

The engine plays many fighters at once on all cores (`src/bin/train_env.rs`,
`rp::training`); each fighter follows a recorded move (Ohio State's advance,
stepping forward in a fighting stance) while the AI adds a turn to each of
its 16 joints' aims 30 times a second, with the fighter's own hold on its
hips and its catching steps off, so what keeps it up is the AI's. The AI is
trained by PPO (Schulman et al. 2017), as DeepMimic's are (Peng et al.
2018), with the reward for following the recording that DeepMimic uses,
and practises as DeepMimic's do (`rp::training::Practice`): each try
starts at a random one of the recording's moments nearest the fighter's
stance and ends once the hips stray --stray-limit metres (0.5) from the
recording's; --plain-practice trains as the first runs did, every try from
the start, ended only by a fall. The newer practice from 2025 tracking work
is switched on by --adaptive-starts (more tries start just before where
tries fail, BeyondMimic), --lookahead (the AI sees the target poses 0.2,
0.5 and 1 s ahead, GMT) and --stray-tighten-to M (the stray limit starts at
--stray-limit and tightens toward M as few tries stray). This file's PPO
follows CleanRL's (Huang et al., MIT) in outline; --algo xqc trains with
XQC instead (`xqc.py`: off-policy, from far fewer samples, if its paper
holds for us).

  .venv_motion\\Scripts\\python.exe tools\\motion\\train.py --minutes 15 --out output\\movement_ai\\run1
      [--samples N] [--envs 32] [--threads 8] [--assist 0] [--set NAME=VALUE ...] [--width PX]
      [--stray-limit 0.5] [--plain-practice] [--adaptive-starts] [--lookahead] [--stray-tighten-to M]
      [--algo ppo|xqc] [--seed N] [--checkpoint-every SAMPLES] [--device cuda]
  ... train.py --benchmark            times the engine alone, random actions
  ... train.py --play RUN_DIR         plays the trained AI once from the start and films it
  ... train.py --evaluate RUN_DIR     plays it from every start moment and sums it up (evaluate.txt):
                                      how far it kept up, its falls, its feet's slip a metre walked
      (--checkpoint SAMPLES plays policy_<SAMPLES>.pt, saved by --checkpoint-every)

It writes, in --out: `log.csv` (one row per round of learning: samples so
far, how fast, reward, how long episodes lasted, how many ended in a fall
and how many strayed), `policy.pt`, and at the end `summary.txt`, which
says how long training at DeepMimic's sizes would take at the speed
measured. With random starts, episodes start part way through the
recording, so their lengths read shorter than a plain run's.

`--play` films the recording, the AI, and the fighter with no AI in rows
(`play.mp4`, `play.gif`, `play_sheet.jpg`) and writes `play.txt`: how far
each went forward, at the farthest and at the end, and what the engine's
read-outs found (`rp::training::report_lines`): what each foot did on the
floor (how far it slid while standing on it, and how hard the floor bore it
against the grip the engine gave it), how often each joint pulled with all
its muscles' strength and which way, and when the fighter met the world's
sides. `--set` changes the fighters' `Materials` and `--width` the world's
width (the films then carry them in their names): the fighters' feet grip
by how hard the floor bears them (`feet_grip_by_floor`), and `--set
feet_grip_by_floor=false` plays them gripping as the game's fighters do,
by the hold on their hips, which is off here, as runs trained before
2026-12-02 learned; their world is 16 m wide unless `--width` says
otherwise, and runs trained before 2026-12-02 learned in the game's, 1280
px, whose right side stood 1.9 m ahead of the fighter; the fighter stands
about the world's middle, where runs trained before 2026-12-03 stood 2.0 m
from its left side, as in the game's world; and the floor grips
with 0.9 of its push (`floor_grip`), where the runs before `floor09`
learned on 0.6 (`--set floor_grip=0.6` plays them as they learned).
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
EXE = REPO / "target" / "release" / ("train_env.exe" if sys.platform == "win32" else "train_env")
# What each clip shows, for the films (`rp::training::Clip`).
CLIP_NAMES = {"advance": "stepping forward", "retreat": "stepping back", "bounce": "bouncing in stance"}


class Engine:
    """The engine's fighters, over a pipe."""

    def __init__(
        self,
        envs: int,
        threads: int,
        clip: str,
        assist: float,
        settings=(),
        width=None,
        random_starts=False,
        stray_limit=None,
        start_at=None,
        seed=0,
        adaptive_starts=False,
        lookahead=False,
        stray_tighten_to=None,
    ):
        if not EXE.exists():
            sys.exit(f"build it first: cargo build --release --bin train_env ({EXE})")
        self.process = subprocess.Popen(
            [str(EXE), "--envs", str(envs), "--threads", str(threads), "--clip", clip, "--assist", str(assist)]
            + [part for setting in settings for part in ("--set", setting)]
            + (["--width", str(width)] if width else [])
            + (["--random-starts"] if random_starts else [])
            + (["--stray-limit", str(stray_limit)] if stray_limit else [])
            + (["--start-at", str(start_at)] if start_at is not None else [])
            + (["--seed", str(seed)] if seed else [])
            + (["--adaptive-starts"] if adaptive_starts else [])
            + (["--lookahead"] if lookahead else [])
            + (["--stray-tighten-to", str(stray_tighten_to)] if stray_tighten_to else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        header = self.process.stdout.readline().decode().split()
        sizes = dict(part.split("=") for part in header[1:])
        self.obs, self.act, self.envs = int(sizes["obs"]), int(sizes["act"]), int(sizes["envs"])

    def _read(self, count: int, dtype) -> np.ndarray:
        size = np.dtype(dtype).itemsize * count
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("the engine stopped")
        return np.frombuffer(data, dtype=dtype)

    def reset(self) -> np.ndarray:
        self.process.stdin.write(b"R")
        self.process.stdin.flush()
        return self._read(self.envs * self.obs, "<f4").reshape(self.envs, self.obs)

    def step(self, actions: np.ndarray):
        self.process.stdin.write(b"S" + np.ascontiguousarray(actions, dtype="<f4").tobytes())
        self.process.stdin.flush()
        seen = self._read(self.envs * self.obs, "<f4").reshape(self.envs, self.obs)
        rewards = self._read(self.envs, "<f4")
        ended = self._read(self.envs, "u1")
        return seen, rewards, ended

    def bones(self) -> np.ndarray:
        self.process.stdin.write(b"B")
        self.process.stdin.flush()
        count = int(self._read(1, "<u4")[0])
        return self._read(count * 4, "<f4").reshape(count, 4)

    def report(self) -> list:
        """What the engine's read-outs found over the first fighter's last
        episode that ended (`rp::training::report_lines`): each foot on the
        floor, the joints at full strength, the world's sides; a line each."""
        self.process.stdin.write(b"F")
        self.process.stdin.flush()
        return self._text().splitlines()

    def moments(self) -> list:
        """The recording's start moments, in seconds (`start_moments`)."""
        self.process.stdin.write(b"M")
        self.process.stdin.flush()
        return [float(part) for part in self._text().split()]

    def practice_line(self) -> str:
        """How the practice stands: the stray limit and each start moment's
        failure average (`VecEnv::practice_line`)."""
        self.process.stdin.write(b"P")
        self.process.stdin.flush()
        return self._text()

    def _text(self) -> str:
        size = int(self._read(1, "<u4")[0])
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("the engine stopped")
        return data.decode("utf-8")

    def close(self):
        try:
            self.process.stdin.write(b"Q")
            self.process.stdin.flush()
        except OSError:
            pass
        self.process.wait(timeout=30)


class Normalizer:
    """Running mean and spread of what the AI sees, to scale it."""

    def __init__(self, size: int):
        self.mean = np.zeros(size)
        self.var = np.ones(size)
        self.count = 1e-4

    def update(self, batch: np.ndarray):
        mean, var, count = batch.mean(0), batch.var(0), len(batch)
        delta = mean - self.mean
        total = self.count + count
        self.mean += delta * count / total
        self.var = (self.var * self.count + var * count + delta**2 * self.count * count / total) / total
        self.count = total

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return np.clip((batch - self.mean) / np.sqrt(self.var + 1e-8), -10, 10)


class ActorCritic(nn.Module):
    def __init__(self, obs: int, act: int):
        super().__init__()

        def body(out: int, gain: float):
            layers = [nn.Linear(obs, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, out)]
            nn.init.orthogonal_(layers[-1].weight, gain)
            nn.init.zeros_(layers[-1].bias)
            return nn.Sequential(*layers)

        self.actor = body(act, 0.01)
        self.critic = body(1, 1.0)
        self.log_std = nn.Parameter(torch.full((act,), -1.2))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def practice_of(args) -> dict:
    """Each try starts at a random moment of the recording and ends once the
    hips stray from it (`rp::training::Practice`), unless --plain-practice;
    --seed picks which random moments. --adaptive-starts, --lookahead and
    --stray-tighten-to add the newer practice."""
    practice = {} if args.plain_practice else {"random_starts": True, "stray_limit": args.stray_limit}
    return {
        **practice,
        "seed": args.seed,
        "adaptive_starts": args.adaptive_starts,
        "lookahead": args.lookahead,
        "stray_tighten_to": args.stray_tighten_to,
    }


def save_checkpoint(args, samples: int, done_before: int, payload: dict) -> int:
    """Saves `policy_<samples>.pt` each time training passes a multiple of
    --checkpoint-every, so runs can be compared at equal samples; returns
    the last multiple passed."""
    if not args.checkpoint_every:
        return done_before
    passed = samples // args.checkpoint_every * args.checkpoint_every
    if passed > done_before:
        torch.save(payload, args.out / f"policy_{passed}.pt")
        return passed
    return done_before


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.algo == "xqc":
        return train_xqc(args)
    device = torch.device(args.device)
    engine = Engine(args.envs, args.threads, args.clip, args.assist, args.set, args.width, **practice_of(args))
    model = ActorCritic(engine.obs, engine.act).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    norm = Normalizer(engine.obs)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(
        ["round", "samples", "minutes", "samples_per_s", "engine_share", "reward_per_step", "episode_seconds", "fell_share", "episodes", "strayed_share", "practice"]
    )

    n, horizon = engine.envs, args.horizon
    obs_raw = engine.reset()
    norm.update(obs_raw)
    started = time.time()
    samples, round_, checkpointed = 0, 0, 0
    episode_steps = np.zeros(n)
    finished_lengths, finished_fell = [], []
    engine_seconds = 0.0
    # Until the samples asked for, so that two runs compare alike whatever
    # else the PC is doing, or else for the minutes asked for.
    while (samples < args.samples) if args.samples else (time.time() - started < args.minutes * 60):
        round_ += 1
        buf_obs = np.zeros((horizon, n, engine.obs), np.float32)
        buf_act = np.zeros((horizon, n, engine.act), np.float32)
        buf_logp = np.zeros((horizon, n), np.float32)
        buf_rew = np.zeros((horizon, n), np.float32)
        buf_done = np.zeros((horizon, n), np.float32)
        buf_val = np.zeros((horizon, n), np.float32)
        round_lengths, round_fell, round_strayed = [], [], []
        for t in range(horizon):
            obs = norm(obs_raw).astype(np.float32)
            with torch.no_grad():
                o = torch.as_tensor(obs, device=device)
                dist = model.dist(o)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
                value = model.value(o)
            act = action.cpu().numpy()
            tick = time.time()
            next_raw, reward, ended = engine.step(np.clip(act, -1, 1))
            engine_seconds += time.time() - tick
            buf_obs[t], buf_act[t] = obs, act
            buf_logp[t], buf_val[t] = logp.cpu().numpy(), value.cpu().numpy()
            buf_rew[t], buf_done[t] = reward, (ended > 0)
            episode_steps += 1
            for i in np.nonzero(ended)[0]:
                round_lengths.append(episode_steps[i] / 30.0)
                round_fell.append(ended[i] == 1)
                round_strayed.append(ended[i] == 3)
                episode_steps[i] = 0
            obs_raw = next_raw
            norm.update(obs_raw)
        samples += horizon * n
        # How good each moment was, looking ahead (GAE, Schulman et al. 2016).
        with torch.no_grad():
            last_value = model.value(torch.as_tensor(norm(obs_raw).astype(np.float32), device=device)).cpu().numpy()
        advantages = np.zeros_like(buf_rew)
        running = np.zeros(n, np.float32)
        for t in reversed(range(horizon)):
            next_value = last_value if t == horizon - 1 else buf_val[t + 1]
            alive = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma * next_value * alive - buf_val[t]
            running = delta + args.gamma * args.lam * alive * running
            advantages[t] = running
        returns = advantages + buf_val
        flat = lambda a: torch.as_tensor(a.reshape(horizon * n, *a.shape[2:]), device=device)
        b_obs, b_act, b_logp = flat(buf_obs), flat(buf_act), flat(buf_logp)
        b_adv, b_ret = flat(advantages), flat(returns)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        size = horizon * n
        for _ in range(args.epochs):
            order = torch.randperm(size, device=device)
            for start in range(0, size, args.minibatch):
                idx = order[start : start + args.minibatch]
                dist = model.dist(b_obs[idx])
                logp = dist.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                adv = b_adv[idx]
                policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)).mean()
                value_loss = 0.5 * ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
                loss = policy_loss + 0.5 * value_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        finished_lengths += round_lengths
        finished_fell += round_fell
        minutes = (time.time() - started) / 60
        rate = samples / (time.time() - started)
        row = [
            round_,
            samples,
            round(minutes, 2),
            round(rate),
            round(engine_seconds / (time.time() - started), 2),
            round(float(buf_rew.mean()), 4),
            round(float(np.mean(round_lengths)), 2) if round_lengths else "",
            round(float(np.mean(round_fell)), 2) if round_fell else "",
            len(round_lengths),
            round(float(np.mean(round_strayed)), 2) if round_strayed else "",
            engine.practice_line() if args.adaptive_starts or args.stray_tighten_to else "",
        ]
        writer.writerow(row)
        log.flush()
        if round_ % 5 == 1:
            print(
                f"round {round_}: {samples:,} samples in {minutes:.1f} min ({rate:.0f}/s), "
                f"reward {row[5]}, episodes last {row[6]} s, {row[7]} fell, {row[9]} strayed",
                flush=True,
            )
        payload = {
            "algo": "ppo",
            "model": model.state_dict(),
            "mean": norm.mean,
            "var": norm.var,
            "obs": engine.obs,
            "act": engine.act,
            "minutes": minutes,
            "settings": list(args.set),
            "width": args.width,
            "practice": practice_of(args),
        }
        torch.save(payload, args.out / "policy.pt")
        checkpointed = save_checkpoint(args, samples, checkpointed, payload)
    engine.close()
    log.close()
    write_summary(args, samples, time.time() - started, engine_seconds)


def write_summary(args, samples: int, spent: float, engine_seconds: float, extra: str = "") -> None:
    """`summary.txt`: how fast training went, and what it would cost at
    DeepMimic's sizes at that speed."""
    rate = samples / spent
    lines = [
        f"Trained {samples:,} samples in {spent / 60:.1f} minutes with {args.algo.upper()}, seed {args.seed}: "
        f"{rate:.0f} samples a second ({args.envs} fighters, {args.threads} threads; the engine took "
        f"{engine_seconds / spent:.0%} of the time){extra}.",
        f"At that speed: 2 million samples take {2e6 / rate / 60:.0f} minutes, 10 million {1e7 / rate / 3600:.1f} hours, "
        f"60 million (DeepMimic's budget for one skill) {6e7 / rate / 3600:.1f} hours.",
        f"Settings: {', '.join(args.set) if args.set else 'none changed'}; "
        f"world {args.width or 'the training width'} px wide; "
        + (
            "every try from the recording's start, ended only by a fall."
            if args.plain_practice
            else f"tries from random start moments, ended {args.stray_limit} m from the recording's hips."
        ),
    ]
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def train_xqc(args):
    """Trains with XQC (`xqc.py`) instead of PPO: off-policy, two updates a
    sample, so far fewer samples may do, each costing more of the GPU."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import xqc

    device = torch.device(args.device)
    engine = Engine(args.envs, args.threads, args.clip, args.assist, args.set, args.width, **practice_of(args))
    # XQC's discount for episodes of T steps: 1 - 5 / T, clipped to 0.95-0.995.
    steps = len(recorded_joints(args.clip))
    gamma = float(np.clip(1.0 - 5.0 / steps, 0.95, 0.995))
    budget = args.samples or 1_000_000
    learner = xqc.XQC(engine.obs, engine.act, gamma, min(budget, 1_000_000), device)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(
        ["round", "samples", "minutes", "samples_per_s", "engine_share", "reward_per_step", "episode_seconds", "fell_share", "episodes", "strayed_share", "updates_per_s", "practice"]
    )
    n = engine.envs
    obs = engine.reset()
    started = time.time()
    samples, round_, checkpointed = 0, 0, 0
    engine_seconds, learn_seconds = 0.0, 0.0
    episode_steps = np.zeros(n)
    window_rewards, lengths, fell, strayed = [], [], [], []
    per_round = args.horizon * n

    def save(minutes: float, checkpointed: int) -> int:
        payload = {
            "algo": "xqc",
            **learner.state(),
            "obs": engine.obs,
            "act": engine.act,
            "minutes": minutes,
            "settings": list(args.set),
            "width": args.width,
            "practice": practice_of(args),
            "gamma": gamma,
        }
        torch.save(payload, args.out / "policy.pt")
        return save_checkpoint(args, samples, checkpointed, payload)

    while (samples < args.samples) if args.samples else (time.time() - started < args.minutes * 60):
        if samples < xqc.WARMUP:
            action = np.random.uniform(-1.0, 1.0, (n, engine.act)).astype(np.float32)
        else:
            action = learner.act(obs)
        # The updates are queued on the GPU before the engine steps, from
        # what is stored so far, so that the GPU learns while the CPU
        # simulates (the next action waits for them): one after the other,
        # a step of 32 fighters took the engine's 46 ms and the GPU's 141.
        if samples >= xqc.WARMUP:
            tick = time.time()
            for _ in range(xqc.UPDATES_PER_SAMPLE * n):
                learner.update()
            learn_seconds += time.time() - tick
        tick = time.time()
        next_obs, reward, ended = engine.step(np.clip(action, -1, 1))
        engine_seconds += time.time() - tick
        # Every ending is an end: a fall, straying, or the recording run out.
        learner.store(obs, action, reward, next_obs, (ended > 0).astype(np.float32))
        obs = next_obs
        samples += n
        window_rewards.append(float(np.mean(reward)))
        episode_steps += 1
        for i in np.nonzero(ended)[0]:
            lengths.append(episode_steps[i] / 30.0)
            fell.append(ended[i] == 1)
            strayed.append(ended[i] == 3)
            episode_steps[i] = 0
        if samples // per_round > round_:
            round_ = samples // per_round
            spent = time.time() - started
            minutes = spent / 60
            row = [
                round_,
                samples,
                round(minutes, 2),
                round(samples / spent),
                round(engine_seconds / spent, 2),
                round(float(np.mean(window_rewards)), 4),
                round(float(np.mean(lengths)), 2) if lengths else "",
                round(float(np.mean(fell)), 2) if fell else "",
                len(lengths),
                round(float(np.mean(strayed)), 2) if strayed else "",
                round(learner.updates / spent),
                engine.practice_line() if args.adaptive_starts or args.stray_tighten_to else "",
            ]
            writer.writerow(row)
            log.flush()
            if round_ % 5 == 1:
                print(
                    f"round {round_}: {samples:,} samples in {minutes:.1f} min ({row[3]}/s, {row[10]} updates/s), "
                    f"reward {row[5]}, episodes last {row[6]} s, {row[7]} fell, {row[9]} strayed",
                    flush=True,
                )
            window_rewards, lengths, fell, strayed = [], [], [], []
            checkpointed = save(minutes, checkpointed)
    engine.close()
    log.close()
    spent = time.time() - started
    save(spent / 60, checkpointed)
    write_summary(
        args,
        samples,
        spent,
        engine_seconds,
        f"; {learner.updates:,} updates, {learner.updates / spent:.0f} a second of the run "
        f"(queuing them took {learn_seconds / spent:.0%} of it; the GPU works them while the engine steps)",
    )


def benchmark(args):
    for envs in (8, 16, 32):
        engine = Engine(envs, args.threads, args.clip, args.assist, args.set, args.width)
        engine.reset()
        rng = np.random.default_rng(1)
        steps = 30
        tick = time.time()
        for _ in range(steps):
            engine.step(rng.normal(0, 0.3, (envs, engine.act)).astype(np.float32))
        spent = time.time() - tick
        engine.close()
        print(f"{envs} fighters on {args.threads} threads: {envs * steps / spent:.0f} samples a second ({spent / steps * 1000:.0f} ms a step of all)")


def run_episode(engine, choose):
    """One episode on a one-fighter engine: the bones each thirtieth of a
    second, the reward a step, and how it ended."""
    obs = engine.reset()
    frames, rewards = [], []
    while True:
        frames.append(engine.bones())
        obs, reward, ended = engine.step(np.clip(choose(obs), -1, 1))
        rewards.append(float(reward[0]))
        if ended[0]:
            how = {1: "fell", 3: "strayed from the recording"}.get(int(ended[0]), "stayed up to the end")
            return frames, float(np.mean(rewards)), how


def recorded_joints(clip: str):
    """The recording the AI follows, as stick-figure lines each thirtieth of a
    second, in the fighter's own body heights."""
    path = REPO / "src" / "recorded" / f"{clip}.csv"
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    header = lines[0].split(",")
    data = np.array([[float(v) for v in l.split(",")] for l in lines[1:]])
    # A point missing from some frames takes its last value seen, or, before
    # its first, that first one, as the engine's reader does
    # (`Recording::parse`): ACCAD's retreat and bounce begin with markers
    # missing.
    for column in data.T:
        seen = np.isfinite(column)
        if seen.any() and not seen.all():
            last = np.where(seen, np.arange(len(column)), 0)
            np.maximum.accumulate(last, out=last)
            column[:] = column[last]
            first = int(np.argmax(seen))
            column[:first] = column[first]
    col = {name: i for i, name in enumerate(header)}
    links = [("head", "neck")] + [
        (f"{s}_{a}", f"{s}_{b}")
        for s in ("lead", "rear")
        for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "knuckles"), ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("heel", "ball"), ("ankle", "ball"))
    ] + [("neck", "lead_shoulder"), ("neck", "rear_shoulder"), ("neck", "lead_hip"), ("neck", "rear_hip")]
    out = []
    for t in np.arange(0, data[-1, 0], 1 / 30):
        row = np.array([np.interp(t, data[:, 0], data[:, j]) for j in range(data.shape[1])])
        out.append([(row[col[a + "_x"]], row[col[a + "_y"]], row[col[b + "_x"]], row[col[b + "_y"]]) for a, b in links])
    return out


def load_policy(run: Path, checkpoint=None):
    """A trained AI from RUN's policy.pt (or `policy_<checkpoint>.pt`), as a
    function from what it sees to its action (its mean, without
    exploration's noise), and what was saved with it."""
    name = f"policy_{checkpoint}.pt" if checkpoint else "policy.pt"
    saved = torch.load(run / name, map_location="cpu", weights_only=False)
    if saved.get("algo") == "xqc":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import xqc

        actor = xqc.Actor(saved["obs"], saved["act"])
        actor.load_state_dict(saved["actor"])
        actor.eval()

        def trained(obs):
            # A copy: what the engine sends arrives read-only, which PyTorch
            # warns of.
            with torch.no_grad():
                return actor.deterministic(torch.as_tensor(np.array(obs, np.float32))).numpy()

        return trained, saved
    model = ActorCritic(saved["obs"], saved["act"])
    model.load_state_dict(saved["model"])
    norm = Normalizer(saved["obs"])
    norm.mean, norm.var = saved["mean"], saved["var"]

    def trained(obs):
        with torch.no_grad():
            return model.actor(torch.as_tensor(norm(obs).astype(np.float32))).numpy()

    return trained, saved


def bones_middle(bones) -> float:
    """Where a body is across, in body heights: its bones' middles."""
    bones = np.asarray(bones)
    return float(np.mean((bones[:, 0] + bones[:, 2]) / 2))


def evaluate(args):
    """Plays a trained AI once from each of the recording's start moments,
    without exploration's noise, and says how far it kept up with the
    recording, how often it fell, and how much its feet slipped under the
    body's weight: one walk from the start is a shaky measure of an AI
    (two runs whose training went alike round for round walked 3.21 and
    0.89 m from it)."""
    run = Path(args.evaluate)
    trained, saved = load_policy(run, args.checkpoint)
    # The AI sees as far ahead as it learned to.
    lookahead = bool((saved.get("practice") or {}).get("lookahead"))
    probe = Engine(1, 1, args.clip, args.assist, args.set, args.width, lookahead=lookahead)
    moments = probe.moments()
    probe.close()
    recorded = recorded_joints(args.clip)
    lines, kept, fell, slipped, walked, scores = [], [], 0, 0.0, 0.0, []
    for start in moments:
        engine = Engine(1, 1, args.clip, args.assist, args.set, args.width, start_at=start, lookahead=lookahead)
        frames, reward, how = run_episode(engine, trained)
        report = engine.report()
        engine.close()
        first = min(int(round(start * 30)), len(recorded) - 1)
        to_end = (bones_middle(recorded[-1]) - bones_middle(recorded[first])) * 1.75
        went = (bones_middle(frames[-1]) - bones_middle(frames[0])) * 1.75
        slip = sum(float(cm) for cm in re.findall(r"\(([\d.]+) cm of it bearing", "\n".join(report)))
        # How far it kept up, forward or back, for a move that travels; a
        # move in place (the bounce) has no way to keep up along.
        moves = abs(to_end) >= 0.25
        if moves:
            kept.append(went / to_end)
        fell += how == "fell"
        slipped += slip
        walked += abs(went)
        scores.append(reward)
        lines.append(
            f"from {start:4.2f} s: {how} after {len(frames) / 30:.1f} s, tracking score {reward:.3f} a step, "
            f"went {went:+.2f} m of the recording's {to_end:+.2f} m to its end"
            + (f" ({kept[-1]:.0%})" if moves else "")
            + f", feet slipped {slip:.0f} cm under the body's weight"
        )
    lines.append(
        f"over {len(moments)} starts: tracking score {np.mean(scores):.3f} a step, "
        + (f"kept up {np.mean(kept):.0%} of the way on average, " if kept else "")
        + f"fell {fell} times, feet slipped {slipped:.0f} cm under the body's weight in all"
        + (f", {slipped / walked:.0f} a metre walked" if walked >= 1.0 else "")
    )
    stem = (
        "evaluate"
        + (f"_{args.checkpoint}" if args.checkpoint else "")
        + "".join("_" + setting.replace("=", "-") for setting in args.set)
    )
    (run / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def play(args):
    import cv2

    run = Path(args.play)
    trained, saved = load_policy(run, args.checkpoint)

    lookahead = bool((saved.get("practice") or {}).get("lookahead"))
    engine = Engine(1, 1, args.clip, args.assist, args.set, args.width, lookahead=lookahead)
    ai_frames, ai_reward, ai_how = run_episode(engine, trained)
    ai_feet = engine.report()
    plain_frames, plain_reward, plain_how = run_episode(engine, lambda obs: np.zeros((1, engine.act), np.float32))
    plain_feet = engine.report()
    engine.close()
    recorded = recorded_joints(args.clip)

    from PIL import Image

    # How long it trained: saved with the policy, or read from the summary
    # of a run saved before that.
    minutes = saved.get("minutes")
    if minutes is None and (run / "summary.txt").exists():
        found = re.search(r"in ([\d.]+) minutes", (run / "summary.txt").read_text())
        minutes = float(found.group(1)) if found else None
    trained_label = f"The AI after {minutes:.0f} minutes of training" if minutes else "The trained AI"
    played_with = list(args.set) + ([f"width={args.width:g}"] if args.width else [])
    if played_with:
        trained_label += f" ({', '.join(played_with)})"
    # Played with other settings or another world's width, its films and
    # report get names of their own, beside the ones played as trained.
    stem = "play" + "".join("_" + setting.replace("=", "-") for setting in played_with)

    # One row each, as wide as the move travels, all at one scale with the
    # same floor marks, so how far each gets is plain to see.
    width, row, scale = 1080, 250, 190.0
    # Where the start stands across the film: so that the recording, forward
    # or back, stays in the picture (60 px in from the left for a move forward).
    leftmost = min(min(ax, bx) for bones in recorded for ax, _, bx, _ in bones)
    origin = 60 - min(leftmost, 0.0) * scale
    rows = [
        (f"The recording (Ohio State, {CLIP_NAMES.get(args.clip, args.clip)})", recorded, (120, 200, 255)),
        (trained_label, ai_frames, (200, 170, 120)),
        ("No AI (the same fighter, the same recording)", plain_frames, (150, 150, 150)),
    ]
    count = max(len(f) for _, f, _ in rows)
    video = cv2.VideoWriter(str(run / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, row * 3))
    stills, gif = [], []
    for k in range(count):
        image = np.full((row * 3, width, 3), 24, np.uint8)
        for r, (label, frames, color) in enumerate(rows):
            top, floor = r * row, r * row + row - 18
            cv2.line(image, (0, floor), (width, floor), (70, 70, 70), 1)
            for metre in range(-6, 7):
                x = int(origin + metre / 1.75 * scale)
                cv2.line(image, (x, floor), (x, floor + 6), (90, 90, 90), 1)
            cv2.putText(image, label, (8, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            for ax, ay, bx, by in frames[min(k, len(frames) - 1)]:
                a = (int(origin + ax * scale), int(floor - ay * scale))
                b = (int(origin + bx * scale), int(floor - by * scale))
                cv2.line(image, a, b, color, 3, cv2.LINE_AA)
        cv2.putText(image, f"{k / 30:.1f} s", (width - 70, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        video.write(image)
        if k % 2 == 0:
            gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(image, (width // 2, row * 3 // 2)), cv2.COLOR_BGR2RGB)))
        if k % 30 == 0:
            stills.append(image)
    video.release()
    gif[0].save(run / f"{stem}.gif", save_all=True, append_images=gif[1:], duration=67, loop=0)
    cv2.imwrite(str(run / f"{stem}_sheet.jpg"), np.vstack(stills[:7]), [cv2.IMWRITE_JPEG_QUALITY, 80])

    def travelled(frames):
        """How far forward the body went, in metres, by its bones' middles:
        at the farthest it got, when, and at the end."""
        middle = lambda bones: float(np.mean((np.asarray(bones)[:, 0] + np.asarray(bones)[:, 2]) / 2))
        gone = [(middle(bones) - middle(frames[0])) * 1.75 for bones in frames]
        farthest = int(np.argmax(gone))
        return f"went {gone[farthest]:.2f} m forward at the farthest ({farthest / 30:.1f} s), {gone[-1]:.2f} m at the end"

    report = [f"the recording {travelled(recorded)} ({len(recorded) / 30:.1f} s)"]
    report += [f"AI: {len(ai_frames) / 30:.1f} s, {ai_how}, reward {ai_reward:.3f} a step, {travelled(ai_frames)}"]
    report += [f"  {line}" for line in ai_feet]
    report += [
        f"no AI: {len(plain_frames) / 30:.1f} s, {plain_how}, reward {plain_reward:.3f} a step, "
        f"{travelled(plain_frames)}"
    ]
    report += [f"  {line}" for line in plain_feet]
    (run / f"{stem}.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"-> {run / f'{stem}.mp4'}, {run / f'{stem}_sheet.jpg'}, {run / f'{stem}.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "output" / "movement_ai" / "run")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument(
        "--stray-limit",
        type=float,
        default=0.5,
        help="end a practice try once the hips are this many metres from where the recording puts them",
    )
    parser.add_argument(
        "--plain-practice",
        action="store_true",
        help="train as runs before 2026-12-02 did: every try from the recording's start, ended only by a fall",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="train until this many samples instead of for --minutes: runs compared so learn as much whatever else the PC runs",
    )
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--clip", default="advance")
    parser.add_argument("--assist", type=float, default=0.0, help="how much of the fighter's own hip hold to leave on (0-1)")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="change one of the fighters' Materials, as strike_scenarios --set does (repeatable)",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help="how wide the fighters' world is, in pixels (the engine's TRAINING_WIDTH, 5120, unless given; the game's is 1280)",
    )
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--play", default=None)
    parser.add_argument("--evaluate", default=None, help="play a trained AI from each start moment and sum it up")
    parser.add_argument(
        "--algo",
        choices=["ppo", "xqc"],
        default="ppo",
        help="the learner: PPO, or XQC (xqc.py, off-policy, two updates a sample)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seeds the network, the actions, and the random start moments")
    parser.add_argument("--adaptive-starts", action="store_true", help="start more tries just before where tries fail")
    parser.add_argument("--lookahead", action="store_true", help="let the AI see the target poses 0.2, 0.5 and 1 s ahead")
    parser.add_argument(
        "--stray-tighten-to",
        type=float,
        default=None,
        help="tighten the stray limit from --stray-limit toward this many metres as few tries stray",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="also save policy_<samples>.pt at each multiple of this many samples, to compare runs at equal samples",
    )
    parser.add_argument("--checkpoint", type=int, default=None, help="with --evaluate or --play: use policy_<N>.pt")
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args)
    elif args.play:
        play(args)
    elif args.evaluate:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
