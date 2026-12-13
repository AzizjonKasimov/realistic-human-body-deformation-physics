"""Train the movement AI for the side-view fighter, on the engine itself.

The engine plays many fighters at once on all cores (`src/bin/train_env.rs`,
`rp::training`); each fighter follows a recorded move (Ohio State's
stepping forward, stepping back, and bouncing in a fighting stance) while
its move's AI adds a turn to each of its 16 joints' aims 30 times a second,
with the fighter's own hold on its hips and its catching steps off, so what
keeps it up is the AI's. Every move has its own AI, and all of them learn in
one run by XQC (`xqc.py`, Palenicek et al. 2026: off-policy, from far fewer
samples than PPO), with the reward for following the recording that
DeepMimic uses (Peng et al. 2018), practising as DeepMimic's do
(`rp::training::Practice`): each try starts at a random one of a move's
moments nearest the fighter's stance and ends once the hips stray
--stray-limit metres (0.5) from the recording's. `--loops` keeps a held
move going in the part of its take it loops in (`Clip::held`), as the
playground does, and `--switch-every S` changes each fighter's move at
random every S seconds on average, as a player would, so each move's AI
learns to take over from what the others hand it. --algo ppo trains one move
by PPO as the first runs did (Schulman et al. 2017, following CleanRL's in
outline, MIT).

One command trains, scores, exports, and checks:

  .venv_motion\\Scripts\\python.exe -I tools\\motion\\train.py --out output\\movement_ai\\RUN
      [--clips advance,retreat,bounce] [--samples 140000] [--minutes M]
      [--loops] [--switch-every 1.5] [--long-holds 0.4] [--max-try 20] [--init RUN | --init CLIP=RUN[@SAMPLES] ...]
      [--envs 48] [--threads 8] [--utd 1] [--batch 128] [--critic-width 512] [--critic-depth 4]
      [--score-every 20000] [--patience 0] [--session-check SECONDS] [--play-check 32]
      [--assist 0] [--set NAME=VALUE ...] [--width PX] [--stray-limit 0.5] [--plain-practice]
      [--adaptive-starts] [--lookahead] [--stray-tighten-to M] [--seed N] [--device cuda]
      [--target] [--frozen advance,retreat,stand --frozen-from RUN] [--pairs]
  .venv_motion\\Scripts\\python.exe -I tools\\motion\\train.py --one-ai --out output\\movement_ai\\RUN
      (--teacher RUN\\ais | --init ONE_AI_RUN) [--minutes 5] [--style-share 0.5]
      [--copy-samples 40000] [--copy-rounds 2] [--copy-epochs 30]

It trains until each move has --samples samples (or for --minutes), scores
every move every --score-every samples a move on all cores (one try from
each start moment, nothing changing its move: `train_env --scoring`) and,
with --patience N, stops once that score has not risen for N scorings
(--session-check S also plays 16 fighters S seconds as the playground does
at each scoring, and logs their falls a minute); then it writes each move's
AI as the engine reads it (`ais/<move>.bin`,
`export_policy.py`) and plays them in random playground sessions
(`play_check`, its falls a minute: the one number for "plays well"). In
--out: `log.csv` (training), `scores.csv` (each scoring), `policy.pt` (the
actors), `learner.pt` (everything to go on learning from, `--init RUN`),
`ais/`, and `summary.txt` (the scores, the check, and where the time went).

--target has each punch aim at a place where another fighter's jaw would
be (`rp::training::Practice::target`): the fighters see it, three numbers
after all the others, and part of a punch's reward is for its fist coming
to it. A run started from one that saw fewer numbers (`--init RUN`) takes
them in at zero weight, its replay samples reading them as no target, so
its AIs act as before until they learn to use them (`pad_learner_state`).
--pairs has the fighters practise two by two against each other in the
game's own world (`train_env --pairs`, `rp::training::PairVecEnv`): each
fighter moved as the game moves it, its moves told it by a player, taking
the other's real punches, so the AIs learn to stay up under real blows. It
trains the moves the game plays (--clips advance,retreat,stand,jab,cross),
sees the other's jaw as --target does (so it implies --target), and logs
how the practice went (`practice.csv`: falls, knockouts, strays, punches
landing on a head and legs flung out, each a fighter-minute). Scoring and the playground check
still play each fighter alone.
--one-ai trains one AI for all five moves, never held to a recording
(`one_ai.py`): it aims each joint anywhere in its range, sees the move asked
for rather than a recording, and is rewarded half for what the move is for
and half for moving as the recordings do, as a judge learned beside it
scores it (AMP); it practises in pairs, copying the moves' own AIs first
(--teacher), and writes `ais/free.bin`, which the game's fighters play when
it is there (`RP_AIS`).
--frozen MOVES practises among those moves too, their finished AIs from
--frozen-from RUN acting but not learning: a new or retrained move learns
to take over from them, and the learner updates only its own networks,
much faster than all five moves' together.

Each step's updates run on the GPU while the engine steps on the CPU, and
the loop then waits for whichever is slower (`Times`). `summary.txt` says
where the time went, every part timed on its own so that a part no timer
covers shows as unaccounted, and which half was slower: the engine's steps
or the GPU's learning, by the GPU's own clock (`xqc.Learner.wait`). Each row
of `log.csv` (a round, 64 steps) gives, over that round alone, the samples
and updates a second, the shares of its time the engine stepped
(`engine_share`), the loop waited for the GPU (`wait_share`) and the GPU
worked on updates (`gpu_share`), which was slower (`slower`: engine or gpu,
blank before learning starts), and each move's reward and tries.

  ... train.py --evaluate RUN [--checkpoint N] [--clips ...]   scores a run's AIs (evaluate.txt)
  ... train.py --play RUN --clip MOVE                          films one move from its start, with read-outs
  ... train.py --benchmark                                     times the engine alone
  ... train.py --bench-learner [--clips ...]                   times the learner's updates at training's sizes

`--play` films the recording, the AI, and the fighter with no AI in rows
(`play.mp4`, `play.gif`, `play_sheet.jpg`) and writes `play.txt`: how far
each went, and what the engine's read-outs found
(`rp::training::report_lines`): what each foot did on the floor, how often
each joint pulled with all its muscles' strength, and when the fighter met
the world's sides. `--set` changes the fighters' `Materials` and `--width`
the world's width (the films then carry them in their names).
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
SUFFIX = ".exe" if sys.platform == "win32" else ""
EXE = REPO / "target" / "release" / f"train_env{SUFFIX}"
PLAY_CHECK = REPO / "target" / "release" / f"play_check{SUFFIX}"
# What each clip shows, for the films (`rp::training::Clip`).
CLIP_NAMES = {"advance": "stepping forward", "retreat": "stepping back", "bounce": "bouncing in stance", "stand": "standing still in the guard", "jab": "a jab", "cross": "a cross"}
# The moves the playground steers among (`rp::play::MOVES`), whose AIs `play_check` needs.
PLAYGROUND_MOVES = ["advance", "retreat", "stand", "jab", "cross"]
# The joints a pose turns (`profile::Hinge::ALL`). A fighter whose feet bend
# at the toes turns two more, its toes (`rp::training::ACTION_SIZE`): the
# engine says how many it turns (`Engine.act`).
POSE_JOINTS = 16
# The discount for each move's own AI: XQC's 1 - 5 / T for tries of about
# 200 steps, as the takes' held parts give (the first runs' 0.974 to 0.978).
# The one AI's tries are longer: `one_ai.xqc_discount`.
GAMMA = 0.975

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Engine:
    """The engine's fighters, over a pipe (`train_env`)."""

    def __init__(
        self,
        envs: int,
        threads: int,
        clips,
        assist: float = 0.0,
        settings=(),
        width=None,
        random_starts=False,
        stray_limit=None,
        start_at=None,
        seed=0,
        adaptive_starts=False,
        lookahead=False,
        stray_tighten_to=None,
        loops=False,
        switch_every=None,
        max_try=None,
        long_holds=None,
        target=False,
        pushes=None,
        pairs=False,
        one_ai=False,
        teacher=None,
        scoring=False,
        last_action=False,
        critic_inputs=False,
        fight_on=False,
        blow_cost=0.0,
        effort_cost=0.0,
        punch_effort_free=0.0,
        hard_hit_pay=0.0,
        landing_pay=0.0,
        force_rate_cost=0.0,
        punch_effort_others=False,
        guard_cost=0.0,
        unasked_punch_cost=0.0,
        proper_punch_pay=0.0,
        target_pay=0.0,
        target_tail=0.0,
        target_hips=0.0,
        target_help=0.0,
        hold_keys=False,
        groups=1,
    ):
        if not EXE.exists():
            sys.exit(f"build it first: cargo build --release --bin train_env ({EXE})")
        clips = [clips] if isinstance(clips, str) else list(clips)
        self.process = subprocess.Popen(
            [str(EXE), "--envs", str(envs), "--threads", str(threads), "--clips", ",".join(clips), "--assist", str(assist)]
            + [part for setting in settings for part in ("--set", setting)]
            + (["--width", str(width)] if width else [])
            + (["--random-starts"] if random_starts else [])
            + (["--stray-limit", str(stray_limit)] if stray_limit else [])
            + (["--start-at", str(start_at)] if start_at is not None else [])
            + (["--seed", str(seed)] if seed else [])
            + (["--adaptive-starts"] if adaptive_starts else [])
            + (["--lookahead"] if lookahead else [])
            + (["--stray-tighten-to", str(stray_tighten_to)] if stray_tighten_to else [])
            + (["--loops"] if loops else [])
            + (["--switch-every", str(switch_every)] if switch_every else [])
            + (["--max-try", str(max_try)] if max_try else [])
            + (["--long-holds", str(long_holds)] if long_holds else [])
            + (["--target"] if target else [])
            + (["--pushes", str(pushes)] if pushes else [])
            + (["--pairs"] if pairs else [])
            + (["--one-ai"] if one_ai else [])
            + (["--teacher", str(teacher)] if teacher else [])
            + (["--scoring"] if scoring else [])
            + (["--last-action"] if last_action else [])
            + (["--critic-inputs"] if critic_inputs else [])
            + (["--fight-on"] if fight_on else [])
            + (["--blow-cost", str(blow_cost)] if blow_cost else [])
            + (["--effort-cost", str(effort_cost)] if effort_cost else [])
            + (["--punch-effort-free", str(punch_effort_free)] if punch_effort_free else [])
            + (["--hard-hit-pay", str(hard_hit_pay)] if hard_hit_pay else [])
            + (["--landing-pay", str(landing_pay)] if landing_pay else [])
            + (["--force-rate-cost", str(force_rate_cost)] if force_rate_cost else [])
            + (["--punch-effort-others"] if punch_effort_others else [])
            + (["--guard-cost", str(guard_cost)] if guard_cost else [])
            + (["--unasked-punch-cost", str(unasked_punch_cost)] if unasked_punch_cost else [])
            + (["--proper-punch-pay", str(proper_punch_pay)] if proper_punch_pay else [])
            + (["--target-pay", str(target_pay)] if target_pay else [])
            + (["--target-tail", str(target_tail)] if target_tail else [])
            + (["--target-hips", str(target_hips)] if target_hips else [])
            + (["--target-help", str(target_help)] if target_help else [])
            + (["--hold-keys"] if hold_keys else [])
            + (["--groups", str(groups)] if groups > 1 else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        header = self.process.stdout.readline().decode().split()
        sizes = dict(part.split("=") for part in header[1:])
        self.obs, self.act, self.envs = int(sizes["obs"]), int(sizes["act"]), int(sizes["envs"])
        # The engine's moves, which its clip numbers index.
        self.all_clips = sizes["clips"].split(",")
        # The one AI (`--one-ai`): what each fighter did over its action,
        # for the judge, and what the moves' own AIs would do, to copy.
        self.amp = int(sizes.get("amp", 0))
        # How many numbers at the end of what each fighter sees are for the
        # critics alone (`--critic-inputs`): the actor reads all but these.
        self.critic = int(sizes.get("critic", 0))
        self.labelled = sizes.get("labels") == "1"
        self.labels = None
        self.amp_seen = None
        # Whether a blow landed by each fighter or on it lately, what it did
        # then not to be judged (`ai_fighters::BLOW_HOLD`).
        self.has_blows = sizes.get("blows") == "1"
        self.blows = None
        # The pairs' groups, each its fighters' (first, end), that can be
        # under way at once (`--groups`: `start` and `wait`).
        bounds = [int(part) for part in sizes.get("groups", f"0,{self.envs}").split(",")]
        self.groups = list(zip(bounds[:-1], bounds[1:]))

    def _read(self, count: int, dtype) -> np.ndarray:
        size = np.dtype(dtype).itemsize * count
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("the engine stopped")
        return np.frombuffer(data, dtype=dtype)

    def reset(self):
        """What each fighter sees, and the number of the move it follows."""
        self.process.stdin.write(b"R")
        self.process.stdin.flush()
        seen = self._read(self.envs * self.obs, "<f4").reshape(self.envs, self.obs)
        numbers = self._read(self.envs, "u1")
        if self.labelled:
            self.labels = self._read(self.envs * self.act, "<f4").reshape(self.envs, self.act).copy()
        return seen, numbers

    def step(self, actions: np.ndarray):
        """What each sees for its next action, what each saw as its action
        ended in the move that played it, the rewards, how tries ended (0
        going on, 1 fell, 2 time up, 3 strayed), and each fighter's move now."""
        self.process.stdin.write(b"S" + np.ascontiguousarray(actions, dtype="<f4").tobytes())
        self.process.stdin.flush()
        return self._answer(self.envs)

    def start(self, group: int, actions: np.ndarray):
        """Hands group `group`'s fighters' actions in (`self.groups`) and
        returns at once: the engine's threads step its pairs while the
        learner reads what another group gave. `wait` gives what came of
        them."""
        self.process.stdin.write(b"G" + bytes([group]) + np.ascontiguousarray(actions, dtype="<f4").tobytes())
        self.process.stdin.flush()

    def wait(self, group: int):
        """What came of group `group`'s actions, handed in by `start`, as
        `step` gives it for its fighters alone (`amp_seen`, `blows` and
        `labels` theirs too)."""
        self.process.stdin.write(b"W" + bytes([group]))
        self.process.stdin.flush()
        first, end = self.groups[group]
        return self._answer(end - first)

    def _answer(self, count: int):
        seen = self._read(count * self.obs, "<f4").reshape(count, self.obs)
        after = self._read(count * self.obs, "<f4").reshape(count, self.obs)
        rewards = self._read(count, "<f4")
        ended = self._read(count, "u1")
        numbers = self._read(count, "u1")
        if self.amp:
            self.amp_seen = self._read(count * self.amp, "<f4").reshape(count, self.amp).copy()
            if self.has_blows:
                self.blows = self._read(count, "u1").astype(bool)
        if self.labelled:
            self.labels = self._read(count * self.act, "<f4").reshape(count, self.act).copy()
        return seen, after, rewards, ended, numbers

    def reference(self):
        """What the recordings did over each thirtieth of a second, for the
        one AI's judge, and each one's move (`rp::training::amp_reference`)."""
        self.process.stdin.write(b"A")
        self.process.stdin.flush()
        count = int(self._read(1, "<u4")[0])
        features = self._read(count * self.amp, "<f4").reshape(count, self.amp).copy()
        return features, self._read(count, "u1").copy()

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
        """The first fighter's move's start moments, in seconds."""
        self.process.stdin.write(b"M")
        self.process.stdin.flush()
        return [float(part) for part in self._text().split()]

    def practice_line(self) -> str:
        """How the practice stands: the stray limit and each start moment's
        failure average (`VecEnv::practice_line`)."""
        self.process.stdin.write(b"P")
        self.process.stdin.flush()
        return self._text()

    def tries(self) -> list:
        """How each fighter's last finished try went (`TryStats::line`), a
        dict each, or None for one that has not finished a try."""
        self.process.stdin.write(b"T")
        self.process.stdin.flush()
        out = []
        for line in self._text().splitlines():
            parts = line.split()
            if parts[0] == "none":
                out.append(None)
                continue
            names = ("start", "seconds", "reward", "went", "recording_went", "slipped_cm", "possible")
            values = [float(v) for v in parts[1:2] + parts[3:]]
            out.append({"clip": parts[0], "ended": parts[2], **dict(zip(names, values))})
        return out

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
    """Running mean and spread of what the AI sees, to scale it (PPO)."""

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


def smooth_weights(weight: float, joints: int = POSE_JOINTS) -> list:
    """How strongly each joint's aim is kept from jumping (`xqc.Learner`'s
    `smooth`), in the order the AI turns them (`profile::Hinge::ALL`: lower
    back, middle back, neck, head, then each side's shoulder, elbow, wrist,
    hip, knee, ankle, the lead's first; then the toes of a fighter that has
    them, `joints` in all): the neck, head and arms at `weight`, the trunk at
    a third of it, the legs and the toes not at all. Kept on every joint at
    1, the steps fell from 5 or 6 of their 5 or 6 starts at 60,000 samples a
    move and the playground 8.6 times a minute (2.8 without): the legs must
    correct fast to balance, while the shaking was the upper body's (its
    joints wobbled 4 to 90 times the recorded person's, the legs' 1.2 to 1.8)."""
    trunk, neck_head, arm, leg = weight / 3.0, weight, weight, 0.0
    side = [arm, arm, arm, leg, leg, leg]
    return [trunk, trunk, neck_head, neck_head] + side + side + [leg] * (joints - POSE_JOINTS)


def body_settings(saved: dict, settings) -> list:
    """The engine's settings to play a saved AI on the body it learned on:
    one from before the fighter's feet bent at the toes turns a pose's
    joints alone, and plays on the stiff feet it learned on
    (`fighter_toes=false`) unless the settings say otherwise."""
    settings = list(settings)
    if saved.get("act") == POSE_JOINTS and not any(s.startswith("fighter_toes=") for s in settings):
        settings.append("fighter_toes=false")
    return settings


def practice_of(args) -> dict:
    """Each try starts at a random moment of the recording and ends once the
    hips stray from it (`rp::training::Practice`), unless --plain-practice;
    --seed picks which random moments; --loops, --switch-every and
    --max-try play held moves and change moves as the playground does;
    --adaptive-starts, --lookahead and --stray-tighten-to add the newer
    practice."""
    practice = {} if args.plain_practice else {"random_starts": True, "stray_limit": args.stray_limit}
    return {
        **practice,
        "seed": args.seed,
        "adaptive_starts": args.adaptive_starts,
        "lookahead": args.lookahead,
        "stray_tighten_to": args.stray_tighten_to,
        "loops": args.loops,
        "switch_every": args.switch_every,
        "max_try": args.max_try,
        "long_holds": args.long_holds,
        "target": args.target,
        "pushes": args.pushes,
        "pairs": args.pairs,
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
    if args.one_ai:
        import export_policy
        import one_ai

        return one_ai.train(args, Engine, warm_start, export_policy, args.discount or one_ai.xqc_discount(args.max_try)[0])
    if args.algo == "xqc":
        return train_xqc(args)
    return train_ppo(args)


def train_ppo(args):
    if len(args.clips) != 1:
        sys.exit("PPO trains one move at a time: --clips MOVE")
    device = torch.device(args.device)
    engine = Engine(args.envs, args.threads, args.clips, args.assist, args.set, args.width, **practice_of(args))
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
    obs_raw = engine.reset()[0]
    norm.update(obs_raw)
    started = time.time()
    samples, round_, checkpointed = 0, 0, 0
    episode_steps = np.zeros(n)
    engine_seconds = 0.0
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
            next_raw, _, reward, ended, _ = engine.step(np.clip(act, -1, 1))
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
            "clip": args.clips[0],
        }
        torch.save(payload, args.out / "policy.pt")
        checkpointed = save_checkpoint(args, samples, checkpointed, payload)
    engine.close()
    log.close()
    spent = time.time() - started
    (args.out / "summary.txt").write_text(
        f"Trained {samples:,} samples of {args.clips[0]} in {spent / 60:.1f} minutes with PPO, seed {args.seed}: "
        f"{samples / spent:.0f} samples a second (the engine took {engine_seconds / spent:.0%} of the time).\n"
    )


def summarize(tries: list, clips: list) -> dict:
    """Each move's score from its scoring tries (`score`): the tracking score
    (reward a step on average), how far it kept up with the recording to the
    end of its held part (moves that travel), its falls of its starts, its
    feet's slip under the body's weight a metre walked, and the score that
    weighs the tracking score by how much of each try it stayed up for; and
    `score`, that last averaged over the moves."""
    out = {}
    for clip in clips:
        mine = [t for t in tries if t and t["clip"] == clip]
        if not mine:
            continue
        kept = [t["went"] / t["recording_went"] for t in mine if abs(t["recording_went"]) >= 0.25]
        walked = sum(abs(t["went"]) for t in mine)
        out[clip] = {
            "starts": len(mine),
            "tracking": float(np.mean([t["reward"] for t in mine])),
            "kept": float(np.mean(kept)) if kept else None,
            "falls": sum(t["ended"] == "fell" for t in mine),
            "slip_per_m": sum(t["slipped_cm"] for t in mine) / walked if walked >= 1.0 else None,
            "score": float(np.mean([t["reward"] * min(1.0, t["seconds"] / max(t["possible"], 1e-9)) for t in mine])),
            "tries": mine,
        }
    out["score"] = float(np.mean([out[clip]["score"] for clip in clips if clip in out]))
    return out


def score(act, clips: list, args, lookahead: bool) -> dict:
    """Plays one try from each start moment of each move at once, on all
    cores, without exploration's noise (`train_env --scoring`): each to the
    end of its move's held part or a fall, nothing changing its move; `act`
    gives the actions for what each fighter sees and its move's number in
    `clips`. Gives `summarize`'s scores."""
    engine = Engine(
        0, args.threads, clips, args.assist, args.set, args.width, lookahead=lookahead, target=args.target, scoring=True
    )
    member_of = {engine.all_clips.index(name): k for k, name in enumerate(clips)}
    obs, numbers = engine.reset()
    members = np.array([member_of[int(c)] for c in numbers])
    finished = np.zeros(engine.envs, bool)
    tries = [None] * engine.envs
    while not finished.all():
        seen, _, _, ended, _ = engine.step(np.clip(act(obs, members), -1, 1))
        newly = (ended > 0) & ~finished
        if newly.any():
            lines = engine.tries()
            for i in np.nonzero(newly)[0]:
                tries[i] = lines[i]
            finished |= newly
        obs = seen
    engine.close()
    return summarize(tries, clips)


def session_check(act, clips: list, args, lookahead: bool, seconds: float) -> float:
    """The falls a minute of 16 fighters played as the playground plays them
    for `seconds` each (`train_env --loops --switch-every`: held moves loop,
    a random player changes moves every 1.5 s on average, the same presses
    each time), without exploration's noise: what `play_check` measures, from
    the actors as they learn."""
    fighters = 16
    engine = Engine(
        fighters,
        args.threads,
        clips,
        args.assist,
        args.set,
        args.width,
        lookahead=lookahead,
        loops=True,
        switch_every=1.5,
        seed=7,
        target=args.target,
    )
    member_of = {engine.all_clips.index(name): k for k, name in enumerate(clips)}
    obs, numbers = engine.reset()
    members = np.array([member_of[int(c)] for c in numbers])
    falls = 0
    for _ in range(int(seconds * 30)):
        obs, _, _, ended, numbers = engine.step(np.clip(act(obs, members), -1, 1))
        falls += int((ended == 1).sum())
        members = np.array([member_of[int(c)] for c in numbers])
    engine.close()
    return falls / (fighters * seconds / 60)


def score_line(scores: dict, clips: list) -> str:
    """One line for the log: the score, then each move's."""
    parts = []
    for clip in clips:
        s = scores.get(clip)
        if not s:
            continue
        kept = f", kept up {s['kept']:.0%}" if s["kept"] is not None else ""
        parts.append(f"{clip} {s['score']:.3f} (tracking {s['tracking']:.3f}{kept}, fell {s['falls']} of {s['starts']})")
    return f"score {scores['score']:.3f}: " + "; ".join(parts)


def pad_learner_state(state: dict, obs: int, act: int, critic_only: int = 0) -> dict:
    """A saved learner's state (`xqc.Learner.state`) made to see `obs`
    numbers where it saw fewer: the numbers it never saw (a punch's target,
    `train_env --target`, which come after all the others) enter each
    network at zero weight, through an input norm that passes them as they
    are, and its replay samples read them as 0, no target, as they were. So
    every network acts and judges as it did until it learns to use them;
    XQC's weight normalisation keeps each row's length, which zeros do not
    change. The last `critic_only` of the `obs` numbers are the critics'
    alone (`--critic-inputs`): the actor never sees them, and the critics
    take in those they did not see the same way, at the end of what they
    see, before the action."""
    old = state["actors"]["body.net.1.weight"].shape[-1]
    old_seen = state["critics"]["body.net.1.weight"].shape[-1] - act
    extra = obs - critic_only - old
    tail = critic_only - (old_seen - old)
    if extra < 0 or tail < 0:
        sys.exit(f"the run gone on from sees more than this one: its actor {old} numbers and its critics {old_seen}, against {obs - critic_only} and {obs}")
    if extra == 0 and tail == 0:
        return state
    state = dict(state)

    def norm_keys(saved: dict, width: int, at: int, count: int) -> dict:
        saved = dict(saved)
        for name, fill in (("weight", 1.0), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)):
            key = f"body.net.0.norm.{name}"
            value = saved[key].view(-1, width)
            pad = torch.full((value.shape[0], count), fill, dtype=value.dtype)
            saved[key] = torch.cat([value[:, :at], pad, value[:, at:]], 1).reshape(-1)
        key = "body.net.1.weight"
        value = saved[key]
        pad = torch.zeros(value.shape[0], value.shape[1], count, dtype=value.dtype)
        saved[key] = torch.cat([value[..., :at], pad, value[..., at:]], -1)
        return saved

    # The actors see the numbers alone; the critics see them, then the
    # action: the actor's new numbers after its own, the critics' own new
    # ones after all they saw.
    if extra:
        state["actors"] = norm_keys(state["actors"], old, old, extra)
        for key in ("critics", "targets"):
            state[key] = norm_keys(state[key], old_seen + act, old, extra)
    if tail:
        for key in ("critics", "targets"):
            state[key] = norm_keys(state[key], old_seen + extra + act, old_seen + extra, tail)
    buffers = []
    for saved in state.get("buffers", []):
        saved = dict(saved)
        # The moment before each (`s0`) too, which the smoothing reads.
        for name in ("s", "s2", "s0"):
            if name not in saved:
                continue
            value = saved[name]
            zeros = lambda count: torch.zeros(value.shape[0], count, dtype=value.dtype)
            saved[name] = torch.cat([value[:, :old], zeros(extra), value[:, old:], zeros(tail)], 1)
        buffers.append(saved)
    if "buffers" in state:
        state["buffers"] = buffers
    return state


def frozen_actors(run: Path, clips: list, act: int, device) -> dict:
    """Each of `clips`' actors from `run`'s `policy.pt`, to act for the moves
    a run practises among but does not train (`--frozen`), each seeing the
    numbers it learned on, the first of what the fighters see now."""
    import xqc

    saved = torch.load(run / "policy.pt", map_location="cpu", weights_only=False)
    if saved.get("algo") != "xqc" or saved["act"] != act:
        sys.exit(f"{run / 'policy.pt'} is not an XQC AI that turns {act} joints")
    actors = {}
    for clip in clips:
        if clip not in saved["actors"]:
            sys.exit(f"{run / 'policy.pt'} has no AI for {clip}")
        actor = xqc.Actor(saved["obs"], act)
        actor.load_state_dict(saved["actors"][clip])
        actors[clip] = (actor.to(device).eval(), saved["obs"])
    return actors


def warm_start(learner, inits: list, clips: list, obs: int, act: int, critic_only: int = 0) -> tuple:
    """Starts the learner from earlier runs (`--init`): `RUN` a run of this
    trainer (its `learner.pt`: actors, critics, temperatures) for every move
    it trained, or `CLIP=RUN[@SAMPLES]` one move's actor from any XQC run
    (its `policy.pt`, or `policy_<SAMPLES>.pt`), the last `critic_only` of
    the `obs` numbers the critics' alone. Gives whether every move's actor
    was started, and whether their critics were too."""
    started, critics = set(), set()
    for init in inits:
        clip, _, spec = init.rpartition("=")
        path, _, checkpoint = spec.partition("@")
        run = Path(path)
        if not clip and (run / "learner.pt").exists():
            saved = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)
            theirs = saved["clips"]
            state = pad_learner_state(saved["learner"], obs, act, critic_only)
            learner.load_state(state, [theirs.index(c) if c in theirs else None for c in clips])
            started |= {c for c in clips if c in theirs}
            critics |= {c for c in clips if c in theirs}
            continue
        name = f"policy_{checkpoint}.pt" if checkpoint else "policy.pt"
        saved = torch.load(run / name, map_location="cpu", weights_only=False)
        if saved.get("algo") != "xqc" or saved["obs"] != obs - critic_only or saved["act"] != act:
            sys.exit(f"{run / name} is not an XQC AI that sees {obs - critic_only} numbers")
        for c in [clip] if clip else list(saved.get("actors", {})):
            state = saved["actors"][c] if "actors" in saved else saved["actor"]
            learner.actors.load_actor(clips.index(c), state)
            started.add(c)
    return started == set(clips), critics == set(clips)


def export_ais(learner, clips: list, obs: int, act: int, folder: Path, settings=()) -> list:
    """Writes each move's actor as the engine reads it (`export_policy.py`)
    into `folder`, with `src/trained`'s AI for a move this run did not train,
    so the playground has all three, and `settings.txt`, the run's `--set`
    settings a line each, so the playground builds the fighter they learned
    on (`rp::play::Playground::from_folder`)."""
    import export_policy

    lines = []
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.txt").write_text("".join(f"{setting}\n" for setting in settings), encoding="utf-8")
    states = learner.actor_states()
    for k, clip in enumerate(clips):
        lines.append(f"{clip}: " + export_policy.write_policy(states[k], obs, act, folder / f"{clip}.bin"))
    for clip in PLAYGROUND_MOVES:
        built_in = REPO / "src" / "trained" / f"{clip}.bin"
        # The punches only once their AIs are built in: a playground has them if given.
        if clip not in clips and built_in.exists():
            shutil.copyfile(built_in, folder / f"{clip}.bin")
    return lines


def play_check(folder: Path, sessions: int, threads: int) -> tuple:
    """Random playground sessions with the AIs in `folder` (`play_check`):
    the falls a minute and its report."""
    if not PLAY_CHECK.exists():
        return None, f"(no playground check: cargo build --release --bin play_check)"
    done = subprocess.run(
        [str(PLAY_CHECK), "--ais", str(folder), "--sessions", str(sessions), "--threads", str(threads)],
        capture_output=True,
        text=True,
    )
    found = re.search(r"falls_per_minute=([\d.]+)", done.stdout)
    return (float(found.group(1)) if found else None), done.stdout.strip() + done.stderr.strip()


class Times:
    """Where an XQC run's time goes. Each part of the loop is timed by the
    clock on its own (`add`), so that time no timer covers shows as
    unaccounted. The GPU's own time on each step's updates comes from CUDA
    events (`xqc.Learner.wait`); the updates run while the engine steps, so
    that time is not a part of the loop's but says which of the two halves
    held the loop up: the engine's steps, or the GPU's learning."""

    PARTS = ("engine", "waiting", "acting", "storing", "queuing", "scoring")
    NAMES = {
        "engine": "the engine stepping",
        "waiting": "waiting for the GPU's learning",
        "acting": "choosing actions",
        "storing": "storing samples",
        "queuing": "queuing updates",
        "scoring": "scoring",
    }

    def __init__(self, on_gpu: bool, started: float):
        # Without the GPU each update runs as it is asked for, in turn with
        # the engine's steps: its time is then the queuing's.
        self.on_gpu = on_gpu
        self.seconds = dict.fromkeys(self.PARTS, 0.0)
        self.gpu = 0.0
        # The steps that learned, and those whose updates took the GPU
        # longer than the engine took to step.
        self.learned = self.gpu_slower = 0
        # The totals at the last row of the log (`round_columns`).
        self.mark = {"clock": started, "samples": 0, "updates": 0, "engine": 0.0, "waiting": 0.0, "gpu": 0.0}

    def add(self, part: str, since: float) -> float:
        """Adds the time since `since` (`time.perf_counter`) to `part`, and gives it."""
        spent = time.perf_counter() - since
        self.seconds[part] += spent
        return spent

    def step_learned(self, gpu: float, engine: float) -> None:
        """A step's updates took the GPU `gpu` seconds, beside the engine's `engine`."""
        self.gpu += gpu
        self.learned += 1
        self.gpu_slower += gpu > engine

    def round_columns(self, now: float, samples: int, updates: int) -> list:
        """The log's timing columns over the round since its last row: the
        samples a second, the shares of the round's time the engine stepped,
        the loop waited for the GPU and the GPU worked on updates, which half
        was slower (blank before learning starts, and without the GPU), and
        the updates a second."""
        last = self.mark
        seconds = max(now - last["clock"], 1e-9)
        engine = self.seconds["engine"] - last["engine"]
        waiting = self.seconds["waiting"] - last["waiting"]
        gpu = self.gpu - last["gpu"]
        learned = updates - last["updates"]
        self.mark = {"clock": now, "samples": samples, "updates": updates, "engine": self.seconds["engine"], "waiting": self.seconds["waiting"], "gpu": self.gpu}
        slower = ("gpu" if gpu > engine else "engine") if learned and self.on_gpu else ""
        return [round((samples - last["samples"]) / seconds), round(engine / seconds, 2), round(waiting / seconds, 2), round(gpu / seconds, 2), slower, round(learned / seconds)]

    def summary(self, training: float, starting: float, after: dict, whole: float) -> list:
        """The summary's lines on time: where it went, every part in minutes
        so that they add up, and which half was slower."""
        import xqc

        def minutes(seconds: float) -> str:
            return f"{seconds / 60:.2f} min"

        parts = dict(self.seconds)
        unaccounted = training - sum(parts.values())
        names = dict(self.NAMES, queuing="queuing updates" if self.on_gpu else "learning (on the CPU)")
        where = (
            f"Where the time went, {minutes(whole)} from start to end: starting {minutes(starting)}; training {minutes(training)}: "
            + ", ".join(f"{names[part]} {minutes(parts[part])}" for part in self.PARTS)
            + f", unaccounted {minutes(unaccounted)}; then "
            + ", ".join(f"{name} {minutes(seconds)}" for name, seconds in after.items())
            + "."
        )
        engine = parts["engine"]
        if not self.on_gpu:
            return [where, "The learning ran on the CPU, in turn with the engine's steps rather than beside them."]
        if not self.learned:
            return [where, f"The GPU did not learn: every move first gathers {xqc.WARMUP:,} samples of random actions."]
        slower = "The GPU's learning" if self.gpu > engine else "The engine"
        which = (
            f"{slower} was the slower half: the GPU's updates took {minutes(self.gpu)} by its own clock and the engine's steps "
            f"{minutes(engine)}; the updates took longer than the engine's step on {self.gpu_slower / self.learned:.0%} of the "
            f"{self.learned:,} steps that learned, and the loop waited {minutes(parts['waiting'])} for them. The GPU worked on "
            f"updates {self.gpu / training:.0%} of training's time, and the engine stepped {engine / training:.0%}."
        )
        return [where, which]


def train_xqc(args):
    """Trains every move of --clips at once with XQC (`xqc.Learner`): one
    engine, each fighter acting from its move's actor and its samples kept
    for its move, and every move's networks updated together. Each step's
    updates run on the GPU while the engine steps, and `Times` says where
    the time went and which of the two was slower."""
    import xqc

    clips = args.clips
    frozen = [clip for clip in args.frozen if clip not in clips]
    device = torch.device(args.device)
    began = time.perf_counter()
    # Moves practised among but not trained (`--frozen`) act from their
    # finished AIs, and their samples are not kept: a new move learns to
    # take over from them, and they stay as they are.
    engine = Engine(args.envs, args.threads, clips + frozen, args.assist, args.set, args.width, **practice_of(args))
    moves, n = len(clips), engine.envs
    member_of = np.full(len(engine.all_clips), -1)
    for k, name in enumerate(clips):
        member_of[engine.all_clips.index(name)] = k
    still = {}
    if frozen:
        if not args.frozen_from:
            sys.exit("--frozen needs --frozen-from RUN, the run whose AIs play those moves")
        still = {
            engine.all_clips.index(clip): actor
            for clip, actor in frozen_actors(Path(args.frozen_from), frozen, engine.act, device).items()
        }
    per_move = args.samples or 1_000_000
    capacity = min(int(per_move * 1.5) + 10_000, 1_000_000)
    learner = xqc.Learner(
        moves, engine.obs, engine.act, [GAMMA] * moves, capacity, device, args.critic_width, args.critic_depth, args.batch, smooth_weights(args.smooth, engine.act)
    )
    acting, freeze = False, 0
    if args.init:
        acting, warm_critics = warm_start(learner, args.init, clips, engine.obs, engine.act)
        # Actors started from earlier runs act from the first step; critics
        # learned afresh first learn what those actors' moves are worth
        # before the actors follow them. Critics taken from a run start
        # with an empty buffer too: followed at once, they made the actors
        # fall more for a while (a run continued with them fell 4.1 times a
        # minute after 20,000 samples a move, from 0.6), so --actor-freeze
        # holds the actors then as well.
        freeze = args.actor_freeze if args.actor_freeze is not None else (0 if warm_critics else 5000)
    learner.actor_frozen_until = freeze
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(
        ["round", "samples", "minutes", "samples_per_s", "engine_share", "wait_share", "gpu_share", "slower", "updates_per_s"]
        + [f"{c}_{what}" for c in clips for what in ("samples", "reward", "fell", "strayed")]
    )
    practice_file = None
    if args.pairs:
        practice_file = open(args.out / "practice.csv", "w", newline="")
        practice_writer = csv.writer(practice_file)
        practice_writer.writerow(["round", "minutes", "seconds", "tries", "falls_a_minute", "knockouts_a_minute", "strays_a_minute", "head_hits_a_minute", "flings_a_minute"])
    practice_rows = []
    scores_file = open(args.out / "scores.csv", "w", newline="")
    scores_writer = csv.writer(scores_file)
    scores_writer.writerow(
        ["samples_a_move", "minutes", "score", "falls_a_minute"]
        + [f"{c}_{what}" for c in clips for what in ("score", "tracking", "kept", "falls")]
    )
    obs, numbers = engine.reset()
    member = member_of[numbers]
    started = time.perf_counter()
    times = Times(learner.graphs, started)
    if still and not (acting or args.init):
        sys.exit("--frozen trains new moves beside finished ones: start them with --init")
    samples = np.zeros(moves, np.int64)
    rounds, owed = 0, 0.0
    window = {k: {"reward": [], "fell": [], "strayed": []} for k in range(moves)}
    best, since_best, next_score, last_scores, stopped_early = -1.0, 0, args.score_every, None, False
    scored_at = -1
    per_round = args.horizon * n

    def actors_payload(minutes: float) -> dict:
        states = learner.actor_states()
        return {
            "algo": "xqc",
            "actors": {clip: states[k] for k, clip in enumerate(clips)},
            "obs": engine.obs,
            "act": engine.act,
            "minutes": minutes,
            "samples": {clip: int(samples[k]) for k, clip in enumerate(clips)},
            "settings": list(args.set),
            "width": args.width,
            "practice": practice_of(args),
            "gamma": GAMMA,
        }

    def deterministic(o, m):
        return learner.act(o, m, deterministic=True)

    def acting_all(o, member, numbers):
        """Each fighter's action: from its move's actor as it learns, or from
        a frozen move's finished AI."""
        if not still:
            return learner.act(o, member)
        action = np.zeros((n, engine.act), np.float32)
        mine = member >= 0
        if mine.any():
            action[mine] = learner.act(o[mine], member[mine])
        for number, (actor, seen) in still.items():
            pick = numbers == number
            if pick.any():
                with torch.no_grad():
                    x = torch.as_tensor(o[pick][:, :seen], device=device)
                    action[pick] = actor.deterministic(x).cpu().numpy()
        return action

    while True:
        spent = time.perf_counter() - started
        if args.samples and samples.min() >= per_move:
            break
        if args.minutes and spent >= args.minutes * 60:
            break
        tick = time.perf_counter()
        if learner.ready() or acting:
            action = acting_all(obs, member, numbers)
        else:
            action = np.random.uniform(-1.0, 1.0, (n, engine.act)).astype(np.float32)
        times.add("acting", tick)
        # The updates are queued on the GPU before the engine steps, so that
        # the GPU learns while the CPU simulates: `utd` updates of each move's
        # networks for each of its new samples, all moves' networks updated
        # together.
        queued = 0
        if learner.ready():
            tick = time.perf_counter()
            owed += args.utd * n / moves
            queued = int(owed)
            for _ in range(queued):
                learner.update()
            owed -= queued
            times.add("queuing", tick)
        tick = time.perf_counter()
        seen, after, reward, ended, numbers = engine.step(np.clip(action, -1, 1))
        stepped = times.add("engine", tick)
        # Then the loop waits for the updates, and times it: every copy
        # between the CPU and the GPU waits for what is queued, so the wait
        # would otherwise hide inside storing the samples, the first copy.
        tick = time.perf_counter()
        gpu = learner.wait()
        times.add("waiting", tick)
        if queued:
            times.step_learned(gpu, stepped)
        tick = time.perf_counter()
        # A fall or straying ends the move's future; a time limit or a change
        # of move does not, and the action is judged by what it saw after.
        done = ((ended == 1) | (ended == 3)).astype(np.float32)
        learner.store(member, np.arange(n), obs, action, reward, after, done)
        following = member_of[numbers]
        for i in np.nonzero((ended > 0) | (following != member))[0]:
            learner.forget_returns(int(i))
        for k in range(moves):
            mine = member == k
            samples[k] += int(mine.sum())
            if mine.any():
                window[k]["reward"].append(float(reward[mine].mean()))
            for i in np.nonzero(mine & (ended > 0))[0]:
                window[k]["fell"].append(ended[i] == 1)
                window[k]["strayed"].append(ended[i] == 3)
        obs, member = seen, following
        total = int(samples.sum())
        if total // per_round > rounds:
            rounds = total // per_round
            now = time.perf_counter()
            row = [rounds, total, round((now - started) / 60, 2)] + times.round_columns(now, total, learner.updates)
            for k in range(moves):
                w = window[k]
                row += [
                    int(samples[k]),
                    round(float(np.mean(w["reward"])), 4) if w["reward"] else "",
                    round(float(np.mean(w["fell"])), 2) if w["fell"] else "",
                    round(float(np.mean(w["strayed"])), 2) if w["strayed"] else "",
                ]
            writer.writerow(row)
            log.flush()
            window = {k: {"reward": [], "fell": [], "strayed": []} for k in range(moves)}
            if practice_file is not None:
                fields = dict(part.split("=") for part in engine.practice_line().split()[1:])
                practice_row = [rounds, round((now - started) / 60, 2)] + [
                    fields[name] for name in ("seconds", "tries", "falls_a_minute", "knockouts_a_minute", "strays_a_minute", "head_hits_a_minute", "flings_a_minute")
                ]
                practice_writer.writerow(practice_row)
                practice_file.flush()
                practice_rows.append([float(value) for value in practice_row[2:]])
        times.add("storing", tick)
        if args.score_every and samples.min() >= next_score and learner.ready():
            tick = time.perf_counter()
            point = next_score
            next_score += args.score_every
            last_scores = score(deterministic, clips, args, args.lookahead)
            falling = session_check(deterministic, clips, args, args.lookahead, args.session_check) if args.session_check else None
            scored_at = int(samples.min())
            minutes = (time.perf_counter() - started) / 60
            print(
                f"{scored_at:,} samples a move, {minutes:.1f} min: "
                + score_line(last_scores, clips)
                + (f"; playground {falling:.2f} falls a minute" if falling is not None else ""),
                flush=True,
            )
            row = [scored_at, round(minutes, 2), round(last_scores["score"], 4), "" if falling is None else round(falling, 3)]
            for clip in clips:
                s = last_scores[clip]
                row += [round(s["score"], 4), round(s["tracking"], 4), "" if s["kept"] is None else round(s["kept"], 3), s["falls"]]
            scores_writer.writerow(row)
            scores_file.flush()
            payload = actors_payload(minutes)
            torch.save(payload, args.out / "policy.pt")
            if args.keep_checkpoints:
                torch.save(payload, args.out / f"policy_{point}.pt")
            if last_scores["score"] > best + args.min_gain:
                best, since_best = last_scores["score"], 0
            else:
                since_best += 1
                stopped_early = bool(args.patience) and since_best >= args.patience
            times.add("scoring", tick)
            if stopped_early:
                print(f"the score has not risen for {since_best} scorings: stopping", flush=True)
                break
    training = time.perf_counter() - started
    tick = time.perf_counter()
    engine.close()
    log.close()
    practice_summary = ""
    if practice_file is not None:
        practice_file.close()
        # The first and the last thirds of the practice, each a fighter-minute.
        third = max(1, len(practice_rows) // 3)

        def rates(rows):
            seconds = sum(r[0] for r in rows)
            minutes = max(2 * seconds / 60, 1e-9)
            per = lambda column: sum(r[column] * 2 * r[0] / 60 for r in rows) / minutes
            return f"falls {per(2):.2f}, legs flung out {per(6):.2f}, knockouts {per(3):.2f}, hips strayed {per(4):.2f}, punches landing on a head {per(5):.1f} a fighter-minute"

        if practice_rows:
            practice_summary = (
                f"Pairs practice, first third: {rates(practice_rows[:third])}; last third: {rates(practice_rows[-third:])}."
            )
    saving = time.perf_counter() - tick
    last_scoring = 0.0
    if scored_at < int(samples.min()):
        tick = time.perf_counter()
        last_scores = score(deterministic, clips, args, args.lookahead)
        last_scoring = time.perf_counter() - tick
    tick = time.perf_counter()
    torch.save(actors_payload(training / 60), args.out / "policy.pt")
    torch.save({"clips": clips, "learner": learner.state()}, args.out / "learner.pt")
    saving += time.perf_counter() - tick
    tick = time.perf_counter()
    exported = export_ais(learner, clips, engine.obs, engine.act, args.out / "ais", args.set)
    exporting = time.perf_counter() - tick
    falls, check = None, "(skipped)"
    tick = time.perf_counter()
    if args.play_check:
        falls, check = play_check(args.out / "ais", args.play_check, args.threads)
    checking = time.perf_counter() - tick
    whole = time.perf_counter() - began
    after_training = {"the last scoring": last_scoring, "closing and saving": saving, "exporting": exporting, "the playground check": checking}
    lines = [
        f"Trained {', '.join(clips)} at once with XQC to {int(samples.min()):,} samples a move "
        f"({int(samples.sum()):,} in all) in {training / 60:.1f} minutes, seed {args.seed}"
        + (", stopped early as the score stopped rising" if stopped_early else "")
        + f": {samples.sum() / training:.0f} samples a second ({n} fighters, {args.threads} threads); "
        f"{learner.updates:,} updates of every move's networks, {learner.updates / training:.0f} a second "
        f"(critics {args.critic_depth} x {args.critic_width}, batches of {args.batch}, {args.utd:g} updates a sample).",
        *times.summary(training, started - began, after_training, whole),
        "Scores, one try from each start moment of each move to the end of its held part: " + score_line(last_scores, clips),
        f"Playground, random presses: {falls if falls is not None else '?'} falls a minute.",
        *([practice_summary] if practice_summary else []),
        f"Settings: {', '.join(args.set) if args.set else 'none changed'}; practice {practice_of(args)}"
        + (f"; started from {', '.join(args.init)}" + (f", actors frozen for {freeze:,} updates" if freeze else "") if args.init else "")
        + (f"; practised beside {', '.join(frozen)} from {args.frozen_from}, not trained" if frozen else "")
        + ".",
        "",
        check,
        "",
        *exported,
    ]
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def benchmark(args):
    """The engine's samples a second, random actions, for some fighter and
    thread counts."""
    for envs, threads in ((32, 6), (32, 8), (48, 8), (64, 8), (48, 12), (48, 16)):
        engine = Engine(envs, threads, args.clips, args.assist, args.set, args.width, random_starts=True, stray_limit=0.5)
        engine.reset()
        rng = np.random.default_rng(1)
        for _ in range(5):
            engine.step(rng.normal(0, 0.3, (envs, engine.act)).astype(np.float32))
        steps = 40
        tick = time.time()
        for _ in range(steps):
            engine.step(rng.normal(0, 0.3, (envs, engine.act)).astype(np.float32))
        spent = time.time() - tick
        engine.close()
        print(f"{envs} fighters on {threads} threads: {envs * steps / spent:.0f} samples a second", flush=True)


def bench_learner(args):
    """How long one update of every move's networks takes, at the sizes
    training would use: the moves of --clips, what the engine's fighter sees
    and how many joints it turns (the engine's header, with --set and the
    practice's options as training would give them), the critics of
    --critic-width and --critic-depth, batches of --batch, and --smooth; and
    from it the GPU's time for a step of --envs fighters at --utd updates a
    sample, and the samples a second the GPU alone could learn from, to set
    against the engine's (`--benchmark`). The GPU to itself: beside the
    engine or another program it reads slower (6.2 ms against 5.7 for five
    moves on 2026-12-04)."""
    import xqc

    device = torch.device(args.device)
    clips = args.clips
    probe = Engine(1, 1, clips, args.assist, args.set, args.width, **practice_of(args))
    obs, act = probe.obs, probe.act
    probe.close()
    moves = len(clips)
    learner = xqc.Learner(
        moves, obs, act, [GAMMA] * moves, 20_000, device, args.critic_width, args.critic_depth, args.batch, smooth_weights(args.smooth, act)
    )
    rng = np.random.default_rng(0)
    for _ in range(10):
        m = rng.integers(0, moves, 1000)
        s = rng.normal(size=(1000, obs)).astype(np.float32)
        learner.store(m, np.arange(1000), s, rng.uniform(-1, 1, (1000, act)), rng.uniform(0, 1, 1000), s, np.zeros(1000))
    for _ in range(30):
        learner.update()
    learner.wait()
    count = 300
    tick = time.perf_counter()
    for _ in range(count):
        learner.update()
    gpu = learner.wait()
    # Without the GPU each update runs as it is asked for: the clock times it.
    each = (gpu if learner.graphs else time.perf_counter() - tick) / count
    per_step = args.utd * args.envs / moves
    print(
        f"{moves} moves ({', '.join(clips)}), each seeing {obs} numbers and turning {act} joints; "
        f"critics {args.critic_depth} x {args.critic_width}, batches of {args.batch}" + (f", smoothing {args.smooth:g}" if args.smooth else "") + ":",
        flush=True,
    )
    print(f"  one update of every move's networks: {each * 1000:.2f} ms on the {device.type.upper()} ({count} updates timed, {1 / each:.0f} a second)", flush=True)
    if per_step:
        print(
            f"  a step of {args.envs} fighters needs {per_step:.1f} updates at {args.utd:g} a sample: {per_step * each * 1000:.0f} ms, "
            f"so it alone learns from at most {args.envs / (per_step * each):.0f} samples a second (the engine alone: --benchmark)",
            flush=True,
        )


def run_episode(engine, choose):
    """One episode on a one-fighter engine: the bones each thirtieth of a
    second, the reward a step, and how it ended."""
    obs = engine.reset()[0]
    frames, rewards = [], []
    while True:
        frames.append(engine.bones())
        obs, _, reward, ended, _ = engine.step(np.clip(choose(obs), -1, 1))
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


def load_policy(run: Path, checkpoint=None, clip=None):
    """A trained AI from RUN's policy.pt (or `policy_<checkpoint>.pt`), as a
    function from what it sees to its action (its mean, without
    exploration's noise), for `clip` in a run that trained several, and what
    was saved with it."""
    name = f"policy_{checkpoint}.pt" if checkpoint else "policy.pt"
    saved = torch.load(run / name, map_location="cpu", weights_only=False)
    if saved.get("algo") == "xqc":
        import export_policy
        import xqc

        actor = xqc.Actor(saved["obs"], saved["act"])
        actor.load_state_dict(export_policy.actor_of(saved, clip))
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
    """Scores a run's AIs as training scores them (`score`): one try from
    each start moment of each move at once, on all cores, without
    exploration's noise. A run of one move from before 2026-12-03 is scored
    for its move (`--clip`); one of this trainer for each move it trained."""
    run = Path(args.evaluate)
    name = f"policy_{args.checkpoint}.pt" if args.checkpoint else "policy.pt"
    saved = torch.load(run / name, map_location="cpu", weights_only=False)
    clips = list(saved["actors"]) if "actors" in saved else [saved.get("clip") or args.clip or "advance"]
    actors = [load_policy(run, args.checkpoint, clip)[0] for clip in clips]
    args.set = body_settings(saved, args.set)

    def act(obs, members):
        out = np.zeros((len(obs), saved.get("act", POSE_JOINTS)), np.float32)
        for k, actor in enumerate(actors):
            pick = members == k
            if pick.any():
                out[pick] = actor(obs[pick])
        return out

    lookahead = bool((saved.get("practice") or {}).get("lookahead"))
    tick = time.time()
    scores = score(act, clips, args, lookahead)
    lines = []
    for clip in clips:
        for t in scores[clip]["tries"]:
            kept = f" ({t['went'] / t['recording_went']:.0%})" if abs(t["recording_went"]) >= 0.25 else ""
            lines.append(
                f"{clip} from {t['start']:4.2f} s: {t['ended']} after {t['seconds']:.1f} of {t['possible']:.1f} s, "
                f"tracking score {t['reward']:.3f} a step, went {t['went']:+.2f} m of the recording's "
                f"{t['recording_went']:+.2f} m{kept}, feet slipped {t['slipped_cm']:.0f} cm under the body's weight"
            )
    lines.append(score_line(scores, clips) + f" (scored in {time.time() - tick:.1f} s)")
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
    trained, saved = load_policy(run, args.checkpoint, args.clip)
    clip = args.clip or saved.get("clip") or (next(iter(saved["actors"])) if "actors" in saved else "advance")

    lookahead = bool((saved.get("practice") or {}).get("lookahead"))
    engine = Engine(1, 1, clip, args.assist, body_settings(saved, args.set), args.width, lookahead=lookahead)
    ai_frames, ai_reward, ai_how = run_episode(engine, trained)
    ai_feet = engine.report()
    plain_frames, plain_reward, plain_how = run_episode(engine, lambda obs: np.zeros((1, engine.act), np.float32))
    plain_feet = engine.report()
    engine.close()
    recorded = recorded_joints(clip)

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
    stem = "play" + (f"_{clip}" if "actors" in saved else "") + "".join("_" + setting.replace("=", "-") for setting in played_with)

    # One row each, as wide as the move travels, all at one scale with the
    # same floor marks, so how far each gets is plain to see.
    width, row, scale = 1080, 250, 190.0
    # Where the start stands across the film: so that the recording, forward
    # or back, stays in the picture (60 px in from the left for a move forward).
    leftmost = min(min(ax, bx) for bones in recorded for ax, _, bx, _ in bones)
    origin = 60 - min(leftmost, 0.0) * scale
    rows = [
        (f"The recording (Ohio State, {CLIP_NAMES.get(clip, clip)})", recorded, (120, 200, 255)),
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
        gone = [(bones_middle(bones) - bones_middle(frames[0])) * 1.75 for bones in frames]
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
    parser.add_argument("--clips", default="advance,retreat,stand", help="the moves to train, each its own AI, all at once")
    parser.add_argument("--clip", default=None, help="one move: to train alone, or which move --play films")
    parser.add_argument("--samples", type=int, default=140_000, help="train until each move has this many samples (0: by --minutes)")
    parser.add_argument("--minutes", type=float, default=0, help="stop after this many minutes, if sooner")
    parser.add_argument("--stray-limit", type=float, default=0.5, help="end a practice try once the hips are this many metres from where the recording puts them")
    parser.add_argument("--plain-practice", action="store_true", help="every try from the recording's start, ended only by a fall or the held part's end")
    parser.add_argument("--loops", action="store_true", help="a move reaching the end of its held part goes on in it, as the playground plays it")
    parser.add_argument("--switch-every", type=float, default=None, help="change each fighter's move at random every this many seconds on average, as a player would")
    parser.add_argument("--max-try", type=float, default=None, help="with --loops, end a try after this many seconds (a time limit, not a failure)")
    parser.add_argument("--long-holds", type=float, default=None, help="with --switch-every, this share of holds four times as long on average")
    parser.add_argument("--init", action="append", default=[], metavar="RUN|CLIP=RUN[@SAMPLES]", help="start from earlier runs (repeatable)")
    parser.add_argument(
        "--frozen",
        default="",
        help="moves the practice changes among whose finished AIs act but do not learn (with --frozen-from), comma-separated",
    )
    parser.add_argument("--frozen-from", default=None, help="the run whose policy.pt plays the --frozen moves")
    parser.add_argument(
        "--target", action="store_true", help="each punch aims at a place where another fighter's jaw would be, seen and rewarded"
    )
    parser.add_argument(
        "--pushes", type=float, default=None, help="shove each fighter's trunk at random moments this many seconds apart on average, as landed punches do"
    )
    parser.add_argument(
        "--pairs", action="store_true", help="the fighters practise two by two against each other in the game's own world, taking real punches (implies --target)"
    )
    parser.add_argument("--one-ai", action="store_true", help="one AI for all five moves, never held to a recording, practising in pairs (one_ai.py)")
    parser.add_argument("--groups", type=int, default=2, help="with --one-ai: the pairs in this many groups, the engine stepping one while the learner reads what another gave (1: all at once, as before 2026-12-06)")
    parser.add_argument("--teacher", default=None, help="with --one-ai: a run's ais folder, an AI for each move, for the one AI to copy first")
    parser.add_argument("--copy-samples", type=int, default=40_000, help="with --one-ai and --teacher: examples to copy the teachers from")
    parser.add_argument("--copy-rounds", type=int, default=2, help="with --one-ai: rounds of copying, the first with the teachers moving the fighters")
    parser.add_argument("--copy-epochs", type=int, default=30, help="with --one-ai: passes over the examples each round of copying")
    parser.add_argument("--copy-smooth", type=float, default=0.0, help="with --one-ai: how strongly copying teaches the AI's aims not to jitter (one_ai.JITTER_WEIGHTS)")
    parser.add_argument("--style-share", type=float, default=0.5, help="with --one-ai: the share of the reward for moving as the recordings do")
    parser.add_argument("--actor-rate", type=float, default=3e-4, help="with --one-ai: the AI's own learning rate in practice: XQC's 3e-4 (the default since 2026-12-08; it was 3e-5, which the user's direction of 2026-12-06 set aside)")
    parser.add_argument("--entropy-per-action", type=float, default=-0.5, help="with --one-ai: how widely the AI tries actions around its own, as XQC's entropy target for each action: XQC's own -0.5, a spread of about 0.15 before the tanh (the default since 2026-12-08); -2 about 0.03")
    parser.add_argument("--anchor", type=float, default=0.0, help="with --one-ai: how strongly practice keeps the AI's actions near those it took (TD3+BC); 0, none, as XQC (the default since 2026-12-08; it was 2)")
    parser.add_argument("--arm-anchor", type=float, default=None, help="with --one-ai: how strongly practice keeps the arms' aims near those they took, in place of --anchor for them")
    parser.add_argument("--shake-cost", type=float, default=0.0, help="with --one-ai: what shaking costs an action's reward, times how much its joints wobbled over it against the recorded person (the punching arm free while it punches)")
    parser.add_argument("--bold-punches", type=float, default=0.0, help="with --one-ai: the share of punches thrown in practice with the punching arm aimed at random across its range, held while the fist goes out")
    parser.add_argument("--actor-freeze", type=int, default=None, help="with --init, updates of the critics before the actors learn (5000 for actors alone, 0 when the critics come too)")
    parser.add_argument("--envs", type=int, default=48)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--utd",
        type=float,
        default=1.0,
        help="updates of each move's networks for each of its samples (1, the user's choice: about 1.5 times as fast as XQC's 2, and as good in a test)",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--smooth", type=float, default=0.0, help="teach the AIs to keep the upper body's aim from jumping between moments (CAPS), this strongly")
    parser.add_argument("--critic-width", type=int, default=512)
    parser.add_argument("--actor-width", type=int, default=256, help="with --one-ai: the actor's layers' width (an AI grown to it by grow_ai.py --actor-width)")
    parser.add_argument(
        "--aim-smooth",
        type=float,
        default=0.0,
        help="with --one-ai: how strongly the AI is taught to keep its own aims from zigzagging (one_ai.aim_smoothing; 0 for not at all): the punching arm free while it punches and every joint free on the first actions after a key, so no key is answered later; the game plays the aims as they come, with no filter",
    )
    parser.add_argument("--aim-smooth-legs", type=float, default=1.0, help="with --aim-smooth: the legs' share of its weight")
    parser.add_argument(
        "--aim-smooth-key",
        type=int,
        default=0,
        help="with --aim-smooth: actions after a key's first on which every joint is free (0: only the first jump; -1: none; with 2 the AI put its zigzags there, run smooth5j)",
    )
    parser.add_argument(
        "--aim-smooth-scale",
        type=float,
        default=0.1,
        help="with --aim-smooth: how far an aim must go one way over three moments, in action units (2 spans a joint's range), to be priced as a move rather than a zigzag (0.1, run smooth5s; the paper's 1 priced a move of a whole unit at 0.76 of a zigzag and the AI left its fists out, run smooth15p)",
    )
    parser.add_argument(
        "--aim-smooth-punch-body",
        type=float,
        default=0.25,
        help="with --aim-smooth: the trunk's and the legs' share of their weight while a punch goes out (0.25, run smooth5s; in full the AI threw its cross with the arm alone, run smooth5k)",
    )
    parser.add_argument(
        "--aim-smooth-order",
        type=int,
        default=2,
        choices=(1, 2),
        help="with --aim-smooth: 2 prices the zigzag over three moments in a row (Grad-CAPS), 1 the change over two (CAPS)",
    )
    parser.add_argument("--lcp", type=float, default=0.0, help="with --one-ai: how strongly the played action is kept from changing faster than what the AI sees (a Lipschitz-constrained policy on the action without noise, xqc.py)")
    parser.add_argument(
        "--lcp-free-keys",
        action="store_true",
        help="with --lcp: its key, its move and the other fighter left out of the price, which then calms only its answers to its own body, so that a key is answered at once (one_ai.lcp_free_inputs)",
    )
    parser.add_argument("--fight-on", action="store_true", help="with --one-ai: pairs fight on after a fall, as the game does: the fallen fighter is got up by the hand-written moves and the AI takes it again (tries of --max-try, 20 s if none)")
    parser.add_argument("--discount", type=float, default=None, help="with --one-ai: the discount a step: how far ahead the AI weighs what comes; unless given, XQC's rule for the try's length (1 - 5 / T clipped to 0.95-0.995: 0.992 for tries of 20 s); the return statistics start afresh when it differs from the run gone on from")
    parser.add_argument("--save-every", type=float, default=0.0, help="with --one-ai: also save the AI every this many minutes (RUN/minute_K/ais), to see how far it swings")
    parser.add_argument("--blow-cost", type=float, default=0.0, help="with --one-ai: what each blow taken costs an action's reward, times its speed over 9 m/s (the guard kept for what it is for)")
    parser.add_argument("--effort-cost", type=float, default=0.0, help="with --one-ai: what the muscles' work costs an action's reward, times how hard they worked, 0 at rest to 1 all pulling their hardest (World::muscle_effort)")
    parser.add_argument("--no-checkup", action="store_true", help="with --one-ai: skip the check-up at the end (checkup.py, RUN/checkup.txt)")
    parser.add_argument("--punch-effort-free", type=float, default=0.0, help="with --one-ai --effort-cost: the muscles' work costs nothing for this many seconds after a punch's key")
    parser.add_argument("--hard-hit-pay", type=float, default=0.0, help="with --one-ai: a punch landing on the head is paid up to this once more, by its speed over 9 m/s squared and how soon after its key")
    parser.add_argument(
        "--punch-effort-others",
        action="store_true",
        help="with --one-ai --punch-effort-free: the other arm and the head still pay for their work while a punch's work is free, only the punching arm, the trunk and the legs going free (with the whole body free, one jab key brought the rear hand's punch too in 6 of 8 presses, run smooth5s)",
    )
    parser.add_argument(
        "--guard-cost",
        type=float,
        default=0.0,
        help="with --one-ai: what a hand off its guard costs an action, times how far each hand not punching stands from where its guard holds it beyond 0.10 m, in metres (World::guard_off)",
    )
    parser.add_argument("--lr-decay", action="store_true", help="with --one-ai: the learning rates decay linearly to a tenth over the run's --minutes, as XQC's own config has it (lr_end), the actor's and the temperature's at a third of that pace as XQC's code counts them")
    parser.add_argument("--stop-samples", type=int, default=0, help="with --one-ai: end practice at this many samples (and --minutes, if given, whichever comes first), so that runs on a busy PC can be set side by side; the learning-rate decay then follows the samples")
    parser.add_argument("--lr-decay-carry", action="store_true", help="with --lr-decay and --init: go on with the decay from where the run gone on from left it, one decay over the runs together, rather than from full rates")
    parser.add_argument("--bounded-scale", action="store_true", help="with --one-ai: rewards also divided by the largest discounted return over the critics' top atom, if larger than its spread (SimbaV2's normaliser), so no target lies past the critics' scale")
    parser.add_argument("--fresh-critics", action="store_true", help="with --one-ai --init: new critics, the AI kept (the carried-on critics' deeper layers held 16 to 36%% dormant units)")
    parser.add_argument(
        "--target-pay",
        type=float,
        default=0.0,
        help="with --one-ai and --set ai_targets=true: each action paid up to this for how near the fighter's fists, hips and chest are to where its move list (a ghost of the hand-written moves) wants them, in place of what its move is for (one_ai::target_share); with the other pays and prices at 0, the reward is this less the muscles' work, a fall ending the try (the user's three rules for a body AI under a move list, 2026-12-12)",
    )
    parser.add_argument(
        "--target-tail",
        type=float,
        default=0.0,
        help="with --target-pay: the share of each place's pay that falls off slowly with its distance from its target, exp(-d / 0.25 m), in place of exp(-40 d^2), so that a fist far behind a punch's target still earns something for coming nearer (0: none; the punch trace of run tgt150k found the cross's fist paid nothing once 40 cm behind)",
    )
    parser.add_argument(
        "--target-hips",
        type=float,
        default=0.0,
        help="with --target-pay: how many times their share the hips' pay counts (0 or 1: as before), a list holding the hips firmer, so that a punch's pay does not draw the fighter forward (the proper-punch runs proper150k lunged 8 to 30 cm)",
    )
    parser.add_argument(
        "--target-help",
        type=float,
        default=0.0,
        help="with --one-ai and --set ai_targets=true (and ai_targets_keep_moves=true), without --target-pay: the move list helps the recipe's own pays: a block, duck or lean back held is paid by how near the fists, hips and chest are to the list's, in place of the move's pay, and otherwise each action up to this for the hips near the list's (balance); 0: none",
    )
    parser.add_argument(
        "--hold-keys",
        action="store_true",
        help="with --one-ai: the pairs' players also press lean back, duck and block, about half of the keys that draw no move, each held 0.4 to 1.2 s, so that an AI following a move list (--set ai_targets=true) practises those moves too, with no pay of their own",
    )
    parser.add_argument(
        "--hide-moves-over",
        type=int,
        default=0,
        help="with --one-ai and --set ai_targets=true: the AI's actor sees its move and the move's age less and less, each action hidden with a share growing from 0 once its actions are no longer held (--actor-freeze) to all of them this many samples later, so that it learns to move by its targets alone, as it plays (the game shows it zeros for them); its critics see them throughout",
    )
    parser.add_argument(
        "--proper-punch-pay",
        type=float,
        default=0.0,
        help="with --one-ai: what a proper punch is paid once, by its fist's speed, how soon after its key it reached full length or landed, and how level with the jaw, whether or not it landed; with it nothing pays the fist for coming nearer the jaw, so stepping or lunging in earns nothing (the user: the player decides the distance)",
    )
    parser.add_argument(
        "--unasked-punch-cost",
        type=float,
        default=0.0,
        help="with --one-ai: what a punch no key asked for costs an action, times how straight each arm stands past 0.8 of its length with no punch of its own under way, or straightening again within its punch (the user's rule: one key, one punch with that arm)",
    )
    parser.add_argument("--force-rate-cost", type=float, default=0.0, help="with --one-ai: what the muscles switching on and off cost each action's reward, times how far they changed how hard they are switched on over it, weighed by strength (1 for every muscle switched fully once), the punching arm free while its punch is under way: building force fast costs a person energy (van der Zee and Kuo 2021)")
    parser.add_argument("--landing-pay", type=float, default=0.0, help="with --one-ai: a punch paid by what it does: up to this, once, as it lands on the head, by its speed over 9 m/s squared and how soon after its key, and a quarter of that again as its fist comes back to the guard soon after; its fist coming to the jaw paid only while it goes out (until it lands, at most 0.7 s), each action after paid as standing is (0: each action paid as before, a fist held out or touching the jaw paid on every action)")
    parser.add_argument("--last-action", action="store_true", help="with --one-ai: the AI also sees the action it chose last, after all it sees (an --init run that did not takes it in at zero weight)")
    parser.add_argument(
        "--critic-inputs",
        action="store_true",
        help="with --one-ai: the critics also see what the AI does not (the floor's push on the feet; the other fighter's hips, fists, lean and move), after all it sees; the AI's own inputs unchanged (asymmetric actor-critic)",
    )
    parser.add_argument("--fresh-buffer", action="store_true", help="with --one-ai --init: leave the run's buffer behind (its samples gathered under other rewards or recordings)")
    parser.add_argument("--judge-window", type=int, default=1, help="with --one-ai: how many actions in a row the style judge sees (one cannot show a shake)")
    parser.add_argument("--critic-depth", type=int, default=4)
    parser.add_argument("--score-every", type=int, default=20_000, help="score every move every this many samples a move (0: only at the end)")
    parser.add_argument("--patience", type=int, default=0, help="stop once the score has not risen for this many scorings (0: never)")
    parser.add_argument("--min-gain", type=float, default=0.003, help="how much the score must rise to count as rising")
    parser.add_argument("--play-check", type=int, default=32, help="random playground sessions of a minute after training (0: none)")
    parser.add_argument(
        "--session-check",
        type=float,
        default=0,
        help="at each scoring also play 16 fighters this many seconds as the playground does, for their falls a minute",
    )
    parser.add_argument("--assist", type=float, default=0.0, help="how much of the fighter's own hip hold to leave on (0-1)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change one of the fighters' Materials, as strike_scenarios --set does (repeatable)")
    parser.add_argument("--width", type=float, default=None, help="how wide the fighters' world is, in pixels (the engine's TRAINING_WIDTH, 5120, unless given)")
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--bench-learner", action="store_true")
    parser.add_argument("--play", default=None)
    parser.add_argument("--evaluate", default=None, help="score a run's AIs from each start moment")
    parser.add_argument("--algo", choices=["ppo", "xqc"], default="xqc")
    parser.add_argument("--seed", type=int, default=0, help="seeds the networks, the actions, and the random start moments")
    parser.add_argument("--adaptive-starts", action="store_true", help="start more tries just before where tries fail")
    parser.add_argument("--lookahead", action="store_true", help="let the AI see the target poses 0.2, 0.5 and 1 s ahead")
    parser.add_argument("--stray-tighten-to", type=float, default=None, help="tighten the stray limit from --stray-limit toward this many metres as few tries stray")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="PPO: also save policy_<samples>.pt at each multiple of this many samples")
    parser.add_argument("--keep-checkpoints", action="store_true", help="XQC: also save policy_<samples a move>.pt at each scoring")
    parser.add_argument("--checkpoint", type=int, default=None, help="with --evaluate or --play: use policy_<N>.pt")
    args = parser.parse_args()
    args.clips = [args.clip] if args.clip and not (args.play or args.evaluate) else args.clips.split(",")
    args.frozen = [clip for clip in args.frozen.split(",") if clip]
    if args.one_ai:
        args.pairs = True
    if args.pairs and not args.one_ai:
        # The game's moves, each fighter seeing the other's jaw.
        args.target = True
        missing = [clip for clip in PLAYGROUND_MOVES if clip not in args.clips + args.frozen]
        if missing:
            sys.exit(f"--pairs plays every move the game plays: add {', '.join(missing)} to --clips or --frozen")
    for clip in args.clips + ([args.clip] if args.clip else []):
        if clip not in CLIP_NAMES:
            sys.exit(f"no move {clip}: {', '.join(CLIP_NAMES)}")
    if args.benchmark:
        benchmark(args)
    elif args.bench_learner:
        bench_learner(args)
    elif args.play:
        play(args)
    elif args.evaluate:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
