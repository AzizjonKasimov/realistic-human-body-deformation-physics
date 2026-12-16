"""Trains the movement AI to stand and step in the MuJoCo copy of the
fighter, with PPO and many copies practising at once (one process each for
`--workers`, `--envs` copies in each).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\ppo.py --out output\\mujoco\\runs\\RUN [--minutes 10] [--workers 14] [--envs 16]

With `--gpu WORLDS` the pairs practise on the GPU instead (`pair_gpu.PairGpu`,
MuJoCo Warp, in `.venv_mjwarp`: `.venv_mjwarp\\Scripts\\python.exe -I
tools\\motion\\mujoco\\ppo.py --gpu 2048 ...`), two fighters a world, every
array staying on the GPU.

The AI is shaped to go straight into the engine (`export_to_engine.py`):
what it sees normalised by running statistics, as the engine's actor's input
batch norm does (eps 1e-3, no clipping), then four layers of 256 ReLU units
and the tanh of the mean (`xqc.Actor`); the numbers the copy never varies
(the trunk's turn, the jab's and cross's keys, the other fighter, its last
action's toes and trunk) are masked, so that the engine's values of them
cannot reach it. Its first actions hold the stance (the output's bias), with
noise to try others. Its actions are tanh-squashed Gaussians, the pre-tanh
draw kept so that PPO's ratio needs no squashing term.

PPO as rsl_rl's (MIT) and CleanRL's (MIT) `ppo_continuous_action` do it:
clipped ratio 0.2, GAE (0.99, 0.95), 5 epochs of 4 minibatches a rollout,
the learning rate adapted to keep each update's KL near 0.01; a try that runs
out of time (20 s) is valued on, a fall ends it.

Writes into `--out`: `log.csv` (each update: samples, pay, falls a
fighter-minute, each move's speed), `policy.pt` (the AI, its normaliser and
its stats, `export_to_engine.py` reads it; `policy_<minutes>.pt` too with
`--save-every`, `policy_<millions>M.pt` with `--save-samples`),
`command.txt` and `summary.txt`.
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import ACT, JOINTS, OBS  # noqa: E402
from pool import GROUP, PAIR_GROUP, GpuPool, Pool  # noqa: E402

# What the copy never varies, masked from the AI (indices of what it sees):
# its last action's toes (stiff feet); without the punches (`--no-punches`,
# as run ppo20) also the trunk's turn, the jab's and cross's keys and the
# other fighter, and its last action's trunk.
MASKED = [60 + 16, 60 + 17]
MASKED_NO_PUNCHES = sorted(MASKED + list(range(45, 51)) + [54, 55, 57, 58, 59, 60 + 18, 60 + 19])
# What the AI does: each joint's aim (16), then its pelvis's and chest's
# turn, the engine's outputs 18 and 19 (its 16 and 17, the toes', zero).
OUTS = JOINTS + 2
TRUNK_OUTS = [JOINTS, JOINTS + 1]


def engine_action(a: torch.Tensor) -> torch.Tensor:
    """The AI's 18 actions as the engine's 20 (`one_ai::free_turns`,
    `trunk_turns`): the toes' two places zero."""
    zeros = torch.zeros(a.shape[0], ACT - OUTS, device=a.device, dtype=a.dtype)
    return torch.cat([a[:, :JOINTS], zeros, a[:, JOINTS:]], dim=1)
JAB_SEEN, CROSS_SEEN, AGE_SEEN = 54, 55, 56
INFO = ["task", "effort", "guard", "jump", "speed", "move", "proper", "landed", "landing_speed", "punched",
        "guard_hit", "guard_hit_speed"]
# The pairs also give how hard each landing on the head turned it (`pair_env`).
INFO_PAIRS = INFO + ["head_turn"]
NORM_EPS = 1e-3  # as `xqc.Norms`'s batch norm
WIDTH, DEPTH = 256, 4  # as `xqc.Actor` (ACTOR_WIDTH, ACTOR_DEPTH)


# -- the practising copies, one process per worker -------------------------

def worker(remote, folder: str, envs: int, seed: int, vary: bool, punches: bool) -> None:
    from fighter_env import Practice

    games = [Practice(Path(folder), seed * 1000 + k, vary, punches) for k in range(envs)]
    stats = {"length": [], "return": [], "fell": []}
    returns = np.zeros(envs)
    lengths = np.zeros(envs, dtype=int)
    while True:
        command, data = remote.recv()
        if command == "reset":
            remote.send(np.stack([g.reset() for g in games]))
        elif command == "step":
            obs = np.zeros((envs, OBS), dtype=np.float32)
            final = np.zeros((envs, OBS), dtype=np.float32)
            pay = np.zeros(envs, dtype=np.float32)
            fell = np.zeros(envs, dtype=bool)
            out = np.zeros(envs, dtype=bool)
            infos = np.zeros((envs, len(INFO)), dtype=np.float32)
            for k, g in enumerate(games):
                o, r, f, t, info = g.step(data[k])
                pay[k], fell[k], out[k] = r, f, t
                infos[k] = [info[name] for name in INFO]
                returns[k] += r
                lengths[k] += 1
                if f or t:
                    final[k] = o
                    stats["length"].append(lengths[k])
                    stats["return"].append(returns[k])
                    stats["fell"].append(bool(f))
                    returns[k] = 0.0
                    lengths[k] = 0
                    o = g.reset()
                obs[k] = o
            remote.send((obs, pay, fell, out, final, infos))
        elif command == "stats":
            remote.send(stats)
            stats = {"length": [], "return": [], "fell": []}
        elif command == "close":
            remote.close()
            return


class Copies:
    """`workers` processes of `envs` copies each, stepped together."""

    def __init__(self, folder: str, workers: int, envs: int, seed: int, vary: bool, punches: bool):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for w in range(workers):
            here, there = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(there, folder, envs, seed * 100 + w, vary, punches), daemon=True)
            proc.start()
            self.remotes.append(here)
            self.procs.append(proc)
        self.envs = envs
        self.count = workers * envs

    def reset(self) -> np.ndarray:
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions: np.ndarray):
        for w, r in enumerate(self.remotes):
            r.send(("step", actions[w * self.envs : (w + 1) * self.envs]))
        parts = [r.recv() for r in self.remotes]
        return [np.concatenate([p[i] for p in parts]) for i in range(6)]

    def stats(self) -> dict:
        for r in self.remotes:
            r.send(("stats", None))
        merged = {"length": [], "return": [], "fell": []}
        for r in self.remotes:
            s = r.recv()
            for key in merged:
                merged[key] += s[key]
        return merged

    def close(self) -> None:
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# -- the AI ------------------------------------------------------------------

class Normaliser(nn.Module):
    """Running mean and variance of what the AI sees, as a batch norm in
    play reads them."""

    def __init__(self, size: int, masked=MASKED):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))
        mask = torch.ones(size)
        mask[list(masked)] = 0.0
        self.register_buffer("mask", mask)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean, batch_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta**2 * self.count * n / total) / total
        self.count = total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + NORM_EPS) * self.mask


class Actor(nn.Module):
    def __init__(self, stance: np.ndarray):
        super().__init__()
        layers, size = [], OBS
        for _ in range(DEPTH):
            layers += [nn.Linear(size, WIDTH), nn.ReLU()]
            size = WIDTH
        self.body = nn.Sequential(*layers)
        self.mean = nn.Linear(WIDTH, OUTS)
        for layer in self.body:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mean.weight, 0.01)
        with torch.no_grad():
            # Its first actions hold the stance: tanh(bias) the stance's action.
            self.mean.bias.copy_(torch.atanh(torch.as_tensor(np.clip(stance, -0.97, 0.97), dtype=torch.float32)))
        self.log_std = nn.Parameter(torch.full((OUTS,), math.log(0.3)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean(self.body(x))


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_actor(actor: Actor, state: dict) -> None:
    """`actor` set from a saved one; an AI from before the trunk turned (16
    outputs) gets the trunk's two at zero (the stance's turn), their trial
    noise as a new AI's."""
    state = {k: v.clone() for k, v in state.items()}
    outs = state["mean.weight"].shape[0]
    if outs < OUTS:
        device = state["mean.weight"].device
        weight = torch.zeros(OUTS, WIDTH, device=device)
        weight[:outs] = state["mean.weight"]
        bias = torch.zeros(OUTS, device=device)
        bias[:outs] = state["mean.bias"]
        log_std = torch.full((OUTS,), math.log(0.3), device=device)
        log_std[:outs] = state["log_std"]
        state["mean.weight"], state["mean.bias"], state["log_std"] = weight, bias, log_std
    actor.load_state_dict(state)


def stance_action(folder: Path) -> np.ndarray:
    """The action that aims every joint at the stance (`one_ai::free_action`
    of turns 0)."""
    import json

    meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
    ranges = np.array(meta["turn_ranges"])
    joints = 2.0 * (0.0 - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1.0
    # The trunk turned as the stance turns it: 0.
    return np.concatenate([joints, np.zeros(OUTS - JOINTS)]).astype(np.float32)


def punch_log_std(log_std: torch.Tensor, obs: torch.Tensor, boost: float) -> torch.Tensor:
    """The trial noise's log spread for each moment: the AI's own, and while
    a punch is under way `boost` times wider for its arm and the trunk's turn
    (a jab's the lead arm, a cross's the rear), as the engine's practice
    throws punches boldly (`--bold-punches`)."""
    out = log_std.expand(obs.shape[0], -1)
    if boost <= 1.0:
        return out
    jab = (obs[:, JAB_SEEN] > 0.5).float()[:, None]
    cross = (obs[:, CROSS_SEEN] > 0.5).float()[:, None]
    lead = torch.zeros(OUTS, device=obs.device)
    lead[[4, 5, 6] + TRUNK_OUTS] = 1.0
    rear = torch.zeros(OUTS, device=obs.device)
    rear[[10, 11, 12] + TRUNK_OUTS] = 1.0
    return out + math.log(boost) * (jab * lead + cross * rear)


def gaussian_log_prob(u, mean, log_std):
    return (-0.5 * ((u - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def save(path: Path, actor: Actor, norm: Normaliser, folder: Path, samples: int, minutes: float) -> None:
    torch.save(
        {
            "actor": {k: v.cpu() for k, v in actor.state_dict().items()},
            "norm": {k: v.cpu() for k, v in norm.state_dict().items()},
            "masked": [i for i in range(OBS) if float(norm.mask[i]) == 0.0],
            "obs": OBS,
            "act": ACT,
            "joints": JOINTS,
            "outs": OUTS,
            "model_folder": str(folder),
            "samples": samples,
            "minutes": minutes,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=8, help="processes stepping copies (8, one a core, was the fastest)")
    parser.add_argument("--envs", type=int, default=30)
    parser.add_argument("--pipes", action="store_true",
                        help="the old copies: plain Practice copies, their arrays pickled through pipes (`Copies`), "
                             "not the shared-memory pool of copies stepped together (`pool.Pool`)")
    parser.add_argument("--gpu", type=int, default=0, metavar="WORLDS",
                        help="practise the pairs on the GPU (pair_gpu.PairGpu, MuJoCo Warp; run in .venv_mjwarp) in "
                             "this many worlds of two fighters, in place of the CPU pool (--workers and --envs unused)")
    parser.add_argument("--plain", action="store_true",
                        help="the pool steps plain Practice (PairPractice) copies one at a time, not their fast twins: "
                             "the same practice, slower, to check the twins against")
    parser.add_argument("--group", type=int, default=None,
                        help=f"copies (with the punches, worlds) at a time through their physics steps in each worker "
                             f"of the pool (0: all; left out, {GROUP}, for the pairs {PAIR_GROUP})")
    parser.add_argument("--steps", type=int, default=32, help="actions each copy takes per update")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl", type=float, default=0.01, help="the KL each update is kept near")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--entropy", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-vary", action="store_true", help="practise on the copy as built, nothing varied")
    parser.add_argument("--save-every", type=float, default=0.0, help="minutes between saved AIs (0: only at the end)")
    parser.add_argument("--save-samples", type=float, nargs="*", default=[],
                        help="also save the AI once it has practised each of these many samples (policy_<millions>M.pt), "
                             "so that runs slowed by other work compare at the same practice")
    parser.add_argument("--init", type=Path, default=None, help="go on from a saved policy.pt")
    parser.add_argument("--punch-body-jump", type=float,
                        help="the trunk's and legs' share of the aims' jump price while a punch goes out "
                             "(fighter_env.PUNCH_BODY_JUMP; 0.25 when left out)")
    parser.add_argument("--grip", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="draw the soles' grip from LOW to HIGH in the varied copies (fighter_env.SOLE_GRIP; "
                             "0.6 1.1 when left out)")
    parser.add_argument("--pay", choices=["damage", "speed", "rock", "hard"], default="damage",
                        help="the punches paid by how hard they turn the struck head (damage, the user's decision of "
                             "2026-12-14), that and their chance to rock the struck fighter (rock, 2026-12-15, "
                             "pair_env.rock_share), the turning paid by its square with that chance (hard, "
                             "pair_env.hard_share) or, for a control, by the fist's speed and the arm's length (speed)")
    parser.add_argument("--samples", type=float, default=0.0,
                        help="stop after this many samples (0: at --minutes), so that runs slowed by other work compare")
    parser.add_argument("--no-punches", action="store_true",
                        help="stand and step only, alone (as run ppo20); with the punches two fighters practise "
                             "against each other (pair_env.py)")
    parser.add_argument("--actor-freeze", type=int, default=0, help="with --init: updates at first that teach the new critic alone")
    parser.add_argument("--held-arm-noise", action="store_true", help="hold the arms' and trunk's trial noise for a whole punch")
    parser.add_argument("--norm-count", type=float, default=2e5, help="with --init: the count the input statistics go on from (small: they adapt to the new practice)")
    parser.add_argument("--punch-boost", type=float, default=1.0, help="while a punch is under way, its arm's and the trunk's trial noise this many times wider")
    parser.add_argument("--arm-noise", type=float, default=0.0, help="the arms' trial noise to start from (before the tanh), so that an AI that never punched tries punches")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stance = stance_action(args.folder)
    masked = MASKED_NO_PUNCHES if args.no_punches else MASKED
    actor, critic, norm = Actor(stance).to(device), Critic().to(device), Normaliser(OBS, masked).to(device)
    newly_seen = []
    if args.init:
        saved = torch.load(args.init, map_location=device, weights_only=False)
        load_actor(actor, saved["actor"])
        kept_mask = norm.mask.clone()
        norm.load_state_dict(saved["norm"])
        norm.mask.copy_(kept_mask)
        # Numbers the AI gone on from never saw (masked there): their first
        # layer's weights to zero, so that it acts at first exactly as it did,
        # and their statistics measured afresh below.
        newly_seen = [i for i in saved.get("masked", []) if i not in masked]
        with torch.no_grad():
            first = next(layer for layer in actor.body if isinstance(layer, nn.Linear))
            first.weight[:, newly_seen] = 0.0
    if args.arm_noise > 0.0:
        with torch.no_grad():
            arms = [4, 5, 6, 10, 11, 12]
            actor.log_std[arms] = torch.maximum(actor.log_std[arms], torch.full((len(arms),), math.log(args.arm_noise), device=device))
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5)
    lr = args.lr

    if args.punch_body_jump is not None:
        # Read by fighter_env as each worker, a fresh process, imports it.
        import os

        os.environ["RP_GYM_PUNCH_BODY_JUMP"] = str(args.punch_body_jump)
        import fighter_env

        fighter_env.PUNCH_BODY_JUMP = args.punch_body_jump
    if args.grip:
        # Read by fighter_env as each worker, a fresh process, imports it.
        import os

        os.environ["RP_GYM_GRIP"] = f"{args.grip[0]},{args.grip[1]}"
        import fighter_env

        fighter_env.SOLE_GRIP = tuple(args.grip)
    gpu = args.gpu > 0
    if gpu:
        if args.no_punches or args.pipes or args.plain:
            raise SystemExit("--gpu practises the pairs on the GPU alone: leave out --no-punches, --pipes and --plain")
        if device.type != "cuda":
            raise SystemExit("--gpu needs CUDA (PyTorch sees no GPU)")
        # Built in this process, it reads --punch-body-jump and --grip from fighter_env as set above.
        copies = GpuPool(str(args.folder), args.gpu, args.seed, not args.no_vary, INFO_PAIRS, args.pay)
        print(f"the pairs on the GPU, {args.gpu} worlds of two fighters ({copies.check_message})", flush=True)
    elif args.pipes:
        if not args.no_punches:
            raise SystemExit("the punches practise in pairs (pair_env.py), which only the pool steps: leave out --pipes")
        copies = Copies(str(args.folder), args.workers, args.envs, args.seed, not args.no_vary, not args.no_punches)
    else:
        copies = Pool(str(args.folder), args.workers, args.envs, args.seed, not args.no_vary, not args.no_punches,
                      info=INFO if args.no_punches else INFO_PAIRS, pay=args.pay,
                      group=args.group, fast=not args.plain)
        twin, alone = (("batch_env.PracticeBatch", "Practice") if args.no_punches
                       else ("pair_batch.PairBatch, two fighters a world", "PairPractice"))
        print(f"copies stepped together ({twin}, checked against {alone}: {copies.check_message})"
              if copies.fast else f"copies stepped one world at a time ({alone})", flush=True)
    n = copies.count
    # The actions as the copies take them: torch tensors left on the GPU, numpy arrays for the CPU's.
    for_copies = (lambda a: a) if gpu else (lambda a: a.cpu().numpy())
    obs = torch.as_tensor(copies.reset(), device=device)
    T = args.steps
    if not args.init or newly_seen:
        # The normaliser's first statistics from a rollout of the first AI,
        # before it learns: from the copies at rest alone, a number that
        # barely varies there would be scaled up thirty times once it moved.
        # Going on from an AI, only the numbers it never saw are measured.
        seen = [obs]
        for _ in range(T):
            with torch.no_grad():
                mean = actor(norm(obs))
                u = mean + actor.log_std.exp() * torch.randn_like(mean)
            nxt = copies.step(for_copies(engine_action(torch.tanh(u))))[0]
            obs = torch.as_tensor(nxt, device=device)
            seen.append(obs)
        seen = torch.cat(seen)
        if not args.init:
            norm.update(seen)
        else:
            with torch.no_grad():
                norm.mean[newly_seen] = seen[:, newly_seen].mean(0)
                norm.var[newly_seen] = seen[:, newly_seen].var(0, unbiased=False)
                # Its statistics adapt to the new practice within minutes:
                # kept at the old run's count (8.8 million samples), numbers
                # that barely moved there, such as the trunk's turn, stayed
                # scaled up thirty times once they moved, and every step of
                # learning moved the AI as far as the learning rate's rule
                # allows, so that the rule held it at its floor.
                norm.count.fill_(float(args.norm_count))
            print(f"went on from {args.init}: {len(newly_seen)} numbers it never saw, their weights at 0", flush=True)
        copies.stats()
    buf_obs = torch.zeros(T, n, OBS, device=device)
    buf_u = torch.zeros(T, n, OUTS, device=device)
    buf_logp = torch.zeros(T, n, device=device)
    buf_rew = torch.zeros(T, n, device=device)
    buf_done = torch.zeros(T, n, device=device)
    buf_val = torch.zeros(T, n, device=device)
    buf_mean = torch.zeros(T, n, OUTS, device=device)
    arm_columns = torch.zeros(1, OUTS, dtype=torch.bool, device=device)
    arm_columns[0, [4, 5, 6, 10, 11, 12] + TRUNK_OUTS] = True
    held_eps = torch.zeros(n, OUTS, device=device)
    was_punching = torch.zeros(n, dtype=torch.bool, device=device)
    age_before = torch.zeros(n, device=device)

    log = open(args.out / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["update", "minutes", "samples", "samples_per_s", "pay", "try_seconds", "falls_per_min", "task",
                     "effort", "guard", "jump", "stand_speed", "advance_speed", "retreat_speed", "std", "lr", "kl",
                     "punches_per_min", "landed_share", "landing_speed", "proper_pay", "guard_hit_share", "guard_hit_speed",
                     "valued_on", "head_turn"])
    start = time.perf_counter()
    samples, update = 0, 0
    next_save = args.save_every if args.save_every > 0 else float("inf")
    save_at = sorted(args.save_samples)
    where = f"{args.gpu} worlds on the GPU" if gpu else f"{args.workers} workers x {args.envs}"
    print(f"{n} copies ({where}), the AI on {device}; {T * n:,} samples an update", flush=True)
    while True:
        minutes = (time.perf_counter() - start) / 60.0
        if minutes >= args.minutes or 0 < args.samples <= samples:
            break
        infos = []
        # The learner's value put on each try out of time, the mean over the
        # rollout: where it drifts far from what a try earns, the value fed
        # back on itself (run pair20).
        valued_on = []
        began = time.perf_counter()
        # Of the rollout, the time spent waiting on the copies to step (the
        # rest is the AI working out its actions and the buffers).
        waited = 0.0
        for t in range(T):
            with torch.no_grad():
                x = norm(obs)
                mean = actor(x)
                eps = torch.randn_like(mean)
                if args.held_arm_noise:
                    # The arms' trial noise held for a whole punch (the same
                    # punch: its key's flag still on and its clock running
                    # on), so that a try pushes the arm one way throughout,
                    # where noise drawn afresh each action only jitters it
                    # (colored noise for exploration, Eberhard et al. 2023).
                    punching = (obs[:, JAB_SEEN] > 0.5) | (obs[:, CROSS_SEEN] > 0.5)
                    same = punching & was_punching & (obs[:, AGE_SEEN] > age_before)
                    eps = torch.where(same[:, None] & arm_columns, held_eps, eps)
                    held_eps, was_punching, age_before = eps, punching, obs[:, AGE_SEEN].clone()
                spread = punch_log_std(actor.log_std, obs, args.punch_boost)
                u = mean + spread.exp() * eps
                logp = gaussian_log_prob(u, mean, spread)
                value = critic(x)
            action = for_copies(engine_action(torch.tanh(u)))
            if gpu:
                # The GPU's work finished before each clock reading, so that the time waiting on
                # the copies is theirs alone.
                torch.cuda.synchronize()
            asked = time.perf_counter()
            nxt, pay, fell, out, final, info = copies.step(action)
            if gpu:
                torch.cuda.synchronize()
            waited += time.perf_counter() - asked
            pay_t = torch.as_tensor(pay, device=device)
            out_t = torch.as_tensor(out & ~fell, device=device)
            if gpu:
                # On the GPU every try is valued on, without first asking whether any ran out
                # (which would wait on the GPU every action); `final` is zero where none did.
                with torch.no_grad():
                    valued = args.gamma * critic(norm(final)) * out_t
                    pay_t = pay_t + valued
                    valued_on.append(valued.sum() / out_t.sum())  # nan where none ran out
            elif out_t.any():
                # A try out of time is valued on from where it stopped.
                with torch.no_grad():
                    valued = args.gamma * critic(norm(torch.as_tensor(final, device=device))) * out_t
                    pay_t = pay_t + valued
                    valued_on.append(float(valued.sum() / out_t.sum()))
            buf_obs[t], buf_u[t], buf_logp[t], buf_val[t], buf_mean[t] = obs, u, logp, value, mean
            buf_rew[t] = pay_t
            buf_done[t] = torch.as_tensor(fell | out, device=device, dtype=torch.float32)
            obs = torch.as_tensor(nxt, device=device)
            infos.append(info)
        samples += T * n
        with torch.no_grad():
            last_value = critic(norm(obs))
            adv = torch.zeros_like(buf_rew)
            gae = torch.zeros(n, device=device)
            for t in reversed(range(T)):
                next_value = last_value if t == T - 1 else buf_val[t + 1]
                live = 1.0 - buf_done[t]
                delta = buf_rew[t] + args.gamma * next_value * live - buf_val[t]
                gae = delta + args.gamma * args.lam * live * gae
                adv[t] = gae
            ret = adv + buf_val
        b_obs, b_u, b_logp = buf_obs.reshape(-1, OBS), buf_u.reshape(-1, OUTS), buf_logp.reshape(-1)
        b_mean, old_log_std = buf_mean.reshape(-1, OUTS), actor.log_std.detach().clone()
        rolled = time.perf_counter()
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        total = b_obs.shape[0]
        size = total // args.minibatches
        kls = []
        for _ in range(args.epochs):
            order = torch.randperm(total, device=device)
            for k in range(args.minibatches):
                idx = order[k * size : (k + 1) * size]
                x = norm(b_obs[idx])
                mean = actor(x)
                spread = punch_log_std(actor.log_std, b_obs[idx], args.punch_boost)
                logp = gaussian_log_prob(b_u[idx], mean, spread)
                ratio = (logp - b_logp[idx]).exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                policy_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - 0.2, 1 + 0.2)).mean()
                value_loss = (critic(x) - b_ret[idx]).pow(2).mean()
                entropy = actor.log_std.sum()
                # Going on from an AI with a new critic: the critic alone
                # learns at first, so that its first guesses move nothing.
                learning = update >= args.actor_freeze
                loss = (policy_loss - args.entropy * entropy) * float(learning) + 1.0 * value_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                with torch.no_grad():
                    # KL(old || new) between the two Gaussians, exactly.
                    new_spread = punch_log_std(actor.log_std, b_obs[idx], args.punch_boost)
                    old_spread = punch_log_std(old_log_std, b_obs[idx], args.punch_boost)
                    new_std, old_std = new_spread.exp(), old_spread.exp()
                    kl = (new_spread - old_spread + (old_std**2 + (b_mean[idx] - actor(x)) ** 2) / (2 * new_std**2) - 0.5).sum(-1).mean().item()
                kls.append(kl)
                # The learning rate kept so that an update moves the AI about
                # as far as `--kl` says (rsl_rl's adaptive schedule).
                # (Kept as it is while the critic alone learns.)
                if learning and kl > args.kl * 2.0:
                    lr = max(1e-5, lr / 1.5)
                elif learning and kl < args.kl / 2.0 and kl > 0.0:
                    lr = min(1e-2, lr * 1.5)
                for group in opt.param_groups:
                    group["lr"] = lr
        # The normaliser moves only between updates, so that each rollout's
        # actions and its update read what was seen alike.
        norm.update(b_obs)
        timing = (rolled - began, time.perf_counter() - rolled)
        update += 1
        if gpu:
            info = torch.cat(infos).cpu().numpy()
            valued_on = [float(torch.stack(valued_on).nanmean())] if valued_on else []
        else:
            info = np.concatenate(infos)
        st = copies.stats()
        elapsed = time.perf_counter() - start
        tries = len(st["length"])
        falls = sum(st["fell"])
        fighter_minutes = T * n / 30.0 / 60.0
        speeds = [float(info[info[:, 5] == m, 4].mean()) if np.any(info[:, 5] == m) else float("nan") for m in range(3)]
        row = [update, elapsed / 60, samples, samples / elapsed, float(buf_rew.mean()), float(np.mean(st["length"]) / 30) if tries else float("nan"),
               falls / fighter_minutes, float(info[:, 0].mean()), float(info[:, 1].mean()), float(info[:, 2].mean()),
               float(info[:, 3].mean()), *speeds, float(actor.log_std.detach().exp().mean()), lr, float(np.mean(kls))]
        punched, landed = float(info[:, 9].sum()), float(info[:, 7].sum())
        row += [punched / fighter_minutes, landed / punched if punched else float("nan"),
                float(info[info[:, 7] > 0, 8].mean()) if landed else float("nan"), float(info[:, 6].sum() / max(punched, 1.0))]
        guarded = float(info[:, 10].sum())
        row += [guarded / punched if punched else float("nan"), float(info[info[:, 10] > 0, 11].mean()) if guarded else float("nan")]
        row += [float(np.mean(valued_on)) if valued_on else float("nan")]
        row += [float(info[info[:, 7] > 0, 12].mean()) if landed and info.shape[1] > 12 else float("nan")]
        writer.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
        log.flush()
        if update % 10 == 1:
            print(f"{elapsed / 60:5.1f} min, {samples:>10,} samples ({samples / elapsed:,.0f}/s): pay {row[4]:+.3f}, "
                  f"tries {row[5]:4.1f} s, falls {row[6]:5.2f}/fighter-min, task {row[7]:.2f}, effort {row[8]:.3f}, "
                  f"speeds stand {speeds[0]:+.2f} advance {speeds[1]:+.2f} retreat {speeds[2]:+.2f} m/s, "
                  f"noise {row[14]:.2f}, lr {lr:.1e}; punches {row[17]:.0f}/min landing {row[18]:.0%} at {row[19]:.1f} m/s, "
                  f"on the guard {row[21]:.0%} at {row[22]:.1f} m/s, head turned {row[24]:.1f} rad/s a landing, "
                  f"proper {row[20]:.2f}; rollout {timing[0]:.2f} s ({waited:.2f} waiting on the copies), "
                  f"update {timing[1]:.2f} s", flush=True)
        if elapsed / 60 >= next_save:
            save(args.out / f"policy_{int(round(next_save))}.pt", actor, norm, args.folder, samples, elapsed / 60)
            next_save += args.save_every
        while save_at and samples >= save_at[0]:
            save(args.out / f"policy_{save_at.pop(0) / 1e6:g}M.pt", actor, norm, args.folder, samples, elapsed / 60)
    save(args.out / "policy.pt", actor, norm, args.folder, samples, (time.perf_counter() - start) / 60)
    copies.close()
    elapsed = time.perf_counter() - start
    (args.out / "summary.txt").write_text(
        f"PPO in the MuJoCo copy: {samples:,} samples in {elapsed / 60:.1f} minutes ({samples / elapsed:,.0f} a second), "
        f"{update} updates, {n} copies ({where}), body varied: {not args.no_vary}.\n",
        encoding="utf-8",
    )
    print(f"done: {samples:,} samples in {elapsed / 60:.1f} min -> {args.out / 'policy.pt'}")


if __name__ == "__main__":
    main()
